// ---------------------------------------------------------------------------
// main.cpp — trueform_runner entry point (built against Trueform 0.9.17 by
// Crater's benchmarks/adapters/trueform-boolean; source otherwise unchanged)
//
// Execution contract:
//   trueform_runner --request <request.json> --result <result.json>
//
// Uses tf::make_boolean for union, intersection, and difference on
// triangular polygon meshes.
//
// Input meshes are loaded as indexed f64 (via runner_mesh_helpers), then
// cast to f32 for trueform (which uses float internally).
//
// This runner is binary-only: boolean ops with 3+ args return 'unsupported'.
// The meta-runner generates sequences of binary ops for iterated booleans.
//
// Timing conventions (per-op fields):
//   load-mesh:
//     debug_total_ms   — start before file open, end when polygon is in SSA
//     io_ms      — file → flat double verts + int indices
//                  (runner_mesh_helpers::loadFromFileIndexed)
//     import_ms  — f64→f32 cast + blocked_buffer/points_buffer construction
//                  + tf::make_polygons_buffer
//   boolean ops:
//     debug_total_ms      — start when native operands are ready, end when result is ready
//     operation_ms  — tf::make_boolean() call only
//     export_ms     — points_buffer/faces_buffer data extraction + f32→f64 cast
//                     (excludes disk write)
// ---------------------------------------------------------------------------

#include <nlohmann/json.hpp>
#include <runner_mesh_helpers/io.hh>
#include <runner_utils/cli.hh>
#include <runner_utils/ops.hh>
#include <runner_utils/run_loop.hh>
#include <runner_utils/timer.hh>
#include <trueform/trueform.hpp>
#include <trueform/version.hpp>

#ifdef CRATER_EXPECT_TRUEFORM_0_9_17
static_assert(POLYDERA_TF_VERSION == POLYDERA_TF_MAKE_VERSION(0, 9, 17),
              "this runner is audited only for Trueform 0.9.17");
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>


using json = nlohmann::json;
using runner_utils::print_progress_op;
using runner_utils::Timer;
using runner_utils::validate_op_boolean_binary;

// SSA storage type: owning triangular mesh buffer (int indices, float coords, 3D).
using TfMeshBuf = tf::polygons_buffer<int, float, 3, 3>;

struct TfMeshCache
{
    tf::face_membership<int> face_membership;
    tf::manifold_edge_link<int, 3> manifold_edge_link;
    tf::aabb_tree<int, float, 3> tree;

    explicit TfMeshCache(TfMeshBuf const& mesh)
        : tree(mesh.polygons(), tf::config_tree(4, 4))
    {
        face_membership.build(mesh.polygons());
        manifold_edge_link.build(mesh.faces(), face_membership);
    }
};

struct TfMesh
{
    TfMeshBuf buffer;
    std::unique_ptr<TfMeshCache> cache;

    explicit TfMesh(TfMeshBuf&& input, bool build_cache)
        : buffer(std::move(input))
    {
        if (build_cache)
            ensure_cache();
    }

    void ensure_cache()
    {
        if (!cache)
            cache = std::make_unique<TfMeshCache>(buffer);
    }
};


// ---------------------------------------------------------------------------
// Operation helpers
// ---------------------------------------------------------------------------

enum class OpKind
{
    Union,
    Intersection,
    Difference
};

static tf::boolean_op to_tf_op(OpKind kind)
{
    switch (kind)
    {
    case OpKind::Union: return tf::boolean_op::merge;
    case OpKind::Intersection: return tf::boolean_op::intersection;
    case OpKind::Difference: return tf::boolean_op::left_difference;
    default: throw std::logic_error("unreachable");
    }
}

static std::optional<std::array<float, 3>> parse_rhs_translation_delta(json const& op)
{
    auto const it = op.find("rhs_translation_delta");
    if (it == op.end())
        return std::nullopt;
    if (!it->is_array() || it->size() != 3)
        throw std::invalid_argument("rhs_translation_delta must be an array of three finite numbers");

    std::array<float, 3> delta{};
    for (std::size_t axis = 0; axis < delta.size(); ++axis)
    {
        if (!(*it)[axis].is_number())
            throw std::invalid_argument("rhs_translation_delta must contain only finite numbers");
        delta[axis] = (*it)[axis].get<float>();
        if (!std::isfinite(delta[axis]))
            throw std::invalid_argument("rhs_translation_delta must contain only finite numbers");
    }
    return delta;
}


// ---------------------------------------------------------------------------
// Mesh helpers
// ---------------------------------------------------------------------------

// Build an owning TfMeshBuf from flat f64 verts and int indices.
static TfMeshBuf make_mesh_buf(std::vector<double> const& verts_f64, std::vector<int> const& tris)
{
    tf::blocked_buffer<int, 3> fb;
    for (std::size_t i = 0; i + 2 < tris.size(); i += 3)
        fb.emplace_back(tris[i], tris[i + 1], tris[i + 2]);

    tf::points_buffer<float, 3> pb;
    for (std::size_t i = 0; i + 2 < verts_f64.size(); i += 3)
        pb.emplace_back(static_cast<float>(verts_f64[i]), static_cast<float>(verts_f64[i + 1]),
                        static_cast<float>(verts_f64[i + 2]));

    return tf::make_polygons_buffer(std::move(fb), std::move(pb));
}

// Extract flat f64 verts and int indices from a TfMeshBuf.
static void extract_indexed(TfMeshBuf const& buf, std::vector<double>& out_verts, std::vector<int>& out_tris)
{
    auto const& pts = buf.points_buffer().data_buffer();
    out_verts.assign(pts.begin(), pts.end()); // float → double implicit

    auto const& fcs = buf.faces_buffer().data_buffer();
    out_tris.assign(fcs.begin(), fcs.end());
}

struct EdgeUse
{
    std::uint32_t count = 0;
    std::int32_t direction_balance = 0;
};

static json compute_untimed_geometry(std::vector<double> const& vertices,
                                     std::vector<int> const& triangles)
{
    if (vertices.size() % 3 != 0 || triangles.size() % 3 != 0)
        throw std::runtime_error("indexed geometry buffers are not divisible by three");
    auto const vertex_count = vertices.size() / 3;
    auto const triangle_count = triangles.size() / 3;
    std::unordered_map<std::uint64_t, EdgeUse> edges;
    edges.reserve(triangle_count);
    std::uint64_t degenerate_triangles = 0;
    double signed_volume = 0.0;

    auto const point = [&](int index) -> std::array<double, 3> {
        if (index < 0 || static_cast<std::size_t>(index) >= vertex_count)
            throw std::runtime_error("Boolean output contains an out-of-range vertex index");
        std::size_t const offset = static_cast<std::size_t>(index) * 3;
        std::array<double, 3> const result{
            vertices[offset], vertices[offset + 1], vertices[offset + 2]};
        if (!std::isfinite(result[0]) || !std::isfinite(result[1]) || !std::isfinite(result[2]))
            throw std::runtime_error("Boolean output contains a non-finite vertex");
        return result;
    };
    auto const record_edge = [&](int from, int to) {
        auto const lo = static_cast<std::uint32_t>(std::min(from, to));
        auto const hi = static_cast<std::uint32_t>(std::max(from, to));
        std::uint64_t const key = (static_cast<std::uint64_t>(lo) << 32) | hi;
        auto& edge = edges[key];
        ++edge.count;
        edge.direction_balance += from < to ? 1 : -1;
    };

    for (std::size_t triangle = 0; triangle < triangle_count; ++triangle)
    {
        int const a = triangles[triangle * 3];
        int const b = triangles[triangle * 3 + 1];
        int const c = triangles[triangle * 3 + 2];
        auto const pa = point(a);
        auto const pb = point(b);
        auto const pc = point(c);
        double const abx = pb[0] - pa[0];
        double const aby = pb[1] - pa[1];
        double const abz = pb[2] - pa[2];
        double const acx = pc[0] - pa[0];
        double const acy = pc[1] - pa[1];
        double const acz = pc[2] - pa[2];
        double const nx = aby * acz - abz * acy;
        double const ny = abz * acx - abx * acz;
        double const nz = abx * acy - aby * acx;
        if (a == b || b == c || c == a || nx * nx + ny * ny + nz * nz == 0.0)
            ++degenerate_triangles;

        double const pbcx = pb[1] * pc[2] - pb[2] * pc[1];
        double const pbcy = pb[2] * pc[0] - pb[0] * pc[2];
        double const pbcz = pb[0] * pc[1] - pb[1] * pc[0];
        signed_volume += (pa[0] * pbcx + pa[1] * pbcy + pa[2] * pbcz) / 6.0;
        record_edge(a, b);
        record_edge(b, c);
        record_edge(c, a);
    }

    std::uint64_t boundary_edges = 0;
    std::uint64_t non_manifold_edges = 0;
    std::uint64_t orientation_conflicts = 0;
    for (auto const& [key, edge] : edges)
    {
        (void)key;
        if (edge.count == 1)
            ++boundary_edges;
        else if (edge.count == 2 && edge.direction_balance != 0)
            ++orientation_conflicts;
        else if (edge.count != 2)
            ++non_manifold_edges;
    }

    return json{
        {"vertices", vertex_count},
        {"triangles", triangle_count},
        {"boundary_edges", boundary_edges},
        {"non_manifold_edges", non_manifold_edges},
        {"orientation_conflicts", orientation_conflicts},
        {"degenerate_triangles", degenerate_triangles},
        {"signed_volume", signed_volume},
        {"absolute_volume", std::abs(signed_volume)},
    };
}


// ---------------------------------------------------------------------------
// Per-run execution
// ---------------------------------------------------------------------------

static json execute_run(runner_utils::Config const& /*cfg*/, json const& run_req)
{
    json run_res;
    Timer total_timer;
    json ops_result = json::array();
    bool failed = false;

    try
    {
        auto const& ops = run_req.at("operations");
        auto const& request_semantics = run_req.at("request_semantics");
        if (!request_semantics.is_object())
            throw std::invalid_argument("request_semantics must be an object");
        run_res["request_semantics"] = request_semantics;
        std::string const out_dir = run_req.value("out_dir", std::string{});
        std::string const out_format = run_req.value("out_format", std::string{"obj"});

        // SSA storage: ssa[i] = result of op i.
        std::vector<std::unique_ptr<TfMesh>> ssa;
        ssa.reserve(ops.size());

        // Liveness: dead_slots[i] lists SSA entries safe to free after op i.
        auto const dead_slots = runner_utils::compute_dead_slots(ops);

        for (std::size_t i = 0; i < ops.size(); ++i)
        {
            auto const& op = ops[i];
            std::string const op_str = op.at("op").get<std::string>();
            json op_res;
            Timer op_total_timer;

            print_progress_op(i, ops);

            try
            {
                if (op_str == "load-mesh")
                {
                    std::string const path = op.at("path").get<std::string>();

                    // io phase — file → flat f64 verts + int indices
                    Timer io_timer;
                    auto [verts_f64, tris] = runner_mesh_helpers::loadFromFileIndexed(path);
                    double const io_ms = io_timer.elapsed_ms();

                    // import phase — f64→f32 cast + build TfMeshBuf
                    Timer import_timer;
                    TfMeshBuf polys = make_mesh_buf(verts_f64, tris);
                    double const import_ms = import_timer.elapsed_ms();

                    // disk write — not timed (skipped when no out_dir was requested)
                    std::string const file_path = out_dir + "/op_" + std::to_string(i) + "." + out_format;
                    if (!out_dir.empty())
                    {
                        std::vector<double> out_verts;
                        std::vector<int> out_tris;
                        extract_indexed(polys, out_verts, out_tris);
                        runner_mesh_helpers::saveToFileIndexed(file_path, out_verts, out_tris);
                    }

                    Timer preprocessing_timer;
                    auto cached_mesh = std::make_unique<TfMesh>(std::move(polys), true);
                    double const preprocessing_ms = preprocessing_timer.elapsed_ms();
                    ssa.push_back(std::move(cached_mesh));

                    op_res["status"] = "success";
                    op_res["debug_total_ms"] = op_total_timer.elapsed_ms();
                    op_res["io_ms"] = io_ms;
                    op_res["import_ms"] = import_ms;
                    op_res["preprocessing_ms"] = preprocessing_ms;
                    if (!out_dir.empty())
                        op_res["file"] = file_path;
                }
                else if (op_str == "boolean-union" || op_str == "boolean-intersection" || op_str == "boolean-difference")
                {
                    validate_op_boolean_binary(i, ops, "trueform runner");

                    auto const args = op.at("args").get<std::vector<int>>();

                    OpKind const kind = (op_str == "boolean-union")        ? OpKind::Union
                                      : (op_str == "boolean-intersection") ? OpKind::Intersection
                                                                           : OpKind::Difference;

                    TfMesh& lhs = *ssa[static_cast<std::size_t>(args[0])];
                    TfMesh& rhs = *ssa[static_cast<std::size_t>(args[1])];
                    lhs.ensure_cache();
                    rhs.ensure_cache();
                    auto lhs_cached = lhs.buffer.polygons()
                        | tf::tag(lhs.cache->face_membership)
                        | tf::tag(lhs.cache->manifold_edge_link)
                        | tf::tag(lhs.cache->tree);
                    auto rhs_cached = rhs.buffer.polygons()
                        | tf::tag(rhs.cache->face_membership)
                        | tf::tag(rhs.cache->manifold_edge_link)
                        | tf::tag(rhs.cache->tree);
                    auto const rhs_translation_delta = parse_rhs_translation_delta(op);

                    // Boolean phase — timed as operation_ms. A requested pose is applied lazily
                    // through Trueform's frame policy, preserving the cached RHS tree and vertices.
                    Timer op_timer;
                    TfMeshBuf result = [&]() -> TfMeshBuf {
                        if (rhs_translation_delta)
                        {
                            auto const& d = *rhs_translation_delta;
                            auto frame = tf::make_frame(tf::make_transformation_from_translation(
                                tf::vector<float, 3>{d[0], d[1], d[2]}));
                            // Trueform 0.9.17 returns (mesh, labels, ids); keep the mesh.
                            auto transformed = tf::make_boolean(
                                lhs_cached, rhs_cached | tf::tag(frame), to_tf_op(kind));
                            return std::move(std::get<0>(transformed));
                        }
                        auto fixed = tf::make_boolean(lhs_cached, rhs_cached, to_tf_op(kind));
                        return std::move(std::get<0>(fixed));
                    }();
                    double const operation_ms = op_timer.elapsed_ms();

                    // Export phase — timed as export_ms (conversion only).
                    Timer export_timer;
                    std::vector<double> out_verts;
                    std::vector<int> out_tris;
                    extract_indexed(result, out_verts, out_tris);
                    double const export_ms = export_timer.elapsed_ms();

                    // Geometry validation is deliberately outside operation_ms and export_ms.
                    Timer validation_timer;
                    json untimed_geometry = compute_untimed_geometry(out_verts, out_tris);
                    untimed_geometry["validation_ms"] = validation_timer.elapsed_ms();

                    // Disk write — not timed (skipped when no out_dir was requested).
                    std::string const file_path = out_dir + "/op_" + std::to_string(i) + "." + out_format;
                    if (!out_dir.empty())
                        runner_mesh_helpers::saveToFileIndexed(file_path, out_verts, out_tris);

                    ssa.push_back(std::make_unique<TfMesh>(std::move(result), false));

                    op_res["status"] = "success";
                    op_res["debug_total_ms"] = op_total_timer.elapsed_ms();
                    op_res["operation_ms"] = operation_ms;
                    op_res["export_ms"] = export_ms;
                    op_res["result_cache_hit"] = false;
                    op_res["untimed_geometry"] = std::move(untimed_geometry);
                    if (rhs_translation_delta)
                    {
                        op_res["rhs_translation_delta"] = *rhs_translation_delta;
                        op_res["transformation_mode"] = "trueform-lazy-tagged-frame-cached-tree";
                        op_res["input_vertex_rewrite"] = false;
                        op_res["tree_rebuild"] = false;
                    }
                    if (!out_dir.empty())
                        op_res["file"] = file_path;
                }
                else
                {
                    op_res["status"] = "unsupported";
                    op_res["debug_total_ms"] = 0.0;
                    op_res["error"] = "unknown op: " + op_str;
                    ssa.push_back(nullptr);
                    failed = true;
                }
            }
            catch (runner_utils::unsupported_op const& e)
            {
                op_res["status"] = "unsupported";
                op_res["debug_total_ms"] = 0.0;
                op_res["error"] = e.what();
                failed = true;
            }
            catch (std::exception const& e)
            {
                op_res["status"] = "crash";
                op_res["debug_total_ms"] = op_total_timer.elapsed_ms();
                op_res["error"] = e.what();
                failed = true;
            }
            catch (...)
            {
                op_res["status"] = "crash";
                op_res["debug_total_ms"] = op_total_timer.elapsed_ms();
                op_res["error"] = "unknown exception";
                failed = true;
            }

            ops_result.push_back(op_res);

            // Release SSA slots whose last use was this op — caps peak memory.
            for (std::size_t dead_slot : dead_slots[i])
                ssa[dead_slot].reset();

            if (failed)
                break; // fail-fast
        }

        run_res["status"] = failed ? "crash" : "success";
        run_res["engine_version"] = POLYDERA_TF_VERSION_STRING;
    }
    catch (std::exception const& e)
    {
        run_res["status"] = "crash";
        run_res["error"] = e.what();
    }
    catch (...)
    {
        run_res["status"] = "crash";
        run_res["error"] = "unknown exception";
    }

    run_res["duration_ms"] = total_timer.elapsed_ms();
    run_res["ops"] = ops_result;
    return run_res;
}


// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char** argv)
{
    runner_utils::Config const cfg = runner_utils::parse_args(argc, argv, "trueform_runner");
    return runner_utils::run_main_loop(cfg, execute_run);
}
