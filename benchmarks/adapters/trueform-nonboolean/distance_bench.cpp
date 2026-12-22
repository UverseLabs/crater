// Development screen: Trueform's point-to-mesh queries over the workloads of
// distance-map-gpu-screen and fidelity-gpu-screen. Trueform has no
// distance-grid or Hausdorff API; its native per-point queries are composed
// here in a TBB-parallel loop. Not certified evidence.
//
// trueform_distance_bench MODE INPUT.sfp DIM COPIES SAMPLES OUTPUT.f32
//
// MODE:
// - `grid-unsigned`: tf::neighbor_search on a prepared AABB tree for every
//   grid point, then the square root (the GPU Unsigned map contract);
// - `grid-signed`: tf::signed_distance (closest point plus Baerentzen-Aanaes
//   pseudonormal sign; tree, face membership and manifold edge links
//   prepared), the nearest Trueform counterpart of the closest-facet
//   OrientedSheet sign;
// - `fidelity`: directed sampled fidelity from the mesh to its copy scaled by
//   (1.05, 1.05, 1.15) and shifted by 0.1 in X (the fidelity screen pair),
//   one area-weighted sample per source triangle (its centroid, the CPU's
//   n = 1 stratum): tf::neighbor_search per sample, then Chamfer mean / RMS
//   and the maximum distance (sampled Hausdorff lower bound) reduced in f64.
//   DIM is ignored.
//
// The grid spans the mesh bounds padded by 10% of their diagonal on every
// side, DIM samples per axis, X fastest (the meshlib_distance_grid_bench
// domain). COPIES independently prepared meshes are evaluated per timed call;
// each call ends with owned f32 distances (or the f64 totals) on the CPU.
// TBB is limited to 16 threads, PhotonMesh's CPU budget.
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/spatial/aabb_tree.hpp>
#include <trueform/spatial/neighbor_search.hpp>
#include <trueform/spatial/policy/tree.hpp>
#include <trueform/spatial/signed_distance.hpp>
#include <trueform/spatial/tree_config.hpp>
#include <trueform/topology/face_membership.hpp>
#include <trueform/topology/manifold_edge_link.hpp>
#include <trueform/topology/policy/face_membership.hpp>
#include <trueform/topology/policy/manifold_edge_link.hpp>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/parallel_reduce.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using mesh_type = tf::polygons_buffer<int, float, 3, 3>;

std::uint32_t read_u32(const std::vector<char>& data, std::size_t& cursor) {
  if (cursor > data.size() || data.size() - cursor < 4) throw std::runtime_error("truncated SFP1");
  std::uint32_t result = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    result |= std::uint32_t(static_cast<unsigned char>(data[cursor++])) << shift;
  return result;
}

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = static_cast<std::size_t>(std::ceil(values.size() * q));
  return values[index == 0 ? 0 : index - 1];
}

struct prepared {
  mesh_type mesh;
  tf::aabb_tree<int, float, 3> tree;
  tf::face_membership<int> membership;
  tf::manifold_edge_link<int, 3> links;
};

struct totals {
  double weighted_distance = 0, weighted_square = 0, weight = 0, maximum = 0;
};

void run(int argc, char** argv) {
  if (argc != 7)
    throw std::runtime_error(
        "usage: trueform_distance_bench grid-unsigned|grid-signed|fidelity INPUT.sfp DIM COPIES SAMPLES OUTPUT.f32");
  const std::string mode = argv[1];
  const bool fidelity = mode == "fidelity";
  const bool signed_grid = mode == "grid-signed";
  if (!fidelity && !signed_grid && mode != "grid-unsigned") throw std::runtime_error("unknown MODE");
  const int dim = std::stoi(argv[3]);
  const int copies = std::stoi(argv[4]);
  const int samples = std::stoi(argv[5]);
  if (dim < 2 || dim > 512 || copies < 1 || copies > 64 || samples < 1 || samples > 10000)
    throw std::runtime_error("arguments outside bounds");
  std::ifstream input(argv[2], std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (data.size() < 20 || std::string_view(data.data(), 4) != "SFP1") throw std::runtime_error("bad SFP1");
  std::size_t cursor = 4;
  const auto vertices = read_u32(data, cursor);
  const auto faces = read_u32(data, cursor);
  (void)read_u32(data, cursor);
  (void)read_u32(data, cursor);
  if (data.size() != 20ULL + 12ULL * vertices + 12ULL * faces) throw std::runtime_error("bad SFP1 size");
  oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);

  std::vector<std::array<float, 3>> points(vertices);
  std::array<float, 3> low{FLT_MAX, FLT_MAX, FLT_MAX}, high{-FLT_MAX, -FLT_MAX, -FLT_MAX};
  for (std::uint32_t v = 0; v < vertices; ++v)
    for (int axis = 0; axis < 3; ++axis) {
      const std::uint32_t bits = read_u32(data, cursor);
      float value;
      std::memcpy(&value, &bits, 4);
      points[v][axis] = value;
      low[axis] = std::min(low[axis], value);
      high[axis] = std::max(high[axis], value);
    }
  std::vector<std::array<int, 3>> triangles(faces);
  for (std::uint32_t f = 0; f < faces; ++f)
    for (int corner = 0; corner < 3; ++corner) triangles[f][corner] = int(read_u32(data, cursor));

  // Queries: grid points, or the source centroids with their area weights.
  std::vector<tf::point<float, 3>> queries;
  std::vector<double> weights;
  if (fidelity) {
    queries.reserve(faces);
    weights.reserve(faces);
    double total = 0;
    for (const auto& t : triangles) {
      std::array<double, 3> a, b, c;
      for (int axis = 0; axis < 3; ++axis) {
        a[axis] = points[t[0]][axis];
        b[axis] = points[t[1]][axis];
        c[axis] = points[t[2]][axis];
      }
      const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      const double w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
      const double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
      const double area = 0.5 * std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
      weights.push_back(area);
      total += area;
      tf::point<float, 3> p;
      for (int axis = 0; axis < 3; ++axis) p[axis] = float((a[axis] + b[axis] + c[axis]) / 3.0);
      queries.push_back(p);
    }
    for (auto& weight : weights) weight /= total;
  } else {
    double diagonal = 0;
    for (int axis = 0; axis < 3; ++axis)
      diagonal += double(high[axis] - low[axis]) * double(high[axis] - low[axis]);
    diagonal = std::sqrt(diagonal);
    const double padding = 0.1 * diagonal;
    queries.reserve(std::size_t(dim) * dim * dim);
    for (int z = 0; z < dim; ++z)
      for (int y = 0; y < dim; ++y)
        for (int x = 0; x < dim; ++x) {
          const int index[3] = {x, y, z};
          tf::point<float, 3> p;
          for (int axis = 0; axis < 3; ++axis) {
            const double minimum = double(low[axis]) - padding, maximum = double(high[axis]) + padding;
            p[axis] = float(minimum + (maximum - minimum) * index[axis] / (dim - 1));
          }
          queries.push_back(p);
        }
  }

  using Clock = std::chrono::steady_clock;
  std::vector<std::unique_ptr<prepared>> meshes;
  const auto prepare_start = Clock::now();
  for (int copy = 0; copy < copies; ++copy) {
    auto entry = std::make_unique<prepared>();
    auto& mesh = entry->mesh;
    mesh.points_buffer().allocate(vertices);
    mesh.faces_buffer().allocate(faces);
    for (std::uint32_t v = 0; v < vertices; ++v) {
      auto p = points[v];
      if (fidelity) {
        // The screen's target, in f32 as on the Rust side.
        p = {p[0] * 1.05f + 0.1f, p[1] * 1.05f, p[2] * 1.15f};
      }
      for (int axis = 0; axis < 3; ++axis) mesh.points_buffer()[v][axis] = p[axis];
    }
    for (std::uint32_t f = 0; f < faces; ++f)
      for (int corner = 0; corner < 3; ++corner) mesh.faces_buffer()[f][corner] = triangles[f][corner];
    entry->tree.build(mesh.polygons(), tf::config_tree(4, 4));
    if (signed_grid) {
      entry->membership.build(mesh.polygons());
      entry->links.build(mesh.polygons().faces(), entry->membership);
    }
    meshes.push_back(std::move(entry));
  }
  const double prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - prepare_start).count();

  std::vector<std::vector<float>> outputs(copies);
  std::vector<totals> results(copies);
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy) {
      auto& entry = *meshes[copy];
      if (fidelity) {
        const auto form = entry.mesh.polygons() | tf::tag(entry.tree);
        results[copy] = oneapi::tbb::parallel_reduce(
            oneapi::tbb::blocked_range<std::size_t>(0, queries.size(), 1024), totals{},
            [&](const oneapi::tbb::blocked_range<std::size_t>& range, totals sum) {
              for (std::size_t i = range.begin(); i != range.end(); ++i) {
                const auto hit = tf::neighbor_search(form, queries[i]);
                const double d = std::sqrt(double(hit.metric()));
                sum.weighted_distance += weights[i] * d;
                sum.weighted_square += weights[i] * d * d;
                sum.weight += weights[i];
                sum.maximum = std::max(sum.maximum, d);
              }
              return sum;
            },
            [](totals a, const totals& b) {
              a.weighted_distance += b.weighted_distance;
              a.weighted_square += b.weighted_square;
              a.weight += b.weight;
              a.maximum = std::max(a.maximum, b.maximum);
              return a;
            });
        continue;
      }
      std::vector<float> values(queries.size());
      if (signed_grid) {
        const auto form = entry.mesh.polygons() | tf::tag(entry.tree) | tf::tag(entry.membership) |
                          tf::tag(entry.links);
        oneapi::tbb::parallel_for(std::size_t{0}, queries.size(), [&](std::size_t i) {
          values[i] = float(tf::signed_distance(form, queries[i]));
        });
      } else {
        const auto form = entry.mesh.polygons() | tf::tag(entry.tree);
        oneapi::tbb::parallel_for(std::size_t{0}, queries.size(), [&](std::size_t i) {
          values[i] = std::sqrt(float(tf::neighbor_search(form, queries[i]).metric()));
        });
      }
      outputs[copy] = std::move(values);
    }
  };
  auto start = Clock::now();
  produce();
  const double one_shot_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  // Warmup: at least 3 calls and 500 ms.
  const auto warm_start = Clock::now();
  for (int i = 0; i < 3 || Clock::now() - warm_start < std::chrono::milliseconds(500); ++i) produce();
  std::vector<double> times;
  for (int i = 0; i < samples; ++i) {
    start = Clock::now();
    produce();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  if (std::filesystem::exists(argv[6])) throw std::runtime_error("refusing to overwrite output");
  std::ofstream out(argv[6], std::ios::binary);
  if (!fidelity)
    out.write(reinterpret_cast<const char*>(outputs[0].data()), std::streamsize(outputs[0].size() * 4));
  const auto& r = results[0];
  std::cout << std::setprecision(12) << "{\"schema\":\"photonmesh-trueform-distance-1\",\"library\":\"trueform\","
            << "\"mode\":\"" << mode << "\",\"api\":\""
            << (signed_grid ? "tf::signed_distance" : "tf::neighbor_search") << "\",\"vertices\":" << vertices
            << ",\"faces\":" << faces << ",\"dim\":" << (fidelity ? 0 : dim) << ",\"queries\":" << queries.size()
            << ",\"copies\":" << copies << ",\"samples\":" << samples << ",\"prepare_ms\":" << prepare_ms
            << ",\"one_shot_ms\":" << one_shot_ms << ",\"median_ms\":" << quantile(times, 0.5)
            << ",\"p95_ms\":" << quantile(times, 0.95) << ",\"p99_ms\":" << quantile(times, 0.99);
  if (fidelity)
    std::cout << ",\"chamfer_mean\":" << r.weighted_distance / r.weight
              << ",\"chamfer_rms\":" << std::sqrt(r.weighted_square / r.weight)
              << ",\"hausdorff_lower_bound\":" << r.maximum;
  std::cout << ",\"trueform_version\":\"" << TF_BENCH_TRUEFORM_VERSION << "\",\"trueform_revision\":\""
            << TF_BENCH_TRUEFORM_REVISION << "\"}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
