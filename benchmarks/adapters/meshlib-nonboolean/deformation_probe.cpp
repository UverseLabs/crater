// Correctness-only native harmonic-displacement probe. No timing claims.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRLaplacian.h>
#include <MRMesh/MRRingIterator.h>
#include <oneapi/tbb/global_control.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Reader {
  std::vector<std::uint8_t> bytes;
  std::size_t offset = 0;
  explicit Reader(const char* path) {
    const auto size = std::filesystem::file_size(path);
    if (size < 28 || size > 4 * 1024 * 1024) throw std::runtime_error("HDF1 size outside bounds");
    bytes.resize(static_cast<std::size_t>(size));
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)) ||
        stream.peek() != std::char_traits<char>::eof()) throw std::runtime_error("HDF1 changed while reading");
    if (word() != 0x31464448u) throw std::runtime_error("not HDF1");
  }
  std::uint32_t word() {
    if (offset + 4 > bytes.size()) throw std::runtime_error("truncated HDF1");
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) value |= std::uint32_t(bytes[offset++]) << (8 * i);
    return value;
  }
  float number() {
    const auto value = std::bit_cast<float>(word());
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite HDF1 channel");
    return value;
  }
  template <std::size_t Width> auto channel(std::size_t count) {
    std::vector<std::array<float, Width>> values(count);
    for (auto& value : values) for (auto& component : value) component = number();
    return values;
  }
};
struct Fixture {
  std::vector<std::array<float, 3>> points;
  std::vector<std::array<std::uint32_t, 3>> faces;
  std::vector<std::uint32_t> handle_ids;
  std::vector<std::array<float, 3>> targets;
  std::optional<std::vector<std::uint32_t>> free;
  std::optional<std::vector<std::array<float, 3>>> normals;
  std::optional<std::vector<std::array<float, 4>>> tangents, colors;
  std::optional<std::vector<std::array<float, 2>>> uv;
  std::optional<std::vector<std::uint32_t>> materials;
};
Fixture read_fixture(const char* path) {
  Reader read(path);
  const auto vertices = read.word(), faces = read.word(), handles = read.word();
  const auto free = read.word(), mask = read.word(), cells = read.word();
  if (vertices > 10'000 || faces > 20'000 || handles == 0 || handles > vertices || mask > 31 ||
      (free != UINT32_MAX && free > vertices) || (cells != 0 && cells != 8 && cells != 32))
    throw std::runtime_error("HDF1 resource or header bounds");
  Fixture source;
  source.points = read.channel<3>(vertices);
  source.faces.resize(faces);
  for (auto& face : source.faces) for (auto& id : face) {
    id = read.word();
    if (id >= vertices) throw std::runtime_error("invalid HDF1 face index");
  }
  std::vector<bool> taken(vertices, false);
  for (std::uint32_t i = 0; i < handles; ++i) {
    const auto id = read.word();
    if (id >= vertices || taken[id]) throw std::runtime_error("invalid or duplicate handle");
    taken[id] = true;
    source.handle_ids.push_back(id);
    source.targets.push_back({read.number(), read.number(), read.number()});
  }
  if (free != UINT32_MAX) {
    source.free.emplace();
    for (std::uint32_t i = 0; i < free; ++i) {
      const auto id = read.word();
      if (id >= vertices || taken[id]) throw std::runtime_error("invalid, duplicate or handle-overlapping free vertex");
      taken[id] = true;
      source.free->push_back(id);
    }
  }
  if (mask & 1) source.normals = read.channel<3>(vertices);
  if (mask & 2) source.tangents = read.channel<4>(vertices);
  if (mask & 4) source.uv = read.channel<2>(vertices);
  if (mask & 8) source.colors = read.channel<4>(vertices);
  if (mask & 16) {
    source.materials.emplace(faces);
    for (auto& material : *source.materials) material = read.word();
  }
  if (read.offset != read.bytes.size()) throw std::runtime_error("trailing HDF1 bytes");
  return source;
}
struct NotEquivalent : std::runtime_error { using std::runtime_error::runtime_error; };
MR::Mesh native_mesh(const Fixture& source, bool certify = true) {
  MR::VertCoords points;
  points.resize(source.points.size());
  for (std::size_t i = 0; i < source.points.size(); ++i) {
    const auto& p = source.points[i];
    points[MR::VertId(static_cast<int>(i))] = {p[0], p[1], p[2]};
  }
  MR::Triangulation faces;
  for (const auto& f : source.faces) faces.push_back({MR::VertId(int(f[0])), MR::VertId(int(f[1])), MR::VertId(int(f[2]))});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), faces, settings);
  // Unreferenced positions can remain in native points without a topology slot.
  // Compare the actual owned point buffer and source edge graph, not just the
  // referenced-vertex count, so a retained isolated point is not falsely lost.
  if (skipped || mesh.topology.numValidFaces() != int(source.faces.size()) ||
      mesh.points.size() != source.points.size())
    throw NotEquivalent("native import does not retain source vertices and facets");
  if (!certify) return mesh; // Timed outputs are independently audited outside the clock.
  for (std::size_t i = 0; i < source.points.size(); ++i) {
    const auto p = mesh.points[MR::VertId(int(i))];
    const auto& wanted = source.points[i];
    if (std::bit_cast<std::uint32_t>(p.x) != std::bit_cast<std::uint32_t>(wanted[0]) ||
        std::bit_cast<std::uint32_t>(p.y) != std::bit_cast<std::uint32_t>(wanted[1]) ||
        std::bit_cast<std::uint32_t>(p.z) != std::bit_cast<std::uint32_t>(wanted[2]))
      throw NotEquivalent("native import changed source coordinate bits");
  }
  for (std::size_t i = 0; i < source.faces.size(); ++i) {
    const auto actual = mesh.topology.getTriVerts(MR::FaceId(int(i)));
    const auto& wanted = source.faces[i];
    bool same = false;
    for (int shift = 0; shift < 3; ++shift) same |=
      int(actual[0]) == int(wanted[shift]) && int(actual[1]) == int(wanted[(shift + 1) % 3]) &&
      int(actual[2]) == int(wanted[(shift + 2) % 3]);
    if (!same) throw NotEquivalent("native import changed source face ID or winding");
  }
  std::vector<std::set<std::uint32_t>> wanted(source.points.size());
  for (const auto& f : source.faces) for (int i = 0; i < 3; ++i) {
    const auto a = f[i], b = f[(i + 1) % 3];
    if (a != b) { wanted[a].insert(b); wanted[b].insert(a); }
  }
  for (std::size_t i = 0; i < wanted.size(); ++i) {
    std::set<std::uint32_t> actual;
    for (const auto edge : MR::orgRing(mesh.topology, MR::VertId(int(i)))) {
      const auto destination = std::uint32_t(int(mesh.topology.dest(edge)));
      if (!actual.insert(destination).second) throw NotEquivalent("native graph contains repeated neighbor");
    }
    if (actual != wanted[i]) throw NotEquivalent("native graph changed distinct source edges");
  }
  return mesh;
}
template <typename T> void ids(const T& values) {
  std::cout << '[';
  bool first = true;
  for (const auto value : values) { if (!first) std::cout << ','; first = false; std::cout << value; }
  std::cout << ']';
}
template <std::size_t Width> void channel(const std::vector<std::array<float, Width>>& values) {
  std::cout << '[';
  bool first = true;
  for (const auto& value : values) {
    if (!first) std::cout << ',';
    first = false;
    std::array<std::uint32_t, Width> bits;
    for (std::size_t i = 0; i < Width; ++i) bits[i] = std::bit_cast<std::uint32_t>(value[i]);
    ids(bits);
  }
  std::cout << ']';
}
template <std::size_t Width> void optional_channel(const std::optional<std::vector<std::array<float, Width>>>& values) {
  if (values) channel(*values); else std::cout << "null";
}
void quoted(const char* message) {
  std::cout << '"';
  for (const unsigned char c : std::string(message)) {
    if (c == '"' || c == '\\') std::cout << '\\' << c;
    else if (c >= 32 && c < 127) std::cout << c;
    else std::cout << '?';
  }
  std::cout << '"';
}
struct OwnedResult {
  std::vector<std::array<float,3>> points;
  std::vector<std::array<std::uint32_t,3>> faces;
  std::optional<std::vector<std::array<float,3>>> normals;
  std::optional<std::vector<std::array<float,4>>> tangents, colors;
  std::optional<std::vector<std::array<float,2>>> uv;
  std::optional<std::vector<std::uint32_t>> materials;
  std::vector<std::uint32_t> handles, solved;
};
OwnedResult compute_fixture(const Fixture& source, bool certify = true) {
  auto mesh = native_mesh(source, certify);
  MR::VertCoords displacement;
  displacement.resize(source.points.size());
  for (auto& d : displacement) d = {};
  MR::VertBitSet free(source.points.size(), !source.free.has_value());
  if (source.free) for (auto id : *source.free) free.set(MR::VertId(int(id)));
  for (std::size_t i = 0; i < source.handle_ids.size(); ++i) {
    const auto id = source.handle_ids[i];
    free.set(MR::VertId(int(id)), false);
    auto& d = displacement[MR::VertId(int(id))];
    d = {float(double(source.targets[i][0]) - double(source.points[id][0])),
         float(double(source.targets[i][1]) - double(source.points[id][1])),
         float(double(source.targets[i][2]) - double(source.points[id][2]))};
    if (!std::isfinite(d.x) || !std::isfinite(d.y) || !std::isfinite(d.z))
      throw NotEquivalent("native f32 displacement cannot represent source-to-target delta");
  }
  // Zero-degree named positions are retained but cannot be solve variables.
  // Keep them at source (or their exact hard targets) outside factorization.
  free &= mesh.topology.getValidVerts();
  MR::MeshComponents::excludeFullySelectedComponents(mesh, free);
  if (MR::MeshComponents::hasFullySelectedComponent(mesh, free))
    throw std::runtime_error("native unanchored component exclusion failed");
  MR::Laplacian solve(mesh.topology, displacement);
  solve.init(free, MR::EdgeWeights::Unit, MR::VertexMass::Unit, MR::RememberShape::No);
  for (std::size_t i = 0; i < source.points.size(); ++i)
    if (!free.test(MR::VertId(int(i)))) solve.fixVertex(MR::VertId(int(i)), false);
  solve.applyToVector(displacement);
  auto output = source.points;
  std::vector<std::uint32_t> solved_ids;
  for (const auto id : free) {
    solved_ids.push_back(std::uint32_t(int(id)));
    const auto d = displacement[id];
    auto& p = output[std::size_t(int(id))];
    p = {float(double(p[0]) + double(d.x)), float(double(p[1]) + double(d.y)), float(double(p[2]) + double(d.z))};
    for (const auto coordinate : p) if (!std::isfinite(coordinate)) throw std::runtime_error("nonfinite native deformation output");
  }
  for (std::size_t i = 0; i < source.handle_ids.size(); ++i) output[source.handle_ids[i]] = source.targets[i];
  std::vector<std::array<std::uint32_t, 3>> output_faces;
  for (std::size_t i = 0; i < source.faces.size(); ++i) {
    const auto cycle = mesh.topology.getTriVerts(MR::FaceId(int(i)));
    std::array<std::uint32_t, 3> face{std::uint32_t(int(cycle[0])), std::uint32_t(int(cycle[1])), std::uint32_t(int(cycle[2]))};
    // Native readout may choose a different cyclic start, never a winding flip.
    for (int rotation = 0; rotation < 3 && face[0] != source.faces[i][0]; ++rotation) {
      const auto first = face[0]; face = {face[1], face[2], first};
    }
    if (face != source.faces[i]) throw std::runtime_error("native solve changed source indexed face");
    output_faces.push_back(face);
  }
  auto handles = source.handle_ids;
  std::sort(handles.begin(), handles.end());
  return {std::move(output), std::move(output_faces), source.normals, source.tangents,
    source.colors, source.uv, source.materials, std::move(handles), std::move(solved_ids)};
}
void emit_result(const OwnedResult& result) {
  std::cout << "{\"schema\":\"photonmesh-harmonic-probe-1\",\"library\":\"meshlib\",\"status\":\"ok\",\"vertices\":";
  channel(result.points);
  std::cout << ",\"triangles\":[";
  for (std::size_t i = 0; i < result.faces.size(); ++i) { if (i) std::cout << ','; ids(result.faces[i]); }
  std::cout << "],\"attributes\":{\"normals\":"; optional_channel(result.normals);
  std::cout << ",\"tangents\":"; optional_channel(result.tangents);
  std::cout << ",\"tex_coords_0\":"; optional_channel(result.uv);
  std::cout << ",\"colors_0\":"; optional_channel(result.colors);
  std::cout << "},\"materials\":";
  if (result.materials) ids(*result.materials); else std::cout << "null";
  std::cout << ",\"provenance\":{\"identity_vertex_map\":true,\"identity_triangle_map\":true,\"handle_vertices\":";
  ids(result.handles); std::cout << ",\"solved_free_vertices\":"; ids(result.solved);
  std::cout << "},\"native_face_readout\":\"source-cyclic-start\",\"scheduler\":\"native-default-uncapped\",\"native_revision\":";
  quoted(MESHLIB_BENCH_REVISION);
  std::cout << ",\"native_adapter_revision\":"; quoted(MESHLIB_BENCH_ADAPTER_REVISION);
  std::cout << ",\"reported_default_tbb_budget\":"
    << oneapi::tbb::global_control::active_value(oneapi::tbb::global_control::max_allowed_parallelism)
    << "}\n";
}
} // namespace
#ifndef PHOTONMESH_DEFORMATION_SCREEN
int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: meshlib_deformation_probe INPUT.hdf");
    emit_result(compute_fixture(read_fixture(argv[1])));
    return 0;
  } catch (const NotEquivalent& e) {
    std::cout << "{\"status\":\"not-equivalent\",\"reason\":"; quoted(e.what()); std::cout << "}\n";
    return 0;
  } catch (const std::exception& e) {
    std::cout << "{\"status\":\"error\",\"reason\":"; quoted(e.what()); std::cout << "}\n";
    return 1;
  }
}
#endif
