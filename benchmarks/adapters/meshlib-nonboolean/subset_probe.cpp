// Untimed native capability probe for the ordered compact face-subset contract.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMapOrHashMap.h>
#include <MRMesh/MRPartMapping.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Face = std::array<int, 3>;

struct Counts {
  int cases = 0;
  int builder_failures = 0;
  int clone_failures = 0;
  int geometry_or_winding_failures = 0;
  int order_failures = 0;
  int map_failures = 0;
  int exact = 0;
};

void probe(int permutation, int rotation, Counts& counts) {
  ++counts.cases;
  const std::array<Face, 8> reference{{
      {0, 1, 4}, {0, 4, 3}, {1, 2, 5}, {1, 5, 4},
      {3, 4, 7}, {3, 7, 6}, {4, 5, 8}, {4, 8, 7},
  }};
  MR::VertCoords vertices;
  vertices.resize(9);
  for (int id = 0; id < 9; ++id)
    vertices[MR::VertId(id)] = {float(id % 3), float(id / 3), 0.0f};
  MR::Triangulation triangles;
  std::vector<Face> ordered;
  for (int slot = 0; slot < 8; ++slot) {
    auto face = reference[permutation == 0 ? slot : 7 - slot];
    std::rotate(face.begin(), face.begin() + (slot + rotation) % 3, face.end());
    ordered.push_back(face);
    triangles.push_back({MR::VertId(face[0]), MR::VertId(face[1]),
                         MR::VertId(face[2])});
  }
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  const auto mesh = MR::Mesh::fromTriangles(std::move(vertices), triangles, settings);
  if (skipped || mesh.topology.numValidFaces() != 8) {
    ++counts.builder_failures;
    return;
  }
  MR::FaceBitSet mask(mesh.topology.faceSize());
  mask.set(MR::FaceId(0));
  mask.set(MR::FaceId(4));
  MR::FaceMapOrHashMap source_face_map, output_face_map;
  MR::VertMapOrHashMap source_vertex_map, output_vertex_map;
  MR::PartMapping map;
  map.src2tgtFaces = &source_face_map;
  map.src2tgtVerts = &source_vertex_map;
  map.tgt2srcFaces = &output_face_map;
  map.tgt2srcVerts = &output_vertex_map;
  const auto clone = mesh.cloneRegion(mask, false, map);
  if (clone.topology.numValidFaces() != 2 || clone.topology.numValidVerts() != 5) {
    ++counts.clone_failures;
    return;
  }
  std::vector<int> vertex_source;
  for (const auto vertex : clone.topology.getValidVerts()) {
    const auto& p = clone.points[vertex];
    if (std::bit_cast<std::uint32_t>(p.z) != 0 || p.x < 0 || p.x > 2 ||
        p.y < 0 || p.y > 2 || p.x != float(int(p.x)) ||
        p.y != float(int(p.y))) {
      ++counts.geometry_or_winding_failures;
      return;
    }
    vertex_source.push_back(int(p.y) * 3 + int(p.x));
  }
  std::vector<Face> actual;
  for (const auto face : clone.topology.getValidFaces()) {
    auto tri = clone.topology.getTriVerts(face);
    actual.push_back({vertex_source[std::size_t(int(tri[0]))],
                      vertex_source[std::size_t(int(tri[1]))],
                      vertex_source[std::size_t(int(tri[2]))]});
  }
  const std::vector<Face> expected{ordered[0], ordered[4]};
  for (int i = 0; i < 2; ++i) {
    auto rotated = actual[std::size_t(i)];
    if (std::find(rotated.begin(), rotated.end(), expected[std::size_t(i)][0]) ==
        rotated.end()) {
      ++counts.geometry_or_winding_failures;
      return;
    }
    std::rotate(rotated.begin(),
                std::find(rotated.begin(), rotated.end(), expected[std::size_t(i)][0]),
                rotated.end());
    if (rotated != expected[std::size_t(i)]) {
      ++counts.geometry_or_winding_failures;
      return;
    }
  }
  auto sorted_vertices = vertex_source;
  std::sort(sorted_vertices.begin(), sorted_vertices.end());
  if (actual != expected || vertex_source != sorted_vertices) {
    ++counts.order_failures;
    std::cerr << "permutation=" << permutation << " rotation=" << rotation
              << ": native output preserves faces cyclically, but not exact order\n";
    return;
  }
  bool correct_maps = true;
  for (int source = 0; source < 9; ++source) {
    const auto found = std::find(vertex_source.begin(), vertex_source.end(), source);
    const int expected_output = found == vertex_source.end() ? -1
        : int(found - vertex_source.begin());
    if (int(MR::getAt(source_vertex_map, MR::VertId(source))) != expected_output)
      correct_maps = false;
  }
  for (int output = 0; output < 5; ++output)
    if (int(MR::getAt(output_vertex_map, MR::VertId(output))) !=
        vertex_source[std::size_t(output)])
      correct_maps = false;
  for (int source = 0; source < 8; ++source) {
    const int expected_output = source == 0 ? 0 : source == 4 ? 1 : -1;
    if (int(MR::getAt(source_face_map, MR::FaceId(source))) != expected_output)
      correct_maps = false;
  }
  for (int output = 0; output < 2; ++output)
    if (int(MR::getAt(output_face_map, MR::FaceId(output))) != output * 4)
      correct_maps = false;
  if (!correct_maps) {
    ++counts.map_failures;
    std::cerr << "permutation=" << permutation << " rotation=" << rotation
              << ": native bidirectional maps differ from exact subset maps\n";
    return;
  }
  ++counts.exact;
}
}  // namespace

int main() {
  Counts counts;
  for (int permutation = 0; permutation < 2; ++permutation)
    for (int rotation = 0; rotation < 3; ++rotation)
      probe(permutation, rotation, counts);
  std::cout << "{\"schema\":\"boolcompute-subset-probe-1\",\"library\":\"meshlib\","
            << "\"library_revision\":\"" << MESHLIB_BENCH_REVISION << "\","
            << "\"adapter_revision\":\"" << MESHLIB_BENCH_ADAPTER_REVISION << "\","
            << "\"cases\":" << counts.cases
            << ",\"exact\":" << counts.exact
            << ",\"builder_failures\":" << counts.builder_failures
            << ",\"clone_failures\":" << counts.clone_failures
            << ",\"geometry_or_winding_failures\":"
            << counts.geometry_or_winding_failures
            << ",\"order_failures\":" << counts.order_failures
            << ",\"map_failures\":" << counts.map_failures
            << ",\"timed\":false}\n";
  return counts.exact == counts.cases ? 0 : 1;
}
