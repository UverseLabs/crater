// Untimed capability probe. It does not establish a performance comparison.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshCollide.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using Triangle = std::array<MR::Vector3f, 3>;

MR::Mesh triangle_mesh(const Triangle& triangle) {
  MR::VertCoords points;
  points.resize(3);
  for (int index = 0; index < 3; ++index)
    points[MR::VertId(index)] = triangle[static_cast<std::size_t>(index)];
  MR::Triangulation faces;
  faces.push_back({MR::VertId(0), MR::VertId(1), MR::VertId(2)});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), faces, settings);
  if (skipped != 0 || mesh.topology.numValidFaces() != 1 ||
      !mesh.topology.hasFace(MR::FaceId(0)))
    throw std::runtime_error("MeshLib did not preserve the one-face fixture");
  return mesh;
}

void check(std::string_view name, const Triangle& first, const Triangle& second,
           bool expected) {
  const auto a = triangle_mesh(first);
  const auto b = triangle_mesh(second);
  const auto pairs = MR::findCollidingTriangles(a, b);
  const bool valid_pair = pairs.size() == 1 && int(pairs[0].aFace) == 0 &&
                          int(pairs[0].bFace) == 0;
  if (!pairs.empty() && !valid_pair)
    throw std::runtime_error("MeshLib emitted unexpected source face IDs");
  const bool collides = !pairs.empty();
  std::cout << name << ": " << (collides ? "contact" : "none") << '\n';
  if (collides != expected)
    throw std::runtime_error("MeshLib collision capability differs from locked case");
}

void check_indexed_sheet(std::string_view name, int face_count) {
  const std::array<MR::Vector3f, 5> points{{
      {-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f},
      {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
      {0.0f, 0.0f, -1.0f}}};
  const std::array<std::array<int, 3>, 3> indices{{
      {0, 1, 2}, {1, 0, 3}, {0, 1, 4}}};
  MR::VertCoords vertices;
  vertices.resize(points.size());
  for (int index = 0; index < static_cast<int>(points.size()); ++index)
    vertices[MR::VertId(index)] = points[static_cast<std::size_t>(index)];
  MR::Triangulation faces;
  for (int index = 0; index < face_count; ++index) {
    const auto face = indices[static_cast<std::size_t>(index)];
    faces.push_back({MR::VertId(face[0]), MR::VertId(face[1]), MR::VertId(face[2])});
  }
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  const auto mesh = MR::Mesh::fromTriangles(std::move(vertices), faces, settings);
  if (skipped != 0 || mesh.topology.numValidFaces() != face_count)
    throw std::runtime_error("MeshLib did not preserve every indexed sheet face");
  for (int index = 0; index < face_count; ++index) {
    if (!mesh.topology.hasFace(MR::FaceId(index)))
      throw std::runtime_error("MeshLib changed an indexed sheet face ID");
  }
  const auto cutter = triangle_mesh(Triangle{{
      {0.2f, -0.7f, -1.0f}, {0.2f, -0.7f, 1.0f},
      {0.2f, 0.4f, 0.2f}}});
  const auto collisions = MR::findCollidingTriangles(mesh, cutter);
  std::vector<std::pair<int, int>> actual;
  for (const auto &pair : collisions)
    actual.emplace_back(int(pair.aFace), int(pair.bFace));
  std::sort(actual.begin(), actual.end());
  std::vector<std::pair<int, int>> expected;
  for (int index = 0; index < face_count; ++index)
    expected.emplace_back(index, 0);
  if (actual != expected)
    throw std::runtime_error("MeshLib indexed sheet contact pairs differ from oracle");
  std::cout << name << ": " << face_count << " source pairs preserved\n";
}
}  // namespace

int main() {
  std::cout << "pinned-meshlib-revision: " << MESHLIB_BENCH_REVISION << '\n';
  const Triangle base{{{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f},
                       {0.0f, 1.0f, 0.0f}}};
  check("transverse-interior", base,
        Triangle{{{0.0f, -0.5f, -1.0f}, {0.0f, -0.5f, 1.0f},
                  {0.0f, 0.5f, 0.5f}}}, true);
  check("separated", base,
        Triangle{{{3.0f, -0.5f, -1.0f}, {3.0f, -0.5f, 1.0f},
                  {3.0f, 0.5f, 0.5f}}}, false);
  check("coplanar-positive-area", base,
        Triangle{{{-0.8f, -1.0f, 0.0f}, {1.2f, -1.0f, 0.0f},
                  {0.2f, 1.0f, 0.0f}}}, false);
  check("coplanar-vertex-touch", base,
        Triangle{{{1.0f, -1.0f, 0.0f}, {2.0f, -1.0f, 0.0f},
                  {1.0f, 1.0f, 0.0f}}}, false);
  check_indexed_sheet("open-two-face", 2);
  check_indexed_sheet("non-manifold-three-face", 3);
}
