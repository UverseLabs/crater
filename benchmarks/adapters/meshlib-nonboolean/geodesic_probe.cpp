// Untimed native shortest-edge-path capability probe, not benchmark evidence.
#include <MRMesh/MREdgePaths.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

struct Case {
  std::string_view name;
  std::vector<MR::Vector3f> points;
  std::vector<std::array<int, 3>> triangles;
  int source;
  int target;
  double expected_distance;
};

void run(const Case& input) {
  MR::VertCoords points;
  points.resize(input.points.size());
  for (std::size_t index = 0; index < input.points.size(); ++index)
    points[MR::VertId(static_cast<int>(index))] = input.points[index];
  MR::Triangulation triangles;
  for (const auto& face : input.triangles)
    triangles.push_back({MR::VertId(face[0]), MR::VertId(face[1]), MR::VertId(face[2])});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  const auto mesh = MR::Mesh::fromTriangles(std::move(points), triangles, settings);
  if (skipped != 0 || mesh.topology.numValidFaces() != static_cast<int>(triangles.size()) ||
      mesh.topology.numValidVerts() != static_cast<int>(input.points.size()))
    throw std::runtime_error("native builder did not retain every indexed input element");

  const auto source = MR::VertId(input.source);
  const auto target = MR::VertId(input.target);
  const auto path = MR::buildShortestPath(mesh, source, target);
  if (path.empty() || mesh.topology.org(path.front()) != source ||
      mesh.topology.dest(path.back()) != target || !MR::isEdgePath(mesh.topology, path))
    throw std::runtime_error("native edge path is missing or disconnected");
  const double length = MR::calcPathLength(path, mesh);
  if (!std::isfinite(length) || std::abs(length - input.expected_distance) > 1.0e-5)
    throw std::runtime_error("native shortest path differs from the analytic edge distance");
  std::cout << "{\"case\":\"" << input.name << "\",\"source_faces\":"
            << mesh.topology.numValidFaces() << ",\"source_vertices\":"
            << mesh.topology.numValidVerts() << ",\"path_edges\":" << path.size()
            << ",\"distance\":" << std::setprecision(17) << length << "}\n";
}

}  // namespace

int main() {
  try {
    run({"closed-tetra", {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
         {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}}, 0, 3, 1.0});
    run({"open-square", {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
         {{0, 1, 2}, {0, 2, 3}}, 0, 2, std::sqrt(2.0)});
    run({"nonmanifold-junction", {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -1}},
         {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}}, 2, 4, 2.0});
  } catch (const std::exception& error) {
    std::cerr << "meshlib geodesic capability probe: " << error.what() << '\n';
    return 1;
  }
}
