// Untimed native-capability probe. This is not a quality or speed certificate.
#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshDecimate.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {

MR::Mesh indexed_sheet(int face_count) {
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
  auto mesh = MR::Mesh::fromTriangles(std::move(vertices), faces, settings);
  if (skipped != 0 || mesh.topology.numValidFaces() != face_count)
    throw std::runtime_error("MeshLib did not retain every input face");
  return mesh;
}

struct EdgeAudit {
  int max_incidence = 0;
  int boundary_edges = 0;
  int nonmanifold_edges = 0;
  int orientation_conflicts = 0;
};

EdgeAudit edge_audit(const MR::Mesh& mesh) {
  std::map<std::pair<int, int>, std::pair<int, int>> counts;
  for (const auto face : mesh.topology.getValidFaces()) {
    const auto vertices = mesh.topology.getTriVerts(face);
    for (int corner = 0; corner < 3; ++corner) {
      const int a = int(vertices[corner]);
      const int b = int(vertices[(corner + 1) % 3]);
      auto& [incidence, direction] = counts[std::minmax(a, b)];
      ++incidence;
      direction += a < b ? 1 : -1;
    }
  }
  EdgeAudit audit;
  for (const auto& [edge, counts_for_edge] : counts) {
    (void)edge;
    const auto [incidence, direction] = counts_for_edge;
    audit.max_incidence = std::max(audit.max_incidence, incidence);
    audit.boundary_edges += incidence == 1;
    audit.nonmanifold_edges += incidence > 2;
    audit.orientation_conflicts += incidence == 2 && direction != 0;
  }
  return audit;
}

bool valid_output(const MR::Mesh& mesh) {
  for (const auto face : mesh.topology.getValidFaces()) {
    const auto vertices = mesh.topology.getTriVerts(face);
    for (const auto vertex : vertices) {
      const auto& point = mesh.points[vertex];
      if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
          !std::isfinite(point.z))
        return false;
    }
  }
  return true;
}

bool probe(std::string_view name, MR::Mesh mesh, int expected_faces,
           int expected_incidence) {
  const int source_faces = mesh.topology.numValidFaces();
  const auto source = edge_audit(mesh);
  MR::DecimateSettings settings;
  settings.strategy = MR::DecimateStrategy::ShortestEdgeFirst;
  settings.maxDeletedVertices = 1;
  settings.maxDeletedFaces = 2;
  const auto result = MR::decimateMesh(mesh, settings);
  const int output_faces = mesh.topology.numValidFaces();
  const auto output = edge_audit(mesh);
  const bool valid = source_faces == expected_faces &&
                     source.max_incidence == expected_incidence &&
                     (name != "closed-cube" ||
                      (source.boundary_edges == 0 && output.boundary_edges == 0 &&
                       output.nonmanifold_edges == 0 &&
                       output.orientation_conflicts == 0)) &&
                     (name == "closed-cube" || source.boundary_edges > 0) &&
                     result.facesDeleted == source_faces - output_faces &&
                     output_faces <= source_faces && valid_output(mesh);
  std::cout << "{\"case\":\"" << name << "\",\"source_faces\":"
            << source_faces << ",\"source_max_edge_incidence\":"
            << source.max_incidence << ",\"output_faces\":" << output_faces
            << ",\"faces_deleted\":" << result.facesDeleted
            << ",\"output_boundary_edges\":" << output.boundary_edges
            << ",\"output_nonmanifold_edges\":" << output.nonmanifold_edges
            << ",\"output_orientation_conflicts\":"
            << output.orientation_conflicts
            << ",\"valid\":" << (valid ? "true" : "false") << "}\n";
  return valid;
}

}  // namespace

int main() {
  std::cout << "pinned-meshlib-revision: " << MESHLIB_BENCH_REVISION << '\n';
  bool valid = true;
  valid &= probe("closed-cube",
                 MR::makeCube(MR::Vector3f::diagonal(2.0f),
                              MR::Vector3f::diagonal(-1.0f)),
                 12, 2);
  valid &= probe("open-two-face-sheet", indexed_sheet(2), 2, 2);
  valid &= probe("nonmanifold-three-face-edge", indexed_sheet(3), 3, 3);
  return valid ? 0 : 1;
}
