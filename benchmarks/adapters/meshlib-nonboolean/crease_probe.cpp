// Correctness-only capability probe for a restricted closed-manifold crease
// contract. This is not a performance row or a whole-feature comparison.
#include <MRMesh/MRMesh.h>
#include <oneapi/tbb/global_control.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc != 2 || (std::string_view(argv[1]) != "1" &&
                      std::string_view(argv[1]) != "64" &&
                      std::string_view(argv[1]) != "1024"))
      throw std::runtime_error("usage: meshlib_crease_probe 1|64|1024");
    const int cube_count = std::stoi(argv[1]);
    oneapi::tbb::global_control threads(
        oneapi::tbb::global_control::max_allowed_parallelism, 16);
    constexpr std::array<std::array<float, 3>, 8> source_points{{
        {{-1, -1, -1}}, {{1, -1, -1}}, {{1, 1, -1}}, {{-1, 1, -1}},
        {{-1, -1, 1}},  {{1, -1, 1}},  {{1, 1, 1}},  {{-1, 1, 1}},
    }};
    constexpr std::array<std::array<int, 3>, 12> source_faces{{
        {{0, 2, 1}}, {{0, 3, 2}}, {{4, 5, 6}}, {{4, 6, 7}},
        {{0, 1, 5}}, {{0, 5, 4}}, {{1, 2, 6}}, {{1, 6, 5}},
        {{2, 3, 7}}, {{2, 7, 6}}, {{3, 0, 4}}, {{3, 4, 7}},
    }};
    MR::VertCoords points;
    points.resize(source_points.size() * cube_count);
    MR::Triangulation faces;
    faces.reserve(source_faces.size() * cube_count);
    for (int cube = 0; cube < cube_count; ++cube) {
      const int base = cube * 8;
      for (std::size_t i = 0; i < source_points.size(); ++i)
        points[MR::VertId{base + static_cast<int>(i)}] = MR::Vector3f{
            source_points[i][0] + 4.0f * cube,
            source_points[i][1], source_points[i][2]};
      for (const auto &face : source_faces)
        faces.push_back({MR::VertId{base + face[0]},
                         MR::VertId{base + face[1]},
                         MR::VertId{base + face[2]}});
    }
    int skipped = 0;
    MR::MeshBuilder::BuildSettings settings;
    settings.skippedFaceCount = &skipped;
    auto mesh = MR::Mesh::fromTriangles(std::move(points), faces, settings);
    if (skipped || mesh.topology.numValidVerts() != cube_count * 8 ||
        mesh.topology.numValidFaces() != cube_count * 12 || !mesh.topology.isClosed())
      throw std::runtime_error("MeshLib did not retain the closed source cubes");
    for (int cube = 0; cube < cube_count; ++cube) {
      for (std::size_t i = 0; i < source_points.size(); ++i) {
        const auto point = mesh.points[MR::VertId{cube * 8 + static_cast<int>(i)}];
        if (point.x != source_points[i][0] + 4.0f * cube ||
            point.y != source_points[i][1] || point.z != source_points[i][2])
          throw std::runtime_error("MeshLib changed source vertex IDs/positions");
      }
    }
    constexpr float crease_angle = 0.5235987755982988f; // 30 degrees.
    const auto creases = mesh.findCreaseEdges(crease_angle);
    std::vector<std::array<std::uint32_t, 2>> edges;
    for (const auto ue : creases) {
      const MR::EdgeId edge = ue;
      const int a = int(mesh.topology.org(edge));
      const int b = int(mesh.topology.dest(edge));
      if (a < 0 || b < 0 || a >= cube_count * 8 || b >= cube_count * 8)
        throw std::runtime_error("crease edge lost source vertex identity");
      edges.push_back({static_cast<std::uint32_t>(std::min(a, b)),
                       static_cast<std::uint32_t>(std::max(a, b))});
    }
    std::sort(edges.begin(), edges.end());
    if (std::adjacent_find(edges.begin(), edges.end()) != edges.end())
      throw std::runtime_error("duplicate canonical crease edge");
    std::cout << "{\"schema\":\"photonmesh-crease-capability-probe-1\","
              << "\"library\":\"meshlib\",\"revision\":\""
              << MESHLIB_BENCH_REVISION << "\",\"cube_count\":" << cube_count
              << ",\"source_vertices\":" << cube_count * 8
              << ",\"source_faces\":" << cube_count * 12
              << ",\"skipped_faces\":" << skipped
              << ",\"threshold_radians\":" << crease_angle << ",\"edges\":[";
    for (std::size_t i = 0; i < edges.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << '[' << edges[i][0] << ',' << edges[i][1] << ']';
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
