// Fresh-from-indexed-triangles development screen. No matrix row is emitted.
#include <MRMesh/MRMesh.h>
#include <oneapi/tbb/global_control.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::array<std::array<float, 3>, 8> cube_points{{
    {{-1, -1, -1}}, {{1, -1, -1}}, {{1, 1, -1}}, {{-1, 1, -1}},
    {{-1, -1, 1}}, {{1, -1, 1}}, {{1, 1, 1}}, {{-1, 1, 1}},
}};
constexpr std::array<std::array<int, 3>, 12> cube_faces{{
    {{0, 2, 1}}, {{0, 3, 2}}, {{4, 5, 6}}, {{4, 6, 7}},
    {{0, 1, 5}}, {{0, 5, 4}}, {{1, 2, 6}}, {{1, 6, 5}},
    {{2, 3, 7}}, {{2, 7, 6}}, {{3, 0, 4}}, {{3, 4, 7}},
}};
constexpr std::array<std::array<int, 2>, 12> cube_creases{{
    {{0, 1}}, {{0, 3}}, {{0, 4}}, {{1, 2}}, {{1, 5}}, {{2, 3}},
    {{2, 6}}, {{3, 7}}, {{4, 5}}, {{4, 7}}, {{5, 6}}, {{6, 7}},
}};

struct Fixture {
  MR::VertCoords points;
  MR::Triangulation faces;
  std::vector<std::array<std::uint32_t, 2>> expected;
};

Fixture fixture(int cubes) {
  Fixture result;
  result.points.resize(8 * cubes);
  result.faces.reserve(12 * cubes);
  result.expected.reserve(12 * cubes);
  for (int cube = 0; cube < cubes; ++cube) {
    const int base = cube * 8;
    for (int i = 0; i < 8; ++i)
      result.points[MR::VertId{base + i}] = MR::Vector3f{
          cube_points[i][0] + 4.0f * cube, cube_points[i][1], cube_points[i][2]};
    for (const auto &face : cube_faces)
      result.faces.push_back({MR::VertId{base + face[0]},
                              MR::VertId{base + face[1]},
                              MR::VertId{base + face[2]}});
    for (const auto &edge : cube_creases)
      result.expected.push_back({std::uint32_t(base + edge[0]),
                                 std::uint32_t(base + edge[1])});
  }
  return result;
}

double measure(const Fixture &fixture, int cubes,
               std::vector<std::array<std::uint32_t, 2>> *capture = nullptr) {
  std::vector<std::array<std::uint32_t, 2>> edges;
  bool topology_valid = false;
  const auto start = Clock::now();
  {
    int skipped = 0;
    MR::MeshBuilder::BuildSettings settings;
    settings.skippedFaceCount = &skipped;
    auto mesh = MR::Mesh::fromTriangles(fixture.points, fixture.faces, settings);
    topology_valid = skipped == 0 && mesh.topology.numValidVerts() == 8 * cubes &&
        mesh.topology.numValidFaces() == 12 * cubes && mesh.topology.isClosed();
    constexpr float threshold = 0.5235987755982988f;
    const auto creases = mesh.findCreaseEdges(threshold);
    edges.reserve(12 * cubes);
    for (const auto ue : creases) {
      const MR::EdgeId edge = ue;
      const int a = int(mesh.topology.org(edge));
      const int b = int(mesh.topology.dest(edge));
      if (a < 0 || b < 0 || a >= 8 * cubes || b >= 8 * cubes)
        throw std::runtime_error("MeshLib crease lost source vertex identity");
      edges.push_back({std::uint32_t(std::min(a, b)),
                       std::uint32_t(std::max(a, b))});
    }
    std::sort(edges.begin(), edges.end());
  }
  const double elapsed =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  if (!topology_valid || edges != fixture.expected)
    throw std::runtime_error("MeshLib crease result differs from independent cube-edge oracle");
  if (capture)
    *capture = std::move(edges);
  return elapsed;
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3 || (std::string_view(argv[1]) != "1" &&
                      std::string_view(argv[1]) != "64" &&
                      std::string_view(argv[1]) != "1024"))
      throw std::runtime_error("usage: meshlib_crease_bench 1|64|1024 SAMPLES");
    const int cubes = std::stoi(argv[1]);
    const int samples = std::stoi(argv[2]);
    if (samples < 1 || samples > 10000)
      throw std::runtime_error("samples must be 1..10000");
    oneapi::tbb::global_control threads(
        oneapi::tbb::global_control::max_allowed_parallelism, 16);
    const auto input = fixture(cubes);
    std::vector<std::array<std::uint32_t, 2>> captured_output_edges;
    const double one_shot = measure(input, cubes, &captured_output_edges);
    for (int i = 0; i < 20; ++i) measure(input, cubes);
    std::vector<double> warm;
    warm.reserve(samples);
    for (int i = 0; i < samples; ++i) warm.push_back(measure(input, cubes));
    std::cout << std::setprecision(12)
              << "{\"schema\":\"photonmesh-crease-screen-2\","
              << "\"evidence_status\":\"development-not-certified\","
              << "\"library\":\"meshlib\",\"library_revision\":\""
              << MESHLIB_BENCH_REVISION << "\",\"adapter_revision\":\""
              << MESHLIB_BENCH_ADAPTER_REVISION << "\",\"build_configuration\":\""
              << MESHLIB_BENCH_BUILD_CONFIGURATION << "\",\"build_flags\":\""
              << MESHLIB_BENCH_BUILD_FLAGS << "\",\"cubes\":" << cubes
              << ",\"source_vertices\":" << 8 * cubes
              << ",\"source_faces\":" << 12 * cubes
              << ",\"crease_edges\":" << input.expected.size()
              << ",\"captured_input_vertices\":[";
    for (int i = 0; i < cubes * 8; ++i) {
      if (i) std::cout << ',';
      const auto point = input.points[MR::VertId{i}];
      std::cout << '[' << point.x << ',' << point.y << ',' << point.z << ']';
    }
    std::cout << "],\"captured_input_triangles\":[";
    for (std::size_t i = 0; i < input.faces.size(); ++i) {
      if (i) std::cout << ',';
      const auto face = input.faces[MR::FaceId{static_cast<int>(i)}];
      std::cout << '[' << int(face[0]) << ',' << int(face[1]) << ','
                << int(face[2]) << ']';
    }
    std::cout << "],\"captured_output_edges\":[";
    for (std::size_t i = 0; i < captured_output_edges.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << '[' << captured_output_edges[i][0] << ','
                << captured_output_edges[i][1] << ']';
    }
    std::cout << ']'
              << ",\"samples\":" << samples << ",\"warmup\":20,"
              << "\"outputs_checked\":" << samples + 21
              << ",\"one_shot_ms\":" << one_shot << ",\"warm_ms\":[";
    for (std::size_t i = 0; i < warm.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << warm[i];
    }
    std::cout << "],\"timed_scope\":\"fresh mesh construction, native crease detection, canonical crease projection\"}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
