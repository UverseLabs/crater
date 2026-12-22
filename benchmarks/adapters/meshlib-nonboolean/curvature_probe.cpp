// Narrow MeshLib capability probe: closed-mesh per-vertex Gaussian angle defect.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::uint32_t next_u32(const std::vector<char>& bytes, std::size_t& offset) {
  if (offset > bytes.size() || bytes.size() - offset < 4)
    throw std::runtime_error("truncated SFP1 input");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(bytes[offset++])) << shift;
  return value;
}

struct Fixture {
  MR::VertCoords points;
  MR::Triangulation triangles;
  std::uint32_t vertices = 0;
  std::uint32_t faces = 0;
};

Fixture read_fixture(const char* path) {
  if (std::filesystem::file_size(path) > 20ULL + 12ULL * 3'000'000ULL)
    throw std::runtime_error("SFP1 resource limit exceeded");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1 input");
  const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  if (bytes.size() < 20 || std::string_view(bytes.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 header");
  std::size_t offset = 4;
  Fixture fixture;
  fixture.vertices = next_u32(bytes, offset);
  fixture.faces = next_u32(bytes, offset);
  (void)next_u32(bytes, offset);
  (void)next_u32(bytes, offset);
  if (fixture.vertices < 3 || fixture.vertices > 1'000'000 ||
      fixture.faces == 0 || fixture.faces > 2'000'000 ||
      bytes.size() != 20ULL + 12ULL * (fixture.vertices + fixture.faces))
    throw std::runtime_error("SFP1 indexed mesh outside bounds");
  fixture.points.resize(fixture.vertices);
  for (std::uint32_t index = 0; index < fixture.vertices; ++index) {
    const MR::Vector3f point{
        std::bit_cast<float>(next_u32(bytes, offset)),
        std::bit_cast<float>(next_u32(bytes, offset)),
        std::bit_cast<float>(next_u32(bytes, offset))};
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
      throw std::runtime_error("nonfinite SFP1 coordinate");
    fixture.points[MR::VertId(static_cast<int>(index))] = point;
  }
  fixture.triangles.reserve(fixture.faces);
  for (std::uint32_t index = 0; index < fixture.faces; ++index) {
    const auto a = next_u32(bytes, offset);
    const auto b = next_u32(bytes, offset);
    const auto c = next_u32(bytes, offset);
    if (a >= fixture.vertices || b >= fixture.vertices || c >= fixture.vertices ||
        a == b || b == c || c == a)
      throw std::runtime_error("invalid SFP1 triangle");
    fixture.triangles.push_back({MR::VertId(static_cast<int>(a)),
                                 MR::VertId(static_cast<int>(b)),
                                 MR::VertId(static_cast<int>(c))});
  }
  return fixture;
}

void run(int argc, char** argv) {
  if (argc != 2 && argc != 3)
    throw std::runtime_error("usage: meshlib_curvature_probe INPUT.sfp [SAMPLES]");
  std::uint32_t samples = 0;
  if (argc == 3) {
    const std::string_view text(argv[2]);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string_view::npos)
      throw std::runtime_error("invalid sample count");
    const auto parsed = std::stoul(std::string(text));
    if (parsed == 0 || parsed > 10'000)
      throw std::runtime_error("samples outside 1..10000");
    samples = static_cast<std::uint32_t>(parsed);
  }
  auto fixture = read_fixture(argv[1]);
  const auto source_points = fixture.points;
  using Clock = std::chrono::steady_clock;
  const auto preparation_start = Clock::now();
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  const auto mesh = MR::Mesh::fromTriangles(std::move(fixture.points), fixture.triangles,
                                            settings);
  if (skipped != 0 || mesh.topology.numValidVerts() != fixture.vertices ||
      mesh.topology.numValidFaces() != fixture.faces)
    throw std::runtime_error("MeshLib changed indexed source topology");
  for (std::uint32_t index = 0; index < fixture.vertices; ++index) {
    const auto vertex = MR::VertId(static_cast<int>(index));
    if (!mesh.topology.hasVert(vertex) || mesh.points[vertex] != source_points[vertex])
      throw std::runtime_error("MeshLib changed source vertex IDs or coordinates");
  }
  const double preparation_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - preparation_start).count();
  const auto produce = [&]() {
    std::vector<float> result;
    result.reserve(fixture.vertices);
    for (std::uint32_t index = 0; index < fixture.vertices; ++index) {
      bool boundary = false;
      const float defect = mesh.discreteGaussianCurvature(
          MR::VertId(static_cast<int>(index)), &boundary);
      if (boundary || !std::isfinite(defect))
        throw std::runtime_error("undefined interior angle defect");
      result.push_back(defect);
    }
    return result;
  };
  const auto first_start = Clock::now();
  const auto defects = produce();
  const double one_shot_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - first_start).count();
  std::vector<double> warm_ms;
  warm_ms.reserve(samples);
  if (samples != 0) {
    for (std::uint32_t index = 0; index < samples + 20; ++index) {
      const auto start = Clock::now();
      const auto next = produce();
      const double elapsed =
          std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      if (next != defects)
        throw std::runtime_error("nondeterministic angle defects");
      if (index >= 20) warm_ms.push_back(elapsed);
    }
  }
  std::cout << std::setprecision(17)
            << "{\"schema\":\"photonmesh-angle-defect-probe-1\","
            << "\"library\":\"meshlib\",\"vertices\":" << fixture.vertices
            << ",\"triangles\":" << fixture.faces
            << ",\"preparation_ms\":" << preparation_ms
            << ",\"one_shot_ms\":" << one_shot_ms
            << ",\"samples\":" << samples
            << ",\"warmups\":" << (samples ? 20 : 0)
            << ",\"angle_defects\":[";
  for (std::uint32_t index = 0; index < fixture.vertices; ++index) {
    if (index != 0) std::cout << ',';
    std::cout << defects[index];
  }
  std::cout << "],\"warm_ms\":[";
  for (std::size_t index = 0; index < warm_ms.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << warm_ms[index];
  }
  std::cout << "]}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
