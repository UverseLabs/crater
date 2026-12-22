// Native closed-plane-section capability and timing probe. Not a matrix row
// until an independent geometry/topology oracle certifies output equivalence.
#include <MRMesh/MRExtractIsolines.h>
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
#include <vector>

namespace {
std::uint32_t read_u32(const std::vector<char>& data, std::size_t& offset) {
  if (offset > data.size() || data.size() - offset < 4)
    throw std::runtime_error("truncated SFP1");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(data[offset++])) << shift;
  return value;
}

MR::Mesh read_mesh(const char* path) {
  if (std::filesystem::file_size(path) > 20ULL + 12ULL * 3'000'000ULL)
    throw std::runtime_error("SFP1 resource limit exceeded");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot read SFP1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
  if (data.size() < 20 || std::string(data.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 header");
  std::size_t offset = 4;
  const auto vertex_count = read_u32(data, offset);
  const auto face_count = read_u32(data, offset);
  (void)read_u32(data, offset);
  (void)read_u32(data, offset);
  if (vertex_count < 3 || vertex_count > 1'000'000 || face_count == 0 ||
      face_count > 2'000'000 ||
      data.size() != 20ULL + 12ULL * vertex_count + 12ULL * face_count)
    throw std::runtime_error("SFP1 outside size limits");
  MR::VertCoords points;
  points.resize(vertex_count);
  for (std::uint32_t i = 0; i < vertex_count; ++i) {
    const MR::Vector3f point{std::bit_cast<float>(read_u32(data, offset)),
                             std::bit_cast<float>(read_u32(data, offset)),
                             std::bit_cast<float>(read_u32(data, offset))};
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
      throw std::runtime_error("nonfinite SFP1 vertex");
    points[MR::VertId(static_cast<int>(i))] = point;
  }
  MR::Triangulation faces;
  faces.reserve(face_count);
  for (std::uint32_t i = 0; i < face_count; ++i) {
    const auto a = read_u32(data, offset), b = read_u32(data, offset),
               c = read_u32(data, offset);
    if (a >= vertex_count || b >= vertex_count || c >= vertex_count ||
        a == b || b == c || a == c)
      throw std::runtime_error("invalid SFP1 triangle");
    faces.push_back({MR::VertId(static_cast<int>(a)), MR::VertId(static_cast<int>(b)),
                     MR::VertId(static_cast<int>(c))});
  }
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), faces, settings);
  if (skipped != 0 || mesh.topology.numValidVerts() != vertex_count ||
      mesh.topology.numValidFaces() != face_count)
    throw std::runtime_error("MeshLib changed SFP1 topology");
  (void)mesh.getAABBTree();
  return mesh;
}

using Loops = std::vector<std::vector<MR::Vector3f>>;
Loops coordinates(const MR::Mesh& mesh, const MR::PlaneSections& sections) {
  Loops loops;
  loops.reserve(sections.size());
  for (const auto& section : sections) {
    auto& loop = loops.emplace_back();
    loop.reserve(section.size());
    for (const auto& point : section) loop.push_back(mesh.edgePoint(point));
  }
  return loops;
}

bool same_coordinates(const Loops& a, const Loops& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].size() != b[i].size()) return false;
    for (std::size_t j = 0; j < a[i].size(); ++j) {
      const auto& p = a[i][j];
      const auto& q = b[i][j];
      if (p.x != q.x || p.y != q.y || p.z != q.z) return false;
    }
  }
  return true;
}

void run(int argc, char** argv) {
  if (argc < 2 || argc > 3)
    throw std::runtime_error("usage: meshlib_slicing_probe MESH.sfp [SAMPLES]");
  const std::size_t samples = argc == 3 ? std::stoul(argv[2]) : 0;
  if (samples > 10'000 || (argc == 3 && samples == 0))
    throw std::runtime_error("SAMPLES outside 1..10000");
  const auto mesh = read_mesh(argv[1]);
  constexpr float level = 0.125f;
  const auto produce = [&]() { return MR::extractXYPlaneSections(mesh, level); };
  const auto start = std::chrono::steady_clock::now();
  const auto first = produce();
  const double one_shot_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
          .count();
  const auto reference = coordinates(mesh, first);
  std::vector<double> warm_ms;
  warm_ms.reserve(samples);
  for (std::size_t i = 0; i < samples + (samples ? 20 : 0); ++i) {
    const auto tick = std::chrono::steady_clock::now();
    const auto result = produce();
    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tick)
            .count();
    if (!same_coordinates(reference, coordinates(mesh, result)))
      throw std::runtime_error("nondeterministic native section geometry");
    if (i >= 20) warm_ms.push_back(elapsed);
  }
  std::cout << std::setprecision(17)
            << "{\"schema\":\"photonmesh-slicing-probe-1\",\"library\":\"meshlib\","
            << "\"level\":" << level << ",\"one_shot_ms\":" << one_shot_ms
            << ",\"warm_ms\":[";
  for (std::size_t i = 0; i < warm_ms.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << warm_ms[i];
  }
  std::cout << "],\"paths\":[";
  for (std::size_t i = 0; i < reference.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << '[';
    for (std::size_t j = 0; j < reference[i].size(); ++j) {
      if (j) std::cout << ',';
      const auto& point = reference[i][j];
      std::cout << '[' << point.x << ',' << point.y << ',' << point.z << ']';
    }
    std::cout << ']';
  }
  std::cout << "]}" << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
