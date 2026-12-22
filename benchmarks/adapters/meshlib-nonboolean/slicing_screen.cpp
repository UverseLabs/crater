// Development screen (not a matrix row): native MeshLib XY-plane sections of
// COPIES copies of one SFP1 mesh, timed per call over all copies.
//
//   meshlib_slicing_screen MESH.sfp COPIES SAMPLES LEVEL MODE
//
// MODE `aabb` uses MeshLib's default AABB-tree path (the tree is built
// before timing, MeshLib's prepared state); `scan` passes UseAABBTree::No.
// One-hit is the first timed call; then a warmup of at least 3 calls and
// 500 ms, then SAMPLES timed calls. Prints one JSON object.
#include <MRMesh/MRExtractIsolines.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>

#include <algorithm>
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
std::uint32_t read_u32(const std::vector<char>& data, std::size_t& offset) {
  if (offset > data.size() || data.size() - offset < 4)
    throw std::runtime_error("truncated SFP1");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(data[offset++])) << shift;
  return value;
}

struct Fixture {
  MR::VertCoords points;
  MR::Triangulation faces;
};

Fixture read_fixture(const char* path) {
  if (std::filesystem::file_size(path) > 20ULL + 12ULL * 8'000'000ULL)
    throw std::runtime_error("SFP1 resource limit exceeded");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot read SFP1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
  if (data.size() < 20 || std::string_view(data.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 header");
  std::size_t offset = 4;
  const auto vertex_count = read_u32(data, offset);
  const auto face_count = read_u32(data, offset);
  (void)read_u32(data, offset);
  (void)read_u32(data, offset);
  if (vertex_count < 3 || vertex_count > 3'000'000 || face_count == 0 ||
      face_count > 6'000'000 ||
      data.size() != 20ULL + 12ULL * vertex_count + 12ULL * face_count)
    throw std::runtime_error("SFP1 outside size limits");
  Fixture fixture;
  fixture.points.resize(vertex_count);
  for (std::uint32_t i = 0; i < vertex_count; ++i) {
    const MR::Vector3f point{std::bit_cast<float>(read_u32(data, offset)),
                             std::bit_cast<float>(read_u32(data, offset)),
                             std::bit_cast<float>(read_u32(data, offset))};
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
      throw std::runtime_error("nonfinite SFP1 vertex");
    fixture.points[MR::VertId(static_cast<int>(i))] = point;
  }
  fixture.faces.reserve(face_count);
  for (std::uint32_t i = 0; i < face_count; ++i) {
    const auto a = read_u32(data, offset), b = read_u32(data, offset),
               c = read_u32(data, offset);
    if (a >= vertex_count || b >= vertex_count || c >= vertex_count || a == b ||
        b == c || a == c)
      throw std::runtime_error("invalid SFP1 triangle");
    fixture.faces.push_back({MR::VertId(static_cast<int>(a)),
                             MR::VertId(static_cast<int>(b)),
                             MR::VertId(static_cast<int>(c))});
  }
  return fixture;
}

void run(int argc, char** argv) {
  if (argc != 6)
    throw std::runtime_error(
        "usage: meshlib_slicing_screen MESH.sfp COPIES SAMPLES LEVEL aabb|scan");
  const int copies = std::stoi(argv[2]);
  const int samples = std::stoi(argv[3]);
  const float level = std::stof(argv[4]);
  const std::string mode = argv[5];
  if (copies < 1 || copies > 64 || samples < 1 || samples > 100'000 ||
      (mode != "aabb" && mode != "scan"))
    throw std::runtime_error("arguments outside bounds");
  const auto tree = mode == "aabb" ? MR::UseAABBTree::Yes : MR::UseAABBTree::No;
  const auto fixture = read_fixture(argv[1]);
  std::vector<MR::Mesh> meshes;
  meshes.reserve(copies);
  for (int copy = 0; copy < copies; ++copy) {
    int skipped = 0;
    MR::MeshBuilder::BuildSettings settings;
    settings.skippedFaceCount = &skipped;
    meshes.push_back(MR::Mesh::fromTriangles(MR::VertCoords(fixture.points),
                                             fixture.faces, settings));
    if (skipped != 0) throw std::runtime_error("MeshLib skipped faces");
    if (tree == MR::UseAABBTree::Yes) (void)meshes.back().getAABBTree();
  }
  std::vector<MR::PlaneSections> outputs(copies);
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy)
      outputs[copy] = MR::extractXYPlaneSections(meshes[copy], level, tree);
  };
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  produce();
  const double one_shot_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  std::size_t loops = 0, points = 0;
  for (const auto& section : outputs[0]) {
    ++loops;
    points += section.size();
  }
  const auto warm_start = Clock::now();
  for (int i = 0; i < 3 || Clock::now() - warm_start < std::chrono::milliseconds(500); ++i)
    produce();
  std::vector<double> times;
  times.reserve(samples);
  for (int i = 0; i < samples; ++i) {
    start = Clock::now();
    produce();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::vector<double> ordered = times;
  std::sort(ordered.begin(), ordered.end());
  const auto quantile = [&](double q) {
    std::size_t rank = static_cast<std::size_t>(std::ceil(ordered.size() * q));
    return ordered[rank == 0 ? 0 : rank - 1];
  };
  std::cout << std::setprecision(17) << "{\"library\":\"meshlib\",\"op\":\"xy-plane-sections\","
            << "\"mode\":\"" << mode << "\",\"copies\":" << copies << ",\"level\":" << level
            << ",\"triangles\":" << fixture.faces.size() << ",\"loops\":" << loops
            << ",\"loop_points\":" << points << ",\"samples\":" << samples
            << ",\"one_shot_ms\":" << one_shot_ms << ",\"median_ms\":" << quantile(0.5)
            << ",\"p95_ms\":" << quantile(0.95) << ",\"p99_ms\":" << quantile(0.99)
            << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
