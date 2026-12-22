// Native MeshLib closest-surface projection composed into an unsigned 3D grid.
// This is NOT MeshLib's named 2D depth-map API. Audit DMF1 values independently.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshProject.h>

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::uint32_t read_u32(const std::vector<char>& data, std::size_t& cursor) {
  if (cursor > data.size() || data.size() - cursor < 4)
    throw std::runtime_error("truncated SFP1");
  std::uint32_t result = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    result |= std::uint32_t(static_cast<unsigned char>(data[cursor++])) << shift;
  return result;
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
  if (!input) throw std::runtime_error("cannot open SFP1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
  if (data.size() < 20 || std::string_view(data.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 header");
  std::size_t cursor = 4;
  Fixture fixture;
  fixture.vertices = read_u32(data, cursor);
  fixture.faces = read_u32(data, cursor);
  (void)read_u32(data, cursor);
  (void)read_u32(data, cursor);
  if (fixture.vertices < 3 || fixture.vertices > 1'000'000 ||
      fixture.faces == 0 || fixture.faces > 2'000'000 ||
      data.size() != 20ULL + 12ULL * fixture.vertices + 12ULL * fixture.faces)
    throw std::runtime_error("SFP1 size outside bounds");
  fixture.points.resize(fixture.vertices);
  for (std::uint32_t i = 0; i < fixture.vertices; ++i) {
    const MR::Vector3f point{std::bit_cast<float>(read_u32(data, cursor)),
                             std::bit_cast<float>(read_u32(data, cursor)),
                             std::bit_cast<float>(read_u32(data, cursor))};
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z))
      throw std::runtime_error("nonfinite SFP1 point");
    fixture.points[MR::VertId(static_cast<int>(i))] = point;
  }
  fixture.triangles.reserve(fixture.faces);
  for (std::uint32_t i = 0; i < fixture.faces; ++i) {
    const auto a = read_u32(data, cursor);
    const auto b = read_u32(data, cursor);
    const auto c = read_u32(data, cursor);
    if (a >= fixture.vertices || b >= fixture.vertices ||
        c >= fixture.vertices || a == b || b == c || c == a)
      throw std::runtime_error("invalid SFP1 triangle");
    fixture.triangles.push_back({MR::VertId(static_cast<int>(a)),
                                 MR::VertId(static_cast<int>(b)),
                                 MR::VertId(static_cast<int>(c))});
  }
  return fixture;
}

std::uint32_t parse_samples(const char* text) {
  const std::string value(text);
  if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("samples must be an unsigned integer");
  const auto samples = std::stoul(value);
  if (samples == 0 || samples > 10'000)
    throw std::runtime_error("samples outside 1..10000");
  return static_cast<std::uint32_t>(samples);
}

void write_u32(std::ostream& out, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    out.put(static_cast<char>((value >> shift) & 255));
  if (!out) throw std::runtime_error("DMF1 write failed");
}

void run(int argc, char** argv) {
  if (argc != 3 && argc != 4)
    throw std::runtime_error("usage: meshlib_distance_map_screen INPUT.sfp OUTPUT.dmf [SAMPLES]");
  const auto samples = argc == 4 ? parse_samples(argv[3]) : 0;
  auto fixture = read_fixture(argv[1]);
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(fixture.points),
                                      fixture.triangles, settings);
  if (skipped != 0 || mesh.topology.numValidVerts() != fixture.vertices ||
      mesh.topology.numValidFaces() != fixture.faces)
    throw std::runtime_error("MeshLib changed indexed source topology");
  (void)mesh.getAABBTree(); // Both producers prepare acceleration before timing.
  const auto produce = [&mesh]() {
    std::vector<float> values;
    values.reserve(729);
    for (int z = 0; z < 9; ++z)
      for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) {
          const MR::Vector3f point{-1.5f + 0.375f * x,
                                    -1.5f + 0.375f * y,
                                    -1.5f + 0.375f * z};
          const auto projection = MR::findProjection(point, mesh);
          if (!projection.valid() || !std::isfinite(projection.distSq) ||
              projection.distSq < 0)
            throw std::runtime_error("invalid native mesh projection");
          values.push_back(std::sqrt(projection.distSq));
        }
    return values;
  };
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const auto values = produce();
  const double one_shot_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - start).count();
  std::vector<double> warm_ms;
  warm_ms.reserve(samples);
  for (std::uint32_t i = 0; i < samples + (samples ? 20U : 0U); ++i) {
    const auto tick = Clock::now();
    const auto next = produce();
    const double elapsed = std::chrono::duration<double, std::milli>(
        Clock::now() - tick).count();
    for (std::size_t j = 0; j < values.size(); ++j)
      if (std::bit_cast<std::uint32_t>(next[j]) !=
          std::bit_cast<std::uint32_t>(values[j]))
        throw std::runtime_error("nondeterministic distance grid");
    if (i >= 20) warm_ms.push_back(elapsed);
  }
  if (std::filesystem::exists(argv[2]))
    throw std::runtime_error("refusing to overwrite DMF1 output");
  std::ofstream output(argv[2], std::ios::binary);
  if (!output) throw std::runtime_error("cannot create DMF1 output");
  output.write("DMF1", 4);
  write_u32(output, 729);
  for (const auto value : values)
    write_u32(output, std::bit_cast<std::uint32_t>(value));
  output.close();
  if (!output) throw std::runtime_error("DMF1 close failed");
  std::cout << std::setprecision(17)
            << "{\"schema\":\"photonmesh-distance-map-screen-1\","
            << "\"library\":\"meshlib\",\"vertices\":" << fixture.vertices
            << ",\"triangles\":" << fixture.faces << ",\"samples\":" << samples
            << ",\"warmups\":" << (samples ? 20 : 0)
            << ",\"one_shot_ms\":" << one_shot_ms << ",\"warm_ms\":[";
  for (std::size_t i = 0; i < warm_ms.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << warm_ms[i];
  }
  std::cout << "],\"voxels\":729}" << std::endl;
}
} // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
