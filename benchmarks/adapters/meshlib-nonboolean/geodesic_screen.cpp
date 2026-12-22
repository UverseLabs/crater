// Fresh native edge-geodesic producer. The GFT1 trace requires independent
// source/topology/path auditing before its timings can become matrix evidence.
#include <MRMesh/MREdgePaths.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>

#include <algorithm>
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
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct Fixture {
  std::vector<MR::Vector3f> points;
  std::vector<std::array<std::uint32_t, 3>> faces;
};

std::uint32_t read_u32(const std::vector<char>& bytes, std::size_t& offset) {
  if (offset > bytes.size() || bytes.size() - offset < 4)
    throw std::runtime_error("truncated SFP1 indexed-mesh carrier");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(bytes[offset++])) << shift;
  return value;
}

Fixture read_fixture(const std::string& path) {
  if (std::filesystem::file_size(path) > 20ULL + 12ULL * 3'000'000ULL)
    throw std::runtime_error("SFP1 indexed mesh exceeds resource limit");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1 indexed-mesh carrier");
  const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  if (bytes.size() < 20 || std::string_view(bytes.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 indexed-mesh header");
  std::size_t offset = 4;
  const auto vertex_count = read_u32(bytes, offset);
  const auto face_count = read_u32(bytes, offset);
  (void)read_u32(bytes, offset);  // Simplification target is carrier-only.
  (void)read_u32(bytes, offset);  // Simplification policy is carrier-only.
  if (vertex_count < 3 || vertex_count > 1'000'000 || face_count == 0 ||
      face_count > 2'000'000 ||
      bytes.size() != 20ULL + 12ULL * vertex_count + 12ULL * face_count)
    throw std::runtime_error("SFP1 indexed-mesh size outside bounds");
  Fixture fixture;
  fixture.points.reserve(vertex_count);
  fixture.faces.reserve(face_count);
  for (std::uint32_t index = 0; index < vertex_count; ++index) {
    const MR::Vector3f point{
        std::bit_cast<float>(read_u32(bytes, offset)),
        std::bit_cast<float>(read_u32(bytes, offset)),
        std::bit_cast<float>(read_u32(bytes, offset))};
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z))
      throw std::runtime_error("non-finite SFP1 vertex");
    fixture.points.push_back(point);
  }
  for (std::uint32_t index = 0; index < face_count; ++index) {
    const std::array<std::uint32_t, 3> face{
        read_u32(bytes, offset), read_u32(bytes, offset), read_u32(bytes, offset)};
    if (face[0] >= vertex_count || face[1] >= vertex_count ||
        face[2] >= vertex_count || face[0] == face[1] ||
        face[1] == face[2] || face[2] == face[0])
      throw std::runtime_error("invalid SFP1 triangle index");
    fixture.faces.push_back(face);
  }
  return fixture;
}

MR::Mesh fresh_mesh(const Fixture& fixture) {
  MR::VertCoords points;
  points.resize(fixture.points.size());
  for (std::size_t index = 0; index < fixture.points.size(); ++index)
    points[MR::VertId(static_cast<int>(index))] = fixture.points[index];
  MR::Triangulation triangles;
  triangles.reserve(fixture.faces.size());
  for (const auto& face : fixture.faces)
    triangles.push_back({MR::VertId(static_cast<int>(face[0])),
                         MR::VertId(static_cast<int>(face[1])),
                         MR::VertId(static_cast<int>(face[2]))});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), triangles, settings);
  if (skipped != 0 ||
      mesh.topology.numValidFaces() != static_cast<int>(fixture.faces.size()) ||
      mesh.topology.numValidVerts() != static_cast<int>(fixture.points.size()))
    throw std::runtime_error("MeshLib failed to retain indexed source elements");
  return mesh;
}

using EdgeUses = std::map<std::pair<int, int>, int>;

EdgeUses source_edges(const Fixture& fixture) {
  EdgeUses result;
  for (const auto& face : fixture.faces)
    for (int corner = 0; corner < 3; ++corner)
      ++result[std::minmax(static_cast<int>(face[corner]),
                           static_cast<int>(face[(corner + 1) % 3]))];
  return result;
}

EdgeUses built_edges(const MR::Mesh& mesh) {
  EdgeUses result;
  for (const auto face : mesh.topology.getValidFaces()) {
    const auto vertices = mesh.topology.getTriVerts(face);
    for (int corner = 0; corner < 3; ++corner)
      ++result[std::minmax(int(vertices[corner]),
                           int(vertices[(corner + 1) % 3]))];
  }
  return result;
}

void verify_source(const Fixture& fixture, const MR::Mesh& mesh) {
  if (source_edges(fixture) != built_edges(mesh))
    throw std::runtime_error("MeshLib changed indexed source edge incidence");
  for (std::size_t index = 0; index < fixture.points.size(); ++index) {
    const auto& actual = mesh.points[MR::VertId(static_cast<int>(index))];
    const auto& expected = fixture.points[index];
    if (std::bit_cast<std::uint32_t>(actual.x) !=
            std::bit_cast<std::uint32_t>(expected.x) ||
        std::bit_cast<std::uint32_t>(actual.y) !=
            std::bit_cast<std::uint32_t>(expected.y) ||
        std::bit_cast<std::uint32_t>(actual.z) !=
            std::bit_cast<std::uint32_t>(expected.z))
      throw std::runtime_error("MeshLib changed indexed source coordinates");
  }
}

void write_u32(std::ostream& output, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    output.put(static_cast<char>((value >> shift) & 255));
  if (!output) throw std::runtime_error("could not write GFT1 trace");
}

void write_f64(std::ostream& output, double value) {
  const auto bits = std::bit_cast<std::uint64_t>(value);
  for (unsigned shift = 0; shift < 64; shift += 8)
    output.put(static_cast<char>((bits >> shift) & 255));
  if (!output) throw std::runtime_error("could not write GFT1 distance");
}

std::uint32_t parse_index(const char* text) {
  const std::string input = text;
  if (input.empty() || input.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("index must be an unsigned integer");
  const auto value = std::stoul(input);
  if (value > std::numeric_limits<std::uint32_t>::max())
    throw std::runtime_error("index exceeds u32 capacity");
  return static_cast<std::uint32_t>(value);
}

void run(int argc, char** argv) {
  if (argc != 6)
    throw std::runtime_error(
        "usage: meshlib_geodesic_screen INPUT.sfp SAMPLES SOURCE TARGET OUTPUT.gft");
  const auto samples = parse_index(argv[2]);
  if (samples < 1 || samples > 10'000)
    throw std::runtime_error("samples must be 1..10000");
  const auto fixture = read_fixture(argv[1]);
  const auto source = parse_index(argv[3]);
  const auto target = parse_index(argv[4]);
  if (source == target || source >= fixture.points.size() ||
      target >= fixture.points.size())
    throw std::runtime_error("source and target must be distinct valid vertices");
  verify_source(fixture, fresh_mesh(fixture));
  if (std::filesystem::exists(argv[5]))
    throw std::runtime_error("GFT1 output already exists");
  std::ofstream trace(argv[5], std::ios::binary);
  if (!trace) throw std::runtime_error("GFT1 output is unavailable");
  trace.write("GFT1", 4);
  write_u32(trace, samples + 21);
  write_u32(trace, source);
  write_u32(trace, target);
  auto measure = [&]() {
    const auto start = std::chrono::steady_clock::now();
    auto mesh = fresh_mesh(fixture);
    const auto edges = MR::buildShortestPath(mesh, MR::VertId(int(source)),
                                             MR::VertId(int(target)));
    std::vector<std::uint32_t> vertices;
    vertices.reserve(edges.size() + 1);
    double distance = std::numeric_limits<double>::infinity();
    if (!edges.empty()) {
      vertices.push_back(static_cast<std::uint32_t>(int(mesh.topology.org(edges.front()))));
      for (const auto edge : edges)
        vertices.push_back(static_cast<std::uint32_t>(int(mesh.topology.dest(edge))));
      distance = MR::calcPathLength(edges, mesh);
    }
    const auto stop = std::chrono::steady_clock::now();
    const double milliseconds =
        std::chrono::duration<double, std::milli>(stop - start).count();
    write_u32(trace, static_cast<std::uint32_t>(vertices.size()));
    write_f64(trace, distance);
    for (const auto vertex : vertices) write_u32(trace, vertex);
    return milliseconds;
  };
  const auto one_shot = measure();
  for (int index = 0; index < 20; ++index) measure();
  std::vector<double> timings;
  timings.reserve(samples);
  for (std::uint32_t index = 0; index < samples; ++index)
    timings.push_back(measure());
  trace.flush();
  if (!trace) throw std::runtime_error("could not finalize GFT1 trace");
  std::cout << std::setprecision(17)
            << "{\"schema\":\"photonmesh-geodesic-screen-1\","
            << "\"evidence_status\":\"development-not-certified\","
            << "\"library\":\"meshlib\",\"revision\":\""
            << MESHLIB_BENCH_REVISION << "\",\"source_vertices\":"
            << fixture.points.size() << ",\"source_faces\":"
            << fixture.faces.size() << ",\"source\":" << source
            << ",\"target\":" << target << ",\"one_shot_ms\":"
            << one_shot << ",\"samples\":" << samples << ",\"warm_ms\":[";
  for (std::size_t index = 0; index < timings.size(); ++index) {
    if (index) std::cout << ',';
    std::cout << timings[index];
  }
  std::cout << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
