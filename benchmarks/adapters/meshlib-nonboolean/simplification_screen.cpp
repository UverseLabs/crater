// Fresh native simplification producer. Serialized output still needs an
// independent topology/fidelity oracle before any timing can be published.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshDecimate.h>
#include <tbb/global_control.h>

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
#include <utility>
#include <vector>

namespace {

struct Fixture {
  std::vector<MR::Vector3f> points;
  std::vector<std::array<std::uint32_t, 3>> faces;
  std::uint32_t target_faces;
  std::uint32_t policies;
};

struct OutputMesh {
  std::vector<MR::Vector3f> points;
  std::vector<std::array<std::uint32_t, 3>> faces;
};

std::uint32_t read_u32(const std::vector<char>& bytes, std::size_t& offset) {
  if (offset > bytes.size() || bytes.size() - offset < 4)
    throw std::runtime_error("truncated SFP1 input");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(bytes[offset++])) << shift;
  return value;
}

float read_f32(const std::vector<char>& bytes, std::size_t& offset) {
  return std::bit_cast<float>(read_u32(bytes, offset));
}

Fixture read_fixture(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1 input");
  const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                 std::istreambuf_iterator<char>());
  if (bytes.size() < 20 || std::string_view(bytes.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 header");
  std::size_t offset = 4;
  const auto vertex_count = read_u32(bytes, offset);
  const auto face_count = read_u32(bytes, offset);
  const auto target_faces = read_u32(bytes, offset);
  const auto policies = read_u32(bytes, offset);
  if (vertex_count < 3 || vertex_count > 1'000'000 || face_count == 0 ||
      face_count > 2'000'000 || target_faces >= face_count ||
      policies & ~std::uint32_t{7} ||
      bytes.size() != 20ULL + 12ULL * vertex_count + 12ULL * face_count)
    throw std::runtime_error("SFP1 size, target or policy outside bounds");
  Fixture fixture{{}, {}, target_faces, policies};
  fixture.points.reserve(vertex_count);
  fixture.faces.reserve(face_count);
  for (std::uint32_t index = 0; index < vertex_count; ++index) {
    const MR::Vector3f point{read_f32(bytes, offset), read_f32(bytes, offset),
                             read_f32(bytes, offset)};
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
      throw std::runtime_error("invalid SFP1 triangle indices");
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
      mesh.topology.numValidFaces() != static_cast<int>(fixture.faces.size()))
    throw std::runtime_error("MeshLib changed the source face count: expected " +
                             std::to_string(fixture.faces.size()) + ", actual " +
                             std::to_string(mesh.topology.numValidFaces()) +
                             ", skipped " + std::to_string(skipped));
  return mesh;
}

OutputMesh extract_mesh(const MR::Mesh& mesh) {
  OutputMesh output;
  std::vector<int> compact(mesh.points.size(), -1);
  for (const auto vertex : mesh.topology.getValidVerts()) {
    const auto& point = mesh.points[vertex];
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z))
      throw std::runtime_error("non-finite simplified vertex");
    compact[static_cast<std::size_t>(int(vertex))] =
        static_cast<int>(output.points.size());
    output.points.push_back(point);
  }
  for (const auto face : mesh.topology.getValidFaces()) {
    const auto vertices = mesh.topology.getTriVerts(face);
    std::array<std::uint32_t, 3> triangle;
    for (int corner = 0; corner < 3; ++corner) {
      const int index = compact[static_cast<std::size_t>(int(vertices[corner]))];
      if (index < 0) throw std::runtime_error("unmapped simplified vertex");
      triangle[corner] = static_cast<std::uint32_t>(index);
    }
    output.faces.push_back(triangle);
  }
  return output;
}

void write_u32(std::ostream& output, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    output.put(static_cast<char>((value >> shift) & 255));
  if (!output) throw std::runtime_error("could not write SFT1 trace");
}

void write_mesh(std::ostream& trace, const OutputMesh& mesh) {
  if (mesh.points.size() > std::numeric_limits<std::uint32_t>::max() ||
      mesh.faces.size() > std::numeric_limits<std::uint32_t>::max())
    throw std::runtime_error("SFT1 output too large");
  write_u32(trace, static_cast<std::uint32_t>(mesh.points.size()));
  write_u32(trace, static_cast<std::uint32_t>(mesh.faces.size()));
  for (const auto& point : mesh.points)
    for (const auto value : {point.x, point.y, point.z})
      write_u32(trace, std::bit_cast<std::uint32_t>(value));
  for (const auto& face : mesh.faces)
    for (const auto index : face) write_u32(trace, index);
}

void run(int argc, char** argv) {
  if (argc != 4)
    throw std::runtime_error(
        "usage: meshlib_simplification_screen INPUT.sfp SAMPLES OUTPUT.sft");
  const std::string count_text = argv[2];
  if (count_text.empty() || count_text.find_first_not_of("0123456789") !=
                                std::string::npos)
    throw std::runtime_error("samples must be 1..10000");
  const auto samples = std::stoul(count_text);
  if (samples < 1 || samples > 10'000)
    throw std::runtime_error("samples must be 1..10000");
  const auto fixture = read_fixture(argv[1]);
  if (std::filesystem::exists(argv[3]))
    throw std::runtime_error("SFT1 output already exists");
  std::ofstream trace(argv[3], std::ios::binary);
  if (!trace) throw std::runtime_error("SFT1 output already exists or is unavailable");
  trace.write("SFT1", 4);
  write_u32(trace, static_cast<std::uint32_t>(samples + 21));
  auto measure = [&]() {
    const auto start = std::chrono::steady_clock::now();
    auto mesh = fresh_mesh(fixture);
    MR::DecimateSettings settings;
    settings.strategy = MR::DecimateStrategy::ShortestEdgeFirst;
    settings.maxDeletedFaces = static_cast<int>(fixture.faces.size() - fixture.target_faces);
    MR::decimateMesh(mesh, settings);
    auto output = extract_mesh(mesh);
    const auto stop = std::chrono::steady_clock::now();
    const double milliseconds =
        std::chrono::duration<double, std::milli>(stop - start).count();
    write_mesh(trace, output);
    return milliseconds;
  };
  const auto one_shot = measure();
  for (int index = 0; index < 20; ++index) measure();
  std::vector<double> timings;
  timings.reserve(samples);
  for (std::size_t index = 0; index < samples; ++index)
    timings.push_back(measure());
  trace.flush();
  if (!trace) throw std::runtime_error("could not finalize SFT1 trace");
  std::cout << std::setprecision(9)
            << "{\"schema\":\"photonmesh-simplification-screen-1\","
            << "\"evidence_status\":\"development-not-certified\","
            << "\"library\":\"meshlib\",\"revision\":\""
            << MESHLIB_BENCH_REVISION
            << "\",\"thread_policy\":\"library-default\",\"driver_threads\":1,"
            << "\"tbb_max_allowed_parallelism\":"
            << tbb::global_control::active_value(tbb::global_control::max_allowed_parallelism)
            << ",\"source_faces\":"
            << fixture.faces.size() << ",\"target_faces\":"
            << fixture.target_faces << ",\"policies\":" << fixture.policies
            << ",\"one_shot_ms\":" << one_shot
            << ",\"samples\":" << samples << ",\"warm_ms\":[";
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
