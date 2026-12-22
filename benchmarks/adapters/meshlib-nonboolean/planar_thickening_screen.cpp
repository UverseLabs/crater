// Frozen planar-sheet materializing producer. Root supplies the quality oracle.
#include "../common/refit_sha256.hpp"
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MROffsetVerts.h>
#include <oneapi/tbb/global_control.h>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
constexpr auto contract = "planar-sheet-centered-thickening-f32-v1";
constexpr std::size_t warmups = 20;
struct IndexedMesh {
  std::vector<MR::Vector3f> points;
  std::vector<std::array<std::uint32_t, 3>> faces;
};
struct Fixture : IndexedMesh {
  std::uint32_t cells;
  std::string sha256;
};

void append_u32(std::vector<std::uint8_t>& bytes, std::uint32_t word) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    bytes.push_back(static_cast<std::uint8_t>((word >> shift) & 255));
}
std::vector<std::uint8_t> mesh_bytes(const IndexedMesh& mesh) {
  if (mesh.points.size() > 100'000 || mesh.faces.size() > 200'000)
    throw std::runtime_error("output exceeds planar contract resource bounds");
  std::vector<std::uint8_t> bytes;
  bytes.reserve(8 + 12 * (mesh.points.size() + mesh.faces.size()));
  append_u32(bytes, static_cast<std::uint32_t>(mesh.points.size()));
  append_u32(bytes, static_cast<std::uint32_t>(mesh.faces.size()));
  for (const auto& p : mesh.points)
    for (float value : {p.x, p.y, p.z})
      append_u32(bytes, std::bit_cast<std::uint32_t>(value));
  for (const auto& face : mesh.faces)
    for (auto index : face) append_u32(bytes, index);
  return bytes;
}
Fixture grid(std::uint32_t cells) {
  Fixture source;
  source.cells = cells;
  const auto side = cells + 1;
  for (std::uint32_t y = 0; y < side; ++y)
    for (std::uint32_t x = 0; x < side; ++x)
      source.points.push_back({-1.0f + 2.0f * float(x) / float(cells),
                               -1.0f + 2.0f * float(y) / float(cells), 0.0f});
  for (std::uint32_t y = 0; y < cells; ++y) {
    for (std::uint32_t x = 0; x < cells; ++x) {
      const auto a = y * side + x, b = a + 1, d = a + side, c = d + 1;
      source.faces.push_back({a, b, d});
      source.faces.push_back({b, c, d});
    }
  }
  return source;
}
std::vector<std::uint8_t> fixture_bytes(const Fixture& source) {
  const auto encoded = mesh_bytes(source);
  std::vector<std::uint8_t> bytes{'S', 'F', 'P', '1'};
  bytes.insert(bytes.end(), encoded.begin(), encoded.begin() + 8);
  append_u32(bytes, 0); // Frozen unused target.
  append_u32(bytes, 0); // Frozen unused policy bits.
  bytes.insert(bytes.end(), encoded.begin() + 8, encoded.end());
  return bytes;
}
Fixture read_fixture(const std::string& path) {
  if (std::filesystem::file_size(path) > 20 + 12 * (1089 + 2048))
    throw std::runtime_error("SFP1 exceeds frozen plain-grid size");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1 input");
  const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)),
                                       std::istreambuf_iterator<char>());
  for (const auto cells : {8u, 32u}) {
    auto source = grid(cells);
    if (bytes != fixture_bytes(source)) continue;
    bc_refit::sha256 hash;
    hash.add(bytes);
    source.sha256 = hash.hex();
    return source;
  }
  throw std::runtime_error("input is not a frozen 8x8 or 32x32 +Z plain-grid SFP1");
}

MR::Mesh fresh_mesh(const Fixture& source) {
  MR::VertCoords points;
  points.resize(source.points.size());
  for (std::size_t i = 0; i < source.points.size(); ++i)
    points[MR::VertId(static_cast<int>(i))] = source.points[i];
  MR::Triangulation faces;
  faces.reserve(source.faces.size());
  for (const auto& face : source.faces)
    faces.push_back({MR::VertId(static_cast<int>(face[0])),
                     MR::VertId(static_cast<int>(face[1])),
                     MR::VertId(static_cast<int>(face[2]))});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), faces, settings);
  if (skipped != 0 || mesh.topology.numValidFaces() != int(source.faces.size()) ||
      mesh.topology.numValidVerts() != int(source.points.size()))
    throw std::runtime_error("native builder changed source vertex/face retention");
  // Timed source import must preserve source IDs, coordinates and cyclic winding.
  for (std::size_t i = 0; i < source.points.size(); ++i) {
    const auto& a = mesh.points[MR::VertId(static_cast<int>(i))];
    const auto& b = source.points[i];
    if (std::bit_cast<std::uint32_t>(a.x) != std::bit_cast<std::uint32_t>(b.x) ||
        std::bit_cast<std::uint32_t>(a.y) != std::bit_cast<std::uint32_t>(b.y) ||
        std::bit_cast<std::uint32_t>(a.z) != std::bit_cast<std::uint32_t>(b.z))
      throw std::runtime_error("native builder changed source coordinate bits");
  }
  for (std::size_t i = 0; i < source.faces.size(); ++i) {
    const auto actual = mesh.topology.getTriVerts(MR::FaceId(static_cast<int>(i)));
    const auto& wanted = source.faces[i];
    bool same = false;
    for (int shift = 0; shift < 3; ++shift)
      same = same || (int(actual[0]) == int(wanted[shift]) &&
                      int(actual[1]) == int(wanted[(shift + 1) % 3]) &&
                      int(actual[2]) == int(wanted[(shift + 2) % 3]));
    if (!same) throw std::runtime_error("native builder changed source indexed winding");
  }
  return mesh;
}
IndexedMesh extract_mesh(const MR::Mesh& mesh) {
  IndexedMesh output;
  std::vector<int> compact(mesh.points.size(), -1);
  for (const auto v : mesh.topology.getValidVerts()) {
    compact[static_cast<std::size_t>(int(v))] = int(output.points.size());
    output.points.push_back(mesh.points[v]);
  }
  for (const auto face : mesh.topology.getValidFaces()) {
    const auto vertices = mesh.topology.getTriVerts(face);
    std::array<std::uint32_t, 3> indices;
    for (int corner = 0; corner < 3; ++corner) {
      const int mapped = compact.at(static_cast<std::size_t>(int(vertices[corner])));
      if (mapped < 0) throw std::runtime_error("unmapped native output vertex");
      indices[corner] = static_cast<std::uint32_t>(mapped);
    }
    output.faces.push_back(indices);
  }
  return output;
}
std::size_t decimal(const std::string& text, std::size_t maximum) {
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("count must contain ASCII decimal digits");
  const auto count = std::stoull(text);
  if (count < 1 || count > maximum) throw std::runtime_error("count outside bounds");
  return static_cast<std::size_t>(count);
}

void run(int argc, char** argv) {
  if (argc != 5)
    throw std::runtime_error("usage: meshlib_planar_thickening_screen INPUT.sfp SAMPLES OUTPUT.oft THREADS");
  const auto samples = decimal(argv[2], 10'000);
  const auto threads = decimal(argv[4], 32);
  const auto source = read_fixture(argv[1]);
  oneapi::tbb::global_control control(oneapi::tbb::global_control::max_allowed_parallelism, threads);
  if (std::filesystem::exists(argv[3])) throw std::runtime_error("output trace already exists");
  std::ofstream trace(argv[3], std::ios::binary);
  if (!trace) throw std::runtime_error("cannot create OFT1 trace");
  bc_refit::sha256 trace_hash;
  auto write_bytes = [&](const std::vector<std::uint8_t>& bytes) {
    trace.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!trace) throw std::runtime_error("cannot write OFT1 trace");
    trace_hash.add(bytes);
  };
  const auto record_count = static_cast<std::uint32_t>(samples + warmups + 1);
  std::vector<std::uint8_t> header{'O', 'F', 'T', '1'};
  append_u32(header, record_count);
  append_u32(header, 1);
  write_bytes(header);
  std::vector<std::uint8_t> retained;
  std::size_t output_vertices = 0, output_faces = 0;
  const std::vector<std::uint8_t> reference(4, 0);
  auto measure = [&]() {
    const auto start = std::chrono::steady_clock::now();
    auto mesh = fresh_mesh(source);
    MR::ThickenParams params;
    params.outsideOffset = 0.0625f;
    params.insideOffset = 0.0625f;
    params.normalsTrustFactor = 0;
    auto thickened = MR::makeThickMesh(mesh, params);
    auto output = extract_mesh(thickened);
    const auto stop = std::chrono::steady_clock::now();
    const auto milliseconds = std::chrono::duration<double, std::milli>(stop - start).count();
    const auto encoded = mesh_bytes(output);
    if (retained.empty()) {
      output_vertices = output.points.size();
      output_faces = output.faces.size();
      retained = encoded;
      write_bytes(retained);
    } else if (retained != encoded) {
      throw std::runtime_error("fresh output changed byte-for-byte");
    }
    write_bytes(reference);
    return milliseconds;
  };
  const double one_shot = measure();
  for (std::size_t i = 0; i < warmups; ++i) measure();
  std::vector<double> timings;
  timings.reserve(samples);
  for (std::size_t i = 0; i < samples; ++i) timings.push_back(measure());
  trace.flush();
  if (!trace) throw std::runtime_error("could not finalize OFT1 trace");
  std::cout << std::setprecision(17)
    << "{\"schema\":\"photonmesh-planar-thickening-screen-1\",\"contract_id\":\"" << contract
    << "\",\"evidence_status\":\"development-not-certified\",\"publishable\":false"
    << ",\"library\":\"meshlib\",\"revision\":\"" << MESHLIB_BENCH_REVISION
    << "\",\"adapter_revision\":\"" << MESHLIB_BENCH_ADAPTER_REVISION
    << "\",\"build_configuration\":\"" << MESHLIB_BENCH_BUILD_CONFIGURATION
    << "\",\"input_sha256\":\"" << source.sha256 << "\",\"cells\":" << source.cells
    << ",\"source_vertices\":" << source.points.size() << ",\"source_faces\":" << source.faces.size()
    << ",\"output_vertices\":" << output_vertices << ",\"output_faces\":" << output_faces
    << ",\"thread_budget\":" << threads << ",\"thickness\":0.125,\"placement\":\"centered\""
    << ",\"outside_offset\":0.0625,\"inside_offset\":0.0625,\"normals_trust_factor\":0"
    << ",\"intersection_policy\":\"unchecked\""
    << ",\"timed_scope\":\"fresh decoded-array import and retention checks, native centered sheet thickening with normals and owned indexed CPU extraction\""
    << ",\"samples\":" << samples << ",\"untimed_warmup_count\":" << warmups
    << ",\"one_shot_ms\":" << one_shot << ",\"warm_ms\":[";
  for (std::size_t i = 0; i < timings.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << timings[i];
  }
  std::cout << "],\"trace_format\":\"OFT1\",\"trace_semantics\":\"deduplicated-full-output-trace\""
    << ",\"trace_record_count\":" << record_count << ",\"trace_unique_count\":1"
    << ",\"trace_sha256\":\"" << trace_hash.hex() << "\",\"fresh_outputs_compared\":" << record_count
    << ",\"output_quality_certified\":false,\"exact_result_cache_hits\":0}\n";
}
} // namespace

int main(int argc, char** argv) {
  try { run(argc, argv); return 0; }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
