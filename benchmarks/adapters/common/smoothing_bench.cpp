// Development screen, not a certified feature-matrix artifact.
#ifdef BC_SMOOTHING_MESHLIB
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshRelax.h>
#else
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/topology/make_vertex_link.hpp>
#include <trueform/geometry/laplacian_smoothed.hpp>
#endif
#include "refit_sha256.hpp"
#include <oneapi/tbb/global_control.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Point = std::array<float, 3>;
using Face = std::array<int, 3>;
using Clock = std::chrono::steady_clock;

// These are configured build labels, not a runtime assertion of source cleanliness.
static void json_string(std::ostream& output, const std::string& value) {
  constexpr char hex[] = "0123456789abcdef";
  output << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') output << '\\' << c;
    else if (c < 32) output << "\\u00" << hex[c >> 4] << hex[c & 15];
    else output << c;
  }
  output << '"';
}

static void build_identity(std::ostream& output) {
  output << ",\"build_identity\":{\"configured_library_revision\":";
#ifdef BC_SMOOTHING_MESHLIB
  json_string(output, MESHLIB_BENCH_REVISION);
  output << ",\"configured_adapter_revision\":";
  json_string(output, MESHLIB_BENCH_ADAPTER_REVISION);
  output << ",\"configuration\":";
  json_string(output, MESHLIB_BENCH_BUILD_CONFIGURATION);
  output << ",\"flags\":";
  json_string(output, MESHLIB_BENCH_BUILD_FLAGS);
#else
  json_string(output, TF_BENCH_TRUEFORM_REVISION);
  output << ",\"configured_adapter_revision\":";
  json_string(output, TF_BENCH_ADAPTER_REVISION);
  output << ",\"configuration\":";
  json_string(output, TF_BENCH_BUILD_CONFIGURATION);
  output << ",\"flags\":";
  json_string(output, TF_BENCH_BUILD_FLAGS);
  output << ",\"library_version\":";
  json_string(output, TF_BENCH_TRUEFORM_VERSION);
#endif
  output << '}';
}

static unsigned decimal(const std::string& text, unsigned maximum) {
  if (text.empty()) throw std::runtime_error("empty integer");
  unsigned value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') throw std::runtime_error("expected decimal integer");
    const unsigned digit = unsigned(c - '0');
    if (value > maximum / 10 || (value == maximum / 10 && digit > maximum % 10))
      throw std::runtime_error("integer out of range");
    value = value * 10 + digit;
  }
  return value;
}

static double elapsed(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

static void little_endian(bc_refit::sha256& hash, std::uint64_t value,
                          unsigned bytes, std::ostream* output = nullptr) {
  for (unsigned i = 0; i < bytes; ++i) {
    const auto byte = static_cast<std::uint8_t>(value >> (8 * i));
    hash.add_byte(byte);
    if (output) output->put(static_cast<char>(byte));
  }
}

static std::uint32_t float_bits(float value) {
  static_assert(sizeof(float) == sizeof(std::uint32_t) &&
                std::numeric_limits<float>::is_iec559,
                "smoothing artifacts require IEEE-754 binary32");
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

int main(int argc, char** argv) try {
  if (argc < 4 || argc > 6)
    throw std::runtime_error("usage: smoothing_bench INPUT.obj PASSES SAMPLES [OUTPUT.bcv] [WARMUP]");
  const unsigned passes = decimal(argv[2], 50), samples = decimal(argv[3], 10000);
  const unsigned warmup = argc == 6 ? decimal(argv[5], 100000) : 20;
  if (samples == 0) throw std::runtime_error("samples must be positive");
  if (warmup == 0) throw std::runtime_error("warmup must be positive");
  std::ifstream input(argv[1]);
  if (!input) throw std::runtime_error("cannot open OBJ");
  std::vector<Point> source;
  std::vector<Face> faces;
  for (std::string line; std::getline(input, line);) {
    line.resize(line.find('#') == std::string::npos ? line.size() : line.find('#'));
    std::istringstream row(line);
    std::string tag, extra;
    if (!(row >> tag)) continue;
    if (tag == "v") {
      Point p;
      if (!(row >> p[0] >> p[1] >> p[2])) throw std::runtime_error("invalid OBJ vertex");
      for (float coordinate : p) if (!std::isfinite(coordinate)) throw std::runtime_error("nonfinite vertex");
      source.push_back(p);
      if (source.size() > std::size_t(std::numeric_limits<int>::max())) throw std::runtime_error("too many vertices");
    } else if (tag == "f") {
      Face face;
      for (int& index : face) {
        std::string field;
        if (!(row >> field)) throw std::runtime_error("invalid OBJ triangle");
        unsigned parsed = decimal(field, unsigned(std::numeric_limits<int>::max()));
        if (parsed == 0) throw std::runtime_error("OBJ indices must be one based");
        index = int(parsed - 1);
      }
      faces.push_back(face);
      if (faces.size() > std::size_t(std::numeric_limits<int>::max())) throw std::runtime_error("too many faces");
    } else throw std::runtime_error("unsupported OBJ record");
    if (row >> extra) throw std::runtime_error("extra OBJ fields");
  }
  if (input.bad() || source.empty()) throw std::runtime_error("invalid or empty OBJ");
  for (auto face : faces) for (int index : face)
    if (std::size_t(index) >= source.size()) throw std::runtime_error("OBJ index out of range");
  oneapi::tbb::global_control limit(oneapi::tbb::global_control::max_allowed_parallelism, 16);
  const auto preparation_start = Clock::now();
#ifdef BC_SMOOTHING_MESHLIB
  MR::Triangulation triangles;
  for (auto f : faces) triangles.push_back({MR::VertId(f[0]), MR::VertId(f[1]), MR::VertId(f[2])});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.allowNonManifoldEdge = true;
  settings.skippedFaceCount = &skipped;
  auto topology = MR::MeshBuilder::fromTriangles(triangles, settings);
  if (skipped != 0 || std::size_t(topology.numValidFaces()) != faces.size())
    throw std::runtime_error("native import changed face count");
  for (std::size_t i = 0; i < faces.size(); ++i) {
    MR::FaceId id{int(i)};
    if (!topology.hasFace(id)) throw std::runtime_error("native import changed face IDs");
    const auto native = topology.getTriVerts(id);
    bool same = false;
    for (unsigned shift = 0; shift < 3; ++shift) {
      bool equal = true;
      for (unsigned k = 0; k < 3; ++k) equal = equal && int(native[k]) == faces[i][(k + shift) % 3];
      same = same || equal;
    }
    if (!same) throw std::runtime_error("native import changed source face or winding");
  }
  MR::VertCoords initial;
  for (auto p : source) initial.push_back({p[0], p[1], p[2]});
  auto run = [&]() {
    auto output = initial; // Fresh owned source copy is part of each timed operation.
    MR::MeshRelaxParams params;
    params.iterations = int(passes);
    params.force = 0.5f;
    params.weights = nullptr;
    params.region = nullptr;
    params.limitNearInitial = false;
    params.hardSmoothTetrahedrons = false;
    if (!MR::relax(topology, output, params)) throw std::runtime_error("native relaxation interrupted");
    return output;
  };
  auto size = [](const auto& output) { return output.size(); };
  auto value = [](const auto& output, std::size_t v, unsigned axis) { return output[MR::VertId(int(v))][int(axis)]; };
  const char* library = "meshlib";
#else
  tf::polygons_buffer<int, float, 3, 3> mesh;
  for (auto p : source) mesh.points_buffer().emplace_back(p[0], p[1], p[2]);
  for (auto f : faces) mesh.faces_buffer().emplace_back(f[0], f[1], f[2]);
  auto link = tf::make_vertex_link(mesh.polygons());
  auto points = mesh.points() | tf::tag(link);
  auto run = [&]() { return tf::laplacian_smoothed(points, passes, 0.5f); };
  auto size = [](const auto& output) { return output.points().size(); };
  auto value = [](const auto& output, std::size_t v, unsigned axis) { return output.points()[v][axis]; };
  const char* library = "trueform";
#endif
  const double preparation_ms = elapsed(preparation_start, Clock::now());
  std::vector<Point> observed;
  std::vector<Point> expected;
  unsigned outputs_checked = 0;
  volatile float sink = 0;
  auto measure = [&](bool retain) {
    const auto begin = Clock::now();
    auto output = run();
    const auto end = Clock::now();
    if (size(output) != source.size()) throw std::runtime_error("native output changed vertex count");
    sink = value(output, 0, 0);
    const bool first = outputs_checked == 0;
    if (first) expected.resize(source.size());
    if (retain) observed.resize(source.size());
    for (std::size_t v = 0; v < source.size(); ++v) for (unsigned axis = 0; axis < 3; ++axis) {
      const float x = value(output, v, axis);
      if (!std::isfinite(x)) throw std::runtime_error("nonfinite native output");
      if (!first && std::memcmp(&x, &expected[v][axis], sizeof(float)) != 0)
        throw std::runtime_error("native smoothing output changed between calls");
      if (first) expected[v][axis] = x;
      if (retain) observed[v][axis] = x;
    }
    ++outputs_checked;
    return elapsed(begin, end); // Output destruction and validation are outside timing.
  };
  const double one_shot_ms = measure(false);
  for (unsigned i = 0; i < warmup; ++i) measure(false);
  std::vector<double> warm_ms;
  warm_ms.reserve(samples);
  for (unsigned i = 0; i < samples; ++i) warm_ms.push_back(measure(i + 1 == samples));
  (void)sink;
  // Bind the parsed source and the retained final measured output outside all timers.
  bc_refit::sha256 input_hash, output_hash, sidecar_hash;
  little_endian(input_hash, source.size(), 8);
  little_endian(input_hash, faces.size(), 8);
  for (const auto& point : source) for (float coordinate : point)
    little_endian(input_hash, float_bits(coordinate), 4);
  for (const auto& face : faces) for (int index : face)
    little_endian(input_hash, static_cast<std::uint32_t>(index), 4);

  std::ofstream sidecar;
  std::ostream* sidecar_output = nullptr;
  if (argc >= 5) {
    sidecar.exceptions(std::ios::failbit | std::ios::badbit);
    sidecar.open(argv[4], std::ios::binary | std::ios::trunc);
    sidecar_output = &sidecar;
  }
  for (const unsigned char byte : {'B', 'C', 'V', '1'})
    little_endian(sidecar_hash, byte, 1, sidecar_output);
  little_endian(sidecar_hash, 13, 4, sidecar_output);
  little_endian(sidecar_hash, observed.size(), 8, sidecar_output);
  little_endian(output_hash, observed.size(), 8);
  for (const auto& point : observed) for (float coordinate : point) {
    const auto bits = float_bits(coordinate);
    little_endian(output_hash, bits, 4);
    little_endian(sidecar_hash, bits, 4, sidecar_output);
  }
  if (sidecar_output) sidecar.close(); // Also detect failures flushing buffered bytes.
  const auto input_exact_sha256 = input_hash.hex();
  const auto output_exact_sha256 = output_hash.hex();
  const auto output_sidecar_sha256 = sidecar_hash.hex();
  std::cout << std::setprecision(17)
    << "{\"schema\":\"photonmesh-smoothing-screen-2\",\"library\":\"" << library
    << "\",\"passes\":" << passes << ",\"samples\":" << samples << ",\"warmup\":" << warmup
    << ",\"outputs_checked\":" << outputs_checked << ",\"validation\":\"all-call-bitwise-stability-v1\""
    << ",\"preparation_ms\":" << preparation_ms << ",\"one_shot_ms\":" << one_shot_ms
    << ",\"vertices\":" << source.size() << ",\"triangles\":" << faces.size() << ",\"warm_ms\":[";
  for (std::size_t i = 0; i < warm_ms.size(); ++i) { if (i) std::cout << ','; std::cout << warm_ms[i]; }
  std::cout << "],\"positions\":[";
  for (std::size_t i = 0; i < observed.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << '[' << observed[i][0] << ',' << observed[i][1] << ',' << observed[i][2] << ']';
  }
  std::cout << "],\"input_exact_sha256\":\"" << input_exact_sha256
    << "\",\"output_exact_sha256\":\"" << output_exact_sha256
    << "\",\"output_sidecar_sha256\":\"" << output_sidecar_sha256
    << "\",\"output_kind\":\"ordered-positions\"";
  build_identity(std::cout);
  std::cout << "}\n";
  return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
