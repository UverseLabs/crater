// Development screen (not a matrix row): Trueform quadric decimation of
// COPIES copies of one SFP1 mesh, timed per call over all copies.
//
//   trueform_decimate_screen MESH.sfp COPIES SAMPLES RATIO MODE [OUTPUT.sfp]
//
// With OUTPUT.sfp, one more untimed decimation of the first copy is written
// there as SFP1 (for the quality comparison).
//
// Each call runs `tf::decimated(polygons, RATIO, config)` per copy with the
// Trueform defaults (preserve_boundary = true, check_normals = true,
// stabilizer 1e-3) and MODE = parallel (Trueform default, TBB partitioned
// collapse) or sequential (`config.parallel = false`). The output mesh and
// half-edges stay in host memory. One-hit is the first timed call; then a
// warmup of at least 3 calls and 500 ms (fewer when one call is slow), then
// SAMPLES timed calls. Prints one JSON object.
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/remesh/decimated.hpp>
#include <oneapi/tbb/global_control.h>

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

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = std::size_t(std::ceil(double(values.size()) * q));
  return values[index == 0 ? 0 : index - 1];
}

void run(int argc, char** argv) {
  if (argc != 6 && argc != 7)
    throw std::runtime_error(
        "usage: trueform_decimate_screen MESH.sfp COPIES SAMPLES RATIO MODE [OUTPUT.sfp]");
  const int copies = std::stoi(argv[2]);
  const int samples = std::stoi(argv[3]);
  const float ratio = std::stof(argv[4]);
  const std::string mode = argv[5];
  if (mode != "parallel" && mode != "sequential")
    throw std::runtime_error("MODE must be parallel or sequential");
  if (copies < 1 || copies > 64 || samples < 1 || samples > 100'000 || !(ratio > 0.0f) ||
      ratio > 1.0f)
    throw std::runtime_error("arguments outside bounds");
  if (std::filesystem::file_size(argv[1]) > 20ULL + 12ULL * 8'000'000ULL)
    throw std::runtime_error("SFP1 resource limit exceeded");
  std::ifstream input(argv[1], std::ios::binary);
  if (!input) throw std::runtime_error("cannot read SFP1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
  if (data.size() < 20 || std::string_view(data.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 header");
  std::size_t offset = 4;
  const auto vertices = read_u32(data, offset);
  const auto faces = read_u32(data, offset);
  (void)read_u32(data, offset);
  (void)read_u32(data, offset);
  if (vertices < 3 || vertices > 3'000'000 || faces == 0 || faces > 6'000'000 ||
      data.size() != 20ULL + 12ULL * vertices + 12ULL * faces)
    throw std::runtime_error("SFP1 outside size limits");
  oneapi::tbb::global_control threads(
      oneapi::tbb::global_control::max_allowed_parallelism, 16);
  std::vector<tf::polygons_buffer<int, float, 3, 3>> meshes(copies);
  for (auto& mesh : meshes) {
    std::size_t c = offset;
    mesh.points_buffer().allocate(vertices);
    mesh.faces_buffer().allocate(faces);
    for (std::uint32_t v = 0; v < vertices; ++v)
      for (unsigned axis = 0; axis < 3; ++axis) {
        const float value = std::bit_cast<float>(read_u32(data, c));
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite SFP1 vertex");
        mesh.points_buffer()[v][axis] = value;
      }
    for (std::uint32_t f = 0; f < faces; ++f)
      for (unsigned corner = 0; corner < 3; ++corner) {
        const auto index = read_u32(data, c);
        if (index >= vertices) throw std::runtime_error("invalid SFP1 triangle");
        mesh.faces_buffer()[f][corner] = int(index);
      }
  }
  tf::decimate_config<float> config;
  config.parallel = mode == "parallel";
  std::size_t output_faces = 0;
  std::size_t output_vertices = 0;
  const auto produce = [&]() {
    std::size_t total_faces = 0;
    for (int copy = 0; copy < copies; ++copy) {
      auto [result, he] = tf::decimated(meshes[copy].polygons(), ratio, config);
      total_faces += result.faces().size();
      if (copy == 0) {
        output_faces = result.faces().size();
        output_vertices = result.points().size();
      }
    }
    return total_faces;
  };
  using clock = std::chrono::steady_clock;
  const auto timed = [&]() {
    const auto start = clock::now();
    volatile std::size_t sink = produce();
    (void)sink;
    return std::chrono::duration<double, std::milli>(clock::now() - start).count();
  };
  const double first = timed();
  const auto warm_start = clock::now();
  int warmups = 0;
  while (warmups < 3 ||
         std::chrono::duration<double, std::milli>(clock::now() - warm_start).count() < 500.0) {
    if (warmups >= 1 && first > 2000.0) break;
    timed();
    ++warmups;
  }
  std::vector<double> times;
  times.reserve(samples);
  for (int i = 0; i < samples; ++i) times.push_back(timed());
  std::cout << std::setprecision(17) << "{\"kind\":\"development-screen-not-certified\","
            << "\"library\":\"trueform\",\"op\":\"decimate\",\"mode\":\"" << mode
            << "\",\"copies\":" << copies << ",\"ratio\":" << ratio
            << ",\"source_vertices\":" << vertices << ",\"source_faces\":" << faces
            << ",\"output_vertices\":" << output_vertices
            << ",\"output_faces\":" << output_faces << ",\"warmups\":" << warmups
            << ",\"samples\":" << samples << ",\"first_ms\":" << first
            << ",\"median_ms\":" << quantile(times, 0.5)
            << ",\"p95_ms\":" << quantile(times, 0.95)
            << ",\"p99_ms\":" << quantile(times, 0.99) << "}\n";
  if (argc == 7) {
    auto [result, he] = tf::decimated(meshes[0].polygons(), ratio, config);
    std::ofstream out(argv[6], std::ios::binary);
    if (!out) throw std::runtime_error("cannot write output SFP1");
    const auto put = [&](std::uint32_t word) {
      for (unsigned shift = 0; shift < 32; shift += 8)
        out.put(static_cast<char>((word >> shift) & 0xFF));
    };
    out.write("SFP1", 4);
    put(std::uint32_t(result.points().size()));
    put(std::uint32_t(result.faces().size()));
    put(0);
    put(0);
    for (std::size_t v = 0; v < result.points().size(); ++v)
      for (unsigned axis = 0; axis < 3; ++axis)
        put(std::bit_cast<std::uint32_t>(float(result.points()[v][axis])));
    for (std::size_t f = 0; f < result.faces().size(); ++f)
      for (unsigned corner = 0; corner < 3; ++corner)
        put(std::uint32_t(result.faces()[f][corner]));
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
