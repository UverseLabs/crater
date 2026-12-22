// Development screen (not a matrix row): a Trueform plane split of COPIES
// copies of one SFP1 mesh, timed per call over all copies.
//
//   trueform_plane_split_screen MESH.sfp COPIES SAMPLES LEVEL MODE
//
// Trueform has no plane-split entry point; its plane split is a cut of the
// signed plane distance field at 0. Each call computes that field for the
// plane z = LEVEL (TBB-parallel) and then, by MODE:
//   embedded: `tf::embedded_isocurves` (one mesh, both sides, faces labeled
//             by side, plus the source face of every output face);
//   isobands: `tf::make_isobands` once per side (band 0 and band 1), each a
//             separate mesh with only its referenced vertices (the closest
//             match to `split_mesh_by_plane`'s two compacted meshes).
// One-hit is the first timed call; then a warmup of at least 3 calls and
// 500 ms, then SAMPLES timed calls. Prints one JSON object.
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/cut/embedded_isocurves.hpp>
#include <trueform/cut/make_isobands.hpp>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>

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

void run(int argc, char** argv) {
  if (argc != 6)
    throw std::runtime_error(
        "usage: trueform_plane_split_screen MESH.sfp COPIES SAMPLES LEVEL MODE");
  const int copies = std::stoi(argv[2]);
  const int samples = std::stoi(argv[3]);
  const float level = std::stof(argv[4]);
  const std::string mode = argv[5];
  if (mode != "embedded" && mode != "isobands")
    throw std::runtime_error("MODE must be embedded or isobands");
  if (copies < 1 || copies > 64 || samples < 1 || samples > 100'000)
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
  std::vector<std::vector<float>> fields(copies, std::vector<float>(vertices));
  const std::array<float, 1> cuts{0.0f};
  const std::array<int, 1> below{0};
  const std::array<int, 1> above{1};
  using Embedded = decltype(tf::embedded_isocurves(
      meshes[0].polygons(), tf::make_range(fields[0]), tf::make_range(cuts)));
  using Band = decltype(tf::make_isobands(meshes[0].polygons(), tf::make_range(fields[0]),
                                          tf::make_range(cuts), tf::make_range(below)));
  std::vector<Embedded> embedded(copies);
  std::vector<Band> negative(copies), positive(copies);
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy) {
      auto& mesh = meshes[copy];
      auto& field = fields[copy];
      // Signed distance to z = level (normal +z).
      oneapi::tbb::parallel_for(
          oneapi::tbb::blocked_range<std::size_t>(0, vertices),
          [&](const oneapi::tbb::blocked_range<std::size_t>& range) {
            for (std::size_t v = range.begin(); v != range.end(); ++v)
              field[v] = mesh.points_buffer()[v][2] - level;
          });
      if (mode == "embedded") {
        embedded[copy] = tf::embedded_isocurves(mesh.polygons(), tf::make_range(field),
                                                tf::make_range(cuts));
      } else {
        negative[copy] = tf::make_isobands(mesh.polygons(), tf::make_range(field),
                                           tf::make_range(cuts), tf::make_range(below));
        positive[copy] = tf::make_isobands(mesh.polygons(), tf::make_range(field),
                                           tf::make_range(cuts), tf::make_range(above));
      }
    }
  };
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  produce();
  const double one_shot_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  std::size_t out_faces = 0, out_points = 0;
  if (mode == "embedded") {
    out_faces = std::get<0>(embedded[0]).faces().size();
    out_points = std::get<0>(embedded[0]).points().size();
  } else {
    out_faces = std::get<0>(negative[0]).faces().size() +
                std::get<0>(positive[0]).faces().size();
    out_points = std::get<0>(negative[0]).points().size() +
                 std::get<0>(positive[0]).points().size();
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
  std::sort(times.begin(), times.end());
  const auto quantile = [&](double q) {
    std::size_t rank = static_cast<std::size_t>(std::ceil(times.size() * q));
    return times[rank == 0 ? 0 : rank - 1];
  };
  std::cout << std::setprecision(17)
            << "{\"library\":\"trueform\",\"op\":\"plane-split-" << mode << "\","
            << "\"copies\":" << copies << ",\"level\":" << level
            << ",\"triangles\":" << faces << ",\"output_faces\":" << out_faces
            << ",\"output_points\":" << out_points << ",\"samples\":" << samples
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
