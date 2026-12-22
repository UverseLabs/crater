// Development screen: Trueform's all-vertex radius neighborhoods
// (tf::make_neighborhoods over the vertex link, TBB-parallel) on an SFP1
// mesh. Trueform grows each neighborhood along mesh edges while the f64
// squared distance to the seed stays within the radius; on the screens'
// spheres that equals the Euclidean ball, which the caller checks against
// PhotonMesh's rows. Not certified evidence.
//
// trueform_radius_neighborhood_bench INPUT.sfp RADIUS COPIES SAMPLES OUTPUT.rows
//
// OUTPUT.rows: u64 vertex count, then per vertex a u32 count and its sorted
// neighbor ids (center excluded).
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/topology/make_neighborhoods.hpp>
#include <trueform/topology/make_vertex_link.hpp>
#include <oneapi/tbb/global_control.h>

#include <algorithm>
#include <cstring>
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
std::uint32_t read_u32(const std::vector<char>& data, std::size_t& cursor) {
  if (cursor > data.size() || data.size() - cursor < 4) throw std::runtime_error("truncated SFP1");
  std::uint32_t result = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    result |= std::uint32_t(static_cast<unsigned char>(data[cursor++])) << shift;
  return result;
}

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = static_cast<std::size_t>(std::ceil(values.size() * q));
  return values[index == 0 ? 0 : index - 1];
}

void write_u32(std::ofstream& out, std::uint32_t value) {
  out.write(reinterpret_cast<const char*>(&value), 4);
}

void run(int argc, char** argv) {
  if (argc != 6)
    throw std::runtime_error(
        "usage: trueform_radius_neighborhood_bench INPUT.sfp RADIUS COPIES SAMPLES OUTPUT.rows");
  const double radius = std::stod(argv[2]);
  const int copies = std::stoi(argv[3]);
  const int samples = std::stoi(argv[4]);
  if (!(radius >= 0) || copies < 1 || copies > 64 || samples < 1 || samples > 10000)
    throw std::runtime_error("arguments outside bounds");
  std::ifstream input(argv[1], std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (data.size() < 20 || std::string_view(data.data(), 4) != "SFP1") throw std::runtime_error("bad SFP1");
  std::size_t cursor = 4;
  const auto vertices = read_u32(data, cursor);
  const auto faces = read_u32(data, cursor);
  (void)read_u32(data, cursor);
  (void)read_u32(data, cursor);
  if (data.size() != 20ULL + 12ULL * vertices + 12ULL * faces) throw std::runtime_error("bad SFP1 size");
  oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);

  using Clock = std::chrono::steady_clock;
  std::vector<tf::polygons_buffer<int, float, 3, 3>> meshes(copies);
  for (auto& mesh : meshes) {
    std::size_t c = 20;
    mesh.points_buffer().allocate(vertices);
    mesh.faces_buffer().allocate(faces);
    for (std::uint32_t v = 0; v < vertices; ++v)
      for (int axis = 0; axis < 3; ++axis)
        {
          const std::uint32_t bits = read_u32(data, c);
          float value;
          std::memcpy(&value, &bits, 4);
          mesh.points_buffer()[v][axis] = value;
        }
    for (std::uint32_t f = 0; f < faces; ++f)
      for (int corner = 0; corner < 3; ++corner)
        mesh.faces_buffer()[f][corner] = int(read_u32(data, c));
  }
  // Vertex links are preparation, as PhotonMesh's VertexNeighborhoodIndex.
  const auto prepare_start = Clock::now();
  std::vector<decltype(tf::make_vertex_link(meshes[0].polygons()))> links;
  for (auto& mesh : meshes) links.push_back(tf::make_vertex_link(mesh.polygons()));
  const double prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - prepare_start).count();

  std::vector<tf::offset_block_buffer<int, int>> results(copies);
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy) {
      const auto points = meshes[copy].points();
      results[copy] = tf::make_neighborhoods(
          links[copy],
          [&points](int seed, int neighbor) {
            const auto a = points[seed];
            const auto b = points[neighbor];
            const double dx = double(b[0]) - double(a[0]);
            const double dy = double(b[1]) - double(a[1]);
            const double dz = double(b[2]) - double(a[2]);
            return dx * dx + dy * dy + dz * dz;
          },
          radius, false);
    }
  };
  auto start = Clock::now();
  produce();
  const double one_shot_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  const auto warm_start = Clock::now();
  for (int i = 0; i < 3 || Clock::now() - warm_start < std::chrono::milliseconds(500); ++i) produce();
  std::vector<double> times;
  for (int i = 0; i < samples; ++i) {
    start = Clock::now();
    produce();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  if (std::filesystem::exists(argv[5])) throw std::runtime_error("refusing to overwrite output");
  std::ofstream out(argv[5], std::ios::binary);
  const std::uint64_t count = results[0].size();
  out.write(reinterpret_cast<const char*>(&count), 8);
  std::uint64_t entries = 0;
  for (std::size_t v = 0; v < results[0].size(); ++v) {
    std::vector<int> ids(results[0][v].begin(), results[0][v].end());
    std::sort(ids.begin(), ids.end());
    write_u32(out, std::uint32_t(ids.size()));
    for (int id : ids) write_u32(out, std::uint32_t(id));
    entries += ids.size();
  }
  std::cout << std::setprecision(9) << "{\"schema\":\"photonmesh-trueform-radius-neighborhoods-1\","
            << "\"library\":\"trueform\",\"api\":\"tf::make_neighborhoods\",\"vertices\":" << vertices
            << ",\"radius\":" << radius << ",\"copies\":" << copies << ",\"samples\":" << samples
            << ",\"entries\":" << entries << ",\"prepare_ms\":" << prepare_ms
            << ",\"one_shot_ms\":" << one_shot_ms << ",\"median_ms\":" << quantile(times, 0.5)
            << ",\"p95_ms\":" << quantile(times, 0.95) << ",\"p99_ms\":" << quantile(times, 0.99)
            << ",\"revision\":\"" << TF_BENCH_TRUEFORM_REVISION << "\"}\n";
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
