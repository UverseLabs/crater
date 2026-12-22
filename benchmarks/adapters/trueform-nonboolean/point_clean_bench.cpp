// Development screen: Trueform's exact duplicate-point removal with an index
// map (tf::cleaned(points, tf::return_index_map): TBB parallel sort of ids by
// coordinates, then one labeling sweep) on a PTS1 cloud. Unique points come
// in coordinate order with an arbitrary member as representative, while
// PhotonMesh numbers outputs by lowest source; the caller checks that both
// partitions are identical. Not certified evidence.
//
// trueform_point_clean_bench INPUT.pts COPIES SAMPLES OUTPUT.map
//
// INPUT.pts: "PTS1", u32 count, count x 3 little-endian f32.
// OUTPUT.map: u32 unique count, then the output id of every source.
#include <trueform/clean/points.hpp>
#include <trueform/core/points_buffer.hpp>
#include <oneapi/tbb/global_control.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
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
  if (cursor > data.size() || data.size() - cursor < 4) throw std::runtime_error("truncated PTS1");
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
  if (argc != 5)
    throw std::runtime_error("usage: trueform_point_clean_bench INPUT.pts COPIES SAMPLES OUTPUT.map");
  const int copies = std::stoi(argv[2]);
  const int samples = std::stoi(argv[3]);
  if (copies < 1 || copies > 64 || samples < 1 || samples > 10000)
    throw std::runtime_error("arguments outside bounds");
  std::ifstream input(argv[1], std::ios::binary);
  if (!input) throw std::runtime_error("cannot open PTS1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (data.size() < 8 || std::string_view(data.data(), 4) != "PTS1") throw std::runtime_error("bad PTS1");
  std::size_t cursor = 4;
  const auto count = read_u32(data, cursor);
  if (data.size() != 8ULL + 12ULL * count) throw std::runtime_error("bad PTS1 size");
  oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);

  using Clock = std::chrono::steady_clock;
  std::vector<tf::points_buffer<float, 3>> clouds(copies);
  for (auto& cloud : clouds) {
    cloud.allocate(count);
    std::memcpy(cloud.data_buffer().begin(), data.data() + 8, 12ULL * count);
  }
  using Result = decltype(tf::cleaned(clouds[0].points(), tf::return_index_map));
  std::vector<Result> results(copies);
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy)
      results[copy] = tf::cleaned(clouds[copy].points(), tf::return_index_map);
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
  if (std::filesystem::exists(argv[4])) throw std::runtime_error("refusing to overwrite output");
  std::ofstream out(argv[4], std::ios::binary);
  const auto& map = results[0].second;
  const auto unique = std::uint32_t(results[0].first.size());
  write_u32(out, unique);
  for (std::uint32_t source = 0; source < count; ++source) write_u32(out, std::uint32_t(map.f()[source]));
  std::cout << std::setprecision(9) << "{\"schema\":\"photonmesh-trueform-point-clean-1\","
            << "\"library\":\"trueform\",\"api\":\"tf::cleaned(points, tf::return_index_map)\",\"points\":"
            << count << ",\"unique\":" << unique << ",\"copies\":" << copies << ",\"samples\":" << samples
            << ",\"one_shot_ms\":" << one_shot_ms << ",\"median_ms\":" << quantile(times, 0.5)
            << ",\"p95_ms\":" << quantile(times, 0.95) << ",\"p99_ms\":" << quantile(times, 0.99)
            << ",\"trueform_version\":\"" << TF_BENCH_TRUEFORM_VERSION << "\",\"trueform_revision\":\""
            << TF_BENCH_TRUEFORM_REVISION << "\",\"build_flags\":\"" << TF_BENCH_BUILD_FLAGS << "\"}\n";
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
