// Development screen: Trueform point-cloud kNN (tf::neighbor_search with a
// tf::nearest_neighbors buffer on a tf::aabb_tree, arity 4 and leaf size 4
// as in Trueform's own kNN benchmark), TBB-parallel over the queries, for
// COPIES independent clouds. Tree builds are preparation. Not certified
// evidence.
//
// trueform_knn_bench INPUT.knn COPIES SAMPLES
//
// INPUT.knn (written by `knn-gpu-screen` with BOOLCOMPUTE_KNN_DUMP): "KNN1",
// u32 points, u32 queries, u32 k, points and queries as f32 xyz, then the
// CPU reference rows, k (u32 index, f32 squared distance) per query.
// Every timed call's rows are checked against the reference after timing:
// each rank's squared distance within 1e-5 (relative) of the CPU's.
#include <trueform/trueform.hpp>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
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
  if (cursor > data.size() || data.size() - cursor < 4) throw std::runtime_error("truncated KNN1");
  std::uint32_t result = 0;
  std::memcpy(&result, data.data() + cursor, 4);
  cursor += 4;
  return result;
}

float read_f32(const std::vector<char>& data, std::size_t& cursor) {
  const std::uint32_t bits = read_u32(data, cursor);
  float value;
  std::memcpy(&value, &bits, 4);
  return value;
}

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = static_cast<std::size_t>(std::ceil(values.size() * q));
  return values[index == 0 ? 0 : index - 1];
}

constexpr std::size_t kMaxK = 32;

void run(int argc, char** argv) {
  if (argc != 4) throw std::runtime_error("usage: trueform_knn_bench INPUT.knn COPIES SAMPLES");
  const int copies = std::stoi(argv[2]);
  const int samples = std::stoi(argv[3]);
  if (copies < 1 || copies > 64 || samples < 1 || samples > 100000)
    throw std::runtime_error("arguments outside bounds");
  std::ifstream input(argv[1], std::ios::binary);
  if (!input) throw std::runtime_error("cannot open KNN1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (data.size() < 16 || std::string_view(data.data(), 4) != "KNN1") throw std::runtime_error("bad KNN1");
  std::size_t cursor = 4;
  const auto point_count = read_u32(data, cursor);
  const auto query_count = read_u32(data, cursor);
  const auto k = read_u32(data, cursor);
  if (k < 1 || k > kMaxK) throw std::runtime_error("k outside 1..=32");
  if (data.size() != 16ULL + 12ULL * point_count + 12ULL * query_count + 8ULL * query_count * k)
    throw std::runtime_error("bad KNN1 size");
  oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);

  std::vector<tf::points_buffer<float, 3>> clouds(copies);
  {
    std::vector<float> xyz(3ULL * point_count);
    for (auto& value : xyz) value = read_f32(data, cursor);
    for (auto& cloud : clouds) {
      cloud.allocate(point_count);
      for (std::uint32_t p = 0; p < point_count; ++p)
        for (int axis = 0; axis < 3; ++axis) cloud[p][axis] = xyz[3ULL * p + axis];
    }
  }
  std::vector<tf::point<float, 3>> queries(query_count);
  for (auto& query : queries)
    for (int axis = 0; axis < 3; ++axis) query[axis] = read_f32(data, cursor);
  std::vector<float> reference(std::size_t(query_count) * k);
  for (auto& value : reference) {
    (void)read_u32(data, cursor);
    value = read_f32(data, cursor);
  }

  using Clock = std::chrono::steady_clock;
  const auto prepare_start = Clock::now();
  std::vector<tf::aabb_tree<int, float, 3>> trees(copies);
  for (int copy = 0; copy < copies; ++copy) trees[copy].build(clouds[copy].points(), tf::config_tree(4, 4));
  const double prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - prepare_start).count();

  // Rows: k (index, squared distance) per query, padded with (-1, inf).
  std::vector<std::vector<std::pair<int, float>>> rows(copies, std::vector<std::pair<int, float>>(std::size_t(query_count) * k));
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy) {
      auto form = clouds[copy].points() | tf::tag(trees[copy]);
      auto& out = rows[copy];
      oneapi::tbb::parallel_for(
          oneapi::tbb::blocked_range<std::uint32_t>(0, query_count),
          [&](const oneapi::tbb::blocked_range<std::uint32_t>& range) {
            std::array<tf::nearest_neighbor<int, float, 3>, kMaxK> buffer;
            for (std::uint32_t q = range.begin(); q != range.end(); ++q) {
              auto knn = tf::make_nearest_neighbors(buffer.begin(), k);
              tf::neighbor_search(form, queries[q], knn);
              std::size_t rank = 0;
              for (const auto& neighbor : knn)
                out[std::size_t(q) * k + rank++] = {neighbor.element, neighbor.metric()};
              for (; rank < k; ++rank)
                out[std::size_t(q) * k + rank] = {-1, std::numeric_limits<float>::infinity()};
            }
          });
    }
  };
  auto start = Clock::now();
  produce();
  const double one_shot_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  const auto warm_start = Clock::now();
  for (int i = 0; i < 20 || Clock::now() - warm_start < std::chrono::milliseconds(500); ++i) produce();
  std::vector<double> times;
  for (int i = 0; i < samples; ++i) {
    start = Clock::now();
    produce();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::size_t mismatches = 0;
  for (const auto& copy_rows : rows)
    for (std::size_t i = 0; i < reference.size(); ++i) {
      const double expected = reference[i];
      const double actual = copy_rows[i].second;
      if (!(std::abs(expected - actual) <= 1.0e-5 * std::max(expected, 1.0e-6))) ++mismatches;
    }
  std::cout << std::setprecision(9) << "{\"schema\":\"photonmesh-trueform-knn-1\","
            << "\"library\":\"trueform\",\"api\":\"tf::neighbor_search+tf::nearest_neighbors\","
            << "\"tree\":\"aabb_tree config_tree(4,4)\",\"points\":" << point_count
            << ",\"queries\":" << query_count << ",\"k\":" << k << ",\"copies\":" << copies
            << ",\"samples\":" << samples << ",\"distance_mismatches\":" << mismatches
            << ",\"prepare_ms\":" << prepare_ms << ",\"one_shot_ms\":" << one_shot_ms
            << ",\"median_ms\":" << quantile(times, 0.5) << ",\"p95_ms\":" << quantile(times, 0.95)
            << ",\"p99_ms\":" << quantile(times, 0.99) << ",\"revision\":\""
            << TF_BENCH_TRUEFORM_REVISION << "\"}\n";
  if (mismatches != 0) throw std::runtime_error("kNN distances differ from the CPU reference");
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
