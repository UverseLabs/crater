// Development screen: Trueform's colliding triangle pairs between two
// prepared meshes (tf::gather_ids with tf::intersects_f over two AABB trees,
// the second form tagged with a rigid transformation; TBB-parallel dual-tree
// search). Matches BoolCompute's `collision-gpu-screen`: A is the screens'
// deformed sphere (SFP1), B is A scaled by (0.9, 1.1, 1) in f32, placed by
// the screen's exported transformation. Trees are preparation (as
// BoolCompute's `MeshCollider::new`); the timed call gathers every pair of
// every copy and sorts it (BoolCompute returns sorted pairs). Not certified
// evidence.
//
// trueform_collision_pairs_bench INPUT.sfp TRANSFORM.txt COPIES SAMPLES OUTPUT.pairs
//
// TRANSFORM.txt: the 4x4 column-major f32 matrix as 16 decimal numbers.
// OUTPUT.pairs: u64 pair count, then (a, b) u32 pairs, sorted.
// Some Trueform headers rely on <limits> and <cmath> being included first.
#include <cmath>
#include <limits>
#include <trueform/core/intersects.hpp>
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/core/transformation.hpp>
#include <trueform/spatial/aabb_tree.hpp>
#include <trueform/spatial/gather_ids.hpp>
#include <trueform/spatial/policy/tree.hpp>
#include <trueform/spatial/tree_config.hpp>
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
#include <utility>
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

void run(int argc, char** argv) {
  if (argc != 6)
    throw std::runtime_error(
        "usage: trueform_collision_pairs_bench INPUT.sfp TRANSFORM.txt COPIES SAMPLES OUTPUT.pairs");
  const int copies = std::stoi(argv[3]);
  const int samples = std::stoi(argv[4]);
  if (copies < 1 || copies > 64 || samples < 1 || samples > 10000)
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
  std::ifstream transform_input(argv[2]);
  float matrix[16];
  for (float& value : matrix)
    if (!(transform_input >> value)) throw std::runtime_error("bad transform");
  tf::transformation<float, 3> transformation;
  for (int row = 0; row < 3; ++row)
    for (int column = 0; column < 4; ++column) transformation(row, column) = matrix[column * 4 + row];
  oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);

  using Mesh = tf::polygons_buffer<int, float, 3, 3>;
  const auto load = [&](float sx, float sy) {
    Mesh mesh;
    std::size_t c = 20;
    mesh.points_buffer().allocate(vertices);
    mesh.faces_buffer().allocate(faces);
    const float scale[3] = {sx, sy, 1.0f};
    for (std::uint32_t v = 0; v < vertices; ++v)
      for (int axis = 0; axis < 3; ++axis) {
        const std::uint32_t bits = read_u32(data, c);
        float value;
        std::memcpy(&value, &bits, 4);
        mesh.points_buffer()[v][axis] = axis == 2 ? value : value * scale[axis];
      }
    for (std::uint32_t f = 0; f < faces; ++f)
      for (int corner = 0; corner < 3; ++corner) mesh.faces_buffer()[f][corner] = int(read_u32(data, c));
    return mesh;
  };
  using Clock = std::chrono::steady_clock;
  std::vector<Mesh> a_meshes, b_meshes;
  for (int copy = 0; copy < copies; ++copy) {
    a_meshes.push_back(load(1.0f, 1.0f));
    b_meshes.push_back(load(0.9f, 1.1f));
  }
  const auto prepare_start = Clock::now();
  std::vector<tf::aabb_tree<int, float, 3>> a_trees(copies), b_trees(copies);
  for (int copy = 0; copy < copies; ++copy) {
    a_trees[copy].build(a_meshes[copy].polygons(), tf::config_tree(4, 4));
    b_trees[copy].build(b_meshes[copy].polygons(), tf::config_tree(4, 4));
  }
  const double prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - prepare_start).count();

  std::vector<std::vector<std::pair<int, int>>> results(copies);
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy) {
      const auto a_form = a_meshes[copy].polygons() | tf::tag(a_trees[copy]);
      const auto b_form = b_meshes[copy].polygons() | tf::tag(b_trees[copy]) | tf::tag(transformation);
      auto& pairs = results[copy];
      pairs.clear();
      tf::gather_ids(a_form, b_form, tf::intersects_f, std::back_inserter(pairs));
      std::sort(pairs.begin(), pairs.end());
    }
  };
  auto start = Clock::now();
  produce();
  const double one_shot_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  const auto warm_start = Clock::now();
  int warmups = 0;
  for (; warmups < 3 || Clock::now() - warm_start < std::chrono::milliseconds(500); ++warmups) produce();
  std::vector<double> times;
  for (int i = 0; i < samples; ++i) {
    start = Clock::now();
    produce();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  for (int copy = 1; copy < copies; ++copy)
    if (results[copy] != results[0]) throw std::runtime_error("copies differ");
  if (std::filesystem::exists(argv[5])) throw std::runtime_error("refusing to overwrite output");
  std::ofstream out(argv[5], std::ios::binary);
  const std::uint64_t count = results[0].size();
  out.write(reinterpret_cast<const char*>(&count), 8);
  for (const auto& [a, b] : results[0]) {
    const std::uint32_t words[2] = {std::uint32_t(a), std::uint32_t(b)};
    out.write(reinterpret_cast<const char*>(words), 8);
  }
  std::cout << std::setprecision(9) << "{\"schema\":\"boolcompute-trueform-collision-pairs-1\","
            << "\"library\":\"trueform\",\"api\":\"tf::gather_ids(tf::intersects_f)\",\"triangles\":" << faces
            << ",\"copies\":" << copies << ",\"samples\":" << samples << ",\"warmups\":" << warmups
            << ",\"pairs\":" << count << ",\"prepare_ms\":" << prepare_ms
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
