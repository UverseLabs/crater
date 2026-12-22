// Correctness-only native paired-point fit. No timings or repaired transforms.
#include <trueform/core/points.hpp>
#include <trueform/core/point.hpp>
#include <trueform/geometry/fit_rigid_alignment.hpp>
#include <oneapi/tbb/global_control.h>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::string token() {
  std::string value;
  std::cin.width(128);
  if (!(std::cin >> value)) throw std::runtime_error("truncated input");
  return value;
}

static float coordinate() {
  const auto text = token();
  float value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !std::isfinite(value))
    throw std::runtime_error("invalid finite f32 coordinate");
  return value;
}

int main(int argc, char**) {
  try {
    if (argc != 1) throw std::runtime_error("probe takes stdin only");
    const auto text = token();
    unsigned count = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), count);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || count < 3 || count > 4096)
      throw std::runtime_error("count must be 3..4096");
    std::vector<tf::point<double, 3>> source(count), target(count);
    for (unsigned i = 0; i < count; ++i) {
      for (unsigned axis = 0; axis < 3; ++axis) source[i][axis] = double(coordinate());
      for (unsigned axis = 0; axis < 3; ++axis) target[i][axis] = double(coordinate());
    }
    std::string trailing;
    if (std::cin >> trailing) throw std::runtime_error("trailing input");
    oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);
    const auto transform = tf::fit_rigid_alignment(tf::make_points(source), tf::make_points(target));
    std::array<float, 16> matrix{};
    for (unsigned row = 0; row < 3; ++row)
      for (unsigned col = 0; col < 4; ++col) {
        const float value = float(transform(row, col));
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite native output");
        matrix[row * 4 + col] = value;
      }
    matrix[15] = 1; // Native API is affine 3x4; explicit homogeneous serialization.
    std::cout << std::setprecision(9)
      << "{\"schema\":\"photonmesh-rigid-fit-probe-1\",\"library\":\"trueform\","
      << "\"configured_library_revision\":\"" << TF_BENCH_TRUEFORM_REVISION << "\","
      << "\"configured_adapter_revision\":\"" << TF_BENCH_ADAPTER_REVISION << "\","
      << "\"count\":" << count << ",\"matrix_layout\":\"row-major-f32\",\"matrix\":[";
    for (unsigned i = 0; i < 16; ++i) { if (i) std::cout << ','; std::cout << matrix[i]; }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
