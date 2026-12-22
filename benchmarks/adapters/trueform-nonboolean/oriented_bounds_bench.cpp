// Development timing producer. Finite outputs are not an equivalence certificate.
// Scope: full-dimensional point PCA box geometry, not the rich PhotonMesh API.
#include <trueform/core/point.hpp>
#include <trueform/core/points.hpp>
#include <trueform/core/obb_from.hpp>
#include <oneapi/tbb/global_control.h>
#include "../common/refit_sha256.hpp"
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Box = std::array<double, 15>;
using Points = std::vector<tf::point<double, 3>>;
constexpr std::size_t header_bytes = 12, max_points = 1000000;
constexpr unsigned warmup_count = 20, thread_count = 16;
static_assert(sizeof(float) == 4 && sizeof(double) == 8
              && std::numeric_limits<float>::is_iec559
              && std::numeric_limits<double>::is_iec559);

double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::uint64_t little(const std::vector<std::uint8_t>& bytes, std::size_t offset, unsigned size) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < size; ++i) value |= std::uint64_t(bytes[offset + i]) << (8 * i);
  return value;
}

std::vector<std::uint8_t> read_input(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open point input");
  const auto length = file.tellg();
  if (length < std::streamoff(header_bytes) || length > std::streamoff(header_bytes + max_points * 12))
    throw std::runtime_error("point input size outside resource limit");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
    throw std::runtime_error("truncated point input");
  if (file.peek() != std::char_traits<char>::eof()) throw std::runtime_error("input changed length while reading");
  return bytes;
}

void decode(const std::vector<std::uint8_t>& bytes, Points& points) {
  if (bytes.size() < header_bytes || std::memcmp(bytes.data(), "OBP1", 4) != 0)
    throw std::runtime_error("invalid point input header");
  const auto count = little(bytes, 4, 8);
  if (count < 4 || count > max_points || bytes.size() != header_bytes + count * 12)
    throw std::runtime_error("invalid point input count or length");
  // Full dimensionality and spectral conditioning belong to the independent
  // fixture validator. No covariance or box is prepared here.
  points.resize(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < count; ++i) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      const auto bits = static_cast<std::uint32_t>(little(bytes, header_bytes + i * 12 + axis * 4, 4));
      float value;
      std::memcpy(&value, &bits, 4);
      if (!std::isfinite(value)) throw std::runtime_error("nonfinite point coordinate");
      points[i][axis] = double(value);
    }
  }
}

// Time the complete native point PCA construction and constant-size output
// conversion. Preserve the native axis order and signs without recomputing any
// geometry. Polygon covariance would weight vertex occurrences differently.
Box bounds(const Points& points) {
  const auto native = tf::obb_from(tf::make_points(points));
  Box box{};
  for (unsigned coordinate = 0; coordinate < 3; ++coordinate) {
    box[coordinate] = native.origin[coordinate];
    for (unsigned axis = 0; axis < 3; ++axis) {
      box[coordinate] += native.axes[axis][coordinate] * (native.extent[axis] * 0.5);
      box[3 + axis * 3 + coordinate] = native.axes[axis][coordinate];
    }
    box[12 + coordinate] = native.extent[coordinate] * 0.5;
  }
  return box;
}

void check(const Box& box) {
  for (double value : box)
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite PCA box output");
  for (unsigned axis = 0; axis < 3; ++axis)
    if (box[12 + axis] < 0) throw std::runtime_error("negative PCA box half extent");
}

void append(std::vector<std::uint8_t>& bytes, std::uint64_t value, unsigned count) {
  for (unsigned i = 0; i < count; ++i) bytes.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

// Exclusive creation also protects the input against path aliases and races.
void write_exclusive(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
#ifdef _WIN32
  const int descriptor = _wopen(path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
  const int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
#endif
  if (descriptor < 0) throw std::runtime_error("cannot exclusively create output trace");
  bool okay = true;
  std::size_t offset = 0;
  while (offset < bytes.size()) {
#ifdef _WIN32
    const auto written = _write(descriptor, bytes.data() + offset, static_cast<unsigned>(bytes.size() - offset));
#else
    const auto written = write(descriptor, bytes.data() + offset, bytes.size() - offset);
#endif
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) { okay = false; break; }
    offset += static_cast<std::size_t>(written);
  }
#ifdef _WIN32
  if (_close(descriptor) != 0) okay = false;
#else
  if (close(descriptor) != 0) okay = false;
#endif
  if (!okay) throw std::runtime_error("output trace write failed; partial file retained");
}

std::string json_string(const std::string& value) {
  static constexpr char hex[] = "0123456789abcdef";
  std::string result = "\"";
  for (const unsigned char c : value) {
    if (c == '"' || c == '\\') { result += '\\'; result += char(c); }
    else if (c < 32) { result += "\\u00"; result += hex[c >> 4]; result += hex[c & 15]; }
    else result += char(c);
  }
  return result + '"';
}
}

int main(int argc, char** argv) {
  try {
    if (argc != 4)
      throw std::runtime_error("usage: trueform_oriented_bounds_bench INPUT.obp SAMPLES OUTPUT.obt");
    unsigned samples = 0;
    const std::string text = argv[2];
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), samples);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || samples < 1 || samples > 10000)
      throw std::runtime_error("samples must be 1..10000");
    const auto output_path = std::filesystem::u8path(argv[3]);
    if (std::filesystem::exists(std::filesystem::symlink_status(output_path)))
      throw std::runtime_error("output path already exists");
    const auto bytes = read_input(std::filesystem::u8path(argv[1]));
    bc_refit::sha256 input_hash;
    input_hash.add(bytes);
    oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, thread_count);
    Points points;
    const auto preparation_start = Clock::now();
    decode(bytes, points);
    const double preparation_ms = milliseconds(preparation_start);
    std::vector<Box> trace;
    trace.reserve(samples + warmup_count + 1);
    std::vector<double> warm_ms;
    warm_ms.reserve(samples);
    const auto first_start = Clock::now();
    const Box first = bounds(points);
    const double one_shot_ms = milliseconds(first_start);
    check(first);
    trace.push_back(first);
    for (unsigned i = 0; i < samples + warmup_count; ++i) {
      const auto start = Clock::now();
      const Box result = bounds(points);
      const double elapsed = milliseconds(start);
      check(result);
      trace.push_back(result);
      if (i >= warmup_count) warm_ms.push_back(elapsed);
    }
    std::vector<std::uint8_t> trace_bytes{'O', 'B', 'T', '1'};
    trace_bytes.reserve(12 + trace.size() * 15 * 8);
    append(trace_bytes, trace.size(), 8);
    for (const auto& box : trace) {
      for (double value : box) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, 8);
        append(trace_bytes, bits, 8);
      }
    }
    bc_refit::sha256 trace_hash;
    trace_hash.add(trace_bytes);
    write_exclusive(output_path, trace_bytes);
    std::cout << std::setprecision(17)
      << "{\"schema\":\"photonmesh-oriented-bounds-screen-1\",\"library\":\"trueform\","
      << "\"evidence_status\":\"development-not-certified\",\"count\":" << points.size()
      << ",\"samples\":" << samples << ",\"threads\":" << thread_count << ",\"warmup\":" << warmup_count
      << ",\"outputs_checked\":" << trace.size() << ",\"trace_count\":" << trace.size()
      << ",\"validation\":\"all-call-finite-nonnegative-extents-trace-v1\""
      << ",\"scope\":\"full-dimensional-point-pca-box-geometry-only\""
      << ",\"timed_scope\":\"full-native-point-pca-build-and-constant-size-output-conversion\""
      << ",\"input_format\":\"OBP1-count-u64-points-f32le-v1\""
      << ",\"output_format\":\"OBT1-count-u64-boxes-15-f64le-v1\""
      << ",\"output_layout\":\"center-xyz-axes-axis-major-xyz-half-extents-xyz\""
      << ",\"input_sha256\":" << json_string(input_hash.hex())
      << ",\"trace_sha256\":" << json_string(trace_hash.hex())
      << ",\"configured_library_version\":" << json_string(TF_BENCH_TRUEFORM_VERSION)
      << ",\"configured_library_revision\":" << json_string(TF_BENCH_TRUEFORM_REVISION)
      << ",\"configured_adapter_revision\":" << json_string(TF_BENCH_ADAPTER_REVISION)
      << ",\"configured_build_configuration\":" << json_string(TF_BENCH_BUILD_CONFIGURATION)
      << ",\"configured_build_flags\":" << json_string(TF_BENCH_BUILD_FLAGS)
      << ",\"preparation_ms\":" << preparation_ms << ",\"one_shot_ms\":" << one_shot_ms << ",\"warm_ms\":[";
    for (std::size_t i = 0; i < warm_ms.size(); ++i) { if (i) std::cout << ','; std::cout << warm_ms[i]; }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
