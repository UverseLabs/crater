// Development timing producer. Stability is not an equivalence certificate.
#include <trueform/core/point.hpp>
#include <trueform/core/points.hpp>
#include <trueform/core/frame.hpp>
#include <trueform/core/policy/frame.hpp>
#include <trueform/geometry/fit_similarity_alignment.hpp>
#include <oneapi/tbb/global_control.h>
#include "../common/refit_sha256.hpp"
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cwchar>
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
using Matrix = std::array<float, 16>;
using Points = std::vector<tf::point<double, 3>>;
using SourceFrame = tf::frame<double, 3>;
constexpr std::size_t header_bytes = 140, max_pairs = 4000000;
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
  if (!file) throw std::runtime_error("cannot open paired input");
  const auto length = file.tellg();
  if (length < std::streamoff(header_bytes) || length > std::streamoff(header_bytes + max_pairs * 24))
    throw std::runtime_error("paired input size outside resource limit");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
    throw std::runtime_error("truncated paired input");
  if (file.peek() != std::char_traits<char>::eof()) throw std::runtime_error("input changed length while reading");
  return bytes;
}

void decode(const std::vector<std::uint8_t>& bytes, Points& source, Points& target) {
  if (bytes.size() < header_bytes || std::memcmp(bytes.data(), "SFP1", 4) != 0)
    throw std::runtime_error("invalid paired input header");
  const auto count = little(bytes, 4, 8);
  if (count < 4 || count > max_pairs || bytes.size() != header_bytes + count * 24)
    throw std::runtime_error("invalid paired input count or length");
  // Validate fixture metadata but never use it to compute the fitted transform.
  for (unsigned i = 0; i < 16; ++i) {
    const auto bits = little(bytes, 12 + i * 8, 8);
    double value;
    std::memcpy(&value, &bits, 8);
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite expected transform");
  }
  source.resize(static_cast<std::size_t>(count));
  target.resize(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < count; ++i) {
    for (unsigned k = 0; k < 6; ++k) {
      const auto bits = static_cast<std::uint32_t>(little(bytes, header_bytes + i * 24 + k * 4, 4));
      float value;
      std::memcpy(&value, &bits, 4);
      if (!std::isfinite(value)) throw std::runtime_error("nonfinite paired coordinate");
      (k < 3 ? source[i][k] : target[i][k - 3]) = double(value);
    }
  }
}

// Trueform 0.9.17 averages cross-covariance by N but compares it with an
// unnormalized source variance. Representing the same world points with this
// uniform frame puts the matching 1/N factor into that local variance.
SourceFrame represent_source_with_uniform_frame(Points& source) {
  const double frame_scale = std::sqrt(static_cast<double>(source.size()));
  const double local_scale = 1.0 / frame_scale;
  for (auto& point : source)
    for (unsigned axis = 0; axis < 3; ++axis) point[axis] /= frame_scale;

  auto world_from_local = tf::make_identity_transformation<double, 3>();
  auto local_from_world = tf::make_identity_transformation<double, 3>();
  for (unsigned axis = 0; axis < 3; ++axis) {
    world_from_local(axis, axis) = frame_scale;
    local_from_world(axis, axis) = local_scale;
  }
  return tf::make_frame(world_from_local, local_from_world);
}

// Keep the actual native solver and result conversion inside every timed call.
Matrix fit(const Points& source, const SourceFrame& source_frame, const Points& target) {
  const auto framed_source = tf::make_points(source) | tf::tag(source_frame);
  const auto transform = tf::fit_similarity_alignment(framed_source, tf::make_points(target));
  Matrix matrix{};
  for (unsigned row = 0; row < 3; ++row)
    for (unsigned col = 0; col < 4; ++col) matrix[row * 4 + col] = float(transform(row, col));
  matrix[15] = 1; // Native affine 3x4 output represented as a homogeneous matrix.
  return matrix;
}

void check(const Matrix& matrix, const Matrix* reference) {
  for (unsigned i = 0; i < 16; ++i) {
    if (!std::isfinite(matrix[i])) throw std::runtime_error("nonfinite fitted transform");
    if (reference && std::memcmp(&matrix[i], &(*reference)[i], sizeof(float)) != 0) {
      std::uint32_t actual_bits, reference_bits;
      std::memcpy(&actual_bits, &matrix[i], 4);
      std::memcpy(&reference_bits, &(*reference)[i], 4);
      throw std::runtime_error("fitted transform is not bitwise stable across calls: element "
        + std::to_string(i) + ", reference bits " + std::to_string(reference_bits)
        + ", actual bits " + std::to_string(actual_bits));
    }
  }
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
  if (descriptor < 0) throw std::runtime_error("cannot exclusively create output sidecar");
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
  if (!okay) throw std::runtime_error("output sidecar write failed; partial file retained");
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
    if (argc != 4 && argc != 5)
      throw std::runtime_error("usage: trueform_similarity_fit_bench INPUT.sfp SAMPLES OUTPUT.bcv [TRACE.rft]");
    const bool tracing = argc == 5;
    unsigned samples = 0;
    const std::string text = argv[2];
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), samples);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || samples < 1 || samples > 10000)
      throw std::runtime_error("samples must be 1..10000");
    const auto output_path = std::filesystem::u8path(argv[3]);
    if (std::filesystem::exists(std::filesystem::symlink_status(output_path)))
      throw std::runtime_error("output path already exists");
    std::filesystem::path trace_path;
    if (tracing) {
      trace_path = std::filesystem::u8path(argv[4]);
      if (std::filesystem::exists(std::filesystem::symlink_status(trace_path)))
        throw std::runtime_error("trace path already exists");
      const auto output_resolved = std::filesystem::weakly_canonical(std::filesystem::absolute(output_path));
      const auto trace_resolved = std::filesystem::weakly_canonical(std::filesystem::absolute(trace_path));
#ifdef _WIN32
      const bool same_path = _wcsicmp(output_resolved.c_str(), trace_resolved.c_str()) == 0;
#else
      const bool same_path = output_resolved == trace_resolved;
#endif
      if (same_path) throw std::runtime_error("trace and output must have different paths");
    }
    const auto bytes = read_input(std::filesystem::u8path(argv[1]));
    bc_refit::sha256 input_hash;
    input_hash.add(bytes);
    oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);
    Points source, target;
    const auto preparation_start = Clock::now();
    decode(bytes, source, target);
    const SourceFrame source_frame = represent_source_with_uniform_frame(source);
    const double preparation_ms = milliseconds(preparation_start);
    std::vector<Matrix> trace;
    if (tracing) trace.reserve(samples + 21);
    const auto first_start = Clock::now();
    const Matrix first = fit(source, source_frame, target);
    const double one_shot_ms = milliseconds(first_start);
    check(first, nullptr);
    if (tracing) trace.push_back(first);
    Matrix final = first;
    std::vector<double> warm_ms;
    warm_ms.reserve(samples);
    for (unsigned i = 0; i < samples + 20; ++i) {
      const auto start = Clock::now();
      const Matrix result = fit(source, source_frame, target);
      const double elapsed = milliseconds(start);
      check(result, tracing ? nullptr : &first);
      if (tracing) trace.push_back(result);
      if (i >= 20) warm_ms.push_back(elapsed);
      final = result;
    }
    std::vector<std::uint8_t> output{'B', 'C', 'V', '1'};
    append(output, 14, 4);
    append(output, 1, 8);
    for (float value : final) {
      std::uint32_t bits;
      std::memcpy(&bits, &value, 4);
      append(output, bits, 4);
    }
    bc_refit::sha256 file_hash, exact_hash;
    file_hash.add(output);
    for (std::size_t i = 8; i < output.size(); ++i) exact_hash.add_byte(output[i]);
    write_exclusive(output_path, output);
    std::string trace_sha256;
    if (tracing) {
      std::vector<std::uint8_t> trace_bytes{'R', 'F', 'T', '1'};
      trace_bytes.reserve(12 + trace.size() * 64);
      append(trace_bytes, trace.size(), 8);
      for (const auto& matrix : trace) {
        for (float value : matrix) {
          std::uint32_t bits;
          std::memcpy(&bits, &value, 4);
          append(trace_bytes, bits, 4);
        }
      }
      bc_refit::sha256 trace_hash;
      trace_hash.add(trace_bytes);
      trace_sha256 = trace_hash.hex();
      write_exclusive(trace_path, trace_bytes);
    }
    std::cout << std::setprecision(17)
      << "{\"schema\":\"photonmesh-similarity-fit-screen-1\",\"library\":\"trueform\","
      << "\"evidence_status\":\"development-not-certified\",\"count\":" << source.size()
      << ",\"samples\":" << samples << ",\"threads\":16,\"warmup\":20,\"outputs_checked\":" << samples + 21
      << ",\"validation\":" << json_string(tracing ? "all-call-finite-trace-v1" : "all-call-bitwise-stability-v1")
      << ",\"input_format\":\"SFP1-count-u64-transform-f64-paired-f32le-v1\""
      << ",\"source_representation\":\"uniform-frame-sqrt-count-local-divided-v1\""
      << ",\"input_sha256\":" << json_string(input_hash.hex())
      << ",\"output_exact_sha256\":" << json_string(exact_hash.hex())
      << ",\"output_sidecar_sha256\":" << json_string(file_hash.hex())
      << ",\"output_kind\":\"ordered-rigid-transform\",\"matrix_layout\":\"row-major-f32\""
      << ",\"configured_library_version\":" << json_string(TF_BENCH_TRUEFORM_VERSION)
      << ",\"configured_library_revision\":" << json_string(TF_BENCH_TRUEFORM_REVISION)
      << ",\"configured_adapter_revision\":" << json_string(TF_BENCH_ADAPTER_REVISION)
      << ",\"configured_build_configuration\":" << json_string(TF_BENCH_BUILD_CONFIGURATION)
      << ",\"configured_build_flags\":" << json_string(TF_BENCH_BUILD_FLAGS)
      << ",\"preparation_ms\":" << preparation_ms << ",\"one_shot_ms\":" << one_shot_ms << ",\"warm_ms\":[";
    for (std::size_t i = 0; i < warm_ms.size(); ++i) { if (i) std::cout << ','; std::cout << warm_ms[i]; }
    std::cout << "],\"matrix\":[";
    for (unsigned i = 0; i < 16; ++i) { if (i) std::cout << ','; std::cout << final[i]; }
    std::cout << ']';
    if (tracing) std::cout << ",\"trace_sha256\":" << json_string(trace_sha256) << ",\"trace_count\":" << trace.size();
    std::cout << "}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
