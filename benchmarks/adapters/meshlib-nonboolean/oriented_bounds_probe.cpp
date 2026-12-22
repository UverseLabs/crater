// Native MeshLib PCA basis plus the adapter-owned tight projection required to
// return a complete box. The 2-argument mode is an untimed capability probe;
// the 3-argument mode is a fresh-operation timing producer. Neither alone is
// an equivalence certificate; independent OBT1 validation is mandatory.
#include <MRMesh/MRBestFit.h>
#include "../common/refit_sha256.hpp"
#include <algorithm>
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
constexpr unsigned warmup_count = 20, thread_count = 16;

double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::uint64_t little(const std::vector<std::uint8_t>& bytes, std::size_t at, unsigned count) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < count; ++i) value |= std::uint64_t(bytes[at + i]) << (8 * i);
  return value;
}

void append(std::vector<std::uint8_t>& bytes, std::uint64_t value, unsigned count) {
  for (unsigned i = 0; i < count; ++i) bytes.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

std::vector<std::uint8_t> read_bytes(const char* name) {
  std::ifstream input(name, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("cannot read OBP1 input");
  const auto length = input.tellg();
  if (length < 12 || length > 12 + 1'000'000 * 12)
    throw std::runtime_error("OBP1 input outside resource limit");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
    throw std::runtime_error("truncated OBP1 input");
  return bytes;
}

double dot(const MR::Vector3d& a, const MR::Vector3d& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

void write_exclusive(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
#ifdef _WIN32
  const int descriptor = _wopen(path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
  const int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
#endif
  if (descriptor < 0) throw std::runtime_error("cannot exclusively create OBT1 trace");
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
  if (!okay) throw std::runtime_error("OBT1 trace write failed; partial file retained");
}

Box bounds(const std::vector<MR::Vector3d>& points) {
  MR::PointAccumulator accumulator;
  for (const auto& point : points) accumulator.addPoint(point);
  MR::Vector3d centroid, eigenvalues;
  MR::Matrix3d eigenvectors;
  if (!accumulator.getCenteredCovarianceEigen(centroid, eigenvectors, eigenvalues))
    throw std::runtime_error("native MeshLib covariance eigen solve failed");
  std::array<MR::Vector3d, 3> axes{eigenvectors[0], eigenvectors[1], eigenvectors[2]};
  std::array<double, 3> minima{
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity()};
  std::array<double, 3> maxima{
    -std::numeric_limits<double>::infinity(),
    -std::numeric_limits<double>::infinity(),
    -std::numeric_limits<double>::infinity()};
  // MeshLib returns an eigenframe, not the tight OBB. The projection below is
  // explicitly adapter-owned and remains INSIDE every timed operation.
  for (const auto& point : points) {
    const MR::Vector3d delta{point.x - centroid.x, point.y - centroid.y, point.z - centroid.z};
    for (unsigned axis = 0; axis < 3; ++axis) {
      const double projection = dot(delta, axes[axis]);
      minima[axis] = std::min(minima[axis], projection);
      maxima[axis] = std::max(maxima[axis], projection);
    }
  }
  Box box{};
  for (unsigned coordinate = 0; coordinate < 3; ++coordinate) {
    box[coordinate] = centroid[coordinate];
    for (unsigned axis = 0; axis < 3; ++axis) {
      box[coordinate] += axes[axis][coordinate] * ((minima[axis] + maxima[axis]) * 0.5);
      box[3 + axis * 3 + coordinate] = axes[axis][coordinate];
      box[12 + axis] = (maxima[axis] - minima[axis]) * 0.5;
    }
  }
  for (double value : box)
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite native result");
  return box;
}
}

int main(int argc, char** argv) {
  try {
    if (argc != 3 && argc != 4)
      throw std::runtime_error("usage: meshlib_oriented_bounds_probe INPUT.obp [SAMPLES] OUTPUT.obt");
    const bool timed = argc == 4;
    unsigned samples = 0;
    if (timed) {
      const std::string sample_text = argv[2];
      const auto parsed = std::from_chars(sample_text.data(), sample_text.data() + sample_text.size(), samples);
      if (parsed.ec != std::errc{} || parsed.ptr != sample_text.data() + sample_text.size()
          || samples < 1 || samples > 10000)
        throw std::runtime_error("samples must be 1..10000");
    }
    const auto output_path = std::filesystem::u8path(argv[timed ? 3 : 2]);
    if (std::filesystem::exists(std::filesystem::symlink_status(output_path)))
      throw std::runtime_error("output path already exists");
    const auto bytes = read_bytes(argv[1]);
    bc_refit::sha256 input_hash;
    input_hash.add(bytes);
    if (std::memcmp(bytes.data(), "OBP1", 4) != 0) throw std::runtime_error("bad OBP1 magic");
    const auto count = little(bytes, 4, 8);
    if (count < 4 || count > 1'000'000 || bytes.size() != 12 + count * 12)
      throw std::runtime_error("bad OBP1 count or length");
    std::vector<MR::Vector3d> points;
    const auto preparation_start = Clock::now();
    points.reserve(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < count; ++i) {
      double xyz[3];
      for (unsigned axis = 0; axis < 3; ++axis) {
        const auto bits = static_cast<std::uint32_t>(little(bytes, 12 + i * 12 + axis * 4, 4));
        float coordinate;
        std::memcpy(&coordinate, &bits, 4);
        if (!std::isfinite(coordinate)) throw std::runtime_error("nonfinite point");
        xyz[axis] = coordinate;
      }
      points.emplace_back(xyz[0], xyz[1], xyz[2]);
    }
    const double preparation_ms = milliseconds(preparation_start);
    std::vector<Box> boxes;
    boxes.reserve(timed ? samples + warmup_count + 1 : 1);
    std::vector<double> warm_ms;
    warm_ms.reserve(samples);
    const auto first_start = Clock::now();
    boxes.push_back(bounds(points));
    const double one_shot_ms = milliseconds(first_start);
    for (unsigned i = 0; i < samples + (timed ? warmup_count : 0); ++i) {
      const auto start = Clock::now();
      boxes.push_back(bounds(points));
      const double elapsed = milliseconds(start);
      if (i >= warmup_count) warm_ms.push_back(elapsed);
    }
    std::vector<std::uint8_t> trace{'O', 'B', 'T', '1'};
    trace.reserve(12 + boxes.size() * 15 * 8);
    append(trace, boxes.size(), 8);
    for (const auto& box : boxes) {
      for (double value : box) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, 8);
        append(trace, bits, 8);
      }
    }
    bc_refit::sha256 trace_hash;
    trace_hash.add(trace);
    write_exclusive(output_path, trace);
    if (!timed) {
      std::cout << "{\"schema\":\"photonmesh-meshlib-pca-probe-1\",\"points\":" << count
                << ",\"library_revision\":\"" << MESHLIB_BENCH_REVISION
                << "\",\"adapter_revision\":\"" << MESHLIB_BENCH_ADAPTER_REVISION
                << "\",\"adapter_projection\":true,\"timed\":false}\n";
    } else {
      std::cout << std::setprecision(17)
        << "{\"schema\":\"photonmesh-oriented-bounds-screen-1\",\"library\":\"meshlib\","
        << "\"evidence_status\":\"development-not-certified\",\"count\":" << count
        << ",\"samples\":" << samples << ",\"threads\":" << thread_count
        << ",\"warmup\":" << warmup_count << ",\"outputs_checked\":" << boxes.size()
        << ",\"trace_count\":" << boxes.size()
        << ",\"validation\":\"all-call-finite-nonnegative-extents-trace-v1\""
        << ",\"scope\":\"full-dimensional-point-pca-box-geometry-only\""
        << ",\"timed_scope\":\"native-point-pca-plus-adapter-tight-projection\""
        << ",\"adapter_owned_projection\":true"
        << ",\"input_format\":\"OBP1-count-u64-points-f32le-v1\""
        << ",\"output_format\":\"OBT1-count-u64-boxes-15-f64le-v1\""
        << ",\"output_layout\":\"center-xyz-axes-axis-major-xyz-half-extents-xyz\""
        << ",\"input_sha256\":\"" << input_hash.hex() << "\""
        << ",\"trace_sha256\":\"" << trace_hash.hex() << "\""
        << ",\"configured_library_revision\":\"" << MESHLIB_BENCH_REVISION << "\""
        << ",\"configured_adapter_revision\":\"" << MESHLIB_BENCH_ADAPTER_REVISION << "\""
        << ",\"configured_build_configuration\":\"" << MESHLIB_BENCH_BUILD_CONFIGURATION << "\""
        << ",\"configured_build_flags\":\"" << MESHLIB_BENCH_BUILD_FLAGS << "\""
        << ",\"preparation_ms\":" << preparation_ms
        << ",\"one_shot_ms\":" << one_shot_ms << ",\"warm_ms\":[";
      for (std::size_t i = 0; i < warm_ms.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << warm_ms[i];
      }
      std::cout << "]}\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
