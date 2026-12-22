// Fresh native radius-outlier producer. The RFT1 trace requires independent
// validation before a timing may be published in the feature matrix.
#include <MRMesh/MROutlierPoints.h>
#include <MRMesh/MRPointCloud.h>
#include "../common/refit_sha256.hpp"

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
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <cerrno>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t warmups = 20;
constexpr std::size_t max_points = 1'000'000;

std::uint64_t little(const std::vector<std::uint8_t> &bytes,
                     std::size_t offset, unsigned count) {
  std::uint64_t result = 0;
  for (unsigned index = 0; index < count; ++index)
    result |= std::uint64_t(bytes[offset + index]) << (index * 8);
  return result;
}

void append(std::vector<std::uint8_t> &bytes, std::uint64_t value,
            unsigned count) {
  for (unsigned index = 0; index < count; ++index)
    bytes.push_back(static_cast<std::uint8_t>(value >> (index * 8)));
}

std::string hash(const std::vector<std::uint8_t> &bytes) {
  bc_refit::sha256 digest;
  digest.add(bytes);
  return digest.hex();
}

std::vector<std::uint8_t> read_bytes(const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open RFP1 input");
  const auto length = file.tellg();
  if (length < 20 || length > 20 + max_points * 12)
    throw std::runtime_error("RFP1 input outside resource bounds");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char *>(bytes.data()), length))
    throw std::runtime_error("truncated RFP1 input");
  return bytes;
}

void write_exclusive(const std::filesystem::path &path,
                     const std::vector<std::uint8_t> &bytes) {
#ifdef _WIN32
  const int descriptor = _wopen(path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL |
                                               _O_BINARY, _S_IREAD | _S_IWRITE);
#else
  const int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
#endif
  if (descriptor < 0) throw std::runtime_error("RFT1 output already exists or cannot be created");
  std::size_t offset = 0;
  bool okay = true;
  while (offset < bytes.size()) {
#ifdef _WIN32
    const auto length = static_cast<unsigned>(
        std::min<std::size_t>(bytes.size() - offset, 1u << 28));
    const auto written = _write(descriptor, bytes.data() + offset, length);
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
  if (!okay) throw std::runtime_error("could not write complete RFT1 trace");
}

struct Output {
  std::vector<std::uint32_t> counts;
  std::vector<std::uint32_t> inliers;
  std::vector<std::uint32_t> outliers;
};

void run(int argc, char **argv) {
  if (argc != 4) throw std::runtime_error("usage: meshlib_radius_outlier_bench INPUT.rfp SAMPLES OUTPUT.rft");
  const std::string sample_text(argv[2]);
  if (sample_text.empty() ||
      !std::all_of(sample_text.begin(), sample_text.end(),
                   [](char value) { return value >= '0' && value <= '9'; }))
    throw std::runtime_error("invalid sample count");
  const auto samples = std::stoul(sample_text);
  if (samples < 1 || samples > 10'000)
    throw std::runtime_error("samples must be 1..10000");
  const auto input = read_bytes(argv[1]);
  if (!std::equal(input.begin(), input.begin() + 4, "RFP1"))
    throw std::runtime_error("invalid RFP1 header");
  const auto count = little(input, 4, 8);
  if (count < 2 || count > max_points || input.size() != 20 + count * 12)
    throw std::runtime_error("invalid RFP1 point count or length");
  const auto radius = std::bit_cast<float>(static_cast<std::uint32_t>(little(input, 12, 4)));
  const auto minimum = static_cast<std::uint32_t>(little(input, 16, 4));
  if (!std::isfinite(radius) || radius <= 0 || minimum < 1 || minimum > 255)
    throw std::runtime_error("radius or threshold outside comparison contract");

  const auto prep_start = Clock::now();
  MR::PointCloud cloud;
  cloud.points.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    std::array<float, 3> point{};
    for (unsigned axis = 0; axis < 3; ++axis) {
      const auto bits = static_cast<std::uint32_t>(little(input, 20 + index * 12 + axis * 4, 4));
      point[axis] = std::bit_cast<float>(bits);
      if (!std::isfinite(point[axis]))
        throw std::runtime_error("nonfinite point coordinate");
    }
    cloud.points[MR::VertId(index)] = {point[0], point[1], point[2]};
  }
  cloud.validPoints.resize(count, true);
  (void)cloud.getAABBTree();
  const auto preparation_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - prep_start).count();
  const auto record_count = samples + warmups + 1;
  std::vector<std::uint8_t> trace;
  trace.reserve(16 + record_count * count * 2);
  for (char byte : std::string("RFT1")) trace.push_back(static_cast<std::uint8_t>(byte));
  append(trace, record_count, 8);
  append(trace, count, 4);

  auto measure = [&]() {
    const auto start = Clock::now();
    MR::OutliersDetector detector;
    constexpr auto mask = MR::OutlierTypeMask::WeaklyConnected;
    if (const auto result = detector.prepare(cloud, radius, mask); !result)
      throw std::runtime_error(result.error());
    auto params = detector.getParams();
    params.maxNeighbors = static_cast<int>(minimum - 1);
    detector.setParams(params);
    const auto found = detector.find(mask);
    if (!found) throw std::runtime_error(found.error());
    Output output;
    output.counts.reserve(count);
    output.inliers.reserve(count);
    output.outliers.reserve(count);
    const auto &native_counts = detector.getWeaklyConnectedStat();
    if (native_counts.size() != count)
      throw std::runtime_error("MeshLib count vector size mismatch");
    for (std::size_t index = 0; index < count; ++index) {
      output.counts.push_back(native_counts[index]);
      if (found->test(MR::VertId(index))) output.outliers.push_back(static_cast<std::uint32_t>(index));
      else output.inliers.push_back(static_cast<std::uint32_t>(index));
    }
    const auto elapsed =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (output.inliers.size() + output.outliers.size() != count)
      throw std::runtime_error("malformed classification");
    for (std::size_t index = 0; index < count; ++index) {
      if (output.counts[index] > 254)
        throw std::runtime_error("point density outside comparison contract");
      trace.push_back(static_cast<std::uint8_t>(output.counts[index]));
    }
    for (std::size_t index = 0; index < count; ++index) {
      const auto flag = std::uint8_t(output.counts[index] < minimum);
      if (found->test(MR::VertId(index)) != (flag != 0))
        throw std::runtime_error("count/classification mismatch");
      trace.push_back(flag);
    }
    return elapsed;
  };

  const auto one_shot_ms = measure();
  for (std::size_t index = 0; index < warmups; ++index) (void)measure();
  std::vector<double> warm_ms;
  warm_ms.reserve(samples);
  for (std::size_t index = 0; index < samples; ++index)
    warm_ms.push_back(measure());
  write_exclusive(argv[3], trace);
  std::cout << std::setprecision(17);
  std::cout << "{\"schema\":\"photonmesh-radius-outlier-screen-1\",\"library\":\"meshlib\""
            << ",\"evidence_status\":\"development-not-certified\""
            << ",\"feature\":\"pointcloud.filters\""
            << ",\"case\":\"fresh-radius-outlier-counts-and-classification\""
            << ",\"timed_scope\":\"fresh-outlier-detector-preparation-classification-and-ordered-output-conversion\""
            << ",\"input_format\":\"RFP1-count-u64-radius-f32-minimum-u32-points-f32le-v1\""
            << ",\"output_format\":\"RFT1-count-u64-points-u32-counts-u8-flags-u8-v1\""
            << ",\"meshlib_revision\":\"" << MESHLIB_BENCH_REVISION << "\""
            << ",\"adapter_revision\":\"" << MESHLIB_BENCH_ADAPTER_REVISION << "\""
            << ",\"count\":" << count << ",\"radius\":" << radius
            << ",\"minimum_neighbors\":" << minimum
            << ",\"samples\":" << samples << ",\"warmup\":" << warmups
            << ",\"input_sha256\":\"" << hash(input) << "\""
            << ",\"trace_sha256\":\"" << hash(trace) << "\""
            << ",\"one_shot_ms\":" << one_shot_ms
            << ",\"preparation_ms\":" << preparation_ms
            << ",\"outputs_checked\":" << record_count << ",\"warm_ms\":[";
  for (std::size_t index = 0; index < warm_ms.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << warm_ms[index];
  }
  std::cout << "]}";
}
}  // namespace

int main(int argc, char **argv) {
  try { run(argc, argv); }
  catch (const std::exception &error) {
    std::cerr << "meshlib_radius_outlier_bench: " << error.what() << '\n';
    return 1;
  }
}
