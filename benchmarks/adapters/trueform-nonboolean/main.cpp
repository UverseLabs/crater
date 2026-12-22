#include "../common/benchmark_sampling.hpp"
#include "adjacency_output.hpp"
#include <trueform/topology/half_edges.hpp>

#include <trueform/clean/polygons.hpp>
#include <trueform/core/area.hpp>
#include <trueform/core/point.hpp>
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/core/ray.hpp>
#include <trueform/core/ray_config.hpp>
#include <trueform/core/signed_volume.hpp>
#include <trueform/geometry/compute_normals.hpp>
#include <trueform/geometry/compute_point_normals.hpp>
#include <trueform/io/read_obj.hpp>
#include <trueform/reindex/by_mask.hpp>
#include <trueform/reindex/return_index_map.hpp>
#include <trueform/spatial/aabb_tree.hpp>
#include <trueform/spatial/neighbor_search.hpp>
#include <trueform/spatial/policy/tree.hpp>
#include <trueform/spatial/ray_hit.hpp>
#include <trueform/spatial/tree_config.hpp>
#include <trueform/topology/connected_component_labels.hpp>
#include <trueform/topology/is_closed.hpp>
#include <trueform/topology/is_manifold.hpp>
#include <trueform/topology/make_edge_connected_component_labels.hpp>
#include <trueform/topology/make_manifold_edge_connected_component_labels.hpp>
#include <trueform/topology/make_k_rings.hpp>
#include <trueform/topology/make_vertex_link.hpp>

#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;
using mesh_type = tf::polygons_buffer<int, float, 3, 3>;

constexpr std::size_t kQueryCount = 4096;
constexpr double kCanonicalQuantum = 1.0e-6;

struct timing_summary {
  double one_shot_ms{};
  double median_ms{};
  double p95_ms{};
  double p99_ms{};
  double mad_ms{};
  std::vector<double> warm_samples_ms;
};

struct lane_outcome {
  std::string exact_digest;
  std::string canonical_digest;
  std::string canonicalization;
  std::uint64_t count0{};
  std::uint64_t count1{};
  std::uint64_t invalid_result_count{};
  double scalar0{};
  double scalar1{};
  double maximum_error{};
  bool canonical_matches_input{};
  bool valid{};
};

struct lane_result {
  timing_summary timing;
  lane_outcome outcome;
  double preparation_ms{};
  double validation_ms{};
  std::string timed_scope;
  std::uint32_t validation_kind{};
  std::uint64_t validation_record_count{};
  std::vector<std::uint8_t> validation_sidecar;
  std::vector<double> numeric_output;
  std::vector<double> numeric_output_samples;
};

struct exact_certification {
  std::vector<std::uint8_t> bytes;
  std::vector<double> numeric_output;
};

struct equivalence_metadata {
  std::string level;
  std::string execution;
  std::string contract;
  std::vector<std::string> limitations;
};

struct nearest_output {
  int triangle{-1};
  float squared_distance{std::numeric_limits<float>::infinity()};
  std::array<float, 3> closest_point{
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::quiet_NaN()};
};

struct ray_query {
  tf::point<float, 3> origin;
  tf::vector<float, 3> direction;
  float max_distance{};
};

struct ray_output {
  int triangle{-1};
  bool hit{};
  float distance{};
  std::array<float, 3> position{};
};

class fnv1a64 {
public:
  void add_byte(std::uint8_t byte) {
    state_ ^= byte;
    state_ *= UINT64_C(1099511628211);
  }

  void add_u32(std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8)
      add_byte(static_cast<std::uint8_t>(value >> shift));
  }

  void add_u64(std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8)
      add_byte(static_cast<std::uint8_t>(value >> shift));
  }

  void add_i64(std::int64_t value) { add_u64(static_cast<std::uint64_t>(value)); }

  void add_float(float value) {
    std::uint32_t bits{};
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    add_u32(bits);
  }

  auto hex() const -> std::string {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << state_;
    return out.str();
  }

private:
  std::uint64_t state_{UINT64_C(14695981039346656037)};
};

class sha256 {
public:
  void add(const std::uint8_t *data, std::size_t size) {
    if (finalized_)
      throw std::runtime_error("cannot add bytes to a finalized SHA-256");
    total_bytes_ += size;
    while (size != 0) {
      const auto take = std::min(size, block_.size() - block_size_);
      std::copy_n(data, take, block_.begin() + block_size_);
      block_size_ += take;
      data += take;
      size -= take;
      if (block_size_ == block_.size()) {
        transform(block_.data());
        block_size_ = 0;
      }
    }
  }

  void add(const std::vector<std::uint8_t> &bytes) {
    add(bytes.data(), bytes.size());
  }

  auto hex() -> std::string {
    if (!finalized_)
      finalize();
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto word : state_)
      out << std::setw(8) << word;
    return out.str();
  }

private:
  static auto rotate_right(std::uint32_t value, unsigned count)
      -> std::uint32_t {
    return (value >> count) | (value << (32u - count));
  }

  void transform(const std::uint8_t *block) {
    static constexpr std::array<std::uint32_t, 64> constants{{
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    }};
    std::array<std::uint32_t, 64> words{};
    for (std::size_t index = 0; index < 16; ++index) {
      const auto offset = index * 4;
      words[index] = (static_cast<std::uint32_t>(block[offset]) << 24) |
                     (static_cast<std::uint32_t>(block[offset + 1]) << 16) |
                     (static_cast<std::uint32_t>(block[offset + 2]) << 8) |
                     static_cast<std::uint32_t>(block[offset + 3]);
    }
    for (std::size_t index = 16; index < words.size(); ++index) {
      const auto s0 = rotate_right(words[index - 15], 7) ^
                      rotate_right(words[index - 15], 18) ^
                      (words[index - 15] >> 3);
      const auto s1 = rotate_right(words[index - 2], 17) ^
                      rotate_right(words[index - 2], 19) ^
                      (words[index - 2] >> 10);
      words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }

    auto a = state_[0];
    auto b = state_[1];
    auto c = state_[2];
    auto d = state_[3];
    auto e = state_[4];
    auto f = state_[5];
    auto g = state_[6];
    auto h = state_[7];
    for (std::size_t index = 0; index < words.size(); ++index) {
      const auto s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^
                      rotate_right(e, 25);
      const auto choice = (e & f) ^ (~e & g);
      const auto temporary1 = h + s1 + choice + constants[index] + words[index];
      const auto s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^
                      rotate_right(a, 22);
      const auto majority = (a & b) ^ (a & c) ^ (b & c);
      const auto temporary2 = s0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  void finalize() {
    const auto bit_count = static_cast<std::uint64_t>(total_bytes_) * 8u;
    block_[block_size_++] = 0x80u;
    if (block_size_ > 56) {
      std::fill(block_.begin() + block_size_, block_.end(), 0u);
      transform(block_.data());
      block_size_ = 0;
    }
    std::fill(block_.begin() + block_size_, block_.begin() + 56, 0u);
    for (std::size_t index = 0; index < 8; ++index)
      block_[56 + index] = static_cast<std::uint8_t>(
          bit_count >> (56u - static_cast<unsigned>(index) * 8u));
    transform(block_.data());
    finalized_ = true;
  }

  std::array<std::uint32_t, 8> state_{{
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  }};
  std::array<std::uint8_t, 64> block_{};
  std::size_t block_size_{};
  std::uint64_t total_bytes_{};
  bool finalized_{};
};

constexpr std::uint32_t kValidationNearest = 1;
constexpr std::uint32_t kValidationRayFirst = 7;
constexpr std::uint32_t kValidationComponents = 2;
constexpr std::uint32_t kValidationNormals = 3;
constexpr std::uint32_t kValidationScalar = 4;
constexpr std::uint32_t kValidationClean = 5;
constexpr std::uint32_t kValidationVertexNeighborhoods = 11;
constexpr std::uint32_t kValidationAdjacency = 12;
constexpr std::uint32_t kValidationMeshSubset = 15;

auto append_u32_le(std::vector<std::uint8_t> &bytes, std::uint32_t value)
    -> void {
  for (unsigned shift = 0; shift < 32; shift += 8)
    bytes.push_back(static_cast<std::uint8_t>(value >> shift));
}

auto append_u64_le(std::vector<std::uint8_t> &bytes, std::uint64_t value)
    -> void {
  for (unsigned shift = 0; shift < 64; shift += 8)
    bytes.push_back(static_cast<std::uint8_t>(value >> shift));
}

auto append_f32_le(std::vector<std::uint8_t> &bytes, float value) -> void {
  std::uint32_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  append_u32_le(bytes, bits);
}

auto append_f64_le(std::vector<std::uint8_t> &bytes, double value) -> void {
  std::uint64_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  append_u64_le(bytes, bits);
}

auto read_u32_le(const std::uint8_t *bytes) -> std::uint32_t {
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8) |
         (static_cast<std::uint32_t>(bytes[2]) << 16) |
         (static_cast<std::uint32_t>(bytes[3]) << 24);
}

auto read_f32_le(const std::uint8_t *bytes) -> float {
  const auto bits = read_u32_le(bytes);
  float value{};
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

auto begin_validation_sidecar(std::uint32_t kind, std::uint64_t record_count)
    -> std::vector<std::uint8_t> {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(16);
  bytes.insert(bytes.end(), {'B', 'C', 'V', '1'});
  append_u32_le(bytes, kind);
  append_u64_le(bytes, record_count);
  return bytes;
}

auto sha256_hex(const std::vector<std::uint8_t> &bytes) -> std::string {
  sha256 digest;
  digest.add(bytes);
  return digest.hex();
}

auto sha256_bytes(const std::vector<std::uint8_t> &bytes)
    -> std::array<std::uint8_t, 32> {
  const auto hex = sha256_hex(bytes);
  std::array<std::uint8_t, 32> output{};
  const auto nibble = [](char character) -> std::uint8_t {
    if (character >= '0' && character <= '9')
      return static_cast<std::uint8_t>(character - '0');
    if (character >= 'a' && character <= 'f')
      return static_cast<std::uint8_t>(character - 'a' + 10);
    throw std::runtime_error("invalid SHA-256 hexadecimal digit");
  };
  for (std::size_t index = 0; index < output.size(); ++index)
    output[index] = static_cast<std::uint8_t>(
        (nibble(hex[index * 2]) << 4) | nibble(hex[index * 2 + 1]));
  return output;
}

template <typename Value> void black_box(const Value &value) {
#if defined(_MSC_VER)
  _ReadWriteBarrier();
  const volatile Value *volatile pointer = &value;
  (void)pointer;
  _ReadWriteBarrier();
#else
  asm volatile("" : : "g"(&value) : "memory");
#endif
}

template <typename Function> auto time_ms(Function &&function) -> double {
  const auto start = clock_type::now();
  function();
  const auto stop = clock_type::now();
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

auto percentile(const std::vector<double> &sorted, double probability)
    -> double {
  const auto rank = static_cast<std::size_t>(
      std::ceil(probability * static_cast<double>(sorted.size())));
  return sorted[std::min(sorted.size() - 1, rank == 0 ? 0 : rank - 1)];
}

template <typename Function, typename Certifier>
auto benchmark_operation(Function &&function, Certifier &&certifier,
                         double &validation_ms,
                         std::vector<double> &numeric_output_samples,
                         const boolcompute_bench::sampling_config &sampling)
    -> timing_summary {
  timing_summary result;
  std::vector<std::uint8_t> expected;
  std::size_t numeric_arity = 0;
  auto certify = [&](bool retain_numeric_sample = true) {
    exact_certification certification;
    validation_ms += time_ms([&] { certification = certifier(); });
    if (expected.empty()) {
      expected = certification.bytes;
      numeric_arity = certification.numeric_output.size();
    } else if (certification.numeric_output.empty() &&
               certification.bytes != expected) {
      throw std::runtime_error(
          "timed operation produced non-deterministic exact output");
    }
    if (certification.numeric_output.size() != numeric_arity ||
        !std::all_of(certification.numeric_output.begin(),
                     certification.numeric_output.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::runtime_error(
          "timed numeric operation produced an invalid sample");
    if (retain_numeric_sample)
      numeric_output_samples.insert(numeric_output_samples.end(),
                                    certification.numeric_output.begin(),
                                    certification.numeric_output.end());
  };
  result.one_shot_ms = time_ms(function);
  certify();
  for (std::size_t sample = 0; sample < sampling.warmups_or(0); ++sample) {
    function();
    certify(false);
  }
  result.warm_samples_ms.reserve(sampling.samples);
  for (std::size_t sample = 0; sample < sampling.samples; ++sample) {
    result.warm_samples_ms.push_back(time_ms(function));
    certify();
  }

  auto sorted = result.warm_samples_ms;
  std::sort(sorted.begin(), sorted.end());
  result.median_ms = percentile(sorted, 0.5);
  result.p95_ms = percentile(sorted, 0.95);
  result.p99_ms = percentile(sorted, 0.99);

  std::vector<double> deviations;
  deviations.reserve(sorted.size());
  for (const auto sample : sorted)
    deviations.push_back(std::abs(sample - result.median_ms));
  std::sort(deviations.begin(), deviations.end());
  result.mad_ms = percentile(deviations, 0.5);
  return result;
}

auto json_escape(std::string_view value) -> std::string {
  std::string out;
  out.reserve(value.size());
  for (const unsigned char character : value) {
    switch (character) {
    case '\\':
      out += "\\\\";
      break;
    case '"':
      out += "\\\"";
      break;
    case '\b':
      out += "\\b";
      break;
    case '\f':
      out += "\\f";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (character < 0x20) {
        std::ostringstream escaped;
        escaped << "\\u" << std::hex << std::setfill('0') << std::setw(4)
                << static_cast<unsigned>(character);
        out += escaped.str();
      } else {
        out.push_back(static_cast<char>(character));
      }
    }
  }
  return out;
}

auto quantize(double value) -> std::int64_t {
  if (!std::isfinite(value))
    throw std::runtime_error("cannot canonicalize a non-finite value");
  const auto scaled = value / kCanonicalQuantum;
  if (scaled < static_cast<double>(std::numeric_limits<std::int64_t>::min()) ||
      scaled > static_cast<double>(std::numeric_limits<std::int64_t>::max()))
    throw std::runtime_error("canonicalized value exceeds signed 64-bit range");
  return static_cast<std::int64_t>(std::llround(scaled));
}

struct query_sidecar {
  std::vector<std::uint8_t> bytes;
  std::vector<tf::point<float, 3>> queries;
  std::vector<ray_query> rays;
};

auto read_binary_file(const std::filesystem::path &path)
    -> std::vector<std::uint8_t> {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    throw std::runtime_error("failed to open binary input: " + path.string());
  const auto end = input.tellg();
  if (end < 0)
    throw std::runtime_error("failed to determine binary input size: " +
                             path.string());
  const auto size = static_cast<std::uintmax_t>(end);
  if (size > static_cast<std::uintmax_t>(
                 std::numeric_limits<std::size_t>::max()))
    throw std::runtime_error("binary input is too large: " + path.string());
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  input.seekg(0);
  if (!bytes.empty())
    input.read(reinterpret_cast<char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  if (!input)
    throw std::runtime_error("failed to read binary input: " + path.string());
  return bytes;
}

auto read_query_sidecar(const std::filesystem::path &path, bool ray_queries)
    -> query_sidecar {
  query_sidecar sidecar;
  sidecar.bytes = read_binary_file(path);
  const std::size_t record_size = (ray_queries ? 7 : 3) * sizeof(float);
  const std::size_t expected_size = kQueryCount * record_size;
  if (sidecar.bytes.size() != expected_size)
    throw std::runtime_error(
        ray_queries
            ? "raw ray sidecar must contain exactly 4096 seven-f32 records"
            : "raw query sidecar must contain exactly 4096 xyz f32 records");
  if (ray_queries)
    sidecar.rays.reserve(kQueryCount);
  else
    sidecar.queries.reserve(kQueryCount);
  for (std::size_t index = 0; index < kQueryCount; ++index) {
    const auto offset = index * record_size;
    const auto x = read_f32_le(sidecar.bytes.data() + offset);
    const auto y = read_f32_le(sidecar.bytes.data() + offset + 4);
    const auto z = read_f32_le(sidecar.bytes.data() + offset + 8);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
      throw std::runtime_error(
          "raw query sidecar contains a non-finite coordinate");
    if (!ray_queries) {
      sidecar.queries.emplace_back(x, y, z);
      continue;
    }
    const auto dx = read_f32_le(sidecar.bytes.data() + offset + 12);
    const auto dy = read_f32_le(sidecar.bytes.data() + offset + 16);
    const auto dz = read_f32_le(sidecar.bytes.data() + offset + 20);
    const auto max_distance = read_f32_le(sidecar.bytes.data() + offset + 24);
    const auto length_squared = dx * dx + dy * dy + dz * dz;
    if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz) ||
        !std::isfinite(max_distance) || max_distance <= 0.0f ||
        !std::isfinite(length_squared) ||
        std::abs(length_squared - 1.0f) > 8.0f *
                                                 std::numeric_limits<float>::epsilon())
      throw std::runtime_error("raw ray sidecar contains an invalid ray");
    sidecar.rays.push_back({tf::point<float, 3>{x, y, z},
                            tf::vector<float, 3>{dx, dy, dz}, max_distance});
  }
  return sidecar;
}

auto query_identity_sha256(const std::vector<std::uint8_t> &payload,
                           bool ray_queries)
    -> std::string {
  const std::string_view tag =
      ray_queries ? "bc-ray-grid-v1" : "bc-query-grid-v1";
  std::vector<std::uint8_t> identity;
  identity.reserve(tag.size() + 1 + 4 + payload.size());
  identity.insert(identity.end(), tag.begin(), tag.end());
  identity.push_back(0);
  append_u32_le(identity, static_cast<std::uint32_t>(kQueryCount));
  identity.insert(identity.end(), payload.begin(), payload.end());
  return sha256_hex(identity);
}

auto exact_geometry_bytes(const mesh_type &mesh) -> std::vector<std::uint8_t> {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(16 + mesh.points().size() * 12 + mesh.faces().size() * 12);
  append_u64_le(bytes, mesh.points().size());
  append_u64_le(bytes, mesh.faces().size());
  for (const auto point : mesh.points())
    for (std::size_t axis = 0; axis < 3; ++axis)
      append_f32_le(bytes, static_cast<float>(point[axis]));
  for (const auto face : mesh.faces())
    for (std::size_t corner = 0; corner < 3; ++corner)
      append_u32_le(bytes, static_cast<std::uint32_t>(face[corner]));
  return bytes;
}

template <typename Result>
auto materialize_nearest(const Result &result) -> nearest_output {
  if (!result)
    return {};
  return {result.element,
          static_cast<float>(result.metric()),
          {static_cast<float>(result.info.point[0]),
           static_cast<float>(result.info.point[1]),
           static_cast<float>(result.info.point[2])}};
}

auto digest_nearest_outputs(const std::vector<nearest_output> &outputs,
                            lane_outcome &outcome) -> void {
  fnv1a64 exact;
  fnv1a64 canonical;
  double sum = 0.0;
  double maximum = 0.0;
  std::uint64_t invalid = 0;

  for (const auto &output : outputs) {
    exact.add_u32(static_cast<std::uint32_t>(output.triangle));
    exact.add_float(output.squared_distance);
    for (const auto coordinate : output.closest_point)
      exact.add_float(coordinate);

    const bool finite = output.triangle >= 0 &&
                        std::isfinite(output.squared_distance) &&
                        output.squared_distance >= 0.0f &&
                        std::all_of(output.closest_point.begin(),
                                    output.closest_point.end(),
                                    [](float value) { return std::isfinite(value); });
    if (!finite) {
      ++invalid;
      canonical.add_u64(UINT64_MAX);
      continue;
    }

    canonical.add_i64(quantize(output.squared_distance));
    for (const auto coordinate : output.closest_point)
      canonical.add_i64(quantize(coordinate));
    sum += output.squared_distance;
    maximum = std::max(maximum, static_cast<double>(output.squared_distance));
  }

  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "query order; squared distance and closest xyz quantized to 1e-6; "
      "triangle id excluded from canonical digest";
  outcome.count0 = outputs.size();
  outcome.invalid_result_count = invalid;
  outcome.scalar0 = sum;
  outcome.scalar1 = maximum;
  outcome.valid = outputs.size() == kQueryCount && invalid == 0;
}

auto nearest_validation_sidecar(const std::vector<nearest_output> &outputs)
    -> std::vector<std::uint8_t> {
  auto bytes = begin_validation_sidecar(kValidationNearest, outputs.size());
  bytes.reserve(bytes.size() + outputs.size() * 20);
  for (const auto &output : outputs) {
    append_u32_le(bytes, static_cast<std::uint32_t>(output.triangle));
    append_f32_le(bytes, output.squared_distance);
    for (const auto coordinate : output.closest_point)
      append_f32_le(bytes, coordinate);
  }
  return bytes;
}

auto digest_ray_outputs(const std::vector<ray_output> &outputs,
                        lane_outcome &outcome) -> void {
  fnv1a64 exact;
  fnv1a64 canonical;
  double sum = 0.0;
  double maximum = 0.0;
  std::uint64_t misses = 0;
  std::uint64_t invalid = 0;
  for (const auto &output : outputs) {
    exact.add_u32(output.hit ? 1u : 0u);
    canonical.add_u32(output.hit ? 1u : 0u);
    if (!output.hit) {
      ++misses;
      continue;
    }
    exact.add_u32(static_cast<std::uint32_t>(output.triangle));
    exact.add_float(output.distance);
    const bool finite = output.triangle >= 0 && std::isfinite(output.distance) &&
                        output.distance >= 0.0f &&
                        std::all_of(output.position.begin(), output.position.end(),
                                    [](float value) { return std::isfinite(value); });
    if (!finite) {
      ++invalid;
      canonical.add_u64(UINT64_MAX);
      continue;
    }
    canonical.add_i64(quantize(output.distance));
    for (const auto coordinate : output.position) {
      exact.add_float(coordinate);
      canonical.add_i64(quantize(coordinate));
    }
    sum += output.distance;
    maximum = std::max(maximum, static_cast<double>(output.distance));
  }
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "ray order; hit flag exact; hit distance and xyz quantized to 1e-6; "
      "triangle id excluded from canonical digest";
  outcome.count0 = outputs.size();
  outcome.count1 = misses;
  outcome.invalid_result_count = invalid;
  outcome.scalar0 = sum;
  outcome.scalar1 = maximum;
  outcome.valid = outputs.size() == kQueryCount && misses == kQueryCount / 4 &&
                  invalid == 0;
}

auto ray_validation_sidecar(const std::vector<ray_output> &outputs)
    -> std::vector<std::uint8_t> {
  auto bytes = begin_validation_sidecar(kValidationRayFirst, outputs.size());
  bytes.reserve(bytes.size() + outputs.size() * 20);
  for (const auto &output : outputs) {
    append_u32_le(bytes, output.hit ? 1u : 0u);
    append_f32_le(bytes, output.hit ? output.distance : 0.0f);
    for (const auto coordinate : output.hit ? output.position
                                            : std::array<float, 3>{})
      append_f32_le(bytes, coordinate);
  }
  return bytes;
}

auto normalized_component_labels(const tf::buffer<int> &labels)
    -> std::vector<std::uint32_t> {
  std::map<int, std::uint32_t> normalized;
  std::uint32_t next = 0;
  std::vector<std::uint32_t> output;
  output.reserve(labels.size());
  for (const auto label : labels) {
    const auto [entry, inserted] = normalized.emplace(label, next);
    if (inserted)
      ++next;
    output.push_back(entry->second);
  }
  return output;
}

auto component_validation_sidecar(const tf::buffer<int> &labels)
    -> std::vector<std::uint8_t> {
  const auto normalized = normalized_component_labels(labels);
  auto bytes =
      begin_validation_sidecar(kValidationComponents, normalized.size());
  bytes.reserve(bytes.size() + normalized.size() * 4);
  for (const auto label : normalized)
    append_u32_le(bytes, label);
  return bytes;
}

template <typename NormalRange>
auto normal_validation_sidecar(const NormalRange &normals)
    -> std::vector<std::uint8_t> {
  auto bytes = begin_validation_sidecar(kValidationNormals, normals.size());
  bytes.reserve(bytes.size() + normals.size() * 12);
  for (const auto normal : normals)
    for (std::size_t axis = 0; axis < 3; ++axis)
      append_f32_le(bytes, static_cast<float>(normal[axis]));
  return bytes;
}

auto scalar_validation_sidecar(double value) -> std::vector<std::uint8_t> {
  auto bytes = begin_validation_sidecar(kValidationScalar, 1);
  append_f64_le(bytes, value);
  return bytes;
}

auto neighborhood_validation_sidecar(
    const tf::offset_block_buffer<int, int> &neighborhoods,
    std::size_t vertex_count) -> std::vector<std::uint8_t> {
  const auto &offsets = neighborhoods.offsets_buffer();
  const auto &ids = neighborhoods.data_buffer();
  if (neighborhoods.size() != vertex_count ||
      offsets.size() != vertex_count + 1 || offsets[0] != 0 ||
      offsets.back() < 0 || static_cast<std::size_t>(offsets.back()) != ids.size())
    throw std::runtime_error("native neighborhood offsets lost source vertex identity");
  auto bytes = begin_validation_sidecar(kValidationVertexNeighborhoods, vertex_count);
  for (std::size_t vertex = 0; vertex <= vertex_count; ++vertex) {
    if (offsets[vertex] < 0 ||
        static_cast<std::size_t>(offsets[vertex]) > ids.size() ||
        (vertex != 0 && offsets[vertex] < offsets[vertex - 1]))
      throw std::runtime_error("native neighborhood offsets are invalid");
    append_u64_le(bytes, static_cast<std::uint64_t>(offsets[vertex]));
  }
  for (std::size_t vertex = 0; vertex < vertex_count; ++vertex) {
    int previous = -1;
    for (const auto id : neighborhoods[vertex]) {
      if (id < 0 || static_cast<std::size_t>(id) >= vertex_count ||
          static_cast<std::size_t>(id) == vertex || id <= previous)
        throw std::runtime_error("native neighborhood IDs are invalid, duplicated, or unordered");
      append_u32_le(bytes, static_cast<std::uint32_t>(id));
      previous = id;
    }
  }
  return bytes;
}

auto adjacency_validation_sidecar(const adjacency_csr &output)
    -> std::vector<std::uint8_t> {
  auto bytes = begin_validation_sidecar(kValidationAdjacency, output.edges.size());
  append_u64_le(bytes, output.source_vertices);
  append_u64_le(bytes, output.source_faces);
  for (const auto &edge : output.edges)
    for (const auto vertex : edge) append_u32_le(bytes, vertex);
  for (const auto offset : output.offsets) append_u64_le(bytes, offset);
  for (const auto face : output.face_ids) append_u32_le(bytes, face);
  return bytes;
}

struct normalized_subset_map {
  std::vector<std::uint32_t> output_to_source;
  std::vector<std::uint64_t> source_to_output_offsets;
  std::vector<std::uint32_t> source_to_output;
};

struct normalized_subset_maps {
  normalized_subset_map vertices;
  normalized_subset_map triangles;
};

struct subset_validation_oracle {
  std::vector<int> vertex_output_to_source;
  std::vector<int> vertex_source_to_output;
  std::vector<int> triangle_output_to_source;
  std::vector<int> triangle_source_to_output;
  std::vector<std::array<std::uint32_t, 3>> vertex_bits;
  std::vector<std::array<int, 3>> faces;
};

auto make_subset_validation_oracle(const mesh_type &source,
                                   const tf::buffer<bool> &mask)
    -> subset_validation_oracle {
  const auto source_points = source.points().size();
  const auto source_faces = source.faces().size();
  if (mask.size() != source_faces ||
      source_points > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      source_faces > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("mesh-subset oracle source is invalid");
  subset_validation_oracle oracle;
  oracle.vertex_source_to_output.assign(source_points,
                                         static_cast<int>(source_points));
  oracle.triangle_source_to_output.assign(source_faces,
                                           static_cast<int>(source_faces));
  std::vector<bool> used_vertices(source_points, false);
  for (std::size_t source_face = 0; source_face < source_faces; ++source_face) {
    if (!mask[source_face]) continue;
    oracle.triangle_source_to_output[source_face] =
        static_cast<int>(oracle.triangle_output_to_source.size());
    oracle.triangle_output_to_source.push_back(static_cast<int>(source_face));
    for (const auto source_vertex : source.faces()[source_face]) {
      if (source_vertex < 0 ||
          static_cast<std::size_t>(source_vertex) >= source_points)
        throw std::runtime_error("mesh-subset oracle found an invalid source face");
      used_vertices[static_cast<std::size_t>(source_vertex)] = true;
    }
  }
  for (std::size_t source_vertex = 0; source_vertex < source_points;
       ++source_vertex) {
    if (!used_vertices[source_vertex]) continue;
    oracle.vertex_source_to_output[source_vertex] =
        static_cast<int>(oracle.vertex_output_to_source.size());
    oracle.vertex_output_to_source.push_back(static_cast<int>(source_vertex));
  }
  oracle.vertex_bits.reserve(oracle.vertex_output_to_source.size());
  for (const auto source_vertex : oracle.vertex_output_to_source) {
    std::array<std::uint32_t, 3> bits{};
    for (std::size_t axis = 0; axis < bits.size(); ++axis) {
      const auto value = static_cast<float>(source.points()[source_vertex][axis]);
      if (!std::isfinite(value))
        throw std::runtime_error("mesh-subset oracle found a non-finite vertex");
      std::memcpy(&bits[axis], &value, sizeof(value));
    }
    oracle.vertex_bits.push_back(bits);
  }
  oracle.faces.reserve(oracle.triangle_output_to_source.size());
  for (const auto source_face : oracle.triangle_output_to_source) {
    std::array<int, 3> face{};
    for (std::size_t corner = 0; corner < face.size(); ++corner) {
      const auto source_vertex = source.faces()[source_face][corner];
      face[corner] = oracle.vertex_source_to_output[source_vertex];
    }
    oracle.faces.push_back(face);
  }
  return oracle;
}

auto same_float_bits(float left, float right) -> bool {
  std::uint32_t left_bits{}, right_bits{};
  std::memcpy(&left_bits, &left, sizeof(left_bits));
  std::memcpy(&right_bits, &right, sizeof(right_bits));
  return left_bits == right_bits;
}

auto validate_mesh_subset_exact(const mesh_type &subset,
                                const tf::index_map_buffer<int> &point_map,
                                const tf::index_map_buffer<int> &face_map,
                                const subset_validation_oracle &oracle) -> void {
  const auto check_map = [](const tf::index_map_buffer<int> &actual,
                            const std::vector<int> &output_to_source,
                            const std::vector<int> &source_to_output,
                            std::string_view element) {
    if (actual.kept_ids().size() != output_to_source.size() ||
        actual.f().size() != source_to_output.size())
      throw std::runtime_error("mesh-subset " + std::string(element) +
                               " map counts differ from the exact oracle");
    for (std::size_t output = 0; output < output_to_source.size(); ++output)
      if (actual.kept_ids()[output] != output_to_source[output])
        throw std::runtime_error("mesh-subset " + std::string(element) +
                                 " output-to-source map differs exactly");
    for (std::size_t source_id = 0; source_id < source_to_output.size();
         ++source_id)
      if (actual.f()[source_id] != source_to_output[source_id])
        throw std::runtime_error("mesh-subset " + std::string(element) +
                                 " source-to-output map differs exactly");
  };
  check_map(point_map, oracle.vertex_output_to_source,
            oracle.vertex_source_to_output, "vertex");
  check_map(face_map, oracle.triangle_output_to_source,
            oracle.triangle_source_to_output, "triangle");
  if (subset.points().size() != oracle.vertex_output_to_source.size() ||
      subset.faces().size() != oracle.triangle_output_to_source.size())
    throw std::runtime_error("mesh-subset geometry counts differ from the exact oracle");
  for (std::size_t output = 0; output < subset.points().size(); ++output) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const auto actual = static_cast<float>(subset.points()[output][axis]);
      float expected{};
      const auto expected_bits = oracle.vertex_bits[output][axis];
      std::memcpy(&expected, &expected_bits, sizeof(expected));
      if (!std::isfinite(actual) || !same_float_bits(actual, expected))
        throw std::runtime_error("mesh-subset vertex differs bit-exactly");
    }
  }
  for (std::size_t output = 0; output < subset.faces().size(); ++output) {
    for (std::size_t corner = 0; corner < 3; ++corner) {
      const auto expected = oracle.faces[output][corner];
      if (subset.faces()[output][corner] != expected)
        throw std::runtime_error("mesh-subset triangle differs exactly");
    }
  }
}

auto normalize_subset_map(const tf::index_map_buffer<int> &map,
                          std::size_t source_count,
                          std::string_view element) -> normalized_subset_map {
  if (map.f().size() != source_count)
    throw std::runtime_error("native subset " + std::string(element) +
                             " forward-map size is invalid");
  normalized_subset_map output;
  output.output_to_source.reserve(map.kept_ids().size());
  for (const auto source : map.kept_ids()) {
    if (source < 0 || static_cast<std::size_t>(source) >= source_count)
      throw std::runtime_error("native subset " + std::string(element) +
                               " kept ID is invalid");
    output.output_to_source.push_back(static_cast<std::uint32_t>(source));
  }
  output.source_to_output_offsets.resize(source_count + 1);
  output.source_to_output.reserve(output.output_to_source.size());
  for (std::size_t source = 0; source < source_count; ++source) {
    output.source_to_output_offsets[source] = output.source_to_output.size();
    const auto target = map.f()[source];
    if (target == static_cast<int>(source_count)) continue;
    if (target < 0 ||
        static_cast<std::size_t>(target) >= output.output_to_source.size() ||
        output.output_to_source[static_cast<std::size_t>(target)] != source)
      throw std::runtime_error("native subset " + std::string(element) +
                               " maps disagree");
    output.source_to_output.push_back(static_cast<std::uint32_t>(target));
  }
  output.source_to_output_offsets[source_count] =
      output.source_to_output.size();
  if (output.source_to_output.size() != output.output_to_source.size())
    throw std::runtime_error("native subset " + std::string(element) +
                             " map is not bijective");
  return output;
}

auto normalize_subset_maps(const tf::index_map_buffer<int> &point_map,
                           const tf::index_map_buffer<int> &face_map,
                           std::size_t source_points,
                           std::size_t source_faces) -> normalized_subset_maps {
  return {normalize_subset_map(point_map, source_points, "vertex"),
          normalize_subset_map(face_map, source_faces, "triangle")};
}

auto append_subset_map(std::vector<std::uint8_t> &bytes,
                       const normalized_subset_map &map) -> void {
  for (const auto source : map.output_to_source) append_u32_le(bytes, source);
  for (const auto offset : map.source_to_output_offsets)
    append_u64_le(bytes, offset);
  for (const auto output : map.source_to_output) append_u32_le(bytes, output);
}

auto mesh_subset_validation_sidecar(const mesh_type &subset,
                                    const normalized_subset_maps &maps,
                                    std::size_t source_points,
                                    std::size_t source_faces)
    -> std::vector<std::uint8_t> {
  if (maps.vertices.output_to_source.size() != subset.points().size() ||
      maps.triangles.output_to_source.size() != subset.faces().size())
    throw std::runtime_error("native subset output counts disagree with its maps");
  std::vector<std::uint8_t> digest_input;
  constexpr char domain[] = "bc-ordered-mesh-subset-v1";
  digest_input.insert(digest_input.end(), std::begin(domain), std::end(domain));
  for (const auto count : {source_points, source_faces, subset.points().size(),
                           subset.faces().size()})
    append_u64_le(digest_input, count);
  append_u32_le(digest_input, 0);
  append_u32_le(digest_input, 0);
  for (const auto point : subset.points())
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const auto value = static_cast<float>(point[axis]);
      if (!std::isfinite(value))
        throw std::runtime_error("native subset contains a non-finite point");
      append_f32_le(digest_input, value);
    }
  for (const auto face : subset.faces())
    for (std::size_t corner = 0; corner < 3; ++corner) {
      if (face[corner] < 0)
        throw std::runtime_error("native subset contains a negative vertex ID");
      append_u32_le(digest_input, static_cast<std::uint32_t>(face[corner]));
    }
  append_subset_map(digest_input, maps.vertices);
  append_subset_map(digest_input, maps.triangles);

  const auto records = subset.points().size() + subset.faces().size();
  auto bytes = begin_validation_sidecar(kValidationMeshSubset, records);
  append_u64_le(bytes, source_points);
  append_u64_le(bytes, source_faces);
  append_u64_le(bytes, subset.points().size());
  append_u64_le(bytes, subset.faces().size());
  append_u32_le(bytes, 0);
  append_u32_le(bytes, 0);
  const auto digest = sha256_bytes(digest_input);
  bytes.insert(bytes.end(), digest.begin(), digest.end());
  return bytes;
}

auto add_subset_map_digest(fnv1a64 &exact, fnv1a64 &canonical,
                           const normalized_subset_map &map) -> void {
  for (const auto source : map.output_to_source) {
    exact.add_u32(source);
    canonical.add_u32(source);
  }
  for (const auto offset : map.source_to_output_offsets) {
    exact.add_u64(offset);
    canonical.add_u64(offset);
  }
  for (const auto output : map.source_to_output) {
    exact.add_u32(output);
    canonical.add_u32(output);
  }
}

auto digest_mesh_subset(const mesh_type &subset,
                        const normalized_subset_maps &maps,
                        std::size_t source_points,
                        std::size_t source_faces) -> lane_outcome {
  fnv1a64 exact;
  fnv1a64 canonical;
  for (const auto count : {source_points, source_faces, subset.points().size(),
                           subset.faces().size()}) {
    exact.add_u64(count);
    canonical.add_u64(count);
  }
  for (const auto point : subset.points())
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const auto value = static_cast<float>(point[axis]);
      exact.add_float(value);
      canonical.add_i64(quantize(value));
    }
  for (const auto face : subset.faces())
    for (std::size_t corner = 0; corner < 3; ++corner) {
      const auto index = static_cast<std::uint32_t>(face[corner]);
      exact.add_u32(index);
      canonical.add_u32(index);
    }
  add_subset_map_digest(exact, canonical, maps.vertices);
  add_subset_map_digest(exact, canonical, maps.triangles);
  lane_outcome outcome;
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "ordered compact geometry and exact bidirectional source maps";
  outcome.count0 = subset.points().size();
  outcome.count1 = subset.faces().size();
  outcome.valid =
      subset.faces().size() == (source_faces + 3) / 4 &&
      maps.vertices.output_to_source.size() == subset.points().size() &&
      maps.triangles.output_to_source.size() == subset.faces().size();
  return outcome;
}

auto canonical_partition_digest(const tf::buffer<int> &labels) -> std::string {
  std::map<int, std::uint32_t> normalized;
  std::uint32_t next = 0;
  fnv1a64 digest;
  for (const auto label : labels) {
    const auto [entry, inserted] = normalized.emplace(label, next);
    if (inserted)
      ++next;
    digest.add_u32(entry->second);
  }
  return digest.hex();
}

auto exact_label_digest(const tf::buffer<int> &labels) -> std::string {
  fnv1a64 digest;
  for (const auto label : labels)
    digest.add_u32(static_cast<std::uint32_t>(label));
  return digest.hex();
}

template <typename NormalRange>
auto digest_normals(const NormalRange &normals, std::size_t expected_count,
                    lane_outcome &outcome) -> void {
  fnv1a64 exact;
  fnv1a64 canonical;
  std::uint64_t invalid = 0;
  double maximum_error = 0.0;
  std::size_t count = 0;
  for (const auto normal : normals) {
    ++count;
    double length_squared = 0.0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const auto value = static_cast<float>(normal[axis]);
      exact.add_float(value);
      if (std::isfinite(value))
        canonical.add_i64(quantize(value));
      else
        canonical.add_u64(UINT64_MAX);
      length_squared += static_cast<double>(value) * value;
    }
    const auto length = std::sqrt(length_squared);
    const auto error = std::abs(length - 1.0);
    if (!std::isfinite(length) || error > 1.0e-4)
      ++invalid;
    if (std::isfinite(error))
      maximum_error = std::max(maximum_error, error);
  }
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "source face/vertex order; xyz components quantized to 1e-6";
  outcome.count0 = count;
  outcome.invalid_result_count = invalid;
  outcome.maximum_error = maximum_error;
  outcome.valid = count == expected_count && invalid == 0;
}

using quantized_point = std::array<std::int64_t, 3>;
using quantized_face = std::array<std::int64_t, 9>;

template <typename Point>
auto quantized(const Point &point) -> quantized_point {
  return {quantize(point[0]), quantize(point[1]), quantize(point[2])};
}

auto canonical_face(quantized_point a, quantized_point b, quantized_point c)
    -> quantized_face {
  const std::array<quantized_face, 3> rotations{{
      {a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]},
      {b[0], b[1], b[2], c[0], c[1], c[2], a[0], a[1], a[2]},
      {c[0], c[1], c[2], a[0], a[1], a[2], b[0], b[1], b[2]},
  }};
  return *std::min_element(rotations.begin(), rotations.end());
}

auto exact_mesh_digest(const mesh_type &mesh) -> std::string {
  fnv1a64 digest;
  digest.add_u64(mesh.points().size());
  digest.add_u64(mesh.faces().size());
  for (const auto point : mesh.points())
    for (std::size_t axis = 0; axis < 3; ++axis)
      digest.add_float(static_cast<float>(point[axis]));
  for (const auto face : mesh.faces())
    for (std::size_t corner = 0; corner < 3; ++corner)
      digest.add_u32(static_cast<std::uint32_t>(face[corner]));
  return digest.hex();
}

auto canonical_mesh_digest(const mesh_type &mesh) -> std::string {
  std::vector<quantized_face> faces;
  faces.reserve(mesh.faces().size());
  const auto points = mesh.points();
  for (const auto face : mesh.faces()) {
    faces.push_back(canonical_face(quantized(points[face[0]]),
                                   quantized(points[face[1]]),
                                   quantized(points[face[2]])));
  }
  std::sort(faces.begin(), faces.end());
  fnv1a64 digest;
  digest.add_u64(faces.size());
  for (const auto &face : faces)
    for (const auto coordinate : face)
      digest.add_i64(coordinate);
  return digest.hex();
}

auto f32_bits(float value) -> std::uint32_t {
  std::uint32_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

struct exact_face_record {
  std::array<std::uint32_t, 9> key{};
  std::array<float, 9> values{};
};

template <typename Face>
auto exact_oriented_face_record(const mesh_type &mesh, const Face &face)
    -> exact_face_record {
  const auto points = mesh.points();
  std::array<exact_face_record, 3> rotations{};
  for (std::size_t rotation = 0; rotation < rotations.size(); ++rotation) {
    for (std::size_t corner = 0; corner < 3; ++corner) {
      const auto point_index = face[(corner + rotation) % 3];
      if (point_index < 0 ||
          static_cast<std::size_t>(point_index) >= points.size())
        throw std::runtime_error(
            "canonical face soup references an invalid vertex");
      const auto point = points[point_index];
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto offset = corner * 3 + axis;
        rotations[rotation].values[offset] = static_cast<float>(point[axis]);
        if (!std::isfinite(rotations[rotation].values[offset]))
          throw std::runtime_error(
              "cleanup output contains a non-finite coordinate");
        rotations[rotation].key[offset] =
            f32_bits(rotations[rotation].values[offset]);
      }
    }
  }
  return *std::min_element(
      rotations.begin(), rotations.end(),
      [](const auto &left, const auto &right) { return left.key < right.key; });
}

auto clean_validation_sidecar(const mesh_type &mesh)
    -> std::vector<std::uint8_t> {
  std::vector<exact_face_record> faces;
  faces.reserve(mesh.faces().size());
  for (const auto face : mesh.faces())
    faces.push_back(exact_oriented_face_record(mesh, face));
  std::sort(faces.begin(), faces.end(), [](const auto &left, const auto &right) {
    return left.key < right.key;
  });
  auto bytes = begin_validation_sidecar(kValidationClean, faces.size());
  bytes.reserve(bytes.size() + faces.size() * 36);
  for (const auto &face : faces)
    for (const auto coordinate : face.values)
      append_f32_le(bytes, coordinate);
  return bytes;
}

auto canonical_exact_mesh_sha256(const mesh_type &mesh) -> std::string {
  const auto sidecar = clean_validation_sidecar(mesh);
  std::vector<std::uint8_t> exact;
  exact.reserve(8 + sidecar.size() - 16);
  append_u64_le(exact, mesh.faces().size());
  exact.insert(exact.end(), sidecar.begin() + 16, sidecar.end());
  return sha256_hex(exact);
}

auto input_aabb_diagonal(const mesh_type &mesh) -> double {
  if (mesh.points().size() == 0)
    throw std::runtime_error("input scale is undefined for an empty mesh");
  const auto first = mesh.points()[0];
  std::array<float, 3> minimum{};
  std::array<float, 3> maximum{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const auto value = static_cast<float>(first[axis]);
    if (!std::isfinite(value))
      throw std::runtime_error("input scale requires finite vertices");
    minimum[axis] = value;
    maximum[axis] = value;
  }
  for (const auto point : mesh.points()) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const auto value = static_cast<float>(point[axis]);
      if (!std::isfinite(value))
        throw std::runtime_error("input scale requires finite vertices");
      minimum[axis] = std::min(minimum[axis], value);
      maximum[axis] = std::max(maximum[axis], value);
    }
  }
  const auto dx = static_cast<double>(maximum[0]) -
                  static_cast<double>(minimum[0]);
  const auto dy = static_cast<double>(maximum[1]) -
                  static_cast<double>(minimum[1]);
  const auto dz = static_cast<double>(maximum[2]) -
                  static_cast<double>(minimum[2]);
  const auto diagonal = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (!std::isfinite(diagonal) || diagonal <= 0.0)
    throw std::runtime_error("input AABB diagonal must be finite and positive");
  return diagonal;
}

auto f64_bits_hex(double value) -> std::string {
  std::uint64_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(16) << bits;
  return out.str();
}

auto json_f64(double value) -> std::string {
  if (!std::isfinite(value))
    throw std::runtime_error("cannot encode a non-finite JSON number");
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}

auto scalar_digest(float value, lane_outcome &outcome) -> void {
  fnv1a64 exact;
  exact.add_float(value);
  fnv1a64 canonical;
  if (std::isfinite(value))
    canonical.add_i64(quantize(value));
  else
    canonical.add_u64(UINT64_MAX);
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization = "scalar quantized to 1e-6";
  outcome.scalar0 = value;
  outcome.invalid_result_count = std::isfinite(value) ? 0 : 1;
}

auto make_non_manifold_fixture() -> mesh_type {
  mesh_type mesh;
  mesh.points_buffer().reserve(5);
  mesh.points_buffer().emplace_back(0.0f, 0.0f, 0.0f);
  mesh.points_buffer().emplace_back(1.0f, 0.0f, 0.0f);
  mesh.points_buffer().emplace_back(0.0f, 1.0f, 0.0f);
  mesh.points_buffer().emplace_back(0.0f, -1.0f, 0.0f);
  mesh.points_buffer().emplace_back(0.0f, 0.0f, 1.0f);
  mesh.faces_buffer().reserve(3);
  mesh.faces_buffer().emplace_back(0, 1, 2);
  mesh.faces_buffer().emplace_back(1, 0, 3);
  mesh.faces_buffer().emplace_back(0, 1, 4);
  return mesh;
}

auto compiler_string() -> std::string {
#if defined(_MSC_VER)
  return "MSVC " + std::to_string(_MSC_VER) + "." +
         std::to_string(_MSC_FULL_VER);
#elif defined(__clang__)
  return "Clang " __clang_version__;
#elif defined(__GNUC__)
  return "GCC " __VERSION__;
#else
  return "unknown";
#endif
}

auto equivalence_for(std::string_view operation) -> equivalence_metadata {
  if (operation == "adjacency_build_edge_face_csr")
    return {"exact_common_contract", "native_library_cpu",
            "fresh native topology and owned canonical source-edge face-incidence CSR",
            {"native topology construction, extraction, sorting, packing and disposal are timed; no repair or skipped incidences"}};
  if (operation == "neighborhoods_within2")
    return {"exact_common_contract", "native_library_cpu",
            "all source vertices reachable within two mesh-edge hops, excluding "
            "the seed; owned packed output sorted by source vertex then neighbor ID",
            {"vertex-link preparation is excluded; per-block ID sorting is timed",
             "native offsets use signed 32-bit storage; BCV1 widens offsets to u64 outside timing"}};
  if (operation == "bvh_build")
    return {"exact_common_contract", "native_library_cpu",
            "build an AABB acceleration structure over identical indexed "
            "triangles; certify it with the common 4096 closest-point probes",
            {"BVH nodes and primitive order are implementation details and "
             "are not compared"}};
  if (operation == "closest_point_scalar_4096")
    return {"exact_common_contract", "native_library_cpu",
            "4096 ordered scalar point-to-triangle-mesh nearest queries on a "
            "prepared AABB tree; squared distance, closest point, and output "
            "writes are timed",
            {"tree construction and query generation are excluded"}};
  if (operation == "closest_point_parallel_4096")
    return {"exact_common_contract", "adapter_parallel_cpu",
            "the scalar closest-point contract executed as an ordered TBB "
            "batch with the declared thread budget",
            {"Trueform 0.9.17 exposes no native point-to-mesh batch API",
             "must not be merged with native-library timing lanes"}};
  if (operation == "raycast_first_parallel_4096")
    return {"exact_common_contract", "adapter_parallel_cpu",
            "4096 ordered bounded first-hit ray queries on a prepared native "
            "AABB tree with ordered materialized hit/miss, distance, and point",
            {"Trueform 0.9.17 exposes scalar ray_cast/ray_hit; the adapter uses "
             "the declared TBB thread budget for the common parallel batch"}};
  if (operation == "components_manifold")
    return {"narrow_topology_policy", "native_library_cpu",
            "per-face components joined only across edges with exactly two "
            "incident faces",
            {"not equivalent to ordinary shared-edge connectivity on a "
             "non-manifold edge"}};
  if (operation == "components_edge")
    return {"exact_common_contract", "native_library_cpu",
            "per-face components joined when faces share any vertex",
            {"historical operation ID says edge, but Trueform's function is "
             "vertex connectivity"}};
  if (operation == "face_normals")
    return {"exact_common_contract", "native_library_cpu",
            "one oriented unit normal per source triangle in source order", {}};
  if (operation == "vertex_normals_uniform")
    return {"narrow_weighting_mode", "native_library_cpu",
            "one unit normal per source vertex using uniform adjacent-face "
            "normal averaging",
            {"not a baseline for area- or angle-weighted vertex normals"}};
  if (operation == "surface_area")
    return {"exact_common_contract", "native_library_cpu",
            "sum of triangle surface areas in f32 input precision", {}};
  if (operation == "signed_volume")
    return {"narrow_closed_oriented_mesh", "native_library_cpu",
            "signed volume of a clean, closed, positively oriented triangle "
            "mesh in f32 input precision",
            {"not defined here for open or inconsistently oriented inputs"}};
  if (operation == "clean_exact")
    return {"narrow_clean_geometry_only", "native_library_cpu",
            "exact cleanup of a clean, attribute-free indexed triangle mesh",
            {"no attribute, material, provenance, or duplicate-winding parity",
              "not an adversarial triangle-soup cleanup comparison"}};
  if (operation == "mesh_subset_compact_mask_25pct")
    return {"exact_common_contract", "native_library_cpu",
            "select every fourth source face, compact referenced vertices in "
            "ascending source-ID order, and materialize both bidirectional maps",
            {"geometry-only triangular input; mask selection is nonempty and "
             "contains no repeated face IDs"}};
  throw std::runtime_error("unsupported operation: " + std::string(operation));
}

auto feature_for(std::string_view operation) -> std::string_view {
  if (operation == "adjacency_build_edge_face_csr") return "topology.adjacency";
  if (operation == "neighborhoods_within2")
    return "neighborhood.vertex-rings-radius";
  if (operation == "bvh_build" ||
      operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096" ||
      operation == "raycast_first_parallel_4096")
    return "spatial.mesh-query";
  if (operation == "components_manifold" || operation == "components_edge")
    return "topology.connected-components";
  if (operation == "face_normals" ||
      operation == "vertex_normals_uniform" || operation == "surface_area" ||
      operation == "signed_volume")
    return "analysis.measurements-normals";
  if (operation == "clean_exact")
    return "cleanup.mesh-cleanup";
  if (operation == "mesh_subset_compact_mask_25pct")
    return "mesh-ops.subset-reindex-concatenate";
  throw std::runtime_error("unsupported operation: " + std::string(operation));
}

auto exactness_for(std::string_view operation) -> std::string_view {
  if (operation == "adjacency_build_edge_face_csr") return "topology-exact";
  if (operation == "components_manifold" || operation == "components_edge" ||
      operation == "clean_exact" ||
      operation == "mesh_subset_compact_mask_25pct")
    return "topology-exact";
  return "deterministic-numeric";
}

struct manifest_operation_metadata {
  std::string_view canonical_id;
  std::string_view equivalence_contract;
  std::string_view output_hash_algorithm;
  std::string_view output_order;
  std::size_t operations;
};

auto manifest_metadata_for(std::string_view operation)
    -> manifest_operation_metadata {
  if (operation == "adjacency_build_edge_face_csr")
    return {"adjacency_build_edge_face_csr", "source-index-undirected-edge-face-incidence-build-v1",
            "fnv1a64-edge-face-incidence-csr-le-v1", "source-edge-then-source-face-id", 1};
  if (operation == "neighborhoods_within2")
    return {"neighborhoods_within2", "prepared-all-vertex-within2-neighbor-ids-v1",
            "fnv1a64-vertex-neighborhood-csr-u64-u32le-v1",
            "source-vertex-then-neighbor-id", 1};
  if (operation == "bvh_build")
    return {"bvh_build", "aabb-build-certified-by-ordered-nearest-4096-v1",
            "fnv1a64-ordered-nearest-distance2-xyz-q1e-6-le-v1",
            "query-sidecar-order", 1};
  if (operation == "closest_point_scalar_4096")
    return {"closest_point_scalar_4096",
            "prepared-scalar-closest-point-ordered-4096-v1",
            "fnv1a64-ordered-nearest-distance2-xyz-q1e-6-le-v1",
            "query-sidecar-order", kQueryCount};
  if (operation == "closest_point_parallel_4096")
    return {"closest_point_parallel_4096",
            "prepared-parallel-closest-point-ordered-4096-v1",
            "fnv1a64-ordered-nearest-distance2-xyz-q1e-6-le-v1",
            "query-sidecar-order", kQueryCount};
  if (operation == "raycast_first_parallel_4096")
    return {"raycast_first_parallel_4096",
            "prepared-parallel-first-ray-hit-ordered-4096-v1",
            "fnv1a64-ordered-hit-distance-xyz-q1e-6-le-v1",
            "query-sidecar-order", kQueryCount};
  if (operation == "components_manifold")
    return {"components_manifold_edge",
            "face-components-exactly-two-use-edge-v1",
            "fnv1a64-face-partition-first-occurrence-u32le-v1",
            "source-face-order", 1};
  if (operation == "components_edge")
    return {"components_vertex", "face-components-shared-vertex-v1",
            "fnv1a64-face-partition-first-occurrence-u32le-v1",
            "source-face-order", 1};
  if (operation == "face_normals")
    return {"face_normals", "ordered-oriented-unit-face-normals-v1",
            "fnv1a64-ordered-xyz-q1e-6-le-v1", "source-face-order", 1};
  if (operation == "vertex_normals_uniform")
    return {"vertex_normals_uniform",
            "ordered-uniform-adjacent-face-unit-vertex-normals-v1",
            "fnv1a64-ordered-xyz-q1e-6-le-v1", "source-vertex-order", 1};
  if (operation == "surface_area")
    return {"surface_area", "triangle-surface-area-sum-f32-input-v1",
            "fnv1a64-scalar-q1e-6-le-v1", "single-scalar", 1};
  if (operation == "signed_volume")
    return {"signed_volume",
            "oriented-signed-volume-sum-f32-input-v1",
            "fnv1a64-scalar-q1e-6-le-v1", "single-scalar", 1};
  if (operation == "clean_exact")
    return {"clean_exact", "clean-attribute-free-indexed-triangles-v1",
            "fnv1a64-oriented-face-soup-q1e-6-le-v1",
            "canonical-oriented-face-order", 1};
  if (operation == "mesh_subset_compact_mask_25pct")
    return {"mesh_subset_compact_mask_25pct",
            "compact-every-fourth-face-subset-with-bidirectional-maps-v1",
            "fnv1a64-ordered-mesh-subset-q1e-6-u32-v1",
            "vertices-triangles-then-bidirectional-reindex-maps", 1};
  throw std::runtime_error("operation is absent from the workload manifest: " +
                           std::string(operation));
}

auto run_operation(const std::string &operation, const mesh_type &mesh,
                   const query_sidecar &shared_input,
                   const boolcompute_bench::sampling_config &sampling)
    -> lane_result {
  const auto polygons = mesh.polygons();
  const auto &shared_queries = shared_input.queries;
  lane_result result;

  if (operation == "mesh_subset_compact_mask_25pct") {
    if (mesh.faces().empty() ||
        mesh.faces().size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        mesh.points().size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error(
          "compact 25-percent subset requires nonempty signed-int-sized input");
    tf::buffer<bool> mask;
    mask.allocate(mesh.faces().size());
    for (std::size_t face = 0; face < mesh.faces().size(); ++face)
      mask[face] = face % 4 == 0;
    std::optional<subset_validation_oracle> validation_oracle;
    mesh_type subset;
    tf::index_map_buffer<int> face_map;
    tf::index_map_buffer<int> point_map;
    std::vector<std::uint8_t> expected_validation_sidecar;
    result.timed_scope =
        "native compact every-fourth-face subset with ordered geometry and "
        "face/point index-map allocation and materialization";
    result.timing = benchmark_operation([&] {
      auto output =
          tf::reindexed_by_mask<int>(polygons, mask, tf::return_index_map);
      subset = std::move(std::get<0>(output));
      face_map = std::move(std::get<1>(output));
      point_map = std::move(std::get<2>(output));
      black_box(subset);
      black_box(face_map);
      black_box(point_map);
    }, [&] {
      if (!validation_oracle)
        validation_oracle = make_subset_validation_oracle(mesh, mask);
      validate_mesh_subset_exact(subset, point_map, face_map,
                                 *validation_oracle);
      if (expected_validation_sidecar.empty()) {
        const auto maps = normalize_subset_maps(
            point_map, face_map, mesh.points().size(), mesh.faces().size());
        expected_validation_sidecar = mesh_subset_validation_sidecar(
            subset, maps, mesh.points().size(), mesh.faces().size());
      }
      return exact_certification{expected_validation_sidecar, {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      const auto maps = normalize_subset_maps(
          point_map, face_map, mesh.points().size(), mesh.faces().size());
      result.outcome = digest_mesh_subset(subset, maps, mesh.points().size(),
                                          mesh.faces().size());
      result.validation_kind = kValidationMeshSubset;
      result.validation_record_count =
          subset.points().size() + subset.faces().size();
      result.validation_sidecar = mesh_subset_validation_sidecar(
          subset, maps, mesh.points().size(), mesh.faces().size());
    });
    return result;
  }

  if (operation == "adjacency_build_edge_face_csr") {
    adjacency_csr latest;
    result.timed_scope = "fresh native half-edge build; owned canonical edge-face CSR extraction, sorting and packing; native temporary and previous owned output disposal";
    result.timing = benchmark_operation([&] {
      const tf::half_edges<int> topology(polygons);
      const auto records = topology.half_edges_data();
      if (records.size() % 2) throw std::runtime_error("incomplete native half-edge pairs");
      std::vector<std::array<std::uint32_t, 3>> uses;
      uses.reserve(mesh.faces().size() * 3);
      for (std::size_t i = 0; i < records.size(); ++i) {
        const auto &record = records[i];
        if (record.face < 0) continue;
        const auto a = record.vertex, b = records[i ^ 1].vertex;
        if (a < 0 || b < 0) throw std::runtime_error("negative native source vertex");
        uses.push_back({std::uint32_t(std::min(a, b)), std::uint32_t(std::max(a, b)), std::uint32_t(record.face)});
      }
      latest = pack_adjacency_uses(std::move(uses), mesh.points().size(), mesh.faces().size());
      black_box(latest);
    }, [&] { return exact_certification{adjacency_validation_sidecar(latest), {}}; },
       result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      result.validation_kind = kValidationAdjacency;
      result.validation_record_count = latest.edges.size();
      result.validation_sidecar = adjacency_validation_sidecar(latest);
      fnv1a64 digest;
      digest.add_u64(latest.edges.size());
      for (std::size_t i = 16; i < result.validation_sidecar.size(); ++i)
        digest.add_byte(result.validation_sidecar[i]);
      result.outcome.exact_digest = result.outcome.canonical_digest = digest.hex();
      result.outcome.canonicalization = "source-edge-then-source-face-id; multiplicity retained";
      result.outcome.count0 = latest.edges.size();
      result.outcome.count1 = latest.face_ids.size();
      result.outcome.valid = true;
    });
    return result;
  }

  if (operation == "neighborhoods_within2") {
    tf::vertex_link<int> link;
    result.preparation_ms = time_ms([&] { link = tf::make_vertex_link(polygons); });
    tf::offset_block_buffer<int, int> neighborhoods;
    result.timed_scope =
        "compute all within-two-hop neighborhoods on prepared native vertex link; "
        "allocate owned packed output and sort each native block by neighbor ID";
    result.timing = benchmark_operation([&] {
      neighborhoods = tf::make_k_rings(link, 2, false);
      oneapi::tbb::parallel_for(std::size_t{0}, neighborhoods.size(),
                               [&](std::size_t vertex) {
        auto block = neighborhoods[vertex];
        std::sort(block.begin(), block.end());
      });
      black_box(neighborhoods);
    }, [&] {
      return exact_certification{
          neighborhood_validation_sidecar(neighborhoods, mesh.points().size()), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      result.validation_kind = kValidationVertexNeighborhoods;
      result.validation_record_count = mesh.points().size();
      result.validation_sidecar =
          neighborhood_validation_sidecar(neighborhoods, mesh.points().size());
      fnv1a64 digest;
      digest.add_u64(result.validation_record_count);
      for (std::size_t offset = 16; offset < result.validation_sidecar.size(); ++offset)
        digest.add_byte(result.validation_sidecar[offset]);
      result.outcome.exact_digest = digest.hex();
      result.outcome.canonical_digest = digest.hex();
      result.outcome.canonicalization =
          "source vertex order; sorted unique within-two-hop IDs excluding seed; "
          "exact u64 offsets and u32 IDs";
      result.outcome.count0 = neighborhoods.size();
      result.outcome.count1 = neighborhoods.data_buffer().size();
      result.outcome.valid = true;
    });
    return result;
  }

  if (operation == "bvh_build") {
    if (shared_queries.size() != kQueryCount)
      throw std::runtime_error("bvh_build requires the exact shared query set");
    std::unique_ptr<tf::aabb_tree<int, float, 3>> latest;
    result.timed_scope =
        "allocate and build Trueform AABB tree over all input triangles";
    result.timing = benchmark_operation([&] {
      latest = std::make_unique<tf::aabb_tree<int, float, 3>>();
      latest->build(polygons, tf::config_tree(4, 4));
      black_box(latest);
    }, [&] {
      std::vector<nearest_output> outputs(shared_queries.size());
      const auto form = polygons | tf::tag(*latest);
      for (std::size_t index = 0; index < shared_queries.size(); ++index)
        outputs[index] = materialize_nearest(
            tf::neighbor_search(form, shared_queries[index]));
      return exact_certification{nearest_validation_sidecar(outputs), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      std::vector<nearest_output> outputs(shared_queries.size());
      const auto form = polygons | tf::tag(*latest);
      for (std::size_t index = 0; index < shared_queries.size(); ++index)
        outputs[index] = materialize_nearest(
            tf::neighbor_search(form, shared_queries[index]));
      digest_nearest_outputs(outputs, result.outcome);
      result.validation_kind = kValidationNearest;
      result.validation_record_count = outputs.size();
      result.validation_sidecar = nearest_validation_sidecar(outputs);
      result.outcome.count1 = latest->nodes().size();
      result.outcome.valid = result.outcome.valid &&
                             latest->ids().size() == mesh.faces().size() &&
                             latest->nodes().size() > 0;
    });
    return result;
  }

  if (operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096") {
    if (shared_queries.size() != kQueryCount)
      throw std::runtime_error(operation + " requires the exact shared query set");
    tf::aabb_tree<int, float, 3> tree;
    result.preparation_ms = time_ms([&] {
      tree.build(polygons, tf::config_tree(4, 4));
    });
    const auto form = polygons | tf::tag(tree);
    std::vector<nearest_output> outputs(kQueryCount);
    result.timed_scope = operation == "closest_point_scalar_4096"
                             ? "4096 native scalar prepared-tree queries and "
                               "ordered result writes"
                             : "4096 adapter-parallel scalar prepared-tree "
                               "queries and ordered result writes";
    result.timing = benchmark_operation([&] {
      if (operation == "closest_point_scalar_4096") {
        for (std::size_t index = 0; index < shared_queries.size(); ++index)
          outputs[index] =
              materialize_nearest(
                  tf::neighbor_search(form, shared_queries[index]));
      } else {
        oneapi::tbb::parallel_for(
            std::size_t{0}, shared_queries.size(), [&](std::size_t index) {
              outputs[index] =
                  materialize_nearest(
                      tf::neighbor_search(form, shared_queries[index]));
            });
      }
      black_box(outputs);
    }, [&] {
      return exact_certification{nearest_validation_sidecar(outputs), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      digest_nearest_outputs(outputs, result.outcome);
      result.validation_kind = kValidationNearest;
      result.validation_record_count = outputs.size();
      result.validation_sidecar = nearest_validation_sidecar(outputs);
    });
    return result;
  }

  if (operation == "raycast_first_parallel_4096") {
    if (shared_input.rays.size() != kQueryCount)
      throw std::runtime_error(operation + " requires the exact shared ray set");
    tf::aabb_tree<int, float, 3> tree;
    result.preparation_ms = time_ms([&] {
      tree.build(polygons, tf::config_tree(4, 4));
    });
    const auto form = polygons | tf::tag(tree);
    std::vector<ray_output> outputs(kQueryCount);
    result.timed_scope =
        "4096 adapter-parallel native prepared-tree bounded first-hit ray "
        "queries and ordered result writes";
    result.timing = benchmark_operation([&] {
      oneapi::tbb::parallel_for(
          std::size_t{0}, shared_input.rays.size(), [&](std::size_t index) {
            const auto &query = shared_input.rays[index];
            const auto ray = tf::make_ray(query.origin, query.direction);
            const auto hit = tf::ray_hit(
                ray, form, tf::make_ray_config(0.0f, query.max_distance));
            if (!hit) {
              outputs[index] = {};
              return;
            }
            outputs[index] = {
                hit.element,
                true,
                static_cast<float>(hit.info.t),
                {static_cast<float>(hit.info.point[0]),
                 static_cast<float>(hit.info.point[1]),
                 static_cast<float>(hit.info.point[2])}};
          });
      black_box(outputs);
    }, [&] {
      return exact_certification{ray_validation_sidecar(outputs), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      digest_ray_outputs(outputs, result.outcome);
      result.validation_kind = kValidationRayFirst;
      result.validation_record_count = outputs.size();
      result.validation_sidecar = ray_validation_sidecar(outputs);
    });
    return result;
  }

  if (operation == "components_manifold" || operation == "components_edge") {
    tf::connected_component_labels<int> labels;
    result.timed_scope =
        operation == "components_manifold"
            ? "build and materialize exactly-two-use-edge face-component labels"
            : "build and materialize shared-vertex face-component labels";
    result.timing = benchmark_operation([&] {
      labels = operation == "components_manifold"
                   ? tf::make_manifold_edge_connected_component_labels(polygons)
                   : tf::make_edge_connected_component_labels(polygons);
      black_box(labels);
    }, [&] {
      return exact_certification{component_validation_sidecar(labels.labels), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      result.outcome.exact_digest = exact_label_digest(labels.labels);
      result.outcome.canonical_digest =
          canonical_partition_digest(labels.labels);
      result.outcome.canonicalization =
          "source face order; component ids normalized by first occurrence";
      result.outcome.count0 = static_cast<std::uint64_t>(labels.n_components);
      result.outcome.count1 = labels.labels.size();
      result.outcome.valid = labels.n_components == 1 &&
                             labels.labels.size() == mesh.faces().size();
      result.validation_kind = kValidationComponents;
      result.validation_record_count = labels.labels.size();
      result.validation_sidecar = component_validation_sidecar(labels.labels);
    });
    return result;
  }

  if (operation == "face_normals") {
    tf::unit_vectors_buffer<float, 3> normals;
    result.timed_scope = "compute and materialize one face normal per triangle";
    result.timing = benchmark_operation([&] {
      normals = tf::compute_normals(polygons);
      black_box(normals);
    }, [&] {
      return exact_certification{
          normal_validation_sidecar(normals.unit_vectors()), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      digest_normals(normals.unit_vectors(), mesh.faces().size(), result.outcome);
      result.validation_kind = kValidationNormals;
      result.validation_record_count = normals.unit_vectors().size();
      result.validation_sidecar =
          normal_validation_sidecar(normals.unit_vectors());
    });
    return result;
  }

  if (operation == "vertex_normals_uniform") {
    tf::unit_vectors_buffer<float, 3> normals;
    result.timed_scope =
        "compute and materialize uniformly weighted vertex normals";
    result.timing = benchmark_operation([&] {
      normals = tf::compute_point_normals(polygons);
      black_box(normals);
    }, [&] {
      return exact_certification{
          normal_validation_sidecar(normals.unit_vectors()), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      digest_normals(normals.unit_vectors(), mesh.points().size(), result.outcome);
      result.validation_kind = kValidationNormals;
      result.validation_record_count = normals.unit_vectors().size();
      result.validation_sidecar =
          normal_validation_sidecar(normals.unit_vectors());
    });
    return result;
  }

  if (operation == "surface_area") {
    float value = 0.0f;
    result.timed_scope = "compute triangle surface-area sum";
    result.timing = benchmark_operation([&] {
      value = tf::area(polygons);
      black_box(value);
    }, [&] {
      const auto promoted = static_cast<double>(value);
      return exact_certification{scalar_validation_sidecar(promoted),
                                 {promoted}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      scalar_digest(value, result.outcome);
      result.outcome.valid = std::isfinite(value) && value > 0.0f;
      result.validation_kind = kValidationScalar;
      result.validation_record_count = 1;
      result.validation_sidecar =
          scalar_validation_sidecar(static_cast<double>(value));
      result.numeric_output = {static_cast<double>(value)};
    });
    return result;
  }

  if (operation == "signed_volume") {
    float value = 0.0f;
    result.timed_scope = "compute oriented signed-volume sum";
    result.timing = benchmark_operation([&] {
      value = tf::signed_volume(polygons);
      black_box(value);
    }, [&] {
      const auto promoted = static_cast<double>(value);
      return exact_certification{scalar_validation_sidecar(promoted),
                                 {promoted}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      scalar_digest(value, result.outcome);
      result.outcome.valid = std::isfinite(value) && value > 0.0f;
      result.validation_kind = kValidationScalar;
      result.validation_record_count = 1;
      result.validation_sidecar =
          scalar_validation_sidecar(static_cast<double>(value));
      result.numeric_output = {static_cast<double>(value)};
    });
    return result;
  }

  if (operation == "clean_exact") {
    mesh_type cleaned;
    result.timed_scope = "clean and materialize indexed triangle geometry";
    result.timing = benchmark_operation([&] {
      cleaned = tf::cleaned(polygons);
      black_box(cleaned);
    }, [&] {
      return exact_certification{clean_validation_sidecar(cleaned), {}};
    }, result.validation_ms, result.numeric_output_samples, sampling);
    result.validation_ms += time_ms([&] {
      const auto input_area = static_cast<double>(tf::area(polygons));
      const auto output_area = static_cast<double>(tf::area(cleaned.polygons()));
      const auto input_volume = static_cast<double>(tf::signed_volume(polygons));
      const auto output_volume =
          static_cast<double>(tf::signed_volume(cleaned.polygons()));
      const auto input_canonical = canonical_mesh_digest(mesh);
      result.outcome.exact_digest = exact_mesh_digest(cleaned);
      result.outcome.canonical_digest = canonical_mesh_digest(cleaned);
      result.outcome.canonicalization =
          "orientation-preserving cyclic face normalization, lexicographic "
          "face order, xyz quantized to 1e-6";
      result.outcome.count0 = cleaned.points().size();
      result.outcome.count1 = cleaned.faces().size();
      result.outcome.scalar0 =
          input_area == 0.0 ? 0.0 : (output_area - input_area) / input_area;
      result.outcome.scalar1 = input_volume == 0.0
                                   ? 0.0
                                   : (output_volume - input_volume) / input_volume;
      result.outcome.canonical_matches_input =
          result.outcome.canonical_digest == input_canonical;
      result.outcome.valid =
          tf::is_closed(cleaned.polygons()) &&
          tf::is_manifold(cleaned.polygons()) &&
          cleaned.points().size() == mesh.points().size() &&
          cleaned.faces().size() == mesh.faces().size() &&
          result.outcome.canonical_matches_input &&
          std::abs(result.outcome.scalar0) < 1.0e-5 &&
          std::abs(result.outcome.scalar1) < 1.0e-5;
      result.validation_kind = kValidationClean;
      result.validation_record_count = cleaned.faces().size();
      result.validation_sidecar = clean_validation_sidecar(cleaned);
    });
    return result;
  }

  throw std::runtime_error("unsupported operation: " + operation);
}

auto write_string_array(std::ostream &out,
                        const std::vector<std::string> &values) -> void {
  out << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index)
      out << ',';
    out << '"' << json_escape(values[index]) << '"';
  }
  out << ']';
}

auto write_number_array(std::ostream &out,
                        const std::vector<double> &values) -> void {
  out << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index)
      out << ',';
    out << json_f64(values[index]);
  }
  out << ']';
}

auto write_distribution(std::ostream &out, const std::vector<double> &samples,
                        double median, double p95, double p99,
                        double mad) -> void {
  const auto bounds = std::minmax_element(samples.begin(), samples.end());
  out << "{\"n\":" << samples.size() << ",\"median\":" << median
      << ",\"p95\":" << p95 << ",\"p99\":" << p99 << ",\"mad\":"
      << mad << ",\"min\":" << *bounds.first << ",\"max\":"
      << *bounds.second << '}';
}

auto parse_thread_budget(const char *text) -> std::size_t {
  const std::string value(text);
  if (value.empty() || value.front() == '-' || value.front() == '+')
    throw std::runtime_error("THREAD_BUDGET must be a positive integer");
  std::size_t consumed = 0;
  const auto parsed = std::stoull(value, &consumed);
  if (consumed != value.size() || parsed == 0 ||
      parsed > static_cast<unsigned long long>(
                   std::numeric_limits<std::size_t>::max()))
    throw std::runtime_error("THREAD_BUDGET must be a positive integer");
  return static_cast<std::size_t>(parsed);
}

auto required_environment(const char *name) -> std::string {
  const auto *value = std::getenv(name);
  if (value == nullptr || *value == '\0')
    throw std::runtime_error(std::string(name) + " is required");
  return value;
}

auto custom_fixture_id_for(std::string_view scale) -> std::string {
  const auto *value = std::getenv("BOOLCOMPUTE_MATRIX_CUSTOM_FIXTURE_ID");
  if (scale == "small" || scale == "medium" || scale == "huge" ||
      scale == "giant") {
    if (value != nullptr)
      throw std::runtime_error(
          "BOOLCOMPUTE_MATRIX_CUSTOM_FIXTURE_ID is forbidden on standard scales");
    return {};
  }
  if (scale != "custom")
    throw std::runtime_error("SCALE is absent from the workload manifest: " +
                             std::string(scale));
  if (value == nullptr || *value == '\0')
    throw std::runtime_error(
        "custom SCALE requires BOOLCOMPUTE_MATRIX_CUSTOM_FIXTURE_ID");
  const std::string id(value);
  const auto is_alphanumeric = [](unsigned char character) {
    return (character >= 'a' && character <= 'z') ||
           (character >= '0' && character <= '9');
  };
  if (id.size() > 64 || !is_alphanumeric(id.front()) ||
      !std::all_of(id.begin(), id.end(), [&](unsigned char character) {
        return is_alphanumeric(character) || character == '-' || character == '_';
      }))
    throw std::runtime_error(
        "custom fixture ID must match [a-z0-9][a-z0-9_-]{0,63}");
  return id;
}

auto required_sha256_environment(const char *name) -> std::string {
  const auto value = required_environment(name);
  if (value.size() != 64 ||
      !std::all_of(value.begin(), value.end(), [](unsigned char character) {
        return (character >= '0' && character <= '9') ||
               (character >= 'a' && character <= 'f');
      }))
    throw std::runtime_error(std::string(name) +
                             " must be 64 lowercase hexadecimal digits");
  return value;
}

auto required_u64_environment(const char *name) -> std::uint64_t {
  const auto value = required_environment(name);
  if (!std::all_of(value.begin(), value.end(), [](unsigned char character) {
        return character >= '0' && character <= '9';
      }))
    throw std::runtime_error(std::string(name) +
                             " must be an unsigned decimal integer");
  std::size_t consumed = 0;
  const auto parsed = std::stoull(value, &consumed);
  if (consumed != value.size() ||
      parsed > static_cast<unsigned long long>(
                   std::numeric_limits<std::uint64_t>::max()))
    throw std::runtime_error(std::string(name) +
                             " must be an unsigned decimal integer");
  return static_cast<std::uint64_t>(parsed);
}

auto required_query_evidence(const std::filesystem::path &query_path)
    -> std::string {
  const auto value =
      required_environment("BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE");
  if (value.find('\\') != std::string::npos)
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must use forward slashes");
  const std::filesystem::path evidence(value);
  if (evidence.empty() || evidence.is_absolute() || evidence.has_root_name() ||
      evidence.has_root_directory())
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must be repository-relative");
  for (const auto &component : evidence) {
    if (component == "..")
      throw std::runtime_error(
          "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must not contain '..'");
  }
  if (evidence.begin() != evidence.end() && *evidence.begin() == ".local")
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must not name .local evidence");
  if (evidence.lexically_normal().generic_string() != value)
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must be a normalized path");
  std::error_code error;
  const auto matches = std::filesystem::equivalent(
      std::filesystem::absolute(evidence), query_path, error);
  if (error || !matches)
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must identify QUERY.raw");
  return value;
}

auto requires_queries(std::string_view operation) -> bool {
  return operation == "bvh_build" ||
         operation == "closest_point_scalar_4096" ||
         operation == "closest_point_parallel_4096" ||
         operation == "raycast_first_parallel_4096";
}

auto uses_ray_queries(std::string_view operation) -> bool {
  return operation == "raycast_first_parallel_4096";
}

auto validation_kind_name(std::uint32_t kind) -> std::string_view {
  switch (kind) {
  case kValidationAdjacency: return "edge-face-incidence";
  case kValidationVertexNeighborhoods:
    return "vertex-neighborhoods";
  case kValidationNearest:
    return "nearest_triangle_u32_d2_xyz_f32";
  case kValidationComponents:
    return "normalized_component_label_u32";
  case kValidationNormals:
    return "normal_xyz_f32";
  case kValidationScalar:
    return "scalar_f64";
  case kValidationClean:
    return "canonical_oriented_face_soup_f32";
  case kValidationRayFirst:
    return "ray_first_hit_flag_u32_distance_xyz_f32";
  case kValidationMeshSubset:
    return "ordered_mesh_subset_digest";
  default:
    throw std::runtime_error("unsupported BCV1 validation kind");
  }
}

auto validation_payload_algorithm(std::uint32_t kind) -> std::string_view {
  switch (kind) {
  case kValidationAdjacency: return "edge-face-incidence-csr-le-v1";
  case kValidationVertexNeighborhoods:
    return "vertex-neighborhood-csr-u64-u32le-v1";
  case kValidationNearest:
    return "ordered-nearest-triangle-u32le-distance2-xyz-f32le-v1";
  case kValidationComponents:
    return "source-face-order-first-occurrence-normalized-label-u32le-v1";
  case kValidationNormals:
    return "source-order-xyz-f32le-v1";
  case kValidationScalar:
    return "scalar-f64le-v1";
  case kValidationClean:
    return "oriented-cyclic-min-unsigned-u32-sorted-face-soup-xyz-f32le-v1";
  case kValidationRayFirst:
    return "ordered-hit-flag-u32le-distance-xyz-f32le-v1";
  case kValidationMeshSubset:
    return "source-output-counts-policy-layout-sha256-ordered-geometry-maps-v1";
  default:
    throw std::runtime_error("unsupported BCV1 validation kind");
  }
}

auto validation_value_count(std::uint32_t kind, std::uint64_t records,
                           std::uint64_t neighbor_ids = 0)
    -> std::uint64_t {
  switch (kind) {
  case kValidationAdjacency: return records * 3 + 3 + neighbor_ids;
  case kValidationVertexNeighborhoods:
    return records + 1 + neighbor_ids;
  case kValidationNearest:
    return records * 5;
  case kValidationComponents:
  case kValidationScalar:
    return records;
  case kValidationNormals:
    return records * 3;
  case kValidationClean:
    return records * 9;
  case kValidationRayFirst:
    return records * 5;
  case kValidationMeshSubset:
    return records;
  default:
    throw std::runtime_error("unsupported BCV1 validation kind");
  }
}

auto output_exact_hash_algorithm(std::uint32_t kind) -> std::string_view {
  switch (kind) {
  case kValidationAdjacency: return "sha256-edge-face-incidence-csr-le-v1";
  case kValidationVertexNeighborhoods:
    return "sha256-vertex-neighborhood-csr-u64-u32le-v1";
  case kValidationNearest:
    return "sha256-ordered-f32-distance2-xyz-v1";
  case kValidationComponents:
    return "sha256-face-partition-first-occurrence-u32le-v1";
  case kValidationNormals:
    return "sha256-ordered-f32xyz-v1";
  case kValidationScalar:
    return "sha256-ordered-f64le-v1";
  case kValidationClean:
    return "sha256-oriented-face-soup-exact-f32-v1";
  case kValidationRayFirst:
    return "sha256-ordered-hit-distance-xyz-f32-v1";
  case kValidationMeshSubset:
    return "sha256-ordered-mesh-subset-digest-v1";
  default:
    throw std::runtime_error("unsupported BCV1 validation kind");
  }
}

auto output_exact_hash_bytes(const lane_result &result)
    -> std::vector<std::uint8_t> {
  const auto &sidecar = result.validation_sidecar;
  const auto records = result.validation_record_count;
  if (result.validation_kind == kValidationMeshSubset) {
    if (sidecar.size() != 88)
      throw std::runtime_error("BCV1 mesh-subset digest payload size is invalid");
    std::vector<std::uint8_t> bytes;
    bytes.reserve(80);
    append_u64_le(bytes, records);
    bytes.insert(bytes.end(), sidecar.begin() + 16, sidecar.end());
    return bytes;
  }
  if (result.validation_kind == kValidationAdjacency) {
    if (sidecar.size() != 40 + records * 16 + result.outcome.count1 * 4)
      throw std::runtime_error("BCV1 adjacency payload size is invalid");
    std::vector<std::uint8_t> bytes;
    append_u64_le(bytes, records);
    bytes.insert(bytes.end(), sidecar.begin() + 16, sidecar.end());
    return bytes;
  }
  if (result.validation_kind == kValidationVertexNeighborhoods) {
    // The producer has checked all offsets and IDs on every invocation. Unlike
    // fixed-width records, this payload has n+1 offsets plus a variable ID list.
    if (records >= (std::numeric_limits<std::size_t>::max() - 16) / 8 ||
        result.outcome.count1 >
            (std::numeric_limits<std::size_t>::max() - 16 - (records + 1) * 8) / 4 ||
        sidecar.size() != 16 + (records + 1) * 8 + result.outcome.count1 * 4)
      throw std::runtime_error("BCV1 neighborhood payload size is invalid");
    std::vector<std::uint8_t> bytes;
    bytes.reserve(sidecar.size() - 8);
    append_u64_le(bytes, records);
    bytes.insert(bytes.end(), sidecar.begin() + 16, sidecar.end());
    return bytes;
  }
  const auto payload_bytes_per_record = [&] {
    switch (result.validation_kind) {
    case kValidationNearest: return std::size_t{20};
    case kValidationComponents: return std::size_t{4};
    case kValidationNormals: return std::size_t{12};
    case kValidationScalar: return std::size_t{8};
    case kValidationClean: return std::size_t{36};
    case kValidationRayFirst: return std::size_t{20};
    default: throw std::runtime_error("unsupported BCV1 validation kind");
    }
  }();
  if (records > (std::numeric_limits<std::size_t>::max() - 16) /
                    payload_bytes_per_record ||
      sidecar.size() != 16 + static_cast<std::size_t>(records) *
                                 payload_bytes_per_record)
    throw std::runtime_error("BCV1 sidecar size does not match its record count");

  std::vector<std::uint8_t> bytes;
  const auto semantic_payload_size =
      result.validation_kind == kValidationNearest ||
              result.validation_kind == kValidationRayFirst
          ? static_cast<std::size_t>(records) *
                (result.validation_kind == kValidationNearest ? 16 : 20)
          : sidecar.size() - 16;
  bytes.reserve(8 + semantic_payload_size);
  append_u64_le(bytes, records);
  if (result.validation_kind == kValidationNearest) {
    for (std::size_t index = 0; index < records; ++index) {
      const auto begin = sidecar.begin() + 16 + index * 20 + 4;
      bytes.insert(bytes.end(), begin, begin + 16);
    }
  } else if (result.validation_kind == kValidationRayFirst) {
    bytes.insert(bytes.end(), sidecar.begin() + 16, sidecar.end());
  } else {
    bytes.insert(bytes.end(), sidecar.begin() + 16, sidecar.end());
  }
  return bytes;
}

auto write_binary_file(const std::filesystem::path &path,
                       const std::vector<std::uint8_t> &bytes) -> void {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output)
    throw std::runtime_error("failed to open validation sidecar output: " +
                             path.string());
  output.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  if (!output)
    throw std::runtime_error("failed to write validation sidecar output: " +
                             path.string());
}

} // namespace

auto main(int argc, char **argv) -> int try {
  const auto sampling = boolcompute_bench::parse_sampling_options(argc, argv);
  if (argc < 5 || argc > 7) {
    std::cerr << "usage: trueform_nonboolean_adapter OPERATION SCALE "
                 "INPUT.obj THREAD_BUDGET [QUERY.raw|-] "
                 "[OUTPUT.bcv|-] [--samples N] [--warmup N]\n";
    return 2;
  }

  const std::string operation = argv[1];
  const std::string scale = argv[2];
  const auto custom_fixture_id = custom_fixture_id_for(scale);
  const auto fixture_source_id = custom_fixture_id.empty()
                                     ? "deformed-sphere/" + scale
                                     : "custom/" + custom_fixture_id;
  const auto custom_fixture_identity =
      custom_fixture_id.empty()
          ? std::string{}
          : ",\"custom_fixture_id\":\"" + json_escape(custom_fixture_id) + "\"";
  const std::filesystem::path input_path =
      std::filesystem::absolute(std::filesystem::path(argv[3]));
  const auto thread_budget = parse_thread_budget(argv[4]);
  const auto equivalence = equivalence_for(operation);
  const auto feature_id = feature_for(operation);
  const auto exactness_class = exactness_for(operation);
  const auto manifest_metadata = manifest_metadata_for(operation);
  const auto canonical_case_id =
      std::string(manifest_metadata.canonical_id) + "/" + scale +
      (custom_fixture_id.empty() ? std::string{} : "/" + custom_fixture_id);
  const auto workload_manifest_sha256 = required_sha256_environment(
      "BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256");
  const auto run_group_id =
      required_environment("BOOLCOMPUTE_MATRIX_RUN_GROUP_ID");
  const auto matrix_seed =
      required_u64_environment("BOOLCOMPUTE_MATRIX_SEED");
  if (matrix_seed != 0)
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_SEED must match workload manifest seed 0");
  const bool query_operation = requires_queries(operation);
  const bool ray_query_operation = uses_ray_queries(operation);
  const bool has_query_path = argc >= 6 && std::string_view(argv[5]) != "-";
  const bool has_output_path = argc >= 7 && std::string_view(argv[6]) != "-";
  if (query_operation && !has_query_path)
    throw std::runtime_error(
        operation + " requires an exact raw query sidecar path");
  if (!query_operation && has_query_path)
    throw std::runtime_error(
        operation + " does not accept a query sidecar; pass '-' before OUTPUT.bcv");
  std::string query_evidence;
  std::filesystem::path query_path;
  if (query_operation) {
    query_path = std::filesystem::absolute(std::filesystem::path(argv[5]));
    query_evidence = required_query_evidence(query_path);
  }

  oneapi::tbb::global_control thread_limit(
      oneapi::tbb::global_control::max_allowed_parallelism, thread_budget);

  mesh_type mesh;
  const auto import_ms = time_ms(
      [&] { mesh = tf::read_obj<int, 3, float>(input_path.string()); });
  if (mesh.empty())
    throw std::runtime_error("failed to load a non-empty triangular OBJ: " +
                             input_path.string());
  if (operation == "neighborhoods_within2" || operation == "adjacency_build_edge_face_csr") {
    if (operation == "adjacency_build_edge_face_csr" &&
        mesh.faces().size() > std::size_t(std::numeric_limits<int>::max()) / 6)
      throw std::runtime_error("native adjacency signed half-edge index limit");
    if (mesh.points().size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("native neighborhood source IDs exceed signed 32-bit storage");
    for (const auto &point : mesh.points())
      for (std::size_t axis = 0; axis < 3; ++axis)
        if (!std::isfinite(point[axis]))
          throw std::runtime_error("neighborhood input contains a non-finite point");
    for (const auto &face : mesh.faces())
      for (std::size_t corner = 0; corner < 3; ++corner)
        if (face[corner] < 0 ||
            static_cast<std::size_t>(face[corner]) >= mesh.points().size())
          throw std::runtime_error("neighborhood input contains an out-of-range vertex ID");
  }

  query_sidecar query_input;
  double query_import_ms = 0.0;
  if (query_operation) {
    query_import_ms =
        time_ms([&] { query_input = read_query_sidecar(query_path, ray_query_operation); });
  }

  bool input_closed = false;
  bool input_manifold = false;
  double input_area = 0.0;
  double input_signed_volume = 0.0;
  std::string input_exact_digest;
  std::string input_canonical_digest;
  std::string input_geometry_sha256;
  std::string input_canonical_exact_sha256;
  double input_scale = 0.0;
  std::string input_scale_bits;
  const auto input_audit_ms = time_ms([&] {
    input_closed = tf::is_closed(mesh.polygons());
    input_manifold = tf::is_manifold(mesh.polygons());
    input_area = static_cast<double>(tf::area(mesh.polygons()));
    input_signed_volume =
        static_cast<double>(tf::signed_volume(mesh.polygons()));
    input_exact_digest = exact_mesh_digest(mesh);
    input_canonical_digest = canonical_mesh_digest(mesh);
    input_geometry_sha256 = sha256_hex(exact_geometry_bytes(mesh));
    input_canonical_exact_sha256 = canonical_exact_mesh_sha256(mesh);
    input_scale = input_aabb_diagonal(mesh);
    input_scale_bits = f64_bits_hex(input_scale);
  });

  const auto non_manifold = make_non_manifold_fixture();
  tf::connected_component_labels<int> non_manifold_manifold_labels;
  tf::connected_component_labels<int> non_manifold_vertex_labels;
  bool non_manifold_reported = false;
  const auto non_manifold_probe_ms = time_ms([&] {
    non_manifold_reported = !tf::is_manifold(non_manifold.polygons());
    non_manifold_manifold_labels =
        tf::make_manifold_edge_connected_component_labels(
            non_manifold.polygons());
    non_manifold_vertex_labels =
        tf::make_edge_connected_component_labels(non_manifold.polygons());
  });
  const bool non_manifold_probe_passed =
      non_manifold_reported &&
      non_manifold_manifold_labels.n_components == 3 &&
      non_manifold_vertex_labels.n_components == 1;

  auto result = run_operation(operation, mesh, query_input, sampling);
  if (result.validation_sidecar.size() < 16)
    throw std::runtime_error("operation did not produce a BCV1 validation sidecar");
  const auto output_file_sha256 = sha256_hex(result.validation_sidecar);
  const auto output_exact_sha256 =
      sha256_hex(output_exact_hash_bytes(result));
  const auto query_sha256 =
      query_operation
          ? query_identity_sha256(query_input.bytes, ray_query_operation)
          : std::string{};
  double validation_output_export_ms = 0.0;
  if (has_output_path) {
    const auto output_path =
        std::filesystem::absolute(std::filesystem::path(argv[6]));
    validation_output_export_ms = time_ms(
        [&] { write_binary_file(output_path, result.validation_sidecar); });
  }
  const bool input_valid = operation == "neighborhoods_within2" || operation == "adjacency_build_edge_face_csr" ||
                          (input_closed && input_manifold &&
                           std::isfinite(input_area) && input_area > 0.0 &&
                           std::isfinite(input_signed_volume) &&
                           input_signed_volume > 0.0);
  const bool valid = input_valid && non_manifold_probe_passed &&
                     result.outcome.valid &&
                     std::string(TF_BENCH_TRUEFORM_VERSION) == "0.9.17";
  const bool publication_metadata_complete =
      std::string(TF_BENCH_TRUEFORM_REVISION) != "unreported" &&
      std::string(TF_BENCH_ADAPTER_REVISION) != "unreported";

  std::cout << std::fixed << std::setprecision(9);
  std::cout << "{\"schema\":\"boolcompute-competitor-adapter-row-1\""
            << ",\"library\":{\"name\":\"Trueform\",\"version\":\""
            << json_escape(TF_BENCH_TRUEFORM_VERSION)
            << "\",\"revision\":\""
            << json_escape(TF_BENCH_TRUEFORM_REVISION) << "\"}"
            << ",\"adapter\":{\"name\":\"trueform-nonboolean\",\"revision\":\""
            << json_escape(TF_BENCH_ADAPTER_REVISION) << "\"}"
            << ",\"build\":{\"compiler\":\"" << json_escape(compiler_string())
            << "\",\"configuration\":\""
            << json_escape(TF_BENCH_BUILD_CONFIGURATION)
            << "\",\"flags\":\"" << json_escape(TF_BENCH_BUILD_FLAGS)
            << "\",\"thread_budget\":" << thread_budget
            << ",\"publication_metadata_complete\":"
            << (publication_metadata_complete ? "true" : "false") << '}'
            << ",\"matrix_engine\":{\"id\":\"trueform-0.9.17-cpu\""
            << ",\"library\":\"Trueform\",\"version\":\""
            << json_escape(TF_BENCH_TRUEFORM_VERSION)
            << "\",\"commit\":\"" << json_escape(TF_BENCH_TRUEFORM_REVISION)
            << "\",\"adapter_commit\":\""
            << json_escape(TF_BENCH_ADAPTER_REVISION)
            << "\",\"device\":\"cpu\",\"build_flags\":[\""
            << json_escape(TF_BENCH_BUILD_FLAGS) << "\"],\"threads\":"
            << thread_budget << '}'
            << ",\"matrix_feature_id\":\"" << json_escape(feature_id)
            << "\",\"matrix_case_id\":\"" << json_escape(canonical_case_id)
            << '"'
            << ",\"lane\":{\"operation_id\":\"" << json_escape(operation)
            << "\",\"case_id\":\"" << json_escape(canonical_case_id)
            << "\",\"execution\":\"" << json_escape(equivalence.execution)
            << "\",\"equivalence_level\":\"" << json_escape(equivalence.level)
            << "\",\"equivalence_contract_id\":\""
            << json_escape(manifest_metadata.equivalence_contract) << "\""
            << ",\"output_hash_algorithm\":\""
            << json_escape(manifest_metadata.output_hash_algorithm) << "\""
            << ",\"contract\":\"" << json_escape(equivalence.contract)
            << "\",\"limitations\":";
  write_string_array(std::cout, equivalence.limitations);
  std::cout << '}'
            << ",\"fixture\":{\"scale\":\"" << json_escape(scale)
            << "\",\"source_id\":\"" << json_escape(fixture_source_id)
            << "\",\"vertices\":" << mesh.points().size()
            << ",\"triangles\":" << mesh.faces().size()
            << ",\"closed\":" << (input_closed ? "true" : "false")
            << ",\"manifold\":" << (input_manifold ? "true" : "false")
            << ",\"surface_area\":" << input_area
            << ",\"signed_volume\":" << input_signed_volume
            << ",\"exact_digest_fnv1a64\":\"" << input_exact_digest
            << "\",\"canonical_digest_fnv1a64\":\""
            << input_canonical_digest
            << "\",\"exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
            << ",\"exact_sha256\":\"" << input_geometry_sha256 << '"'
            << ",\"ordered_input_geometry_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
            << ",\"ordered_input_geometry_sha256\":\""
            << input_geometry_sha256 << "\"}"
            << ",\"input_validation\":{\"exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
            << ",\"exact_hash\":\"" << input_geometry_sha256 << "\""
            << ",\"canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
            << ",\"canonical_exact_hash\":\""
            << input_canonical_exact_sha256 << "\""
            << ",\"scale_algorithm\":\"aabb-diagonal-f64-v1\""
            << ",\"scale\":" << json_f64(input_scale)
            << ",\"scale_bits\":\"" << input_scale_bits << "\"}"
            << ",\"sidecars\":{\"query_input\":";
  if (query_operation) {
    const auto query_count = ray_query_operation ? query_input.rays.size()
                                                 : query_input.queries.size();
    std::cout << "{\"format\":\""
              << (ray_query_operation
                      ? "raw-ordered-origin-direction-max-f32le-v1"
                      : "raw-ordered-xyz-f32le-v1")
              << "\",\"count\":" << query_count
              << ",\"value_count\":" << query_count *
                                                (ray_query_operation ? 7 : 3)
              << ",\"hash_algorithm\":\"sha256-tag-count-payload-v1\""
              << ",\"sha256\":\"" << query_sha256 << "\""
              << ",\"payload_algorithm\":\""
              << (ray_query_operation
                      ? "ordered-origin-direction-max-f32le-v1"
                      : "ordered-xyz-f32le-v1")
              << "\""
              << ",\"evidence\":\"" << json_escape(query_evidence)
              << "\"}";
  } else {
    std::cout << "null";
  }
  std::cout << ",\"validation_output\":{\"format\":\"BCV1\""
            << ",\"kind\":" << result.validation_kind
            << ",\"kind_name\":\""
            << json_escape(validation_kind_name(result.validation_kind)) << '"'
            << ",\"record_count\":" << result.validation_record_count
            << ",\"value_count\":"
            << validation_value_count(result.validation_kind,
                                      result.validation_record_count,
                                      result.outcome.count1)
            << ",\"file_hash_algorithm\":\"sha256-file-bytes\""
            << ",\"file_sha256\":\"" << output_file_sha256 << "\""
            << ",\"exact_hash_algorithm\":\""
            << output_exact_hash_algorithm(result.validation_kind) << "\""
            << ",\"exact_sha256\":\"" << output_exact_sha256 << "\""
            << ",\"payload_algorithm\":\""
            << json_escape(validation_payload_algorithm(result.validation_kind))
            << "\",\"exported\":" << (has_output_path ? "true" : "false")
            << "}}"
            << ",\"timing\":{\"clock\":\"steady_clock\",\"timed_scope\":\""
            << json_escape(result.timed_scope)
            << "\",\"input_import_ms\":" << import_ms
            << ",\"query_input_ms\":" << query_import_ms
            << ",\"input_audit_ms\":" << input_audit_ms
            << ",\"operation_preparation_ms\":" << result.preparation_ms
            << ",\"one_shot_ms\":" << result.timing.one_shot_ms
            << ",\"untimed_warmup_count\":" << sampling.warmups_or(0)
            << ",\"warm_sample_count\":" << sampling.samples
            << ",\"warm_samples_ms\":";
  write_number_array(std::cout, result.timing.warm_samples_ms);
  std::cout
            << ",\"median_ms\":" << result.timing.median_ms
            << ",\"p95_ms\":" << result.timing.p95_ms
            << ",\"p99_ms\":" << result.timing.p99_ms
            << ",\"mad_ms\":" << result.timing.mad_ms
            << ",\"operation_validation_ms\":" << result.validation_ms
            << ",\"validation_output_export_ms\":"
            << validation_output_export_ms
            << ",\"non_manifold_probe_ms\":" << non_manifold_probe_ms << '}'
            << ",\"execution\":{\"serialized\":true,\"benchmark_processes\":1,\"benchmark_agents\":1}"
            << ",\"validation\":{\"canonical_quantum\":"
            << kCanonicalQuantum
            << ",\"canonicalization\":\""
            << json_escape(result.outcome.canonicalization)
            << "\",\"exact_digest_fnv1a64\":\""
            << result.outcome.exact_digest
            << "\",\"canonical_digest_fnv1a64\":\""
            << result.outcome.canonical_digest
            << "\",\"validation_output_file_hash_algorithm\":\"sha256-file-bytes\""
            << ",\"validation_output_file_sha256\":\"" << output_file_sha256
            << "\",\"output_exact_hash_algorithm\":\""
            << output_exact_hash_algorithm(result.validation_kind)
            << "\",\"output_exact_sha256\":\"" << output_exact_sha256
            << "\",\"count0\":" << result.outcome.count0
            << ",\"count1\":" << result.outcome.count1
            << ",\"invalid_result_count\":"
            << result.outcome.invalid_result_count
            << ",\"scalar0\":" << result.outcome.scalar0
            << ",\"scalar1\":" << result.outcome.scalar1
            << ",\"maximum_error\":" << result.outcome.maximum_error
            << ",\"canonical_matches_input\":"
            << (result.outcome.canonical_matches_input ? "true" : "false")
            << ",\"non_manifold_probe\":{\"reported_non_manifold\":"
            << (non_manifold_reported ? "true" : "false")
            << ",\"manifold_edge_components\":"
            << non_manifold_manifold_labels.n_components
            << ",\"vertex_connected_components\":"
            << non_manifold_vertex_labels.n_components
            << ",\"manifold_partition_digest_fnv1a64\":\""
            << canonical_partition_digest(non_manifold_manifold_labels.labels)
            << "\",\"vertex_partition_digest_fnv1a64\":\""
            << canonical_partition_digest(non_manifold_vertex_labels.labels)
            << "\",\"passed\":"
            << (non_manifold_probe_passed ? "true" : "false") << '}'
            << ",\"input_passed\":" << (input_valid ? "true" : "false")
            << ",\"operation_passed\":"
            << (result.outcome.valid ? "true" : "false")
            << ",\"passed\":" << (valid ? "true" : "false") << '}'
            << ",\"matrix_identity\":{\"protocol\":\"boolcompute-cross-library-equivalence-1\""
            << ",\"run_group_id\":\"" << json_escape(run_group_id) << "\""
            << ",\"feature_id\":\"" << json_escape(feature_id) << "\""
            << ",\"case_id\":\""
            << json_escape(canonical_case_id)
            << "\",\"operation_id\":\""
            << json_escape(manifest_metadata.canonical_id) << "\""
            << custom_fixture_identity
            << ",\"input_exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
            << ",\"input_exact_hash\":\"" << input_geometry_sha256 << "\""
            << ",\"input_canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
            << ",\"input_canonical_exact_hash\":\""
            << input_canonical_exact_sha256 << "\""
            << ",\"input_hash_algorithm\":\"fnv1a64-oriented-face-soup-q1e-6-le-v1\""
            << ",\"input_hash\":\"" << input_canonical_digest << "\""
            << ",\"input_scale_algorithm\":\"aabb-diagonal-f64-v1\""
            << ",\"input_scale\":" << json_f64(input_scale)
            << ",\"input_vertices\":" << mesh.points().size()
            << ",\"input_triangles\":" << mesh.faces().size()
            << ",\"equivalence_contract\":\""
            << json_escape(manifest_metadata.equivalence_contract) << "\""
            << ",\"exactness_class\":\"" << exactness_class << "\""
            << ",\"output_residency\":\"cpu\""
            << ",\"residency_contract\":\"cpu-materialized-v1\""
            << ",\"output_exact_hash_algorithm\":\""
            << output_exact_hash_algorithm(result.validation_kind) << "\""
            << ",\"output_exact_hash\":\"" << output_exact_sha256 << "\""
            << ",\"output_count\":" << result.validation_record_count
            << ",\"output_order\":\""
            << json_escape(manifest_metadata.output_order) << "\""
            << ",\"output_hash_algorithm\":\""
            << json_escape(manifest_metadata.output_hash_algorithm) << "\""
            << ",\"output_hash\":\""
            << result.outcome.canonical_digest << "\""
            << ",\"query_hash_algorithm\":";
  if (query_operation)
    std::cout << "\"sha256-tag-count-payload-v1\"";
  else
    std::cout << "null";
  std::cout << ",\"query_hash\":";
  if (query_operation)
    std::cout << '"' << query_sha256 << '"';
  else
    std::cout << "null";
  std::cout << ",\"query_evidence\":";
  if (query_operation)
    std::cout << '"' << json_escape(query_evidence) << '"';
  else
    std::cout << "null";
  std::cout << ",\"workload_manifest_sha256\":\""
            << workload_manifest_sha256 << "\""
            << ",\"seed\":" << matrix_seed
            << ",\"operations\":" << manifest_metadata.operations
            << ",\"unique_operations\":false"
            << ",\"exact_result_cache_allowed\":false}"
            << ",\"matrix_lane\":{\"id\":\"trueform/"
            << json_escape(canonical_case_id)
            << "\",\"engine_id\":\"trueform-0.9.17-cpu\""
            << ",\"role\":\"trueform\",\"status\":\""
            << (valid ? "measured-valid" : "measured-invalid")
            << "\",\"reason\":\""
            << (valid ? (publication_metadata_complete
                              ? "Adapter validation passed; cross-library equivalence comparison is pending."
                              : "Validation passed, but source or adapter revision is unreported.")
                      : "Input, operation-output, or non-manifold policy validation failed.")
            << "\",\"publishable\":false"
            << ",\"device\":\"cpu\",\"cpu_assisted\":false"
            << ",\"exactness_class\":\"" << exactness_class
            << "\",\"output_residency\":\"cpu\""
            << ",\"observations\":{\"input_import_ms\":[" << import_ms
            << "],\"input_preparation_ms\":[" << result.preparation_ms
            << "],\"one_shot_ms\":[" << result.timing.one_shot_ms
            << "],\"warm_operation_ms\":";
  write_number_array(std::cout, result.timing.warm_samples_ms);
  const std::vector<double> one_shot_sample{result.timing.one_shot_ms};
  std::cout << "},\"summaries\":{\"one_shot_ms\":";
  write_distribution(std::cout, one_shot_sample, result.timing.one_shot_ms,
                     result.timing.one_shot_ms, result.timing.one_shot_ms,
                     0.0);
  std::cout << ",\"warm_operation_ms\":";
  write_distribution(std::cout, result.timing.warm_samples_ms,
                     result.timing.median_ms, result.timing.p95_ms,
                     result.timing.p99_ms, result.timing.mad_ms);
  std::cout << "},\"cache\":{\"immutable_input_hits\":0,"
               "\"exact_result_hits\":0}"
            << ",\"validation\":{\"passed\":"
            << (valid ? "true" : "false")
            << ",\"samples_checked\":" << (sampling.samples + 1 + sampling.warmups_or(0))
            << ",\"canonical_output_hash\":\""
            << result.outcome.canonical_digest
            << "\",\"exact_output_hash\":\"" << result.outcome.exact_digest
            << "\",\"output_exact_hash_algorithm\":\""
            << output_exact_hash_algorithm(result.validation_kind)
            << "\",\"output_exact_hash\":\"" << output_exact_sha256
            << "\",\"invalid_result_count\":"
            << result.outcome.invalid_result_count
            << ",\"maximum_error\":" << result.outcome.maximum_error
            << ",\"numeric_output\":";
  write_number_array(std::cout, result.numeric_output);
  std::cout
            << ",\"numeric_output_samples\":";
  write_number_array(std::cout, result.numeric_output_samples);
  std::cout
            << ",\"equivalence_level\":\"" << json_escape(equivalence.level)
            << "\",\"equivalence_contract\":\""
            << json_escape(manifest_metadata.equivalence_contract)
            << "\",\"limitations\":";
  write_string_array(std::cout, equivalence.limitations);
  std::cout << ",\"failure\":"
            << (valid ? "null"
                      : "\"Input, operation-output, or non-manifold policy validation failed.\"")
            << "}}}\n";
  return valid ? 0 : 4;
} catch (const std::exception &error) {
  std::cerr << "trueform_nonboolean_adapter: " << error.what() << '\n';
  return 1;
}
