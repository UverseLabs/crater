#include "../common/benchmark_sampling.hpp"

#include <MRMesh/MRMesh.h>
#include "adjacency_output.hpp"
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMapOrHashMap.h>
#include <MRMesh/MRPartMapping.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRConvexHull.h>
#include <MRMesh/MRMeshNormals.h>
#include <MRMesh/MRMeshIntersect.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRPointCloud.h>
#include <MRMesh/MRPointsProject.h>
#include <MRMesh/MRPointsToMeshProjector.h>

#include <tbb/global_control.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <array>
#include <cfloat>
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;
constexpr std::size_t kQueryCount = 4096;
constexpr double kCanonicalQuantum = 1.0e-6;
constexpr float kCleanupEpsilon = 2.0e-5f;

struct raw_mesh {
  std::vector<MR::Vector3f> points;
  std::vector<std::array<std::uint32_t, 3>> triangles;
};

struct raw_topology {
  std::size_t boundary_edges{};
  std::size_t non_manifold_edges{};
  std::size_t orientation_conflicts{};
};

struct built_mesh {
  MR::Mesh mesh;
  int skipped_faces{};
};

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
  std::uint32_t validation_kind{};
  std::uint64_t validation_record_count{};
  std::string validation_payload_algorithm;
  std::vector<std::uint8_t> validation_sidecar;
  std::string validation_sidecar_sha256;
  std::string semantic_output_sha256;
  std::vector<double> numeric_output;
  std::vector<std::vector<double>> numeric_output_samples;
};

struct lane_result {
  timing_summary timing;
  lane_outcome outcome;
  double preparation_ms{};
  double validation_ms{};
  std::string timed_scope;
};

struct equivalence_metadata {
  std::string level;
  std::string execution;
  std::string contract;
  std::vector<std::string> limitations;
};

struct cleanup_output {
  MR::Mesh mesh;
  int merged_vertices{};
};

struct subset_output {
  MR::Mesh mesh;
  MR::FaceMapOrHashMap source_faces;
  MR::VertMapOrHashMap source_vertices;
  MR::FaceMapOrHashMap output_faces;
  MR::VertMapOrHashMap output_vertices;
};

struct non_manifold_probe {
  std::size_t raw_non_manifold_edges{};
  int skipped_faces{};
  int valid_vertices{};
  int valid_faces{};
  int edge_components{-1};
  int vertex_components{-1};
  bool imported_without_loss{};
  bool vertex_policy_passed{};
  bool edge_policy_matches_raw_shared_edge{};
};

struct query_input {
  std::vector<MR::Vector3f> points;
  std::vector<MR::Vector3f> ray_origins;
  std::vector<MR::Vector3f> ray_directions;
  float ray_max_distance{};
  std::vector<std::uint8_t> file_bytes;
  std::string sha256;
  std::string file_bytes_sha256;
};

struct ray_batch_output {
  std::vector<float> distances;
  std::vector<MR::FaceId> faces;
  std::vector<MR::Vector3f> points;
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

  void add_i64(std::int64_t value) {
    add_u64(static_cast<std::uint64_t>(value));
  }

  void add_float(float value) {
    std::uint32_t bits{};
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    add_u32(bits);
  }

  void add_double(double value) {
    std::uint64_t bits{};
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    add_u64(bits);
  }

  [[nodiscard]] auto hex() const -> std::string {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << state_;
    return out.str();
  }

private:
  std::uint64_t state_{UINT64_C(14695981039346656037)};
};

class sha256 {
public:
  void add_byte(std::uint8_t byte) {
    buffer_[buffer_size_++] = byte;
    ++byte_count_;
    if (buffer_size_ == buffer_.size()) {
      transform(buffer_.data());
      buffer_size_ = 0;
    }
  }

  void add(const std::vector<std::uint8_t> &bytes) {
    for (const auto byte : bytes)
      add_byte(byte);
  }

  [[nodiscard]] auto hex() const -> std::string {
    auto copy = *this;
    const auto bit_count = copy.byte_count_ * UINT64_C(8);
    copy.add_byte(0x80);
    while (copy.buffer_size_ != 56)
      copy.add_byte(0);
    for (int shift = 56; shift >= 0; shift -= 8)
      copy.add_byte(static_cast<std::uint8_t>(bit_count >> shift));

    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto word : copy.state_)
      out << std::setw(8) << word;
    return out.str();
  }

private:
  static auto rotate_right(std::uint32_t value, unsigned count)
      -> std::uint32_t {
    return (value >> count) | (value << (32 - count));
  }

  void transform(const std::uint8_t *block) {
    static constexpr std::array<std::uint32_t, 64> constants{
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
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
      const auto sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^
                        rotate_right(e, 25);
      const auto choice = (e & f) ^ ((~e) & g);
      const auto temporary1 = h + sum1 + choice + constants[index] +
                              words[index];
      const auto sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^
                        rotate_right(a, 22);
      const auto majority = (a & b) ^ (a & c) ^ (b & c);
      const auto temporary2 = sum0 + majority;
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

  std::array<std::uint32_t, 8> state_{
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffer_size_{};
  std::uint64_t byte_count_{};
};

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

auto append_float_le(std::vector<std::uint8_t> &bytes, float value) -> void {
  std::uint32_t bits{};
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  append_u32_le(bytes, bits);
}

auto append_double_le(std::vector<std::uint8_t> &bytes, double value) -> void {
  std::uint64_t bits{};
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  append_u64_le(bytes, bits);
}

auto read_u32_le(const std::uint8_t *bytes) -> std::uint32_t {
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8) |
         (static_cast<std::uint32_t>(bytes[2]) << 16) |
         (static_cast<std::uint32_t>(bytes[3]) << 24);
}

auto sha256_hex(const std::vector<std::uint8_t> &bytes) -> std::string {
  sha256 digest;
  digest.add(bytes);
  return digest.hex();
}

auto make_validation_sidecar(std::uint32_t kind, std::uint64_t count)
    -> std::vector<std::uint8_t> {
  std::vector<std::uint8_t> bytes{'B', 'C', 'V', '1'};
  append_u32_le(bytes, kind);
  append_u64_le(bytes, count);
  return bytes;
}

auto finish_validation_sidecar(lane_outcome &outcome, std::uint32_t kind,
                               std::uint64_t count,
                               std::string_view payload_algorithm,
                               std::vector<std::uint8_t> bytes,
                               const std::vector<std::uint8_t> &semantic_bytes)
    -> void {
  outcome.validation_kind = kind;
  outcome.validation_record_count = count;
  outcome.validation_payload_algorithm = payload_algorithm;
  outcome.validation_sidecar = std::move(bytes);
  outcome.validation_sidecar_sha256 =
      sha256_hex(outcome.validation_sidecar);
  outcome.semantic_output_sha256 = sha256_hex(semantic_bytes);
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

auto summarize(timing_summary &result, std::size_t sample_count) -> void {
  auto sorted = result.warm_samples_ms;
  if (sorted.size() != sample_count)
    throw std::runtime_error("timing sample count differs from requested count");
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
}

auto outcome_matches(const lane_outcome &expected, const lane_outcome &actual)
    -> bool {
  if (!expected.numeric_output.empty() || !actual.numeric_output.empty()) {
    return expected.valid && actual.valid &&
           expected.invalid_result_count == 0 &&
           actual.invalid_result_count == 0 &&
           expected.numeric_output.size() == actual.numeric_output.size() &&
           std::all_of(actual.numeric_output.begin(), actual.numeric_output.end(),
                       [](double value) { return std::isfinite(value); }) &&
           expected.validation_kind == actual.validation_kind &&
           expected.validation_record_count == actual.validation_record_count &&
           expected.validation_payload_algorithm ==
               actual.validation_payload_algorithm;
  }
  return expected.exact_digest == actual.exact_digest &&
         expected.canonical_digest == actual.canonical_digest &&
         expected.count0 == actual.count0 &&
         expected.count1 == actual.count1 &&
         expected.invalid_result_count == actual.invalid_result_count &&
         expected.scalar0 == actual.scalar0 &&
         expected.scalar1 == actual.scalar1 &&
         expected.maximum_error == actual.maximum_error &&
         expected.canonical_matches_input == actual.canonical_matches_input &&
         expected.valid == actual.valid &&
         expected.validation_kind == actual.validation_kind &&
         expected.validation_record_count == actual.validation_record_count &&
         expected.validation_payload_algorithm ==
             actual.validation_payload_algorithm &&
         expected.validation_sidecar == actual.validation_sidecar &&
         expected.validation_sidecar_sha256 ==
             actual.validation_sidecar_sha256 &&
         expected.semantic_output_sha256 == actual.semantic_output_sha256 &&
         expected.numeric_output == actual.numeric_output;
}

template <typename Function, typename Validator>
auto benchmark_operation(Function &&function, Validator &&validator,
                         double &validation_ms,
                         const boolcompute_bench::sampling_config &sampling)
    -> std::pair<timing_summary, lane_outcome> {
  auto invoke = [&]() {
    const auto start = clock_type::now();
    auto output = function();
    const auto stop = clock_type::now();
    black_box(output);
    lane_outcome outcome;
    validation_ms += time_ms([&] { outcome = validator(output); });
    return std::pair{
        std::chrono::duration<double, std::milli>(stop - start).count(),
        std::move(outcome)};
  };

  timing_summary timing;
  auto [one_shot_ms, expected] = invoke();
  timing.one_shot_ms = one_shot_ms;
  if (!expected.numeric_output.empty())
    expected.numeric_output_samples.push_back(expected.numeric_output);
  for (std::size_t sample = 0; sample < sampling.warmups_or(1); ++sample) {
    auto [warmup_ms, warmup] = invoke();
    (void)warmup_ms;
    if (!outcome_matches(expected, warmup))
      throw std::runtime_error("untimed warm-up output was not deterministic");
  }
  timing.warm_samples_ms.reserve(sampling.samples);
  for (std::size_t sample = 0; sample < sampling.samples; ++sample) {
    auto [milliseconds, actual] = invoke();
    if (!outcome_matches(expected, actual))
      throw std::runtime_error("timed operation output was not deterministic");
    timing.warm_samples_ms.push_back(milliseconds);
    if (!actual.numeric_output.empty())
      expected.numeric_output_samples.push_back(actual.numeric_output);
  }
  summarize(timing, sampling.samples);
  return {std::move(timing), std::move(expected)};
}

auto json_escape(std::string_view value) -> std::string {
  std::string out;
  out.reserve(value.size());
  for (const unsigned char character : value) {
    switch (character) {
    case '\\': out += "\\\\"; break;
    case '"': out += "\\\""; break;
    case '\b': out += "\\b"; break;
    case '\f': out += "\\f"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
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

auto parse_face_index(std::string_view token, std::size_t point_count)
    -> std::uint32_t {
  const auto slash = token.find('/');
  const std::string leading(token.substr(0, slash));
  if (leading.empty())
    throw std::runtime_error("OBJ face contains an empty position index");
  std::size_t consumed = 0;
  const auto parsed = std::stoll(leading, &consumed);
  if (consumed != leading.size() || parsed == 0)
    throw std::runtime_error("OBJ face position index is invalid");
  const auto resolved = parsed > 0
                            ? parsed - 1
                            : static_cast<long long>(point_count) + parsed;
  if (resolved < 0 || resolved >= static_cast<long long>(point_count))
    throw std::runtime_error("OBJ face position index is out of range");
  return static_cast<std::uint32_t>(resolved);
}

auto load_obj(const std::filesystem::path &path) -> raw_mesh {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot open OBJ fixture: " + path.string());
  raw_mesh result;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    std::istringstream parser(line);
    std::string tag;
    if (!(parser >> tag) || tag.front() == '#')
      continue;
    if (tag == "v") {
      float x{}, y{}, z{};
      if (!(parser >> x >> y >> z) || !std::isfinite(x) ||
          !std::isfinite(y) || !std::isfinite(z))
        throw std::runtime_error("invalid OBJ vertex at line " +
                                 std::to_string(line_number));
      result.points.emplace_back(x, y, z);
    } else if (tag == "f") {
      std::vector<std::string> tokens;
      std::string token;
      while (parser >> token) {
        if (!token.empty() && token.front() == '#')
          break;
        tokens.push_back(token);
      }
      if (tokens.size() != 3)
        throw std::runtime_error(
            "adapter accepts only already-triangulated OBJ faces; line " +
            std::to_string(line_number));
      result.triangles.push_back(
          {parse_face_index(tokens[0], result.points.size()),
           parse_face_index(tokens[1], result.points.size()),
           parse_face_index(tokens[2], result.points.size())});
    }
  }
  if (result.points.empty() || result.triangles.empty())
    throw std::runtime_error("OBJ fixture must contain vertices and triangles");
  return result;
}

auto load_query_input(const std::filesystem::path &path, bool ray_queries)
    -> query_input {
  const std::uintmax_t expected_size =
      static_cast<std::uintmax_t>(kQueryCount) * (ray_queries ? 7 : 3) * 4;
  const auto actual_size = std::filesystem::file_size(path);
  if (actual_size != expected_size)
    throw std::runtime_error(
        "raw query sidecar has the wrong byte length: expected " +
        std::to_string(expected_size) + ", got " +
        std::to_string(actual_size));

  query_input result;
  result.file_bytes.resize(static_cast<std::size_t>(actual_size));
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open raw query sidecar");
  input.read(reinterpret_cast<char *>(result.file_bytes.data()),
             static_cast<std::streamsize>(result.file_bytes.size()));
  if (!input || input.gcount() !=
                    static_cast<std::streamsize>(result.file_bytes.size()))
    throw std::runtime_error("cannot read complete raw query sidecar");

  if (ray_queries) {
    result.ray_origins.reserve(kQueryCount);
    result.ray_directions.reserve(kQueryCount);
  } else {
    result.points.reserve(kQueryCount);
  }
  auto offset = std::size_t{0};
  for (std::size_t index = 0; index < kQueryCount; ++index) {
    std::array<float, 3> coordinates{};
    for (auto &coordinate : coordinates) {
      const auto bits = read_u32_le(result.file_bytes.data() + offset);
      offset += 4;
      std::memcpy(&coordinate, &bits, sizeof(coordinate));
      if (!std::isfinite(coordinate))
        throw std::runtime_error(
            "raw query sidecar contains a non-finite coordinate");
    }
    if (!ray_queries) {
      result.points.emplace_back(coordinates[0], coordinates[1],
                                 coordinates[2]);
      continue;
    }
    std::array<float, 3> direction{};
    for (auto &coordinate : direction) {
      const auto bits = read_u32_le(result.file_bytes.data() + offset);
      offset += 4;
      std::memcpy(&coordinate, &bits, sizeof(coordinate));
    }
    float max_distance{};
    const auto max_bits = read_u32_le(result.file_bytes.data() + offset);
    offset += 4;
    std::memcpy(&max_distance, &max_bits, sizeof(max_distance));
    const auto length_squared = direction[0] * direction[0] +
                                direction[1] * direction[1] +
                                direction[2] * direction[2];
    if (!std::all_of(direction.begin(), direction.end(),
                     [](float value) { return std::isfinite(value); }) ||
        !std::isfinite(max_distance) || max_distance <= 0.0f ||
        std::abs(length_squared - 1.0f) >
            8.0f * std::numeric_limits<float>::epsilon() ||
        (index != 0 && max_distance != result.ray_max_distance))
      throw std::runtime_error("raw ray sidecar contains an invalid ray");
    result.ray_origins.emplace_back(coordinates[0], coordinates[1],
                                    coordinates[2]);
    result.ray_directions.emplace_back(direction[0], direction[1],
                                       direction[2]);
    result.ray_max_distance = max_distance;
  }
  result.file_bytes_sha256 = sha256_hex(result.file_bytes);
  std::vector<std::uint8_t> identity;
  const std::string_view tag =
      ray_queries ? "bc-ray-grid-v1" : "bc-query-grid-v1";
  identity.insert(identity.end(), tag.begin(), tag.end());
  identity.push_back(0);
  append_u32_le(identity, static_cast<std::uint32_t>(kQueryCount));
  identity.insert(identity.end(), result.file_bytes.begin(),
                  result.file_bytes.end());
  result.sha256 = sha256_hex(identity);
  return result;
}

auto write_binary_sidecar(const std::filesystem::path &path,
                          const std::vector<std::uint8_t> &bytes) -> void {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output)
    throw std::runtime_error("cannot create validation output sidecar");
  output.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  if (!output)
    throw std::runtime_error("cannot write complete validation output sidecar");
}

auto inspect_topology(const raw_mesh &mesh) -> raw_topology {
  struct edge_info {
    std::uint32_t count{};
    int direction_balance{};
  };
  std::unordered_map<std::uint64_t, edge_info> edges;
  edges.reserve(mesh.triangles.size() * 2);
  for (const auto &triangle : mesh.triangles) {
    for (std::size_t edge = 0; edge < 3; ++edge) {
      const auto a = triangle[edge];
      const auto b = triangle[(edge + 1) % 3];
      const auto lo = std::min(a, b);
      const auto hi = std::max(a, b);
      auto &info = edges[(static_cast<std::uint64_t>(lo) << 32) | hi];
      ++info.count;
      info.direction_balance += a == lo ? 1 : -1;
    }
  }
  raw_topology result;
  for (const auto &[key, info] : edges) {
    (void)key;
    if (info.count == 1)
      ++result.boundary_edges;
    else if (info.count != 2)
      ++result.non_manifold_edges;
    if (info.count == 2 && info.direction_balance != 0)
      ++result.orientation_conflicts;
  }
  return result;
}

auto raw_signed_volume(const raw_mesh &mesh) -> double {
  double volume6 = 0.0;
  for (const auto &triangle : mesh.triangles) {
    const auto &a = mesh.points[triangle[0]];
    const auto &b = mesh.points[triangle[1]];
    const auto &c = mesh.points[triangle[2]];
    volume6 += static_cast<double>(a.x) *
                   (static_cast<double>(b.y) * c.z -
                    static_cast<double>(b.z) * c.y) +
               static_cast<double>(a.y) *
                   (static_cast<double>(b.z) * c.x -
                    static_cast<double>(b.x) * c.z) +
               static_cast<double>(a.z) *
                   (static_cast<double>(b.x) * c.y -
                    static_cast<double>(b.y) * c.x);
  }
  return volume6 / 6.0;
}

auto build_mesh(const raw_mesh &raw) -> built_mesh {
  MR::VertCoords points;
  points.resize(raw.points.size());
  for (std::size_t index = 0; index < raw.points.size(); ++index)
    points[MR::VertId(index)] = raw.points[index];
  MR::Triangulation triangles;
  triangles.resize(raw.triangles.size());
  for (std::size_t index = 0; index < raw.triangles.size(); ++index) {
    const auto &triangle = raw.triangles[index];
    triangles[MR::FaceId(index)] =
        {MR::VertId(triangle[0]), MR::VertId(triangle[1]),
         MR::VertId(triangle[2])};
  }
  built_mesh result;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &result.skipped_faces;
  result.mesh =
      MR::Mesh::fromTriangles(std::move(points), triangles, settings);
  return result;
}

auto validate_input(const raw_mesh &raw, const built_mesh &built) -> void {
  const auto topology = inspect_topology(raw);
  const auto volume = raw_signed_volume(raw);
  if (topology.boundary_edges != 0 || topology.non_manifold_edges != 0 ||
      topology.orientation_conflicts != 0 || built.skipped_faces != 0 ||
      built.mesh.topology.numValidVerts() !=
          static_cast<int>(raw.points.size()) ||
      built.mesh.topology.numValidFaces() !=
          static_cast<int>(raw.triangles.size()) ||
      !built.mesh.topology.isClosed() || !std::isfinite(volume) ||
      volume <= 0.0) {
    std::ostringstream message;
    message << "fixture failed topology/orientation/import gate: boundary="
            << topology.boundary_edges
            << " non_manifold=" << topology.non_manifold_edges
            << " orientation_conflicts=" << topology.orientation_conflicts
            << " skipped=" << built.skipped_faces
            << " vertices=" << built.mesh.topology.numValidVerts()
            << " faces=" << built.mesh.topology.numValidFaces()
            << " closed=" << built.mesh.topology.isClosed()
            << " volume=" << volume;
    throw std::runtime_error(message.str());
  }
}

using quantized_point = std::array<std::int64_t, 3>;
using quantized_face = std::array<std::int64_t, 9>;

auto quantized(const MR::Vector3f &point) -> quantized_point {
  return {quantize(point.x), quantize(point.y), quantize(point.z)};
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

auto exact_raw_mesh_digest(const raw_mesh &mesh) -> std::string {
  fnv1a64 digest;
  digest.add_u64(mesh.points.size());
  digest.add_u64(mesh.triangles.size());
  for (const auto &point : mesh.points) {
    digest.add_float(point.x);
    digest.add_float(point.y);
    digest.add_float(point.z);
  }
  for (const auto &triangle : mesh.triangles)
    for (const auto vertex : triangle)
      digest.add_u32(vertex);
  return digest.hex();
}

auto ordered_input_geometry_sha256(const raw_mesh &mesh) -> std::string {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(16 + mesh.points.size() * 12 + mesh.triangles.size() * 12);
  append_u64_le(bytes, mesh.points.size());
  append_u64_le(bytes, mesh.triangles.size());
  for (const auto &point : mesh.points) {
    append_float_le(bytes, point.x);
    append_float_le(bytes, point.y);
    append_float_le(bytes, point.z);
  }
  for (const auto &triangle : mesh.triangles)
    for (const auto vertex : triangle)
      append_u32_le(bytes, vertex);
  return sha256_hex(bytes);
}

auto canonical_raw_mesh_digest(const raw_mesh &mesh) -> std::string {
  std::vector<quantized_face> faces;
  faces.reserve(mesh.triangles.size());
  for (const auto &triangle : mesh.triangles)
    faces.push_back(canonical_face(quantized(mesh.points[triangle[0]]),
                                   quantized(mesh.points[triangle[1]]),
                                   quantized(mesh.points[triangle[2]])));
  std::sort(faces.begin(), faces.end());
  fnv1a64 digest;
  digest.add_u64(faces.size());
  for (const auto &face : faces)
    for (const auto coordinate : face)
      digest.add_i64(coordinate);
  return digest.hex();
}

auto exact_mesh_digest(const MR::Mesh &mesh) -> std::string {
  fnv1a64 digest;
  digest.add_u64(mesh.topology.numValidVerts());
  digest.add_u64(mesh.topology.numValidFaces());
  std::vector<std::uint32_t> compact_index(
      mesh.points.size(), std::numeric_limits<std::uint32_t>::max());
  std::uint32_t next_vertex = 0;
  for (const auto vertex : mesh.topology.getValidVerts()) {
    const auto &point = mesh.points[vertex];
    compact_index[static_cast<std::size_t>(int(vertex))] = next_vertex++;
    digest.add_float(point.x);
    digest.add_float(point.y);
    digest.add_float(point.z);
  }
  for (const auto face : mesh.topology.getValidFaces()) {
    for (const auto vertex : mesh.topology.getTriVerts(face)) {
      const auto compact =
          compact_index[static_cast<std::size_t>(int(vertex))];
      if (compact == std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("cleanup output face references an invalid vertex");
      digest.add_u32(compact);
    }
  }
  return digest.hex();
}

auto canonical_mesh_digest(const MR::Mesh &mesh) -> std::string {
  std::vector<quantized_face> faces;
  faces.reserve(mesh.topology.numValidFaces());
  for (const auto face : mesh.topology.getValidFaces()) {
    const auto vertices = mesh.topology.getTriVerts(face);
    faces.push_back(canonical_face(quantized(mesh.points[vertices[0]]),
                                   quantized(mesh.points[vertices[1]]),
                                   quantized(mesh.points[vertices[2]])));
  }
  std::sort(faces.begin(), faces.end());
  fnv1a64 digest;
  digest.add_u64(faces.size());
  for (const auto &face : faces)
    for (const auto coordinate : face)
      digest.add_i64(coordinate);
  return digest.hex();
}

auto digest_closest(const std::vector<MR::MeshProjectionResult> &outputs)
    -> lane_outcome {
  lane_outcome outcome;
  auto sidecar = make_validation_sidecar(1, outputs.size());
  sidecar.reserve(sidecar.size() + outputs.size() * 20);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + outputs.size() * 16);
  append_u64_le(semantic, outputs.size());
  fnv1a64 exact;
  fnv1a64 canonical;
  double sum = 0.0;
  double maximum = 0.0;
  std::uint64_t invalid = 0;
  for (const auto &output : outputs) {
    const auto triangle = static_cast<std::uint32_t>(int(output.proj.face));
    exact.add_u32(triangle);
    exact.add_float(output.distSq);
    exact.add_float(output.proj.point.x);
    exact.add_float(output.proj.point.y);
    exact.add_float(output.proj.point.z);
    append_u32_le(sidecar, triangle);
    append_float_le(sidecar, output.distSq);
    append_float_le(sidecar, output.proj.point.x);
    append_float_le(sidecar, output.proj.point.y);
    append_float_le(sidecar, output.proj.point.z);
    append_float_le(semantic, output.distSq);
    append_float_le(semantic, output.proj.point.x);
    append_float_le(semantic, output.proj.point.y);
    append_float_le(semantic, output.proj.point.z);
    const bool finite = output.valid() && std::isfinite(output.distSq) &&
                        output.distSq >= 0.0f &&
                        std::isfinite(output.proj.point.x) &&
                        std::isfinite(output.proj.point.y) &&
                        std::isfinite(output.proj.point.z);
    if (!finite) {
      ++invalid;
      canonical.add_u64(UINT64_MAX);
      continue;
    }
    canonical.add_i64(quantize(output.distSq));
    canonical.add_i64(quantize(output.proj.point.x));
    canonical.add_i64(quantize(output.proj.point.y));
    canonical.add_i64(quantize(output.proj.point.z));
    sum += output.distSq;
    maximum = std::max(maximum, static_cast<double>(output.distSq));
  }
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "query order; squared distance and closest xyz quantized to 1e-6; triangle id excluded from canonical digest";
  outcome.count0 = outputs.size();
  outcome.invalid_result_count = invalid;
  outcome.scalar0 = sum;
  outcome.scalar1 = maximum;
  outcome.valid = outputs.size() == kQueryCount && invalid == 0;
  finish_validation_sidecar(
      outcome, 1, outputs.size(),
      "ordered-nearest-triangle-u32le-distance2-xyz-f32le-v1",
      std::move(sidecar), semantic);
  return outcome;
}

auto digest_pointcloud_closest(
    const std::vector<MR::PointsProjectionResult> &outputs,
    const MR::PointCloud &cloud) -> lane_outcome {
  lane_outcome outcome;
  auto sidecar = make_validation_sidecar(8, outputs.size());
  sidecar.reserve(sidecar.size() + outputs.size() * 20);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + outputs.size() * 16);
  append_u64_le(semantic, outputs.size());
  fnv1a64 exact;
  fnv1a64 canonical;
  double sum = 0.0;
  double maximum = 0.0;
  std::uint64_t invalid = 0;
  for (const auto &output : outputs) {
    const auto point_index = static_cast<std::uint32_t>(int(output.vId));
    const bool valid_index = output.vId.valid() &&
                             output.vId < cloud.points.endId() &&
                             cloud.validPoints.test(output.vId);
    const auto point =
        valid_index ? cloud.points[output.vId] : MR::Vector3f{};
    exact.add_u32(point_index);
    exact.add_float(output.distSq);
    exact.add_float(point.x);
    exact.add_float(point.y);
    exact.add_float(point.z);
    append_u32_le(sidecar, point_index);
    append_float_le(sidecar, output.distSq);
    append_float_le(sidecar, point.x);
    append_float_le(sidecar, point.y);
    append_float_le(sidecar, point.z);
    append_float_le(semantic, output.distSq);
    append_float_le(semantic, point.x);
    append_float_le(semantic, point.y);
    append_float_le(semantic, point.z);
    const bool valid = valid_index && std::isfinite(output.distSq) &&
                       output.distSq >= 0.0f && std::isfinite(point.x) &&
                       std::isfinite(point.y) && std::isfinite(point.z);
    if (!valid) {
      ++invalid;
      canonical.add_u64(UINT64_MAX);
      continue;
    }
    canonical.add_i64(quantize(output.distSq));
    canonical.add_i64(quantize(point.x));
    canonical.add_i64(quantize(point.y));
    canonical.add_i64(quantize(point.z));
    sum += output.distSq;
    maximum = std::max(maximum, static_cast<double>(output.distSq));
  }
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "query order; squared distance and closest source-point xyz quantized to 1e-6; source point id excluded from canonical digest";
  outcome.count0 = outputs.size();
  outcome.count1 = cloud.calcNumValidPoints();
  outcome.invalid_result_count = invalid;
  outcome.scalar0 = sum;
  outcome.scalar1 = maximum;
  outcome.valid = outputs.size() == kQueryCount && invalid == 0;
  finish_validation_sidecar(
      outcome, 8, outputs.size(),
      "point-u32-distance-squared-xyz-f32le-query-order-v1",
      std::move(sidecar), semantic);
  return outcome;
}

auto digest_ray_batch(const ray_batch_output &outputs) -> lane_outcome {
  if (outputs.distances.size() != outputs.faces.size() ||
      outputs.distances.size() != outputs.points.size())
    throw std::runtime_error("multi-ray output arrays have different lengths");
  lane_outcome outcome;
  auto sidecar = make_validation_sidecar(7, outputs.distances.size());
  sidecar.reserve(sidecar.size() + outputs.distances.size() * 20);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + outputs.distances.size() * 20);
  append_u64_le(semantic, outputs.distances.size());
  fnv1a64 exact;
  fnv1a64 canonical;
  double sum = 0.0;
  double maximum = 0.0;
  std::uint64_t misses = 0;
  std::uint64_t invalid = 0;
  for (std::size_t index = 0; index < outputs.distances.size(); ++index) {
    const auto distance = outputs.distances[index];
    const auto &point = outputs.points[index];
    const bool hit = std::isfinite(distance);
    exact.add_u32(hit ? 1u : 0u);
    canonical.add_u32(hit ? 1u : 0u);
    append_u32_le(sidecar, hit ? 1u : 0u);
    append_u32_le(semantic, hit ? 1u : 0u);
    if (!hit) {
      ++misses;
      for (int field = 0; field < 4; ++field) {
        append_float_le(sidecar, 0.0f);
        append_float_le(semantic, 0.0f);
      }
      continue;
    }
    const auto triangle = static_cast<std::uint32_t>(int(outputs.faces[index]));
    const bool finite = distance >= 0.0f && std::isfinite(point.x) &&
                        std::isfinite(point.y) && std::isfinite(point.z) &&
                        outputs.faces[index].valid();
    exact.add_u32(triangle);
    exact.add_float(distance);
    exact.add_float(point.x);
    exact.add_float(point.y);
    exact.add_float(point.z);
    append_float_le(sidecar, distance);
    append_float_le(sidecar, point.x);
    append_float_le(sidecar, point.y);
    append_float_le(sidecar, point.z);
    append_float_le(semantic, distance);
    append_float_le(semantic, point.x);
    append_float_le(semantic, point.y);
    append_float_le(semantic, point.z);
    if (!finite) {
      ++invalid;
      canonical.add_u64(UINT64_MAX);
      continue;
    }
    canonical.add_i64(quantize(distance));
    canonical.add_i64(quantize(point.x));
    canonical.add_i64(quantize(point.y));
    canonical.add_i64(quantize(point.z));
    sum += distance;
    maximum = std::max(maximum, static_cast<double>(distance));
  }
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "ray order; hit flag exact; hit distance and xyz quantized to 1e-6; triangle id excluded from canonical digest";
  outcome.count0 = outputs.distances.size();
  outcome.count1 = misses;
  outcome.invalid_result_count = invalid;
  outcome.scalar0 = sum;
  outcome.scalar1 = maximum;
  outcome.valid = outputs.distances.size() == kQueryCount &&
                  misses == kQueryCount / 4 && invalid == 0;
  finish_validation_sidecar(
      outcome, 7, outputs.distances.size(),
      "ordered-hit-flag-u32le-distance-xyz-f32le-v1", std::move(sidecar),
      semantic);
  return outcome;
}

auto digest_components(const std::pair<MR::Face2RegionMap, int> &components,
                       std::size_t expected_faces) -> lane_outcome {
  lane_outcome outcome;
  fnv1a64 exact;
  fnv1a64 canonical;
  auto sidecar = make_validation_sidecar(2, components.first.size());
  sidecar.reserve(sidecar.size() + components.first.size() * 4);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + components.first.size() * 4);
  append_u64_le(semantic, components.first.size());
  std::map<int, std::uint32_t> normalized;
  std::uint32_t next = 0;
  for (std::size_t index = 0; index < components.first.size(); ++index) {
    const auto label = int(components.first[MR::FaceId(index)]);
    exact.add_u32(static_cast<std::uint32_t>(label));
    const auto [entry, inserted] = normalized.emplace(label, next);
    if (inserted)
      ++next;
    canonical.add_u32(entry->second);
    append_u32_le(sidecar, entry->second);
    append_u32_le(semantic, entry->second);
  }
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "source face order; component ids normalized by first occurrence";
  outcome.count0 = static_cast<std::uint64_t>(components.second);
  outcome.count1 = components.first.size();
  outcome.valid = components.second > 0 &&
                  components.first.size() == expected_faces;
  finish_validation_sidecar(
      outcome, 2, components.first.size(),
      "source-face-order-first-occurrence-normalized-label-u32le-v1",
      std::move(sidecar), semantic);
  return outcome;
}

template <typename Id>
auto digest_normals(const MR::Vector<MR::Vector3f, Id> &normals,
                    std::size_t expected_count) -> lane_outcome {
  lane_outcome outcome;
  auto sidecar = make_validation_sidecar(3, normals.size());
  sidecar.reserve(sidecar.size() + normals.size() * 12);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + normals.size() * 12);
  append_u64_le(semantic, normals.size());
  fnv1a64 exact;
  fnv1a64 canonical;
  std::uint64_t invalid = 0;
  double maximum_error = 0.0;
  for (std::size_t index = 0; index < normals.size(); ++index) {
    const auto normal = normals[Id(index)];
    exact.add_float(normal.x);
    exact.add_float(normal.y);
    exact.add_float(normal.z);
    append_float_le(sidecar, normal.x);
    append_float_le(sidecar, normal.y);
    append_float_le(sidecar, normal.z);
    append_float_le(semantic, normal.x);
    append_float_le(semantic, normal.y);
    append_float_le(semantic, normal.z);
    if (std::isfinite(normal.x) && std::isfinite(normal.y) &&
        std::isfinite(normal.z)) {
      canonical.add_i64(quantize(normal.x));
      canonical.add_i64(quantize(normal.y));
      canonical.add_i64(quantize(normal.z));
    } else {
      canonical.add_u64(UINT64_MAX);
      canonical.add_u64(UINT64_MAX);
      canonical.add_u64(UINT64_MAX);
    }
    const auto length = std::sqrt(static_cast<double>(normal.x) * normal.x +
                                  static_cast<double>(normal.y) * normal.y +
                                  static_cast<double>(normal.z) * normal.z);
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
  outcome.count0 = normals.size();
  outcome.invalid_result_count = invalid;
  outcome.maximum_error = maximum_error;
  outcome.valid = normals.size() == expected_count && invalid == 0;
  finish_validation_sidecar(outcome, 3, normals.size(),
                            "source-order-xyz-f32le-v1",
                            std::move(sidecar), semantic);
  return outcome;
}

auto digest_area_volume(const std::array<double, 2> &values)
    -> lane_outcome {
  lane_outcome outcome;
  auto sidecar = make_validation_sidecar(4, values.size());
  sidecar.reserve(sidecar.size() + values.size() * 8);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + values.size() * 8);
  append_u64_le(semantic, values.size());
  for (const auto value : values)
    append_double_le(sidecar, value);
  for (const auto value : values)
    append_double_le(semantic, value);
  fnv1a64 exact;
  exact.add_double(values[0]);
  exact.add_double(values[1]);
  fnv1a64 canonical;
  if (std::isfinite(values[0]) && std::isfinite(values[1])) {
    canonical.add_i64(quantize(values[0]));
    canonical.add_i64(quantize(values[1]));
  } else {
    canonical.add_u64(UINT64_MAX);
    canonical.add_u64(UINT64_MAX);
  }
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization = "area then signed volume, quantized to 1e-6";
  outcome.count0 = 2;
  outcome.scalar0 = values[0];
  outcome.scalar1 = values[1];
  outcome.invalid_result_count =
      std::isfinite(values[0]) && std::isfinite(values[1]) ? 0 : 1;
  outcome.valid = outcome.invalid_result_count == 0 && values[0] > 0.0 &&
                  values[1] > 0.0;
  outcome.numeric_output.assign(values.begin(), values.end());
  finish_validation_sidecar(outcome, 4, values.size(),
                            "area-then-signed-volume-f64le-v1",
                            std::move(sidecar), semantic);
  return outcome;
}

using exact_face = std::array<float, 9>;

auto float_order_key(float value) -> std::uint32_t {
  std::uint32_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

auto exact_face_less(const exact_face &left, const exact_face &right) -> bool {
  for (std::size_t index = 0; index < left.size(); ++index) {
    const auto left_key = float_order_key(left[index]);
    const auto right_key = float_order_key(right[index]);
    if (left_key != right_key)
      return left_key < right_key;
  }
  return false;
}

auto canonical_exact_face(const MR::Vector3f &a, const MR::Vector3f &b,
                          const MR::Vector3f &c) -> exact_face {
  const std::array<exact_face, 3> rotations{{
      {a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z},
      {b.x, b.y, b.z, c.x, c.y, c.z, a.x, a.y, a.z},
      {c.x, c.y, c.z, a.x, a.y, a.z, b.x, b.y, b.z},
  }};
  return *std::min_element(rotations.begin(), rotations.end(),
                           exact_face_less);
}

auto cleanup_validation_sidecar(const MR::Mesh &mesh)
    -> std::vector<std::uint8_t> {
  std::vector<exact_face> faces;
  faces.reserve(mesh.topology.numValidFaces());
  for (const auto face : mesh.topology.getValidFaces()) {
    const auto vertices = mesh.topology.getTriVerts(face);
    const auto &a = mesh.points[vertices[0]];
    const auto &b = mesh.points[vertices[1]];
    const auto &c = mesh.points[vertices[2]];
    for (const auto coordinate :
         {a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z}) {
      if (!std::isfinite(coordinate))
        throw std::runtime_error(
            "cleanup output contains a non-finite coordinate");
    }
    faces.push_back(canonical_exact_face(a, b, c));
  }
  std::sort(faces.begin(), faces.end(), exact_face_less);
  auto sidecar = make_validation_sidecar(5, faces.size());
  sidecar.reserve(sidecar.size() + faces.size() * 9 * 4);
  for (const auto &face : faces)
    for (const auto coordinate : face)
      append_float_le(sidecar, coordinate);
  return sidecar;
}

auto canonical_exact_raw_mesh_sha256(const raw_mesh &mesh) -> std::string {
  std::vector<exact_face> faces;
  faces.reserve(mesh.triangles.size());
  for (const auto &triangle : mesh.triangles) {
    const auto &a = mesh.points[triangle[0]];
    const auto &b = mesh.points[triangle[1]];
    const auto &c = mesh.points[triangle[2]];
    faces.push_back(canonical_exact_face(a, b, c));
  }
  std::sort(faces.begin(), faces.end(), exact_face_less);
  std::vector<std::uint8_t> bytes;
  bytes.reserve(8 + faces.size() * 9 * 4);
  append_u64_le(bytes, faces.size());
  for (const auto &face : faces)
    for (const auto coordinate : face)
      append_float_le(bytes, coordinate);
  return sha256_hex(bytes);
}

using exact_point = std::array<std::uint32_t, 3>;

auto canonical_exact_point_set(const MR::Mesh &mesh)
    -> std::vector<exact_point> {
  std::vector<exact_point> points;
  points.reserve(mesh.topology.numValidVerts());
  for (const auto vertex : mesh.topology.getValidVerts()) {
    const auto &source = mesh.points[vertex];
    if (!std::isfinite(source.x) || !std::isfinite(source.y) ||
        !std::isfinite(source.z))
      throw std::runtime_error(
          "convex hull output contains a non-finite coordinate");
    points.push_back({float_order_key(source.x), float_order_key(source.y),
                      float_order_key(source.z)});
  }
  std::sort(points.begin(), points.end());
  points.erase(std::unique(points.begin(), points.end()), points.end());
  return points;
}

auto digest_convex_hull(const MR::Mesh &mesh) -> lane_outcome {
  lane_outcome outcome;
  outcome.exact_digest = exact_mesh_digest(mesh);

  std::vector<quantized_point> canonical_points;
  canonical_points.reserve(mesh.topology.numValidVerts());
  for (const auto vertex : mesh.topology.getValidVerts())
    canonical_points.push_back(quantized(mesh.points[vertex]));
  std::sort(canonical_points.begin(), canonical_points.end());
  canonical_points.erase(
      std::unique(canonical_points.begin(), canonical_points.end()),
      canonical_points.end());
  fnv1a64 canonical;
  canonical.add_u64(canonical_points.size());
  for (const auto &point : canonical_points)
    for (const auto coordinate : point)
      canonical.add_i64(coordinate);
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "finite hull vertices sorted and deduplicated after quantization to 1e-6";

  const auto exact_points = canonical_exact_point_set(mesh);
  auto sidecar = make_validation_sidecar(6, exact_points.size());
  sidecar.reserve(sidecar.size() + exact_points.size() * 12);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + exact_points.size() * 12);
  append_u64_le(semantic, exact_points.size());
  for (const auto &point : exact_points) {
    for (const auto coordinate : point) {
      append_u32_le(sidecar, coordinate);
      append_u32_le(semantic, coordinate);
    }
  }

  outcome.count0 = exact_points.size();
  outcome.count1 = mesh.topology.numValidFaces();
  outcome.scalar0 = mesh.area();
  outcome.scalar1 = mesh.volume();
  outcome.valid = exact_points.size() >= 4 && mesh.topology.isClosed() &&
                  mesh.topology.findHoleRepresentiveEdges().empty() &&
                  std::isfinite(outcome.scalar0) && outcome.scalar0 > 0.0 &&
                  std::isfinite(outcome.scalar1) && outcome.scalar1 > 0.0;
  finish_validation_sidecar(
      outcome, 6, exact_points.size(),
      "unsigned-u32-sorted-deduplicated-xyz-f32le-v1", std::move(sidecar),
      semantic);
  return outcome;
}

auto input_aabb_diagonal(const raw_mesh &mesh) -> double {
  auto minimum = mesh.points.front();
  auto maximum = mesh.points.front();
  for (const auto &point : mesh.points) {
    minimum.x = std::min(minimum.x, point.x);
    minimum.y = std::min(minimum.y, point.y);
    minimum.z = std::min(minimum.z, point.z);
    maximum.x = std::max(maximum.x, point.x);
    maximum.y = std::max(maximum.y, point.y);
    maximum.z = std::max(maximum.z, point.z);
  }
  const double dx = static_cast<double>(maximum.x) - minimum.x;
  const double dy = static_cast<double>(maximum.y) - minimum.y;
  const double dz = static_cast<double>(maximum.z) - minimum.z;
  volatile double squared_x = dx * dx;
  volatile double squared_y = dy * dy;
  volatile double squared_z = dz * dz;
  volatile double sum_xy = squared_x + squared_y;
  const double squared_diagonal = sum_xy + squared_z;
  const auto diagonal = std::sqrt(squared_diagonal);
  if (!std::isfinite(diagonal) || diagonal <= 0.0)
    throw std::runtime_error("input AABB diagonal is not finite and positive");
  return diagonal;
}

auto double_bits_hex(double value) -> std::string {
  std::uint64_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(16) << bits;
  return out.str();
}

auto digest_cleanup(const cleanup_output &output,
                    std::string_view input_canonical) -> lane_outcome {
  lane_outcome outcome;
  outcome.exact_digest = exact_mesh_digest(output.mesh);
  outcome.canonical_digest = canonical_mesh_digest(output.mesh);
  outcome.canonicalization =
      "orientation-preserving cyclic face normalization, lexicographic face order, xyz quantized to 1e-6";
  outcome.count0 = output.mesh.topology.numValidVerts();
  outcome.count1 = output.mesh.topology.numValidFaces();
  outcome.scalar0 = output.mesh.area();
  outcome.scalar1 = output.mesh.volume();
  outcome.maximum_error = output.merged_vertices;
  outcome.canonical_matches_input =
      outcome.canonical_digest == input_canonical;
  outcome.valid = output.mesh.topology.isClosed() &&
                  output.mesh.topology.findHoleRepresentiveEdges().empty() &&
                  std::isfinite(outcome.scalar0) && outcome.scalar0 > 0.0 &&
                  std::isfinite(outcome.scalar1) && outcome.scalar1 > 0.0;
  auto sidecar = cleanup_validation_sidecar(output.mesh);
  std::vector<std::uint8_t> semantic;
  semantic.reserve(8 + sidecar.size() - 16);
  append_u64_le(semantic, output.mesh.topology.numValidFaces());
  semantic.insert(semantic.end(), sidecar.begin() + 16, sidecar.end());
  finish_validation_sidecar(
      outcome, 5, output.mesh.topology.numValidFaces(),
      "oriented-cyclic-min-unsigned-f32-bits-sorted-face-soup-xyz-f32le-v1",
      std::move(sidecar), semantic);
  return outcome;
}

auto make_non_manifold_probe() -> non_manifold_probe {
  raw_mesh raw;
  raw.points = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, -1.0f, 0.0f},
                {0.0f, 0.0f, 1.0f}};
  raw.triangles = {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}};
  non_manifold_probe result;
  result.raw_non_manifold_edges = inspect_topology(raw).non_manifold_edges;
  auto built = build_mesh(raw);
  result.skipped_faces = built.skipped_faces;
  result.valid_vertices = built.mesh.topology.numValidVerts();
  result.valid_faces = built.mesh.topology.numValidFaces();
  result.imported_without_loss = result.skipped_faces == 0 &&
                                 result.valid_vertices == 5 &&
                                 result.valid_faces == 3;
  if (result.imported_without_loss) {
    result.edge_components =
        MR::MeshComponents::getAllComponentsMap(
            {built.mesh}, MR::MeshComponents::FaceIncidence::PerEdge)
            .second;
    result.vertex_components =
        MR::MeshComponents::getAllComponentsMap(
            {built.mesh}, MR::MeshComponents::FaceIncidence::PerVertex)
            .second;
    result.vertex_policy_passed = result.vertex_components == 1;
    result.edge_policy_matches_raw_shared_edge = result.edge_components == 1;
  }
  return result;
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

struct subset_oracle {
  std::vector<std::uint32_t> vertex_output_to_source;
  std::vector<int> vertex_source_to_output;
  std::vector<std::uint32_t> face_output_to_source;
  std::vector<int> face_source_to_output;
  std::vector<std::array<std::uint32_t, 3>> vertex_bits;
  std::vector<std::array<std::uint32_t, 3>> faces;
};

auto make_subset_oracle(const raw_mesh &raw) -> subset_oracle {
  if (raw.triangles.empty() || raw.triangles.size() % 4 != 0)
    throw std::runtime_error("subset fixture needs a positive multiple-of-four face count");
  subset_oracle oracle;
  oracle.vertex_source_to_output.assign(raw.points.size(), -1);
  oracle.face_source_to_output.assign(raw.triangles.size(), -1);
  std::vector<bool> used(raw.points.size(), false);
  for (std::size_t face = 0; face < raw.triangles.size(); face += 4) {
    oracle.face_source_to_output[face] =
        static_cast<int>(oracle.face_output_to_source.size());
    oracle.face_output_to_source.push_back(static_cast<std::uint32_t>(face));
    for (const auto vertex : raw.triangles[face]) used[vertex] = true;
  }
  for (std::size_t source = 0; source < raw.points.size(); ++source) {
    if (!used[source]) continue;
    oracle.vertex_source_to_output[source] =
        static_cast<int>(oracle.vertex_output_to_source.size());
    oracle.vertex_output_to_source.push_back(static_cast<std::uint32_t>(source));
    const auto &point = raw.points[source];
    std::array<std::uint32_t, 3> bits{};
    std::memcpy(&bits[0], &point.x, sizeof(float));
    std::memcpy(&bits[1], &point.y, sizeof(float));
    std::memcpy(&bits[2], &point.z, sizeof(float));
    oracle.vertex_bits.push_back(bits);
  }
  for (const auto source : oracle.face_output_to_source) {
    std::array<std::uint32_t, 3> face{};
    for (std::size_t corner = 0; corner < 3; ++corner) {
      const auto target = oracle.vertex_source_to_output[raw.triangles[source][corner]];
      if (target < 0) throw std::runtime_error("subset oracle lost a referenced vertex");
      face[corner] = static_cast<std::uint32_t>(target);
    }
    oracle.faces.push_back(face);
  }
  return oracle;
}

auto sha256_hex_bytes(std::string_view hex) -> std::vector<std::uint8_t> {
  if (hex.size() != 64) throw std::runtime_error("invalid subset SHA-256 width");
  const auto digit = [](char c) -> unsigned {
    if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
    throw std::runtime_error("invalid subset SHA-256 digit");
  };
  std::vector<std::uint8_t> bytes;
  bytes.reserve(32);
  for (std::size_t i = 0; i < hex.size(); i += 2)
    bytes.push_back(static_cast<std::uint8_t>(digit(hex[i]) * 16 + digit(hex[i + 1])));
  return bytes;
}

auto digest_subset(const subset_output &output, const subset_oracle &oracle,
                   std::size_t source_vertices, std::size_t source_faces)
    -> lane_outcome {
  const auto &mesh = output.mesh;
  const auto vertex_count = oracle.vertex_output_to_source.size();
  const auto face_count = oracle.face_output_to_source.size();
  if (mesh.points.size() != vertex_count ||
      mesh.topology.numValidVerts() != static_cast<int>(vertex_count) ||
      mesh.topology.numValidFaces() != static_cast<int>(face_count))
    throw std::runtime_error("MeshLib subset output counts differ from exact oracle");
  for (std::size_t source = 0; source < source_vertices; ++source)
    if (int(MR::getAt(output.source_vertices, MR::VertId(int(source)))) !=
        oracle.vertex_source_to_output[source])
      throw std::runtime_error("MeshLib subset vertex source-to-output map differs");
  for (std::size_t source = 0; source < source_faces; ++source)
    if (int(MR::getAt(output.source_faces, MR::FaceId(int(source)))) !=
        oracle.face_source_to_output[source])
      throw std::runtime_error("MeshLib subset face source-to-output map differs");
  for (std::size_t target = 0; target < vertex_count; ++target) {
    const auto id = MR::VertId(int(target));
    if (!mesh.topology.hasVert(id) ||
        int(MR::getAt(output.output_vertices, id)) !=
            int(oracle.vertex_output_to_source[target]))
      throw std::runtime_error("MeshLib subset vertex output-to-source map differs");
    const auto &point = mesh.points[id];
    const std::array<float, 3> coordinates{point.x, point.y, point.z};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      std::uint32_t bits{};
      std::memcpy(&bits, &coordinates[axis], sizeof(bits));
      if (bits != oracle.vertex_bits[target][axis])
        throw std::runtime_error("MeshLib subset position differs bit-exactly");
    }
  }
  for (std::size_t target = 0; target < face_count; ++target) {
    const auto id = MR::FaceId(int(target));
    if (!mesh.topology.hasFace(id) ||
        int(MR::getAt(output.output_faces, id)) !=
            int(oracle.face_output_to_source[target]))
      throw std::runtime_error("MeshLib subset face output-to-source map differs");
    const auto tri = mesh.topology.getTriVerts(id);
    for (std::size_t corner = 0; corner < 3; ++corner)
      if (int(tri[corner]) != int(oracle.faces[target][corner]))
        throw std::runtime_error("MeshLib subset indexed triangle differs exactly");
  }

  fnv1a64 exact, canonical;
  std::vector<std::uint8_t> digest_input;
  constexpr char domain[] = "bc-ordered-mesh-subset-v1";
  digest_input.insert(digest_input.end(), std::begin(domain), std::end(domain));
  for (const auto count : {source_vertices, source_faces, vertex_count, face_count}) {
    exact.add_u64(count);
    canonical.add_u64(count);
    append_u64_le(digest_input, count);
  }
  append_u32_le(digest_input, 0);
  append_u32_le(digest_input, 0);
  for (const auto &bits : oracle.vertex_bits)
    for (const auto component : bits) {
      float value{};
      std::memcpy(&value, &component, sizeof(value));
      exact.add_u32(component);
      canonical.add_i64(quantize(value));
      append_u32_le(digest_input, component);
    }
  for (const auto &face : oracle.faces)
    for (const auto vertex : face) {
      exact.add_u32(vertex);
      canonical.add_u32(vertex);
      append_u32_le(digest_input, vertex);
    }
  const auto append_map = [&](const std::vector<std::uint32_t> &output_to_source,
                              const std::vector<int> &source_to_output) {
    for (const auto source : output_to_source) {
      exact.add_u32(source);
      canonical.add_u32(source);
      append_u32_le(digest_input, source);
    }
    std::uint64_t offset = 0;
    for (const auto target : source_to_output) {
      exact.add_u64(offset);
      canonical.add_u64(offset);
      append_u64_le(digest_input, offset);
      if (target >= 0) ++offset;
    }
    exact.add_u64(offset);
    canonical.add_u64(offset);
    append_u64_le(digest_input, offset);
    for (const auto target : source_to_output) {
      if (target < 0) continue;
      exact.add_u32(static_cast<std::uint32_t>(target));
      canonical.add_u32(static_cast<std::uint32_t>(target));
      append_u32_le(digest_input, static_cast<std::uint32_t>(target));
    }
  };
  append_map(oracle.vertex_output_to_source, oracle.vertex_source_to_output);
  append_map(oracle.face_output_to_source, oracle.face_source_to_output);
  const auto digest = sha256_hex_bytes(sha256_hex(digest_input));
  const auto records = vertex_count + face_count;
  auto sidecar = make_validation_sidecar(15, records);
  for (const auto count : {source_vertices, source_faces, vertex_count, face_count})
    append_u64_le(sidecar, count);
  append_u32_le(sidecar, 0);
  append_u32_le(sidecar, 0);
  sidecar.insert(sidecar.end(), digest.begin(), digest.end());
  std::vector<std::uint8_t> semantic;
  append_u64_le(semantic, records);
  semantic.insert(semantic.end(), sidecar.begin() + 16, sidecar.end());
  lane_outcome outcome;
  outcome.exact_digest = exact.hex();
  outcome.canonical_digest = canonical.hex();
  outcome.canonicalization =
      "ordered compact geometry and exact bidirectional source maps";
  outcome.count0 = vertex_count;
  outcome.count1 = face_count;
  outcome.valid = true;
  finish_validation_sidecar(
      outcome, 15, records,
      "source-output-counts-policy-layout-sha256-ordered-geometry-maps-v1",
      std::move(sidecar), semantic);
  return outcome;
}

auto equivalence_for(std::string_view operation) -> equivalence_metadata {
  if (operation == "mesh_subset_compact_mask_25pct")
    return {"exact_common_contract", "native_library_cpu",
            "every-fourth-face compact indexed subset with exact source-order geometry and bidirectional vertex/face maps",
            {"Geometry-only closed indexed fixtures; mask preparation and validation serialization are excluded"}};
  if (operation == "adjacency_build_edge_face_csr")
    return {"exact_common_contract", "native_library_cpu",
            "fresh native topology and owned canonical source-edge face-incidence CSR",
            {"skipped source faces fail the operation; no repair or vertex splitting"}};
  if (operation == "closest_point_scalar_4096")
    return {"exact_common_contract", "native_library_cpu",
            "4096 ordered scalar point-to-triangle-mesh nearest queries on a prepared AABB tree; squared distance, closest point, and output writes are timed",
            {"tree construction and exact shared-query loading are excluded"}};
  if (operation == "closest_point_parallel_4096")
    return {"exact_common_contract", "native_library_parallel_cpu",
            "MeshLib PointsToMeshProjector native batch over 4096 ordered points on a prepared AABB tree",
            {"projector binding and output allocation are included"}};
  if (operation == "raycast_first_parallel_4096")
    return {"exact_common_contract", "native_library_parallel_cpu",
            "MeshLib native multiRayMeshIntersect closest-hit batch over 4096 ordered bounded rays on a prepared AABB tree",
            {"tree construction and exact shared-ray loading are excluded"}};
  if (operation == "pointcloud_closest_parallel_4096")
    return {"exact_common_contract", "native_library_parallel_cpu",
            "MeshLib PointsProjector native batch over 4096 ordered points against the prepared source-order input-vertex point cloud",
            {"point-cloud construction, prepared-tree construction, and exact shared-query loading are excluded",
             "triangle topology and source attributes are intentionally excluded"}};
  if (operation == "components_edge")
    return {"exact_common_contract", "native_library_cpu",
            "full per-face component labels joined across shared edges",
            {"non-manifold shared-edge equivalence is publishable only when the reported probe matches"}};
  if (operation == "components_vertex")
    return {"exact_common_contract", "native_library_cpu",
            "full per-face component labels joined when faces share any vertex",
            {}};
  if (operation == "face_normals")
    return {"exact_common_contract", "native_library_parallel_cpu",
            "one oriented unit normal per source triangle in source order",
            {}};
  if (operation == "vertex_normals_area")
    return {"narrow_weighting_mode", "native_library_parallel_cpu",
            "one unit normal per source vertex using area-weighted adjacent-face accumulation",
            {"not a baseline for uniform or angle-weighted vertex normals"}};
  if (operation == "area_and_volume")
    return {"exact_common_contract", "native_library_cpu",
            "surface area plus oriented signed volume of one clean closed triangle mesh",
            {"not equivalent to BoolCompute's larger measurement bundle"}};
  if (operation == "clean_epsilon_same_winding")
    return {"narrow_geometry_only", "native_library_cpu",
            "copy, 2e-5 vertex weld, same-winding duplicate removal behavior, and valid half-edge geometry",
            {"no attribute, material, provenance, or general duplicate-policy parity",
             "not equivalent to BoolCompute's default cleanup policy"}};
  if (operation == "convex_hull")
    return {"exact_common_contract", "native_library_cpu",
            "closed 3D convex hull of identical finite imported mesh vertices, compared by the exact triangulation-independent hull-vertex set",
            {"MeshLib output coordinates are floating point",
             "publication requires matching canonical hull vertices; facet grouping and triangulation are excluded"}};
  throw std::runtime_error("unsupported operation: " +
                           std::string(operation));
}

auto feature_for(std::string_view operation) -> std::string_view {
  if (operation == "mesh_subset_compact_mask_25pct")
    return "mesh-ops.subset-reindex-concatenate";
  if (operation == "adjacency_build_edge_face_csr") return "topology.adjacency";
  if (operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096" ||
      operation == "raycast_first_parallel_4096")
    return "spatial.mesh-query";
  if (operation == "pointcloud_closest_parallel_4096")
    return "pointcloud.queries";
  if (operation == "components_edge" || operation == "components_vertex")
    return "topology.connected-components";
  if (operation == "face_normals" || operation == "vertex_normals_area" ||
      operation == "area_and_volume")
    return "analysis.measurements-normals";
  if (operation == "clean_epsilon_same_winding")
    return "cleanup.mesh-cleanup";
  if (operation == "convex_hull")
    return "convex.hull";
  throw std::runtime_error("unsupported operation: " +
                           std::string(operation));
}

auto exactness_for(std::string_view operation) -> std::string_view {
  if (operation == "mesh_subset_compact_mask_25pct") return "topology-exact";
  if (operation == "adjacency_build_edge_face_csr") return "topology-exact";
  if (operation == "convex_hull")
    return "exact-predicate";
  if (operation == "components_edge" || operation == "components_vertex" ||
      operation == "clean_epsilon_same_winding")
    return "topology-exact";
  return "deterministic-numeric";
}

auto canonical_operation_for(std::string_view operation) -> std::string_view {
  if (operation == "components_edge")
    return "components_manifold_edge";
  return operation;
}

auto contract_id_for(std::string_view operation) -> std::string_view {
  if (operation == "mesh_subset_compact_mask_25pct")
    return "compact-every-fourth-face-subset-with-bidirectional-maps-v1";
  if (operation == "adjacency_build_edge_face_csr")
    return "source-index-undirected-edge-face-incidence-build-v1";
  if (operation == "closest_point_scalar_4096")
    return "prepared-scalar-closest-point-ordered-4096-v1";
  if (operation == "closest_point_parallel_4096")
    return "prepared-parallel-closest-point-ordered-4096-v1";
  if (operation == "raycast_first_parallel_4096")
    return "prepared-parallel-first-ray-hit-ordered-4096-v1";
  if (operation == "pointcloud_closest_parallel_4096")
    return "prepared-parallel-pointcloud-closest-ordered-4096-v1";
  if (operation == "components_edge")
    return "face-components-exactly-two-use-edge-v1";
  if (operation == "components_vertex")
    return "face-components-shared-vertex-v1";
  if (operation == "face_normals")
    return "ordered-oriented-unit-face-normals-v1";
  if (operation == "vertex_normals_area")
    return "ordered-area-weighted-adjacent-face-unit-vertex-normals-v1";
  if (operation == "area_and_volume")
    return "surface-area-and-oriented-volume-f32-input-v1";
  if (operation == "clean_epsilon_same_winding")
    return "epsilon-2e-5-weld-same-winding-clean-geometry-v1";
  if (operation == "convex_hull")
    return "closed-convex-hull-oriented-face-soup-v1";
  throw std::runtime_error("unsupported operation: " +
                           std::string(operation));
}

auto output_hash_algorithm_for(std::string_view operation)
    -> std::string_view {
  if (operation == "mesh_subset_compact_mask_25pct")
    return "fnv1a64-ordered-mesh-subset-q1e-6-u32-v1";
  if (operation == "adjacency_build_edge_face_csr") return "fnv1a64-edge-face-incidence-csr-le-v1";
  if (operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096" ||
      operation == "pointcloud_closest_parallel_4096")
    return "fnv1a64-ordered-nearest-distance2-xyz-q1e-6-le-v1";
  if (operation == "raycast_first_parallel_4096")
    return "fnv1a64-ordered-hit-distance-xyz-q1e-6-le-v1";
  if (operation == "components_edge" || operation == "components_vertex")
    return "fnv1a64-face-partition-first-occurrence-u32le-v1";
  if (operation == "face_normals" || operation == "vertex_normals_area")
    return "fnv1a64-ordered-xyz-q1e-6-le-v1";
  if (operation == "area_and_volume")
    return "fnv1a64-scalar-pair-q1e-6-le-v1";
  if (operation == "clean_epsilon_same_winding")
    return "fnv1a64-oriented-face-soup-q1e-6-le-v1";
  if (operation == "convex_hull")
    return "fnv1a64-point-set-q1e-6-le-v1";
  throw std::runtime_error("unsupported operation: " +
                           std::string(operation));
}

auto output_exact_hash_algorithm_for(std::string_view operation)
    -> std::string_view {
  if (operation == "mesh_subset_compact_mask_25pct")
    return "sha256-ordered-mesh-subset-digest-v1";
  if (operation == "adjacency_build_edge_face_csr") return "sha256-edge-face-incidence-csr-le-v1";
  if (operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096" ||
      operation == "pointcloud_closest_parallel_4096")
    return "sha256-ordered-f32-distance2-xyz-v1";
  if (operation == "raycast_first_parallel_4096")
    return "sha256-ordered-hit-distance-xyz-f32-v1";
  if (operation == "components_edge" || operation == "components_vertex")
    return "sha256-face-partition-first-occurrence-u32le-v1";
  if (operation == "face_normals" || operation == "vertex_normals_area")
    return "sha256-ordered-f32xyz-v1";
  if (operation == "area_and_volume")
    return "sha256-ordered-f64le-v1";
  if (operation == "clean_epsilon_same_winding")
    return "sha256-oriented-face-soup-exact-f32-v1";
  if (operation == "convex_hull")
    return "sha256-point-set-exact-f32-v1";
  throw std::runtime_error("unsupported operation: " +
                           std::string(operation));
}

auto matrix_operation_for(std::string_view operation) -> std::string_view {
  if (operation == "mesh_subset_compact_mask_25pct") return operation;
  if (operation == "adjacency_build_edge_face_csr") return operation;
  if (operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096" ||
      operation == "pointcloud_closest_parallel_4096" ||
      operation == "raycast_first_parallel_4096" ||
      operation == "components_vertex" || operation == "face_normals" ||
      operation == "vertex_normals_area" ||
      operation == "area_and_volume")
    return operation;
  if (operation == "convex_hull")
    return operation;
  return {};
}

auto output_order_for(std::string_view operation) -> std::string_view {
  if (operation == "mesh_subset_compact_mask_25pct")
    return "vertices-triangles-then-bidirectional-reindex-maps";
  if (operation == "adjacency_build_edge_face_csr") return "source-edge-then-source-face-id";
  if (operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096" ||
      operation == "raycast_first_parallel_4096" ||
      operation == "pointcloud_closest_parallel_4096")
    return "query-sidecar-order";
  if (operation == "components_vertex" || operation == "components_edge" ||
      operation == "face_normals")
    return "source-face-order";
  if (operation == "vertex_normals_area")
    return "source-vertex-order";
  if (operation == "area_and_volume")
    return "surface-area-then-signed-volume";
  if (operation == "clean_epsilon_same_winding")
    return "canonical-oriented-face-order";
  if (operation == "convex_hull")
    return "canonical-point-bit-order";
  throw std::runtime_error("unsupported operation: " +
                           std::string(operation));
}

auto operations_per_sample_for(std::string_view operation) -> std::uint64_t {
  return operation == "closest_point_scalar_4096" ||
                 operation == "closest_point_parallel_4096" ||
                 operation == "raycast_first_parallel_4096" ||
                 operation == "pointcloud_closest_parallel_4096"
             ? kQueryCount
             : 1;
}

auto run_operation(const std::string &operation, const raw_mesh &raw,
                   MR::Mesh &mesh, std::string_view input_canonical,
                   const query_input *shared_queries,
                   const boolcompute_bench::sampling_config &sampling)
    -> lane_result {
  lane_result result;
  if (operation == "adjacency_build_edge_face_csr") {
    MR::Triangulation triangles;
    result.preparation_ms = time_ms([&] {
      if (raw.points.size() > std::size_t(std::numeric_limits<int>::max()) ||
          raw.triangles.size() > std::size_t(std::numeric_limits<int>::max()) / 6)
        throw std::runtime_error("native adjacency signed source/half-edge index limit");
      triangles.reserve(raw.triangles.size());
      for (const auto &face : raw.triangles)
        triangles.push_back({MR::VertId(int(face[0])), MR::VertId(int(face[1])), MR::VertId(int(face[2]))});
    });
    adjacency_csr latest;
    result.timed_scope = "fresh native half-edge build; owned canonical edge-face CSR extraction, sorting and packing; native temporary and previous owned output disposal";
    auto measured = benchmark_operation([&] {
      int skipped = 0;
      MR::MeshBuilder::BuildSettings settings;
      settings.allowNonManifoldEdge = true;
      settings.skippedFaceCount = &skipped;
      const auto topology = MR::MeshBuilder::fromTriangles(triangles, settings);
      if (skipped) throw std::runtime_error("native adjacency skipped source faces; not equivalent");
      std::vector<std::array<std::uint32_t, 3>> uses;
      uses.reserve(raw.triangles.size() * 3);
      for (std::size_t i = 0; i < topology.edgeSize(); ++i) {
        const MR::EdgeId edge(static_cast<int>(i));
        const auto face = topology.left(edge);
        if (!face.valid()) continue;
        const int a = int(topology.org(edge)), b = int(topology.dest(edge));
        if (a < 0 || b < 0) throw std::runtime_error("negative native source vertex");
        uses.push_back({std::uint32_t(std::min(a, b)), std::uint32_t(std::max(a, b)), std::uint32_t(int(face))});
      }
      latest = pack_adjacency_uses(std::move(uses), raw.points.size(), raw.triangles.size());
      return &latest; // Own storage persists; next timed invocation disposes it.
    }, [&](const adjacency_csr *output) {
      lane_outcome outcome;
      auto sidecar = make_validation_sidecar(12, output->edges.size());
      append_u64_le(sidecar, output->source_vertices);
      append_u64_le(sidecar, output->source_faces);
      for (const auto &edge : output->edges)
        for (const auto vertex : edge) append_u32_le(sidecar, vertex);
      for (const auto offset : output->offsets) append_u64_le(sidecar, offset);
      for (const auto face : output->face_ids) append_u32_le(sidecar, face);
      std::vector<std::uint8_t> semantic;
      append_u64_le(semantic, output->edges.size());
      semantic.insert(semantic.end(), sidecar.begin() + 16, sidecar.end());
      fnv1a64 digest;
      for (const auto byte : semantic) digest.add_byte(byte);
      outcome.exact_digest = outcome.canonical_digest = digest.hex();
      outcome.canonicalization = "source-edge-then-source-face-id; multiplicity retained";
      outcome.count0 = output->edges.size();
      outcome.count1 = output->face_ids.size();
      outcome.valid = true;
      finish_validation_sidecar(outcome, 12, output->edges.size(),
                                "edge-face-incidence-csr-le-v1", std::move(sidecar), semantic);
      return outcome;
    }, result.validation_ms, sampling);
    result.timing = std::move(measured.first);
    result.outcome = std::move(measured.second);
    return result;
  }
  if (operation == "pointcloud_closest_parallel_4096") {
    if (shared_queries == nullptr || shared_queries->points.size() != kQueryCount)
      throw std::runtime_error(
          "point-cloud closest operation requires the exact raw point-query sidecar");
    MR::PointCloud cloud;
    MR::PointsProjector projector;
    result.preparation_ms = time_ms([&] {
      cloud.points.resize(raw.points.size());
      for (std::size_t index = 0; index < raw.points.size(); ++index)
        cloud.points[MR::VertId(index)] = raw.points[index];
      cloud.validPoints.resize(cloud.points.size(), true);
      (void)cloud.getAABBTree();
      const auto status = projector.setPointCloud(cloud);
      if (!status)
        throw std::runtime_error(status.error());
    });
    result.timed_scope =
        "native PointsProjector 4096-point parallel batch and ordered result writes against a prepared source-vertex point cloud";
    auto operation_function = [&]() {
      std::vector<MR::PointsProjectionResult> outputs;
      MR::FindProjectionOnPointsSettings settings;
      const auto status =
          projector.findProjections(outputs, shared_queries->points, settings);
      if (!status)
        throw std::runtime_error(status.error());
      return outputs;
    };
    auto [timing, outcome] = benchmark_operation(
        operation_function,
        [&](const std::vector<MR::PointsProjectionResult> &outputs) {
          return digest_pointcloud_closest(outputs, cloud);
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "closest_point_scalar_4096" ||
      operation == "closest_point_parallel_4096") {
    std::vector<MR::Vector3f> queries;
    result.preparation_ms = time_ms([&] {
      if (shared_queries == nullptr)
        throw std::runtime_error(
            "closest-point operations require an exact raw query sidecar");
      queries = shared_queries->points;
      mesh.getAABBTree();
    });
    result.timed_scope =
        operation == "closest_point_scalar_4096"
            ? "4096 native scalar prepared-tree queries and ordered result writes"
            : "native PointsToMeshProjector binding, 4096-point parallel batch, output allocation, and ordered result writes";
    auto operation_function = [&]() {
      std::vector<MR::MeshProjectionResult> outputs;
      if (operation == "closest_point_scalar_4096") {
        outputs.reserve(queries.size());
        for (const auto &query : queries)
          outputs.push_back(MR::findProjection(query, mesh));
      } else {
        MR::PointsToMeshProjector projector;
        projector.updateMeshData(&mesh);
        projector.findProjections(outputs, queries, nullptr, nullptr, FLT_MAX,
                                  0.0f);
      }
      return outputs;
    };
    auto [timing, outcome] = benchmark_operation(
        operation_function,
        [](const std::vector<MR::MeshProjectionResult> &outputs) {
          return digest_closest(outputs);
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "raycast_first_parallel_4096") {
    if (shared_queries == nullptr ||
        shared_queries->ray_origins.size() != kQueryCount ||
        shared_queries->ray_directions.size() != kQueryCount)
      throw std::runtime_error(
          "raycast operation requires the exact raw ray sidecar");
    result.preparation_ms = time_ms([&] { mesh.getAABBTree(); });
    result.timed_scope =
        "native multiRayMeshIntersect 4096-ray parallel closest-hit batch and ordered result writes";
    auto operation_function = [&]() {
      ray_batch_output outputs;
      MR::MultiRayMeshIntersectResult destinations;
      destinations.rayDistances = &outputs.distances;
      destinations.isectFaces = &outputs.faces;
      destinations.isectPts = &outputs.points;
      MR::multiRayMeshIntersect(mesh, shared_queries->ray_origins,
                                shared_queries->ray_directions, destinations,
                                0.0f, shared_queries->ray_max_distance, true);
      return outputs;
    };
    auto [timing, outcome] = benchmark_operation(
        operation_function,
        [](const ray_batch_output &outputs) { return digest_ray_batch(outputs); },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "components_edge" || operation == "components_vertex") {
    const auto incidence = operation == "components_edge"
                               ? MR::MeshComponents::FaceIncidence::PerEdge
                               : MR::MeshComponents::FaceIncidence::PerVertex;
    result.timed_scope =
        "build and materialize the full source-face component label map";
    auto [timing, outcome] = benchmark_operation(
        [&] {
          return MR::MeshComponents::getAllComponentsMap({mesh}, incidence);
        },
        [&](const std::pair<MR::Face2RegionMap, int> &components) {
          return digest_components(components, raw.triangles.size());
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "face_normals") {
    result.timed_scope =
        "compute and materialize one unit face normal per triangle";
    auto [timing, outcome] = benchmark_operation(
        [&] { return MR::computePerFaceNormals(mesh); },
        [&](const MR::FaceNormals &normals) {
          return digest_normals(normals, raw.triangles.size());
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "vertex_normals_area") {
    result.timed_scope =
        "compute and materialize one area-weighted unit normal per vertex";
    auto [timing, outcome] = benchmark_operation(
        [&] { return MR::computePerVertNormals(mesh); },
        [&](const MR::VertNormals &normals) {
          return digest_normals(normals, raw.points.size());
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "area_and_volume") {
    result.timed_scope = "compute surface area followed by signed volume";
    auto [timing, outcome] = benchmark_operation(
        [&] { return std::array<double, 2>{mesh.area(), mesh.volume()}; },
        [](const std::array<double, 2> &values) {
          return digest_area_volume(values);
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "mesh_subset_compact_mask_25pct") {
    MR::FaceBitSet mask(mesh.topology.faceSize());
    subset_oracle oracle;
    result.preparation_ms += time_ms([&] {
      if (raw.triangles.size() != static_cast<std::size_t>(mesh.topology.faceSize()))
        throw std::runtime_error("MeshLib subset import changed source face IDs");
      for (std::size_t face = 0; face < raw.triangles.size(); face += 4)
        mask.set(MR::FaceId(int(face)));
      oracle = make_subset_oracle(raw);
    });
    result.timed_scope =
        "native cloneRegion of every fourth face with ordered geometry and bidirectional vertex/face maps";
    auto [timing, outcome] = benchmark_operation(
        [&] {
          subset_output output;
          MR::PartMapping maps;
          maps.src2tgtFaces = &output.source_faces;
          maps.src2tgtVerts = &output.source_vertices;
          maps.tgt2srcFaces = &output.output_faces;
          maps.tgt2srcVerts = &output.output_vertices;
          output.mesh = mesh.cloneRegion(mask, false, maps);
          return output;
        },
        [&](const subset_output &output) {
          return digest_subset(output, oracle, raw.points.size(),
                               raw.triangles.size());
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "clean_epsilon_same_winding") {
    result.timed_scope =
        "copy MeshLib half-edge mesh and weld vertices at 2e-5, including MeshLib's resulting same-winding duplicate handling";
    auto operation_function = [&] {
      MR::Mesh output = mesh;
      MR::MeshBuilder::UniteCloseParams parameters;
      parameters.closeDist = kCleanupEpsilon;
      parameters.uniteOnlyBd = false;
      parameters.duplicateNonManifold = false;
      const auto merged =
          MR::MeshBuilder::uniteCloseVertices(output, parameters);
      return cleanup_output{std::move(output), merged};
    };
    auto [timing, outcome] = benchmark_operation(
        operation_function,
        [&](const cleanup_output &output) {
          return digest_cleanup(output, input_canonical);
        },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
    return result;
  }

  if (operation == "convex_hull") {
    result.timed_scope =
        "construct and materialize MeshLib's closed 3D convex hull from every identical imported mesh vertex";
    auto [timing, outcome] = benchmark_operation(
        [&] { return MR::makeConvexHull(mesh); },
        [](const MR::Mesh &output) { return digest_convex_hull(output); },
        result.validation_ms, sampling);
    result.timing = std::move(timing);
    result.outcome = std::move(outcome);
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
    out << values[index];
  }
  out << ']';
}

auto write_number_matrix(
    std::ostream &out, const std::vector<std::vector<double>> &values) -> void {
  out << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index)
      out << ',';
    write_number_array(out, values[index]);
  }
  out << ']';
}

auto write_distribution(std::ostream &out,
                        const std::vector<double> &samples, double median,
                        double p95, double p99, double mad) -> void {
  const auto bounds = std::minmax_element(samples.begin(), samples.end());
  out << "{\"n\":" << samples.size() << ",\"median\":" << median
      << ",\"p95\":" << p95 << ",\"p99\":" << p99
      << ",\"mad\":" << mad << ",\"min\":" << *bounds.first
      << ",\"max\":" << *bounds.second << '}';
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
    throw std::runtime_error(std::string("required environment variable is missing: ") +
                             name);
  return value;
}

auto optional_environment(const char *name) -> std::string {
  const auto *value = std::getenv(name);
  return value == nullptr ? std::string{} : std::string(value);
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

auto is_lower_sha256(std::string_view value) -> bool {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](unsigned char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

auto parse_matrix_seed(const std::string &value) -> std::int64_t {
  if (value.empty() || value.front() == '+')
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_SEED must be the manifest integer seed");
  std::size_t consumed = 0;
  const auto seed = std::stoll(value, &consumed);
  if (consumed != value.size() || seed != 0)
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_SEED must match the manifest seed 0");
  return seed;
}

auto self_test_convex_protocol() -> void {
  if (feature_for("convex_hull") != "convex.hull" ||
      exactness_for("convex_hull") != "exact-predicate" ||
      canonical_operation_for("convex_hull") != "convex_hull" ||
      contract_id_for("convex_hull") !=
          "closed-convex-hull-oriented-face-soup-v1" ||
      output_hash_algorithm_for("convex_hull") !=
          "fnv1a64-point-set-q1e-6-le-v1" ||
      output_exact_hash_algorithm_for("convex_hull") !=
          "sha256-point-set-exact-f32-v1" ||
      matrix_operation_for("convex_hull") != "convex_hull" ||
      output_order_for("convex_hull") != "canonical-point-bit-order" ||
      operations_per_sample_for("convex_hull") != 1)
    throw std::runtime_error("convex protocol self-test identity failed");

  raw_mesh raw;
  raw.points = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
  raw.triangles = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
  const auto built = build_mesh(raw);
  validate_input(raw, built);
  const auto hull = MR::makeConvexHull(built.mesh);
  const auto outcome = digest_convex_hull(hull);

  std::vector<exact_point> expected;
  expected.reserve(raw.points.size());
  for (const auto &point : raw.points)
    expected.push_back({float_order_key(point.x), float_order_key(point.y),
                        float_order_key(point.z)});
  std::sort(expected.begin(), expected.end());
  expected.erase(std::unique(expected.begin(), expected.end()), expected.end());

  if (!outcome.valid || outcome.validation_kind != 6 ||
      outcome.validation_record_count != expected.size() ||
      outcome.validation_payload_algorithm !=
          "unsigned-u32-sorted-deduplicated-xyz-f32le-v1" ||
      outcome.validation_sidecar.size() != 16 + expected.size() * 12 ||
      read_u32_le(outcome.validation_sidecar.data() + 4) != 6)
    throw std::runtime_error("convex protocol self-test metadata failed");

  std::vector<std::uint8_t> expected_semantic;
  append_u64_le(expected_semantic, expected.size());
  for (const auto &point : expected)
    for (const auto coordinate : point)
      append_u32_le(expected_semantic, coordinate);
  if (!std::equal(expected_semantic.begin() + 8, expected_semantic.end(),
                  outcome.validation_sidecar.begin() + 16) ||
      outcome.semantic_output_sha256 != sha256_hex(expected_semantic))
    throw std::runtime_error("convex protocol self-test payload failed");
}

auto self_test_pointcloud_protocol() -> void {
  constexpr std::string_view operation =
      "pointcloud_closest_parallel_4096";
  if (feature_for(operation) != "pointcloud.queries" ||
      exactness_for(operation) != "deterministic-numeric" ||
      canonical_operation_for(operation) != operation ||
      contract_id_for(operation) !=
          "prepared-parallel-pointcloud-closest-ordered-4096-v1" ||
      output_hash_algorithm_for(operation) !=
          "fnv1a64-ordered-nearest-distance2-xyz-q1e-6-le-v1" ||
      output_exact_hash_algorithm_for(operation) !=
          "sha256-ordered-f32-distance2-xyz-v1" ||
      matrix_operation_for(operation) != operation ||
      output_order_for(operation) != "query-sidecar-order" ||
      operations_per_sample_for(operation) != kQueryCount)
    throw std::runtime_error("point-cloud protocol self-test identity failed");

  MR::PointCloud cloud;
  const std::array<MR::Vector3f, 4> source{{
      {0.0f, 0.0f, 0.0f},
      {2.0f, 0.0f, 0.0f},
      {0.0f, 3.0f, 0.0f},
      {0.0f, 0.0f, 4.0f},
  }};
  cloud.points.resize(source.size());
  for (std::size_t index = 0; index < source.size(); ++index)
    cloud.points[MR::VertId(index)] = source[index];
  cloud.validPoints.resize(cloud.points.size(), true);
  (void)cloud.getAABBTree();

  const std::array<MR::Vector3f, 4> offsets{{
      {0.125f, 0.0625f, 0.0f},
      {-0.125f, 0.0625f, 0.0f},
      {0.0625f, -0.125f, 0.0f},
      {0.0625f, 0.0f, -0.125f},
  }};
  std::vector<MR::Vector3f> queries;
  queries.reserve(kQueryCount);
  for (std::size_t index = 0; index < kQueryCount; ++index)
    queries.push_back(source[index % source.size()] +
                      offsets[index % offsets.size()]);

  MR::PointsProjector projector;
  if (const auto status = projector.setPointCloud(cloud); !status)
    throw std::runtime_error(status.error());
  std::vector<MR::PointsProjectionResult> outputs;
  if (const auto status = projector.findProjections(
          outputs, queries, MR::FindProjectionOnPointsSettings{});
      !status)
    throw std::runtime_error(status.error());
  const auto outcome = digest_pointcloud_closest(outputs, cloud);
  if (!outcome.valid || outcome.validation_kind != 8 ||
      outcome.validation_record_count != kQueryCount ||
      outcome.validation_payload_algorithm !=
          "point-u32-distance-squared-xyz-f32le-query-order-v1" ||
      outcome.validation_sidecar.size() != 16 + kQueryCount * 20 ||
      read_u32_le(outcome.validation_sidecar.data() + 4) != 8)
    throw std::runtime_error("point-cloud protocol self-test metadata failed");

  std::vector<std::uint8_t> expected_semantic;
  append_u64_le(expected_semantic, kQueryCount);
  for (std::size_t index = 0; index < kQueryCount; ++index) {
    const auto expected_index = static_cast<std::uint32_t>(index % source.size());
    const auto sidecar_offset = 16 + index * 20;
    if (read_u32_le(outcome.validation_sidecar.data() + sidecar_offset) !=
        expected_index)
      throw std::runtime_error("point-cloud protocol self-test point id failed");
    const auto delta = queries[index] - source[expected_index];
    append_float_le(expected_semantic, delta.lengthSq());
    append_float_le(expected_semantic, source[expected_index].x);
    append_float_le(expected_semantic, source[expected_index].y);
    append_float_le(expected_semantic, source[expected_index].z);
  }
  if (outcome.semantic_output_sha256 != sha256_hex(expected_semantic))
    throw std::runtime_error("point-cloud protocol self-test payload failed");
}

} // namespace

auto main(int argc, char **argv) -> int try {
  if (argc == 2 && std::string_view(argv[1]) == "--self-test-convex-protocol") {
    self_test_convex_protocol();
    std::cout << "convex protocol self-test passed\n";
    return 0;
  }
  if (argc == 2 &&
      std::string_view(argv[1]) == "--self-test-pointcloud-protocol") {
    self_test_pointcloud_protocol();
    std::cout << "point-cloud protocol self-test passed\n";
    return 0;
  }
  const auto sampling = boolcompute_bench::parse_sampling_options(argc, argv);
  if (argc < 5 || argc > 7) {
    std::cerr << "usage: meshlib_nonboolean_adapter OPERATION SCALE INPUT.obj THREAD_BUDGET [QUERY.bcq|-] [OUTPUT.bcv|-] [--samples N] [--warmup N]\n";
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
  const std::string query_argument = argc >= 6 ? argv[5] : "-";
  const std::string output_argument = argc >= 7 ? argv[6] : "-";
  const bool query_operation = operation == "closest_point_scalar_4096" ||
                               operation == "closest_point_parallel_4096" ||
                               operation == "pointcloud_closest_parallel_4096" ||
                               operation == "raycast_first_parallel_4096";
  const bool ray_query_operation =
      operation == "raycast_first_parallel_4096";
  if (query_operation && query_argument == "-")
    throw std::runtime_error(
        "closest-point, point-cloud, and raycast operations fail closed without a raw query sidecar");
  if (!query_operation && query_argument != "-")
    throw std::runtime_error(
        "a query sidecar is accepted only for closest-point, point-cloud, and raycast operations");
  const auto query_path =
      query_argument == "-"
          ? std::filesystem::path{}
          : std::filesystem::absolute(std::filesystem::path(query_argument));
  const auto output_path =
      output_argument == "-"
          ? std::filesystem::path{}
          : std::filesystem::absolute(std::filesystem::path(output_argument));
  if (!query_path.empty() && !output_path.empty() &&
      query_path.lexically_normal() == output_path.lexically_normal())
    throw std::runtime_error(
        "validation output sidecar must not overwrite the query sidecar");
  if (!output_path.empty() &&
      input_path.lexically_normal() == output_path.lexically_normal())
    throw std::runtime_error(
        "validation output sidecar must not overwrite the OBJ input");
  const auto equivalence = equivalence_for(operation);
  const auto feature_id = feature_for(operation);
  const auto exactness_class = exactness_for(operation);
  const auto canonical_operation = canonical_operation_for(operation);
  const auto contract_id = contract_id_for(operation);
  const auto output_hash_algorithm = output_hash_algorithm_for(operation);
  const auto output_exact_hash_algorithm =
      output_exact_hash_algorithm_for(operation);
  const auto matrix_operation = matrix_operation_for(operation);
  const auto matrix_case_id =
      std::string(canonical_operation) + "/" + scale +
      (custom_fixture_id.empty() ? std::string{} : "/" + custom_fixture_id);
  const auto workload_manifest_sha256 = required_environment(
      "BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256");
  if (!is_lower_sha256(workload_manifest_sha256))
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256 must be 64 lowercase hex digits");
  const auto run_group_id =
      required_environment("BOOLCOMPUTE_MATRIX_RUN_GROUP_ID");
  const auto matrix_seed = parse_matrix_seed(
      required_environment("BOOLCOMPUTE_MATRIX_SEED"));
  std::string query_evidence;
  if (query_operation) {
    query_evidence =
        required_environment("BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE");
    const std::filesystem::path evidence_path(query_evidence);
    if (evidence_path.is_absolute() || evidence_path.has_root_name() ||
        evidence_path.has_root_directory())
      throw std::runtime_error(
          "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must be repository-relative");
    for (const auto &component : evidence_path) {
      if (component == "." || component == "..")
        throw std::runtime_error(
            "BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE must be a normalized repository-relative path");
    }
  }

  tbb::global_control thread_limit(
      tbb::global_control::max_allowed_parallelism, thread_budget);

  std::unique_ptr<query_input> shared_queries;
  double query_input_ms = 0.0;
  if (!query_path.empty()) {
    query_input_ms = time_ms([&] {
      shared_queries =
          std::make_unique<query_input>(
              load_query_input(query_path, ray_query_operation));
    });
  }

  raw_mesh raw;
  built_mesh built;
  const auto import_ms = time_ms([&] {
    raw = load_obj(input_path);
    if (operation != "adjacency_build_edge_face_csr") built = build_mesh(raw);
  });

  raw_topology topology;
  double input_area = 0.0;
  double input_volume = 0.0;
  std::string input_exact_digest;
  std::string input_canonical_digest;
  std::string input_geometry_sha256;
  std::string input_canonical_exact_sha256;
  double input_scale = 0.0;
  std::string input_scale_bits;
  const auto input_audit_ms = time_ms([&] {
    if (operation != "adjacency_build_edge_face_csr") validate_input(raw, built);
    topology = inspect_topology(raw);
    if (operation == "adjacency_build_edge_face_csr") {
      input_volume = raw_signed_volume(raw);
      for (const auto &face : raw.triangles) {
        const auto a = raw.points[face[1]] - raw.points[face[0]];
        const auto b = raw.points[face[2]] - raw.points[face[0]];
        const double x = double(a.y) * b.z - double(a.z) * b.y;
        const double y = double(a.z) * b.x - double(a.x) * b.z;
        const double z = double(a.x) * b.y - double(a.y) * b.x;
        input_area += 0.5 * std::sqrt(x*x + y*y + z*z);
      }
    } else {
      input_area = built.mesh.area();
      input_volume = built.mesh.volume();
    }
    input_exact_digest = exact_raw_mesh_digest(raw);
    input_canonical_digest = canonical_raw_mesh_digest(raw);
    input_geometry_sha256 = ordered_input_geometry_sha256(raw);
    input_canonical_exact_sha256 = canonical_exact_raw_mesh_sha256(raw);
    input_scale = input_aabb_diagonal(raw);
    input_scale_bits = double_bits_hex(input_scale);
  });

  non_manifold_probe probe;
  const auto non_manifold_probe_ms =
      time_ms([&] { probe = make_non_manifold_probe(); });

  auto result = run_operation(operation, raw, built.mesh,
                              input_canonical_digest,
                              shared_queries.get(), sampling);
  double validation_output_export_ms = 0.0;
  if (!output_path.empty())
    validation_output_export_ms = time_ms(
        [&] { write_binary_sidecar(output_path,
                                   result.outcome.validation_sidecar); });
  const bool input_valid = operation == "adjacency_build_edge_face_csr" || (topology.boundary_edges == 0 &&
                           topology.non_manifold_edges == 0 &&
                           topology.orientation_conflicts == 0 &&
                           built.skipped_faces == 0 &&
                           built.mesh.topology.isClosed() &&
                           std::isfinite(input_area) && input_area > 0.0 &&
                           std::isfinite(input_volume) && input_volume > 0.0);
  const bool valid = input_valid && result.outcome.valid;
  const bool publication_metadata_complete =
      std::string(MESHLIB_BENCH_REVISION) ==
          "9009f67556f9d24ef9747a9292d1a0383b54bd03" &&
      std::string(MESHLIB_BENCH_ADAPTER_REVISION) != "unreported";

  std::cout << std::fixed << std::setprecision(9);
  std::cout
      << "{\"schema\":\"boolcompute-competitor-adapter-row-1\""
      << ",\"library\":{\"name\":\"MeshLib\",\"version\":\"current-master-pinned\",\"revision\":\""
      << json_escape(MESHLIB_BENCH_REVISION) << "\"}"
      << ",\"adapter\":{\"name\":\"meshlib-nonboolean\",\"revision\":\""
      << json_escape(MESHLIB_BENCH_ADAPTER_REVISION) << "\"}"
      << ",\"build\":{\"compiler\":\"" << json_escape(compiler_string())
      << "\",\"configuration\":\""
      << json_escape(MESHLIB_BENCH_BUILD_CONFIGURATION)
      << "\",\"flags\":\"" << json_escape(MESHLIB_BENCH_BUILD_FLAGS)
      << "\",\"thread_budget\":" << thread_budget
      << ",\"publication_metadata_complete\":"
      << (publication_metadata_complete ? "true" : "false") << '}'
      << ",\"matrix_engine\":{\"id\":\"meshlib-9009f675-cpu\",\"library\":\"MeshLib\",\"version\":\"current-master-pinned\",\"commit\":\""
      << json_escape(MESHLIB_BENCH_REVISION)
      << "\",\"adapter_commit\":\""
      << json_escape(MESHLIB_BENCH_ADAPTER_REVISION)
      << "\",\"device\":\"cpu\",\"build_flags\":[\""
      << json_escape(MESHLIB_BENCH_BUILD_FLAGS) << "\"],\"threads\":"
      << thread_budget << '}'
      << ",\"matrix_feature_id\":\"" << json_escape(feature_id)
      << "\",\"matrix_case_id\":\""
      << json_escape(matrix_case_id) << '\"'
      << ",\"matrix_identity\":";
  if (matrix_operation.empty()) {
    std::cout << "null";
  } else {
    std::cout
        << "{\"protocol\":\"boolcompute-cross-library-equivalence-1\""
        << ",\"run_group_id\":\"" << json_escape(run_group_id)
        << "\",\"feature_id\":\"" << json_escape(feature_id)
        << "\",\"case_id\":\"" << json_escape(matrix_case_id)
        << "\",\"operation_id\":\"" << json_escape(matrix_operation)
        << "\"" << custom_fixture_identity
        << ",\"input_exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
        << ",\"input_exact_hash\":\"" << input_geometry_sha256
        << "\",\"input_canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
        << ",\"input_canonical_exact_hash\":\""
        << input_canonical_exact_sha256
        << "\",\"input_hash_algorithm\":\"fnv1a64-oriented-face-soup-q1e-6-le-v1\""
        << ",\"input_hash\":\"" << input_canonical_digest
        << "\",\"input_vertices\":" << raw.points.size()
        << ",\"input_triangles\":" << raw.triangles.size()
        << ",\"input_scale_algorithm\":\"aabb-diagonal-f64-v1\""
        << ",\"input_scale\":" << std::setprecision(17) << input_scale
        << std::setprecision(9);
    if (query_operation) {
      std::cout
          << ",\"query_hash_algorithm\":\"sha256-tag-count-payload-v1\""
          << ",\"query_hash\":\"" << shared_queries->sha256
          << "\",\"query_evidence\":\"" << json_escape(query_evidence)
          << '\"';
    } else {
      std::cout << ",\"query_hash_algorithm\":null"
                << ",\"query_hash\":null"
                << ",\"query_evidence\":null";
    }
    std::cout
        << ",\"equivalence_contract\":\"" << json_escape(contract_id)
        << "\",\"exactness_class\":\"" << exactness_class
        << "\",\"output_residency\":\"cpu\""
        << ",\"residency_contract\":\"cpu-materialized-v1\""
        << ",\"output_hash_algorithm\":\""
        << json_escape(output_hash_algorithm)
        << "\",\"output_hash\":\"" << result.outcome.canonical_digest
        << "\",\"output_exact_hash_algorithm\":\""
        << json_escape(output_exact_hash_algorithm)
        << "\",\"output_exact_hash\":\""
        << result.outcome.semantic_output_sha256
        << "\",\"output_count\":"
        << result.outcome.validation_record_count
        << ",\"output_order\":\"" << output_order_for(operation)
        << "\",\"workload_manifest_sha256\":\""
        << workload_manifest_sha256 << "\",\"seed\":" << matrix_seed
        << ",\"operations\":" << operations_per_sample_for(operation)
        << ",\"unique_operations\":false,\"exact_result_cache_allowed\":false}";
  }
  std::cout
      << ",\"lane\":{\"operation_id\":\"" << json_escape(operation)
      << "\",\"canonical_operation_id\":\""
      << json_escape(canonical_operation)
      << "\",\"case_id\":\"" << json_escape(matrix_case_id)
      << "\",\"execution\":\"" << json_escape(equivalence.execution)
      << "\",\"equivalence_level\":\"" << json_escape(equivalence.level)
      << "\",\"equivalence_contract_id\":\"" << json_escape(contract_id)
      << "\",\"output_hash_algorithm\":\""
      << json_escape(output_hash_algorithm)
      << "\",\"output_exact_hash_algorithm\":\""
      << json_escape(output_exact_hash_algorithm)
      << "\",\"contract\":\"" << json_escape(equivalence.contract)
      << "\",\"limitations\":";
  write_string_array(std::cout, equivalence.limitations);
  std::cout
      << '}'
      << ",\"fixture\":{\"scale\":\"" << json_escape(scale)
      << "\",\"source_id\":\"" << json_escape(fixture_source_id)
      << "\",\"vertices\":" << raw.points.size()
      << ",\"triangles\":" << raw.triangles.size()
      << ",\"closed\":" << (topology.boundary_edges == 0 ? "true" : "false")
      << ",\"manifold\":"
      << (topology.non_manifold_edges == 0 ? "true" : "false")
      << ",\"consistently_oriented\":"
      << (topology.orientation_conflicts == 0 ? "true" : "false")
      << ",\"surface_area\":" << input_area
      << ",\"signed_volume\":" << input_volume
      << ",\"exact_digest_fnv1a64\":\"" << input_exact_digest
      << "\",\"canonical_digest_fnv1a64\":\""
      << input_canonical_digest
      << "\",\"exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
      << ",\"exact_sha256\":\"" << input_geometry_sha256
      << "\",\"canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
      << ",\"canonical_exact_sha256\":\""
      << input_canonical_exact_sha256
      << "\",\"ordered_input_geometry_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
      << ",\"ordered_input_geometry_sha256\":\""
      << input_geometry_sha256 << "\"}"
      << ",\"input_validation\":{\"exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
      << ",\"exact_hash\":\"" << input_geometry_sha256
      << "\",\"canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
      << ",\"canonical_exact_hash\":\"" << input_canonical_exact_sha256
      << "\",\"scale_algorithm\":\"aabb-diagonal-f64-v1\""
      << ",\"scale\":" << std::setprecision(17) << input_scale
      << std::setprecision(9) << ",\"scale_bits\":\"" << input_scale_bits
      << "\"}"
      << ",\"sidecars\":{\"query_input\":";
  if (shared_queries) {
    std::cout
        << "{\"format\":\""
        << (ray_query_operation
                ? "raw-ordered-origin-direction-max-f32le-v1"
                : "raw-ordered-xyz-f32le-v1")
        << "\",\"count\":"
        << kQueryCount
        << ",\"hash_algorithm\":\"sha256-tag-count-payload-v1\",\"sha256\":\""
        << shared_queries->sha256
        << "\",\"file_bytes_hash_algorithm\":\"sha256-file-bytes\",\"file_bytes_sha256\":\""
        << shared_queries->file_bytes_sha256
        << "\",\"payload_algorithm\":\""
        << (ray_query_operation
                ? "ordered-origin-direction-max-f32le-v1"
                : "ordered-xyz-f32le-v1")
        << "\"}";
  } else {
    std::cout << "null";
  }
  std::cout
      << ",\"validation_output\":{\"format\":\"BCV1\",\"kind\":"
      << result.outcome.validation_kind
      << (operation == "adjacency_build_edge_face_csr" ? ",\"kind_name\":\"edge-face-incidence\"" : "")
      << ",\"record_count\":"
      << result.outcome.validation_record_count
      << ",\"hash_algorithm\":\"sha256-file-bytes\",\"sha256\":\""
      << result.outcome.validation_sidecar_sha256
      << "\",\"payload_algorithm\":\""
      << json_escape(result.outcome.validation_payload_algorithm)
      << "\",\"exported\":" << (!output_path.empty() ? "true" : "false")
      << "}}"
      << ",\"timing\":{\"clock\":\"steady_clock\",\"timed_scope\":\""
      << json_escape(result.timed_scope)
      << "\",\"input_import_ms\":" << import_ms
      << ",\"query_input_ms\":" << query_input_ms
      << ",\"input_audit_ms\":" << input_audit_ms
      << ",\"operation_preparation_ms\":" << result.preparation_ms
      << ",\"one_shot_ms\":" << result.timing.one_shot_ms
      << ",\"untimed_warmup_count\":" << sampling.warmups_or(1)
      << ",\"warm_sample_count\":"
      << sampling.samples << ",\"warm_samples_ms\":";
  write_number_array(std::cout, result.timing.warm_samples_ms);
  std::cout << ",\"median_ms\":" << result.timing.median_ms
            << ",\"p95_ms\":" << result.timing.p95_ms
            << ",\"p99_ms\":" << result.timing.p99_ms
            << ",\"mad_ms\":" << result.timing.mad_ms
            << ",\"operation_validation_ms\":" << result.validation_ms
            << ",\"validation_output_export_ms\":"
            << validation_output_export_ms
            << ",\"non_manifold_probe_ms\":" << non_manifold_probe_ms << '}'
            << ",\"execution\":{\"serialized\":true,\"benchmark_processes\":1,\"benchmark_agents\":1}"
            << ",\"validation\":{\"canonical_quantum\":"
            << kCanonicalQuantum << ",\"canonicalization\":\""
            << json_escape(result.outcome.canonicalization)
            << "\",\"exact_digest_fnv1a64\":\""
            << result.outcome.exact_digest
            << "\",\"canonical_digest_fnv1a64\":\""
            << result.outcome.canonical_digest
            << "\",\"validation_output_hash_algorithm\":\"sha256-file-bytes\""
            << ",\"validation_output_sha256\":\""
            << result.outcome.validation_sidecar_sha256;
  if (operation == "pointcloud_closest_parallel_4096") {
    std::cout << "\",\"validation_output_kind\":\"pointcloud-nearest";
  }
  std::cout << "\",\"semantic_output_hash_algorithm\":\""
            << json_escape(output_exact_hash_algorithm)
            << "\",\"semantic_output_sha256\":\""
            << result.outcome.semantic_output_sha256
            << "\",\"exact_output_sha256\":\""
            << result.outcome.semantic_output_sha256
            << "\",\"count0\":" << result.outcome.count0
            << ",\"count1\":" << result.outcome.count1
            << ",\"invalid_result_count\":"
            << result.outcome.invalid_result_count
            << ",\"scalar0\":" << result.outcome.scalar0
            << ",\"scalar1\":" << result.outcome.scalar1
            << ",\"maximum_error\":" << result.outcome.maximum_error
            << ",\"canonical_matches_input\":"
            << (result.outcome.canonical_matches_input ? "true" : "false")
            << ",\"non_manifold_probe\":{\"raw_non_manifold_edges\":"
            << probe.raw_non_manifold_edges
            << ",\"skipped_faces\":" << probe.skipped_faces
            << ",\"valid_vertices\":" << probe.valid_vertices
            << ",\"valid_faces\":" << probe.valid_faces
            << ",\"edge_components\":" << probe.edge_components
            << ",\"vertex_components\":" << probe.vertex_components
            << ",\"imported_without_loss\":"
            << (probe.imported_without_loss ? "true" : "false")
            << ",\"vertex_policy_passed\":"
            << (probe.vertex_policy_passed ? "true" : "false")
            << ",\"edge_policy_matches_raw_shared_edge\":"
            << (probe.edge_policy_matches_raw_shared_edge ? "true" : "false")
            << "},\"input_passed\":" << (input_valid ? "true" : "false")
            << ",\"operation_passed\":"
            << (result.outcome.valid ? "true" : "false")
            << ",\"passed\":" << (valid ? "true" : "false") << '}'
            << ",\"matrix_lane\":{\"id\":\"meshlib/"
            << json_escape(matrix_case_id)
            << "\",\"engine_id\":\"meshlib-9009f675-cpu\",\"role\":\"meshlib\",\"status\":\""
            << (valid ? "measured-valid" : "measured-invalid")
            << "\",\"reason\":\""
            << (valid
                    ? "Adapter validation passed; cross-library canonical digest comparison is still required."
                    : "Input or operation-output validation failed.")
            << "\",\"publishable\":false,\"device\":\"cpu\",\"cpu_assisted\":false,\"exactness_class\":\""
            << exactness_class
            << "\",\"output_residency\":\"cpu\",\"observations\":{\"input_import_ms\":["
            << import_ms << "],\"input_preparation_ms\":["
            << result.preparation_ms << "],\"one_shot_ms\":["
            << result.timing.one_shot_ms << "],\"warm_operation_ms\":";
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
  std::cout
      << "},\"cache\":{\"immutable_input_hits\":0,\"exact_result_hits\":0}"
      << ",\"validation\":{\"passed\":" << (valid ? "true" : "false")
      << ",\"samples_checked\":" << (sampling.samples + 1 + sampling.warmups_or(1))
      << ",\"canonical_output_hash\":\""
      << result.outcome.canonical_digest
      << "\",\"exact_output_hash\":\""
      << result.outcome.semantic_output_sha256
      << "\",\"exact_output_hash_algorithm\":\""
      << json_escape(output_exact_hash_algorithm)
      << "\",\"exact_output_sha256\":\""
      << result.outcome.semantic_output_sha256;
  if (operation == "pointcloud_closest_parallel_4096") {
    std::cout << "\",\"validation_output_kind\":\"pointcloud-nearest";
  }
  std::cout << "\",\"invalid_result_count\":"
      << result.outcome.invalid_result_count
      << ",\"maximum_error\":" << result.outcome.maximum_error
      << ",\"equivalence_level\":\"" << json_escape(equivalence.level)
      << "\",\"equivalence_contract\":\""
      << json_escape(contract_id) << "\",\"limitations\":";
  write_string_array(std::cout, equivalence.limitations);
  std::cout << ",\"numeric_output\":";
  write_number_array(std::cout, result.outcome.numeric_output);
  std::cout << ",\"numeric_output_samples\":";
  write_number_matrix(std::cout, result.outcome.numeric_output_samples);
  std::cout << ",\"failure\":"
            << (valid ? "null" : "\"Input or operation-output validation failed.\"")
            << "}}}\n";
  return valid ? 0 : 4;
} catch (const std::exception &error) {
  std::cerr << "meshlib_nonboolean_adapter: " << error.what() << '\n';
  return 1;
}
