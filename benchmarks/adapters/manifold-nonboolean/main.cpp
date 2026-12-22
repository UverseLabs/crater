#include "../common/benchmark_sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <manifold/mesh.h>
#include <oneapi/tbb/parallel_for.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <manifold/manifold.h>
#include <oneapi/tbb/global_control.h>

#ifndef MANIFOLD_BENCH_BUILD_FLAGS
#define MANIFOLD_BENCH_BUILD_FLAGS "toolchain-default"
#endif

namespace {

using clock_type = std::chrono::steady_clock;
using manifold::Manifold;
using manifold::MeshGL;
using manifold::Polygons;

constexpr double k_canonical_quantum = 1.0e-6;
constexpr std::string_view k_expected_revision =
    "0d9abcd72a95a7b3c0ee937e16b644ef4028d40f";

volatile double g_sink = 0.0;

struct fnv1a64 {
  std::uint64_t value = 14695981039346656037ull;

  void byte(std::uint8_t input) {
    value ^= input;
    value *= 1099511628211ull;
  }

  void u64(std::uint64_t input) {
    for (unsigned shift = 0; shift < 64; shift += 8)
      byte(static_cast<std::uint8_t>(input >> shift));
  }

  void i64(std::int64_t input) { u64(static_cast<std::uint64_t>(input)); }

  void text(std::string_view input) {
    u64(input.size());
    for (const unsigned char value : input) byte(value);
  }

  std::string hex() const {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << value;
    return out.str();
  }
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
    for (const auto byte : bytes) add_byte(byte);
  }

  std::string hex() const {
    auto copy = *this;
    const auto bit_count = copy.byte_count_ * UINT64_C(8);
    copy.add_byte(0x80);
    while (copy.buffer_size_ != 56) copy.add_byte(0);
    for (int shift = 56; shift >= 0; shift -= 8)
      copy.add_byte(static_cast<std::uint8_t>(bit_count >> shift));

    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto word : copy.state_) out << std::setw(8) << word;
    return out.str();
  }

 private:
  static std::uint32_t rotate_right(std::uint32_t value, unsigned count) {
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
      const auto temporary1 =
          h + sum1 + choice + constants[index] + words[index];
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

void append_u32_le(std::vector<std::uint8_t> &bytes, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    bytes.push_back(static_cast<std::uint8_t>(value >> shift));
}

void append_u64_le(std::vector<std::uint8_t> &bytes, std::uint64_t value) {
  for (unsigned shift = 0; shift < 64; shift += 8)
    bytes.push_back(static_cast<std::uint8_t>(value >> shift));
}

void append_float_le(std::vector<std::uint8_t> &bytes, float value) {
  append_u32_le(bytes, std::bit_cast<std::uint32_t>(value));
}

void append_double_le(std::vector<std::uint8_t> &bytes, double value) {
  append_u64_le(bytes, std::bit_cast<std::uint64_t>(value));
}

std::string sha256_hex(const std::vector<std::uint8_t> &bytes) {
  sha256 digest;
  digest.add(bytes);
  return digest.hex();
}

struct distribution {
  double median{};
  double p95{};
  double p99{};
  double mad{};
  double minimum{};
  double maximum{};
};

struct equivalence_contract {
  std::string feature_id;
  std::string level;
  std::string contract;
  std::string exactness;
  std::vector<std::string> limitations;
};

struct ray_hit_output {
  bool hit{};
  std::array<float, 4> values{}; // bounded-ray parameter, native xyz
};

struct operation_output {
  std::vector<ray_hit_output> ray_hits;
  Manifold mesh;
  std::vector<Manifold> parts;
  Polygons polygons;
  double scalar0{};
  double scalar1{};
  bool has_mesh{};
  bool has_parts{};
  bool has_polygons{};
  bool has_scalar0{};
  bool has_scalar1{};
};

struct certified_output {
  bool passed{};
  std::string failure;
  std::string exact_digest;
  std::string canonical_digest;
  std::string canonicalization;
  std::size_t vertices{};
  std::size_t triangles{};
  std::size_t components{};
  std::size_t contours{};
  std::size_t contour_vertices{};
  std::size_t properties{};
  std::size_t degenerate_triangles{};
  std::size_t invalid_values{};
  double surface_area{};
  double volume{};
  double scalar0{};
  double scalar1{};
  double maximum_unit_error{};
};

struct capability_probe {
  std::string open_status;
  std::string non_manifold_status;
  bool passed{};
  double elapsed_ms{};
};

double milliseconds(clock_type::duration elapsed) {
  return std::chrono::duration<double, std::milli>(elapsed).count();
}

template <class function_type>
double timed(function_type &&function) {
  const auto started = clock_type::now();
  function();
  return milliseconds(clock_type::now() - started);
}

std::string json_escape(std::string_view input) {
  std::string output;
  output.reserve(input.size() + 8);
  for (const char value : input) {
    switch (value) {
      case '\\': output += "\\\\"; break;
      case '"': output += "\\\""; break;
      case '\n': output += "\\n"; break;
      case '\r': output += "\\r"; break;
      case '\t': output += "\\t"; break;
      default: output += value; break;
    }
  }
  return output;
}

std::int64_t quantize(double value) {
  if (!std::isfinite(value))
    throw std::runtime_error("cannot canonicalize a non-finite value");
  const long double scaled =
      static_cast<long double>(value) / k_canonical_quantum;
  if (scaled < static_cast<long double>(std::numeric_limits<std::int64_t>::min()) ||
      scaled > static_cast<long double>(std::numeric_limits<std::int64_t>::max()))
    throw std::runtime_error("canonicalized value exceeds signed 64-bit range");
  return static_cast<std::int64_t>(std::llround(scaled));
}

std::string status_name(Manifold::Error status) {
  switch (status) {
    case Manifold::Error::NoError: return "NoError";
    case Manifold::Error::NonFiniteVertex: return "NonFiniteVertex";
    case Manifold::Error::NotManifold: return "NotManifold";
    case Manifold::Error::VertexOutOfBounds: return "VertexOutOfBounds";
    case Manifold::Error::PropertiesWrongLength: return "PropertiesWrongLength";
    case Manifold::Error::MissingPositionProperties: return "MissingPositionProperties";
    case Manifold::Error::MergeVectorsDifferentLengths: return "MergeVectorsDifferentLengths";
    case Manifold::Error::MergeIndexOutOfBounds: return "MergeIndexOutOfBounds";
    case Manifold::Error::TransformWrongLength: return "TransformWrongLength";
    case Manifold::Error::RunIndexWrongLength: return "RunIndexWrongLength";
    case Manifold::Error::FaceIDWrongLength: return "FaceIDWrongLength";
    case Manifold::Error::InvalidConstruction: return "InvalidConstruction";
    case Manifold::Error::ResultTooLarge: return "ResultTooLarge";
    case Manifold::Error::InvalidTangents: return "InvalidTangents";
    case Manifold::Error::Cancelled: return "Cancelled";
  }
  return "UnknownError";
}

std::uint32_t parse_obj_index(const std::string &token,
                              std::size_t vertex_count) {
  const auto slash = token.find('/');
  const std::string index_text = token.substr(0, slash);
  if (index_text.empty()) throw std::runtime_error("OBJ face has no vertex index");
  std::size_t consumed = 0;
  const long long parsed = std::stoll(index_text, &consumed);
  if (consumed != index_text.size() || parsed == 0)
    throw std::runtime_error("OBJ face has an invalid vertex index");
  const long long resolved = parsed > 0
                                 ? parsed - 1
                                 : static_cast<long long>(vertex_count) + parsed;
  if (resolved < 0 || static_cast<std::size_t>(resolved) >= vertex_count)
    throw std::runtime_error("OBJ face vertex index is out of bounds");
  return static_cast<std::uint32_t>(resolved);
}

MeshGL read_triangle_obj(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("unable to open OBJ: " + path.string());
  MeshGL mesh;
  mesh.numProp = 3;
  std::string line;
  while (std::getline(input, line)) {
    if (line.size() > 2 && line[0] == 'v' && line[1] == ' ') {
      std::istringstream row(line.substr(2));
      double x = 0.0;
      double y = 0.0;
      double z = 0.0;
      if (!(row >> x >> y >> z) || !std::isfinite(x) || !std::isfinite(y) ||
          !std::isfinite(z))
        throw std::runtime_error("OBJ contains an invalid position");
      mesh.vertProperties.push_back(static_cast<float>(x));
      mesh.vertProperties.push_back(static_cast<float>(y));
      mesh.vertProperties.push_back(static_cast<float>(z));
    } else if (line.size() > 2 && line[0] == 'f' && line[1] == ' ') {
      std::istringstream row(line.substr(2));
      std::vector<std::uint32_t> face;
      std::string token;
      while (row >> token) face.push_back(parse_obj_index(token, mesh.NumVert()));
      if (face.size() != 3)
        throw std::runtime_error("adapter accepts triangular OBJ faces only");
      mesh.triVerts.insert(mesh.triVerts.end(), face.begin(), face.end());
    }
  }
  if (mesh.NumVert() == 0 || mesh.NumTri() == 0)
    throw std::runtime_error("OBJ contains no non-empty triangle mesh");
  return mesh;
}

MeshGL make_two_shells(const MeshGL &source) {
  MeshGL output;
  output.numProp = source.numProp;
  output.vertProperties.reserve(source.vertProperties.size() * 2);
  output.triVerts.reserve(source.triVerts.size() * 2);
  for (const float translation : {-2.5f, 2.5f}) {
    const auto offset = static_cast<std::uint32_t>(output.NumVert());
    for (std::size_t vertex = 0; vertex < source.NumVert(); ++vertex) {
      const auto base = vertex * source.numProp;
      output.vertProperties.push_back(source.vertProperties[base] + translation);
      output.vertProperties.push_back(source.vertProperties[base + 1]);
      output.vertProperties.push_back(source.vertProperties[base + 2]);
    }
    for (const auto index : source.triVerts)
      output.triVerts.push_back(index + offset);
  }
  return output;
}

MeshGL make_open_sheet() {
  MeshGL mesh;
  mesh.numProp = 3;
  mesh.vertProperties = {-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1};
  mesh.triVerts = {0, 2, 1, 0, 3, 2};
  return mesh;
}

MeshGL make_non_manifold_edge() {
  MeshGL mesh;
  mesh.numProp = 3;
  mesh.vertProperties = {
      0, 0, 0, 1, 0, 0, 0.5f, 1, 0, 0.5f, -1, 0, 0.5f, 0, 1,
  };
  mesh.triVerts = {0, 1, 2, 1, 0, 3, 0, 1, 4};
  return mesh;
}

std::string exact_mesh_digest(const MeshGL &mesh) {
  fnv1a64 hash;
  hash.u64(mesh.numProp);
  hash.u64(mesh.vertProperties.size());
  for (const float value : mesh.vertProperties)
    hash.u64(std::bit_cast<std::uint32_t>(value));
  hash.u64(mesh.triVerts.size());
  for (const auto index : mesh.triVerts) hash.u64(index);
  return hash.hex();
}

std::string exact_input_sha256(const MeshGL &mesh) {
  if (mesh.numProp < 3)
    throw std::runtime_error("input mesh has fewer than xyz properties");
  std::vector<std::uint8_t> bytes;
  bytes.reserve(16 + mesh.NumVert() * 12 + mesh.triVerts.size() * 4);
  append_u64_le(bytes, mesh.NumVert());
  append_u64_le(bytes, mesh.NumTri());
  for (std::size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
    const auto base = vertex * mesh.numProp;
    append_float_le(bytes, mesh.vertProperties[base]);
    append_float_le(bytes, mesh.vertProperties[base + 1]);
    append_float_le(bytes, mesh.vertProperties[base + 2]);
  }
  for (const auto index : mesh.triVerts) append_u32_le(bytes, index);
  return sha256_hex(bytes);
}

using exact_face_bits = std::array<std::uint32_t, 9>;

exact_face_bits canonical_exact_face(const MeshGL &mesh, std::size_t base) {
  std::array<std::array<std::uint32_t, 3>, 3> points{};
  for (std::size_t corner = 0; corner < 3; ++corner) {
    const auto vertex = mesh.triVerts[base + corner];
    const auto vertex_base = static_cast<std::size_t>(vertex) * mesh.numProp;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const float coordinate = mesh.vertProperties[vertex_base + axis];
      if (!std::isfinite(coordinate))
        throw std::runtime_error("canonical exact input contains a non-finite coordinate");
      points[corner][axis] = std::bit_cast<std::uint32_t>(coordinate);
    }
  }
  const std::array<exact_face_bits, 3> rotations{{
      {points[0][0], points[0][1], points[0][2], points[1][0], points[1][1],
       points[1][2], points[2][0], points[2][1], points[2][2]},
      {points[1][0], points[1][1], points[1][2], points[2][0], points[2][1],
       points[2][2], points[0][0], points[0][1], points[0][2]},
      {points[2][0], points[2][1], points[2][2], points[0][0], points[0][1],
       points[0][2], points[1][0], points[1][1], points[1][2]},
  }};
  return *std::min_element(rotations.begin(), rotations.end());
}

std::string canonical_exact_input_sha256(const MeshGL &mesh) {
  if (mesh.numProp < 3 || mesh.triVerts.size() != mesh.NumTri() * 3)
    throw std::runtime_error("input mesh is not an indexed xyz triangle mesh");
  std::vector<exact_face_bits> faces;
  faces.reserve(mesh.NumTri());
  for (std::size_t triangle = 0; triangle < mesh.NumTri(); ++triangle)
    faces.push_back(canonical_exact_face(mesh, triangle * 3));
  std::sort(faces.begin(), faces.end());
  std::vector<std::uint8_t> bytes;
  bytes.reserve(8 + faces.size() * 36);
  append_u64_le(bytes, faces.size());
  for (const auto &face : faces)
    for (const auto coordinate : face) append_u32_le(bytes, coordinate);
  return sha256_hex(bytes);
}

std::vector<std::uint8_t> canonical_exact_face_soup_bytes(const MeshGL &mesh) {
  if (mesh.numProp < 3 || mesh.triVerts.size() != mesh.NumTri() * 3)
    throw std::runtime_error("output mesh is not an indexed xyz triangle mesh");
  std::vector<exact_face_bits> faces;
  faces.reserve(mesh.NumTri());
  for (std::size_t triangle = 0; triangle < mesh.NumTri(); ++triangle)
    faces.push_back(canonical_exact_face(mesh, triangle * 3));
  std::sort(faces.begin(), faces.end());
  std::vector<std::uint8_t> bytes;
  bytes.reserve(8 + faces.size() * 36);
  append_u64_le(bytes, faces.size());
  for (const auto &face : faces)
    for (const auto coordinate : face) append_u32_le(bytes, coordinate);
  return bytes;
}

std::vector<std::uint8_t> canonical_exact_point_set_bytes(const MeshGL &mesh) {
  if (mesh.numProp < 3)
    throw std::runtime_error("output point set has fewer than xyz properties");
  std::vector<std::array<std::uint32_t, 3>> points;
  points.reserve(mesh.NumVert());
  for (std::size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
    const auto base = vertex * mesh.numProp;
    std::array<std::uint32_t, 3> point{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const float coordinate = mesh.vertProperties[base + axis];
      if (!std::isfinite(coordinate))
        throw std::runtime_error("canonical point set contains a non-finite coordinate");
      point[axis] = std::bit_cast<std::uint32_t>(coordinate);
    }
    points.push_back(point);
  }
  std::sort(points.begin(), points.end());
  points.erase(std::unique(points.begin(), points.end()), points.end());
  std::vector<std::uint8_t> bytes;
  bytes.reserve(8 + points.size() * 12);
  append_u64_le(bytes, points.size());
  for (const auto &point : points)
    for (const auto coordinate : point) append_u32_le(bytes, coordinate);
  return bytes;
}

double input_aabb_diagonal(const MeshGL &mesh) {
  if (mesh.NumVert() == 0 || mesh.numProp < 3)
    throw std::runtime_error("input scale is undefined for an empty xyz mesh");
  std::array<float, 3> minimum{};
  std::array<float, 3> maximum{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    minimum[axis] = mesh.vertProperties[axis];
    maximum[axis] = mesh.vertProperties[axis];
    if (!std::isfinite(minimum[axis]))
      throw std::runtime_error("input scale requires finite vertices");
  }
  for (std::size_t vertex = 1; vertex < mesh.NumVert(); ++vertex) {
    const auto base = vertex * mesh.numProp;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const float value = mesh.vertProperties[base + axis];
      if (!std::isfinite(value))
        throw std::runtime_error("input scale requires finite vertices");
      minimum[axis] = std::min(minimum[axis], value);
      maximum[axis] = std::max(maximum[axis], value);
    }
  }
  const double dx = static_cast<double>(maximum[0]) - minimum[0];
  const double dy = static_cast<double>(maximum[1]) - minimum[1];
  const double dz = static_cast<double>(maximum[2]) - minimum[2];
  const double diagonal = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (!std::isfinite(diagonal) || diagonal <= 0.0)
    throw std::runtime_error("input scale must be finite and positive");
  return diagonal;
}

std::string f64_bits_hex(double value) {
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(16)
      << std::bit_cast<std::uint64_t>(value);
  return out.str();
}

using qpoint3 = std::array<std::int64_t, 3>;
using qface = std::array<qpoint3, 3>;

qpoint3 mesh_point(const MeshGL &mesh, std::uint32_t vertex) {
  const std::size_t base = static_cast<std::size_t>(vertex) * mesh.numProp;
  return {quantize(mesh.vertProperties[base]),
          quantize(mesh.vertProperties[base + 1]),
          quantize(mesh.vertProperties[base + 2])};
}

qface rotate_face(qface face) {
  const qface one{face[1], face[2], face[0]};
  const qface two{face[2], face[0], face[1]};
  return std::min({face, one, two});
}

std::string canonical_mesh_digest(const MeshGL &mesh) {
  std::vector<qface> faces;
  faces.reserve(mesh.NumTri());
  for (std::size_t triangle = 0; triangle < mesh.NumTri(); ++triangle) {
    const std::size_t base = triangle * 3;
    faces.push_back(rotate_face({mesh_point(mesh, mesh.triVerts[base]),
                                 mesh_point(mesh, mesh.triVerts[base + 1]),
                                 mesh_point(mesh, mesh.triVerts[base + 2])}));
  }
  std::sort(faces.begin(), faces.end());
  fnv1a64 hash;
  hash.u64(faces.size());
  for (const auto &face : faces)
    for (const auto &point : face)
      for (const auto value : point) hash.i64(value);
  return hash.hex();
}

std::string canonical_point_set_digest(const MeshGL &mesh) {
  std::vector<qpoint3> points;
  points.reserve(mesh.NumVert());
  for (std::size_t vertex = 0; vertex < mesh.NumVert(); ++vertex)
    points.push_back(mesh_point(mesh, static_cast<std::uint32_t>(vertex)));
  std::sort(points.begin(), points.end());
  points.erase(std::unique(points.begin(), points.end()), points.end());
  fnv1a64 hash;
  hash.u64(points.size());
  for (const auto &point : points)
    for (const auto coordinate : point) hash.i64(coordinate);
  return hash.hex();
}

template <std::size_t width>
std::string canonical_vertex_records_digest(
    std::vector<std::array<std::int64_t, width>> records) {
  std::sort(records.begin(), records.end());
  fnv1a64 hash;
  hash.u64(records.size());
  for (const auto &record : records)
    for (const auto value : record) hash.i64(value);
  return hash.hex();
}

std::string canonical_normals_digest(const MeshGL &mesh,
                                     std::size_t &invalid,
                                     double &maximum_unit_error) {
  if (mesh.numProp < 6)
    throw std::runtime_error("normal output has fewer than six properties");
  std::vector<std::array<std::int64_t, 6>> records;
  records.reserve(mesh.NumVert());
  invalid = 0;
  maximum_unit_error = 0.0;
  for (std::size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
    const std::size_t base = vertex * mesh.numProp;
    const double nx = mesh.vertProperties[base + 3];
    const double ny = mesh.vertProperties[base + 4];
    const double nz = mesh.vertProperties[base + 5];
    const double length = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!std::isfinite(length) || length == 0.0) {
      ++invalid;
      continue;
    }
    maximum_unit_error = std::max(maximum_unit_error, std::abs(length - 1.0));
    records.push_back({quantize(mesh.vertProperties[base]),
                       quantize(mesh.vertProperties[base + 1]),
                       quantize(mesh.vertProperties[base + 2]),
                       quantize(nx / length), quantize(ny / length),
                       quantize(nz / length)});
  }
  if (invalid != 0) return "invalid";
  return canonical_vertex_records_digest(std::move(records));
}

std::string canonical_curvature_digest(const MeshGL &mesh,
                                       std::size_t &invalid) {
  if (mesh.numProp < 5)
    throw std::runtime_error("curvature output has fewer than five properties");
  std::vector<std::array<std::int64_t, 5>> records;
  records.reserve(mesh.NumVert());
  invalid = 0;
  for (std::size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
    const std::size_t base = vertex * mesh.numProp;
    const double gaussian = mesh.vertProperties[base + 3];
    const double unsigned_mean = std::abs(mesh.vertProperties[base + 4]);
    if (!std::isfinite(gaussian) || !std::isfinite(unsigned_mean)) {
      ++invalid;
      continue;
    }
    records.push_back({quantize(mesh.vertProperties[base]),
                       quantize(mesh.vertProperties[base + 1]),
                       quantize(mesh.vertProperties[base + 2]),
                       quantize(gaussian), quantize(unsigned_mean)});
  }
  if (invalid != 0) return "invalid";
  return canonical_vertex_records_digest(std::move(records));
}

using qpoint2 = std::array<std::int64_t, 2>;

std::vector<qpoint2> minimal_loop_rotation(const std::vector<qpoint2> &loop) {
  if (loop.empty()) return {};
  std::vector<qpoint2> best;
  for (std::size_t start = 0; start < loop.size(); ++start) {
    std::vector<qpoint2> candidate;
    candidate.reserve(loop.size());
    for (std::size_t offset = 0; offset < loop.size(); ++offset)
      candidate.push_back(loop[(start + offset) % loop.size()]);
    if (best.empty() || candidate < best) best = std::move(candidate);
  }
  return best;
}

std::vector<qpoint2> canonical_loop(const auto &polygon) {
  std::vector<qpoint2> forward;
  forward.reserve(polygon.size());
  for (const auto &point : polygon)
    forward.push_back({quantize(point.x), quantize(point.y)});
  if (forward.size() > 1 && forward.front() == forward.back())
    forward.pop_back();
  auto reverse = forward;
  std::reverse(reverse.begin(), reverse.end());
  return std::min(minimal_loop_rotation(forward),
                  minimal_loop_rotation(reverse));
}

std::string canonical_polygons_digest(const Polygons &polygons) {
  std::vector<std::vector<qpoint2>> loops;
  loops.reserve(polygons.size());
  for (const auto &polygon : polygons) loops.push_back(canonical_loop(polygon));
  std::sort(loops.begin(), loops.end());
  fnv1a64 hash;
  hash.u64(loops.size());
  for (const auto &loop : loops) {
    hash.u64(loop.size());
    for (const auto &point : loop) {
      hash.i64(point[0]);
      hash.i64(point[1]);
    }
  }
  return hash.hex();
}

std::string exact_polygons_digest(const Polygons &polygons) {
  fnv1a64 hash;
  hash.u64(polygons.size());
  for (const auto &polygon : polygons) {
    hash.u64(polygon.size());
    for (const auto &point : polygon) {
      hash.u64(std::bit_cast<std::uint64_t>(static_cast<double>(point.x)));
      hash.u64(std::bit_cast<std::uint64_t>(static_cast<double>(point.y)));
    }
  }
  return hash.hex();
}

double polygons_unsigned_area(const Polygons &polygons) {
  double total = 0.0;
  for (const auto &polygon : polygons) {
    double twice_area = 0.0;
    for (std::size_t index = 0; index < polygon.size(); ++index) {
      const auto &a = polygon[index];
      const auto &b = polygon[(index + 1) % polygon.size()];
      twice_area += a.x * b.y - a.y * b.x;
    }
    total += std::abs(0.5 * twice_area);
  }
  return total;
}

bool polygons_finite(const Polygons &polygons) {
  for (const auto &polygon : polygons)
    for (const auto &point : polygon)
      if (!std::isfinite(point.x) || !std::isfinite(point.y)) return false;
  return true;
}

std::string scalar_digest(std::initializer_list<double> values) {
  fnv1a64 hash;
  for (const double value : values) hash.i64(quantize(value));
  return hash.hex();
}

std::string component_digest(const std::vector<Manifold> &parts) {
  std::vector<std::string> component_hashes;
  component_hashes.reserve(parts.size());
  for (const auto &part : parts)
    component_hashes.push_back(canonical_mesh_digest(part.GetMeshGL()));
  std::sort(component_hashes.begin(), component_hashes.end());
  fnv1a64 hash;
  hash.u64(component_hashes.size());
  for (const auto &component : component_hashes) hash.text(component);
  return hash.hex();
}

#include "ray_lane.hpp"

equivalence_contract contract_for(std::string_view operation) {
  if (operation == "raycast_first_parallel_4096")
    return {"spatial.mesh-query", "native-ray-first-hit-common-subset",
            "4096 ordered bounded rays; parallel native RayCast all-hit queries followed by first-hit selection",
            "deterministic-numeric",
            {"closed manifold inputs only; exact import audit rejects changed geometry/topology",
             "native all-hit allocation, sorting and first selection are included in timing",
             "native boundary-origin misses remain a known limitation; no answer substitution"}};
  if (operation == "components_closed_shell" ||
      operation == "components_two_shells") {
    return {"topology.connected-components", "closed-solid-common-subset",
            "edge-connected decomposition of valid oriented closed shells; "
            "canonical component geometry and component count",
            "topology-exact",
            {"open and non-manifold soups are rejected by Manifold",
             "does not cover vertex-only connectivity or per-side domains"}};
  }
  if (operation == "vertex_normals_smooth") {
    return {"analysis.measurements-normals", "smooth-normal-common-subset",
            "finite unit smooth per-vertex normals on identical closed indexed "
            "geometry, compared by quantized position-normal records",
            "deterministic-numeric",
            {"does not cover sharp-edge splitting or every weighting policy",
             "publication requires matching cross-library canonical records"}};
  }
  if (operation == "surface_area") {
    return {"analysis.measurements-normals", "direct-scalar",
            "fresh surface-area scan of an immutable prepared closed mesh",
            "deterministic-numeric", {"solid inputs only"}};
  }
  if (operation == "signed_volume") {
    return {"analysis.measurements-normals", "direct-scalar",
            "fresh positive oriented closed-solid volume scan",
            "deterministic-numeric",
            {"Manifold exposes positive solid volume rather than a signed "
             "open-soup integral"}};
  }
  if (operation == "area_and_volume") {
    return {"analysis.measurements-normals", "direct-common-measure",
            "surface area and positive closed-solid volume in one operation scope",
            "deterministic-numeric", {"solid inputs only"}};
  }
  if (operation == "subdivision_midpoint_refine2") {
    return {"subdivision.mesh-subdivision", "direct-midpoint-subset",
            "one planar midpoint insertion per source edge, producing four "
            "oriented child triangles per source triangle",
            "topology-exact",
            {"no tangent patch data may be present",
             "does not cover Loop subdivision or attribute policies"}};
  }
  if (operation == "convex_hull") {
    return {"convex.hull", "closed-hull-common-subset",
            "closed 3D convex hull of identical finite input vertices, compared "
            "by the exact triangulation-independent hull-vertex set",
            "exact-predicate",
            {"Manifold output coordinates are floating point",
             "publication requires matching canonical hull vertices; facet grouping "
             "and triangulation are excluded"}};
  }
  if (operation == "curvature_normalized_scalar") {
    return {"curvature.analysis", "normalized-scalar-common-subset",
            "finite per-vertex Gaussian curvature and absolute mean curvature "
            "on an oriented closed 2-manifold",
            "deterministic-numeric",
            {"absolute mean removes orientation-sign convention",
             "principal values/directions, shape labels, boundary validity, "
             "provenance, and diagnostics are excluded"}};
  }
  if (operation == "slice_closed_z0") {
    return {"slicing.contours-isobands", "closed-solid-contour-subset",
            "closed-solid intersection loops with plane z=0, compared as "
            "orientation/order-independent quantized 2D loops",
            "deterministic-numeric",
            {"no open contours, tangency/coplanar diagnostics, provenance, "
             "segment graph, mesh split, scalar contours, or isobands"}};
  }
  throw std::runtime_error("unsupported operation: " + std::string(operation));
}

operation_output run_operation(std::string_view operation,
                               const Manifold &source,
                               const Manifold &two_shell_source,
                               const ray_query_input *queries = nullptr) {
  operation_output output;
  if (operation == "raycast_first_parallel_4096") {
    if (!queries) throw std::runtime_error("ray operation requires --queries");
    output.ray_hits = run_ray_batch(source, *queries);
    return output;
  }
  if (operation == "components_closed_shell") {
    output.parts = source.Decompose();
    output.has_parts = true;
    for (const auto &part : output.parts) {
      g_sink = g_sink + static_cast<double>(part.NumTri());
      if (part.Status() != Manifold::Error::NoError)
        throw std::runtime_error("decomposition returned an invalid component");
    }
  } else if (operation == "components_two_shells") {
    output.parts = two_shell_source.Decompose();
    output.has_parts = true;
    for (const auto &part : output.parts) {
      g_sink = g_sink + static_cast<double>(part.NumTri());
      if (part.Status() != Manifold::Error::NoError)
        throw std::runtime_error("decomposition returned an invalid component");
    }
  } else if (operation == "vertex_normals_smooth") {
    output.mesh = source.CalculateNormals(0, 180.0);
    output.has_mesh = true;
    g_sink = g_sink + static_cast<double>(output.mesh.NumProp());
    if (output.mesh.Status() != Manifold::Error::NoError)
      throw std::runtime_error("normal calculation returned an invalid solid");
  } else if (operation == "surface_area") {
    output.scalar0 = source.SurfaceArea();
    output.has_scalar0 = true;
    g_sink = g_sink + output.scalar0;
  } else if (operation == "signed_volume") {
    output.scalar0 = source.Volume();
    output.has_scalar0 = true;
    g_sink = g_sink + output.scalar0;
  } else if (operation == "area_and_volume") {
    output.scalar0 = source.SurfaceArea();
    output.scalar1 = source.Volume();
    output.has_scalar0 = true;
    output.has_scalar1 = true;
    g_sink = g_sink + output.scalar0 + output.scalar1;
  } else if (operation == "subdivision_midpoint_refine2") {
    output.mesh = source.Refine(2);
    output.has_mesh = true;
    g_sink = g_sink + static_cast<double>(output.mesh.NumTri());
    if (output.mesh.Status() != Manifold::Error::NoError)
      throw std::runtime_error("refinement returned an invalid solid");
  } else if (operation == "convex_hull") {
    output.mesh = source.Hull();
    output.has_mesh = true;
    g_sink = g_sink + static_cast<double>(output.mesh.NumTri());
    if (output.mesh.Status() != Manifold::Error::NoError)
      throw std::runtime_error("hull returned an invalid solid");
  } else if (operation == "curvature_normalized_scalar") {
    output.mesh = source.CalculateCurvature(0, 1);
    output.has_mesh = true;
    g_sink = g_sink + static_cast<double>(output.mesh.NumProp());
    if (output.mesh.Status() != Manifold::Error::NoError)
      throw std::runtime_error("curvature returned an invalid solid");
  } else if (operation == "slice_closed_z0") {
    output.polygons = source.Slice(0.0);
    output.has_polygons = true;
    for (const auto &polygon : output.polygons)
      g_sink = g_sink + static_cast<double>(polygon.size());
  } else {
    throw std::runtime_error("unsupported operation: " + std::string(operation));
  }
  return output;
}

double relative_error(double actual, double expected) {
  return std::abs(actual - expected) /
         std::max({1.0, std::abs(actual), std::abs(expected)});
}

bool certify_mesh_topology(const Manifold &mesh, certified_output &certified) {
  if (mesh.Status() != Manifold::Error::NoError) {
    certified.failure = "Manifold status is " + status_name(mesh.Status());
    return false;
  }
  certified.vertices = mesh.NumVert();
  certified.triangles = mesh.NumTri();
  certified.properties = mesh.NumProp();
  certified.degenerate_triangles = mesh.NumDegenerateTris();
  certified.surface_area = mesh.SurfaceArea();
  certified.volume = mesh.Volume();
  if (certified.vertices == 0 || certified.triangles == 0 ||
      certified.degenerate_triangles != 0 ||
      !std::isfinite(certified.surface_area) || certified.surface_area <= 0.0 ||
      !std::isfinite(certified.volume) || certified.volume <= 0.0) {
    certified.failure = "empty, degenerate, non-finite, or non-positive solid";
    return false;
  }
  const MeshGL exported = mesh.GetMeshGL();
  const Manifold roundtrip(exported);
  if (roundtrip.Status() != Manifold::Error::NoError ||
      roundtrip.NumTri() != mesh.NumTri()) {
    certified.failure = "MeshGL round-trip failed closed-manifold validation";
    return false;
  }
  return true;
}

certified_output certify_operation(std::string_view operation,
                                   const Manifold &source,
                                   const operation_output &output) {
  if (operation == "raycast_first_parallel_4096")
    return certify_ray_batch(output.ray_hits);
  certified_output certified;
  certified.passed = true;

  if (output.has_parts) {
    certified.components = output.parts.size();
    if (certified.components == 0) {
      certified.passed = false;
      certified.failure = "decomposition returned no components";
      return certified;
    }
    for (const auto &part : output.parts) {
      certified_output component;
      if (!certify_mesh_topology(part, component)) {
        certified.passed = false;
        certified.failure = "invalid decomposed component: " + component.failure;
        return certified;
      }
      certified.vertices += component.vertices;
      certified.triangles += component.triangles;
      certified.degenerate_triangles += component.degenerate_triangles;
      certified.surface_area += component.surface_area;
      certified.volume += component.volume;
    }
    const std::size_t expected =
        operation == "components_two_shells" ? 2u : 1u;
    if (certified.components != expected) {
      certified.passed = false;
      certified.failure = "unexpected closed-shell component count";
      return certified;
    }
    certified.canonical_digest = component_digest(output.parts);
    fnv1a64 exact;
    std::vector<std::string> exact_parts;
    exact_parts.reserve(output.parts.size());
    for (const auto &part : output.parts)
      exact_parts.push_back(exact_mesh_digest(part.GetMeshGL()));
    std::sort(exact_parts.begin(), exact_parts.end());
    for (const auto &part : exact_parts) exact.text(part);
    certified.exact_digest = exact.hex();
    certified.canonicalization =
        "component order ignored; each oriented triangle geometry quantized to 1e-6";
    return certified;
  }

  if (operation == "surface_area" || operation == "signed_volume" ||
      operation == "area_and_volume") {
    certified.scalar0 = output.scalar0;
    certified.scalar1 = output.scalar1;
    if (!std::isfinite(certified.scalar0) || certified.scalar0 <= 0.0 ||
        (output.has_scalar1 &&
         (!std::isfinite(certified.scalar1) || certified.scalar1 <= 0.0))) {
      certified.passed = false;
      certified.failure = "measurement is non-finite or non-positive";
      return certified;
    }
    if (operation == "surface_area" &&
        relative_error(certified.scalar0, source.SurfaceArea()) > 1.0e-12) {
      certified.passed = false;
      certified.failure = "surface area differs from post-timing reference";
      return certified;
    }
    if (operation == "signed_volume" &&
        relative_error(certified.scalar0, source.Volume()) > 1.0e-12) {
      certified.passed = false;
      certified.failure = "volume differs from post-timing reference";
      return certified;
    }
    if (operation == "area_and_volume" &&
        (relative_error(certified.scalar0, source.SurfaceArea()) > 1.0e-12 ||
         relative_error(certified.scalar1, source.Volume()) > 1.0e-12)) {
      certified.passed = false;
      certified.failure = "combined measurements differ from post-timing reference";
      return certified;
    }
    certified.canonical_digest = output.has_scalar1
                                     ? scalar_digest({output.scalar0, output.scalar1})
                                     : scalar_digest({output.scalar0});
    fnv1a64 exact;
    exact.u64(std::bit_cast<std::uint64_t>(output.scalar0));
    if (output.has_scalar1)
      exact.u64(std::bit_cast<std::uint64_t>(output.scalar1));
    certified.exact_digest = exact.hex();
    certified.canonicalization = "ordered scalar tuple quantized to 1e-6";
    return certified;
  }

  if (output.has_polygons) {
    certified.contours = output.polygons.size();
    for (const auto &polygon : output.polygons)
      certified.contour_vertices += polygon.size();
    certified.scalar0 = polygons_unsigned_area(output.polygons);
    if (certified.contours == 0 || certified.contour_vertices < 3 ||
        !polygons_finite(output.polygons) || !std::isfinite(certified.scalar0) ||
        certified.scalar0 <= 0.0) {
      certified.passed = false;
      certified.failure = "slice produced empty, non-finite, or zero-area polygons";
      return certified;
    }
    certified.canonical_digest = canonical_polygons_digest(output.polygons);
    certified.exact_digest = exact_polygons_digest(output.polygons);
    certified.canonicalization =
        "loop order, starting vertex, and winding ignored; XY quantized to 1e-6";
    return certified;
  }

  if (!output.has_mesh) {
    certified.passed = false;
    certified.failure = "operation produced no certifiable output";
    return certified;
  }
  if (!certify_mesh_topology(output.mesh, certified)) {
    certified.passed = false;
    return certified;
  }
  const MeshGL exported = output.mesh.GetMeshGL();
  certified.exact_digest = exact_mesh_digest(exported);

  if (operation == "vertex_normals_smooth") {
    certified.canonical_digest = canonical_normals_digest(
        exported, certified.invalid_values, certified.maximum_unit_error);
    certified.canonicalization =
        "position plus normalized normal records sorted and quantized to 1e-6";
    if (certified.invalid_values != 0 || certified.maximum_unit_error > 2.0e-4 ||
        exported.numProp < 6) {
      certified.passed = false;
      certified.failure = "normal output contains invalid or non-unit values";
    }
  } else if (operation == "curvature_normalized_scalar") {
    certified.canonical_digest =
        canonical_curvature_digest(exported, certified.invalid_values);
    certified.canonicalization =
        "position, Gaussian, and absolute mean curvature records sorted and quantized to 1e-6";
    if (certified.invalid_values != 0 || exported.numProp < 5) {
      certified.passed = false;
      certified.failure = "curvature output contains invalid scalar values";
    }
  } else if (operation == "convex_hull") {
    certified.canonical_digest = canonical_point_set_digest(exported);
    certified.canonicalization =
        "finite hull vertices sorted and deduplicated after quantization to 1e-6";
  } else {
    certified.canonical_digest = canonical_mesh_digest(exported);
    certified.canonicalization =
        "oriented triangle geometry independent of indexing/order, quantized to 1e-6";
  }

  if (operation == "subdivision_midpoint_refine2" &&
      (output.mesh.NumTri() != source.NumTri() * 4 ||
       relative_error(output.mesh.SurfaceArea(), source.SurfaceArea()) > 1.0e-10 ||
       relative_error(output.mesh.Volume(), source.Volume()) > 1.0e-10)) {
    certified.passed = false;
    certified.failure = "refine2 violates 4x triangles or preserves neither area nor volume";
  }
  if (operation == "convex_hull" &&
      output.mesh.Volume() + 1.0e-10 < source.Volume()) {
    certified.passed = false;
    certified.failure = "hull does not enclose source volume";
  }
  return certified;
}

distribution summarize(const std::vector<double> &samples) {
  if (samples.empty()) throw std::runtime_error("cannot summarize no samples");
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  auto nearest_rank = [&](double percentile) {
    const auto rank = static_cast<std::size_t>(
        std::ceil(static_cast<double>(sorted.size()) * percentile));
    return sorted[std::min(sorted.size() - 1, rank == 0 ? 0 : rank - 1)];
  };
  distribution result;
  result.median = nearest_rank(0.5);
  result.p95 = nearest_rank(0.95);
  result.p99 = nearest_rank(0.99);
  result.minimum = sorted.front();
  result.maximum = sorted.back();
  std::vector<double> deviations;
  deviations.reserve(samples.size());
  for (const double sample : samples)
    deviations.push_back(std::abs(sample - result.median));
  std::sort(deviations.begin(), deviations.end());
  result.mad = deviations[(deviations.size() - 1) / 2];
  return result;
}

capability_probe run_capability_probe() {
  capability_probe result;
  result.elapsed_ms = timed([&] {
    const Manifold open(make_open_sheet());
    const Manifold non_manifold(make_non_manifold_edge());
    result.open_status = status_name(open.Status());
    result.non_manifold_status = status_name(non_manifold.Status());
  });
  result.passed = result.open_status == "NotManifold" &&
                  result.non_manifold_status == "NotManifold";
  return result;
}

std::size_t parse_thread_budget(const char *text) {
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

bool is_manifest_measurement(std::string_view operation) {
  return operation == "surface_area" || operation == "signed_volume" ||
         operation == "area_and_volume";
}

bool is_manifest_operation(std::string_view operation) {
  return operation == "raycast_first_parallel_4096" || is_manifest_measurement(operation) ||
         operation == "subdivision_midpoint_refine2" ||
         operation == "convex_hull";
}

std::string required_environment(std::string_view name) {
  const char *value = std::getenv(std::string(name).c_str());
  if (value == nullptr || *value == '\0')
    throw std::runtime_error(std::string(name) + " is required for a manifest lane");
  return value;
}

bool is_lower_sha256(std::string_view value) {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](unsigned char character) {
           return std::isdigit(character) != 0 ||
                  (character >= 'a' && character <= 'f');
         });
}

std::uint64_t required_manifest_seed() {
  const std::string value = required_environment("BOOLCOMPUTE_MATRIX_SEED");
  if (value.empty() || value.front() == '-' || value.front() == '+')
    throw std::runtime_error("BOOLCOMPUTE_MATRIX_SEED must be an unsigned integer");
  std::size_t consumed = 0;
  const auto parsed = std::stoull(value, &consumed);
  if (consumed != value.size())
    throw std::runtime_error("BOOLCOMPUTE_MATRIX_SEED must be an unsigned integer");
  if (parsed != 0)
    throw std::runtime_error(
        "BOOLCOMPUTE_MATRIX_SEED differs from feature-workload-manifest seed 0");
  return parsed;
}

std::string manifest_contract_id(std::string_view operation) {
  if (operation == "raycast_first_parallel_4096")
    return "prepared-parallel-first-ray-hit-ordered-4096-v1";
  if (operation == "surface_area")
    return "triangle-surface-area-sum-f32-input-v1";
  if (operation == "signed_volume")
    return "oriented-signed-volume-sum-f32-input-v1";
  if (operation == "area_and_volume")
    return "surface-area-and-oriented-volume-f32-input-v1";
  if (operation == "subdivision_midpoint_refine2")
    return "midpoint-refine2-oriented-face-soup-v1";
  if (operation == "convex_hull")
    return "closed-convex-hull-oriented-face-soup-v1";
  throw std::runtime_error("operation has no manifest contract");
}

std::string manifest_output_hash_algorithm(std::string_view operation) {
  if (operation == "raycast_first_parallel_4096")
    return "fnv1a64-ordered-hit-distance-xyz-q1e-6-le-v1";
  if (operation == "convex_hull")
    return "fnv1a64-point-set-q1e-6-le-v1";
  if (operation == "subdivision_midpoint_refine2" || operation == "convex_hull")
    return "fnv1a64-oriented-face-soup-q1e-6-le-v1";
  return operation == "area_and_volume"
             ? "fnv1a64-scalar-pair-q1e-6-le-v1"
             : "fnv1a64-scalar-q1e-6-le-v1";
}

std::size_t manifest_output_count(std::string_view operation) {
  return operation == "area_and_volume" ? 2u : 1u;
}

std::string manifest_output_order(std::string_view operation) {
  if (operation == "raycast_first_parallel_4096") return "query-sidecar-order";
  if (operation == "convex_hull") return "canonical-point-bit-order";
  if (operation == "subdivision_midpoint_refine2" || operation == "convex_hull")
    return "canonical-oriented-face-order";
  return operation == "area_and_volume" ? "surface-area-then-signed-volume"
                                          : "single-scalar";
}

std::string manifest_timed_scope(std::string_view operation) {
  if (operation == "raycast_first_parallel_4096")
    return "Parallel 4096 native RayCast bounded segments on immutable prepared geometry; output allocation, segment conversion, all-hit allocation/sorting/destruction, first-hit selection and native xyz f32 writes are timed.";
  if (operation == "surface_area")
    return "Compute the triangle surface-area sum from identical f32 input positions and materialize one scalar.";
  if (operation == "signed_volume")
    return "Compute oriented signed volume from an identical clean, closed, consistently oriented f32 triangle mesh and materialize one scalar.";
  if (operation == "area_and_volume")
    return "Compute and materialize surface area followed by oriented signed volume from the same clean, closed, consistently oriented f32 triangle mesh.";
  if (operation == "subdivision_midpoint_refine2")
    return "Refine every indexed source triangle into four consistently oriented child triangles by retaining source vertices and inserting one shared arithmetic midpoint per source edge; materialize the CPU mesh.";
  if (operation == "convex_hull")
    return "Construct the closed outward 3D convex hull of every identical finite source vertex and materialize its indexed mesh; compare the exact triangulation-independent hull-vertex set.";
  return "one native operation on an immutable prepared source; result forced inside timing; certification and destruction outside timing";
}

std::vector<double> numeric_output(std::string_view operation,
                                   const certified_output &output) {
  if (operation == "area_and_volume") return {output.scalar0, output.scalar1};
  if (operation == "surface_area" || operation == "signed_volume")
    return {output.scalar0};
  return {};
}

std::vector<std::uint8_t> semantic_scalar_bytes(
    const std::vector<double> &values) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(8 + values.size() * 8);
  append_u64_le(bytes, values.size());
  for (const double value : values) {
    if (!std::isfinite(value))
      throw std::runtime_error("semantic scalar output contains a non-finite value");
    append_double_le(bytes, value);
  }
  return bytes;
}

std::vector<std::uint8_t> scalar_bcv1(const std::vector<double> &values) {
  std::vector<std::uint8_t> bytes{'B', 'C', 'V', '1'};
  append_u32_le(bytes, 4);
  append_u64_le(bytes, values.size());
  for (const double value : values) append_double_le(bytes, value);
  return bytes;
}

std::vector<std::uint8_t> face_soup_bcv1(
    const std::vector<std::uint8_t> &semantic, std::size_t face_count) {
  if (semantic.size() != 8 + face_count * 36)
    throw std::runtime_error("canonical face-soup payload has the wrong size");
  std::vector<std::uint8_t> bytes{'B', 'C', 'V', '1'};
  append_u32_le(bytes, 5);
  append_u64_le(bytes, face_count);
  bytes.insert(bytes.end(), semantic.begin() + 8, semantic.end());
  return bytes;
}

std::vector<std::uint8_t> point_set_bcv1(
    const std::vector<std::uint8_t> &semantic, std::size_t point_count) {
  if (semantic.size() != 8 + point_count * 12)
    throw std::runtime_error("canonical point-set payload has the wrong size");
  std::vector<std::uint8_t> bytes{'B', 'C', 'V', '1'};
  append_u32_le(bytes, 6);
  append_u64_le(bytes, point_count);
  bytes.insert(bytes.end(), semantic.begin() + 8, semantic.end());
  return bytes;
}

void write_binary_file(const std::filesystem::path &path,
                       const std::vector<std::uint8_t> &bytes) {
  if (const auto parent = path.parent_path(); !parent.empty())
    std::filesystem::create_directories(parent);
  std::ofstream output(path, std::ios::binary);
  if (!output) throw std::runtime_error("unable to create BCV1 output: " + path.string());
  output.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  if (!output) throw std::runtime_error("unable to write BCV1 output: " + path.string());
}

void write_numeric_output_samples(
    std::ostream &out, std::string_view operation,
    const std::vector<std::vector<double>> &samples) {
  out << '[';
  for (std::size_t sample = 0; sample < samples.size(); ++sample) {
    if (sample != 0) out << ',';
    if (operation == "area_and_volume") {
      out << '[';
      for (std::size_t value = 0; value < samples[sample].size(); ++value) {
        if (value != 0) out << ',';
        out << samples[sample][value];
      }
      out << ']';
    } else {
      if (samples[sample].size() != 1)
        throw std::runtime_error("scalar numeric sample has the wrong arity");
      out << samples[sample][0];
    }
  }
  out << ']';
}

void write_matrix_identity(
    std::ostream &out, std::string_view operation, std::string_view scale,
    std::string_view run_group_id, std::string_view manifest_sha256,
    std::uint64_t seed, const MeshGL &raw, std::string_view input_exact_sha256,
    std::string_view input_canonical_exact_sha256,
    std::string_view input_canonical_fnv, double input_scale,
    std::string_view output_canonical_fnv,
    std::string_view output_exact_sha256, std::size_t output_count,
    const ray_query_input *queries = nullptr) {
  const bool mesh_output = operation == "subdivision_midpoint_refine2" ||
                           operation == "convex_hull";
  out << "{\"protocol\":\"boolcompute-cross-library-equivalence-1\""
      << ",\"run_group_id\":\"" << json_escape(run_group_id)
      << "\",\"feature_id\":\""
      << (queries ? "spatial.mesh-query" : operation == "subdivision_midpoint_refine2"
              ? "subdivision.mesh-subdivision"
              : operation == "convex_hull" ? "convex.hull"
                                            : "analysis.measurements-normals")
      << "\""
      << ",\"case_id\":\"" << json_escape(std::string(operation) + "/" + std::string(scale))
      << "\",\"operation_id\":\"" << operation
      << "\",\"input_exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
      << ",\"input_exact_hash\":\"" << input_exact_sha256
      << "\",\"input_canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
      << ",\"input_canonical_exact_hash\":\"" << input_canonical_exact_sha256
      << "\",\"input_hash_algorithm\":\"fnv1a64-oriented-face-soup-q1e-6-le-v1\""
      << ",\"input_hash\":\"" << input_canonical_fnv
      << "\",\"input_scale_algorithm\":\"aabb-diagonal-f64-v1\""
      << ",\"input_scale\":" << input_scale
      << ",\"input_vertices\":" << raw.NumVert()
      << ",\"input_triangles\":" << raw.NumTri()
      ;
  if (queries) {
    out << ",\"query_hash_algorithm\":\"sha256-tag-count-payload-v1\""
        << ",\"query_hash\":\"" << queries->sha256
        << "\",\"query_evidence\":\"" << json_escape(queries->evidence) << '"';
  } else {
    out << ",\"query_hash_algorithm\":null,\"query_hash\":null,\"query_evidence\":null";
  }
  out << ",\"equivalence_contract\":\"" << manifest_contract_id(operation)
      << "\",\"exactness_class\":\""
      << (operation == "subdivision_midpoint_refine2"
              ? "topology-exact"
              : operation == "convex_hull" ? "exact-predicate"
                                            : "deterministic-numeric")
      << "\""
      << ",\"output_residency\":\"cpu\",\"residency_contract\":\"cpu-materialized-v1\""
      << ",\"output_hash_algorithm\":\"" << manifest_output_hash_algorithm(operation)
      << "\",\"output_hash\":\"" << output_canonical_fnv
      << "\",\"output_exact_hash_algorithm\":\""
      << (queries ? "sha256-ordered-hit-distance-xyz-f32-v1" : operation == "convex_hull"
              ? "sha256-point-set-exact-f32-v1"
              : mesh_output ? "sha256-oriented-face-soup-exact-f32-v1"
                            : "sha256-ordered-f64le-v1")
      << "\""
      << ",\"output_exact_hash\":\"" << output_exact_sha256
      << "\",\"output_count\":" << output_count
      << ",\"output_order\":\"" << manifest_output_order(operation)
      << "\",\"workload_manifest_sha256\":\"" << manifest_sha256
      << "\",\"seed\":" << seed
      << ",\"operations\":" << (queries ? 4096 : 1) << ",\"unique_operations\":false"
      << ",\"exact_result_cache_allowed\":false}";
}

std::string compiler_string() {
#if defined(_MSC_FULL_VER)
  return "MSVC " + std::to_string(_MSC_FULL_VER);
#elif defined(__clang__)
  return "Clang " __clang_version__;
#elif defined(__GNUC__)
  return "GCC " __VERSION__;
#else
  return "unknown C++ compiler";
#endif
}

void write_string_array(std::ostream &out,
                        const std::vector<std::string> &values) {
  out << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) out << ',';
    out << '"' << json_escape(values[index]) << '"';
  }
  out << ']';
}

void write_number_array(std::ostream &out, const std::vector<double> &values) {
  out << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) out << ',';
    out << values[index];
  }
  out << ']';
}

void write_distribution(std::ostream &out, const distribution &value,
                        std::size_t count) {
  out << "{\"n\":" << count << ",\"median\":" << value.median
      << ",\"p95\":" << value.p95 << ",\"p99\":" << value.p99
      << ",\"mad\":" << value.mad << ",\"min\":" << value.minimum
      << ",\"max\":" << value.maximum << '}';
}

void ensure_stable(std::string_view operation, const certified_output &expected,
                   const certified_output &actual) {
  if (!actual.passed)
    throw std::runtime_error("sample certification failed: " + actual.failure);
  if (is_manifest_measurement(operation)) {
    const auto values = numeric_output(operation, actual);
    if (values.size() != manifest_output_count(operation) ||
        !std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::runtime_error("numeric operation output changed shape");
    return;
  }
  if ((operation == "raycast_first_parallel_4096" && actual.exact_digest != expected.exact_digest) ||
      actual.canonical_digest != expected.canonical_digest ||
      actual.components != expected.components ||
      actual.contours != expected.contours ||
      actual.contour_vertices != expected.contour_vertices ||
      actual.vertices != expected.vertices ||
      actual.triangles != expected.triangles ||
      actual.invalid_values != expected.invalid_values)
    throw std::runtime_error("operation output changed across samples");
}

}  // namespace

int main(int argc, char **argv) try {
  std::filesystem::path query_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) != "--queries") continue;
    if (!query_path.empty() || i + 1 >= argc ||
        std::string_view(argv[i+1]).starts_with("--"))
      throw std::runtime_error("missing or duplicate --queries value");
    query_path = argv[i+1];
    for (int j = i; j + 2 < argc; ++j) argv[j] = argv[j+2];
    argc -= 2;
    --i;
  }
  const auto sampling = boolcompute_bench::parse_sampling_options(argc, argv);
  if (argc < 5 || argc > 6) {
    std::cerr << "usage: manifold_nonboolean_adapter OPERATION SCALE "
                 "INPUT.obj THREAD_BUDGET [OUTPUT.bcv|-] [--queries PATH] [--samples N] [--warmup N]\n";
    return 2;
  }

  const std::string operation = argv[1];
  const std::string scale = argv[2];
  const auto input_path =
      std::filesystem::absolute(std::filesystem::path(argv[3]));
  const std::size_t thread_budget = parse_thread_budget(argv[4]);
  const equivalence_contract equivalence = contract_for(operation);
  const bool manifest_lane = is_manifest_operation(operation);
  const bool manifest_measurement = is_manifest_measurement(operation);
  const bool ray_lane = operation == "raycast_first_parallel_4096";
  if (ray_lane == query_path.empty())
    throw std::runtime_error("--queries is required only for the ray lane");
  ray_query_input ray_queries;
  double query_input_ms = 0;
  if (ray_lane) {
    query_input_ms = timed([&] { ray_queries = load_ray_queries(query_path); });
    ray_queries.evidence = required_environment("BOOLCOMPUTE_MATRIX_QUERY_EVIDENCE");
    const std::filesystem::path evidence(ray_queries.evidence);
    if (evidence.is_absolute() || evidence.has_root_name() || evidence.has_root_directory())
      throw std::runtime_error("query evidence must be repository-relative");
    for (const auto &part : evidence)
      if (part == "." || part == "..")
        throw std::runtime_error("query evidence must be normalized repository-relative");
  }
  const bool has_output_path = argc == 6 && std::string_view(argv[5]) != "-";
  if (!manifest_lane && has_output_path)
    throw std::runtime_error(
        "BCV1 export is currently supported only for manifest lanes");
  std::string workload_manifest_sha256;
  std::string run_group_id;
  std::uint64_t manifest_seed = 0;
  if (manifest_lane) {
    workload_manifest_sha256 = required_environment(
        "BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256");
    if (!is_lower_sha256(workload_manifest_sha256))
      throw std::runtime_error(
          "BOOLCOMPUTE_MATRIX_WORKLOAD_MANIFEST_SHA256 must be 64 lowercase hex digits");
    run_group_id = required_environment("BOOLCOMPUTE_MATRIX_RUN_GROUP_ID");
    manifest_seed = required_manifest_seed();
  }

  oneapi::tbb::global_control thread_limit(
      oneapi::tbb::global_control::max_allowed_parallelism, thread_budget);

  MeshGL raw;
  const double input_import_ms = timed([&] { raw = read_triangle_obj(input_path); });

  Manifold source;
  Manifold two_shell_source;
  MeshGL two_shell_raw;
  double input_preparation_ms = 0.0;
  if (operation == "components_two_shells") {
    input_preparation_ms = timed([&] {
      two_shell_raw = make_two_shells(raw);
      two_shell_source = Manifold(two_shell_raw);
      if (two_shell_source.Status() != Manifold::Error::NoError)
        throw std::runtime_error("prepared source was rejected by Manifold");
    });
  } else {
    input_preparation_ms = timed([&] {
      source = ray_lane ? import_exact_ray_source(raw) : Manifold(raw);
      if (source.Status() != Manifold::Error::NoError)
        throw std::runtime_error("prepared source was rejected by Manifold");
    });
  }

  const MeshGL &effective_raw =
      operation == "components_two_shells" ? two_shell_raw : raw;
  const Manifold &effective_source =
      operation == "components_two_shells" ? two_shell_source : source;

  bool input_passed = false;
  std::size_t input_degenerate_triangles = 0;
  double input_surface_area = 0.0;
  double input_volume = 0.0;
  std::string input_exact_digest;
  std::string input_canonical_digest;
  std::string input_exact_sha256;
  std::string input_canonical_exact_sha256;
  double input_scale = 0.0;
  const double input_audit_ms = timed([&] {
    input_degenerate_triangles = effective_source.NumDegenerateTris();
    input_surface_area = effective_source.SurfaceArea();
    input_volume = effective_source.Volume();
    input_exact_digest = exact_mesh_digest(effective_raw);
    input_canonical_digest = canonical_mesh_digest(effective_raw);
    if (manifest_lane) {
      input_exact_sha256 = exact_input_sha256(effective_raw);
      input_canonical_exact_sha256 =
          canonical_exact_input_sha256(effective_raw);
      input_scale = input_aabb_diagonal(effective_raw);
    }
    input_passed = effective_source.Status() == Manifold::Error::NoError &&
                   input_degenerate_triangles == 0 &&
                   std::isfinite(input_surface_area) && input_surface_area > 0.0 &&
                   std::isfinite(input_volume) && input_volume > 0.0;
  });
  if (!input_passed)
    throw std::runtime_error("input topology/quality gate failed");

  const capability_probe capability = run_capability_probe();

  operation_output first_output;
  const double one_shot_ms = timed([&] {
    first_output = run_operation(operation, source, two_shell_source, ray_lane ? &ray_queries : nullptr);
  });
  certified_output expected;
  double validation_ms = timed([&] {
    expected = certify_operation(operation, source, first_output);
  });
  if (!expected.passed)
    throw std::runtime_error("one-shot certification failed: " + expected.failure);
  std::vector<std::uint8_t> ray_semantic;
  if (ray_lane) ray_semantic = ray_semantic_bytes(first_output.ray_hits);
  std::vector<std::uint8_t> manifest_mesh_semantic;
  if (manifest_lane && !manifest_measurement && !ray_lane) {
    const auto output_mesh = first_output.mesh.GetMeshGL();
    manifest_mesh_semantic = operation == "convex_hull"
                                 ? canonical_exact_point_set_bytes(output_mesh)
                                 : canonical_exact_face_soup_bytes(output_mesh);
  }
  std::vector<std::vector<double>> numeric_output_samples;
  if (manifest_measurement)
    numeric_output_samples.push_back(numeric_output(operation, expected));
  // Certification retains only hashes and scalar evidence. Release the cold
  // result before warm sampling so high-resolution mesh outputs do not create
  // an artificial resident-memory advantage or penalty.
  first_output = operation_output{};

  const std::size_t untimed_warmup_count =
      sampling.warmups_or(manifest_lane ? 1 : 0);
  for (std::size_t sample = 0; sample < untimed_warmup_count; ++sample) {
    operation_output warmup_output =
        run_operation(operation, source, two_shell_source, ray_lane ? &ray_queries : nullptr);
    certified_output warmup_certified;
    validation_ms += timed([&] {
      warmup_certified = certify_operation(operation, source, warmup_output);
      ensure_stable(operation, expected, warmup_certified);
    });
  }

  std::vector<double> warm_samples_ms;
  warm_samples_ms.reserve(sampling.samples);
  for (std::size_t sample = 0; sample < sampling.samples; ++sample) {
    operation_output output;
    warm_samples_ms.push_back(timed([&] {
      output = run_operation(operation, source, two_shell_source, ray_lane ? &ray_queries : nullptr);
    }));
    certified_output certified;
    validation_ms += timed([&] {
      certified = certify_operation(operation, source, output);
      ensure_stable(operation, expected, certified);
    });
    if (manifest_measurement)
      numeric_output_samples.push_back(numeric_output(operation, certified));
  }

  if (manifest_measurement &&
      numeric_output_samples.size() != sampling.samples + 1)
    throw std::runtime_error(
        "manifest measurement numeric sample count differs from requested count");

  const distribution warm = summarize(warm_samples_ms);
  const distribution cold{one_shot_ms, one_shot_ms, one_shot_ms, 0.0,
                          one_shot_ms, one_shot_ms};
  const bool publication_metadata_complete =
      std::string(MANIFOLD_BENCH_ADAPTER_REVISION) != "unreported" &&
      std::string(MANIFOLD_BENCH_REVISION) == k_expected_revision;
  const bool valid = input_passed && capability.passed && expected.passed &&
                     std::string(MANIFOLD_BENCH_REVISION) == k_expected_revision;
  std::vector<std::uint8_t> validation_sidecar;
  std::string validation_sidecar_sha256;
  std::string output_exact_sha256;
  double validation_output_export_ms = 0.0;
  if (manifest_lane) {
    if (ray_lane) {
      output_exact_sha256 = sha256_hex(ray_semantic);
      validation_sidecar = {'B', 'C', 'V', '1'};
      append_u32_le(validation_sidecar, 7);
      validation_sidecar.insert(validation_sidecar.end(), ray_semantic.begin(), ray_semantic.end());
    } else if (manifest_measurement) {
      const auto expected_numeric = numeric_output(operation, expected);
      output_exact_sha256 = sha256_hex(semantic_scalar_bytes(expected_numeric));
      validation_sidecar = scalar_bcv1(expected_numeric);
    } else {
      output_exact_sha256 = sha256_hex(manifest_mesh_semantic);
      validation_sidecar = operation == "convex_hull"
                               ? point_set_bcv1(manifest_mesh_semantic,
                                                expected.vertices)
                               : face_soup_bcv1(manifest_mesh_semantic,
                                                expected.triangles);
    }
    validation_sidecar_sha256 = sha256_hex(validation_sidecar);
    if (has_output_path) {
      const auto output_path =
          std::filesystem::absolute(std::filesystem::path(argv[5]));
      validation_output_export_ms = timed(
          [&] { write_binary_file(output_path, validation_sidecar); });
    }
  }

  // Seventeen decimal digits preserve the exact f64 input scale and semantic
  // scalar samples when JSON is round-tripped by the matrix assembler.
  std::cout << std::fixed << std::setprecision(17);
  std::cout << "{\"schema\":\"boolcompute-competitor-adapter-row-1\""
            << ",\"library\":{\"name\":\"Manifold\",\"version\":\""
            << json_escape(MANIFOLD_BENCH_VERSION_LABEL)
            << "\",\"revision\":\"" << MANIFOLD_BENCH_REVISION << "\"}"
            << ",\"license\":{\"spdx\":\"Apache-2.0\",\"dependency\":\"external\"}"
            << ",\"adapter\":{\"name\":\"manifold-nonboolean\",\"revision\":\""
            << json_escape(MANIFOLD_BENCH_ADAPTER_REVISION) << "\"}"
            << ",\"build\":{\"compiler\":\"" << json_escape(compiler_string())
            << "\",\"configuration\":\""
            << json_escape(MANIFOLD_BENCH_BUILD_CONFIGURATION)
            << "\",\"flags\":\"" << json_escape(MANIFOLD_BENCH_BUILD_FLAGS)
            << "\",\"thread_budget\":" << thread_budget
            << ",\"publication_metadata_complete\":"
            << (publication_metadata_complete ? "true" : "false") << '}'
            << ",\"matrix_engine\":{\"id\":\"manifold-3.5.1-reported-master-cpu\""
            << ",\"library\":\"Manifold\",\"version\":\""
            << json_escape(MANIFOLD_BENCH_VERSION_LABEL)
            << "\",\"commit\":\"" << MANIFOLD_BENCH_REVISION
            << "\",\"adapter_commit\":\""
            << json_escape(MANIFOLD_BENCH_ADAPTER_REVISION)
            << "\",\"device\":\"cpu\",\"build_flags\":[\""
            << json_escape(MANIFOLD_BENCH_BUILD_FLAGS) << "\"],\"threads\":"
            << thread_budget << '}'
            << ",\"matrix_feature_id\":\"" << json_escape(equivalence.feature_id)
            << "\",\"matrix_case_id\":\"" << json_escape(operation + "/" + scale)
            << "\"";
  if (manifest_lane) {
    std::cout << ",\"matrix_identity\":";
    write_matrix_identity(
        std::cout, operation, scale, run_group_id, workload_manifest_sha256,
        manifest_seed, effective_raw, input_exact_sha256,
        input_canonical_exact_sha256, input_canonical_digest, input_scale,
        expected.canonical_digest, output_exact_sha256,
        ray_lane ? 4096 : manifest_measurement ? manifest_output_count(operation)
        : operation == "convex_hull" ? expected.vertices
                                     : expected.triangles, ray_lane ? &ray_queries : nullptr);
    std::cout << ",\"input_validation\":{\"exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
              << ",\"exact_hash\":\"" << input_exact_sha256
              << "\",\"canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
              << ",\"canonical_exact_hash\":\""
              << input_canonical_exact_sha256
              << "\",\"scale_algorithm\":\"aabb-diagonal-f64-v1\""
              << ",\"scale\":" << input_scale
              << ",\"scale_bits\":\"" << f64_bits_hex(input_scale)
              << "\"}";
  }
  std::cout << ",\"lane\":{\"operation_id\":\"" << json_escape(operation)
            << "\",\"case_id\":\"" << json_escape(operation + "/" + scale)
            << "\",\"execution\":\"native Manifold CPU API\""
            << ",\"equivalence_level\":\"" << json_escape(equivalence.level);
  if (manifest_lane) {
    std::cout << "\",\"canonical_operation_id\":\"" << operation
              << "\",\"equivalence_contract_id\":\""
              << manifest_contract_id(operation)
              << "\",\"output_hash_algorithm\":\""
              << manifest_output_hash_algorithm(operation)
              << "\",\"output_exact_hash_algorithm\":\""
              << (ray_lane ? "sha256-ordered-hit-distance-xyz-f32-v1" : manifest_measurement
                      ? "sha256-ordered-f64le-v1"
                      : operation == "convex_hull"
                            ? "sha256-point-set-exact-f32-v1"
                            : "sha256-oriented-face-soup-exact-f32-v1");
  }
  std::cout << "\",\"contract\":\"" << json_escape(equivalence.contract)
            << "\",\"limitations\":";
  write_string_array(std::cout, equivalence.limitations);
  std::cout << '}'
            << ",\"fixture\":{\"scale\":\"" << json_escape(scale)
            << "\",\"source_id\":\"deformed-sphere/" << json_escape(scale)
            << (operation == "components_two_shells" ? "/two-translated-shells" : "")
            << "\",\"vertices\":" << effective_raw.NumVert()
            << ",\"triangles\":" << effective_raw.NumTri()
            << ",\"closed_manifold\":true"
            << ",\"degenerate_triangles\":" << input_degenerate_triangles
            << ",\"surface_area\":" << input_surface_area
            << ",\"volume\":" << input_volume
            << ",\"exact_digest_fnv1a64\":\"" << input_exact_digest
            << "\",\"canonical_digest_fnv1a64\":\""
            << input_canonical_digest << "\"";
  if (manifest_lane) {
    std::cout << ",\"exact_hash_algorithm\":\"sha256-indexed-f32le-u32le-v1\""
              << ",\"exact_sha256\":\"" << input_exact_sha256
              << "\",\"canonical_exact_hash_algorithm\":\"sha256-oriented-face-soup-exact-f32-v1\""
              << ",\"canonical_exact_sha256\":\""
              << input_canonical_exact_sha256 << "\"";
  }
  std::cout << '}'
            << ",\"timing\":{\"clock\":\"steady_clock\""
            << ",\"timed_scope\":\""
            << json_escape(manifest_lane
                               ? manifest_timed_scope(operation)
                               : "one native operation on an immutable prepared source; result forced inside timing; certification and destruction outside timing")
            << "\""
            << ",\"query_input_ms\":" << query_input_ms
            << ",\"input_import_ms\":" << input_import_ms
            << ",\"input_preparation_ms\":" << input_preparation_ms
            << ",\"input_audit_ms\":" << input_audit_ms
            << ",\"one_shot_ms\":" << one_shot_ms
            << ",\"untimed_warmup_count\":" << untimed_warmup_count
            << ",\"warm_sample_count\":" << sampling.samples
            << ",\"warm_samples_ms\":";
  write_number_array(std::cout, warm_samples_ms);
  std::cout << ",\"median_ms\":" << warm.median
            << ",\"p95_ms\":" << warm.p95
            << ",\"p99_ms\":" << warm.p99
            << ",\"mad_ms\":" << warm.mad
            << ",\"operation_validation_ms\":" << validation_ms
            << ",\"validation_output_export_ms\":"
            << validation_output_export_ms
            << ",\"capability_probe_ms\":" << capability.elapsed_ms << '}'
            << ",\"execution\":{\"serialized\":true,\"benchmark_processes\":1,\"benchmark_agents\":1}";
  if (manifest_lane) {
    std::cout << ",\"sidecars\":{";
    if (ray_lane)
      std::cout << "\"query_input\":{\"format\":\"raw-ordered-origin-direction-max-f32le-v1\",\"count\":4096,"
                << "\"hash_algorithm\":\"sha256-tag-count-payload-v1\",\"sha256\":\""
                << ray_queries.sha256 << "\",\"file_bytes_hash_algorithm\":\"sha256-file-bytes\","
                << "\"file_bytes_sha256\":\"" << ray_queries.file_sha256
                << "\",\"payload_algorithm\":\"ordered-origin-direction-max-f32le-v1\"},";
    std::cout << "\"validation_output\":{\"format\":\"BCV1\""
              << ",\"kind\":"
              << (ray_lane ? 7 : manifest_measurement ? 4 : operation == "convex_hull" ? 6 : 5)
              << ",\"record_count\":"
              << (ray_lane ? 4096 : manifest_measurement ? manifest_output_count(operation)
                  : operation == "convex_hull" ? expected.vertices
                                               : expected.triangles)
              << ",\"payload_algorithm\":\""
              << (ray_lane ? "ordered-hit-flag-u32le-distance-xyz-f32le-v1" : manifest_measurement
                      ? "ordered-f64le-v1"
                      : operation == "convex_hull"
                            ? "unsigned-u32-sorted-deduplicated-xyz-f32le-v1"
                            : "oriented-cyclic-min-unsigned-u32-sorted-face-soup-xyz-f32le-v1")
              << "\""
              << ",\"file_hash_algorithm\":\"sha256-file-bytes\""
              << ",\"file_sha256\":\"" << validation_sidecar_sha256
              << "\",\"semantic_hash_algorithm\":\""
              << (ray_lane ? "sha256-ordered-hit-distance-xyz-f32-v1" : manifest_measurement
                      ? "sha256-ordered-f64le-v1"
                      : operation == "convex_hull"
                            ? "sha256-point-set-exact-f32-v1"
                            : "sha256-oriented-face-soup-exact-f32-v1")
              << "\""
              << ",\"semantic_sha256\":\"" << output_exact_sha256
              << "\",\"exported\":" << (has_output_path ? "true" : "false")
              << "}}";
  }
  std::cout << ",\"validation\":{\"canonical_quantum\":"
            << k_canonical_quantum
            << ",\"canonicalization\":\""
            << json_escape(expected.canonicalization)
            << "\",\"exact_digest_fnv1a64\":\"" << expected.exact_digest
            << "\",\"canonical_digest_fnv1a64\":\""
            << expected.canonical_digest
            << "\",\"output_vertices\":" << expected.vertices
            << ",\"output_triangles\":" << expected.triangles
            << ",\"output_components\":" << expected.components
            << ",\"output_contours\":" << expected.contours
            << ",\"output_contour_vertices\":" << expected.contour_vertices
            << ",\"output_properties\":" << expected.properties
            << ",\"output_degenerate_triangles\":"
            << expected.degenerate_triangles
            << ",\"invalid_values\":" << expected.invalid_values
            << ",\"maximum_unit_error\":" << expected.maximum_unit_error
            << ",\"surface_area\":" << expected.surface_area
            << ",\"volume\":" << expected.volume
            << ",\"scalar0\":" << expected.scalar0
            << ",\"scalar1\":" << expected.scalar1;
  if (manifest_lane) {
    std::cout << ",\"semantic_output_hash_algorithm\":\""
              << (ray_lane ? "sha256-ordered-hit-distance-xyz-f32-v1" : manifest_measurement
                      ? "sha256-ordered-f64le-v1"
                      : operation == "convex_hull"
                            ? "sha256-point-set-exact-f32-v1"
                            : "sha256-oriented-face-soup-exact-f32-v1")
              << "\""
              << ",\"semantic_output_sha256\":\"" << output_exact_sha256
              << "\",\"exact_output_sha256\":\"" << output_exact_sha256 << "\"";
    if (manifest_measurement) {
      std::cout << ",\"numeric_output\":";
      write_number_array(std::cout, numeric_output(operation, expected));
      std::cout << ",\"numeric_output_samples\":";
      write_numeric_output_samples(std::cout, operation, numeric_output_samples);
    }
  }
  std::cout << ",\"capability_probe\":{\"open_status\":\""
            << json_escape(capability.open_status)
            << "\",\"non_manifold_status\":\""
            << json_escape(capability.non_manifold_status)
            << "\",\"passed\":" << (capability.passed ? "true" : "false")
            << "},\"input_passed\":" << (input_passed ? "true" : "false")
            << ",\"operation_passed\":" << (expected.passed ? "true" : "false")
            << ",\"passed\":" << (valid ? "true" : "false") << '}'
            << ",\"matrix_lane\":{\"id\":\"manifold/"
            << json_escape(operation + "/" + scale)
            << "\",\"engine_id\":\"manifold-3.5.1-reported-master-cpu\""
            << ",\"role\":\"manifold\",\"status\":\""
            << (valid ? "measured-valid" : "measured-invalid")
            << "\",\"reason\":\""
            << (valid
                    ? (publication_metadata_complete
                           ? "Adapter validation passed; cross-library canonical equivalence is pending."
                           : "Validation passed, but the adapter revision is unreported.")
                    : "Input, operation, or open/non-manifold capability validation failed.")
            << "\",\"publishable\":false,\"device\":\"cpu\""
            << ",\"cpu_assisted\":false,\"exactness_class\":\""
            << json_escape(equivalence.exactness)
            << "\",\"output_residency\":\"cpu\""
            << ",\"observations\":{\"input_import_ms\":[" << input_import_ms
            << "],\"input_preparation_ms\":[" << input_preparation_ms
            << "],\"one_shot_ms\":[" << one_shot_ms
            << "],\"warm_operation_ms\":";
  write_number_array(std::cout, warm_samples_ms);
  std::cout << "},\"summaries\":{\"one_shot_ms\":";
  write_distribution(std::cout, cold, 1);
  std::cout << ",\"warm_operation_ms\":";
  write_distribution(std::cout, warm, warm_samples_ms.size());
  std::cout << "},\"cache\":{\"immutable_input_hits\":0,\"exact_result_hits\":0}"
            << ",\"validation\":{\"passed\":" << (valid ? "true" : "false")
            << ",\"samples_checked\":"
            << (sampling.samples + 1 + untimed_warmup_count)
            << ",\"canonical_output_hash\":\"" << expected.canonical_digest
            << "\",\"exact_output_hash\":\""
            << (manifest_lane ? output_exact_sha256 : expected.exact_digest)
            << "\"";
  if (manifest_lane) {
    std::cout << ",\"exact_output_hash_algorithm\":\""
              << (ray_lane ? "sha256-ordered-hit-distance-xyz-f32-v1" : manifest_measurement
                      ? "sha256-ordered-f64le-v1"
                      : operation == "convex_hull"
                            ? "sha256-point-set-exact-f32-v1"
                            : "sha256-oriented-face-soup-exact-f32-v1")
              << "\""
              << ",\"exact_output_sha256\":\"" << output_exact_sha256
              << "\",\"validation_output_format\":\"BCV1\""
              << ",\"validation_output_kind\":\""
              << (ray_lane ? "ray-first-hit-certificate" : manifest_measurement
                      ? "scalars"
                      : operation == "convex_hull" ? "canonical-point-set"
                                                   : "canonical-face-soup")
              << "\""
              << ",\"validation_output_records\":"
              << (ray_lane ? 4096 : manifest_measurement ? manifest_output_count(operation)
                  : operation == "convex_hull" ? expected.vertices
                                               : expected.triangles)
              << ",\"validation_output_sha256\":\""
              << validation_sidecar_sha256 << "\"";
    if (manifest_measurement) {
      std::cout << ",\"numeric_output\":";
      write_number_array(std::cout, numeric_output(operation, expected));
      std::cout << ",\"numeric_output_samples\":";
      write_numeric_output_samples(std::cout, operation, numeric_output_samples);
    }
    std::cout << ",\"matrix_identity\":";
    write_matrix_identity(
        std::cout, operation, scale, run_group_id, workload_manifest_sha256,
        manifest_seed, effective_raw, input_exact_sha256,
        input_canonical_exact_sha256, input_canonical_digest, input_scale,
        expected.canonical_digest, output_exact_sha256,
        ray_lane ? 4096 : manifest_measurement ? manifest_output_count(operation)
        : operation == "convex_hull" ? expected.vertices
                                     : expected.triangles, ray_lane ? &ray_queries : nullptr);
  }
  std::cout
            << ",\"equivalence_level\":\"" << json_escape(equivalence.level)
            << "\",\"equivalence_contract\":\""
            << json_escape(manifest_lane ? manifest_contract_id(operation)
                                                : equivalence.contract)
            << "\",\"limitations\":";
  write_string_array(std::cout, equivalence.limitations);
  std::cout << ",\"failure\":"
            << (valid ? "null" : "\"Internal Manifold adapter validation failed.\"")
            << "}}}\n";
  return valid ? 0 : 4;
} catch (const std::exception &error) {
  std::cerr << "manifold_nonboolean_adapter: " << error.what() << '\n';
  return 1;
}
