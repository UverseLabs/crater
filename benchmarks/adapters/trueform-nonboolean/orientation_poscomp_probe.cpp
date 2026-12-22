// Correctness-only OFI1 producer for pinned Trueform 0.9.17.
//
// Genuine native mutation path:
//   make_manifold_edge_connected_component_labels
//   -> split_into_components(..., return_source_ids)
//   -> ensure_positive_orientation(component, true) for every component.
//
// The adapter never computes a sign to choose a flip and never reverses a face.
// It only validates and decodes the native component output back to source IDs.
// Attribute/material channels are owned source-ID sidecars, not a claim that
// Trueform processes those channels. This producer does not measure performance.
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/core/point.hpp>
#include <trueform/core/signed_volume.hpp>
#include <trueform/core/views/mapped_range.hpp>
#include <trueform/geometry/ensure_positive_orientation.hpp>
#include <trueform/reindex/split_into_components.hpp>
#include <trueform/topology/make_manifold_edge_connected_component_labels.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#ifndef TF_BENCH_TRUEFORM_REVISION
#define TF_BENCH_TRUEFORM_REVISION "unreported"
#endif
#ifndef TF_BENCH_ADAPTER_REVISION
#define TF_BENCH_ADAPTER_REVISION "unreported"
#endif
#ifndef TF_BENCH_BUILD_CONFIGURATION
#define TF_BENCH_BUILD_CONFIGURATION "unreported"
#endif
#ifndef TF_BENCH_BUILD_FLAGS
#define TF_BENCH_BUILD_FLAGS "unreported"
#endif

namespace {
using Point = std::array<float, 3>;
using Face = std::array<std::uint32_t, 3>;
using NativeMesh = tf::polygons_buffer<int, float, 3, 3>;

std::uint32_t bits(float value) {
  std::uint32_t result;
  static_assert(sizeof(result) == sizeof(value));
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

// This exact checked 1024-bit integer and the admission code below are copied
// from the accepted MeshLib OFI1 producer. They only admit the domain; their
// computed volume signs never enter the Trueform orientation decision.
class Integer {
  static constexpr std::size_t limbs = 32;
  std::array<std::uint32_t, limbs> magnitude_{};
  bool negative_ = false;

  bool zero() const {
    return std::all_of(magnitude_.begin(), magnitude_.end(),
                       [](std::uint32_t value) { return value == 0; });
  }
  void normalize() { if (zero()) negative_ = false; }
  std::size_t used() const {
    std::size_t count = limbs;
    while (count != 0 && magnitude_[count - 1] == 0) --count;
    return count;
  }
  static int compare_magnitude(const Integer& left, const Integer& right) {
    for (std::size_t i = limbs; i-- != 0;) {
      if (left.magnitude_[i] < right.magnitude_[i]) return -1;
      if (left.magnitude_[i] > right.magnitude_[i]) return 1;
    }
    return 0;
  }
  static Integer subtract_magnitude(const Integer& left, const Integer& right) {
    Integer result;
    std::uint64_t borrow = 0;
    for (std::size_t i = 0; i < limbs; ++i) {
      const std::uint64_t a = left.magnitude_[i];
      const std::uint64_t b = std::uint64_t(right.magnitude_[i]) + borrow;
      if (a < b) {
        result.magnitude_[i] = std::uint32_t((std::uint64_t(1) << 32) + a - b);
        borrow = 1;
      } else {
        result.magnitude_[i] = std::uint32_t(a - b);
        borrow = 0;
      }
    }
    if (borrow) throw std::logic_error("exact admission integer subtraction invariant");
    return result;
  }

 public:
  Integer(std::uint32_t value = 0) { magnitude_[0] = value; }
  friend bool operator==(const Integer& left, const Integer& right) {
    return left.negative_ == right.negative_ && left.magnitude_ == right.magnitude_;
  }
  friend bool operator!=(const Integer& left, const Integer& right) {
    return !(left == right);
  }
  friend Integer operator-(Integer value) {
    if (!value.zero()) value.negative_ = !value.negative_;
    return value;
  }
  friend Integer operator+(const Integer& left, const Integer& right) {
    if (left.negative_ != right.negative_) {
      const int order = compare_magnitude(left, right);
      if (order == 0) return Integer();
      Integer result = order > 0 ? subtract_magnitude(left, right)
                                 : subtract_magnitude(right, left);
      result.negative_ = order > 0 ? left.negative_ : right.negative_;
      result.normalize();
      return result;
    }
    Integer result;
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < limbs; ++i) {
      const std::uint64_t sum = std::uint64_t(left.magnitude_[i])
          + std::uint64_t(right.magnitude_[i]) + carry;
      result.magnitude_[i] = std::uint32_t(sum);
      carry = sum >> 32;
    }
    if (carry) throw std::overflow_error("exact admission integer addition overflow");
    result.negative_ = left.negative_;
    result.normalize();
    return result;
  }
  friend Integer operator-(const Integer& left, const Integer& right) {
    return left + (-right);
  }
  friend Integer operator*(const Integer& left, const Integer& right) {
    std::array<std::uint32_t, limbs * 2> wide{};
    const auto left_used = left.used(), right_used = right.used();
    for (std::size_t i = 0; i < left_used; ++i) {
      std::uint64_t carry = 0;
      for (std::size_t j = 0; j < right_used; ++j) {
        const std::uint64_t sum = std::uint64_t(left.magnitude_[i])
            * std::uint64_t(right.magnitude_[j]) + wide[i + j] + carry;
        wide[i + j] = std::uint32_t(sum);
        carry = sum >> 32;
      }
      std::size_t position = i + right_used;
      while (carry) {
        if (position >= wide.size())
          throw std::overflow_error("exact admission full product overflow");
        const std::uint64_t sum = std::uint64_t(wide[position]) + carry;
        wide[position++] = std::uint32_t(sum);
        carry = sum >> 32;
      }
    }
    for (std::size_t i = limbs; i < wide.size(); ++i)
      if (wide[i] != 0) throw std::overflow_error("exact admission integer product overflow");
    Integer result;
    std::copy_n(wide.begin(), limbs, result.magnitude_.begin());
    result.negative_ = left.negative_ != right.negative_;
    result.normalize();
    return result;
  }
  Integer& operator+=(const Integer& right) { *this = *this + right; return *this; }
  Integer& operator<<=(unsigned shift) {
    if (zero() || shift == 0) return *this;
    if (shift >= limbs * 32)
      throw std::overflow_error("exact admission integer shift overflow");
    const auto words = std::size_t(shift / 32);
    const auto bit_count = shift % 32;
    std::array<std::uint32_t, limbs> shifted{};
    for (std::size_t i = 0; i < limbs; ++i) {
      if (magnitude_[i] == 0) continue;
      const auto destination = i + words;
      if (destination >= limbs)
        throw std::overflow_error("exact admission integer shift overflow");
      const std::uint64_t value = std::uint64_t(magnitude_[i]) << bit_count;
      shifted[destination] |= std::uint32_t(value);
      const auto high = std::uint32_t(value >> 32);
      if (high != 0) {
        if (destination + 1 >= limbs)
          throw std::overflow_error("exact admission integer shift overflow");
        shifted[destination + 1] |= high;
      }
    }
    magnitude_ = shifted;
    return *this;
  }
};
using ExactPoint = std::array<Integer, 3>;

struct OutOfContract : std::runtime_error { using std::runtime_error::runtime_error; };
struct NotEquivalent : std::runtime_error { using std::runtime_error::runtime_error; };
void admit(bool condition, std::string_view detail) {
  if (!condition) throw OutOfContract(std::string(detail));
}
void retained(bool condition, std::string_view detail) {
  if (!condition) throw NotEquivalent(std::string(detail));
}
void require(bool condition, std::string_view detail) {
  if (!condition) throw std::runtime_error(std::string(detail));
}

struct Reader {
  std::vector<std::uint8_t> bytes;
  std::size_t offset = 0;
  explicit Reader(const char* path) {
    const auto size = std::filesystem::file_size(path);
    require(size >= 16 && size <= 16 * 1024 * 1024, "OFI1 size outside bounds");
    bytes.resize(static_cast<std::size_t>(size));
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream.read(reinterpret_cast<char*>(bytes.data()),
                              static_cast<std::streamsize>(size))) &&
                stream.peek() == std::char_traits<char>::eof(),
            "OFI1 changed or failed while reading");
    require(word() == 0x3149464fu, "not OFI1");
  }
  std::uint32_t word() {
    require(offset <= bytes.size() && bytes.size() - offset >= 4, "truncated OFI1");
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) value |= std::uint32_t(bytes[offset++]) << (8 * i);
    return value;
  }
  float number() {
    const auto raw = word();
    float value;
    std::memcpy(&value, &raw, sizeof(value));
    require(std::isfinite(value), "nonfinite OFI1 coordinate or attribute");
    return value;
  }
  template <std::size_t Width> auto channel(std::size_t count) {
    std::vector<std::array<float, Width>> values(count);
    for (auto& row : values) for (auto& value : row) value = number();
    return values;
  }
};

struct Fixture {
  std::vector<Point> points;
  std::vector<Face> faces;
  std::optional<std::vector<std::array<float, 3>>> normals;
  std::optional<std::vector<std::array<float, 4>>> tangents;
  std::optional<std::vector<std::array<float, 2>>> uv;
  std::optional<std::vector<std::array<float, 4>>> colors;
  std::optional<std::vector<std::uint32_t>> materials;
};

Fixture read_fixture(const char* path) {
  Reader read(path);
  const auto vertices = read.word(), faces = read.word(), mask = read.word();
  require(vertices >= 1 && vertices <= 50'000 && faces >= 1 && faces <= 100'000
              && mask <= 31, "OFI1 resource or header bounds");
  const std::uint64_t channel_width = ((mask & 1) ? 3ull : 0ull)
      + ((mask & 2) ? 4ull : 0ull) + ((mask & 4) ? 2ull : 0ull)
      + ((mask & 8) ? 4ull : 0ull);
  const std::uint64_t expected_size = 16ull + 4ull *
      (3ull * vertices + 3ull * faces + channel_width * vertices
       + ((mask & 16) ? std::uint64_t(faces) : 0ull));
  require(expected_size == read.bytes.size(), "OFI1 truncated or trailing layout");
  Fixture source;
  source.points = read.channel<3>(vertices);
  source.faces.resize(faces);
  for (auto& face : source.faces) for (auto& id : face) {
    id = read.word();
    require(id < vertices, "OFI1 face index outside source vertices");
  }
  if (mask & 1) source.normals = read.channel<3>(vertices);
  if (mask & 2) source.tangents = read.channel<4>(vertices);
  if (mask & 4) source.uv = read.channel<2>(vertices);
  if (mask & 8) source.colors = read.channel<4>(vertices);
  if (mask & 16) {
    source.materials.emplace(faces);
    for (auto& material : *source.materials) material = read.word();
  }
  require(read.offset == read.bytes.size(), "OFI1 unread trailing bytes");
  return source;
}

Integer integer_units(float coordinate) {
  const auto raw = bits(coordinate);
  const auto exponent = (raw >> 23) & 255u;
  const auto mantissa = raw & 0x7fffffu;
  Integer value = exponent == 0 ? mantissa : (mantissa | 0x800000u);
  if (exponent != 0) value <<= exponent - 1;
  if (raw >> 31) value = -value;
  return value;
}

bool nonzero_area(const ExactPoint& a, const ExactPoint& b, const ExactPoint& c) {
  const ExactPoint u{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
  const ExactPoint v{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
  return u[1] * v[2] != u[2] * v[1] || u[2] * v[0] != u[0] * v[2]
      || u[0] * v[1] != u[1] * v[0];
}

struct Domain {
  std::vector<std::vector<std::uint32_t>> components;
  std::vector<std::uint32_t> face_component;
};

Domain admit_domain(const Fixture& source) {
  struct Use { std::uint32_t face; int direction; };
  using Edge = std::pair<std::uint32_t, std::uint32_t>;
  std::map<Edge, std::vector<Use>> edges;
  std::set<Face> unique_faces;
  std::vector<std::vector<std::uint32_t>> neighbors(source.faces.size());
  std::vector<std::vector<Edge>> vertex_links(source.points.size());
  std::vector<ExactPoint> exact;
  exact.reserve(source.points.size());
  for (const auto& point : source.points)
    exact.push_back({integer_units(point[0]), integer_units(point[1]), integer_units(point[2])});

  for (std::size_t id = 0; id < source.faces.size(); ++id) {
    const auto& face = source.faces[id];
    admit(face[0] != face[1] && face[1] != face[2] && face[2] != face[0],
          "repeated-index triangle at source face=" + std::to_string(id));
    auto members = face;
    std::sort(members.begin(), members.end());
    admit(unique_faces.insert(members).second,
          "duplicate source face=" + std::to_string(id));
    admit(nonzero_area(exact[face[0]], exact[face[1]], exact[face[2]]),
          "exactly degenerate triangle at source face=" + std::to_string(id));
    for (int corner = 0; corner < 3; ++corner) {
      const auto from = face[corner], to = face[(corner + 1) % 3];
      edges[std::minmax(from, to)].push_back({std::uint32_t(id), from < to ? 1 : -1});
      vertex_links[from].push_back(std::minmax(to, face[(corner + 2) % 3]));
    }
  }
  for (const auto& entry : edges) {
    const auto& edge = entry.first;
    const auto& uses = entry.second;
    admit(uses.size() == 2,
          "open/nonmanifold indexed edge=" + std::to_string(edge.first) + ","
              + std::to_string(edge.second));
    admit(uses[0].direction + uses[1].direction == 0,
          "mixed winding at indexed edge=" + std::to_string(edge.first) + ","
              + std::to_string(edge.second));
    neighbors[uses[0].face].push_back(uses[1].face);
    neighbors[uses[1].face].push_back(uses[0].face);
  }
  for (std::size_t vertex = 0; vertex < vertex_links.size(); ++vertex) {
    const auto& link_edges = vertex_links[vertex];
    admit(!link_edges.empty(), "isolated source vertex=" + std::to_string(vertex));
    std::map<std::uint32_t, std::vector<std::uint32_t>> link;
    std::set<Edge> distinct;
    for (const auto& edge : link_edges) {
      admit(distinct.insert(edge).second,
            "repeated link edge at source vertex=" + std::to_string(vertex));
      link[edge.first].push_back(edge.second);
      link[edge.second].push_back(edge.first);
    }
    admit(link.size() >= 3, "short vertex link at source vertex=" + std::to_string(vertex));
    for (const auto& item : link)
      admit(item.second.size() == 2,
            "vertex link is not a cycle at source vertex=" + std::to_string(vertex));
    std::set<std::uint32_t> visited;
    std::vector<std::uint32_t> queue{link.begin()->first};
    visited.insert(queue[0]);
    for (std::size_t cursor = 0; cursor < queue.size(); ++cursor)
      for (const auto adjacent : link.at(queue[cursor]))
        if (visited.insert(adjacent).second) queue.push_back(adjacent);
    admit(visited.size() == link.size(),
          "disconnected vertex link at source vertex=" + std::to_string(vertex));
  }

  Domain domain;
  domain.face_component.assign(source.faces.size(), UINT32_MAX);
  for (std::size_t first = 0; first < source.faces.size(); ++first) {
    if (domain.face_component[first] != UINT32_MAX) continue;
    const auto component = std::uint32_t(domain.components.size());
    std::vector<std::uint32_t> members{std::uint32_t(first)};
    domain.face_component[first] = component;
    for (std::size_t cursor = 0; cursor < members.size(); ++cursor) {
      for (const auto neighbor : neighbors[members[cursor]]) {
        if (domain.face_component[neighbor] != UINT32_MAX) continue;
        domain.face_component[neighbor] = component;
        members.push_back(neighbor);
      }
    }
    std::sort(members.begin(), members.end());
    Integer six_volume = 0;
    for (const auto face_id : members) {
      const auto& f = source.faces[face_id];
      const auto& a = exact[f[0]];
      const auto& b = exact[f[1]];
      const auto& c = exact[f[2]];
      six_volume += a[0] * (b[1] * c[2] - b[2] * c[1])
                  + a[1] * (b[2] * c[0] - b[0] * c[2])
                  + a[2] * (b[0] * c[1] - b[1] * c[0]);
    }
    admit(six_volume != 0, "exactly zero-volume closed component");
    // Deliberately do not retain or use this exact sign below.
    domain.components.push_back(std::move(members));
  }
  std::vector<std::uint32_t> vertex_component(source.points.size(), UINT32_MAX);
  for (std::size_t id = 0; id < source.faces.size(); ++id) {
    for (const auto vertex : source.faces[id]) {
      auto& owner = vertex_component[vertex];
      admit(owner == UINT32_MAX || owner == domain.face_component[id],
            "separate components share an indexed vertex");
      owner = domain.face_component[id];
    }
  }
  return domain;
}

NativeMesh import_native(const Fixture& source) {
  NativeMesh mesh;
  mesh.points_buffer().reserve(source.points.size());
  for (const auto& point : source.points)
    mesh.points_buffer().emplace_back(point[0], point[1], point[2]);
  mesh.faces_buffer().reserve(source.faces.size());
  for (const auto& face : source.faces)
    mesh.faces_buffer().emplace_back(int(face[0]), int(face[1]), int(face[2]));

  retained(mesh.points().size() == source.points.size(),
           "native import changed source vertex count");
  retained(mesh.faces().size() == source.faces.size(),
           "native import changed source face count");
  return mesh;
}

struct NativeComponent {
  std::vector<std::uint32_t> source_triangles;
  double signed_volume_before = 0;
  double signed_volume_after = 0;
  bool flipped = false;
};
struct OwnedResult {
  Fixture mesh;
  std::vector<NativeComponent> components;
};

// Derive the split mesh's local vertex IDs exclusively from native returned
// source-face IDs plus the native pre-mutation face arrays. This is decoding,
// not an orientation decision. Coordinate matching would be ambiguous when two
// distinct indexed vertices happen to share identical coordinate bits.
template <typename SourceIds>
std::vector<std::uint32_t> local_to_source_vertex(
    const NativeMesh& component, const SourceIds& source_ids, const Fixture& source) {
  retained(component.faces().size() == source_ids.size(),
           "native split source-face map length differs");
  std::vector<std::uint32_t> local_to_global(component.points().size(), UINT32_MAX);
  for (std::size_t local_face_id = 0; local_face_id < component.faces().size(); ++local_face_id) {
    const auto source_id = std::uint32_t(source_ids[local_face_id]);
    retained(source_id < source.faces.size(), "native split returned foreign source face ID");
    const auto& native_face = component.faces()[local_face_id];
    const auto& source_face = source.faces[source_id];
    for (int corner = 0; corner < 3; ++corner) {
      const int local = native_face[corner];
      const auto global = source_face[corner];
      retained(local >= 0 && std::size_t(local) < local_to_global.size(),
               "native split returned foreign local vertex ID");
      retained(global < source.points.size(),
               "native split source face contains foreign vertex ID");
      auto& mapped_global = local_to_global[std::size_t(local)];
      retained(mapped_global == UINT32_MAX || mapped_global == global,
               "native split local vertex has inconsistent source identity");
      mapped_global = global;
    }
  }
  for (const auto global : local_to_global)
    retained(global != UINT32_MAX, "native split retained an unmapped local vertex");
  return local_to_global;
}

// Fresh-owned timed core. The immutable source is the only input: no admitted
// component partition, sign, mapping, imported mesh or prior result enters it.
// All owned output geometry, sidecars and native records are materialized here.
OwnedResult compute_native(const Fixture& source) {
  auto mesh = import_native(source);

  const auto labels = tf::make_manifold_edge_connected_component_labels(mesh.polygons());
  retained(labels.labels.size() == source.faces.size(),
           "native component-label array length differs");

  // This native splitter owns component meshes and returns original face IDs.
  // No adapter-computed component mask is fed into the orientation operation.
  auto split = tf::split_into_components(mesh.polygons(), labels, tf::return_source_ids);
  auto& component_meshes = std::get<0>(split);
  auto& component_labels = std::get<1>(split);
  auto& component_source_ids = std::get<2>(split);
  retained(component_labels.size() == component_meshes.size()
               && component_source_ids.size() == component_meshes.size(),
           "native split component counts differ");

  Fixture output{std::vector<Point>(source.points.size()),
                 std::vector<Face>(source.faces.size()), source.normals,
                 source.tangents, source.uv, source.colors, source.materials};
  std::vector<bool> output_vertex_seen(source.points.size(), false);
  std::vector<bool> output_face_seen(source.faces.size(), false);
  std::vector<NativeComponent> records;
  records.reserve(component_meshes.size());

  for (std::size_t native_component = 0;
       native_component < component_meshes.size(); ++native_component) {
    auto& component = component_meshes[native_component];
    const auto& source_ids = component_source_ids[native_component];
    retained(component.faces().size() == source_ids.size() && source_ids.size() != 0,
             "native split emitted an empty/misaligned component");

    std::vector<std::uint32_t> members;
    members.reserve(source_ids.size());
    for (const auto value : source_ids) {
      const auto source_id = std::uint32_t(value);
      retained(source_id < source.faces.size(), "native split returned foreign source face ID");
      retained(members.empty() || members.back() < source_id,
               "native split source face IDs are not strictly ordered");
      members.push_back(source_id);
    }
    const auto local_to_global = local_to_source_vertex(component, source_ids, source);

    // signed_volume has no accumulator-type template: it uses the polygon
    // coordinate type. This native lazy view promotes each stored f32 point to
    // f64 without replacing or mutating the owning f32 point buffer. The native
    // Trueform operation therefore owns the sign decision and f64 reduction,
    // while output identity remains auditable against actual f32 storage.
    auto points_f64 = tf::make_mapped_range(component.points(), [](const auto& point) {
      return tf::make_point(double(point[0]), double(point[1]), double(point[2]));
    });
    auto polygons_f64 = tf::make_polygons(component.faces(), points_f64);
    const double before = tf::signed_volume(polygons_f64);
    retained(std::isfinite(before) && before != 0.0,
             "native pre-orientation component volume is zero/nonfinite");

    // This is the only orientation mutation. `true` is required because the
    // admitted contract is already consistent and the old mixed-winding native
    // path is a separate known-failing capability probe.
    tf::ensure_positive_orientation(polygons_f64, true);

    const double after = tf::signed_volume(polygons_f64);
    retained(std::isfinite(after) && after > 0.0,
             "native orientation did not produce positive component volume");

    std::optional<bool> component_flipped;
    for (std::size_t local_face_id = 0; local_face_id < component.faces().size(); ++local_face_id) {
      const auto source_id = std::uint32_t(source_ids[local_face_id]);
      retained(!output_face_seen[source_id], "native split duplicated a source face ID");
      output_face_seen[source_id] = true;
      const auto& native_face = component.faces()[local_face_id];
      Face face{};
      for (int corner = 0; corner < 3; ++corner) {
        const int local = native_face[corner];
        retained(local >= 0 && std::size_t(local) < local_to_global.size(),
                 "native output returned foreign local vertex ID");
        face[corner] = local_to_global[std::size_t(local)];
      }
      auto members_actual = face;
      auto members_expected = source.faces[source_id];
      std::sort(members_actual.begin(), members_actual.end());
      std::sort(members_expected.begin(), members_expected.end());
      retained(members_actual == members_expected,
               "native output changed source face membership");
      const auto first = std::find(face.begin(), face.end(), source.faces[source_id][0]);
      retained(first != face.end(), "native output lost source first corner");
      std::rotate(face.begin(), first, face.end()); // cyclic rotation only
      const Face reversed{source.faces[source_id][0], source.faces[source_id][2],
                          source.faces[source_id][1]};
      retained(face == source.faces[source_id] || face == reversed,
               "native output is neither source nor reversed source winding");
      const bool face_flipped = face == reversed;
      retained(!component_flipped || *component_flipped == face_flipped,
               "native orientation flipped only part of a component");
      component_flipped = face_flipped;
      output.faces[source_id] = face;
    }
    // Emit actual post-operation native coordinates. Admitted components have
    // disjoint indexed vertices and no isolated vertices, so every global ID
    // must be populated exactly once. The operation is orientation-only; any
    // bit change, including loss of signed zero, is a native non-equivalence.
    for (std::size_t local = 0; local < local_to_global.size(); ++local) {
      const auto global = local_to_global[local];
      retained(global < source.points.size() && !output_vertex_seen[global],
               "native output duplicated/invalid source vertex identity");
      const Point actual{component.points()[local][0], component.points()[local][1],
                         component.points()[local][2]};
      output.points[global] = actual;
      output_vertex_seen[global] = true;
    }
    records.push_back({std::move(members), before, after, *component_flipped});
  }

  retained(std::all_of(output_vertex_seen.begin(), output_vertex_seen.end(),
                       [](bool seen) { return seen; }),
           "native output omitted a source vertex");
  retained(std::all_of(output_face_seen.begin(), output_face_seen.end(),
                       [](bool seen) { return seen; }),
           "native output omitted a source face");
  std::sort(records.begin(), records.end(), [](const auto& left, const auto& right) {
    return left.source_triangles.front() < right.source_triangles.front();
  });
  return {std::move(output), std::move(records)};
}

template <std::size_t Width>
bool same_channel_bits(const std::vector<std::array<float, Width>>& left,
                       const std::vector<std::array<float, Width>>& right) {
  if (left.size() != right.size()) return false;
  for (std::size_t row = 0; row < left.size(); ++row)
    for (std::size_t axis = 0; axis < Width; ++axis)
      if (bits(left[row][axis]) != bits(right[row][axis])) return false;
  return true;
}
template <std::size_t Width>
bool same_optional_channel_bits(
    const std::optional<std::vector<std::array<float, Width>>>& left,
    const std::optional<std::vector<std::array<float, Width>>>& right) {
  return left.has_value() == right.has_value()
      && (!left || same_channel_bits(*left, *right));
}
bool same_sidecars(const Fixture& left, const Fixture& right) {
  return same_optional_channel_bits(left.normals, right.normals)
      && same_optional_channel_bits(left.tangents, right.tangents)
      && same_optional_channel_bits(left.uv, right.uv)
      && same_optional_channel_bits(left.colors, right.colors)
      && left.materials == right.materials;
}

// External audit only: call after the timer stops. No field from Domain enters
// compute_native. The independent JS oracle remains authoritative for cold
// exact geometry, source signs and native diagnostic tolerance.
void audit_owned_result(const Fixture& source, const Domain& domain,
                        const OwnedResult& output) {
  require(same_channel_bits(source.points, output.mesh.points),
          "timed output changed source vertex IDs/bits");
  require(same_sidecars(source, output.mesh),
          "timed output changed channel presence, payload bits or materials");
  require(output.mesh.faces.size() == source.faces.size(),
          "timed output changed face count");
  require(output.components.size() == domain.components.size(),
          "timed native component count differs from independent source domain");
  for (std::size_t i = 0; i < domain.components.size(); ++i) {
    const auto& native = output.components[i];
    require(native.source_triangles == domain.components[i],
            "timed native component source-face IDs differ from independent domain");
    require(std::isfinite(native.signed_volume_before)
                && native.signed_volume_before != 0.0
                && std::isfinite(native.signed_volume_after)
                && native.signed_volume_after > 0.0
                && native.flipped == (native.signed_volume_before < 0.0),
            "timed native component volume/flip record is invalid");
  }
  for (std::size_t id = 0; id < source.faces.size(); ++id) {
    const auto component = domain.face_component[id];
    require(component < output.components.size(), "external component index invalid");
    auto expected = source.faces[id];
    if (output.components[component].flipped) std::swap(expected[1], expected[2]);
    require(output.mesh.faces[id] == expected,
            "timed output changed face ID/membership or disagrees with actual native flip");
  }
}

OwnedResult compute_fixture(const Fixture& source) {
  const auto domain = admit_domain(source);
  auto output = compute_native(source);
  audit_owned_result(source, domain, output);
  return output;
}

void quoted(const std::string& value) {
  static constexpr char hex[] = "0123456789abcdef";
  std::cout << '"';
  for (const unsigned char c : value) {
    if (c == '"' || c == '\\') std::cout << '\\' << char(c);
    else if (c >= 32 && c < 127) std::cout << char(c);
    else std::cout << "\\u00" << hex[c >> 4] << hex[c & 15];
  }
  std::cout << '"';
}
template <typename T> void ids(const T& values) {
  std::cout << '[';
  bool first = true;
  for (const auto value : values) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << value;
  }
  std::cout << ']';
}
template <std::size_t Width> void channel(
    const std::vector<std::array<float, Width>>& values) {
  std::cout << '[';
  bool first = true;
  for (const auto& value : values) {
    if (!first) std::cout << ',';
    first = false;
    std::array<std::uint32_t, Width> raw{};
    for (std::size_t axis = 0; axis < Width; ++axis) raw[axis] = bits(value[axis]);
    ids(raw);
  }
  std::cout << ']';
}
template <std::size_t Width> void optional_channel(
    const std::optional<std::vector<std::array<float, Width>>>& values) {
  if (values) channel(*values); else std::cout << "null";
}
void emit_mesh(const Fixture& mesh) {
  std::cout << "{\"vertices\":";
  channel(mesh.points);
  std::cout << ",\"triangles\":[";
  for (std::size_t id = 0; id < mesh.faces.size(); ++id) {
    if (id) std::cout << ',';
    ids(mesh.faces[id]);
  }
  std::cout << "],\"attributes\":{\"normals\":";
  optional_channel(mesh.normals);
  std::cout << ",\"tangents\":";
  optional_channel(mesh.tangents);
  std::cout << ",\"tex_coords_0\":";
  optional_channel(mesh.uv);
  std::cout << ",\"colors_0\":";
  optional_channel(mesh.colors);
  std::cout << "},\"materials\":";
  if (mesh.materials) ids(*mesh.materials); else std::cout << "null";
  std::cout << '}';
}
void envelope_start(const char* status) {
  std::cout << "{\"schema\":\"photonmesh-orientation-poscomp-output-1\","
               "\"library\":\"trueform\",\"status\":";
  quoted(status);
  std::cout << ",\"timed\":false,\"source_state\":";
  quoted(TF_BENCH_ADAPTER_REVISION);
  std::cout << ",\"library_revision\":";
  quoted(TF_BENCH_TRUEFORM_REVISION);
  std::cout << ",\"build_configuration\":";
  quoted(TF_BENCH_BUILD_CONFIGURATION);
}
void emit_result(const OwnedResult& result) {
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  envelope_start("ok");
  std::cout << ",\"mesh\":";
  emit_mesh(result.mesh);
  std::cout << ",\"report\":null,\"native_components\":[";
  for (std::size_t id = 0; id < result.components.size(); ++id) {
    if (id) std::cout << ',';
    const auto& component = result.components[id];
    std::cout << "{\"source_triangles\":";
    ids(component.source_triangles);
    std::cout << ",\"signed_volume_before\":" << component.signed_volume_before
              << ",\"signed_volume_after\":" << component.signed_volume_after
              << ",\"flipped\":" << (component.flipped ? "true" : "false") << '}';
  }
  std::cout << "],\"message\":null}\n";
}
void emit_failure(const char* status, const std::string& message) {
  envelope_start(status);
  std::cout << ",\"mesh\":null,\"report\":null,\"native_components\":null,\"message\":";
  quoted(message);
  std::cout << "}\n";
}
} // namespace

#ifndef TRUEFORM_ORIENTATION_POSCOMP_SCREEN
int main(int argc, char** argv) {
  try {
    require(argc == 2, "usage: trueform_orientation_poscomp_probe INPUT.ofi");
    const auto source = read_fixture(argv[1]);
    const auto result = compute_fixture(source);
    emit_result(result);
    return 0;
  } catch (const OutOfContract& error) {
    emit_failure("out-of-contract", error.what());
    return 0;
  } catch (const NotEquivalent& error) {
    emit_failure("not-equivalent", error.what());
    return 0;
  } catch (const std::exception& error) {
    emit_failure("error", error.what());
    return 1;
  } catch (...) {
    emit_failure("error", "unknown native runtime failure");
    return 1;
  }
}
#endif
