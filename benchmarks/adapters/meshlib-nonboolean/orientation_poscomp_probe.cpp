// Correctness-only OFI1 producer for independently positive closed components.
// Native path: fromTriangles -> getAllComponents(PerEdge) -> volume ->
// getIncidentEdges -> flipOrientation(complete component). No timing or caches.
// Attribute/material channels are owned source-ID sidecars, not a claim about
// native attribute processing. Embedding/self-intersection is externally audited.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRMeshPart.h>
#include <MRMesh/MRRegionBoundary.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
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
#include <utility>
#include <vector>

namespace {
using Point = std::array<float, 3>;
using Face = std::array<std::uint32_t, 3>;

// Checked signed-magnitude integer used only for exact admission predicates.
// Finite f32 coordinates in units 2^-149 have magnitude <2^277. Differences
// are <2^278; a triangle cross-product component is <2^557. One unanchored
// signed-volume determinant is <2^834, and at most 100000 faces makes every
// partial sum <2^851. All fit in 1024 bits, including cancellation-heavy input.
// Overflow is nevertheless checked and throws a runtime error (exit 1); no
// wrapped/truncated value can silently alter an admission decision.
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
    // Caller established |left| >= |right|.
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
  // Values entering through this constructor are unsigned words or literal 0.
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
    // Full-width scratch makes truncation checking independent of input signs
    // and limb lengths. Each u64 sum is at most (2^32-1)^2 + 2(2^32-1),
    // exactly 2^64-1, so the schoolbook multiply has no u64 overflow.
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
    const auto bits = shift % 32;
    std::array<std::uint32_t, limbs> shifted{};
    for (std::size_t i = 0; i < limbs; ++i) {
      if (magnitude_[i] == 0) continue;
      const auto destination = i + words;
      if (destination >= limbs)
        throw std::overflow_error("exact admission integer shift overflow");
      const std::uint64_t value = std::uint64_t(magnitude_[i]) << bits;
      // Adjacent source limbs contribute disjoint bit ranges, so OR is exact.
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
    const auto value = std::bit_cast<float>(word());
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
  // Check the complete layout BEFORE allocating any decoded source array.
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

// Exact integer units 2^-149 for finite stored f32s, including subnormals.
// Zero signs are deliberately irrelevant to predicates; stored bits remain intact.
Integer integer_units(float coordinate) {
  const auto bits = std::bit_cast<std::uint32_t>(coordinate);
  const auto exponent = (bits >> 23) & 255u;
  const auto mantissa = bits & 0x7fffffu;
  Integer value = exponent == 0 ? mantissa : (mantissa | 0x800000u);
  if (exponent != 0) value <<= exponent - 1;
  if (bits >> 31) value = -value;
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
  for (const auto& [edge, uses] : edges) {
    admit(uses.size() == 2,
          "open/nonmanifold indexed edge=" + std::to_string(edge.first) + ","
              + std::to_string(edge.second));
    admit(uses[0].direction + uses[1].direction == 0,
          "mixed winding at indexed edge=" + std::to_string(edge.first) + ","
              + std::to_string(edge.second));
    neighbors[uses[0].face].push_back(uses[1].face);
    neighbors[uses[1].face].push_back(uses[0].face);
  }
  // An edge-manifold shell can still have a pinched vertex. Each vertex link
  // must form exactly one simple cycle; disconnected fans are out of contract.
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
    for (const auto& [neighbor, incident] : link) {
      (void)neighbor;
      admit(incident.size() == 2,
            "vertex link is not a cycle at source vertex=" + std::to_string(vertex));
    }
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
    // The exact sign is deliberately NOT retained or used to choose a flip.
    // Orientation below uses the actual native mesh.volume result each time.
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

struct Geometry { std::vector<Point> points; std::vector<Face> faces; };

Geometry read_retained_geometry(const MR::Mesh& mesh, const Fixture& source,
                                bool require_source_winding, bool certify_bits = true) {
  retained(mesh.points.size() == source.points.size()
               && mesh.topology.numValidVerts() == int(source.points.size()),
           "native changed stored/valid vertex count");
  retained(mesh.topology.numValidFaces() == int(source.faces.size()),
           "native changed valid face count");
  Geometry output;
  output.points.reserve(source.points.size());
  for (std::size_t id = 0; id < source.points.size(); ++id) {
    const auto& native = mesh.points[MR::VertId(int(id))];
    const Point actual{native.x, native.y, native.z};
    if (certify_bits) {
      for (int axis = 0; axis < 3; ++axis) {
        if (std::bit_cast<std::uint32_t>(actual[axis]) !=
            std::bit_cast<std::uint32_t>(source.points[id][axis]))
          throw NotEquivalent("native changed source position bits at vertex=" + std::to_string(id));
      }
    }
    output.points.push_back(actual);
  }
  output.faces.reserve(source.faces.size());
  for (std::size_t id = 0; id < source.faces.size(); ++id) {
    const auto face_id = MR::FaceId(int(id));
    if (!mesh.topology.hasFace(face_id))
      throw NotEquivalent("native omitted face ID=" + std::to_string(id));
    const auto tri = mesh.topology.getTriVerts(face_id);
    Face face{std::uint32_t(int(tri[0])), std::uint32_t(int(tri[1])), std::uint32_t(int(tri[2]))};
    if (certify_bits) {
      auto members = face, expected_members = source.faces[id];
      std::sort(members.begin(), members.end());
      std::sort(expected_members.begin(), expected_members.end());
      if (members != expected_members)
        throw NotEquivalent("native changed source face membership at ID=" + std::to_string(id));
    }
    const auto first = std::find(face.begin(), face.end(), source.faces[id][0]);
    retained(first != face.end(), "native lost source first triangle corner");
    std::rotate(face.begin(), first, face.end()); // rotation only; never reverse
    if (require_source_winding)
      retained(face == source.faces[id], "native import changed consistent source winding");
    output.faces.push_back(face);
  }
  return output;
}

MR::Mesh import_native(const Fixture& source, bool certify_import = true) {
  MR::VertCoords points;
  points.resize(source.points.size());
  for (std::size_t id = 0; id < source.points.size(); ++id) {
    const auto& p = source.points[id];
    points[MR::VertId(int(id))] = {p[0], p[1], p[2]};
  }
  MR::Triangulation faces;
  faces.reserve(source.faces.size());
  for (const auto& face : source.faces)
    faces.push_back({MR::VertId(int(face[0])), MR::VertId(int(face[1])), MR::VertId(int(face[2]))});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), faces, settings);
  if (skipped != 0)
    throw NotEquivalent("native import skipped faces=" + std::to_string(skipped));
  retained(mesh.points.size() == source.points.size()
               && mesh.topology.numValidVerts() == int(source.points.size())
               && mesh.topology.numValidFaces() == int(source.faces.size()),
           "native import changed source vertex/face counts");
  if (certify_import) (void)read_retained_geometry(mesh, source, true);
  return mesh;
}

struct NativeComponent {
  std::vector<std::uint32_t> source_triangles;
  double signed_volume_before;
  double signed_volume_after;
  bool flipped;
};
struct OwnedResult { Fixture mesh; std::vector<NativeComponent> components; };

// The optional external domain enables the correctness producer's complete
// before-mutation import/component audits. The timing caller passes no domain:
// it must admit the immutable input beforehand and audit actual output after
// stopping its clock. Native construction, components and signs are always
// recomputed here; no cached graph, orientation or source sign enters this core.
OwnedResult compute_native(const Fixture& source, const Domain* domain = nullptr) {
  auto mesh = import_native(source, domain != nullptr);
  const auto components = MR::MeshComponents::getAllComponents(
      MR::MeshPart(mesh), MR::MeshComponents::FaceIncidence::PerEdge);
  if (domain)
    retained(components.size() == domain->components.size(),
             "native component count differs from source indexed incidence");
  std::vector<bool> seen(domain ? domain->components.size() : 0, false);
  std::vector<NativeComponent> records;
  records.reserve(components.size());
  for (const auto& component : components) {
    std::vector<std::uint32_t> members;
    for (const auto face : component) {
      retained(int(face) >= 0 && std::size_t(int(face)) < source.faces.size(),
               "native component contains foreign face ID");
      members.push_back(std::uint32_t(int(face)));
    }
    // Pinned MRBitSet.h SetBitIteratorT uses find_first(), then find_next(id).
    // TypedBitSet forwards find_next to findSetBitAfter_(id + 1); the latter
    // scans ascending blocks with countr_zero (MRBitSet.cpp). Face IDs above
    // are therefore already strictly increasing, without an adapter sort.
    retained(!members.empty(), "native produced empty component");
    if (domain) {
      const auto source_component = domain->face_component[members[0]];
      retained(source_component < domain->components.size()
                   && !seen[source_component]
                   && members == domain->components[source_component],
               "native changed component source face membership");
      seen[source_component] = true;
    }
    const double before = mesh.volume(&component);
    require(std::isfinite(before) && before != 0.0,
            "native component volume is zero/nonfinite");
    const bool flipped = before < 0.0;
    if (flipped) {
      const auto edges = MR::getIncidentEdges(mesh.topology, component);
      require(members.size() % 2 == 0 && edges.count() == members.size() * 3 / 2,
              "native selective flip mask has an incorrect closed-component edge count");
      for (const auto undirected : edges) {
        const MR::EdgeId edge(undirected);
        const auto left = mesh.topology.left(edge), right = mesh.topology.right(edge);
        require(left && right && component.test(left) && component.test(right),
                "native selective flip mask crosses or omits a closed component");
      }
      // Cardinality + internal incidence on the matched vertex-disjoint closed
      // component establishes the full-mask precondition of this native API.
      mesh.topology.flipOrientation(&edges);
    }
    const double after = mesh.volume(&component);
    require(std::isfinite(after) && after > 0.0,
            "native orientation did not produce positive component volume");
    records.push_back({std::move(members), before, after, flipped});
  }
  if (domain)
    retained(std::all_of(seen.begin(), seen.end(), [](bool present) { return present; }),
             "native traversal omitted a source component");
  std::sort(records.begin(), records.end(), [](const auto& left, const auto& right) {
    return left.source_triangles[0] < right.source_triangles[0];
  });
  auto geometry = read_retained_geometry(mesh, source, false, domain != nullptr);
  // Sidecar copies and actual native geometry readout are owned result work.
  // The correctness path verifies identity before mutation; the timing screen
  // verifies every actual owned source identity after stopping the clock.
  Fixture output{std::move(geometry.points), std::move(geometry.faces), source.normals,
                 source.tangents, source.uv, source.colors, source.materials};
  return {std::move(output), std::move(records)};
}

OwnedResult compute_fixture(const Fixture& source) {
  // Preserve the correctness CLI's full domain/import/component preflight.
  const auto domain = admit_domain(source);
  return compute_native(source, &domain);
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
template <std::size_t Width> void channel(const std::vector<std::array<float, Width>>& values) {
  std::cout << '[';
  bool first = true;
  for (const auto& value : values) {
    if (!first) std::cout << ',';
    first = false;
    std::array<std::uint32_t, Width> bits;
    for (std::size_t axis = 0; axis < Width; ++axis)
      bits[axis] = std::bit_cast<std::uint32_t>(value[axis]);
    ids(bits);
  }
  std::cout << ']';
}
template <std::size_t Width>
void optional_channel(const std::optional<std::vector<std::array<float, Width>>>& values) {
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
               "\"library\":\"meshlib\",\"status\":";
  quoted(status);
  std::cout << ",\"timed\":false,\"source_state\":";
  quoted(MESHLIB_BENCH_ADAPTER_REVISION);
  std::cout << ",\"library_revision\":";
  quoted(MESHLIB_BENCH_REVISION);
  std::cout << ",\"build_configuration\":";
  quoted(MESHLIB_BENCH_BUILD_CONFIGURATION);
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

#if !defined(PHOTONMESH_ORIENTATION_INTEGER_SELF_TEST) && !defined(PHOTONMESH_ORIENTATION_POSCOMP_SCREEN)
int main(int argc, char** argv) {
  try {
    require(argc == 2, "usage: meshlib_orientation_poscomp_probe INPUT.ofi");
    const auto fixture = read_fixture(argv[1]);
    const auto result = compute_fixture(fixture);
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

#elif defined(PHOTONMESH_ORIENTATION_INTEGER_SELF_TEST)
// Separate root-built test executable. It exercises integer/admission code only
// and never invokes a native mesh mutation. No tests run in the OFI1 producer.
int main() {
  std::size_t checks = 0;
  try {
    const auto check = [&](bool condition, const char* label) {
      require(condition, std::string("integer self-test: ") + label);
      ++checks;
    };
    const auto power = [](unsigned exponent) {
      Integer value(1);
      value <<= exponent;
      return value;
    };
    const auto from_i64 = [](std::int64_t value) {
      const auto magnitude = value < 0 ? std::uint64_t(-(value + 1)) + 1
                                       : std::uint64_t(value);
      Integer high(std::uint32_t(magnitude >> 32));
      high <<= 32;
      Integer result = high + Integer(std::uint32_t(magnitude));
      return value < 0 ? -result : result;
    };
    const auto overflow = [&](auto operation, const char* label) {
      bool caught = false;
      try { operation(); } catch (const std::overflow_error&) { caught = true; }
      check(caught, label);
    };
    const auto rejected = [&](const Fixture& source, const char* label) {
      bool caught = false;
      try { (void)admit_domain(source); } catch (const OutOfContract&) { caught = true; }
      check(caught, label);
    };
    const auto point = [](Point value) {
      return ExactPoint{integer_units(value[0]), integer_units(value[1]), integer_units(value[2])};
    };
    const auto tetra = [](float scale) {
      Fixture source;
      source.points = {{-0.0f, 0, 0}, {scale, 0, 0}, {0, scale, 0}, {0, 0, scale}};
      source.faces = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
      return source;
    };

    const float tiny = std::bit_cast<float>(std::uint32_t(1));
    const float maximum = std::bit_cast<float>(std::uint32_t(0x7f7fffff));
    check(integer_units(+0.0f) == Integer(0), "+zero");
    check(integer_units(-0.0f) == Integer(0), "-zero");
    check(-Integer(0) == Integer(0), "negative integer zero normalization");
    check(integer_units(tiny) == Integer(1), "minimum subnormal units");
    check(integer_units(-tiny) == -Integer(1), "negative minimum subnormal units");
    check(integer_units(std::bit_cast<float>(std::uint32_t(0x007fffff))) == power(23) - 1,
          "largest subnormal units");
    check(integer_units(std::bit_cast<float>(std::uint32_t(0x00800000))) == power(23),
          "minimum normal units");
    check(integer_units(0.5f) == power(148), "one-half units");
    check(integer_units(1.0f) == power(149), "one units");
    check(integer_units(-2.0f) == -power(150), "negative two units");
    auto largest_units = power(24) - 1;
    largest_units <<= 253;
    check(integer_units(maximum) == largest_units, "maximum finite units");
    check(integer_units(-maximum) == -largest_units, "negative maximum finite units");

    // Native int64 arithmetic is an independent oracle throughout this range.
    constexpr std::array<std::int64_t, 9> small{
        -1'000'000'000, -65'537, -65'536, -1, 0, 1, 65'535, 65'536, 999'999'937};
    for (const auto a : small) for (const auto b : small) {
      check(from_i64(a) + from_i64(b) == from_i64(a + b), "i64 reference sum");
      check(from_i64(a) - from_i64(b) == from_i64(a - b), "i64 reference difference");
      check(from_i64(a) * from_i64(b) == from_i64(a * b), "i64 reference product");
    }
    const auto all32 = power(32) - 1, all256 = power(256) - 1;
    check(all32 * all32 == power(64) - power(33) + 1, "32-bit all-ones product carries");
    check(all256 * all256 == power(512) - power(257) + 1,
          "256-bit all-ones product carries");
    check((power(277) - 1) - (power(277) - 2) == Integer(1), "borrow across coordinate width");
    for (const unsigned bits : {31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u,
                               255u, 256u, 257u, 511u, 512u, 513u, 1023u}) {
      const auto value = power(bits);
      check(value == power(bits - 1) + power(bits - 1), "shift versus carry addition");
      check(value + (-value) == Integer(0), "wide signed cancellation");
      if (bits <= 991) {
        auto shifted = all32;
        shifted <<= bits;
        check(shifted == power(bits + 32) - value, "cross-limb shift overlap");
      }
    }
    const auto huge = power(833), residual = power(17);
    check((huge + residual) - huge == residual, "positive extreme cancellation residual");
    check((-huge + residual) + huge == residual, "negative extreme cancellation residual");
    check((-all256) * all256 == -(all256 * all256), "negative wide product");
    const auto top = power(1023), full = top + (top - 1);
    check(full * Integer(1) == full, "maximum representable product fits");
    check((-full) * Integer(1) == -full, "negative maximum representable product fits");
    overflow([&] { (void)(top + top); }, "positive addition overflow");
    overflow([&] { (void)((-top) + (-top)); }, "negative addition overflow");
    overflow([&] { (void)(full + 1); }, "all-limb carry overflow");
    overflow([&] { (void)((-full) - 1); }, "negative subtraction overflow");
    overflow([&] { (void)(power(512) * power(512)); }, "positive product overflow");
    overflow([&] { (void)((-power(512)) * power(512)); }, "negative product overflow");
    overflow([&] { (void)power(1024); }, "shift beyond storage overflow");
    overflow([&] { auto value = full; value <<= 1; }, "shift high-limb overflow");
    Integer zero;
    zero <<= 1024;
    check(zero == Integer(0), "zero large shift");

    check(nonzero_area(point({0, 0, 0}), point({maximum, tiny, 0}),
                       point({maximum, tiny, tiny})), "extreme dynamic-range triangle area");
    check(!nonzero_area(point({-maximum, -maximum, -maximum}),
                        point({maximum, maximum, maximum}), point({1, 1, 1})),
          "exact extreme collinearity");
    for (const float scale : {tiny, 0.5f, 1.0f, maximum}) {
      auto source = tetra(scale);
      check(admit_domain(source).components.size() == 1, "finite-scale outward tetra admission");
      for (auto& face : source.faces) std::swap(face[1], face[2]);
      std::reverse(source.faces.begin(), source.faces.end());
      for (auto& face : source.faces) std::rotate(face.begin(), face.begin() + 1, face.end());
      check(admit_domain(source).components.size() == 1, "finite-scale inward permuted tetra admission");
      check(std::bit_cast<std::uint32_t>(source.points[0][0]) == 0x80000000u,
            "admission preserves stored signed zero");
    }
    auto source = tetra(1.0f);
    source.points[3] = {1, 1, 0};
    rejected(source, "closed coplanar tetra exact zero volume");
    source = tetra(1.0f);
    source.points.push_back({2, 2, 2});
    rejected(source, "isolated source vertex");
    source = tetra(1.0f);
    source.faces.push_back(source.faces[0]);
    rejected(source, "duplicate face");
    source = tetra(1.0f);
    source.faces[0][1] = source.faces[0][0];
    rejected(source, "repeated face vertex");
    source = tetra(1.0f);
    source.faces.pop_back();
    rejected(source, "open edge");
    source = tetra(1.0f);
    std::swap(source.faces[0][1], source.faces[0][2]);
    rejected(source, "mixed winding");
    source = tetra(1.0f);
    source.points.push_back({1, 1, 1});
    source.faces.push_back({0, 1, 4});
    rejected(source, "nonmanifold edge");
    source = tetra(1.0f);
    source.points.insert(source.points.end(), {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}});
    for (auto face : tetra(1.0f).faces) {
      for (auto& id : face) if (id != 0) id += 3;
      source.faces.push_back(face);
    }
    rejected(source, "two closed fans share a pinched indexed vertex");
    source = tetra(1.0f);
    for (auto p : tetra(1.0f).points) { p[0] += 4.0f; source.points.push_back(p); }
    for (auto face : tetra(1.0f).faces) {
      for (auto& id : face) id += 4;
      std::swap(face[1], face[2]);
      source.faces.push_back(face);
    }
    check(admit_domain(source).components.size() == 2,
          "opposite component volumes may cancel globally");

    std::cout << "{\"schema\":\"photonmesh-orientation-integer-self-test-1\","
              << "\"checks\":" << checks << ",\"valid\":true,\"timed\":false}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cout << "{\"schema\":\"photonmesh-orientation-integer-self-test-1\","
              << "\"checks\":" << checks << ",\"valid\":false,\"timed\":false,\"message\":";
    quoted(error.what());
    std::cout << "}\n";
    return 1;
  }
}
#endif
