// Untimed native capability probe. No mixed-winding repair is tested.
// Domain: consistently oriented closed shells, independently indexed between
// components, each with nonzero signed volume. Nested components are EACH made
// positive; this is not containment-aware cavity/solid orientation.
// Build with the same configured revision macros as the existing MeshLib probe.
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
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Point = std::array<float, 3>;
using Face = std::array<int, 3>;

void require(bool condition, const std::string& detail) {
  if (!condition) throw std::runtime_error(detail);
}

struct Shell {
  std::vector<Point> points;
  std::vector<Face> faces;
};

Shell tetrahedron() {
  return {{{-0.0f, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
          {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}}};
}

Shell cube() {
  return {{{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
           {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}},
          {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
           {0, 1, 5}, {0, 5, 4}, {3, 7, 6}, {3, 6, 2},
           {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}}};
}

struct Fixture {
  std::string name;
  std::vector<Point> points;
  std::vector<Face> outward;
  std::vector<int> face_components;
  int component_count = 0;
};

void append(Fixture& fixture, const Shell& shell, float scale = 1.0f,
            Point translation = {0, 0, 0}) {
  const int first = static_cast<int>(fixture.points.size());
  for (auto point : shell.points) {
    for (int axis = 0; axis < 3; ++axis) {
      point[axis] *= scale;
      // Preserve an explicit source -0 when no translation is requested.
      if (translation[axis] != 0.0f) point[axis] += translation[axis];
    }
    fixture.points.push_back(point);
  }
  for (auto face : shell.faces) {
    for (auto& index : face) index += first;
    fixture.outward.push_back(face);
    fixture.face_components.push_back(fixture.component_count);
  }
  ++fixture.component_count;
}

std::vector<Fixture> fixtures() {
  std::vector<Fixture> result;
  result.push_back({"tetrahedron"});
  append(result.back(), tetrahedron());
  result.push_back({"cube"});
  append(result.back(), cube());
  result.push_back({"disjoint-tetrahedron-cube-unequal-volumes"});
  append(result.back(), tetrahedron(), 1.0f, {-4, 0, 0});
  append(result.back(), cube(), 1.0f, {4, 0, 0});
  result.push_back({"disjoint-cubes-unequal-volumes"});
  append(result.back(), cube(), 0.5f, {-4, 0, 0});
  append(result.back(), cube(), 1.0f, {4, 0, 0});
  result.push_back({"nested-independent-cubes-positive-per-component"});
  append(result.back(), cube(), 2.0f);
  append(result.back(), cube(), 0.5f);
  result.push_back({"three-disjoint-components-unequal-volumes"});
  append(result.back(), tetrahedron(), 0.5f, {-6, 0, 0});
  append(result.back(), cube(), 0.5f, {0, 0, 0});
  append(result.back(), cube(), 1.0f, {6, 0, 0});
  return result;
}

// Independent exact-on-this-small-dyadic-corpus determinant sum. Avoid dividing
// by six: all determinant terms and sums here remain exactly representable.
double signed_six_volume(const std::vector<Point>& points,
                         const std::vector<Face>& faces,
                         const std::vector<std::size_t>& region) {
  double sum = 0.0;
  for (const auto id : region) {
    const auto& f = faces[id];
    const auto& a = points[static_cast<std::size_t>(f[0])];
    const auto& b = points[static_cast<std::size_t>(f[1])];
    const auto& c = points[static_cast<std::size_t>(f[2])];
    sum += double(a[0]) * (double(b[1]) * c[2] - double(b[2]) * c[1])
         + double(a[1]) * (double(b[2]) * c[0] - double(b[0]) * c[2])
         + double(a[2]) * (double(b[0]) * c[1] - double(b[1]) * c[0]);
  }
  return sum;
}

struct Audit {
  std::vector<std::vector<std::size_t>> components;
  std::vector<double> signed_six_volumes;
  std::vector<int> face_component;
};

// Uses no MeshLib incidence/volume/component code.
Audit audit(const std::vector<Point>& points, const std::vector<Face>& faces) {
  require(!faces.empty(), "independent audit: no faces");
  struct Use { std::size_t face; int direction; };
  std::map<std::pair<int, int>, std::vector<Use>> edges;
  std::vector<std::vector<std::size_t>> neighbors(faces.size());
  for (const auto& point : points)
    for (float coordinate : point)
      require(std::isfinite(coordinate), "independent audit: nonfinite vertex");
  for (std::size_t id = 0; id < faces.size(); ++id) {
    const auto& face = faces[id];
    for (int index : face)
      require(index >= 0 && std::size_t(index) < points.size(),
              "independent audit: invalid vertex ID at face=" + std::to_string(id));
    require(face[0] != face[1] && face[1] != face[2] && face[2] != face[0],
            "independent audit: repeated face vertex at face=" + std::to_string(id));
    const auto& a = points[std::size_t(face[0])];
    const auto& b = points[std::size_t(face[1])];
    const auto& c = points[std::size_t(face[2])];
    std::array<double, 3> u{}, v{}, cross{};
    for (int axis = 0; axis < 3; ++axis) {
      u[axis] = double(b[axis]) - a[axis];
      v[axis] = double(c[axis]) - a[axis];
    }
    cross = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0]};
    require(cross[0] != 0 || cross[1] != 0 || cross[2] != 0,
            "independent audit: zero-area face=" + std::to_string(id));
    for (int corner = 0; corner < 3; ++corner) {
      const int from = face[corner], to = face[(corner + 1) % 3];
      edges[std::minmax(from, to)].push_back({id, from < to ? 1 : -1});
    }
  }
  for (const auto& [edge, uses] : edges) {
    require(uses.size() == 2 && uses[0].direction + uses[1].direction == 0,
            "independent audit: edge=" + std::to_string(edge.first) + ","
                + std::to_string(edge.second) + " lacks two opposite incidences");
    neighbors[uses[0].face].push_back(uses[1].face);
    neighbors[uses[1].face].push_back(uses[0].face);
  }
  Audit result;
  result.face_component.assign(faces.size(), -1);
  for (std::size_t first = 0; first < faces.size(); ++first) {
    if (result.face_component[first] >= 0) continue;
    const int component = static_cast<int>(result.components.size());
    std::vector<std::size_t> members{first};
    result.face_component[first] = component;
    for (std::size_t cursor = 0; cursor < members.size(); ++cursor) {
      for (const auto neighbor : neighbors[members[cursor]]) {
        if (result.face_component[neighbor] >= 0) continue;
        result.face_component[neighbor] = component;
        members.push_back(neighbor);
      }
    }
    std::sort(members.begin(), members.end());
    const double six_volume = signed_six_volume(points, faces, members);
    require(std::isfinite(six_volume) && six_volume != 0.0,
            "independent audit: zero/nonfinite component volume");
    result.components.push_back(std::move(members));
    result.signed_six_volumes.push_back(six_volume);
  }
  // The full-component flip API has a strict precondition. These fixtures use
  // different source vertex IDs between shells, including the nested pair.
  std::vector<int> vertex_component(points.size(), -1);
  for (std::size_t id = 0; id < faces.size(); ++id) {
    for (int vertex : faces[id]) {
      auto& owner = vertex_component[std::size_t(vertex)];
      require(owner < 0 || owner == result.face_component[id],
              "independent audit: components share a source vertex");
      owner = result.face_component[id];
    }
  }
  require(std::all_of(vertex_component.begin(), vertex_component.end(),
                      [](int owner) { return owner >= 0; }),
          "independent audit: unexpected unused source vertex");
  return result;
}

std::vector<Face> read_retained(const MR::Mesh& mesh,
                                const std::vector<Point>& points,
                                const std::vector<Face>& input) {
  require(mesh.points.size() == points.size(), "native changed stored vertex count");
  require(mesh.topology.numValidVerts() == int(points.size()),
          "native changed valid source vertex count");
  require(mesh.topology.numValidFaces() == int(input.size()),
          "native changed valid face count");
  for (std::size_t id = 0; id < points.size(); ++id) {
    const auto& p = mesh.points[MR::VertId(int(id))];
    const Point actual{p.x, p.y, p.z};
    for (int axis = 0; axis < 3; ++axis)
      require(std::bit_cast<std::uint32_t>(actual[axis]) ==
                  std::bit_cast<std::uint32_t>(points[id][axis]),
              "native changed source bits vertex=" + std::to_string(id)
                  + " axis=" + std::to_string(axis));
  }
  std::vector<Face> output;
  output.reserve(input.size());
  for (std::size_t id = 0; id < input.size(); ++id) {
    const auto face_id = MR::FaceId(int(id));
    require(mesh.topology.hasFace(face_id), "native omitted face ID=" + std::to_string(id));
    const auto tri = mesh.topology.getTriVerts(face_id);
    Face face{int(tri[0]), int(tri[1]), int(tri[2])};
    auto actual_members = face, source_members = input[id];
    std::sort(actual_members.begin(), actual_members.end());
    std::sort(source_members.begin(), source_members.end());
    require(actual_members == source_members,
            "native changed face membership at source ID=" + std::to_string(id));
    const auto first = std::find(face.begin(), face.end(), input[id][0]);
    require(first != face.end(), "native lost source first corner");
    std::rotate(face.begin(), first, face.end()); // cyclic only; no reversal
    output.push_back(face);
  }
  return output;
}

bool native_volume_matches(double native, double independent_six_volume) {
  const double expected = independent_six_volume / 6.0;
  return std::isfinite(native) && native != 0.0 &&
         ((native > 0.0) == (expected > 0.0)) &&
         std::abs(native - expected) <= 1e-12 * std::max(1.0, std::abs(expected));
}

struct Counts {
  int cases = 0;
  int passed = 0;
  int failed = 0;
  int retained_cases = 0;
  int verified_components = 0;
  int native_flipped_components = 0;
};

void run_case(const Fixture& fixture, int permutation, int start,
              unsigned sign_mask, Counts& counts) {
  const auto count = fixture.outward.size();
  std::size_t stride = 5;
  while (std::gcd(stride, count) != 1) ++stride;
  std::vector<Face> input, expected;
  std::vector<int> labels;
  std::vector<bool> seen(count, false);
  for (std::size_t slot = 0; slot < count; ++slot) {
    const auto source = permutation == 0 ? slot : permutation == 1
        ? count - 1 - slot : (slot * stride + 1) % count;
    require(!seen[source], "invalid source face permutation");
    seen[source] = true;
    auto face = fixture.outward[source];
    std::rotate(face.begin(), face.begin() + (slot + std::size_t(start)) % 3, face.end());
    expected.push_back(face);
    const int component = fixture.face_components[source];
    labels.push_back(component);
    if (sign_mask & (1u << component)) std::swap(face[1], face[2]);
    input.push_back(face);
  }
  const auto source_audit = audit(fixture.points, input);
  const auto expected_audit = audit(fixture.points, expected);
  require(source_audit.components.size() == std::size_t(fixture.component_count),
          "input lost an expected component");
  require(source_audit.components == expected_audit.components,
          "input and outward reference components differ");
  for (std::size_t component = 0; component < source_audit.components.size(); ++component) {
    const auto& members = source_audit.components[component];
    const int label = labels[members[0]];
    require(std::all_of(members.begin(), members.end(), [&](std::size_t face) {
              return labels[face] == label;
            }), "independent component merged two fixture shells");
    require(expected_audit.signed_six_volumes[component] > 0.0,
            "hardcoded reference is not outward");
    const auto wanted = (sign_mask & (1u << label))
        ? -expected_audit.signed_six_volumes[component]
        : expected_audit.signed_six_volumes[component];
    require(source_audit.signed_six_volumes[component] == wanted,
            "input component sign/volume differs from frozen expected shell");
  }

  MR::VertCoords vertices;
  vertices.resize(fixture.points.size());
  for (std::size_t id = 0; id < fixture.points.size(); ++id) {
    const auto& p = fixture.points[id];
    vertices[MR::VertId(int(id))] = {p[0], p[1], p[2]};
  }
  MR::Triangulation triangles;
  triangles.reserve(input.size());
  for (const auto& face : input)
    triangles.push_back({MR::VertId(face[0]), MR::VertId(face[1]), MR::VertId(face[2])});
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(vertices), triangles, settings);
  require(skipped == 0, "native builder skipped faces=" + std::to_string(skipped));
  require(read_retained(mesh, fixture.points, input) == input,
          "native builder changed initially consistent winding");
  ++counts.retained_cases;

  const auto components = MR::MeshComponents::getAllComponents(
      MR::MeshPart(mesh), MR::MeshComponents::FaceIncidence::PerEdge);
  require(components.size() == source_audit.components.size(),
          "native component count differs from independent edge graph");
  std::vector<bool> visited(source_audit.components.size(), false);
  int flipped = 0;
  for (const auto& component : components) {
    std::vector<std::size_t> members;
    for (const auto face : component) {
      require(int(face) >= 0 && std::size_t(int(face)) < input.size(),
              "native component contains foreign face ID");
      members.push_back(std::size_t(int(face)));
    }
    std::sort(members.begin(), members.end());
    require(!members.empty(), "native returned empty component");
    const auto found = std::find(source_audit.components.begin(),
                                 source_audit.components.end(), members);
    require(found != source_audit.components.end(),
            "native component membership differs from independent edge graph");
    const auto source_component = std::size_t(found - source_audit.components.begin());
    require(!visited[source_component], "native duplicated a component");
    visited[source_component] = true;

    const double before = mesh.volume(&component);
    require(native_volume_matches(before, source_audit.signed_six_volumes[source_component]),
            "native volume/sign mismatch component=" + std::to_string(source_component));
    if (before < 0.0) {
      const auto edges = MR::getIncidentEdges(mesh.topology, component);
      require(edges.count() == members.size() * 3 / 2,
              "native component edge mask omits edges or has foreign edges");
      // Establish the native full-component flip precondition before mutation.
      // Input shells are vertex-disjoint, and every incident edge must have its
      // two faces in this exact source component. No open boundary is admitted.
      for (const auto undirected : edges) {
        const MR::EdgeId edge(undirected);
        const auto left = mesh.topology.left(edge);
        const auto right = mesh.topology.right(edge);
        require(left && right && component.test(left) && component.test(right),
                "native flip edge mask is not a complete closed component");
      }
      mesh.topology.flipOrientation(&edges);
      ++flipped;
    }
    require(native_volume_matches(mesh.volume(&component),
                                  expected_audit.signed_six_volumes[source_component]),
            "native output volume is not positive for component="
                + std::to_string(source_component));
  }
  require(std::all_of(visited.begin(), visited.end(), [](bool v) { return v; }),
          "native component traversal omitted a source component");
  require(flipped == std::popcount(sign_mask), "native flipped wrong component count");
  const auto output = read_retained(mesh, fixture.points, input);
  for (std::size_t id = 0; id < expected.size(); ++id)
    require(output[id] == expected[id],
            "native output differs from exact outward triangle at source ID="
                + std::to_string(id));
  const auto output_audit = audit(fixture.points, output);
  require(output_audit.components == expected_audit.components,
          "output changed independently reconstructed component membership");
  require(output_audit.signed_six_volumes == expected_audit.signed_six_volumes,
          "output changed exact dyadic per-component signed volume");
  counts.verified_components += fixture.component_count;
  counts.native_flipped_components += flipped;
}
} // namespace

int main() {
  try {
    Counts counts;
    const auto corpus = fixtures();
    for (const auto& fixture : corpus) {
      for (int permutation = 0; permutation < 3; ++permutation) {
        for (int start = 0; start < 3; ++start) {
          for (unsigned signs = 0; signs < (1u << fixture.component_count); ++signs) {
            ++counts.cases;
            const auto context = fixture.name + " permutation=" + std::to_string(permutation)
                + " cyclic_start=" + std::to_string(start)
                + " inward_component_mask=" + std::to_string(signs);
            try {
              run_case(fixture, permutation, start, signs, counts);
              ++counts.passed;
            } catch (const std::exception& error) {
              ++counts.failed;
              std::cerr << context << ": " << error.what() << '\n';
            }
          }
        }
      }
    }
    require(counts.cases == 216, "frozen corpus must execute all 216 cases");
    const bool valid = counts.failed == 0 && counts.passed == counts.cases
        && counts.retained_cases == counts.cases && counts.verified_components == 468
        && counts.native_flipped_components == 234;
    std::cout << "{\"schema\":\"photonmesh-positive-components-orientation-probe-1\","
              << "\"library\":\"meshlib\",\"library_revision\":\""
              << MESHLIB_BENCH_REVISION << "\",\"adapter_revision\":\""
              << MESHLIB_BENCH_ADAPTER_REVISION << "\","
              << "\"build_configuration\":\"" << MESHLIB_BENCH_BUILD_CONFIGURATION << "\","
              << "\"contract\":\"already-consistent-closed-components-positive-independently\","
              << "\"nested_components\":\"independent-positive-not-cavity-orientation\","
              << "\"fixtures\":" << corpus.size()
              << ",\"cases\":" << counts.cases << ",\"passed_cases\":" << counts.passed
              << ",\"failed_cases\":" << counts.failed
              << ",\"retained_cases\":" << counts.retained_cases
              << ",\"verified_components\":" << counts.verified_components
              << ",\"native_flipped_components\":" << counts.native_flipped_components
              << ",\"timed\":false,\"valid\":" << (valid ? "true" : "false") << "}\n";
    return valid ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "meshlib positive-component orientation probe failed: " << error.what() << '\n';
    return 2;
  }
}
