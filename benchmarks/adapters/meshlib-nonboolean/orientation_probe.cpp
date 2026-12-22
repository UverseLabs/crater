// Untimed capability probe for source-preserving positive shell orientation.
// This tests the pinned native indexed-mesh builder, not an adapter repair.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Point = std::array<float, 3>;
using Face = std::array<int, 3>;

double volume(const std::vector<Point>& points, const std::vector<Face>& faces) {
  double sum = 0.0;
  for (const auto& f : faces) {
    const auto& a = points[static_cast<std::size_t>(f[0])];
    const auto& b = points[static_cast<std::size_t>(f[1])];
    const auto& c = points[static_cast<std::size_t>(f[2])];
    sum += (double(a[0]) * (double(b[1]) * c[2] - double(b[2]) * c[1])
          + double(a[1]) * (double(b[2]) * c[0] - double(b[0]) * c[2])
          + double(a[2]) * (double(b[0]) * c[1] - double(b[1]) * c[0])) / 6.0;
  }
  return sum;
}

bool closed_oriented(const std::vector<Face>& faces) {
  std::map<std::pair<int, int>, std::pair<int, int>> edges;
  for (const auto& f : faces) {
    for (int corner = 0; corner < 3; ++corner) {
      const int a = f[corner], b = f[(corner + 1) % 3];
      if (a == b) return false;
      auto& [uses, balance] = edges[std::minmax(a, b)];
      ++uses;
      balance += a < b ? 1 : -1;
    }
  }
  return !faces.empty() &&
         std::all_of(edges.begin(), edges.end(), [](const auto& edge) {
           return edge.second.first == 2 && edge.second.second == 0;
         });
}

struct Counts {
  int cases = 0;
  int retained = 0;
  int exact_outward = 0;
  int skipped_cases = 0;
  int reordered_cases = 0;
  int wrong_winding_cases = 0;
};

void probe(const std::string& name, const std::vector<Point>& points,
           const std::vector<Face>& reference, Counts& counts) {
  if (!closed_oriented(reference) || volume(points, reference) <= 0.0)
    throw std::runtime_error("invalid hardcoded outward shell");
  for (int permutation = 0; permutation < 3; ++permutation) {
    for (int start = 0; start < 3; ++start) {
      for (int pattern = 0; pattern < 4; ++pattern) {
        ++counts.cases;
        const std::string context = name + " permutation=" + std::to_string(permutation)
            + " start=" + std::to_string(start) + " flips=" + std::to_string(pattern);
        std::vector<Face> input, expected;
        for (std::size_t slot = 0; slot < reference.size(); ++slot) {
          const auto source = permutation == 0 ? slot : permutation == 1
              ? reference.size() - 1 - slot : (slot * 5 + 1) % reference.size();
          auto face = reference[source];
          std::rotate(face.begin(), face.begin() + (slot + start) % 3, face.end());
          expected.push_back(face);
          const bool flip = pattern == 0 ? false : pattern == 1 ? true
              : pattern == 2 ? slot % 2 == 0 : (slot * 7 + 3) % 5 < 2;
          if (flip) std::swap(face[1], face[2]);
          input.push_back(face);
        }

        MR::VertCoords vertices;
        vertices.resize(points.size());
        for (std::size_t id = 0; id < points.size(); ++id) {
          const auto& p = points[id];
          vertices[MR::VertId(static_cast<int>(id))] = {p[0], p[1], p[2]};
        }
        MR::Triangulation triangles;
        triangles.reserve(input.size());
        for (const auto& face : input)
          triangles.push_back({MR::VertId(face[0]), MR::VertId(face[1]),
                               MR::VertId(face[2])});
        int skipped = 0;
        MR::MeshBuilder::BuildSettings settings;
        settings.skippedFaceCount = &skipped;
        const auto mesh = MR::Mesh::fromTriangles(std::move(vertices), triangles, settings);
        if (skipped != 0 || mesh.topology.numValidFaces() != int(input.size())) {
          ++counts.skipped_cases;
          std::cerr << context << ": native builder skipped " << skipped << " of "
                    << input.size() << " faces\n";
          continue;
        }
        ++counts.retained;

        bool preserved = mesh.points.size() == points.size();
        for (std::size_t id = 0; preserved && id < points.size(); ++id) {
          const auto& p = mesh.points[MR::VertId(static_cast<int>(id))];
          preserved = std::bit_cast<std::uint32_t>(p.x) ==
                          std::bit_cast<std::uint32_t>(points[id][0]) &&
                      std::bit_cast<std::uint32_t>(p.y) ==
                          std::bit_cast<std::uint32_t>(points[id][1]) &&
                      std::bit_cast<std::uint32_t>(p.z) ==
                          std::bit_cast<std::uint32_t>(points[id][2]);
        }
        std::vector<Face> output;
        for (std::size_t id = 0; preserved && id < input.size(); ++id) {
          const auto face_id = MR::FaceId(static_cast<int>(id));
          if (!mesh.topology.hasFace(face_id)) {
            preserved = false;
            break;
          }
          const auto tri = mesh.topology.getTriVerts(face_id);
          Face face{int(tri[0]), int(tri[1]), int(tri[2])};
          auto members = face, original = input[id];
          std::sort(members.begin(), members.end());
          std::sort(original.begin(), original.end());
          if (members != original) {
            preserved = false;
            break;
          }
          const auto first = std::find(face.begin(), face.end(), input[id][0]);
          std::rotate(face.begin(), first, face.end());
          output.push_back(face);
        }
        if (!preserved) {
          ++counts.reordered_cases;
          std::cerr << context << ": native builder changed vertex bits/order or face membership\n";
          continue;
        }
        if (output == expected && closed_oriented(output) &&
            std::abs(volume(points, output) - volume(points, reference)) < 1e-12) {
          ++counts.exact_outward;
        } else {
          ++counts.wrong_winding_cases;
          std::cerr << context << ": source retained but not positively oriented\n";
        }
      }
    }
  }
}
}  // namespace

int main() {
  try {
    Counts counts;
    probe("tetrahedron", {{-0.0f, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
          {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}}, counts);
    probe("cube", {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                   {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}},
          {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
           {0, 1, 5}, {0, 5, 4}, {3, 7, 6}, {3, 6, 2},
           {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}}, counts);
    std::cout << "{\"schema\":\"boolcompute-orientation-probe-1\","
              << "\"library\":\"meshlib\",\"library_revision\":\""
              << MESHLIB_BENCH_REVISION << "\",\"adapter_revision\":\""
              << MESHLIB_BENCH_ADAPTER_REVISION << "\",\"cases\":" << counts.cases
              << ",\"retained\":" << counts.retained
              << ",\"exact_outward\":" << counts.exact_outward
              << ",\"skipped_cases\":" << counts.skipped_cases
              << ",\"reordered_cases\":" << counts.reordered_cases
              << ",\"wrong_winding_cases\":" << counts.wrong_winding_cases
              << ",\"timed\":false}\n";
    return counts.exact_outward == counts.cases ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "meshlib orientation probe failed: " << error.what() << '\n';
    return 2;
  }
}
