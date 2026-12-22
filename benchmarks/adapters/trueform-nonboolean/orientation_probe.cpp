// Untimed native capability probe for the single closed convex shell contract.
// Fixtures/patterns mirror orientation_competitor_contract.rs. This program
// certifies these fixtures only; it is not a benchmark or a general domain gate.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <trueform/core/polygons_buffer.hpp>
#include <trueform/geometry/ensure_positive_orientation.hpp>
#include <oneapi/tbb/global_control.h>

namespace {
using point = std::array<float, 3>;
using face = std::array<int, 3>;
using mesh_type = tf::polygons_buffer<int, float, 3, 3>;

void require(bool value, const std::string &message) {
  if (!value) throw std::runtime_error(message);
}

std::uint32_t bits(float value) {
  std::uint32_t result;
  static_assert(sizeof(result) == sizeof(value));
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

double volume(const std::vector<point> &points, const std::vector<face> &faces) {
  double sum = 0;
  for (const auto &f : faces) {
    const auto &a = points[f[0]], &b = points[f[1]], &c = points[f[2]];
    sum += (double(a[0]) * (double(b[1]) * c[2] - double(b[2]) * c[1])
          + double(a[1]) * (double(b[2]) * c[0] - double(b[0]) * c[2])
          + double(a[2]) * (double(b[0]) * c[1] - double(b[1]) * c[0])) / 6.0;
  }
  return sum;
}

void check_shell(const std::vector<face> &faces) {
  std::map<std::pair<int, int>, std::vector<std::pair<std::size_t, bool>>> edges;
  for (std::size_t id = 0; id < faces.size(); ++id) {
    for (int i = 0; i < 3; ++i) {
      const int a = faces[id][i], b = faces[id][(i + 1) % 3];
      require(a != b, "degenerate indexed edge");
      edges[{std::min(a, b), std::max(a, b)}].push_back({id, a < b});
    }
  }
  std::vector<std::vector<std::size_t>> adjacency(faces.size());
  for (const auto &entry : edges) {
    const auto &uses = entry.second;
    require(uses.size() == 2, "not closed edge-manifold");
    require(uses[0].second != uses[1].second, "inconsistent directed edge");
    adjacency[uses[0].first].push_back(uses[1].first);
    adjacency[uses[1].first].push_back(uses[0].first);
  }
  require(!faces.empty(), "empty shell");
  std::vector<bool> seen(faces.size(), false);
  std::vector<std::size_t> queue{0};
  seen[0] = true;
  for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
    for (const auto next : adjacency[queue[cursor]]) {
      if (!seen[next]) {
        seen[next] = true;
        queue.push_back(next);
      }
    }
  }
  require(queue.size() == faces.size(), "disconnected shell");
}

std::size_t certify(const std::string &name, const std::vector<point> &points,
             const std::vector<face> &reference, double expected_volume) {
  check_shell(reference);
  require(std::abs(volume(points, reference) - expected_volume) < 1e-12,
          name + ": invalid hardcoded reference volume");
  std::size_t failures = 0;
  for (int permutation = 0; permutation < 3; ++permutation) {
    for (int start = 0; start < 3; ++start) {
      for (int pattern = 0; pattern < 4; ++pattern) {
        const std::string context = name + " permutation=" + std::to_string(permutation)
            + " start=" + std::to_string(start) + " flips=" + std::to_string(pattern);
        try {
          std::vector<face> expected, input;
          for (std::size_t slot = 0; slot < reference.size(); ++slot) {
            const auto source = permutation == 0 ? slot : permutation == 1
                ? reference.size() - 1 - slot : (slot * 5 + 1) % reference.size();
            auto f = reference[source];
            std::rotate(f.begin(), f.begin() + (slot + start) % 3, f.end());
            expected.push_back(f);
            const bool flip = pattern == 0 ? false : pattern == 1 ? true
                : pattern == 2 ? slot % 2 == 0 : (slot * 7 + 3) % 5 < 2;
            if (flip) std::swap(f[1], f[2]);
            input.push_back(f);
          }
          // Fresh owning native buffers on every case, with no prepared links.
          mesh_type mesh;
          mesh.points_buffer().reserve(points.size());
          for (const auto &p : points) mesh.points_buffer().emplace_back(p[0], p[1], p[2]);
          mesh.faces_buffer().reserve(input.size());
          for (const auto &f : input) mesh.faces_buffer().emplace_back(f[0], f[1], f[2]);
          tf::ensure_positive_orientation(mesh.polygons(), false);

          require(mesh.points().size() == points.size(), "vertex count changed");
          for (std::size_t v = 0; v < points.size(); ++v) {
            for (int axis = 0; axis < 3; ++axis) {
              require(bits(mesh.points()[v][axis]) == bits(points[v][axis]),
                      "vertex bits/order changed");
            }
          }
          require(mesh.faces().size() == input.size(), "face count changed");
          std::vector<face> output;
          for (std::size_t id = 0; id < input.size(); ++id) {
            const auto native = mesh.faces()[id];
            face f{native[0], native[1], native[2]};
            auto members = f, original = input[id];
            std::sort(members.begin(), members.end());
            std::sort(original.begin(), original.end());
            require(members == original, "source face membership/order changed");
            // Only restore the source first corner by a cyclic rotation. Never
            // reverse, repair, or independently compute the native orientation.
            const auto first = std::find(f.begin(), f.end(), input[id][0]);
            require(first != f.end(), "source first corner missing");
            std::rotate(f.begin(), first, f.end());
            output.push_back(f);
          }
          check_shell(output);
          for (std::size_t id = 0; id < output.size(); ++id) {
            require(output[id] == expected[id],
                    "native winding differs at face " + std::to_string(id));
          }
          require(std::abs(volume(points, output) - expected_volume) < 1e-12,
                  "output signed volume differs");
        } catch (const std::exception &error) {
          ++failures;
          std::cerr << context << ": " << error.what() << '\n';
        }
      }
    }
  }
  return failures;
}
} // namespace

int main() {
  try {
    oneapi::tbb::global_control threads(
        oneapi::tbb::global_control::max_allowed_parallelism, 16);
    auto failures = certify("tetrahedron",
        {{-0.0f, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
        {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}}, 1.0 / 6.0);
    failures += certify("cube",
        {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
         {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}},
        {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
         {0, 1, 5}, {0, 5, 4}, {3, 7, 6}, {3, 6, 2},
         {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}}, 8.0);
    std::cout << "{\"schema\":\"boolcompute-orientation-probe-1\","
              << "\"library\":\"trueform\",\"library_revision\":\""
              << TF_BENCH_TRUEFORM_REVISION
              << "\",\"adapter_revision\":\"" << TF_BENCH_ADAPTER_REVISION
              << "\",\"contract\":\"single-closed-convex-shell-outward-v1\","
              << "\"cases\":72,\"failed_cases\":" << failures
              << ",\"valid\":" << (failures == 0 ? "true" : "false")
              << ",\"timed\":false}\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "orientation contract probe failed: " << error.what() << '\n';
    return 1;
  }
}
