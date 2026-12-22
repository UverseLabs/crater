// Development screen, not certified competitor-matrix evidence.
//
// trueform_repair_screen OBJ WORKLOAD COPIES SAMPLES THREADS
//
// Trueform composites closest to BoolCompute's repair diagnosis (row 36):
//
// - diagnose: face membership, boundary edges and boundary paths, the
//   non-manifold edges and the duplicate-face mask (index-equal faces);
// - si: the exact self-intersections (`intersections_within_polygons`,
//   tree + face membership + manifold edge link built inside the clock);
// - repair: `cleaned` (exact weld, which closes the coincident seam, and
//   duplicate/degenerate face removal) followed by the boundary paths of the
//   cleaned mesh. Trueform has no 3D planar hole filling; the composite does
//   less work than BoolCompute's repair.
//
// The semantics differ from BoolCompute (no reports, provenance, fan or
// orientation counts, contact classes); counts are printed for reference.
#include <trueform/clean/polygons.hpp>
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/intersect/intersections_within_polygons.hpp>
#include <trueform/io/read_obj.hpp>
#include <trueform/spatial/aabb_tree.hpp>
#include <trueform/spatial/policy/tree.hpp>
#include <trueform/spatial/tree_config.hpp>
#include <trueform/topology/boundary_edges.hpp>
#include <trueform/topology/boundary_paths.hpp>
#include <trueform/topology/compute_unique_faces_mask.hpp>
#include <trueform/topology/face_membership.hpp>
#include <trueform/topology/make_face_membership.hpp>
#include <trueform/topology/make_manifold_edge_link.hpp>
#include <trueform/topology/non_manifold_edges.hpp>
#include <oneapi/tbb/global_control.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

using clock_type = std::chrono::steady_clock;
using mesh_type = tf::polygons_buffer<int, float, 3, 3>;

struct counts {
  std::size_t a = 0, b = 0, c = 0, d = 0;
};

auto percentile(const std::vector<double> &sorted, double probability) -> double {
  const auto rank =
      static_cast<std::size_t>(std::ceil(probability * static_cast<double>(sorted.size())));
  return sorted[std::min(sorted.size() - 1, rank == 0 ? 0 : rank - 1)];
}

auto diagnose(const mesh_type &mesh) -> counts {
  auto polygons = mesh.polygons();
  tf::face_membership<int> fm;
  fm.build(polygons);
  auto boundary = tf::make_boundary_edges(polygons.faces(), fm);
  auto paths = tf::make_boundary_paths(tf::make_edges(boundary), fm.size());
  auto non_manifold = tf::make_non_manifold_edges(polygons.faces(), fm);
  std::vector<char> mask(polygons.faces().size());
  auto range = tf::make_range(mask);
  tf::compute_unique_faces_mask(polygons.faces(), fm, range);
  counts result;
  result.a = boundary.size();
  result.b = paths.size();
  result.c = non_manifold.size();
  result.d = static_cast<std::size_t>(std::count(mask.begin(), mask.end(), char(0)));
  return result;
}

auto self_intersections(const mesh_type &mesh) -> counts {
  auto polygons = mesh.polygons();
  tf::aabb_tree<int, float, 3> tree;
  tree.build(polygons, tf::config_tree(4, 4));
  auto fm = tf::make_face_membership(polygons);
  auto mel = tf::make_manifold_edge_link(polygons | tf::tag(fm));
  auto form = polygons | tf::tag(tree) | tf::tag(fm) | tf::tag(mel);
  tf::intersections_within_polygons<int, double> iwp;
  iwp.build(form);
  std::set<std::pair<int, int>> pairs;
  for (const auto &record : iwp.flat_intersections())
    pairs.emplace(std::min(record.object, record.object_other),
                  std::max(record.object, record.object_other));
  counts result;
  result.a = iwp.flat_intersections().size();
  result.b = pairs.size();
  return result;
}

auto repair(const mesh_type &mesh) -> counts {
  auto cleaned = tf::cleaned(mesh.polygons());
  auto polygons = cleaned.polygons();
  auto boundary = tf::make_boundary_edges(polygons);
  auto paths = tf::make_boundary_paths(tf::make_edges(boundary), polygons.points().size());
  counts result;
  result.a = polygons.faces().size();
  result.b = boundary.size();
  result.c = paths.size();
  return result;
}

int main(int argc, char **argv) {
  if (argc != 6) {
    std::cerr << "usage: trueform_repair_screen OBJ diagnose|si|repair COPIES SAMPLES THREADS\n";
    return 2;
  }
  const std::string path = argv[1];
  const std::string workload = argv[2];
  const auto copies = static_cast<std::size_t>(std::atoi(argv[3]));
  const auto samples = static_cast<std::size_t>(std::atoi(argv[4]));
  const auto threads = static_cast<std::size_t>(std::atoi(argv[5]));
  oneapi::tbb::global_control limit(oneapi::tbb::global_control::max_allowed_parallelism,
                                    threads);
  const auto mesh = tf::read_obj<int, 3, float>(path);
  auto call = [&]() -> counts {
    counts last;
    for (std::size_t copy = 0; copy < copies; ++copy) {
      if (workload == "diagnose")
        last = diagnose(mesh);
      else if (workload == "si")
        last = self_intersections(mesh);
      else
        last = repair(mesh);
    }
    return last;
  };
  std::vector<double> times;
  double one_hit = 0.0;
  counts last;
  const auto lane_start = clock_type::now();
  std::size_t calls = 0;
  for (;;) {
    const auto start = clock_type::now();
    last = call();
    const double elapsed =
        std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
    if (calls == 0)
      one_hit = elapsed;
    else
      times.push_back(elapsed);
    ++calls;
    const double total =
        std::chrono::duration<double>(clock_type::now() - lane_start).count();
    if (times.size() >= samples || (total > 20.0 && times.size() >= 3))
      break;
  }
  std::sort(times.begin(), times.end());
  std::cout << "{\"kind\":\"development-screen-not-certified\",\"competitor\":\"trueform\","
            << "\"workload\":\"" << workload << "\",\"copies\":" << copies
            << ",\"threads\":" << threads << ",\"input_triangles\":" << mesh.faces().size()
            << ",\"one_hit_ms\":" << one_hit << ",\"median_ms\":" << percentile(times, 0.5)
            << ",\"p95_ms\":" << percentile(times, 0.95) << ",\"p99_ms\":"
            << percentile(times, 0.99) << ",\"samples\":" << times.size()
            << ",\"counts\":[" << last.a << ',' << last.b << ',' << last.c << ',' << last.d
            << "]}\n";
  return 0;
}
