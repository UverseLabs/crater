#include "../common/refit_stream.hpp"
#include <manifold/manifold.h>
#include <manifold/mesh.h>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>
#include <unordered_map>
#include <unordered_set>

// Development lane, not an indexed in-place refit API. WarpBatch copies and
// reorders native geometry and rebuilds its collider. All that work is timed.
class manifold_refit {
  using key = std::array<double, 3>;
  struct key_hash {
    std::size_t operator()(const key& p) const {
      std::size_t value = 0;
      for (double coordinate : p) {
        // std::hash<double> agrees with numeric equality, including +/- zero.
        value ^= std::hash<double>{}(coordinate) + std::size_t{0x9e3779b9}
                 + (value << 6) + (value >> 2);
      }
      return value;
    }
  };
  static key coordinates(const bc_refit::point& p) { return {p[0], p[1], p[2]}; }
  static key coordinates(const manifold::vec3& p) { return {p.x, p.y, p.z}; }
  static manifold::vec3 native(const bc_refit::point& p) { return {p[0], p[1], p[2]}; }
  oneapi::tbb::global_control threads_;
  manifold::Manifold mesh_;
  std::vector<bc_refit::point> positions_;
  const std::vector<std::array<std::uint32_t, 3>>& triangles_;
  const std::vector<bc_refit::ray>& rays_;
  std::unordered_map<key, std::uint32_t, key_hash> source_ids_;
  std::unordered_set<key, key_hash> new_keys_;
  std::vector<key> old_keys_;
  std::vector<std::size_t> offsets_;
  std::vector<std::uint32_t> incident_, changed_, visited_, dirty_marks_;
  std::uint32_t frame_{};
  std::size_t dirty_vertices_{}, dirty_triangles_{};

  void valid_triangle(std::size_t triangle) const {
    const auto& f = triangles_[triangle];
    bc_refit::require(f[0] != f[1] && f[1] != f[2] && f[2] != f[0],
                      "not-equivalent: Manifold lane rejects repeated-corner triangles");
    const auto a = native(positions_[f[0]]), b = native(positions_[f[1]]), c = native(positions_[f[2]]);
    const auto cross = manifold::la::cross(b - a, c - a);
    bc_refit::require(cross.x != 0 || cross.y != 0 || cross.z != 0,
                      "not-equivalent: Manifold lane rejects degenerate triangles");
  }

  void validate_import() const {
    bc_refit::require(mesh_.Status() == manifold::Manifold::Error::NoError,
                      "not-equivalent: Manifold rejected source topology");
    const auto exported = mesh_.GetMeshGL64();
    bc_refit::require(std::size_t(mesh_.NumVert()) == positions_.size()
                        && exported.NumVert() == positions_.size()
                        && exported.NumTri() == triangles_.size()
                        && exported.faceID.size() == triangles_.size()
                        && exported.numProp == 3 && exported.mergeFromVert.empty(),
                      "not-equivalent: Manifold source import changed vertices/faces");
    std::vector<std::uint32_t> ids(positions_.size());
    std::vector<bool> vertices_seen(positions_.size()), faces_seen(triangles_.size());
    for (std::size_t i = 0; i < positions_.size(); ++i) {
      const auto found = source_ids_.find(coordinates(exported.GetVertPos(i)));
      bc_refit::require(found != source_ids_.end() && !vertices_seen[found->second],
                        "not-equivalent: Manifold import changed source positions/identity");
      ids[i] = found->second;
      vertices_seen[ids[i]] = true;
    }
    for (std::size_t i = 0; i < triangles_.size(); ++i) {
      const auto face_id = exported.faceID[i];
      bc_refit::require(face_id < triangles_.size() && !faces_seen[face_id],
                        "not-equivalent: Manifold import changed source face IDs");
      faces_seen[face_id] = true;
      const auto corners = exported.GetTriVerts(i);
      for (std::size_t axis = 0; axis < 3; ++axis)
        bc_refit::require(corners[axis] < ids.size(), "invalid native triangle index");
      const auto& expected = triangles_[face_id];
      bool matches = false;
      for (std::size_t shift = 0; shift < 3; ++shift)
        matches |= ids[corners[0]] == expected[shift]
                   && ids[corners[1]] == expected[(shift + 1) % 3]
                   && ids[corners[2]] == expected[(shift + 2) % 3];
      bc_refit::require(matches, "not-equivalent: Manifold import changed oriented source faces");
    }
  }

public:
  manifold_refit(const bc_refit::reader& input, std::size_t threads)
      : threads_(oneapi::tbb::global_control::max_allowed_parallelism, threads),
        positions_(input.points), triangles_(input.triangles), rays_(input.rays),
        offsets_(positions_.size() + 1), changed_(positions_.size()),
        visited_(positions_.size()), dirty_marks_(triangles_.size()) {
    source_ids_.reserve(positions_.size());
    manifold::MeshGL64 imported;
    imported.vertProperties.reserve(positions_.size() * 3);
    imported.triVerts.reserve(triangles_.size() * 3);
    imported.faceID.reserve(triangles_.size());
    for (std::size_t i = 0; i < positions_.size(); ++i) {
      bc_refit::require(source_ids_.emplace(coordinates(positions_[i]), std::uint32_t(i)).second,
                        "not-equivalent: Manifold mapping requires unique source coordinates");
      for (float component : positions_[i]) imported.vertProperties.push_back(double(component));
    }
    for (std::size_t i = 0; i < triangles_.size(); ++i) {
      valid_triangle(i);
      imported.faceID.push_back(std::uint32_t(i));
      for (auto vertex : triangles_[i]) {
        imported.triVerts.push_back(vertex);
        ++offsets_[vertex + 1];
      }
    }
    for (std::size_t i = 1; i < offsets_.size(); ++i) {
      bc_refit::require(offsets_[i] != 0, "not-equivalent: Manifold lane rejects isolated vertices");
      offsets_[i] += offsets_[i - 1];
    }
    incident_.resize(triangles_.size() * 3);
    auto cursor = offsets_;
    for (std::size_t i = 0; i < triangles_.size(); ++i)
      for (auto vertex : triangles_[i]) incident_[cursor[vertex]++] = std::uint32_t(i);
    // No Merge, Simplify, AsOriginal, alternate triangulation or geometry fallback.
    mesh_ = manifold::Manifold(imported);
    validate_import();
  }

  void execute(const std::vector<bc_refit::edit>& edits, std::vector<bc_refit::hit>& output) {
    ++frame_;
    dirty_vertices_ = edits.size();
    dirty_triangles_ = 0;
    new_keys_.clear();
    old_keys_.clear();
    old_keys_.reserve(edits.size());
    for (const auto& edit : edits) changed_[edit.vertex] = frame_;
    // Validate the whole simultaneous update before native deformation. Removing
    // old keys one at a time would incorrectly reject legitimate coordinate swaps.
    for (const auto& edit : edits) {
      const auto next = coordinates(edit.position);
      const auto previous_owner = source_ids_.find(next);
      bc_refit::require(new_keys_.insert(next).second
                            && (previous_owner == source_ids_.end()
                                || changed_[previous_owner->second] == frame_),
                        "not-equivalent: Manifold update has coincident source coordinates");
      old_keys_.push_back(coordinates(positions_[edit.vertex]));
      positions_[edit.vertex] = edit.position;
    }
    for (const auto& edit : edits) {
      for (auto i = offsets_[edit.vertex]; i < offsets_[edit.vertex + 1]; ++i) {
        const auto face = incident_[i];
        if (dirty_marks_[face] == frame_) continue;
        dirty_marks_[face] = frame_;
        ++dirty_triangles_;
        valid_triangle(face);
      }
    }
    mesh_ = mesh_.WarpBatch([&](manifold::VecView<manifold::vec3> vertices) {
      bc_refit::require(vertices.size() == positions_.size(), "not-equivalent: native warp lost vertices");
      for (auto& vertex : vertices) {
        const auto found = source_ids_.find(coordinates(vertex));
        bc_refit::require(found != source_ids_.end() && visited_[found->second] != frame_,
                          "not-equivalent: native warp lost source identity");
        const auto id = found->second;
        visited_[id] = frame_;
        vertex = native(positions_[id]);
      }
    });
    bc_refit::require(mesh_.Status() == manifold::Manifold::Error::NoError
                          && std::size_t(mesh_.NumVert()) == positions_.size()
                          && std::size_t(mesh_.NumTri()) == triangles_.size(),
                      "not-equivalent: native warp changed topology");
    for (const auto& old : old_keys_) source_ids_.erase(old);
    for (const auto& edit : edits)
      bc_refit::require(source_ids_.emplace(coordinates(edit.position), edit.vertex).second,
                        "not-equivalent: source identity collision after native warp");

    oneapi::tbb::parallel_for(std::size_t{0}, rays_.size(), [&](std::size_t i) {
      const auto& ray = rays_[i];
      const auto origin = native(ray.origin);
      // Preserve the supplied direction and bound; do not renormalize or expand.
      const auto hits = mesh_.RayCast(origin, origin + native(ray.direction) * double(ray.maximum));
      if (hits.empty()) { output[i] = {}; return; }
      const auto& hit = hits.front();
      output[i] = {true, float(hit.distance * double(ray.maximum)),
                   {float(hit.position.x), float(hit.position.y), float(hit.position.z)}};
      // Native all-hit allocation, sorting and destruction remain inside timing.
    });
  }

  std::string diagnostics() const {
    return "{\"kind\":\"NativeWarpBatchRebuild\",\"dirty_vertices\":"
           + std::to_string(dirty_vertices_) + ",\"dirty_triangles\":"
           + std::to_string(dirty_triangles_) + ",\"cumulative_rebuilds\":"
           + std::to_string(frame_) + ",\"source_identity\":\"exact-unique-coordinate-map\"}";
  }
};

int main(int argc, char** argv) {
  return bc_refit::run<manifold_refit>(argc, argv, "manifold", MANIFOLD_BENCH_REVISION,
                                     MANIFOLD_BENCH_ADAPTER_REVISION, "f64",
                                     MANIFOLD_BENCH_BUILD_CONFIGURATION,
                                     MANIFOLD_BENCH_BUILD_FLAGS);
}
