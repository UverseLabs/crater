// Untimed native capability probe. A non-equivalent row is not a speed win.
#ifdef BC_SMOOTHING_MESHLIB
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshRelax.h>
#else
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/topology/make_vertex_link.hpp>
#include <trueform/geometry/laplacian_smoothed.hpp>
#endif
#include <oneapi/tbb/global_control.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Point = std::array<float, 3>;
using Face = std::array<int, 3>;
struct Fixture { std::string name; std::vector<Point> points; std::vector<Face> faces; };

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("usage: smoothing_probe CORPUS.txt");
  std::ifstream input(argv[1]);
  if (!input) throw std::runtime_error("cannot read corpus");
  std::vector<Fixture> fixtures;
  Fixture current;
  for (std::string line; std::getline(input,line);) {
    std::istringstream row(line);
    std::string tag, extra;
    if (!(row >> tag) || tag[0] == '#') continue;
    if (tag == "case") {
      if (!current.name.empty() || !(row >> current.name)) throw std::runtime_error("bad case");
    } else if (tag == "v") {
      Point p; if (current.name.empty() || !(row >> p[0] >> p[1] >> p[2])) throw std::runtime_error("bad vertex");
      for (float x : p) if (!std::isfinite(x)) throw std::runtime_error("nonfinite vertex");
      current.points.push_back(p);
    } else if (tag == "f") {
      Face f; if (current.name.empty() || !(row >> f[0] >> f[1] >> f[2])) throw std::runtime_error("bad face");
      current.faces.push_back(f);
    } else if (tag == "end") {
      if (current.name.empty() || current.points.empty()) throw std::runtime_error("bad end");
      for (auto f : current.faces) for (int v : f)
        if (v < 0 || std::size_t(v) >= current.points.size()) throw std::runtime_error("invalid index");
      fixtures.push_back(std::move(current)); current = {};
    } else throw std::runtime_error("unknown record");
    if (row >> extra) throw std::runtime_error("extra fields");
  }
  if (!current.name.empty() || fixtures.size() != 9) throw std::runtime_error("incomplete corpus");
  oneapi::tbb::global_control limit(oneapi::tbb::global_control::max_allowed_parallelism,16);
  unsigned checked = 0, failed = 0;
  for (auto fixture : fixtures) for (bool reorder : {false,true}) {
    auto faces = fixture.faces;
    if (reorder) { std::reverse(faces.begin(),faces.end()); for (auto& f : faces) f = {f[2],f[0],f[1]}; }
#ifdef BC_SMOOTHING_MESHLIB
    MR::Triangulation triangles;
    for (auto f : faces) triangles.push_back({MR::VertId(f[0]),MR::VertId(f[1]),MR::VertId(f[2])});
    int skipped = 0;
    MR::MeshBuilder::BuildSettings settings;
    settings.allowNonManifoldEdge = true;
    settings.skippedFaceCount = &skipped;
    auto topology = MR::MeshBuilder::fromTriangles(triangles,settings);
    bool preserved = skipped == 0 && std::size_t(topology.numValidFaces()) == faces.size();
    for (std::size_t i=0; preserved && i<faces.size(); ++i) {
      const MR::FaceId id{int(i)};
      if (!topology.hasFace(id)) { preserved = false; break; }
      const auto native = topology.getTriVerts(id);
      bool same = false;
      for (unsigned shift=0; shift<3; ++shift) {
        bool equal = true;
        for (unsigned k=0; k<3; ++k) equal = equal && int(native[k]) == faces[i][(k+shift)%3];
        same = same || equal;
      }
      preserved = preserved && same;
    }
    if (!preserved) {
      for (unsigned passes : {0,1,3,10,50}) for (float lambda : {0.0f,0.5f}) {
        ++checked; ++failed;
        std::cout << "{\"case\":\"" << fixture.name << "\",\"reordered\":" << (reorder?"true":"false")
          << ",\"passes\":" << passes << ",\"lambda\":" << lambda
          << ",\"max_error\":null,\"valid\":false,\"import_preserved\":false,\"skipped_faces\":" << skipped << "}\n";
      }
      continue;
    }
#else
    tf::polygons_buffer<int,float,3,3> mesh;
    for (auto p : fixture.points) mesh.points_buffer().emplace_back(p[0],p[1],p[2]);
    for (auto f : faces) mesh.faces_buffer().emplace_back(f[0],f[1],f[2]);
    auto link = tf::make_vertex_link(mesh.polygons());
    auto points = mesh.points() | tf::tag(link);
#endif
    std::vector<std::set<int>> neighbors(fixture.points.size());
    for (auto f : faces) for (int a : f) for (int b : f) if (a != b) neighbors[a].insert(b);
    for (unsigned passes : {0,1,3,10,50}) for (float lambda : {0.0f,0.5f}) {
      auto expected = fixture.points;
      for (unsigned pass=0; pass<passes; ++pass) {
        auto next = expected;
        for (std::size_t v=0; v<expected.size(); ++v) if (!neighbors[v].empty()) {
          for (unsigned axis=0; axis<3; ++axis) {
            float sum=0; for (int n : neighbors[v]) sum += expected[n][axis];
            next[v][axis] = expected[v][axis] + (sum / float(neighbors[v].size()) - expected[v][axis]) * lambda;
          }
        }
        expected = std::move(next);
      }
#ifdef BC_SMOOTHING_MESHLIB
      MR::VertCoords output;
      for (auto p : fixture.points) output.push_back({p[0],p[1],p[2]});
      MR::MeshRelaxParams params;
      params.iterations = int(passes);
      params.force = lambda;
      params.weights = nullptr;
      params.region = nullptr;
      params.limitNearInitial = false;
      params.hardSmoothTetrahedrons = false;
      if (!MR::relax(topology,output,params)) throw std::runtime_error("native relaxation interrupted");
      if (output.size() != expected.size()) throw std::runtime_error("changed point count");
#else
      auto output = tf::laplacian_smoothed(points,passes,lambda);
      if (output.points().size() != expected.size()) throw std::runtime_error("changed point count");
#endif
      double error = 0; bool finite = true;
      for (std::size_t v=0; v<expected.size(); ++v) for (unsigned axis=0; axis<3; ++axis) {
#ifdef BC_SMOOTHING_MESHLIB
        const double value = output[MR::VertId(int(v))][int(axis)];
#else
        const double value = output.points()[v][axis];
#endif
        finite = finite && std::isfinite(value);
        error = std::max(error,std::abs(value - expected[v][axis]));
      }
      // Diagnostic corpus-scale tolerance, not a general error bound/certificate.
      const bool valid = finite && error <= 1e-5;
      ++checked; failed += !valid;
      std::cout << "{\"case\":\"" << fixture.name << "\",\"reordered\":" << (reorder?"true":"false")
        << ",\"passes\":" << passes << ",\"lambda\":" << lambda << ",\"max_error\":" << error
        << ",\"valid\":" << (valid?"true":"false") << "}\n";
    }
  }
  std::cout << "{\"checked\":" << checked << ",\"non_equivalent\":" << failed << "}\n";
  return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
