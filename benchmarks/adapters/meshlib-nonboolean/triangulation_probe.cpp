// Untimed native MeshLib capability probe for a concave 2D contour with one
// hole. A benchmark is forbidden until the output domain clears an oracle.
#include <MRMesh/MR2DContoursTriangulation.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshTopology.h>
#include <MRMesh/MRVector2.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

MR::Contours2d read_contours(const char* path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open C2P1 fixture");
  std::string magic;
  int vertices = 0, rings = 0;
  if (!(input >> magic >> vertices >> rings) || magic != "C2P1" ||
      vertices < 3 || vertices > 1000000 || rings < 1 || rings > 10000)
    throw std::runtime_error("invalid C2P1 header");
  std::vector<MR::Vector2d> points;
  points.reserve(vertices);
  for (int index = 0; index < vertices; ++index) {
    double x = 0.0, y = 0.0;
    if (!(input >> x >> y) || !std::isfinite(x) || !std::isfinite(y))
      throw std::runtime_error("invalid C2P1 point");
    points.emplace_back(x, y);
  }
  MR::Contours2d contours;
  contours.reserve(rings);
  for (int ring_index = 0; ring_index < rings; ++ring_index) {
    int length = 0;
    if (!(input >> length) || length < 3 || length > vertices)
      throw std::runtime_error("invalid C2P1 ring length");
    MR::Contour2d contour;
    contour.reserve(static_cast<std::size_t>(length) + 1);
    for (int offset = 0; offset < length; ++offset) {
      int vertex = -1;
      if (!(input >> vertex) || vertex < 0 || vertex >= vertices)
        throw std::runtime_error("invalid C2P1 ring vertex");
      contour.push_back(points[vertex]);
    }
    contour.push_back(contour.front());
    contours.push_back(std::move(contour));
  }
  std::string extra;
  if (input >> extra) throw std::runtime_error("trailing C2P1 data");
  return contours;
}

bool same_mesh(const MR::Mesh& first, const MR::Mesh& second) {
  if (first.topology.numValidVerts() != second.topology.numValidVerts() ||
      first.topology.numValidFaces() != second.topology.numValidFaces() ||
      first.points.size() != second.points.size()) return false;
  for (const auto vertex : first.topology.getValidVerts()) {
    if (!second.topology.hasVert(vertex)) return false;
    const auto a = first.points[vertex], b = second.points[vertex];
    if (std::bit_cast<std::uint32_t>(a.x) != std::bit_cast<std::uint32_t>(b.x) ||
        std::bit_cast<std::uint32_t>(a.y) != std::bit_cast<std::uint32_t>(b.y) ||
        std::bit_cast<std::uint32_t>(a.z) != std::bit_cast<std::uint32_t>(b.z))
      return false;
  }
  for (const auto face : first.topology.getValidFaces()) {
    if (!second.topology.hasFace(face)) return false;
    const auto a = first.topology.getTriVerts(face);
    const auto b = second.topology.getTriVerts(face);
    if (a[0] != b[0] || a[1] != b[1] || a[2] != b[2]) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  try {
    if (argc != 2 && argc != 3)
      throw std::runtime_error("usage: meshlib_triangulation_probe FIXTURE.c2p [SAMPLES]");
    int samples = 0;
    if (argc == 3) {
      const std::string text(argv[2]);
      if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("invalid sample count");
      samples = std::stoi(text);
      if (samples < 1 || samples > 10000) throw std::runtime_error("samples outside 1..10000");
    }
    const auto contours = read_contours(argv[1]);
    using Clock = std::chrono::steady_clock;
    const auto first_tick = Clock::now();
    const auto mesh = MR::PlanarTriangulation::triangulateContours(contours);
    const double one_shot_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - first_tick).count();
    std::vector<double> warm_ms;
    warm_ms.reserve(samples);
    for (int index = 0; index < samples + (samples ? 20 : 0); ++index) {
      const auto tick = Clock::now();
      const auto next = MR::PlanarTriangulation::triangulateContours(contours);
      const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - tick).count();
      if (!same_mesh(mesh, next)) throw std::runtime_error("nondeterministic triangulation output");
      if (index >= 20) warm_ms.push_back(elapsed);
    }
    std::vector<int> compact(mesh.points.size(), -1);
    std::vector<std::array<double, 2>> points;
    for (const auto vertex : mesh.topology.getValidVerts()) {
      const auto& point = mesh.points[vertex];
      compact[static_cast<std::size_t>(int(vertex))] = static_cast<int>(points.size());
      points.push_back({point.x, point.y});
    }
    std::vector<std::array<int, 3>> triangles;
    double signed_area = 0.0;
    std::map<std::pair<int, int>, std::pair<int, int>> edge_uses;
    int negative_faces = 0;
    for (const auto face : mesh.topology.getValidFaces()) {
      const auto ids = mesh.topology.getTriVerts(face);
      triangles.push_back({compact[static_cast<std::size_t>(int(ids[0]))],
                           compact[static_cast<std::size_t>(int(ids[1]))],
                           compact[static_cast<std::size_t>(int(ids[2]))]});
      const auto a = mesh.points[ids[0]];
      const auto b = mesh.points[ids[1]];
      const auto c = mesh.points[ids[2]];
      const double area = 0.5 * ((double(b.x) - a.x) * (double(c.y) - a.y) -
                                 (double(b.y) - a.y) * (double(c.x) - a.x));
      signed_area += area;
      if (area <= 0.0) ++negative_faces;
      for (int corner = 0; corner < 3; ++corner) {
        const int from = int(ids[corner]), to = int(ids[(corner + 1) % 3]);
        auto& [count, balance] = edge_uses[std::minmax(from, to)];
        ++count;
        balance += from < to ? 1 : -1;
      }
    }
    int boundary = 0, non_manifold = 0, direction_conflict = 0;
    for (const auto& [_, use] : edge_uses) {
      if (use.first == 1) ++boundary;
      else if (use.first != 2) ++non_manifold;
      else if (use.second != 0) ++direction_conflict;
    }
    std::cout << std::setprecision(17)
              << "{\"schema\":\"photonmesh-triangulation-screen-1\",\"library\":\"meshlib\""
              << ",\"samples\":" << samples
              << ",\"warmups\":" << (samples ? 20 : 0)
              << ",\"one_shot_ms\":" << one_shot_ms
              << ",\"vertices\":" << mesh.topology.numValidVerts()
              << ",\"triangles\":" << mesh.topology.numValidFaces()
              << ",\"area\":" << signed_area
              << ",\"boundary_edges\":" << boundary
              << ",\"non_manifold_edges\":" << non_manifold
              << ",\"direction_conflicts\":" << direction_conflict
              << ",\"nonpositive_triangles\":" << negative_faces
              << ",\"points\":[";
    for (std::size_t index = 0; index < points.size(); ++index) {
      if (index) std::cout << ',';
      std::cout << '[' << points[index][0] << ',' << points[index][1] << ']';
    }
    std::cout << "],\"faces\":[";
    for (std::size_t index = 0; index < triangles.size(); ++index) {
      if (index) std::cout << ',';
      std::cout << '[' << triangles[index][0] << ',' << triangles[index][1]
                << ',' << triangles[index][2] << ']';
    }
    std::cout << "],\"warm_ms\":[";
    for (std::size_t index = 0; index < warm_ms.size(); ++index) {
      if (index) std::cout << ',';
      std::cout << warm_ms[index];
    }
    std::cout << "]}\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
