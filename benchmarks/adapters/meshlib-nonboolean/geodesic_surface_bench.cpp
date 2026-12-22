// Development screen, not certified matrix evidence: MeshLib's
// through-triangle geodesics, the closest MeshLib analogue of BoolCompute's
// `GeodesicMode::Exact` (`exact-geodesic-screen`).
//
// - field: `MR::computeSurfaceDistances` (fast marching, "approximately
//   solving Eikonal equation", f32, maxVertUpdates = 3) from the same source
//   vertices, every copy prepared once, copies one after another.
// - path: `MR::computeGeodesicPath` (fast-marching path, then up to 100
//   `reducePath` straightening iterations: a locally shortest path, f32)
//   from the first source to TARGET.
//
// MeshLib has no exact (MMP / ICH / VTP) geodesic. The copy-0 field is
// written to FIELD_OUT as little-endian f32 per vertex (FLT_MAX unreached)
// so the error against the exact field can be measured.
//
// usage: meshlib_geodesic_surface_bench INPUT.sfp COPIES SAMPLES PATH_SAMPLES
//        FIELD_OUT TARGET SOURCE...
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRBitSet.h>
#include <MRMesh/MRMeshTriPoint.h>
#include <MRMesh/MRSurfaceDistance.h>
#include <MRMesh/MRSurfacePath.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::uint32_t read_u32(const std::vector<char>& bytes, std::size_t& offset) {
  if (offset > bytes.size() || bytes.size() - offset < 4)
    throw std::runtime_error("truncated SFP1 indexed-mesh carrier");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(bytes[offset++])) << shift;
  return value;
}

MR::Mesh read_mesh(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1 indexed-mesh carrier");
  const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  if (bytes.size() < 20 || std::string_view(bytes.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 indexed-mesh header");
  std::size_t offset = 4;
  const auto vertex_count = read_u32(bytes, offset);
  const auto face_count = read_u32(bytes, offset);
  (void)read_u32(bytes, offset);
  (void)read_u32(bytes, offset);
  if (bytes.size() != 20ULL + 12ULL * vertex_count + 12ULL * face_count)
    throw std::runtime_error("SFP1 size mismatch");
  MR::VertCoords points;
  points.resize(vertex_count);
  for (std::uint32_t index = 0; index < vertex_count; ++index) {
    MR::Vector3f point;
    point.x = std::bit_cast<float>(read_u32(bytes, offset));
    point.y = std::bit_cast<float>(read_u32(bytes, offset));
    point.z = std::bit_cast<float>(read_u32(bytes, offset));
    points[MR::VertId(int(index))] = point;
  }
  MR::Triangulation triangles;
  triangles.reserve(face_count);
  for (std::uint32_t index = 0; index < face_count; ++index) {
    const auto a = read_u32(bytes, offset);
    const auto b = read_u32(bytes, offset);
    const auto c = read_u32(bytes, offset);
    triangles.push_back({MR::VertId(int(a)), MR::VertId(int(b)), MR::VertId(int(c))});
  }
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), triangles, settings);
  if (skipped != 0 || mesh.topology.numValidVerts() != int(vertex_count))
    throw std::runtime_error("MeshLib failed to retain indexed source elements");
  return mesh;
}

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = std::size_t(std::ceil(double(values.size()) * q));
  return values[index == 0 ? 0 : index - 1];
}

template <class F>
std::vector<double> timed(F&& call, int samples, double& one_shot, int& warmups) {
  auto measure = [&]() {
    const auto start = std::chrono::steady_clock::now();
    call();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count();
  };
  one_shot = measure();
  const auto warm_start = std::chrono::steady_clock::now();
  warmups = 0;
  while (warmups < 2 || (warmups < 20 && std::chrono::steady_clock::now() - warm_start <
                                             std::chrono::milliseconds(500))) {
    measure();
    ++warmups;
  }
  std::vector<double> times;
  for (int sample = 0; sample < samples; ++sample) times.push_back(measure());
  return times;
}

void run(int argc, char** argv) {
  if (argc < 8)
    throw std::runtime_error(
        "usage: meshlib_geodesic_surface_bench INPUT.sfp COPIES SAMPLES PATH_SAMPLES "
        "FIELD_OUT TARGET SOURCE...");
  const auto copies = std::stoi(argv[2]);
  const auto samples = std::stoi(argv[3]);
  const auto path_samples = std::stoi(argv[4]);
  const std::string field_out = argv[5];
  const auto target = std::stoi(argv[6]);
  std::vector<int> sources;
  for (int index = 7; index < argc; ++index) sources.push_back(std::stoi(argv[index]));
  const auto base = read_mesh(argv[1]);
  std::vector<MR::Mesh> meshes(std::size_t(copies), base);
  MR::VertBitSet starts(base.topology.vertSize());
  for (const auto source : sources) starts.set(MR::VertId(source));

  std::vector<MR::VertScalars> fields(meshes.size());
  auto field_call = [&]() {
    for (std::size_t copy = 0; copy < meshes.size(); ++copy)
      fields[copy] = MR::computeSurfaceDistances(meshes[copy], starts);
  };
  double field_one = 0.0;
  int field_warm = 0;
  const auto field_times = timed(field_call, samples, field_one, field_warm);
  {
    std::ofstream out(field_out, std::ios::binary);
    for (int v = 0; v < base.topology.vertSize(); ++v) {
      const float value = fields.front()[MR::VertId(v)];
      out.write(reinterpret_cast<const char*>(&value), 4);
    }
  }

  const MR::MeshTriPoint start(base.topology, MR::VertId(sources.front()));
  const MR::MeshTriPoint end(base.topology, MR::VertId(target));
  double path_length = -1.0;
  std::size_t path_points = 0;
  auto path_call = [&]() {
    auto path = MR::computeGeodesicPath(meshes.front(), start, end,
                                        MR::GeodesicPathApprox::FastMarching, 100);
    if (!path) throw std::runtime_error("computeGeodesicPath failed");
    MR::Vector3f previous = base.points[MR::VertId(sources.front())];
    double length = 0.0;
    for (const auto& point : *path) {
      const auto p = base.edgePoint(point);
      length += double((p - previous).length());
      previous = p;
    }
    length += double((base.points[MR::VertId(target)] - previous).length());
    path_length = length;
    path_points = path->size() + 2;
  };
  double path_one = 0.0;
  int path_warm = 0;
  const auto path_times = timed(path_call, path_samples, path_one, path_warm);

  std::cout.precision(17);
  std::cout << "{\"library\":\"meshlib\",\"op\":\"surface-geodesic\",\"copies\":" << copies
            << ",\"vertices\":" << base.topology.numValidVerts()
            << ",\"faces\":" << base.topology.numValidFaces() << ",\"sources\":"
            << sources.size() << ",\"target\":" << target
            << ",\"field\":{\"api\":\"computeSurfaceDistances\",\"samples\":" << samples
            << ",\"warmups\":" << field_warm << ",\"one_shot_ms\":" << field_one
            << ",\"median_ms\":" << quantile(field_times, 0.5)
            << ",\"p95_ms\":" << quantile(field_times, 0.95)
            << ",\"p99_ms\":" << quantile(field_times, 0.99) << "}"
            << ",\"path\":{\"api\":\"computeGeodesicPath(FastMarching,100)\",\"samples\":"
            << path_samples << ",\"warmups\":" << path_warm << ",\"one_shot_ms\":" << path_one
            << ",\"median_ms\":" << quantile(path_times, 0.5)
            << ",\"p95_ms\":" << quantile(path_times, 0.95)
            << ",\"p99_ms\":" << quantile(path_times, 0.99) << ",\"length\":" << path_length
            << ",\"points\":" << path_points << "}}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
  return 0;
}
