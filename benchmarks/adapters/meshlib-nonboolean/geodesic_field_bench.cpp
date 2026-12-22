// Development screen, not certified matrix evidence: MeshLib's edge-graph
// multi-source distance field (EdgePathsBuilder with the edge-length metric,
// grown until every reachable vertex is settled) on prepared meshes. This is
// the competitor lane for BoolCompute's prepared `SurfaceGeodesic` field
// (`geodesic-gpu-screen`): same SFP1 mesh, same source vertices, every copy
// prepared once. MeshLib accumulates f32 metrics; BoolCompute f64.
//
// usage: meshlib_geodesic_field_bench INPUT.sfp COPIES SAMPLES SOURCE...
#include <MRMesh/MREdgeMetric.h>
#include <MRMesh/MREdgePathsBuilder.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>

#include <algorithm>
#include <array>
#include <bit>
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

// Full field: per-vertex f32 metric (FLT_MAX when unreached).
std::vector<float> field(const MR::Mesh& mesh, const MR::EdgeMetric& metric,
                         const std::vector<int>& sources) {
  MR::EdgePathsBuilder builder(mesh.topology, metric);
  for (const auto source : sources) builder.addStart(MR::VertId(source), 0.0f);
  while (!builder.done()) builder.growOneEdge();
  std::vector<float> distances(mesh.topology.vertSize(), FLT_MAX);
  for (const auto& [vertex, info] : builder.vertPathInfoMap())
    distances[std::size_t(int(vertex))] = info.metric;
  return distances;
}

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = std::size_t(std::ceil(double(values.size()) * q));
  return values[index == 0 ? 0 : index - 1];
}

void run(int argc, char** argv) {
  if (argc < 5)
    throw std::runtime_error(
        "usage: meshlib_geodesic_field_bench INPUT.sfp COPIES SAMPLES SOURCE...");
  const auto copies = std::stoi(argv[2]);
  const auto samples = std::stoi(argv[3]);
  std::vector<int> sources;
  for (int index = 4; index < argc; ++index) sources.push_back(std::stoi(argv[index]));
  const auto base = read_mesh(argv[1]);
  std::vector<MR::Mesh> meshes(std::size_t(copies), base);
  std::vector<MR::EdgeMetric> metrics;
  for (const auto& mesh : meshes) metrics.push_back(MR::edgeLengthMetric(mesh));
  double farthest = 0.0;
  auto measure = [&]() {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> fields;
    fields.reserve(meshes.size());
    for (std::size_t copy = 0; copy < meshes.size(); ++copy)
      fields.push_back(field(meshes[copy], metrics[copy], sources));
    const auto stop = std::chrono::steady_clock::now();
    float local = 0.0f;
    for (const auto value : fields.front())
      if (value != FLT_MAX) local = std::max(local, value);
    farthest = local;
    return std::chrono::duration<double, std::milli>(stop - start).count();
  };
  const auto one_shot = measure();
  const auto warm_start = std::chrono::steady_clock::now();
  int warmups = 0;
  while (warmups < 2 ||
         (warmups < 20 && std::chrono::steady_clock::now() - warm_start <
                              std::chrono::milliseconds(500))) {
    measure();
    ++warmups;
  }
  std::vector<double> times;
  for (int sample = 0; sample < samples; ++sample) times.push_back(measure());
  std::cout.precision(17);
  std::cout << "{\"library\":\"meshlib\",\"op\":\"edge-geodesic-field\",\"copies\":"
            << copies << ",\"vertices\":" << base.topology.numValidVerts()
            << ",\"faces\":" << base.topology.numValidFaces() << ",\"sources\":"
            << sources.size() << ",\"samples\":" << samples
            << ",\"warmups\":" << warmups << ",\"farthest\":" << farthest
            << ",\"one_shot_ms\":" << one_shot
            << ",\"median_ms\":" << quantile(times, 0.5)
            << ",\"p95_ms\":" << quantile(times, 0.95)
            << ",\"p99_ms\":" << quantile(times, 0.99) << "}\n";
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
