// Development screen, not certified competitor-matrix evidence.
//
// meshlib_segmentation_screen INPUT.sgp COPIES SAMPLES THETA_DEGREES
//
// Prepared-topology dihedral segmentation with MeshLib's native operations:
// Mesh::findCreaseEdges(theta) followed by
// MeshComponents::getAllComponentsMap(mesh, PerEdge, &creases), the pair the
// segmentation axis admission (SEGMENTATION_AXIS_CAPABILITY.md) identified
// as MeshLib's unseeded dihedral partition. The meshes (COPIES of the SGP1
// input) are built once outside the clock, as BoolCompute's GPU screen
// prepares its assets once. One sample segments every copy. Warmup of at
// least 2 calls, up to 20 calls or 500 ms. The canonical partition (labels
// renumbered by first face occurrence) is hashed outside the clock.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshComponents.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::uint32_t read_u32(const std::vector<char>& bytes, std::size_t& offset) {
  if (bytes.size() - offset < 4) throw std::runtime_error("truncated SGP1 input");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(bytes[offset++])) << shift;
  return value;
}

MR::Mesh read_mesh(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SGP1 input");
  const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  if (bytes.size() < 20 || std::string_view(bytes.data(), 4) != "SGP1")
    throw std::runtime_error("invalid SGP1 header");
  std::size_t offset = 4;
  if (read_u32(bytes, offset) != 1) throw std::runtime_error("SGP1 version");
  const auto vertex_count = read_u32(bytes, offset);
  const auto face_count = read_u32(bytes, offset);
  if (bytes.size() != 16ULL + 12ULL * vertex_count + 12ULL * face_count + 4ULL ||
      std::string_view(bytes.data() + bytes.size() - 4, 4) != "END1")
    throw std::runtime_error("SGP1 size");
  MR::VertCoords points;
  points.resize(vertex_count);
  for (std::uint32_t i = 0; i < vertex_count; ++i) {
    float xyz[3];
    for (auto& value : xyz) value = std::bit_cast<float>(read_u32(bytes, offset));
    points[MR::VertId(int(i))] = {xyz[0], xyz[1], xyz[2]};
  }
  MR::Triangulation faces;
  faces.reserve(face_count);
  for (std::uint32_t i = 0; i < face_count; ++i) {
    const auto a = read_u32(bytes, offset), b = read_u32(bytes, offset), c = read_u32(bytes, offset);
    faces.push_back({MR::VertId(int(a)), MR::VertId(int(b)), MR::VertId(int(c))});
  }
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(points), faces, settings);
  if (skipped != 0 || mesh.topology.numValidFaces() != int(face_count))
    throw std::runtime_error("native import lost source faces");
  return mesh;
}

struct Result {
  std::vector<int> regions;
  int count = 0;
};

Result segment(const MR::Mesh& mesh, float theta) {
  const auto creases = mesh.findCreaseEdges(theta);
  auto [regions, count] =
      MR::MeshComponents::getAllComponentsMap(mesh, MR::MeshComponents::PerEdge, &creases);
  Result result;
  result.count = count;
  result.regions.resize(regions.size());
  for (std::size_t i = 0; i < regions.size(); ++i)
    result.regions[i] = int(regions[MR::FaceId(int(i))]);
  return result;
}

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  const auto index = std::size_t(std::ceil(double(values.size()) * q));
  return values[index == 0 ? 0 : index - 1];
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 5)
    throw std::runtime_error("usage: meshlib_segmentation_screen INPUT.sgp COPIES SAMPLES THETA_DEGREES");
  const int copies = std::stoi(argv[2]);
  const int samples = std::stoi(argv[3]);
  const float theta = float(std::stod(argv[4]) * 3.14159265358979323846 / 180.0);
  std::vector<MR::Mesh> meshes;
  for (int i = 0; i < copies; ++i) meshes.push_back(read_mesh(argv[1]));
  using clock = std::chrono::steady_clock;
  std::vector<double> times;
  double first = -1.0;
  int warmups = 0;
  const auto warm_start = clock::now();
  std::vector<Result> last;
  for (;;) {
    const bool warming = warmups < 2 ||
        (warmups < 20 && clock::now() - warm_start < std::chrono::milliseconds(500));
    const auto start = clock::now();
    std::vector<Result> results;
    results.reserve(meshes.size());
    for (const auto& mesh : meshes) results.push_back(segment(mesh, theta));
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    if (first < 0.0) first = ms;
    if (warming) {
      ++warmups;
    } else {
      times.push_back(ms);
    }
    if (!warming && int(times.size()) == samples) {
      last = std::move(results);
      break;
    }
  }
  // Canonical partition: labels renumbered by first face occurrence (FNV-1a).
  std::uint64_t hash = 1469598103934665603ULL;
  {
    const auto& regions = last.front().regions;
    std::vector<int> canonical(std::size_t(last.front().count), -1);
    int next = 0;
    for (const int region : regions) {
      if (canonical[std::size_t(region)] < 0) canonical[std::size_t(region)] = next++;
      const auto value = std::uint32_t(canonical[std::size_t(region)]);
      for (int shift = 0; shift < 32; shift += 8) {
        hash ^= (value >> shift) & 0xffU;
        hash *= 1099511628211ULL;
      }
    }
  }
  std::cout << std::setprecision(6) << std::fixed << "{\"library\": \"meshlib\", \"op\": \"segmentation-dihedral\", "
            << "\"meshlib_revision\": \"" << MESHLIB_BENCH_REVISION << "\", "
            << "\"triangles\": " << last.front().regions.size() << ", \"copies\": " << copies
            << ", \"regions\": " << last.front().count << ", \"canonical_fnv1a\": \"" << std::hex << hash
            << std::dec << "\", \"warmups\": " << warmups << ", \"first_ms\": " << first
            << ", \"median_ms\": " << quantile(times, 0.5) << ", \"p95_ms\": " << quantile(times, 0.95)
            << ", \"p99_ms\": " << quantile(times, 0.99) << ", \"samples\": " << times.size() << "}\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "error: " << error.what() << "\n";
  return 1;
}
