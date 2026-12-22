// Development screen: MeshLib's native batch projector
// (PointsToMeshProjector::findProjections, TBB-parallel) over a dense grid,
// the competitor of the GPU unsigned distance map. Not certified evidence.
//
// meshlib_distance_grid_bench INPUT.sfp DIM COPIES SAMPLES OUTPUT.f32
//
// The grid spans the mesh bounds padded by 10% of their diagonal on every
// side (the distance-map-gpu-screen domain), DIM samples per axis, X fastest.
// COPIES independently prepared meshes are projected per timed call; each
// call ends with the owned f32 distance vectors on the CPU.
#include <MRMesh/MRAABBTree.h>
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshProject.h>
#include <MRMesh/MRPointsToMeshProjector.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::uint32_t read_u32(const std::vector<char>& data, std::size_t& cursor) {
  if (cursor > data.size() || data.size() - cursor < 4) throw std::runtime_error("truncated SFP1");
  std::uint32_t result = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    result |= std::uint32_t(static_cast<unsigned char>(data[cursor++])) << shift;
  return result;
}

double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = static_cast<std::size_t>(std::ceil(values.size() * q));
  return values[index == 0 ? 0 : index - 1];
}

void run(int argc, char** argv) {
  if (argc != 6)
    throw std::runtime_error("usage: meshlib_distance_grid_bench INPUT.sfp DIM COPIES SAMPLES OUTPUT.f32");
  const int dim = std::stoi(argv[2]);
  const int copies = std::stoi(argv[3]);
  const int samples = std::stoi(argv[4]);
  if (dim < 2 || dim > 512 || copies < 1 || copies > 64 || samples < 1 || samples > 10000)
    throw std::runtime_error("arguments outside bounds");
  std::ifstream input(argv[1], std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1");
  const std::vector<char> data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (data.size() < 20 || std::string_view(data.data(), 4) != "SFP1") throw std::runtime_error("bad SFP1");
  std::size_t cursor = 4;
  const auto vertices = read_u32(data, cursor);
  const auto faces = read_u32(data, cursor);
  (void)read_u32(data, cursor);
  (void)read_u32(data, cursor);
  if (data.size() != 20ULL + 12ULL * vertices + 12ULL * faces) throw std::runtime_error("bad SFP1 size");
  MR::VertCoords points(vertices);
  MR::Vector3f low{FLT_MAX, FLT_MAX, FLT_MAX}, high{-FLT_MAX, -FLT_MAX, -FLT_MAX};
  for (std::uint32_t i = 0; i < vertices; ++i) {
    MR::Vector3f p{std::bit_cast<float>(read_u32(data, cursor)), std::bit_cast<float>(read_u32(data, cursor)),
                   std::bit_cast<float>(read_u32(data, cursor))};
    points[MR::VertId(static_cast<int>(i))] = p;
    for (int axis = 0; axis < 3; ++axis) {
      low[axis] = std::min(low[axis], p[axis]);
      high[axis] = std::max(high[axis], p[axis]);
    }
  }
  MR::Triangulation triangles;
  triangles.reserve(faces);
  for (std::uint32_t i = 0; i < faces; ++i) {
    const auto a = read_u32(data, cursor), b = read_u32(data, cursor), c = read_u32(data, cursor);
    triangles.push_back({MR::VertId(static_cast<int>(a)), MR::VertId(static_cast<int>(b)),
                         MR::VertId(static_cast<int>(c))});
  }
  double diagonal = 0;
  for (int axis = 0; axis < 3; ++axis) diagonal += double(high[axis] - low[axis]) * double(high[axis] - low[axis]);
  diagonal = std::sqrt(diagonal);
  const double padding = 0.1 * diagonal;
  std::vector<MR::Vector3f> grid;
  grid.reserve(std::size_t(dim) * dim * dim);
  for (int z = 0; z < dim; ++z)
    for (int y = 0; y < dim; ++y)
      for (int x = 0; x < dim; ++x) {
        const int index[3] = {x, y, z};
        MR::Vector3f p;
        for (int axis = 0; axis < 3; ++axis) {
          const double minimum = double(low[axis]) - padding, maximum = double(high[axis]) + padding;
          p[axis] = float(minimum + (maximum - minimum) * index[axis] / (dim - 1));
        }
        grid.push_back(p);
      }

  using Clock = std::chrono::steady_clock;
  std::vector<MR::Mesh> meshes;
  std::vector<MR::PointsToMeshProjector> projectors(copies);
  const auto prepare_start = Clock::now();
  for (int copy = 0; copy < copies; ++copy) {
    int skipped = 0;
    MR::MeshBuilder::BuildSettings settings;
    settings.skippedFaceCount = &skipped;
    meshes.push_back(MR::Mesh::fromTriangles(MR::VertCoords(points), triangles, settings));
    if (skipped != 0) throw std::runtime_error("MeshLib skipped faces");
  }
  for (int copy = 0; copy < copies; ++copy) {
    (void)meshes[copy].getAABBTree();
    projectors[copy].updateMeshData(&meshes[copy]);
  }
  const double prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - prepare_start).count();

  std::vector<std::vector<float>> outputs(copies);
  const auto produce = [&]() {
    for (int copy = 0; copy < copies; ++copy) {
      std::vector<MR::MeshProjectionResult> result;
      projectors[copy].findProjections(result, grid, nullptr, nullptr, FLT_MAX, 0.0f);
      std::vector<float> values(result.size());
      for (std::size_t i = 0; i < result.size(); ++i) values[i] = std::sqrt(result[i].distSq);
      outputs[copy] = std::move(values);
    }
  };
  auto start = Clock::now();
  produce();
  const double one_shot_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  // Warmup: at least 3 calls and 500 ms.
  const auto warm_start = Clock::now();
  for (int i = 0; i < 3 || Clock::now() - warm_start < std::chrono::milliseconds(500); ++i) produce();
  std::vector<double> times;
  for (int i = 0; i < samples; ++i) {
    start = Clock::now();
    produce();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  if (std::filesystem::exists(argv[5])) throw std::runtime_error("refusing to overwrite output");
  std::ofstream out(argv[5], std::ios::binary);
  out.write(reinterpret_cast<const char*>(outputs[0].data()), std::streamsize(outputs[0].size() * 4));
  std::cout << std::setprecision(9) << "{\"schema\":\"photonmesh-meshlib-distance-grid-1\",\"library\":\"meshlib\","
            << "\"api\":\"PointsToMeshProjector::findProjections\",\"vertices\":" << vertices
            << ",\"faces\":" << faces << ",\"dim\":" << dim << ",\"copies\":" << copies
            << ",\"samples\":" << samples << ",\"prepare_ms\":" << prepare_ms
            << ",\"one_shot_ms\":" << one_shot_ms << ",\"median_ms\":" << quantile(times, 0.5)
            << ",\"p95_ms\":" << quantile(times, 0.95) << ",\"p99_ms\":" << quantile(times, 0.99)
            << ",\"revision\":\"" << MESHLIB_BENCH_REVISION << "\"}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
