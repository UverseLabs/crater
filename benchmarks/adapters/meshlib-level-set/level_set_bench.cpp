// Development screen: MeshLib marchingCubesAsTriMesh (pinned MRVoxels source,
// TBB-parallel) over dense f32 volumes, the competitor of the GPU level-set
// extraction. Not certified evidence.
//
// meshlib_level_set_bench DIM SAMPLES VOLUME.f32 [VOLUME.f32 ...]
//
// Each volume is DIM^3 little-endian f32 samples, X fastest, spanning
// [-1,1]^3 (`level-set-gpu-screen export`). One timed call extracts every
// volume at iso 0 (negative inside) and ends with owned TriMesh outputs.
// SimpleVolume samples sit at origin + (index + 0.5) * voxelSize, so the
// origin is shifted by half a voxel (LEVEL_SET_DENSE_PREFLIGHT.md).
#include "MRMarchingCubes.h"
#include "MRVoxelsVolume.h"

#include <MRMesh/MRTriMesh.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
double quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = static_cast<std::size_t>(std::ceil(values.size() * q));
  return values[index == 0 ? 0 : index - 1];
}

void run(int argc, char** argv) {
  if (argc < 4) throw std::runtime_error("usage: meshlib_level_set_bench DIM SAMPLES VOLUME.f32...");
  const int dim = std::stoi(argv[1]);
  const int samples = std::stoi(argv[2]);
  if (dim < 2 || dim > 512 || samples < 1 || samples > 10000) throw std::runtime_error("arguments outside bounds");
  const std::size_t count = std::size_t(dim) * dim * dim;
  std::vector<MR::SimpleVolume> volumes;
  for (int arg = 3; arg < argc; ++arg) {
    std::ifstream input(argv[arg], std::ios::binary);
    if (!input) throw std::runtime_error("cannot open volume");
    MR::SimpleVolume volume;
    volume.dims = MR::Vector3i(dim, dim, dim);
    const float spacing = 2.0f / float(dim - 1);
    volume.voxelSize = MR::Vector3f(spacing, spacing, spacing);
    volume.data.resize(count);
    input.read(reinterpret_cast<char*>(volume.data.data()), std::streamsize(count * 4));
    if (!input || input.peek() != EOF) throw std::runtime_error("volume size mismatch");
    volumes.push_back(std::move(volume));
  }
  MR::MarchingCubesParams params;
  const float origin = -1.0f - 1.0f / float(dim - 1);
  params.origin = MR::Vector3f(origin, origin, origin);
  params.iso = 0.0f;
  params.lessInside = true;
  params.cachingMode = MR::MarchingCubesParams::CachingMode::None;

  std::vector<MR::TriMesh> outputs(volumes.size());
  const auto produce = [&]() {
    for (std::size_t copy = 0; copy < volumes.size(); ++copy) {
      auto result = MR::marchingCubesAsTriMesh(volumes[copy], params);
      if (!result) throw std::runtime_error("marching cubes failed");
      outputs[copy] = std::move(*result);
    }
  };
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  produce();
  const double one_shot_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  const auto warm_start = Clock::now();
  for (int i = 0; i < 3 || Clock::now() - warm_start < std::chrono::milliseconds(500); ++i) produce();
  std::vector<double> times;
  for (int i = 0; i < samples; ++i) {
    start = Clock::now();
    produce();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::cout << std::setprecision(9) << "{\"schema\":\"boolcompute-meshlib-level-set-1\",\"library\":\"meshlib\","
            << "\"api\":\"marchingCubesAsTriMesh(SimpleVolume)\",\"dim\":" << dim
            << ",\"copies\":" << volumes.size() << ",\"samples\":" << samples
            << ",\"vertices\":" << outputs[0].points.size() << ",\"triangles\":" << outputs[0].tris.size()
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
