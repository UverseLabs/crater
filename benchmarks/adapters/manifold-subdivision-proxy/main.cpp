// Development screen, not certified matrix evidence.
//
// manifold_subdivision_proxy FIXTURE.bin MODE COPIES SAMPLES
//
// Times Manifold's nearest counterparts of BoolCompute's subdivision step on
// the screens' deformed-sphere fixture (written by
// `loop-subdivision-gpu-screen` with BOOLCOMPUTE_SCREEN_DUMP):
// - MODE midpoint: `Refine(2)`, one shared midpoint per edge and four
//   children per triangle (the certified matrix's
//   subdivision_midpoint_refine2 operation);
// - MODE smooth: `SmoothOut().Refine(2)`, Manifold's smooth 1-to-4
//   refinement. It is not Loop subdivision: Manifold places new and old
//   vertices on tangent-based Bezier patches, not Loop's masks. It is the
//   nearest smooth 1-to-4 refinement among Trueform (none), MeshLib (edge
//   splitting by length) and Manifold.
// The timed scope starts from an imported Manifold and ends with the
// materialized MeshGL. One-hit is the first COPIES calls; then one untimed
// warmup and SAMPLES samples of COPIES calls each.
#include <manifold/manifold.h>
#include <manifold/version.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double Quantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  size_t rank = static_cast<size_t>(std::ceil(values.size() * q));
  return values[rank == 0 ? 0 : rank - 1];
}

manifold::MeshGL ReadFixture(const char* path) {
  std::ifstream input(path, std::ios::binary);
  uint32_t counts[2] = {};
  input.read(reinterpret_cast<char*>(counts), sizeof(counts));
  manifold::MeshGL mesh;
  mesh.numProp = 3;
  mesh.vertProperties.resize(size_t{counts[0]} * 3);
  mesh.triVerts.resize(size_t{counts[1]} * 3);
  input.read(reinterpret_cast<char*>(mesh.vertProperties.data()),
             mesh.vertProperties.size() * sizeof(float));
  input.read(reinterpret_cast<char*>(mesh.triVerts.data()),
             mesh.triVerts.size() * sizeof(uint32_t));
  if (!input) throw std::runtime_error("truncated fixture");
  return mesh;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) {
      std::fprintf(stderr, "usage: manifold_subdivision_proxy FIXTURE.bin midpoint|smooth COPIES SAMPLES\n");
      return 2;
    }
    const std::string mode = argv[2];
    const bool smooth = mode == "smooth";
    if (!smooth && mode != "midpoint") throw std::runtime_error("unknown mode");
    const int copies = std::stoi(argv[3]);
    const int samples = std::stoi(argv[4]);
    const manifold::MeshGL fixture = ReadFixture(argv[1]);
    const size_t triangles = fixture.NumTri();
    const manifold::Manifold source(fixture);
    if (source.Status() != manifold::Manifold::Error::NoError) {
      throw std::runtime_error("fixture is not a valid manifold");
    }
    auto step = [&]() {
      const manifold::Manifold refined = smooth ? source.SmoothOut().Refine(2) : source.Refine(2);
      manifold::MeshGL output = refined.GetMeshGL();
      if (output.NumTri() != triangles * 4) throw std::runtime_error("refinement changed the 1-to-4 count");
      return output.NumVert();
    };
    using Clock = std::chrono::steady_clock;
    auto timed = [&]() {
      const auto start = Clock::now();
      size_t vertices = 0;
      for (int copy = 0; copy < copies; ++copy) vertices += step();
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      return std::make_pair(ms, vertices / copies);
    };
    const auto [one_hit, output_vertices] = timed();
    timed();
    std::vector<double> times;
    for (int sample = 0; sample < samples; ++sample) times.push_back(timed().first);
    std::printf(
        "{\"kind\": \"development-screen-not-certified\", \"library\": \"Manifold %d.%d.%d (0d9abcd)\", "
        "\"mode\": \"%s\", \"copies\": %d, \"vertices\": %zu, \"output_vertices\": %zu, "
        "\"one_hit_ms\": %.4f, \"samples\": %d, \"median_ms\": %.4f, \"p95_ms\": %.4f, \"p99_ms\": %.4f}\n",
        MANIFOLD_VERSION_MAJOR, MANIFOLD_VERSION_MINOR, MANIFOLD_VERSION_PATCH, mode.c_str(), copies,
        static_cast<size_t>(fixture.NumVert()), output_vertices, one_hit, samples, Quantile(times, 0.5),
        Quantile(times, 0.95), Quantile(times, 0.99));
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
