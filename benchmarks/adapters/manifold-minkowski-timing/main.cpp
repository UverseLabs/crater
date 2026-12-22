// Development timing probe (not certified matrix evidence): Manifold's
// convex-convex MinkowskiSum on the minkowski-gpu-screen fixtures.
//
// manifold_minkowski_timing LEFT.obj RIGHT.obj COPIES SAMPLES WARMUPS
//
// Lanes (one JSON object on stdout):
// - "native-full": Manifold::Hull of both point sets, MinkowskiSum, GetMeshGL
//   (the unprepared operation from raw points);
// - "native-prepared": MinkowskiSum of prebuilt operand hulls and GetMeshGL
//   (comparable to BoolCompute's prepared operands).
// Each sample runs COPIES operations. The pinned convex-convex path hulls
// every pairwise vertex sum and unions the first operand (contained in the
// sum because the tool contains the origin).
#include <manifold/manifold.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using manifold::Manifold;
using manifold::MeshGL;
using manifold::vec3;

static std::vector<vec3> read_obj(const char* path) {
  std::ifstream input(path);
  std::vector<vec3> points;
  std::string line;
  while (std::getline(input, line)) {
    if (line.size() > 2 && line[0] == 'v' && line[1] == ' ') {
      std::istringstream fields(line.substr(2));
      float x, y, z;
      fields >> x >> y >> z;
      points.push_back(vec3(x, y, z));
    }
  }
  return points;
}

static double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void print_lane(const char* name, double first, std::vector<double> samples, bool last) {
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  auto quantile = [&](double q) {
    size_t index = static_cast<size_t>(std::ceil(sorted.size() * q));
    return sorted[index == 0 ? 0 : index - 1];
  };
  std::printf("  \"%s\": {\"first_ms\": %.4f, \"median_ms\": %.4f, \"p95_ms\": %.4f, \"p99_ms\": %.4f, \"samples_ms\": [",
              name, first, quantile(0.5), quantile(0.95), quantile(0.99));
  for (size_t i = 0; i < samples.size(); ++i) std::printf("%s%.4f", i ? ", " : "", samples[i]);
  std::printf("]}%s\n", last ? "" : ",");
}

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(stderr, "usage: LEFT.obj RIGHT.obj COPIES SAMPLES WARMUPS\n");
    return 2;
  }
  const auto left = read_obj(argv[1]);
  const auto right = read_obj(argv[2]);
  const int copies = std::atoi(argv[3]);
  const int samples = std::atoi(argv[4]);
  const int warmups = std::atoi(argv[5]);
  size_t result_vertices = 0;
  int status = 0;
  auto lane = [&](bool prepared, double& first, std::vector<double>& times) {
    Manifold a = Manifold::Hull(left);
    Manifold b = Manifold::Hull(right);
    a.NumVert();
    b.NumVert();
    for (int sample = 0; sample < warmups + samples; ++sample) {
      double start = now_ms();
      for (int copy = 0; copy < copies; ++copy) {
        Manifold sum;
        if (prepared) {
          sum = a.MinkowskiSum(b);
        } else {
          sum = Manifold::Hull(left).MinkowskiSum(Manifold::Hull(right));
        }
        MeshGL mesh = sum.GetMeshGL();
        result_vertices = mesh.NumVert();
        status |= static_cast<int>(sum.Status());
      }
      double elapsed = now_ms() - start;
      if (sample == 0) first = elapsed;
      if (sample >= warmups) times.push_back(elapsed);
    }
  };
  double full_first = 0, prepared_first = 0;
  std::vector<double> full, prepared;
  lane(false, full_first, full);
  lane(true, prepared_first, prepared);
  std::printf("{\n  \"library\": \"manifold\", \"left_points\": %zu, \"right_points\": %zu, \"copies\": %d,\n",
              left.size(), right.size(), copies);
  std::printf("  \"result_vertices\": %zu, \"status\": %d,\n", result_vertices, status);
  print_lane("native-full", full_first, full, false);
  print_lane("native-prepared", prepared_first, prepared, true);
  std::printf("}\n");
  return 0;
}
