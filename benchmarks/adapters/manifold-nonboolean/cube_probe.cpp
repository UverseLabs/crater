#include "../common/cube_bench.hpp"

#include <manifold/manifold.h>
#include <manifold/mesh.h>

int main(int argc, char** argv) {
  const auto build = [](float size) {
    return manifold::Manifold::Cube(manifold::vec3(size, size, size), true)
        .GetMeshGL();
  };
  const auto extract = [](const auto& mesh) {
    cube_probe::mesh_data output;
    for (std::size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
      const auto base = vertex * mesh.numProp;
      output.vertices.push_back({mesh.vertProperties[base],
                                 mesh.vertProperties[base + 1],
                                 mesh.vertProperties[base + 2]});
    }
    for (std::size_t triangle = 0; triangle < mesh.NumTri(); ++triangle) {
      const auto base = triangle * 3;
      output.triangles.push_back({static_cast<int>(mesh.triVerts[base]),
                                  static_cast<int>(mesh.triVerts[base + 1]),
                                  static_cast<int>(mesh.triVerts[base + 2])});
    }
    return output;
  };
  if (argc == 4 && std::string_view(argv[1]) == "--bench")
    return cube_probe::benchmark("manifold", MANIFOLD_BENCH_REVISION,
                                 argv[2], argv[3], build, extract);
  if (argc != 1) throw std::runtime_error("usage: manifold_cube_probe [--bench SAMPLES SIZE]");
  cube_probe::begin("manifold", MANIFOLD_BENCH_REVISION);
  bool first = true;
  for (const float size : {0.5f, 1.0f, 2.0f}) {
    cube_probe::emit(size, extract(build(size)), first);
    first = false;
  }
  cube_probe::end();
}
