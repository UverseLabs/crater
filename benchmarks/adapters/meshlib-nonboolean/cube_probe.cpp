#include "../common/cube_bench.hpp"

#include <MRMesh/MRCube.h>
#include <MRMesh/MRMesh.h>

#include <stdexcept>

int main(int argc, char** argv) {
  const auto build = [](float size) {
    return MR::makeCube(MR::Vector3f::diagonal(size),
                        MR::Vector3f::diagonal(-size * 0.5f));
  };
  const auto extract = [](const auto& native) {
    cube_probe::mesh_data output;
    std::vector<int> compact(native.points.size(), -1);
    for (const auto vertex : native.topology.getValidVerts()) {
      const auto &point = native.points[vertex];
      compact[static_cast<std::size_t>(int(vertex))] =
          static_cast<int>(output.vertices.size());
      output.vertices.push_back({point.x, point.y, point.z});
    }
    for (const auto face : native.topology.getValidFaces()) {
      const auto vertices = native.topology.getTriVerts(face);
      std::array<int, 3> triangle;
      for (int corner = 0; corner < 3; ++corner) {
        triangle[corner] = compact[static_cast<std::size_t>(int(vertices[corner]))];
        if (triangle[corner] < 0) throw std::runtime_error("invalid cube vertex");
      }
      output.triangles.push_back(triangle);
    }
    return output;
  };
  if (argc == 4 && std::string_view(argv[1]) == "--bench")
    return cube_probe::benchmark("meshlib", MESHLIB_BENCH_REVISION,
                                 argv[2], argv[3], build, extract);
  if (argc != 1) throw std::runtime_error("usage: meshlib_cube_probe [--bench SAMPLES SIZE]");
  cube_probe::begin("meshlib", MESHLIB_BENCH_REVISION);
  bool first = true;
  for (const float size : {0.5f, 1.0f, 2.0f}) {
    cube_probe::emit(size, extract(build(size)), first);
    first = false;
  }
  cube_probe::end();
}
