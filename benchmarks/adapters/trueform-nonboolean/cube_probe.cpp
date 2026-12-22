#include "../common/cube_bench.hpp"

#include <trueform/geometry/make_box_mesh.hpp>

int main(int argc, char** argv) {
  const auto build = [](float size) {
    return tf::make_box_mesh<int, float>(size, size, size);
  };
  const auto extract = [](const auto& native) {
    cube_probe::mesh_data output;
    for (const auto &point : native.points())
      output.vertices.push_back({point[0], point[1], point[2]});
    for (const auto &triangle : native.faces())
      output.triangles.push_back({triangle[0], triangle[1], triangle[2]});
    return output;
  };
  if (argc == 4 && std::string_view(argv[1]) == "--bench")
    return cube_probe::benchmark("trueform", TF_BENCH_TRUEFORM_REVISION,
                                 argv[2], argv[3], build, extract);
  if (argc == 5 && std::string_view(argv[1]) == "--bench-batch")
    return cube_probe::benchmark("trueform", TF_BENCH_TRUEFORM_REVISION,
                                 argv[2], argv[3], build, extract, argv[4]);
  if (argc != 1) throw std::runtime_error("usage: trueform_cube_probe [--bench SAMPLES SIZE]");
  cube_probe::begin("trueform", TF_BENCH_TRUEFORM_REVISION);
  bool first = true;
  for (const float size : {0.5f, 1.0f, 2.0f}) {
    cube_probe::emit(size, extract(build(size)), first);
    first = false;
  }
  cube_probe::end();
}
