// Correctness-only native API probe. No timings or performance claims.
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/topology/make_k_rings.hpp>
#include <trueform/topology/make_vertex_link.hpp>
#include <oneapi/tbb/global_control.h>
#include <algorithm>
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned read_count(unsigned maximum) {
  std::string token;
  if (!(std::cin >> token)) throw std::runtime_error("truncated input");
  unsigned result = 0;
  const auto parsed = std::from_chars(token.data(), token.data() + token.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || result > maximum)
    throw std::runtime_error("invalid unsigned input or resource limit");
  return result;
}

int main(int argc, char**) {
  try {
    if (argc != 1) throw std::runtime_error("probe takes stdin only");
    const auto vertices = read_count(10000), faces = read_count(100000);
    const auto rings = read_count(8), inclusive = read_count(1);
    if (!vertices || !faces) throw std::runtime_error("empty mesh unsupported by shared contract");
    tf::polygons_buffer<int, float, 3, 3> mesh;
    mesh.points_buffer().allocate(vertices);
    mesh.faces_buffer().allocate(faces);
    for (unsigned v = 0; v < vertices; ++v)
      for (unsigned axis = 0; axis < 3; ++axis)
        mesh.points_buffer()[v][axis] = axis == 0 ? float(v) : 0.0f;
    for (unsigned f = 0; f < faces; ++f)
      for (unsigned corner = 0; corner < 3; ++corner)
        mesh.faces_buffer()[f][corner] = int(read_count(vertices - 1));
    std::string trailing;
    if (std::cin >> trailing) throw std::runtime_error("trailing input");
    oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);
    const auto link = tf::make_vertex_link(mesh.polygons());
    const auto result = tf::make_k_rings(link, rings, inclusive != 0);
    if (result.size() != vertices) throw std::runtime_error("source vertex identity lost");
    std::cout << "{\"schema\":\"boolcompute-neighborhood-probe-1\",\"library\":\"trueform\","
              << "\"library_revision\":\"" << TF_BENCH_TRUEFORM_REVISION << "\","
              << "\"rings\":" << rings << ",\"include_center\":" << (inclusive ? "true" : "false")
              << ",\"neighbors\":[";
    for (unsigned v = 0; v < vertices; ++v) {
      auto block = result[v];
      std::vector<int> ids(block.begin(), block.end());
      std::sort(ids.begin(), ids.end());
      // Do not repair/deduplicate native output: the oracle must catch differences.
      if (v) std::cout << ',';
      std::cout << '[';
      for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << ids[i];
      }
      std::cout << ']';
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
