// Correctness-only projection of native half-edge records. No timings.
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/topology/half_edges.hpp>
#include <oneapi/tbb/global_control.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned read_count(std::istream &input, unsigned maximum) {
  std::string token;
  if (!(input >> token)) throw std::runtime_error("truncated input");
  unsigned result = 0;
  const auto parsed = std::from_chars(token.data(), token.data() + token.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || result > maximum)
    throw std::runtime_error("invalid unsigned input or resource limit");
  return result;
}

int main(int argc, char**) {
  try {
    if (argc != 1) throw std::runtime_error("probe takes stdin only");
    std::string input(8000001, '\0');
    std::cin.read(input.data(), std::streamsize(input.size()));
    const auto bytes = std::cin.gcount();
    if (bytes > 8000000) throw std::runtime_error("input too large");
    if (!std::cin.eof() && std::cin.fail()) throw std::runtime_error("input read failed");
    input.resize(std::size_t(bytes));
    std::istringstream tokens(input);
    const auto vertices = read_count(tokens, 10000), faces = read_count(tokens, 100000);
    if (!vertices || !faces) throw std::runtime_error("nonempty indexed mesh required");
    tf::polygons_buffer<int, float, 3, 3> mesh;
    mesh.points_buffer().allocate(vertices);
    mesh.faces_buffer().allocate(faces);
    for (unsigned vertex = 0; vertex < vertices; ++vertex)
      for (unsigned axis = 0; axis < 3; ++axis)
        mesh.points_buffer()[vertex][axis] = axis == 0 ? float(vertex) : 0.0f;
    for (unsigned face = 0; face < faces; ++face)
      for (unsigned corner = 0; corner < 3; ++corner)
        mesh.faces_buffer()[face][corner] = int(read_count(tokens, vertices - 1));
    std::string trailing;
    if (tokens >> trailing) throw std::runtime_error("trailing input");

    oneapi::tbb::global_control threads(
        oneapi::tbb::global_control::max_allowed_parallelism, 16);
    const tf::half_edges<int> topology(mesh.polygons());
    const auto records = topology.half_edges_data();
    if (records.size() % 2 != 0) throw std::runtime_error("incomplete native half-edge pairs");
    using Use = std::array<std::uint32_t, 3>;
    std::vector<Use> uses;
    uses.reserve(std::size_t(faces) * 3);
    // Only native records provide endpoints and source-face IDs. Never fill
    // missing uses from input triangles or deduplicate repeated source uses.
    for (std::size_t i = 0; i < records.size(); ++i) {
      const auto &record = records[i];
      if (record.face < 0) continue; // synthetic boundary/fault/non-manifold side
      const auto a = record.vertex, b = records[i ^ 1].vertex;
      if (a < 0 || b < 0 || unsigned(a) >= vertices || unsigned(b) >= vertices ||
          unsigned(record.face) >= faces)
        throw std::runtime_error("native topology produced out-of-range source IDs");
      uses.push_back({std::uint32_t(std::min(a, b)), std::uint32_t(std::max(a, b)),
                      std::uint32_t(record.face)});
    }
    std::sort(uses.begin(), uses.end());
    std::vector<std::array<std::uint32_t, 2>> edges;
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::uint32_t> face_ids;
    for (const auto &use : uses) {
      const std::array<std::uint32_t, 2> edge{use[0], use[1]};
      if (edges.empty() || edge != edges.back()) {
        if (!edges.empty()) offsets.push_back(face_ids.size());
        edges.push_back(edge);
      }
      face_ids.push_back(use[2]);
    }
    if (!edges.empty()) offsets.push_back(face_ids.size());

    std::cout << "{\"schema\":\"boolcompute-adjacency-probe-1\",\"library\":\"trueform\","
              << "\"library_revision\":\"" << TF_BENCH_TRUEFORM_REVISION << "\","
              << "\"source_vertices\":" << vertices << ",\"source_faces\":" << faces
              << ",\"native_half_edge_count\":" << records.size() << ",\"edges\":[";
    for (std::size_t i = 0; i < edges.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << '[' << edges[i][0] << ',' << edges[i][1] << ']';
    }
    std::cout << "],\"offsets\":[";
    for (std::size_t i = 0; i < offsets.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << offsets[i];
    }
    std::cout << "],\"face_ids\":[";
    for (std::size_t i = 0; i < face_ids.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << face_ids[i];
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
