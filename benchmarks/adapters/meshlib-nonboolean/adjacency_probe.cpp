// Correctness-only native edge/face projection. No repair or timing claims.
#include <MRMesh/MRMeshBuilder.h>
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
    MR::Triangulation triangles;
    triangles.reserve(faces);
    for (unsigned face = 0; face < faces; ++face) {
      std::array<MR::VertId, 3> triangle;
      for (auto &vertex : triangle) vertex = MR::VertId(int(read_count(tokens, vertices - 1)));
      triangles.push_back(triangle);
    }
    std::string trailing;
    if (tokens >> trailing) throw std::runtime_error("trailing input");
    oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 16);
    int skipped = 0;
    MR::MeshBuilder::BuildSettings settings;
    settings.allowNonManifoldEdge = true;
    settings.skippedFaceCount = &skipped;
    const auto topology = MR::MeshBuilder::fromTriangles(triangles, settings);
    if (skipped != 0) throw std::runtime_error("MeshLib skipped " + std::to_string(skipped) + " source faces; not equivalent");
    using Use = std::array<std::uint32_t, 3>;
    std::vector<Use> uses;
    uses.reserve(std::size_t(faces) * 3);
    for (std::size_t i = 0; i < topology.edgeSize(); ++i) {
      const MR::EdgeId edge(static_cast<int>(i));
      const auto face = topology.left(edge);
      if (!face.valid()) continue;
      const int a = int(topology.org(edge)), b = int(topology.dest(edge));
      if (a < 0 || b < 0 || unsigned(a) >= vertices || unsigned(b) >= vertices || unsigned(int(face)) >= faces)
        throw std::runtime_error("native topology produced out-of-range source IDs");
      uses.push_back({std::uint32_t(std::min(a, b)), std::uint32_t(std::max(a, b)), std::uint32_t(int(face))});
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
    std::cout << "{\"schema\":\"boolcompute-adjacency-probe-1\",\"library\":\"meshlib\",\"library_revision\":\""
              << MESHLIB_BENCH_REVISION << "\",\"source_vertices\":" << vertices
              << ",\"source_faces\":" << faces << ",\"native_half_edge_count\":" << topology.edgeSize() << ",\"edges\":[";
    for (std::size_t i = 0; i < edges.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << '[' << edges[i][0] << ',' << edges[i][1] << ']';
    }
    std::cout << "],\"offsets\":[";
    for (std::size_t i = 0; i < offsets.size(); ++i) { if (i) std::cout << ','; std::cout << offsets[i]; }
    std::cout << "],\"face_ids\":[";
    for (std::size_t i = 0; i < face_ids.size(); ++i) { if (i) std::cout << ','; std::cout << face_ids[i]; }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
