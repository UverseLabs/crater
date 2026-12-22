#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Owned common output. Never reconstruct missing native incidences from input.
struct adjacency_csr {
  std::uint64_t source_vertices{}, source_faces{};
  std::vector<std::array<std::uint32_t, 2>> edges;
  std::vector<std::uint64_t> offsets{0};
  std::vector<std::uint32_t> face_ids;
};
inline auto pack_adjacency_uses(std::vector<std::array<std::uint32_t, 3>> uses,
                               std::uint64_t vertices, std::uint64_t faces)
    -> adjacency_csr {
  if (uses.size() != faces * 3)
    throw std::runtime_error("native adjacency lost source edge incidences");
  std::sort(uses.begin(), uses.end());
  adjacency_csr output;
  output.source_vertices = vertices;
  output.source_faces = faces;
  for (const auto &use : uses) {
    if (use[0] > use[1] || use[1] >= vertices || use[2] >= faces)
      throw std::runtime_error("native adjacency returned invalid source IDs");
    const std::array<std::uint32_t, 2> edge{use[0], use[1]};
    if (output.edges.empty() || edge != output.edges.back()) {
      if (!output.edges.empty()) output.offsets.push_back(output.face_ids.size());
      output.edges.push_back(edge);
    }
    output.face_ids.push_back(use[2]);
  }
  if (!output.edges.empty()) output.offsets.push_back(output.face_ids.size());
  return output;
}

