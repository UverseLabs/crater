#pragma once

#include "cube_probe_output.hpp"

#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>

namespace cube_probe {

// FNV-1a-64 over little-endian u64 words. Coordinates are exact f32 values
// widened to f64; indices and counts are unsigned u64 words.
inline void trace_word(std::uint64_t& hash, std::uint64_t word) {
  for (unsigned byte = 0; byte < 8; ++byte) {
    hash ^= (word >> (byte * 8)) & 0xffu;
    hash *= UINT64_C(1099511628211);
  }
}

inline constexpr std::uint64_t trace_offset = UINT64_C(14695981039346656037);

inline std::uint64_t mesh_trace(const mesh_data& mesh) {
  auto hash = trace_offset;
  trace_word(hash, mesh.vertices.size());
  trace_word(hash, mesh.triangles.size());
  for (const auto& vertex : mesh.vertices)
    for (const double coordinate : vertex) {
      std::uint64_t bits;
      std::memcpy(&bits, &coordinate, sizeof(bits));
      trace_word(hash, bits);
    }
  for (const auto& triangle : mesh.triangles)
    for (const int index : triangle)
      trace_word(hash, static_cast<std::uint64_t>(index));
  return hash;
}

inline std::string trace_hex(std::uint64_t hash) {
  std::ostringstream output;
  output << std::hex << std::setfill('0') << std::setw(16) << hash;
  return output.str();
}

}  // namespace cube_probe
