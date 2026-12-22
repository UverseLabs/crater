#pragma once

#include <array>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace cube_probe {

struct mesh_data {
  std::vector<std::array<double, 3>> vertices;
  std::vector<std::array<int, 3>> triangles;
};

inline void begin(std::string_view library, std::string_view revision) {
  std::cout << std::setprecision(17)
            << "{\"schema\":\"photonmesh-cube-capability-1\",\"library\":\""
            << library << "\",\"revision\":\"" << revision << "\",\"cases\":[";
}

inline void emit(float size, const mesh_data &mesh, bool first) {
  if (!first) std::cout << ',';
  std::cout << "{\"size\":" << size << ",\"vertices\":[";
  for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
    if (i) std::cout << ',';
    const auto &point = mesh.vertices[i];
    std::cout << '[' << point[0] << ',' << point[1] << ',' << point[2] << ']';
  }
  std::cout << "],\"triangles\":[";
  for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
    if (i) std::cout << ',';
    const auto &triangle = mesh.triangles[i];
    std::cout << '[' << triangle[0] << ',' << triangle[1] << ',' << triangle[2] << ']';
  }
  std::cout << "]}";
}

inline void end() { std::cout << "]}\n"; }

}  // namespace cube_probe
