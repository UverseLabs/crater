// SFP1 to binary-PLY probe over MeshLib TriMesh with optional CPU export timing.
#include <MRMesh/MRMeshSave.h>
#include <MRMesh/MRTriMesh.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::uint32_t next_u32(const std::vector<char>& bytes, std::size_t& offset) {
  if (offset > bytes.size() || bytes.size() - offset < 4)
    throw std::runtime_error("truncated SFP1 input");
  std::uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= std::uint32_t(static_cast<unsigned char>(bytes[offset++])) << shift;
  return value;
}

void run(int argc, char** argv) {
  if (argc != 3 && argc != 4)
    throw std::runtime_error("usage: meshlib_interchange_probe INPUT.sfp OUTPUT.ply [SAMPLES]");
  int samples = 0;
  if (argc == 4) {
    samples = std::stoi(argv[3]);
    if (samples < 1 || samples > 10'000)
      throw std::runtime_error("samples outside 1..10000");
  }
  if (std::filesystem::file_size(argv[1]) > 20ULL + 12ULL * 3'000'000ULL)
    throw std::runtime_error("SFP1 input exceeds resource limit");
  std::ifstream input(argv[1], std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SFP1 input");
  const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
  if (bytes.size() < 20 || std::string_view(bytes.data(), 4) != "SFP1")
    throw std::runtime_error("invalid SFP1 header");
  std::size_t offset = 4;
  const auto vertices = next_u32(bytes, offset);
  const auto faces = next_u32(bytes, offset);
  (void)next_u32(bytes, offset);  // Carrier's simplification target.
  (void)next_u32(bytes, offset);  // Carrier's simplification policy.
  if (vertices < 3 || vertices > 1'000'000 || faces < 1 || faces > 2'000'000 ||
      bytes.size() != 20ULL + 12ULL * vertices + 12ULL * faces)
    throw std::runtime_error("SFP1 indexed-mesh size outside bounds");
  MR::TriMesh mesh;
  mesh.points.resize(vertices);
  mesh.tris.reserve(faces);
  for (std::uint32_t index = 0; index < vertices; ++index) {
    const MR::Vector3f point{
        std::bit_cast<float>(next_u32(bytes, offset)),
        std::bit_cast<float>(next_u32(bytes, offset)),
        std::bit_cast<float>(next_u32(bytes, offset))};
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z))
      throw std::runtime_error("non-finite SFP1 coordinate");
    mesh.points[MR::VertId(int(index))] = point;
  }
  for (std::uint32_t index = 0; index < faces; ++index) {
    const auto a = next_u32(bytes, offset);
    const auto b = next_u32(bytes, offset);
    const auto c = next_u32(bytes, offset);
    if (a >= vertices || b >= vertices || c >= vertices)
      throw std::runtime_error("SFP1 face index out of range");
    mesh.tris.push_back({MR::VertId(int(a)), MR::VertId(int(b)), MR::VertId(int(c))});
  }
  if (std::filesystem::exists(argv[2]))
    throw std::runtime_error("refusing to overwrite PLY output");
  const auto encode = [&]() -> std::string {
    std::ostringstream encoded(std::ios::out | std::ios::binary);
    if (auto result = MR::MeshSave::toPly(mesh, encoded); !result)
      throw std::runtime_error(result.error());
    return encoded.str();
  };
  const auto timed_encode = [&]() -> std::pair<std::string, double> {
    const auto start = std::chrono::steady_clock::now();
    auto bytes = encode();
    const auto end = std::chrono::steady_clock::now();
    return {std::move(bytes),
            std::chrono::duration<double, std::milli>(end - start).count()};
  };
  auto [outputBytes, oneShotMs] = timed_encode();
  std::vector<double> warmMs;
  warmMs.reserve(samples);
  if (samples != 0) {
    for (int index = 0; index < 20 + samples; ++index) {
      auto [next, elapsed] = timed_encode();
      if (next != outputBytes)
        throw std::runtime_error("non-deterministic PLY output");
      if (index >= 20) warmMs.push_back(elapsed);
    }
  }
  std::ofstream output(argv[2], std::ios::binary);
  if (!output) throw std::runtime_error("cannot create PLY output");
  output.write(outputBytes.data(), std::streamsize(outputBytes.size()));
  if (!output) throw std::runtime_error("could not write PLY output");
  std::cout << std::setprecision(17)
            << "{\"schema\":\"photonmesh-ply-export-screen-1\",\"library\":\"meshlib\",\"vertices\":"
            << vertices << ",\"triangles\":" << faces
            << ",\"output_bytes\":" << outputBytes.size()
            << ",\"samples\":" << samples << ",\"warmups\":"
            << (samples == 0 ? 0 : 20) << ",\"one_shot_ms\":" << oneShotMs
            << ",\"warm_ms\":[";
  for (std::size_t index = 0; index < warmMs.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << warmMs[index];
  }
  std::cout << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
