// Native MeshLib half of the frozen moving-cube and moving-sheet collision comparisons.
// Neither timing report is publishable until every CQT1 record matches the
// independent source-triangle oracle.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshCollide.h>
#include <MRMesh/MRMatrix3.h>
#include <MRMesh/MRAffineXf.h>
#include "../common/refit_sha256.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cerrno>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t poses = 10'021;
constexpr std::size_t warmups = 20;
constexpr const char* cube_case = "closed-rotated-indexed-cubes-proper-transverse-and-separated-moving-poses";
constexpr const char* sheet_case = "open-and-nonmanifold-indexed-sheets-proper-transverse-and-separated-moving-poses";

std::uint32_t little(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
  return std::uint32_t(bytes[offset]) | (std::uint32_t(bytes[offset + 1]) << 8) |
         (std::uint32_t(bytes[offset + 2]) << 16) |
         (std::uint32_t(bytes[offset + 3]) << 24);
}

void append(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
  for (unsigned index = 0; index < 4; ++index)
    bytes.push_back(static_cast<std::uint8_t>(value >> (index * 8)));
}

std::string hash(const std::vector<std::uint8_t>& bytes) {
  bc_refit::sha256 digest;
  digest.add(bytes);
  return digest.hex();
}

std::vector<std::uint8_t> read_bytes(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open CQP1 input");
  const auto length = file.tellg();
  if (length != 120'756 && length != 123'204)
    throw std::runtime_error("CQP1 input length differs from frozen cases");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(bytes.data()), length))
    throw std::runtime_error("truncated CQP1 input");
  return bytes;
}

void write_exclusive(const std::filesystem::path& path,
                     const std::vector<std::uint8_t>& bytes) {
#ifdef _WIN32
  const int descriptor = _wopen(path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL |
                                               _O_BINARY, _S_IREAD | _S_IWRITE);
#else
  const int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
#endif
  if (descriptor < 0) throw std::runtime_error("CQT1 output already exists or cannot be created");
  std::size_t offset = 0;
  bool okay = true;
  while (offset < bytes.size()) {
#ifdef _WIN32
    const auto length = static_cast<unsigned>(
        std::min<std::size_t>(bytes.size() - offset, 1u << 28));
    const auto written = _write(descriptor, bytes.data() + offset, length);
#else
    const auto written = write(descriptor, bytes.data() + offset, bytes.size() - offset);
#endif
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) { okay = false; break; }
    offset += static_cast<std::size_t>(written);
  }
#ifdef _WIN32
  if (_close(descriptor) != 0) okay = false;
#else
  if (close(descriptor) != 0) okay = false;
#endif
  if (!okay) throw std::runtime_error("could not write complete CQT1 trace");
}

struct Fixture {
  MR::Mesh a;
  MR::Mesh b;
  std::vector<MR::Vector3f> positions;
  std::size_t a_faces;
  std::size_t b_faces;
  const char* case_name;
  const char* schema;
};

MR::Mesh mesh_from_input(const std::vector<std::uint8_t>& bytes,
                         std::size_t& offset, std::size_t vertex_count,
                         std::size_t face_count) {
  MR::VertCoords vertices;
  vertices.resize(vertex_count);
  for (std::size_t index = 0; index < vertex_count; ++index) {
    std::array<float, 3> point{};
    for (unsigned axis = 0; axis < 3; ++axis) {
      point[axis] = std::bit_cast<float>(little(bytes, offset));
      offset += 4;
      if (!std::isfinite(point[axis])) throw std::runtime_error("nonfinite CQP1 vertex");
    }
    vertices[MR::VertId(static_cast<int>(index))] = {point[0], point[1], point[2]};
  }
  MR::Triangulation faces;
  faces.reserve(face_count);
  for (std::size_t index = 0; index < face_count; ++index) {
    std::array<std::uint32_t, 3> face{};
    for (unsigned axis = 0; axis < 3; ++axis) {
      face[axis] = little(bytes, offset);
      offset += 4;
      if (face[axis] >= vertex_count) throw std::runtime_error("CQP1 face index out of range");
    }
    faces.push_back({MR::VertId(static_cast<int>(face[0])),
                     MR::VertId(static_cast<int>(face[1])),
                     MR::VertId(static_cast<int>(face[2]))});
  }
  int skipped = 0;
  MR::MeshBuilder::BuildSettings settings;
  settings.skippedFaceCount = &skipped;
  auto mesh = MR::Mesh::fromTriangles(std::move(vertices), faces, settings);
  if (skipped != 0 || mesh.topology.numValidFaces() != static_cast<int>(face_count))
    throw std::runtime_error("MeshLib skipped or merged indexed source faces");
  for (std::size_t index = 0; index < face_count; ++index) {
    if (!mesh.topology.hasFace(MR::FaceId(static_cast<int>(index))))
      throw std::runtime_error("MeshLib source face ID not preserved");
  }
  return mesh;
}

Fixture decode(const std::vector<std::uint8_t>& bytes) {
  if (!std::equal(bytes.begin(), bytes.begin() + 4, "CQP1") || little(bytes, 20) != poses)
    throw std::runtime_error("CQP1 header differs from frozen cases");
  const auto av = little(bytes, 4), af = little(bytes, 8);
  const auto bv = little(bytes, 12), bf = little(bytes, 16);
  const bool cube = av == 8 && af == 12 && bv == 8 && bf == 12;
  const bool sheet = av == 160 && af == 80 && bv == 3 && bf == 1;
  if ((!cube && !sheet) || bytes.size() != 24 + 12 *
      (static_cast<std::size_t>(av) + af + bv + bf + poses))
    throw std::runtime_error("CQP1 counts or length differ from frozen cases");
  std::size_t offset = 24;
  auto a = mesh_from_input(bytes, offset, av, af);
  auto b = mesh_from_input(bytes, offset, bv, bf);
  std::vector<MR::Vector3f> positions;
  positions.reserve(poses);
  for (std::size_t index = 0; index < poses; ++index) {
    std::array<float, 3> point{};
    for (unsigned axis = 0; axis < 3; ++axis) {
      point[axis] = std::bit_cast<float>(little(bytes, offset));
      offset += 4;
      if (!std::isfinite(point[axis])) throw std::runtime_error("nonfinite CQP1 pose");
    }
    positions.emplace_back(point[0], point[1], point[2]);
  }
  if (offset != bytes.size()) throw std::runtime_error("trailing CQP1 bytes");
  return {std::move(a), std::move(b), std::move(positions), af, bf,
          cube ? cube_case : sheet_case,
          cube ? "photonmesh-collision-moving-cube-1" : "photonmesh-collision-moving-2"};
}

void run(int argc, char** argv) {
  if (argc != 3)
    throw std::runtime_error("usage: meshlib_collision_moving INPUT.cqp NEW_TRACE.cqt");
  const auto input = read_bytes(argv[1]);
  const auto prep_start = Clock::now();
  auto fixture = decode(input);
  (void)fixture.a.getAABBTree();
  (void)fixture.b.getAABBTree();
  const auto preparation_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - prep_start).count();
  std::vector<std::uint8_t> trace;
  trace.reserve(8 + poses * 12 * 12);
  for (char byte : std::string("CQT1")) trace.push_back(static_cast<std::uint8_t>(byte));
  append(trace, poses);
  std::vector<double> timings;
  timings.reserve(poses);
  for (const auto& pose : fixture.positions) {
    const auto start = Clock::now();
    const auto transform = MR::AffineXf3f::translation(pose);
    const auto pairs = MR::findCollidingTriangles(fixture.a, fixture.b, &transform, false);
    const auto elapsed =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (pairs.size() > fixture.a_faces * fixture.b_faces)
      throw std::runtime_error("malformed MeshLib pair output");
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ordered;
    ordered.reserve(pairs.size());
    for (const auto& pair : pairs) {
      const auto a_face = static_cast<std::uint32_t>(int(pair.aFace));
      const auto b_face = static_cast<std::uint32_t>(int(pair.bFace));
      if (a_face >= fixture.a_faces || b_face >= fixture.b_faces)
        throw std::runtime_error("MeshLib emitted out-of-range source face ID");
      ordered.emplace_back(a_face, b_face);
    }
    std::sort(ordered.begin(), ordered.end());
    ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
    append(trace, static_cast<std::uint32_t>(ordered.size()));
    for (const auto& [a_face, b_face] : ordered) {
      append(trace, a_face); append(trace, b_face);
    }
    timings.push_back(elapsed);
  }
  write_exclusive(argv[2], trace);
  std::cout << std::setprecision(17);
  std::cout << "{\"schema\":\"" << fixture.schema << "\",\"library\":\"meshlib\""
            << ",\"evidence_status\":\"development-not-certified\""
            << ",\"feature\":\"collision.triangle-mesh\""
            << ",\"case\":\"" << fixture.case_name << "\""
            << ",\"timed_scope\":\"prepared-aabb-trees-transform-and-complete-native-source-face-pair-query\""
            << ",\"input_format\":\"CQP1-f32-indexed-meshes-and-moving-poses-v1\""
            << ",\"output_format\":\"CQT1-complete-sorted-source-face-pairs-v1\""
            << ",\"meshlib_revision\":\"" << MESHLIB_BENCH_REVISION << "\""
            << ",\"adapter_revision\":\"" << MESHLIB_BENCH_ADAPTER_REVISION << "\""
            << ",\"build_configuration\":\"" << MESHLIB_BENCH_BUILD_CONFIGURATION << "\""
            << ",\"build_flags\":\"" << MESHLIB_BENCH_BUILD_FLAGS << "\""
            << ",\"input_sha256\":\"" << hash(input) << "\""
            << ",\"trace_sha256\":\"" << hash(trace) << "\""
            << ",\"poses\":" << poses << ",\"warmup\":" << warmups
            << ",\"samples\":10000,\"exact_result_cache_hits\":0,\"one_shot_ms\":" << timings[0]
            << ",\"preparation_ms\":" << preparation_ms
            << ",\"outputs_checked\":" << poses << ",\"warm_ms\":[";
  for (std::size_t index = warmups + 1; index < timings.size(); ++index) {
    if (index != warmups + 1) std::cout << ',';
    std::cout << timings[index];
  }
  std::cout << "]}";
}
}  // namespace

int main(int argc, char** argv) {
  try { run(argc, argv); }
  catch (const std::exception& error) {
    std::cerr << "meshlib_collision_moving: " << error.what() << '\n';
    return 1;
  }
}
