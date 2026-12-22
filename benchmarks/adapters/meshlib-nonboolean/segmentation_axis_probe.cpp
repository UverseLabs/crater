// Native complete-partition producer with a separate fresh-owned timing mode.
// No adapter-owned segmentation,
// topology repair, native thread cap, prepared topology or result cache.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshComponents.h>
#include <MRMesh/MRMeshPart.h>
#include "../common/cube_bench_escape.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <stdexcept>
#include <vector>

namespace {
using Point = std::array<std::uint32_t, 3>;
using Face = std::array<std::uint32_t, 3>;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
struct Input { std::vector<Point> points; std::vector<Face> faces; };
Input read_input(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(bool(file), "cannot open SGP1 input");
  const auto size = file.tellg();
  require(size >= 20 && size <= 20 + 12 * (16384 + 32768), "SGP1 byte bound");
  std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
  file.seekg(0); file.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  require(bool(file), "SGP1 incomplete read");
  require(file.peek() == std::ifstream::traits_type::eof() && !file.bad(), "SGP1 size changed during read");
  std::size_t cursor = 0;
  const auto tag = [&](const char* wanted) {
    require(cursor + 4 <= bytes.size(), "SGP1 truncated tag");
    for (int i = 0; i < 4; ++i)
      require(bytes[cursor++] == static_cast<unsigned char>(wanted[i]), "SGP1 tag mismatch");
  };
  const auto word = [&]() {
    require(cursor + 4 <= bytes.size(), "SGP1 truncated word");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= std::uint32_t(bytes[cursor++]) << (8 * i);
    return value;
  };
  tag("SGP1"); require(word() == 1, "SGP1 version mismatch");
  const auto nv = word(), nf = word();
  require(nv > 0 && nv <= 16384 && nf > 0 && nf <= 32768, "SGP1 count bound");
  require(bytes.size() == 20 + 12 * (std::size_t(nv) + nf), "SGP1 exact byte count");
  Input input; input.points.resize(nv); input.faces.resize(nf);
  for (auto& point : input.points) for (auto& bits : point) {
    bits = word(); require(std::isfinite(std::bit_cast<float>(bits)), "SGP1 nonfinite point");
  }
  for (auto& face : input.faces) for (auto& index : face) {
    index = word(); require(index < nv, "SGP1 face index bound");
  }
  tag("END1"); require(cursor == bytes.size(), "SGP1 trailing bytes");
  return input;
}
template <typename T, std::size_t N>
void arrays(const std::vector<std::array<T,N>>& values) {
  std::cout << '[';
  for (std::size_t i=0; i<values.size(); ++i) {
    if (i) std::cout << ','; std::cout << '[';
    for (std::size_t j=0; j<N; ++j) { if(j) std::cout << ','; std::cout << values[i][j]; }
    std::cout << ']';
  }
  std::cout << ']';
}
struct Owned {
  std::vector<Point> points;
  std::vector<Face> faces;
  std::vector<int> face_regions;
  int region_count;
  std::vector<std::array<std::uint32_t,2>> edges;
  bool operator==(const Owned&) const = default;
};
Owned compute(const Input& input) {
  MR::VertCoords points; points.resize(input.points.size());
  MR::Triangulation faces; faces.reserve(input.faces.size());
  for (int i=0; i<int(input.points.size()); ++i) {
    const auto& p=input.points[i];
    points[MR::VertId(i)]={std::bit_cast<float>(p[0]),std::bit_cast<float>(p[1]),std::bit_cast<float>(p[2])};
  }
  for (const auto& face : input.faces)
    faces.push_back({MR::VertId(int(face[0])),MR::VertId(int(face[1])),MR::VertId(int(face[2]))});
  int skipped=0; MR::MeshBuilder::BuildSettings settings; settings.skippedFaceCount=&skipped;
  const auto mesh=MR::Mesh::fromTriangles(std::move(points),faces,settings);
  require(skipped==0 && mesh.topology.numValidVerts()==input.points.size() &&
    mesh.topology.numValidFaces()==input.faces.size() && mesh.topology.isClosed(), "native import lost source topology");
  std::vector<Point> actual_points; std::vector<Face> actual_faces;
  for (int i=0; i<int(input.points.size()); ++i) {
    const auto p=mesh.points[MR::VertId(i)];
    const Point bits{std::bit_cast<std::uint32_t>(p.x),std::bit_cast<std::uint32_t>(p.y),std::bit_cast<std::uint32_t>(p.z)};
    require(bits==input.points[i], "native source position bits changed"); actual_points.push_back(bits);
  }
  for (int i=0; i<int(input.faces.size()); ++i) {
    require(mesh.topology.hasFace(MR::FaceId(i)), "native source face ID missing");
    const auto native=mesh.topology.getTriVerts(MR::FaceId(i));
    Face face{std::uint32_t(int(native[0])),std::uint32_t(int(native[1])),std::uint32_t(int(native[2]))};
    actual_faces.push_back(face);
    const auto first=std::find(face.begin(),face.end(),input.faces[i][0]);
    require(first!=face.end(), "native source corner missing"); std::rotate(face.begin(),first,face.end());
    require(face==input.faces[i], "native source membership or winding changed");
  }
  constexpr float theta=0.7853981633974483f;
  const auto creases=mesh.findCreaseEdges(theta);
  const auto [regions,count]=MR::MeshComponents::getAllComponentsMap(mesh,MR::MeshComponents::PerEdge,&creases);
  std::vector<std::array<std::uint32_t,2>> edges;
  for (const auto ue : creases) {
    const MR::EdgeId edge=ue; const auto a=int(mesh.topology.org(edge)),b=int(mesh.topology.dest(edge));
    require(a>=0 && b>=0 && a<int(input.points.size()) && b<int(input.points.size()), "native crease endpoint bound");
    edges.push_back({std::uint32_t(std::min(a,b)),std::uint32_t(std::max(a,b))});
  }
  std::sort(edges.begin(),edges.end());
  require(std::adjacent_find(edges.begin(),edges.end())==edges.end(), "duplicate native crease");
  std::vector<int> raw_regions;raw_regions.reserve(input.faces.size());
  require(count>0,"empty native region map");
  for(int i=0;i<int(input.faces.size());++i) {
    const int id=int(regions[MR::FaceId(i)]);require(id>=0&&id<count,"native region ID bound");raw_regions.push_back(id);
  }
  return {std::move(actual_points),std::move(actual_faces),std::move(raw_regions),count,std::move(edges)};
  // Fresh native mesh/input/topology temporaries are destroyed before returning.
}
void emit(const Owned& owned, int repeat, bool timed) {
  constexpr float theta=0.7853981633974483f;
  std::cout << "{\"schema\":\"segmentation-axis-capability-output-1\",\"library\":\"meshlib\",\"native_pin\":\""
    << MESHLIB_BENCH_REVISION << "\",\"adapter_revision\":\"" << MESHLIB_BENCH_ADAPTER_REVISION
    << "\",\"build_configuration\":\"" << MESHLIB_BENCH_BUILD_CONFIGURATION
    << "\",\"build_flags\":\"" << MESHLIB_BENCH_BUILD_FLAGS
    << "\",\"timed\":" << (timed?"true":"false") << ",\"repeat\":" << repeat << ",\"threshold_f32_bits\":" << std::bit_cast<std::uint32_t>(theta)
    << ",\"result_cache_hits\":0,\"skipped_faces\":0,\"source_vertex_bits\":";
  arrays(owned.points); std::cout << ",\"source_faces\":"; arrays(owned.faces);
  std::cout << ",\"face_regions\":[";
  for (std::size_t i=0; i<owned.face_regions.size(); ++i) {
    if(i) std::cout << ','; std::cout << owned.face_regions[i];
  }
  std::cout << "],\"region_count\":" << owned.region_count << ",\"crease_edges\":"; arrays(owned.edges);
  std::cout << ",\"benchmark_rows_publishable\":false}";
}
std::pair<Owned,double> timed_compute(const Input& input) {
  const auto start=std::chrono::steady_clock::now();auto owned=compute(input);
  cube_bench_escape(&owned); // Independent non-LTCG opaque consumer.
  const auto stop=std::chrono::steady_clock::now();
  return {std::move(owned),std::chrono::duration<double,std::milli>(stop-start).count()};
}
}
int main(int argc,char** argv) {
  try {
    if(argc==2) {
      const auto input=read_input(argv[1]);
      for(int repeat=0;repeat<3;++repeat) {const auto owned=compute(input);emit(owned,repeat,false);std::cout << '\n';}
      return 0;
    }
    require(argc==4&&std::string(argv[1])=="--bench","usage: meshlib_segmentation_axis_probe [--bench] INPUT.sgp [SAMPLES]");
    const std::string sample_text=argv[3];
    require(!sample_text.empty()&&std::all_of(sample_text.begin(),sample_text.end(),[](char c){return c>='0'&&c<='9';}),"invalid sample count");
    const auto samples=std::stoul(sample_text);require(samples>=1&&samples<=10000,"samples outside 1..10000");
    const auto input=read_input(argv[2]);
    const auto [cold,one_shot]=timed_compute(input);
    std::vector<double> durations;durations.reserve(samples);
    for(std::size_t i=0;i<20+samples;++i) {
      const auto [owned,ms]=timed_compute(input);
      require(owned==cold,"complete timed result differs from cold");
      if(i>=20)durations.push_back(ms);
    }
    std::cout << std::setprecision(17) << "{\"schema\":\"segmentation-axis-timing-development-1\",\"library\":\"meshlib\","
      << "\"contract\":\"closed-axis-dihedral-partition-fresh-owned-v1\",\"timed\":true,\"cold\":";
    emit(cold,0,true);
    std::cout << ",\"one_shot_ms\":" << one_shot << ",\"samples_ms\":[";
    for(std::size_t i=0;i<durations.size();++i){if(i)std::cout << ',';std::cout << durations[i];}
    std::cout << "],\"warmup_count\":20,\"complete_repeat_result_checks\":" << samples+20
      << ",\"cold_complete_output_requires_external_audit\":true,"
      << "\"clock_contract\":\"fresh-input/native-segmentation/import-retention-checks/owned-source-and-complete-result/temp-drop; no-json-or-repeat-oracle-validation\","
      << "\"full_result_observed_before_clock_stop\":true,\"result_cache_hits\":0,\"benchmark_rows_publishable\":false}\n";
    return 0;
  } catch(const std::exception& error) {std::cerr << error.what() << '\n'; return 2;}
}
