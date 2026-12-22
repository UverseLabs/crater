// Untimed SOURCE-ONLY capability v2 draft; bounded MAX_BYTES+1 read. Three fresh operations, no result repair/cache.
#include <manifold/manifold.h>
#include <manifold/mesh.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t max_bytes=128*1024,max_points=4096,max_pairs=1048576;
constexpr std::uint64_t max_js_integer=9007199254740991ull;
static_assert(sizeof(float)==4&&sizeof(double)==8);
static_assert(std::numeric_limits<float>::is_iec559&&std::numeric_limits<double>::is_iec559);
using Bits=std::array<std::uint32_t,3>;
struct Input {std::vector<Bits> left,right;};
std::string quoted(std::string_view value) {
  std::ostringstream out;out.imbue(std::locale::classic());out<<'"';
  for(unsigned char c:value) {
    if(c=='"'||c=='\\') out<<'\\'<<c;
    else if(c<32) out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<unsigned(c)<<std::dec;
    else out<<c;
  }
  out<<'"';return out.str();
}
template<class Integer> void integer(std::ostream& out,Integer value) {
  const auto number=static_cast<std::uint64_t>(value);
  if(number>max_js_integer) throw std::runtime_error("native index exceeds exact JSON integer domain");
  out<<number;
}
template<class Container> void integers(std::ostream& out,const Container& values) {
  out<<'[';bool first=true;
  for(auto value:values) {if(!first) out<<',';first=false;integer(out,value);}out<<']';
}
template<class Precision> void floating_bits(std::ostream& out,Precision value) {
  if constexpr(sizeof(Precision)==4) out<<std::bit_cast<std::uint32_t>(value);
  else {
    std::ostringstream bits;bits.imbue(std::locale::classic());
    bits<<std::hex<<std::setw(16)<<std::setfill('0')<<std::bit_cast<std::uint64_t>(value);
    out<<quoted(bits.str());
  }
}
template<class Container> void float_array(std::ostream& out,const Container& values) {
  out<<'[';bool first=true;
  for(auto value:values) {if(!first) out<<',';first=false;floating_bits(out,value);}out<<']';
}
void point_bits(std::ostream& out,const std::vector<Bits>& points) {
  out<<'[';bool first=true;
  for(const auto& point:points) {if(!first) out<<',';first=false;integers(out,point);}out<<']';
}
struct Reader {
  const std::vector<std::uint8_t>& bytes;std::size_t cursor=0;
  void tag(std::string_view wanted) {
    if(cursor>bytes.size()||bytes.size()-cursor<wanted.size()) throw std::runtime_error("truncated MIP1 tag");
    for(char c:wanted) if(bytes[cursor++]!=static_cast<unsigned char>(c)) throw std::runtime_error("invalid MIP1 tag");
  }
  std::uint32_t u32() {
    if(cursor>bytes.size()||bytes.size()-cursor<4) throw std::runtime_error("truncated MIP1 u32");
    std::uint32_t value=0;for(unsigned i=0;i<4;i++) value|=std::uint32_t(bytes[cursor++])<<(8*i);return value;
  }
  std::vector<Bits> points(std::string_view wanted) {
    tag(wanted);const auto count=u32();
    if(count>max_points) throw std::runtime_error("MIP1 operand point limit");
    if(bytes.size()-cursor<std::size_t(count)*12) throw std::runtime_error("truncated MIP1 points");
    std::vector<Bits> result;result.reserve(count);
    for(std::uint32_t i=0;i<count;i++) {
      Bits point{};
      for(auto& bits:point) {
        bits=u32();if(!std::isfinite(std::bit_cast<float>(bits))) throw std::runtime_error("nonfinite MIP1 point");
      }
      result.push_back(point);
    }
    return result;
  }
};
Input decode(const std::filesystem::path& path) {
  const auto size=std::filesystem::file_size(path);
  if(size>max_bytes) throw std::runtime_error("MIP1 byte limit");
  std::ifstream file(path,std::ios::binary);if(!file) throw std::runtime_error("cannot open MIP1 file");
  // The allocation AND read request stay <= MAX_BYTES+1 even if a writer
  // grows the file after file_size. This is a bounded probe, not a file lock.
  std::vector<std::uint8_t> bytes(max_bytes+1);
  file.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(max_bytes+1));
  const auto got=file.gcount();
  if(file.bad()||got<0) throw std::runtime_error("MIP1 file read failed");
  if(got>static_cast<std::streamsize>(max_bytes)) throw std::runtime_error("MIP1 byte limit after read");
  bytes.resize(static_cast<std::size_t>(got));
  const auto after_size=std::filesystem::file_size(path);
  if(bytes.size()!=size||after_size!=size) throw std::runtime_error("MIP1 file size changed during read");
  Reader reader{bytes};reader.tag("MIP1");
  if(reader.u32()!=1) throw std::runtime_error("unsupported MIP1 version");
  if(reader.u32()!=0) throw std::runtime_error("MIP1 supports sum only");
  Input input{reader.points("LPTS"),reader.points("RPTS")};reader.tag("END1");
  if(reader.cursor!=bytes.size()) throw std::runtime_error("trailing MIP1 bytes");
  if(input.left.size()*input.right.size()>max_pairs) throw std::runtime_error("MIP1 candidate pair limit");
  return input;
}
std::vector<manifold::vec3> owned_points(const std::vector<Bits>& points) {
  std::vector<manifold::vec3> result;result.reserve(points.size());
  for(const auto& p:points) result.emplace_back(double(std::bit_cast<float>(p[0])),
    double(std::bit_cast<float>(p[1])),double(std::bit_cast<float>(p[2])));
  return result;
}
template<class Mesh> void full_mesh(std::ostream& out,const Mesh& mesh) {
  out<<"{\"num_prop\":";integer(out,mesh.numProp);
  out<<",\"vertex_count\":";integer(out,mesh.NumVert());
  out<<",\"triangle_count\":";integer(out,mesh.NumTri());
  out<<",\"run_count\":";integer(out,mesh.NumRun());
  out<<",\"vert_properties_bits\":";float_array(out,mesh.vertProperties);
  out<<",\"tri_verts\":";integers(out,mesh.triVerts);
  out<<",\"merge_from_vert\":";integers(out,mesh.mergeFromVert);
  out<<",\"merge_to_vert\":";integers(out,mesh.mergeToVert);
  out<<",\"run_index\":";integers(out,mesh.runIndex);
  out<<",\"run_original_id\":";integers(out,mesh.runOriginalID);
  out<<",\"run_transform_bits\":";float_array(out,mesh.runTransform);
  out<<",\"run_flags\":";integers(out,mesh.runFlags);
  out<<",\"face_id\":";integers(out,mesh.faceID);
  out<<",\"halfedge_tangent_bits\":";float_array(out,mesh.halfedgeTangent);
  out<<",\"tolerance_bits\":";floating_bits(out,mesh.tolerance);out<<'}';
}
void common_mesh(std::ostream& out,const manifold::MeshGL& mesh) {
  if(mesh.numProp<3||mesh.vertProperties.size()%mesh.numProp!=0||mesh.triVerts.size()%3!=0)
    throw std::runtime_error("native MeshGL invalid position/index stride");
  out<<"{\"vertices_bits\":[";
  for(std::size_t i=0;i<mesh.NumVert();i++) {
    if(i) out<<',';out<<'[';
    for(unsigned axis=0;axis<3;axis++) {if(axis) out<<',';floating_bits(out,mesh.vertProperties[i*mesh.numProp+axis]);}
    out<<']';
  }
  out<<"],\"triangles\":[";
  for(std::size_t i=0;i<mesh.NumTri();i++) {
    if(i) out<<',';out<<'[';
    for(unsigned corner=0;corner<3;corner++) {if(corner) out<<',';integer(out,mesh.triVerts[3*i+corner]);}
    out<<']';
  }
  out<<"]}";
}
std::string_view native_status_name(manifold::Manifold::Error status) {
  // manifold::ToString is DEBUG-only in this pinned header; diagnostics remain off.
  using Error=manifold::Manifold::Error;
  switch(status) {
    case Error::NoError: return "NoError";
    case Error::NonFiniteVertex: return "NonFiniteVertex";
    case Error::NotManifold: return "NotManifold";
    case Error::VertexOutOfBounds: return "VertexOutOfBounds";
    case Error::PropertiesWrongLength: return "PropertiesWrongLength";
    case Error::MissingPositionProperties: return "MissingPositionProperties";
    case Error::MergeVectorsDifferentLengths: return "MergeVectorsDifferentLengths";
    case Error::MergeIndexOutOfBounds: return "MergeIndexOutOfBounds";
    case Error::TransformWrongLength: return "TransformWrongLength";
    case Error::RunIndexWrongLength: return "RunIndexWrongLength";
    case Error::FaceIDWrongLength: return "FaceIDWrongLength";
    case Error::InvalidConstruction: return "InvalidConstruction";
    case Error::ResultTooLarge: return "ResultTooLarge";
    case Error::InvalidTangents: return "InvalidTangents";
    case Error::Cancelled: return "Cancelled";
  }
  return "UnknownEnum";
}
void emit(const Input& input,unsigned repeat) {
  // ALL inputs, hull leaves and result are fresh for this repeat. Hull consumes
  // stored points, never a mesh import that may discard soup/unreferenced data.
  auto left_points=owned_points(input.left),right_points=owned_points(input.right);
  auto left=manifold::Manifold::Hull(left_points),right=manifold::Manifold::Hull(right_points);
  const auto left_status=left.Status(),right_status=right.Status();
  auto result=left.MinkowskiSum(right);const auto result_status=result.Status();
  const auto left64=left.GetMeshGL64();const auto left32=left.GetMeshGL();
  const auto right64=right.GetMeshGL64();const auto right32=right.GetMeshGL();
  const auto output64=result.GetMeshGL64();const auto output32=result.GetMeshGL();
  const bool success=left_status==manifold::Manifold::Error::NoError&&
    right_status==manifold::Manifold::Error::NoError&&result_status==manifold::Manifold::Error::NoError;
  std::ostringstream out;out.imbue(std::locale::classic());
  out<<"{\"schema\":\"minkowski-capability-output-1\",\"library\":\"manifold\",\"library_revision\":"
    <<quoted(MINKOWSKI_NATIVE_PIN)<<",\"source_state\":"<<quoted(MINKOWSKI_SOURCE_STATE)
    <<",\"build_configuration\":"<<quoted(MINKOWSKI_BUILD_CONFIGURATION)
    <<",\"build_flags\":"<<quoted(MINKOWSKI_BUILD_FLAGS)
    <<",\"operation\":\"sum\",\"timed\":false,\"result_cache_hits\":0,\"repeat\":"<<repeat
    <<",\"status\":"<<quoted(success?"ok":"native-error")
    <<",\"message\":"<<quoted(success?std::string{}:std::string("left=")+std::string(native_status_name(left_status))+
      ",right="+std::string(native_status_name(right_status))+",result="+std::string(native_status_name(result_status)))
    <<",\"input\":{\"left_bits\":";point_bits(out,input.left);
  out<<",\"right_bits\":";point_bits(out,input.right);out<<'}';
  out<<",\"native_status\":{\"left\":"<<static_cast<int>(left_status)
    <<",\"right\":"<<static_cast<int>(right_status)<<",\"result\":"<<static_cast<int>(result_status)<<'}';
  out<<",\"native_inputs\":{\"left\":{\"mesh_f32\":";full_mesh(out,left32);
  out<<",\"mesh_f64\":";full_mesh(out,left64);out<<"},\"right\":{\"mesh_f32\":";full_mesh(out,right32);
  out<<",\"mesh_f64\":";full_mesh(out,right64);out<<"}}";
  out<<",\"mesh\":";common_mesh(out,output32);
  out<<",\"mesh_f32\":";full_mesh(out,output32);
  out<<",\"mesh_f64\":";full_mesh(out,output64);out<<'}';
  std::cout<<out.str()<<'\n';if(!std::cout) throw std::runtime_error("stdout write failed");
  // Native original/run IDs are emitted verbatim. No normalization, merging,
  // tolerance adjustment, rerounding repair, output Hull or simplification.
}
} // namespace
int main(int argc,char** argv) {
  try {
    if(argc!=2) throw std::runtime_error("usage: manifold_minkowski_capability_probe INPUT.mip");
    const auto input=decode(argv[1]);
    for(unsigned repeat=0;repeat<3;repeat++) emit(input,repeat);
    return 0;
  } catch(const std::exception& error) {
    std::cout<<"{\"schema\":\"minkowski-capability-error-1\",\"library\":\"manifold\",\"timed\":false,\"message\":"
      <<quoted(error.what())<<"}\n";
    return 2;
  }
}
