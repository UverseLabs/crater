// Dedicated development-only native API capture. No timing or geometry repair.
// Build integration and source/runtime receipts remain owned by the parent.
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/topology/make_domain_labels.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using NativeMesh = tf::polygons_buffer<int, float, 3, 3>;
void require(bool ok, const char* message) { if(!ok) throw std::runtime_error(message); }
std::uint32_t bits(float x) { std::uint32_t b; std::memcpy(&b,&x,4); return b; }
std::string quoted(const std::string& value) {
  std::string out="\"";
  for(unsigned char c:value) {
    if(c=='"'||c=='\\') { out+='\\';out+=char(c); }
    else if(c<32) out+='?';
    else out+=char(c);
  }
  return out+'"';
}
std::vector<std::uint32_t> read(const char* path) {
  std::ifstream in(path,std::ios::binary|std::ios::ate);require(bool(in),"cannot open DFI1");
  const auto length=in.tellg();require(length>=12&&length<=4096&&length%4==0,"DFI1 byte bound");
  in.seekg(0);std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  in.read(reinterpret_cast<char*>(bytes.data()),length);require(bool(in),"truncated DFI1");
  std::vector<std::uint32_t> words;
  for(std::size_t i=0;i<bytes.size();i+=4)
    words.push_back(std::uint32_t(bytes[i])|(std::uint32_t(bytes[i+1])<<8)|(std::uint32_t(bytes[i+2])<<16)|(std::uint32_t(bytes[i+3])<<24));
  require(words[0]==0x31494644,"DFI1 magic");return words;
}
template<class Rows,class Emit> void rows(std::ostream& out,const Rows& values,Emit emit) {
  out<<'[';bool comma=false;for(const auto& row:values) { if(comma)out<<',';comma=true;emit(row); }out<<']';
}
void capture(std::ostream& out,const std::vector<std::uint32_t>& words,const std::string& id) {
  require(id=="radial-three-tetra-v1"||id=="radial-three-tetra-one-reversed-v1"
    ||id=="nested-tetra-deepest-first-v1"||id=="disconnected-two-tetra-v1","unsupported analytic case");
  const std::size_t n=words[1],f=words[2];
  require(n>=4&&n<=12&&f>=4&&f<=12&&words.size()==3+3*n+3*f,"analytic DFI1 counts/length");
  NativeMesh mesh;mesh.points_buffer().allocate(n);mesh.faces_buffer().data_buffer().allocate(3*f);
  for(std::size_t i=0;i<n;++i) for(int a=0;a<3;++a) {
    const auto word=words[3+3*i+std::size_t(a)];float x;std::memcpy(&x,&word,4);
    require(std::isfinite(x)&&std::abs(x)<=64&&std::trunc(x)==x,"analytic coordinate bound");
    mesh.points_buffer()[i][a]=x;
  }
  for(std::size_t i=0;i<3*f;++i) {
    const auto index=words[3+3*n+i];require(index<n,"source face index bound");
    mesh.faces_buffer().data_buffer()[i]=static_cast<int>(index);
  }
  // Open/duplicate inputs are excluded by external exact fixture admission.
  // This call alone does not prove that admission or certify native output.
  const auto domains=tf::make_domain_labels(mesh.polygons(),tf::domain_config::none);
  out<<"{\"schema\":\"domain-analytic-result-v1\",\"role\":\"trueform\",\"case_id\":"<<quoted(id)
     <<",\"contract_id\":\"domains-per-side-analytic-labels-v1\",\"source\":{\"vertices\":";
  rows(out,mesh.points_buffer(),[&](const auto& p){out<<'['<<bits(p[0])<<','<<bits(p[1])<<','<<bits(p[2])<<']';});
  out<<",\"triangles\":";
  rows(out,mesh.faces(),[&](const auto& p){out<<'['<<p[0]<<','<<p[1]<<','<<p[2]<<']';});
  out<<"},\"labels\":";
  // domain_labels authoritative convention: side0 reversed, side1 forward.
  // Do not infer side direction from outdated make_domain_labels prose.
  rows(out,domains.labels,[&](const auto& p){out<<'['<<p[0]<<','<<p[1]<<']';});
  out<<",\"domain_count\":"<<domains.n_domains<<",\"universe\":"<<domains.outer_shell_label<<"}\n";
}
}
int main(int argc,char** argv) {
  if(argc!=4) { std::cerr<<"usage: capture INPUT.dfi CASE_ID NEW_RESULT.json\n";return 2; }
  if(std::filesystem::exists(argv[3])) { std::cerr<<"refusing to overwrite output\n";return 2; }
  try {
    const auto words=read(argv[1]);
    // Buffer the full successful envelope so refusals never leave partial JSON.
    std::ostringstream body;capture(body,words,argv[2]);
    std::ofstream out(argv[3],std::ios::binary);require(bool(out),"cannot write result");out<<body.str();
    require(bool(out),"result write failed");return 0;
  } catch(const std::exception& error) {
    std::ofstream out(argv[3],std::ios::binary);
    out<<"{\"schema\":\"domain-analytic-refusal-v1\",\"role\":\"trueform\",\"case_id\":"<<quoted(argv[2])
       <<",\"reason\":"<<quoted(error.what())<<",\"matrix_eligible\":false}\n";
    std::cerr<<error.what()<<'\n';return 1;
  }
}
