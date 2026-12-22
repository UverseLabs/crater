// Untimed native capability capture. No timing/quality admission is implied.
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshDecimate.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Geometry { std::vector<std::array<float,3>> points; std::vector<std::array<int,3>> faces; };
Geometry extract(const MR::Mesh& mesh) {
  Geometry g; std::map<int,int> ids;
  for (const auto face : mesh.topology.getValidFaces()) {
    std::array<int,3> indices;
    const auto vertices=mesh.topology.getTriVerts(face);
    for (int k=0;k<3;++k) {
      const int id=int(vertices[k]);
      if (!ids.contains(id)) {
        const auto& p=mesh.points[vertices[k]];
        if (!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)) throw std::runtime_error("nonfinite output");
        ids[id]=int(g.points.size());g.points.push_back({p.x,p.y,p.z});
      }
      indices[k]=ids.at(id);
    }
    g.faces.push_back(indices);
  }
  return g;
}
void print(const Geometry& g) {
  std::cout<<"{\"positions\":[";
  for (std::size_t i=0;i<g.points.size();++i) {if(i)std::cout<<',';const auto& p=g.points[i];std::cout<<'['<<p[0]<<','<<p[1]<<','<<p[2]<<']';}
  std::cout<<"],\"triangles\":[";
  for (std::size_t i=0;i<g.faces.size();++i) {if(i)std::cout<<',';const auto& t=g.faces[i];std::cout<<'['<<t[0]<<','<<t[1]<<','<<t[2]<<']';}
  std::cout<<"]}";
}
}
int main(int argc,char** argv) {
 try {
  if(argc!=2&&argc!=3)throw std::runtime_error("usage: meshlib_remesh_probe INPUT.rmp [--zero-dihedral-change]");
  const bool zeroDihedral=argc==3;
  if(zeroDihedral&&std::string(argv[2])!="--zero-dihedral-change")throw std::runtime_error("unknown remesh option");
  std::ifstream stream(argv[1],std::ios::binary);if(!stream)throw std::runtime_error("input unavailable");
  stream.seekg(0,std::ios::end);const auto size=stream.tellg();
  if(size<20||size>20+12*(16384+32768))throw std::runtime_error("RMP1 file exceeds bounds");
  stream.seekg(0,std::ios::beg);
  const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(stream)),{});
  if(bytes.size()<20||std::string(bytes.begin(),bytes.begin()+4)!="RMP1")throw std::runtime_error("invalid RMP1 framing");
  const auto word=[&](std::size_t offset){return std::uint32_t(bytes.at(offset))|(std::uint32_t(bytes.at(offset+1))<<8)|(std::uint32_t(bytes.at(offset+2))<<16)|(std::uint32_t(bytes.at(offset+3))<<24);};
  const auto nv=word(8),nf=word(12);const float length=std::bit_cast<float>(word(16));
  if(word(4)!=1||nv<3||nv>16384||nf<1||nf>32768||bytes.size()!=20+12*(std::size_t(nv)+nf)||!std::isfinite(length)||length<1.f/1024||length>1024)throw std::runtime_error("RMP1 outside bounds");
  MR::VertCoords points;points.resize(nv);MR::Triangulation triangles;
  for(std::uint32_t i=0;i<nv;++i){std::array<float,3> p;for(int k=0;k<3;++k){p[k]=std::bit_cast<float>(word(20+12*i+4*k));if(!std::isfinite(p[k]))throw std::runtime_error("nonfinite source");}points[MR::VertId(int(i))]={p[0],p[1],p[2]};}
  for(std::uint32_t i=0;i<nf;++i){std::array<int,3> t;for(int k=0;k<3;++k){const auto id=word(20+12*nv+12*i+4*k);if(id>=nv)throw std::runtime_error("source index outside bounds");t[k]=int(id);}triangles.push_back({MR::VertId(t[0]),MR::VertId(t[1]),MR::VertId(t[2])});}
  int skipped=0;MR::MeshBuilder::BuildSettings builder;builder.skippedFaceCount=&skipped;
  auto mesh=MR::Mesh::fromTriangles(std::move(points),triangles,builder);
  if(skipped||mesh.topology.numValidFaces()!=int(nf))throw std::runtime_error("source-face loss in native builder");
  const auto source=extract(mesh);
  MR::RemeshSettings settings;settings.targetEdgeLen=length;settings.maxEdgeSplits=32768;
  settings.frozenBoundary=true;settings.projectOnOriginalMesh=true;settings.finalRelaxIters=0;settings.packMesh=true;
  settings.useCurvature=false;
  if(zeroDihedral)settings.maxAngleChangeAfterFlip=0.f;
  if(!MR::remesh(mesh,settings))throw std::runtime_error("remesh refused/cancelled");
  const auto output=extract(mesh);if(output.faces.size()>65536)throw std::runtime_error("output bound exceeded");
  std::cout<<std::setprecision(9)<<"{\"schema\":\"remesh-capability-untimed-1\",\"library\":\"meshlib\",\"revision\":\""<<MESHLIB_BENCH_REVISION<<"\",\"adapter_source_state\":\""<<MESHLIB_BENCH_ADAPTER_REVISION<<"\",\"timing_permitted\":false,\"target_edge_length\":"<<length<<",\"max_angle_change_after_flip\":"<<settings.maxAngleChangeAfterFlip<<",\"use_curvature\":false,\"policy\":\"native-remesh-frozen-boundary-project-splits-zero-relaxation"<<(zeroDihedral?"-zero-dihedral-change":"")<<"\",\"source\":";
  print(source);std::cout<<",\"output\":";print(output);std::cout<<"}\n";
  return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
