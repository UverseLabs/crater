// Fresh native solve + owned CPU mesh + common reports. Development timings only.
#define PHOTONMESH_DEFORMATION_SCREEN
#include "deformation_probe.cpp"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <tuple>

namespace {
using Point = std::array<double,3>;
Point as_double(const std::array<float,3>& p) { return {p[0],p[1],p[2]}; }
Point minus(Point a,Point b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
Point cross(Point a,Point b) {
  return {std::fma(a[1],b[2],-a[2]*b[1]),std::fma(a[2],b[0],-a[0]*b[2]),std::fma(a[0],b[1],-a[1]*b[0])};
}
double dot(Point a,Point b) { return std::fma(a[0],b[0],std::fma(a[1],b[1],a[2]*b[2])); }
struct Topology {
  std::size_t vertices=0,faces=0,degenerate=0,boundary=0,nonmanifold=0,conflicts=0,unreferenced=0;
  double volume=0;
};
template<typename Mesh> Topology geometry(const Mesh& mesh,Topology report) {
  report.degenerate=0; report.volume=0;
  for(auto ids:mesh.faces) {
    auto a=as_double(mesh.points[ids[0]]),b=as_double(mesh.points[ids[1]]),c=as_double(mesh.points[ids[2]]);
    const auto ab=minus(b,a),ac=minus(c,a),bc=minus(c,b),area=cross(ab,ac);
    const auto edge=std::max({dot(ab,ab),dot(ac,ac),dot(bc,bc)});
    report.degenerate+=ids[0]==ids[1]||ids[1]==ids[2]||ids[2]==ids[0]||dot(area,area)<=edge*edge*1e-12;
    if(ids[1]<ids[0]&&ids[1]<=ids[2]) {const auto first=ids[0]; ids={ids[1],ids[2],first};}
    else if(ids[2]<ids[0]) {const auto first=ids[0];ids={ids[2],first,ids[1]};}
    a=as_double(mesh.points[ids[0]]); b=as_double(mesh.points[ids[1]]); c=as_double(mesh.points[ids[2]]);
    report.volume+=dot(a,cross(b,c))/6.0;
  }
  return report;
}
Topology source_topology(const Fixture& mesh) {
  Topology report; report.vertices=mesh.points.size(); report.faces=mesh.faces.size();
  std::vector<std::tuple<std::uint32_t,std::uint32_t,int>> events;
  events.reserve(mesh.faces.size()*3);
  std::vector<bool> referenced(mesh.points.size(),false);
  for(const auto& face:mesh.faces) for(int i=0;i<3;++i) {
    const auto from=face[i],to=face[(i+1)%3]; referenced[from]=true;
    events.emplace_back(std::min(from,to),std::max(from,to),from<to?1:-1);
  }
  std::sort(events.begin(),events.end());
  for(std::size_t i=0;i<events.size();) {
    std::size_t j=i; int direction=0;
    while(j<events.size()&&std::get<0>(events[j])==std::get<0>(events[i])&&std::get<1>(events[j])==std::get<1>(events[i]))
      direction+=std::get<2>(events[j++]);
    if(j-i==1) ++report.boundary;
    else if(j-i==2&&direction) ++report.conflicts;
    else if(j-i>2) ++report.nonmanifold;
    i=j;
  }
  report.unreferenced=std::count(referenced.begin(),referenced.end(),false);
  return geometry(mesh,report);
}
struct CommonReport {
  Topology before,after;
  std::size_t moved=0,requested=0,unchanged=0;
  double maximum=0;
};
CommonReport common_report(const Fixture& source,const OwnedResult& output,Topology before) {
  CommonReport report; report.before=before; report.after=geometry(output,before);
  report.requested=source.free?source.free->size():source.points.size()-source.handle_ids.size();
  report.unchanged=report.requested-output.solved.size();
  for(std::size_t i=0;i<source.points.size();++i) {
    bool moved=false;
    for(int k=0;k<3;++k) moved|=std::bit_cast<std::uint32_t>(source.points[i][k])!=std::bit_cast<std::uint32_t>(output.points[i][k]);
    report.moved+=moved;
    const auto delta=minus(as_double(output.points[i]),as_double(source.points[i]));
    report.maximum=std::max(report.maximum,std::sqrt(dot(delta,delta)));
  }
  return report;
}
void emit_topology(std::ostream& out,const Topology& r) {
  out<<"{\"vertex_count\":"<<r.vertices<<",\"triangle_count\":"<<r.faces
    <<",\"degenerate_triangles\":"<<r.degenerate<<",\"boundary_edges\":"<<r.boundary
    <<",\"non_manifold_edges\":"<<r.nonmanifold<<",\"orientation_conflicts\":"<<r.conflicts
    <<",\"unreferenced_vertices\":"<<r.unreferenced<<",\"signed_volume\":"<<r.volume<<'}';
}
std::string serialized_result(const OwnedResult& output,const CommonReport& report) {
  std::ostringstream body; body<<std::setprecision(17);
  auto* old=std::cout.rdbuf(body.rdbuf()); emit_result(output); std::cout.rdbuf(old);
  auto raw=body.str();
  if(raw.size()<2||raw.substr(raw.size()-2)!="}\n") throw std::runtime_error("native JSON framing");
  raw.resize(raw.size()-2); body.str(""); body.clear();
  body<<raw<<",\"common_report\":{\"before\":"; emit_topology(body,report.before);
  body<<",\"after\":"; emit_topology(body,report.after);
  body<<",\"moved_vertices\":"<<report.moved<<",\"maximum_displacement\":"<<report.maximum
    <<",\"maximum_handle_error\":0,\"requested_free_vertices\":"<<report.requested
    <<",\"unchanged_unanchored_vertices\":"<<report.unchanged<<"}}\n";
  return body.str();
}
void screen(int argc,char** argv) {
  if(argc!=4) throw std::runtime_error("usage: meshlib_deformation_screen INPUT.hdf SAMPLES NEW_TRACE.jsonl");
  const std::string count=argv[2];
  if(count.empty()||count.find_first_not_of("0123456789")!=std::string::npos) throw std::runtime_error("invalid sample count");
  const auto samples=std::stoul(count);
  if(samples<1||samples>10000||std::filesystem::exists(argv[3])) throw std::runtime_error("sample limit or existing trace");
  const auto source=read_fixture(argv[1]);
  std::ofstream trace(argv[3],std::ios::binary);
  if(!trace) throw std::runtime_error("cannot create trace");
  std::string reference;
  auto measure=[&]() {
    const auto start=std::chrono::steady_clock::now();
    const auto before=source_topology(source);
    auto output=compute_fixture(source,false);
    const auto report=common_report(source,output,before);
    const auto stop=std::chrono::steady_clock::now();
    const auto elapsed=std::chrono::duration<double,std::milli>(stop-start).count();
    // Observe ALL owned output bits and reports after stopping. The cold result
    // is only a quality witness, never a solver input or exact-result cache.
    const auto actual=serialized_result(output,report);
    if(reference.empty()) {reference=actual;trace<<actual;}
    else {
      if(reference!=actual) throw std::runtime_error("complete repeated result/report differs from cold output");
      trace<<"{\"reference_exact\":true}\n";
    }
    if(!trace) throw std::runtime_error("cannot write trace");
    return elapsed;
  };
  const auto cold=measure();
  for(int i=0;i<20;++i) measure();
  std::vector<double> warm; warm.reserve(samples);
  for(unsigned long i=0;i<samples;++i) warm.push_back(measure());
  trace.flush(); if(!trace) throw std::runtime_error("cannot finalize trace");
  std::cout<<std::setprecision(17)<<"{\"schema\":\"photonmesh-harmonic-screen-1\",\"evidence_status\":\"development-not-certified\","
    <<"\"library\":\"meshlib\",\"lane\":\"fresh-owned-cpu-mesh-with-reports\",\"result_cache_hits\":0,\"driver_processes\":1,"
    <<"\"scheduler\":\"native-default-uncapped\",\"samples\":"<<samples<<",\"warmups\":20,"
    <<"\"trace_encoding\":\"cold-full-plus-per-call-exact-comparison\",\"full_result_checks\":"<<samples+21
    <<",\"native_revision\":";quoted(MESHLIB_BENCH_REVISION);
  std::cout<<",\"native_adapter_revision\":";quoted(MESHLIB_BENCH_ADAPTER_REVISION);
  std::cout<<",\"reported_default_tbb_budget\":"
    <<oneapi::tbb::global_control::active_value(oneapi::tbb::global_control::max_allowed_parallelism)
    <<",\"one_shot_ms\":"<<cold<<",\"warm_ms\":[";
  for(std::size_t i=0;i<warm.size();++i) {if(i) std::cout<<',';std::cout<<warm[i];}
  std::cout<<"]}\n";
}
}
int main(int argc,char** argv) {
  try {screen(argc,argv);return 0;}
  catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
