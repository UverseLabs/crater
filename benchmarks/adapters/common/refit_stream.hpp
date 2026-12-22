#pragma once
// Development-only stateful comparator. Never feed these records into the
// immutable-repeat matrix assembler without separate moving certification.
#include "refit_sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace bc_refit {
using point = std::array<float,3>;
struct ray { point origin, direction; float maximum; };
struct edit { std::uint32_t vertex; point position; };
struct hit { bool present{}; float distance{}; point position{}; };
inline void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
inline std::uint32_t bits(float value) { std::uint32_t out{}; std::memcpy(&out,&value,4); return out; }

class reader {
  std::ifstream file_;
  std::uint64_t remaining_{};
  sha256 hash_;
  std::uint32_t next_{};
  std::vector<point> current_;
  std::vector<std::uint32_t> marks_;
  std::uint8_t byte() {
    require(remaining_>0,"truncated refit workload");
    char value{}; require(bool(file_.get(value)),"cannot read refit workload");
    --remaining_; hash_.add_byte(static_cast<std::uint8_t>(value));
    return static_cast<std::uint8_t>(value);
  }
  std::uint32_t word() { std::uint32_t out{}; for(unsigned shift=0;shift<32;shift+=8) out|=std::uint32_t(byte())<<shift; return out; }
  float number() { const auto raw=word(); float value{}; std::memcpy(&value,&raw,4); require(std::isfinite(value),"non-finite workload coordinate"); return value; }
  point xyz() {return {number(),number(),number()};}
public:
  std::vector<point> points;
  std::vector<std::array<std::uint32_t,3>> triangles;
  std::vector<ray> rays;
  std::uint32_t frames{};
  explicit reader(const std::string& path):file_(path,std::ios::binary) {
    require(bool(file_),"cannot open refit input");
    remaining_=std::filesystem::file_size(path);
    for(char expected:std::string("BCREFIT1")) require(byte()==static_cast<std::uint8_t>(expected),"bad refit magic");
    const auto v=word(),t=word(),r=word(); frames=word();
    require(v>0 && v<=16777216 && t>0 && t<=33554432 && r>0 && r<=1048576 && frames>=3 && frames<=10002,"refit count outside protocol limits");
    require(std::uint64_t(v)*12+std::uint64_t(t)*12+std::uint64_t(r)*28+std::uint64_t(frames)*20<=remaining_,"truncated counted payload");
    points.reserve(v); triangles.reserve(t); rays.reserve(r);
    for(std::uint32_t i=0;i<v;++i) points.push_back(xyz());
    for(std::uint32_t i=0;i<t;++i) {
      const std::array<std::uint32_t,3> face{word(),word(),word()};
      for(auto id:face) require(id<v,"triangle ID out of range");
      triangles.push_back(face);
    }
    for(std::uint32_t i=0;i<r;++i) {
      ray query{xyz(),xyz(),number()};
      const auto& d=query.direction;
      const float length2=(d[0]*d[0]+d[1]*d[1])+d[2]*d[2];
      require(std::isfinite(length2) && std::abs(length2-1.0f)<=8*std::numeric_limits<float>::epsilon(),"non-normalized ray");
      require(query.maximum>0 && (rays.empty() || bits(query.maximum)==bits(rays[0].maximum)),"inconsistent or nonpositive ray bound");
      rays.push_back(query);
    }
    current_=points; marks_.resize(v);
  }
  bool next(std::vector<edit>& edits) {
    if(next_==frames) return false;
    const auto count=word();
    require(count>0 && count<=points.size(),"invalid edit count");
    require(std::uint64_t(count)*16+std::uint64_t(frames-next_-1)*20<=remaining_,"truncated edits");
    edits.clear(); edits.reserve(count);
    for(std::uint32_t i=0;i<count;++i) {
      edit value{word(),xyz()};
      require(value.vertex<points.size(),"updated vertex out of range");
      require(marks_[value.vertex]!=next_+1,"duplicate vertex edit");
      require(current_[value.vertex]!=value.position,"no-op vertex edit in moving stream");
      marks_[value.vertex]=next_+1; edits.push_back(value);
    }
    for(const auto& value:edits) current_[value.vertex]=value.position;
    ++next_; return true;
  }
  std::string finish() const {require(next_==frames && remaining_==0,"unconsumed or trailing workload data");return hash_.hex();}
};

class hit_writer {
  std::ofstream file_;
  sha256 hash_;
  std::uint32_t frames_,rays_,next_{};
  void byte(std::uint8_t value) {file_.put(static_cast<char>(value));require(bool(file_),"cannot write hit stream");hash_.add_byte(value);}
  void word(std::uint32_t value) {for(unsigned shift=0;shift<32;shift+=8) byte(static_cast<std::uint8_t>(value>>shift));}
public:
  hit_writer(const std::string& path,std::uint32_t frames,std::uint32_t rays):frames_(frames),rays_(rays) {
    require(!std::filesystem::exists(path),"output already exists");
    file_.open(path,std::ios::binary); require(bool(file_),"cannot create hit stream");
    for(char value:std::string("BCRHIT01")) byte(static_cast<std::uint8_t>(value));
    word(frames); word(rays);
  }
  void frame(const std::vector<hit>& hits) {
    require(next_<frames_ && hits.size()==rays_,"output dimensions mismatch");
    for(const auto& value:hits) {
      require(std::isfinite(value.distance) && value.distance>=0,"invalid output distance");
      for(float coordinate:value.position) require(std::isfinite(coordinate),"invalid output position");
      if(!value.present) {require(bits(value.distance)==0,"noncanonical miss");for(float coordinate:value.position) require(bits(coordinate)==0,"noncanonical miss");}
    }
    word(next_++);
    for(const auto& value:hits) {word(value.present?1:0);word(bits(value.distance));for(float coordinate:value.position)word(bits(coordinate));}
  }
  std::string finish() {require(next_==frames_,"missing output frames");file_.flush();require(bool(file_),"cannot flush hit stream");return hash_.hex();}
};

inline double percentile(std::vector<double> values,double fraction) {
  require(!values.empty(),"empty timing samples"); std::sort(values.begin(),values.end());
  const auto rank=static_cast<std::size_t>(std::ceil(values.size()*fraction));
  return values[std::min(values.size()-1,rank?rank-1:0)];
}

// Engine(reader) owns native geometry/acceleration. execute performs all native
// writes/update/query/materialization; diagnostics is called only after timing.
template<class Engine> int run(int argc,char** argv,const char* library,const char* revision,const char* adapter_revision,
  const char* native_scalar="unreported",const char* build_configuration="unreported",const char* build_flags="unreported") {
  try {
    require(argc==5,"usage: adapter input.bcr output.bch report.json threads");
    require(!std::filesystem::exists(argv[2]) && !std::filesystem::exists(argv[3]),"output/report already exists");
    require(std::filesystem::weakly_canonical(argv[2]) != std::filesystem::weakly_canonical(argv[3]),"output and report paths must be distinct");
    const std::string thread_text(argv[4]);
    require(!thread_text.empty() && std::all_of(thread_text.begin(),thread_text.end(),[](char c){return c>='0' && c<='9';}),"thread count must be a positive integer");
    const auto threads=std::stoul(thread_text); require(threads>0 && threads<=1024,"thread count must be 1..1024");
    reader input(argv[1]);
    const auto preparation_start=std::chrono::steady_clock::now();
    Engine engine(input,threads);
    std::vector<hit> hits(input.rays.size());
    const auto preparation_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-preparation_start).count();
    hit_writer output(argv[2],input.frames,static_cast<std::uint32_t>(input.rays.size()));
    std::vector<edit> edits;
    std::vector<double> times;
    std::vector<std::string> diagnostics;
    while(input.next(edits)) {
      const auto start=std::chrono::steady_clock::now();
      engine.execute(edits,hits);
      const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
      times.push_back(elapsed); diagnostics.push_back(engine.diagnostics()); output.frame(hits);
    }
    const auto input_hash=input.finish(),output_hash=output.finish();
    const std::vector<double> samples(times.begin()+2,times.end());
    const auto median=percentile(samples,0.5);
    std::vector<double> deviations;for(auto value:samples) deviations.push_back(std::abs(value-median));
    // Recheck after writing hits: on case-insensitive filesystems a differently
    // cased output/report spelling can refer to the file just created.
    require(!std::filesystem::exists(argv[3]),"report already exists or aliases output");
    std::ofstream report(argv[3]);require(bool(report),"cannot create report");report<<std::setprecision(17);
    report<<"{\"schema\":\"boolcompute-refit-development-v1\",\"feature_id\":\"spatial.refittable-mesh-query\",\"library\":\""<<library
      <<"\",\"library_revision\":\""<<revision<<"\",\"adapter_revision\":\""<<adapter_revision
      <<"\",\"native_scalar\":\""<<native_scalar
      <<"\",\"build_configuration\":\""<<build_configuration<<"\",\"build_flags\":\""<<build_flags
      <<"\",\"validation_status\":\"requires-separate-replay-and-cross-library-certification\",\"execution\":\"cpu\",\"thread_budget\":"<<threads
      <<",\"input_sha256\":\""<<input_hash<<"\",\"output_sha256\":\""<<output_hash<<"\",\"vertices\":"<<input.points.size()
      <<",\"triangles\":"<<input.triangles.size()<<",\"ray_count\":"<<input.rays.size()<<",\"result_cache_hits\":0"
      <<",\"timed_scope\":\"absolute vertex writes, dirty-face discovery, native update/rebuild, bounded first-hit batch and ordered CPU materialization\""
      <<",\"preparation_ms\":"<<preparation_ms<<",\"prepared_first_ms\":"<<times[0]<<",\"preparation_plus_first_ms\":"<<preparation_ms+times[0]
      <<",\"discarded_warmup_ms\":"<<times[1]<<",\"median_ms\":"<<median<<",\"p95_ms\":"<<percentile(samples,.95)
      <<",\"p99_ms\":"<<percentile(samples,.99)<<",\"mad_ms\":"<<percentile(deviations,.5)<<",\"samples_ms\":[";
    for(std::size_t i=0;i<samples.size();++i)report<<(i?",":"")<<samples[i];
    report<<"],\"frames\":[";for(std::size_t i=0;i<diagnostics.size();++i)report<<(i?",":"")<<diagnostics[i];report<<"]}\n";
    report.flush();require(bool(report),"cannot flush report");return 0;
  } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
} // namespace bc_refit
