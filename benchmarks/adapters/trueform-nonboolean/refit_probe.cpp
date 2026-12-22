// Diagnostic only. Reuse the actual incremental adapter, then compare a frozen
// frame against fresh native float/double trees and direct primitive checks.
// This target emits no benchmark timing or BCRHIT output.
#define BC_REFIT_PROBE
#include "refit.cpp"
#include <trueform/core/ray_triangle_check.hpp>
#include <set>

namespace {
std::uint32_t index_argument(const char* text) {
  const std::string value(text);
  bc_refit::require(!value.empty() && std::all_of(value.begin(),value.end(),
      [](char c){return c>='0' && c<='9';}),"index must be an unsigned integer");
  const auto result=std::stoull(value);
  bc_refit::require(result<=std::numeric_limits<std::uint32_t>::max(),"index overflow");
  return static_cast<std::uint32_t>(result);
}

void number(double value) {
  if(std::isfinite(value)) std::cout<<value; else std::cout<<"null";
}
template<class Point> void xyz(const Point& point) {
  std::cout<<'[';
  for(int axis=0;axis<3;++axis) {if(axis)std::cout<<',';number(point[axis]);}
  std::cout<<']';
}
template<class Hit> void tree_hit(const Hit& hit) {
  std::cout<<"{\"present\":"<<(hit?"true":"false");
  if(hit) {
    std::cout<<",\"triangle\":"<<hit.element<<",\"distance\":";number(hit.info.t);
    std::cout<<",\"point\":";xyz(hit.info.point);
  }
  std::cout<<'}';
}
template<class Hit> void primitive_hit(const Hit& hit) {
  std::cout<<"{\"present\":"<<(hit?"true":"false")<<",\"status\":"<<int(hit.status);
  if(hit) {std::cout<<",\"distance\":";number(hit.t);}
  std::cout<<'}';
}

using point64=std::array<double,3>;
point64 subtract(const point64& a,const point64& b) {return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
point64 cross(const point64& a,const point64& b) {
  return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double dot(const point64& a,const point64& b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
void independent_probe(const std::array<point64,3>& vertices,const bc_refit::ray& ray) {
  const point64 origin{ray.origin[0],ray.origin[1],ray.origin[2]};
  const point64 direction{ray.direction[0],ray.direction[1],ray.direction[2]};
  const auto e1=subtract(vertices[1],vertices[0]),e2=subtract(vertices[2],vertices[0]);
  const auto p=cross(direction,e2);
  const auto determinant=dot(e1,p);
  if(determinant==0 || !std::isfinite(determinant)) {std::cout<<"null";return;}
  const auto s=subtract(origin,vertices[0]),q=cross(s,e1);
  const auto u=dot(s,p)/determinant,v=dot(direction,q)/determinant;
  const auto t=dot(e2,q)/determinant,w=1-u-v;
  const bool inside=u>=0 && v>=0 && w>=0 && t>=0 && t<=ray.maximum;
  std::cout<<"{\"u\":";number(u);std::cout<<",\"v\":";number(v);
  std::cout<<",\"w\":";number(w);std::cout<<",\"t\":";number(t);
  std::cout<<",\"determinant\":";number(determinant);
  std::cout<<",\"inside\":"<<(inside?"true":"false")<<'}';
}

int probe(int argc,char** argv) {
  bc_refit::require(argc>=5,"usage: trueform_refit_probe input.bcr frame ray threads [triangle ...]");
  const auto frame=index_argument(argv[2]),ray_index=index_argument(argv[3]),threads=index_argument(argv[4]);
  bc_refit::require(threads>0 && threads<=1024,"thread count must be 1..1024");
  bc_refit::reader input(argv[1]);
  bc_refit::require(frame<input.frames,"frame out of range");
  bc_refit::require(ray_index<input.rays.size(),"ray out of range");
  std::set<std::uint32_t> facets;
  for(int argument=5;argument<argc;++argument) {
    const auto triangle=index_argument(argv[argument]);
    bc_refit::require(triangle<input.triangles.size(),"triangle out of range");
    facets.insert(triangle);
  }
  trueform_refit incremental(input,threads);
  std::vector<bc_refit::hit> hits(input.rays.size());
  std::vector<bc_refit::edit> edits;
  std::uint32_t current=0;
  // Preserve the exact update history through the requested frame, then keep
  // reading without changing that frozen engine so finish verifies all bytes.
  while(input.next(edits)) {if(current<=frame)incremental.execute(edits,hits);++current;}
  const auto hash=input.finish();
  auto& mesh=incremental.probe_mesh();
  const auto& query=input.rays[ray_index];
  const auto ray32=tf::make_ray(tf::point<float,3>{query.origin[0],query.origin[1],query.origin[2]},
      tf::vector<float,3>{query.direction[0],query.direction[1],query.direction[2]});
  const auto ray64=tf::make_ray(tf::point<double,3>{query.origin[0],query.origin[1],query.origin[2]},
      tf::vector<double,3>{query.direction[0],query.direction[1],query.direction[2]});
  const auto config32=tf::make_ray_config(0.0f,query.maximum);
  const auto config64=tf::make_ray_config(0.0,double(query.maximum));
  const auto incremental_hit=tf::ray_hit(ray32,mesh.polygons()|tf::tag(incremental.probe_tree()),config32);
  tf::aabb_mod_tree<int,float,3> fresh32;
  fresh32.build(mesh.polygons(),tf::config_tree(4,4));
  const auto fresh_hit32=tf::ray_hit(ray32,mesh.polygons()|tf::tag(fresh32),config32);

  // Widen the current serialized-f32 coordinates exactly. Use a double mesh,
  // tree, ray AND config, never an unsupported mixed scalar traversal.
  tf::polygons_buffer<int,double,3,3> mesh64;
  mesh64.points_buffer().allocate(input.points.size());
  mesh64.faces_buffer().allocate(input.triangles.size());
  for(std::size_t i=0;i<input.points.size();++i)for(int axis=0;axis<3;++axis)
    mesh64.points_buffer()[i][axis]=double(mesh.points_buffer()[i][axis]);
  for(std::size_t i=0;i<input.triangles.size();++i)for(int axis=0;axis<3;++axis)
    mesh64.faces_buffer()[i][axis]=int(input.triangles[i][axis]);
  tf::aabb_mod_tree<int,double,3> fresh64;
  fresh64.build(mesh64.polygons(),tf::config_tree(4,4));
  const auto fresh_hit64=tf::ray_hit(ray64,mesh64.polygons()|tf::tag(fresh64),config64);
  if(incremental_hit)facets.insert(static_cast<std::uint32_t>(incremental_hit.element));
  if(fresh_hit32)facets.insert(static_cast<std::uint32_t>(fresh_hit32.element));
  if(fresh_hit64)facets.insert(static_cast<std::uint32_t>(fresh_hit64.element));

  std::cout<<std::setprecision(17)<<"{\"schema\":\"trueform-refit-probe-v1\",\"frame\":"<<frame
      <<",\"ray\":"<<ray_index<<",\"input_sha256\":\""<<hash<<"\",\"library_revision\":\""
      <<TF_BENCH_TRUEFORM_REVISION<<"\",\"purpose\":\"diagnostic-only; not a benchmark or exact-predicate proof\""
      <<",\"ray_origin\":";xyz(query.origin);std::cout<<",\"ray_direction\":";xyz(query.direction);
  std::cout<<",\"ray_maximum\":";number(query.maximum);
  std::cout<<",\"native_f32_epsilon\":";number(tf::epsilon<float>);
  std::cout<<",\"native_f64_epsilon\":";number(tf::epsilon<double>);
  std::cout<<",\"incremental_f32\":";tree_hit(incremental_hit);
  std::cout<<",\"fresh_f32\":";tree_hit(fresh_hit32);
  std::cout<<",\"fresh_f64\":";tree_hit(fresh_hit64);
  std::cout<<",\"facets\":[";
  bool first=true;
  for(auto id:facets) {
    bc_refit::require(id<input.triangles.size(),"native returned invalid facet");
    if(!first)std::cout<<',';first=false;
    const auto& indices=input.triangles[id];
    std::array<point64,3> vertices;
    std::cout<<"{\"triangle\":"<<id<<",\"vertex_ids\":["<<indices[0]<<','<<indices[1]<<','<<indices[2]<<"],\"vertex_bits\":[";
    for(int corner=0;corner<3;++corner) {
      if(corner)std::cout<<',';std::cout<<'[';
      for(int axis=0;axis<3;++axis) {
        const float value=mesh.points_buffer()[indices[corner]][axis];
        vertices[corner][axis]=double(value);
        if(axis)std::cout<<',';std::cout<<bc_refit::bits(value);
      }
      std::cout<<']';
    }
    std::cout<<"],\"native_f32\":";
    primitive_hit(tf::core::ray_triangle_check(ray32,mesh.polygons()[id],config32));
    std::cout<<",\"native_f64\":";
    primitive_hit(tf::core::ray_triangle_check(ray64,mesh64.polygons()[id],config64));
    std::cout<<",\"independent_f64\":";independent_probe(vertices,query);
    std::cout<<'}';
  }
  std::cout<<"]}\n";
  return 0;
}
} // namespace

int main(int argc,char** argv) {
  try {return probe(argc,argv);}
  catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
