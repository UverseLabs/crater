#include "../common/refit_stream.hpp"
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/core/ray.hpp>
#include <trueform/core/ray_config.hpp>
#include <trueform/spatial/aabb_mod_tree.hpp>
#include <trueform/spatial/policy/tree.hpp>
#include <trueform/spatial/ray_hit.hpp>
#include <trueform/spatial/tree_config.hpp>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>

template<class Real> class basic_trueform_refit {
  oneapi::tbb::global_control threads_;
  tf::polygons_buffer<int,Real,3,3> mesh_;
  tf::aabb_mod_tree<int,Real,3> tree_;
  std::vector<bc_refit::ray> rays_;
  std::vector<std::size_t> offsets_;
  std::vector<int> incident_,dirty_;
  std::vector<std::uint32_t> marks_;
  std::uint32_t epoch_{};
  std::size_t changed_vertices_{};
  std::size_t updates_{},rebuilds_{};
  std::string kind_;
public:
#ifdef BC_REFIT_PROBE
  // Diagnostic target only: never present in the timed adapter build.
  auto& probe_mesh() { return mesh_; }
  auto& probe_tree() { return tree_; }
#endif
  basic_trueform_refit(const bc_refit::reader& input,std::size_t threads)
    :threads_(oneapi::tbb::global_control::max_allowed_parallelism,threads),rays_(input.rays) {
    mesh_.points_buffer().allocate(input.points.size());
    mesh_.faces_buffer().allocate(input.triangles.size());
    for(std::size_t i=0;i<input.points.size();++i)for(std::size_t axis=0;axis<3;++axis)mesh_.points_buffer()[i][axis]=input.points[i][axis];
    for(std::size_t i=0;i<input.triangles.size();++i)for(std::size_t axis=0;axis<3;++axis)mesh_.faces_buffer()[i][axis]=int(input.triangles[i][axis]);
    // Immutable incidence is prepared once; dirty-face discovery remains timed.
    offsets_.resize(input.points.size()+1);
    for(const auto& face:input.triangles)for(auto vertex:face)++offsets_[vertex+1];
    for(std::size_t i=1;i<offsets_.size();++i)offsets_[i]+=offsets_[i-1];
    incident_.resize(offsets_.back());auto cursor=offsets_;
    for(std::size_t face=0;face<input.triangles.size();++face)for(auto vertex:input.triangles[face])incident_[cursor[vertex]++]=int(face);
    marks_.resize(input.triangles.size());dirty_.reserve(input.triangles.size());
    tree_.build(mesh_.polygons(),tf::config_tree(4,4));
  }
  void execute(const std::vector<bc_refit::edit>& edits,std::vector<bc_refit::hit>& output) {
    ++epoch_;dirty_.clear();changed_vertices_=edits.size();
    for(const auto& edit:edits) {
      for(std::size_t axis=0;axis<3;++axis)mesh_.points_buffer()[edit.vertex][axis]=edit.position[axis];
      for(auto slot=offsets_[edit.vertex];slot<offsets_[edit.vertex+1];++slot) {
        const int face=incident_[slot];
        if(marks_[face]!=epoch_) {marks_[face]=epoch_;dirty_.push_back(face);}
      }
    }
    const auto polygons=mesh_.polygons();
    if(dirty_.empty()) {kind_="PositionsOnly";}
    else {
      tree_.update(polygons,dirty_,[&](int face){return marks_[face]!=epoch_;},tf::config_tree(4,4));
      // Native build clears delta storage; nonempty dirty updates otherwise
      // retain those faces in the delta. Do not infer the path from timings.
      if(tree_.delta_ids().empty()) {kind_="Rebuild";++rebuilds_;}
      else {kind_="MainDeltaUpdate";++updates_;}
    }
    // A tagged view captures ranges. Recreate it AFTER the update that may have
    // reallocated either native tree, and query both main and delta natively.
    const auto form=polygons|tf::tag(tree_);
    oneapi::tbb::parallel_for(std::size_t{0},rays_.size(),[&](std::size_t index) {
      const auto& query=rays_[index];
      const auto ray=tf::make_ray(tf::point<Real,3>{query.origin[0],query.origin[1],query.origin[2]},
          tf::vector<Real,3>{query.direction[0],query.direction[1],query.direction[2]});
      const auto hit=tf::ray_hit(ray,form,tf::make_ray_config(Real{0},Real(query.maximum)));
      if(!hit) {output[index]={};return;}
      output[index]={true,float(hit.info.t),{float(hit.info.point[0]),float(hit.info.point[1]),float(hit.info.point[2])}};
    });
  }
  std::string diagnostics() const {
    std::ostringstream out;out<<"{\"kind\":\""<<kind_<<"\",\"dirty_vertices\":"<<changed_vertices_<<",\"dirty_triangles\":"<<dirty_.size()
      <<",\"main_id_storage\":"<<tree_.main_tree().ids().size()<<",\"delta_ids\":"<<tree_.delta_ids().size()
      <<",\"cumulative_main_delta_updates\":"<<updates_<<",\"cumulative_rebuilds\":"<<rebuilds_<<"}";return out.str();
  }
};
using trueform_refit=basic_trueform_refit<float>;

#ifndef BC_REFIT_PROBE
int main(int argc,char** argv) {
#ifdef BC_REFIT_DOUBLE
  return bc_refit::run<basic_trueform_refit<double>>(argc,argv,"trueform",TF_BENCH_TRUEFORM_REVISION,TF_BENCH_ADAPTER_REVISION,"f64",TF_BENCH_BUILD_CONFIGURATION,TF_BENCH_BUILD_FLAGS);
#else
  return bc_refit::run<trueform_refit>(argc,argv,"trueform",TF_BENCH_TRUEFORM_REVISION,TF_BENCH_ADAPTER_REVISION,"f32",TF_BENCH_BUILD_CONFIGURATION,TF_BENCH_BUILD_FLAGS);
#endif
}
#endif
