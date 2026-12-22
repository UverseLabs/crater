#include "../common/refit_stream.hpp"
#include <MRMesh/MRMesh.h>
#include <MRMesh/MRMeshBuilder.h>
#include <MRMesh/MRMeshIntersect.h>
#include <MRMesh/MRBitSet.h>
#ifdef BC_REFIT_DOUBLE
#include <MRMesh/MRParallelFor.h>
#endif
#include <oneapi/tbb/global_control.h>

class meshlib_refit {
  oneapi::tbb::global_control threads_;
  MR::Mesh mesh_;
  MR::VertBitSet changed_;
#ifdef BC_REFIT_DOUBLE
  std::vector<MR::Vector3d> origins_,directions_;
#else
  std::vector<MR::Vector3f> origins_,directions_,points_;
  std::vector<MR::FaceId> faces_;
  std::vector<float> distances_;
#endif
  float maximum_{};
  std::size_t changed_vertices_{};
public:
  meshlib_refit(const bc_refit::reader& input,std::size_t threads)
    :threads_(oneapi::tbb::global_control::max_allowed_parallelism,threads),maximum_(input.rays[0].maximum) {
    MR::VertCoords points;points.resize(input.points.size());
    for(std::size_t i=0;i<input.points.size();++i)points[MR::VertId(i)]={input.points[i][0],input.points[i][1],input.points[i][2]};
    MR::Triangulation triangles;triangles.resize(input.triangles.size());
    for(std::size_t i=0;i<input.triangles.size();++i)triangles[MR::FaceId(i)]={MR::VertId(input.triangles[i][0]),MR::VertId(input.triangles[i][1]),MR::VertId(input.triangles[i][2])};
    int skipped=0;MR::MeshBuilder::BuildSettings settings;settings.skippedFaceCount=&skipped;
    mesh_=MR::Mesh::fromTriangles(std::move(points),triangles,settings);
    // Query-specific import gate: open surfaces are allowed. Never silently
    // drop/repair soup triangles or relabel source update IDs to get a timing.
    bc_refit::require(skipped==0 && mesh_.points.size()==input.points.size()
      && std::size_t(mesh_.topology.numValidFaces())==input.triangles.size(),"not-equivalent: MeshLib source import lost faces/vertices");
    for(std::size_t i=0;i<input.points.size();++i) {
      const auto p=mesh_.points[MR::VertId(i)];
      for(std::size_t axis=0;axis<3;++axis)bc_refit::require(bc_refit::bits(p[axis])==bc_refit::bits(input.points[i][axis]),"not-equivalent: MeshLib changed source positions");
    }
    for(std::size_t i=0;i<input.triangles.size();++i) {
      bc_refit::require(mesh_.topology.hasFace(MR::FaceId(i)),"not-equivalent: MeshLib changed face IDs");
      const auto vertices=mesh_.topology.getTriVerts(MR::FaceId(i));
      const auto& expected=input.triangles[i];
      // A cyclic face rotation is the same indexed oriented face; no relabeling
      // or reversal is allowed. Vertex and face IDs themselves stay identical.
      bool matches=false;for(int shift=0;shift<3;++shift)matches|=int(vertices[0])==int(expected[shift]) && int(vertices[1])==int(expected[(shift+1)%3]) && int(vertices[2])==int(expected[(shift+2)%3]);
      bc_refit::require(matches,"not-equivalent: MeshLib changed source triangles");
    }
    changed_.resize(input.points.size());
    for(const auto& ray:input.rays) {origins_.push_back({ray.origin[0],ray.origin[1],ray.origin[2]});directions_.push_back({ray.direction[0],ray.direction[1],ray.direction[2]});}
#ifndef BC_REFIT_DOUBLE
    distances_.reserve(input.rays.size());faces_.reserve(input.rays.size());points_.reserve(input.rays.size());
#endif
    mesh_.getAABBTree();
  }
  void execute(const std::vector<bc_refit::edit>& edits,std::vector<bc_refit::hit>& output) {
    changed_.reset();changed_vertices_=edits.size();
    for(const auto& edit:edits) {mesh_.points[MR::VertId(edit.vertex)]={edit.position[0],edit.position[1],edit.position[2]};changed_.set(MR::VertId(edit.vertex));}
    mesh_.updateCaches(changed_);
#ifdef BC_REFIT_DOUBLE
    // MeshLib has a native double-ray overload but no double multi-ray API.
    // Use its own parallel-for wrapper, as its float multi-ray function does.
    // Mesh positions/AABBs remain native f32; ray/primitive math uses f64.
    mesh_.getAABBTree();
    MR::ParallelFor(std::size_t{0},output.size(),[&](std::size_t i) {
      const auto hit=MR::rayMeshIntersect(mesh_,MR::Line3d(origins_[i],directions_[i]),0.0,double(maximum_),nullptr,true);
      if(!hit) {output[i]={};return;}
      output[i]={true,hit.distanceAlongLine,{hit.proj.point.x,hit.proj.point.y,hit.proj.point.z}};
    });
#else
    MR::MultiRayMeshIntersectResult destinations;destinations.rayDistances=&distances_;destinations.isectFaces=&faces_;destinations.isectPts=&points_;
    MR::multiRayMeshIntersect(mesh_,origins_,directions_,destinations,0.0f,maximum_,true);
    for(std::size_t i=0;i<output.size();++i) {
      if(!faces_[i].valid()) {output[i]={};continue;}
      output[i]={true,distances_[i],{points_[i].x,points_[i].y,points_[i].z}};
    }
#endif
  }
  std::string diagnostics() const {return "{\"kind\":\"NativeUpdateCaches\",\"dirty_vertices\":"+std::to_string(changed_vertices_)+",\"dirty_triangles\":null,\"cumulative_rebuilds\":null}";}
};
int main(int argc,char** argv) {
#ifdef BC_REFIT_DOUBLE
  return bc_refit::run<meshlib_refit>(argc,argv,"meshlib",MESHLIB_BENCH_REVISION,MESHLIB_BENCH_ADAPTER_REVISION,"f64-query/f32-mesh",MESHLIB_BENCH_BUILD_CONFIGURATION,MESHLIB_BENCH_BUILD_FLAGS);
#else
  return bc_refit::run<meshlib_refit>(argc,argv,"meshlib",MESHLIB_BENCH_REVISION,MESHLIB_BENCH_ADAPTER_REVISION,"f32",MESHLIB_BENCH_BUILD_CONFIGURATION,MESHLIB_BENCH_BUILD_FLAGS);
#endif
}
