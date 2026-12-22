struct Params { n:u32, resolution:u32, capacity:u32, zero:u32 }
@group(0) @binding(0) var<uniform> info:Params;
@group(0) @binding(1) var<storage,read> source:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read_write> corners:array<u32>;
@group(0) @binding(3) var<storage,read_write> cells:array<u32>;
@group(0) @binding(4) var<storage,read_write> flags:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> compact:array<vec4<u32>>;
@group(0) @binding(6) var<storage,read_write> active_counts:array<u32>;
@group(0) @binding(7) var<storage,read_write> pairs:array<atomic<u32>>;
fn xyz(i:u32)->vec3<f32>{return bitcast<vec3<f32>>(source[i].xyz);}
var<workgroup> dots:array<f32,64>;
var<workgroup> ids:array<u32,64>;
var<workgroup> list_size:atomic<u32>;
@compute @workgroup_size(64)
// Find a source support point at each corner of the six directional grids.
fn witnesses(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let side=info.resolution+1u;
 let face=wg.x/(side*side); let x=wg.x%side;let y=(wg.x/side)%side;
 let axis=face/2u;let u=(axis+1u)%3u;let v=(axis+2u)%3u;
 let sign=select(-1.,1.,face%2u==1u);
 let cx=2.*f32(x)/f32(info.resolution)-1.;let cy=2.*f32(y)/f32(info.resolution)-1.;
 var best=-3.4e38;var id=info.n;
 for(var i=lane;i<info.n;i+=64u){let p=xyz(i);let score=sign*p[axis]+cx*p[u]+cy*p[v];if score>best{best=score;id=i;}}
 dots[lane]=best;ids[lane]=id;workgroupBarrier();
 for(var step=32u;step>0u;step/=2u){
  if lane<step {let other=lane+step;if dots[other]>dots[lane] ||(dots[other]==dots[lane] && ids[other]<ids[lane]){dots[lane]=dots[other];ids[lane]=ids[other];}}
  workgroupBarrier();
 }
 if lane==0u {corners[wg.x]=ids[0];}
}
@compute @workgroup_size(64)
// A cell direction is (sign,u,v) up to cyclic permutation. Discard any point dominated over that cell by a corner witness. This speculative pass cannot authorize a hull.
fn screen(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let r=info.resolution;let face=wg.x/(r*r);let x=wg.x%r;let y=(wg.x/r)%r;
 let base=face*(r+1u)*(r+1u)+y*(r+1u)+x;
 let w=array<vec3<f32>,4>(xyz(corners[base]),xyz(corners[base+1u]),xyz(corners[base+r+1u]),xyz(corners[base+r+2u]));
 let axis=face/2u;let u=(axis+1u)%3u;let v=(axis+2u)%3u;
 let sign=select(-1.,1.,face%2u==1u);let cell_half=1./f32(r);
 let cx=f32(2u*x+1u)*cell_half-1.;let cy=f32(2u*y+1u)*cell_half-1.;
 if lane==0u{atomicStore(&list_size,0u);}workgroupBarrier();
 for(var i=lane;i<info.n;i+=64u){
  let p=xyz(i);var survives=true;
  for(var k=0u;k<4u;k++){let d=p-w[k];if d[axis]*sign+d[u]*cx+d[v]*cy+cell_half*(abs(d[u])+abs(d[v])) < -0.000001 {survives=false;break;}}
  if survives {atomicStore(&flags[i],1u); let j=atomicAdd(&list_size,1u);if j<64u{cells[wg.x*65u+1u+j]=i;}}
 }
 workgroupBarrier();if lane==0u{cells[wg.x*65u]=atomicLoad(&list_size);}
}
@compute @workgroup_size(1)
// Preserve lexicographic order while compacting the union of the cell lists.
fn ranks(){
 var survivors=0u;
 for(var i=0u;i<info.n;i++){if atomicLoad(&flags[i])!=0u {
  if survivors>=info.capacity {active_counts[0]=0u;return;}
  compact[survivors]=vec4<u32>(source[i].xyz,survivors);
  active_counts[4u+survivors]=source[i].w;
  atomicStore(&flags[i],survivors+1u);survivors++;
 }}
 active_counts[0]=survivors;
}
@compute @workgroup_size(64)
// Co-occurring points nominate both directed edges. Overflow discards the list, leaving closure and full containment to decide whether the remaining nominations suffice.
fn mark(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let n=active_counts[0];let count=cells[wg.x*65u];if n<4u||count>64u{return;}
 for(var i=lane;i<count*count;i+=64u){
  let a=atomicLoad(&flags[cells[wg.x*65u+1u+i/count]])-1u;
  let b=atomicLoad(&flags[cells[wg.x*65u+1u+i%count]])-1u;
  if a!=b{atomicStore(&pairs[a*n+b],1u);}
 }
}
