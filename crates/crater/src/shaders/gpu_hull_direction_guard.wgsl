@group(0) @binding(0) var<uniform> info:Params;
struct Params {n:u32,res:u32,cap:u32,zero:u32}
@group(0) @binding(1) var<storage,read> source:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> record:array<u32>;
@group(0) @binding(3) var<storage,read_write> fails:array<atomic<u32>>;
@compute @workgroup_size(64)
// Only a closed convex hull whose outward facets contain every original point can be returned. Unsupported signs are positive and force a host fallback.
fn guard(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let face=wg.x;if record[0]!=1u ||face>=record[2] {return;}
 exact_zero=info.zero;
 let j=8u+5u*info.n+4u*face;
 let ai=8u+4u*record[j];let bi=8u+4u*record[j+1u];let ci=8u+4u*record[j+2u];
 let a=vec3<u32>(record[ai],record[ai+1u],record[ai+2u]);let b=vec3<u32>(record[bi],record[bi+1u],record[bi+2u]);let c=vec3<u32>(record[ci],record[ci+1u],record[ci+2u]);
 for(var p=lane;p<info.n;p+=64u){let d=source[p].xyz;
  if all(d==a)||all(d==b)||all(d==c){continue;}
  if orient3(a,b,c,d)>0 {atomicStore(&fails[0],1u);return;}
 }
}
