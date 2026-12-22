struct Cfg { count:u32, size:u32, sortk:u32, sortj:u32 }
@group(0) @binding(0) var<storage,read> cf:array<vec4<u32>>;
@group(0) @binding(1) var<storage,read> cv:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> pairs:array<vec2<u32>>;
@group(0) @binding(3) var<storage,read_write> rep:array<atomic<u32>>;
@group(0) @binding(4) var<storage,read_write> signs:array<i32>;
@group(0) @binding(5) var<storage,read_write> contacts:array<vec4<u32>>;
@group(0) @binding(6) var<uniform> cfg:Cfg;
fn select_point(id:u32,pair:vec2<u32>)->vec3<u32>{
  let face=cf[select(pair.x,pair.y,id>=3u)]; return cv[face[id%3u]].xyz;
}
