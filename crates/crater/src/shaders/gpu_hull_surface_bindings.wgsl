struct Params { n:u32, unused:u32, spare:u32, zero:u32 }
@group(0) @binding(0) var<uniform> info:Params;
@group(0) @binding(1) var<storage,read> point:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read_write> proposed:array<u32>;
@group(0) @binding(3) var<storage,read_write> edge:array<vec4<u32>>;
@group(0) @binding(4) var<storage,read_write> output:array<u32>;
fn xyz(i:u32)->vec3<f32> {return bitcast<vec3<f32>>(point[i].xyz);}
