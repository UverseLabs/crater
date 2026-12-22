@group(0) @binding(0) var<storage,read> seed:array<u32>;
@group(0) @binding(1) var<storage,read_write> tasks:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read_write> state:array<u32>;
@compute @workgroup_size(1)
fn begin(){
    if seed[5]!=0u {state[3]=0x40000000u|seed[5];return;}
    tasks[0]=vec4<u32>(seed[0],seed[2],seed[3],0u);state[4]=1u;
}
