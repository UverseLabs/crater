struct Config { vertices:u32, edges:u32, faces:u32, count:u32 }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<storage,read> limits:array<u32>;
@group(0) @binding(2) var<storage,read> retired:array<u32>;
@group(0) @binding(3) var<storage,read_write> stats:array<atomic<u32>>;

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) gid:vec3u) {
    let offset=gid.x*9u;
    if offset>=arrayLength(&retired) {return;}
    if limits[2]==1u {atomicAdd(&stats[11],1u);return;}
    let next=retired[offset];
    if next>=limits[1] {return;}
    let boundary=4u+8u*(limits[3]*(cfg.count+1u)+next);
    for(var j=0u;j<8u;j++){
        let old=retired[offset+1u+j];let future=limits[boundary+j];
        if old!=future {
            if old<future {atomicAdd(&stats[11],1u);}
            return;
        }
    }
}
