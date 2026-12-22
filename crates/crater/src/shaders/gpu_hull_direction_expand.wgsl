// Copy the certified compact hull into the original input's public storage layout.
// Compact vertex IDs already follow the lexicographic order of all original points.
struct Dimensions { n:u32, resolution:u32, capacity:u32, zero:u32 }
@group(0) @binding(0) var<uniform> dims:Dimensions;
@group(0) @binding(1) var<storage,read> original:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> input_ranks:array<u32>;
@group(0) @binding(3) var<storage,read> active_counts:array<u32>;
@group(0) @binding(4) var<storage,read> compact_hull:array<u32>;
@group(0) @binding(5) var<storage,read_write> result:array<u32>;

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) id:vec3<u32>) {
    let i=id.x;
    if i<8u { result[i]=compact_hull[i]; }
    if compact_hull[0]!=1u { return; }
    let m=active_counts[0];
    let n=dims.n;
    if i<compact_hull[1] {
        let p=8u+4u*i;
        for(var k=0u;k<3u;k++){ result[p+k]=compact_hull[p+k]; }
        result[p+3u]=active_counts[4u+compact_hull[p+3u]];
    }
    if i<n {
        var disposition=n;
        let r=input_ranks[i];
        if r!=0u {
            let compact_disposition=compact_hull[8u+4u*m+r-1u];
            if compact_disposition!=m { disposition=compact_disposition; }
        }
        result[8u+4u*n+original[i].w]=disposition;
    }
    if i<compact_hull[2] {
        for(var k=0u;k<4u;k++){
            result[8u+5u*n+4u*i+k]=compact_hull[8u+5u*m+4u*i+k];
        }
    }
    if i<compact_hull[3] {
        for(var k=0u;k<4u;k++){
            result[8u+13u*n+4u*i+k]=compact_hull[8u+13u*m+4u*i+k];
        }
    }
    if i<compact_hull[4] {
        result[8u+21u*n+i]=compact_hull[8u+21u*m+i];
    }
}
