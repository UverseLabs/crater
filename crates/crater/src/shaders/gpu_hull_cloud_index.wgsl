struct IndexParams {
    count: u32,
    leaves: u32,
    level: u32,
    reserved: u32,
}
struct Bounds {
    lo: vec4<f32>,
    hi: vec4<f32>,
}
@group(0) @binding(0) var<uniform> dims: IndexParams;
@group(0) @binding(1) var<storage, read> points: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> sorted_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> bounds: array<Bounds>;
@group(0) @binding(4) var<storage, read_write> invalid: atomic<u32>;

fn coordinate_bits(id: u32) -> vec3<u32> {
    let p = points[id].xyz;
    return select(p, vec3<u32>(0u), p == vec3<u32>(0x80000000u));
}
fn ordered_key(x: u32) -> u32 {
    return select(x ^ 0x80000000u, ~x, (x >> 31u) != 0u);
}
fn strictly_before(a: vec3<u32>, b: vec3<u32>) -> bool {
    for (var i=0u; i<3u; i++) {
        if a[i] != b[i] {return ordered_key(a[i]) < ordered_key(b[i]);}
    }
    return false;
}
@compute @workgroup_size(64)
fn index_leaves(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let leaf = invocation.x;
    if leaf >= dims.leaves {return;}
    let limit = bitcast<f32>(0x7f7fffffu);
    var lo = vec3<f32>(limit);
    var hi = vec3<f32>(-limit);
    let end = min(16u*(leaf+1u),dims.count);
    for (var i=16u*leaf; i<end; i++) {
        let p = coordinate_bits(i);
        let mag = p & vec3<u32>(0x7fffffffu);
        // Invalid coordinates, unqualified subnormals and rows that are not
        // strictly sorted all decline the optional GPU certificate.
        if any(mag > vec3<u32>(0x47800000u)) ||
            any((mag > vec3<u32>(0u)) & (mag < vec3<u32>(0x00800000u))) {
            atomicStore(&invalid, 1u);
        }
        if i != 0u {
            if !strictly_before(coordinate_bits(i-1u),p) {atomicStore(&invalid,1u);}
        }
        sorted_ids[i] = i;
        lo = min(lo,bitcast<vec3<f32>>(p));
        hi = max(hi,bitcast<vec3<f32>>(p));
    }
    bounds[dims.leaves+leaf] = Bounds(vec4<f32>(lo,0.0),vec4<f32>(hi,0.0));
}

// A dispatch reads a completed child level and writes a disjoint parent range.
@compute @workgroup_size(64)
fn index_level(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x >= dims.level {return;}
    let parent = dims.level + invocation.x;
    let left = bounds[parent*2u];
    let right = bounds[parent*2u+1u];
    bounds[parent] = Bounds(min(left.lo,right.lo),max(left.hi,right.hi));
}
