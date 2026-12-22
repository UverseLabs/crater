// Canonical candidate rank and mesh conversion for a bounded device Minkowski hull.
struct Params {
    pairs: u32,
    padded: u32,
    right_count: u32,
    subtract: u32,
    width: u32,
    stride: u32,
    vertices: u32,
    triangles: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> lhs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rhs: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ordered: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> canonical: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> rejected: atomic<u32>;
@group(0) @binding(6) var<storage, read> hull: array<u32>;
@group(0) @binding(7) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> indices: array<u32>;

fn numeric_keys(bits: vec3<u32>) -> vec3<u32> {
    return select(bits ^ vec3u(0x80000000u), ~bits, (bits >> vec3u(31u)) != vec3u(0u));
}

fn before(a: vec4<u32>, b: vec4<u32>) -> bool {
    let x = numeric_keys(a.xyz);
    let y = numeric_keys(b.xyz);
    if x.x != y.x { return x.x < y.x; }
    if x.y != y.y { return x.y < y.y; }
    if x.z != y.z { return x.z < y.z; }
    return a.w < b.w;
}

@compute @workgroup_size(64)
fn candidates(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.padded { return; }
    if i >= params.pairs {
        ordered[i] = vec4u(0x7f800000u, 0x7f800000u, 0x7f800000u, 0xffffffffu);
        return;
    }
    let a = lhs[i / params.right_count].xyz;
    let b = rhs[i % params.right_count].xyz;
    let value = a + select(b, -b, params.subtract != 0u);
    let bits = bitcast<vec3<u32>>(value);
    let magnitude = bits & vec3u(0x7fffffffu);
    if any(magnitude > vec3u(0x47800000u)) { atomicStore(&rejected, 1u); }
    ordered[i] = vec4u(select(bits, vec3u(0u), magnitude == vec3u(0u)), i);
}

@compute @workgroup_size(64)
fn sort_stage(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = id.x;
    if pair >= params.padded / 2u { return; }
    let i = 2u * pair - (pair & (params.stride - 1u));
    let j = i + params.stride;
    let a = ordered[i];
    let b = ordered[j];
    let ascending = (i & params.width) == 0u;
    if select(before(a, b), before(b, a), ascending) {
        ordered[i] = b;
        ordered[j] = a;
    }
}

@compute @workgroup_size(64)
fn assign_ranks(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.pairs { return; }
    let point = ordered[i].xyz;
    if i != 0u {
        if all(point == ordered[i - 1u].xyz) { atomicStore(&rejected, 1u); }
    }
    canonical[i] = vec4u(point, i);
}

@compute @workgroup_size(64)
fn copy_mesh(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < params.vertices {
        let p = 8u + 4u * i;
        positions[i] = vec4f(bitcast<f32>(hull[p]), bitcast<f32>(hull[p+1u]), bitcast<f32>(hull[p+2u]), 1.0);
    }
    if i < params.triangles {
        let t = 8u + 5u * params.pairs + 4u * i;
        indices[3u*i] = hull[t];
        indices[3u*i+1u] = hull[t+1u];
        indices[3u*i+2u] = hull[t+2u];
    }
}

// Every certified candidate is distinct. The hull vertex stores its sorted
// candidate rank; the ordering buffer retains that pair's original group ordinal.
@compute @workgroup_size(64)
fn support_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < params.vertices {
        let rank = hull[8u + 4u*i + 3u];
        if rank < params.pairs {
            indices[i] = ordered[rank].w;
        } else {
            indices[i] = params.pairs;
        }
    }
}
