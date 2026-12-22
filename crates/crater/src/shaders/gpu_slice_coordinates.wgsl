// Packed result layout is documented on GpuClosedPlaneContour. Binary64 pairs are high word first.
struct SliceGeometryParams {
    nx_ny: vec4<u32>,
    nz_offset: vec4<u32>,
    counts: vec4<u32>,
}
@group(0) @binding(0) var<storage, read> xyz_bits: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> edge_records: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> contour: array<u32>;
@group(0) @binding(3) var<uniform> params: SliceGeometryParams;

fn signed_distance(bits: vec4<u32>) -> vec2<u32> {
    let x = f64_mul(params.nx_ny.xy, f64_from_f32_bits(bits.x));
    let y = f64_mul(params.nx_ny.zw, f64_from_f32_bits(bits.y));
    let z = f64_mul(params.nz_offset.xy, f64_from_f32_bits(bits.z));
    return f64_add(f64_add(f64_add(x, y), z), params.nz_offset.zw);
}

@compute @workgroup_size(64)
fn emit_coordinates(@builtin(workgroup_id) group: vec3<u32>,
                    @builtin(num_workgroups) groups: vec3<u32>,
                    @builtin(local_invocation_index) local: u32) {
    let i = (group.x + group.y * groups.x) * 64u + local;
    if i >= params.counts.x { return; }
    let edge = edge_records[i];
    let a = edge.x;
    let b = edge.y & 0x7fffffffu;
    let o = 8u + 8u * i;
    contour[o + 6u] = a;
    contour[o + 7u] = b;
    if a >= b || b >= params.counts.z { return; }
    let av = xyz_bits[a];
    let bv = xyz_bits[b];
    let ad = f64_magnitude(signed_distance(av));
    let bd = f64_magnitude(signed_distance(bv));
    let scale = select(ad, bd, u64_lt(ad, bd));
    // A certified crossing has finite, opposite, strictly nonzero distances.
    let af = f64_div(ad, scale);
    let bf = f64_div(bd, scale);
    let sum = f64_add(af, bf);
    let forward = (edge.y >> 31u) != 0u;
    var t = f64_div(select(bf, af, forward), sum);
    if !forward { t = f64_sub(vec2<u32>(0x3ff00000u, 0u), t); }
    for (var k = 0u; k < 3u; k++) {
        let x = f64_from_f32_bits(av[k]);
        let y = f64_from_f32_bits(bv[k]);
        let v = f64_add(x, f64_mul(f64_sub(y, x), t));
        contour[o + 2u*k] = v.x;
        contour[o + 2u*k + 1u] = v.y;
    }
}
