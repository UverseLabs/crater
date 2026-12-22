@group(0) @binding(0) var<uniform> params: SubdivisionParams;
@group(0) @binding(1) var<storage, read> plan: array<u32>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
// f32 positions as bit patterns (see the common header).
@group(0) @binding(3) var<storage, read> source_positions: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> output_positions: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> output_provenance: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> status: atomic<u32>;

@compute @workgroup_size(128)
fn loop_vertices(@builtin(global_invocation_id) global: vec3<u32>) {
    let output = global.x + global.y * params.dispatch_spans.x;
    if (output >= params.counts.w) {
        return;
    }
    if (output < params.counts.x) {
        output_provenance[output] = vec2<u32>(0u, output);
    } else {
        output_provenance[output] = vec2<u32>(1u, output - params.counts.x);
    }
    let stencil = load_stencil(output);
    let first = stencil_entry(stencil, 0u);
    if (stencil.count == 1u && first.weight == 1.0) {
        output_positions[output] = source_positions[first.source];
        return;
    }
    let x0 = source_positions[first.source];
    var sum = df_product(bitcast<vec4<f32>>(x0), first.weight);
    var exact = exact_step(exact_start(), x0, first.weight);
    for (var k = 1u; k < stencil.count; k += 1u) {
        let entry = stencil_entry(stencil, k);
        let x = source_positions[entry.source];
        sum = df_add_product(sum, bitcast<vec4<f32>>(x), entry.weight);
        exact = exact_step(exact, x, entry.weight);
    }
    var value = exact_value(sum, exact);
    let pending = exact_pending(sum, exact, stencil.count, vec4<bool>(true, true, true, false));
    if any(pending) {
        let open = vec4<u32>(pending);
        for (var lane = 0u; lane < 3u; lane += 1u) {
            if lane_of(open, lane) != 0u {
                var acc = F64_NEGATIVE_ZERO;
                for (var k = 0u; k < stencil.count; k += 1u) {
                    let entry = stencil_entry(stencil, k);
                    acc = soft_step(acc, lane_of(source_positions[entry.source], lane), entry.weight);
                }
                value = with_lane(value, lane, f32_bits_from_f64(acc));
            }
        }
    }
    if (!finite_bits3(value.xyz)) {
        atomicOr(&status, 1u);
    }
    output_positions[output] = vec4<u32>(value.xyz, 0u);
}
