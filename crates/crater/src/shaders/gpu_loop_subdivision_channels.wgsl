@group(0) @binding(0) var<uniform> params: SubdivisionParams;
@group(0) @binding(1) var<storage, read> plan: array<u32>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
// f32 channels as bit patterns (see the common header).
@group(0) @binding(3) var<storage, read> source_uvs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> source_colors: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> output_uvs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> output_colors: array<vec4<u32>>;

// Channel 0 the UVs (lanes xy), channel 1 the colours.
fn load_channel(channel: u32, source: u32) -> vec4<u32> {
    if (channel == 0u) {
        return vec4<u32>(source_uvs[source], 0u, 0u);
    }
    return source_colors[source];
}

@compute @workgroup_size(128)
fn loop_channels(@builtin(global_invocation_id) global: vec3<u32>) {
    let output = global.x + global.y * params.dispatch_spans.x;
    if (output >= params.counts.w) {
        return;
    }
    let flags = params.flags.x;
    let stencil = load_stencil(output);
    let first = stencil_entry(stencil, 0u);
    let copy = stencil.count == 1u && first.weight == 1.0;
    // One loop over both channels keeps the software arithmetic compiled
    // once.
    for (var channel = 0u; channel < 2u; channel += 1u) {
        if ((flags & (4u << channel)) == 0u) {
            continue;
        }
        var value = load_channel(channel, first.source);
        if (!copy) {
            var sum = df_product(bitcast<vec4<f32>>(value), first.weight);
            var exact = exact_step(exact_start(), value, first.weight);
            for (var k = 1u; k < stencil.count; k += 1u) {
                let entry = stencil_entry(stencil, k);
                let x = load_channel(channel, entry.source);
                sum = df_add_product(sum, bitcast<vec4<f32>>(x), entry.weight);
                exact = exact_step(exact, x, entry.weight);
            }
            value = exact_value(sum, exact);
            let lanes = vec4<bool>(true, true, channel == 1u, channel == 1u);
            let pending = exact_pending(sum, exact, stencil.count, lanes);
            if any(pending) {
                let open = vec4<u32>(pending);
                for (var lane = 0u; lane < 4u; lane += 1u) {
                    if lane_of(open, lane) != 0u {
                        var acc = F64_NEGATIVE_ZERO;
                        for (var k = 0u; k < stencil.count; k += 1u) {
                            let entry = stencil_entry(stencil, k);
                            let x = lane_of(load_channel(channel, entry.source), lane);
                            acc = soft_step(acc, x, entry.weight);
                        }
                        value = with_lane(value, lane, f32_bits_from_f64(acc));
                    }
                }
            }
        }
        if (channel == 0u) {
            output_uvs[output] = value.xy;
        } else {
            output_colors[output] = value;
        }
    }
}
