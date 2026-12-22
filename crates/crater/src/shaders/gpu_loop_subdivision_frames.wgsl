@group(0) @binding(0) var<uniform> params: SubdivisionParams;
@group(0) @binding(1) var<storage, read> plan: array<u32>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
// f32 frames as bit patterns (see the common header).
@group(0) @binding(3) var<storage, read> source_normals: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> source_tangents: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> output_normals: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> output_tangents: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> status: atomic<u32>;

// Channel 0 the normals (lanes xyz), channel 1 the tangents.
fn load_frame(channel: u32, source: u32) -> vec4<u32> {
    if (channel == 0u) {
        return source_normals[source];
    }
    return source_tangents[source];
}

// Two passes, so that FXC never sees the stencil sums and the
// normalization in one kernel: together they ran for minutes on WARP (each
// alone takes milliseconds). `loop_frames` writes the weighted sums of the
// non-copy outputs (tangents with their final handedness), then
// `loop_frames_finish` normalizes them in place and writes the copies.
@compute @workgroup_size(128)
fn loop_frames(@builtin(global_invocation_id) global: vec3<u32>) {
    let output = global.x + global.y * params.dispatch_spans.x;
    if (output >= params.counts.w) {
        return;
    }
    let flags = params.flags.x;
    let stencil = load_stencil(output);
    let first = stencil_entry(stencil, 0u);
    if (stencil.count == 1u && first.weight == 1.0) {
        return;
    }
    // One loop over both channels keeps the software arithmetic compiled
    // once.
    for (var channel = 0u; channel < 2u; channel += 1u) {
        if ((flags & (1u << channel)) == 0u) {
            continue;
        }
        let representative = load_frame(channel, first.source);
        var sum = df_product(bitcast<vec4<f32>>(representative), first.weight);
        var exact = exact_step(exact_start(), representative, first.weight);
        for (var k = 1u; k < stencil.count; k += 1u) {
            let entry = stencil_entry(stencil, k);
            let x = load_frame(channel, entry.source);
            sum = df_add_product(sum, bitcast<vec4<f32>>(x), entry.weight);
            exact = exact_step(exact, x, entry.weight);
        }
        var weighted = exact_value(sum, exact);
        let lanes = vec4<bool>(true, true, true, channel == 1u);
        let pending = exact_pending(sum, exact, stencil.count, lanes);
        if any(pending) {
            let open = vec4<u32>(pending);
            for (var lane = 0u; lane < 4u; lane += 1u) {
                if lane_of(open, lane) != 0u {
                    var acc = F64_NEGATIVE_ZERO;
                    for (var k = 0u; k < stencil.count; k += 1u) {
                        let entry = stencil_entry(stencil, k);
                        acc = soft_step(acc, lane_of(load_frame(channel, entry.source), lane),
                                        entry.weight);
                    }
                    weighted = with_lane(weighted, lane, f32_bits_from_f64(acc));
                }
            }
        }
        if (channel == 0u) {
            output_normals[output] = vec4<u32>(weighted.xyz, 0u);
            continue;
        }
        // f32::signum of a nonzero weighted handedness (f32::NAN for NaN);
        // a zero one (either sign) keeps the lowest-index source's.
        let w = weighted.w & 0x7fffffffu;
        var handedness = representative.w;
        if (w > 0x7f800000u) {
            handedness = 0x7fc00000u;
        } else if (w != 0u) {
            handedness = (weighted.w & 0x80000000u) | 0x3f800000u;
        }
        if ((handedness & 0x7fffffffu) >= 0x7f800000u) {
            atomicOr(&status, 4u);
        }
        output_tangents[output] = vec4<u32>(weighted.xyz, handedness);
    }
}

// Copies take the source frame as is; the other outputs normalize the
// weighted direction `loop_frames` left (glam's `normalize_or_zero`).
@compute @workgroup_size(128)
fn loop_frames_finish(@builtin(global_invocation_id) global: vec3<u32>) {
    let output = global.x + global.y * params.dispatch_spans.x;
    if (output >= params.counts.w) {
        return;
    }
    let flags = params.flags.x;
    let stencil = load_stencil(output);
    let first = stencil_entry(stencil, 0u);
    let copy = stencil.count == 1u && first.weight == 1.0;
    for (var channel = 0u; channel < 2u; channel += 1u) {
        if ((flags & (1u << channel)) == 0u) {
            continue;
        }
        var frame = load_frame(channel, first.source);
        if (!copy) {
            if (channel == 0u) {
                frame = output_normals[output];
            } else {
                frame = output_tangents[output];
            }
            let direction = normalized_or_zero(frame.xyz);
            if (!finite_bits3(direction)) {
                atomicOr(&status, 2u << channel);
            }
            frame = vec4<u32>(direction, frame.w);
        }
        if (channel == 0u) {
            output_normals[output] = frame;
        } else {
            output_tangents[output] = frame;
        }
    }
}
