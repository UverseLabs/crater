// Radius-outlier neighbor counts, exactly the CPU's
// `classify_radius_outliers`: for every source sample, the number of other
// samples (duplicates included) whose binary64 squared distance
// `((dx*dx + dy*dy) + dz*dz)`, with `dx = f64(q.x) - f64(p.x)`, is at most
// the binary64 `radius * radius`; at radius 0, the other samples with the
// same coordinate bits (the CPU's exact-key index). Every cloud sample is its
// own query, read from the resident ordered points, so nothing is uploaded
// per call.
//
// The f32 squared distance screens: its error is at most 2^-20 relative plus
// 2^-120 absolute in any evaluation order, with or without fused multiplies
// and with subnormals flushed. The host widens the binary64 r^2 by that
// bound into `t_in` and `t_out`: a pair at or below `t_in` is certainly
// within, above `t_out` certainly not, and a pair between is recomputed
// in software binary64 (`gpu_softf64.wgsl`, concatenated before this file)
// exactly as the CPU does. Boxes prune only above `t_out`.
const LEAF_BIT: u32 = 0x80000000u;

struct PointNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

struct Params {
    t_in: f32,
    t_out: f32,
    // 1 compares coordinate bits (radius 0).
    exact_bits: u32,
    pad: u32,
    // The binary64 radius * radius bit pattern (high, low).
    radius_squared: vec2<u32>,
    pad2: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> ordered_points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> nodes: array<PointNode>;
// Neighbor count per source index.
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
// [0] pairs recomputed in binary64, [1] samples with at least one.
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;

fn distance_squared_to_bounds(point: vec3<f32>, node: PointNode) -> f32 {
    let below = max(node.min - point, vec3<f32>(0.0));
    let above = max(point - node.max, vec3<f32>(0.0));
    let delta = below + above;
    return dot(delta, delta);
}

// The CPU's binary64 decision `((dx*dx + dy*dy) + dz*dz) <= radius^2`.
fn within_binary64(q: vec3<u32>, p: vec3<u32>) -> bool {
    let dx = f64_sub(f64_from_f32_bits(q.x), f64_from_f32_bits(p.x));
    let dy = f64_sub(f64_from_f32_bits(q.y), f64_from_f32_bits(p.y));
    let dz = f64_sub(f64_from_f32_bits(q.z), f64_from_f32_bits(p.z));
    let sum = f64_add(f64_add(f64_mul(dx, dx), f64_mul(dy, dy)), f64_mul(dz, dz));
    // Both are non-negative (a sum of squares is +0 or positive), so their
    // bit patterns order like their values.
    return !u64_lt(params.radius_squared, sum);
}

@compute @workgroup_size(64)
fn radius_counts(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if index >= arrayLength(&ordered_points) {
        return;
    }
    let sample = ordered_points[index];
    let query = sample.xyz;
    let query_bits = bitcast<vec3<u32>>(query);
    let t_in = params.t_in;
    let t_out = params.t_out;
    let exact_bits = params.exact_bits != 0u;
    var count = 0u;
    var rechecked = 0u;
    var stack: array<u32, 32>;
    stack[0] = 0u;
    var stack_size = 1u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node_index = stack[stack_size];
        let node = nodes[node_index];
        if distance_squared_to_bounds(query, node) > t_out {
            continue;
        }
        if (node.right_or_count & LEAF_BIT) != 0u {
            let first = node.left_or_first;
            let end = first + (node.right_or_count & ~LEAF_BIT);
            for (var i = first; i < end; i += 1u) {
                if i == index {
                    continue;
                }
                let point = ordered_points[i].xyz;
                if exact_bits {
                    if all(bitcast<vec3<u32>>(point) == query_bits) {
                        count += 1u;
                    }
                    continue;
                }
                let delta = query - point;
                let d2 = dot(delta, delta);
                if d2 <= t_in {
                    count += 1u;
                } else if d2 <= t_out {
                    rechecked += 1u;
                    if within_binary64(query_bits, bitcast<vec3<u32>>(point)) {
                        count += 1u;
                    }
                }
            }
            continue;
        }
        stack[stack_size] = node.right_or_count;
        stack[stack_size + 1u] = node_index + 1u;
        stack_size += 2u;
    }
    if rechecked != 0u {
        atomicAdd(&stats[0], rechecked);
        atomicAdd(&stats[1], 1u);
    }
    counts[bitcast<u32>(sample.w)] = count;
}
