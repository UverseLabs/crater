// Statistical-outlier scores, exactly the CPU `classify_statistical_outliers`
// means: a sample's score is the binary64 mean of `sqrt(d2)` over its K
// nearest other samples, summed in ascending order with the CPU's
// compensated (Neumaier) sum, where d2 is the CPU's binary64
// `((dx*dx + dy*dy) + dz*dz)`. Everything binary64 is software
// (`gpu_softf64.wgsl`, concatenated before this file), so every mean equals
// the CPU's bit for bit.
//
// The f32 kNN batch (K + 2 rows per sample, self included) proposes the
// neighbors. Ties make the CPU's (d2, index) order pick any of equal
// distances, so only the multiset of the K smallest binary64 d2 matters,
// summed ascending. The rows' K smallest binary64 d2 are that multiset when
// every sample outside the rows is at least as far: the kNN keeps the
// smallest f32 distances and prunes boxes only beyond a margin, so an
// outside sample's exact d2 is at least `last * (1 - 2^-19) - 2^-120` for
// the last row's f32 distance `last` (f32 distances err by at most 2^-20
// relative plus 2^-120 absolute, binary64 by 2^-50). Otherwise (ties or
// near-ties at the K-th neighbor) the sample searches the tree itself, in
// binary64 for every sample whose f32 distance could be within the K-th
// candidate's, and counts the recheck.
//
// Then the passes sum the means and the squared deviations from their mean
// in software binary64 trees; the host turns the sums into a certified
// interval for the CPU's sequential threshold.
const LEAF_BIT: u32 = 0x80000000u;
const NO_SOURCE: u32 = 0xffffffffu;
const MAX_ROW: u32 = 32u;
const INFINITY_BITS: vec2<u32> = vec2<u32>(0x7ff00000u, 0u);

struct PointNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

struct Params {
    neighbors: u32,
    row: u32,
    count: u32,
    pad: u32,
}

@group(0) @binding(0) var<storage, read> rows: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ordered_points: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> nodes: array<PointNode>;
// Binary64 mean per source index.
@group(0) @binding(4) var<storage, read_write> means: array<vec2<u32>>;
// The means rounded to f32 (`as f32`).
@group(0) @binding(5) var<storage, read_write> scores: array<u32>;
@group(0) @binding(6) var<storage, read_write> partials: array<vec2<u32>>;
// (sum of means, their mean, sum of squared deviations, unused).
@group(0) @binding(7) var<storage, read_write> totals: array<vec2<u32>, 4>;
@group(0) @binding(8) var<uniform> params: Params;
// [0] samples whose neighbors were searched again in binary64.
@group(0) @binding(9) var<storage, read_write> stats: array<atomic<u32>>;

fn distance_squared_to_bounds(point: vec3<f32>, node: PointNode) -> f32 {
    let below = max(node.min - point, vec3<f32>(0.0));
    let above = max(point - node.max, vec3<f32>(0.0));
    let delta = below + above;
    return dot(delta, delta);
}

// The CPU's binary64 `((dx*dx + dy*dy) + dz*dz)`.
fn distance_squared64(q: vec3<u32>, p: vec3<u32>) -> vec2<u32> {
    let dx = f64_sub(f64_from_f32_bits(q.x), f64_from_f32_bits(p.x));
    let dy = f64_sub(f64_from_f32_bits(q.y), f64_from_f32_bits(p.y));
    let dz = f64_sub(f64_from_f32_bits(q.z), f64_from_f32_bits(p.z));
    return f64_add(f64_add(f64_mul(dx, dx), f64_mul(dy, dy)), f64_mul(dz, dz));
}

// Non-negative binary64 values order like their bits.
fn le64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return !u64_lt(b, a);
}

@compute @workgroup_size(64)
fn exact_scores(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let i = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if i >= params.count {
        return;
    }
    let k = params.neighbors;
    let row = params.row;
    let query = positions[i].xyz;
    let query_bits = bitcast<vec3<u32>>(query);
    // The rows' other samples, sorted by binary64 d2 (insertion).
    var values: array<vec2<u32>, MAX_ROW>;
    var held = 0u;
    var skipped = false;
    var padded = false;
    for (var j = 0u; j < row; j += 1u) {
        let entry = rows[i * row + j];
        if entry.x == NO_SOURCE {
            padded = true;
            continue;
        }
        if entry.x == i && !skipped {
            skipped = true;
            continue;
        }
        let value = distance_squared64(query_bits, bitcast<vec3<u32>>(positions[entry.x].xyz));
        var slot = held;
        loop {
            if slot == 0u || le64(values[slot - 1u], value) {
                break;
            }
            values[slot] = values[slot - 1u];
            slot -= 1u;
        }
        values[slot] = value;
        held += 1u;
    }
    let kth = values[k - 1u];
    var certified = padded || u64_is_zero(kth);
    if !certified {
        // A lower bound of every outside sample's binary64 d2 (see the top).
        let last = bitcast<f32>(rows[i * row + row - 1u].y);
        let bound = last * bitcast<f32>(0x3f7fffc0u) - bitcast<f32>(0x04000000u);
        certified = bound >= 0.0 && le64(kth, f64_from_f32_bits(bitcast<u32>(bound)));
    }
    if !certified {
        atomicAdd(&stats[0], 1u);
        // Every sample with binary64 d2 at most the K-th candidate's has an
        // f32 distance at most `limit`.
        let limit = bitcast<f32>(f32_bits_from_f64(kth)) * bitcast<f32>(0x3f800040u)
            + bitcast<f32>(0x04000000u);
        for (var j = 0u; j < k; j += 1u) {
            values[j] = INFINITY_BITS;
        }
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
            if distance_squared_to_bounds(query, node) > limit {
                continue;
            }
            if (node.right_or_count & LEAF_BIT) != 0u {
                let first = node.left_or_first;
                let end = first + (node.right_or_count & ~LEAF_BIT);
                for (var s = first; s < end; s += 1u) {
                    let point = ordered_points[s];
                    if bitcast<u32>(point.w) == i {
                        continue;
                    }
                    let delta = query - point.xyz;
                    if dot(delta, delta) > limit {
                        continue;
                    }
                    let value = distance_squared64(query_bits, bitcast<vec3<u32>>(point.xyz));
                    if !u64_lt(value, values[k - 1u]) {
                        continue;
                    }
                    var slot = k - 1u;
                    loop {
                        if slot == 0u || le64(values[slot - 1u], value) {
                            break;
                        }
                        values[slot] = values[slot - 1u];
                        slot -= 1u;
                    }
                    values[slot] = value;
                }
                continue;
            }
            stack[stack_size] = node.right_or_count;
            stack[stack_size + 1u] = node_index + 1u;
            stack_size += 2u;
        }
    }
    // The CPU's compensated sum of the distances, ascending.
    var sum = vec2<u32>(0u, 0u);
    var compensation = vec2<u32>(0u, 0u);
    for (var j = 0u; j < k; j += 1u) {
        let distance = f64_sqrt(values[j]);
        let combined = f64_add(sum, distance);
        // Both are non-negative: |sum| >= |distance| compares bits.
        if le64(distance, sum) {
            compensation = f64_add(compensation, f64_add(f64_sub(sum, combined), distance));
        } else {
            compensation = f64_add(compensation, f64_add(f64_sub(distance, combined), sum));
        }
        sum = combined;
    }
    let mean = f64_div(f64_add(sum, compensation), f64_from_u32(k));
    means[i] = mean;
    scores[i] = f32_bits_from_f64(mean);
}

var<workgroup> tree: array<vec2<u32>, 256>;

// Software binary64 tree sum of the workgroup's values (non-negative).
fn workgroup_sum(local: u32, value: vec2<u32>) -> vec2<u32> {
    tree[local] = value;
    workgroupBarrier();
    for (var width = 128u; width > 0u; width /= 2u) {
        if local < width {
            tree[local] = f64_add(tree[local], tree[local + width]);
        }
        workgroupBarrier();
    }
    return tree[0];
}

fn reduce_partials(local: u32) -> vec2<u32> {
    var sum = vec2<u32>(0u, 0u);
    for (var index = local; index < arrayLength(&partials); index += 256u) {
        sum = f64_add(sum, partials[index]);
    }
    return workgroup_sum(local, sum);
}

@compute @workgroup_size(256)
fn sum_pass(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let i = group * 256u + local;
    var value = vec2<u32>(0u, 0u);
    if i < params.count {
        value = means[i];
    }
    let total = workgroup_sum(local, value);
    if local == 0u && group < arrayLength(&partials) {
        partials[group] = total;
    }
}

@compute @workgroup_size(256)
fn mean_pass(@builtin(local_invocation_index) local: u32) {
    let sum = reduce_partials(local);
    if local == 0u {
        totals[0] = sum;
        totals[1] = f64_div(sum, f64_from_u32(params.count));
    }
}

@compute @workgroup_size(256)
fn deviation_pass(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let i = group * 256u + local;
    var square = vec2<u32>(0u, 0u);
    if i < params.count {
        let delta = f64_sub(means[i], totals[1]);
        square = f64_mul(delta, delta);
    }
    let total = workgroup_sum(local, square);
    if local == 0u && group < arrayLength(&partials) {
        partials[group] = total;
    }
}

@compute @workgroup_size(256)
fn variance_pass(@builtin(local_invocation_index) local: u32) {
    let sum = reduce_partials(local);
    if local == 0u {
        totals[2] = sum;
    }
}
