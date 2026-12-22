// Binary64 scalars use (high, low) words throughout. Only the final two ID
// streams and their sizes are exposed to downstream GPU consumers.
struct ClassParams {
    count: u32,
    groups: u32,
    multiplier: vec2<u32>,
    down: vec2<u32>,
    up: vec2<u32>,
    min_safe: vec2<u32>,
    max_safe: vec2<u32>,
    use_interval: u32,
    pad: u32,
}

struct ClassSummary {
    mean: vec2<u32>,
    deviation: vec2<u32>,
    threshold: vec2<u32>,
    low: vec2<u32>,
    high: vec2<u32>,
    near_count: atomic<u32>,
    fallback: atomic<u32>,
    inliers: u32,
    outliers: u32,
    rechecked: u32,
    reserved: u32,
}

@group(0) @binding(0) var<uniform> cp: ClassParams;
@group(0) @binding(1) var<storage, read> totals_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> means_in: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> scores_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> summary: ClassSummary;
@group(0) @binding(5) var<storage, read_write> ranks: array<u32>;
@group(0) @binding(6) var<storage, read_write> group_starts: array<u32>;
@group(0) @binding(7) var<storage, read_write> block_starts: array<u32>;
@group(0) @binding(8) var<storage, read_write> inlier_ids: array<u32>;
@group(0) @binding(9) var<storage, read_write> outlier_ids: array<u32>;
@group(0) @binding(10) var<storage, read> score_rechecks: array<u32>;

fn down64(v: vec2<u32>) -> vec2<u32> { return f64_mul(v, cp.down); }
fn up64(v: vec2<u32>) -> vec2<u32> { return f64_mul(v, cp.up); }

fn positive_greater(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.x >> 31u) == 0u && u64_lt(b, a);
}

fn safe_magnitude(v: vec2<u32>) -> bool {
    return u64_is_zero(v) || (!u64_lt(v, cp.min_safe) && !u64_lt(cp.max_safe, v));
}

// Same floating-point sequence as statistical_threshold_bounds and download.
@compute @workgroup_size(1)
fn threshold_bounds() {
    summary.rechecked = score_rechecks[0];
    if cp.use_interval == 0u {
        atomicStore(&summary.fallback, 1u);
        return;
    }
    let n = f64_from_u32(cp.count);
    let center = totals_in[1];
    let squares = totals_in[2];
    let lo = down64(center);
    let hi = up64(center);
    let spread = f64_sub(hi, lo);
    let shift = f64_mul(f64_mul(n, spread), spread);
    let displaced = f64_sub(down64(squares), shift);
    let square_lo = down64(select(displaced, vec2<u32>(0u), (displaced.x >> 31u) != 0u));
    let square_hi = up64(f64_add(up64(squares), shift));
    let dev_lo = down64(f64_sqrt(down64(f64_div(square_lo, n))));
    let dev_hi = up64(f64_sqrt(up64(f64_div(square_hi, n))));
    summary.low = down64(f64_add(lo, down64(f64_mul(cp.multiplier, dev_lo))));
    summary.high = up64(f64_add(hi, up64(f64_mul(cp.multiplier, dev_hi))));
    summary.mean = center;
    summary.deviation = f64_sqrt(f64_div(squares, n));
    summary.threshold = f64_add(center, f64_mul(cp.multiplier, summary.deviation));
    if !safe_magnitude(center) || !safe_magnitude(squares) || !safe_magnitude(summary.high) {
        atomicStore(&summary.fallback, 1u);
    }
}

var<workgroup> counts: array<u32, 256>;

// Inclusive count of flagged lanes, including the zero-padded final group.
fn local_sum(lane: u32, value: u32) -> u32 {
    counts[lane] = value;
    workgroupBarrier();
    for (var stride = 1u; stride < 256u; stride *= 2u) {
        var sum = counts[lane];
        if lane >= stride { sum += counts[lane - stride]; }
        workgroupBarrier();
        counts[lane] = sum;
        workgroupBarrier();
    }
    return counts[lane];
}

@compute @workgroup_size(256)
fn classify_rows(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(num_workgroups) dims: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    let g = group.y * dims.x + group.x;
    if g >= cp.groups { return; }
    let i = g * 256u + lane;
    var out = 0u;
    if i < cp.count {
        let bits = scores_in[i];
        // In the released host expression an infinite f32 score makes
        // score - slack NaN and score + slack +inf, so it is always rechecked.
        var near = bits == 0x7f800000u;
        if !near {
            let score = f64_from_f32_bits(bits);
            let slack = f64_add(f64_mul(score, vec2<u32>(0x3e800000u, 0u)),
                                vec2<u32>(0x36a00000u, 0u));
            if positive_greater(f64_sub(score, slack), summary.high) { out = 1u; }
            else { near = positive_greater(f64_add(score, slack), summary.low); }
        }
        if near {
            atomicAdd(&summary.near_count, 1u);
            let mean = means_in[i];
            if positive_greater(mean, summary.high) { out = 1u; }
            else if positive_greater(mean, summary.low) { atomicStore(&summary.fallback, 1u); }
        }
    }
    let inclusive = local_sum(lane, out);
    if i < cp.count { ranks[i] = ((inclusive - out) << 1u) | out; }
    if lane == 255u { group_starts[g] = inclusive; }
}

@compute @workgroup_size(256)
fn scan_groups(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(num_workgroups) dims: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let block = group.y * dims.x + group.x;
    let i = block * 256u + lane;
    var value = 0u;
    if i < cp.groups { value = group_starts[i]; }
    let inclusive = local_sum(lane, value);
    if i < cp.groups { group_starts[i] = inclusive - value; }
    if lane == 255u && block < arrayLength(&block_starts) { block_starts[block] = inclusive; }
}

@compute @workgroup_size(1)
fn scan_blocks() {
    var prefix = 0u;
    for (var i = 0u; i < arrayLength(&block_starts); i += 1u) {
        let value = block_starts[i];
        block_starts[i] = prefix;
        prefix += value;
    }
    summary.inliers = cp.count - prefix;
    summary.outliers = prefix;
}

@compute @workgroup_size(256)
fn scatter_ids(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(num_workgroups) dims: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let g = group.y * dims.x + group.x;
    let i = g * 256u + lane;
    if g >= cp.groups || i >= cp.count { return; }
    let rank = ranks[i];
    let before = block_starts[g / 256u] + group_starts[g] + (rank >> 1u);
    if (rank & 1u) != 0u { outlier_ids[before] = i; }
    else { inlier_ids[i - before] = i; }
}
