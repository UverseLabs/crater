// Sampled directed surface fidelity from a closest-point batch's resident
// output (`w` = squared distance per source sample): the maximum distance
// (sampled Hausdorff lower bound) and the normalized-area-weighted sums of
// distance, squared distance and weight. Per sample the products w·d and
// w·d² are exact (Dekker), the distance is the Newton-corrected root of the
// sample's squared distance; workgroup trees over 1024 samples and the final
// workgroup are double-f32 (TwoSum). Against the sampled values the sums err
// by at most 2^-44 ceil(log2 n + 8) Σ|term| (plus 2^-120 per term where D3D
// flushes subnormals), far below the f32 closest-point distances themselves.
@group(0) @binding(0) var<storage, read> projections: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
// Two entries per workgroup: (Σ w d hi, lo, Σ w d² hi, lo), (Σ w hi, lo, 0, 0).
@group(0) @binding(2) var<storage, read_write> partials: array<vec4<f32>>;
// Bits of the largest distance (non-negative, so bit order is value order).
@group(0) @binding(3) var<storage, read_write> maximum: atomic<u32>;
// (sum w d hi, lo, sum w d^2 hi, lo), (sum w hi, lo, max, 0).
@group(0) @binding(4) var<storage, read_write> totals: array<vec4<f32>>;
// Always zero: the XOR operand of `opaque`. A uniform no compiler can fold
// (`arrayLength(..) >> 31` is folded by drivers that bound the length).
@group(0) @binding(5) var<uniform> zero: vec4<u32>;

const WORKGROUP_SIZE: u32 = 256u;
const SAMPLES_PER_THREAD: u32 = 4u;

var<workgroup> distance_tree: array<vec2<f32>, 256>;
var<workgroup> squared_tree: array<vec2<f32>, 256>;
var<workgroup> weight_tree: array<vec2<f32>, 256>;
var<workgroup> largest: array<f32, 256>;

// At least one driver treats float addition as associative and rewrites
// `(a + b) - a` as `b`, which makes the textbook TwoSum error term exactly
// zero, and D3D compilers contract products into `mad`; opaque
// intermediates keep both IEEE.
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ zero.x);
}

// Knuth's TwoSum: s + e == a + b exactly.
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let v = opaque(s - a);
    return vec2<f32>(s, opaque(opaque(a - opaque(s - v)) + opaque(b - v)));
}

fn add_double(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let s = two_sum(x.x, y.x);
    return two_sum(s.x, opaque(opaque(s.y + x.y) + y.y));
}

// Veltkamp's split and Dekker's product: x·y as (product, exact error).
fn split(a: f32) -> vec2<f32> {
    let c = opaque(4097.0 * a);
    let high = opaque(c - opaque(c - a));
    return vec2<f32>(high, opaque(a - high));
}

fn two_product(x: f32, y: f32) -> vec2<f32> {
    let p = opaque(x * y);
    let a = split(x);
    let b = split(y);
    let error = opaque(opaque(opaque(opaque(a.x * b.x) - p) + opaque(a.x * b.y))
        + opaque(a.y * b.x)) + opaque(a.y * b.y);
    return vec2<f32>(p, opaque(error));
}

// √x of an f32 by the hardware root and one Newton correction from the
// exact residual (D3D's square root need not be correctly rounded).
fn sqrt_double(x: f32) -> vec2<f32> {
    if !(x > 0.0) {
        return vec2<f32>(0.0);
    }
    let r = sqrt(x);
    let p = two_product(r, r);
    let residual = opaque(opaque(x - p.x) - p.y);
    return two_sum(r, residual / opaque(2.0 * r));
}

// x·y of a double-f32 x and an f32 y (x.lo·y rounded once).
fn mul_double(x: vec2<f32>, y: f32) -> vec2<f32> {
    let p = two_product(x.x, y);
    return two_sum(p.x, opaque(p.y + opaque(x.y * y)));
}

@compute @workgroup_size(256)
fn partial_sums(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let first = group * WORKGROUP_SIZE * SAMPLES_PER_THREAD;
    var distance_sum = vec2<f32>(0.0);
    var squared_sum = vec2<f32>(0.0);
    var weight_sum = vec2<f32>(0.0);
    var most = 0.0;
    for (var k = 0u; k < SAMPLES_PER_THREAD; k += 1u) {
        let index = first + k * WORKGROUP_SIZE + local;
        if index < arrayLength(&weights) {
            let squared = projections[index].w;
            let distance = sqrt_double(squared);
            let weight = weights[index];
            distance_sum = add_double(distance_sum, mul_double(distance, weight));
            squared_sum = add_double(squared_sum, two_product(weight, squared));
            weight_sum = add_double(weight_sum, vec2<f32>(weight, 0.0));
            most = max(most, distance.x);
        }
    }
    distance_tree[local] = distance_sum;
    squared_tree[local] = squared_sum;
    weight_tree[local] = weight_sum;
    largest[local] = most;
    workgroupBarrier();
    for (var width = WORKGROUP_SIZE / 2u; width > 0u; width /= 2u) {
        if local < width {
            distance_tree[local] = add_double(distance_tree[local], distance_tree[local + width]);
            squared_tree[local] = add_double(squared_tree[local], squared_tree[local + width]);
            weight_tree[local] = add_double(weight_tree[local], weight_tree[local + width]);
            largest[local] = max(largest[local], largest[local + width]);
        }
        workgroupBarrier();
    }
    let groups = arrayLength(&partials) / 2u;
    if local == 0u && group < groups {
        if groups == 1u {
            // One workgroup holds every sample: write the totals final_sums
            // would produce from this one partial (exact: x + 0 = x), and
            // the host skips final_sums. The maximum buffer stays zero.
            totals[0] = vec4<f32>(distance_tree[0], squared_tree[0]);
            totals[1] = vec4<f32>(weight_tree[0], largest[0], 0.0);
        } else {
            partials[2u * group] = vec4<f32>(distance_tree[0], squared_tree[0]);
            partials[2u * group + 1u] = vec4<f32>(weight_tree[0], 0.0, 0.0);
            atomicMax(&maximum, bitcast<u32>(largest[0]));
        }
    }
}

@compute @workgroup_size(256)
fn final_sums(@builtin(local_invocation_index) local: u32) {
    var distance = vec2<f32>(0.0);
    var squared = vec2<f32>(0.0);
    var weight = vec2<f32>(0.0);
    for (var index = local; index < arrayLength(&partials) / 2u; index += WORKGROUP_SIZE) {
        let first = partials[2u * index];
        distance = add_double(distance, first.xy);
        squared = add_double(squared, first.zw);
        weight = add_double(weight, partials[2u * index + 1u].xy);
    }
    distance_tree[local] = distance;
    squared_tree[local] = squared;
    weight_tree[local] = weight;
    workgroupBarrier();
    for (var width = WORKGROUP_SIZE / 2u; width > 0u; width /= 2u) {
        if local < width {
            distance_tree[local] = add_double(distance_tree[local], distance_tree[local + width]);
            squared_tree[local] = add_double(squared_tree[local], squared_tree[local + width]);
            weight_tree[local] = add_double(weight_tree[local], weight_tree[local + width]);
        }
        workgroupBarrier();
    }
    if local == 0u {
        // Read and reset the maximum for the next evaluation.
        let most = bitcast<f32>(atomicExchange(&maximum, 0u));
        totals[0] = vec4<f32>(distance_tree[0], squared_tree[0]);
        totals[1] = vec4<f32>(weight_tree[0], most, 0.0);
    }
}
