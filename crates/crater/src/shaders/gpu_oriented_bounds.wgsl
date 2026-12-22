// Certified bounds of the CPU's binary64 box volume of the hull facet-edge
// frames, from f32 projections over the hull vertices (projection extremes
// of a point set are attained at its hull vertices). Every f32 extent is
// within `slack` absolute (projection rounding, see `gpu_oriented_bounds.rs`)
// and `shrink`/`grow` relative (subtraction) of the CPU's extent, and the
// products round within the same relative widening, in any evaluation
// order. One thread scores one frame. Every thread of a workgroup reads the
// same hull vertex at the same time, a broadcast load; there is no
// workgroup memory and no barrier.
//
// `frame_volumes` bounds every frame over every hull vertex. The pruned
// path bounds fewer frames, in one submission:
//
// 1. `subset_bounds` projects each frame over a strided subset of the hull
//    vertices. Subset extents can only be smaller than the full ones, so the
//    subset's lower bound is a lower bound of the frame's CPU volume. Frames
//    whose bound exceeds `threshold` (an upper bound of the AABB/PCA volume)
//    are never selected and are dropped; the others are appended to
//    `survivors`.
// 2. `write_dispatch` sizes the indirect dispatches by the survivor count.
// 3. `survivor_volumes` bounds each survivor over every hull vertex, one
//    workgroup per survivor, and the minimum upper bound.
// 4. `select_frames` appends every survivor whose lower bound is at most
//    that minimum and the threshold; the CPU applies the same rule with the
//    exact AABB/PCA volume and evaluates the selected frames exactly.
struct Params {
    points: u32,
    candidates: u32,
    subset_start: u32,
    subset_count: u32,
    // Upper bound of the AABB/PCA volume, f32.
    threshold: f32,
    // Absolute allowance per extent (projection rounding).
    slack: f32,
    // 1 - 2^-20 and 1 + 2^-20: relative allowance per extent and product.
    shrink: f32,
    grow: f32,
    capacity: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Hull vertices relative to the anchor; the subset follows at
// `subset_start`.
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
// Three axis rows per candidate.
@group(0) @binding(2) var<storage, read> axes: array<vec4<f32>>;
// (lower, upper) volume bound per frame.
@group(0) @binding(3) var<storage, read_write> volumes: array<vec2<f32>>;
// survivor count, selected count, minimum survivor upper bound bits, unused.
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>, 4>;
// (frame index, lower bound bits) per survivor.
@group(0) @binding(5) var<storage, read_write> survivors: array<vec2<u32>>;
// (frame index, lower bound bits) per selected survivor.
@group(0) @binding(6) var<storage, read_write> selected: array<vec2<u32>>;
// Indirect arguments: survivor_volumes (one workgroup per survivor, 2-D),
// then select_frames (one thread per survivor).
@group(0) @binding(7) var<storage, read_write> dispatch: array<u32, 6>;

fn thread_index(workgroup_id: vec3<u32>, local: u32, workgroups: vec3<u32>) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

// Per-axis extents of `candidate`'s frame over points[first..first + count].
fn extents(candidate: u32, first: u32, count: u32) -> vec3<f32> {
    let x = axes[3u * candidate].xyz;
    let y = axes[3u * candidate + 1u].xyz;
    let z = axes[3u * candidate + 2u].xyz;
    var low = vec3<f32>(3.402823466e+38);
    var high = vec3<f32>(-3.402823466e+38);
    for (var k = first; k < first + count; k += 1u) {
        let p = points[k].xyz;
        let projection = vec3<f32>(dot(p, x), dot(p, y), dot(p, z));
        low = min(low, projection);
        high = max(high, projection);
    }
    return high - low;
}

// (lower, upper) bounds of the CPU volume from f32 extents. Products of
// non-negative values err by at most 2^-24 per rounding in any order;
// flushed (underflowed) products only lower a lower bound, and the upper
// bound adds 2^-100 for them.
fn volume_bounds(extent: vec3<f32>) -> vec2<f32> {
    let low = max(extent * params.shrink - vec3<f32>(params.slack), vec3<f32>(0.0));
    let high = extent * params.grow + vec3<f32>(params.slack);
    return vec2<f32>(
        low.x * low.y * low.z * params.shrink,
        high.x * high.y * high.z * params.grow + bitcast<f32>(0x0d800000u),
    );
}

@compute @workgroup_size(256)
fn frame_volumes(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let candidate = thread_index(workgroup_id, local, workgroups);
    if candidate < params.candidates {
        volumes[candidate] = volume_bounds(extents(candidate, 0u, params.points));
    }
}

@compute @workgroup_size(256)
fn subset_bounds(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let candidate = thread_index(workgroup_id, local, workgroups);
    if candidate < params.candidates {
        let extent = extents(candidate, params.subset_start, params.subset_count);
        let bound = volume_bounds(extent).x;
        if !(bound > params.threshold) {
            let slot = atomicAdd(&counters[0], 1u);
            survivors[slot] = vec2<u32>(candidate, 0u);
        }
    }
}

// Largest dispatch dimension WebGPU guarantees.
const MAX_GROUPS: u32 = 65535u;

@compute @workgroup_size(1)
fn write_dispatch() {
    let count = atomicLoad(&counters[0]);
    let x = min(count, MAX_GROUPS);
    dispatch[0] = x;
    dispatch[1] = select(0u, (count + x - 1u) / x, x > 0u);
    dispatch[2] = 1u;
    // select_frames: 256 survivors per workgroup on the same 2-D grid.
    let groups = (count + 255u) / 256u;
    let groups_x = min(groups, MAX_GROUPS);
    dispatch[3] = groups_x;
    dispatch[4] = select(0u, (groups + groups_x - 1u) / groups_x, groups_x > 0u);
    dispatch[5] = 1u;
}

var<workgroup> low_tree: array<vec3<f32>, 256>;
var<workgroup> high_tree: array<vec3<f32>, 256>;

// One workgroup per survivor: the threads split the hull vertices and
// reduce their exact minima and maxima, so the extents equal a serial scan's.
@compute @workgroup_size(256)
fn survivor_volumes(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let slot = workgroup_id.x + workgroup_id.y * workgroups.x;
    let count = atomicLoad(&counters[0]);
    var low = vec3<f32>(3.402823466e+38);
    var high = vec3<f32>(-3.402823466e+38);
    var candidate = 0u;
    if slot < count {
        candidate = survivors[slot].x;
        let x = axes[3u * candidate].xyz;
        let y = axes[3u * candidate + 1u].xyz;
        let z = axes[3u * candidate + 2u].xyz;
        for (var k = local; k < params.points; k += 256u) {
            let p = points[k].xyz;
            let projection = vec3<f32>(dot(p, x), dot(p, y), dot(p, z));
            low = min(low, projection);
            high = max(high, projection);
        }
    }
    low_tree[local] = low;
    high_tree[local] = high;
    workgroupBarrier();
    for (var width = 128u; width > 0u; width /= 2u) {
        if local < width {
            low_tree[local] = min(low_tree[local], low_tree[local + width]);
            high_tree[local] = max(high_tree[local], high_tree[local + width]);
        }
        workgroupBarrier();
    }
    if local == 0u && slot < count {
        let bounds = volume_bounds(high_tree[0] - low_tree[0]);
        survivors[slot].y = bitcast<u32>(bounds.x);
        // Nonnegative finite f32 order like their bits.
        if bounds.y <= 3.402823466e+38 {
            atomicMin(&counters[2], bitcast<u32>(bounds.y));
        }
    }
}

@compute @workgroup_size(256)
fn select_frames(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = thread_index(workgroup_id, local, workgroups);
    if index < atomicLoad(&counters[0]) {
        let entry = survivors[index];
        let lower = bitcast<f32>(entry.y);
        let limit = min(bitcast<f32>(atomicLoad(&counters[2])), params.threshold);
        if !(lower <= limit) {
            return;
        }
        let slot = atomicAdd(&counters[1], 1u);
        if slot < params.capacity {
            selected[slot] = entry;
        }
    }
}
