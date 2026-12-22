// Conservative plane-side filter for `slice_plane`. Each vertex's signed
// distance is estimated in f32 and compared against host thresholds that
// include rigorous f32 and f64 error bounds: a vertex is certainly positive
// (the CPU's f64 value exceeds the tolerance), certainly negative, or
// uncertain. A triangle whose three vertices are certainly on one side only
// contributes to that side's counter on the CPU, so it is skipped; every
// other triangle is "active" and is classified exactly on the CPU. Active
// triangle indices are compacted in ascending order (block counts, then a
// scatter that reduces the earlier blocks' counts), which is the CPU's
// processing order.
//
// Block culling: `vertex_bounds` / `triangle_bounds` store the bounding box
// of every 256-vertex and 1024-triangle block (rebuilt by the host when the
// positions change). The box corner that maximizes (minimizes) the f64
// distance is chosen from the f64 normal's signs (`upper`); its f32
// estimate is compared with the same thresholds, which proves every point
// of the box certainly negative (positive) because the threshold bounds
// hold for every point with coordinates of magnitude <= `magnitude`, and
// the box is clamped to that range (it still contains every referenced
// vertex). A certain vertex block labels its vertices without reading
// them; a certain triangle block only adds to the counters, and `scatter`
// skips blocks without active triangles.
struct Params {
    // f32 plane normal; dot(normal, p) estimates the f64 distance minus
    // the plane offset.
    normal: vec3<f32>,
    // Certainly positive when the estimate is strictly above `positive`.
    positive: f32,
    // Certainly negative when the estimate is strictly below `negative`.
    negative: f32,
    // Bit i set when the f64 normal's component i is positive.
    upper: u32,
    // 1 when the block boxes hold the current positions' bounds.
    cull: u32,
    // Largest referenced coordinate magnitude; boxes are clamped to it.
    magnitude: f32,
}

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
// 0: certainly positive, 1: certainly negative, 2: uncertain.
@group(0) @binding(2) var<storage, read_write> vertex_states: array<u32>;
// Per triangle: 1 when active.
@group(0) @binding(3) var<storage, read_write> flags: array<u32>;
// Active triangles per block of 1024; last entry: their total (`scatter`).
@group(0) @binding(4) var<storage, read_write> block_counts: array<u32>;
@group(0) @binding(5) var<storage, read_write> active_triangles: array<u32>;
// Triangles with three certainly negative vertices.
@group(0) @binding(6) var<storage, read_write> negative_count: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> params: Params;
// (lower, upper) corners per block of 256 vertices / 1024 triangles.
@group(0) @binding(8) var<storage, read_write> vertex_boxes: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> triangle_boxes: array<vec4<f32>>;

const BLOCK: u32 = 1024u;

@compute @workgroup_size(256)
fn classify_vertices(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let v = (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
    if v >= arrayLength(&vertex_states) {
        return;
    }
    var state = 2u;
    if params.cull == 1u {
        let block = v / 256u;
        state = box_state(vertex_boxes[2u * block].xyz, vertex_boxes[2u * block + 1u].xyz);
    }
    if state == 2u {
        let p = positions[v].xyz;
        let n = params.normal;
        let estimate = n.x * p.x + n.y * p.y + n.z * p.z;
        if estimate > params.positive {
            state = 0u;
        } else if estimate < params.negative {
            state = 1u;
        }
    }
    vertex_states[v] = state;
}

// 0: every point of the box certainly positive, 1: certainly negative,
// 2: neither.
fn box_state(lower: vec3<f32>, upper: vec3<f32>) -> u32 {
    let n = params.normal;
    let up = vec3<bool>(
        (params.upper & 1u) != 0u,
        (params.upper & 2u) != 0u,
        (params.upper & 4u) != 0u,
    );
    // The corners with the largest and the smallest f64 distance.
    let top = select(lower, upper, up);
    let bottom = select(upper, lower, up);
    let highest = n.x * top.x + n.y * top.y + n.z * top.z;
    let lowest = n.x * bottom.x + n.y * bottom.y + n.z * bottom.z;
    if lowest > params.positive {
        return 0u;
    }
    if highest < params.negative {
        return 1u;
    }
    return 2u;
}

var<workgroup> box_lower: array<vec3<f32>, 256>;
var<workgroup> box_upper: array<vec3<f32>, 256>;

// Reduces the threads' boxes; thread 0 stores the block's box clamped to
// [-magnitude, magnitude].
fn store_box(local: u32, lower: vec3<f32>, upper: vec3<f32>, triangle_box: bool, slot: u32) {
    box_lower[local] = lower;
    box_upper[local] = upper;
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if local < stride {
            box_lower[local] = min(box_lower[local], box_lower[local + stride]);
            box_upper[local] = max(box_upper[local], box_upper[local + stride]);
        }
    }
    // Workgroups past the last block (dispatch rounding) store nothing.
    let blocks = select(arrayLength(&vertex_boxes), arrayLength(&triangle_boxes), triangle_box) / 2u;
    if local == 0u && slot < blocks {
        let m = vec3<f32>(params.magnitude);
        let clamped_lower = vec4<f32>(clamp(box_lower[0], -m, m), 0.0);
        let clamped_upper = vec4<f32>(clamp(box_upper[0], -m, m), 0.0);
        if triangle_box {
            triangle_boxes[2u * slot] = clamped_lower;
            triangle_boxes[2u * slot + 1u] = clamped_upper;
        } else {
            vertex_boxes[2u * slot] = clamped_lower;
            vertex_boxes[2u * slot + 1u] = clamped_upper;
        }
    }
}

@compute @workgroup_size(256)
fn vertex_bounds(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let count = arrayLength(&vertex_states);
    // Threads past the end repeat the last vertex.
    let v = min(block * 256u + local, count - 1u);
    let p = positions[v].xyz;
    store_box(local, p, p, false, block);
}

@compute @workgroup_size(256)
fn triangle_bounds(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let count = arrayLength(&triangles);
    let seed = positions[triangles[min(block * BLOCK, count - 1u)].x].xyz;
    var lower = seed;
    var upper = seed;
    for (var k = 0u; k < 4u; k += 1u) {
        let t = block * BLOCK + local * 4u + k;
        if t < count {
            let triangle = triangles[t];
            let a = positions[triangle.x].xyz;
            let b = positions[triangle.y].xyz;
            let c = positions[triangle.z].xyz;
            lower = min(lower, min(a, min(b, c)));
            upper = max(upper, max(a, max(b, c)));
        }
    }
    store_box(local, lower, upper, true, block);
}

var<workgroup> scan: array<u32, 256>;

fn workgroup_inclusive_scan(local: u32, value: u32) -> u32 {
    scan[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = 0u;
        if local >= offset {
            add = scan[local - offset];
        }
        workgroupBarrier();
        scan[local] += add;
        workgroupBarrier();
    }
    return scan[local];
}

// Active flag (bit 0) and certainly-negative flag (bit 16) of a triangle.
fn triangle_state(t: u32) -> u32 {
    let triangle = triangles[t];
    let a = vertex_states[triangle.x];
    let b = vertex_states[triangle.y];
    let c = vertex_states[triangle.z];
    if a == b && b == c && a != 2u {
        return a << 16u;
    }
    return 1u;
}

@compute @workgroup_size(256)
fn classify_triangles(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    var culled = 2u;
    if params.cull == 1u {
        culled = box_state(triangle_boxes[2u * block].xyz, triangle_boxes[2u * block + 1u].xyz);
    }
    var packed = 0u;
    for (var k = 0u; k < 4u; k += 1u) {
        let t = block * BLOCK + local * 4u + k;
        if t < arrayLength(&flags) {
            if culled == 2u {
                let state = triangle_state(t);
                flags[t] = state & 1u;
                packed += state;
            } else {
                // Not active; its stale flag is never read (`scatter`
                // skips blocks without active triangles).
                packed += culled << 16u;
            }
        }
    }
    // Both counts are at most 1024 per block, so 16 bits each suffice.
    let total = workgroup_inclusive_scan(local, packed);
    if local == 255u && block + 1u < arrayLength(&block_counts) {
        block_counts[block] = total & 0xffffu;
        let negatives = total >> 16u;
        if negatives != 0u {
            atomicAdd(&negative_count[0], negatives);
        }
    }
}

fn block_flags(block: u32, local: u32) -> vec4<u32> {
    var values = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        let t = block * BLOCK + local * 4u + k;
        if t < arrayLength(&flags) {
            values[k] = flags[t];
        }
    }
    return values;
}

var<workgroup> scan_pair: array<vec2<u32>, 256>;

fn workgroup_inclusive_pair_scan(local: u32, value: vec2<u32>) -> vec2<u32> {
    scan_pair[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = vec2<u32>(0u);
        if local >= offset {
            add = scan_pair[local - offset];
        }
        workgroupBarrier();
        scan_pair[local] += add;
        workgroupBarrier();
    }
    return scan_pair[local];
}

// One workgroup per block. A block with active triangles reduces the
// active counts of the blocks before it to its first rank (no separate
// block scan); the last block also stores the total after the counts.
@compute @workgroup_size(256)
fn scatter(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let blocks = arrayLength(&block_counts) - 1u;
    let last = block + 1u == blocks;
    var own = 0u;
    if block < blocks {
        own = block_counts[block];
    }
    var before = 0u;
    if own != 0u || last {
        for (var i = local; i < block; i += 256u) {
            before += block_counts[i];
        }
    }
    var values = vec4<u32>(0u);
    if own != 0u {
        values = block_flags(block, local);
    }
    let count = values.x + values.y + values.z + values.w;
    let inclusive = workgroup_inclusive_pair_scan(local, vec2<u32>(before, count));
    // Active triangles of the earlier blocks (every thread's partial sum).
    let offset = scan_pair[255].x;
    var rank = offset + inclusive.y - count;
    for (var k = 0u; k < 4u; k += 1u) {
        if values[k] == 1u {
            active_triangles[rank] = block * BLOCK + local * 4u + k;
            rank += 1u;
        }
    }
    if last && local == 0u {
        block_counts[blocks] = offset + own;
    }
}
