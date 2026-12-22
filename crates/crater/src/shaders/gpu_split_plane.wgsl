// Conservative classification and passive-vertex numbering for
// `split_mesh_by_plane`. Each vertex's signed distance is estimated in f32
// and compared against host thresholds that include rigorous f32 and f64
// error bounds: a vertex is certainly positive, certainly negative, or
// uncertain (`gpu_slice_plane.wgsl` uses the same test).
//
// A triangle is "passive" on a side when its three vertices are certainly
// on that side and its f32 cross product proves that the CPU's f64 area test
// keeps it; the CPU split then emits it unchanged on that side, as the
// polygon [v0, v1, v2]. Every other triangle is "active" and is clipped
// exactly on the CPU.
//
// The CPU numbers a side's vertices by their first occurrence in triangle
// order (slot 4 t + corner). Restricted to passive triangles, the first
// passive slot of every vertex is found with an atomic max of the inverted
// slot; the passes then count, per block of 1024 triangles, active
// triangles, negative passive triangles and first occurrences per side,
// scan the block counts and write
//   - the ascending active triangle list, each entry with the number of
//     passive first occurrences per side before it, and
//   - each vertex's passive rank on its side (bit 31: negative side).
// The CPU merges the active triangles' vertices into this order.
struct Params {
    normal: vec3<f32>,
    positive: f32,
    negative: f32,
}

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
// 0: certainly positive, 1: certainly negative, 2: uncertain.
@group(0) @binding(2) var<storage, read_write> vertex_states: array<u32>;
// 0: passive positive, 1: passive negative, 2: active.
@group(0) @binding(3) var<storage, read_write> triangle_classes: array<u32>;
// Per block: (active, negative passive, negative firsts, positive firsts),
// scanned in place; last entry: totals.
@group(0) @binding(4) var<storage, read_write> block_counts: array<vec4<u32>>;
// Bitwise complement of each vertex's first passive slot (0: none).
@group(0) @binding(5) var<storage, read_write> first_slots: array<atomic<u32>>;
// Per active triangle: index, negative firsts before it, positive firsts.
@group(0) @binding(6) var<storage, read_write> active_triangles: array<u32>;
// Passive rank on the vertex's side, bit 31 set on the negative side;
// 0xffffffff when no passive triangle uses the vertex.
@group(0) @binding(7) var<storage, read_write> vertex_ranks: array<u32>;
@group(0) @binding(8) var<uniform> params: Params;

const BLOCK: u32 = 1024u;
const NONE: u32 = 0xffffffffu;

fn global_index(workgroup_id: vec3<u32>, workgroups: vec3<u32>, local: u32) -> u32 {
    return (workgroup_id.x + workgroup_id.y * workgroups.x) * 256u + local;
}

@compute @workgroup_size(256)
fn classify_vertices(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let v = global_index(workgroup_id, workgroups, local);
    if v >= arrayLength(&vertex_states) {
        return;
    }
    let p = positions[v].xyz;
    let n = params.normal;
    let estimate = n.x * p.x + n.y * p.y + n.z * p.z;
    var state = 2u;
    if estimate > params.positive {
        state = 0u;
    } else if estimate < params.negative {
        state = 1u;
    }
    vertex_states[v] = state;
    vertex_ranks[v] = NONE;
}

// True when one f32 cross-product component exceeds rigorous bounds on its
// own error and on the CPU's f64 evaluation, so the CPU's f64 squared area
// of the same f32 corners is nonzero. The host keeps coordinates below
// 2^60, so nothing overflows; the absolute terms cover flushed subnormals.
fn certainly_nondegenerate(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> bool {
    let d1 = b - a;
    let d2 = c - a;
    let products = vec3<f32>(d1.y * d2.z, d1.z * d2.x, d1.x * d2.y);
    let opposite = vec3<f32>(d1.z * d2.y, d1.x * d2.z, d1.y * d2.x);
    let crossed = products - opposite;
    let size = abs(d1.x) + abs(d1.y) + abs(d1.z) + abs(d2.x) + abs(d2.y) + abs(d2.z);
    // 2^-20 relative, 2^-120 per unit of edge size, 2^-100 absolute.
    let absolute = size * 7.52316384526264e-37 + 7.888609052210118e-31;
    let bound = (abs(products) + abs(opposite)) * 9.5367431640625e-7 + vec3<f32>(absolute);
    return any(abs(crossed) > bound);
}

@compute @workgroup_size(256)
fn classify_triangles(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let t = global_index(workgroup_id, workgroups, local);
    if t >= arrayLength(&triangle_classes) {
        return;
    }
    let triangle = triangles[t];
    let a = vertex_states[triangle.x];
    let b = vertex_states[triangle.y];
    let c = vertex_states[triangle.z];
    var kind = 2u;
    if a == b && b == c && a != 2u
        && certainly_nondegenerate(
            positions[triangle.x].xyz,
            positions[triangle.y].xyz,
            positions[triangle.z].xyz,
        ) {
        kind = a;
        let slot = t * 4u;
        atomicMax(&first_slots[triangle.x], ~slot);
        atomicMax(&first_slots[triangle.y], ~(slot + 1u));
        atomicMax(&first_slots[triangle.z], ~(slot + 2u));
    }
    triangle_classes[t] = kind;
}

var<workgroup> scan: array<vec4<u32>, 256>;

fn workgroup_inclusive_scan(local: u32, value: vec4<u32>) -> vec4<u32> {
    scan[local] = value;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var add = vec4<u32>(0u);
        if local >= offset {
            add = scan[local - offset];
        }
        workgroupBarrier();
        scan[local] += add;
        workgroupBarrier();
    }
    return scan[local];
}

// Bit j set when corner j of passive triangle t is its vertex's first
// passive occurrence.
fn first_corners(t: u32) -> u32 {
    let triangle = triangles[t];
    let slot = t * 4u;
    var bits = 0u;
    if atomicLoad(&first_slots[triangle.x]) == ~slot {
        bits |= 1u;
    }
    if atomicLoad(&first_slots[triangle.y]) == ~(slot + 1u) {
        bits |= 2u;
    }
    if atomicLoad(&first_slots[triangle.z]) == ~(slot + 2u) {
        bits |= 4u;
    }
    return bits;
}

// (active, negative passive, negative firsts, positive firsts) of t.
fn triangle_counts(t: u32) -> vec4<u32> {
    if t >= arrayLength(&triangle_classes) {
        return vec4<u32>(0u);
    }
    let kind = triangle_classes[t];
    if kind == 2u {
        return vec4<u32>(1u, 0u, 0u, 0u);
    }
    let firsts = countOneBits(first_corners(t));
    if kind == 1u {
        return vec4<u32>(0u, 1u, firsts, 0u);
    }
    return vec4<u32>(0u, 0u, 0u, firsts);
}

@compute @workgroup_size(256)
fn count_blocks(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    var counts = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        counts += triangle_counts(block * BLOCK + local * 4u + k);
    }
    let total = workgroup_inclusive_scan(local, counts);
    if local == 255u && block + 1u < arrayLength(&block_counts) {
        block_counts[block] = total;
    }
}

@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) local: u32) {
    let blocks = arrayLength(&block_counts) - 1u;
    let per_thread = (blocks + 255u) / 256u;
    let first = local * per_thread;
    var sum = vec4<u32>(0u);
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        sum += block_counts[i];
    }
    let inclusive = workgroup_inclusive_scan(local, sum);
    var running = inclusive - sum;
    for (var i = first; i < min(first + per_thread, blocks); i += 1u) {
        let count = block_counts[i];
        block_counts[i] = running;
        running += count;
    }
    if local == 255u {
        block_counts[blocks] = inclusive;
    }
}

@compute @workgroup_size(256)
fn scatter(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let block = workgroup_id.x + workgroup_id.y * workgroups.x;
    let base = block * BLOCK + local * 4u;
    var counts = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k += 1u) {
        counts += triangle_counts(base + k);
    }
    // Every invocation reaches the scan (uniform control flow); blocks past
    // the end only compute.
    let inclusive = workgroup_inclusive_scan(local, counts);
    if block + 1u >= arrayLength(&block_counts) {
        return;
    }
    var running = block_counts[block] + inclusive - counts;
    for (var k = 0u; k < 4u; k += 1u) {
        let t = base + k;
        if t >= arrayLength(&triangle_classes) {
            break;
        }
        let kind = triangle_classes[t];
        if kind == 2u {
            let entry = running.x * 3u;
            active_triangles[entry] = t;
            active_triangles[entry + 1u] = running.z;
            active_triangles[entry + 2u] = running.w;
            running.x += 1u;
            continue;
        }
        let bits = first_corners(t);
        let triangle = triangles[t];
        var rank = running.w;
        var side = 0u;
        if kind == 1u {
            rank = running.z;
            side = 0x80000000u;
        }
        if (bits & 1u) != 0u {
            vertex_ranks[triangle.x] = rank | side;
            rank += 1u;
        }
        if (bits & 2u) != 0u {
            vertex_ranks[triangle.y] = rank | side;
            rank += 1u;
        }
        if (bits & 4u) != 0u {
            vertex_ranks[triangle.z] = rank | side;
            rank += 1u;
        }
        if kind == 1u {
            running.z = rank;
        } else {
            running.w = rank;
        }
    }
}
