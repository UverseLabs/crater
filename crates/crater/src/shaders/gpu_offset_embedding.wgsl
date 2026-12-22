// Non-adjacent AABB-overlapping triangle pairs of one mesh, the pair set of
// the offset embedding check. One thread per BVH-ordered triangle walks the
// (refitted) BVH with its exact f32 bounds and appends each pair once, from
// its lower BVH slot (as lower source triangle, higher), when the triangles
// share no vertex index and their boxes overlap inclusively. Subtrees whose
// slots all lie at or before the thread's own are skipped (`node_ends`).
// Bounds are exact min/max of f32 coordinates, so every comparison equals the
// CPU's f64 one.
//
// With `screen` set (the exact check), each pair first goes through the
// certified f32 pair screen (gpu_offset_pair_screen.wgsl, appended to this
// source): only the pairs it cannot certify as "no contact" are appended,
// and every box pair is counted in `counts[1]` for the pair-test budget.
struct BvhNode {
    minimum: vec3<f32>,
    left_or_first: u32,
    maximum: vec3<f32>,
    right_or_count: u32,
}

struct Params {
    capacity: u32,
    // 1: only pairs whose triangles both start (min.x) at or before the
    // failing test's sweep position.
    cutoff_enabled: u32,
    cutoff_x: f32,
    // 1: the exact check's screened search (see above).
    screen: u32,
    // Always 0: XOR-opaque intermediates of the pair screen.
    opaque: u32,
    // Triangles of the source order (`adjacent_screen`).
    triangle_count: u32,
    adjacent_capacity: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
// Ordered by the BVH; `w` is the source triangle.
@group(0) @binding(1) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2<u32>>;
// [appended box pairs, all box pairs (screen), appended adjacent pairs, 0].
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>, 4>;
@group(0) @binding(5) var<uniform> params: Params;
// Source-order triangles (three indices each) and the vertex-to-triangle
// incidence (CSR, lists in triangle order) for `adjacent_screen`.
@group(0) @binding(6) var<storage, read> source_triangles: array<u32>;
@group(0) @binding(7) var<storage, read> incidence_offsets: array<u32>;
@group(0) @binding(8) var<storage, read> incidence: array<u32>;
@group(0) @binding(9) var<storage, read_write> adjacent_pairs: array<vec2<u32>>;
// Per node, one past the largest BVH slot in its subtree (`embedding_pairs`).
@group(0) @binding(10) var<storage, read> node_ends: array<u32>;

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & 0x80000000u) != 0u;
}

// Inclusive by value (signed zeros compare equal): a superset of the pairs
// at or before the cutoff, which the CPU replay tolerates.
fn before_cutoff(minimum_x: f32) -> bool {
    return params.cutoff_enabled == 0u || minimum_x <= params.cutoff_x;
}

fn shares_index(a: vec4<u32>, b: vec4<u32>) -> bool {
    return any(a.xyz == vec3<u32>(b.x)) || any(a.xyz == vec3<u32>(b.y))
        || any(a.xyz == vec3<u32>(b.z));
}

@compute @workgroup_size(64)
fn embedding_pairs(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let slot = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if slot >= arrayLength(&triangles) {
        return;
    }
    let t = triangles[slot];
    let a = positions[t.x].xyz;
    let b = positions[t.y].xyz;
    let c = positions[t.z].xyz;
    let low = min(a, min(b, c));
    let high = max(a, max(b, c));
    if !before_cutoff(low.x) {
        return;
    }
    var stack: array<u32, 64>;
    stack[0] = 0u;
    var stack_size = 1u;
    var screened = 0u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node_index = stack[stack_size];
        // Every slot of this subtree is at or before ours: walked from there.
        if node_ends[node_index] <= slot + 1u {
            continue;
        }
        let node = nodes[node_index];
        if any(node.minimum > high) || any(node.maximum < low) {
            continue;
        }
        if is_leaf(node) {
            let first = node.left_or_first;
            let end = first + (node.right_or_count & 0x7fffffffu);
            for (var i = max(first, slot + 1u); i < end; i += 1u) {
                let other = triangles[i];
                if shares_index(t, other) {
                    continue;
                }
                let oa = positions[other.x].xyz;
                let ob = positions[other.y].xyz;
                let oc = positions[other.z].xyz;
                let other_low = min(oa, min(ob, oc));
                if any(other_low > high) || any(max(oa, max(ob, oc)) < low)
                    || !before_cutoff(other_low.x) {
                    continue;
                }
                if params.screen != 0u {
                    screened += 1u;
                    if certified_no_contact(a, b, c, oa, ob, oc) {
                        continue;
                    }
                }
                let index = atomicAdd(&counts[0], 1u);
                if index < params.capacity {
                    pairs[index] = vec2<u32>(min(t.w, other.w), max(t.w, other.w));
                }
            }
            continue;
        }
        stack[stack_size] = node.left_or_first;
        stack[stack_size + 1u] = node.right_or_count;
        stack_size += 2u;
    }
    if screened != 0u {
        atomicAdd(&counts[1], screened);
    }
}
