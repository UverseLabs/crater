// Bottom-up refit of the GPU query BVH after a position update. One dispatch
// per depth, deepest first: a leaf takes the min/max of its triangles'
// vertices, an internal node the union of its children (refitted one level
// earlier). Min and max are exact, so the bounds equal a CPU refit of the
// same tree bit for bit.
struct BvhNode {
    minimum: vec3<f32>,
    left_or_first: u32,
    maximum: vec3<f32>,
    right_or_count: u32,
}

struct Level {
    first: u32,
    count: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> ordered_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> nodes: array<BvhNode>;
// Node indices grouped by depth, deepest level first.
@group(0) @binding(3) var<storage, read> level_nodes: array<u32>;
@group(0) @binding(5) var<uniform> level: Level;

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & 0x80000000u) != 0u;
}

@compute @workgroup_size(64)
fn refit_level(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if index >= level.count {
        return;
    }
    refit_node(level_nodes[level.first + index]);
}

// Consecutive small levels in one workgroup: `level` then holds the offset of
// `count` (first, count) pairs in `level_nodes`, deepest first, and a storage
// barrier separates the levels. A separate dispatch per level costs more than
// a few sequential passes over at most a few hundred nodes.
const RUN_SIZE: u32 = 256u;
const MAX_RUN_LEVELS: u32 = 64u;

@compute @workgroup_size(256)
fn refit_level_run(@builtin(local_invocation_index) local: u32) {
    // Constant bound and uniform control flow around the barrier (FXC).
    for (var step = 0u; step < MAX_RUN_LEVELS; step += 1u) {
        if step < level.count {
            let at = level.first + 2u * step;
            let first = level_nodes[at];
            let count = level_nodes[at + 1u];
            for (var index = local; index < count; index += RUN_SIZE) {
                refit_node(level_nodes[first + index]);
            }
        }
        storageBarrier();
    }
}

fn refit_node(node_index: u32) {
    var node = nodes[node_index];
    var low = vec3<f32>(3.402823466e+38);
    var high = vec3<f32>(-3.402823466e+38);
    if is_leaf(node) {
        let first = node.left_or_first;
        let end = first + (node.right_or_count & 0x7fffffffu);
        for (var ordered_index = first; ordered_index < end; ordered_index += 1u) {
            let triangle = ordered_triangles[ordered_index];
            let a = positions[triangle.x].xyz;
            let b = positions[triangle.y].xyz;
            let c = positions[triangle.z].xyz;
            low = min(low, min(a, min(b, c)));
            high = max(high, max(a, max(b, c)));
        }
    } else {
        let left = nodes[node.left_or_first];
        let right = nodes[node.right_or_count];
        low = min(left.minimum, right.minimum);
        high = max(left.maximum, right.maximum);
    }
    node.minimum = low;
    node.maximum = high;
    nodes[node_index] = node;
}
