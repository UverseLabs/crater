const LEAF_BIT: u32 = 0x80000000u;
const STACK_CAPACITY: u32 = 64u;
const F32_ROUNDING_EPSILON: f32 = 1.1920929e-7;
override LEAF_PACKED_TRIANGLES: u32 = 0u;

struct Params {
    triangle_count_a: u32,
    root_b: u32,
    capacity: u32,
    emit: u32,
    local_b_from_local_a: mat4x4<f32>,
};

struct BvhNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

struct PairState {
    count: atomic<u32>,
    capacity: u32,
    overflow: atomic<u32>,
    _padding: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vertices: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> triangle_order: array<u32>;
@group(0) @binding(5) var<storage, read_write> state: PairState;
@group(0) @binding(6) var<storage, read_write> output_pairs: array<vec2<u32>>;

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & LEAF_BIT) != 0u;
}

fn leaf_count(node: BvhNode) -> u32 {
    return node.right_or_count & ~LEAF_BIT;
}

fn leaf_triangle(order_index: u32) -> vec4<u32> {
    if LEAF_PACKED_TRIANGLES != 0u {
        return triangles[order_index];
    }
    return triangles[triangle_order[order_index]];
}

fn transform_point(point: vec3<f32>) -> vec3<f32> {
    return (params.local_b_from_local_a * vec4<f32>(point, 1.0)).xyz;
}

fn overlaps(min_a: vec3<f32>, max_a: vec3<f32>, min_b: vec3<f32>, max_b: vec3<f32>) -> bool {
    // The CPU reference transforms both operands into world space while this
    // shader transforms A into B-local space. Equivalent touching bounds can
    // therefore differ by a few f32 rounding steps. Keep the broad phase
    // conservative; the robust CPU triangle predicate rejects false positives.
    // The host's slack (row 3 of column 0 of the otherwise affine matrix)
    // covers the world f32 transforms that feed the exact predicates.
    let magnitude = max(max(abs(min_a), abs(max_a)), max(abs(min_b), abs(max_b)));
    let tolerance = (vec3<f32>(1.0) + magnitude) * (4.0 * F32_ROUNDING_EPSILON)
        + vec3<f32>(params.local_b_from_local_a[0].w);
    return all(max_a + tolerance >= min_b) && all(max_b + tolerance >= min_a);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let packed_a_index = invocation.x;
    if packed_a_index >= params.triangle_count_a {
        return;
    }
    let triangle_a = triangles[packed_a_index];
    let a0 = transform_point(vertices[triangle_a.x].xyz);
    let a1 = transform_point(vertices[triangle_a.y].xyz);
    let a2 = transform_point(vertices[triangle_a.z].xyz);
    let min_a = min(a0, min(a1, a2));
    let max_a = max(a0, max(a1, a2));

    var stack: array<u32, 64>;
    var stack_size = 1u;
    stack[0] = params.root_b;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        if !overlaps(min_a, max_a, node.min, node.max) {
            continue;
        }
        if is_leaf(node) {
            let first = node.left_or_first;
            let end = first + leaf_count(node);
            for (var order_index = first; order_index < end; order_index += 1u) {
                let triangle_b = leaf_triangle(order_index);
                let b0 = vertices[triangle_b.x].xyz;
                let b1 = vertices[triangle_b.y].xyz;
                let b2 = vertices[triangle_b.z].xyz;
                let min_b = min(b0, min(b1, b2));
                let max_b = max(b0, max(b1, b2));
                // Keep the raw AABB pair set identical to the CPU broad phase.
                // Even a pair rejected by the robust CPU contact predicate is
                // a conservative region-classification barrier near tangency.
                if overlaps(min_a, max_a, min_b, max_b) {
                    let output_index = atomicAdd(&state.count, 1u);
                    if params.emit != 0u {
                        if output_index < params.capacity {
                            output_pairs[output_index] = vec2<u32>(triangle_a.w, triangle_b.w);
                        } else {
                            atomicStore(&state.overflow, 1u);
                        }
                    }
                }
            }
        } else if stack_size + 2u <= STACK_CAPACITY {
            stack[stack_size] = node.left_or_first;
            stack[stack_size + 1u] = node.right_or_count;
            stack_size += 2u;
        } else {
            atomicStore(&state.overflow, 1u);
        }
    }
}
