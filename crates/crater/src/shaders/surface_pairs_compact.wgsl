const LEAF_BIT: u32 = 0x80000000u;
const STACK_CAPACITY: u32 = 64u;
const F32_ROUNDING_EPSILON: f32 = 1.1920929e-7;
override LEAF_PACKED_TRIANGLES: u32 = 0u;

struct Params {
    triangle_count_a: u32,
    root_b: u32,
    pair_capacity: u32,
    barrier_a_capacity: u32,
    barrier_b_capacity: u32,
    flags: u32,
    dirty_a_capacity: u32,
    dirty_b_capacity: u32,
    local_b_from_local_a: mat4x4<f32>,
    previous_local_b_from_local_a: mat4x4<f32>,
    envelope: vec4<f32>,
};

struct BvhNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

struct CandidateState {
    pair_count: atomic<u32>,
    barrier_a_count: atomic<u32>,
    barrier_b_count: atomic<u32>,
    raw_pair_count: atomic<u32>,
    output_overflow: atomic<u32>,
    stack_overflow: atomic<u32>,
    dirty_a_count: atomic<u32>,
    dirty_b_count: atomic<u32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vertices: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> triangles: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> triangle_order: array<u32>;
@group(0) @binding(5) var<storage, read_write> state: CandidateState;
@group(0) @binding(6) var<storage, read_write> output_pairs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> output_barriers: array<u32>;
@group(0) @binding(8) var<storage, read_write> barrier_b_mask: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> node_escapes: array<u32>;
@group(0) @binding(10) var<storage, read_write> output_dirty: array<u32>;
@group(0) @binding(11) var<storage, read_write> dirty_b_mask: array<atomic<u32>>;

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

fn previous_transform_point(point: vec3<f32>) -> vec3<f32> {
    return (params.previous_local_b_from_local_a * vec4<f32>(point, 1.0)).xyz;
}

fn swept_enabled() -> bool {
    return (params.flags & 2u) != 0u;
}

fn envelope_enabled() -> bool {
    return (params.flags & 4u) != 0u;
}

fn overlaps(min_a: vec3<f32>, max_a: vec3<f32>, min_b: vec3<f32>, max_b: vec3<f32>) -> bool {
    // The CPU reference transforms both operands into world space while this
    // shader transforms A into B-local space. Equivalent touching bounds can
    // therefore differ by a few f32 rounding steps. Keep the broad phase
    // conservative; the robust CPU triangle predicate rejects false positives.
    let magnitude = max(max(abs(min_a), abs(max_a)), max(abs(min_b), abs(max_b)));
    let tolerance = (vec3<f32>(1.0) + magnitude) * (4.0 * F32_ROUNDING_EPSILON)
        + vec3<f32>(params.envelope.y);
    return all(max_a + tolerance >= min_b) && all(max_b + tolerance >= min_a);
}

fn same_strict_side(distances: vec3<f32>, epsilon: f32) -> bool {
    return all(distances > vec3<f32>(epsilon)) || all(distances < vec3<f32>(-epsilon));
}

fn separated_by_plane(
    a0: vec3<f32>,
    a1: vec3<f32>,
    a2: vec3<f32>,
    b0: vec3<f32>,
    b1: vec3<f32>,
    b2: vec3<f32>,
    motion_margin: f32,
) -> bool {
    let normal = cross(a1 - a0, a2 - a0);
    let normal_length = length(normal);
    if normal_length <= 1.0e-20 {
        return false;
    }
    // This is a rejection-only f32 predicate ahead of the exact CPU contact
    // test; it must never reject a pair that touches exactly. The error of
    // the f32 normal is bounded by its edge product (not by its length,
    // which vanishes for needles), the error of each distance by the
    // distance extent, and the host slack (`envelope.y`) covers the world
    // f32 transforms that feed the exact predicates.
    let e1 = a1 - a0;
    let e2 = a2 - a0;
    let extent = max(length(b0 - a0), max(length(b1 - a0), length(b2 - a0)));
    let epsilon = normal_length * (1.0e-5 + motion_margin + params.envelope.y)
        + length(e1) * length(e2) * (extent + params.envelope.y) * 1.0e-5;
    return same_strict_side(
        vec3<f32>(dot(normal, b0 - a0), dot(normal, b1 - a0), dot(normal, b2 - a0)),
        epsilon,
    );
}

fn separated_on_axis(
    axis: vec3<f32>,
    a0: vec3<f32>,
    a1: vec3<f32>,
    a2: vec3<f32>,
    b0: vec3<f32>,
    b1: vec3<f32>,
    b2: vec3<f32>,
    distance_tolerance: f32,
    axis_error: f32,
) -> bool {
    let axis_length_squared = dot(axis, axis);
    if axis_length_squared <= 1.0e-30 {
        return false;
    }
    let projection_a = vec3<f32>(dot(axis, a0), dot(axis, a1), dot(axis, a2));
    let projection_b = vec3<f32>(dot(axis, b0), dot(axis, b1), dot(axis, b2));
    let minimum_a = min(projection_a.x, min(projection_a.y, projection_a.z));
    let maximum_a = max(projection_a.x, max(projection_a.y, projection_a.z));
    let minimum_b = min(projection_b.x, min(projection_b.y, projection_b.z));
    let maximum_b = max(projection_b.x, max(projection_b.y, projection_b.z));
    let separation = max(minimum_b - maximum_a, minimum_a - maximum_b);
    // `axis_error` bounds the projection error from the rounded cross
    // product, which dominates for nearly parallel edges.
    return separation > 0.0
        && separation > sqrt(axis_length_squared) * distance_tolerance + axis_error;
}

fn maximum_coordinate_magnitude(
    a0: vec3<f32>,
    a1: vec3<f32>,
    a2: vec3<f32>,
    b0: vec3<f32>,
    b1: vec3<f32>,
    b2: vec3<f32>,
) -> f32 {
    let magnitude = max(
        max(max(abs(a0), abs(a1)), abs(a2)),
        max(max(abs(b0), abs(b1)), abs(b2)),
    );
    return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn may_contact_with_margin(
    a0: vec3<f32>,
    a1: vec3<f32>,
    a2: vec3<f32>,
    b0: vec3<f32>,
    b1: vec3<f32>,
    b2: vec3<f32>,
    motion_margin: f32,
) -> bool {
    if separated_by_plane(a0, a1, a2, b0, b1, b2, motion_margin)
        || separated_by_plane(b0, b1, b2, a0, a1, a2, motion_margin)
    {
        return false;
    }

    let edge_a0 = a1 - a0;
    let edge_a1 = a2 - a1;
    let edge_a2 = a0 - a2;
    let edge_b0 = b1 - b0;
    let edge_b1 = b2 - b1;
    let edge_b2 = b0 - b2;
    let magnitude = 1.0 + maximum_coordinate_magnitude(a0, a1, a2, b0, b1, b2);
    let distance_tolerance = magnitude * 1.0e-5 + motion_margin + params.envelope.y;
    let la = vec3<f32>(length(edge_a0), length(edge_a1), length(edge_a2));
    let lb = vec3<f32>(length(edge_b0), length(edge_b1), length(edge_b2));
    let error_scale = magnitude * 1.0e-5;

    if separated_on_axis(cross(edge_a0, edge_b0), a0, a1, a2, b0, b1, b2, distance_tolerance, la.x * lb.x * error_scale)
        || separated_on_axis(cross(edge_a0, edge_b1), a0, a1, a2, b0, b1, b2, distance_tolerance, la.x * lb.y * error_scale)
        || separated_on_axis(cross(edge_a0, edge_b2), a0, a1, a2, b0, b1, b2, distance_tolerance, la.x * lb.z * error_scale)
        || separated_on_axis(cross(edge_a1, edge_b0), a0, a1, a2, b0, b1, b2, distance_tolerance, la.y * lb.x * error_scale)
        || separated_on_axis(cross(edge_a1, edge_b1), a0, a1, a2, b0, b1, b2, distance_tolerance, la.y * lb.y * error_scale)
        || separated_on_axis(cross(edge_a1, edge_b2), a0, a1, a2, b0, b1, b2, distance_tolerance, la.y * lb.z * error_scale)
        || separated_on_axis(cross(edge_a2, edge_b0), a0, a1, a2, b0, b1, b2, distance_tolerance, la.z * lb.x * error_scale)
        || separated_on_axis(cross(edge_a2, edge_b1), a0, a1, a2, b0, b1, b2, distance_tolerance, la.z * lb.y * error_scale)
        || separated_on_axis(cross(edge_a2, edge_b2), a0, a1, a2, b0, b1, b2, distance_tolerance, la.z * lb.z * error_scale)
    {
        return false;
    }
    return true;
}

fn emit_barrier_b(triangle: u32) {
    let word = triangle >> 5u;
    let bit = 1u << (triangle & 31u);
    let previous = atomicOr(&barrier_b_mask[word], bit);
    if (previous & bit) != 0u {
        return;
    }
    let output_index = atomicAdd(&state.barrier_b_count, 1u);
    if output_index < params.barrier_b_capacity {
        output_barriers[params.barrier_a_capacity + output_index] = triangle;
    } else {
        atomicStore(&state.output_overflow, 1u);
    }
}

fn emit_dirty_b(triangle: u32) {
    let word = triangle >> 5u;
    let bit = 1u << (triangle & 31u);
    let previous = atomicOr(&dirty_b_mask[word], bit);
    if (previous & bit) != 0u {
        return;
    }
    let output_index = atomicAdd(&state.dirty_b_count, 1u);
    if output_index < params.dirty_b_capacity {
        output_dirty[params.dirty_a_capacity + output_index] = triangle;
    } else {
        atomicStore(&state.output_overflow, 1u);
    }
}

struct LeafResult {
    current: bool,
    swept: bool,
};

fn evaluate_leaf(
    node: BvhNode,
    triangle_a: vec4<u32>,
    a0: vec3<f32>,
    a1: vec3<f32>,
    a2: vec3<f32>,
    min_a: vec3<f32>,
    max_a: vec3<f32>,
    swept_min_a: vec3<f32>,
    swept_max_a: vec3<f32>,
) -> LeafResult {
    var has_raw_pair = false;
    var has_swept_pair = false;
    let first = node.left_or_first;
    let end = first + leaf_count(node);
    let envelope_radius = params.envelope.x;
    let envelope_min_a = min_a - vec3<f32>(envelope_radius);
    let envelope_max_a = max_a + vec3<f32>(envelope_radius);
    for (var order_index = first; order_index < end; order_index += 1u) {
        let triangle_b = leaf_triangle(order_index);
        let b0 = vertices[triangle_b.x].xyz;
        let b1 = vertices[triangle_b.y].xyz;
        let b2 = vertices[triangle_b.z].xyz;
        let min_b = min(b0, min(b1, b2));
        let max_b = max(b0, max(b1, b2));
        let envelope_pair = envelope_enabled()
            && overlaps(envelope_min_a, envelope_max_a, min_b, max_b);
        let swept_pair = overlaps(swept_min_a, swept_max_a, min_b, max_b);
        if !envelope_pair && !swept_pair {
            continue;
        }
        if envelope_pair && may_contact_with_margin(
            a0,
            a1,
            a2,
            b0,
            b1,
            b2,
            envelope_radius * 1.75,
        ) {
            let output_index = atomicAdd(&state.pair_count, 1u);
            if output_index < params.pair_capacity {
                output_pairs[output_index] = vec2<u32>(triangle_a.w, triangle_b.w);
            } else {
                atomicStore(&state.output_overflow, 1u);
            }
        }
        has_swept_pair = has_swept_pair || swept_pair;
        if swept_enabled() && swept_pair {
            emit_dirty_b(triangle_b.w);
        }
        if !overlaps(min_a, max_a, min_b, max_b) {
            continue;
        }
        has_raw_pair = true;
        atomicAdd(&state.raw_pair_count, 1u);
        emit_barrier_b(triangle_b.w);
        if !envelope_enabled() && may_contact_with_margin(a0, a1, a2, b0, b1, b2, 0.0) {
            let output_index = atomicAdd(&state.pair_count, 1u);
            if output_index < params.pair_capacity {
                output_pairs[output_index] = vec2<u32>(triangle_a.w, triangle_b.w);
            } else {
                atomicStore(&state.output_overflow, 1u);
            }
        }
    }
    return LeafResult(has_raw_pair, has_swept_pair);
}

fn emit_barrier_a(has_raw_pair: bool, triangle_a: vec4<u32>) {
    if has_raw_pair {
        let output_index = atomicAdd(&state.barrier_a_count, 1u);
        if output_index < params.barrier_a_capacity {
            output_barriers[output_index] = triangle_a.w;
        } else {
            atomicStore(&state.output_overflow, 1u);
        }
    }
}

fn emit_dirty_a(has_swept_pair: bool, triangle_a: vec4<u32>) {
    if !has_swept_pair || !swept_enabled() {
        return;
    }
    let output_index = atomicAdd(&state.dirty_a_count, 1u);
    if output_index < params.dirty_a_capacity {
        output_dirty[output_index] = triangle_a.w;
    } else {
        atomicStore(&state.output_overflow, 1u);
    }
}

@compute @workgroup_size(256)
fn main_stackless(@builtin(global_invocation_id) invocation: vec3<u32>) {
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
    var swept_min_a = min_a;
    var swept_max_a = max_a;
    if swept_enabled() {
        let previous_a0 = previous_transform_point(vertices[triangle_a.x].xyz);
        let previous_a1 = previous_transform_point(vertices[triangle_a.y].xyz);
        let previous_a2 = previous_transform_point(vertices[triangle_a.z].xyz);
        swept_min_a = min(swept_min_a, min(previous_a0, min(previous_a1, previous_a2)));
        swept_max_a = max(swept_max_a, max(previous_a0, max(previous_a1, previous_a2)));
    }
    let traversal_min_a = select(
        swept_min_a,
        min(swept_min_a, min_a - vec3<f32>(params.envelope.x)),
        envelope_enabled(),
    );
    let traversal_max_a = select(
        swept_max_a,
        max(swept_max_a, max_a + vec3<f32>(params.envelope.x)),
        envelope_enabled(),
    );
    var has_raw_pair = false;
    var has_swept_pair = false;
    var node_index = params.root_b;
    loop {
        if node_index == 0xffffffffu {
            break;
        }
        let node = nodes[node_index];
        let local_node_index = node_index - params.root_b;
        var escape = node_escapes[local_node_index];
        if escape != 0xffffffffu {
            escape += params.root_b;
        }
        if !overlaps(traversal_min_a, traversal_max_a, node.min, node.max) {
            node_index = escape;
            continue;
        }
        if is_leaf(node) {
            let leaf_result = evaluate_leaf(
                node,
                triangle_a,
                a0,
                a1,
                a2,
                min_a,
                max_a,
                swept_min_a,
                swept_max_a,
            );
            has_raw_pair = has_raw_pair || leaf_result.current;
            has_swept_pair = has_swept_pair || leaf_result.swept;
            node_index = escape;
        } else {
            node_index = node.left_or_first;
        }
    }
    emit_barrier_a(has_raw_pair, triangle_a);
    emit_dirty_a(has_swept_pair, triangle_a);
}

@compute @workgroup_size(256)
fn main_stack(@builtin(global_invocation_id) invocation: vec3<u32>) {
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
    var swept_min_a = min_a;
    var swept_max_a = max_a;
    if swept_enabled() {
        let previous_a0 = previous_transform_point(vertices[triangle_a.x].xyz);
        let previous_a1 = previous_transform_point(vertices[triangle_a.y].xyz);
        let previous_a2 = previous_transform_point(vertices[triangle_a.z].xyz);
        swept_min_a = min(swept_min_a, min(previous_a0, min(previous_a1, previous_a2)));
        swept_max_a = max(swept_max_a, max(previous_a0, max(previous_a1, previous_a2)));
    }
    let traversal_min_a = select(
        swept_min_a,
        min(swept_min_a, min_a - vec3<f32>(params.envelope.x)),
        envelope_enabled(),
    );
    let traversal_max_a = select(
        swept_max_a,
        max(swept_max_a, max_a + vec3<f32>(params.envelope.x)),
        envelope_enabled(),
    );
    var has_raw_pair = false;
    var has_swept_pair = false;
    var stack: array<u32, 64>;
    var stack_size = 1u;
    stack[0] = params.root_b;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        if !overlaps(traversal_min_a, traversal_max_a, node.min, node.max) {
            continue;
        }
        if is_leaf(node) {
            let leaf_result = evaluate_leaf(
                node,
                triangle_a,
                a0,
                a1,
                a2,
                min_a,
                max_a,
                swept_min_a,
                swept_max_a,
            );
            has_raw_pair = has_raw_pair || leaf_result.current;
            has_swept_pair = has_swept_pair || leaf_result.swept;
        } else if stack_size + 2u <= STACK_CAPACITY {
            stack[stack_size] = node.left_or_first;
            stack[stack_size + 1u] = node.right_or_count;
            stack_size += 2u;
        } else {
            atomicStore(&state.stack_overflow, 1u);
        }
    }
    emit_barrier_a(has_raw_pair, triangle_a);
    emit_dirty_a(has_swept_pair, triangle_a);
}
