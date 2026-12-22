const LEAF_BIT: u32 = 0x80000000u;
const WORKGROUP_SIZE: u32 = 64u;
// 2^LANE_BITS threads cooperate on each query, one per subtree LANE_BITS
// levels below the root. Eight lanes suit most clouds; very large clouds use
// 32 (one query per 32-wide warp), whose deep searches split further.
override LANE_BITS: u32 = 3u;
override LANES: u32 = 1u << LANE_BITS;
override QUERIES_PER_GROUP: u32 = WORKGROUP_SIZE / LANES;
// 1: only queries the cooperative pass flagged are traversed.
override FALLBACK_ONLY: u32 = 0u;
// Source of a query the cooperative pass could not finish.
const COOP_FLAG: u32 = 0xffffffffu;
const F32_MAX_BITS: u32 = 0x7f7fffffu;
const F32_EPSILON: f32 = 1.1920928955078125e-7;
const F32_MIN_POSITIVE: f32 = 1.1754943508222875e-38;

struct PointNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

@group(0) @binding(0) var<storage, read> ordered_points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> nodes: array<PointNode>;
// Bit patterns: `w` is an integer index, so keep it out of float registers.
@group(0) @binding(2) var<storage, read> query_points: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> output_projections: array<vec2<u32>>;

fn is_leaf(node: PointNode) -> bool {
    return (node.right_or_count & LEAF_BIT) != 0u;
}

fn leaf_count(node: PointNode) -> u32 {
    return node.right_or_count & ~LEAF_BIT;
}

fn distance_squared_to_bounds(point: vec3<f32>, node: PointNode) -> f32 {
    let below = max(node.min - point, vec3<f32>(0.0));
    let above = max(point - node.max, vec3<f32>(0.0));
    let delta = below + above;
    return dot(delta, delta);
}

fn bound_can_improve(bound: f32, best: f32) -> bool {
    let margin = abs(best) * (16.0 * F32_EPSILON) + F32_MIN_POSITIVE;
    return bound <= best + margin;
}

var<workgroup> shared_best: array<atomic<u32>, 8>;
var<workgroup> lane_distance: array<f32, 64>;
var<workgroup> lane_source: array<u32, 64>;

// Each lane searches one subtree. Lanes of the same query share the best
// distance found so far (nonnegative f32 bits order like u32), which only
// prunes subtrees that cannot hold the nearest sample, so the final
// lexicographic (distance, source) minimum equals the single-thread result.
@compute @workgroup_size(64)
fn nearest_points(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let slot = local / LANES;
    let lane = local % LANES;
    let query_index = group * QUERIES_PER_GROUP + slot;
    var in_range = query_index < arrayLength(&query_points);
    var packed_query = vec4<u32>(0u);
    if in_range {
        packed_query = query_points[query_index];
        if FALLBACK_ONLY != 0u {
            in_range = output_projections[packed_query.w].x == COOP_FLAG;
        }
    }
    if lane == 0u {
        atomicStore(&shared_best[slot], F32_MAX_BITS);
    }
    workgroupBarrier();

    var best_source = 0xffffffffu;
    var best_distance = 3.402823466e+38;
    // Queries are stored in Morton order; `w` holds the caller's index.
    var caller = 0u;
    if in_range {
        let query = bitcast<vec3<f32>>(packed_query.xyz);
        caller = packed_query.w;
        // Follow the lane's three bits from the root (high bit first). A leaf
        // above that depth is owned only by the lane whose remaining bits are 0.
        var root = 0u;
        var owned = true;
        for (var level = 0u; level < LANE_BITS; level += 1u) {
            let node = nodes[root];
            if is_leaf(node) {
                let rest = LANE_BITS - level;
                owned = (lane & ((1u << rest) - 1u)) == 0u;
                break;
            }
            if ((lane >> (LANE_BITS - 1u - level)) & 1u) == 0u {
                root = root + 1u;
            } else {
                root = node.right_or_count;
            }
        }
        var stack_nodes: array<u32, 32>;
        var stack_size = 0u;
        if owned {
            stack_nodes[0] = root;
            stack_size = 1u;
        }
        loop {
            if stack_size == 0u {
                break;
            }
            stack_size -= 1u;
            let node_index = stack_nodes[stack_size];
            let node = nodes[node_index];
            let shared_bound = bitcast<f32>(atomicLoad(&shared_best[slot]));
            let bound = min(best_distance, shared_bound);
            if !bound_can_improve(distance_squared_to_bounds(query, node), bound) {
                continue;
            }

            if is_leaf(node) {
                let first = node.left_or_first;
                let end = first + leaf_count(node);
                for (var ordered_index = first; ordered_index < end; ordered_index += 1u) {
                    let ordered_point = ordered_points[ordered_index];
                    let delta = query - ordered_point.xyz;
                    let distance = dot(delta, delta);
                    let source = bitcast<u32>(ordered_point.w);
                    if distance < best_distance ||
                        (distance == best_distance && source < best_source) {
                        best_distance = distance;
                        best_source = source;
                        atomicMin(&shared_best[slot], bitcast<u32>(distance));
                    }
                }
                continue;
            }

            let left = node_index + 1u;
            let right = node.right_or_count;
            let left_distance = distance_squared_to_bounds(query, nodes[left]);
            let right_distance = distance_squared_to_bounds(query, nodes[right]);
            if left_distance <= right_distance {
                if bound_can_improve(right_distance, bound) {
                    stack_nodes[stack_size] = right;
                    stack_size += 1u;
                }
                if bound_can_improve(left_distance, bound) {
                    stack_nodes[stack_size] = left;
                    stack_size += 1u;
                }
            } else {
                if bound_can_improve(left_distance, bound) {
                    stack_nodes[stack_size] = left;
                    stack_size += 1u;
                }
                if bound_can_improve(right_distance, bound) {
                    stack_nodes[stack_size] = right;
                    stack_size += 1u;
                }
            }
        }
    }
    lane_distance[local] = best_distance;
    lane_source[local] = best_source;
    workgroupBarrier();
    if in_range && lane == 0u {
        var distance = lane_distance[local];
        var source = lane_source[local];
        for (var other = 1u; other < LANES; other += 1u) {
            let d = lane_distance[local + other];
            let s = lane_source[local + other];
            if d < distance || (d == distance && s < source) {
                distance = d;
                source = s;
            }
        }
        output_projections[caller] = vec2<u32>(source, bitcast<u32>(distance));
    }
}

// Cooperative pass for single batches: one 16-thread workgroup per query
// shares a node stack in workgroup memory and takes up to 16 nodes per step,
// so a long search is spread over all threads. The (distance, source) rule
// does not depend on visit order, so the result equals `nearest_points`. A
// stack overflow flags the query (source COOP_FLAG) for the FALLBACK_ONLY
// re-run.
const COOP_SIZE: u32 = 16u;
// Stack entries per query: small stacks let more workgroups share an SM;
// large clouds' searches need more room (see `pointcloud_coop_pipeline`).
override COOP_CAPACITY: u32 = 256u;

var<workgroup> coop_nodes: array<u32, COOP_CAPACITY>;
var<workgroup> coop_bounds: array<f32, COOP_CAPACITY>;
var<workgroup> coop_count: u32;
var<workgroup> coop_failed: u32;
var<workgroup> coop_push: atomic<u32>;
var<workgroup> coop_overflow: atomic<u32>;
var<workgroup> coop_best: atomic<u32>;
var<workgroup> coop_results: array<vec2<u32>, 16>;

@compute @workgroup_size(16)
fn nearest_points_coop(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let query_index = workgroup_id.x + workgroup_id.y * workgroups.x;
    if query_index >= arrayLength(&query_points) {
        return;
    }
    let packed_query = query_points[query_index];
    let query = bitcast<vec3<f32>>(packed_query.xyz);
    if local == 0u {
        coop_nodes[0] = 0u;
        coop_bounds[0] = 0.0;
        coop_count = 1u;
        coop_failed = 0u;
        atomicStore(&coop_overflow, 0u);
        atomicStore(&coop_best, F32_MAX_BITS);
    }
    var best_source = 0xffffffffu;
    var best_distance = 3.402823466e+38;
    loop {
        let count = workgroupUniformLoad(&coop_count);
        let failed = workgroupUniformLoad(&coop_failed);
        if count == 0u || failed != 0u {
            break;
        }
        let take = min(count, COOP_SIZE);
        let base = count - take;
        let popped = local < take;
        var node_index = 0u;
        var node_bound = 0.0;
        if popped {
            node_index = coop_nodes[base + local];
            node_bound = coop_bounds[base + local];
        }
        if local == 0u {
            atomicStore(&coop_push, base);
        }
        workgroupBarrier();
        let bound = min(best_distance, bitcast<f32>(atomicLoad(&coop_best)));
        if popped && bound_can_improve(node_bound, bound) {
            let node = nodes[node_index];
            if is_leaf(node) {
                let first = node.left_or_first;
                let end = first + leaf_count(node);
                for (var ordered_index = first; ordered_index < end; ordered_index += 1u) {
                    let ordered_point = ordered_points[ordered_index];
                    let delta = query - ordered_point.xyz;
                    let distance = dot(delta, delta);
                    let source = bitcast<u32>(ordered_point.w);
                    if distance < best_distance ||
                        (distance == best_distance && source < best_source) {
                        best_distance = distance;
                        best_source = source;
                        atomicMin(&coop_best, bitcast<u32>(distance));
                    }
                }
            } else {
                let left = node_index + 1u;
                let right = node.right_or_count;
                let left_distance = distance_squared_to_bounds(query, nodes[left]);
                let right_distance = distance_squared_to_bounds(query, nodes[right]);
                var near = left;
                var near_distance = left_distance;
                var far = right;
                var far_distance = right_distance;
                if left_distance > right_distance {
                    near = right;
                    near_distance = right_distance;
                    far = left;
                    far_distance = left_distance;
                }
                // Farther child below the nearer one, so the nearer pops first.
                if bound_can_improve(far_distance, bound) {
                    let slot = atomicAdd(&coop_push, 2u);
                    if slot + 2u <= COOP_CAPACITY {
                        coop_nodes[slot] = far;
                        coop_bounds[slot] = far_distance;
                        coop_nodes[slot + 1u] = near;
                        coop_bounds[slot + 1u] = near_distance;
                    } else {
                        atomicStore(&coop_overflow, 1u);
                    }
                } else if bound_can_improve(near_distance, bound) {
                    let slot = atomicAdd(&coop_push, 1u);
                    if slot < COOP_CAPACITY {
                        coop_nodes[slot] = near;
                        coop_bounds[slot] = near_distance;
                    } else {
                        atomicStore(&coop_overflow, 1u);
                    }
                }
            }
        }
        workgroupBarrier();
        if local == 0u {
            coop_count = min(atomicLoad(&coop_push), COOP_CAPACITY);
            coop_failed = atomicLoad(&coop_overflow);
        }
    }
    coop_results[local] = vec2<u32>(best_source, bitcast<u32>(best_distance));
    workgroupBarrier();
    if local == 0u {
        var source = coop_results[0].x;
        var distance = bitcast<f32>(coop_results[0].y);
        for (var other = 1u; other < COOP_SIZE; other += 1u) {
            let d = bitcast<f32>(coop_results[other].y);
            let s = coop_results[other].x;
            if d < distance || (d == distance && s < source) {
                distance = d;
                source = s;
            }
        }
        if coop_failed != 0u {
            source = COOP_FLAG;
        }
        output_projections[packed_query.w] = vec2<u32>(source, bitcast<u32>(distance));
    }
}
