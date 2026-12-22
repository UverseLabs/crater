// k nearest source samples per query, sorted by (squared distance, source
// index) like the CPU `PointCloud::knn` (f32 distances here, f64 there, so
// only neighbors within f32 rounding of each other may swap).
//
// 2^LANE_BITS lanes share a query, each searching the subtree its lane bits
// select LANE_BITS levels below the root, with its own sorted k-best list.
// The k-th distance of the union is at most every lane's own k-th, so the
// minimum over lanes (shared through an atomic) is a valid pruning bound;
// with the f32 margin of `gpu_pointcloud_query.wgsl` no needed subtree is
// skipped. Lane 0 merges the lanes' lists. Queries are Morton ordered with
// the caller index in `w`; row `caller` of the output holds K entries
// (source, distance bits), padded with (0xffffffff, +inf).
const LEAF_BIT: u32 = 0x80000000u;
const F32_EPSILON: f32 = 1.1920928955078125e-7;
const F32_MIN_POSITIVE: f32 = 1.1754943508222875e-38;
const F32_MAX_BITS: u32 = 0x7f7fffffu;
const WORKGROUP_SIZE: u32 = 32u;
// Substituted by the host per batch: a constant K lets the compiler keep the
// k-best list in registers (constant indices after unrolling) instead of
// local memory.
const K: u32 = KNN_K;
override LANE_BITS: u32 = 3u;
override LANES: u32 = 1u << LANE_BITS;
override QUERIES_PER_GROUP: u32 = WORKGROUP_SIZE / LANES;
// 1: only queries `knn_coop` flagged (first entry COOP_FLAG) are searched.
override FALLBACK_ONLY: u32 = 0u;
const COOP_FLAG: u32 = 0xfffffffeu;

struct PointNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

@group(0) @binding(0) var<storage, read> ordered_points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> nodes: array<PointNode>;
@group(0) @binding(2) var<storage, read> query_points: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> neighbors: array<vec2<u32>>;

// Every lane's sorted list (lane-major, K entries each): at most 8 KiB.
var<workgroup> lane_lists: array<vec2<u32>, WORKGROUP_SIZE * K>;
var<workgroup> shared_bound: array<atomic<u32>, 32>;

fn is_leaf(node: PointNode) -> bool {
    return (node.right_or_count & LEAF_BIT) != 0u;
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

fn before(d0: f32, s0: u32, d1: f32, s1: u32) -> bool {
    return d0 < d1 || (d0 == d1 && s0 < s1);
}

// The cooperative kernels' pruning seed: K samples of the subtree of K to
// 2K samples that a near-first descent reaches. Any K samples' largest
// distance bounds the true K-th one, and these are close to the query. The
// tree splits every node's tree-order range [lo, hi) at lo + (hi - lo) / 2
// (`build_gpu_point_tree`), so the descent tracks its range and the samples
// are a contiguous run: about log2(n / K) node loads and parallel sample
// loads replace a serial search that visited about 2K nodes. Returns the
// first sample of the run.
fn seed_block(query: vec3<f32>) -> u32 {
    var node_index = 0u;
    var lo = 0u;
    var hi = arrayLength(&ordered_points);
    if hi <= K {
        return 0u;
    }
    loop {
        if hi - lo < 2u * K {
            break;
        }
        let node = nodes[node_index];
        if is_leaf(node) {
            break;
        }
        let left = node_index + 1u;
        let right = node.right_or_count;
        let middle = lo + (hi - lo) / 2u;
        if distance_squared_to_bounds(query, nodes[right])
            < distance_squared_to_bounds(query, nodes[left]) {
            node_index = right;
            lo = middle;
        } else {
            node_index = left;
            hi = middle;
        }
    }
    return lo + (hi - lo - K) / 2u;
}

// Branch-free sorted insertion with constant indices (registers), highest
// slot first so each reads its old neighbor. Empty slots hold
// (+max, 0xffffffff), so a real candidate always sorts before them.
fn insert(
    best_distance: ptr<function, array<f32, K>>,
    best_source: ptr<function, array<u32, K>>,
    distance: f32,
    source: u32,
) {
    for (var i = K - 1u; i > 0u; i -= 1u) {
        let d = (*best_distance)[i - 1u];
        let s = (*best_source)[i - 1u];
        if before(distance, source, d, s) {
            (*best_distance)[i] = d;
            (*best_source)[i] = s;
        } else if before(distance, source, (*best_distance)[i], (*best_source)[i]) {
            (*best_distance)[i] = distance;
            (*best_source)[i] = source;
        }
    }
    if before(distance, source, (*best_distance)[0], (*best_source)[0]) {
        (*best_distance)[0] = distance;
        (*best_source)[0] = source;
    }
}

@compute @workgroup_size(32)
fn knn(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let slot = local / LANES;
    let lane = local % LANES;
    let query_index = group * QUERIES_PER_GROUP + slot;
    var in_range = query_index < arrayLength(&query_points);
    if in_range && FALLBACK_ONLY != 0u {
        in_range = neighbors[query_points[query_index].w * K].x == COOP_FLAG;
    }
    if lane == 0u {
        atomicStore(&shared_bound[slot], F32_MAX_BITS);
    }
    workgroupBarrier();

    var best_distance: array<f32, K>;
    var best_source: array<u32, K>;
    for (var i = 0u; i < K; i += 1u) {
        best_distance[i] = 3.402823466e+38;
        best_source[i] = 0xffffffffu;
    }
    var found = 0u;
    var caller = 0u;
    if in_range {
        let packed = query_points[query_index];
        let query = bitcast<vec3<f32>>(packed.xyz);
        caller = packed.w;
        // The lane's subtree; a leaf above that depth belongs to the lane
        // whose remaining bits are zero.
        var root = 0u;
        var owned = true;
        for (var level = 0u; level < LANE_BITS; level += 1u) {
            let node = nodes[root];
            if is_leaf(node) {
                owned = (lane & ((1u << (LANE_BITS - level)) - 1u)) == 0u;
                break;
            }
            if ((lane >> (LANE_BITS - 1u - level)) & 1u) == 0u {
                root = root + 1u;
            } else {
                root = node.right_or_count;
            }
        }
        var stack: array<u32, 32>;
        var stack_size = 0u;
        if owned {
            stack[0] = root;
            stack_size = 1u;
        }
        loop {
            if stack_size == 0u {
                break;
            }
            stack_size -= 1u;
            let node_index = stack[stack_size];
            let node = nodes[node_index];
            var bound = bitcast<f32>(atomicLoad(&shared_bound[slot]));
            if found == K {
                bound = min(bound, best_distance[K - 1u]);
            }
            if !bound_can_improve(distance_squared_to_bounds(query, node), bound) {
                continue;
            }
            if is_leaf(node) {
                let first = node.left_or_first;
                let end = first + (node.right_or_count & ~LEAF_BIT);
                let last = K - 1u;
                for (var ordered_index = first; ordered_index < end; ordered_index += 1u) {
                    let point = ordered_points[ordered_index];
                    let delta = query - point.xyz;
                    let distance = dot(delta, delta);
                    let source = bitcast<u32>(point.w);
                    // Above the bound (which holds for the union), a sample
                    // cannot be among the K nearest: skip the insertion.
                    if bound_can_improve(distance, bound)
                        && before(distance, source, best_distance[last], best_source[last]) {
                        insert(&best_distance, &best_source, distance, source);
                        found = min(found + 1u, K);
                        if found == K {
                            atomicMin(&shared_bound[slot], bitcast<u32>(best_distance[last]));
                        }
                    }
                }
                continue;
            }
            let left = node_index + 1u;
            let right = node.right_or_count;
            let left_distance = distance_squared_to_bounds(query, nodes[left]);
            let right_distance = distance_squared_to_bounds(query, nodes[right]);
            var near = left;
            var near_distance = left_distance;
            var far = right;
            var far_distance = right_distance;
            if right_distance < left_distance {
                near = right;
                near_distance = right_distance;
                far = left;
                far_distance = left_distance;
            }
            // Farther child below the nearer one, so the nearer pops first.
            if bound_can_improve(far_distance, bound) {
                stack[stack_size] = far;
                stack_size += 1u;
            }
            if bound_can_improve(near_distance, bound) {
                stack[stack_size] = near;
                stack_size += 1u;
            }
        }
    }
    for (var i = 0u; i < K; i += 1u) {
        lane_lists[local * K + i] = vec2<u32>(best_source[i], bitcast<u32>(best_distance[i]));
    }
    workgroupBarrier();
    if in_range && lane == 0u {
        // K-way merge of the query's LANES sorted lists.
        var heads: array<u32, 32>;
        for (var l = 0u; l < LANES; l += 1u) {
            heads[l] = 0u;
        }
        let base = slot * LANES;
        for (var out = 0u; out < K; out += 1u) {
            var best_lane = 0u;
            var best = vec2<u32>(0xffffffffu, bitcast<u32>(3.402823466e+38));
            for (var l = 0u; l < LANES; l += 1u) {
                if heads[l] < K {
                    let c = lane_lists[(base + l) * K + heads[l]];
                    if before(bitcast<f32>(c.y), c.x, bitcast<f32>(best.y), best.x) {
                        best = c;
                        best_lane = l;
                    }
                }
            }
            heads[best_lane] += 1u;
            neighbors[caller * K + out] = best;
        }
    }
}

// Cooperative form for large clouds: one 16-thread workgroup per query shares
// a node stack in workgroup memory and takes up to 16 nodes per step (as
// `nearest_points_coop`), so one long search is spread over all threads.
// Each thread keeps a k-best list of the samples it evaluated; their k-th
// distances bound that of the union, so the minimum is a valid pruning bound.
// Before the shared traversal, the threads seed that bound with K samples
// near the query (`seed_block`); they are not kept, so no sample is counted
// twice.
// Without the seed every thread had to collect K samples before pruning, and
// large clouds overflowed the stack. A stack overflow flags the query for the
// FALLBACK_ONLY lane kernel.
const COOP_SIZE: u32 = 16u;
const COOP_CAPACITY: u32 = 256u;
var<workgroup> coop_nodes: array<u32, COOP_CAPACITY>;
var<workgroup> coop_bounds: array<f32, COOP_CAPACITY>;
var<workgroup> coop_count: u32;
var<workgroup> coop_failed: u32;
var<workgroup> coop_push: atomic<u32>;
var<workgroup> coop_overflow: atomic<u32>;
var<workgroup> coop_bound: atomic<u32>;
var<workgroup> coop_lists: array<vec2<u32>, COOP_SIZE * K>;
// First ordered sample of the pruning seed (`seed_block`).
var<workgroup> seed_first: u32;

@compute @workgroup_size(16)
fn knn_coop(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let query_index = workgroup_id.x + workgroup_id.y * workgroups.x;
    if query_index >= arrayLength(&query_points) {
        return;
    }
    let packed = query_points[query_index];
    let query = bitcast<vec3<f32>>(packed.xyz);
    if local == 0u {
        coop_nodes[0] = 0u;
        coop_bounds[0] = 0.0;
        coop_count = 1u;
        coop_failed = 0u;
        atomicStore(&coop_overflow, 0u);
    }
    var best_distance: array<f32, K>;
    var best_source: array<u32, K>;
    for (var i = 0u; i < K; i += 1u) {
        best_distance[i] = 3.402823466e+38;
        best_source[i] = 0xffffffffu;
    }
    var found = 0u;
    if local == 0u {
        seed_first = seed_block(query);
        atomicStore(&coop_bound, 0u);
    }
    workgroupBarrier();
    let seed_count = min(arrayLength(&ordered_points), K);
    for (var i = local; i < seed_count; i += COOP_SIZE) {
        let point = ordered_points[seed_first + i];
        let delta = query - point.xyz;
        atomicMax(&coop_bound, bitcast<u32>(dot(delta, delta)));
    }
    workgroupBarrier();
    if local == 0u && seed_count < K {
        atomicStore(&coop_bound, F32_MAX_BITS);
    }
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
        var bound = bitcast<f32>(atomicLoad(&coop_bound));
        if found == K {
            bound = min(bound, best_distance[K - 1u]);
        }
        if popped && bound_can_improve(node_bound, bound) {
            let node = nodes[node_index];
            if is_leaf(node) {
                let first = node.left_or_first;
                let end = first + (node.right_or_count & ~LEAF_BIT);
                let last = K - 1u;
                for (var ordered_index = first; ordered_index < end; ordered_index += 1u) {
                    let point = ordered_points[ordered_index];
                    let delta = query - point.xyz;
                    let distance = dot(delta, delta);
                    let source = bitcast<u32>(point.w);
                    // Above the bound (which holds for the union), a sample
                    // cannot be among the K nearest: skip the insertion.
                    if bound_can_improve(distance, bound)
                        && before(distance, source, best_distance[last], best_source[last]) {
                        insert(&best_distance, &best_source, distance, source);
                        found = min(found + 1u, K);
                        if found == K {
                            atomicMin(&coop_bound, bitcast<u32>(best_distance[last]));
                        }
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
                if right_distance < left_distance {
                    near = right;
                    near_distance = right_distance;
                    far = left;
                    far_distance = left_distance;
                }
                if bound_can_improve(far_distance, bound) {
                    let at = atomicAdd(&coop_push, 2u);
                    if at + 2u <= COOP_CAPACITY {
                        coop_nodes[at] = far;
                        coop_bounds[at] = far_distance;
                        coop_nodes[at + 1u] = near;
                        coop_bounds[at + 1u] = near_distance;
                    } else {
                        atomicStore(&coop_overflow, 1u);
                    }
                } else if bound_can_improve(near_distance, bound) {
                    let at = atomicAdd(&coop_push, 1u);
                    if at < COOP_CAPACITY {
                        coop_nodes[at] = near;
                        coop_bounds[at] = near_distance;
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
    for (var i = 0u; i < K; i += 1u) {
        coop_lists[local * K + i] = vec2<u32>(best_source[i], bitcast<u32>(best_distance[i]));
    }
    workgroupBarrier();
    if local == 0u {
        let caller = packed.w;
        if coop_failed != 0u {
            neighbors[caller * K] = vec2<u32>(COOP_FLAG, 0u);
            return;
        }
        var heads: array<u32, COOP_SIZE>;
        for (var l = 0u; l < COOP_SIZE; l += 1u) {
            heads[l] = 0u;
        }
        for (var out = 0u; out < K; out += 1u) {
            var best_lane = 0u;
            var best = vec2<u32>(0xffffffffu, bitcast<u32>(3.402823466e+38));
            for (var l = 0u; l < COOP_SIZE; l += 1u) {
                if heads[l] < K {
                    let c = coop_lists[l * K + heads[l]];
                    if before(bitcast<f32>(c.y), c.x, bitcast<f32>(best.y), best.x) {
                        best = c;
                        best_lane = l;
                    }
                }
            }
            heads[best_lane] += 1u;
            neighbors[caller * K + out] = best;
        }
    }
}

// Cooperative search for larger K without per-thread lists: SELECT_SIZE
// threads share the frontier stack as in `knn_coop`, and every sample within
// the bound joins one candidate buffer in workgroup memory. When the buffer
// nears capacity it is sorted by (squared distance, index) and cut to K,
// whose K-th distance then bounds the true one. A final sort gives the row.
// The bound is first seeded with K samples near the query (`seed_block`),
// which are then discarded, so no sample is counted twice. Loop bounds around the sort
// barriers are constant (FXC). A stack or buffer overflow flags the query for
// the FALLBACK_ONLY lane kernel.
const SELECT_SIZE: u32 = 16u;
const CANDIDATE_CAPACITY: u32 = 64u;
// (squared distance bits, source): bit order is value order for distances.
var<workgroup> candidates: array<vec2<u32>, CANDIDATE_CAPACITY>;
var<workgroup> candidate_push: atomic<u32>;
var<workgroup> candidate_count: u32;
var<workgroup> select_bound: f32;

fn candidate_before(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// Sorts candidates[0..count) (count uniform, at most CANDIDATE_CAPACITY):
// a bitonic sort of the power-of-two width padded with the largest key.
fn sort_candidates(local: u32, count: u32) {
    var width = 1u;
    if count > 1u {
        width = 1u << (32u - countLeadingZeros(count - 1u));
    }
    for (var i = count + local; i < width; i += SELECT_SIZE) {
        candidates[i] = vec2<u32>(0xffffffffu, 0xffffffffu);
    }
    workgroupBarrier();
    for (var k = 2u; k <= CANDIDATE_CAPACITY; k = k * 2u) {
        for (var j = k / 2u; j > 0u; j = j / 2u) {
            if k <= width {
                for (var i = local; i < width; i += SELECT_SIZE) {
                    let other = i ^ j;
                    if other > i {
                        let a = candidates[i];
                        let b = candidates[other];
                        if candidate_before(b, a) == ((i & k) == 0u) {
                            candidates[i] = b;
                            candidates[other] = a;
                        }
                    }
                }
            }
            workgroupBarrier();
        }
    }
}

// Sorts, keeps the K best and tightens the bound. Uniform control flow.
fn select_candidates(local: u32) {
    let count = workgroupUniformLoad(&candidate_count);
    sort_candidates(local, count);
    if local == 0u {
        let kept = min(count, K);
        if kept == K {
            select_bound = min(select_bound, bitcast<f32>(candidates[K - 1u].x));
        }
        candidate_count = kept;
        atomicStore(&candidate_push, kept);
    }
    workgroupBarrier();
}

@compute @workgroup_size(16)
fn knn_select(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let query_index = workgroup_id.x + workgroup_id.y * workgroups.x;
    if query_index >= arrayLength(&query_points) {
        return;
    }
    let packed = query_points[query_index];
    let query = bitcast<vec3<f32>>(packed.xyz);
    if local == 0u {
        seed_first = seed_block(query);
        candidate_count = min(arrayLength(&ordered_points), K);
        select_bound = 3.402823466e+38;
        coop_nodes[0] = 0u;
        coop_bounds[0] = 0.0;
        coop_count = 1u;
        coop_failed = 0u;
        atomicStore(&coop_overflow, 0u);
    }
    workgroupBarrier();
    let seed_count = min(arrayLength(&ordered_points), K);
    for (var i = local; i < seed_count; i += SELECT_SIZE) {
        let point = ordered_points[seed_first + i];
        let delta = query - point.xyz;
        candidates[i] = vec2<u32>(bitcast<u32>(dot(delta, delta)), bitcast<u32>(point.w));
    }
    // The seed's K-th distance bounds the true one; then it is discarded.
    select_candidates(local);
    if local == 0u {
        candidate_count = 0u;
        atomicStore(&candidate_push, 0u);
    }
    loop {
        let count = workgroupUniformLoad(&coop_count);
        let failed = workgroupUniformLoad(&coop_failed);
        if count == 0u || failed != 0u {
            break;
        }
        if workgroupUniformLoad(&candidate_count) + SELECT_SIZE > CANDIDATE_CAPACITY {
            select_candidates(local);
        }
        let take = min(count, SELECT_SIZE);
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
        let bound = select_bound;
        if popped && bound_can_improve(node_bound, bound) {
            let node = nodes[node_index];
            if is_leaf(node) {
                let first = node.left_or_first;
                let end = first + (node.right_or_count & ~LEAF_BIT);
                for (var ordered_index = first; ordered_index < end; ordered_index += 1u) {
                    let point = ordered_points[ordered_index];
                    let delta = query - point.xyz;
                    let distance = dot(delta, delta);
                    if bound_can_improve(distance, bound) {
                        let at = atomicAdd(&candidate_push, 1u);
                        if at < CANDIDATE_CAPACITY {
                            candidates[at] =
                                vec2<u32>(bitcast<u32>(distance), bitcast<u32>(point.w));
                        } else {
                            atomicStore(&coop_overflow, 1u);
                        }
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
                if right_distance < left_distance {
                    near = right;
                    near_distance = right_distance;
                    far = left;
                    far_distance = left_distance;
                }
                if bound_can_improve(far_distance, bound) {
                    let at = atomicAdd(&coop_push, 2u);
                    if at + 2u <= COOP_CAPACITY {
                        coop_nodes[at] = far;
                        coop_bounds[at] = far_distance;
                        coop_nodes[at + 1u] = near;
                        coop_bounds[at + 1u] = near_distance;
                    } else {
                        atomicStore(&coop_overflow, 1u);
                    }
                } else if bound_can_improve(near_distance, bound) {
                    let at = atomicAdd(&coop_push, 1u);
                    if at < COOP_CAPACITY {
                        coop_nodes[at] = near;
                        coop_bounds[at] = near_distance;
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
            candidate_count = min(atomicLoad(&candidate_push), CANDIDATE_CAPACITY);
        }
    }
    select_candidates(local);
    let caller = packed.w;
    if workgroupUniformLoad(&coop_failed) != 0u {
        if local == 0u {
            neighbors[caller * K] = vec2<u32>(COOP_FLAG, 0u);
        }
        return;
    }
    let kept = workgroupUniformLoad(&candidate_count);
    for (var i = local; i < K; i += SELECT_SIZE) {
        var row = vec2<u32>(0xffffffffu, bitcast<u32>(3.402823466e+38));
        if i < kept {
            row = vec2<u32>(candidates[i].y, candidates[i].x);
        }
        neighbors[caller * K + i] = row;
    }
}
