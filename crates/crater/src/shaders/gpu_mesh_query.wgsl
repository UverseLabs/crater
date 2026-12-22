const LEAF_BIT: u32 = 0x80000000u;
const F32_EPSILON: f32 = 1.1920928955078125e-7;

struct BvhNode {
    min: vec3<f32>,
    left_or_first: u32,
    max: vec3<f32>,
    right_or_count: u32,
};

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> ordered_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> query_points: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> output_projections: array<vec4<f32>>;
// BVH-ordered index of each query's closest triangle, for batches that ask
// for it; others bind a one-entry dummy that no query reaches past entry 0.
@group(0) @binding(5) var<storage, read_write> output_triangles: array<u32>;

// 1: equal distances keep the lowest source triangle (the CPU distance-map
// provenance rule) in both kernels. 0: the single-thread BVH-order choice of
// `MeshQuery`, which projections and oriented signs follow.
override SOURCE_TIES: u32 = 0u;

// Test hook (`CRATER_FORCE_QUERY_FALLBACK=1` substitutes `true` before
// the device compiles this shader): every cooperative closest-point search
// starts as overflowed, so it takes the in-kernel exact re-run, and every
// cooperative even-odd count takes the serial recount.
const FORCE_FALLBACK: bool = false;

// Whether a candidate at the best distance replaces the best one.
fn source_tie(distance_squared: f32, best_distance_squared: f32, source: u32, best_source: u32) -> bool {
    return SOURCE_TIES != 0u && distance_squared == best_distance_squared && source < best_source;
}

fn write_triangle(query_index: u32, ordered_index: u32) {
    if query_index < arrayLength(&output_triangles) {
        output_triangles[query_index] = ordered_index;
    }
}

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & LEAF_BIT) != 0u;
}

fn leaf_count(node: BvhNode) -> u32 {
    return node.right_or_count & ~LEAF_BIT;
}

fn distance_squared_to_bounds(point: vec3<f32>, node: BvhNode) -> f32 {
    let below = max(node.min - point, vec3<f32>(0.0));
    let above = max(point - node.max, vec3<f32>(0.0));
    let delta = below + above;
    return dot(delta, delta);
}

fn closest_segment(point: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let edge = b - a;
    let denominator = dot(edge, edge);
    if denominator == 0.0 {
        return a;
    }
    let interpolation = clamp(dot(point - a, edge) / denominator, 0.0, 1.0);
    return a + edge * interpolation;
}

fn closest_degenerate_triangle(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec3<f32> {
    var best = closest_segment(point, a, b);
    var best_distance = dot(point - best, point - best);
    let bc = closest_segment(point, b, c);
    let bc_distance = dot(point - bc, point - bc);
    if bc_distance < best_distance {
        best = bc;
        best_distance = bc_distance;
    }
    let ca = closest_segment(point, c, a);
    let ca_distance = dot(point - ca, point - ca);
    if ca_distance < best_distance {
        best = ca;
    }
    return best;
}

fn closest_nondegenerate_triangle(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = point - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }

    let cp = point - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let edge = c - b;
        return b + edge * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }

    let denominator = va + vb + vc;
    if denominator == 0.0 || denominator != denominator || abs(denominator) > 3.402823466e+38 {
        let da = dot(point - a, point - a);
        let db = dot(point - b, point - b);
        let dc = dot(point - c, point - c);
        if da <= db && da <= dc {
            return a;
        }
        if db <= dc {
            return b;
        }
        return c;
    }
    let inverse = 1.0 / denominator;
    let v = vb * inverse;
    let w = vc * inverse;
    return a + ab * v + ac * w;
}

fn closest_triangle(
    point: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;
    let edge_scale = max(dot(ab, ab), max(dot(ac, ac), dot(bc, bc)));
    let area_squared = dot(cross(ab, ac), cross(ab, ac));
    let threshold = F32_EPSILON * F32_EPSILON * edge_scale * edge_scale;
    if area_squared <= threshold {
        return closest_degenerate_triangle(point, a, b, c);
    }
    return closest_nondegenerate_triangle(point, a, b, c);
}

// 2^LANE_BITS threads per query (8 by default), one per subtree LANE_BITS
// levels below the root. Lane bits choose the NEARER (0) or farther (1) child
// at each of those levels, so lane order is the order in which the
// single-thread nearest-first depth-first traversal (strict improvement,
// left child first on equal bounds) visits these subtrees. Each lane keeps its
// first strictly-better candidate and never prunes a node whose bound equals
// the shared best, so (distance, lane) selects exactly the candidate the
// single-thread traversal returns, ties included.
override LANE_BITS: u32 = 3u;
override LANES: u32 = 1u << LANE_BITS;
const SPLIT_WORKGROUP_SIZE: u32 = 64u;
override SPLIT_QUERIES: u32 = SPLIT_WORKGROUP_SIZE / LANES;
const F32_MAX_BITS: u32 = 0x7f7fffffu;
// 1: signed distances with the CPU `signed_distance` rule. The winner is the
// first strictly nearer triangle in the CPU `nearest` order, which visits the
// right child first on equal bounds, and `w` is the squared distance negated
// when dot((b - a) x (c - a), point - closest) < 0.
override SIGNED: u32 = 0u;

// 1: the ICP warm start of the registration loop. A query whose `w` is
// WARM_QUERY moved from the previous query of its row, whose projection
// `output_projections` still holds; the squared distance to that point,
// widened past f32 rounding, seeds the shared best, so the search prunes
// from the root on. The seed only prunes: a search that finds nothing within
// its seed searches the query again unbounded, so every result stays the
// exact closest point.
override WARM_START: u32 = 0u;
const WARM_QUERY: f32 = 2.0;

// The seed of `query_index` (F32 max: none).
fn warm_seed(query_index: u32) -> f32 {
    let query = query_points[query_index];
    let previous = output_projections[query_index];
    if WARM_START == 0u || query.w != WARM_QUERY || !(previous.w < 3.0e38) {
        return bitcast<f32>(F32_MAX_BITS);
    }
    let gap = query.xyz - previous.xyz;
    let magnitude = max(max(max(abs(query.x), abs(query.y)), abs(query.z)),
                        max(max(abs(previous.x), abs(previous.y)), abs(previous.z)));
    // (1 + 2^-10) |gap| + 2^-16 magnitude, squared.
    let reach = sqrt(dot(gap, gap)) * 1.0009765625 + magnitude * 1.52587890625e-5;
    let seed = reach * reach;
    return select(bitcast<f32>(F32_MAX_BITS), seed, seed < 3.0e38);
}

// Whether the right child is the nearer one (visited first).
fn right_first(left_distance: f32, right_distance: f32) -> bool {
    if SIGNED != 0u {
        return !(left_distance < right_distance);
    }
    return left_distance > right_distance;
}

fn oriented_sign(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, delta: vec3<f32>) -> f32 {
    if SIGNED == 0u {
        return 1.0;
    }
    let normal = cross(b - a, c - a);
    return select(1.0, -1.0, dot(normal, delta) < 0.0);
}

var<workgroup> split_best: array<atomic<u32>, 8>;
// WARM_START: whether a lane of the slot found a candidate within the seed.
var<workgroup> split_hits: array<atomic<u32>, 8>;
var<workgroup> split_candidates: array<vec4<f32>, 64>;
var<workgroup> split_signs: array<f32, 64>;
var<workgroup> split_triangles: array<u32, 64>;
var<workgroup> split_sources: array<u32, 64>;

// The best candidate of one lane: the first strictly nearer one (or, with
// SOURCE_TIES, the lowest source at the best distance) in its subtree.
struct LaneBest {
    position: vec3<f32>,
    distance_squared: f32,
    sign: f32,
    // BVH-ordered index and source index of the triangle (0xffffffff: none).
    triangle: u32,
    source: u32,
}

fn no_lane_best() -> LaneBest {
    return LaneBest(vec3<f32>(0.0), 3.402823466e+38, 1.0, 0xffffffffu, 0xffffffffu);
}

// The traversal of lane `lane` of `1 << lane_bits` lanes searching `point`
// together; `split_best[slot]` is their shared best squared distance, which
// only prunes (see the order rule above).
fn lane_closest(point: vec3<f32>, lane: u32, lane_bits: u32, slot: u32) -> LaneBest {
    var best = no_lane_best();
    var root = 0u;
    var root_bound = 0.0;
    var owned = true;
    for (var level = 0u; level < lane_bits; level += 1u) {
        let node = nodes[root];
        if is_leaf(node) {
            owned = (lane & ((1u << (lane_bits - level)) - 1u)) == 0u;
            break;
        }
        let left = node.left_or_first;
        let right = node.right_or_count;
        let left_distance = distance_squared_to_bounds(point, nodes[left]);
        let right_distance = distance_squared_to_bounds(point, nodes[right]);
        let farther = ((lane >> (lane_bits - 1u - level)) & 1u) != 0u;
        // Same child order as the single-thread kernel.
        if (!right_first(left_distance, right_distance)) != farther {
            root = left;
            root_bound = left_distance;
        } else {
            root = right;
            root_bound = right_distance;
        }
    }
    var stack_nodes: array<u32, 64>;
    var stack_bounds: array<f32, 64>;
    var stack_size = 0u;
    if owned {
        stack_nodes[0] = root;
        stack_bounds[0] = root_bound;
        stack_size = 1u;
    }
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let shared_best = min(best.distance_squared, bitcast<f32>(atomicLoad(&split_best[slot])));
        let lower_bound = stack_bounds[stack_size];
        if lower_bound > shared_best {
            continue;
        }
        let node = nodes[stack_nodes[stack_size]];
        if is_leaf(node) {
            let first = node.left_or_first;
            let end = first + leaf_count(node);
            // Two triangles' vertices are loaded before either is
            // evaluated; candidates are still compared in leaf order.
            var ordered_index = first;
            for (; ordered_index + 2u <= end; ordered_index += 2u) {
                let t0 = ordered_triangles[ordered_index];
                let t1 = ordered_triangles[ordered_index + 1u];
                let a0 = positions[t0.x].xyz;
                let b0 = positions[t0.y].xyz;
                let c0 = positions[t0.z].xyz;
                let a1 = positions[t1.x].xyz;
                let b1 = positions[t1.y].xyz;
                let c1 = positions[t1.z].xyz;
                let p0 = closest_triangle(point, a0, b0, c0);
                let d0 = point - p0;
                let s0 = dot(d0, d0);
                if s0 < best.distance_squared
                    || source_tie(s0, best.distance_squared, t0.w, best.source) {
                    best = LaneBest(p0, s0, oriented_sign(a0, b0, c0, d0), ordered_index, t0.w);
                    atomicMin(&split_best[slot], bitcast<u32>(s0));
                }
                let p1 = closest_triangle(point, a1, b1, c1);
                let d1 = point - p1;
                let s1 = dot(d1, d1);
                if s1 < best.distance_squared
                    || source_tie(s1, best.distance_squared, t1.w, best.source) {
                    best = LaneBest(p1, s1, oriented_sign(a1, b1, c1, d1), ordered_index + 1u, t1.w);
                    atomicMin(&split_best[slot], bitcast<u32>(s1));
                }
            }
            if ordered_index < end {
                let triangle = ordered_triangles[ordered_index];
                let a = positions[triangle.x].xyz;
                let b = positions[triangle.y].xyz;
                let c = positions[triangle.z].xyz;
                let projected = closest_triangle(point, a, b, c);
                let delta = point - projected;
                let distance_squared = dot(delta, delta);
                if distance_squared < best.distance_squared
                    || source_tie(distance_squared, best.distance_squared, triangle.w, best.source) {
                    best = LaneBest(
                        projected,
                        distance_squared,
                        oriented_sign(a, b, c, delta),
                        ordered_index,
                        triangle.w,
                    );
                    atomicMin(&split_best[slot], bitcast<u32>(distance_squared));
                }
            }
        } else {
            let left = node.left_or_first;
            let right = node.right_or_count;
            let left_distance = distance_squared_to_bounds(point, nodes[left]);
            let right_distance = distance_squared_to_bounds(point, nodes[right]);
            if !right_first(left_distance, right_distance) {
                if right_distance <= shared_best {
                    stack_nodes[stack_size] = right;
                    stack_bounds[stack_size] = right_distance;
                    stack_size += 1u;
                }
                if left_distance <= shared_best {
                    stack_nodes[stack_size] = left;
                    stack_bounds[stack_size] = left_distance;
                    stack_size += 1u;
                }
            } else {
                if left_distance <= shared_best {
                    stack_nodes[stack_size] = left;
                    stack_bounds[stack_size] = left_distance;
                    stack_size += 1u;
                }
                if right_distance <= shared_best {
                    stack_nodes[stack_size] = right;
                    stack_bounds[stack_size] = right_distance;
                    stack_size += 1u;
                }
            }
        }
    }
    return best;
}

@compute @workgroup_size(64)
fn closest_projections(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let group = workgroup_id.x + workgroup_id.y * workgroups.x;
    let slot = local / LANES;
    let lane = local % LANES;
    let query_index = group * SPLIT_QUERIES + slot;
    let in_range = query_index < arrayLength(&query_points);
    var seed = bitcast<f32>(F32_MAX_BITS);
    if WARM_START != 0u && in_range {
        seed = warm_seed(query_index);
    }
    if lane == 0u {
        atomicStore(&split_best[slot], select(F32_MAX_BITS, bitcast<u32>(seed), WARM_START != 0u));
        atomicStore(&split_hits[slot], 0u);
    }
    workgroupBarrier();

    var best = no_lane_best();
    if in_range {
        best = lane_closest(query_points[query_index].xyz, lane, LANE_BITS, slot);
    }
    if WARM_START != 0u {
        // A slot whose lanes found nothing within the seed searches again
        // from an unbounded best.
        if best.distance_squared <= seed {
            atomicOr(&split_hits[slot], 1u);
        }
        workgroupBarrier();
        let retry = in_range && atomicLoad(&split_hits[slot]) == 0u;
        if retry && lane == 0u {
            atomicStore(&split_best[slot], F32_MAX_BITS);
        }
        workgroupBarrier();
        if retry {
            best = lane_closest(query_points[query_index].xyz, lane, LANE_BITS, slot);
        }
    }
    split_candidates[local] = vec4<f32>(best.position, best.distance_squared);
    split_signs[local] = best.sign;
    split_triangles[local] = best.triangle;
    split_sources[local] = best.source;
    workgroupBarrier();
    if in_range && lane == 0u {
        var chosen = split_candidates[local];
        var chosen_sign = split_signs[local];
        var chosen_triangle = split_triangles[local];
        var chosen_source = split_sources[local];
        for (var other = 1u; other < LANES; other += 1u) {
            let candidate = split_candidates[local + other];
            let source = split_sources[local + other];
            // Equal distances: the earlier lane, or the lower source triangle.
            if candidate.w < chosen.w || source_tie(candidate.w, chosen.w, source, chosen_source) {
                chosen = candidate;
                chosen_sign = split_signs[local + other];
                chosen_triangle = split_triangles[local + other];
                chosen_source = source;
            }
        }
        if SIGNED != 0u {
            chosen.w = chosen_sign * chosen.w;
        }
        output_projections[query_index] = chosen;
        write_triangle(query_index, chosen_triangle);
    }
}

// Cooperative traversal: one 32-thread workgroup per query shares one node
// stack in workgroup memory and processes up to 32 nodes per step, so a
// query whose essential nodes lie in one subtree is still spread over all
// threads. Every stack entry carries its path in the single-thread
// nearest-first order (one bit per level, 0 = nearer child, left on equal
// bounds), so a candidate's (path, leaf position) is its rank in that order:
// the smallest (distance, path, position) is exactly the single-thread
// result, ties included (with SOURCE_TIES the rank is (source triangle,
// position) instead). On a path deeper than 31 levels or a stack overflow
// the same workgroup re-runs the query with the split traversal, so one
// dispatch completes every query.
const COOP_SIZE: u32 = 32u;
const COOP_LANE_BITS: u32 = 5u;
// 512 entries (6 KiB): smaller stacks let more workgroups share an SM;
// 256 overflowed into the fallback even on Medium meshes.
const COOP_CAPACITY: u32 = 512u;
const COOP_DEPTH_SHIFT: u32 = 26u;
const COOP_NODE_MASK: u32 = 0x03ffffffu;

// Node index | depth << 26, its box bound, and its path bits (MSB first).
var<workgroup> coop_nodes: array<u32, 512>;
var<workgroup> coop_bounds: array<f32, 512>;
var<workgroup> coop_paths: array<u32, 512>;
var<workgroup> coop_count: u32;
var<workgroup> coop_failed: u32;
var<workgroup> coop_push: atomic<u32>;
var<workgroup> coop_overflow: atomic<u32>;
var<workgroup> coop_best: atomic<u32>;
// WARM_START: the query's seed, and whether a thread found a candidate
// within it.
var<private> coop_seed: f32 = 3.402823466e+38;
var<workgroup> coop_hit: atomic<u32>;
var<workgroup> coop_candidates: array<vec4<f32>, 32>;
var<workgroup> coop_ranks: array<vec2<u32>, 32>;
var<workgroup> coop_signs: array<f32, 32>;

// (path, position) order; paths of distinct leaves are prefix-free, so
// comparing them zero-padded as integers is their depth-first order.
fn rank_before(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// The chosen projection (`w` signed with SIGNED) and its BVH-ordered
// triangle; valid in thread 0.
struct CoopResult {
    projection: vec4<f32>,
    triangle: u32,
}

// The cooperative search of `point` by the calling workgroup.
fn coop_closest(local: u32, point: vec3<f32>) -> CoopResult {
    if local == 0u {
        coop_nodes[0] = 0u;
        coop_bounds[0] = 0.0;
        coop_paths[0] = 0u;
        coop_count = 1u;
        coop_failed = select(0u, 1u, FORCE_FALLBACK);
        atomicStore(&coop_overflow, select(0u, 1u, FORCE_FALLBACK));
        atomicStore(&coop_best, select(F32_MAX_BITS, bitcast<u32>(coop_seed), WARM_START != 0u));
        atomicStore(&coop_hit, 0u);
    }
    var best_position = vec3<f32>(0.0);
    var best_distance_squared = 3.402823466e+38;
    var best_rank = vec2<u32>(0xffffffffu, 0xffffffffu);
    var best_sign = 1.0;
    loop {
        let count = workgroupUniformLoad(&coop_count);
        let failed = workgroupUniformLoad(&coop_failed);
        if count == 0u || failed != 0u {
            break;
        }
        let take = min(count, COOP_SIZE);
        let base = count - take;
        let popped = local < take;
        var entry = 0u;
        var node_bound = 0.0;
        var path = 0u;
        if popped {
            entry = coop_nodes[base + local];
            node_bound = coop_bounds[base + local];
            path = coop_paths[base + local];
        }
        if local == 0u {
            atomicStore(&coop_push, base);
        }
        workgroupBarrier();
        let best = min(best_distance_squared, bitcast<f32>(atomicLoad(&coop_best)));
        if popped && node_bound <= best {
            let node_index = entry & COOP_NODE_MASK;
            let depth = entry >> COOP_DEPTH_SHIFT;
            let node = nodes[node_index];
            if is_leaf(node) {
                let first = node.left_or_first;
                let end = first + leaf_count(node);
                for (var ordered_index = first; ordered_index < end; ordered_index += 1u) {
                    let triangle = ordered_triangles[ordered_index];
                    let a = positions[triangle.x].xyz;
                    let b = positions[triangle.y].xyz;
                    let c = positions[triangle.z].xyz;
                    let projected = closest_triangle(point, a, b, c);
                    let delta = point - projected;
                    let distance_squared = dot(delta, delta);
                    // .y is the ordered index; .x the path, or the source
                    // triangle with SOURCE_TIES (the split kernel's rules).
                    let rank = vec2<u32>(select(path, triangle.w, SOURCE_TIES != 0u), ordered_index);
                    if distance_squared < best_distance_squared ||
                        (distance_squared == best_distance_squared && rank_before(rank, best_rank)) {
                        best_position = projected;
                        best_distance_squared = distance_squared;
                        best_rank = rank;
                        best_sign = oriented_sign(a, b, c, delta);
                        atomicMin(&coop_best, bitcast<u32>(distance_squared));
                    }
                }
            } else if depth >= 31u {
                atomicStore(&coop_overflow, 1u);
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_distance = distance_squared_to_bounds(point, nodes[left]);
                let right_distance = distance_squared_to_bounds(point, nodes[right]);
                var near = left;
                var near_distance = left_distance;
                var far = right;
                var far_distance = right_distance;
                if right_first(left_distance, right_distance) {
                    near = right;
                    near_distance = right_distance;
                    far = left;
                    far_distance = left_distance;
                }
                let child_depth = (depth + 1u) << COOP_DEPTH_SHIFT;
                let far_path = path | (1u << (31u - depth - 1u));
                // Farther child below the nearer one, so the nearer pops first.
                if far_distance <= best && near_distance <= best {
                    let slot = atomicAdd(&coop_push, 2u);
                    if slot + 2u <= COOP_CAPACITY {
                        coop_nodes[slot] = far | child_depth;
                        coop_bounds[slot] = far_distance;
                        coop_paths[slot] = far_path;
                        coop_nodes[slot + 1u] = near | child_depth;
                        coop_bounds[slot + 1u] = near_distance;
                        coop_paths[slot + 1u] = path;
                    } else {
                        atomicStore(&coop_overflow, 1u);
                    }
                } else if near_distance <= best {
                    let slot = atomicAdd(&coop_push, 1u);
                    if slot < COOP_CAPACITY {
                        coop_nodes[slot] = near | child_depth;
                        coop_bounds[slot] = near_distance;
                        coop_paths[slot] = path;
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
    if WARM_START != 0u {
        // Nothing within the seed: the exact re-run below, unbounded.
        if best_distance_squared <= coop_seed {
            atomicOr(&coop_hit, 1u);
        }
        workgroupBarrier();
        if local == 0u && atomicLoad(&coop_hit) == 0u {
            coop_failed = 1u;
        }
    }
    // A frontier overflow or a path deeper than 31 levels: the same
    // workgroup searches the query again exactly, as the 32 lanes of the
    // split traversal (one subtree five levels down each), ranked by lane,
    // or by source with SOURCE_TIES, as the split kernel's reduction.
    if workgroupUniformLoad(&coop_failed) != 0u {
        if local == 0u {
            atomicStore(&split_best[0], F32_MAX_BITS);
        }
        workgroupBarrier();
        let lane_best = lane_closest(point, local, COOP_LANE_BITS, 0u);
        best_position = lane_best.position;
        best_distance_squared = lane_best.distance_squared;
        best_rank = vec2<u32>(select(local, lane_best.source, SOURCE_TIES != 0u), lane_best.triangle);
        best_sign = lane_best.sign;
    }
    coop_candidates[local] = vec4<f32>(best_position, best_distance_squared);
    coop_ranks[local] = best_rank;
    coop_signs[local] = best_sign;
    workgroupBarrier();
    var result = CoopResult(vec4<f32>(0.0), 0u);
    if local == 0u {
        var chosen = coop_candidates[0];
        var chosen_rank = coop_ranks[0];
        var chosen_sign = coop_signs[0];
        for (var other = 1u; other < COOP_SIZE; other += 1u) {
            let candidate = coop_candidates[other];
            let rank = coop_ranks[other];
            if candidate.w < chosen.w || (candidate.w == chosen.w && rank_before(rank, chosen_rank)) {
                chosen = candidate;
                chosen_rank = rank;
                chosen_sign = coop_signs[other];
            }
        }
        if SIGNED != 0u {
            chosen.w = chosen_sign * chosen.w;
        }
        result = CoopResult(chosen, chosen_rank.y);
    }
    return result;
}

@compute @workgroup_size(32)
fn closest_projections_coop(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let query_index = workgroup_id.x + workgroup_id.y * workgroups.x;
    if query_index >= arrayLength(&query_points) {
        return;
    }
    if WARM_START != 0u {
        coop_seed = warm_seed(query_index);
    }
    let result = coop_closest(local, query_points[query_index].xyz);
    if local == 0u {
        output_projections[query_index] = result.projection;
        write_triangle(query_index, result.triangle);
    }
}

// Even-odd signed distances in the same dispatch: after the cooperative
// closest-point search, the workgroup decides the exact containment of
// `gpu_mesh_parity.wgsl` (the CPU `Bvh::contains` rule of
// `crate::exact_containment`: inside the closed root box and an odd number
// of `+X` crossings from the symbolically perturbed point) and negates `w`
// of inside points. A query with a crossing f32 cannot certify keeps its
// unsigned `w` and is appended to `uncertain` for the host exact pass.
// Word 0 counts the uncertain queries; record i (words 1 + 5i ..) holds the
// query index, the bits of its unsigned `w` and of its point.
@group(0) @binding(6) var<storage, read_write> uncertain: array<atomic<u32>>;

var<workgroup> coop_crossings: atomic<u32>;
var<workgroup> coop_uncertain: atomic<u32>;

// ---- Certified +X crossings (shared with gpu_mesh_query.wgsl) ----

// An integer XOR with a zero the compiler cannot fold (no bindable buffer has
// 2^31 elements): float algebra cannot see through it, so the evaluation
// order the error bounds assume is the one executed.
var<private> exact_zero: u32;

fn exact_opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ exact_zero);
}

const EXACT_UNCERTAIN: i32 = 2;
// Relative bounds 2^-20 (orient2d) and 2^-19 (orient3d), 4x and 4.5x the
// worst f32 rounding of the evaluation (any contraction or summation order
// only lowers it); absolute 2^-124 per unit of |d.x| and 2^-120 cover
// products flushed to zero. Inputs exclude nonzero |x| < 2^-103 (the host
// flags such queries), so every nonzero difference is a normal f32.
const ORIENT2D_BOUND: f32 = 9.5367431640625e-7;
const ORIENT3D_BOUND: f32 = 1.9073486328125e-6;
const FLUSH_SCALE_BOUND: f32 = 4.70197740328915e-38;
const FLUSH_BOUND: f32 = 7.52316384526264e-37;

// Whether x is nonzero with |x| < 2^-103 (bitwise, immune to flushing).
fn exact_tiny(x: f32) -> bool {
    let magnitude = bitcast<u32>(x) & 0x7fffffffu;
    return magnitude != 0u && magnitude < 0x0c000000u;
}

fn exact_tiny3(v: vec3<f32>) -> bool {
    return exact_tiny(v.x) || exact_tiny(v.y) || exact_tiny(v.z);
}

// Sign of orient2d(q', a, b) (Shewchuk's: (q - b) x (a - b)) in the YZ plane
// for the perturbed q' (the CPU `perturbed_edge_sign`), or 0 when f32 cannot
// certify it. Inputs are zero or at least 2^-103 in magnitude, so a
// difference is zero exactly when its operands are equal, and a product
// with a zero factor is exactly zero. Two such products, or q = a, make the
// determinant exactly zero, and its ε terms decide (exact comparisons).
fn certified_edge_sign(q: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> i32 {
    let qx = exact_opaque(q.x - b.x);
    let qy = exact_opaque(q.y - b.y);
    let ax = exact_opaque(a.x - b.x);
    let ay = exact_opaque(a.y - b.y);
    if ((qx == 0.0 || ay == 0.0) && (qy == 0.0 || ax == 0.0)) || all(q == a) {
        if a.y != b.y {
            return select(-1, 1, a.y > b.y);
        }
        if a.x != b.x {
            return select(-1, 1, b.x > a.x);
        }
        return 0;
    }
    let left = exact_opaque(qx * ay);
    let right = exact_opaque(qy * ax);
    let determinant = left - right;
    let bound = ORIENT2D_BOUND * (abs(left) + abs(right)) + FLUSH_BOUND;
    if determinant > bound {
        return 1;
    }
    if determinant < -bound {
        return -1;
    }
    return 0;
}

fn exact_opaque3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(exact_opaque(v.x), exact_opaque(v.y), exact_opaque(v.z));
}

// Sign of orient3d(a, b, c, q) (Shewchuk's det[a - q; b - q; c - q]), or 0
// when f32 cannot certify it (also on overflow).
fn certified_orient3d(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, q: vec3<f32>) -> i32 {
    let ad = exact_opaque3(a - q);
    let bd = exact_opaque3(b - q);
    let cd = exact_opaque3(c - q);
    let bc0 = exact_opaque(bd.y * cd.z);
    let bc1 = exact_opaque(bd.z * cd.y);
    let ca0 = exact_opaque(cd.y * ad.z);
    let ca1 = exact_opaque(cd.z * ad.y);
    let ab0 = exact_opaque(ad.y * bd.z);
    let ab1 = exact_opaque(ad.z * bd.y);
    let determinant = ad.x * (bc0 - bc1) + bd.x * (ca0 - ca1) + cd.x * (ab0 - ab1);
    let permanent = (abs(bc0) + abs(bc1)) * abs(ad.x)
        + (abs(ca0) + abs(ca1)) * abs(bd.x)
        + (abs(ab0) + abs(ab1)) * abs(cd.x);
    let bound = ORIENT3D_BOUND * permanent
        + FLUSH_SCALE_BOUND * (abs(ad.x) + abs(bd.x) + abs(cd.x))
        + FLUSH_BOUND;
    if determinant > bound {
        return 1;
    }
    if determinant < -bound {
        return -1;
    }
    return 0;
}

// The CPU `plus_x_crossing`: 0 when the ray from the perturbed q misses
// triangle abc, otherwise the sign of its normal's X component; or
// EXACT_UNCERTAIN when an f32 sign cannot be certified.
fn exact_plus_x_crossing(q: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> i32 {
    if (q.y < a.y && q.y < b.y && q.y < c.y) || (q.y > a.y && q.y > b.y && q.y > c.y)
        || (q.z < a.z && q.z < b.z && q.z < c.z) || (q.z > a.z && q.z > b.z && q.z > c.z)
        || (q.x > a.x && q.x > b.x && q.x > c.x) {
        return 0;
    }
    // Tiny vertex coordinates could be flushed: the host decides.
    if exact_tiny3(a) || exact_tiny3(b) || exact_tiny3(c) {
        return EXACT_UNCERTAIN;
    }
    // q at a vertex: orient3d is exactly 0, so the plane lies behind q'
    // (depth -side) and the ray misses, whatever the edge signs.
    if all(q == a) || all(q == b) || all(q == c) {
        return 0;
    }
    // A zero-length projected edge has perturbed sign 0: never crossed.
    if all(a.yz == b.yz) || all(b.yz == c.yz) || all(c.yz == a.yz) {
        return 0;
    }
    let s0 = certified_edge_sign(q.yz, a.yz, b.yz);
    let s1 = certified_edge_sign(q.yz, b.yz, c.yz);
    let s2 = certified_edge_sign(q.yz, c.yz, a.yz);
    // Two certified opposite signs: outside the projection whatever the rest.
    if (s0 > 0 || s1 > 0 || s2 > 0) && (s0 < 0 || s1 < 0 || s2 < 0) {
        return 0;
    }
    if s0 == 0 || s1 == 0 || s2 == 0 {
        return EXACT_UNCERTAIN;
    }
    let depth = certified_orient3d(a, b, c, q);
    if depth == 0 {
        return EXACT_UNCERTAIN;
    }
    return select(0, s0, depth == s0);
}

// Whether a box can hold a triangle the +X ray from the perturbed q crosses
// (exact closed comparisons).
fn box_meets_plus_x(q: vec3<f32>, minimum: vec3<f32>, maximum: vec3<f32>) -> bool {
    return q.y >= minimum.y && q.y <= maximum.y && q.z >= minimum.z && q.z <= maximum.z
        && q.x <= maximum.x;
}

// ---- end of the shared certified crossings ----

fn triangle_crossing(q: vec3<f32>, ordered_index: u32) -> i32 {
    let triangle = ordered_triangles[ordered_index];
    return exact_plus_x_crossing(
        q,
        positions[triangle.x].xyz,
        positions[triangle.y].xyz,
        positions[triangle.z].xyz,
    );
}

// Crossing count of the serial recount, or 0xffffffff when uncertain.
const SERIAL_UNCERTAIN: u32 = 0xffffffffu;

fn serial_crossings(q: vec3<f32>) -> u32 {
    var count = 0u;
    var stack: array<u32, 64>;
    stack[0] = 0u;
    var stack_size = 1u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        if !box_meets_plus_x(q, node.min, node.max) {
            continue;
        }
        if is_leaf(node) {
            let first = node.left_or_first;
            for (var i = first; i < first + leaf_count(node); i += 1u) {
                let crossing = triangle_crossing(q, i);
                if crossing == EXACT_UNCERTAIN {
                    return SERIAL_UNCERTAIN;
                }
                if crossing != 0 {
                    count += 1u;
                }
            }
        } else {
            stack[stack_size] = node.left_or_first;
            stack[stack_size + 1u] = node.right_or_count;
            stack_size += 2u;
        }
    }
    return count;
}

// Exact even-odd containment of `query` (w != 0: the host decides): 0
// outside, 1 inside, 2 uncertain; valid in thread 0. The workgroup shares the
// frontier of boxes the ray enters (reusing the closest-point stack), testing
// up to 32 per step, so latency follows the tree depth. On frontier
// overflow, thread 0 recounts serially; an uncertain crossing ends the
// traversal.
fn coop_inside(local: u32, query: vec4<f32>) -> u32 {
    exact_zero = arrayLength(&ordered_triangles) >> 31u;
    let q = query.xyz;
    let root = nodes[0];
    // The host decides flagged queries and, when a tiny root bound could be
    // flushed in the comparison, every query.
    let host_only = query.w != 0.0 || exact_tiny3(root.min) || exact_tiny3(root.max);
    if !host_only && !(all(q >= root.min) && all(q <= root.max)) {
        return 0u;
    }
    if local == 0u {
        coop_nodes[0] = 0u;
        coop_count = select(1u, 0u, host_only);
        atomicStore(&coop_overflow, select(0u, 1u, FORCE_FALLBACK));
        atomicStore(&coop_uncertain, select(0u, 1u, host_only));
        atomicStore(&coop_crossings, 0u);
    }
    loop {
        let count = workgroupUniformLoad(&coop_count);
        if count == 0u {
            break;
        }
        let take = min(count, COOP_SIZE);
        let base = count - take;
        var node_index = 0u;
        let popped = local < take;
        if popped {
            node_index = coop_nodes[base + local];
        }
        if local == 0u {
            atomicStore(&coop_push, base);
        }
        workgroupBarrier();
        if popped {
            let node = nodes[node_index];
            if box_meets_plus_x(q, node.min, node.max) {
                if is_leaf(node) {
                    var crossings = 0u;
                    let first = node.left_or_first;
                    for (var i = first; i < first + leaf_count(node); i += 1u) {
                        let crossing = triangle_crossing(q, i);
                        if crossing == EXACT_UNCERTAIN {
                            atomicStore(&coop_uncertain, 1u);
                        } else if crossing != 0 {
                            crossings += 1u;
                        }
                    }
                    if crossings != 0u {
                        atomicAdd(&coop_crossings, crossings);
                    }
                } else {
                    let slot = atomicAdd(&coop_push, 2u);
                    if slot + 2u <= COOP_CAPACITY {
                        coop_nodes[slot] = node.left_or_first;
                        coop_nodes[slot + 1u] = node.right_or_count;
                    } else {
                        atomicStore(&coop_overflow, 1u);
                    }
                }
            }
        }
        workgroupBarrier();
        if local == 0u {
            if atomicLoad(&coop_overflow) != 0u || atomicLoad(&coop_uncertain) != 0u {
                coop_count = 0u;
            } else {
                coop_count = atomicLoad(&coop_push);
            }
        }
    }
    var state = 0u;
    if local == 0u {
        if atomicLoad(&coop_uncertain) != 0u {
            state = 2u;
        } else {
            var total = atomicLoad(&coop_crossings);
            if atomicLoad(&coop_overflow) != 0u {
                total = serial_crossings(q);
            }
            if total == SERIAL_UNCERTAIN {
                state = 2u;
            } else {
                state = total & 1u;
            }
        }
    }
    return state;
}

@compute @workgroup_size(32)
fn closest_projections_coop_even_odd(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let query_index = workgroup_id.x + workgroup_id.y * workgroups.x;
    if query_index >= arrayLength(&query_points) {
        return;
    }
    let query = query_points[query_index];
    let result = coop_closest(local, query.xyz);
    let inside = coop_inside(local, query);
    if local == 0u {
        var projection = result.projection;
        if inside == 1u {
            projection.w = -projection.w;
        } else if inside == 2u {
            let slot = atomicAdd(&uncertain[0], 1u);
            let capacity = (arrayLength(&uncertain) - 1u) / 5u;
            if slot < capacity {
                let at = 1u + slot * 5u;
                atomicStore(&uncertain[at], query_index);
                atomicStore(&uncertain[at + 1u], bitcast<u32>(projection.w));
                atomicStore(&uncertain[at + 2u], bitcast<u32>(query.x));
                atomicStore(&uncertain[at + 3u], bitcast<u32>(query.y));
                atomicStore(&uncertain[at + 4u], bitcast<u32>(query.z));
            }
        }
        output_projections[query_index] = projection;
        write_triangle(query_index, result.triangle);
    }
}
