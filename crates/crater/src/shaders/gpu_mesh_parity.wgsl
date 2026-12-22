// Exact containment signs for signed distances and distance maps: the CPU
// rules of `crate::exact_containment`. The `+X` ray from the symbolically
// perturbed point q + (e, e^2, e^3) crosses a triangle when the perturbed
// point projects strictly inside the triangle's YZ projection and the plane
// lies ahead of it; every decision is an orient2d / orient3d sign.
// `WINDING == 0` (EvenOdd): inside when the point lies in the closed root box
// and the crossing count is odd. `WINDING == 1` (NonZero): inside when the
// signed crossing count (the sign of each crossed triangle's normal X) is
// non-zero. Each sign is evaluated in f32 with a rigorous error bound
// (`certified_edge_sign`, `certified_orient3d`); a query with any crossing
// the bound cannot decide keeps its unsigned `w` and is appended to
// `uncertain` for the host's exact pass, so the published sign always equals
// the CPU's. Runs after the closest-point pass of the same batch and negates
// `w` (the squared distance) of inside points.
struct BvhNode {
    minimum: vec3<f32>,
    left_or_first: u32,
    maximum: vec3<f32>,
    right_or_count: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> ordered_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> query_points: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> output_projections: array<vec4<f32>>;
// Word 0 counts the uncertain queries; record i (words 1 + 5i ..) holds the
// query index, the bits of its unsigned `w` and of its point.
@group(0) @binding(5) var<storage, read_write> uncertain: array<atomic<u32>>;

override WINDING: u32 = 0u;

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & 0x80000000u) != 0u;
}

fn leaf_count(node: BvhNode) -> u32 {
    return node.right_or_count & 0x7fffffffu;
}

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

// One 32-thread workgroup per query shares the frontier of boxes the ray
// enters, testing up to 32 per step, so a ray's latency follows the tree
// depth instead of its node count. Order is irrelevant to the sums. On
// frontier overflow, lane 0 recounts serially; an uncertain crossing ends the
// traversal (the host decides that query).
const COOP_SIZE: u32 = 32u;
const COOP_CAPACITY: u32 = 512u;
var<workgroup> coop_nodes: array<u32, 512>;
var<workgroup> coop_count: u32;
var<workgroup> coop_push: atomic<u32>;
var<workgroup> coop_overflow: atomic<u32>;
var<workgroup> coop_uncertain: atomic<u32>;
var<workgroup> coop_crossings: atomic<u32>;
var<workgroup> coop_winding: atomic<i32>;

// (crossing count, winding number, uncertain).
struct Crossings {
    count: u32,
    winding: i32,
    uncertain: bool,
}

fn serial_crossings(q: vec3<f32>) -> Crossings {
    var result = Crossings(0u, 0, false);
    var stack: array<u32, 64>;
    stack[0] = 0u;
    var stack_size = 1u;
    loop {
        if stack_size == 0u || result.uncertain {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        if !box_meets_plus_x(q, node.minimum, node.maximum) {
            continue;
        }
        if is_leaf(node) {
            let first = node.left_or_first;
            for (var i = first; i < first + leaf_count(node); i += 1u) {
                let crossing = triangle_crossing(q, i);
                if crossing == EXACT_UNCERTAIN {
                    result.uncertain = true;
                } else if crossing != 0 {
                    result.count += 1u;
                    result.winding += crossing;
                }
            }
        } else {
            stack[stack_size] = node.left_or_first;
            stack[stack_size + 1u] = node.right_or_count;
            stack_size += 2u;
        }
    }
    return result;
}

fn record_uncertain(query_index: u32, projection: vec4<f32>, q: vec3<f32>) {
    let slot = atomicAdd(&uncertain[0], 1u);
    let capacity = (arrayLength(&uncertain) - 1u) / 5u;
    if slot < capacity {
        let at = 1u + slot * 5u;
        atomicStore(&uncertain[at], query_index);
        atomicStore(&uncertain[at + 1u], bitcast<u32>(projection.w));
        atomicStore(&uncertain[at + 2u], bitcast<u32>(q.x));
        atomicStore(&uncertain[at + 3u], bitcast<u32>(q.y));
        atomicStore(&uncertain[at + 4u], bitcast<u32>(q.z));
    }
}

@compute @workgroup_size(32)
fn exact_signs_coop(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let query_index = workgroup_id.x + workgroup_id.y * workgroups.x;
    if query_index >= arrayLength(&query_points) {
        return;
    }
    exact_zero = arrayLength(&ordered_triangles) >> 31u;
    let query = query_points[query_index];
    let q = query.xyz;
    let root = nodes[0];
    // `w != 0`: the host decides this query (subnormal-range coordinates);
    // so it does for EvenOdd when a tiny root bound could be flushed.
    let host_only = query.w != 0.0
        || (WINDING == 0u && (exact_tiny3(root.minimum) || exact_tiny3(root.maximum)));
    let in_root = all(q >= root.minimum) && all(q <= root.maximum);
    // EvenOdd: certainly outside off the closed root box.
    if WINDING == 0u && !in_root && !host_only {
        return;
    }
    if local == 0u {
        coop_nodes[0] = 0u;
        coop_count = select(1u, 0u, host_only);
        atomicStore(&coop_overflow, 0u);
        atomicStore(&coop_uncertain, select(0u, 1u, host_only));
        atomicStore(&coop_crossings, 0u);
        atomicStore(&coop_winding, 0);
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
            if box_meets_plus_x(q, node.minimum, node.maximum) {
                if is_leaf(node) {
                    var crossings = 0u;
                    var winding = 0;
                    let first = node.left_or_first;
                    for (var i = first; i < first + leaf_count(node); i += 1u) {
                        let crossing = triangle_crossing(q, i);
                        if crossing == EXACT_UNCERTAIN {
                            atomicStore(&coop_uncertain, 1u);
                        } else if crossing != 0 {
                            crossings += 1u;
                            winding += crossing;
                        }
                    }
                    if crossings != 0u {
                        atomicAdd(&coop_crossings, crossings);
                        atomicAdd(&coop_winding, winding);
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
    if local == 0u {
        var result = Crossings(
            atomicLoad(&coop_crossings),
            atomicLoad(&coop_winding),
            atomicLoad(&coop_uncertain) != 0u,
        );
        if !result.uncertain && atomicLoad(&coop_overflow) != 0u {
            result = serial_crossings(q);
        }
        let projection = output_projections[query_index];
        if result.uncertain {
            record_uncertain(query_index, projection, q);
            return;
        }
        var inside = (result.count & 1u) == 1u;
        if WINDING != 0u {
            // A zero distance stays +0 (the CPU NonZero map returns it
            // unsigned).
            inside = result.winding != 0 && projection.w > 0.0;
        }
        if inside {
            output_projections[query_index] = vec4<f32>(projection.xyz, -projection.w);
        }
    }
}
