// Conservative collision candidates between two triangle meshes. One thread
// per triangle of A (transformed into B's local frame) walks B's query BVH
// with its margin-expanded bounds and keeps a B triangle when no separating
// axis (both normals and the nine edge-edge cross products) separates the
// pair by more than `margin` plus a rigorous bound on every f32 error the
// kernel makes (`separation_margin`, `candidates`): the transform's
// evaluation, the host's transform bounds and the projections, all scaled by
// the coordinate magnitudes the GPU actually sees. So every pair the exact
// f64 CPU narrow phase can accept survives, also for UTM-style coordinates
// far from the origin; that exact test then runs on these candidates only,
// except for the pairs this kernel certifies as contacts (bit 31 of the A
// index, see `certify_contact`).
struct BvhNode {
    minimum: vec3<f32>,
    left_or_first: u32,
    maximum: vec3<f32>,
    right_or_count: u32,
}

struct Params {
    // B local from A local (column-major).
    b_from_a: mat4x4<f32>,
    margin: f32,
    capacity: u32,
    // 1 when bit 31 of an emitted A index may carry the contact certificate.
    certify: u32,
    // Max-norm bounds (B local units) between the exactly evaluated GPU
    // points and the CPU's configuration mapped into B's frame by the exact
    // inverse of its f64 transform: A's vertices through `b_from_a` (the
    // matrices' residual, host `gpu_collision_frame`), and B's vertices (the
    // CPU's f64 rounding of them). Large world translations are included.
    a_error: f32,
    b_error: f32,
    // Upper bound on |coordinate| over B's local vertices (exact f32
    // values, rounded up on the host).
    b_max: f32,
    resident: u32,
}

@group(0) @binding(0) var<storage, read> a_positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> a_triangles: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> b_positions: array<vec4<f32>>;
// Ordered by B's BVH; `w` is the source triangle.
@group(0) @binding(3) var<storage, read> b_triangles: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> b_nodes: array<BvhNode>;
@group(0) @binding(5) var<storage, read_write> pairs: array<vec2<u32>>;
struct CandidateCounts { total: atomic<u32>, overflow: atomic<u32> }
@group(0) @binding(6) var<storage, read_write> counts: CandidateCounts;
@group(0) @binding(7) var<uniform> params: Params;

fn is_leaf(node: BvhNode) -> bool {
    return (node.right_or_count & 0x80000000u) != 0u;
}

// Whether `axis` (any computed vector w, taken as exact) separates the
// CPU's configuration mapped into B's frame by more than the host margin.
// `margin` comes from `separation_margin`: with it, a computed gap above
// margin sqrt(fl(w . w)) proves that the exact projections of the mapped CPU
// points are separated by more than `params.margin` |w|_2 (proof there).
fn separates(axis: vec3<f32>, a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>,
             b0: vec3<f32>, b1: vec3<f32>, b2: vec3<f32>, margin: f32) -> bool {
    let length_squared = dot(axis, axis);
    // Tiny axes are never trusted; Inf/NaN (overflow) keep the pair.
    if !(length_squared > 1.0e-30) {
        return false;
    }
    let pa = vec3<f32>(dot(axis, a0), dot(axis, a1), dot(axis, a2));
    let pb = vec3<f32>(dot(axis, b0), dot(axis, b1), dot(axis, b2));
    let gap = max(min(min(pb.x, pb.y), pb.z) - max(max(pa.x, pa.y), pa.z),
                  min(min(pa.x, pa.y), pa.z) - max(max(pb.x, pb.y), pb.z));
    // NaN anywhere fails the comparison: the pair is kept.
    return gap > margin * sqrt(length_squared) + ERROR_FLOOR;
}

fn may_contact(a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>,
               b0: vec3<f32>, b1: vec3<f32>, b2: vec3<f32>, m: f32) -> bool {
    let ea = array<vec3<f32>, 3>(a1 - a0, a2 - a1, a0 - a2);
    let eb = array<vec3<f32>, 3>(b1 - b0, b2 - b1, b0 - b2);
    if separates(cross(ea[0], ea[1]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(eb[0], eb[1]), a0, a1, a2, b0, b1, b2, m) {
        return false;
    }
    if separates(cross(ea[0], eb[0]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[0], eb[1]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[0], eb[2]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[1], eb[0]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[1], eb[1]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[1], eb[2]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[2], eb[0]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[2], eb[1]), a0, a1, a2, b0, b1, b2, m)
        || separates(cross(ea[2], eb[2]), a0, a1, a2, b0, b1, b2, m) {
        return false;
    }
    return true;
}

// f32 unit roundoff (2^-24).
const UNIT_ROUNDOFF: f32 = 5.9604645e-8;
// Absolute floor of every error bound: covers subnormal flushing (D3D12)
// of any intermediate, which moves it by less than 2^-126 each.
const ERROR_FLOOR: f32 = 1.0e-30;

// Per-thread margin for `separates`. Let P be the GPU points and P* the
// CPU's configuration mapped into B's frame, |P - P*|_inf per point at most
// A's `delta` or B's `b_error` (their sum is `point_error`), and w the
// computed axis. Each computed projection fl(w . p) is within
// gamma_3 |w|_1 |p|_inf of w . p (any order, contraction or reassociation of
// a 3-term dot product), and w . p within |w|_1 |p - p*|_inf of w . p*. The
// computed gap g = fl(x - y) is within u |g| (1 + 2u) of x - y. With
// |p|_inf <= p_max for all six points, the exact gap of P* along w is
//   >= g (1 - 2u) - |w|_1 (2 gamma_3 p_max + point_error).
// |w|_1 <= sqrt(3) |w|_2 (1.7321 > sqrt 3), 6.01 u > 2 gamma_3, and
// sqrt(fl(w . w)) is within a few u of |w|_2; the factor 1.00001 covers
// those, the (1 - 2u) and this bound's own rounding. So a computed gap above
// margin sqrt(fl(w . w)) proves an exact gap above params.margin |w|_2. The
// subnormal floor in `separates` covers flushed products (< 2^-126 each).
fn separation_margin(point_error: f32, p_max: f32) -> f32 {
    return (params.margin + 1.7321 * (point_error + 6.01 * UNIT_ROUNDOFF * p_max)) * 1.00001;
}

// A lower bound on x - r (and, below, an upper bound on x + r) for r >= 0:
// fl(x - r) is within u |fl(x - r)| (1 + 2u) of x - r, so stepping 4 u of
// its magnitude further out (plus the subnormal floor) is on the safe side
// for any rounding or contraction.
fn lower_bound(x: vec3<f32>, r: f32) -> vec3<f32> {
    let y = x - vec3<f32>(r);
    return y - (abs(y) * (4.0 * UNIT_ROUNDOFF) + vec3<f32>(ERROR_FLOOR));
}

fn upper_bound(x: vec3<f32>, r: f32) -> vec3<f32> {
    let y = x + vec3<f32>(r);
    return y + (abs(y) * (4.0 * UNIT_ROUNDOFF) + vec3<f32>(ERROR_FLOOR));
}

// Sum of the six |Leibniz terms| of det(x, y, z) for absolute vectors.
fn permanent(x: vec3<f32>, y: vec3<f32>, z: vec3<f32>) -> f32 {
    return x.x * (y.y * z.z + y.z * z.y) + x.y * (y.z * z.x + y.x * z.z)
        + x.z * (y.x * z.y + y.y * z.x);
}

// A point and the bound on its distance (per component) from the CPU's
// point mapped into B's frame: f32 evaluation plus transform error for A's
// vertices, the CPU's f64 transform rounding for B's.
struct Point {
    p: vec3<f32>,
    error: f32,
}

// Whether the exact orientation of (p, q, r, s) = (q-p) . ((r-p) x (s-p))
// is certified: returns +1 or -1 when the computed value exceeds its error
// bound, 0 when undecided. The bound covers (a) each difference's error
// (both ends' point errors plus the subtraction's rounding, u d), through
// the permanent with that slack added, minus the plain permanent (every
// Leibniz term with a perturbed factor), and (b) the f32 evaluation of the
// determinant (at most 5 u of the permanent, any order or contraction) and
// of the bound itself; 24 u covers both. `floor` covers subnormal flushing.
fn orient_sign(p: Point, q: Point, r: Point, s: Point, ud: f32) -> f32 {
    let v1 = q.p - p.p;
    let v2 = r.p - p.p;
    let v3 = s.p - p.p;
    let det = dot(v1, cross(v2, v3));
    let w1 = abs(v1);
    let w2 = abs(v2);
    let w3 = abs(v3);
    let plain = permanent(w1, w2, w3);
    let widened = permanent(w1 + vec3<f32>(p.error + q.error + ud),
                            w2 + vec3<f32>(p.error + r.error + ud),
                            w3 + vec3<f32>(p.error + s.error + ud));
    let bound = 1.01 * (widened - plain) + 24.0 * UNIT_ROUNDOFF * widened + ERROR_FLOOR;
    // NaN or Inf anywhere fails both comparisons (or makes `bound` Inf).
    if !(bound < 1.0e38) {
        return 0.0;
    }
    if det > bound {
        return 1.0;
    }
    if det < -bound {
        return -1.0;
    }
    return 0.0;
}

fn straddles(d: vec3<f32>) -> bool {
    return any(d > vec3<f32>(0.0)) && any(d < vec3<f32>(0.0));
}

// Whether segment (s, e), whose ends lie strictly on opposite sides of the
// plane of y (signs `ds`, `de`), crosses that triangle's open interior:
// the three edge orientations share one certified strict sign.
fn crosses(s: Point, e: Point, ds: f32, de: f32,
           y0: Point, y1: Point, y2: Point, ud: f32) -> bool {
    if ds * de >= 0.0 {
        return false;
    }
    let v0 = orient_sign(s, e, y0, y1, ud);
    if v0 == 0.0 {
        return false;
    }
    return orient_sign(s, e, y1, y2, ud) == v0 && orient_sign(s, e, y2, y0, ud) == v0;
}

// One-sided certificate that the CPU's exact f64 `raw_triangle_contact`
// accepts the pair (benchmarks/reports/GPU_COLLISION_PAIRS_SCREEN.md, 2026-11-08):
// every orientation used is certified to its exact sign (`orient_sign`).
// Each triangle's vertices then strictly straddle the other's plane and one
// edge strictly crosses the other's open interior, so the CPU's first
// (feature-tolerance) pass takes its non-parallel branch and appends a
// crossing point. Any doubt (NaN, Inf, near-degenerate, touching, near an
// edge) returns false: undecided, and the CPU decides.
fn certify_contact(a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>,
                   b0: vec3<f32>, b1: vec3<f32>, b2: vec3<f32>, delta: f32) -> bool {
    let low = min(min(min(a0, a1), min(a2, b0)), min(b1, b2));
    let high = max(max(max(a0, a1), max(a2, b0)), max(b1, b2));
    let extent = high - low;
    // Rounding of any difference of these points (each component is at most
    // the computed extent, itself rounded by at most u).
    let ud = UNIT_ROUNDOFF * max(max(extent.x, extent.y), extent.z) * 1.0001 + ERROR_FLOOR;
    let pa0 = Point(a0, delta);
    let pa1 = Point(a1, delta);
    let pa2 = Point(a2, delta);
    let b_error = params.b_error * 1.0001 + ERROR_FLOOR;
    let pb0 = Point(b0, b_error);
    let pb1 = Point(b1, b_error);
    let pb2 = Point(b2, b_error);
    let da = vec3<f32>(orient_sign(pb0, pb1, pb2, pa0, ud), orient_sign(pb0, pb1, pb2, pa1, ud),
                       orient_sign(pb0, pb1, pb2, pa2, ud));
    if !straddles(da) {
        return false;
    }
    let db = vec3<f32>(orient_sign(pa0, pa1, pa2, pb0, ud), orient_sign(pa0, pa1, pa2, pb1, ud),
                       orient_sign(pa0, pa1, pa2, pb2, ud));
    if !straddles(db) {
        return false;
    }
    return crosses(pa0, pa1, da.x, da.y, pb0, pb1, pb2, ud)
        || crosses(pa1, pa2, da.y, da.z, pb0, pb1, pb2, ud)
        || crosses(pa2, pa0, da.z, da.x, pb0, pb1, pb2, ud)
        || crosses(pb0, pb1, db.x, db.y, pa0, pa1, pa2, ud)
        || crosses(pb1, pb2, db.y, db.z, pa0, pa1, pa2, ud)
        || crosses(pb2, pb0, db.z, db.x, pa0, pa1, pa2, ud);
}

@compute @workgroup_size(64)
fn candidates(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let triangle_a = (workgroup_id.x + workgroup_id.y * workgroups.x) * 64u + local;
    if triangle_a >= arrayLength(&a_triangles) {
        return;
    }
    let t = a_triangles[triangle_a];
    let m = params.b_from_a;
    let a0 = (m * vec4<f32>(a_positions[t.x].xyz, 1.0)).xyz;
    let a1 = (m * vec4<f32>(a_positions[t.y].xyz, 1.0)).xyz;
    let a2 = (m * vec4<f32>(a_positions[t.z].xyz, 1.0)).xyz;
    // Error bound of A's computed vertices against the CPU's mapped A: the
    // f32 evaluation of the 4-term products (at most 6 u of the absolute
    // terms; 8 u with slack) plus the host's transform bound `a_error`.
    let am = mat4x4<f32>(abs(m[0]), abs(m[1]), abs(m[2]), abs(m[3]));
    let pa = array<vec3<f32>, 3>(abs(a_positions[t.x].xyz), abs(a_positions[t.y].xyz),
                                 abs(a_positions[t.z].xyz));
    let sm = max((am * vec4<f32>(pa[0], 1.0)).xyz,
                 max((am * vec4<f32>(pa[1], 1.0)).xyz, (am * vec4<f32>(pa[2], 1.0)).xyz));
    let delta = (8.0 * UNIT_ROUNDOFF * max(max(sm.x, sm.y), sm.z) + params.a_error) * 1.0001
        + ERROR_FLOOR;
    // Every GPU point is within `point_error` (per component, summed over
    // both sides) of its mapped CPU point: A's `delta`, B's host `b_error`.
    let point_error = delta + params.b_error * 1.0001 + ERROR_FLOOR;
    // The axis-aligned box tests need no projection term: min/max and the
    // comparisons are exact, only the margin sum and the bounds round.
    let reach = (params.margin + point_error) * 1.00001;
    let low = lower_bound(min(a0, min(a1, a2)), reach);
    let high = upper_bound(max(a0, max(a1, a2)), reach);
    let a_abs = max(abs(a0), max(abs(a1), abs(a2)));
    let p_max = max(max(max(a_abs.x, a_abs.y), a_abs.z), params.b_max);
    let margin = separation_margin(point_error, p_max);
    var stack: array<u32, 64>;
    stack[0] = 0u;
    var stack_size = 1u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = b_nodes[stack[stack_size]];
        if any(node.minimum > high) || any(node.maximum < low) {
            continue;
        }
        if is_leaf(node) {
            let first = node.left_or_first;
            let end = first + (node.right_or_count & 0x7fffffffu);
            for (var i = first; i < end; i += 1u) {
                let tb = b_triangles[i];
                let b0 = b_positions[tb.x].xyz;
                let b1 = b_positions[tb.y].xyz;
                let b2 = b_positions[tb.z].xyz;
                if any(min(b0, min(b1, b2)) > high) || any(max(b0, max(b1, b2)) < low) {
                    continue;
                }
                if may_contact(a0, a1, a2, b0, b1, b2, margin) {
                    let slot = atomicAdd(&counts.total, 1u);
                    if slot == 0xffffffffu { atomicStore(&counts.overflow, 1u); }
                    if slot < params.capacity {
                        var flag = 0u;
                        if params.certify != 0u
                            && certify_contact(a0, a1, a2, b0, b1, b2, delta) {
                            flag = 0x80000000u;
                        }
                        // The resident refinement pass reads B in BVH order and restores
                        // its source triangle ID before sorting the final pairs.
                        pairs[slot] = vec2<u32>(triangle_a | flag, select(tb.w, i, params.resident != 0u));
                    }
                }
            }
            continue;
        }
        stack[stack_size] = node.left_or_first;
        stack[stack_size + 1u] = node.right_or_count;
        stack_size += 2u;
    }
}
