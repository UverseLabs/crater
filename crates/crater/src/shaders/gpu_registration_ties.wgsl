// Point-to-plane closest-triangle ties, decided as the CPU decides them
// (appended to `gpu_registration.wgsl` after `gpu_softf64.wgsl` for
// point-to-plane runs). The closest-point kernel picks the triangle with
// the smallest f32 squared distance; where several triangles share the
// closest vertex or edge their distances tie, and the choice falls to f32
// rounding or traversal order. The face normal, and so the sample's plane
// row, differs completely between those triangles. The CPU
// (`PreparedRegistrationSurface::closest`) keeps the smallest f64 squared
// distance of `closest_triangle_barycentric_f64`, then the lowest source
// triangle. Here the chosen triangle and every triangle sharing a vertex
// with it are measured in f32 with an error bound; where the f32 intervals
// cannot decide (and the tie is not a certified shared-vertex projection,
// which ties exactly in f64 too), the candidates are re-evaluated with that
// exact f64 arithmetic in software binary64 (`gpu_softf64.wgsl`), and the
// CPU's rule picks among them.
//
// The f64 arithmetic is a straight-line register program (assembled on the
// host, `gpu_registration.rs`, stored after the adjacency lists) run by a
// one-site interpreter, so each software f64 operation is compiled once:
// inlining the CPU routine operation by operation took a driver compiler
// minutes.

// Plane rows only. Words: 0 the offset of the triangle lists, 1 the
// program offset, 8..=V + 8 the per-vertex list offsets, then the
// BVH-ordered triangle lists and the program: the ends of its
// TIES_SEGMENTS segments (each begins where the previous ends), then the
// words (op | dst << 8 | a << 16 | b << 24).
@group(0) @binding(15) var<storage, read> adjacency: array<u32>;

const TIES_HEADER: u32 = 8u;
// Register file. Keep in sync with `ties_program` in gpu_registration.rs.
const TIES_REGISTERS: u32 = 96u;
const RT_ZERO: u32 = 0u;
const RT_ONE: u32 = 1u;
const RT_A: u32 = 2u;
const RT_B: u32 = 5u;
const RT_C: u32 = 8u;
const RT_P: u32 = 11u;
const RT_NN: u32 = 32u;
const RT_D1: u32 = 33u;
const RT_D2: u32 = 34u;
const RT_D3: u32 = 35u;
const RT_D4: u32 = 36u;
const RT_D5: u32 = 37u;
const RT_D6: u32 = 38u;
const RT_VC: u32 = 39u;
const RT_VB: u32 = 40u;
const RT_VA: u32 = 41u;
const RT_E43: u32 = 42u;
const RT_E56: u32 = 43u;
const RT_T_AB: u32 = 44u;
const RT_T_AC: u32 = 45u;
const RT_T_BC: u32 = 46u;
const RT_SECOND: u32 = 48u;
const RT_THIRD: u32 = 49u;
const RT_FIRST: u32 = 50u;
const RT_OMT_AB: u32 = 51u;
const RT_OMT_AC: u32 = 52u;
const RT_OMT_BC: u32 = 53u;
const RT_DENOMINATOR: u32 = 54u;
const RT_W: u32 = 59u;
const RT_DISTANCE: u32 = 68u;
const RT_SA: u32 = 69u;
const RT_SB: u32 = 72u;
const RT_WA: u32 = 75u;
const RT_WB: u32 = 78u;
const RT_SDEN: u32 = 87u;
const RT_ST: u32 = 89u;
const RT_DA: u32 = 90u;
const RT_DB: u32 = 91u;
const RT_DC: u32 = 92u;
// Segments (A starts at 0): A the non-degenerate barycentric quantities, C
// the closest point's squared distance from the weights RT_W, B1 a
// segment's parameter, B2 its weights, D the corner distances; then the
// whole squared distance of each certified region: edges ab, ac and bc,
// the face, and a vertex loaded as a.
const SEGMENT_A: u32 = 0u;
const SEGMENT_C: u32 = 1u;
const SEGMENT_B1: u32 = 2u;
const SEGMENT_B2: u32 = 3u;
const SEGMENT_D: u32 = 4u;
const SEGMENT_EDGE_AB: u32 = 5u;
const SEGMENT_VERTEX: u32 = 9u;
const TIES_SEGMENTS: u32 = 10u;

const F64_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const F64_ONE: vec2<u32> = vec2<u32>(0x3ff00000u, 0u);

fn f64_is_zero(a: vec2<u32>) -> bool {
    return ((a.x & 0x7fffffffu) | a.y) == 0u;
}

// a < b for finite values (signed zeros equal).
fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let a_zero = f64_is_zero(a);
    let b_zero = f64_is_zero(b);
    if a_zero && b_zero {
        return false;
    }
    let a_negative = (a.x >> 31u) != 0u && !a_zero;
    let b_negative = (b.x >> 31u) != 0u && !b_zero;
    if a_negative != b_negative {
        return a_negative;
    }
    let a_magnitude = vec2<u32>(a.x & 0x7fffffffu, a.y);
    let b_magnitude = vec2<u32>(b.x & 0x7fffffffu, b.y);
    if a_negative {
        return u64_lt(b_magnitude, a_magnitude);
    }
    return u64_lt(a_magnitude, b_magnitude);
}

fn f64_le(a: vec2<u32>, b: vec2<u32>) -> bool {
    return !f64_lt(b, a);
}

fn f64_is_finite(a: vec2<u32>) -> bool {
    return (a.x & 0x7ff00000u) != 0x7ff00000u;
}

// The one site of every software f64 operation: 0 add, 1 sub, 2 mul, 3 div
// (a zero divisor gives zero: such quotients are never used).
fn ties_alu(op: u32, a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    var result = F64_ZERO;
    if op == 3u {
        if !f64_is_zero(b) {
            result = f64_div(a, b);
        }
    } else if op == 2u {
        result = f64_mul_fast(a, b);
    } else {
        result = f64_add_fast(a, select(b, f64_neg(b), op == 1u));
    }
    return result;
}

fn ties_load(r: ptr<function, array<vec2<u32>, TIES_REGISTERS>>, base: u32, p: vec3<f32>) {
    (*r)[base] = f64_from_f32_bits(bitcast<u32>(p.x));
    (*r)[base + 1u] = f64_from_f32_bits(bitcast<u32>(p.y));
    (*r)[base + 2u] = f64_from_f32_bits(bitcast<u32>(p.z));
}

fn ties_copy3(r: ptr<function, array<vec2<u32>, TIES_REGISTERS>>, to: u32, source: u32) {
    for (var k = 0u; k < 3u; k += 1u) {
        (*r)[to + k] = (*r)[source + k];
    }
}

// Weights (w0, w1, w2) from registers (RT_ZERO / RT_ONE for constants).
fn ties_weights(r: ptr<function, array<vec2<u32>, TIES_REGISTERS>>, w0: u32, w1: u32, w2: u32) {
    (*r)[RT_W] = (*r)[w0];
    (*r)[RT_W + 1u] = (*r)[w1];
    (*r)[RT_W + 2u] = (*r)[w2];
}

// The unit weight of corner k into `base`.
fn ties_vertex(r: ptr<function, array<vec2<u32>, TIES_REGISTERS>>, base: u32, k: u32) {
    for (var axis = 0u; axis < 3u; axis += 1u) {
        (*r)[base + axis] = select(F64_ZERO, F64_ONE, axis == k);
    }
}

// The CPU's `closest_triangle_barycentric_f64` region choice from segment
// A's quantities: the weight registers, or false for the corner-distance
// fallback (zero or non-finite denominator).
fn ties_region(r: ptr<function, array<vec2<u32>, TIES_REGISTERS>>) -> bool {
    let d1 = (*r)[RT_D1];
    let d2 = (*r)[RT_D2];
    let d3 = (*r)[RT_D3];
    let d4 = (*r)[RT_D4];
    let d5 = (*r)[RT_D5];
    let d6 = (*r)[RT_D6];
    if f64_le(d1, F64_ZERO) && f64_le(d2, F64_ZERO) {
        ties_weights(r, RT_ONE, RT_ZERO, RT_ZERO);
        return true;
    }
    if f64_le(F64_ZERO, d3) && f64_le(d4, d3) {
        ties_weights(r, RT_ZERO, RT_ONE, RT_ZERO);
        return true;
    }
    if f64_le((*r)[RT_VC], F64_ZERO) && f64_le(F64_ZERO, d1) && f64_le(d3, F64_ZERO) {
        ties_weights(r, RT_OMT_AB, RT_T_AB, RT_ZERO);
        return true;
    }
    if f64_le(F64_ZERO, d6) && f64_le(d5, d6) {
        ties_weights(r, RT_ZERO, RT_ZERO, RT_ONE);
        return true;
    }
    if f64_le((*r)[RT_VB], F64_ZERO) && f64_le(F64_ZERO, d2) && f64_le(d6, F64_ZERO) {
        ties_weights(r, RT_OMT_AC, RT_ZERO, RT_T_AC);
        return true;
    }
    let e43 = (*r)[RT_E43];
    let e56 = (*r)[RT_E56];
    if f64_le((*r)[RT_VA], F64_ZERO) && f64_le(F64_ZERO, e43) && f64_le(F64_ZERO, e56) {
        ties_weights(r, RT_ZERO, RT_OMT_BC, RT_T_BC);
        return true;
    }
    let denominator = (*r)[RT_DENOMINATOR];
    if f64_is_zero(denominator) || !f64_is_finite(denominator) {
        return false;
    }
    ties_weights(r, RT_FIRST, RT_SECOND, RT_THIRD);
    return true;
}

// Stages of `cpu_triangle_distance`.
const STAGE_A: u32 = 0u;
const STAGE_D: u32 = 1u;
const STAGE_C: u32 = 2u;
// Degenerate facets: per edge k, B1 (4 + k), B2 (7 + k), C (10 + k).
const STAGE_EDGE_B1: u32 = 4u;
const STAGE_EDGE_B2: u32 = 7u;
const STAGE_EDGE_C: u32 = 10u;
const STAGE_DONE: u32 = 13u;
// A certified region's whole segment (REGION_ codes below).
const STAGE_REGION: u32 = 14u;

// Sets segment endpoints and weights of the degenerate facet's edge k:
// (a, b), (b, c), (c, a), as `closest_triangle_barycentric_f64` orders
// them.
fn ties_edge(r: ptr<function, array<vec2<u32>, TIES_REGISTERS>>, k: u32) {
    let first = select(select(RT_C, RT_B, k == 1u), RT_A, k == 0u);
    let second = select(select(RT_A, RT_C, k == 1u), RT_B, k == 0u);
    ties_copy3(r, RT_SA, first);
    ties_copy3(r, RT_SB, second);
    ties_vertex(r, RT_WA, k);
    ties_vertex(r, RT_WB, (k + 1u) % 3u);
}

// The CPU's f64 squared distance from the loaded RT_P to triangle
// `ordered`, whose region `certified_region` gave (REGION_UNKNOWN: the
// CPU's whole routine).
fn cpu_triangle_distance(r: ptr<function, array<vec2<u32>, TIES_REGISTERS>>, ordered: u32,
                         region: u32) -> vec2<u32> {
    let t = mesh_triangles[ordered];
    // A vertex region loads its corner as a.
    let first = select(select(t.x, t.y, region == REGION_B), t.z, region == REGION_C);
    ties_load(r, RT_A, mesh_positions[first].xyz);
    ties_load(r, RT_B, mesh_positions[t.y].xyz);
    ties_load(r, RT_C, mesh_positions[t.z].xyz);
    let table = adjacency[1u];
    let program = table + TIES_SEGMENTS;
    var stage = select(STAGE_A, STAGE_REGION, region != REGION_UNKNOWN);
    var best = F64_ZERO;
    loop {
        if stage == STAGE_DONE {
            break;
        }
        var segment = SEGMENT_A;
        if stage == STAGE_REGION {
            segment = select(SEGMENT_EDGE_AB + region - REGION_EDGE_AB, SEGMENT_VERTEX, region < REGION_EDGE_AB);
        } else if stage == STAGE_D {
            segment = SEGMENT_D;
        } else if stage == STAGE_C || stage >= STAGE_EDGE_C {
            segment = SEGMENT_C;
        } else if stage >= STAGE_EDGE_B2 {
            segment = SEGMENT_B2;
        } else if stage >= STAGE_EDGE_B1 {
            segment = SEGMENT_B1;
        }
        let begin = select(adjacency[table + segment - 1u], 0u, segment == SEGMENT_A);
        let end = adjacency[table + segment];
        for (var pc = begin; pc < end; pc += 1u) {
            let word = adjacency[program + pc];
            (*r)[(word >> 8u) & 0xffu] =
                ties_alu(word & 0xffu, (*r)[(word >> 16u) & 0xffu], (*r)[word >> 24u]);
        }
        if stage == STAGE_REGION {
            best = (*r)[RT_DISTANCE];
            stage = STAGE_DONE;
        } else if stage == STAGE_A {
            if f64_is_zero((*r)[RT_NN]) {
                ties_edge(r, 0u);
                stage = STAGE_EDGE_B1;
            } else if ties_region(r) {
                stage = STAGE_C;
            } else {
                stage = STAGE_D;
            }
        } else if stage == STAGE_D {
            let da = (*r)[RT_DA];
            let db = (*r)[RT_DB];
            let dc = (*r)[RT_DC];
            if f64_le(da, db) && f64_le(da, dc) {
                ties_vertex(r, RT_W, 0u);
            } else if f64_le(db, dc) {
                ties_vertex(r, RT_W, 1u);
            } else {
                ties_vertex(r, RT_W, 2u);
            }
            stage = STAGE_C;
        } else if stage == STAGE_C {
            best = (*r)[RT_DISTANCE];
            stage = STAGE_DONE;
        } else if stage < STAGE_EDGE_B2 {
            // `closest_segment_barycentric_f64`: a zero-length segment keeps
            // its first weight; otherwise t clamped to [0, 1].
            let k = stage - STAGE_EDGE_B1;
            if f64_is_zero((*r)[RT_SDEN]) {
                ties_copy3(r, RT_W, RT_WA);
                stage = STAGE_EDGE_C + k;
            } else {
                var t = (*r)[RT_ST];
                if f64_lt(t, F64_ZERO) {
                    t = F64_ZERO;
                }
                if f64_lt(F64_ONE, t) {
                    t = F64_ONE;
                }
                (*r)[RT_ST] = t;
                stage = STAGE_EDGE_B2 + k;
            }
        } else if stage < STAGE_EDGE_C {
            stage = STAGE_EDGE_C + (stage - STAGE_EDGE_B2);
        } else {
            // The first edge, then each strictly closer one.
            let k = stage - STAGE_EDGE_C;
            let distance = (*r)[RT_DISTANCE];
            if k == 0u || f64_lt(distance, best) {
                best = distance;
            }
            if k == 2u {
                stage = STAGE_DONE;
            } else {
                ties_edge(r, k + 1u);
                stage = STAGE_EDGE_B1 + k + 1u;
            }
        }
    }
    return best;
}

// ---- Prefilter: f32 distances with error bounds -------------------------
//
// Only triangles whose distance interval reaches the smallest upper bound
// can be the CPU's choice. One such triangle is the CPU's choice outright.
// Several that are all certified to project q onto the same mesh vertex tie
// exactly in the CPU's f64 arithmetic too (each returns that vertex's unit
// weight, so the CPU's point is the vertex itself), and the lowest source
// triangle among them is the CPU's choice. Only the rest replay the CPU's
// f64 arithmetic in the interpreter.

const NO_VERTEX: u32 = 0xffffffffu;

// Tri-state sign tests on a value x whose f32 evaluation errs by less than
// e from both the exact value and the CPU's f64 evaluation (e = 0: exact):
// 1 certainly true, 0 certainly false, 2 too close to call.
fn tie_le0(x: f32, e: f32) -> u32 {
    if e == 0.0 {
        return select(0u, 1u, x <= 0.0);
    }
    if x <= -e {
        return 1u;
    }
    return select(2u, 0u, x > e);
}

fn tie_ge0(x: f32, e: f32) -> u32 {
    return tie_le0(-x, e);
}

fn tie_and(a: u32, b: u32) -> u32 {
    if a == 0u || b == 0u {
        return 0u;
    }
    return select(2u, 1u, a == 1u && b == 1u);
}

// (x · y, bound): opaque products and sums in the CPU's order, and 2^-20
// Σ|x_i y_i|, which covers the inputs' own rounding (each an f32 difference
// of f32 coordinates), the products, the sums and the CPU's f64 rounding
// with room to spare. A nonzero sum below 2^-100 (subnormal products, which
// D3D flushes) gives an infinite bound.
fn tie_dot(x: vec3<f32>, y: vec3<f32>) -> vec2<f32> {
    let value = (opaque(x.x * y.x) + opaque(x.y * y.y)) + opaque(x.z * y.z);
    let size = dot(abs(x), abs(y));
    let tiny = size != 0.0 && size < 7.888609052210118e-31;
    return vec2<f32>(value, select(size * 9.5367431640625e-7, F32_MAXIMUM, tiny));
}

// a - b with the subtraction's own rounding added to the bound.
fn tie_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let value = opaque(a.x - b.x);
    return vec2<f32>(value, a.y + b.y + abs(value) * 1.1920928955078125e-7);
}

// Regions of `closest_triangle_barycentric_f64` (`certified_region`).
const REGION_A: u32 = 0u;
const REGION_B: u32 = 1u;
const REGION_C: u32 = 2u;
const REGION_EDGE_AB: u32 = 3u;
const REGION_EDGE_AC: u32 = 4u;
const REGION_EDGE_BC: u32 = 5u;
const REGION_FACE: u32 = 6u;
const REGION_UNKNOWN: u32 = 7u;

// a b - c d and its bound from the factors' (value, bound) pairs.
fn tie_minor(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, d: vec2<f32>) -> vec2<f32> {
    let ab = opaque(a.x * b.x);
    let cd = opaque(c.x * d.x);
    let value = opaque(ab - cd);
    let bound = (abs(a.x) + a.y) * b.y + abs(b.x) * a.y
        + (abs(c.x) + c.y) * d.y + abs(d.x) * c.y
        + (abs(ab) + abs(cd)) * 4.76837158203125e-7;
    return vec2<f32>(value, bound);
}

// The region `closest_triangle_barycentric_f64` certainly returns for q:
// its tests in its order (corner a, corner b, edge ab, corner c, edge ac,
// edge bc, then the face with a nonzero denominator), each certainly false
// until one is certainly true; REGION_UNKNOWN when a test is too close to
// call or for a zero-area facet.
fn certified_region(q: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, cross: vec3<f32>) -> u32 {
    if all(cross == vec3<f32>(0.0)) {
        return REGION_UNKNOWN;
    }
    let ab = exact_difference(b, a);
    let ac = exact_difference(c, a);
    let ap = exact_difference(q, a);
    let d1 = tie_dot(ab, ap);
    let d2 = tie_dot(ac, ap);
    let in_a = tie_and(tie_le0(d1.x, d1.y), tie_le0(d2.x, d2.y));
    if in_a != 0u {
        return select(REGION_UNKNOWN, REGION_A, in_a == 1u);
    }
    let bp = exact_difference(q, b);
    let d3 = tie_dot(ab, bp);
    let d4 = tie_dot(ac, bp);
    let d43 = tie_sub(d4, d3);
    let in_b = tie_and(tie_ge0(d3.x, d3.y), tie_le0(d43.x, d43.y));
    if in_b != 0u {
        return select(REGION_UNKNOWN, REGION_B, in_b == 1u);
    }
    let vc = tie_minor(d1, d4, d3, d2);
    let on_ab = tie_and(tie_and(tie_le0(vc.x, vc.y), tie_ge0(d1.x, d1.y)), tie_le0(d3.x, d3.y));
    if on_ab != 0u {
        return select(REGION_UNKNOWN, REGION_EDGE_AB, on_ab == 1u);
    }
    let cp = exact_difference(q, c);
    let d5 = tie_dot(ab, cp);
    let d6 = tie_dot(ac, cp);
    let d56 = tie_sub(d5, d6);
    let in_c = tie_and(tie_ge0(d6.x, d6.y), tie_le0(d56.x, d56.y));
    if in_c != 0u {
        return select(REGION_UNKNOWN, REGION_C, in_c == 1u);
    }
    let vb = tie_minor(d5, d2, d1, d6);
    let on_ac = tie_and(tie_and(tie_le0(vb.x, vb.y), tie_ge0(d2.x, d2.y)), tie_le0(d6.x, d6.y));
    if on_ac != 0u {
        return select(REGION_UNKNOWN, REGION_EDGE_AC, on_ac == 1u);
    }
    let va = tie_minor(d3, d6, d5, d4);
    let on_bc = tie_and(tie_and(tie_le0(va.x, va.y), tie_ge0(d43.x, d43.y)), tie_ge0(d56.x, d56.y));
    if on_bc != 0u {
        return select(REGION_UNKNOWN, REGION_EDGE_BC, on_bc == 1u);
    }
    // (va + vb) + vc: the two sums' rounding added to the bound.
    let denominator = opaque(opaque(va.x + vb.x) + vc.x);
    let denominator_bound = va.y + vb.y + vc.y + (abs(va.x) + abs(vb.x) + abs(vc.x)) * 4.76837158203125e-7;
    return select(REGION_UNKNOWN, REGION_FACE, abs(denominator) > denominator_bound);
}

struct TieMeasure {
    distance: f32,
    bound: f32,
    // The mesh vertex q certainly projects onto, or NO_VERTEX.
    vertex: u32,
    // The CPU's region (`certified_region`).
    region: u32,
}

// (f32 squared distance from q to the triangle (a0, b0, c0), its error
// bound) for any triangle that is not a zero-area facet (`cross` its
// nonzero cross product or an f32 estimate of it, used only for the
// zero-area test), and `slender` 0 (no), 1 (yes) or 2 (unknown: both
// bounds). The coordinates of q - x from the barycentric weights err by
// less than 2^-18 (|q - a| + |b - a| |w1| + |c - a| |w2|): the
// differences, products and weights each within a few ulps; slender
// triangles, whose weights can cancel, take the coordinates' 2^-12. The
// distance does not depend on the corners' labels, so the corner nearest q
// is labelled a: near a vertex, q - a and the weighted edges are then as
// small as q's distance to it, and so is the bound (with a far corner as a,
// the bound scales with the edge lengths, and the intervals of every
// triangle around the vertex overlap).
fn tie_face_measure(q: vec3<f32>, a0: vec3<f32>, b0: vec3<f32>, c0: vec3<f32>, cross: vec3<f32>,
                    slender: u32) -> vec2<f32> {
    // Cyclic relabeling keeps the orientation, so `cross` stands.
    let qa0 = exact_difference(q, a0);
    let qb0 = exact_difference(q, b0);
    let qc0 = exact_difference(q, c0);
    let la = dot(qa0, qa0);
    let lb = dot(qb0, qb0);
    let lc = dot(qc0, qc0);
    // Only a triangle whose every corner is wide (sine beyond 2^-8, with
    // 2^-8 room for `cross`'s rounding) is relabeled: there the CPU's f64
    // result and the f32 one from any labels both lie near the true
    // distance. A slender corner makes the CPU's weights cancel, and only
    // the CPU's own labels follow its arithmetic.
    let lab = dot(exact_difference(b0, a0), exact_difference(b0, a0));
    let lbc = dot(exact_difference(c0, b0), exact_difference(c0, b0));
    let lca = dot(exact_difference(a0, c0), exact_difference(a0, c0));
    let widest = max(max(lab * lca, lab * lbc), lbc * lca);
    let wide = widest * 1.00390625 < 65536.0 * dot(cross, cross);
    var a = a0;
    var b = b0;
    var c = c0;
    var thin_kind = slender;
    if wide {
        thin_kind = 0u;
    }
    if wide && lb < la && lb <= lc {
        a = b0;
        b = c0;
        c = a0;
    } else if wide && lc < la && lc < lb {
        a = c0;
        b = a0;
        c = b0;
    }
    let w = plane_barycentric(q, a, b, c, cross);
    let ab = exact_difference(b, a);
    let ac = exact_difference(c, a);
    let qa = exact_difference(q, a);
    let d = qa - (ab * w.y + ac * w.z);
    let distance = (opaque(d.x * d.x) + opaque(d.y * d.y)) + opaque(d.z * d.z);
    let ab_size = max(max(abs(ab.x), abs(ab.y)), abs(ab.z));
    let ac_size = max(max(abs(ac.x), abs(ac.y)), abs(ac.z));
    let qa_size = max(max(abs(qa.x), abs(qa.y)), abs(qa.z));
    let q_size = max(max(abs(q.x), abs(q.y)), abs(q.z));
    let regular = (qa_size + ab_size * abs(w.y) + ac_size * abs(w.z)) * 3.814697265625e-6;
    let thin = q_size * 2.44140625e-4;
    var delta = select(regular, thin, thin_kind == 1u);
    if thin_kind == 2u {
        delta = max(regular, thin);
    }
    // |(|d| + ε)² - |d|²| ≤ 2 |d| ε + ε² with ε = √3 δ (2 δ for room).
    let spread = 2.0 * delta;
    let bound = (2.0 * sqrt(distance) + spread) * spread * 1.0009765625 + 1.0e-37;
    return vec2<f32>(distance, bound);
}

// Slender: |ab|² |ac|² beyond 2^16 |ab × ac|² (`cross` exact up to f32
// rounding of the double-f32 sum).
fn tie_slender(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, cross: vec3<f32>) -> u32 {
    let ab = exact_difference(b, a);
    let ac = exact_difference(c, a);
    return select(0u, 1u, dot(ab, ab) * dot(ac, ac) > 65536.0 * dot(cross, cross));
}

// The cheap first measure of every candidate: an f32 cross product with an
// error bound instead of the exact one, no vertex-region certificate. A
// cross that might be zero, which the CPU's segment rule would take, gives
// the unbounded interval (0, ∞): such a candidate always reaches, and the
// exact measure decides it. The slender test is skipped (both bounds) when
// the estimate is within 2^-8 of its threshold.
fn tie_cheap_measure(q: vec3<f32>, ordered: u32) -> vec2<f32> {
    let t = mesh_triangles[ordered];
    let a = mesh_positions[t.x].xyz;
    let b = mesh_positions[t.y].xyz;
    let c = mesh_positions[t.z].xyz;
    let ab = exact_difference(b, a);
    let ac = exact_difference(c, a);
    let p1 = vec3<f32>(opaque(ab.y * ac.z), opaque(ab.z * ac.x), opaque(ab.x * ac.y));
    let p2 = vec3<f32>(opaque(ab.z * ac.y), opaque(ab.x * ac.z), opaque(ab.y * ac.x));
    let cross = p1 - p2;
    // Each difference, product and the subtraction round once: within
    // 4 ulps of the sum of the products' magnitudes (2^-20 for room).
    let error = (abs(p1) + abs(p2)) * 9.5367431640625e-7;
    if all(abs(cross) <= error) {
        return vec2<f32>(0.0, F32_MAXIMUM);
    }
    let lhs = dot(ab, ab) * dot(ac, ac);
    let rhs = 65536.0 * dot(cross, cross);
    var slender = 2u;
    if lhs > rhs * 1.00390625 {
        slender = 1u;
    } else if lhs * 1.00390625 < rhs {
        slender = 0u;
    }
    return tie_face_measure(q, a, b, c, cross, slender);
}

// The exact measure: zero-area facets by the exact cross product (the
// CPU's segment rule), and a certified vertex projection measured as
// |q - v|² directly (one rounding per coordinate).
fn tie_measure(q: vec3<f32>, ordered: u32) -> TieMeasure {
    let t = mesh_triangles[ordered];
    let a = mesh_positions[t.x].xyz;
    let b = mesh_positions[t.y].xyz;
    let c = mesh_positions[t.z].xyz;
    let cross = plane_cross(a, b, c);
    let region = certified_region(q, a, b, c, cross);
    if region <= REGION_C {
        let vertex = select(select(t.x, t.y, region == REGION_B), t.z, region == REGION_C);
        let v = select(select(a, b, region == REGION_B), c, region == REGION_C);
        let d = exact_difference(q, v);
        let distance = (opaque(d.x * d.x) + opaque(d.y * d.y)) + opaque(d.z * d.z);
        return TieMeasure(distance, distance * 9.5367431640625e-7, vertex, region);
    }
    let m = tie_face_measure(q, a, b, c, cross, tie_slender(a, b, c, cross));
    return TieMeasure(m.x, m.y, NO_VERTEX, region);
}
// The BVH-ordered triangle the CPU projects each sample onto, among the
// closest-point kernel's choice and the triangles sharing a vertex with it,
// with TIE_LANES threads per sample (`plane_normals`: TIE_SLOTS samples per
// workgroup). A sample's candidates are its visits: the chosen triangle's
// corners' lists (each triangle once: the chosen triangle and those holding
// an earlier list's corner are skipped), then the chosen triangle itself.
// Each sample's lanes take its visits, unless one sample of the workgroup
// has more than TIE_FLAT_VISITS: then the sweeps spread all the workgroup's
// visits over its 256 threads, so a high-valence vertex (a pole's fan)
// does not hold up its sample's lanes. `tie_cheap_measure`,
// `tie_measure` and the f64 replay each have a single call site: FXC
// inlines every call, and its compile time grows with each copy.
//
// Sweep 0: the smallest upper bound (the ceiling) of the cheap measures
// and the chosen triangle's exact one. Sweep 1: the triangles whose cheap
// and then exact lower bounds reach it: how many, the lowest source among
// them, and the lowest and highest certified vertex (NO_VERTEX for an
// uncertified one), so whether they all project onto one certified vertex.
// One reaching triangle, or all onto one vertex, decide (the lowest
// source). Otherwise the CPU's f64 rule runs over the replay set: triangles
// certified onto one vertex v tie exactly in the CPU's f64 arithmetic (each
// returns v's unit weight, so the CPU's point is v), so of those onto the
// lowest certified vertex only the lowest source is replayed, and of those
// onto another vertex only each lane's lowest source; every other reaching
// triangle is replayed. Each lane stashes its reaching triangles
// (TIE_LANE_STASH, one entry per certified vertex) and each sample's replay
// set has TIE_REPLAY_SET entries; an overflow of either replays every
// visit. The lanes replay a sample's set in parallel and keep the smallest
// (f64 distance, source) by three workgroup minima (the distance's high
// and low words, then the source; a distance is non-negative, so its bits
// order as the values).
const TIE_LANES: u32 = 8u;
const TIE_SLOTS: u32 = 32u;
const TIE_LANE_STASH: u32 = 8u;
const TIE_REPLAY_SET: u32 = 16u;

var<workgroup> tie_ceiling: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_count: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_low_source: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_low_vertex: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_high_vertex: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_overflow: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_representative: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_replay_count: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_replay: array<u32, 512>;
var<workgroup> tie_key_high: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_key_low: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_key_source: array<atomic<u32>, TIE_SLOTS>;
var<workgroup> tie_result: array<u32, TIE_SLOTS>;
// Each slot's sample (query, chosen triangle, its corners, the corners'
// list starts and lengths) and the prefix sums of the slots' visits (for
// the sweeps over all the workgroup's visits).
var<workgroup> tie_query: array<vec4<f32>, TIE_SLOTS>;
var<workgroup> tie_corners: array<vec4<u32>, TIE_SLOTS>;
var<workgroup> tie_starts: array<vec4<u32>, TIE_SLOTS>;
var<workgroup> tie_counts: array<vec4<u32>, TIE_SLOTS>;
var<workgroup> tie_first: array<u32, 33>;
// The most visits of one sample in the workgroup.
var<workgroup> tie_widest: u32;
// Above this many visits of one sample, the sweeps spread the workgroup's
// visits over all its threads; otherwise each sample's lanes take its own
// (no slot search per visit).
const TIE_FLAT_VISITS: u32 = 256u;

// A sample's candidate lists: the chosen triangle's corners' list starts
// and lengths.
struct TieLists {
    starts: vec3<u32>,
    counts: vec3<u32>,
}

fn tie_lists(corners: vec4<u32>) -> TieLists {
    let starts = vec3<u32>(adjacency[TIES_HEADER + corners.x], adjacency[TIES_HEADER + corners.y],
                           adjacency[TIES_HEADER + corners.z]);
    let ends = vec3<u32>(adjacency[TIES_HEADER + 1u + corners.x], adjacency[TIES_HEADER + 1u + corners.y],
                         adjacency[TIES_HEADER + 1u + corners.z]);
    return TieLists(starts, ends - starts);
}

fn tie_visits(lists: TieLists) -> u32 {
    return lists.counts.x + lists.counts.y + lists.counts.z + 1u;
}

// Visit v's triangle (the chosen one last), and whether it is a first visit.
fn tie_visit(lists: TieLists, corners: vec4<u32>, chosen: u32, v: u32) -> vec2<u32> {
    let base = adjacency[0];
    var at = v;
    if at < lists.counts.x {
        let candidate = adjacency[base + lists.starts.x + at];
        return vec2<u32>(candidate, select(1u, 0u, candidate == chosen));
    }
    at -= lists.counts.x;
    if at < lists.counts.y {
        let candidate = adjacency[base + lists.starts.y + at];
        let t = mesh_triangles[candidate].xyz;
        let seen = candidate == chosen || any(t == vec3<u32>(corners.x));
        return vec2<u32>(candidate, select(1u, 0u, seen));
    }
    at -= lists.counts.y;
    if at < lists.counts.z {
        let candidate = adjacency[base + lists.starts.z + at];
        let t = mesh_triangles[candidate].xyz;
        let seen = candidate == chosen || any(t == vec3<u32>(corners.x)) || any(t == vec3<u32>(corners.y));
        return vec2<u32>(candidate, select(1u, 0u, seen));
    }
    return vec2<u32>(chosen, 1u);
}

// Slot `slot`'s candidate lists from the workgroup arrays.
fn tie_sample_lists(slot: u32) -> TieLists {
    return TieLists(tie_starts[slot].xyz, tie_counts[slot].xyz);
}

// The slot holding the workgroup's visit `g` (the last slot whose first
// visit is at most g; an empty slot's successor starts where it does).
fn tie_slot_of(g: u32) -> u32 {
    var low = 0u;
    var high = TIE_SLOTS - 1u;
    for (var step = 0u; step < 5u; step += 1u) {
        let middle = (low + high + 1u) / 2u;
        if tie_first[middle] <= g {
            low = middle;
        } else {
            high = middle - 1u;
        }
    }
    return low;
}

// A sweep's visits for thread t (slot `slot`, lane `lane`): the first, the
// end and the stride, over the sample's own visits or, when `flat`, over
// the workgroup's.
fn tie_sweep_range(t: u32, slot: u32, lane: u32, flat: bool) -> vec3<u32> {
    if flat {
        return vec3<u32>(t, tie_first[TIE_SLOTS], TIE_SLOTS * TIE_LANES);
    }
    return vec3<u32>(lane, tie_counts[slot].w, TIE_LANES);
}

// The slot and visit index of sweep position g.
fn tie_sweep_visit(g: u32, slot: u32, flat: bool) -> vec2<u32> {
    if flat {
        let s = tie_slot_of(g);
        return vec2<u32>(s, g - tie_first[s]);
    }
    return vec2<u32>(slot, g);
}

// Sweep 0 of `cpu_closest_triangle_lanes`: the cheap upper bounds into
// each sample's ceiling, and the exact one of the chosen triangle (the
// likely closest, whose tighter bound joins the ceiling).
fn tie_ceiling_sweep(t: u32, slot: u32, lane: u32, flat: bool) {
    let range = tie_sweep_range(t, slot, lane, flat);
    for (var g = range.x; g < range.y; g += range.z) {
        let at = tie_sweep_visit(g, slot, flat);
        let s = at.x;
        let chosen = tie_corners[s].w;
        let visit = tie_visit(tie_sample_lists(s), tie_corners[s], chosen, at.y);
        if visit.y == 0u {
            continue;
        }
        let q = tie_query[s].xyz;
        let cheap = tie_cheap_measure(q, visit.x);
        atomicMin(&tie_ceiling[s], bitcast<u32>(cheap.x + cheap.y));
        if at.y + 1u == tie_counts[s].w {
            let m = tie_measure(q, visit.x);
            atomicMin(&tie_ceiling[s], bitcast<u32>(m.distance + m.bound));
        }
    }
}

// Whether slot `slot`'s sample is decided without a replay: one reaching
// triangle, or all onto one certified vertex (the lowest source wins,
// which a stash holds unless an entry was dropped).
fn tie_decided(slot: u32) -> bool {
    let low_vertex = atomicLoad(&tie_low_vertex[slot]);
    return atomicLoad(&tie_overflow[slot]) == 0u && (atomicLoad(&tie_count[slot]) <= 1u
        || (low_vertex == atomicLoad(&tie_high_vertex[slot]) && low_vertex != NO_VERTEX));
}

// Lane `lane`'s share of a sample's replay set (on overflow its visits):
// the smallest (f64 distance high and low words, source) and its
// triangle. Its own function, so that only replaying threads set up the
// register file (a function's variables are zero-initialized on entry:
// declared in the caller, the 768-byte file cost every thread of every
// launch, halted iterations included, about 10 µs per dispatch).
fn tie_replay_lane(q: vec3<f32>, lists: TieLists, corners: vec4<u32>, chosen: u32, slot: u32, lane: u32,
                   overflow: bool, total: u32) -> vec4<u32> {
    var key = vec3<u32>(0xffffffffu);
    var lane_exact = chosen;
    var r: array<vec2<u32>, TIES_REGISTERS>;
    r[RT_ZERO] = F64_ZERO;
    r[RT_ONE] = F64_ONE;
    ties_load(&r, RT_P, q);
    for (var j = lane; j < total; j += TIE_LANES) {
        let entry = tie_replay[slot * TIE_REPLAY_SET + min(j, TIE_REPLAY_SET - 1u)];
        var candidate = entry & 0x1fffffffu;
        var region = entry >> 29u;
        if overflow {
            candidate = tie_visit(lists, corners, chosen, j).x;
            region = REGION_UNKNOWN;
        }
        let exact = cpu_triangle_distance(&r, candidate, region);
        let source = mesh_triangles[candidate].w;
        let candidate_key = vec3<u32>(exact.x, exact.y, source);
        if candidate_key.x < key.x || (candidate_key.x == key.x
            && (candidate_key.y < key.y || (candidate_key.y == key.y && candidate_key.z < key.z))) {
            key = candidate_key;
            lane_exact = candidate;
        }
    }
    return vec4<u32>(key, lane_exact);
}

// Call in uniform control flow from every thread of the workgroup: sample
// i (slot `slot`, lane `lane`; `live` false for threads past the
// registration's samples or of a halted run) returns its triangle on every
// lane.
fn cpu_closest_triangle_lanes(i: u32, live: bool, slot: u32, lane: u32) -> u32 {
    let t = slot * TIE_LANES + lane;
    if lane == 0u {
        atomicStore(&tie_ceiling[slot], bitcast<u32>(F32_MAXIMUM));
        atomicStore(&tie_count[slot], 0u);
        atomicStore(&tie_low_source[slot], 0xffffffffu);
        atomicStore(&tie_low_vertex[slot], NO_VERTEX);
        atomicStore(&tie_high_vertex[slot], 0u);
        atomicStore(&tie_overflow[slot], 0u);
        atomicStore(&tie_representative[slot], 0xffffffffu);
        atomicStore(&tie_replay_count[slot], 0u);
        atomicStore(&tie_key_high[slot], 0xffffffffu);
        atomicStore(&tie_key_low[slot], 0xffffffffu);
        atomicStore(&tie_key_source[slot], 0xffffffffu);
        var chosen = 0u;
        var q = vec3<f32>(0.0);
        var corners = vec4<u32>(0u);
        var lists = TieLists(vec3<u32>(0u), vec3<u32>(0u));
        var visits = 0u;
        if live {
            chosen = closest_triangles[i];
            q = queries[i].xyz;
            corners = mesh_triangles[chosen];
            lists = tie_lists(corners);
            visits = tie_visits(lists);
        }
        tie_query[slot] = vec4<f32>(q, 0.0);
        // The chosen triangle in w.
        tie_corners[slot] = vec4<u32>(corners.xyz, chosen);
        tie_starts[slot] = vec4<u32>(lists.starts, 0u);
        // The visit count in w (none past the samples).
        tie_counts[slot] = vec4<u32>(lists.counts, visits);
        // The kernel's choice until a decision overwrites it.
        tie_result[slot] = chosen;
    }
    workgroupBarrier();
    if t <= TIE_SLOTS {
        var first = 0u;
        var widest = 0u;
        for (var s = 0u; s < t; s += 1u) {
            first += tie_counts[s].w;
            widest = max(widest, tie_counts[s].w);
        }
        tie_first[t] = first;
        if t == TIE_SLOTS {
            tie_widest = widest;
        }
    }
    // This thread's reaching triangles: (triangle | region << 29, certified
    // vertex, source, slot).
    var stash_entry: array<u32, TIE_LANE_STASH>;
    var stash_vertex: array<u32, TIE_LANE_STASH>;
    var stash_source: array<u32, TIE_LANE_STASH>;
    var stash_slot: array<u32, TIE_LANE_STASH>;
    var stashed = 0u;
    workgroupBarrier();
    // Sweep 0: the ceiling (smallest upper bound). Sweep 1: the triangles
    // that reach it. Each sweep's varying loop stays outside any loop that
    // holds a barrier (FXC rejects such barriers).
    let flat = tie_widest > TIE_FLAT_VISITS;
    tie_ceiling_sweep(t, slot, lane, flat);
    workgroupBarrier();
    let range = tie_sweep_range(t, slot, lane, flat);
    for (var g = range.x; g < range.y; g += range.z) {
        let at = tie_sweep_visit(g, slot, flat);
        let s = at.x;
        let chosen = tie_corners[s].w;
        let visit = tie_visit(tie_sample_lists(s), tie_corners[s], chosen, at.y);
        if visit.y == 0u {
            continue;
        }
        let candidate = visit.x;
        let q = tie_query[s].xyz;
        let ceiling = bitcast<f32>(atomicLoad(&tie_ceiling[s]));
        // The exact measure for every triangle that reaches.
        let cheap = tie_cheap_measure(q, candidate);
        if cheap.x - cheap.y > ceiling {
            continue;
        }
        let m = tie_measure(q, candidate);
        if m.distance - m.bound > ceiling {
            continue;
        }
        let source = mesh_triangles[candidate].w;
        atomicAdd(&tie_count[s], 1u);
        atomicMin(&tie_low_source[s], source);
        atomicMin(&tie_low_vertex[s], m.vertex);
        atomicMax(&tie_high_vertex[s], m.vertex);
        // One entry per sample and certified vertex (its lowest source).
        var merged = false;
        if m.vertex != NO_VERTEX {
            for (var e = 0u; e < min(stashed, TIE_LANE_STASH); e += 1u) {
                if stash_vertex[e] == m.vertex && stash_slot[e] == s {
                    merged = true;
                    if source < stash_source[e] {
                        stash_entry[e] = candidate | (m.region << 29u);
                        stash_source[e] = source;
                    }
                }
            }
        }
        if !merged {
            if stashed < TIE_LANE_STASH {
                stash_entry[stashed] = candidate | (m.region << 29u);
                stash_vertex[stashed] = m.vertex;
                stash_source[stashed] = source;
                stash_slot[stashed] = s;
            } else {
                // A dropped entry: the sample replays every visit.
                atomicStore(&tie_overflow[s], 1u);
            }
            stashed += 1u;
        }
    }
    workgroupBarrier();
    // Each stashed entry's sample: decided (the lowest source's entry
    // writes the result), or the replay set gets every entry but those
    // onto the lowest certified vertex, whose lowest source is found first.
    for (var e = 0u; e < min(stashed, TIE_LANE_STASH); e += 1u) {
        let s = stash_slot[e];
        let low_vertex = atomicLoad(&tie_low_vertex[s]);
        if tie_decided(s) {
            if stash_source[e] == atomicLoad(&tie_low_source[s]) {
                tie_result[s] = stash_entry[e] & 0x1fffffffu;
            }
        } else if stash_vertex[e] == low_vertex && low_vertex != NO_VERTEX {
            atomicMin(&tie_representative[s], stash_source[e]);
        } else {
            let at = atomicAdd(&tie_replay_count[s], 1u);
            if at < TIE_REPLAY_SET {
                tie_replay[s * TIE_REPLAY_SET + at] = stash_entry[e];
            }
        }
    }
    workgroupBarrier();
    for (var e = 0u; e < min(stashed, TIE_LANE_STASH); e += 1u) {
        let s = stash_slot[e];
        let low_vertex = atomicLoad(&tie_low_vertex[s]);
        if !tie_decided(s) && low_vertex != NO_VERTEX && stash_vertex[e] == low_vertex
            && stash_source[e] == atomicLoad(&tie_representative[s]) {
            let at = atomicAdd(&tie_replay_count[s], 1u);
            if at < TIE_REPLAY_SET {
                tie_replay[s * TIE_REPLAY_SET + at] = stash_entry[e];
            }
        }
    }
    workgroupBarrier();
    // The replay: each undecided sample's set spread over its own lanes (on
    // overflow every visit).
    let replay = live && !tie_decided(slot);
    var key = vec3<u32>(0xffffffffu);
    var lane_exact = 0u;
    if replay {
        let every = atomicLoad(&tie_overflow[slot]) != 0u
            || atomicLoad(&tie_replay_count[slot]) > TIE_REPLAY_SET;
        let count = select(atomicLoad(&tie_replay_count[slot]), tie_counts[slot].w, every);
        if lane < count {
            let found = tie_replay_lane(tie_query[slot].xyz, tie_sample_lists(slot), tie_corners[slot],
                                        tie_corners[slot].w, slot, lane, every, count);
            key = found.xyz;
            lane_exact = found.w;
        }
        atomicMin(&tie_key_high[slot], key.x);
    }
    workgroupBarrier();
    if replay && key.x == atomicLoad(&tie_key_high[slot]) {
        atomicMin(&tie_key_low[slot], key.y);
    }
    workgroupBarrier();
    if replay && key.x == atomicLoad(&tie_key_high[slot]) && key.y == atomicLoad(&tie_key_low[slot]) {
        atomicMin(&tie_key_source[slot], key.z);
    }
    workgroupBarrier();
    if replay && key.x == atomicLoad(&tie_key_high[slot]) && key.y == atomicLoad(&tie_key_low[slot])
        && key.z == atomicLoad(&tie_key_source[slot]) {
        tie_result[slot] = lane_exact;
    }
    workgroupBarrier();
    return tie_result[slot];
}
