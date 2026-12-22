// Certified f32 pair screen of the exact offset embedding check, appended
// to gpu_offset_embedding.wgsl (bindings and `Params` live there). The host
// reference is `offset_screen.rs`: the same f32 operations in the same
// order. A pair is "certified" only when the exact check certainly finds no
// contact; every other pair goes to the exact CPU test, so the contacts and
// the report stay bit-identical.
//
// `certified_side` decides sign(orient3d) only when |det| exceeds
// 2^-19 * permanent + 2^-120 * max(M, 1)^2 (rigorous for any association of
// the sums, with or without fma fusion, with subnormal flushing; inputs are
// zero or normal and at most 2^40, which the host checks before setting
// `screen`). The differences are XOR-opaque so that no compiler can
// distribute `(x - t0) * m` into `x * m - t0 * m`; nothing relies on fma.

// 2^-19 = 32u (u = 2^-24): four times the rounding error bound.
const RELATIVE_BOUND: f32 = 0x1p-19f;
// 2^-120 = 64 * 2^-126: twice the underflow (and flush) bound.
const ABSOLUTE_BOUND: f32 = 0x1p-120f;

fn opaque3(v: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(v) ^ vec3<u32>(params.opaque));
}

// sign(orient3d(t0, t1, t2, x)) when the f32 evaluation certifies it, else
// 0 (uncertain, including every exact zero).
fn certified_side(t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>, x: vec3<f32>) -> i32 {
    let b = opaque3(t1 - t0);
    let c = opaque3(t2 - t0);
    let a = opaque3(x - t0);
    let p0 = b.y * c.z;
    let p1 = b.z * c.y;
    let p2 = b.z * c.x;
    let p3 = b.x * c.z;
    let p4 = b.x * c.y;
    let p5 = b.y * c.x;
    let cofactor0 = p0 - p1;
    let cofactor1 = p2 - p3;
    let cofactor2 = p4 - p5;
    let weight0 = abs(p0) + abs(p1);
    let weight1 = abs(p2) + abs(p3);
    let weight2 = abs(p4) + abs(p5);
    let det = a.x * cofactor0 + a.y * cofactor1 + a.z * cofactor2;
    let permanent = abs(a.x) * weight0 + abs(a.y) * weight1 + abs(a.z) * weight2;
    let large = max(max(abs(a), abs(b)), max(abs(c), vec3<f32>(1.0)));
    let largest = max(large.x, max(large.y, large.z));
    let bound = RELATIVE_BOUND * permanent + ABSOLUTE_BOUND * (largest * largest);
    // `det` is -orient3d(t0, t1, t2, x) (offset_exact::Plane::side).
    if det > bound {
        return -1;
    }
    if -det > bound {
        return 1;
    }
    return 0;
}

// All three points certified strictly on one side of the plane of t.
fn certified_one_side3(
    t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>,
    p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>,
) -> bool {
    let first = certified_side(t0, t1, t2, p0);
    return first != 0 && certified_side(t0, t1, t2, p1) == first
        && certified_side(t0, t1, t2, p2) == first;
}

fn certified_one_side2(
    t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>,
    p0: vec3<f32>, p1: vec3<f32>,
) -> bool {
    let first = certified_side(t0, t1, t2, p0);
    return first != 0 && certified_side(t0, t1, t2, p1) == first;
}

// The exact segment_triangle(p, q, t) is certainly a miss: both ends
// certified on one side of the plane of t, or two edge orientations
// orient3d(p, q, t_i, t_i+1) certified strictly opposite.
fn certified_segment_misses(
    p: vec3<f32>, q: vec3<f32>,
    t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>,
) -> bool {
    let op = certified_side(t0, t1, t2, p);
    if op != 0 && certified_side(t0, t1, t2, q) == op {
        return true;
    }
    let s0 = certified_side(p, q, t0, t1);
    let s1 = certified_side(p, q, t1, t2);
    let s2 = certified_side(p, q, t2, t0);
    let positive = s0 == 1 || s1 == 1 || s2 == 1;
    let negative = s0 == -1 || s1 == -1 || s2 == -1;
    return positive && negative;
}

// Index of the first corner of b equal to x (by exact coordinates), or 3.
fn corner_in(x: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>, b2: vec3<f32>) -> u32 {
    if all(x == b0) {
        return 0u;
    }
    if all(x == b1) {
        return 1u;
    }
    if all(x == b2) {
        return 2u;
    }
    return 3u;
}

// offset_screen::certified_no_contact: true only when the exact check
// certainly finds no contact between triangles a and b.
fn certified_no_contact(
    a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>,
    b0: vec3<f32>, b1: vec3<f32>, b2: vec3<f32>,
) -> bool {
    let in_b = vec3<u32>(corner_in(a0, b0, b1, b2), corner_in(a1, b0, b1, b2),
        corner_in(a2, b0, b1, b2));
    let matched = u32(in_b.x != 3u) + u32(in_b.y != 3u) + u32(in_b.z != 3u);
    if matched == 0u {
        if certified_one_side3(a0, a1, a2, b0, b1, b2) || certified_one_side3(b0, b1, b2, a0, a1, a2) {
            return true;
        }
        return certified_segment_misses(a0, a1, b0, b1, b2)
            && certified_segment_misses(a1, a2, b0, b1, b2)
            && certified_segment_misses(a2, a0, b0, b1, b2)
            && certified_segment_misses(b0, b1, a0, a1, a2)
            && certified_segment_misses(b1, b2, a0, a1, a2)
            && certified_segment_misses(b2, b0, a0, a1, a2);
    }
    var a = array<vec3<f32>, 3>(a0, a1, a2);
    var b = array<vec3<f32>, 3>(b0, b1, b2);
    if matched == 1u {
        var i = 0u;
        if in_b.x == 3u {
            i = select(2u, 1u, in_b.y != 3u);
        }
        let j = in_b[i];
        let ar0 = a[(i + 1u) % 3u];
        let ar1 = a[(i + 2u) % 3u];
        let br0 = b[(j + 1u) % 3u];
        let br1 = b[(j + 2u) % 3u];
        if certified_one_side2(a0, a1, a2, br0, br1) || certified_one_side2(b0, b1, b2, ar0, ar1) {
            return true;
        }
        let wedges_fail = certified_side(b0, b1, b2, ar0) != 0
            && certified_side(b0, b1, b2, ar1) != 0
            && certified_side(a0, a1, a2, br0) != 0
            && certified_side(a0, a1, a2, br1) != 0;
        return wedges_fail && certified_segment_misses(ar0, ar1, b0, b1, b2)
            && certified_segment_misses(br0, br1, a0, a1, a2);
    }
    if matched == 2u {
        // The first corner of b that no corner of a matched.
        var apex = 3u;
        if all(in_b != vec3<u32>(0u)) {
            apex = 0u;
        } else if all(in_b != vec3<u32>(1u)) {
            apex = 1u;
        } else if all(in_b != vec3<u32>(2u)) {
            apex = 2u;
        }
        if apex == 3u {
            return false;
        }
        return certified_side(a0, a1, a2, b[apex]) != 0;
    }
    return false;
}
