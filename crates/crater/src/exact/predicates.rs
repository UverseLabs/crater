//! Exact orientation predicates on explicit points.
//!
//! Each predicate first evaluates Shewchuk's static error-bound filter
//! (errbound A) in plain `f64`, which decides almost every generic input.
//! Uncertain inputs (including every exactly degenerate one) are decided by
//! the forward-error filter and then by exact big-integer evaluation, so the
//! returned sign is the sign of the exact real determinant for every finite
//! input.

use super::big::{BigInt, ScaledInputs};
use super::filter::{Fe, Ring};
use super::stats;

const EPSILON: f64 = 1.0 / 9_007_199_254_740_992.0; // 2^-53
const O2_BOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const O3_BOUND_A: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;

pub(crate) type P3 = [f64; 3];
pub(crate) type P2 = [f64; 2];

/// Generic `orient2d`: `(b - a) x (c - a)`. Positive for counter-clockwise.
#[inline]
pub(crate) fn orient2d_poly<T: Ring>(a: [T; 2], b: [T; 2], c: [T; 2]) -> T {
    let [ax, ay] = a;
    let [bx, by] = b;
    let [cx, cy] = c;
    (bx - ax.clone()) * (cy - ay.clone()) - (by - ay) * (cx - ax)
}

/// Generic `orient3d`: `((b - a) x (c - a)) . (d - a)`. Positive when `d`
/// lies on the side the right-handed normal of `abc` points to.
#[inline]
pub(crate) fn orient3d_poly<T: Ring>(a: [T; 3], b: [T; 3], c: [T; 3], d: [T; 3]) -> T {
    let [ax, ay, az] = a;
    let ab = [
        b[0].clone() - ax.clone(),
        b[1].clone() - ay.clone(),
        b[2].clone() - az.clone(),
    ];
    let ac = [
        c[0].clone() - ax.clone(),
        c[1].clone() - ay.clone(),
        c[2].clone() - az.clone(),
    ];
    let ad = [d[0].clone() - ax, d[1].clone() - ay, d[2].clone() - az];
    let n = cross(ab, ac);
    dot(n, ad)
}

#[inline]
pub(crate) fn cross<T: Ring>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    let [ax, ay, az] = a;
    let [bx, by, bz] = b;
    [
        ay.clone() * bz.clone() - az.clone() * by.clone(),
        az * bx.clone() - ax.clone() * bz,
        ax * by - ay * bx,
    ]
}

#[inline]
pub(crate) fn dot<T: Ring>(a: [T; 3], b: [T; 3]) -> T {
    let [ax, ay, az] = a;
    let [bx, by, bz] = b;
    ax * bx + ay * by + az * bz
}

#[inline]
pub(crate) fn sub3<T: Ring>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    let [ax, ay, az] = a;
    let [bx, by, bz] = b;
    [ax - bx, ay - by, az - bz]
}

pub(crate) fn fe3(point: P3) -> [Fe; 3] {
    point.map(Fe::exact)
}

fn sign_of(value: f64) -> i32 {
    if value > 0.0 {
        1
    } else if value < 0.0 {
        -1
    } else {
        0
    }
}

/// Exact sign of `orient2d(a, b, c)`.
#[inline]
pub(crate) fn orient2d(a: P2, b: P2, c: P2) -> i32 {
    let detleft = (a[0] - c[0]) * (b[1] - c[1]);
    let detright = (a[1] - c[1]) * (b[0] - c[0]);
    let det = detleft - detright;
    let bound = O2_BOUND_A * (detleft.abs() + detright.abs());
    if det > bound || -det > bound {
        return sign_of(det);
    }
    orient2d_slow(a, b, c)
}

#[cold]
fn orient2d_slow(a: P2, b: P2, c: P2) -> i32 {
    stats::record_fallback(stats::Stage::Explicit);
    if let Some(sign) = orient2d_poly(a.map(Fe::exact), b.map(Fe::exact), c.map(Fe::exact)).sign() {
        return sign;
    }
    stats::record_exact();
    let scale = ScaledInputs::new(a.into_iter().chain(b).chain(c));
    let convert = |point: P2| point.map(|value| scale.convert(value));
    orient2d_poly::<BigInt>(convert(a), convert(b), convert(c)).signum()
}

/// Exact sign of `orient3d(a, b, c, d)` (positive when `d` is on the normal
/// side of the counter-clockwise triangle `abc`).
#[inline]
pub(crate) fn orient3d(a: P3, b: P3, c: P3, d: P3) -> i32 {
    // Shewchuk's orient3d evaluates det[a-d, b-d, c-d] = -(our convention).
    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];
    let adz = a[2] - d[2];
    let bdz = b[2] - d[2];
    let cdz = c[2] - d[2];
    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs();
    let bound = O3_BOUND_A * permanent;
    if det > bound || -det > bound {
        return -sign_of(det);
    }
    orient3d_slow(a, b, c, d)
}

#[cold]
fn orient3d_slow(a: P3, b: P3, c: P3, d: P3) -> i32 {
    stats::record_fallback(stats::Stage::Explicit);
    if let Some(sign) = orient3d_poly(fe3(a), fe3(b), fe3(c), fe3(d)).sign() {
        return sign;
    }
    stats::record_exact();
    let scale = ScaledInputs::new(a.into_iter().chain(b).chain(c).chain(d));
    let convert = |point: P3| point.map(|value| scale.convert(value));
    orient3d_poly::<BigInt>(convert(a), convert(b), convert(c), convert(d)).signum()
}

/// Projects a point by dropping `axis`, keeping the cyclic order of the two
/// remaining coordinates so that `orient2d` of the projection has the sign
/// of the normal's `axis` component.
#[inline]
pub(crate) fn project(point: P3, axis: usize) -> P2 {
    [point[(axis + 1) % 3], point[(axis + 2) % 3]]
}

/// The axis of the largest absolute normal component of a nondegenerate
/// triangle, with the exact sign of that component. Deterministic for a
/// given vertex order; the chosen component is exactly nonzero.
pub(crate) fn dominant_axis(triangle: [P3; 3]) -> Option<(usize, i32)> {
    let [a, b, c] = triangle;
    let mut best = None;
    let mut best_magnitude = -1.0_f64;
    for axis in 0..3 {
        let sign = orient2d(project(a, axis), project(b, axis), project(c, axis));
        if sign == 0 {
            continue;
        }
        let pa = project(a, axis);
        let pb = project(b, axis);
        let pc = project(c, axis);
        let magnitude =
            ((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])).abs();
        if magnitude > best_magnitude {
            best_magnitude = magnitude;
            best = Some((axis, sign));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) struct Rng(u64);
    impl Rng {
        pub fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
        }
        pub fn f32_in(&mut self, scale: f64) -> f64 {
            f64::from(((self.unit() * 2.0 - 1.0) * scale) as f32)
        }
    }

    fn exact3(a: P3, b: P3, c: P3, d: P3) -> i32 {
        let scale = ScaledInputs::new(a.into_iter().chain(b).chain(c).chain(d));
        let convert = |point: P3| point.map(|value| scale.convert(value));
        orient3d_poly::<BigInt>(convert(a), convert(b), convert(c), convert(d)).signum()
    }

    fn exact2(a: P2, b: P2, c: P2) -> i32 {
        let scale = ScaledInputs::new(a.into_iter().chain(b).chain(c));
        let convert = |point: P2| point.map(|value| scale.convert(value));
        orient2d_poly::<BigInt>(convert(a), convert(b), convert(c)).signum()
    }

    #[test]
    fn orient3d_matches_big_integer_oracle_on_random_and_degenerate_inputs() {
        let mut rng = Rng(0x5eed_1234_abcd_0001);
        for scale in [1.0e-30, 1.0e-3, 1.0, 1.0e6, 1.0e30] {
            for _ in 0..4_000 {
                let a = [0; 3].map(|_| rng.f32_in(scale));
                let b = [0; 3].map(|_| rng.f32_in(scale));
                let c = [0; 3].map(|_| rng.f32_in(scale));
                // A point on the plane (rounded), then nudged by an ulp.
                let s = rng.unit();
                let t = rng.unit() * (1.0 - s);
                let mut d = [0; 3].map(|axis| {
                    f64::from((a[axis] + s * (b[axis] - a[axis]) + t * (c[axis] - a[axis])) as f32)
                });
                let nudge = (rng.next_u64() % 3) as usize;
                if rng.next_u64() % 2 == 0 {
                    let bits = (d[nudge] as f32).to_bits();
                    d[nudge] = f64::from(f32::from_bits(bits.wrapping_add(1)));
                }
                assert_eq!(orient3d(a, b, c, d), exact3(a, b, c, d));
                // Exactly coplanar: a, b, c and an affine combination with
                // representable weights (midpoint of an edge on an axis grid).
                let m = [0; 3].map(|axis| (a[axis] + b[axis]) * 0.5);
                if m.iter().all(|value| f64::from(*value as f32) == *value) {
                    assert_eq!(orient3d(a, b, c, m), exact3(a, b, c, m));
                }
            }
        }
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        assert_eq!(orient3d(a, b, c, [0.3, 0.3, 1.0]), 1);
        assert_eq!(orient3d(a, b, c, [0.3, 0.3, -1.0]), -1);
        assert_eq!(orient3d(a, b, c, [7.0, -3.0, 0.0]), 0);
        // Subnormal and huge magnitudes in one predicate.
        let tiny = f64::from(f32::from_bits(1));
        assert_eq!(
            orient3d(a, [tiny, 0.0, 0.0], [0.0, tiny, 0.0], [0.0, 0.0, tiny]),
            1
        );
        let huge = f64::from(f32::MAX);
        assert_eq!(
            orient3d(a, [huge, 0.0, 0.0], [0.0, huge, 0.0], [tiny, tiny, -tiny]),
            -1
        );
    }

    #[test]
    fn orient2d_matches_big_integer_oracle() {
        let mut rng = Rng(0x0dd_ba11_cafe_f00d);
        for scale in [1.0e-35, 1.0, 1.0e35] {
            for _ in 0..10_000 {
                let a = [rng.f32_in(scale), rng.f32_in(scale)];
                let b = [rng.f32_in(scale), rng.f32_in(scale)];
                let s = rng.unit();
                let mut c =
                    [0, 1].map(|axis| f64::from((a[axis] + s * (b[axis] - a[axis])) as f32));
                if rng.next_u64() % 3 == 0 {
                    c[0] = f64::from(f32::from_bits((c[0] as f32).to_bits() ^ 1));
                }
                assert_eq!(orient2d(a, b, c), exact2(a, b, c));
            }
        }
    }
}
