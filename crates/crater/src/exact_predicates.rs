//! Adaptive-exact orientation predicates (Shewchuk's API and sign
//! conventions) for the exact query paths.
//!
//! Self-contained so it can later be unified with a shared exact core: every
//! function takes plain `f64` coordinates and returns a value whose *sign* is
//! exact (a fast floating-point filter, then expansion arithmetic only when
//! the filter cannot decide). Inputs that come from `f32` geometry convert to
//! `f64` without rounding, and products of up to three `f32` differences
//! stay far inside the `f64` exponent range, so the sign is exact for every
//! finite `f32` input.

/// Twice the signed area of the triangle `pa, pb, pc`: positive when the
/// three points are in counterclockwise order, negative when clockwise, zero
/// when collinear. Equal to
/// `(pa - pc).x * (pb - pc).y - (pa - pc).y * (pb - pc).x` evaluated exactly
/// (in sign).
#[inline]
pub fn orient2d(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> f64 {
    robust::orient2d(coord2(pa), coord2(pb), coord2(pc))
}

/// Six times the signed volume of the tetrahedron `pa, pb, pc, pd`, i.e.
/// `det[pa - pd; pb - pd; pc - pd]` with an exact sign: positive when `pd`
/// lies below the plane through `pa, pb, pc` (the three appear
/// counterclockwise when viewed from above), negative above, zero when the
/// four points are coplanar.
#[inline]
pub fn orient3d(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> f64 {
    robust::orient3d(coord3(pa), coord3(pb), coord3(pc), coord3(pd))
}

#[inline]
fn coord2([x, y]: [f64; 2]) -> robust::Coord<f64> {
    robust::Coord { x, y }
}

#[inline]
fn coord3([x, y, z]: [f64; 3]) -> robust::Coord3D<f64> {
    robust::Coord3D { x, y, z }
}

/// `-1`, `0` or `1`: the sign of `value` (`0` for `±0`).
#[inline]
pub fn sign(value: f64) -> i32 {
    i32::from(value > 0.0) - i32::from(value < 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_signs_follow_shewchuk() {
        assert!(orient2d([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]) > 0.0);
        assert!(orient2d([0.0, 0.0], [0.0, 1.0], [1.0, 0.0]) < 0.0);
        assert_eq!(orient2d([0.0, 0.0], [1.0, 1.0], [2.0, 2.0]), 0.0);
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(orient3d(a, b, c, [0.0, 0.0, -1.0]) > 0.0);
        assert!(orient3d(a, b, c, [0.0, 0.0, 1.0]) < 0.0);
        assert_eq!(orient3d(a, b, c, [0.3, 0.7, 0.0]), 0.0);
    }

    #[test]
    fn near_degenerate_signs_are_exact() {
        // Collinear in exact arithmetic but not in naive f64 evaluation.
        let e = f64::EPSILON;
        let p = [0.5 + e, 0.5];
        assert!(orient2d([12.0, 12.0], [24.0, 24.0], p) < 0.0);
        assert_eq!(orient2d([12.0, 12.0], [24.0, 24.0], [0.5, 0.5]), 0.0);
        // A point a few ulps off a large-offset plane.
        let base = 1.0e7_f64;
        let (a, b, c) = (
            [base, base, base],
            [base + 1.0, base, base],
            [base, base + 1.0, base],
        );
        let above = [base + 0.25, base + 0.25, base + base * e];
        assert!(orient3d(a, b, c, above) < 0.0);
        assert_eq!(orient3d(a, b, c, [base + 0.25, base + 0.25, base]), 0.0);
    }
}
