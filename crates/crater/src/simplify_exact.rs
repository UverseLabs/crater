//! Exact sign predicates for collapse validity in the parallel simplifier.
//!
//! Every predicate is a polynomial in f32 coordinates (and, for user
//! thresholds, f64 parameters). A floating-point filter evaluates it in f64
//! together with its permanent (the same expression over absolute values,
//! subtractions turned into additions); with at most `DEPTH` rounded
//! operations on any path, the rounding error is below `γ_DEPTH ·
//! permanent`, so a value outside that band has a certain sign. Otherwise
//! (or on overflow/underflow) the expression is re-evaluated exactly over
//! dyadic rationals `m · 2^e` with an arbitrary-precision integer `m`.
//! Nothing here depends on fused multiply-add, the platform or the thread.

use std::cmp::Ordering;

/// An expression evaluator: the f64 filter or exact dyadic arithmetic.
trait Field: Clone {
    fn from_f64(value: f64) -> Self;
    fn add(&self, other: &Self) -> Self;
    fn sub(&self, other: &Self) -> Self;
    fn mul(&self, other: &Self) -> Self;
    /// `cross(b - a, c - a)` of a triangle with f32 corners.
    fn normal(triangle: [P3; 3]) -> [Self; 3];
}

/// f64 value with its permanent.
#[derive(Clone, Copy, Debug)]
struct Filtered {
    value: f64,
    permanent: f64,
}

impl Field for Filtered {
    /// With exactly representable edge vectors (the usual case: nearby
    /// f32 corners differ exactly in f64) the edge components enter as exact
    /// inputs, so the permanent scales with the triangle rather than with
    /// its distance from the origin.
    fn normal(triangle: [P3; 3]) -> [Self; 3] {
        match exact_edges(triangle) {
            Some([u, v]) => cross(u.map(Self::from_f64), v.map(Self::from_f64)),
            None => generic_normal(triangle),
        }
    }

    fn from_f64(value: f64) -> Self {
        Self {
            value,
            permanent: value.abs(),
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            value: self.value + other.value,
            permanent: self.permanent + other.permanent,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        Self {
            value: self.value - other.value,
            permanent: self.permanent + other.permanent,
        }
    }

    fn mul(&self, other: &Self) -> Self {
        Self {
            value: self.value * other.value,
            permanent: self.permanent * other.permanent,
        }
    }
}

/// The deepest expression below has fewer than 16 rounded operations on any
/// path; 64 unit roundoffs covers γ_16 and the permanent's own rounding.
const FILTER_EPSILON: f64 = 64.0 * f64::EPSILON * 0.5;
/// Below this permanent, underflowed terms could exceed the error band.
const FILTER_MINIMUM: f64 = 1.0e-280;

impl Filtered {
    /// The certain sign, or `None` when the exact evaluation must decide.
    fn sign(self) -> Option<Ordering> {
        if !self.value.is_finite()
            || !self.permanent.is_finite()
            || self.permanent < FILTER_MINIMUM
        {
            return None;
        }
        let bound = self.permanent * FILTER_EPSILON;
        if self.value > bound {
            Some(Ordering::Greater)
        } else if self.value < -bound {
            Some(Ordering::Less)
        } else {
            None
        }
    }
}

/// Exact dyadic rational `(-1)^negative · magnitude · 2^exponent`.
#[derive(Clone, Debug)]
struct Dyadic {
    negative: bool,
    // Little-endian 64-bit limbs without high zero limbs; empty is zero.
    magnitude: Vec<u64>,
    exponent: i64,
}

fn trim(limbs: &mut Vec<u64>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn compare_magnitude(a: &[u64], b: &[u64]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn add_magnitude(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = Vec::with_capacity(long.len() + 1);
    let mut carry = 0_u64;
    for (index, &limb) in long.iter().enumerate() {
        let (sum, c1) = limb.overflowing_add(short.get(index).copied().unwrap_or(0));
        let (sum, c2) = sum.overflowing_add(carry);
        out.push(sum);
        carry = u64::from(c1) + u64::from(c2);
    }
    if carry != 0 {
        out.push(carry);
    }
    out
}

/// `a - b` for `a >= b`.
fn sub_magnitude(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0_u64;
    for (index, &limb) in a.iter().enumerate() {
        let (diff, b1) = limb.overflowing_sub(b.get(index).copied().unwrap_or(0));
        let (diff, b2) = diff.overflowing_sub(borrow);
        out.push(diff);
        borrow = u64::from(b1) + u64::from(b2);
    }
    debug_assert_eq!(borrow, 0);
    trim(&mut out);
    out
}

fn mul_magnitude(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0_u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0_u128;
        for (j, &y) in b.iter().enumerate() {
            let t = u128::from(x) * u128::from(y) + u128::from(out[i + j]) + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    trim(&mut out);
    out
}

fn shift_left(a: &[u64], bits: u64) -> Vec<u64> {
    if a.is_empty() {
        return Vec::new();
    }
    let limbs = (bits / 64) as usize;
    let rest = (bits % 64) as u32;
    let mut out = vec![0_u64; limbs];
    if rest == 0 {
        out.extend_from_slice(a);
    } else {
        let mut carry = 0_u64;
        for &limb in a {
            out.push((limb << rest) | carry);
            carry = limb >> (64 - rest);
        }
        if carry != 0 {
            out.push(carry);
        }
    }
    out
}

impl Dyadic {
    fn signed_add(&self, other: &Self, negate_other: bool) -> Self {
        let other_negative = other.negative ^ negate_other;
        if other.magnitude.is_empty() {
            return self.clone();
        }
        if self.magnitude.is_empty() {
            return Self {
                negative: other_negative,
                magnitude: other.magnitude.clone(),
                exponent: other.exponent,
            };
        }
        let exponent = self.exponent.min(other.exponent);
        let a = shift_left(&self.magnitude, (self.exponent - exponent) as u64);
        let b = shift_left(&other.magnitude, (other.exponent - exponent) as u64);
        if self.negative == other_negative {
            return Self {
                negative: self.negative,
                magnitude: add_magnitude(&a, &b),
                exponent,
            };
        }
        match compare_magnitude(&a, &b) {
            Ordering::Equal => Self {
                negative: false,
                magnitude: Vec::new(),
                exponent: 0,
            },
            Ordering::Greater => Self {
                negative: self.negative,
                magnitude: sub_magnitude(&a, &b),
                exponent,
            },
            Ordering::Less => Self {
                negative: other_negative,
                magnitude: sub_magnitude(&b, &a),
                exponent,
            },
        }
    }

    fn sign(&self) -> Ordering {
        match (self.magnitude.is_empty(), self.negative) {
            (true, _) => Ordering::Equal,
            (false, true) => Ordering::Less,
            (false, false) => Ordering::Greater,
        }
    }
}

impl Field for Dyadic {
    fn normal(triangle: [P3; 3]) -> [Self; 3] {
        generic_normal(triangle)
    }

    fn from_f64(value: f64) -> Self {
        assert!(value.is_finite(), "exact predicates need finite input");
        let bits = value.to_bits();
        let negative = bits >> 63 == 1;
        let biased = ((bits >> 52) & 0x7FF) as i64;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (mantissa, exponent) = if biased == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1_u64 << 52), biased - 1075)
        };
        let mut magnitude = vec![mantissa];
        trim(&mut magnitude);
        Self {
            negative: negative && !magnitude.is_empty(),
            magnitude,
            exponent,
        }
    }

    fn add(&self, other: &Self) -> Self {
        self.signed_add(other, false)
    }

    fn sub(&self, other: &Self) -> Self {
        self.signed_add(other, true)
    }

    fn mul(&self, other: &Self) -> Self {
        let magnitude = mul_magnitude(&self.magnitude, &other.magnitude);
        Self {
            negative: (self.negative != other.negative) && !magnitude.is_empty(),
            magnitude,
            exponent: self.exponent + other.exponent,
        }
    }
}

type P3 = [f32; 3];

fn load<T: Field>(p: P3) -> [T; 3] {
    p.map(|value| T::from_f64(f64::from(value)))
}

/// `b - a` and `c - a` when every component difference is exact in f64
/// (TwoSum error zero, so the rounded sum is the exact difference).
fn exact_edges([a, b, c]: [P3; 3]) -> Option<[[f64; 3]; 2]> {
    let mut edges = [[0.0; 3]; 2];
    for (edge, end) in edges.iter_mut().zip([b, c]) {
        for axis in 0..3 {
            let (x, y) = (f64::from(end[axis]), -f64::from(a[axis]));
            let sum = x + y;
            let virtual_y = sum - x;
            let error = (x - (sum - virtual_y)) + (y - virtual_y);
            if error != 0.0 || !sum.is_finite() {
                return None;
            }
            edge[axis] = sum;
        }
    }
    Some(edges)
}

/// `cross(b - a, c - a)` (glam's component order).
fn normal<T: Field>(triangle: [P3; 3]) -> [T; 3] {
    T::normal(triangle)
}

fn generic_normal<T: Field>([a, b, c]: [P3; 3]) -> [T; 3] {
    let (a, b, c) = (load::<T>(a), load::<T>(b), load::<T>(c));
    let u = [0, 1, 2].map(|axis| b[axis].sub(&a[axis]));
    let v = [0, 1, 2].map(|axis| c[axis].sub(&a[axis]));
    cross(u, v)
}

fn cross<T: Field>(u: [T; 3], v: [T; 3]) -> [T; 3] {
    [
        u[1].mul(&v[2]).sub(&u[2].mul(&v[1])),
        u[2].mul(&v[0]).sub(&u[0].mul(&v[2])),
        u[0].mul(&v[1]).sub(&u[1].mul(&v[0])),
    ]
}

fn dot<T: Field>(a: &[T; 3], b: &[T; 3]) -> T {
    a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2]))
}

/// The sign of an expression: filtered first, exact on demand.
fn sign(filtered: impl Fn() -> Filtered, exact: impl Fn() -> Dyadic) -> Ordering {
    filtered().sign().unwrap_or_else(|| exact().sign())
}

/// True iff the triangle's normal `cross(b - a, c - a)` is exactly zero.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn is_degenerate(triangle: [P3; 3]) -> bool {
    degenerate_with(normal::<Filtered>(triangle), triangle)
}

/// [`is_degenerate`] given the triangle's filtered normal.
fn degenerate_with(filtered: [Filtered; 3], triangle: [P3; 3]) -> bool {
    let mut exact: Option<[Dyadic; 3]> = None;
    (0..3).all(|axis| match filtered[axis].sign() {
        Some(ordering) => ordering == Ordering::Equal,
        None => {
            exact.get_or_insert_with(|| normal::<Dyadic>(triangle))[axis].sign() == Ordering::Equal
        }
    })
}

/// True iff twice the area exceeds `2 · minimum_area`, i.e.
/// `|n|^2 > 4 · minimum_area^2` (for zero: the triangle is not degenerate).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn area_exceeds(triangle: [P3; 3], minimum_area: f64) -> bool {
    area_exceeds_with(normal::<Filtered>(triangle), triangle, minimum_area)
}

/// [`area_exceeds`] given the triangle's filtered normal.
fn area_exceeds_with(filtered: [Filtered; 3], triangle: [P3; 3], minimum_area: f64) -> bool {
    if minimum_area == 0.0 {
        return !degenerate_with(filtered, triangle);
    }
    let expression = |n: [Filtered; 3]| {
        let limit = Filtered::from_f64(minimum_area);
        dot(&n, &n).sub(&Filtered::from_f64(4.0).mul(&limit.mul(&limit)))
    };
    sign(
        || expression(filtered),
        || {
            let n = normal::<Dyadic>(triangle);
            let limit = Dyadic::from_f64(minimum_area);
            dot(&n, &n).sub(&Dyadic::from_f64(4.0).mul(&limit.mul(&limit)))
        },
    ) == Ordering::Greater
}

/// Why a collapsed triangle fails, if it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TriangleCheck {
    Valid,
    /// [`area_exceeds`] fails for `after`.
    Area,
    /// [`normal_within`] fails.
    Normal,
}

/// [`area_exceeds`] for `after`, then [`normal_within`], sharing the
/// filtered normals.
pub(super) fn check_collapsed_triangle(
    before: [P3; 3],
    after: [P3; 3],
    cosine: f64,
    minimum_area: f64,
) -> TriangleCheck {
    let n1 = normal::<Filtered>(after);
    if !area_exceeds_with(n1, after, minimum_area) {
        return TriangleCheck::Area;
    }
    if !normal_within_with(normal::<Filtered>(before), n1, before, after, cosine) {
        return TriangleCheck::Normal;
    }
    TriangleCheck::Valid
}

/// True iff the angle between the normals of `before` and `after` is at
/// most the limit whose cosine is `cosine`: `n0·n1 >= c·|n0|·|n1|`, decided
/// without square roots as `n0·n1 > 0 and (n0·n1)^2 >= c^2·|n0|^2·|n1|^2`
/// for `c > 0`, and `n0·n1 >= 0 or c^2·|n0|^2·|n1|^2 >= (n0·n1)^2` for
/// `c <= 0`. A zero normal fails every limit with `c > 0`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn normal_within(before: [P3; 3], after: [P3; 3], cosine: f64) -> bool {
    normal_within_with(normal::<Filtered>(before), normal::<Filtered>(after), before, after, cosine)
}

/// [`normal_within`] given both triangles' filtered normals.
fn normal_within_with(
    n0: [Filtered; 3],
    n1: [Filtered; 3],
    before: [P3; 3],
    after: [P3; 3],
    cosine: f64,
) -> bool {
    fn parts<T: Field>(n0: [T; 3], n1: [T; 3], cosine: f64) -> (T, T) {
        let d = dot(&n0, &n1);
        let c = T::from_f64(cosine);
        let squared = d.mul(&d);
        let limit = c.mul(&c).mul(&dot(&n0, &n0).mul(&dot(&n1, &n1)));
        (d, squared.sub(&limit))
    }
    let exact = || parts::<Dyadic>(normal(before), normal(after), cosine);
    let (d, margin) = parts::<Filtered>(n0, n1, cosine);
    let d_sign = sign(|| d, || exact().0);
    let margin_sign = || sign(|| margin, || exact().1);
    if cosine > 0.0 {
        d_sign == Ordering::Greater && margin_sign() != Ordering::Less
    } else {
        d_sign != Ordering::Less || margin_sign() != Ordering::Greater
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_sign(value: f64) -> Ordering {
        Dyadic::from_f64(value).sign()
    }

    #[test]
    fn dyadic_arithmetic_is_exact() {
        // (1 + 2^-60) - 1 = 2^-60, impossible in f64.
        let one = Dyadic::from_f64(1.0);
        let tiny = Dyadic::from_f64(2.0_f64.powi(-60));
        let sum = one.add(&tiny);
        assert_eq!(sum.sub(&one).sub(&tiny).sign(), Ordering::Equal);
        assert_eq!(sum.sub(&one).sign(), Ordering::Greater);
        // Extreme exponents: subnormal times huge.
        let sub = Dyadic::from_f64(f64::from_bits(1));
        let huge = Dyadic::from_f64(f64::MAX);
        assert_eq!(sub.mul(&huge).sub(&huge.mul(&sub)).sign(), Ordering::Equal);
        assert_eq!(exact_sign(-0.0), Ordering::Equal);
        assert_eq!(exact_sign(-3.5), Ordering::Less);
    }

    #[test]
    fn degeneracy_is_exact_for_nearly_collinear_points() {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 1.0, 1.0];
        assert!(is_degenerate([a, b, [2.0, 2.0, 2.0]]));
        // One ulp off the line.
        let off = f32::from_bits(2.0_f32.to_bits() + 1);
        assert!(!is_degenerate([a, b, [2.0, 2.0, off]]));
        // Huge and subnormal coordinates (the filter cannot decide).
        let s = f32::from_bits(1);
        assert!(is_degenerate([[s, s, s], [2.0 * s, 2.0 * s, 2.0 * s], [0.0; 3]]));
        assert!(!is_degenerate([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0; 3]]));
        let m = f32::MAX;
        assert!(!is_degenerate([[m, 0.0, 0.0], [0.0, m, 0.0], [0.0, 0.0, m]]));
        assert!(is_degenerate([[m, m, m], [-m, -m, -m], [0.0; 3]]));
    }

    #[test]
    fn normal_limits_match_the_geometry() {
        let before = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let flipped = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
        let tilted = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]];
        let half_pi = std::f64::consts::FRAC_PI_2.cos();
        assert!(normal_within(before, before, half_pi));
        assert!(!normal_within(before, flipped, half_pi));
        // 45 degrees between the normals.
        assert!(normal_within(before, tilted, 0.7));
        assert!(!normal_within(before, tilted, 0.71));
        // Exactly perpendicular normals: accepted at cos = 0, not at
        // cos(pi/2) = 6.1e-17.
        let side = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(normal_within(before, side, 0.0));
        assert!(!normal_within(before, side, half_pi));
        // Obtuse limits.
        assert!(normal_within(before, flipped, -1.0));
        assert!(!normal_within(before, flipped, -0.99));
        // Degenerate after: zero normal fails a positive cosine.
        let zero = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(!normal_within(before, zero, half_pi));
    }

    #[test]
    fn filtered_and_exact_agree_on_random_inputs() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let mut point = || {
                [0, 1, 2].map(|_| {
                    // Small integer grids make exact ties common.
                    (next() % 7) as f32 - 3.0 + if next() % 4 == 0 { 0.5 } else { 0.0 }
                })
            };
            let before = [point(), point(), point()];
            let after = [point(), before[1], before[2]];
            for cosine in [0.0, 0.5, -0.5, std::f64::consts::FRAC_PI_2.cos()] {
                let exact = {
                    let (d, margin) = {
                        let n0 = normal::<Dyadic>(before);
                        let n1 = normal::<Dyadic>(after);
                        let d = dot(&n0, &n1);
                        let c = Dyadic::from_f64(cosine);
                        let limit = c.mul(&c).mul(&dot(&n0, &n0).mul(&dot(&n1, &n1)));
                        (d.sign(), d.mul(&d).sub(&limit).sign())
                    };
                    if cosine > 0.0 {
                        d == Ordering::Greater && margin != Ordering::Less
                    } else {
                        d != Ordering::Less || margin != Ordering::Greater
                    }
                };
                assert_eq!(normal_within(before, after, cosine), exact);
                for minimum_area in [0.0, 0.25, 2.0] {
                    let expected = if !area_exceeds(after, minimum_area) {
                        TriangleCheck::Area
                    } else if !exact {
                        TriangleCheck::Normal
                    } else {
                        TriangleCheck::Valid
                    };
                    assert_eq!(
                        check_collapsed_triangle(before, after, cosine, minimum_area),
                        expected
                    );
                }
            }
            let exact_degenerate = normal::<Dyadic>(after)
                .iter()
                .all(|component| component.sign() == Ordering::Equal);
            assert_eq!(is_degenerate(after), exact_degenerate);
        }
    }
}
