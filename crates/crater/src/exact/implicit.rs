//! Implicit points and indirect predicates (Attene 2020).
//!
//! A constructed point is never rounded while topology is decided. It is
//! stored as its definition over explicit input points and evaluated in
//! homogeneous coordinates `(X, Y, Z) / W` by one generic routine, once with
//! the forward-error filter [`Fe`] (cached) and, only if that cannot certify
//! a sign, exactly with [`BigInt`]. Every definition is a homogeneous
//! polynomial with `deg X = deg W + 1`, so one shared power-of-two input
//! scale keeps all signs and ratios exact.

use smallvec::SmallVec;

use super::big::{BigInt, ScaledInputs, rational_to_f32, rational_to_f64};
use super::filter::{Fe, Ring};
#[cfg(test)]
use super::predicates::orient3d;
use super::predicates::{P3, cross, dot, orient2d, orient2d_poly, orient3d_poly, sub3};
use super::stats;

/// Definition of a point over explicit (f32-valued) input points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PointDef {
    Explicit(P3),
    /// Line `pq` intersected with the plane through `r, s, t`.
    Lpi {
        p: P3,
        q: P3,
        r: P3,
        s: P3,
        t: P3,
    },
    /// Line `pq` intersected with line `rs`, both in one plane, evaluated in
    /// the projection that drops `axis` (a projection in which that plane is
    /// not degenerate).
    L2d {
        p: P3,
        q: P3,
        r: P3,
        s: P3,
        axis: u8,
    },
    /// Intersection of three planes, each through three points.
    Tpi {
        planes: [[P3; 3]; 3],
    },
}

impl PointDef {
    pub(crate) fn explicit(&self) -> Option<P3> {
        match self {
            Self::Explicit(point) => Some(*point),
            _ => None,
        }
    }

    fn for_each_input(&self, mut visit: impl FnMut(f64)) {
        let mut points = |points: &[P3]| {
            for point in points {
                for &value in point {
                    visit(value);
                }
            }
        };
        match self {
            Self::Explicit(p) => points(&[*p]),
            Self::Lpi { p, q, r, s, t } => points(&[*p, *q, *r, *s, *t]),
            Self::L2d { p, q, r, s, .. } => points(&[*p, *q, *r, *s]),
            Self::Tpi { planes } => {
                for plane in planes {
                    points(plane);
                }
            }
        }
    }

    /// Homogeneous coordinates of the point over a number type.
    pub(crate) fn homogeneous<T: Ring>(&self, convert: &impl Fn(f64) -> T) -> ([T; 3], T) {
        let c3 = |point: &P3| point.map(convert);
        match self {
            Self::Explicit(p) => (c3(p), T::one()),
            Self::Lpi { p, q, r, s, t } => {
                let (p, q, r, s, t) = (c3(p), c3(q), c3(r), c3(s), c3(t));
                let dp = orient3d_poly(r.clone(), s.clone(), t.clone(), p.clone());
                let dq = orient3d_poly(r, s, t, q.clone());
                line_point(p, q, dp, dq)
            }
            Self::L2d { p, q, r, s, axis } => {
                let axis = *axis as usize;
                let (p, q, r, s) = (c3(p), c3(q), c3(r), c3(s));
                let pr = |point: &[T; 3]| project_generic(point, axis);
                let dp = orient2d_poly(pr(&r), pr(&s), pr(&p));
                let dq = orient2d_poly(pr(&r), pr(&s), pr(&q));
                line_point(p, q, dp, dq)
            }
            Self::Tpi { planes } => {
                let mut normals: [Option<[T; 3]>; 3] = [None, None, None];
                let mut offsets: [Option<T>; 3] = [None, None, None];
                for (index, plane) in planes.iter().enumerate() {
                    let [a, b, c] = plane.map(|point| c3(&point));
                    let n = cross(sub3(b, a.clone()), sub3(c, a.clone()));
                    offsets[index] = Some(dot(n.clone(), a));
                    normals[index] = Some(n);
                }
                let [n0, n1, n2] = normals.map(|normal| normal.expect("three planes"));
                let [d0, d1, d2] = offsets.map(|offset| offset.expect("three planes"));
                let c12 = cross(n1.clone(), n2.clone());
                let c20 = cross(n2, n0.clone());
                let c01 = cross(n0.clone(), n1);
                let w = dot(n0, c12.clone());
                let x = std::array::from_fn(|axis| {
                    d0.clone() * c12[axis].clone()
                        + d1.clone() * c20[axis].clone()
                        + d2.clone() * c01[axis].clone()
                });
                (x, w)
            }
        }
    }
}

/// `p + dp / (dp - dq) * (q - p)` as `(dp * q - dq * p, dp - dq)`.
fn line_point<T: Ring>(p: [T; 3], q: [T; 3], dp: T, dq: T) -> ([T; 3], T) {
    let x = std::array::from_fn(|axis| dp.clone() * q[axis].clone() - dq.clone() * p[axis].clone());
    (x, dp - dq)
}

fn project_generic<T: Ring>(point: &[T; 3], axis: usize) -> [T; 2] {
    [point[(axis + 1) % 3].clone(), point[(axis + 2) % 3].clone()]
}

/// An implicit point with its cached filtered homogeneous coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Point {
    pub def: PointDef,
    pub x: [Fe; 3],
    pub w: Fe,
}

impl Point {
    pub(crate) fn new(def: PointDef) -> Self {
        let (x, w) = def.homogeneous(&Fe::exact);
        Self { def, x, w }
    }

    pub(crate) fn explicit(point: P3) -> Self {
        Self {
            def: PointDef::Explicit(point),
            x: point.map(Fe::exact),
            w: Fe::exact(1.0),
        }
    }

    /// Correctly rounded (nearest, ties to even) f32 coordinates.
    pub(crate) fn to_f32(&self) -> [f32; 3] {
        if let PointDef::Explicit(point) = self.def {
            return point.map(|value| value as f32);
        }
        let mut out = [0.0_f32; 3];
        let mut exact: Option<([BigInt; 3], BigInt, i32)> = None;
        for axis in 0..3 {
            if let Some(value) = filtered_quotient_f32(self.x[axis], self.w) {
                out[axis] = value;
                continue;
            }
            let (x, w, shift) = exact.get_or_insert_with(|| {
                stats::record_exact();
                let scale = scale_for(std::iter::once(&self.def));
                let (x, w) = self.def.homogeneous(&|value| scale.convert(value));
                (x, w, scale.shift)
            });
            out[axis] = rational_to_f32(&x[axis], w, i64::from(*shift));
        }
        out
    }

    /// Approximate f64 coordinates (for heuristics and traversal only).
    pub(crate) fn approx(&self) -> P3 {
        self.x.map(|x| x.value / self.w.value)
    }

    /// Certified Cartesian coordinates of the projection that drops `axis`:
    /// each value carries a rigorous bound on its distance to the exact
    /// coordinate (zero for an explicit point). `None` when the filtered
    /// homogeneous coordinates do not bound a quotient.
    pub(crate) fn planar(&self, axis: usize) -> Option<[Fe; 2]> {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        if let PointDef::Explicit(point) = self.def {
            return Some([Fe::exact(point[u]), Fe::exact(point[v])]);
        }
        Some([
            filtered_quotient(self.x[u], self.w)?,
            filtered_quotient(self.x[v], self.w)?,
        ])
    }
}

/// One exact numerator per corner, sharing the denominator of the projected
/// area ratios. Only the final public weight or channel component is rounded.
pub(crate) struct TriangleWeights {
    numerators: [BigInt; 3],
    denominator: BigInt,
}

impl TriangleWeights {
    pub(crate) fn new(point: &Point, triangle: [P3; 3], axis: usize) -> Self {
        let scale = Sample::single(point.def).exact_scale(triangle.into_iter().flatten());
        Self::from_scale(point, triangle, axis, &scale)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn for_contact(point: &Point, triangle: [P3; 3], axis: usize) -> Self {
        let scale = Sample::single(point.def).exact_scale(triangle.into_iter().flatten());
        if let Some((x, w, factor)) = inline_line_plane(&point.def, &scale)
            && let [Some(a), Some(b), Some(c)] = triangle.map(|p| inline_coordinates(p, factor))
        {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let determinant = |a: [i64; 3], b: [i64; 3]| a[u] * b[v] - a[v] * b[u];
            let x = x.map(BigInt::from_i128);
            let w = BigInt::from_i128(w);
            let integer = |value: i64| BigInt::from_i128(i128::from(value));
            // Expanding each projected homogeneous area along the implicit
            // corner gives precisely the unreduced integers in from_scale.
            let area = |a: [i64; 3], b: [i64; 3]| {
                x[u].mul_ref(&integer(a[v] - b[v])) - x[v].mul_ref(&integer(a[u] - b[u]))
                    + w.mul_ref(&integer(determinant(a, b)))
            };
            let numerators = [area(b, c), area(c, a), area(a, b)];
            let denominator = w * integer(determinant(a, b) + determinant(b, c) + determinant(c, a));
            return Self { numerators, denominator };
        }
        Self::from_scale(point, triangle, axis, &scale)
    }

    #[cfg_attr(target_arch = "wasm32", inline(always))]
    fn from_scale(point: &Point, triangle: [P3; 3], axis: usize, scale: &ScaledInputs) -> Self {
        let convert = |value| scale.convert(value);
        let (x, w) = point.def.homogeneous(&convert);
        let at = (x, w.clone());
        let c = triangle.map(|corner| (corner.map(convert), BigInt::one()));
        let numerators = [
            orient2d_h(axis, [at.clone(), c[1].clone(), c[2].clone()]),
            orient2d_h(axis, [c[0].clone(), at.clone(), c[2].clone()]),
            orient2d_h(axis, [c[0].clone(), c[1].clone(), at]),
        ];
        Self { numerators, denominator: w * orient2d_h(axis, c) }
    }

    pub(crate) fn to_f64(&self) -> [f64; 3] {
        self.numerators.each_ref().map(|n| rational_to_f64(n, &self.denominator, 0))
    }

    pub(crate) fn interpolate<const N: usize>(&self, values: [[f32; N]; 3]) -> [f32; N] {
        std::array::from_fn(|i| {
            let v = values.map(|p| f64::from(p[i]));
            if v.iter().any(|x| !x.is_finite()) {
                return v.into_iter().zip(self.to_f64()).map(|(x, w)| x * w).sum::<f64>() as f32;
            }
            let scale = ScaledInputs::new(v);
            let n = (0..3).fold(BigInt::zero(), |sum, j| {
                sum + self.numerators[j].mul_ref(&scale.convert(v[j]))
            });
            rational_to_f32(&n, &self.denominator, i64::from(scale.shift))
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn inline_coordinates(p: P3, factor: f64) -> Option<[i64; 3]> {
    let scaled = p.map(|v| v * factor);
    scaled.iter().all(|v| v.abs() < (1_u64 << 29) as f64)
        .then(|| scaled.map(|v| v as i64))
}

/// Evaluate the same homogeneous LPI over the original shared integer scale.
/// Below 2^29, differences fit 30 bits, cross products 61, and scalar
/// triples 93. The homogeneous position fits 124 signed magnitude bits.
/// All corresponding generic BigInt temporaries fit its four inline limbs.
#[cfg(not(target_arch = "wasm32"))]
fn inline_line_plane(def: &PointDef, scale: &ScaledInputs) -> Option<([i128; 3], i128, f64)> {
    let PointDef::Lpi { p, q, r, s, t } = def else { return None };
    let exponent = -scale.shift;
    if !(-1022..=1023).contains(&exponent) {
        return None;
    }
    let factor = f64::from_bits(((exponent + 1023) as u64) << 52);
    let [Some(p), Some(q), Some(r), Some(s), Some(t)] =
        [p, q, r, s, t].map(|p| inline_coordinates(*p, factor))
    else { return None };
    let difference = |p: [i64; 3], q: [i64; 3]| -> [i64; 3] {
        std::array::from_fn(|i| p[i] - q[i])
    };
    let [ax, ay, az] = difference(s, r);
    let [bx, by, bz] = difference(t, r);
    let normal = [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
    let distance = |p| {
        let d = difference(p, r);
        (0..3).map(|i| i128::from(normal[i]) * i128::from(d[i])).sum::<i128>()
    };
    let (dp, dq) = (distance(p), distance(q));
    let x = std::array::from_fn(|i| dp * i128::from(q[i]) - dq * i128::from(p[i]));
    Some((x, dp - dq, factor))
}

impl Point {
    /// Evaluate the affine map in homogeneous coordinates before rounding.
    fn affine_exact(&self, matrix: glam::Mat4) -> ([BigInt; 3], BigInt, i64) {
        if matrix == glam::Mat4::IDENTITY {
            let scale = scale_for(std::iter::once(&self.def));
            let (p, w) = self.def.homogeneous(&|x| scale.convert(x));
            return (p, w, i64::from(scale.shift));
        }
        let cols = matrix.to_cols_array_2d();
        let coords = Sample::single(self.def).exact_scale([1.0]);
        let coefficients = ScaledInputs::new(cols.into_iter().flatten().map(f64::from));
        let (p, w) = self.def.homogeneous(&|x| coords.convert(x));
        let translated_weight = w.mul_ref(&coords.convert(1.0));
        let xyz = std::array::from_fn(|row| {
            let c = |col: usize| coefficients.convert(f64::from(cols[col][row]));
            p[0].mul_ref(&c(0)) + p[1].mul_ref(&c(1)) + p[2].mul_ref(&c(2))
                + translated_weight.mul_ref(&c(3))
        });
        (xyz, w, i64::from(coords.shift) + i64::from(coefficients.shift))
    }

    pub(crate) fn world_f64(&self, matrix: glam::Mat4) -> P3 {
        #[cfg(target_arch = "wasm32")]
        if matrix == glam::Mat4::IDENTITY && let Some(p) = self.def.explicit() {
            return p;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if matrix == glam::Mat4::IDENTITY {
            if let Some(p) = self.def.explicit() {
                return p;
            }
            let scale = scale_for(std::iter::once(&self.def));
            let (p, w) = if let Some((x, w, _)) = inline_line_plane(&self.def, &scale) {
                (x.map(BigInt::from_i128), BigInt::from_i128(w))
            } else {
                self.def.homogeneous(&|x| scale.convert(x))
            };
            return p.each_ref().map(|x| rational_to_f64(x, &w, i64::from(scale.shift)));
        }
        let (p, w, shift) = self.affine_exact(matrix);
        p.each_ref().map(|x| rational_to_f64(x, &w, shift))
    }

    pub(crate) fn world_f32(&self, matrix: glam::Mat4) -> [f32; 3] {
        let identity = matrix == glam::Mat4::IDENTITY;
        if identity && let Some(p) = self.def.explicit() {
            return p.map(|x| x as f32);
        }
        let cols = matrix.to_cols_array_2d();
        let mut exact = None;
        std::array::from_fn(|row| {
            let c = |col: usize| Fe::exact(f64::from(cols[col][row]));
            let n = if identity {
                self.x[row]
            } else {
                self.x[0] * c(0) + self.x[1] * c(1) + self.x[2] * c(2) + self.w * c(3)
            };
            if let Some(v) = filtered_quotient_f32(n, self.w) && v != 0.0 {
                return v;
            }
            let (p, w, shift) = exact.get_or_insert_with(|| self.affine_exact(matrix));
            rational_to_f32(&p[row], w, *shift)
        })
    }
}

/// `x / w` as a value with a rigorous error bound, when the filtered
/// intervals of `x` and `w` bound the quotient (`w` certainly nonzero).
pub(crate) fn filtered_quotient(x: Fe, w: Fe) -> Option<Fe> {
    let (x_low, x_high) = x.interval()?;
    let (w_low, w_high) = w.interval()?;
    if w_low <= 0.0 && w_high >= 0.0 {
        return None;
    }
    // The quotient is monotone in each argument on a box that excludes
    // `w = 0`, so its range is spanned by the four corners.
    let corners = [
        x_low / w_low,
        x_low / w_high,
        x_high / w_low,
        x_high / w_high,
    ];
    if corners.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let low = corners.iter().copied().fold(f64::INFINITY, f64::min);
    let high = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Each quotient rounds by at most one half ulp; widen by a relative 2^-51.
    let low = low - low.abs() * 4.4e-16 - 5.0e-324;
    let high = high + high.abs() * 4.4e-16 + 5.0e-324;
    // The rounded midpoint stays inside `[low, high]`, so the exact quotient
    // is within the larger of the two distances. A difference rounds by at
    // most 2^-53 relative (not at all when subnormal).
    let value = 0.5 * (low + high);
    let error = (high - value).max(value - low) * (1.0 + 4.0 * f64::EPSILON);
    (value.is_finite() && error.is_finite()).then_some(Fe { value, error })
}

/// Rounds `x / w` to f32 when every real in the filtered interval rounds to
/// the same f32 (rounding is monotone, so checking both ends suffices).
fn filtered_quotient_f32(x: Fe, w: Fe) -> Option<f32> {
    let (x_low, x_high) = x.interval()?;
    let (w_low, w_high) = w.interval()?;
    if w_low <= 0.0 && w_high >= 0.0 {
        return None;
    }
    if x.value == 0.0 && x.error == 0.0 {
        // Match rational_to_f32 for a proven algebraic zero, independently
        // of the sign of the denominator or the floating-point zero.
        return Some(0.0);
    }
    let corners = [
        x_low / w_low,
        x_low / w_high,
        x_high / w_low,
        x_high / w_high,
    ];
    if corners.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let low = corners.iter().copied().fold(f64::INFINITY, f64::min);
    let high = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Each quotient rounds by at most one half ulp; widen by a relative 2^-51.
    let low = low - low.abs() * 4.4e-16 - 5.0e-324;
    let high = high + high.abs() * 4.4e-16 + 5.0e-324;
    let rounded = low as f32;
    // Negative and positive underflow have distinct output bits. If the
    // interval spans their boundary, the exact numerator decides the sign.
    (rounded.to_bits() == (high as f32).to_bits()).then_some(rounded)
}

fn scale_for<'a>(defs: impl IntoIterator<Item = &'a PointDef>) -> ScaledInputs {
    let mut values = Vec::with_capacity(32);
    for def in defs {
        def.for_each_input(|value| values.push(value));
    }
    ScaledInputs::new(values)
}

/// Exact homogeneous coordinates of a set of points under one shared scale.
fn exact_points<'a>(
    points: impl IntoIterator<Item = &'a Point> + Clone,
) -> Vec<([BigInt; 3], BigInt)> {
    stats::record_exact();
    let scale = scale_for(points.clone().into_iter().map(|point| &point.def));
    points
        .into_iter()
        .map(|point| point.def.homogeneous(&|value| scale.convert(value)))
        .collect()
}

/// Exact barycentric interpolation of per-corner values at `point`, a point
/// in the plane of the explicit `triangle`, with each component rounded
/// once to the nearest f32 (ties to even).
///
/// The barycentric coordinate of corner `i` is the ratio of the projected
/// areas `N_i / (W D)` in the projection that drops `axis` (where the
/// triangle is not degenerate): `N_i` is `orient2d` with the point in place
/// of corner `i` (homogeneous, so it carries the point's weight `W`) and `D`
/// is the triangle's own. Both are homogeneous of the same degree in the
/// coordinates, so the coordinates, and the interpolated value
/// `sum_i N_i v_i / (W D)`, do not change when every coordinate is scaled:
/// there is no absolute tolerance anywhere, and the result depends only on
/// the exact point and the triangle. A component whose three values are not
/// all finite is interpolated with the f64-rounded coordinates instead.
pub(crate) fn interpolate_on_triangle<const N: usize>(
    point: &Point,
    triangle: [P3; 3],
    axis: usize,
    values: [[f32; N]; 3],
) -> [f32; N] {
    let corners = triangle.map(|corner| (corner.map(Fe::exact), Fe::exact(1.0)));
    let at = (point.x, point.w);
    let numerators = [
        orient2d_h(axis, [at, corners[1], corners[2]]),
        orient2d_h(axis, [corners[0], at, corners[2]]),
        orient2d_h(axis, [corners[0], corners[1], at]),
    ];
    let denominator = point.w * orient2d_h(axis, corners);
    let mut exact: Option<([BigInt; 3], BigInt)> = None;
    std::array::from_fn(|component| {
        let corner_values = values.map(|value| value[component]);
        if corner_values.iter().any(|value| !value.is_finite()) {
            let weights = numerators.map(|n| n.value / denominator.value);
            return (0..3)
                .map(|corner| weights[corner] * f64::from(corner_values[corner]))
                .sum::<f64>() as f32;
        }
        let numerator = numerators[0] * Fe::exact(f64::from(corner_values[0]))
            + numerators[1] * Fe::exact(f64::from(corner_values[1]))
            + numerators[2] * Fe::exact(f64::from(corner_values[2]));
        if let Some(value) = filtered_quotient_f32(numerator, denominator) {
            return value;
        }
        let (numerators, denominator) = exact.get_or_insert_with(|| {
            stats::record_exact();
            let mut inputs = Vec::with_capacity(48);
            point.def.for_each_input(|value| inputs.push(value));
            inputs.extend(triangle.iter().flatten().copied());
            let scale = ScaledInputs::new(inputs);
            let convert = |value: f64| scale.convert(value);
            let (x, w) = point.def.homogeneous(&convert);
            let corners = triangle.map(|corner| (corner.map(convert), BigInt::one()));
            let at = (x, w.clone());
            let numerators = [
                orient2d_h(axis, [at.clone(), corners[1].clone(), corners[2].clone()]),
                orient2d_h(axis, [corners[0].clone(), at.clone(), corners[2].clone()]),
                orient2d_h(axis, [corners[0].clone(), corners[1].clone(), at]),
            ];
            let denominator = w * orient2d_h(axis, corners);
            (numerators, denominator)
        });
        // The values carry their own power-of-two scale: the coordinates'
        // scale cancels in the ratio.
        let values = ScaledInputs::new(corner_values.map(f64::from));
        let mut sum = BigInt::zero();
        for (numerator, &value) in numerators.iter().zip(&corner_values) {
            sum = sum + numerator.clone() * values.convert(f64::from(value));
        }
        rational_to_f32(&sum, denominator, i64::from(values.shift))
    })
}

fn certain_sign(value: Fe) -> Option<i32> {
    value.sign()
}

/// Homogeneous `orient2d` of three points projected by dropping `axis`.
fn orient2d_h<T: Ring>(axis: usize, points: [([T; 3], T); 3]) -> T {
    let [(x1, w1), (x2, w2), (x3, w3)] = points;
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let (a0, a1) = (x1[u].clone(), x1[v].clone());
    let (b0, b1) = (x2[u].clone(), x2[v].clone());
    let (c0, c1) = (x3[u].clone(), x3[v].clone());
    a0 * (b1.clone() * w3.clone() - c1.clone() * w2.clone())
        - a1 * (b0.clone() * w3 - c0.clone() * w2.clone())
        + w1 * (b0 * c1 - c0 * b1)
}

/// Exact sign of `orient2d` of three points (implicit or explicit) projected
/// by dropping `axis`.
pub(crate) fn orient2d_points(axis: usize, points: [&Point; 3]) -> i32 {
    if let [Some(a), Some(b), Some(c)] = points.map(|point| point.def.explicit()) {
        let project = |point: P3| [point[(axis + 1) % 3], point[(axis + 2) % 3]];
        return orient2d(project(a), project(b), project(c));
    }
    let filtered = orient2d_h(axis, points.map(|point| (point.x, point.w)));
    let weights = points.map(|point| certain_sign(point.w));
    if let (Some(sign), [Some(w1), Some(w2), Some(w3)]) = (certain_sign(filtered), weights)
        && w1 != 0
        && w2 != 0
        && w3 != 0
    {
        return sign * w1 * w2 * w3;
    }
    stats::record_fallback(stats::Stage::Indirect);
    let exact = exact_points(points);
    let [p1, p2, p3]: [([BigInt; 3], BigInt); 3] = exact.try_into().expect("three points");
    let weight_sign = p1.1.signum() * p2.1.signum() * p3.1.signum();
    orient2d_h(axis, [p1, p2, p3]).signum() * weight_sign
}

/// Exact sign of `orient3d(a, b, c, point)`: positive when the point is on
/// the side the right-handed normal of the explicit triangle `abc` points to.
#[cfg(test)]
pub(crate) fn orient3d_point(a: P3, b: P3, c: P3, point: &Point) -> i32 {
    if let Some(d) = point.def.explicit() {
        return orient3d(a, b, c, d);
    }
    let evaluate = |a: [Fe; 3], b: [Fe; 3], c: [Fe; 3], x: [Fe; 3], w: Fe| {
        let n = cross(sub3(b, a), sub3(c, a));
        dot(n, x) - w * dot(n, a)
    };
    let filtered = evaluate(
        a.map(Fe::exact),
        b.map(Fe::exact),
        c.map(Fe::exact),
        point.x,
        point.w,
    );
    if let (Some(sign), Some(weight)) = (certain_sign(filtered), certain_sign(point.w))
        && weight != 0
    {
        return sign * weight;
    }
    stats::record_fallback(stats::Stage::Indirect);
    stats::record_exact();
    let explicit = PointDef::Tpi {
        planes: [[a, b, c]; 3],
    };
    let scale = scale_for([&explicit, &point.def]);
    let convert = |value: f64| scale.convert(value);
    let (x, w) = point.def.homogeneous(&convert);
    let [a, b, c] = [a, b, c].map(|p| p.map(convert));
    let n = cross(sub3(b, a.clone()), sub3(c, a.clone()));
    let value = dot(n.clone(), x) - w.clone() * dot(n, a);
    value.signum() * w.signum()
}

/// Exact comparison of two points along a coordinate axis.
pub(crate) fn compare_axis(axis: usize, left: &Point, right: &Point) -> std::cmp::Ordering {
    if let (Some(l), Some(r)) = (left.def.explicit(), right.def.explicit()) {
        return l[axis].partial_cmp(&r[axis]).expect("finite coordinates");
    }
    let filtered = left.x[axis] * right.w - right.x[axis] * left.w;
    let sign = match (
        certain_sign(filtered),
        certain_sign(left.w),
        certain_sign(right.w),
    ) {
        (Some(sign), Some(wl), Some(wr)) if wl != 0 && wr != 0 => sign * wl * wr,
        _ => {
            stats::record_fallback(stats::Stage::Indirect);
            let exact = exact_points([left, right]);
            let [(xl, wl), (xr, wr)]: [([BigInt; 3], BigInt); 2] =
                exact.try_into().expect("two points");
            let value = xl[axis].clone() * wr.clone() - xr[axis].clone() * wl.clone();
            value.signum() * wl.signum() * wr.signum()
        }
    };
    sign.cmp(&0)
}

/// Exact coincidence test.
#[cfg(test)]
pub(crate) fn same_point(left: &Point, right: &Point) -> bool {
    (0..3).all(|axis| compare_axis(axis, left, right).is_eq())
}

/// A query point for ray parity: a single point or the centroid of up to
/// three points (an interior sample of a fragment).
#[derive(Clone, Debug)]
pub(crate) struct Sample {
    pub points: SmallVec<[PointDef; 3]>,
}

impl Sample {
    pub(crate) fn single(def: PointDef) -> Self {
        let mut points = SmallVec::new();
        points.push(def);
        Self { points }
    }

    pub(crate) fn centroid(defs: [PointDef; 3]) -> Self {
        Self {
            points: SmallVec::from_buf(defs),
        }
    }

    pub(crate) fn homogeneous<T: Ring>(&self, convert: &impl Fn(f64) -> T) -> ([T; 3], T) {
        let mut parts = self.points.iter().map(|def| def.homogeneous(convert));
        let (mut x, mut w) = parts.next().expect("a sample has at least one point");
        let mut count = 1_i32;
        for (xi, wi) in parts {
            // x/w + xi/wi = (x*wi + xi*w) / (w*wi)
            x = std::array::from_fn(|axis| {
                x[axis].clone() * wi.clone() + xi[axis].clone() * w.clone()
            });
            w = w * wi;
            count += 1;
        }
        let mut scale = T::one();
        for _ in 1..count {
            scale = scale + T::one();
        }
        (x, w * scale)
    }

    pub(crate) fn exact_scale(&self, extra: impl IntoIterator<Item = f64>) -> ScaledInputs {
        let mut values: Vec<f64> = extra.into_iter().collect();
        for def in &self.points {
            def.for_each_input(|value| values.push(value));
        }
        ScaledInputs::new(values)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct Rng(pub u64);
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
        pub fn coord(&mut self, scale: f64, offset: f64) -> f64 {
            f64::from(((self.unit() * 2.0 - 1.0) * scale + offset) as f32)
        }
        pub fn point(&mut self, scale: f64, offset: f64) -> P3 {
            [0; 3].map(|_| self.coord(scale, offset))
        }
    }

    /// Exact oracle: homogeneous coordinates over big integers.
    fn exact_h(points: &[&Point]) -> Vec<([BigInt; 3], BigInt)> {
        exact_points(points.iter().copied())
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn contact_lpi_preserves_unreduced_homogeneous_coordinates_and_areas() {
        let mut rng = Rng(0x15ca1e890bd3);
        let mut inline = 0;
        let mut fallback = 0;
        for shift in [-148, -30, 0, 85] {
            let unit = 2.0_f64.powi(shift);
            for i in 0..128 {
                let mut vertex = || [0; 3].map(|_| (rng.next_u64() as i32 % 1_000_000) as f64 * unit);
                let r = vertex();
                let s = vertex();
                let t = vertex();
                let mut p = vertex();
                let q = vertex();
                if i % 4 == 0 {
                    p[0] *= 2.0_f64.powi(-80);
                }
                let point = Point::new(PointDef::Lpi { p, q, r, s, t });
                let triangle = [r, s, t];
                let scale = scale_for(std::iter::once(&point.def));
                let expected = point.def.homogeneous(&|x| scale.convert(x));
                if let Some((x, w, _)) = inline_line_plane(&point.def, &scale) {
                    inline += 1;
                    assert_eq!((x.map(BigInt::from_i128), BigInt::from_i128(w)), expected);
                } else {
                    fallback += 1;
                }
                if !expected.1.is_zero() {
                    let xyz = expected.0.each_ref().map(|n| rational_to_f64(n, &expected.1, i64::from(scale.shift)));
                    assert_eq!(xyz.map(f64::to_bits), point.world_f64(glam::Mat4::IDENTITY).map(f64::to_bits));
                }
                for axis in 0..3 {
                    let generic = TriangleWeights::new(&point, triangle, axis);
                    let contact = TriangleWeights::for_contact(&point, triangle, axis);
                    assert_eq!(contact.numerators, generic.numerators);
                    assert_eq!(contact.denominator, generic.denominator);
                }
            }
        }
        assert!(inline >= 300 && fallback >= 100);
    }

    fn random_lpi(rng: &mut Rng, scale: f64, offset: f64) -> Point {
        let r = rng.point(scale, offset);
        let s = rng.point(scale, offset);
        let t = rng.point(scale, offset);
        let p = rng.point(scale, offset);
        let q = rng.point(scale, offset);
        Point::new(PointDef::Lpi { p, q, r, s, t })
    }

    #[test]
    fn both_output_roundings_preserve_the_sign_of_underflow() {
        let tiny = f64::from(f32::from_bits(1));
        let offset = 2.0_f64.powi(-45);
        // Cancellation in the line-plane numerator leaves an interval spanning
        // both signs, entirely inside the binary32 rounding cell for zero.
        let extent = f64::from(f32::MIN_POSITIVE);
        let identity = glam::Mat4::IDENTITY;
        for (a, expected) in [(offset, -0.0_f32), (-offset, 0.0), (0.0, 0.0)] {
            // The line intersects the plane at x = -a*tiny/(1-tiny).
            let point = Point::new(PointDef::Lpi {
                p: [-extent, 0.0, 0.0], q: [extent, 0.0, 0.0],
                r: [0.0, 0.0, tiny], s: [a, 0.0, 1.0], t: [0.0, 1.0, tiny],
            });
            assert_eq!(point.to_f32()[0].to_bits(), expected.to_bits());
            assert_eq!(point.world_f32(identity)[0].to_bits(), expected.to_bits());
        }
        let explicit = Point::explicit([-0.0, 0.0, 0.0]);
        assert_eq!(explicit.to_f32()[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(explicit.world_f32(identity)[0].to_bits(), (-0.0_f32).to_bits());
    }

    #[test]
    fn indirect_orient2d_and_axis_comparison_match_the_exact_oracle() {
        let mut rng = Rng(0x1357_9bdf_2468_ace0);
        for (scale, offset) in [(1.0, 0.0), (1.0e-25, 0.0), (1.0e25, 0.0), (1.0, 1.0e4)] {
            for _ in 0..1_500 {
                let p1 = random_lpi(&mut rng, scale, offset);
                let p2 = Point::explicit(rng.point(scale, offset));
                let p3 = random_lpi(&mut rng, scale, offset);
                if p1.w.value == 0.0 || p3.w.value == 0.0 {
                    continue;
                }
                let axis = (rng.next_u64() % 3) as usize;
                let exact = exact_h(&[&p1, &p2, &p3]);
                let [e1, e2, e3]: [([BigInt; 3], BigInt); 3] = exact.try_into().unwrap();
                if e1.1.is_zero() || e3.1.is_zero() {
                    continue;
                }
                let expected = orient2d_h(axis, [e1.clone(), e2.clone(), e3.clone()]).signum()
                    * e1.1.signum()
                    * e2.1.signum()
                    * e3.1.signum();
                assert_eq!(orient2d_points(axis, [&p1, &p2, &p3]), expected);
                let expected_cmp = (e1.0[axis].clone() * e3.1.clone()
                    - e3.0[axis].clone() * e1.1.clone())
                .signum()
                    * e1.1.signum()
                    * e3.1.signum();
                assert_eq!(compare_axis(axis, &p1, &p3), expected_cmp.cmp(&0));
            }
        }
    }

    #[test]
    fn degenerate_indirect_predicates_return_exact_zero() {
        // An LPI point of an edge with a plane lies exactly on that plane and
        // on the line; both predicates must report exactly zero.
        let mut rng = Rng(0xfeed_beef_0bad_f00d);
        for (scale, offset) in [(1.0, 0.0), (1.0e-30, 0.0), (1.0e30, 0.0), (0.5, 3.0e3)] {
            for _ in 0..500 {
                let r = rng.point(scale, offset);
                let s = rng.point(scale, offset);
                let t = rng.point(scale, offset);
                let p = rng.point(scale, offset);
                let q = rng.point(scale, offset);
                let point = Point::new(PointDef::Lpi { p, q, r, s, t });
                if point.w.value == 0.0 {
                    continue;
                }
                assert_eq!(orient3d_point(r, s, t, &point), 0);
                for axis in 0..3 {
                    let line_a = Point::explicit(p);
                    let line_b = Point::explicit(q);
                    let collinear = orient2d_points(axis, [&line_a, &line_b, &point]);
                    assert_eq!(collinear, 0);
                }
                assert!(same_point(&point, &point));
            }
        }
    }

    #[test]
    fn rounding_is_correct_and_definition_independent() {
        // The same geometric point defined through two different planes
        // rounds identically, and matches the exact rational rounding.
        let a = [0.0, 0.0, 0.0];
        let b = [3.0, 0.0, 0.0];
        let c = [0.0, 3.0, 0.0];
        let p = [1.0 / 3.0_f32 as f64, 0.1_f32 as f64, -1.0];
        let q = [0.7_f32 as f64, 0.3_f32 as f64, 2.0];
        let first = Point::new(PointDef::Lpi {
            p,
            q,
            r: a,
            s: b,
            t: c,
        });
        let second = Point::new(PointDef::Lpi {
            p,
            q,
            r: [5.0, 1.0, 0.0],
            s: [-2.0, 7.0, 0.0],
            t: [1.0, -4.0, 0.0],
        });
        assert!(same_point(&first, &second));
        assert_eq!(first.to_f32(), second.to_f32());
        let exact = exact_h(&[&first]).pop().unwrap();
        let scale = scale_for([&first.def]);
        for axis in 0..3 {
            assert_eq!(
                first.to_f32()[axis],
                rational_to_f32(&exact.0[axis], &exact.1, i64::from(scale.shift))
            );
        }
        let mut rng = Rng(0x2468_1357_9bdf_ace0);
        for (scale_value, offset) in [(1.0, 0.0), (1.0e-20, 0.0), (1.0e20, 0.0)] {
            for _ in 0..500 {
                let point = random_lpi(&mut rng, scale_value, offset);
                let exact = exact_h(&[&point]).pop().unwrap();
                if exact.1.is_zero() {
                    continue;
                }
                let shift = scale_for([&point.def]).shift;
                let rounded = point.to_f32();
                for axis in 0..3 {
                    assert_eq!(
                        rounded[axis],
                        rational_to_f32(&exact.0[axis], &exact.1, i64::from(shift))
                    );
                }
            }
        }
    }

    /// The certified Cartesian coordinates enclose the exact point (checked
    /// with big integers), and a sign they certify is the exact sign.
    #[test]
    fn planar_coordinates_enclose_the_exact_point_and_certify_exact_signs() {
        let mut rng = Rng(0x0f1e_2d3c_4b5a_6978);
        let (mut enclosed, mut certified) = (0, 0);
        for (scale, offset) in [(1.0, 0.0), (1.0e-25, 0.0), (1.0e25, 0.0), (1.0, 1.0e4)] {
            for _ in 0..1_500 {
                let p1 = random_lpi(&mut rng, scale, offset);
                let p2 = Point::explicit(rng.point(scale, offset));
                let p3 = random_lpi(&mut rng, scale, offset);
                let axis = (rng.next_u64() % 3) as usize;
                for point in [&p1, &p3] {
                    let Some(planar) = point.planar(axis) else {
                        continue;
                    };
                    for (k, coordinate) in planar.iter().enumerate() {
                        let (low, high) = coordinate.interval().expect("finite coordinate");
                        let mut values = vec![low, high];
                        point.def.for_each_input(|value| values.push(value));
                        let scale = ScaledInputs::new(values);
                        let (x, w) = point.def.homogeneous(&|value| scale.convert(value));
                        let x = x[[(axis + 1) % 3, (axis + 2) % 3][k]].clone();
                        let weight = w.signum();
                        assert_ne!(weight, 0);
                        // low <= x / w <= high, cleared of the denominator.
                        let below = (x.clone() - scale.convert(low) * w.clone()).signum() * weight;
                        let above = (scale.convert(high) * w.clone() - x).signum() * weight;
                        assert!(below >= 0 && above >= 0, "{low} {high}");
                        enclosed += 1;
                    }
                }
                if let (Some(a), Some(b), Some(c)) =
                    (p1.planar(axis), p2.planar(axis), p3.planar(axis))
                    && let Some(sign) = orient2d_poly(a, b, c).sign()
                {
                    assert_eq!(sign, orient2d_points(axis, [&p1, &p2, &p3]));
                    certified += 1;
                }
            }
        }
        assert!(enclosed > 10_000 && certified > 4_000, "{enclosed} {certified}");
    }

    /// Collinear points never get a certified nonzero sign from the planar
    /// coordinates.
    #[test]
    fn planar_coordinates_do_not_certify_a_sign_for_collinear_points() {
        let mut rng = Rng(0x7a6b_5c4d_3e2f_1001);
        for (scale, offset) in [(1.0, 0.0), (1.0e-30, 0.0), (1.0e30, 0.0), (0.5, 3.0e3)] {
            for _ in 0..500 {
                let (r, s, t) = (
                    rng.point(scale, offset),
                    rng.point(scale, offset),
                    rng.point(scale, offset),
                );
                let (p, q) = (rng.point(scale, offset), rng.point(scale, offset));
                let point = Point::new(PointDef::Lpi { p, q, r, s, t });
                let (line_a, line_b) = (Point::explicit(p), Point::explicit(q));
                for axis in 0..3 {
                    let (Some(a), Some(b), Some(c)) =
                        (line_a.planar(axis), line_b.planar(axis), point.planar(axis))
                    else {
                        continue;
                    };
                    assert!(orient2d_poly(a, b, c).sign().is_none_or(|sign| sign == 0));
                }
            }
        }
    }
}
