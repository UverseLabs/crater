//! Squared point-to-triangle distances as ratios over dyadic source inputs.
//! The forward-error filter certifies feature decisions and value intervals.
//! Ambiguous signs, overlapping intervals and f32 rounding boundaries use
//! the same expressions over integers.

use crate::exact::big::{BigInt, ScaledInputs};
use crate::exact::filter::Ring;
use crate::exact::predicates::{cross, dot, fe3, sub3};
use std::cmp::Ordering;

mod fast;

struct Ratio<T> {
    numerator: T,
    denominator: T,
}

impl<T: Ring> Ratio<T> {
    fn difference(&self, other: &Self) -> T {
        self.numerator.clone() * other.denominator.clone()
            - other.numerator.clone() * self.denominator.clone()
    }
}

fn square<T: Ring>(v: &[T; 3]) -> T {
    dot(v.clone(), v.clone())
}

fn edge_distance<T: Ring>(
    edge: &[T; 3],
    offset: &[T; 3],
    sign: &impl Fn(&T) -> Option<i32>,
) -> Option<Ratio<T>> {
    let along = dot(edge.clone(), offset.clone());
    if sign(&along)? <= 0 {
        return Some(Ratio {
            numerator: square(offset),
            denominator: T::one(),
        });
    }
    let length = square(edge);
    if sign(&(along - length.clone()))? >= 0 {
        return Some(Ratio {
            numerator: square(&sub3(offset.clone(), edge.clone())),
            denominator: T::one(),
        });
    }
    Some(Ratio {
        numerator: square(&cross(edge.clone(), offset.clone())),
        denominator: length,
    })
}

fn distance_ratio<T: Ring>(
    point: [T; 3],
    [a, b, c]: [[T; 3]; 3],
    sign: impl Fn(&T) -> Option<i32>,
) -> Option<(Ratio<T>, bool)> {
    let edges = [
        sub3(b.clone(), a.clone()),
        sub3(c.clone(), b.clone()),
        sub3(a.clone(), c.clone()),
    ];
    let offsets = [a, b, c].map(|v| sub3(point.clone(), v));
    let normal = cross(edges[0].clone(), edges[1].clone());
    let area_squared = square(&normal);
    let height = dot(normal.clone(), offsets[0].clone());
    let negative = sign(&height)? < 0;
    if sign(&area_squared)? > 0 {
        // Projection onto the face removes a multiple of the normal; its
        // contribution to each edge's in-plane half-space is exactly zero.
        let mut inside = true;
        for (edge, offset) in edges.iter().zip(&offsets) {
            let halfspace = dot(normal.clone(), cross(edge.clone(), offset.clone()));
            if sign(&halfspace)? < 0 {
                inside = false;
                break;
            }
        }
        if inside {
            return Some((
                Ratio {
                    numerator: height.clone() * height,
                    denominator: area_squared,
                },
                negative,
            ));
        }
    }
    let mut best = edge_distance(&edges[0], &offsets[0], &sign)?;
    for i in 1..3 {
        let other = edge_distance(&edges[i], &offsets[i], &sign)?;
        if sign(&other.difference(&best))? < 0 {
            best = other;
        }
    }
    Some((best, negative))
}

fn exact_ratio(
    point: [f64; 3],
    corners: [[f64; 3]; 3],
    scale: &ScaledInputs,
) -> (Ratio<BigInt>, bool) {
    let convert = |p: [f64; 3]| p.map(|v| scale.convert(v));
    distance_ratio(convert(point), corners.map(convert), |x| Some(x.signum())).unwrap()
}

#[cold]
pub(super) fn compare(point: [f64; 3], left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> Ordering {
    let values = point
        .into_iter()
        .chain(left.into_iter().flatten())
        .chain(right.into_iter().flatten());
    let scale = ScaledInputs::new(values);
    let (a, _) = exact_ratio(point, left, &scale);
    let (b, _) = exact_ratio(point, right, &scale);
    a.difference(&b).signum().cmp(&0)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Distance {
    pub lower_squared: f64,
    pub upper_squared: f64,
    pub value: f32,
    pub negative: bool,
    /// A strictly certified closest feature. Incident facets can share
    /// this feature and prove an exact distance tie without integer replay.
    pub feature: Feature,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Feature {
    Vertex(usize),
    Edge(usize, usize),
    Other,
}

impl Feature {
    pub(super) fn same(self, a: &[[f32; 3]; 3], other: Self, b: &[[f32; 3]; 3]) -> bool {
        match (self, other) {
            (Self::Vertex(i), Self::Vertex(j)) => a[i] == b[j],
            (Self::Edge(i, j), Self::Edge(k, l)) => {
                (a[i] == b[k] && a[j] == b[l]) || (a[i] == b[l] && a[j] == b[k])
            }
            _ => false,
        }
    }
}

pub(super) fn project(point: [f64; 3], corners: [[f64; 3]; 3]) -> Distance {
    if let Some(distance) = fast::project(point, corners) {
        return distance;
    }
    if let Some((r, negative)) = distance_ratio(fe3(point), corners.map(fe3), |x| x.sign())
        && let (Some((nl, nh)), Some((dl, dh))) = (r.numerator.interval(), r.denominator.interval())
        && dl > 0.0
    {
        let lower_squared = (nl.max(0.0) / dh).next_down().max(0.0);
        let upper_squared = (nh / dl).next_up();
        let low = lower_squared.sqrt().next_down().max(0.0) as f32;
        let high = upper_squared.sqrt().next_up() as f32;
        if low == high {
            return Distance {
                lower_squared,
                upper_squared,
                value: low,
                negative,
                feature: Feature::Other,
            };
        }
    }
    exact_project(point, corners)
}

#[cold]
fn exact_project(point: [f64; 3], corners: [[f64; 3]; 3]) -> Distance {
    let scale = ScaledInputs::new(point.into_iter().chain(corners.into_iter().flatten()));
    let (ratio, negative) = exact_ratio(point, corners, &scale);
    if ratio.numerator.is_zero() {
        return Distance {
            lower_squared: 0.0,
            upper_squared: 0.0,
            value: 0.0,
            negative,
            feature: Feature::Other,
        };
    }
    // Compare to an exact squared threshold in the same world coordinates.
    let cmp = |threshold: f64| {
        let (mantissa, exponent, _) = crate::exact::big::decompose(threshold).unwrap();
        let m = BigInt::from_i128(i128::from(mantissa));
        let rhs = ratio.denominator.mul_ref(&m.mul_ref(&m));
        let shift = 2 * (scale.shift - exponent);
        if shift >= 0 {
            ratio.numerator.shl(shift as u32).sub_ref(&rhs).signum()
        } else {
            ratio.numerator.sub_ref(&rhs.shl((-shift) as u32)).signum()
        }
    };
    // Nonnegative f32 encodings are ordered. Find neighboring representable
    // distances, then decide their exact midpoint and ties-to-even.
    let mut lo = 0_u32;
    let mut hi = f32::INFINITY.to_bits();
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if cmp(f64::from(f32::from_bits(mid))) < 0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let low = f64::from(f32::from_bits(lo));
    let high = if hi == f32::INFINITY.to_bits() {
        2_f64.powi(128)
    } else {
        f64::from(f32::from_bits(hi))
    };
    let side = cmp((low + high) * 0.5);
    let value = f32::from_bits(if side > 0 || (side == 0 && hi & 1 == 0) {
        hi
    } else {
        lo
    });
    Distance {
        lower_squared: low * low,
        upper_squared: if hi == f32::INFINITY.to_bits() {
            f64::INFINITY
        } else {
            high * high
        },
        value,
        negative,
        feature: Feature::Other,
    }
}
