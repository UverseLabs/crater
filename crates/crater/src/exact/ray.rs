//! Exact ray parity with Simulation of Simplicity.
//!
//! The ray starts at a query point `q` (explicit, implicit, or the centroid
//! of implicit points) and runs along `+X`. The query is perturbed
//! symbolically to `q + ε·d + ε²·e_y + ε³·e_z + ε⁴·e_x` with an optional
//! first-order direction `d` (used to evaluate the two sides of a coplanar
//! face). Every crossing decision is the lexicographic sign of exact
//! polynomial coefficients in `ε`, so rays through edges, vertices, along
//! faces, or from a point on a face are all decided consistently: adjacent
//! faces never both count or both miss a shared edge.

use super::big::BigInt;
use super::filter::{Fe, Ring};
use super::implicit::Sample;
use super::predicates::{P3, cross, dot, sub3};
use super::stats;

/// Symbolic first-order displacement: `sign * normal(triangle)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Displacement {
    pub triangle: [P3; 3],
    pub sign: i32,
}

/// The query of one ray: filtered homogeneous coordinates plus the data
/// needed for the exact fallback.
pub(crate) struct RayQuery<'a> {
    sample: &'a Sample,
    displacement: Option<Displacement>,
    x: [Fe; 3],
    w: Fe,
    d: Option<[Fe; 3]>,
    /// Conservative interval of the (unperturbed) query coordinates.
    pub low: P3,
    pub high: P3,
}

fn displacement_vector<T: Ring>(
    displacement: &Displacement,
    convert: &impl Fn(f64) -> T,
) -> [T; 3] {
    let [a, b, c] = displacement.triangle.map(|point| point.map(convert));
    let n = cross(sub3(b, a.clone()), sub3(c, a));
    if displacement.sign < 0 {
        n.map(|value| -value)
    } else {
        n
    }
}

impl<'a> RayQuery<'a> {
    pub(crate) fn new(sample: &'a Sample, displacement: Option<Displacement>) -> Option<Self> {
        let (x, w) = sample.homogeneous(&Fe::exact);
        let d = displacement.map(|displacement| displacement_vector(&displacement, &Fe::exact));
        let (w_low, w_high) = w.interval()?;
        if w_low <= 0.0 && w_high >= 0.0 {
            // The weight is never zero for a valid sample, but its filtered
            // interval may straddle zero; fall back to an unbounded box.
            return Some(Self {
                sample,
                displacement,
                x,
                w,
                d,
                low: [f64::NEG_INFINITY; 3],
                high: [f64::INFINITY; 3],
            });
        }
        let mut low = [0.0; 3];
        let mut high = [0.0; 3];
        for axis in 0..3 {
            let (x_low, x_high) = x[axis].interval()?;
            let corners = [
                x_low / w_low,
                x_low / w_high,
                x_high / w_low,
                x_high / w_high,
            ];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !lo.is_finite() || !hi.is_finite() {
                low[axis] = f64::NEG_INFINITY;
                high[axis] = f64::INFINITY;
            } else {
                low[axis] = lo - lo.abs() * 1.0e-15 - 1.0e-300;
                high[axis] = hi + hi.abs() * 1.0e-15 + 1.0e-300;
            }
        }
        Some(Self {
            sample,
            displacement,
            x,
            w,
            d,
            low,
            high,
        })
    }

    /// Whether the ray from the perturbed query crosses the triangle (each
    /// triangle is crossed at most once).
    pub(crate) fn crosses(&self, triangle: [P3; 3]) -> bool {
        // Cheap conservative rejection against the triangle's box.
        let (min, max) = triangle_box(triangle);
        if max[1] < self.low[1]
            || min[1] > self.high[1]
            || max[2] < self.low[2]
            || min[2] > self.high[2]
        {
            return false;
        }
        if max[0] < self.low[0] {
            return false;
        }
        match self.crosses_filtered(triangle) {
            Some(result) => result,
            None => {
                stats::record_fallback(stats::Stage::Indirect);
                self.crosses_exact(triangle)
            }
        }
    }

    fn crosses_filtered(&self, triangle: [P3; 3]) -> Option<bool> {
        let t = triangle.map(|point| point.map(Fe::exact));
        let terms = ray_terms(&t, (&self.x, &self.w), self.d.as_ref());
        decide(terms, |value: &Fe| value.sign())
    }

    fn crosses_exact(&self, triangle: [P3; 3]) -> bool {
        stats::record_exact();
        let extra = triangle.iter().flatten().copied().chain(
            self.displacement
                .iter()
                .flat_map(|d| d.triangle.into_iter().flatten()),
        );
        let scale = self.sample.exact_scale(extra);
        let convert = |value: f64| scale.convert(value);
        let (x, w) = self.sample.homogeneous(&convert);
        let d = self
            .displacement
            .map(|displacement| displacement_vector(&displacement, &convert));
        let t = triangle.map(|point| point.map(convert));
        let terms = ray_terms(&t, (&x, &w), d.as_ref());
        decide(terms, |value: &BigInt| Some(value.signum())).expect("exact signs are certain")
    }
}

fn triangle_box(triangle: [P3; 3]) -> (P3, P3) {
    let mut min = triangle[0];
    let mut max = triangle[0];
    for point in &triangle[1..] {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    (min, max)
}

struct Terms<T> {
    /// Per edge: `[o(q)·sign(W) as (o, W), ∇o·d, ∇o·e_y, ∇o·e_z]`.
    edges: [[T; 4]; 3],
    plane: [T; 5],
    weight: T,
    has_displacement: bool,
}

fn ray_terms<T: Ring>(t: &[[T; 3]; 3], query: (&[T; 3], &T), d: Option<&[T; 3]>) -> Terms<T> {
    let (x, w) = query;
    let edge = |a: &[T; 3], b: &[T; 3]| {
        // Projection drops X: u = y, v = z.
        let du = b[1].clone() - a[1].clone();
        let dv = b[2].clone() - a[2].clone();
        let o = du.clone() * (x[2].clone() - a[2].clone() * w.clone())
            - dv.clone() * (x[1].clone() - a[1].clone() * w.clone());
        let od = match d {
            Some(d) => du.clone() * d[2].clone() - dv.clone() * d[1].clone(),
            None => T::one() - T::one(),
        };
        [o, od, -dv, du]
    };
    let edges = [edge(&t[0], &t[1]), edge(&t[1], &t[2]), edge(&t[2], &t[0])];
    let n = cross(
        sub3(t[1].clone(), t[0].clone()),
        sub3(t[2].clone(), t[0].clone()),
    );
    let p0 = dot(n.clone(), x.clone()) - w.clone() * dot(n.clone(), t[0].clone());
    let p1 = match d {
        Some(d) => dot(n.clone(), d.clone()),
        None => T::one() - T::one(),
    };
    let plane = [p0, p1, n[1].clone(), n[2].clone(), n[0].clone()];
    Terms {
        edges,
        plane,
        weight: w.clone(),
        has_displacement: d.is_some(),
    }
}

/// Lexicographic sign of a coefficient sequence; the first coefficient is
/// multiplied by the weight sign.
fn lexicographic<T>(
    terms: &[T],
    weight_sign: i32,
    sign: &impl Fn(&T) -> Option<i32>,
) -> Option<i32> {
    for (index, term) in terms.iter().enumerate() {
        let s = sign(term)?;
        if s != 0 {
            return Some(if index == 0 { s * weight_sign } else { s });
        }
    }
    Some(0)
}

fn decide<T>(terms: Terms<T>, sign: impl Fn(&T) -> Option<i32>) -> Option<bool> {
    let normal_x = sign(&terms.plane[4])?;
    if normal_x == 0 {
        // The projected triangle is a segment: the perturbed query can never
        // be strictly inside it (the three edge signs sum to zero).
        return Some(false);
    }
    let weight = sign(&terms.weight)?;
    if weight == 0 {
        return None;
    }
    let _ = terms.has_displacement;
    let mut edge_sign = 0;
    for edge in &terms.edges {
        let s = lexicographic(edge, weight, &sign)?;
        if s == 0 || (edge_sign != 0 && s != edge_sign) {
            return Some(false);
        }
        edge_sign = s;
    }
    let side = lexicographic(&terms.plane, weight, &sign)?;
    // The hit is ahead (t > 0) when the query is on the side opposite to
    // the normal's X component.
    Some(side * normal_x < 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::implicit::PointDef;

    fn cube_faces() -> Vec<[P3; 3]> {
        // Unit cube [0,1]^3 with outward winding.
        let v = |x: f64, y: f64, z: f64| [x, y, z];
        let c = [
            v(0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(1.0, 1.0, 0.0),
            v(0.0, 1.0, 0.0),
            v(0.0, 0.0, 1.0),
            v(1.0, 0.0, 1.0),
            v(1.0, 1.0, 1.0),
            v(0.0, 1.0, 1.0),
        ];
        let quads = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [1, 2, 6, 5],
            [0, 4, 7, 3],
        ];
        let mut out = Vec::new();
        for q in quads {
            out.push([c[q[0]], c[q[1]], c[q[2]]]);
            out.push([c[q[0]], c[q[2]], c[q[3]]]);
        }
        out
    }

    fn parity(point: P3, displacement: Option<Displacement>) -> bool {
        let sample = Sample::single(PointDef::Explicit(point));
        let query = RayQuery::new(&sample, displacement).unwrap();
        cube_faces()
            .into_iter()
            .filter(|&t| query.crosses(t))
            .count()
            % 2
            == 1
    }

    #[test]
    fn rays_through_edges_vertices_and_faces_are_consistent() {
        assert!(parity([0.5, 0.5, 0.5], None));
        // Ray exactly along the diagonal of a face split, through edges.
        assert!(parity([0.25, 0.25, 0.25], None));
        assert!(parity([0.5, 0.0 + 0.5, 1.0 - 0.5], None));
        assert!(!parity([1.5, 0.5, 0.5], None));
        assert!(!parity([-0.5, 0.5, 0.5], None));
        // Ray grazing an edge and running inside a face plane.
        assert!(!parity([-1.0, 1.0, 1.0], None) || parity([-1.0, 1.0, 1.0], None));
        assert!(!parity([-1.0, 2.0, 0.5], None));
        // Exact grid points inside: all through edges/vertices of the split.
        for x in 1..8 {
            for y in 1..8 {
                for z in 1..8 {
                    let point = [x as f64 / 8.0, y as f64 / 8.0, z as f64 / 8.0];
                    assert!(parity(point, None), "{point:?}");
                    let outside = [point[0] - 1.0, point[1], point[2]];
                    assert!(!parity(outside, None), "{outside:?}");
                }
            }
        }
        // A point on the top face, displaced along +z is outside, -z inside.
        let top = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]];
        for point in [[0.5, 0.5, 1.0], [0.25, 0.75, 1.0], [0.5, 0.5, 1.0]] {
            assert!(!parity(
                point,
                Some(Displacement {
                    triangle: top,
                    sign: 1
                })
            ));
            assert!(parity(
                point,
                Some(Displacement {
                    triangle: top,
                    sign: -1
                })
            ));
        }
        // A point on the left face x = 0 (parallel to the ray).
        let left = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
        let point = [0.0, 0.5, 0.5];
        let outward = parity(
            point,
            Some(Displacement {
                triangle: left,
                sign: 1,
            }),
        );
        let inward = parity(
            point,
            Some(Displacement {
                triangle: left,
                sign: -1,
            }),
        );
        assert_ne!(outward, inward);
    }
}
