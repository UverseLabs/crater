//! Exact point containment for triangle soups: ray parity (`EvenOdd`) and
//! winding numbers decided with exact predicates and Simulation of
//! Simplicity, with no offsets and no epsilons.
//!
//! **Rule.** The query point `q` is perturbed symbolically to
//! `q' = q + (ε, ε², ε³)` with `ε → 0⁺`, and the ray is the `+X` axis from
//! `q'`. A triangle `abc` is crossed when the projection of `q'` onto the YZ
//! plane lies strictly inside the projected triangle and the triangle's
//! plane meets the ray at `x > q'.x`. Every such decision is the sign of an
//! [`orient2d`] or [`orient3d`] determinant on the exact input coordinates;
//! when a determinant is exactly zero, the sign of its leading `ε` term
//! decides. Consequences:
//! - the perturbed ray never passes through a projected edge or vertex, so
//!   at a shared edge exactly one of the two triangles is crossed (the two
//!   edge signs are exact negatives of each other): the count is watertight;
//! - triangles parallel to the ray (zero projected area) are never crossed;
//! - a point exactly on the surface is classified as if displaced by an
//!   infinitesimal `(+x, +y, +z)` step, consistently for every triangle.
//!
//! The crossing's winding contribution is the sign of the triangle normal's
//! X component (`+1` when the ray leaves through the triangle's front side
//! of a counterclockwise, outward-oriented mesh), so the same traversal
//! yields the exact parity and the exact winding number.

use glam::Vec3;

use crate::exact_predicates::{orient2d, orient3d, sign};

/// `f32` coordinates widened to `f64` (exact).
#[inline]
pub(crate) fn widen(point: Vec3) -> [f64; 3] {
    [
        f64::from(point.x),
        f64::from(point.y),
        f64::from(point.z),
    ]
}

/// Sign of `orient2d` of the perturbed query and the projected edge `a, b`
/// in the YZ plane (`y` as the first coordinate), never zero unless the
/// projected edge has zero length.
#[inline]
pub(crate) fn perturbed_edge_sign(q: [f64; 3], a: [f64; 3], b: [f64; 3]) -> i32 {
    let exact = sign(orient2d([q[1], q[2]], [a[1], a[2]], [b[1], b[2]]));
    if exact != 0 {
        return exact;
    }
    // d/d(q.y) of (q - b).y (a - b).z - (q - b).z (a - b).y is (a - b).z,
    // then d/d(q.z) is (b - a).y; exact comparisons give their signs.
    if a[2] != b[2] {
        return if a[2] > b[2] { 1 } else { -1 };
    }
    if a[1] != b[1] {
        return if b[1] > a[1] { 1 } else { -1 };
    }
    0
}

/// The winding contribution of triangle `abc` to the `+X` ray from the
/// perturbed `q`: `0` when the ray misses it, otherwise the sign of the
/// triangle normal's X component.
#[inline]
pub(crate) fn plus_x_crossing(q: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> i32 {
    // Exact bounding rejects: a strictly separated perturbed point stays
    // separated, and a plane crossing lies inside the triangle's X range.
    if (q[1] < a[1] && q[1] < b[1] && q[1] < c[1])
        || (q[1] > a[1] && q[1] > b[1] && q[1] > c[1])
        || (q[2] < a[2] && q[2] < b[2] && q[2] < c[2])
        || (q[2] > a[2] && q[2] > b[2] && q[2] > c[2])
        || (q[0] > a[0] && q[0] > b[0] && q[0] > c[0])
    {
        return 0;
    }
    let side = perturbed_edge_sign(q, a, b);
    if side == 0
        || perturbed_edge_sign(q, b, c) != side
        || perturbed_edge_sign(q, c, a) != side
    {
        return 0;
    }
    // Inside the projection, `side` is the sign of the normal's X
    // component. The plane meets the ray ahead of q' when orient3d(a, b, c,
    // q') has that sign; its ε term is -n.x, so a point on the plane sees
    // the crossing behind it.
    let depth = match sign(orient3d(a, b, c, q)) {
        0 => -side,
        exact => exact,
    };
    if depth == side { side } else { 0 }
}

/// Whether a closed box can hold a triangle the `+X` ray from the perturbed
/// `q` crosses (exact comparisons; conservative at the boundary).
#[inline]
pub(crate) fn box_meets_plus_x(q: Vec3, minimum: Vec3, maximum: Vec3) -> bool {
    q.y >= minimum.y && q.y <= maximum.y && q.z >= minimum.z && q.z <= maximum.z && q.x <= maximum.x
}

/// Whether `q` lies in the closed box (exact comparisons).
#[inline]
pub(crate) fn in_closed_box(q: Vec3, minimum: Vec3, maximum: Vec3) -> bool {
    q.cmpge(minimum).all() && q.cmple(maximum).all()
}

/// Exact crossing count (parity) and winding number of the `+X` ray.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExactCrossings {
    pub count: u32,
    pub winding: i64,
}

impl ExactCrossings {
    #[inline]
    pub(crate) fn add(&mut self, contribution: i32) {
        if contribution != 0 {
            self.count = self.count.wrapping_add(1);
            self.winding += i64::from(contribution);
        }
    }

    #[inline]
    pub(crate) fn odd(self) -> bool {
        self.count & 1 == 1
    }
}

/// Brute-force exact crossings over every triangle (test reference).
#[cfg(test)]
pub(crate) fn brute_force_crossings(
    q: Vec3,
    triangles: impl IntoIterator<Item = [Vec3; 3]>,
) -> ExactCrossings {
    let q = widen(q);
    let mut crossings = ExactCrossings::default();
    for [a, b, c] in triangles {
        crossings.add(plus_x_crossing(q, widen(a), widen(b), widen(c)));
    }
    crossings
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> Vec<[Vec3; 3]> {
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let corners = [
            v(0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(1.0, 1.0, 0.0),
            v(0.0, 1.0, 0.0),
            v(0.0, 0.0, 1.0),
            v(1.0, 0.0, 1.0),
            v(1.0, 1.0, 1.0),
            v(0.0, 1.0, 1.0),
        ];
        // Outward counterclockwise faces.
        let faces: [[usize; 3]; 12] = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        faces
            .iter()
            .map(|f| [corners[f[0]], corners[f[1]], corners[f[2]]])
            .collect()
    }

    #[test]
    fn lattice_points_on_a_cube_are_classified_consistently() {
        let mesh = cube();
        // Every point of a lattice that hits faces, edges and vertices of
        // the unit cube exactly: inside iff in [0, 1)^3 (the +x, +y, +z
        // perturbation pushes boundary points of the max faces out).
        for i in -2..=6 {
            for j in -2..=6 {
                for k in -2..=6 {
                    let p = Vec3::new(i as f32, j as f32, k as f32) * 0.25;
                    let crossings = brute_force_crossings(p, mesh.iter().copied());
                    let inside = (0.0..1.0).contains(&p.x)
                        && (0.0..1.0).contains(&p.y)
                        && (0.0..1.0).contains(&p.z);
                    assert_eq!(crossings.odd(), inside, "{p:?}");
                    assert_eq!(crossings.winding, i64::from(inside), "{p:?}");
                }
            }
        }
    }

    #[test]
    fn rays_through_shared_edges_and_vertices_count_once() {
        // An octahedron: the +x ray from points on its axis passes exactly
        // through a vertex shared by four triangles; rays at y = z pass
        // through shared edges.
        let p = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let (xp, xn, yp, yn, zp, zn) = (
            p(1.0, 0.0, 0.0),
            p(-1.0, 0.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, -1.0, 0.0),
            p(0.0, 0.0, 1.0),
            p(0.0, 0.0, -1.0),
        );
        let mesh = [
            [xp, yp, zp],
            [yp, xn, zp],
            [xn, yn, zp],
            [yn, xp, zp],
            [yp, xp, zn],
            [xn, yp, zn],
            [yn, xn, zn],
            [xp, yn, zn],
        ];
        for q in [
            p(0.0, 0.0, 0.0),
            p(-0.5, 0.0, 0.0),
            p(0.0, 0.25, 0.25),
            p(0.0, -0.25, 0.25),
            p(0.2, 0.0, 0.3),
        ] {
            let crossings = brute_force_crossings(q, mesh.iter().copied());
            assert_eq!(crossings.count, 1, "{q:?}");
            assert_eq!(crossings.winding, 1, "{q:?}");
        }
        for q in [p(-2.0, 0.0, 0.0), p(0.0, 2.0, 0.0), p(2.0, 0.0, 0.0)] {
            assert_eq!(brute_force_crossings(q, mesh.iter().copied()).count & 1, 0);
        }
    }

    #[test]
    fn far_offset_meshes_keep_exact_parity() {
        let offset = Vec3::splat(3.0e6);
        let mesh: Vec<_> = cube()
            .into_iter()
            .map(|t| t.map(|v| v + offset))
            .collect();
        for q in [
            offset + Vec3::splat(0.5),
            offset,
            offset + Vec3::new(1.0, 0.5, 0.5),
            offset + Vec3::new(0.5, 0.5, 1.0),
            offset + Vec3::new(0.25, 0.0, 0.75),
        ] {
            let local = q - offset;
            let inside = (0.0..1.0).contains(&local.x)
                && (0.0..1.0).contains(&local.y)
                && (0.0..1.0).contains(&local.z);
            assert_eq!(
                brute_force_crossings(q, mesh.iter().copied()).odd(),
                inside,
                "{local:?}"
            );
        }
    }
}
