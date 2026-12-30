//! Exact embedding check of an offset output.
//!
//! Every geometric decision is the sign of an exact orientation predicate
//! (Shewchuk's adaptive `orient2d` / `orient3d`: a floating-point filter
//! with an exact expansion fallback). Mesh coordinates are `f32`, so their
//! `f64` images and every expansion term stay far from overflow and
//! underflow, and each sign is the sign of the true determinant. No
//! tolerance, epsilon or rounded intersection point enters a decision.
//!
//! The surface is the geometric one: vertices with identical coordinates are
//! the same point, whether or not they share an index (attribute seams,
//! duplicated boundary-wall rails). Two triangles may meet exactly in their
//! shared corner points and shared edges; any other common point is an
//! intersection. Contacts are decided on closed triangles and are never
//! perturbed away: a touching vertex or a coplanar overlap is reported, as a
//! `DegenerateContact`, because an embedding certificate must not depend on
//! a symbolic perturbation that could resolve a real contact to "disjoint".
//!
//! Exactly degenerate output triangles (collinear or coincident corners)
//! are not embedded 2-cells. They are reported separately and excluded from
//! the pair tests, whose predicates assume a supporting plane.
//!
//! The candidate pairs are every pair of triangles sharing a vertex index
//! (from the output topology) plus every pair of index-disjoint triangles
//! whose exact `f32` boxes overlap inclusively. Two triangles with a common
//! point always have overlapping boxes, so this candidate set is complete.

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::Mesh;
use crate::offset::{OffsetIntersectionKind, OffsetTriangleIntersection};

/// Below this many triangles (or pairs) the check stays on the calling
/// thread: entering the thread pool costs more than the work.
#[cfg_attr(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")), allow(dead_code))]
const PARALLEL_MIN: usize = 8192;

/// Shewchuk-style exact predicates on `f64` coordinates. The sign of the
/// result is exact; its magnitude is only an approximation of the
/// determinant. Kept small and self-contained so it can join a shared exact
/// core later.
pub(crate) mod predicates {
    /// Positive when `c` lies to the left of the directed line `a -> b`,
    /// negative to the right, zero when collinear. Exact sign.
    #[inline]
    pub(crate) fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
        robust::orient2d(
            robust::Coord { x: a[0], y: a[1] },
            robust::Coord { x: b[0], y: b[1] },
            robust::Coord { x: c[0], y: c[1] },
        )
    }

    /// Positive when `d` lies below the plane through `a`, `b`, `c` (seen
    /// from above, `a`, `b`, `c` are counterclockwise), negative above,
    /// zero when coplanar. Exact sign.
    #[inline]
    pub(crate) fn orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
        let point = |p: [f64; 3]| robust::Coord3D {
            x: p[0],
            y: p[1],
            z: p[2],
        };
        robust::orient3d(point(a), point(b), point(c), point(d))
    }
}

type Point = [f64; 3];
type Point2 = [f64; 2];

#[inline]
fn sign(value: f64) -> i8 {
    if value > 0.0 {
        1
    } else if value < 0.0 {
        -1
    } else {
        0
    }
}

#[inline]
fn o3(a: Point, b: Point, c: Point, d: Point) -> i8 {
    sign(predicates::orient3d(a, b, c, d))
}

#[inline]
fn o2(a: Point2, b: Point2, c: Point2) -> i8 {
    sign(predicates::orient2d(a, b, c))
}

/// Shewchuk's first-stage orient3d error bound, `(7 + 56e)e` with
/// `e = 2^-53`.
const ORIENT3D_BOUND: f64 = (7.0 + 56.0 * (f64::EPSILON * 0.5)) * (f64::EPSILON * 0.5);

/// The supporting plane of a triangle `t`, prepared for many side tests:
/// `side(x)` is exactly `sign(orient3d(t0, t1, t2, x))`.
///
/// It evaluates `det[x - t0, t1 - t0, t2 - t0]` (which is `-orient3d(t0,
/// t1, t2, x)`) as the sum over `k` of `(x - t0)_k * m_k`, with the
/// cofactors `m` of `t` precomputed. That is Shewchuk's orient3d expression
/// on the transposed matrix (the same rounded differences, products and
/// three-term sum), so his first-stage bound `ORIENT3D_BOUND * permanent`
/// holds unchanged; a result inside it falls back to the adaptive exact
/// predicate.
struct Plane {
    t: [Point; 3],
    cofactor: [f64; 3],
    weight: [f64; 3],
}

impl Plane {
    #[inline]
    fn new(t: [Point; 3]) -> Self {
        let b: Point = std::array::from_fn(|k| t[1][k] - t[0][k]);
        let c: Point = std::array::from_fn(|k| t[2][k] - t[0][k]);
        Self {
            t,
            cofactor: [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ],
            weight: [
                (b[1] * c[2]).abs() + (b[2] * c[1]).abs(),
                (b[2] * c[0]).abs() + (b[0] * c[2]).abs(),
                (b[0] * c[1]).abs() + (b[1] * c[0]).abs(),
            ],
        }
    }

    /// Exactly `sign(orient3d(t0, t1, t2, x))`.
    #[inline]
    fn side(&self, x: Point) -> i8 {
        let a: Point = std::array::from_fn(|k| x[k] - self.t[0][k]);
        let det = a[0] * self.cofactor[0] + a[1] * self.cofactor[1] + a[2] * self.cofactor[2];
        let permanent =
            a[0].abs() * self.weight[0] + a[1].abs() * self.weight[1] + a[2].abs() * self.weight[2];
        let bound = ORIENT3D_BOUND * permanent;
        if det > bound {
            -1
        } else if -det > bound {
            1
        } else {
            o3(self.t[0], self.t[1], self.t[2], x)
        }
    }
}

/// The projection dropping `axis`.
#[inline]
fn project(point: Point, axis: usize) -> Point2 {
    match axis {
        0 => [point[1], point[2]],
        1 => [point[2], point[0]],
        _ => [point[0], point[1]],
    }
}

/// A coordinate projection that is injective on the plane of a triangle:
/// the projected orientation equals a component of the (exact) normal, so
/// it is non-zero exactly when that component is. `None` for an exactly
/// degenerate (collinear or coincident) triangle.
#[inline]
fn plane_axis(triangle: [Point; 3]) -> Option<usize> {
    (0..3).rev().find(|&axis| {
        o2(
            project(triangle[0], axis),
            project(triangle[1], axis),
            project(triangle[2], axis),
        ) != 0
    })
}

/// `r` on the closed segment `p q`, given that the three are collinear.
#[inline]
fn within_box_2d(p: Point2, q: Point2, r: Point2) -> bool {
    (0..2).all(|axis| p[axis].min(q[axis]) <= r[axis] && r[axis] <= p[axis].max(q[axis]))
}

/// Closed 2D segments `p q` and `r s` share a point.
fn segments_meet_2d(p: Point2, q: Point2, r: Point2, s: Point2) -> bool {
    let d1 = o2(r, s, p);
    let d2 = o2(r, s, q);
    let d3 = o2(p, q, r);
    let d4 = o2(p, q, s);
    if d1 * d2 < 0 && d3 * d4 < 0 {
        return true;
    }
    (d1 == 0 && within_box_2d(r, s, p))
        || (d2 == 0 && within_box_2d(r, s, q))
        || (d3 == 0 && within_box_2d(p, q, r))
        || (d4 == 0 && within_box_2d(p, q, s))
}

/// `p` in the closed 2D triangle `t` (non-degenerate).
fn point_in_triangle_2d(p: Point2, t: [Point2; 3]) -> bool {
    let s0 = o2(t[0], t[1], p);
    let s1 = o2(t[1], t[2], p);
    let s2 = o2(t[2], t[0], p);
    (s0 >= 0 && s1 >= 0 && s2 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Hit {
    None,
    /// A common point whose every witness involves a zero orientation.
    Degenerate,
    /// The segment passes strictly through the triangle's interior, from
    /// strictly one side of its plane to strictly the other.
    Proper,
}

/// Closed segment `p q` against the closed non-degenerate triangle
/// `plane.t`, whose injective projection axis is `axis`.
fn segment_triangle(p: Point, q: Point, plane: &Plane, axis: usize) -> Hit {
    let t = plane.t;
    let op = plane.side(p);
    let oq = plane.side(q);
    if op == oq && op != 0 {
        return Hit::None;
    }
    if op == 0 && oq == 0 {
        // Coplanar: compare in the injective projection.
        let (p2, q2) = (project(p, axis), project(q, axis));
        let t2 = t.map(|point| project(point, axis));
        let meets = point_in_triangle_2d(p2, t2)
            || point_in_triangle_2d(q2, t2)
            || (0..3).any(|edge| segments_meet_2d(p2, q2, t2[edge], t2[(edge + 1) % 3]));
        return if meets { Hit::Degenerate } else { Hit::None };
    }
    // The line crosses the plane once, inside the closed segment. The
    // crossing is in the closed triangle when no two edge orientations of
    // the line are strictly opposite.
    let s0 = o3(p, q, t[0], t[1]);
    let s1 = o3(p, q, t[1], t[2]);
    let s2 = o3(p, q, t[2], t[0]);
    if (s0 >= 0 && s1 >= 0 && s2 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0) {
        if op != 0 && oq != 0 && s0 != 0 && s1 != 0 && s2 != 0 {
            Hit::Proper
        } else {
            Hit::Degenerate
        }
    } else {
        Hit::None
    }
}

/// Every vertex strictly on one side of `plane`.
#[inline]
fn strictly_one_side(plane: &Plane, points: &[Point]) -> bool {
    let first = plane.side(points[0]);
    first != 0 && points[1..].iter().all(|&point| plane.side(point) == first)
}

/// Closed non-degenerate triangles with no common corner point.
fn disjoint_corner_contact(plane_a: &Plane, b: [Point; 3], axes: [usize; 2]) -> Hit {
    let a = plane_a.t;
    if strictly_one_side(plane_a, &b) {
        return Hit::None;
    }
    let plane_b = Plane::new(b);
    if strictly_one_side(&plane_b, &a) {
        return Hit::None;
    }
    // A common point of two triangles exists exactly when an edge of one
    // meets the other: the intersection is convex and its extreme points
    // lie on edges.
    let mut best = Hit::None;
    for edge in 0..3 {
        best = best.max(segment_triangle(a[edge], a[(edge + 1) % 3], &plane_b, axes[1]));
        if best == Hit::Proper {
            return best;
        }
    }
    for edge in 0..3 {
        best = best.max(segment_triangle(b[edge], b[(edge + 1) % 3], plane_a, axes[0]));
        if best == Hit::Proper {
            return best;
        }
    }
    best
}

/// The ray from `v` through `x` starts inside the closed wedge of the
/// triangle `(v, c, d)` (non-degenerate, injective axis `axis`), whose
/// supporting plane is `plane` (any cyclic rotation of `(v, c, d)`).
fn ray_enters_wedge(v: Point, x: Point, c: Point, d: Point, plane: &Plane, axis: usize) -> bool {
    if plane.side(x) != 0 {
        return false;
    }
    let (v2, x2, c2, d2) = (
        project(v, axis),
        project(x, axis),
        project(c, axis),
        project(d, axis),
    );
    // The wedge is the intersection of the closed half-plane of line v-c
    // containing d and the closed half-plane of line v-d containing c.
    let side_c = o2(v2, c2, x2);
    let side_d = o2(v2, d2, x2);
    (side_c == 0 || side_c == o2(v2, c2, d2)) && (side_d == 0 || side_d == o2(v2, d2, c2))
}

/// Triangles `(v, a, b)` and `(v, c, d)` that share exactly the corner
/// point `v` meet in a point other than `v`. `plane_a` is the plane of the
/// first triangle (any cyclic rotation of its corners).
fn shared_corner_overlap(
    [v, a, b]: [Point; 3],
    [_, c, d]: [Point; 3],
    plane_a: &Plane,
    axes: [usize; 2],
) -> bool {
    // Both triangles contain the apex, so either one strictly on one side of
    // the other's plane (apart from the apex) meets it only there.
    let oc = plane_a.side(c);
    if oc != 0 && plane_a.side(d) == oc {
        return false;
    }
    let plane_b = Plane::new([v, c, d]);
    let oa = plane_b.side(a);
    if oa != 0 && plane_b.side(b) == oa {
        return false;
    }
    // An extreme point of the convex intersection other than v lies on an
    // edge: the far edge of either triangle, or a v-edge leaving v into the
    // other triangle's wedge.
    segment_triangle(a, b, &plane_b, axes[1]) != Hit::None
        || segment_triangle(c, d, plane_a, axes[0]) != Hit::None
        || ray_enters_wedge(v, a, c, d, &plane_b, axes[1])
        || ray_enters_wedge(v, b, c, d, &plane_b, axes[1])
        || ray_enters_wedge(v, c, a, b, plane_a, axes[0])
        || ray_enters_wedge(v, d, a, b, plane_a, axes[0])
}

/// Triangles `(u, w, a)` and `(u, w, c)` sharing the edge `u w` fold onto
/// each other: coplanar with both apexes on the same side of the edge.
/// `plane_a` is the plane of the first triangle.
fn shared_edge_fold(
    u: Point,
    w: Point,
    a: Point,
    c: Point,
    plane_a: &Plane,
    axis_a: usize,
) -> bool {
    if plane_a.side(c) != 0 {
        return false;
    }
    let (u2, w2) = (project(u, axis_a), project(w, axis_a));
    o2(u2, w2, project(a, axis_a)) == o2(u2, w2, project(c, axis_a))
}

/// `classify_with_plane` for two corner triangles.
#[cfg(test)]
fn classify_pair(
    a: [Point; 3],
    b: [Point; 3],
    axes: [usize; 2],
) -> Option<OffsetIntersectionKind> {
    classify_with_plane(&Plane::new(a), b, axes)
}

/// The exact contact class of the non-degenerate triangles `plane_a.t` and
/// `b` (injective projection axes `axes`), or `None` when they meet only in
/// their shared corners and edges.
fn classify_with_plane(
    plane_a: &Plane,
    b: [Point; 3],
    axes: [usize; 2],
) -> Option<OffsetIntersectionKind> {
    let a = plane_a.t;
    // Corner correspondences by exact coordinates; corners of a
    // non-degenerate triangle are distinct, so the matching is injective.
    let mut matched_a = [usize::MAX; 3];
    let mut shared = 0;
    for (i, &corner) in a.iter().enumerate() {
        if let Some(j) = b.iter().position(|&other| other == corner) {
            matched_a[i] = j;
            shared += 1;
        }
    }
    match shared {
        0 => match disjoint_corner_contact(plane_a, b, axes) {
            Hit::None => None,
            Hit::Degenerate => Some(OffsetIntersectionKind::DegenerateContact),
            Hit::Proper => Some(OffsetIntersectionKind::Crossing),
        },
        1 => {
            let i = matched_a.iter().position(|&j| j != usize::MAX).unwrap();
            let j = matched_a[i];
            let rotated_a = [a[i], a[(i + 1) % 3], a[(i + 2) % 3]];
            let rotated_b = [b[j], b[(j + 1) % 3], b[(j + 2) % 3]];
            shared_corner_overlap(rotated_a, rotated_b, plane_a, axes)
                .then_some(OffsetIntersectionKind::SharedCornerOverlap)
        }
        2 => {
            let apex_a = matched_a.iter().position(|&j| j == usize::MAX).unwrap();
            let apex_b = (0..3).find(|j| !matched_a.contains(j)).unwrap();
            let u = a[(apex_a + 1) % 3];
            let w = a[(apex_a + 2) % 3];
            shared_edge_fold(u, w, a[apex_a], b[apex_b], plane_a, axes[0])
                .then_some(OffsetIntersectionKind::SharedEdgeFold)
        }
        _ => Some(OffsetIntersectionKind::CoincidentFacets),
    }
}

/// Vertex-to-triangle incidence of a fixed output topology and its count of
/// index-adjacent triangle pairs. Built once per topology.
#[derive(Clone, Debug)]
pub(crate) struct TriangleAdjacency {
    triangles: Vec<[u32; 3]>,
    offsets: Vec<u32>,
    incident: Vec<u32>,
    pairs: usize,
}

impl TriangleAdjacency {
    pub(crate) fn new(mesh: &Mesh) -> Self {
        let triangles = mesh.triangles().to_vec();
        let mut offsets = vec![0u32; mesh.vertex_count() + 1];
        for triangle in &triangles {
            for &vertex in triangle {
                offsets[vertex as usize + 1] += 1;
            }
        }
        for vertex in 0..mesh.vertex_count() {
            offsets[vertex + 1] += offsets[vertex];
        }
        let mut cursor = offsets.clone();
        let mut incident = vec![0u32; offsets[mesh.vertex_count()] as usize];
        for (index, triangle) in triangles.iter().enumerate() {
            for &vertex in triangle {
                // A repeated index lists the triangle once per corner; the
                // neighbor enumeration deduplicates.
                incident[cursor[vertex as usize] as usize] = index as u32;
                cursor[vertex as usize] += 1;
            }
        }
        let mut adjacency = Self {
            triangles,
            offsets,
            incident,
            pairs: 0,
        };
        let count = |index: usize| {
            let mut neighbors = 0;
            adjacency.for_each_later_neighbor(index, |_| neighbors += 1);
            neighbors
        };
        let triangles = adjacency.triangles.len();
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let pairs = if triangles >= PARALLEL_MIN {
            (0..triangles).into_par_iter().map(count).sum()
        } else {
            (0..triangles).map(count).sum()
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let pairs = (0..triangles).map(count).sum();
        adjacency.pairs = pairs;
        adjacency
    }

    pub(crate) fn matches(&self, mesh: &Mesh) -> bool {
        self.triangles.as_slice() == mesh.triangles()
    }

    /// Unordered pairs of distinct triangles sharing a vertex index.
    pub(crate) fn pair_count(&self) -> usize {
        self.pairs
    }

    /// The incidence as CSR: `offsets[v]..offsets[v + 1]` indexes the
    /// triangles at vertex `v` in `incident`, in triangle order (the GPU
    /// pair screen walks the same lists).
    #[cfg(feature = "gpu-core")]
    pub(crate) fn incidence(&self) -> (&[u32], &[u32]) {
        (&self.offsets, &self.incident)
    }

    /// Calls `visit` once for every triangle after `index` that shares a
    /// vertex index with it.
    #[inline]
    pub(crate) fn for_each_later_neighbor(&self, index: usize, mut visit: impl FnMut(u32)) {
        let own = self.triangles[index];
        for (corner, &vertex) in own.iter().enumerate() {
            if own[..corner].contains(&vertex) {
                continue;
            }
            let range =
                self.offsets[vertex as usize] as usize..self.offsets[vertex as usize + 1] as usize;
            let incident = &self.incident[range];
            // Incidence lists are in triangle order (a triangle repeating
            // `vertex` is listed consecutively), so start after `index`.
            let start = incident.partition_point(|&other| other as usize <= index);
            let mut previous = u32::MAX;
            for &other in &incident[start..] {
                if other == previous {
                    continue;
                }
                previous = other;
                // Visited already through an earlier shared corner.
                let theirs = self.triangles[other as usize];
                if own[..corner].iter().any(|vertex| theirs.contains(vertex)) {
                    continue;
                }
                visit(other);
            }
        }
    }
}

/// Per-triangle `f64` corners and injective projection axis (`None` when
/// exactly degenerate).
pub(crate) struct ExactTriangles<'a> {
    mesh: &'a Mesh,
    axes: Vec<Option<u8>>,
}

impl<'a> ExactTriangles<'a> {
    pub(crate) fn new(mesh: &'a Mesh) -> Self {
        let build = |triangle: &[u32; 3]| {
            let corners = triangle.map(|v| mesh.vertices()[v as usize].map(f64::from));
            plane_axis(corners).map(|axis| axis as u8)
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let axes = if mesh.triangle_count() >= PARALLEL_MIN {
            mesh.triangles().par_iter().map(build).collect()
        } else {
            mesh.triangles().iter().map(build).collect()
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let axes = mesh.triangles().iter().map(build).collect();
        Self { mesh, axes }
    }

    #[inline]
    fn corners(&self, triangle: u32) -> [Point; 3] {
        self.mesh.triangles()[triangle as usize]
            .map(|v| self.mesh.vertices()[v as usize].map(f64::from))
    }

    pub(crate) fn degenerate(&self) -> Vec<u32> {
        self.axes
            .iter()
            .enumerate()
            .filter(|(_, axis)| axis.is_none())
            .map(|(index, _)| index as u32)
            .collect()
    }

    /// The contact of triangles `a < b`, unless either is degenerate.
    #[inline]
    pub(crate) fn test(&self, a: u32, b: u32) -> Option<OffsetTriangleIntersection> {
        if self.axes[a as usize].is_none() {
            return None;
        }
        self.test_with_plane(&Plane::new(self.corners(a)), a, b)
    }

    /// [`Self::test`] with the plane of the non-degenerate `a` prepared.
    #[inline]
    fn test_with_plane(
        &self,
        plane_a: &Plane,
        a: u32,
        b: u32,
    ) -> Option<OffsetTriangleIntersection> {
        let (Some(axis_a), Some(axis_b)) = (self.axes[a as usize], self.axes[b as usize]) else {
            return None;
        };
        classify_with_plane(
            plane_a,
            self.corners(b),
            [usize::from(axis_a), usize::from(axis_b)],
        )
        .map(|kind| OffsetTriangleIntersection {
            triangle_a: a,
            triangle_b: b,
            kind,
        })
    }

    /// Every contact among index-adjacent pairs, in no particular order.
    pub(crate) fn adjacent_contacts(
        &self,
        adjacency: &TriangleAdjacency,
    ) -> Vec<OffsetTriangleIntersection> {
        let scan = |index: usize, found: &mut Vec<OffsetTriangleIntersection>| {
            if self.axes[index].is_none() {
                return;
            }
            let plane = Plane::new(self.corners(index as u32));
            adjacency.for_each_later_neighbor(index, |other| {
                if let Some(contact) = self.test_with_plane(&plane, index as u32, other) {
                    found.push(contact);
                }
            });
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if self.axes.len() >= PARALLEL_MIN {
            (0..self.axes.len())
                .into_par_iter()
                .fold(Vec::new, |mut found, index| {
                    scan(index, &mut found);
                    found
                })
                .reduce(Vec::new, |mut left, mut right| {
                    left.append(&mut right);
                    left
                })
        } else {
            let mut found = Vec::new();
            for index in 0..self.axes.len() {
                scan(index, &mut found);
            }
            found
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        {
            let mut found = Vec::new();
            for index in 0..self.axes.len() {
                scan(index, &mut found);
            }
            found
        }
    }

    /// Every contact among the given index-disjoint pairs (`a < b`).
    pub(crate) fn pair_contacts(&self, pairs: &[[u32; 2]]) -> Vec<OffsetTriangleIntersection> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if pairs.len() >= PARALLEL_MIN {
            pairs
                .par_iter()
                .with_min_len(1024)
                .filter_map(|&[a, b]| self.test(a, b))
                .collect()
        } else {
            pairs.iter().filter_map(|&[a, b]| self.test(a, b)).collect()
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        {
            pairs.iter().filter_map(|&[a, b]| self.test(a, b)).collect()
        }
    }
}

/// Leaf size of the CPU broad-phase tree.
const LEAF: usize = 8;

/// Every pair `[a, b]` (`a < b`) of index-disjoint triangles whose exact
/// `f32` boxes overlap inclusively, in no particular order: the same set as
/// the GPU pair search. `Err(())` once more than `limit` pairs exist.
pub(crate) fn index_disjoint_box_pairs(mesh: &Mesh, limit: usize) -> Result<Vec<[u32; 2]>, ()> {
    let count = mesh.triangle_count();
    if count < 2 {
        return Ok(Vec::new());
    }
    let vertices = mesh.vertices();
    let triangles = mesh.triangles();
    let bounds = |index: usize| {
        let [a, b, c] = triangles[index].map(|v| vertices[v as usize]);
        let low: [f32; 3] = std::array::from_fn(|k| a[k].min(b[k]).min(c[k]));
        let high: [f32; 3] = std::array::from_fn(|k| a[k].max(b[k]).max(c[k]));
        (low, high)
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let parallel = count >= PARALLEL_MIN;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let boxes: Vec<([f32; 3], [f32; 3])> = if parallel {
        (0..count).into_par_iter().map(bounds).collect()
    } else {
        (0..count).map(bounds).collect()
    };
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let boxes: Vec<([f32; 3], [f32; 3])> = (0..count).map(bounds).collect();

    // Morton order of box centers (any order is correct; this one is fast).
    let mut scene_low = [f32::INFINITY; 3];
    let mut scene_high = [f32::NEG_INFINITY; 3];
    for (low, high) in &boxes {
        for k in 0..3 {
            scene_low[k] = scene_low[k].min(low[k]);
            scene_high[k] = scene_high[k].max(high[k]);
        }
    }
    let scale: [f64; 3] = std::array::from_fn(|k| {
        let extent = f64::from(scene_high[k]) - f64::from(scene_low[k]);
        if extent > 0.0 { 1023.0 / extent } else { 0.0 }
    });
    let key = |(index, (low, high)): (usize, &([f32; 3], [f32; 3]))| {
        let mut code = 0u64;
        for k in 0..3 {
            let center = 0.5 * (f64::from(low[k]) + f64::from(high[k]));
            let cell = ((center - f64::from(scene_low[k])) * scale[k]).clamp(0.0, 1023.0) as u64;
            code |= spread_bits(cell) << k;
        }
        (code << 32) | index as u64
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let order: Vec<u64> = if parallel {
        let mut keys: Vec<u64> = boxes.par_iter().enumerate().map(key).collect();
        keys.par_sort_unstable();
        keys
    } else {
        let mut keys: Vec<u64> = boxes.iter().enumerate().map(key).collect();
        keys.sort_unstable();
        keys
    };
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let order: Vec<u64> = {
        let mut keys: Vec<u64> = boxes.iter().enumerate().map(key).collect();
        keys.sort_unstable();
        keys
    };
    let sorted_index: Vec<u32> = order.iter().map(|&key| key as u32).collect();
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let sorted_boxes: Vec<([f32; 3], [f32; 3])> = if parallel {
        sorted_index.par_iter().map(|&index| boxes[index as usize]).collect()
    } else {
        sorted_index.iter().map(|&index| boxes[index as usize]).collect()
    };
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let sorted_boxes: Vec<([f32; 3], [f32; 3])> = sorted_index
        .iter()
        .map(|&index| boxes[index as usize])
        .collect();
    drop(boxes);

    // Implicit complete binary tree over leaves of LEAF sorted triangles;
    // node `n` (1-based heap order) covers a contiguous leaf range.
    let leaves = count.div_ceil(LEAF);
    let width = leaves.next_power_of_two();
    let empty = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let merge = |a: &([f32; 3], [f32; 3]), b: &([f32; 3], [f32; 3])| {
        (
            std::array::from_fn(|k| a.0[k].min(b.0[k])),
            std::array::from_fn(|k| a.1[k].max(b.1[k])),
        )
    };
    let mut nodes = vec![empty; 2 * width];
    let leaf_box = |(leaf, node): (usize, &mut ([f32; 3], [f32; 3]))| {
        *node = sorted_boxes[leaf * LEAF..((leaf + 1) * LEAF).min(count)]
            .iter()
            .fold(empty, |node, own| merge(&node, own));
    };
    // Levels bottom-up; each level only reads the one below it.
    for level in (0..=width.trailing_zeros()).rev() {
        let (upper, lower) = nodes.split_at_mut(2usize << level);
        let row = &mut upper[1usize << level..];
        if 1usize << level == width {
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            if parallel {
                row[..leaves].par_iter_mut().enumerate().for_each(leaf_box);
                continue;
            }
            row[..leaves].iter_mut().enumerate().for_each(leaf_box);
            continue;
        }
        let parent = |(offset, node): (usize, &mut ([f32; 3], [f32; 3]))| {
            *node = merge(&lower[2 * offset], &lower[2 * offset + 1]);
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if parallel && row.len() >= 4096 {
            row.par_iter_mut().enumerate().for_each(parent);
            continue;
        }
        row.iter_mut().enumerate().for_each(parent);
    }
    let depth = width.trailing_zeros();
    let overlaps = |a: &([f32; 3], [f32; 3]), b: &([f32; 3], [f32; 3])| {
        (0..3).all(|k| a.0[k] <= b.1[k] && b.0[k] <= a.1[k])
    };
    let found = AtomicUsize::new(0);
    // Pairs of every sorted position in leaf `leaf` with every later
    // position: one tree walk per leaf, then per-triangle box tests.
    let query = |leaf: usize, out: &mut Vec<[u32; 2]>| {
        let own = nodes[width + leaf];
        let own_range = leaf * LEAF..((leaf + 1) * LEAF).min(count);
        let first_leaf = leaf;
        let mut stack = [0u32; 64];
        stack[0] = 1;
        let mut size = 1;
        while size > 0 {
            size -= 1;
            let node = stack[size] as usize;
            // Leaf range of the node; skip ranges entirely before ours.
            let level = usize::BITS - 1 - node.leading_zeros();
            let span = 1usize << (depth - level);
            let first = (node << (depth - level)) - width;
            if first + span <= first_leaf || first >= leaves || !overlaps(&own, &nodes[node]) {
                continue;
            }
            if span == 1 {
                let end = ((first + 1) * LEAF).min(count);
                for position in own_range.clone() {
                    let mine = sorted_boxes[position];
                    if !overlaps(&mine, &nodes[node]) {
                        continue;
                    }
                    let own_index = sorted_index[position];
                    let own_triangle = triangles[own_index as usize];
                    for other in (first * LEAF).max(position + 1)..end {
                        if !overlaps(&mine, &sorted_boxes[other]) {
                            continue;
                        }
                        let other_index = sorted_index[other];
                        let other_triangle = triangles[other_index as usize];
                        if own_triangle.iter().any(|v| other_triangle.contains(v)) {
                            continue;
                        }
                        out.push([own_index.min(other_index), own_index.max(other_index)]);
                    }
                }
                continue;
            }
            stack[size] = 2 * node as u32;
            stack[size + 1] = 2 * node as u32 + 1;
            size += 2;
        }
    };
    // Charges a block's pairs against the limit; false once exceeded. Every
    // block that finds pairs charges them, so the crossing is always seen.
    let charge = |added: usize| added == 0 || found.fetch_add(added, Ordering::Relaxed) + added <= limit;
    let sequential = || {
        let mut pairs = Vec::new();
        for leaf in 0..leaves {
            let before = pairs.len();
            query(leaf, &mut pairs);
            if !charge(pairs.len() - before) {
                return Err(());
            }
        }
        Ok(pairs)
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        // Small blocks (two leaves): dense regions (sliver fans) are
        // contiguous in Morton order and would otherwise serialize.
        const BLOCK: usize = 2;
        let failed = AtomicBool::new(false);
        let parts: Vec<Vec<[u32; 2]>> = (0..leaves.div_ceil(BLOCK))
            .into_par_iter()
            .fold(Vec::new, |mut out, block| {
                if failed.load(Ordering::Relaxed) {
                    return out;
                }
                let before = out.len();
                for leaf in block * BLOCK..((block + 1) * BLOCK).min(leaves) {
                    query(leaf, &mut out);
                }
                if !charge(out.len() - before) {
                    failed.store(true, Ordering::Relaxed);
                }
                out
            })
            .collect();
        if failed.into_inner() {
            return Err(());
        }
        let mut pairs = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for part in parts {
            pairs.extend(part);
        }
        return Ok(pairs);
    }
    sequential()
}

/// Spreads the low 10 bits of `value` to every third bit.
#[inline]
fn spread_bits(value: u64) -> u64 {
    let mut x = value & 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> Option<OffsetIntersectionKind> {
        let a = a.map(|p| p.map(f64::from));
        let b = b.map(|p| p.map(f64::from));
        let axes = [plane_axis(a).unwrap(), plane_axis(b).unwrap()];
        let forward = classify_pair(a, b, axes);
        // The decision is symmetric.
        assert_eq!(forward, classify_pair(b, a, [axes[1], axes[0]]));
        // And independent of the corner rotation.
        let rotated = [a[1], a[2], a[0]];
        assert_eq!(forward, classify_pair(rotated, b, axes));
        forward
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Mixed magnitudes, some integers.
        fn coordinate(&mut self) -> f32 {
            let raw = self.next();
            let base = ((raw >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            let exponent = ((raw >> 8) % 40) as i32 - 20;
            let value = base * 2f32.powi(exponent);
            if raw & 3 == 0 { value.round() } else { value }
        }

        fn point(&mut self) -> [f32; 3] {
            [self.coordinate(), self.coordinate(), self.coordinate()]
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    #[test]
    fn predicates_match_the_independent_repair_expansions() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let mut zeros = 0;
        for _ in 0..20_000 {
            let (a, b, c) = (rng.point(), rng.point(), rng.point());
            // A fourth point on the plane of a, b, c up to f32 rounding.
            let (u, v) = (rng.unit(), rng.unit());
            let near: [f32; 3] =
                std::array::from_fn(|k| a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]));
            for d in [near, rng.point(), a, [a[0], b[1], c[2]]] {
                let mine = o3(
                    a.map(f64::from),
                    b.map(f64::from),
                    c.map(f64::from),
                    d.map(f64::from),
                );
                zeros += usize::from(mine == 0);
                assert_eq!(mine, -crate::repair::orient3_f32_for_test(a, b, c, d));
                let mine2 = o2(
                    [a[0], a[1]].map(f64::from),
                    [b[0], b[1]].map(f64::from),
                    [d[0], d[1]].map(f64::from),
                );
                assert_eq!(
                    mine2,
                    crate::repair::orient2_f32_for_test([a[0], a[1]], [b[0], b[1]], [d[0], d[1]])
                );
            }
        }
        assert!(zeros >= 20_000);
    }

    #[test]
    fn exact_orientation_sees_differences_below_double_rounding() {
        // Coordinate differences such as 2^24 - 2^-100 need 124 bits, far
        // beyond one f64; the signs must still be exact.
        let big = 16_777_216.0f32; // 2^24
        let tiny = 2f32.powi(-100);
        let a = [big, 0.0, 0.0];
        let b = [0.0, big, 0.0];
        let c = [0.0, 0.0, big];
        // Both on x + y + z = 2^24, and 2^-100 beyond it (all exact f32).
        let on_plane = [0.0, big / 2.0, big / 2.0];
        let above = [tiny, big / 2.0, big / 2.0];
        let below = [-tiny, big / 2.0, big / 2.0];
        let p = |q: [f32; 3]| q.map(f64::from);
        assert_eq!(o3(p(a), p(b), p(c), p(on_plane)), 0);
        assert_ne!(o3(p(a), p(b), p(c), p(above)), 0);
        assert_eq!(
            o3(p(a), p(b), p(c), p(above)),
            -o3(p(a), p(b), p(c), p(below))
        );
        assert_eq!(
            o3(p(a), p(b), p(c), p(above)),
            -o3(p(a), p(c), p(b), p(above))
        );
    }

    #[test]
    fn disjoint_corner_pairs() {
        let t = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        // Proper crossing.
        assert_eq!(
            kind(t, [[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [5.0, 5.0, 0.5]]),
            Some(OffsetIntersectionKind::Crossing)
        );
        // Separated above the plane.
        assert_eq!(
            kind(t, [[0.2, 0.2, 1e-30], [0.3, 0.2, 1.0], [0.2, 0.3, 1.0]]),
            None
        );
        // A vertex touching the interior.
        assert_eq!(
            kind(t, [[0.2, 0.2, 0.0], [0.3, 0.2, 1.0], [0.2, 0.3, 1.0]]),
            Some(OffsetIntersectionKind::DegenerateContact)
        );
        // A vertex touching an edge (the hypotenuse x + y = 1).
        assert_eq!(
            kind(t, [[0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [1.0, 1.0, 1.0]]),
            Some(OffsetIntersectionKind::DegenerateContact)
        );
        // Vertex on vertex, different indices and not the same point.
        assert_eq!(
            kind(t, [[1.0, 0.0, 0.0001], [2.0, 0.0, 1.0], [2.0, 1.0, 1.0]]),
            None
        );
        // Coplanar overlap, coplanar containment, coplanar edge touch,
        // coplanar separation.
        assert_eq!(
            kind(t, [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [0.5, 1.0, 0.0]]),
            Some(OffsetIntersectionKind::DegenerateContact)
        );
        assert_eq!(
            kind(t, [[0.1, 0.1, 0.0], [0.2, 0.1, 0.0], [0.1, 0.2, 0.0]]),
            Some(OffsetIntersectionKind::DegenerateContact)
        );
        assert_eq!(
            kind(t, [[0.5, 0.5, 0.0], [1.0, 1.0, 0.0], [0.5, 1.0, 0.0]]),
            Some(OffsetIntersectionKind::DegenerateContact)
        );
        assert_eq!(
            kind(t, [[0.6, 0.6, 0.0], [1.0, 1.0, 0.0], [0.6, 1.0, 0.0]]),
            None
        );
        // An edge of t pierces the interior of a perpendicular triangle.
        assert_eq!(
            kind(t, [[0.25, -1.0, -0.5], [0.25, 1.0, -0.5], [0.25, 0.0, 1.0]]),
            Some(OffsetIntersectionKind::Crossing)
        );
        // The same triangle lowered so its bottom edge lies in t's plane:
        // every contact is on a zero orientation.
        assert_eq!(
            kind(t, [[0.25, -1.0, 0.0], [0.25, 1.0, 0.0], [0.25, 0.0, 1.0]]),
            Some(OffsetIntersectionKind::DegenerateContact)
        );
        // Near-degenerate: the apex misses the plane by one f32 ulp.
        let ulp = f32::from_bits(1.0f32.to_bits() + 1) - 1.0;
        assert_eq!(
            kind(t, [[0.2, 0.2, ulp], [0.3, 0.2, 1.0], [0.2, 0.3, 1.0]]),
            None
        );
        assert_eq!(
            kind(t, [[0.2, 0.2, -ulp], [0.3, 0.2, 1.0], [0.2, 0.3, 1.0]]),
            Some(OffsetIntersectionKind::Crossing)
        );
    }

    #[test]
    fn shared_corner_and_edge_pairs() {
        let v = [0.0, 0.0, 0.0];
        let t = [v, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        // Fan neighbours meeting only at v.
        assert_eq!(kind(t, [v, [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), None);
        assert_eq!(kind(t, [v, [-1.0, 0.0, 0.5], [0.0, -1.0, 0.5]]), None);
        // Coplanar wedge overlap at v.
        assert_eq!(
            kind(t, [v, [1.0, 1.0, 0.0], [0.0, 2.0, 0.0]]),
            Some(OffsetIntersectionKind::SharedCornerOverlap)
        );
        // Collinear edges in the same direction (touching along a ray).
        assert_eq!(
            kind(t, [v, [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            Some(OffsetIntersectionKind::SharedCornerOverlap)
        );
        // Collinear edges in opposite directions meet only at v.
        assert_eq!(kind(t, [v, [-2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), None);
        // A non-coplanar triangle cutting through the far edge.
        assert_eq!(
            kind(t, [v, [1.0, 1.0, 1.0], [1.0, 1.0, -1.0]]),
            Some(OffsetIntersectionKind::SharedCornerOverlap)
        );
        // Edge-adjacent fold and valid hinge.
        let edge = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let base = [edge[0], edge[1], [0.0, 1.0, 0.0]];
        assert_eq!(
            kind(base, [edge[1], edge[0], [0.5, 0.5, 0.0]]),
            Some(OffsetIntersectionKind::SharedEdgeFold)
        );
        assert_eq!(kind(base, [edge[1], edge[0], [0.5, -0.5, 0.0]]), None);
        assert_eq!(kind(base, [edge[1], edge[0], [0.5, 0.5, 1e-30]]), None);
        assert_eq!(
            kind(base, [edge[0], edge[1], [0.0, 1.0, 0.0]]),
            Some(OffsetIntersectionKind::CoincidentFacets)
        );
    }

    #[test]
    fn prepared_plane_side_equals_exact_orientation() {
        // Random, exactly coplanar and sub-ulp near-coplanar points against
        // random and sliver triangles, with f32-representable coordinates.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut coordinate = |scale: f32| {
            let unit = (next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            f64::from(unit * scale)
        };
        let mut checked = [0usize; 3];
        for round in 0..20000 {
            let scale = [1.0f32, 1e-3, 4096.0, 1e-20][round % 4];
            let t: [Point; 3] = std::array::from_fn(|_| std::array::from_fn(|_| coordinate(scale)));
            let t = if round % 5 == 0 {
                // A sliver: the third corner near the first edge's midpoint.
                [t[0], t[1], std::array::from_fn(|k| f64::from((0.5 * (t[0][k] + t[1][k])) as f32) + coordinate(scale) * 1e-6)]
            } else {
                t
            };
            let plane = Plane::new(t);
            let mut points: Vec<Point> = (0..4).map(|_| std::array::from_fn(|_| coordinate(scale))).collect();
            // On the plane exactly: corners and f32-exact edge points.
            points.extend(t);
            points.push(std::array::from_fn(|k| f64::from((0.5 * (t[0][k] + t[1][k])) as f32)));
            // One f32 ulp off a corner in every axis direction.
            for k in 0..3 {
                for direction in [f32::INFINITY, f32::NEG_INFINITY] {
                    let mut point = t[2];
                    let bits = (point[k] as f32).to_bits();
                    if bits & 0x7fff_ffff == 0 {
                        continue;
                    }
                    point[k] = f64::from(f32::from_bits(if direction > 0.0 { bits + 1 } else { bits - 1 }));
                    points.push(point);
                }
            }
            for x in points {
                let exact = o3(t[0], t[1], t[2], x);
                assert_eq!(plane.side(x), exact, "{t:?} {x:?}");
                checked[(exact + 1) as usize] += 1;
            }
        }
        assert!(checked.iter().all(|&count| count > 1000), "{checked:?}");
    }

    #[test]
    fn broad_phase_matches_all_pairs() {
        // Below and above PARALLEL_MIN triangles: both collection paths.
        for (segments, rings) in [(24, 12), (96, 48)] {
            let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
            assert_eq!(mesh.triangle_count() >= PARALLEL_MIN, segments == 96);
            let mut moved = mesh.vertices().to_vec();
            for (index, vertex) in moved.iter_mut().enumerate() {
                let s = if index % 3 == 0 { 1.4 } else { 1.0 };
                *vertex = vertex.map(|c| c * s);
            }
            let mesh = Mesh::new(moved, mesh.triangles().to_vec()).unwrap();
            let mut pairs = index_disjoint_box_pairs(&mesh, usize::MAX).unwrap();
            pairs.sort_unstable();
            let mut reference = Vec::new();
            let tri = mesh.triangles();
            let bounds = |t: [u32; 3]| {
                let p = t.map(|v| mesh.vertices()[v as usize]);
                let low: [f32; 3] = std::array::from_fn(|k| p[0][k].min(p[1][k]).min(p[2][k]));
                let high: [f32; 3] = std::array::from_fn(|k| p[0][k].max(p[1][k]).max(p[2][k]));
                (low, high)
            };
            for a in 0..tri.len() {
                for b in a + 1..tri.len() {
                    if tri[a].iter().any(|v| tri[b].contains(v)) {
                        continue;
                    }
                    let (la, ha) = bounds(tri[a]);
                    let (lb, hb) = bounds(tri[b]);
                    if (0..3).all(|k| la[k] <= hb[k] && lb[k] <= ha[k]) {
                        reference.push([a as u32, b as u32]);
                    }
                }
            }
            assert!(!reference.is_empty());
            assert_eq!(pairs, reference);
            assert!(index_disjoint_box_pairs(&mesh, reference.len() - 1).is_err());
            assert!(index_disjoint_box_pairs(&mesh, reference.len()).is_ok());
        }
    }
}

#[cfg(test)]
mod profile {
    use super::*;
    use crate::offset::{MeshOffsetOptions, OffsetIntersectionPolicy, OffsetOperation};
    use std::time::Instant;

    /// Phase timings of the exact check on the Giant screen fixture (a
    /// 0.01 offset of a 1152×1152 deformed sphere), where its contacts are
    /// (the folded pole slivers), and an independent check of every contact
    /// against the repair module's exact self-intersection diagnosis.
    /// `cargo test --profile correctness --lib offset_exact::profile --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "Giant fixture: profile and repair-oracle check, ~5 s"]
    fn giant_phase_profile() {
        // OFFSET_PROFILE_SIZE=SEGMENTSxRINGS profiles another fixture size.
        let (segments, rings) = std::env::var("OFFSET_PROFILE_SIZE")
            .ok()
            .and_then(|size| {
                let (segments, rings) = size.split_once('x')?;
                Some((segments.parse().ok()?, rings.parse().ok()?))
            })
            .unwrap_or((1152u32, 1152u32));
        let rounds = if segments < 256 { 2000 } else { 3 };
        let sphere = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let output = crate::offset::offset_mesh(
            &sphere,
            OffsetOperation::Surface { distance: 0.01 },
            MeshOffsetOptions {
                intersections: OffsetIntersectionPolicy::Unchecked,
                ..Default::default()
            },
        )
        .unwrap()
        .mesh;
        let mut total = [std::time::Duration::ZERO; 5];
        for round in 0..rounds {
            let t = Instant::now();
            let adjacency = TriangleAdjacency::new(&output);
            let t_adj = t.elapsed();
            let t = Instant::now();
            let pairs = index_disjoint_box_pairs(&output, usize::MAX).unwrap();
            let t_pairs = t.elapsed();
            let t = Instant::now();
            let triangles = ExactTriangles::new(&output);
            let t_tri = t.elapsed();
            let t = Instant::now();
            let local = triangles.adjacent_contacts(&adjacency);
            let t_local = t.elapsed();
            let t = Instant::now();
            let far = triangles.pair_contacts(&pairs);
            let t_far = t.elapsed();
            for (sum, phase) in total.iter_mut().zip([t_adj, t_pairs, t_tri, t_local, t_far]) {
                *sum += phase;
            }
            if round + 1 < rounds && rounds > 3 {
                continue;
            }
            let [t_adj, t_pairs, t_tri, t_local, t_far] = if rounds > 3 {
                total.map(|sum| sum / rounds)
            } else {
                [t_adj, t_pairs, t_tri, t_local, t_far]
            };
            eprintln!(
                "adjacency {t_adj:?} ({} pairs), box pairs {t_pairs:?} ({}), axes {t_tri:?}, adjacent tests {t_local:?} ({} contacts), box tests {t_far:?} ({} contacts)",
                adjacency.pair_count(),
                pairs.len(),
                local.len(),
                far.len()
            );
            if let Some(first) = local.iter().chain(&far).next() {
                let mut kinds = std::collections::BTreeMap::new();
                let mut rows = std::collections::BTreeMap::new();
                for contact in local.iter().chain(&far) {
                    *kinds.entry(contact.kind).or_insert(0) += 1;
                    // uv_sphere order: one pole fan, then two per quad.
                    let row = |t: u32| {
                        let t = t as usize;
                        if t < segments as usize { 0 } else { 1 + (t - segments as usize) / (2 * segments as usize) }
                    };
                    *rows.entry(row(contact.triangle_a)).or_insert(0) += 1;
                }
                eprintln!("first {first:?}; kinds {kinds:?}; ring rows {rows:?}");
                // Independent check: the repair module's exact diagnosis of
                // the submesh of every involved triangle.
                let mut involved: Vec<u32> = local
                    .iter()
                    .chain(&far)
                    .flat_map(|c| [c.triangle_a, c.triangle_b])
                    .collect();
                involved.sort_unstable();
                involved.dedup();
                let sub = Mesh::new(
                    output.vertices().to_vec(),
                    involved.iter().map(|&t| output.triangles()[t as usize]).collect(),
                )
                .unwrap();
                let oracle = crate::repair::diagnose_mesh_repair(
                    &sub,
                    crate::repair::SelfIntersectionPolicy::Diagnose,
                    crate::repair::RepairResourceLimits::default(),
                )
                .unwrap();
                let theirs: std::collections::BTreeSet<(u32, u32)> = oracle
                    .self_intersections
                    .contacts
                    .iter()
                    .map(|c| (involved[c.triangle_a as usize], involved[c.triangle_b as usize]))
                    .collect();
                let mine: std::collections::BTreeSet<(u32, u32)> = local
                    .iter()
                    .chain(&far)
                    .map(|c| (c.triangle_a, c.triangle_b))
                    .collect();
                assert_eq!(mine, theirs);
                eprintln!("repair oracle agrees on all {} contacts", mine.len());
                return;
            }
        }
    }
}
