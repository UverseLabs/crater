//! Exact constrained triangulation of one source triangle.
//!
//! Points (source corners and implicit contact points) are inserted one by
//! one (1→3 inside a face, 2→4 on an edge), constraint segments are split at
//! every point lying on them and at crossings, and each constraint is then
//! recovered by flipping the edges it crosses (Sloan). Every decision is an exact projected `orient2d` (or an
//! exact axis comparison) on the implicit points; no point ever moves.

use smallvec::SmallVec;
use std::cmp::Ordering;

use super::filter::Fe;
use super::implicit::{Point, PointDef, compare_axis, orient2d_points};
use super::predicates::orient2d_poly;
use super::tritri::{Key, KeyKind, Support};

#[derive(Clone, Copy, Debug)]
pub(crate) struct LocalConstraint {
    pub start: u32,
    pub end: u32,
    pub support: Support,
}

pub(crate) struct LocalTriangulation {
    /// Counter-clockwise (in the source winding) triangles over local
    /// indices: `0..3` are the corners, then the caller's extra points, then
    /// `crossings`.
    pub triangles: Vec<[u32; 3]>,
    /// Constraint edges as `(min, max)` local index pairs.
    pub constraint_edges: Vec<(u32, u32)>,
    /// Every atomic constraint piece as `(min, max, constraint ordinal)`,
    /// sorted: which caller constraints each edge of `constraint_edges`
    /// lies on (collinear overlapping constraints share edges).
    pub constraint_pieces: Vec<(u32, u32, u32)>,
    /// Local point index → representative index (exactly coincident points
    /// with different keys are merged; only possible for degenerate inputs).
    pub alias: Vec<u32>,
    /// Constraint crossings (operand self-intersection), local indices
    /// `3 + extras.len()..` in order. Aliased entries are never referenced.
    pub crossings: Vec<(Key, Point)>,
}

/// Whether the split uses its certified shortcuts: the Cartesian filter and
/// the box rejections of this module, and the resumed Lawson scan of
/// `exact_surface.rs`. Every shortcut returns the decision of the code it
/// stands in for, so the output is the same either way (native A/B switch:
/// `CRATER_EXACT_SPLIT_SHORTCUTS=0` runs the plain predicates and the
/// restarting scan).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn split_shortcuts_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !crate::screen_env::var("CRATER_EXACT_SPLIT_SHORTCUTS")
            .is_some_and(|value| matches!(value.as_str(), "0" | "false" | "off"))
    })
}

#[cfg(target_arch = "wasm32")]
pub(crate) const fn split_shortcuts_enabled() -> bool {
    true
}

/// Certified Cartesian position of one point in the triangle's projection.
#[derive(Clone, Copy)]
struct Planar {
    /// Coordinates, each with a rigorous bound on its distance to the exact
    /// coordinate.
    coords: [Fe; 2],
    /// Corners of a box that contains the exact point.
    low: [f64; 2],
    high: [f64; 2],
}

impl Planar {
    fn of(point: &Point, axis: usize) -> Option<Self> {
        let coords = point.planar(axis)?;
        let (low_u, high_u) = coords[0].interval()?;
        let (low_v, high_v) = coords[1].interval()?;
        Some(Self {
            coords,
            low: [low_u, low_v],
            high: [high_u, high_v],
        })
    }
}

struct Context<'a> {
    axis: usize,
    orientation: i32,
    points: Vec<&'a Point>,
    owned: Vec<Box<Point>>,
    /// Source edges (bit `k`: corner `k` to `k + 1`) each caller point lies
    /// on by construction: corners lie on their two edges, contact points
    /// named by `edge_of_point` on that edge. Constructed crossings: none.
    on_edges: SmallVec<[u8; 16]>,
    /// Certified position of every point (caller points, then `owned`), or
    /// `None` where the filtered coordinates do not bound one. Empty without
    /// the shortcuts: every decision then takes the plain predicate.
    planar: Vec<Option<Planar>>,
}

impl Context<'_> {
    fn planar(&self, index: u32) -> Option<&Planar> {
        self.planar.get(index as usize)?.as_ref()
    }

    /// Whether the boxes prove that the exact point of `planar` is outside
    /// the bounding box of the exact points `hull`: it is then outside their
    /// convex hull, so on no segment or closed triangle they span.
    fn outside<const N: usize>(&self, planar: &Planar, hull: [u32; N]) -> bool {
        for k in 0..2 {
            let (mut above, mut below) = (true, true);
            for &index in &hull {
                let Some(other) = self.planar(index) else {
                    return false;
                };
                above &= planar.low[k] > other.high[k];
                below &= planar.high[k] < other.low[k];
            }
            if above || below {
                return true;
            }
        }
        false
    }

    /// Whether the boxes prove that the segments `left` and `right` have
    /// disjoint bounding boxes, hence no common point.
    fn apart(&self, left: [u32; 2], right: [u32; 2]) -> bool {
        let (Some(l0), Some(l1), Some(r0), Some(r1)) = (
            self.planar(left[0]),
            self.planar(left[1]),
            self.planar(right[0]),
            self.planar(right[1]),
        ) else {
            return false;
        };
        (0..2).any(|k| {
            l0.low[k].min(l1.low[k]) > r0.high[k].max(r1.high[k])
                || l0.high[k].max(l1.high[k]) < r0.low[k].min(r1.low[k])
        })
    }

    fn point(&self, index: u32) -> &Point {
        let index = index as usize;
        if index < self.points.len() {
            self.points[index]
        } else {
            &self.owned[index - self.points.len()]
        }
    }

    fn len(&self) -> usize {
        self.points.len() + self.owned.len()
    }

    fn on_edges(&self, index: u32) -> u8 {
        self.on_edges.get(index as usize).copied().unwrap_or(0)
    }

    /// Positive when `a, b, c` turn counter-clockwise in the source winding.
    /// Three points on one source edge are collinear by construction; that
    /// exact zero is known without evaluating the (degenerate, filter-failing)
    /// predicate.
    ///
    /// The sign is first read from the certified Cartesian coordinates: a
    /// 2 x 2 determinant whose forward-error bound separates it from zero
    /// has the exact sign. Anything else takes the homogeneous predicate.
    fn orient(&self, a: u32, b: u32, c: u32) -> i32 {
        if self.on_edges(a) & self.on_edges(b) & self.on_edges(c) != 0 {
            return 0;
        }
        if let (Some(pa), Some(pb), Some(pc)) = (self.planar(a), self.planar(b), self.planar(c))
            && let Some(sign) = orient2d_poly(pa.coords, pb.coords, pc.coords).sign()
        {
            return sign * self.orientation;
        }
        orient2d_points(self.axis, [self.point(a), self.point(b), self.point(c)]) * self.orientation
    }

    /// Orders points on one line through `a != b`.
    fn line_order(&self, a: u32, b: u32) -> impl Fn(u32, u32) -> Ordering + '_ {
        let axis = (0..3)
            .find(|&axis| compare_axis(axis, self.point(a), self.point(b)).is_ne())
            .unwrap_or(0);
        let reverse = compare_axis(axis, self.point(a), self.point(b)) == Ordering::Greater;
        move |l, r| {
            let ordering = compare_axis(axis, self.point(l), self.point(r));
            if reverse {
                ordering.reverse()
            } else {
                ordering
            }
        }
    }
}

fn find_edge(triangles: &[[u32; 3]], a: u32, b: u32) -> Option<(usize, usize)> {
    triangles.iter().enumerate().find_map(|(index, triangle)| {
        (0..3)
            .find(|&corner| triangle[corner] == a && triangle[(corner + 1) % 3] == b)
            .map(|corner| (index, corner))
    })
}

fn has_edge(triangles: &[[u32; 3]], a: u32, b: u32) -> bool {
    find_edge(triangles, a, b).is_some() || find_edge(triangles, b, a).is_some()
}

/// Inserts a point; returns the representative index (the point itself, or
/// the existing vertex it coincides with).
fn insert_point(
    context: &Context<'_>,
    triangles: &mut Vec<[u32; 3]>,
    point: u32,
) -> Result<u32, String> {
    let certified = context.planar(point).copied();
    for index in 0..triangles.len() {
        let [a, b, c] = triangles[index];
        // A point outside the triangle's bounding box is outside one of its
        // sides, which is all the tests below would find.
        if let Some(planar) = &certified
            && context.outside(planar, [a, b, c])
        {
            continue;
        }
        // Sides in order, stopping at the first one the point is outside of.
        let first = context.orient(a, b, point);
        if first < 0 {
            continue;
        }
        let second = context.orient(b, c, point);
        if second < 0 {
            continue;
        }
        let third = context.orient(c, a, point);
        if third < 0 {
            continue;
        }
        let sides = [first, second, third];
        let zeros = sides.iter().filter(|&&side| side == 0).count();
        match zeros {
            0 => {
                triangles[index] = [a, b, point];
                triangles.push([b, c, point]);
                triangles.push([c, a, point]);
                return Ok(point);
            }
            1 => {
                let edge = sides.iter().position(|&side| side == 0).unwrap();
                let tri = triangles[index];
                let (u, v, w) = (tri[edge], tri[(edge + 1) % 3], tri[(edge + 2) % 3]);
                triangles[index] = [u, point, w];
                triangles.push([point, v, w]);
                if let Some((neighbor, corner)) = find_edge(triangles, v, u) {
                    let other = triangles[neighbor];
                    let x = other[(corner + 2) % 3];
                    triangles[neighbor] = [v, point, x];
                    triangles.push([point, u, x]);
                }
                return Ok(point);
            }
            _ => {
                // Two zero sides: the point coincides with the shared vertex.
                let vertex = if sides[0] == 0 && sides[1] == 0 {
                    b
                } else if sides[1] == 0 && sides[2] == 0 {
                    c
                } else {
                    a
                };
                return Ok(vertex);
            }
        }
    }
    Err("a contact point lies outside its source triangle".into())
}

/// Recovers the constraint `u-v` by flipping the edges it crosses (Sloan
/// 1993): an edge whose two triangles form a strictly convex quadrilateral is
/// flipped; a new diagonal that still crosses the constraint is queued again.
/// Unlike re-triangulating the cavity of crossed triangles, this never loses
/// a vertex whose whole fan the constraint passes through (a vertex inside
/// the cavity, joined to its boundary only by an uncrossed edge).
fn insert_constraint(
    context: &Context<'_>,
    triangles: &mut [[u32; 3]],
    u: u32,
    v: u32,
) -> Result<(), String> {
    if has_edge(triangles, u, v) {
        return Ok(());
    }
    // Side of a vertex against the constraint line, evaluated once, when an
    // edge first asks for it.
    const UNKNOWN: i8 = i8::MAX;
    let sides: SmallVec<[std::cell::Cell<i8>; 16]> = (0..context.len())
        .map(|_| std::cell::Cell::new(UNKNOWN))
        .collect();
    let side = |w: u32| -> i32 {
        let cell = &sides[w as usize];
        if cell.get() == UNKNOWN {
            cell.set(if w == u || w == v {
                0
            } else {
                context.orient(u, v, w) as i8
            });
        }
        i32::from(cell.get())
    };
    // An edge whose bounding box misses the constraint's cannot cross it.
    let crosses = |a: u32, b: u32| {
        a != u
            && a != v
            && b != u
            && b != v
            && !context.apart([a, b], [u, v])
            && side(a) * side(b) < 0
            && context.orient(a, b, u) * context.orient(a, b, v) < 0
    };
    let mut queue: std::collections::VecDeque<(u32, u32)> = std::collections::VecDeque::new();
    for triangle in triangles.iter() {
        for corner in 0..3 {
            let (a, b) = (triangle[corner], triangle[(corner + 1) % 3]);
            if a < b && crosses(a, b) {
                queue.push_back((a, b));
            }
        }
    }
    if queue.is_empty() {
        return Err("constraint crosses no edge but is not an edge".into());
    }
    let limit = 64 + 16 * triangles.len() * triangles.len();
    let mut steps = 0;
    while let Some((a, b)) = queue.pop_front() {
        steps += 1;
        if steps > limit {
            return Err("constraint recovery does not terminate".into());
        }
        let (Some((first, corner_first)), Some((second, corner_second))) =
            (find_edge(triangles, a, b), find_edge(triangles, b, a))
        else {
            return Err("crossed constraint edge lies on the triangle boundary".into());
        };
        let c = triangles[first][(corner_first + 2) % 3];
        let d = triangles[second][(corner_second + 2) % 3];
        // Triangles (a, b, c) and (b, a, d); the flip gives (a, d, c) and
        // (d, b, c), valid when both are strictly positive.
        if context.orient(a, d, c) <= 0 || context.orient(d, b, c) <= 0 {
            queue.push_back((a, b));
            continue;
        }
        triangles[first] = [a, d, c];
        triangles[second] = [d, b, c];
        if crosses(c, d) {
            queue.push_back((c.min(d), c.max(d)));
        }
    }
    if has_edge(triangles, u, v) {
        Ok(())
    } else {
        Err("constraint was not recovered by flips".into())
    }
}

fn crossing_point(
    face_points: [[f64; 3]; 3],
    axis: usize,
    left: Support,
    right: Support,
) -> PointDef {
    match (left, right) {
        (Support::Plane { points: p1, .. }, Support::Plane { points: p2, .. }) => PointDef::Tpi {
            planes: [face_points, p1, p2],
        },
        (Support::Line { points: line, .. }, Support::Plane { points: plane, .. })
        | (Support::Plane { points: plane, .. }, Support::Line { points: line, .. }) => {
            PointDef::Lpi {
                p: line[0],
                q: line[1],
                r: plane[0],
                s: plane[1],
                t: plane[2],
            }
        }
        (Support::Line { points: l1, .. }, Support::Line { points: l2, .. }) => PointDef::L2d {
            p: l1[0],
            q: l1[1],
            r: l2[0],
            s: l2[1],
            axis: axis as u8,
        },
    }
}

/// Triangulates the source triangle `corners` (explicit points `0..3`)
/// with extra points (`3..`) and constraints between local indices.
///
/// `edge_of_point[i]` may name the source edge (`0..3`, edge `k` runs from
/// corner `k` to `k+1`) that extra point `i` lies on in its relative
/// interior; it enables the predicate-free one-chord fast path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn triangulate(
    corners: &[Point; 3],
    extras: &[&Point],
    edge_of_point: &[Option<u8>],
    constraints: &[LocalConstraint],
    axis: usize,
    orientation: i32,
    operand: u32,
    face: u32,
) -> Result<LocalTriangulation, String> {
    triangulate_with(
        corners,
        extras,
        edge_of_point,
        constraints,
        axis,
        orientation,
        operand,
        face,
        split_shortcuts_enabled(),
    )
}

/// [`triangulate`] with (`shortcuts`) or without the certified shortcuts;
/// both give the same triangulation.
#[allow(clippy::too_many_arguments)]
fn triangulate_with(
    corners: &[Point; 3],
    extras: &[&Point],
    edge_of_point: &[Option<u8>],
    constraints: &[LocalConstraint],
    axis: usize,
    orientation: i32,
    operand: u32,
    face: u32,
    shortcuts: bool,
) -> Result<LocalTriangulation, String> {
    let n = 3 + extras.len();
    // Fast path: one chord between the interiors of two different edges.
    if extras.len() == 2
        && constraints.len() == 1
        && let (Some(edge_p), Some(edge_q)) = (edge_of_point[0], edge_of_point[1])
        && edge_p != edge_q
    {
        let constraint = constraints[0];
        if (constraint.start, constraint.end) == (3, 4)
            || (constraint.start, constraint.end) == (4, 3)
        {
            let mut cycle: SmallVec<[u32; 5]> = SmallVec::new();
            for corner in 0..3_u8 {
                cycle.push(u32::from(corner));
                if edge_p == corner {
                    cycle.push(3);
                }
                if edge_q == corner {
                    cycle.push(4);
                }
            }
            let at = |value: u32| cycle.iter().position(|&x| x == value).unwrap();
            let (ip, iq) = (at(3), at(4));
            let mut triangles = Vec::with_capacity(3);
            for (from, to) in [(ip, iq), (iq, ip)] {
                let mut polygon: SmallVec<[u32; 5]> = SmallVec::new();
                let mut index = from;
                loop {
                    polygon.push(cycle[index]);
                    if index == to {
                        break;
                    }
                    index = (index + 1) % cycle.len();
                }
                for k in 1..polygon.len() - 1 {
                    triangles.push([polygon[0], polygon[k], polygon[k + 1]]);
                }
            }
            return Ok(LocalTriangulation {
                triangles,
                constraint_edges: vec![(3, 4)],
                constraint_pieces: vec![(3, 4, 0)],
                alias: (0..n as u32).collect(),
                crossings: Vec::new(),
            });
        }
    }

    let mut context = Context {
        axis,
        orientation,
        points: corners.iter().chain(extras.iter().copied()).collect(),
        owned: Vec::new(),
        on_edges: (0..3_u8)
            .map(|corner| (1 << corner) | (1 << ((corner + 2) % 3)))
            .chain(
                edge_of_point
                    .iter()
                    .map(|edge| edge.map_or(0, |edge| 1 << edge)),
            )
            .collect(),
        planar: if shortcuts {
            corners
                .iter()
                .chain(extras.iter().copied())
                .map(|point| Planar::of(point, axis))
                .collect()
        } else {
            Vec::new()
        },
    };
    let mut alias: Vec<u32> = (0..n as u32).collect();
    let mut triangles = vec![[0_u32, 1, 2]];
    for point in 3..n as u32 {
        alias[point as usize] = insert_point(&context, &mut triangles, point)?;
    }
    let resolve = |alias: &[u32], index: u32| {
        let mut index = index;
        while alias[index as usize] != index {
            index = alias[index as usize];
        }
        index
    };
    let mut segments: Vec<(u32, u32, Support, u32)> = Vec::new();
    for (ordinal, constraint) in constraints.iter().enumerate() {
        let (u, v) = (
            resolve(&alias, constraint.start),
            resolve(&alias, constraint.end),
        );
        if u != v {
            segments.push((u, v, constraint.support, ordinal as u32));
        }
    }

    let mut crossings: Vec<(Key, Point)> = Vec::new();
    let face_points = corners.map(|corner| corner.def.explicit().expect("explicit corners"));
    let vertex_count = |context: &Context<'_>| context.len() as u32;
    let split_at_points =
        |context: &Context<'_>, alias: &[u32], segments: &mut Vec<(u32, u32, Support, u32)>| {
            let mut out = Vec::with_capacity(segments.len());
            for &(u, v, support, ordinal) in segments.iter() {
                let mut on: SmallVec<[u32; 4]> = SmallVec::new();
                for w in 0..vertex_count(context) {
                    if w == u || w == v || alias[w as usize] != w {
                        continue;
                    }
                    // A point outside the segment's bounding box is not
                    // between its ends.
                    if let Some(planar) = context.planar(w)
                        && context.outside(planar, [u, v])
                    {
                        continue;
                    }
                    if context.orient(u, v, w) != 0 {
                        continue;
                    }
                    let order = context.line_order(u, v);
                    if order(u, w) == Ordering::Less && order(w, v) == Ordering::Less {
                        on.push(w);
                    }
                }
                if on.is_empty() {
                    out.push((u, v, support, ordinal));
                    continue;
                }
                let order = context.line_order(u, v);
                on.sort_by(|&l, &r| order(l, r));
                let mut previous = u;
                for w in on {
                    out.push((previous, w, support, ordinal));
                    previous = w;
                }
                out.push((previous, v, support, ordinal));
            }
            *segments = out;
        };
    split_at_points(&context, &alias, &mut segments);

    // Constraint crossings (only when an operand self-intersects).
    if segments.len() > 1 {
        let mut iterations = 0;
        'restart: loop {
            iterations += 1;
            if iterations > 64 {
                return Err("too many constraint crossings in one triangle".into());
            }
            for i in 0..segments.len() {
                for j in i + 1..segments.len() {
                    let (a, b, support_ab, ordinal_ab) = segments[i];
                    let (c, d, support_cd, ordinal_cd) = segments[j];
                    if a == c || a == d || b == c || b == d || support_ab.id() == support_cd.id() {
                        continue;
                    }
                    // Segments with disjoint bounding boxes do not cross.
                    if context.apart([a, b], [c, d]) {
                        continue;
                    }
                    if context.orient(a, b, c) * context.orient(a, b, d) >= 0
                        || context.orient(c, d, a) * context.orient(c, d, b) >= 0
                    {
                        continue;
                    }
                    let def = crossing_point(face_points, axis, support_ab, support_cd);
                    let (low, high) = (ordinal_ab.min(ordinal_cd), ordinal_ab.max(ordinal_cd));
                    let key = Key {
                        kind: KeyKind::Crossing,
                        a0: operand,
                        a1: face,
                        b0: low,
                        b1: high,
                    };
                    let point = Point::new(def);
                    let index = vertex_count(&context);
                    if shortcuts {
                        context.planar.push(Planar::of(&point, axis));
                    }
                    context.owned.push(Box::new(point));
                    alias.push(index);
                    let representative = insert_point(&context, &mut triangles, index)?;
                    alias[index as usize] = representative;
                    // Appended in owned order; a crossing that coincides with
                    // an existing vertex is aliased and never referenced.
                    crossings.push((key, point));
                    split_at_points(&context, &alias, &mut segments);
                    continue 'restart;
                }
            }
            break;
        }
    }

    let mut constraint_edges = Vec::with_capacity(segments.len());
    let mut constraint_pieces = Vec::with_capacity(segments.len());
    for &(u, v, _, ordinal) in &segments {
        insert_constraint(&context, &mut triangles, u, v)?;
        constraint_edges.push((u.min(v), u.max(v)));
        constraint_pieces.push((u.min(v), u.max(v), ordinal));
    }
    constraint_edges.sort_unstable();
    constraint_edges.dedup();
    constraint_pieces.sort_unstable();
    constraint_pieces.dedup();
    Ok(LocalTriangulation {
        triangles,
        constraint_edges,
        constraint_pieces,
        alias,
        crossings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::implicit::tests::Rng;

    fn area_sign_sum(context_points: &[Point], triangles: &[[u32; 3]]) -> bool {
        // Every output triangle must be strictly counter-clockwise.
        triangles.iter().all(|&[a, b, c]| {
            orient2d_points(
                2,
                [
                    &context_points[a as usize],
                    &context_points[b as usize],
                    &context_points[c as usize],
                ],
            ) > 0
        })
    }

    #[test]
    fn random_constrained_triangulations_are_valid_and_cover_the_triangle() {
        let mut rng = Rng(0xabcd_ef01_2345_6789);
        let corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(Point::explicit);
        let support = Support::Plane {
            face: 0,
            points: [[0.0; 3]; 3],
        };
        for round in 0..400 {
            let count = 2 + (rng.next_u64() % 6) as usize;
            let mut extras = Vec::new();
            for _ in 0..count {
                // Random grid points (including boundary) in the triangle.
                let x = (rng.next_u64() % 9) as f64 / 8.0;
                let y = (rng.next_u64() % 9) as f64 / 8.0;
                if x + y > 1.0 {
                    continue;
                }
                if extras
                    .iter()
                    .any(|point: &Point| point.def.explicit() == Some([x, y, 0.0]))
                {
                    continue;
                }
                if [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].contains(&[x, y]) {
                    continue;
                }
                extras.push(Point::explicit([x, y, 0.0]));
            }
            if extras.len() < 2 {
                continue;
            }
            // A non-crossing chain of constraints through the points sorted by x.
            let mut order: Vec<u32> = (3..3 + extras.len() as u32).collect();
            order.sort_by(|&l, &r| {
                extras[l as usize - 3].approx()[0].total_cmp(&extras[r as usize - 3].approx()[0])
            });
            let mut constraints = Vec::new();
            if round % 2 == 0 {
                constraints.push(LocalConstraint {
                    start: order[0],
                    end: order[1],
                    support,
                });
            }
            let refs: Vec<&Point> = extras.iter().collect();
            let edges = vec![None; extras.len()];
            let result = triangulate(&corners, &refs, &edges, &constraints, 2, 1, 0, 0).unwrap();
            let mut all: Vec<Point> = corners.to_vec();
            all.extend(extras.iter().copied());
            assert!(area_sign_sum(&all, &result.triangles));
            // Area adds up to 1/2 exactly (grid coordinates).
            let area: f64 = result
                .triangles
                .iter()
                .map(|&[a, b, c]| {
                    let [pa, pb, pc] = [a, b, c].map(|i| all[i as usize].approx());
                    ((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])) * 0.5
                })
                .sum();
            assert!((area - 0.5).abs() < 1.0e-12, "{area}");
            for &(u, v) in &result.constraint_edges {
                assert!(has_edge(&result.triangles, u, v));
            }
        }
    }

    /// Long constraint chains across many random points: every point stays
    /// a vertex (a vertex whose whole fan a constraint passes through used to
    /// be dropped by cavity re-triangulation), every triangle is positive,
    /// the area is the source triangle's and every constraint is an edge.
    #[test]
    fn long_constraint_chains_keep_every_vertex() {
        let mut rng = Rng(0x5151_7a7a_0303_c4c4);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(Point::explicit);
        let support = Support::Plane {
            face: 0,
            points: [[0.0; 3]; 3],
        };
        for _round in 0..300 {
            let mut extras = Vec::new();
            while extras.len() < 24 {
                let (x, y) = (unit(), unit());
                if x + y < 1.0 && x > 0.0 && y > 0.0 {
                    extras.push(Point::explicit([x, y, 0.0]));
                }
            }
            // A random subset forms an x-monotone (hence non-crossing) chain.
            let mut chain: Vec<u32> = (3..3 + extras.len() as u32)
                .filter(|_| unit() < 0.5)
                .collect();
            chain.sort_by(|&l, &r| {
                extras[l as usize - 3].approx()[0].total_cmp(&extras[r as usize - 3].approx()[0])
            });
            let constraints: Vec<LocalConstraint> = chain
                .windows(2)
                .map(|pair| LocalConstraint {
                    start: pair[0],
                    end: pair[1],
                    support,
                })
                .collect();
            let refs: Vec<&Point> = extras.iter().collect();
            let edges = vec![None; extras.len()];
            let result = triangulate(&corners, &refs, &edges, &constraints, 2, 1, 0, 0).unwrap();
            let mut all: Vec<Point> = corners.to_vec();
            all.extend(extras.iter().copied());
            assert!(area_sign_sum(&all, &result.triangles));
            for vertex in 0..all.len() as u32 {
                assert!(
                    result
                        .triangles
                        .iter()
                        .any(|triangle| triangle.contains(&vertex)),
                    "vertex {vertex} dropped"
                );
            }
            let area: f64 = result
                .triangles
                .iter()
                .map(|&[a, b, c]| {
                    let [pa, pb, pc] = [a, b, c].map(|i| all[i as usize].approx());
                    ((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])) * 0.5
                })
                .sum();
            assert!((area - 0.5).abs() < 1.0e-12, "{area}");
            for constraint in &constraints {
                assert!(has_edge(
                    &result.triangles,
                    constraint.start,
                    constraint.end
                ));
            }
        }
    }

    fn assert_same(
        with: &Result<LocalTriangulation, String>,
        without: &Result<LocalTriangulation, String>,
    ) {
        match (with, without) {
            (Ok(with), Ok(without)) => {
                assert_eq!(with.triangles, without.triangles);
                assert_eq!(with.constraint_edges, without.constraint_edges);
                assert_eq!(with.alias, without.alias);
                assert_eq!(with.crossings.len(), without.crossings.len());
                for (left, right) in with.crossings.iter().zip(&without.crossings) {
                    assert_eq!(left.0, right.0);
                    assert_eq!(left.1.def, right.1.def);
                }
            }
            (Err(with), Err(without)) => assert_eq!(with, without),
            _ => panic!("the shortcuts changed whether the triangulation succeeds"),
        }
    }

    /// Explicit points on a grid (many collinear and coincident cases) with
    /// random constraints that may cross: the certified shortcuts give the
    /// triangulation of the plain predicates.
    #[test]
    fn shortcuts_do_not_change_grid_triangulations_with_crossing_constraints() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(Point::explicit);
        let (mut succeeded, mut crossed) = (0, 0);
        for _round in 0..600 {
            let count = 2 + (rng.next_u64() % 14) as usize;
            let mut extras: Vec<Point> = Vec::new();
            for _ in 0..count {
                let x = (rng.next_u64() % 17) as f64 / 16.0;
                let y = (rng.next_u64() % 17) as f64 / 16.0;
                if x + y > 1.0 || [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].contains(&[x, y]) {
                    continue;
                }
                if extras
                    .iter()
                    .any(|point| point.def.explicit() == Some([x, y, 0.0]))
                {
                    continue;
                }
                extras.push(Point::explicit([x, y, 0.0]));
            }
            if extras.len() < 2 {
                continue;
            }
            let position = |index: u32| extras[index as usize - 3].def.explicit().unwrap();
            let mut constraints = Vec::new();
            for face in 0..(rng.next_u64() % 5) as u32 {
                let start = 3 + (rng.next_u64() % extras.len() as u64) as u32;
                let end = 3 + (rng.next_u64() % extras.len() as u64) as u32;
                if start == end {
                    continue;
                }
                // The vertical plane through the segment supports it.
                let (a, b) = (position(start), position(end));
                constraints.push(LocalConstraint {
                    start,
                    end,
                    support: Support::Plane {
                        face,
                        points: [a, b, [a[0], a[1], 1.0]],
                    },
                });
            }
            let refs: Vec<&Point> = extras.iter().collect();
            let edges = vec![None; extras.len()];
            let run = |shortcuts| {
                triangulate_with(&corners, &refs, &edges, &constraints, 2, 1, 0, 0, shortcuts)
            };
            let (with, without) = (run(true), run(false));
            assert_same(&with, &without);
            if let Ok(result) = &with {
                succeeded += 1;
                crossed += usize::from(!result.crossings.is_empty());
            }
        }
        assert!(succeeded > 300 && crossed > 20, "{succeeded} {crossed}");
    }

    /// Implicit points (line-plane intersections) with long constraint
    /// chains, at several scales and offsets: same triangulation with and
    /// without the shortcuts.
    #[test]
    fn shortcuts_do_not_change_long_chains_of_implicit_points() {
        let mut rng = Rng(0x0bad_cafe_1357_2468);
        let support = Support::Plane {
            face: 0,
            points: [[0.0; 3]; 3],
        };
        for (scale, offset) in [(1.0_f64, 0.0_f64), (1.0e-12, 0.0), (1.0e12, 0.0), (1.0, 4.0e3)] {
            let f = |value: f64| f64::from((value * scale + offset) as f32);
            let corner_positions = [[f(0.0), f(0.0), 0.0], [f(1.0), f(0.0), 0.0], [f(0.0), f(1.0), 0.0]];
            let corners = corner_positions.map(Point::explicit);
            let inside = |x: f64, y: f64| {
                let [a, b, c] = corner_positions;
                let side = |p: [f64; 3], q: [f64; 3]| {
                    (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
                };
                let margin = 1.0e-3 * scale * scale;
                side(a, b) > margin && side(b, c) > margin && side(c, a) > margin
            };
            for _round in 0..120 {
                let wanted = 4 + (rng.next_u64() % 40) as usize;
                let mut extras: Vec<Point> = Vec::new();
                let mut attempts = 0;
                while extras.len() < wanted && attempts < 4_000 {
                    attempts += 1;
                    // The line from (px, py, -h) to (qx, qy, +h) meets z = 0
                    // at its midpoint.
                    let (px, py) = (f(rng.unit()), f(rng.unit()));
                    let (qx, qy) = (f(rng.unit()), f(rng.unit()));
                    if !inside(0.5 * (px + qx), 0.5 * (py + qy)) {
                        continue;
                    }
                    let h = f64::from(scale as f32);
                    extras.push(Point::new(PointDef::Lpi {
                        p: [px, py, -h],
                        q: [qx, qy, h],
                        r: corner_positions[0],
                        s: corner_positions[1],
                        t: corner_positions[2],
                    }));
                }
                if extras.len() < 4 {
                    continue;
                }
                let mut chain: Vec<u32> = (3..3 + extras.len() as u32)
                    .filter(|_| rng.unit() < 0.6)
                    .collect();
                chain.sort_by(|&l, &r| {
                    extras[l as usize - 3].approx()[0].total_cmp(&extras[r as usize - 3].approx()[0])
                });
                let constraints: Vec<LocalConstraint> = chain
                    .windows(2)
                    .map(|pair| LocalConstraint {
                        start: pair[0],
                        end: pair[1],
                        support,
                    })
                    .collect();
                let refs: Vec<&Point> = extras.iter().collect();
                let edges = vec![None; extras.len()];
                let run = |shortcuts| {
                    triangulate_with(&corners, &refs, &edges, &constraints, 2, 1, 0, 0, shortcuts)
                };
                let (with, without) = (run(true), run(false));
                assert_same(&with, &without);
                assert!(with.is_ok(), "{:?}", with.err());
            }
        }
    }
}
