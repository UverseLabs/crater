//! Exact triangle-triangle intersection with symbolic (keyed) results.
//!
//! Every contact point carries a canonical [`Key`] derived from the simplices
//! of A and B whose relative interiors contain it, so the same geometric point
//! gets the same key from every pair evaluation that sees it, without any
//! welding. Transverse pairs order the endpoints on the line
//! `plane(A) ∩ plane(B)` with degree-3 `orient3d` on input points only
//! (Guigue-Devillers); coplanar pairs use exact `orient2d` in the projection
//! of the triangle being split.

use smallvec::SmallVec;
use std::cmp::Ordering;

use super::implicit::{Point, PointDef, compare_axis};
use super::predicates::{P3, orient2d, orient3d, project};

/// Kind of a canonical contact point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum KeyKind {
    /// A vertex of A (`a0`). Also used when a B vertex coincides with it.
    VertexA = 0,
    /// A vertex of B (`b0`).
    VertexB = 1,
    /// Edge `(a0, a1)` of A crosses edge `(b0, b1)` of B.
    EdgeEdge = 2,
    /// Edge `(a0, a1)` of A crosses the interior of face `b0` of B.
    EdgeFace = 3,
    /// Edge `(b0, b1)` of B crosses the interior of face `a0` of A.
    FaceEdge = 4,
    /// Crossing of two constraints inside face `a1` of operand `a0` (only
    /// when an operand self-intersects); `b0 < b1` identify the supports.
    Crossing = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Key {
    pub kind: KeyKind,
    pub a0: u32,
    pub a1: u32,
    pub b0: u32,
    pub b1: u32,
}

impl Key {
    pub(crate) const fn vertex_a(vertex: u32) -> Self {
        Self {
            kind: KeyKind::VertexA,
            a0: vertex,
            a1: 0,
            b0: 0,
            b1: 0,
        }
    }

    pub(crate) const fn vertex_b(vertex: u32) -> Self {
        Self {
            kind: KeyKind::VertexB,
            a0: 0,
            a1: 0,
            b0: vertex,
            b1: 0,
        }
    }
}

/// One triangle of an operand in world space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tri {
    pub p: [P3; 3],
    pub v: [u32; 3],
    pub face: u32,
    /// Dropped axis of the projection used for this triangle's arrangement
    /// (the largest normal component; exactly nonzero).
    pub axis: u8,
    /// Exact sign of the normal's `axis` component.
    pub axis_sign: i8,
}

const fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// Identity of the other operand's geometry that a constraint lies on. Two
/// constraints of one triangle can only cross when an operand
/// self-intersects; the support then defines the crossing point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Support {
    /// The plane of the other operand's face.
    Plane { face: u32, points: [P3; 3] },
    /// A coplanar edge of the other operand.
    Line { edge: (u32, u32), points: [P3; 2] },
}

impl Support {
    pub(crate) fn id(&self) -> u64 {
        match self {
            Self::Plane { face, .. } => u64::from(*face),
            Self::Line { edge, .. } => {
                (1_u64 << 63) | (u64::from(edge.0) << 32) | u64::from(edge.1)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Constraint {
    pub start: u8,
    pub end: u8,
    pub support: Support,
}

#[derive(Clone, Debug)]
pub(crate) struct ContactPoint {
    pub key: Key,
    pub point: Point,
    /// Exact location of the point in A and in B: the closed simplex whose
    /// relative interior contains it, encoded by [`encode_simplex`].
    pub located: [u8; 2],
}

/// Local corner index `0..3` of a vertex, `3 + k` for the edge opposite
/// corner `k`, `6` for the face interior.
pub(crate) const LOCATED_FACE: u8 = 6;

fn encode_simplex(simplex: Simplex) -> u8 {
    match simplex {
        Simplex::Vertex(i) => i as u8,
        Simplex::Edge(i, j) => (3 + (3 - i - j)) as u8,
        Simplex::Face => LOCATED_FACE,
    }
}

/// Exact contact of one A triangle with one B triangle.
#[derive(Clone, Debug, Default)]
pub(crate) struct PairContact {
    pub points: SmallVec<[ContactPoint; 2]>,
    /// Constraints of A's arrangement (indices into `points`).
    pub constraints_a: SmallVec<[Constraint; 1]>,
    /// Constraints of B's arrangement (indices into `points`).
    pub constraints_b: SmallVec<[Constraint; 1]>,
    pub coplanar: bool,
    /// B vertex `.0` coincides with A vertex `.1`.
    pub aliases: SmallVec<[(u32, u32); 1]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Simplex {
    Vertex(usize),
    Edge(usize, usize),
    Face,
}

/// One end of the intersection of a triangle with the other plane.
#[derive(Clone, Copy, Debug)]
struct End {
    positive: P3,
    negative: P3,
    simplex: Simplex,
}

/// The intersection of a triangle with the other operand's plane, ordered
/// along `d = n_A x n_B`.
struct PlaneSection {
    start: End,
    end: End,
    /// The section lies along this edge of the triangle (two vertices on
    /// the plane).
    along_edge: Option<(usize, usize)>,
}

fn plane_section(points: [P3; 3], signs: [i32; 3], reverse: bool) -> PlaneSection {
    let zeros = signs.iter().filter(|&&sign| sign == 0).count();
    let lonely = match zeros {
        0 => {
            if signs[0] == signs[1] {
                2
            } else if signs[0] == signs[2] {
                1
            } else {
                0
            }
        }
        1 => {
            let zero = signs.iter().position(|&sign| sign == 0).unwrap();
            let (m, n) = ((zero + 1) % 3, (zero + 2) % 3);
            if signs[m] == signs[n] {
                // Touching at one vertex.
                let (positive, negative) = if signs[m] > 0 {
                    (points[m], points[zero])
                } else {
                    (points[zero], points[m])
                };
                let end = End {
                    positive,
                    negative,
                    simplex: Simplex::Vertex(zero),
                };
                return PlaneSection {
                    start: end,
                    end,
                    along_edge: None,
                };
            }
            if signs[m] > 0 { m } else { n }
        }
        2 => signs.iter().position(|&sign| sign != 0).unwrap(),
        _ => unreachable!("coplanar triangles are handled separately"),
    };
    let (l, k1, k2) = (lonely, (lonely + 1) % 3, (lonely + 2) % 3);
    let lonely_sign = signs[l];
    let end_on = |k: usize| {
        let (positive, negative) = if lonely_sign > 0 {
            (points[l], points[k])
        } else {
            (points[k], points[l])
        };
        End {
            positive,
            negative,
            simplex: if signs[k] == 0 {
                Simplex::Vertex(k)
            } else {
                Simplex::Edge(l, k)
            },
        }
    };
    let (first, second) = if (lonely_sign > 0) != reverse {
        (end_on(k2), end_on(k1))
    } else {
        (end_on(k1), end_on(k2))
    };
    PlaneSection {
        start: first,
        end: second,
        along_edge: (zeros == 2).then_some((k1, k2)),
    }
}

/// Sign of `d . (q - p)` for an end `p` of A and an end `q` of B.
#[inline]
fn compare_ends(p: &End, q: &End) -> i32 {
    orient3d(p.positive, p.negative, q.positive, q.negative)
}

#[derive(Clone, Copy, Debug, Default)]
struct Located {
    a: Option<Simplex>,
    b: Option<Simplex>,
}

fn key_and_point(a: &Tri, b: &Tri, located: Located, out: &mut PairContact) -> Key {
    let simplex_a = located.a.expect("simplex in A");
    let simplex_b = located.b.expect("simplex in B");
    let (key, def) = match (simplex_a, simplex_b) {
        (Simplex::Vertex(i), other) => {
            if let Simplex::Vertex(k) = other {
                out.aliases.push((b.v[k], a.v[i]));
            }
            (Key::vertex_a(a.v[i]), PointDef::Explicit(a.p[i]))
        }
        (_, Simplex::Vertex(k)) => (Key::vertex_b(b.v[k]), PointDef::Explicit(b.p[k])),
        (Simplex::Edge(i, j), Simplex::Edge(k, l)) => {
            let ea = edge_key(a.v[i], a.v[j]);
            let eb = edge_key(b.v[k], b.v[l]);
            (
                Key {
                    kind: KeyKind::EdgeEdge,
                    a0: ea.0,
                    a1: ea.1,
                    b0: eb.0,
                    b1: eb.1,
                },
                // The line of the edge that crosses the other plane; A's
                // edge may lie in B's plane (then B's edge crosses A's).
                if orient3d(b.p[0], b.p[1], b.p[2], a.p[i]) == 0
                    && orient3d(b.p[0], b.p[1], b.p[2], a.p[j]) == 0
                {
                    lpi_canonical(b.p[k], b.v[k], b.p[l], b.v[l], a.p)
                } else {
                    lpi_canonical(a.p[i], a.v[i], a.p[j], a.v[j], b.p)
                },
            )
        }
        (Simplex::Edge(i, j), Simplex::Face) => {
            let ea = edge_key(a.v[i], a.v[j]);
            (
                Key {
                    kind: KeyKind::EdgeFace,
                    a0: ea.0,
                    a1: ea.1,
                    b0: b.face,
                    b1: 0,
                },
                lpi_canonical(a.p[i], a.v[i], a.p[j], a.v[j], b.p),
            )
        }
        (Simplex::Face, Simplex::Edge(k, l)) => {
            let eb = edge_key(b.v[k], b.v[l]);
            (
                Key {
                    kind: KeyKind::FaceEdge,
                    a0: a.face,
                    a1: 0,
                    b0: eb.0,
                    b1: eb.1,
                },
                lpi_canonical(b.p[k], b.v[k], b.p[l], b.v[l], a.p),
            )
        }
        (Simplex::Face, Simplex::Face) => {
            unreachable!("a transverse contact endpoint lies on a boundary of A or B")
        }
    };
    if !out.points.iter().any(|point| point.key == key) {
        out.points.push(ContactPoint {
            key,
            point: Point::new(def),
            located: [encode_simplex(simplex_a), encode_simplex(simplex_b)],
        });
    }
    key
}

/// LPI with the line endpoints in canonical (vertex-id) order, so the
/// filtered coordinates of one key do not depend on which pair built it.
fn lpi_canonical(p: P3, vp: u32, q: P3, vq: u32, plane: [P3; 3]) -> PointDef {
    let (p, q) = if vp <= vq { (p, q) } else { (q, p) };
    PointDef::Lpi {
        p,
        q,
        r: plane[0],
        s: plane[1],
        t: plane[2],
    }
}

fn index_of(out: &PairContact, key: Key) -> u8 {
    out.points
        .iter()
        .position(|point| point.key == key)
        .expect("key was inserted") as u8
}

/// Exact contact of two nondegenerate triangles. Returns `None` when the
/// closed triangles are disjoint.
pub(crate) fn intersect(a: &Tri, b: &Tri) -> Option<PairContact> {
    let sides_b = b.p.map(|point| orient3d(a.p[0], a.p[1], a.p[2], point));
    if sides_b.iter().all(|&side| side > 0) || sides_b.iter().all(|&side| side < 0) {
        return None;
    }
    let sides_a = a.p.map(|point| orient3d(b.p[0], b.p[1], b.p[2], point));
    if sides_a.iter().all(|&side| side > 0) || sides_a.iter().all(|&side| side < 0) {
        return None;
    }
    if sides_b.iter().all(|&side| side == 0) || sides_a.iter().all(|&side| side == 0) {
        return intersect_coplanar(a, b);
    }
    let section_a = plane_section(a.p, sides_a, false);
    let section_b = plane_section(b.p, sides_b, true);

    // start = later of the two starts, end = earlier of the two ends.
    let mut start = Located::default();
    let mut start_end_a = None;
    let mut start_end_b = None;
    match compare_ends(&section_a.start, &section_b.start).cmp(&0) {
        Ordering::Greater => start_end_b = Some(section_b.start),
        Ordering::Less => start_end_a = Some(section_a.start),
        Ordering::Equal => {
            start_end_a = Some(section_a.start);
            start_end_b = Some(section_b.start);
        }
    }
    let mut end = Located::default();
    let mut end_end_a = None;
    let mut end_end_b = None;
    match compare_ends(&section_a.end, &section_b.end).cmp(&0) {
        Ordering::Less => end_end_b = Some(section_b.end),
        Ordering::Greater => end_end_a = Some(section_a.end),
        Ordering::Equal => {
            end_end_a = Some(section_a.end);
            end_end_b = Some(section_b.end);
        }
    }
    // Validity of a mixed interval, and coincidence of start and end.
    let mut single_point = false;
    match (start_end_a, start_end_b, end_end_a, end_end_b) {
        (Some(sa), None, None, Some(eb)) => match compare_ends(&sa, &eb).cmp(&0) {
            Ordering::Less => return None,
            Ordering::Equal => single_point = true,
            Ordering::Greater => {}
        },
        (None, Some(sb), Some(ea), None) => match compare_ends(&ea, &sb).cmp(&0) {
            Ordering::Greater => return None,
            Ordering::Equal => single_point = true,
            Ordering::Less => {}
        },
        _ => {}
    }
    let a_interior = section_a
        .along_edge
        .map_or(Simplex::Face, |(i, j)| Simplex::Edge(i, j));
    let b_interior = section_b
        .along_edge
        .map_or(Simplex::Face, |(i, j)| Simplex::Edge(i, j));
    start.a = start_end_a.map(|end| end.simplex);
    start.b = start_end_b.map(|end| end.simplex);
    end.a = end_end_a.map(|end| end.simplex);
    end.b = end_end_b.map(|end| end.simplex);
    let degenerate_a = matches!(section_a.start.simplex, Simplex::Vertex(_))
        && section_a.start.simplex == section_a.end.simplex;
    let degenerate_b = matches!(section_b.start.simplex, Simplex::Vertex(_))
        && section_b.start.simplex == section_b.end.simplex;
    if degenerate_a || degenerate_b {
        // A touching vertex: start and end are that vertex when it is inside
        // the other section (both comparisons were then non-strict).
        single_point = true;
    }
    if single_point {
        let merged = Located {
            a: start.a.or(end.a),
            b: start.b.or(end.b),
        };
        let merged = Located {
            a: merged.a.or(Some(a_interior)),
            b: merged.b.or(Some(b_interior)),
        };
        let mut out = PairContact::default();
        key_and_point(a, b, merged, &mut out);
        return Some(out);
    }
    start.a = start.a.or(Some(a_interior));
    start.b = start.b.or(Some(b_interior));
    end.a = end.a.or(Some(a_interior));
    end.b = end.b.or(Some(b_interior));
    let mut out = PairContact::default();
    let start_key = key_and_point(a, b, start, &mut out);
    let end_key = key_and_point(a, b, end, &mut out);
    if start_key != end_key {
        let (s, e) = (index_of(&out, start_key), index_of(&out, end_key));
        out.constraints_a.push(Constraint {
            start: s,
            end: e,
            support: Support::Plane {
                face: b.face,
                points: b.p,
            },
        });
        out.constraints_b.push(Constraint {
            start: s,
            end: e,
            support: Support::Plane {
                face: a.face,
                points: a.p,
            },
        });
    }
    Some(out)
}

/// Location of a point relative to a triangle in a projection.
fn locate_2d(triangle: [[f64; 2]; 3], orientation: i32, point: [f64; 2]) -> Option<Simplex> {
    let mut zero_edges = SmallVec::<[usize; 3]>::new();
    for edge in 0..3 {
        let side = orient2d(triangle[edge], triangle[(edge + 1) % 3], point) * orientation;
        if side < 0 {
            return None;
        }
        if side == 0 {
            zero_edges.push(edge);
        }
    }
    Some(match zero_edges.as_slice() {
        [] => Simplex::Face,
        [edge] => Simplex::Edge(*edge, (*edge + 1) % 3),
        [first, second] => {
            // Edges e and e+1 share vertex e+1; edges 0 and 2 share vertex 0.
            if (first + 1) % 3 == *second {
                Simplex::Vertex(*second)
            } else {
                Simplex::Vertex(*first)
            }
        }
        _ => unreachable!("nondegenerate triangle"),
    })
}

fn intersect_coplanar(a: &Tri, b: &Tri) -> Option<PairContact> {
    let axis = a.axis as usize;
    let pa = a.p.map(|point| project(point, axis));
    let pb = b.p.map(|point| project(point, axis));
    let orientation_a = orient2d(pa[0], pa[1], pa[2]);
    let orientation_b = orient2d(pb[0], pb[1], pb[2]);
    if orientation_a == 0 || orientation_b == 0 {
        return None;
    }
    let mut out = PairContact {
        coplanar: true,
        ..PairContact::default()
    };
    // Points with the edge(s) of each triangle they lie on (closed edges).
    let mut on_edge_a: SmallVec<[(Key, usize); 8]> = SmallVec::new();
    let mut on_edge_b: SmallVec<[(Key, usize); 8]> = SmallVec::new();
    let locate_a: [Option<Simplex>; 3] = pa.map(|point| locate_2d(pb, orientation_b, point));
    let locate_b: [Option<Simplex>; 3] = pb.map(|point| locate_2d(pa, orientation_a, point));
    for i in 0..3 {
        if let Some(simplex) = locate_a[i] {
            let key = key_and_point(
                a,
                b,
                Located {
                    a: Some(Simplex::Vertex(i)),
                    b: Some(simplex),
                },
                &mut out,
            );
            on_edge_a.push((key, i));
            on_edge_a.push((key, (i + 2) % 3));
            match simplex {
                Simplex::Edge(k, _) => on_edge_b.push((key, k)),
                Simplex::Vertex(k) => {
                    on_edge_b.push((key, k));
                    on_edge_b.push((key, (k + 2) % 3));
                }
                Simplex::Face => {}
            }
        }
    }
    for k in 0..3 {
        let Some(simplex) = locate_b[k] else {
            continue;
        };
        if let Simplex::Vertex(_) = simplex {
            // Coincides with an A vertex: already inserted as that vertex.
            continue;
        }
        let key = key_and_point(
            a,
            b,
            Located {
                a: Some(simplex),
                b: Some(Simplex::Vertex(k)),
            },
            &mut out,
        );
        on_edge_b.push((key, k));
        on_edge_b.push((key, (k + 2) % 3));
        if let Simplex::Edge(i, _) = simplex {
            on_edge_a.push((key, i));
        }
    }
    for i in 0..3 {
        let (a0, a1) = (pa[i], pa[(i + 1) % 3]);
        for k in 0..3 {
            let (b0, b1) = (pb[k], pb[(k + 1) % 3]);
            let o1 = orient2d(a0, a1, b0);
            let o2 = orient2d(a0, a1, b1);
            if o1 * o2 >= 0 {
                continue;
            }
            let o3 = orient2d(b0, b1, a0);
            let o4 = orient2d(b0, b1, a1);
            if o3 * o4 >= 0 {
                continue;
            }
            let ea = edge_key(a.v[i], a.v[(i + 1) % 3]);
            let eb = edge_key(b.v[k], b.v[(k + 1) % 3]);
            let key = Key {
                kind: KeyKind::EdgeEdge,
                a0: ea.0,
                a1: ea.1,
                b0: eb.0,
                b1: eb.1,
            };
            let (p, q) = if a.v[i] <= a.v[(i + 1) % 3] {
                (a.p[i], a.p[(i + 1) % 3])
            } else {
                (a.p[(i + 1) % 3], a.p[i])
            };
            let (r, s) = if b.v[k] <= b.v[(k + 1) % 3] {
                (b.p[k], b.p[(k + 1) % 3])
            } else {
                (b.p[(k + 1) % 3], b.p[k])
            };
            if !out.points.iter().any(|point| point.key == key) {
                out.points.push(ContactPoint {
                    key,
                    located: [
                        encode_simplex(Simplex::Edge(i, (i + 1) % 3)),
                        encode_simplex(Simplex::Edge(k, (k + 1) % 3)),
                    ],
                    point: Point::new(PointDef::L2d {
                        p,
                        q,
                        r,
                        s,
                        axis: a.axis,
                    }),
                });
            }
            on_edge_a.push((key, i));
            on_edge_b.push((key, k));
        }
    }
    if out.points.is_empty() {
        return None;
    }
    // A's arrangement is constrained by B's edges clipped to A, and vice
    // versa. Each edge's points are sorted along its dominant axis.
    let chain = |on_edge: &SmallVec<[(Key, usize); 8]>,
                 tri: &Tri,
                 out: &PairContact,
                 constraints: &mut SmallVec<[Constraint; 1]>| {
        for edge in 0..3 {
            let mut keys: SmallVec<[u8; 4]> = on_edge
                .iter()
                .filter(|(_, e)| *e == edge)
                .map(|(key, _)| index_of(out, *key))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            if keys.len() < 2 {
                continue;
            }
            let (p0, p1) = (tri.p[edge], tri.p[(edge + 1) % 3]);
            let direction = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let sort_axis = (0..3)
                .max_by(|&l, &r| direction[l].abs().total_cmp(&direction[r].abs()))
                .unwrap();
            keys.sort_by(|&l, &r| {
                compare_axis(
                    sort_axis,
                    &out.points[l as usize].point,
                    &out.points[r as usize].point,
                )
            });
            let v0 = tri.v[edge];
            let v1 = tri.v[(edge + 1) % 3];
            let support = Support::Line {
                edge: edge_key(v0, v1),
                points: if v0 <= v1 { [p0, p1] } else { [p1, p0] },
            };
            for pair in keys.windows(2) {
                constraints.push(Constraint {
                    start: pair[0],
                    end: pair[1],
                    support,
                });
            }
        }
    };
    let mut constraints_a = SmallVec::new();
    let mut constraints_b = SmallVec::new();
    chain(&on_edge_b, b, &out, &mut constraints_a);
    chain(&on_edge_a, a, &out, &mut constraints_b);
    out.constraints_a = constraints_a;
    out.constraints_b = constraints_b;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::big::{BigInt, ScaledInputs};
    use crate::exact::implicit::tests::Rng;
    use crate::exact::implicit::{orient3d_point, same_point};
    use crate::exact::predicates::dominant_axis;

    fn tri(points: [P3; 3], first_vertex: u32, face: u32) -> Option<Tri> {
        let (axis, sign) = dominant_axis(points)?;
        Some(Tri {
            p: points,
            v: [first_vertex, first_vertex + 1, first_vertex + 2],
            face,
            axis: axis as u8,
            axis_sign: sign as i8,
        })
    }

    /// Brute-force oracle: does the closed triangle `a` intersect the closed
    /// triangle `b`? Uses only exact explicit predicates (segment-triangle
    /// tests), independent of the plane-section logic.
    fn oracle_intersects(a: &Tri, b: &Tri) -> bool {
        fn segment_hits(p: P3, q: P3, t: [P3; 3]) -> bool {
            let sp = orient3d(t[0], t[1], t[2], p);
            let sq = orient3d(t[0], t[1], t[2], q);
            if sp * sq > 0 {
                return false;
            }
            if sp == 0 && sq == 0 {
                // Coplanar segment: use the 2D test in a valid projection.
                let (axis, _) = dominant_axis(t).unwrap();
                let pt = t.map(|v| project(v, axis));
                let (p2, q2) = (project(p, axis), project(q, axis));
                let o = orient2d(pt[0], pt[1], pt[2]);
                let inside =
                    |x: [f64; 2]| (0..3).all(|e| orient2d(pt[e], pt[(e + 1) % 3], x) * o >= 0);
                if inside(p2) || inside(q2) {
                    return true;
                }
                for e in 0..3 {
                    let (c, d) = (pt[e], pt[(e + 1) % 3]);
                    let o1 = orient2d(p2, q2, c);
                    let o2 = orient2d(p2, q2, d);
                    let o3 = orient2d(c, d, p2);
                    let o4 = orient2d(c, d, q2);
                    if o1 * o2 <= 0 && o3 * o4 <= 0 {
                        // Collinear-disjoint segments give all zeros; check
                        // overlap on an axis.
                        if o1 == 0 && o2 == 0 {
                            let axis2 = if (p2[0] - q2[0]).abs() >= (p2[1] - q2[1]).abs() {
                                0
                            } else {
                                1
                            };
                            let (lo, hi) = (p2[axis2].min(q2[axis2]), p2[axis2].max(q2[axis2]));
                            let (lo2, hi2) = (c[axis2].min(d[axis2]), c[axis2].max(d[axis2]));
                            if lo <= hi2 && lo2 <= hi {
                                return true;
                            }
                            continue;
                        }
                        return true;
                    }
                }
                return false;
            }
            // The segment crosses or touches the plane: test the crossing
            // point against the triangle with orient3d of edge planes.
            let s1 = orient3d(p, q, t[0], t[1]);
            let s2 = orient3d(p, q, t[1], t[2]);
            let s3 = orient3d(p, q, t[2], t[0]);
            (s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0)
        }
        (0..3).any(|e| segment_hits(a.p[e], a.p[(e + 1) % 3], b.p))
            || (0..3).any(|e| segment_hits(b.p[e], b.p[(e + 1) % 3], a.p))
    }

    fn point_in_closed_triangle(t: &Tri, point: &Point) -> bool {
        if orient3d_point(t.p[0], t.p[1], t.p[2], point) != 0 {
            return false;
        }
        let axis = t.axis as usize;
        let corners = t.p.map(Point::explicit);
        let o =
            crate::exact::implicit::orient2d_points(axis, [&corners[0], &corners[1], &corners[2]]);
        (0..3).all(|e| {
            crate::exact::implicit::orient2d_points(
                axis,
                [&corners[e], &corners[(e + 1) % 3], point],
            ) * o
                >= 0
        })
    }

    fn check_pair(a: &Tri, b: &Tri) {
        let contact = intersect(a, b);
        let expected = oracle_intersects(a, b);
        assert_eq!(contact.is_some(), expected, "a={a:?} b={b:?}");
        let Some(contact) = contact else { return };
        for point in &contact.points {
            assert!(
                point_in_closed_triangle(a, &point.point),
                "{point:?} not in A"
            );
            assert!(
                point_in_closed_triangle(b, &point.point),
                "{point:?} not in B"
            );
            match point.key.kind {
                KeyKind::VertexA => assert!(a.v.contains(&point.key.a0)),
                KeyKind::VertexB => assert!(b.v.contains(&point.key.b0)),
                _ => {}
            }
        }
        for (i, left) in contact.points.iter().enumerate() {
            for right in &contact.points[i + 1..] {
                assert!(
                    !same_point(&left.point, &right.point),
                    "duplicate {left:?} {right:?}"
                );
            }
        }
    }

    #[test]
    fn random_and_degenerate_pairs_match_the_oracle() {
        let mut rng = Rng(0x7777_1234_5678_9abc);
        for (scale, offset) in [(1.0, 0.0), (1.0e-25, 0.0), (1.0e20, 0.0), (1.0, 5.0e3)] {
            for _ in 0..3_000 {
                let a_points = [0; 3].map(|_| rng.point(scale, offset));
                let mut b_points = [0; 3].map(|_| rng.point(scale, offset));
                match rng.next_u64() % 6 {
                    // Share a vertex.
                    0 => b_points[0] = a_points[0],
                    // B vertex on an A edge midpoint (exact when representable).
                    1 => {
                        b_points[1] =
                            [0, 1, 2].map(|axis| (a_points[0][axis] + a_points[1][axis]) * 0.5)
                    }
                    // Coplanar: B in the plane of A via exact affine combos.
                    2 => {
                        for point in &mut b_points {
                            let s = (rng.next_u64() % 5) as f64 - 2.0;
                            let t = (rng.next_u64() % 5) as f64 - 2.0;
                            *point = [0, 1, 2].map(|axis| {
                                a_points[0][axis]
                                    + s * 0.5 * (a_points[1][axis] - a_points[0][axis])
                                    + t * 0.5 * (a_points[2][axis] - a_points[0][axis])
                            });
                        }
                    }
                    // Share an edge.
                    3 => {
                        b_points[0] = a_points[1];
                        b_points[1] = a_points[0];
                    }
                    _ => {}
                }
                if b_points
                    .iter()
                    .flatten()
                    .any(|v| f64::from(*v as f32) != *v)
                {
                    continue;
                }
                let (Some(a), Some(b)) = (tri(a_points, 0, 0), tri(b_points, 10, 1)) else {
                    continue;
                };
                // Shared positions get shared ids where the case shares them.
                check_pair(&a, &b);
            }
        }
    }

    #[test]
    fn transverse_segment_endpoints_have_canonical_keys() {
        // A horizontal triangle pierced by a vertical one through an edge.
        let a = tri([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]], 0, 0).unwrap();
        let b = tri([[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [6.0, 1.0, 0.0]], 10, 7).unwrap();
        let contact = intersect(&a, &b).unwrap();
        assert!(!contact.coplanar);
        assert_eq!(contact.points.len(), 2);
        let kinds: Vec<_> = contact.points.iter().map(|point| point.key.kind).collect();
        assert!(kinds.contains(&KeyKind::FaceEdge), "{kinds:?}");
        assert!(kinds.contains(&KeyKind::EdgeFace), "{kinds:?}");
        assert_eq!(contact.constraints_a.len(), 1);
        let _ = (BigInt::zero(), ScaledInputs::new([1.0]));
    }

    #[test]
    fn identical_and_touching_coplanar_pairs() {
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let a = tri(points, 0, 0).unwrap();
        let mut b = tri(points, 10, 1).unwrap();
        let contact = intersect(&a, &b).unwrap();
        assert!(contact.coplanar);
        assert_eq!(contact.points.len(), 3);
        assert_eq!(contact.aliases.len(), 3);
        b.p = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        let b = tri(b.p, 10, 1).unwrap();
        let contact = intersect(&a, &b).unwrap();
        assert_eq!(contact.points.len(), 1);
    }

    /// An edge of one triangle lying in the other's plane while an edge of
    /// the other crosses it: the contact point must be the crossing edge's
    /// intersection with the plane (a well-defined LPI), from either side.
    #[test]
    fn edge_in_the_other_plane_gives_finite_edge_edge_points() {
        let face = [[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]];
        let floor = [[0.0, -0.5, -0.5], [1.0, 0.5, -0.5], [1.0, -0.5, -0.5]];
        for (first, second) in [(face, floor), (floor, face)] {
            let a = tri(first, 0, 0).unwrap();
            let b = tri(second, 10, 1).unwrap();
            let contact = intersect(&a, &b).expect("touching");
            assert!(!contact.coplanar);
            for point in &contact.points {
                let p = point.point.approx();
                assert!(p.iter().all(|v| v.is_finite()), "{:?} {p:?}", point.key);
                assert_eq!(p[0], 0.5, "{:?}", point.key);
                assert_eq!(p[2], -0.5, "{:?}", point.key);
            }
            assert!(
                contact
                    .points
                    .iter()
                    .any(|point| point.point.to_f32() == [0.5, 0.0, -0.5])
            );
        }
    }
}
