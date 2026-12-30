//! Deterministic constrained triangulation of planar polygonal domains.
//!
//! This module deliberately separates a polygon domain from a triangle mesh.
//! One simple outer ring and zero or more simple, disjoint hole rings describe
//! a two-manifold region with boundary. Extra constraints may join existing
//! vertices inside that region. Inputs that are self-intersecting, degenerate,
//! non-manifold, or geometrically ambiguous are rejected rather than guessed.
//!
//! Construction uses Spade's constrained Delaunay triangulation, whose
//! orientation and in-circle decisions use adaptive exact predicates. The
//! validation predicates below use the same Shewchuk expansion arithmetic for
//! deterministic `f64` orientation signs. No tolerance is used to turn a near
//! miss into an intersection.

#![cfg_attr(test, allow(dead_code))]

#[cfg(target_arch = "wasm32")]
#[doc(hidden)]
pub mod preview_regions;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use spade::{
    AngleLimit, ConstrainedDelaunayTriangulation, DelaunayTriangulation, HasPosition, Point2,
    RefinementParameters, Triangulation,
    handles::{FixedFaceHandle, FixedVertexHandle, InnerTag},
};
use thiserror::Error;

/// Identifies one input boundary ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlanarRingId {
    Outer,
    Hole(u32),
}

/// Identifies an input segment for validation errors and output provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlanarSegmentProvenance {
    RingEdge { ring: PlanarRingId, edge: u32 },
    Constraint(u32),
}

/// Why an emitted triangle edge exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlanarEdgeProvenance {
    /// An unconstrained edge chosen by the constrained Delaunay triangulation.
    Interior,
    /// An edge from the polygon's outer or hole boundary.
    RingEdge { ring: PlanarRingId, input_edge: u32 },
    /// A caller-supplied interior constrained segment.
    Constraint { input_constraint: u32 },
}

/// A planar polygonal domain and optional existing-vertex constraints.
///
/// Indices in `outer`, `holes`, and `constraints` address `vertices`. Rings do
/// not repeat their first index at the end. Unreferenced input vertices are
/// allowed and are omitted from the triangulation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlanarPolygon {
    pub vertices: Vec<[f64; 2]>,
    pub outer: Vec<u32>,
    pub holes: Vec<Vec<u32>>,
    pub constraints: Vec<[u32; 2]>,
}

/// Resource limits for validating and triangulating one planar polygon.
///
/// The defaults are deliberately finite so malformed or adversarial browser
/// inputs cannot force unbounded quadratic validation on the calling thread.
/// Callers processing larger trusted data can raise individual limits and use
/// [`triangulate_planar_polygon_with_options`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanarTriangulationOptions {
    pub max_vertices: usize,
    pub max_holes: usize,
    pub max_segments: usize,
    pub max_output_triangles: usize,
    pub max_segment_pair_tests: usize,
    pub max_hole_pair_tests: usize,
    pub max_point_in_ring_edge_tests: usize,
}

impl Default for PlanarTriangulationOptions {
    fn default() -> Self {
        Self {
            max_vertices: 1_000_000,
            max_holes: 100_000,
            max_segments: 1_000_000,
            max_output_triangles: 2_500_000,
            max_segment_pair_tests: 8_000_000,
            max_hole_pair_tests: 1_000_000,
            max_point_in_ring_edge_tests: 16_000_000,
        }
    }
}

/// A bounded validation stage whose work limit was exhausted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanarWorkStage {
    SegmentPairs,
    HolePairs,
    PointInRingEdges,
}

/// Winding changes made before inserting boundary constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanarWindingReport {
    /// True when the input outer ring was clockwise and was reversed to CCW.
    pub outer_reversed: bool,
    /// One entry per hole. Holes are normalized to clockwise winding.
    pub holes_reversed: Vec<bool>,
    /// Canonically rotated, counterclockwise outer ring.
    pub normalized_outer: Vec<u32>,
    /// Canonically rotated, clockwise hole rings.
    pub normalized_holes: Vec<Vec<u32>>,
}

/// Maps one compact output vertex to the caller's input vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanarVertexProvenance {
    pub output_vertex: u32,
    pub input_vertex: u32,
}

/// Auditable provenance for one generated triangle and its directed edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanarTriangleProvenance {
    pub output_triangle: u32,
    /// Input vertex indices in the same CCW order as the output triangle.
    pub input_vertices: [u32; 3],
    /// Provenance for `(a,b)`, `(b,c)`, and `(c,a)` respectively.
    pub edges: [PlanarEdgeProvenance; 3],
}

/// Topological and geometric certification of the emitted patch.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarTopologyDiagnostics {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub boundary_edges: usize,
    pub interior_edges: usize,
    pub non_manifold_edges: usize,
    pub orientation_conflicts: usize,
    pub degenerate_triangles: usize,
    pub connected_components: usize,
    pub unreferenced_vertices: usize,
    pub euler_characteristic: isize,
    pub required_constraint_edges: usize,
    pub preserved_constraint_edges: usize,
    pub domain_area: f64,
    pub triangulated_area: f64,
    pub absolute_area_error: f64,
}

impl PlanarTopologyDiagnostics {
    /// Returns true for one consistently oriented two-manifold patch.
    pub fn is_manifold_with_boundary(&self) -> bool {
        self.triangle_count != 0
            && self.boundary_edges != 0
            && self.non_manifold_edges == 0
            && self.orientation_conflicts == 0
            && self.degenerate_triangles == 0
            && self.connected_components == 1
            && self.unreferenced_vertices == 0
            && self.required_constraint_edges == self.preserved_constraint_edges
    }

    /// Returns true when edge incidence or directed winding is non-manifold.
    ///
    /// A disconnected-but-otherwise-manifold collection is not called
    /// non-manifold here; callers can inspect `connected_components`
    /// independently.
    pub fn has_non_manifold_topology(&self) -> bool {
        self.non_manifold_edges != 0 || self.orientation_conflicts != 0
    }
}

/// Deterministic constrained triangulation result.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarTriangulation {
    /// Compact positions. Triangles index this array.
    pub vertices: Vec<[f64; 2]>,
    /// Counterclockwise triangles, cyclically rotated and lexicographically
    /// sorted for deterministic output.
    pub triangles: Vec<[u32; 3]>,
    pub vertex_provenance: Vec<PlanarVertexProvenance>,
    pub triangle_provenance: Vec<PlanarTriangleProvenance>,
    pub winding: PlanarWindingReport,
    pub diagnostics: PlanarTopologyDiagnostics,
}

/// Explicit failure modes for invalid or ambiguous planar domains.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum PlanarTriangulationError {
    #[error("the planar polygon has no vertices")]
    EmptyVertices,
    #[error("the planar polygon has too many vertices for u32 indices")]
    TooManyVertices,
    #[error("the planar polygon has too many holes for u32 provenance identifiers")]
    TooManyHoles,
    #[error("the planar polygon has too many constraints for u32 provenance identifiers")]
    TooManyConstraints,
    #[error("{ring:?} has too many edges for u32 provenance identifiers")]
    TooManyRingEdges { ring: PlanarRingId },
    #[error("the triangulation has too many triangles for u32 provenance identifiers")]
    TooManyOutputTriangles,
    #[error("input limit {resource} exceeded: requested {requested}, limit {limit}")]
    InputLimitExceeded {
        resource: &'static str,
        requested: usize,
        limit: usize,
    },
    #[error("validation work budget for {stage:?} exceeded its limit of {limit}")]
    WorkBudgetExceeded {
        stage: PlanarWorkStage,
        limit: usize,
    },
    #[error("capacity overflow while sizing {resource}")]
    CapacityOverflow { resource: &'static str },
    #[error("allocation failed while reserving {resource}")]
    AllocationFailed { resource: &'static str },
    #[error("vertex {vertex} contains a non-finite coordinate")]
    NonFiniteVertex { vertex: usize },
    #[error("vertex {vertex} is outside the exact-predicate coordinate range")]
    CoordinateOutOfRange { vertex: usize },
    #[error("{ring:?} has {vertices} vertices; at least three are required")]
    RingTooShort { ring: PlanarRingId, vertices: usize },
    #[error("{ring:?} references vertex {vertex}, but only {vertex_count} exist")]
    InvalidRingIndex {
        ring: PlanarRingId,
        vertex: u32,
        vertex_count: usize,
    },
    #[error("constraint {constraint} references vertex {vertex}, but only {vertex_count} exist")]
    InvalidConstraintIndex {
        constraint: usize,
        vertex: u32,
        vertex_count: usize,
    },
    #[error("{ring:?} repeats vertex {vertex}")]
    RepeatedRingVertex { ring: PlanarRingId, vertex: u32 },
    #[error("vertex {second} duplicates the position of vertex {first}")]
    DuplicatePosition { first: u32, second: u32 },
    #[error("{ring:?} is collinear or has zero area")]
    DegenerateRing { ring: PlanarRingId },
    #[error("segments {first:?} and {second:?} intersect or overlap ambiguously")]
    SegmentIntersection {
        first: PlanarSegmentProvenance,
        second: PlanarSegmentProvenance,
    },
    #[error("hole {hole} is not strictly inside the outer ring")]
    HoleOutside { hole: usize },
    #[error("holes {first} and {second} overlap or are nested")]
    OverlappingHoles { first: usize, second: usize },
    #[error("constraint {constraint} has identical endpoints")]
    DegenerateConstraint { constraint: usize },
    #[error("constraint {constraint} is not strictly contained in the polygon domain")]
    ConstraintOutside { constraint: usize },
    #[error("a constrained edge could not be inserted without an intersection")]
    ConstraintInsertionFailed,
    #[error("the constrained triangulator produced an invalid polygon patch: {0}")]
    InvalidOutput(&'static str),
}

/// Triangulates a validated polygonal domain with constrained Delaunay edges.
///
/// Ring winding is normalized automatically. The returned triangles always
/// address a compact vertex array and are deterministic for identical input.
/// In a domain with holes, each convex cell of exactly cocircular adjacent
/// triangles is triangulated from its smallest input vertex index. Ring edges
/// and caller-supplied constraints separate cells and always survive.
pub fn triangulate_planar_polygon(
    polygon: &PlanarPolygon,
) -> Result<PlanarTriangulation, PlanarTriangulationError> {
    triangulate_planar_polygon_with_options(polygon, &PlanarTriangulationOptions::default())
}

/// Triangulates with explicit resource and validation-work limits.
pub fn triangulate_planar_polygon_with_options(
    polygon: &PlanarPolygon,
    options: &PlanarTriangulationOptions,
) -> Result<PlanarTriangulation, PlanarTriangulationError> {
    let prepared = PreparedPolygon::new(polygon, options)?;
    let raw = build_cdt(&prepared)?;
    assemble_output(prepared, raw, options)
}

/// [`triangulate_planar_polygon_with_options`] for rings that may also have
/// corners on a straight line between their neighbours.
pub(crate) fn triangulate_with_straight_corners(
    polygon: &PlanarPolygon,
    options: &PlanarTriangulationOptions,
) -> Result<PlanarTriangulation, PlanarTriangulationError> {
    let prepared = PreparedPolygon::with_corners(polygon, options, true)?;
    let raw = build_cdt(&prepared)?;
    assemble_output(prepared, raw, options)
}

/// Largest ring handled by [`triangulate_simple_ring_canonical`]; larger
/// rings take the general path.
pub(crate) const SIMPLE_RING_FAST_MAX: usize = 48;

/// Reusable scratch of [`triangulate_simple_ring_canonical`].
#[derive(Default)]
pub(crate) struct SimpleRingScratch {
    ring: Vec<u32>,
    previous: Vec<u32>,
    next: Vec<u32>,
    triangles: Vec<[u32; 3]>,
    edges: Vec<(u64, u32, u8)>,
    area: Vec<f64>,
    area_scratch: Vec<f64>,
}

/// The triangles of [`triangulate_planar_polygon_with_options`] for the polygon
/// `{ vertices, outer: 0..n, holes: [], constraints: [] }`, written to `output`
/// in its order (`triangle_provenance[i].input_vertices`, which equal the
/// compact triangles here because every vertex is a ring vertex), or `false`
/// when this path cannot prove that result and the caller must run the
/// general path.
///
/// Proof obligations, all checked here with the general path's own exact
/// predicates: every validation stage of the general path passes (sizes,
/// coordinates, distinct positions, a non-degenerate winding, no segment pair
/// the sweep would reject, the work budgets); the ring is then a simple
/// polygon. It is ear-clipped with exact orientation tests and Lawson-flipped
/// with Shewchuk's exact in-circle test until every interior edge is locally
/// Delaunay. If every interior edge is then *strictly* locally Delaunay, the
/// constrained Delaunay triangulation of the polygon is unique, so Spade's
/// faces inside the ring are exactly these triangles, and the general path's
/// canonical rotation and lexicographic sort give the order written here.
/// Any tie (a co-circular quadruple across an interior edge), any ring the
/// clipper cannot finish, and any input outside the checked envelope returns
/// `false`.
pub(crate) fn triangulate_simple_ring_canonical(
    vertices: &[[f64; 2]],
    options: &PlanarTriangulationOptions,
    scratch: &mut SimpleRingScratch,
    output: &mut Vec<[u32; 3]>,
) -> bool {
    let count = vertices.len();
    if !(3..=SIMPLE_RING_FAST_MAX).contains(&count)
        || count > options.max_vertices
        || count > options.max_segments
        || count - 2 > options.max_output_triangles
        || count * (count - 1) / 2 > options.max_segment_pair_tests
    {
        return false;
    }
    for point in vertices {
        if !point[0].is_finite()
            || !point[1].is_finite()
            || spade::validate_coordinate(point[0]).is_err()
            || spade::validate_coordinate(point[1]).is_err()
            || !point.iter().all(|&value| {
                // 2^-100 ..= 2^100
                value == 0.0
                    || (f64::from_bits(923 << 52)..=f64::from_bits(1123 << 52))
                        .contains(&value.abs())
            })
        {
            // Outside this magnitude envelope an exact predicate or the
            // exact area expansion could underflow or overflow; the general
            // path decides such rings.
            return false;
        }
    }
    for first in 0..count {
        let key = (
            canonical_bits(vertices[first][0]),
            canonical_bits(vertices[first][1]),
        );
        for second in first + 1..count {
            if key
                == (
                    canonical_bits(vertices[second][0]),
                    canonical_bits(vertices[second][1]),
                )
            {
                return false;
            }
        }
    }
    // `ring_is_ccw` on the identity ring, without a `PlanarPolygon`.
    let extreme = (0..count)
        .min_by(|&left, &right| {
            vertices[left][0]
                .total_cmp(&vertices[right][0])
                .then_with(|| vertices[left][1].total_cmp(&vertices[right][1]))
        })
        .expect("ring has vertices");
    let turn = orient2d(
        vertices[(extreme + count - 1) % count],
        vertices[extreme],
        vertices[(extreme + 1) % count],
    );
    if turn == 0.0 {
        return false;
    }
    let ring = &mut scratch.ring;
    ring.clear();
    ring.extend(0..count as u32);
    if turn < 0.0 {
        // `normalize_ring`: reverse after the first vertex; vertex 0 stays
        // first after the canonical rotation.
        ring[1..].reverse();
    }

    // Every ring-edge pair the sweep could test, with its acceptance rule.
    for left in 0..count {
        let left_segment = (ring[left], ring[(left + 1) % count]);
        let left_from = vertices[left_segment.0 as usize];
        let left_to = vertices[left_segment.1 as usize];
        let left_bounds = [
            left_from[0].min(left_to[0]),
            left_from[1].min(left_to[1]),
            left_from[0].max(left_to[0]),
            left_from[1].max(left_to[1]),
        ];
        for right in left + 1..count {
            let right_segment = (ring[right], ring[(right + 1) % count]);
            let right_from = vertices[right_segment.0 as usize];
            let right_to = vertices[right_segment.1 as usize];
            let right_bounds = [
                right_from[0].min(right_to[0]),
                right_from[1].min(right_to[1]),
                right_from[0].max(right_to[0]),
                right_from[1].max(right_to[1]),
            ];
            if right_bounds[0] > left_bounds[2]
                || left_bounds[0] > right_bounds[2]
                || right_bounds[3] < left_bounds[1]
                || right_bounds[1] > left_bounds[3]
            {
                // The sweep skips or accepts every pair with disjoint
                // bounds: such segments are exactly disjoint.
                continue;
            }
            match ring_segment_relation(vertices, left_segment, right_segment) {
                SegmentRelation::Disjoint => {}
                SegmentRelation::SharedEndpoint
                    if !ring_segments_collinear_at_shared(vertices, left_segment, right_segment) => {}
                _ => return false,
            }
        }
    }

    // The general path's exact domain area, accumulated in its order; it
    // rejects a ring whose area is not a positive finite f64.
    scratch.area.clear();
    scratch.area.push(0.0);
    let anchor = vertices[ring[0] as usize];
    for index in 1..count - 1 {
        let term = orient2d_expansion(
            anchor,
            vertices[ring[index] as usize],
            vertices[ring[index + 1] as usize],
        );
        add_expansion_assign(&mut scratch.area, &mut scratch.area_scratch, term.as_slice());
    }
    let area = estimate(&scratch.area) * 0.5;
    if expansion_sign(&scratch.area) <= 0 || !area.is_finite() || area <= 0.0 {
        return false;
    }
    let ring = &scratch.ring;

    // Exact ear clipping of the counterclockwise ring.
    let previous = &mut scratch.previous;
    let next = &mut scratch.next;
    previous.clear();
    next.clear();
    previous.extend((0..count).map(|index| ((index + count - 1) % count) as u32));
    next.extend((0..count).map(|index| ((index + 1) % count) as u32));
    let triangles = &mut scratch.triangles;
    triangles.clear();
    let mut remaining = count;
    let mut current = 0_usize;
    while remaining > 3 {
        let mut clipped = false;
        for _ in 0..remaining {
            let before = previous[current] as usize;
            let after = next[current] as usize;
            let a = vertices[ring[before] as usize];
            let b = vertices[ring[current] as usize];
            let c = vertices[ring[after] as usize];
            if orient2d(a, b, c) > 0.0 {
                let mut blocked = false;
                let mut other = next[after] as usize;
                while other != before {
                    let point = vertices[ring[other] as usize];
                    if orient2d(a, b, point) >= 0.0
                        && orient2d(b, c, point) >= 0.0
                        && orient2d(c, a, point) >= 0.0
                    {
                        blocked = true;
                        break;
                    }
                    other = next[other] as usize;
                }
                if !blocked {
                    triangles.push([ring[before], ring[current], ring[after]]);
                    next[before] = after as u32;
                    previous[after] = before as u32;
                    remaining -= 1;
                    current = after;
                    clipped = true;
                    break;
                }
            }
            current = next[current] as usize;
        }
        if !clipped {
            return false;
        }
    }
    let before = previous[current] as usize;
    let after = next[current] as usize;
    let last = [ring[before], ring[current], ring[after]];
    if orient2d(
        vertices[last[0] as usize],
        vertices[last[1] as usize],
        vertices[last[2] as usize],
    ) <= 0.0
    {
        return false;
    }
    triangles.push(last);

    // Lawson flips to the constrained Delaunay triangulation, then a strict
    // certificate on every interior edge.
    let is_ring_edge = |from: u32, to: u32| {
        let (low, high) = if from < to { (from, to) } else { (to, from) };
        high - low == 1 || (low == 0 && high as usize == count - 1)
    };
    let in_circle = |a: u32, b: u32, c: u32, d: u32| {
        let coord = |vertex: u32| robust::Coord {
            x: vertices[vertex as usize][0],
            y: vertices[vertex as usize][1],
        };
        robust::incircle(coord(a), coord(b), coord(c), coord(d))
    };
    let edges = &mut scratch.edges;
    let flip_limit = count * count * 4;
    let mut flips = 0_usize;
    loop {
        edges.clear();
        for (triangle, vertex) in triangles.iter().enumerate() {
            for corner in 0..3 {
                let from = vertex[corner];
                let to = vertex[(corner + 1) % 3];
                if !is_ring_edge(from, to) {
                    let (low, high) = if from < to { (from, to) } else { (to, from) };
                    edges.push((
                        (u64::from(low) << 32) | u64::from(high),
                        triangle as u32,
                        corner as u8,
                    ));
                }
            }
        }
        edges.sort_unstable();
        let mut flipped = false;
        let mut certified = true;
        let mut index = 0;
        while index < edges.len() {
            if index + 1 >= edges.len() || edges[index + 1].0 != edges[index].0 {
                // An interior edge used once: not a triangulation.
                return false;
            }
            if index + 2 < edges.len() && edges[index + 2].0 == edges[index].0 {
                return false;
            }
            let (_, first, first_corner) = edges[index];
            let (_, second, second_corner) = edges[index + 1];
            index += 2;
            let first_triangle = triangles[first as usize];
            let second_triangle = triangles[second as usize];
            let a = first_triangle[first_corner as usize];
            let b = first_triangle[(first_corner as usize + 1) % 3];
            let c = first_triangle[(first_corner as usize + 2) % 3];
            let d = second_triangle[(second_corner as usize + 2) % 3];
            if second_triangle[second_corner as usize] != b
                || second_triangle[(second_corner as usize + 1) % 3] != a
            {
                return false;
            }
            let side = in_circle(a, b, c, d);
            if side > 0.0 {
                flips += 1;
                if flips > flip_limit {
                    return false;
                }
                triangles[first as usize] = [a, d, c];
                triangles[second as usize] = [d, b, c];
                flipped = true;
                break;
            }
            if side == 0.0 {
                certified = false;
            }
        }
        if !flipped {
            if !certified {
                return false;
            }
            break;
        }
    }
    output.clear();
    output.extend(triangles.iter().map(|&triangle| canonical_triangle(triangle)));
    output.sort_unstable();
    true
}

fn ring_segment_relation(
    vertices: &[[f64; 2]],
    first: (u32, u32),
    second: (u32, u32),
) -> SegmentRelation {
    segment_relation_points(
        [
            vertices[first.0 as usize],
            vertices[first.1 as usize],
            vertices[second.0 as usize],
            vertices[second.1 as usize],
        ],
        [first.0, first.1]
            .into_iter()
            .any(|vertex| vertex == second.0 || vertex == second.1),
    )
}

fn ring_segments_collinear_at_shared(
    vertices: &[[f64; 2]],
    first: (u32, u32),
    second: (u32, u32),
) -> bool {
    let shared = if first.0 == second.0 || first.0 == second.1 {
        first.0
    } else if first.1 == second.0 || first.1 == second.1 {
        first.1
    } else {
        return false;
    };
    let first_other = if first.0 == shared { first.1 } else { first.0 };
    let second_other = if second.0 == shared {
        second.1
    } else {
        second.0
    };
    orient2d(
        vertices[first_other as usize],
        vertices[shared as usize],
        vertices[second_other as usize],
    ) == 0.0
}

/// How the CPU triangulator is constructed.
///
/// Point-set Delaunay defaults to `StableBulk`. Quality refinement keeps both
/// paths explicit and defaults to `IncrementalReference`, which inserts the
/// same canonical sites one at a time and won the constrained refinement A/B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DelaunayCpuAlgorithm {
    #[default]
    StableBulk,
    IncrementalReference,
}

/// Policy for multiple input sites at the exact same binary `f64` position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DelaunayDuplicatePolicy {
    /// Reject the second site with a typed error.
    #[default]
    Reject,
    /// Emit one site and retain every source index in sorted provenance.
    Merge,
}

/// Bounded options for an unconstrained two-dimensional Delaunay triangulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelaunayPointSetOptions {
    pub duplicate_policy: DelaunayDuplicatePolicy,
    pub algorithm: DelaunayCpuAlgorithm,
    pub max_input_points: usize,
    pub max_output_triangles: usize,
    pub max_workspace_bytes: usize,
}

impl Default for DelaunayPointSetOptions {
    fn default() -> Self {
        Self {
            duplicate_policy: DelaunayDuplicatePolicy::Reject,
            algorithm: DelaunayCpuAlgorithm::StableBulk,
            max_input_points: 1_000_000,
            max_output_triangles: 2_000_000,
            max_workspace_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Maps one compact Delaunay site to one or more coincident input sites.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelaunayVertexProvenance {
    pub output_vertex: u32,
    pub input_vertices: Vec<u32>,
}

/// Independently auditable topology for an unconstrained Delaunay point set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelaunayPointSetDiagnostics {
    pub input_points: usize,
    pub unique_points: usize,
    pub merged_duplicate_points: usize,
    pub triangle_count: usize,
    pub convex_hull_edges: usize,
    pub interior_edges: usize,
    pub degenerate_triangles: usize,
    /// Spade's adaptive exact orientation and in-circle predicates constructed
    /// every unconstrained edge in this triangulation.
    pub exact_predicate_delaunay: bool,
}

/// Deterministic, compact Delaunay triangulation of a general point set.
#[derive(Clone, Debug, PartialEq)]
pub struct DelaunayPointSetTriangulation {
    pub vertices: Vec<[f64; 2]>,
    pub triangles: Vec<[u32; 3]>,
    pub vertex_provenance: Vec<DelaunayVertexProvenance>,
    pub diagnostics: DelaunayPointSetDiagnostics,
}

/// Typed point-set failures. No epsilon is used to merge near sites.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum DelaunayPointSetError {
    #[error("at least three unique, non-collinear sites are required")]
    InsufficientDimension,
    #[error("the point set has too many sites for u32 indices")]
    TooManyPoints,
    #[error("input limit {resource} exceeded: requested {requested}, limit {limit}")]
    LimitExceeded {
        resource: &'static str,
        requested: usize,
        limit: usize,
    },
    #[error("workspace estimate overflowed")]
    WorkspaceOverflow,
    #[error("allocation failed while reserving {resource}")]
    AllocationFailed { resource: &'static str },
    #[error("site {point} contains a non-finite coordinate")]
    NonFinitePoint { point: usize },
    #[error("site {point} is outside the exact-predicate coordinate range")]
    CoordinateOutOfRange { point: usize },
    #[error("site {second} duplicates the exact position of site {first}")]
    DuplicatePosition { first: u32, second: u32 },
    #[error("the exact-predicate Delaunay builder rejected the input")]
    ConstructionFailed,
    #[error("the Delaunay builder emitted an invalid result: {0}")]
    InvalidOutput(&'static str),
}

/// Triangulates a general point set using the optimized stable bulk builder.
pub fn triangulate_delaunay_points(
    points: &[[f64; 2]],
) -> Result<DelaunayPointSetTriangulation, DelaunayPointSetError> {
    triangulate_delaunay_points_with_options(points, &DelaunayPointSetOptions::default())
}

/// Triangulates a general point set with explicit duplicate, resource, and
/// optimized/reference CPU policies.
pub fn triangulate_delaunay_points_with_options(
    points: &[[f64; 2]],
    options: &DelaunayPointSetOptions,
) -> Result<DelaunayPointSetTriangulation, DelaunayPointSetError> {
    if points.len() > options.max_input_points {
        return Err(DelaunayPointSetError::LimitExceeded {
            resource: "input points",
            requested: points.len(),
            limit: options.max_input_points,
        });
    }
    u32::try_from(points.len()).map_err(|_| DelaunayPointSetError::TooManyPoints)?;
    for (point, position) in points.iter().enumerate() {
        if !position[0].is_finite() || !position[1].is_finite() {
            return Err(DelaunayPointSetError::NonFinitePoint { point });
        }
        if spade::validate_coordinate(position[0]).is_err()
            || spade::validate_coordinate(position[1]).is_err()
        {
            return Err(DelaunayPointSetError::CoordinateOutOfRange { point });
        }
    }

    let maximum_triangles = points
        .len()
        .checked_mul(2)
        .ok_or(DelaunayPointSetError::WorkspaceOverflow)?;
    if maximum_triangles > options.max_output_triangles.saturating_add(6) {
        // This conservative preflight is tightened against the actual result
        // below. The additive hull allowance prevents rejecting a legal small
        // limit merely because Euler's worst case is `2n - 5`.
        let requested = maximum_triangles.saturating_sub(5);
        if requested > options.max_output_triangles {
            return Err(DelaunayPointSetError::LimitExceeded {
                resource: "output triangles",
                requested,
                limit: options.max_output_triangles,
            });
        }
    }
    let workspace = points
        .len()
        .checked_mul(192)
        .and_then(|bytes| {
            maximum_triangles
                .checked_mul(96)
                .and_then(|faces| bytes.checked_add(faces))
        })
        .ok_or(DelaunayPointSetError::WorkspaceOverflow)?;
    if workspace > options.max_workspace_bytes {
        return Err(DelaunayPointSetError::LimitExceeded {
            resource: "workspace bytes",
            requested: workspace,
            limit: options.max_workspace_bytes,
        });
    }

    let mut groups = BTreeMap::<(u64, u64), ([f64; 2], Vec<u32>)>::new();
    for (input, &position) in points.iter().enumerate() {
        let input = u32::try_from(input).map_err(|_| DelaunayPointSetError::TooManyPoints)?;
        let key = (canonical_bits(position[0]), canonical_bits(position[1]));
        if let Some((_, sources)) = groups.get_mut(&key) {
            if options.duplicate_policy == DelaunayDuplicatePolicy::Reject {
                return Err(DelaunayPointSetError::DuplicatePosition {
                    first: sources[0],
                    second: input,
                });
            }
            sources
                .try_reserve(1)
                .map_err(|_| DelaunayPointSetError::AllocationFailed {
                    resource: "duplicate provenance",
                })?;
            sources.push(input);
        } else {
            let mut sources = Vec::new();
            sources
                .try_reserve_exact(1)
                .map_err(|_| DelaunayPointSetError::AllocationFailed {
                    resource: "point provenance",
                })?;
            sources.push(input);
            groups.insert(key, (position, sources));
        }
    }
    if groups.len() < 3 {
        return Err(DelaunayPointSetError::InsufficientDimension);
    }
    let mut unique = groups.into_values().collect::<Vec<_>>();
    unique.sort_by(|left, right| compare_point(left.0, right.0));
    let mut sites = Vec::new();
    sites
        .try_reserve_exact(unique.len())
        .map_err(|_| DelaunayPointSetError::AllocationFailed {
            resource: "Delaunay sites",
        })?;
    for (source, (position, _)) in unique.iter().enumerate() {
        sites.push(PointSetVertex {
            position: Point2::new(position[0], position[1]),
            source: u32::try_from(source).map_err(|_| DelaunayPointSetError::TooManyPoints)?,
        });
    }
    let triangulation: DelaunayTriangulation<PointSetVertex> = match options.algorithm {
        DelaunayCpuAlgorithm::StableBulk => DelaunayTriangulation::bulk_load_stable(sites)
            .map_err(|_| DelaunayPointSetError::ConstructionFailed)?,
        DelaunayCpuAlgorithm::IncrementalReference => {
            let mut triangulation = DelaunayTriangulation::new();
            for site in sites {
                triangulation
                    .insert(site)
                    .map_err(|_| DelaunayPointSetError::ConstructionFailed)?;
            }
            triangulation
        }
    };
    if triangulation.num_vertices() != unique.len() {
        return Err(DelaunayPointSetError::InvalidOutput(
            "the builder merged non-duplicate sites",
        ));
    }
    let mut triangles = Vec::new();
    triangles
        .try_reserve_exact(triangulation.num_inner_faces())
        .map_err(|_| DelaunayPointSetError::AllocationFailed {
            resource: "Delaunay triangles",
        })?;
    let mut degenerate_triangles = 0;
    for face in triangulation.inner_faces() {
        let mut triangle = face.vertices().map(|vertex| vertex.data().source);
        let orientation = orient2d(
            unique[triangle[0] as usize].0,
            unique[triangle[1] as usize].0,
            unique[triangle[2] as usize].0,
        );
        if orientation == 0.0 {
            degenerate_triangles += 1;
        } else if orientation < 0.0 {
            triangle.swap(1, 2);
        }
        triangles.push(canonical_triangle(triangle));
    }
    if triangles.is_empty() {
        return Err(DelaunayPointSetError::InsufficientDimension);
    }
    triangles.sort_unstable();
    if triangles.len() > options.max_output_triangles {
        return Err(DelaunayPointSetError::LimitExceeded {
            resource: "output triangles",
            requested: triangles.len(),
            limit: options.max_output_triangles,
        });
    }
    if degenerate_triangles != 0 || triangles.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(DelaunayPointSetError::InvalidOutput(
            "degenerate or duplicate triangles were emitted",
        ));
    }
    let mut edge_counts = BTreeMap::<(u32, u32), usize>::new();
    for &[a, b, c] in &triangles {
        for edge in [(a, b), (b, c), (c, a)] {
            *edge_counts.entry(edge_key(edge.0, edge.1)).or_default() += 1;
        }
    }
    if edge_counts.values().any(|&count| count > 2) {
        return Err(DelaunayPointSetError::InvalidOutput(
            "a non-manifold edge was emitted",
        ));
    }
    let convex_hull_edges = edge_counts.values().filter(|&&count| count == 1).count();
    let interior_edges = edge_counts.values().filter(|&&count| count == 2).count();
    let mut vertices = Vec::new();
    vertices.try_reserve_exact(unique.len()).map_err(|_| {
        DelaunayPointSetError::AllocationFailed {
            resource: "compact Delaunay vertices",
        }
    })?;
    let mut vertex_provenance = Vec::new();
    vertex_provenance
        .try_reserve_exact(unique.len())
        .map_err(|_| DelaunayPointSetError::AllocationFailed {
            resource: "Delaunay vertex provenance",
        })?;
    for (output, (position, sources)) in unique.into_iter().enumerate() {
        vertices.push(position);
        vertex_provenance.push(DelaunayVertexProvenance {
            output_vertex: u32::try_from(output)
                .map_err(|_| DelaunayPointSetError::TooManyPoints)?,
            input_vertices: sources,
        });
    }
    Ok(DelaunayPointSetTriangulation {
        diagnostics: DelaunayPointSetDiagnostics {
            input_points: points.len(),
            unique_points: vertices.len(),
            merged_duplicate_points: points.len() - vertices.len(),
            triangle_count: triangles.len(),
            convex_hull_edges,
            interior_edges,
            degenerate_triangles,
            exact_predicate_delaunay: true,
        },
        vertices,
        triangles,
        vertex_provenance,
    })
}

#[derive(Clone, Copy, Debug)]
struct PointSetVertex {
    position: Point2<f64>,
    source: u32,
}

impl HasPosition for PointSetVertex {
    type Scalar = f64;

    fn position(&self) -> Point2<f64> {
        self.position
    }
}

fn compare_point(left: [f64; 2], right: [f64; 2]) -> std::cmp::Ordering {
    left[0]
        .total_cmp(&right[0])
        .then_with(|| left[1].total_cmp(&right[1]))
}

/// Quality and resource policy for constrained Delaunay refinement.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarRefinementOptions {
    /// Exact domain-validation limits used before refinement starts.
    pub validation: PlanarTriangulationOptions,
    pub algorithm: DelaunayCpuAlgorithm,
    /// Requested lower bound in degrees. Zero disables angle refinement.
    pub min_angle_degrees: f64,
    /// Requested upper area bound. `None` disables area refinement.
    pub max_triangle_area: Option<f64>,
    pub max_additional_vertices: usize,
    pub max_output_triangles: usize,
    pub max_workspace_bytes: usize,
    /// Upper bound for the independent final vertex/subsegment encroachment
    /// audit. The audit is quadratic in the worst case, but always bounded.
    pub max_encroachment_tests: usize,
    /// Turn a truthful incomplete quality certificate into a typed error.
    pub require_quality_target: bool,
}

impl Default for PlanarRefinementOptions {
    fn default() -> Self {
        Self {
            validation: PlanarTriangulationOptions::default(),
            algorithm: DelaunayCpuAlgorithm::IncrementalReference,
            min_angle_degrees: 20.0,
            max_triangle_area: None,
            max_additional_vertices: 250_000,
            max_output_triangles: 2_500_000,
            max_workspace_bytes: 768 * 1024 * 1024,
            max_encroachment_tests: 16_000_000,
            require_quality_target: false,
        }
    }
}

/// Stable origin of an output vertex. Segment ordinals increase along the
/// normalized source segment; interior ordinals use lexicographic position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefinedPlanarVertexOrigin {
    Input {
        input_vertex: u32,
    },
    SegmentSteiner {
        segment: PlanarSegmentProvenance,
        ordinal: u32,
    },
    InteriorSteiner {
        ordinal: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefinedPlanarVertexProvenance {
    pub output_vertex: u32,
    pub origin: RefinedPlanarVertexOrigin,
}

/// Provenance of a refined triangle edge. A source segment may be represented
/// by several consecutive subsegments after encroachment splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefinedPlanarEdgeProvenance {
    Interior,
    SourceSegment(PlanarSegmentProvenance),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefinedPlanarTriangleProvenance {
    pub output_triangle: u32,
    pub edges: [RefinedPlanarEdgeProvenance; 3],
}

/// Independent evidence for the requested angle/area bounds and constraint
/// preservation. `target_met` is never inferred merely from the refiner's
/// completion flag.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarQualityCertificate {
    pub requested_min_angle_degrees: f64,
    pub requested_max_triangle_area: Option<f64>,
    pub actual_min_angle_degrees: f64,
    pub actual_max_triangle_area: f64,
    pub below_min_angle_triangles: usize,
    pub above_max_area_triangles: usize,
    pub encroached_constraint_subsegments: usize,
    pub original_constraint_segments: usize,
    pub preserved_constraint_segments: usize,
    pub boundary_segments: usize,
    pub segment_steiner_vertices: usize,
    pub interior_steiner_vertices: usize,
    pub refinement_complete: bool,
    pub target_met: bool,
    /// The CDT and all edge restoration were performed with Spade's adaptive
    /// exact orientation and in-circle predicates.
    pub exact_predicate_constrained_delaunay: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RefinedPlanarTriangulation {
    pub vertices: Vec<[f64; 2]>,
    pub triangles: Vec<[u32; 3]>,
    pub vertex_provenance: Vec<RefinedPlanarVertexProvenance>,
    pub triangle_provenance: Vec<RefinedPlanarTriangleProvenance>,
    pub winding: PlanarWindingReport,
    pub diagnostics: PlanarTopologyDiagnostics,
    pub quality: PlanarQualityCertificate,
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum PlanarRefinementError {
    #[error(transparent)]
    InvalidDomain(#[from] PlanarTriangulationError),
    #[error("invalid refinement option: {0}")]
    InvalidOptions(&'static str),
    #[error("refinement limit {resource} exceeded: requested {requested}, limit {limit}")]
    LimitExceeded {
        resource: &'static str,
        requested: usize,
        limit: usize,
    },
    #[error("capacity overflow while sizing {0}")]
    CapacityOverflow(&'static str),
    #[error("allocation failed while reserving {0}")]
    AllocationFailed(&'static str),
    #[error("the exact-predicate constrained Delaunay builder rejected the input")]
    ConstructionFailed,
    #[error("a generated constraint edge has no unique source segment")]
    AmbiguousSegmentProvenance,
    #[error("refinement emitted invalid topology: {0}")]
    InvalidOutput(&'static str),
    #[error(
        "the requested quality target was not met ({below_min_angle_triangles} angle failures, {above_max_area_triangles} area failures)"
    )]
    QualityTargetNotMet {
        below_min_angle_triangles: usize,
        above_max_area_triangles: usize,
    },
}

/// Quality-refines a validated polygonal domain with deterministic Steiner
/// provenance and finite resource limits.
pub fn refine_planar_polygon(
    polygon: &PlanarPolygon,
) -> Result<RefinedPlanarTriangulation, PlanarRefinementError> {
    refine_planar_polygon_with_options(polygon, &PlanarRefinementOptions::default())
}

/// Quality-refines with explicit angle, area, CPU A/B, and resource policy.
pub fn refine_planar_polygon_with_options(
    polygon: &PlanarPolygon,
    options: &PlanarRefinementOptions,
) -> Result<RefinedPlanarTriangulation, PlanarRefinementError> {
    with_refinement(polygon, options, |plan| {
        let included = classify_refined_faces(&plan.raw_faces, &plan.boundary_directions)?;
        assemble_refined_output(plan, included, options)
    })
}

// Keep the original refinement workspace alive through CPU certification.
fn with_refinement<'a, T>(
    polygon: &'a PlanarPolygon,
    options: &PlanarRefinementOptions,
    finish: impl FnOnce(RefinementRegions<'a>) -> Result<T, PlanarRefinementError>,
) -> Result<T, PlanarRefinementError> {
    validate_refinement_options(options)?;
    let prepared = PreparedPolygon::new(polygon, &options.validation)?;
    let maximum_vertices = prepared
        .active_vertices
        .len()
        .checked_add(options.max_additional_vertices)
        .ok_or(PlanarRefinementError::CapacityOverflow("refined vertices"))?;
    let estimated_triangles = maximum_vertices
        .checked_mul(2)
        .ok_or(PlanarRefinementError::CapacityOverflow("refined triangles"))?;
    if estimated_triangles.saturating_sub(2) > options.max_output_triangles {
        // A cap on inserted vertices remains authoritative. Do not require the
        // output cap to cover an impossible convex-hull worst case unless even
        // the initial patch already exceeds it.
        let initial_triangles = expected_output_triangle_count(
            prepared.boundary_segments.len(),
            prepared.active_vertices.len(),
            prepared.boundary_vertices.len(),
            prepared.holes.len(),
        )?;
        if initial_triangles > options.max_output_triangles {
            return Err(PlanarRefinementError::LimitExceeded {
                resource: "output triangles",
                requested: initial_triangles,
                limit: options.max_output_triangles,
            });
        }
    }
    let estimated_workspace = maximum_vertices
        .checked_mul(640)
        .and_then(|vertices| {
            estimated_triangles
                .checked_mul(384)
                .and_then(|triangles| vertices.checked_add(triangles))
        })
        .and_then(|bytes| {
            prepared
                .boundary_segments
                .len()
                .checked_add(prepared.constraint_segments.len())
                .and_then(|segments| segments.checked_mul(256))
                .and_then(|segments| bytes.checked_add(segments))
        })
        .ok_or(PlanarRefinementError::CapacityOverflow(
            "refinement workspace",
        ))?;
    if estimated_workspace > options.max_workspace_bytes {
        return Err(PlanarRefinementError::LimitExceeded {
            resource: "workspace bytes",
            requested: estimated_workspace,
            limit: options.max_workspace_bytes,
        });
    }

    let mut source_to_site = vec![None; polygon.vertices.len()];
    let mut sites = try_refine_vec(prepared.active_vertices.len(), "refinement sites")?;
    for (site, &input_vertex) in prepared.active_vertices.iter().enumerate() {
        let site = u32::try_from(site)
            .map_err(|_| PlanarRefinementError::CapacityOverflow("site identifiers"))?;
        source_to_site[input_vertex as usize] = Some(site);
        let position = polygon.vertices[input_vertex as usize];
        sites.push(RefinementVertex {
            position: Point2::new(position[0], position[1]),
            input_vertex: Some(input_vertex),
        });
    }
    let mut source_segments = try_refine_vec(
        prepared
            .boundary_segments
            .len()
            .checked_add(prepared.constraint_segments.len())
            .ok_or(PlanarRefinementError::CapacityOverflow("source segments"))?,
        "source segments",
    )?;
    for (segment, boundary) in prepared
        .boundary_segments
        .iter()
        .map(|segment| (*segment, true))
        .chain(
            prepared
                .constraint_segments
                .iter()
                .map(|segment| (*segment, false)),
        )
    {
        source_segments.push(RefinementSourceSegment {
            from: source_to_site[segment.from as usize].expect("active segment endpoint"),
            to: source_to_site[segment.to as usize].expect("active segment endpoint"),
            from_position: polygon.vertices[segment.from as usize],
            to_position: polygon.vertices[segment.to as usize],
            provenance: segment.provenance,
            boundary,
        });
    }
    let mut edge_indices = try_refine_vec(source_segments.len(), "CDT constraint indices")?;
    edge_indices.extend(
        source_segments
            .iter()
            .map(|segment| [segment.from as usize, segment.to as usize]),
    );
    let conflict = Cell::new(false);
    let mut cdt: ConstrainedDelaunayTriangulation<RefinementVertex> = match options.algorithm {
        DelaunayCpuAlgorithm::StableBulk => {
            ConstrainedDelaunayTriangulation::try_bulk_load_cdt(sites, edge_indices, |_| {
                conflict.set(true)
            })
            .map_err(|_| PlanarRefinementError::ConstructionFailed)?
        }
        DelaunayCpuAlgorithm::IncrementalReference => {
            let mut cdt = ConstrainedDelaunayTriangulation::new();
            let mut handles =
                try_refine_vec(prepared.active_vertices.len(), "incremental CDT handles")?;
            for site in sites {
                handles.push(
                    cdt.insert(site)
                        .map_err(|_| PlanarRefinementError::ConstructionFailed)?,
                );
            }
            let mut order = (0..source_segments.len()).collect::<Vec<_>>();
            order.sort_unstable_by_key(|&index| {
                let segment = source_segments[index];
                (edge_key(segment.from, segment.to), segment.provenance)
            });
            for index in order {
                let segment = source_segments[index];
                let from = handles[segment.from as usize];
                let to = handles[segment.to as usize];
                if !cdt.can_add_constraint(from, to) {
                    return Err(PlanarRefinementError::ConstructionFailed);
                }
                cdt.add_constraint(from, to);
            }
            cdt
        }
    };
    if conflict.get() || cdt.num_vertices() != prepared.active_vertices.len() {
        return Err(PlanarRefinementError::ConstructionFailed);
    }

    // Refining the complete convex-hull triangulation is intentional. Spade's
    // `exclude_outer_faces` treats every constraint as a parity boundary; an
    // open interior feature constraint would therefore suppress refinement on
    // one of its valid sides. We classify and discard exterior/hole faces after
    // refinement, so this conservative choice cannot weaken domain quality.
    let mut parameters = RefinementParameters::new()
        .with_angle_limit(AngleLimit::from_deg(options.min_angle_degrees))
        .with_max_additional_vertices(options.max_additional_vertices);
    if let Some(max_area) = options.max_triangle_area {
        parameters = parameters.with_max_allowed_area(max_area);
    }
    let refinement = cdt.refine(parameters);
    if cdt.num_vertices() > maximum_vertices {
        return Err(PlanarRefinementError::LimitExceeded {
            resource: "refined vertices",
            requested: cdt.num_vertices(),
            limit: maximum_vertices,
        });
    }
    finish(prepare_refined_regions(prepared, source_segments, cdt, refinement.refinement_complete)?)
}

#[derive(Clone, Copy, Debug)]
struct RefinementVertex {
    position: Point2<f64>,
    input_vertex: Option<u32>,
}

impl HasPosition for RefinementVertex {
    type Scalar = f64;

    fn position(&self) -> Point2<f64> {
        self.position
    }
}

impl From<Point2<f64>> for RefinementVertex {
    fn from(position: Point2<f64>) -> Self {
        Self {
            position,
            input_vertex: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RefinementSourceSegment {
    from: u32,
    to: u32,
    from_position: [f64; 2],
    to_position: [f64; 2],
    provenance: PlanarSegmentProvenance,
    boundary: bool,
}

fn validate_refinement_options(
    options: &PlanarRefinementOptions,
) -> Result<(), PlanarRefinementError> {
    if !options.min_angle_degrees.is_finite()
        || options.min_angle_degrees < 0.0
        || options.min_angle_degrees >= 60.0
    {
        return Err(PlanarRefinementError::InvalidOptions(
            "minimum angle must be finite and in [0, 60) degrees",
        ));
    }
    if let Some(area) = options.max_triangle_area
        && (!area.is_finite() || area <= 0.0)
    {
        return Err(PlanarRefinementError::InvalidOptions(
            "maximum triangle area must be positive and finite",
        ));
    }
    Ok(())
}

fn try_refine_vec<T>(
    capacity: usize,
    resource: &'static str,
) -> Result<Vec<T>, PlanarRefinementError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| PlanarRefinementError::AllocationFailed(resource))?;
    Ok(output)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PendingRefinedVertexOrigin {
    Input(u32),
    Segment(PlanarSegmentProvenance),
    Interior,
}

#[derive(Clone, Copy, Debug)]
struct PendingRefinedVertex {
    handle: usize,
    position: [f64; 2],
    origin: PendingRefinedVertexOrigin,
}

struct RefinementRegions<'a> {
    prepared: PreparedPolygon<'a>,
    source_segments: Vec<RefinementSourceSegment>,
    refinement_complete: bool,
    pending: Vec<PendingRefinedVertex>,
    refined_edge_sources: BTreeMap<(u32, u32), usize>,
    boundary_directions: BTreeMap<(u32, u32), (u32, u32)>,
    raw_faces: Vec<[u32; 3]>,
    // Retain the original assembly workspace through certification.
    _cdt: ConstrainedDelaunayTriangulation<RefinementVertex>,
    _handles: Vec<u32>,
    _segments: BTreeMap<usize, PlanarSegmentProvenance>,
}

fn prepare_refined_regions<'a>(
    prepared: PreparedPolygon<'a>,
    source_segments: Vec<RefinementSourceSegment>,
    cdt: ConstrainedDelaunayTriangulation<RefinementVertex>,
    refinement_complete: bool,
) -> Result<RefinementRegions<'a>, PlanarRefinementError> {
    let mut generated_segment = BTreeMap::<usize, PlanarSegmentProvenance>::new();
    let mut constraint_edges = try_refine_vec(cdt.num_constraints(), "refined constraint edges")?;
    for edge in cdt
        .undirected_edges()
        .filter(|edge| edge.is_constraint_edge())
    {
        let [from, to] = edge.vertices();
        let from_position = [from.position().x, from.position().y];
        let to_position = [to.position().x, to.position().y];
        let source = unique_source_segment(from_position, to_position, &source_segments)?;
        let provenance = source_segments[source].provenance;
        let from_handle = from.fix().index();
        let to_handle = to.fix().index();
        for vertex in [from, to] {
            if vertex.data().input_vertex.is_none() {
                match generated_segment.entry(vertex.fix().index()) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(provenance);
                    }
                    std::collections::btree_map::Entry::Occupied(entry)
                        if *entry.get() == provenance => {}
                    std::collections::btree_map::Entry::Occupied(_) => {
                        return Err(PlanarRefinementError::AmbiguousSegmentProvenance);
                    }
                }
            }
        }
        constraint_edges.push((from_handle, to_handle, source));
    }

    let mut pending = try_refine_vec(cdt.num_vertices(), "refined vertices")?;
    for vertex in cdt.vertices() {
        let handle = vertex.fix().index();
        let origin = if let Some(input) = vertex.data().input_vertex {
            PendingRefinedVertexOrigin::Input(input)
        } else if let Some(&segment) = generated_segment.get(&handle) {
            PendingRefinedVertexOrigin::Segment(segment)
        } else {
            PendingRefinedVertexOrigin::Interior
        };
        pending.push(PendingRefinedVertex {
            handle,
            position: [vertex.position().x, vertex.position().y],
            origin,
        });
    }
    pending.sort_by(|left, right| {
        compare_point(left.position, right.position)
            .then_with(|| left.origin.cmp(&right.origin))
            .then_with(|| left.handle.cmp(&right.handle))
    });
    let mut handle_to_preliminary = try_refine_vec(cdt.num_vertices(), "vertex handle map")?;
    handle_to_preliminary.resize(cdt.num_vertices(), u32::MAX);
    for (preliminary, vertex) in pending.iter().enumerate() {
        handle_to_preliminary[vertex.handle] = u32::try_from(preliminary)
            .map_err(|_| PlanarRefinementError::CapacityOverflow("refined vertex indices"))?;
    }

    let mut refined_edge_sources = BTreeMap::<(u32, u32), usize>::new();
    let mut boundary_directions = BTreeMap::<(u32, u32), (u32, u32)>::new();
    for (from_handle, to_handle, source) in constraint_edges {
        let from = handle_to_preliminary[from_handle];
        let to = handle_to_preliminary[to_handle];
        let key = edge_key(from, to);
        if refined_edge_sources.insert(key, source).is_some() {
            return Err(PlanarRefinementError::InvalidOutput(
                "a refined constraint subsegment was duplicated",
            ));
        }
        if source_segments[source].boundary {
            boundary_directions.insert(
                key,
                directed_subsegment(
                    from,
                    to,
                    pending[from as usize].position,
                    pending[to as usize].position,
                    source_segments[source],
                ),
            );
        }
    }

    let mut raw_faces = try_refine_vec(cdt.num_inner_faces(), "refined CDT faces")?;
    for face in cdt.inner_faces() {
        raw_faces.push(
            face.vertices()
                .map(|vertex| handle_to_preliminary[vertex.fix().index()]),
        );
    }
    Ok(RefinementRegions {
        prepared, source_segments, refinement_complete, pending, refined_edge_sources,
        boundary_directions, raw_faces, _cdt: cdt, _handles: handle_to_preliminary,
        _segments: generated_segment,
    })
}

fn assemble_refined_output(
    plan: RefinementRegions<'_>,
    included: Vec<bool>,
    options: &PlanarRefinementOptions,
) -> Result<RefinedPlanarTriangulation, PlanarRefinementError> {
    let RefinementRegions {
        prepared, source_segments, refinement_complete, pending, refined_edge_sources,
        raw_faces, ..
    } = plan;
    let mut selected = try_refine_vec(raw_faces.len(), "included refined faces")?;
    for (mut triangle, included) in raw_faces.into_iter().zip(included) {
        if included {
            if orient2d(
                pending[triangle[0] as usize].position,
                pending[triangle[1] as usize].position,
                pending[triangle[2] as usize].position,
            ) < 0.0
            {
                triangle.swap(1, 2);
            }
            selected.push(canonical_triangle(triangle));
        }
    }
    if selected.is_empty() {
        return Err(PlanarRefinementError::InvalidOutput(
            "no refined faces lie inside the domain",
        ));
    }
    if selected.len() > options.max_output_triangles {
        return Err(PlanarRefinementError::LimitExceeded {
            resource: "output triangles",
            requested: selected.len(),
            limit: options.max_output_triangles,
        });
    }
    selected.sort_unstable();
    if selected.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(PlanarRefinementError::InvalidOutput(
            "duplicate refined triangles were emitted",
        ));
    }

    let mut referenced = try_refine_vec(pending.len(), "refined vertex references")?;
    referenced.resize(pending.len(), false);
    for triangle in &selected {
        for &vertex in triangle {
            referenced[vertex as usize] = true;
        }
    }
    let mut preliminary_to_output = try_refine_vec(pending.len(), "compact refined vertex map")?;
    preliminary_to_output.resize(pending.len(), u32::MAX);
    let mut compact_pending = try_refine_vec(pending.len(), "compact refined vertices")?;
    for (preliminary, vertex) in pending.into_iter().enumerate() {
        if referenced[preliminary] {
            let output = u32::try_from(compact_pending.len())
                .map_err(|_| PlanarRefinementError::CapacityOverflow("output vertex indices"))?;
            preliminary_to_output[preliminary] = output;
            compact_pending.push(vertex);
        }
    }
    let mut triangles = try_refine_vec(selected.len(), "compact refined triangles")?;
    triangles.extend(selected.into_iter().map(|triangle| {
        canonical_triangle(triangle.map(|vertex| preliminary_to_output[vertex as usize]))
    }));
    triangles.sort_unstable();

    let mut compact_edge_sources = BTreeMap::<(u32, u32), usize>::new();
    for ((from, to), source) in refined_edge_sources {
        let from = preliminary_to_output[from as usize];
        let to = preliminary_to_output[to as usize];
        if from != u32::MAX && to != u32::MAX {
            compact_edge_sources.insert(edge_key(from, to), source);
        }
    }

    let source_by_provenance = source_segments
        .iter()
        .enumerate()
        .map(|(source, segment)| (segment.provenance, source))
        .collect::<BTreeMap<_, _>>();
    let mut vertices_by_source =
        try_refine_vec(source_segments.len(), "segment Steiner provenance groups")?;
    vertices_by_source.resize_with(source_segments.len(), Vec::new);
    for (vertex, pending) in compact_pending.iter().enumerate() {
        if let PendingRefinedVertexOrigin::Segment(provenance) = pending.origin {
            let source = *source_by_provenance.get(&provenance).ok_or(
                PlanarRefinementError::InvalidOutput(
                    "segment Steiner vertex has unknown source provenance",
                ),
            )?;
            vertices_by_source[source].try_reserve(1).map_err(|_| {
                PlanarRefinementError::AllocationFailed("segment Steiner provenance groups")
            })?;
            vertices_by_source[source].push((vertex, pending.position));
        }
    }
    let mut segment_ordinals = BTreeMap::<usize, u32>::new();
    for (source, mut vertices) in vertices_by_source.into_iter().enumerate() {
        let segment = source_segments[source];
        vertices.sort_by(|left, right| compare_along_segment(left.1, right.1, segment));
        for (ordinal, (vertex, _)) in vertices.into_iter().enumerate() {
            segment_ordinals.insert(
                vertex,
                u32::try_from(ordinal).map_err(|_| {
                    PlanarRefinementError::CapacityOverflow("segment Steiner ordinals")
                })?,
            );
        }
    }
    let mut interior_ordinal = 0_u32;
    let mut vertices = try_refine_vec(compact_pending.len(), "output refined positions")?;
    let mut vertex_provenance = try_refine_vec(compact_pending.len(), "refined vertex provenance")?;
    let mut segment_steiner_vertices = 0;
    let mut interior_steiner_vertices = 0;
    for (output, vertex) in compact_pending.iter().enumerate() {
        let origin = match vertex.origin {
            PendingRefinedVertexOrigin::Input(input_vertex) => {
                RefinedPlanarVertexOrigin::Input { input_vertex }
            }
            PendingRefinedVertexOrigin::Segment(segment) => {
                segment_steiner_vertices += 1;
                RefinedPlanarVertexOrigin::SegmentSteiner {
                    segment,
                    ordinal: segment_ordinals[&output],
                }
            }
            PendingRefinedVertexOrigin::Interior => {
                interior_steiner_vertices += 1;
                let ordinal = interior_ordinal;
                interior_ordinal = interior_ordinal.checked_add(1).ok_or(
                    PlanarRefinementError::CapacityOverflow("interior Steiner ordinals"),
                )?;
                RefinedPlanarVertexOrigin::InteriorSteiner { ordinal }
            }
        };
        vertices.push(vertex.position);
        vertex_provenance.push(RefinedPlanarVertexProvenance {
            output_vertex: u32::try_from(output)
                .map_err(|_| PlanarRefinementError::CapacityOverflow("output vertex indices"))?,
            origin,
        });
    }

    let mut triangle_provenance = try_refine_vec(triangles.len(), "refined triangle provenance")?;
    for (output_triangle, &[a, b, c]) in triangles.iter().enumerate() {
        let edges = [(a, b), (b, c), (c, a)].map(|(from, to)| {
            compact_edge_sources
                .get(&edge_key(from, to))
                .map(|&source| {
                    RefinedPlanarEdgeProvenance::SourceSegment(source_segments[source].provenance)
                })
                .unwrap_or(RefinedPlanarEdgeProvenance::Interior)
        });
        triangle_provenance.push(RefinedPlanarTriangleProvenance {
            output_triangle: u32::try_from(output_triangle)
                .map_err(|_| PlanarRefinementError::CapacityOverflow("output triangle indices"))?,
            edges,
        });
    }

    let (diagnostics, preserved_constraints, boundary_segments) = analyze_refined_topology(
        &vertices,
        &triangles,
        &triangle_provenance,
        &compact_edge_sources,
        &source_segments,
        &prepared,
    )?;
    let quality = certify_refinement_quality(
        &vertices,
        &triangles,
        &compact_edge_sources,
        &source_segments,
        refinement_complete,
        preserved_constraints,
        boundary_segments,
        segment_steiner_vertices,
        interior_steiner_vertices,
        options,
    )?;
    if options.require_quality_target && !quality.target_met {
        return Err(PlanarRefinementError::QualityTargetNotMet {
            below_min_angle_triangles: quality.below_min_angle_triangles,
            above_max_area_triangles: quality.above_max_area_triangles,
        });
    }
    let mut holes_reversed = try_refine_vec(prepared.holes.len(), "refined winding report")?;
    holes_reversed.extend(prepared.holes.iter().map(|ring| ring.reversed));
    let mut normalized_holes = try_refine_vec(prepared.holes.len(), "normalized refined holes")?;
    normalized_holes.extend(prepared.holes.into_iter().map(|ring| ring.vertices));
    Ok(RefinedPlanarTriangulation {
        vertices,
        triangles,
        vertex_provenance,
        triangle_provenance,
        winding: PlanarWindingReport {
            outer_reversed: prepared.outer.reversed,
            holes_reversed,
            normalized_outer: prepared.outer.vertices,
            normalized_holes,
        },
        diagnostics,
        quality,
    })
}

fn unique_source_segment(
    from: [f64; 2],
    to: [f64; 2],
    source_segments: &[RefinementSourceSegment],
) -> Result<usize, PlanarRefinementError> {
    let mut exact_match: Option<usize> = None;
    for (source, segment) in source_segments.iter().enumerate() {
        if orient2d(segment.from_position, segment.to_position, from) == 0.0
            && orient2d(segment.from_position, segment.to_position, to) == 0.0
            && on_segment(segment.from_position, segment.to_position, from)
            && on_segment(segment.from_position, segment.to_position, to)
        {
            if exact_match.is_some() {
                return Err(PlanarRefinementError::AmbiguousSegmentProvenance);
            }
            exact_match = Some(source);
        }
    }
    if exact_match.is_some() {
        return exact_match.ok_or(PlanarRefinementError::AmbiguousSegmentProvenance);
    }

    // A Steiner midpoint has exact binary coordinates, but independently
    // rounding its x/y components can put it a few ULPs off the exact line of
    // an arbitrary binary-f64 source segment. Match only within a local,
    // coordinate-derived roundoff envelope and require a unique nearest source.
    let mut rounded_match: Option<(usize, f64)> = None;
    for (source, segment) in source_segments.iter().enumerate() {
        let Some(score) = rounded_subsegment_distance(from, to, *segment) else {
            continue;
        };
        match rounded_match {
            None => rounded_match = Some((source, score)),
            Some((_, best)) if score < best => rounded_match = Some((source, score)),
            Some((_, best)) if score == best => {
                return Err(PlanarRefinementError::AmbiguousSegmentProvenance);
            }
            Some(_) => {}
        }
    }
    rounded_match
        .map(|(source, _)| source)
        .ok_or(PlanarRefinementError::AmbiguousSegmentProvenance)
}

fn rounded_subsegment_distance(
    from: [f64; 2],
    to: [f64; 2],
    segment: RefinementSourceSegment,
) -> Option<f64> {
    let direction = [
        segment.to_position[0] - segment.from_position[0],
        segment.to_position[1] - segment.from_position[1],
    ];
    let length = direction[0].hypot(direction[1]);
    if length == 0.0 || !length.is_finite() {
        return None;
    }
    let roundoff = [
        from[0],
        from[1],
        to[0],
        to[1],
        segment.from_position[0],
        segment.from_position[1],
        segment.to_position[0],
        segment.to_position[1],
    ]
    .into_iter()
    .map(coordinate_ulp)
    .fold(0.0_f64, f64::max)
        * 32.0;
    let distance = |point: [f64; 2]| {
        ((point[0] - segment.from_position[0]) * direction[1]
            - (point[1] - segment.from_position[1]) * direction[0])
            .abs()
            / length
    };
    if distance(from) > roundoff || distance(to) > roundoff {
        return None;
    }
    if [from, to].into_iter().any(|point| {
        point[0] < segment.from_position[0].min(segment.to_position[0]) - roundoff
            || point[0] > segment.from_position[0].max(segment.to_position[0]) + roundoff
            || point[1] < segment.from_position[1].min(segment.to_position[1]) - roundoff
            || point[1] > segment.from_position[1].max(segment.to_position[1]) + roundoff
    }) {
        return None;
    }
    Some(distance(from).max(distance(to)))
}

fn coordinate_ulp(value: f64) -> f64 {
    if value == 0.0 {
        f64::MIN_POSITIVE
    } else {
        (value.next_up() - value)
            .abs()
            .max((value - value.next_down()).abs())
    }
}

fn compare_along_segment(
    left: [f64; 2],
    right: [f64; 2],
    segment: RefinementSourceSegment,
) -> std::cmp::Ordering {
    let axis = if (segment.to_position[0] - segment.from_position[0]).abs()
        >= (segment.to_position[1] - segment.from_position[1]).abs()
    {
        0
    } else {
        1
    };
    let order = left[axis].total_cmp(&right[axis]);
    if segment.to_position[axis] >= segment.from_position[axis] {
        order
    } else {
        order.reverse()
    }
}

fn directed_subsegment(
    from: u32,
    to: u32,
    from_position: [f64; 2],
    to_position: [f64; 2],
    segment: RefinementSourceSegment,
) -> (u32, u32) {
    if compare_along_segment(from_position, to_position, segment).is_lt() {
        (from, to)
    } else {
        (to, from)
    }
}

fn refined_edge_uses(faces: &[[u32; 3]]) -> BTreeMap<(u32, u32), Vec<FaceEdgeUse>> {
    let mut edge_uses = BTreeMap::<(u32, u32), Vec<FaceEdgeUse>>::new();
    for (face, &[a, b, c]) in faces.iter().enumerate() {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            edge_uses
                .entry(edge_key(from, to))
                .or_default()
                .push(FaceEdgeUse { face, from, to });
        }
    }
    edge_uses
}

fn classify_refined_faces(
    faces: &[[u32; 3]],
    boundary_directions: &BTreeMap<(u32, u32), (u32, u32)>,
) -> Result<Vec<bool>, PlanarRefinementError> {
    let edge_uses = refined_edge_uses(faces);
    let mut union = UnionFind::try_new(faces.len())?;
    for (key, uses) in &edge_uses {
        if uses.len() > 2 {
            return Err(PlanarRefinementError::InvalidOutput(
                "the refined CDT contains a non-manifold edge",
            ));
        }
        if !boundary_directions.contains_key(key) && uses.len() == 2 {
            union.join(uses[0].face, uses[1].face);
        }
    }
    let mut labels = try_refine_vec(faces.len(), "refined component labels")?;
    labels.resize(faces.len(), None);
    for (key, &(directed_from, directed_to)) in boundary_directions {
        let uses = edge_uses
            .get(key)
            .ok_or(PlanarRefinementError::InvalidOutput(
                "a refined boundary subsegment has no adjacent face",
            ))?;
        for usage in uses {
            let inside = usage.from == directed_from && usage.to == directed_to;
            let root = union.find(usage.face);
            if let Some(previous) = labels[root]
                && previous != inside
            {
                return Err(PlanarRefinementError::InvalidOutput(
                    "refined boundary winding assigns conflicting regions",
                ));
            }
            labels[root] = Some(inside);
        }
    }
    let mut included = try_refine_vec(faces.len(), "refined face classifications")?;
    for face in 0..faces.len() {
        let root = union.find(face);
        included.push(labels[root].unwrap_or(false));
    }
    Ok(included)
}

fn analyze_refined_topology(
    vertices: &[[f64; 2]],
    triangles: &[[u32; 3]],
    provenance: &[RefinedPlanarTriangleProvenance],
    compact_edge_sources: &BTreeMap<(u32, u32), usize>,
    source_segments: &[RefinementSourceSegment],
    prepared: &PreparedPolygon<'_>,
) -> Result<(PlanarTopologyDiagnostics, usize, usize), PlanarRefinementError> {
    #[derive(Default)]
    struct RefinedEdgeUse {
        count: usize,
        direction_balance: i32,
        triangles: Vec<usize>,
        provenance: BTreeSet<RefinedPlanarEdgeProvenance>,
    }
    let mut edges = BTreeMap::<(u32, u32), RefinedEdgeUse>::new();
    let mut degenerate_triangles = 0;
    let mut triangulated_twice_area = vec![0.0];
    let mut area_scratch = Vec::new();
    for (triangle_index, (&[a, b, c], triangle_provenance)) in
        triangles.iter().zip(provenance).enumerate()
    {
        let orientation = orient2d(
            vertices[a as usize],
            vertices[b as usize],
            vertices[c as usize],
        );
        if orientation <= 0.0 {
            degenerate_triangles += 1;
        }
        let expansion = orient2d_expansion(
            vertices[a as usize],
            vertices[b as usize],
            vertices[c as usize],
        );
        add_expansion_assign(
            &mut triangulated_twice_area,
            &mut area_scratch,
            expansion.as_slice(),
        );
        for ((from, to), edge_provenance) in [(a, b), (b, c), (c, a)]
            .into_iter()
            .zip(triangle_provenance.edges)
        {
            let usage = edges.entry(edge_key(from, to)).or_default();
            usage.count += 1;
            usage.direction_balance += if from < to { 1 } else { -1 };
            usage.triangles.push(triangle_index);
            usage.provenance.insert(edge_provenance);
        }
    }
    let mut boundary_edges = 0;
    let mut interior_edges = 0;
    let mut non_manifold_edges = 0;
    let mut orientation_conflicts = 0;
    let mut components = UnionFind::try_new(triangles.len())?;
    for usage in edges.values() {
        match usage.count {
            1 => boundary_edges += 1,
            2 if usage.direction_balance != 0 => orientation_conflicts += 1,
            2 => {
                interior_edges += 1;
                components.join(usage.triangles[0], usage.triangles[1]);
            }
            _ => non_manifold_edges += 1,
        }
        if usage.provenance.len() != 1 {
            return Err(PlanarRefinementError::InvalidOutput(
                "adjacent triangles disagree on refined edge provenance",
            ));
        }
    }
    let connected_components = (0..triangles.len())
        .map(|triangle| components.find(triangle))
        .collect::<BTreeSet<_>>()
        .len();
    let (preserved_constraints, preserved_boundary_sources) =
        certify_source_segment_chains(vertices, compact_edge_sources, source_segments)?;
    let refined_boundary_segments = provenance
        .iter()
        .flat_map(|triangle| triangle.edges)
        .filter_map(|edge| match edge {
            RefinedPlanarEdgeProvenance::SourceSegment(PlanarSegmentProvenance::RingEdge {
                ring,
                edge,
            }) => Some((ring, edge)),
            _ => None,
        })
        .count();
    let area_difference =
        expansion_difference(&prepared.domain_twice_area, &triangulated_twice_area);
    let diagnostics = PlanarTopologyDiagnostics {
        vertex_count: vertices.len(),
        triangle_count: triangles.len(),
        boundary_edges,
        interior_edges,
        non_manifold_edges,
        orientation_conflicts,
        degenerate_triangles,
        connected_components,
        unreferenced_vertices: 0,
        euler_characteristic: isize::try_from(vertices.len())
            .ok()
            .and_then(|vertices| {
                isize::try_from(edges.len())
                    .ok()
                    .and_then(|edges| vertices.checked_sub(edges))
            })
            .and_then(|value| {
                isize::try_from(triangles.len())
                    .ok()
                    .and_then(|triangles| value.checked_add(triangles))
            })
            .ok_or(PlanarRefinementError::CapacityOverflow(
                "refined Euler characteristic",
            ))?,
        required_constraint_edges: prepared.constraint_segments.len(),
        preserved_constraint_edges: preserved_constraints,
        domain_area: prepared.domain_area,
        triangulated_area: estimate(&triangulated_twice_area) * 0.5,
        absolute_area_error: estimate(&area_difference).abs() * 0.5,
    };
    let expected_euler =
        1_isize
            .checked_sub(isize::try_from(prepared.holes.len()).map_err(|_| {
                PlanarRefinementError::CapacityOverflow("refined Euler characteristic")
            })?)
            .ok_or(PlanarRefinementError::CapacityOverflow(
                "refined Euler characteristic",
            ))?;
    if !diagnostics.is_manifold_with_boundary()
        || diagnostics.euler_characteristic != expected_euler
        || diagnostics.boundary_edges != refined_boundary_segments
        || preserved_boundary_sources != prepared.boundary_segments.len()
        || diagnostics.absolute_area_error
            > (diagnostics.domain_area.abs() + diagnostics.triangulated_area.abs())
                * f64::EPSILON
                * 64.0
                * triangles.len().max(1) as f64
    {
        return Err(PlanarRefinementError::InvalidOutput(
            "topology, boundary, Euler, or exact-area certification failed",
        ));
    }
    Ok((
        diagnostics,
        preserved_constraints,
        refined_boundary_segments,
    ))
}

fn certify_source_segment_chains(
    vertices: &[[f64; 2]],
    compact_edge_sources: &BTreeMap<(u32, u32), usize>,
    source_segments: &[RefinementSourceSegment],
) -> Result<(usize, usize), PlanarRefinementError> {
    let mut preserved_constraints = 0;
    let mut preserved_boundaries = 0;
    let mut subsegments_by_source =
        try_refine_vec(source_segments.len(), "source segment chain audit")?;
    subsegments_by_source.resize_with(source_segments.len(), Vec::new);
    for (&(from, to), &source) in compact_edge_sources {
        let segment = *source_segments
            .get(source)
            .ok_or(PlanarRefinementError::InvalidOutput(
                "refined edge has unknown source segment",
            ))?;
        let from = vertices[from as usize];
        let to = vertices[to as usize];
        let subsegment = if compare_along_segment(from, to, segment).is_le() {
            (from, to)
        } else {
            (to, from)
        };
        subsegments_by_source[source]
            .try_reserve(1)
            .map_err(|_| PlanarRefinementError::AllocationFailed("source segment chain audit"))?;
        subsegments_by_source[source].push(subsegment);
    }
    for (segment, mut subsegments) in source_segments.iter().zip(subsegments_by_source) {
        subsegments.sort_by(|left, right| compare_along_segment(left.0, right.0, *segment));
        let complete = subsegments
            .first()
            .is_some_and(|first| exact_point_equal(first.0, segment.from_position))
            && subsegments
                .last()
                .is_some_and(|last| exact_point_equal(last.1, segment.to_position))
            && subsegments
                .windows(2)
                .all(|pair| exact_point_equal(pair[0].1, pair[1].0));
        if complete {
            if segment.boundary {
                preserved_boundaries += 1;
            } else {
                preserved_constraints += 1;
            }
        }
    }
    Ok((preserved_constraints, preserved_boundaries))
}

fn exact_point_equal(left: [f64; 2], right: [f64; 2]) -> bool {
    canonical_bits(left[0]) == canonical_bits(right[0])
        && canonical_bits(left[1]) == canonical_bits(right[1])
}

#[allow(clippy::too_many_arguments)]
fn certify_refinement_quality(
    vertices: &[[f64; 2]],
    triangles: &[[u32; 3]],
    compact_edge_sources: &BTreeMap<(u32, u32), usize>,
    source_segments: &[RefinementSourceSegment],
    refinement_complete: bool,
    preserved_constraints: usize,
    boundary_segments: usize,
    segment_steiner_vertices: usize,
    interior_steiner_vertices: usize,
    options: &PlanarRefinementOptions,
) -> Result<PlanarQualityCertificate, PlanarRefinementError> {
    let mut actual_min_angle_degrees = 180.0_f64;
    let mut actual_max_triangle_area = 0.0_f64;
    let mut below_min_angle_triangles = 0;
    let mut above_max_area_triangles = 0;
    for &triangle in triangles {
        let [a, b, c] = triangle.map(|vertex| vertices[vertex as usize]);
        let twice_area = orient2d(a, b, c).abs();
        let area = twice_area * 0.5;
        actual_max_triangle_area = actual_max_triangle_area.max(area);
        let min_angle = triangle_min_angle_degrees(a, b, c);
        actual_min_angle_degrees = actual_min_angle_degrees.min(min_angle);
        if min_angle + 1.0e-10 < options.min_angle_degrees {
            below_min_angle_triangles += 1;
        }
        if let Some(max_area) = options.max_triangle_area
            && area > max_area * (1.0 + 16.0 * f64::EPSILON)
        {
            above_max_area_triangles += 1;
        }
    }
    let encroachment_tests = compact_edge_sources
        .len()
        .checked_mul(vertices.len())
        .ok_or(PlanarRefinementError::CapacityOverflow(
            "encroachment audit",
        ))?;
    if encroachment_tests > options.max_encroachment_tests {
        return Err(PlanarRefinementError::LimitExceeded {
            resource: "encroachment tests",
            requested: encroachment_tests,
            limit: options.max_encroachment_tests,
        });
    }
    let mut encroached_constraint_subsegments = 0;
    for &(from, to) in compact_edge_sources.keys() {
        let a = vertices[from as usize];
        let b = vertices[to as usize];
        if vertices.iter().enumerate().any(|(vertex, &point)| {
            vertex != from as usize && vertex != to as usize && diametral_dot_sign(a, b, point) < 0
        }) {
            encroached_constraint_subsegments += 1;
        }
    }
    let target_met =
        refinement_complete && below_min_angle_triangles == 0 && above_max_area_triangles == 0;
    Ok(PlanarQualityCertificate {
        requested_min_angle_degrees: options.min_angle_degrees,
        requested_max_triangle_area: options.max_triangle_area,
        actual_min_angle_degrees,
        actual_max_triangle_area,
        below_min_angle_triangles,
        above_max_area_triangles,
        encroached_constraint_subsegments,
        original_constraint_segments: source_segments
            .iter()
            .filter(|segment| matches!(segment.provenance, PlanarSegmentProvenance::Constraint(_)))
            .count(),
        preserved_constraint_segments: preserved_constraints,
        boundary_segments,
        segment_steiner_vertices,
        interior_steiner_vertices,
        refinement_complete,
        target_met,
        exact_predicate_constrained_delaunay: true,
    })
}

fn triangle_min_angle_degrees(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    let angle = |center: [f64; 2], first: [f64; 2], second: [f64; 2]| {
        let u = [first[0] - center[0], first[1] - center[1]];
        let v = [second[0] - center[0], second[1] - center[1]];
        let cross = (u[0] * v[1] - u[1] * v[0]).abs();
        let dot = u[0] * v[0] + u[1] * v[1];
        cross.atan2(dot).to_degrees()
    };
    angle(a, b, c).min(angle(b, c, a)).min(angle(c, a, b))
}

fn diametral_dot_sign(a: [f64; 2], b: [f64; 2], point: [f64; 2]) -> i8 {
    let x = exact_difference_product(point[0], a[0], point[0], b[0]);
    let y = exact_difference_product(point[1], a[1], point[1], b[1]);
    let mut sum = [0.0; 16];
    let len = expansion_sum(x.as_slice(), y.as_slice(), &mut sum);
    expansion_sign(&sum[..len])
}

fn exact_difference_product(a: f64, b: f64, c: f64, d: f64) -> FixedExpansion {
    let (left, left_tail) = two_diff(a, b);
    let (right, right_tail) = two_diff(c, d);
    let (base_high, base_low) = two_product(left, right);
    let base = [base_low, base_high];
    let (first_high, first_low) = two_product(left_tail, right);
    let first_tail = [first_low, first_high];
    let mut first = [0.0; 4];
    let first_len = expansion_sum(&base, &first_tail, &mut first);
    let (second_high, second_low) = two_product(left, right_tail);
    let second_tail = [second_low, second_high];
    let mut second = [0.0; 6];
    let second_len = expansion_sum(&first[..first_len], &second_tail, &mut second);
    let (last_high, last_low) = two_product(left_tail, right_tail);
    let last = [last_low, last_high];
    let mut values = [0.0; 16];
    let len = expansion_sum(&second[..second_len], &last, &mut values);
    FixedExpansion { values, len }
}

#[derive(Clone, Copy, Debug)]
struct CdtVertex {
    position: Point2<f64>,
    source: u32,
}

impl HasPosition for CdtVertex {
    type Scalar = f64;

    fn position(&self) -> Point2<f64> {
        self.position
    }
}

#[derive(Clone, Debug)]
struct NormalizedRing {
    bounds: [f64; 4],
    id: PlanarRingId,
    vertices: Vec<u32>,
    reversed: bool,
    input_edge_by_key: BTreeMap<(u32, u32), u32>,
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    from: u32,
    to: u32,
    provenance: PlanarSegmentProvenance,
}

impl Segment {
    fn key(self) -> (u32, u32) {
        edge_key(self.from, self.to)
    }
}

struct PreparedPolygon<'a> {
    input: &'a PlanarPolygon,
    outer: NormalizedRing,
    holes: Vec<NormalizedRing>,
    boundary_segments: Vec<Segment>,
    constraint_segments: Vec<Segment>,
    active_vertices: Vec<u32>,
    boundary_vertices: BTreeSet<u32>,
    edge_provenance: BTreeMap<(u32, u32), PlanarEdgeProvenance>,
    domain_twice_area: Vec<f64>,
    domain_area: f64,
}

#[derive(Debug)]
struct WorkCounter {
    used: Cell<usize>,
    limit: usize,
    stage: PlanarWorkStage,
}

impl WorkCounter {
    fn new(limit: usize, stage: PlanarWorkStage) -> Self {
        Self {
            used: Cell::new(0),
            limit,
            stage,
        }
    }

    fn consume(&self, amount: usize) -> Result<(), PlanarTriangulationError> {
        let next = self.used.get().checked_add(amount).ok_or(
            PlanarTriangulationError::WorkBudgetExceeded {
                stage: self.stage,
                limit: self.limit,
            },
        )?;
        if next > self.limit {
            return Err(PlanarTriangulationError::WorkBudgetExceeded {
                stage: self.stage,
                limit: self.limit,
            });
        }
        self.used.set(next);
        Ok(())
    }
}

#[derive(Debug)]
struct ValidationWorkBudget {
    segment_pairs: WorkCounter,
    hole_pairs: WorkCounter,
    point_in_ring_edges: WorkCounter,
}

impl ValidationWorkBudget {
    fn new(options: &PlanarTriangulationOptions) -> Self {
        Self {
            segment_pairs: WorkCounter::new(
                options.max_segment_pair_tests,
                PlanarWorkStage::SegmentPairs,
            ),
            hole_pairs: WorkCounter::new(options.max_hole_pair_tests, PlanarWorkStage::HolePairs),
            point_in_ring_edges: WorkCounter::new(
                options.max_point_in_ring_edge_tests,
                PlanarWorkStage::PointInRingEdges,
            ),
        }
    }
}

impl<'a> PreparedPolygon<'a> {
    fn new(
        input: &'a PlanarPolygon,
        options: &PlanarTriangulationOptions,
    ) -> Result<Self, PlanarTriangulationError> {
        Self::with_corners(input, options, false)
    }

    fn with_corners(
        input: &'a PlanarPolygon,
        options: &PlanarTriangulationOptions,
        straight: bool,
    ) -> Result<Self, PlanarTriangulationError> {
        let input_sizes = validate_input_sizes(input, options)?;
        validate_coordinates(input)?;
        let work = ValidationWorkBudget::new(options);
        let outer = normalize_ring(input, PlanarRingId::Outer, &input.outer, true)?;
        let mut holes = try_vec_with_capacity(input.holes.len(), "normalized hole rings")?;
        for (hole, ring) in input.holes.iter().enumerate() {
            let hole = u32::try_from(hole).map_err(|_| PlanarTriangulationError::TooManyHoles)?;
            holes.push(normalize_ring(
                input,
                PlanarRingId::Hole(hole),
                ring,
                false,
            )?);
        }

        let mut boundary_vertices = BTreeSet::new();
        for ring in std::iter::once(&outer).chain(holes.iter()) {
            for &vertex in &ring.vertices {
                if !boundary_vertices.insert(vertex) {
                    return Err(PlanarTriangulationError::RepeatedRingVertex {
                        ring: ring.id,
                        vertex,
                    });
                }
            }
        }

        let mut boundary_segments =
            try_vec_with_capacity(input_sizes.boundary_segments, "boundary segments")?;
        let mut edge_provenance = BTreeMap::new();
        for ring in std::iter::once(&outer).chain(holes.iter()) {
            for edge in 0..ring.vertices.len() {
                let from = ring.vertices[edge];
                let to = ring.vertices[(edge + 1) % ring.vertices.len()];
                let key = edge_key(from, to);
                let input_edge = ring.input_edge_by_key[&key];
                let provenance = PlanarSegmentProvenance::RingEdge {
                    ring: ring.id,
                    edge: input_edge,
                };
                boundary_segments.push(Segment {
                    from,
                    to,
                    provenance,
                });
                edge_provenance.insert(
                    key,
                    PlanarEdgeProvenance::RingEdge {
                        ring: ring.id,
                        input_edge,
                    },
                );
            }
        }

        let mut constraint_segments =
            try_vec_with_capacity(input.constraints.len(), "constraint segments")?;
        for (constraint, &[from, to]) in input.constraints.iter().enumerate() {
            for vertex in [from, to] {
                if vertex as usize >= input.vertices.len() {
                    return Err(PlanarTriangulationError::InvalidConstraintIndex {
                        constraint,
                        vertex,
                        vertex_count: input.vertices.len(),
                    });
                }
            }
            if from == to {
                return Err(PlanarTriangulationError::DegenerateConstraint { constraint });
            }
            let constraint_id = u32::try_from(constraint)
                .map_err(|_| PlanarTriangulationError::TooManyConstraints)?;
            let segment = Segment {
                from,
                to,
                provenance: PlanarSegmentProvenance::Constraint(constraint_id),
            };
            if let Some(existing) = edge_provenance.get(&segment.key()) {
                let first = match *existing {
                    PlanarEdgeProvenance::RingEdge { ring, input_edge } => {
                        PlanarSegmentProvenance::RingEdge {
                            ring,
                            edge: input_edge,
                        }
                    }
                    PlanarEdgeProvenance::Constraint { input_constraint } => {
                        PlanarSegmentProvenance::Constraint(input_constraint)
                    }
                    PlanarEdgeProvenance::Interior => unreachable!(),
                };
                return Err(PlanarTriangulationError::SegmentIntersection {
                    first,
                    second: segment.provenance,
                });
            }
            edge_provenance.insert(
                segment.key(),
                PlanarEdgeProvenance::Constraint {
                    input_constraint: constraint_id,
                },
            );
            constraint_segments.push(segment);
        }

        let active_capacity = boundary_vertices
            .len()
            .checked_add(input.constraints.len().checked_mul(2).ok_or(
                PlanarTriangulationError::CapacityOverflow {
                    resource: "active vertices",
                },
            )?)
            .ok_or(PlanarTriangulationError::CapacityOverflow {
                resource: "active vertices",
            })?;
        let mut active_vertices = try_vec_with_capacity(active_capacity, "active vertices")?;
        active_vertices.extend(boundary_vertices.iter().copied());
        for segment in &constraint_segments {
            active_vertices.push(segment.from);
            active_vertices.push(segment.to);
        }
        active_vertices.sort_unstable();
        active_vertices.dedup();
        let expected_output_triangles = expected_output_triangle_count(
            boundary_segments.len(),
            active_vertices.len(),
            boundary_vertices.len(),
            holes.len(),
        )?;
        enforce_limit(
            "output triangles",
            expected_output_triangles,
            options.max_output_triangles,
        )?;
        let mut active_positions = BTreeMap::new();
        for &vertex in &active_vertices {
            let point = input.vertices[vertex as usize];
            let key = (canonical_bits(point[0]), canonical_bits(point[1]));
            if let Some(&first) = active_positions.get(&key) {
                return Err(PlanarTriangulationError::DuplicatePosition {
                    first,
                    second: vertex,
                });
            }
            active_positions.insert(key, vertex);
        }

        let mut all_segments =
            try_vec_with_capacity(input_sizes.segments, "segments for validation")?;
        all_segments.extend_from_slice(&boundary_segments);
        all_segments.extend_from_slice(&constraint_segments);
        validate_segment_intersections(input, &all_segments, straight, &work)?;

        // Reuse finished intersection-validation storage only when many repeated
        // walks of a large outer boundary justify building the index.
        if holes.len() >= 8
            && outer.vertices.len().saturating_mul(holes.len()) >= RING_INDEX_MIN_EDGE_VISITS
        {
            let blocks = index_ring_blocks(input, &outer.vertices, &mut all_segments);
            for (hole, ring) in holes.iter().enumerate() {
                let point = input.vertices[ring.vertices[0] as usize];
                if point_in_indexed_ring(input, point, &outer.vertices, blocks, &work)?
                    != PointContainment::Inside
                {
                    return Err(PlanarTriangulationError::HoleOutside { hole });
                }
            }
        } else {
            for (hole, ring) in holes.iter().enumerate() {
                if point_in_ring(
                    input,
                    input.vertices[ring.vertices[0] as usize],
                    &outer.vertices,
                    &work,
                )? != PointContainment::Inside
                {
                    return Err(PlanarTriangulationError::HoleOutside { hole });
                }
            }
        }
        for first in 0..holes.len() {
            for second in first + 1..holes.len() {
                work.hole_pairs.consume(1)?;
                let (a, b) = (holes[first].bounds, holes[second].bounds);
                if a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1] {
                    // Preserve both work charges, in their original order, even
                    // when the exact interval test settles both point queries.
                    work.point_in_ring_edges.consume(holes[second].vertices.len())?;
                    work.point_in_ring_edges.consume(holes[first].vertices.len())?;
                    continue;
                }
                let first_point = input.vertices[holes[first].vertices[0] as usize];
                let second_point = input.vertices[holes[second].vertices[0] as usize];
                if point_in_ring(input, first_point, &holes[second].vertices, &work)?
                    != PointContainment::Outside
                    || point_in_ring(input, second_point, &holes[first].vertices, &work)?
                        != PointContainment::Outside
                {
                    return Err(PlanarTriangulationError::OverlappingHoles { first, second });
                }
            }
        }

        for segment in &constraint_segments {
            let constraint = match segment.provenance {
                PlanarSegmentProvenance::Constraint(value) => value as usize,
                PlanarSegmentProvenance::RingEdge { .. } => unreachable!(),
            };
            for endpoint in [segment.from, segment.to] {
                if !boundary_vertices.contains(&endpoint)
                    && point_in_domain(
                        input,
                        input.vertices[endpoint as usize],
                        &outer,
                        &holes,
                        &work,
                    )? != PointContainment::Inside
                {
                    return Err(PlanarTriangulationError::ConstraintOutside { constraint });
                }
            }
            if point_in_domain_at_segment_midpoint(input, *segment, &outer, &holes, &work)?
                != PointContainment::Inside
            {
                return Err(PlanarTriangulationError::ConstraintOutside { constraint });
            }
        }

        let mut domain_twice_area = vec![0.0];
        let mut area_scratch = Vec::new();
        add_ring_twice_area(
            &mut domain_twice_area,
            &mut area_scratch,
            input,
            &outer.vertices,
        );
        for ring in &holes {
            add_ring_twice_area(
                &mut domain_twice_area,
                &mut area_scratch,
                input,
                &ring.vertices,
            );
        }
        if expansion_sign(&domain_twice_area) <= 0 {
            return Err(PlanarTriangulationError::InvalidOutput(
                "hole area is not smaller than the outer area",
            ));
        }
        let domain_area = estimate(&domain_twice_area) * 0.5;
        if !domain_area.is_finite() || domain_area <= 0.0 {
            return Err(PlanarTriangulationError::InvalidOutput(
                "the polygon area cannot be represented as a positive finite f64",
            ));
        }

        Ok(Self {
            input,
            outer,
            holes,
            boundary_segments,
            constraint_segments,
            active_vertices,
            boundary_vertices,
            edge_provenance,
            domain_twice_area,
            domain_area,
        })
    }
}

impl PreparedPolygon<'_> {
    fn active_slot(&self, source: u32) -> usize {
        let index = source as usize;
        if self.active_vertices.get(index) == Some(&source) {
            return index;
        }
        self.active_vertices.binary_search(&source).expect("CDT vertex is active")
    }
}

type PolygonCdt = ConstrainedDelaunayTriangulation<CdtVertex>;

fn cdt_vertex(input: &PlanarPolygon, source: u32) -> CdtVertex {
    let [x, y] = input.vertices[source as usize];
    CdtVertex { position: Point2::new(x, y), source }
}

/// Insert every ring at successively finer resolution. Each subchain begins
/// at an inserted vertex, which provides a point-location hint for its middle.
/// This avoids a long run of almost cocircular insertions around a single
/// hole. The input coordinates are never transformed.
fn insert_polygon_rings(
    prepared: &PreparedPolygon<'_>,
    handles: &mut [FixedVertexHandle],
) -> Result<PolygonCdt, PlanarTriangulationError> {
    let mut cdt = PolygonCdt::new();
    let mut spans = VecDeque::new();
    // Pending spans are disjoint and each has at least two source vertices.
    spans.try_reserve(prepared.boundary_vertices.len() / 2).map_err(|_| {
        PlanarTriangulationError::AllocationFailed { resource: "CDT ring spans" }
    })?;
    for ring in std::iter::once(&prepared.outer).chain(&prepared.holes) {
        let first = ring.vertices[0];
        handles[prepared.active_slot(first)] = cdt
            .insert(cdt_vertex(prepared.input, first))
            .map_err(|_| PlanarTriangulationError::ConstraintInsertionFailed)?;
        spans.push_back(ring.vertices.as_slice());
    }
    while let Some(span) = spans.pop_front() {
        let (left, right) = span.split_at(span.len() / 2);
        let middle = right[0];
        let hint = handles[prepared.active_slot(left[0])];
        handles[prepared.active_slot(middle)] = cdt
            .insert_with_hint(cdt_vertex(prepared.input, middle), hint)
            .map_err(|_| PlanarTriangulationError::ConstraintInsertionFailed)?;
        if left.len() > 1 {
            spans.push_back(left);
        }
        if right.len() > 1 {
            spans.push_back(right);
        }
    }
    if !prepared.constraint_segments.is_empty() {
        for (index, &source) in prepared.active_vertices.iter().enumerate() {
            if !prepared.boundary_vertices.contains(&source) {
                handles[index] = cdt
                    .insert(cdt_vertex(prepared.input, source))
                    .map_err(|_| PlanarTriangulationError::ConstraintInsertionFailed)?;
            }
        }
    }
    Ok(cdt)
}

struct CdtRegions {
    cdt: PolygonCdt,
    marks: Vec<Option<bool>>,
    included: Vec<FixedFaceHandle<InnerTag>>,
    _segments: Vec<Segment>,
    _handles: Vec<FixedVertexHandle>,
}

fn prepare_cdt_regions(prepared: &PreparedPolygon<'_>) -> Result<CdtRegions, PlanarTriangulationError> {
    let segment_count = prepared
        .boundary_segments
        .len()
        .checked_add(prepared.constraint_segments.len())
        .ok_or(PlanarTriangulationError::CapacityOverflow {
            resource: "CDT segments",
        })?;
    let mut segments = try_vec_with_capacity(segment_count, "CDT segments")?;
    segments.extend_from_slice(&prepared.boundary_segments);
    segments.extend_from_slice(&prepared.constraint_segments);
    segments.sort_unstable_by_key(|segment| (segment.key(), segment.provenance));
    let mut handles = try_vec_with_capacity(prepared.active_vertices.len(), "CDT vertex handles")?;
    handles.resize(prepared.active_vertices.len(), FixedVertexHandle::from_index(0));
    let cdt = if prepared.holes.is_empty() {
        let mut vertices = try_vec_with_capacity(prepared.active_vertices.len(), "CDT vertices")?;
        for (index, &source) in prepared.active_vertices.iter().enumerate() {
            handles[index] = FixedVertexHandle::from_index(index);
            vertices.push(cdt_vertex(prepared.input, source));
        }
        let mut edges = try_vec_with_capacity(segments.len(), "CDT edge indices")?;
        for segment in &segments {
            edges.push([prepared.active_slot(segment.from), prepared.active_slot(segment.to)]);
        }
        let conflict = Cell::new(false);
        let cdt = PolygonCdt::try_bulk_load_cdt(vertices, edges, |_| conflict.set(true))
            .map_err(|_| PlanarTriangulationError::ConstraintInsertionFailed)?;
        if conflict.get() {
            return Err(PlanarTriangulationError::ConstraintInsertionFailed);
        }
        cdt
    } else {
        let mut cdt = insert_polygon_rings(prepared, &mut handles)?;
        for segment in &segments {
            let [from, to] = [segment.from, segment.to].map(|v| handles[prepared.active_slot(v)]);
            cdt.try_add_constraint(from, to);
        }
        cdt
    };
    if cdt.num_vertices() != prepared.active_vertices.len() {
        return Err(PlanarTriangulationError::ConstraintInsertionFailed);
    }
    // Every normalized ring runs with the polygon domain on its left.
    // Mark both incident faces first. The outside faces adjacent to the
    // boundary then form a complete barrier for a flood through the domain.
    // Interior constraints have retained faces on both sides.
    let mut marks = try_vec_with_capacity(cdt.num_all_faces(), "CDT face marks")?;
    marks.resize(cdt.num_all_faces(), None);
    let mut included = try_vec_with_capacity(cdt.num_inner_faces(), "CDT included face queue")?;
    for segment in &segments {
        let [from, to] = [segment.from, segment.to].map(|v| handles[prepared.active_slot(v)]);
        let edge = cdt.get_edge_from_neighbors(from, to)
            .filter(|edge| edge.is_constraint_edge())
            .ok_or(PlanarTriangulationError::ConstraintInsertionFailed)?;
        if matches!(segment.provenance, PlanarSegmentProvenance::RingEdge { .. }) {
            for (side, inside) in [(edge, true), (edge.rev(), false)] {
                let face = side.face();
                let mark = &mut marks[face.index()];
                if mark.is_some_and(|known| known != inside) {
                    return Err(PlanarTriangulationError::InvalidOutput(
                        "boundary winding assigns conflicting face regions",
                    ));
                }
                if mark.is_none() && inside {
                    let inner = face.as_inner().ok_or(PlanarTriangulationError::InvalidOutput(
                        "a boundary points into the unbounded face",
                    ))?;
                    included.push(inner.fix());
                }
                *mark = Some(inside);
            }
        }
    }
    Ok(CdtRegions { cdt, marks, included, _segments: segments, _handles: handles })
}

fn build_cdt(prepared: &PreparedPolygon<'_>) -> Result<Vec<[u32; 3]>, PlanarTriangulationError> {
    let CdtRegions { _segments, _handles, cdt, mut marks, mut included } = prepare_cdt_regions(prepared)?;
    let mut current = 0;
    while current < included.len() {
        let face = cdt.face(included[current]);
        current += 1;
        for edge in face.adjacent_edges() {
            if let Some(next) = edge.rev().face().as_inner()
                && marks[next.index()].is_none()
            {
                marks[next.index()] = Some(true);
                included.push(next.fix());
            }
        }
    }
    selected_cdt_faces(prepared, &cdt, included)
}

fn selected_cdt_faces(
    prepared: &PreparedPolygon<'_>,
    cdt: &PolygonCdt,
    included: Vec<FixedFaceHandle<InnerTag>>,
) -> Result<Vec<[u32; 3]>, PlanarTriangulationError> {
    let mut faces = try_vec_with_capacity(included.len(), "included CDT faces")?;
    if prepared.holes.is_empty() {
        for face in included {
            faces.push(cdt.face(face).vertices().map(|v| v.data().source));
        }
    } else {
        emit_canonical_cells(cdt, &included, &mut faces)?;
    }
    Ok(faces)
}

/// In a CDT, adjacent triangles across an unconstrained edge can share
/// their circumcircle exactly. Every connected group of such triangles has
/// all its vertices on that same circle. The vertices are extreme points, so
/// its boundary is a convex polygon. A fan from the least source index is
/// independent of insertion order and preserves each constrained boundary.
fn emit_canonical_cells(
    cdt: &PolygonCdt,
    included: &[FixedFaceHandle<InnerTag>],
    output: &mut Vec<[u32; 3]>,
) -> Result<(), PlanarTriangulationError> {
    let mut groups = UnionFind::try_new(cdt.num_all_faces())?;
    let mut ties = false;
    let coord = |p: Point2<f64>| robust::Coord { x: p.x, y: p.y };
    for &handle in included {
        for edge in cdt.face(handle).adjacent_edges() {
            if edge.is_constraint_edge() {
                continue;
            }
            let Some(other) = edge.rev().face().as_inner() else { continue };
            if other.index() >= handle.index() {
                continue;
            }
            let [a, b, c] = [edge.from(), edge.to(), edge.prev().from()].map(|v| coord(v.position()));
            let d = coord(edge.rev().prev().from().position());
            if robust::incircle(a, b, c, d) == 0.0 {
                groups.join(handle.index(), other.index());
                ties = true;
            }
        }
    }
    if !ties {
        output.extend(included.iter().map(|&f| cdt.face(f).vertices().map(|v| v.data().source)));
        return Ok(());
    }
    let mut minimum = try_vec_with_capacity(cdt.num_all_faces(), "CDT cell anchors")?;
    minimum.resize(cdt.num_all_faces(), u32::MAX);
    for &handle in included {
        let cell = groups.find(handle.index());
        for vertex in cdt.face(handle).vertices() {
            minimum[cell] = minimum[cell].min(vertex.data().source);
        }
    }
    for &handle in included {
        let cell = groups.find(handle.index());
        let anchor = minimum[cell];
        for edge in cdt.face(handle).adjacent_edges() {
            if !edge.is_constraint_edge() && groups.find(edge.rev().face().index()) == cell {
                continue;
            }
            let (a, b) = (edge.from().data().source, edge.to().data().source);
            if anchor != a && anchor != b {
                output.push([anchor, a, b]);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct FaceEdgeUse {
    face: usize,
    from: u32,
    to: u32,
}

fn assemble_output(
    prepared: PreparedPolygon<'_>,
    faces: Vec<[u32; 3]>,
    options: &PlanarTriangulationOptions,
) -> Result<PlanarTriangulation, PlanarTriangulationError> {
    let mut source_to_output =
        try_vec_with_capacity(prepared.input.vertices.len(), "input-to-output vertex map")?;
    source_to_output.resize(prepared.input.vertices.len(), None);
    let mut vertices = try_vec_with_capacity(prepared.active_vertices.len(), "output vertices")?;
    let mut vertex_provenance =
        try_vec_with_capacity(prepared.active_vertices.len(), "vertex provenance")?;
    for (output, &source) in prepared.active_vertices.iter().enumerate() {
        let output =
            u32::try_from(output).map_err(|_| PlanarTriangulationError::TooManyVertices)?;
        source_to_output[source as usize] = Some(output);
        vertices.push(prepared.input.vertices[source as usize]);
        vertex_provenance.push(PlanarVertexProvenance {
            output_vertex: output,
            input_vertex: source,
        });
    }

    let mut triangles = try_vec_with_capacity(faces.len(), "output triangles")?;
    for source in faces {
        let compact = source.map(|vertex| {
            source_to_output[vertex as usize].expect("CDT face vertex is active")
        });
        triangles.push(canonical_triangle(compact));
    }
    triangles.sort_unstable();
    if triangles.is_empty() {
        return Err(PlanarTriangulationError::InvalidOutput(
            "no triangles lie inside the polygon domain",
        ));
    }
    if u32::try_from(triangles.len()).is_err() {
        return Err(PlanarTriangulationError::TooManyOutputTriangles);
    }
    enforce_limit(
        "output triangles",
        triangles.len(),
        options.max_output_triangles,
    )?;

    let mut triangle_provenance =
        try_vec_with_capacity(triangles.len(), "triangle provenance")?;
    for (output_triangle, &triangle) in triangles.iter().enumerate() {
        let output_triangle = u32::try_from(output_triangle)
            .map_err(|_| PlanarTriangulationError::TooManyOutputTriangles)?;
        let input_vertices = triangle.map(|vertex| vertex_provenance[vertex as usize].input_vertex);
        let [a, b, c] = input_vertices;
        let edges = [(a, b), (b, c), (c, a)].map(|(from, to)| {
            prepared
                .edge_provenance
                .get(&edge_key(from, to))
                .copied()
                .unwrap_or(PlanarEdgeProvenance::Interior)
        });
        triangle_provenance.push(PlanarTriangleProvenance {
            output_triangle,
            input_vertices,
            edges,
        });
    }

    let analysis = analyze_output(
        &vertices,
        &triangles,
        &prepared.domain_twice_area,
        prepared.domain_area,
        prepared.constraint_segments.len(),
        &triangle_provenance,
    )?;
    validate_output(&prepared, &analysis)?;
    let diagnostics = analysis.diagnostics;
    let mut holes_reversed = try_vec_with_capacity(prepared.holes.len(), "hole winding report")?;
    holes_reversed.extend(prepared.holes.iter().map(|ring| ring.reversed));
    let mut normalized_holes =
        try_vec_with_capacity(prepared.holes.len(), "normalized hole report")?;
    normalized_holes.extend(prepared.holes.into_iter().map(|ring| ring.vertices));

    Ok(PlanarTriangulation {
        vertices,
        triangles,
        vertex_provenance,
        triangle_provenance,
        winding: PlanarWindingReport {
            outer_reversed: prepared.outer.reversed,
            holes_reversed,
            normalized_outer: prepared.outer.vertices,
            normalized_holes,
        },
        diagnostics,
    })
}

struct OutputAnalysis {
    diagnostics: PlanarTopologyDiagnostics,
    area_difference: Vec<f64>,
}

fn analyze_output(
    vertices: &[[f64; 2]],
    triangles: &[[u32; 3]],
    domain_twice_area: &[f64],
    domain_area: f64,
    constraint_count: usize,
    provenance: &[PlanarTriangleProvenance],
) -> Result<OutputAnalysis, PlanarTriangulationError> {
    #[derive(Default)]
    struct EdgeUse {
        count: usize,
        direction_balance: i32,
        triangles: Vec<usize>,
    }
    let mut edges = BTreeMap::<(u32, u32), EdgeUse>::new();
    let mut referenced = try_vec_with_capacity(vertices.len(), "output vertex references")?;
    referenced.resize(vertices.len(), false);
    let mut degenerate_triangles = 0;
    let mut triangulated_twice_area = vec![0.0];
    let mut area_scratch = Vec::new();
    for (triangle, &[a, b, c]) in triangles.iter().enumerate() {
        referenced[a as usize] = true;
        referenced[b as usize] = true;
        referenced[c as usize] = true;
        let orientation = orient2d(
            vertices[a as usize],
            vertices[b as usize],
            vertices[c as usize],
        );
        if orientation <= 0.0 {
            degenerate_triangles += 1;
        }
        let orientation_expansion = orient2d_expansion(
            vertices[a as usize],
            vertices[b as usize],
            vertices[c as usize],
        );
        add_expansion_assign(
            &mut triangulated_twice_area,
            &mut area_scratch,
            orientation_expansion.as_slice(),
        );
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let entry = edges.entry(edge_key(from, to)).or_default();
            entry.count += 1;
            entry.direction_balance += if from < to { 1 } else { -1 };
            entry.triangles.push(triangle);
        }
    }

    let mut boundary_edges = 0;
    let mut interior_edges = 0;
    let mut non_manifold_edges = 0;
    let mut orientation_conflicts = 0;
    let mut components = UnionFind::try_new(triangles.len())?;
    for edge in edges.values() {
        match edge.count {
            1 => boundary_edges += 1,
            2 if edge.direction_balance != 0 => orientation_conflicts += 1,
            2 => {
                interior_edges += 1;
                components.join(edge.triangles[0], edge.triangles[1]);
            }
            _ => non_manifold_edges += 1,
        }
    }
    let connected_components = (0..triangles.len())
        .map(|triangle| components.find(triangle))
        .collect::<BTreeSet<_>>()
        .len();
    let used_vertices = referenced.iter().filter(|&&used| used).count();
    let triangulated_area = estimate(&triangulated_twice_area) * 0.5;
    let area_difference = expansion_difference(domain_twice_area, &triangulated_twice_area);
    let absolute_area_error = estimate(&area_difference).abs() * 0.5;
    let preserved_constraint_edges = provenance
        .iter()
        .flat_map(|triangle| triangle.edges)
        .filter_map(|edge| match edge {
            PlanarEdgeProvenance::Constraint { input_constraint } => Some(input_constraint),
            _ => None,
        })
        .collect::<BTreeSet<_>>()
        .len();

    let used_vertices_isize =
        isize::try_from(used_vertices).map_err(|_| PlanarTriangulationError::CapacityOverflow {
            resource: "Euler characteristic",
        })?;
    let edges_isize =
        isize::try_from(edges.len()).map_err(|_| PlanarTriangulationError::CapacityOverflow {
            resource: "Euler characteristic",
        })?;
    let triangles_isize = isize::try_from(triangles.len()).map_err(|_| {
        PlanarTriangulationError::CapacityOverflow {
            resource: "Euler characteristic",
        }
    })?;
    let euler_characteristic = used_vertices_isize
        .checked_sub(edges_isize)
        .and_then(|value| value.checked_add(triangles_isize))
        .ok_or(PlanarTriangulationError::CapacityOverflow {
            resource: "Euler characteristic",
        })?;

    Ok(OutputAnalysis {
        diagnostics: PlanarTopologyDiagnostics {
            vertex_count: vertices.len(),
            triangle_count: triangles.len(),
            boundary_edges,
            interior_edges,
            non_manifold_edges,
            orientation_conflicts,
            degenerate_triangles,
            connected_components,
            unreferenced_vertices: vertices.len() - used_vertices,
            euler_characteristic,
            required_constraint_edges: constraint_count,
            preserved_constraint_edges,
            domain_area,
            triangulated_area,
            absolute_area_error,
        },
        area_difference,
    })
}

fn validate_output(
    prepared: &PreparedPolygon<'_>,
    analysis: &OutputAnalysis,
) -> Result<(), PlanarTriangulationError> {
    let diagnostics = &analysis.diagnostics;
    if !diagnostics.is_manifold_with_boundary() {
        return Err(PlanarTriangulationError::InvalidOutput(
            "topology certification failed",
        ));
    }
    let expected_boundary = prepared.boundary_segments.len();
    if diagnostics.boundary_edges != expected_boundary {
        return Err(PlanarTriangulationError::InvalidOutput(
            "output boundary does not match the input rings",
        ));
    }
    let hole_count = isize::try_from(prepared.holes.len()).map_err(|_| {
        PlanarTriangulationError::CapacityOverflow {
            resource: "Euler characteristic",
        }
    })?;
    let expected_euler =
        1_isize
            .checked_sub(hole_count)
            .ok_or(PlanarTriangulationError::CapacityOverflow {
                resource: "Euler characteristic",
            })?;
    if diagnostics.euler_characteristic != expected_euler {
        return Err(PlanarTriangulationError::InvalidOutput(
            "Euler characteristic does not match the hole count",
        ));
    }
    let expected_triangles = expected_output_triangle_count(
        prepared.boundary_segments.len(),
        diagnostics.vertex_count,
        prepared.boundary_vertices.len(),
        prepared.holes.len(),
    )?;
    if diagnostics.triangle_count != expected_triangles {
        return Err(PlanarTriangulationError::InvalidOutput(
            "triangle count does not match the planar Euler identity",
        ));
    }
    if expansion_sign(&analysis.area_difference) != 0 {
        return Err(PlanarTriangulationError::InvalidOutput(
            "the exact triangulated area does not match the exact polygon area",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct InputSizes {
    boundary_segments: usize,
    segments: usize,
}

fn validate_input_sizes(
    input: &PlanarPolygon,
    options: &PlanarTriangulationOptions,
) -> Result<InputSizes, PlanarTriangulationError> {
    if input.vertices.is_empty() {
        return Err(PlanarTriangulationError::EmptyVertices);
    }
    u32::try_from(input.vertices.len()).map_err(|_| PlanarTriangulationError::TooManyVertices)?;
    u32::try_from(input.holes.len()).map_err(|_| PlanarTriangulationError::TooManyHoles)?;
    u32::try_from(input.constraints.len())
        .map_err(|_| PlanarTriangulationError::TooManyConstraints)?;
    enforce_limit("vertices", input.vertices.len(), options.max_vertices)?;
    enforce_limit("holes", input.holes.len(), options.max_holes)?;

    u32::try_from(input.outer.len()).map_err(|_| PlanarTriangulationError::TooManyRingEdges {
        ring: PlanarRingId::Outer,
    })?;
    let mut boundary_segments = input.outer.len();
    for (hole, ring) in input.holes.iter().enumerate() {
        let hole = u32::try_from(hole).map_err(|_| PlanarTriangulationError::TooManyHoles)?;
        u32::try_from(ring.len()).map_err(|_| PlanarTriangulationError::TooManyRingEdges {
            ring: PlanarRingId::Hole(hole),
        })?;
        boundary_segments = boundary_segments.checked_add(ring.len()).ok_or(
            PlanarTriangulationError::CapacityOverflow {
                resource: "boundary segments",
            },
        )?;
    }
    let segments = boundary_segments
        .checked_add(input.constraints.len())
        .ok_or(PlanarTriangulationError::CapacityOverflow {
            resource: "segments",
        })?;
    enforce_limit("segments", segments, options.max_segments)?;
    Ok(InputSizes {
        boundary_segments,
        segments,
    })
}

fn enforce_limit(
    resource: &'static str,
    requested: usize,
    limit: usize,
) -> Result<(), PlanarTriangulationError> {
    if requested > limit {
        return Err(PlanarTriangulationError::InputLimitExceeded {
            resource,
            requested,
            limit,
        });
    }
    Ok(())
}

fn expected_output_triangle_count(
    boundary_segments: usize,
    vertex_count: usize,
    boundary_vertex_count: usize,
    hole_count: usize,
) -> Result<usize, PlanarTriangulationError> {
    let interior_vertices = vertex_count.checked_sub(boundary_vertex_count).ok_or(
        PlanarTriangulationError::CapacityOverflow {
            resource: "expected output triangles",
        },
    )?;
    boundary_segments
        .checked_add(interior_vertices.checked_mul(2).ok_or(
            PlanarTriangulationError::CapacityOverflow {
                resource: "expected output triangles",
            },
        )?)
        .and_then(|value| {
            hole_count
                .checked_mul(2)
                .and_then(|holes| value.checked_add(holes))
        })
        .and_then(|value| value.checked_sub(2))
        .ok_or(PlanarTriangulationError::CapacityOverflow {
            resource: "expected output triangles",
        })
}

fn try_vec_with_capacity<T>(
    capacity: usize,
    resource: &'static str,
) -> Result<Vec<T>, PlanarTriangulationError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| PlanarTriangulationError::AllocationFailed { resource })?;
    Ok(result)
}

fn validate_coordinates(input: &PlanarPolygon) -> Result<(), PlanarTriangulationError> {
    for (vertex, point) in input.vertices.iter().enumerate() {
        if !point[0].is_finite() || !point[1].is_finite() {
            return Err(PlanarTriangulationError::NonFiniteVertex { vertex });
        }
        if spade::validate_coordinate(point[0]).is_err()
            || spade::validate_coordinate(point[1]).is_err()
        {
            return Err(PlanarTriangulationError::CoordinateOutOfRange { vertex });
        }
    }
    Ok(())
}

fn normalize_ring(
    input: &PlanarPolygon,
    id: PlanarRingId,
    source: &[u32],
    want_ccw: bool,
) -> Result<NormalizedRing, PlanarTriangulationError> {
    if source.len() < 3 {
        return Err(PlanarTriangulationError::RingTooShort {
            ring: id,
            vertices: source.len(),
        });
    }
    let mut seen = BTreeSet::new();
    for &vertex in source {
        if vertex as usize >= input.vertices.len() {
            return Err(PlanarTriangulationError::InvalidRingIndex {
                ring: id,
                vertex,
                vertex_count: input.vertices.len(),
            });
        }
        if !seen.insert(vertex) {
            return Err(PlanarTriangulationError::RepeatedRingVertex { ring: id, vertex });
        }
    }
    let mut positions = BTreeMap::new();
    let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for &vertex in source {
        let point = input.vertices[vertex as usize];
        bounds[0] = bounds[0].min(point[0]);
        bounds[1] = bounds[1].min(point[1]);
        bounds[2] = bounds[2].max(point[0]);
        bounds[3] = bounds[3].max(point[1]);
        let key = (canonical_bits(point[0]), canonical_bits(point[1]));
        if let Some(&first) = positions.get(&key) {
            return Err(PlanarTriangulationError::DuplicatePosition {
                first,
                second: vertex,
            });
        }
        positions.insert(key, vertex);
    }

    let ccw =
        ring_is_ccw(input, source).ok_or(PlanarTriangulationError::DegenerateRing { ring: id })?;
    let reversed = ccw != want_ccw;
    let mut vertices = try_vec_with_capacity(source.len(), "normalized ring vertices")?;
    vertices.extend_from_slice(source);
    if reversed {
        vertices[1..].reverse();
    }
    let first = vertices
        .iter()
        .enumerate()
        .min_by_key(|&(_, vertex)| *vertex)
        .map(|(index, _)| index)
        .expect("ring has at least three vertices");
    vertices.rotate_left(first);

    let mut input_edge_by_key = BTreeMap::new();
    for edge in 0..source.len() {
        let key = edge_key(source[edge], source[(edge + 1) % source.len()]);
        let edge = u32::try_from(edge)
            .map_err(|_| PlanarTriangulationError::TooManyRingEdges { ring: id })?;
        input_edge_by_key.insert(key, edge);
    }
    Ok(NormalizedRing {
        bounds,
        id,
        vertices,
        reversed,
        input_edge_by_key,
    })
}

fn ring_is_ccw(input: &PlanarPolygon, ring: &[u32]) -> Option<bool> {
    let extreme = ring
        .iter()
        .enumerate()
        .min_by(|left, right| {
            let left = *left.1;
            let right = *right.1;
            let left = input.vertices[left as usize];
            let right = input.vertices[right as usize];
            left[0]
                .total_cmp(&right[0])
                .then_with(|| left[1].total_cmp(&right[1]))
        })
        .map(|(index, _)| index)?;
    let previous = input.vertices[ring[(extreme + ring.len() - 1) % ring.len()] as usize];
    let current = input.vertices[ring[extreme] as usize];
    let next = input.vertices[ring[(extreme + 1) % ring.len()] as usize];
    let turn = orient2d(previous, current, next);
    (turn != 0.0).then_some(turn > 0.0)
}

fn validate_segment_intersections(
    input: &PlanarPolygon,
    segments: &[Segment],
    straight: bool,
    work: &ValidationWorkBudget,
) -> Result<(), PlanarTriangulationError> {
    let mut order = (0..segments.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&left, &right| {
        let left_bounds = segment_bounds(input, segments[left]);
        let right_bounds = segment_bounds(input, segments[right]);
        left_bounds[0]
            .total_cmp(&right_bounds[0])
            .then_with(|| left_bounds[1].total_cmp(&right_bounds[1]))
            .then_with(|| segments[left].provenance.cmp(&segments[right].provenance))
    });
    for (offset, &left_index) in order.iter().enumerate() {
        let left = segments[left_index];
        let left_bounds = segment_bounds(input, left);
        for &right_index in &order[offset + 1..] {
            let right = segments[right_index];
            let right_bounds = segment_bounds(input, right);
            if right_bounds[0] > left_bounds[2] {
                break;
            }
            work.segment_pairs.consume(1)?;
            if right_bounds[3] < left_bounds[1] || right_bounds[1] > left_bounds[3] {
                continue;
            }
            let relation = segment_relation(input, left, right);
            match relation {
                SegmentRelation::Disjoint => {}
                SegmentRelation::SharedEndpoint
                    if straight
                        || !segments_collinear_at_shared(input, left, right)
                        || !matches!(
                            (left.provenance, right.provenance),
                            (
                                PlanarSegmentProvenance::RingEdge { .. },
                                PlanarSegmentProvenance::RingEdge { .. }
                            )
                        ) => {}
                SegmentRelation::SharedEndpoint
                | SegmentRelation::Crossing
                | SegmentRelation::Touching
                | SegmentRelation::Overlapping => {
                    return Err(PlanarTriangulationError::SegmentIntersection {
                        first: left.provenance,
                        second: right.provenance,
                    });
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegmentRelation {
    Disjoint,
    SharedEndpoint,
    Crossing,
    Touching,
    Overlapping,
}

fn segment_relation(input: &PlanarPolygon, first: Segment, second: Segment) -> SegmentRelation {
    segment_relation_points(
        [
            input.vertices[first.from as usize],
            input.vertices[first.to as usize],
            input.vertices[second.from as usize],
            input.vertices[second.to as usize],
        ],
        [first.from, first.to]
            .into_iter()
            .any(|vertex| vertex == second.from || vertex == second.to),
    )
}

fn segment_relation_points([a, b, c, d]: [[f64; 2]; 4], shared: bool) -> SegmentRelation {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    if o1 == 0.0 && o2 == 0.0 && o3 == 0.0 && o4 == 0.0 {
        if shared {
            let only_endpoint = !strictly_on_segment(a, b, c)
                && !strictly_on_segment(a, b, d)
                && !strictly_on_segment(c, d, a)
                && !strictly_on_segment(c, d, b);
            return if only_endpoint {
                SegmentRelation::SharedEndpoint
            } else {
                SegmentRelation::Overlapping
            };
        }
        return if intervals_overlap(a[0], b[0], c[0], d[0])
            && intervals_overlap(a[1], b[1], c[1], d[1])
        {
            SegmentRelation::Overlapping
        } else {
            SegmentRelation::Disjoint
        };
    }
    if shared {
        return SegmentRelation::SharedEndpoint;
    }
    if opposite_sign(o1, o2) && opposite_sign(o3, o4) {
        return SegmentRelation::Crossing;
    }
    if (o1 == 0.0 && on_segment(a, b, c))
        || (o2 == 0.0 && on_segment(a, b, d))
        || (o3 == 0.0 && on_segment(c, d, a))
        || (o4 == 0.0 && on_segment(c, d, b))
    {
        return SegmentRelation::Touching;
    }
    SegmentRelation::Disjoint
}

fn segments_collinear_at_shared(input: &PlanarPolygon, first: Segment, second: Segment) -> bool {
    let shared = if first.from == second.from || first.from == second.to {
        first.from
    } else if first.to == second.from || first.to == second.to {
        first.to
    } else {
        return false;
    };
    let first_other = if first.from == shared {
        first.to
    } else {
        first.from
    };
    let second_other = if second.from == shared {
        second.to
    } else {
        second.from
    };
    orient2d(
        input.vertices[first_other as usize],
        input.vertices[shared as usize],
        input.vertices[second_other as usize],
    ) == 0.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointContainment {
    Outside,
    Boundary,
    Inside,
}

fn point_in_domain(
    input: &PlanarPolygon,
    point: [f64; 2],
    outer: &NormalizedRing,
    holes: &[NormalizedRing],
    work: &ValidationWorkBudget,
) -> Result<PointContainment, PlanarTriangulationError> {
    match point_in_ring(input, point, &outer.vertices, work)? {
        PointContainment::Outside => return Ok(PointContainment::Outside),
        PointContainment::Boundary => return Ok(PointContainment::Boundary),
        PointContainment::Inside => {}
    }
    for hole in holes {
        match point_in_ring(input, point, &hole.vertices, work)? {
            PointContainment::Inside => return Ok(PointContainment::Outside),
            PointContainment::Boundary => return Ok(PointContainment::Boundary),
            PointContainment::Outside => {}
        }
    }
    Ok(PointContainment::Inside)
}

const RING_BLOCK_EDGES: usize = 64;
const RING_INDEX_MIN_EDGE_VISITS: usize = 1 << 25;

fn index_ring_blocks<'a>(
    input: &PlanarPolygon,
    ring: &[u32],
    scratch: &'a mut [Segment],
) -> &'a [Segment] {
    let blocks = &mut scratch[..ring.len().div_ceil(RING_BLOCK_EDGES)];
    for (index, (block, vertices)) in blocks.iter_mut().zip(ring.chunks(RING_BLOCK_EDGES)).enumerate() {
        // An edge block also includes the first vertex of the following block,
        // or vertex zero for the closing edge.
        let end = index * RING_BLOCK_EDGES + vertices.len();
        let next = if end == ring.len() { ring[0] } else { ring[end] };
        let mut low = next;
        let mut high = next;
        for &vertex in vertices {
            let y = input.vertices[vertex as usize][1];
            if y < input.vertices[low as usize][1] {
                low = vertex;
            }
            if y > input.vertices[high as usize][1] {
                high = vertex;
            }
        }
        block.from = low;
        block.to = high;
    }
    blocks
}

fn point_in_indexed_ring(
    input: &PlanarPolygon,
    point: [f64; 2],
    ring: &[u32],
    blocks: &[Segment],
    work: &ValidationWorkBudget,
) -> Result<PointContainment, PlanarTriangulationError> {
    work.point_in_ring_edges.consume(ring.len())?;
    let mut winding = 0;
    for (index, block) in blocks.iter().enumerate() {
        if point[1] < input.vertices[block.from as usize][1]
            || point[1] > input.vertices[block.to as usize][1]
        {
            continue;
        }
        let start = index * RING_BLOCK_EDGES;
        let end = start + RING_BLOCK_EDGES.min(ring.len() - start);
        for edge in start..end {
            let from = input.vertices[ring[edge] as usize];
            let to = input.vertices[ring[(edge + 1) % ring.len()] as usize];
            if !advance_winding(from, to, point, &mut winding) {
                return Ok(PointContainment::Boundary);
            }
        }
    }
    Ok(if winding == 0 { PointContainment::Outside } else { PointContainment::Inside })
}

fn point_in_ring(
    input: &PlanarPolygon,
    point: [f64; 2],
    ring: &[u32],
    work: &ValidationWorkBudget,
) -> Result<PointContainment, PlanarTriangulationError> {
    work.point_in_ring_edges.consume(ring.len())?;
    let mut winding = 0_i32;
    for edge in 0..ring.len() {
        let from = input.vertices[ring[edge] as usize];
        let to = input.vertices[ring[(edge + 1) % ring.len()] as usize];
        if !advance_winding(from, to, point, &mut winding) {
            return Ok(PointContainment::Boundary);
        }
    }
    Ok(if winding == 0 { PointContainment::Outside } else { PointContainment::Inside })
}

/// Returns false when the point lies on the edge.
#[inline(always)]
fn advance_winding(from: [f64; 2], to: [f64; 2], point: [f64; 2], winding: &mut i32) -> bool {
    if point[1] < from[1].min(to[1]) || point[1] > from[1].max(to[1]) {
        return true;
    }
    let side = orient2d(from, to, point);
    if side == 0.0 && on_segment(from, to, point) {
        return false;
    }
    if from[1] <= point[1] {
        if to[1] > point[1] && side > 0.0 {
            *winding += 1;
        }
    } else if to[1] <= point[1] && side < 0.0 {
        *winding -= 1;
    }
    true
}

fn point_in_domain_at_segment_midpoint(
    input: &PlanarPolygon,
    segment: Segment,
    outer: &NormalizedRing,
    holes: &[NormalizedRing],
    work: &ValidationWorkBudget,
) -> Result<PointContainment, PlanarTriangulationError> {
    match point_in_ring_at_segment_midpoint(input, segment, &outer.vertices, work)? {
        PointContainment::Outside => return Ok(PointContainment::Outside),
        PointContainment::Boundary => return Ok(PointContainment::Boundary),
        PointContainment::Inside => {}
    }
    for hole in holes {
        match point_in_ring_at_segment_midpoint(input, segment, &hole.vertices, work)? {
            PointContainment::Inside => return Ok(PointContainment::Outside),
            PointContainment::Boundary => return Ok(PointContainment::Boundary),
            PointContainment::Outside => {}
        }
    }
    Ok(PointContainment::Inside)
}

fn point_in_ring_at_segment_midpoint(
    input: &PlanarPolygon,
    segment: Segment,
    ring: &[u32],
    work: &ValidationWorkBudget,
) -> Result<PointContainment, PlanarTriangulationError> {
    work.point_in_ring_edges.consume(ring.len())?;
    let midpoint_from = input.vertices[segment.from as usize];
    let midpoint_to = input.vertices[segment.to as usize];
    let mut winding = 0_i32;
    for edge in 0..ring.len() {
        let from = input.vertices[ring[edge] as usize];
        let to = input.vertices[ring[(edge + 1) % ring.len()] as usize];
        let side = orient2d_at_midpoint_sign(from, to, midpoint_from, midpoint_to);
        if side == 0 && midpoint_in_segment_bounds(from, to, midpoint_from, midpoint_to) {
            return Ok(PointContainment::Boundary);
        }
        let from_y = scalar_minus_midpoint_sign(from[1], midpoint_from[1], midpoint_to[1]);
        let to_y = scalar_minus_midpoint_sign(to[1], midpoint_from[1], midpoint_to[1]);
        if from_y <= 0 {
            if to_y > 0 && side > 0 {
                winding += 1;
            }
        } else if to_y <= 0 && side < 0 {
            winding -= 1;
        }
    }
    if winding == 0 {
        Ok(PointContainment::Outside)
    } else {
        Ok(PointContainment::Inside)
    }
}

fn midpoint_in_segment_bounds(
    from: [f64; 2],
    to: [f64; 2],
    midpoint_from: [f64; 2],
    midpoint_to: [f64; 2],
) -> bool {
    (0..2).all(|axis| {
        let min = from[axis].min(to[axis]);
        let max = from[axis].max(to[axis]);
        scalar_minus_midpoint_sign(min, midpoint_from[axis], midpoint_to[axis]) <= 0
            && scalar_minus_midpoint_sign(max, midpoint_from[axis], midpoint_to[axis]) >= 0
    })
}

fn canonical_triangle(mut triangle: [u32; 3]) -> [u32; 3] {
    if triangle[1] <= triangle[0] && triangle[1] <= triangle[2] {
        triangle.rotate_left(1);
    } else if triangle[2] <= triangle[0] && triangle[2] <= triangle[1] {
        triangle.rotate_left(2);
    }
    triangle
}

fn edge_key(from: u32, to: u32) -> (u32, u32) {
    if from < to { (from, to) } else { (to, from) }
}

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn segment_bounds(input: &PlanarPolygon, segment: Segment) -> [f64; 4] {
    let from = input.vertices[segment.from as usize];
    let to = input.vertices[segment.to as usize];
    [
        from[0].min(to[0]),
        from[1].min(to[1]),
        from[0].max(to[0]),
        from[1].max(to[1]),
    ]
}

fn on_segment(from: [f64; 2], to: [f64; 2], point: [f64; 2]) -> bool {
    point[0] >= from[0].min(to[0])
        && point[0] <= from[0].max(to[0])
        && point[1] >= from[1].min(to[1])
        && point[1] <= from[1].max(to[1])
}

fn strictly_on_segment(from: [f64; 2], to: [f64; 2], point: [f64; 2]) -> bool {
    on_segment(from, to, point) && point != from && point != to
}

fn intervals_overlap(a: f64, b: f64, c: f64, d: f64) -> bool {
    a.min(b) <= c.max(d) && c.min(d) <= a.max(b)
}

fn opposite_sign(first: f64, second: f64) -> bool {
    (first > 0.0 && second < 0.0) || (first < 0.0 && second > 0.0)
}

#[derive(Clone, Debug)]
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn try_new(count: usize) -> Result<Self, PlanarTriangulationError> {
        let mut parent = try_vec_with_capacity(count, "union-find parents")?;
        parent.extend(0..count);
        let mut rank = try_vec_with_capacity(count, "union-find ranks")?;
        rank.resize(count, 0);
        Ok(Self { parent, rank })
    }

    fn find(&mut self, mut value: usize) -> usize {
        let mut root = value;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[value] != value {
            let parent = self.parent[value];
            self.parent[value] = root;
            value = parent;
        }
        root
    }

    fn join(&mut self, left: usize, right: usize) {
        let mut left = self.find(left);
        let mut right = self.find(right);
        if left == right {
            return;
        }
        if self.rank[left] < self.rank[right] {
            std::mem::swap(&mut left, &mut right);
        }
        self.parent[right] = left;
        if self.rank[left] == self.rank[right] {
            self.rank[left] += 1;
        }
    }
}

// Adaptive orient2d predicate. This is the two-dimensional subset of the
// MIT/Apache-2.0 `robust` crate used internally by Spade, itself a Rust
// transcription of Jonathan Shewchuk's public robust-predicate algorithm.
// Its MIT notice is kept in THIRD-PARTY-NOTICES.md.
const PREDICATE_SPLITTER: f64 = 134_217_729.0;
const PREDICATE_EPSILON: f64 = 1.110_223_024_625_156_5e-16;
const RESULT_ERROR_BOUND: f64 = (3.0 + 8.0 * PREDICATE_EPSILON) * PREDICATE_EPSILON;
const CCW_ERROR_BOUND_B: f64 = (2.0 + 12.0 * PREDICATE_EPSILON) * PREDICATE_EPSILON;
const CCW_ERROR_BOUND_C: f64 =
    (9.0 + 64.0 * PREDICATE_EPSILON) * PREDICATE_EPSILON * PREDICATE_EPSILON;

struct FixedExpansion {
    values: [f64; 16],
    len: usize,
}

impl FixedExpansion {
    fn as_slice(&self) -> &[f64] {
        &self.values[..self.len]
    }
}

fn orient2d_expansion(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> FixedExpansion {
    let acx = a[0] - c[0];
    let bcx = b[0] - c[0];
    let acy = a[1] - c[1];
    let bcy = b[1] - c[1];
    let acx_tail = two_diff_tail(a[0], c[0], acx);
    let bcx_tail = two_diff_tail(b[0], c[0], bcx);
    let acy_tail = two_diff_tail(a[1], c[1], acy);
    let bcy_tail = two_diff_tail(b[1], c[1], bcy);

    let (left, left_tail) = two_product(acx, bcy);
    let (right, right_tail) = two_product(acy, bcx);
    let (b3, b2, b1, b0) = two_two_diff(left, left_tail, right, right_tail);
    let base = [b0, b1, b2, b3];

    let (s1, s0) = two_product(acx_tail, bcy);
    let (t1, t0) = two_product(acy_tail, bcx);
    let (u3, u2, u1, u0) = two_two_diff(s1, s0, t1, t0);
    let first_tail = [u0, u1, u2, u3];
    let mut first = [0.0; 8];
    let first_len = expansion_sum(&base, &first_tail, &mut first);

    let (s1, s0) = two_product(acx, bcy_tail);
    let (t1, t0) = two_product(acy, bcx_tail);
    let (u3, u2, u1, u0) = two_two_diff(s1, s0, t1, t0);
    let second_tail = [u0, u1, u2, u3];
    let mut second = [0.0; 12];
    let second_len = expansion_sum(&first[..first_len], &second_tail, &mut second);

    let (s1, s0) = two_product(acx_tail, bcy_tail);
    let (t1, t0) = two_product(acy_tail, bcx_tail);
    let (u3, u2, u1, u0) = two_two_diff(s1, s0, t1, t0);
    let final_tail = [u0, u1, u2, u3];
    let mut values = [0.0; 16];
    let len = expansion_sum(&second[..second_len], &final_tail, &mut values);
    FixedExpansion { values, len }
}

fn add_ring_twice_area(
    accumulator: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
    input: &PlanarPolygon,
    ring: &[u32],
) {
    let anchor = input.vertices[ring[0] as usize];
    for index in 1..ring.len() - 1 {
        let term = orient2d_expansion(
            anchor,
            input.vertices[ring[index] as usize],
            input.vertices[ring[index + 1] as usize],
        );
        add_expansion_assign(accumulator, scratch, term.as_slice());
    }
}

fn add_expansion_assign(accumulator: &mut Vec<f64>, scratch: &mut Vec<f64>, term: &[f64]) {
    scratch.resize(accumulator.len() + term.len(), 0.0);
    let len = expansion_sum(accumulator, term, scratch);
    scratch.truncate(len);
    std::mem::swap(accumulator, scratch);
    scratch.clear();
}

fn expansion_difference(left: &[f64], right: &[f64]) -> Vec<f64> {
    let negated = right.iter().map(|value| -*value).collect::<Vec<_>>();
    let mut output = vec![0.0; left.len() + right.len()];
    let len = expansion_sum(left, &negated, &mut output);
    output.truncate(len);
    output
}

fn expansion_sign(expansion: &[f64]) -> i8 {
    expansion
        .iter()
        .rev()
        .find_map(|&value| {
            if value > 0.0 {
                Some(1)
            } else if value < 0.0 {
                Some(-1)
            } else {
                None
            }
        })
        .unwrap_or(0)
}

fn orient2d_at_midpoint_sign(
    a: [f64; 2],
    b: [f64; 2],
    midpoint_from: [f64; 2],
    midpoint_to: [f64; 2],
) -> i8 {
    let first = orient2d_expansion(a, b, midpoint_from);
    let second = orient2d_expansion(a, b, midpoint_to);
    let mut sum = [0.0; 32];
    let len = expansion_sum(first.as_slice(), second.as_slice(), &mut sum);
    expansion_sign(&sum[..len])
}

fn scalar_minus_midpoint_sign(scalar: f64, midpoint_from: f64, midpoint_to: f64) -> i8 {
    let (first, first_tail) = two_diff(scalar, midpoint_from);
    let (second, second_tail) = two_diff(scalar, midpoint_to);
    let first = [first_tail, first];
    let second = [second_tail, second];
    let mut sum = [0.0; 4];
    let len = expansion_sum(&first, &second, &mut sum);
    expansion_sign(&sum[..len])
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    let left = (a[0] - c[0]) * (b[1] - c[1]);
    let right = (a[1] - c[1]) * (b[0] - c[0]);
    let determinant = left - right;
    let error_bound = 3.330_669_062_177_372_2e-16 * (left + right).abs();
    if determinant.abs() >= error_bound {
        determinant
    } else {
        orient2d_adaptive(a, b, c, (left + right).abs())
    }
}

fn orient2d_adaptive(a: [f64; 2], b: [f64; 2], c: [f64; 2], sum: f64) -> f64 {
    let acx = a[0] - c[0];
    let bcx = b[0] - c[0];
    let acy = a[1] - c[1];
    let bcy = b[1] - c[1];
    let (left, left_tail) = two_product(acx, bcy);
    let (right, right_tail) = two_product(acy, bcx);
    let (b3, b2, b1, b0) = two_two_diff(left, left_tail, right, right_tail);
    let expansion = [b0, b1, b2, b3];
    let mut determinant = estimate(&expansion);
    if determinant.abs() >= CCW_ERROR_BOUND_B * sum {
        return determinant;
    }

    let acx_tail = two_diff_tail(a[0], c[0], acx);
    let bcx_tail = two_diff_tail(b[0], c[0], bcx);
    let acy_tail = two_diff_tail(a[1], c[1], acy);
    let bcy_tail = two_diff_tail(b[1], c[1], bcy);
    if acx_tail == 0.0 && bcx_tail == 0.0 && acy_tail == 0.0 && bcy_tail == 0.0 {
        return determinant;
    }
    let error_bound = CCW_ERROR_BOUND_C * sum + RESULT_ERROR_BOUND * determinant.abs();
    determinant += (acx * bcy_tail + bcy * acx_tail) - (acy * bcx_tail + bcx * acy_tail);
    if determinant.abs() >= error_bound {
        return determinant;
    }

    let (s1, s0) = two_product(acx_tail, bcy);
    let (t1, t0) = two_product(acy_tail, bcx);
    let (u3, u2, u1, u0) = two_two_diff(s1, s0, t1, t0);
    let first_tail = [u0, u1, u2, u3];
    let mut first = [0.0; 8];
    let first_len = expansion_sum(&expansion, &first_tail, &mut first);

    let (s1, s0) = two_product(acx, bcy_tail);
    let (t1, t0) = two_product(acy, bcx_tail);
    let (u3, u2, u1, u0) = two_two_diff(s1, s0, t1, t0);
    let second_tail = [u0, u1, u2, u3];
    let mut second = [0.0; 12];
    let second_len = expansion_sum(&first[..first_len], &second_tail, &mut second);

    let (s1, s0) = two_product(acx_tail, bcy_tail);
    let (t1, t0) = two_product(acy_tail, bcx_tail);
    let (u3, u2, u1, u0) = two_two_diff(s1, s0, t1, t0);
    let final_tail = [u0, u1, u2, u3];
    let mut result = [0.0; 16];
    let result_len = expansion_sum(&second[..second_len], &final_tail, &mut result);
    result[result_len - 1]
}

fn two_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    let (a_hi, a_lo) = split(a);
    let (b_hi, b_lo) = split(b);
    let error1 = product - a_hi * b_hi;
    let error2 = error1 - a_lo * b_hi;
    let error3 = error2 - a_hi * b_lo;
    (product, a_lo * b_lo - error3)
}

fn split(value: f64) -> (f64, f64) {
    let split = PREDICATE_SPLITTER * value;
    let large = split - value;
    let high = split - large;
    (high, value - high)
}

fn two_two_diff(a1: f64, a0: f64, b1: f64, b0: f64) -> (f64, f64, f64, f64) {
    let (middle, remainder, x0) = two_one_diff(a1, a0, b0);
    let (x3, x2, x1) = two_one_diff(middle, remainder, b1);
    (x3, x2, x1, x0)
}

fn two_one_diff(a1: f64, a0: f64, b: f64) -> (f64, f64, f64) {
    let (middle, x0) = two_diff(a0, b);
    let (x2, x1) = two_sum(a1, middle);
    (x2, x1, x0)
}

fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let difference = a - b;
    (difference, two_diff_tail(a, b, difference))
}

fn two_diff_tail(a: f64, b: f64, difference: f64) -> f64 {
    let b_virtual = a - difference;
    let a_virtual = difference + b_virtual;
    (a - a_virtual) + (b_virtual - b)
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_virtual = sum - a;
    let a_virtual = sum - b_virtual;
    (sum, (a - a_virtual) + (b - b_virtual))
}

fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    (sum, b - (sum - a))
}

fn estimate(expansion: &[f64]) -> f64 {
    expansion.iter().sum()
}

fn expansion_sum(left: &[f64], right: &[f64], output: &mut [f64]) -> usize {
    let mut left_index = 0;
    let mut right_index = 0;
    let mut left_value = left[0];
    let mut right_value = right[0];
    let mut accumulator = if (right_value > left_value) == (right_value > -left_value) {
        left_index += 1;
        left_value
    } else {
        right_index += 1;
        right_value
    };
    let mut output_index = 0;
    if left_index < left.len() && right_index < right.len() {
        left_value = left[left_index];
        right_value = right[right_index];
        let (sum, error) = if (right_value > left_value) == (right_value > -left_value) {
            left_index += 1;
            fast_two_sum(left_value, accumulator)
        } else {
            right_index += 1;
            fast_two_sum(right_value, accumulator)
        };
        accumulator = sum;
        if error != 0.0 {
            output[output_index] = error;
            output_index += 1;
        }
        while left_index < left.len() && right_index < right.len() {
            left_value = left[left_index];
            right_value = right[right_index];
            let (sum, error) = if (right_value > left_value) == (right_value > -left_value) {
                left_index += 1;
                two_sum(accumulator, left_value)
            } else {
                right_index += 1;
                two_sum(accumulator, right_value)
            };
            accumulator = sum;
            if error != 0.0 {
                output[output_index] = error;
                output_index += 1;
            }
        }
    }
    while left_index < left.len() {
        let (sum, error) = two_sum(accumulator, left[left_index]);
        left_index += 1;
        accumulator = sum;
        if error != 0.0 {
            output[output_index] = error;
            output_index += 1;
        }
    }
    while right_index < right.len() {
        let (sum, error) = two_sum(accumulator, right[right_index]);
        right_index += 1;
        accumulator = sum;
        if error != 0.0 {
            output[output_index] = error;
            output_index += 1;
        }
    }
    if accumulator != 0.0 || output_index == 0 {
        output[output_index] = accumulator;
        output_index += 1;
    }
    output_index
}

#[cfg(test)]
mod simple_ring_fast_tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    fn options(count: usize) -> PlanarTriangulationOptions {
        let work = count * count;
        PlanarTriangulationOptions {
            max_vertices: count,
            max_holes: 0,
            max_segments: count,
            max_output_triangles: count - 2,
            max_segment_pair_tests: work,
            max_hole_pair_tests: 0,
            max_point_in_ring_edge_tests: work,
        }
    }

    /// Returns whether the fast path accepted the ring; when it did, its
    /// triangles equal the general path's `input_vertices` exactly.
    fn check(vertices: Vec<[f64; 2]>) -> bool {
        let count = vertices.len();
        let options = options(count);
        let mut scratch = SimpleRingScratch::default();
        let mut fast = Vec::new();
        let accepted =
            triangulate_simple_ring_canonical(&vertices, &options, &mut scratch, &mut fast);
        let polygon = PlanarPolygon {
            vertices,
            outer: (0..count as u32).collect(),
            holes: Vec::new(),
            constraints: Vec::new(),
        };
        let general = triangulate_planar_polygon_with_options(&polygon, &options);
        if accepted {
            let general = general.expect("the fast path accepted a ring the general path rejects");
            let expected = general
                .triangle_provenance
                .iter()
                .map(|provenance| provenance.input_vertices)
                .collect::<Vec<_>>();
            assert_eq!(fast, expected, "ring {:?}", polygon.vertices);
        }
        accepted
    }

    #[test]
    fn simple_ring_fast_path_matches_the_general_path() {
        let mut random = Lcg(0x5eed);
        let mut accepted = 0;
        let mut total = 0;
        for case in 0..6000 {
            let count = 3 + case % 30;
            let mut angles = (0..count)
                .map(|_| random.next() * std::f64::consts::TAU)
                .collect::<Vec<_>>();
            angles.sort_by(f64::total_cmp);
            let grid = case % 5 == 0;
            let mut vertices = angles
                .iter()
                .map(|&angle| {
                    let radius = 0.2 + random.next();
                    let point = [radius * angle.cos(), radius * angle.sin()];
                    if grid {
                        // Coarse lattice: collinear and co-circular ties.
                        [(point[0] * 4.0).round(), (point[1] * 4.0).round()]
                    } else {
                        point
                    }
                })
                .collect::<Vec<_>>();
            if case % 2 == 1 {
                vertices.reverse();
            }
            if case % 7 == 3 {
                vertices.rotate_left(case % count);
            }
            total += 1;
            accepted += usize::from(check(vertices));
        }
        // Stars, regular polygons (fully co-circular) and squares.
        for count in 3..40 {
            for &(inner, phase) in &[(0.45, 0.0), (1.0, 0.0), (0.3, 0.7), (0.62, 1.3)] {
                let vertices = (0..count)
                    .map(|index| {
                        let angle = phase + std::f64::consts::TAU * index as f64 / count as f64;
                        let radius = if index % 2 == 1 { inner } else { 1.0 };
                        [radius * angle.cos(), radius * angle.sin()]
                    })
                    .collect::<Vec<_>>();
                total += 1;
                accepted += usize::from(check(vertices));
            }
        }
        assert!(!check(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]));
        assert!(check(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]));
        // Self-intersecting bow tie and a ring with a collinear corner.
        assert!(!check(vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]));
        assert!(!check(vec![[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.5, 1.0]]));
        assert!(accepted * 2 > total, "accepted {accepted} of {total}");
    }
}

#[cfg(test)]
mod ring_block_tests {
    use super::*;

    #[test]
    fn indexed_winding_keeps_block_endpoints_and_work_charges() {
        use PointContainment::{Boundary, Inside, Outside};

        let mut vertices: Vec<_> = (0..=64).map(|x| [f64::from(x), 0.0]).collect();
        vertices.extend((0..=64).rev().map(|x| [f64::from(x), 2.0]));
        let mut polygon = PlanarPolygon {
            outer: (0..vertices.len() as u32).collect(),
            vertices,
            holes: Vec::new(),
            constraints: Vec::new(),
        };
        let options = PlanarTriangulationOptions {
            max_point_in_ring_edge_tests: polygon.outer.len(),
            ..Default::default()
        };
        let mut scratch = vec![Segment {
            from: 0,
            to: 0,
            provenance: PlanarSegmentProvenance::Constraint(0),
        }; polygon.outer.len().div_ceil(RING_BLOCK_EDGES)];

        for _ in 0..2 {
            let blocks = index_ring_blocks(&polygon, &polygon.outer, &mut scratch);
            for (point, expected) in [
                ([32.0, 1.0], Inside), ([64.0, 1.0], Boundary), ([0.0, 1.0], Boundary),
                ([63.5, 0.0], Boundary), ([0.0, 2.0], Boundary), ([-1.0, 0.0], Outside),
                ([65.0, 1.0], Outside), ([32.0, 3.0], Outside),
            ] {
                let work = ValidationWorkBudget::new(&options);
                let reference_work = ValidationWorkBudget::new(&options);
                assert_eq!(point_in_ring(&polygon, point, &polygon.outer, &reference_work).unwrap(), expected);
                assert_eq!(point_in_indexed_ring(&polygon, point, &polygon.outer, blocks, &work).unwrap(), expected);
                assert_eq!(work.point_in_ring_edges.used.get(), polygon.outer.len());
                assert!(matches!(
                    point_in_indexed_ring(&polygon, point, &polygon.outer, blocks, &work),
                    Err(PlanarTriangulationError::WorkBudgetExceeded { .. })
                ));
            }
            polygon.outer.reverse();
        }
    }
}
