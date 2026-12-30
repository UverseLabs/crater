//! Deterministic convex hull construction for finite `f32` point sets.
//!
//! Hull predicates are evaluated with floating-point expansions, including
//! the roundoff tails of every coordinate subtraction. Because the public
//! coordinates are finite `f32`, all expansion products remain finite normal
//! `f64` values and the resulting 2D and 3D orientation signs are exact. No
//! model-scale epsilon is used: degenerate input is classified explicitly as
//! empty, point, segment, or planar geometry instead of being perturbed into a
//! solid.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::ops::Range;

use rayon::prelude::*;
use thiserror::Error;

use crate::Mesh;
use crate::fast_hash::{U64Map, u64_map_with_capacity, unordered_edge_key};

#[cfg(feature = "gpu-core")]
#[path = "convex/gpu_support.rs"]
pub(crate) mod gpu_support;

const SPLITTER: f64 = 134_217_729.0;
// Measured crossover for the exact parallel reduction, not a geometric
// tolerance: changing this threshold cannot change which points define a hull.
const PARTITION_HULL_MIN_POINTS: usize = 65_536;
// Measured crossover for the exact 26-direction Akl-Toussaint pre-filter of the
// serial solid path; it only drops points strictly inside an exact sub-hull.
const SOLID_PREFILTER_MIN_POINTS: usize = 32_768;
// Measured crossovers of the source-order solid path (`solid_3d_source_order`).
// The lower bound keeps tiny inputs, which were not screened, on the sorted
// path; from the upper bound the sorted path's parallel stages take over.
const SOURCE_ORDER_MIN_POINTS: usize = 256;
const SOURCE_ORDER_MAX_POINTS: usize = SOLID_PREFILTER_MIN_POINTS;
const SOURCE_ORDER_FUSED_FARTHEST: bool = true;
const SOURCE_ORDER_WHOLE_FACE_FACETS: bool = true;
const SOURCE_ORDER_AXIS_SEED: bool = true;
// Screened on 2026-11-16 (CPU_CONVEX_HULL_SCREEN.md): the extent-based static
// filter and fused partitions below 32,768 points were slower and stay off;
// neighbour-based facet discovery was a small consistent gain.
const SOURCE_ORDER_STATIC_FILTER: bool = false;
const SOURCE_ORDER_NEIGHBOR_FACETS: bool = true;
const SOURCE_ORDER_PARTITIONS: usize = 0;
// Construction switches of the sorted path (`SortedHull`); none changes the
// result.
const SORTED_FUSED_PARTITIONS: bool = true;
const SORTED_FUSED_CONSTRUCTION: bool = true;
const SORTED_WHOLE_FACE_FACETS: bool = true;

/// How a non-finite input coordinate is handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonFinitePointPolicy {
    /// Return [`ConvexHullError::NonFinitePoint`].
    #[default]
    Reject,
    /// Omit the point and record [`InputPointDisposition::IgnoredNonFinite`].
    Ignore,
}

/// How two points with exactly equal geometric coordinates are handled.
///
/// Positive and negative zero compare equal. No tolerance-based welding is
/// performed: callers that want approximate clustering should do that as an
/// explicit preprocessing operation with its own provenance contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DuplicatePointPolicy {
    /// Keep the lowest input index and record every later duplicate.
    #[default]
    MergeKeepFirst,
    /// Return [`ConvexHullError::DuplicatePoint`].
    Reject,
}

/// Input sanitation policies shared by the 2D and 3D builders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConvexHullOptions {
    pub non_finite: NonFinitePointPolicy,
    pub duplicates: DuplicatePointPolicy,
}

/// Why one input point is or is not represented by an output hull vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputPointDisposition {
    /// This input is the retained source of an output vertex.
    HullVertex(u32),
    /// The finite point is inside the hull, coplanar inside a facet, or lies on
    /// a collinear hull edge without being one of its endpoints.
    NotHullVertex,
    /// The point equals an earlier input point whose index is recorded here.
    DuplicateOf(usize),
    /// The point was non-finite and the selected policy allowed it to be ignored.
    IgnoredNonFinite,
}

/// Errors that prevent a deterministic hull result from being returned.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ConvexHullError {
    #[error("point {index} contains a non-finite coordinate")]
    NonFinitePoint { index: usize },
    #[error("point {index} duplicates point {first_index}")]
    DuplicatePoint { index: usize, first_index: usize },
    #[error("point count {count} exceeds the u32 mesh-index limit")]
    TooManyPoints { count: usize },
    #[error("facet count {count} exceeds the u32 facet-ID limit")]
    TooManyFacets { count: usize },
    #[error(
        "triangulated face count overflows usize at facet {facet} ({vertices} perimeter vertices after {accumulated} triangles)"
    )]
    TriangleCountOverflow {
        facet: usize,
        vertices: usize,
        accumulated: usize,
    },
    #[error("could not reserve capacity for {count} entries in {collection}")]
    CapacityUnavailable {
        collection: &'static str,
        count: usize,
    },
    #[error("convex hull mesh failed validation: {0}")]
    InvalidMesh(String),
    #[error("robust convex hull construction did not produce a closed solid")]
    ConstructionFailed,
}

pub type ConvexHullResult<T> = std::result::Result<T, ConvexHullError>;

/// Affine dimension of a 2D point set after applying input policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvexHull2dDimension {
    Empty,
    Point,
    Segment,
    Area,
}

/// A counter-clockwise 2D hull in deterministic lexicographic start order.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexHull2d {
    pub dimension: ConvexHull2dDimension,
    /// Extreme points only. A segment contains its two endpoints; an area hull
    /// starts at its lexicographically smallest vertex and is counter-clockwise.
    pub vertices: Vec<[f32; 2]>,
    /// Lowest original input index for every output vertex.
    pub vertex_sources: Vec<usize>,
    /// One entry per supplied input point.
    pub input_disposition: Vec<InputPointDisposition>,
}

/// Geometry representation and affine dimension of a 3D hull.
#[derive(Clone, Debug, PartialEq)]
pub enum ConvexHull3dGeometry {
    Empty,
    Point([f32; 3]),
    Segment([[f32; 3]; 2]),
    /// An open, single-sided triangulation with canonical winding.
    Planar(Mesh),
    /// A closed edge-manifold triangle mesh with outward winding.
    Solid(Mesh),
}

/// Affine dimension of a sanitized 3D point set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvexHull3dDimension {
    Empty,
    Point,
    Segment,
    Planar,
    Volume,
}

/// One maximal coplanar hull facet and its triangulation provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvexHullFacet {
    /// Perimeter mesh-vertex indices in winding order.
    pub vertices: Vec<u32>,
    /// Original input point for every perimeter vertex.
    pub source_points: Vec<usize>,
    /// Half-open range in the output mesh triangle array.
    pub triangles: Range<usize>,
}

/// A classified 3D convex hull with vertex and facet provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexHull3d {
    pub geometry: ConvexHull3dGeometry,
    /// Sources align with [`ConvexHull3d::vertices`].
    pub vertex_sources: Vec<usize>,
    /// One entry per supplied input point.
    pub input_disposition: Vec<InputPointDisposition>,
    /// Empty for affine dimensions below two.
    pub facets: Vec<ConvexHullFacet>,
    /// Facet ID for every output triangle.
    pub triangle_facets: Vec<u32>,
    /// Unit normal for planar output, with its dominant component positive.
    pub planar_normal: Option<[f64; 3]>,
}

impl ConvexHull3d {
    /// Returns the affine classification without inspecting the geometry payload.
    pub fn dimension(&self) -> ConvexHull3dDimension {
        match &self.geometry {
            ConvexHull3dGeometry::Empty => ConvexHull3dDimension::Empty,
            ConvexHull3dGeometry::Point(_) => ConvexHull3dDimension::Point,
            ConvexHull3dGeometry::Segment(_) => ConvexHull3dDimension::Segment,
            ConvexHull3dGeometry::Planar(_) => ConvexHull3dDimension::Planar,
            ConvexHull3dGeometry::Solid(_) => ConvexHull3dDimension::Volume,
        }
    }

    /// Returns the triangle mesh for planar or solid output.
    pub fn mesh(&self) -> Option<&Mesh> {
        match &self.geometry {
            ConvexHull3dGeometry::Planar(mesh) | ConvexHull3dGeometry::Solid(mesh) => Some(mesh),
            ConvexHull3dGeometry::Empty
            | ConvexHull3dGeometry::Point(_)
            | ConvexHull3dGeometry::Segment(_) => None,
        }
    }

    /// Returns output vertices for every affine dimension.
    pub fn vertices(&self) -> &[[f32; 3]] {
        match &self.geometry {
            ConvexHull3dGeometry::Empty => &[],
            ConvexHull3dGeometry::Point(point) => std::slice::from_ref(point),
            ConvexHull3dGeometry::Segment(endpoints) => endpoints,
            ConvexHull3dGeometry::Planar(mesh) | ConvexHull3dGeometry::Solid(mesh) => {
                mesh.vertices()
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Point2 {
    coordinate: [f64; 2],
    output: [f32; 2],
    source: usize,
}

#[derive(Clone, Copy, Debug)]
struct Point3 {
    coordinate: [f64; 3],
    source: usize,
}

impl Point3 {
    fn output(self) -> [f32; 3] {
        // Coordinates are exact promotions of canonical finite input f32s.
        self.coordinate.map(|coordinate| coordinate as f32)
    }
}

/// Computes the exact extreme polygon of a 2D point set.
pub fn convex_hull_2d(
    points: &[[f32; 2]],
    options: ConvexHullOptions,
) -> ConvexHullResult<ConvexHull2d> {
    let (unique, mut disposition) = prepare_2d(points, options)?;
    let coordinates = unique
        .iter()
        .map(|point| point.coordinate)
        .collect::<Vec<_>>();
    let indices = (0..unique.len()).collect::<Vec<_>>();
    let hull = planar_hull(&indices, &coordinates);
    let dimension = match hull.len() {
        0 => ConvexHull2dDimension::Empty,
        1 => ConvexHull2dDimension::Point,
        2 => ConvexHull2dDimension::Segment,
        _ => ConvexHull2dDimension::Area,
    };
    let vertices = hull
        .iter()
        .map(|&index| unique[index].output)
        .collect::<Vec<_>>();
    let vertex_sources = hull
        .iter()
        .map(|&index| unique[index].source)
        .collect::<Vec<_>>();
    mark_hull_sources(&mut disposition, &vertex_sources)?;
    Ok(ConvexHull2d {
        dimension,
        vertices,
        vertex_sources,
        input_disposition: disposition,
    })
}

/// Computes a classified 3D hull. Full-dimensional output is closed and
/// outward; planar output uses a deterministic single-sided triangulation.
pub fn convex_hull_3d(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<ConvexHull3d> {
    convex_hull_3d_with(points, options, SOLID_PREFILTER_MIN_POINTS, false)
}

/// The sorted-input construction that [`convex_hull_3d`] used for every
/// input before the source-order path existed, with its original crossovers.
/// It stays as the reference of differential tests and as the path for
/// everything the source-order path declines; the two return equal results.
#[doc(hidden)]
pub fn convex_hull_3d_reference(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<ConvexHull3d> {
    convex_hull_3d_sorted(
        points,
        options,
        SOLID_PREFILTER_MIN_POINTS,
        false,
        SortedHull::REFERENCE,
    )
}

/// Sizes and construction switches of the source-order solid path. None of
/// them changes the result.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceOrderHull {
    /// Inputs below `min_points` or of at least `max_points` points keep the
    /// sorted path.
    pub(crate) min_points: usize,
    pub(crate) max_points: usize,
    /// The construction tracks each face's farthest outside point while it
    /// assigns points, instead of rescanning the face's list afterwards.
    pub(crate) fused_farthest: bool,
    /// Hull faces without a coplanar neighbour become facets directly.
    pub(crate) whole_face_facets: bool,
    /// The third and fourth simplex points come from the six axis extremes
    /// when those span a volume, instead of two farthest-point scans.
    pub(crate) axis_seed: bool,
    /// The fused construction decides most assignment tests with one dot
    /// product against a per-face bound from the input's extent.
    pub(crate) static_filter: bool,
    /// Coplanar faces are found through the construction's adjacency
    /// instead of an edge sort (with `fused_farthest` and
    /// `whole_face_facets`).
    pub(crate) neighbor_facets: bool,
    /// With two workers or more and this many partitions (0: none), fused
    /// partition hulls reduce the input before the construction.
    pub(crate) partitions: usize,
}

impl SourceOrderHull {
    pub(crate) const DEFAULT: Self = Self {
        min_points: SOURCE_ORDER_MIN_POINTS,
        max_points: SOURCE_ORDER_MAX_POINTS,
        fused_farthest: SOURCE_ORDER_FUSED_FARTHEST,
        whole_face_facets: SOURCE_ORDER_WHOLE_FACE_FACETS,
        axis_seed: SOURCE_ORDER_AXIS_SEED,
        static_filter: SOURCE_ORDER_STATIC_FILTER,
        neighbor_facets: SOURCE_ORDER_NEIGHBOR_FACETS,
        partitions: SOURCE_ORDER_PARTITIONS,
    };
}

/// Sizes and construction switches of the sorted path. None of them changes
/// the result.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SortedHull {
    /// From this many points (and with more than one worker) the input is
    /// reduced by partition hulls first.
    pub(crate) partition_min_points: usize,
    /// The partition hulls track each face's farthest outside point while
    /// they assign points ([`conflict_hull_fused`]).
    pub(crate) fused_partitions: bool,
    /// So does the construction after the reduction, or of the serial path.
    pub(crate) fused_construction: bool,
    /// Hull faces without a coplanar neighbour become facets directly.
    pub(crate) whole_face_facets: bool,
}

impl SortedHull {
    /// The construction before these switches existed.
    pub(crate) const REFERENCE: Self = Self {
        partition_min_points: PARTITION_HULL_MIN_POINTS,
        fused_partitions: false,
        fused_construction: false,
        whole_face_facets: false,
    };
    pub(crate) const DEFAULT: Self = Self {
        partition_min_points: PARTITION_HULL_MIN_POINTS,
        fused_partitions: SORTED_FUSED_PARTITIONS,
        fused_construction: SORTED_FUSED_CONSTRUCTION,
        whole_face_facets: SORTED_WHOLE_FACE_FACETS,
    };
}

/// [`convex_hull_3d`] for point sets that are concentrated on their own hull
/// boundary, such as pre-filtered survivors: the serial solid path builds the
/// hull depth first, as `solid_3d` already does on partition-reduced clouds.
/// Only the construction order changes; the result is identical.
#[cfg(feature = "gpu-core")]
pub(crate) fn convex_hull_3d_boundary_points(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<ConvexHull3d> {
    convex_hull_3d_with(points, options, SOLID_PREFILTER_MIN_POINTS, true)
}

/// [`convex_hull_3d`] with an explicit serial pre-filter threshold and
/// candidate queue for the serial solid path. Neither changes the result:
/// the threshold only decides whether points strictly inside an exact
/// sub-hull are dropped first, and the queue only changes the construction
/// order; the canonical assembly depends on the exact facet set alone.
pub(crate) fn convex_hull_3d_with(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    prefilter_min_points: usize,
    depth_first: bool,
) -> ConvexHullResult<ConvexHull3d> {
    convex_hull_3d_configured(
        points,
        options,
        prefilter_min_points,
        depth_first,
        SourceOrderHull::DEFAULT,
        SortedHull::DEFAULT,
    )
}

/// [`convex_hull_3d_with`] with explicit source-order and sorted-path
/// configurations.
pub(crate) fn convex_hull_3d_configured(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    prefilter_min_points: usize,
    depth_first: bool,
    source_order: SourceOrderHull,
    sorted: SortedHull,
) -> ConvexHullResult<ConvexHull3d> {
    // Callers that know their points lie on the hull (`depth_first`) keep
    // the sorted path: with most points on the hull there is no sort to
    // save, only a ranking to add.
    if !depth_first
        && (source_order.min_points..source_order.max_points).contains(&points.len())
        && let Some(hull) =
            solid_3d_source_order(points, options, prefilter_min_points, source_order)
    {
        return Ok(hull);
    }
    convex_hull_3d_sorted(points, options, prefilter_min_points, depth_first, sorted)
}

/// The full-dimensional hull without sorting the input: exact duplicates are
/// merged through a hash table, the construction runs on the points in
/// source order, and only the hull's own vertices are ranked by coordinate
/// for the canonical assembly. The result depends on the exact facet set
/// alone, so it equals [`convex_hull_3d_sorted`]'s. `None` for everything
/// else (lower-dimensional input, a policy error, a failed validation); the
/// caller then runs the sorted path, which also reports the error.
fn solid_3d_source_order(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    prefilter_min_points: usize,
    config: SourceOrderHull,
) -> Option<ConvexHull3d> {
    let (unique, mut disposition) = prepare_3d_source_order_tracked(points, options)?;
    if unique.len() < 4 {
        return None;
    }
    let (first, last) = lexicographic_extremes(&unique);
    let seed = if config.axis_seed {
        axis_extreme_seed(&unique, first, last)
    } else {
        None
    };
    let (third, fourth) = match seed {
        Some(seed) => seed,
        None => {
            let third = farthest_from_line(&unique, first, last)?;
            (third, farthest_from_plane(&unique, first, last, third)?)
        }
    };
    let simplex = [first, last, third, fourth];
    let (unique, simplex) = if config.partitions > 1 && rayon::current_num_threads() > 1 {
        prefilter_partition_hulls_fused(unique, simplex, config.partitions, config.static_filter)
    } else {
        prefilter_solid_points_min(unique, simplex, prefilter_min_points)
    };
    let mut neighbors = Vec::new();
    let faces = if config.fused_farthest {
        let want = config.neighbor_facets && config.whole_face_facets;
        match (config.static_filter, want) {
            (false, false) => conflict_hull_fused_impl::<BinaryHeap<HeapCandidate>, false>(&unique, simplex, None),
            (true, false) => conflict_hull_fused_impl::<BinaryHeap<HeapCandidate>, true>(&unique, simplex, None),
            (false, true) => {
                conflict_hull_fused_impl::<BinaryHeap<HeapCandidate>, false>(&unique, simplex, Some(&mut neighbors))
            }
            (true, true) => conflict_hull_fused_impl::<BinaryHeap<HeapCandidate>, true>(&unique, simplex, Some(&mut neighbors)),
        }
    } else {
        conflict_hull(&unique, simplex)
    };
    let polygons = if config.whole_face_facets {
        // Faces without a coplanar neighbour are whole facets, and the
        // construction already winds them outward.
        let (mut polygons, merged) = if neighbors.len() == faces.len() && !faces.is_empty() {
            discover_facets_neighbors(&unique, &faces, &neighbors)
        } else {
            discover_facets_split(&unique, &faces)
        };
        for key in merged {
            if let Some(perimeter) = facet_polygon(&unique, key, simplex).ok()? {
                polygons.push(perimeter);
            }
        }
        polygons
    } else {
        let mut polygons = Vec::new();
        for key in discover_facets_from_faces(&unique, &faces) {
            if let Some(perimeter) = facet_polygon(&unique, key, simplex).ok()? {
                polygons.push(perimeter);
            }
        }
        polygons
    };
    let (mesh, vertex_sources, facets, triangle_facets) =
        assemble_ranked_polygons(&unique, polygons).ok()?;
    if !solid_is_valid(&mesh) {
        return None;
    }
    mark_hull_sources(&mut disposition, &vertex_sources).ok()?;
    Some(ConvexHull3d {
        geometry: ConvexHull3dGeometry::Solid(mesh),
        vertex_sources,
        input_disposition: disposition,
        facets,
        triangle_facets,
        planar_normal: None,
    })
}

/// A third and a fourth point that span a volume with `first` and `last`,
/// chosen among the six axis-extreme points: the one farthest from the line
/// and then the one farthest from the plane, each required by the exact
/// predicate to be off the line and off the plane. `None` when the axis
/// extremes do not span a volume (the caller then scans every point). Any
/// full-dimensional simplex seeds the same hull; this one only costs one
/// pass of comparisons.
fn axis_extreme_seed(points: &[Point3], first: usize, last: usize) -> Option<(usize, usize)> {
    let mut extremes = [0_usize; 6];
    for (index, point) in points.iter().enumerate() {
        for axis in 0..3 {
            if point.coordinate[axis] < points[extremes[2 * axis]].coordinate[axis] {
                extremes[2 * axis] = index;
            }
            if point.coordinate[axis] > points[extremes[2 * axis + 1]].coordinate[axis] {
                extremes[2 * axis + 1] = index;
            }
        }
    }
    let a = points[first].coordinate;
    let b = points[last].coordinate;
    let direction = subtract3(b, a);
    let mut third = None::<(f64, usize)>;
    for &index in &extremes {
        if index == first || index == last || collinear3(a, b, points[index].coordinate) {
            continue;
        }
        let cross = cross3(direction, subtract3(points[index].coordinate, a));
        let score = dot3(cross, cross);
        if third.is_none_or(|best| score > best.0 || (score == best.0 && index < best.1)) {
            third = Some((score, index));
        }
    }
    let third = third?.1;
    let c = points[third].coordinate;
    let mut fourth = None::<(f64, usize)>;
    for &index in &extremes {
        if index == first || index == last || index == third {
            continue;
        }
        let d = points[index].coordinate;
        if orient3(a, b, c, d) == 0 {
            continue;
        }
        let score = orient3_approx(a, b, c, d).abs();
        if fourth.is_none_or(|best| score > best.0 || (score == best.0 && index < best.1)) {
            fourth = Some((score, index));
        }
    }
    Some((third, fourth?.1))
}

/// [`convex_hull_3d`] through the sorted input: the lexicographic order gives
/// the simplex seed and the canonical vertex order directly.
fn convex_hull_3d_sorted(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    prefilter_min_points: usize,
    depth_first: bool,
    sorted: SortedHull,
) -> ConvexHullResult<ConvexHull3d> {
    let (unique, disposition) = prepare_3d(points, options)?;
    match unique.len() {
        0 => {
            return degenerate_3d(ConvexHull3dGeometry::Empty, Vec::new(), disposition);
        }
        1 => {
            return degenerate_3d(
                ConvexHull3dGeometry::Point(unique[0].output()),
                vec![unique[0].source],
                disposition,
            );
        }
        _ => {}
    }

    let first = 0;
    let last = unique.len() - 1;
    let third = farthest_from_line(&unique, first, last);
    let Some(third) = third else {
        return degenerate_3d(
            ConvexHull3dGeometry::Segment([unique[first].output(), unique[last].output()]),
            vec![unique[first].source, unique[last].source],
            disposition,
        );
    };
    let fourth = farthest_from_plane(&unique, first, last, third);
    let Some(fourth) = fourth else {
        return planar_3d(unique, disposition, first, last, third);
    };
    solid_3d(
        unique,
        disposition,
        [first, last, third, fourth],
        prefilter_min_points,
        depth_first,
        sorted,
    )
}

/// Computes only the classified 3D hull geometry.
///
/// Use this lower-overhead path when source dispositions, facet polygons, and
/// triangle-to-facet provenance are not needed. Full-dimensional output remains
/// closed, outward, deterministic, and exact-predicate constructed.
pub fn convex_hull_geometry_3d(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<ConvexHull3dGeometry> {
    let source_order = (4_096..PARTITION_HULL_MIN_POINTS).contains(&points.len());
    let unique = if source_order {
        prepare_3d_source_order(points, options)?
    } else {
        prepare_3d_impl::<false>(points, options)?.0
    };
    match unique.len() {
        0 => return Ok(ConvexHull3dGeometry::Empty),
        1 => return Ok(ConvexHull3dGeometry::Point(unique[0].output())),
        _ => {}
    }

    let (first, last) = if source_order {
        lexicographic_extremes(&unique)
    } else {
        // Compaction retained the sorted endpoints.
        (0, unique.len() - 1)
    };
    let Some(third) = farthest_from_line(&unique, first, last) else {
        return Ok(ConvexHull3dGeometry::Segment([
            unique[first].output(),
            unique[last].output(),
        ]));
    };
    let Some(fourth) = farthest_from_plane(&unique, first, last, third) else {
        return planar_geometry_3d(unique, first, last, third);
    };
    solid_geometry_3d(unique, [first, last, third, fourth])
}

/// Exhaustive support-plane construction used as an alternate-path cross-check.
///
/// This deliberately shares the production exact predicates and is therefore
/// not an independent correctness oracle.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn convex_hull_3d_support_plane_cross_check(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<Mesh> {
    let (points, _) = prepare_3d(points, options)?;
    if points.len() < 4 {
        return Err(ConvexHullError::ConstructionFailed);
    }
    let first = 0;
    let last = points.len() - 1;
    let third =
        farthest_from_line(&points, first, last).ok_or(ConvexHullError::ConstructionFailed)?;
    let fourth = farthest_from_plane(&points, first, last, third)
        .ok_or(ConvexHullError::ConstructionFailed)?;
    let simplex = [first, last, third, fourth];
    let facets = discover_facets_brute_force(&points);
    let assembled = assemble_solid(&points, &facets, simplex)?;
    if !solid_is_valid(&assembled.0) {
        return Err(ConvexHullError::ConstructionFailed);
    }
    Ok(assembled.0)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn convex_hull_3d_unfiltered_cross_check(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<ConvexHull3d> {
    let (points, disposition) = prepare_3d(points, options)?;
    if points.len() < 4 {
        return Err(ConvexHullError::ConstructionFailed);
    }
    let first = 0;
    let last = points.len() - 1;
    let third =
        farthest_from_line(&points, first, last).ok_or(ConvexHullError::ConstructionFailed)?;
    let fourth = farthest_from_plane(&points, first, last, third)
        .ok_or(ConvexHullError::ConstructionFailed)?;
    finish_solid_3d::<BinaryHeap<HeapCandidate>>(points, disposition, [first, last, third, fourth])
}

fn degenerate_3d(
    geometry: ConvexHull3dGeometry,
    vertex_sources: Vec<usize>,
    mut disposition: Vec<InputPointDisposition>,
) -> ConvexHullResult<ConvexHull3d> {
    mark_hull_sources(&mut disposition, &vertex_sources)?;
    Ok(ConvexHull3d {
        geometry,
        vertex_sources,
        input_disposition: disposition,
        facets: Vec::new(),
        triangle_facets: Vec::new(),
        planar_normal: None,
    })
}

fn planar_3d(
    points: Vec<Point3>,
    mut disposition: Vec<InputPointDisposition>,
    a: usize,
    b: usize,
    c: usize,
) -> ConvexHullResult<ConvexHull3d> {
    let exact_normal = exact_plane_normal(
        points[a].coordinate,
        points[b].coordinate,
        points[c].coordinate,
    );
    let dropped = exact_normal
        .dominant_axis()
        .ok_or(ConvexHullError::ConstructionFailed)?;
    let projected = points
        .iter()
        .map(|point| project(point.coordinate, dropped))
        .collect::<Vec<_>>();
    let all = (0..points.len()).collect::<Vec<_>>();
    let mut perimeter = planar_hull(&all, &projected);
    if projected_ccw_normal_sign(dropped) < 0 {
        perimeter.reverse();
    }
    rotate_smallest_first(&mut perimeter);
    let unit_normal = exact_normal
        .canonical_unit()
        .ok_or(ConvexHullError::ConstructionFailed)?;

    let output_vertices = perimeter
        .iter()
        .map(|&index| points[index].output())
        .collect::<Vec<_>>();
    let vertex_sources = perimeter
        .iter()
        .map(|&index| points[index].source)
        .collect::<Vec<_>>();
    let triangles = fan_triangles(perimeter.len())?;
    let mesh = Mesh::new(output_vertices, triangles.clone())
        .map_err(|error| ConvexHullError::InvalidMesh(error.to_string()))?;
    mark_hull_sources(&mut disposition, &vertex_sources)?;
    let perimeter_count =
        u32::try_from(perimeter.len()).map_err(|_| ConvexHullError::TooManyPoints {
            count: perimeter.len(),
        })?;
    let facet = ConvexHullFacet {
        vertices: (0..perimeter_count).collect(),
        source_points: vertex_sources.clone(),
        triangles: 0..triangles.len(),
    };
    Ok(ConvexHull3d {
        geometry: ConvexHull3dGeometry::Planar(mesh),
        vertex_sources,
        input_disposition: disposition,
        facets: vec![facet],
        triangle_facets: vec![0; triangles.len()],
        planar_normal: Some(unit_normal),
    })
}

fn planar_geometry_3d(
    points: Vec<Point3>,
    a: usize,
    b: usize,
    c: usize,
) -> ConvexHullResult<ConvexHull3dGeometry> {
    let exact_normal = exact_plane_normal(
        points[a].coordinate,
        points[b].coordinate,
        points[c].coordinate,
    );
    let dropped = exact_normal
        .dominant_axis()
        .ok_or(ConvexHullError::ConstructionFailed)?;
    let projected = points
        .iter()
        .map(|point| project(point.coordinate, dropped))
        .collect::<Vec<_>>();
    let all = (0..points.len()).collect::<Vec<_>>();
    let mut perimeter = planar_hull(&all, &projected);
    if projected_ccw_normal_sign(dropped) < 0 {
        perimeter.reverse();
    }
    rotate_smallest_first(&mut perimeter);
    let vertices = perimeter
        .iter()
        .map(|&index| points[index].output())
        .collect::<Vec<_>>();
    let triangles = fan_triangles(perimeter.len())?;
    let mesh = Mesh::new(vertices, triangles)
        .map_err(|error| ConvexHullError::InvalidMesh(error.to_string()))?;
    Ok(ConvexHull3dGeometry::Planar(mesh))
}

#[derive(Clone, Copy, Debug)]
struct Face([usize; 3]);

fn solid_3d(
    points: Vec<Point3>,
    disposition: Vec<InputPointDisposition>,
    simplex: [usize; 4],
    prefilter_min_points: usize,
    depth_first: bool,
    sorted: SortedHull,
) -> ConvexHullResult<ConvexHull3d> {
    if points.len() >= sorted.partition_min_points && rayon::current_num_threads() > 1 {
        // Partition hulls already remove interior points exactly. Skip the
        // additional global coarse scan before this reduction.
        let (points, simplex) =
            prefilter_partition_hulls_with(points, simplex, sorted.fused_partitions);
        // The union of partition hulls is concentrated near the final boundary.
        // Depth-first scheduling saves global queue work here; retain the heap
        // on unreduced clouds, where its order avoids excess intermediate faces.
        finish_solid_3d_with::<Vec<HeapCandidate>>(points, disposition, simplex, sorted)
    } else {
        let (points, simplex) = prefilter_solid_points_min(points, simplex, prefilter_min_points);
        if depth_first {
            finish_solid_3d_with::<Vec<HeapCandidate>>(points, disposition, simplex, sorted)
        } else {
            finish_solid_3d_with::<BinaryHeap<HeapCandidate>>(points, disposition, simplex, sorted)
        }
    }
}

fn solid_geometry_3d(
    points: Vec<Point3>,
    simplex: [usize; 4],
) -> ConvexHullResult<ConvexHull3dGeometry> {
    let (points, simplex, partitioned) =
        if points.len() >= PARTITION_HULL_MIN_POINTS && rayon::current_num_threads() > 1 {
            let (points, simplex) = geometry_partition_hulls(points, simplex);
            (points, simplex, true)
        } else {
            let (points, simplex) = prefilter_solid_points(points, simplex);
            (points, simplex, false)
        };
    let faces = if partitioned {
        let slots = conflict_hull_slots::<true, false, true, Vec<HeapCandidate>>(&points, simplex);
        active_faces::<true>(slots)
    } else {
        conflict_hull(&points, simplex)
    };
    let mesh = mesh_from_hull_faces(&points, &faces)?;
    Ok(ConvexHull3dGeometry::Solid(mesh))
}

/// Preserve the geometry API's exact 16 interleaved subsequences and simplex.
/// The source field of each temporary copy is free to carry its global rank:
/// the conflict hull only uses coordinates and local indices. Only membership
/// is observed here, so local faces need no extraction or birth-order sort.
fn geometry_partition_hulls(
    points: Vec<Point3>,
    simplex: [usize; 4],
) -> (Vec<Point3>, [usize; 4]) {
    const PARTITIONS: usize = 16;
    let survivors = (0..PARTITIONS)
        .into_par_iter()
        .map(|part| {
            let local_point = |index: usize| Point3 {
                coordinate: points[index].coordinate,
                source: index,
            };
            let mut local = Vec::with_capacity(points.len().div_ceil(PARTITIONS) + 4);
            local.extend(simplex.map(local_point));
            for index in (part..points.len()).step_by(PARTITIONS) {
                if !simplex.contains(&index) {
                    local.push(local_point(index));
                }
            }
            let slots = conflict_hull_slots::<true, false, true, BinaryHeap<HeapCandidate>>(
                &local,
                [0, 1, 2, 3],
            );
            let mut used = vec![false; local.len()];
            for face in slots.iter().filter(|face| face.active) {
                for index in face.triangle {
                    used[index] = true;
                }
            }
            used.into_iter()
                .enumerate()
                .filter_map(|(index, keep)| keep.then(|| local[index].source))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let mut keep = vec![false; points.len()];
    for index in survivors.into_iter().flatten().chain(simplex) {
        keep[index] = true;
    }
    // Only four remapped indices are ever read. Compact in global rank order,
    // without initializing a second point-count-sized array of usize values.
    let mut remapped = [usize::MAX; 4];
    let mut filtered = Vec::new();
    for (index, kept) in keep.into_iter().enumerate() {
        if kept {
            if let Some(slot) = simplex.iter().position(|&v| v == index) {
                remapped[slot] = filtered.len();
            }
            filtered.push(points[index]);
        }
    }
    debug_assert!(!remapped.contains(&usize::MAX));
    (filtered, remapped)
}

#[cfg(test)]
fn prefilter_partition_hulls(
    points: Vec<Point3>,
    simplex: [usize; 4],
) -> (Vec<Point3>, [usize; 4]) {
    prefilter_partition_hulls_with(points, simplex, false)
}

/// `prefilter_partition_hulls`; with `fused` the partition hulls are built
/// by [`conflict_hull_fused`]. Either way every vertex of a partition's hull
/// survives, which is all the reduction needs.
fn prefilter_partition_hulls_with(
    points: Vec<Point3>,
    simplex: [usize; 4],
    fused: bool,
) -> (Vec<Point3>, [usize; 4]) {
    // Hull(union(inputs)) equals Hull(union(partition hulls)). The same
    // full-dimensional seed makes even locally planar partitions volumetric.
    // Fixed interleaving distributes sorted points across workers without
    // making output depend on the worker count or scheduling.
    const PARTITIONS: usize = 16;
    let survivors = (0..PARTITIONS)
        .into_par_iter()
        .map(|partition| {
            let mut indices = Vec::with_capacity(points.len().div_ceil(PARTITIONS) + 4);
            indices.extend(simplex);
            indices.extend(
                (partition..points.len())
                    .step_by(PARTITIONS)
                    .filter(|index| !simplex.contains(index)),
            );
            let local = indices
                .iter()
                .map(|&index| points[index])
                .collect::<Vec<_>>();
            let faces = if fused {
                conflict_hull_fused::<BinaryHeap<HeapCandidate>>(&local, [0, 1, 2, 3])
            } else {
                conflict_hull(&local, [0, 1, 2, 3])
            };
            let mut used = vec![false; local.len()];
            for face in faces {
                for index in face.0 {
                    used[index] = true;
                }
            }
            used.into_iter()
                .enumerate()
                .filter_map(|(index, used)| used.then_some(indices[index]))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut keep = vec![false; points.len()];
    for index in survivors.into_iter().flatten().chain(simplex) {
        keep[index] = true;
    }
    let mut remap = vec![usize::MAX; points.len()];
    let mut filtered = Vec::new();
    for (index, point) in points.into_iter().enumerate() {
        if keep[index] {
            remap[index] = filtered.len();
            filtered.push(point);
        }
    }
    (filtered, simplex.map(|index| remap[index]))
}

/// `prefilter_partition_hulls` for the source-order path: `partitions`
/// interleaved parts, each reduced by its fused hull. Any partition is
/// valid: the hull of the union is the hull of the parts' hull vertices.
fn prefilter_partition_hulls_fused(
    points: Vec<Point3>,
    simplex: [usize; 4],
    partitions: usize,
    static_filter: bool,
) -> (Vec<Point3>, [usize; 4]) {
    let survivors = (0..partitions)
        .into_par_iter()
        .map(|partition| {
            let mut indices = Vec::with_capacity(points.len().div_ceil(partitions) + 4);
            indices.extend(simplex);
            indices.extend(
                (partition..points.len())
                    .step_by(partitions)
                    .filter(|index| !simplex.contains(index)),
            );
            let local = indices
                .iter()
                .map(|&index| points[index])
                .collect::<Vec<_>>();
            let faces = if static_filter {
                conflict_hull_fused_impl::<BinaryHeap<HeapCandidate>, true>(&local, [0, 1, 2, 3], None)
            } else {
                conflict_hull_fused_impl::<BinaryHeap<HeapCandidate>, false>(&local, [0, 1, 2, 3], None)
            };
            let mut used = vec![false; local.len()];
            for face in faces {
                for index in face.0 {
                    used[index] = true;
                }
            }
            used.into_iter()
                .enumerate()
                .filter_map(|(index, used)| used.then_some(indices[index]))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut keep = vec![false; points.len()];
    for index in survivors.into_iter().flatten().chain(simplex) {
        keep[index] = true;
    }
    let mut remap = vec![usize::MAX; points.len()];
    let mut filtered = Vec::new();
    for (index, point) in points.into_iter().enumerate() {
        if keep[index] {
            remap[index] = filtered.len();
            filtered.push(point);
        }
    }
    (filtered, simplex.map(|index| remap[index]))
}

#[cfg(test)]
fn finish_solid_3d<Q: HullCandidateQueue>(
    points: Vec<Point3>,
    disposition: Vec<InputPointDisposition>,
    simplex: [usize; 4],
) -> ConvexHullResult<ConvexHull3d> {
    finish_solid_3d_with::<Q>(points, disposition, simplex, SortedHull::REFERENCE)
}

/// [`finish_solid_3d`] with the construction switches of `sorted`.
fn finish_solid_3d_with<Q: HullCandidateQueue>(
    points: Vec<Point3>,
    disposition: Vec<InputPointDisposition>,
    simplex: [usize; 4],
    sorted: SortedHull,
) -> ConvexHullResult<ConvexHull3d> {
    let faces = if sorted.fused_construction {
        conflict_hull_fused::<Q>(&points, simplex)
    } else {
        conflict_hull_scheduled::<true, false, Q>(&points, simplex)
    };

    let mut assembled = if sorted.whole_face_facets {
        // Faces without a coplanar neighbour are whole facets, and the
        // construction already winds them outward.
        let (mut polygons, merged) = discover_facets_split(&points, &faces);
        for polygon in &mut polygons {
            rotate_smallest_first(polygon);
        }
        for key in merged {
            if let Some(perimeter) = facet_polygon(&points, key, simplex)? {
                polygons.push(perimeter);
            }
        }
        assemble_polygons(&points, polygons)?
    } else {
        let facet_keys = discover_facets_from_faces(&points, &faces);
        assemble_solid_owned(&points, facet_keys, simplex)?
    };
    let mut valid = solid_is_valid(&assembled.0);
    if !valid {
        let facet_keys = discover_facets_brute_force(&points);
        assembled = assemble_solid_owned(&points, facet_keys, simplex)?;
        valid = solid_is_valid(&assembled.0);
    }
    if !valid {
        return Err(ConvexHullError::ConstructionFailed);
    }

    let (mesh, vertex_sources, facets, triangle_facets) = assembled;
    let mut disposition = disposition;
    mark_hull_sources(&mut disposition, &vertex_sources)?;
    Ok(ConvexHull3d {
        geometry: ConvexHull3dGeometry::Solid(mesh),
        vertex_sources,
        input_disposition: disposition,
        facets,
        triangle_facets,
        planar_normal: None,
    })
}

fn prefilter_solid_points(points: Vec<Point3>, simplex: [usize; 4]) -> (Vec<Point3>, [usize; 4]) {
    prefilter_solid_points_min(points, simplex, SOLID_PREFILTER_MIN_POINTS)
}

fn prefilter_solid_points_min(
    points: Vec<Point3>,
    simplex: [usize; 4],
    min_points: usize,
) -> (Vec<Point3>, [usize; 4]) {
    if points.len() < min_points {
        return (points, simplex);
    }

    let mut selected = simplex.into_iter().collect::<BTreeSet<_>>();
    let directions = (-1_i8..=1)
        .flat_map(|x| {
            (-1_i8..=1).flat_map(move |y| {
                (-1_i8..=1)
                    .filter(move |&z| x != 0 || y != 0 || z != 0)
                    .map(move |z| [f64::from(x), f64::from(y), f64::from(z)])
            })
        })
        .collect::<Vec<_>>();
    const EXTREME_CHUNK: usize = 16_384;
    let extremes = points
        .par_chunks(EXTREME_CHUNK)
        .enumerate()
        .map(|(chunk, chunk_points)| {
            let start = chunk * EXTREME_CHUNK;
            let mut local = vec![(f64::NEG_INFINITY, usize::MAX); directions.len()];
            for (offset, point) in chunk_points.iter().enumerate() {
                let point_index = start + offset;
                for (direction, best) in directions.iter().zip(&mut local) {
                    let value = dot3(point.coordinate, *direction);
                    if value.total_cmp(&best.0).is_gt()
                        || (value.to_bits() == best.0.to_bits() && point_index < best.1)
                    {
                        *best = (value, point_index);
                    }
                }
            }
            local
        })
        .reduce(
            || vec![(f64::NEG_INFINITY, usize::MAX); directions.len()],
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    if right.0.total_cmp(&left.0).is_gt()
                        || (right.0.to_bits() == left.0.to_bits() && right.1 < left.1)
                    {
                        *left = right;
                    }
                }
                left
            },
        );
    for (_, extreme) in extremes {
        selected.insert(extreme);
    }

    let selected = selected.into_iter().collect::<Vec<_>>();
    let mut selected_position = vec![usize::MAX; points.len()];
    for (position, &index) in selected.iter().enumerate() {
        selected_position[index] = position;
    }
    let seed_points = selected
        .iter()
        .map(|&index| points[index])
        .collect::<Vec<_>>();
    let seed_simplex = simplex.map(|index| selected_position[index]);
    let seed_faces = conflict_hull(&seed_points, seed_simplex);
    let support_faces = seed_faces
        .into_iter()
        .map(|face| face.0.map(|index| selected[index]))
        .collect::<Vec<_>>();
    let selected_mask = selected_position
        .iter()
        .map(|&position| position != usize::MAX)
        .collect::<Vec<_>>();
    let keep = (0..points.len())
        .into_par_iter()
        .map(|point| {
            selected_mask[point]
                || support_faces
                    .iter()
                    .any(|face| orient3_points(&points, *face, point) >= 0)
        })
        .collect::<Vec<_>>();

    let mut remap = vec![usize::MAX; points.len()];
    let mut filtered = Vec::with_capacity(keep.iter().filter(|&&keep| keep).count());
    for (index, point) in points.into_iter().enumerate() {
        if keep[index] {
            remap[index] = filtered.len();
            filtered.push(point);
        }
    }
    let filtered_simplex = simplex.map(|index| remap[index]);
    debug_assert!(filtered_simplex.iter().all(|&index| index != usize::MAX));
    (filtered, filtered_simplex)
}

struct ConflictFace {
    triangle: [usize; 3],
    orientation: FaceOrientationFilter,
    outside: Vec<usize>,
    neighbors: [Option<usize>; 3],
    active: bool,
    // Logical append order, independent of the recyclable storage slot.
    birth_id: usize,
}

#[derive(Clone, Copy)]
struct FaceOrientationFilter {
    // These are the fixed-face terms of the filtered orientation expression.
    // Even f32-promoted edge differences can round at mixed scales; the
    // conservative orient3 bound covers subtraction and product rounding.
    // Uncertain signs still use the original coordinates in the full expansion
    // fallback in `orient3_conflict_face`.
    normal: [f64; 3],
    permanent: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct HeapCandidate {
    distance: f64,
    point: usize,
    face: usize,
    birth_id: usize,
}

trait HullCandidateQueue: Default {
    fn enqueue(&mut self, candidate: HeapCandidate);
    fn dequeue(&mut self) -> Option<HeapCandidate>;
}

impl HullCandidateQueue for BinaryHeap<HeapCandidate> {
    fn enqueue(&mut self, candidate: HeapCandidate) {
        self.push(candidate);
    }

    fn dequeue(&mut self) -> Option<HeapCandidate> {
        self.pop()
    }
}

impl HullCandidateQueue for Vec<HeapCandidate> {
    fn enqueue(&mut self, candidate: HeapCandidate) {
        self.push(candidate);
    }

    fn dequeue(&mut self) -> Option<HeapCandidate> {
        // Each entry still owns its face's farthest strictly outside point.
        // Global priority is not needed for completeness: every accepted entry
        // expands the exact hull, and stale incarnations are rejected below.
        self.pop()
    }
}

#[derive(Clone, Copy, Debug)]
struct NewFaceLink {
    face: usize,
    horizon: (usize, usize),
    removed_neighbor: usize,
    retained_neighbor: Option<usize>,
}

#[derive(Clone, Copy)]
struct PendingFaceEdge {
    key: (usize, usize),
    face: usize,
    slot: usize,
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits()
            && self.point == other.point
            && self.face == other.face
            && self.birth_id == other.birth_id
    }
}

impl Eq for HeapCandidate {}

impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| other.point.cmp(&self.point))
            .then_with(|| other.birth_id.cmp(&self.birth_id))
            .then_with(|| other.face.cmp(&self.face))
    }
}

fn conflict_hull(points: &[Point3], simplex: [usize; 4]) -> Vec<Face> {
    conflict_hull_scheduled::<true, false, BinaryHeap<HeapCandidate>>(points, simplex)
}

#[cfg(test)]
fn conflict_hull_impl<const RECYCLE: bool, const AUDIT: bool>(
    points: &[Point3],
    simplex: [usize; 4],
) -> Vec<Face> {
    conflict_hull_scheduled::<RECYCLE, AUDIT, BinaryHeap<HeapCandidate>>(points, simplex)
}

fn conflict_hull_scheduled<const RECYCLE: bool, const AUDIT: bool, Q: HullCandidateQueue>(
    points: &[Point3],
    simplex: [usize; 4],
) -> Vec<Face> {
    let faces = conflict_hull_slots::<RECYCLE, AUDIT, false, Q>(points, simplex);
    active_faces::<RECYCLE>(faces)
}

fn active_faces<const RECYCLE: bool>(faces: Vec<ConflictFace>) -> Vec<Face> {
    let mut result = faces
        .into_iter()
        .filter(|face| face.active)
        .map(|face| (face.birth_id, Face(face.triangle)))
        .collect::<Vec<_>>();
    if RECYCLE {
        result.sort_unstable_by_key(|entry| entry.0);
    }
    result.into_iter().map(|entry| entry.1).collect()
}

fn conflict_hull_slots<
    const RECYCLE: bool,
    const AUDIT: bool,
    const GEOMETRY: bool,
    Q: HullCandidateQueue,
>(
    points: &[Point3],
    simplex: [usize; 4],
) -> Vec<ConflictFace> {
    let mut faces = initial_tetrahedron(points, simplex)
        .into_iter()
        .enumerate()
        .map(|(birth_id, face)| {
            let mut face = conflict_face(points, face.0);
            face.birth_id = birth_id;
            face
        })
        .collect::<Vec<_>>();
    let mut next_birth_id = faces.len();
    let mut free_faces = Vec::<usize>::new();
    #[cfg(test)]
    let mut recycled_count = 0;
    let active = (0..faces.len()).collect::<Vec<_>>();
    link_initial_faces(&mut faces, &active);
    let mut heap = Q::default();
    let mut frontier = Vec::new();
    if GEOMETRY {
        start_frontier(&mut frontier, &faces, active.iter().copied());
        for point in 0..points.len() {
            if !simplex.contains(&point) {
                assign_ordered_point(points, &mut faces, &mut frontier, point);
            }
        }
        enqueue_frontier(&frontier, &mut heap);
    } else {
        let simplex_set = simplex.into_iter().collect::<BTreeSet<_>>();
        for point in 0..points.len() {
            if !simplex_set.contains(&point) {
                assign_outside_point(points, &mut faces, &active, point);
            }
        }
        for &face in &active {
            refresh_farthest(points, &mut faces, face, &mut heap);
        }
    }
    let mut visited_epoch = vec![0_usize; faces.len()];
    let mut visible_epoch = vec![0_usize; faces.len()];
    let mut epoch = 0_usize;
    let mut visible = Vec::new();
    let mut visibility_stack = Vec::new();
    let mut horizon = Vec::<((usize, usize), usize, usize, usize, Option<usize>)>::new();
    let mut reassigned = Vec::new();
    let mut new_faces = Vec::new();
    let mut new_face_ids = Vec::new();
    let mut edge_owners = Vec::new();

    while let Some((point, owner)) = pop_farthest(&mut heap, &faces) {
        epoch += 1;
        visible_region(
            points,
            &faces,
            owner,
            point,
            epoch,
            &mut visited_epoch,
            &mut visible_epoch,
            &mut visible,
            &mut visibility_stack,
        );
        debug_assert!(visible_epoch[owner] == epoch);

        horizon.clear();
        reassigned.clear();
        let mut outside_count = 0;
        for &face_index in &visible {
            let face = &faces[face_index];
            if GEOMETRY {
                outside_count += face.outside.len();
            } else {
                reassigned.extend(
                    face.outside
                        .iter()
                        .copied()
                        .filter(|&candidate| candidate != point),
                );
            }
            for edge_slot in 0..3 {
                let neighbor = face.neighbors[edge_slot];
                if neighbor.is_some_and(|neighbor| visible_epoch[neighbor] == epoch) {
                    continue;
                }
                let (from, to) = face_edge(face.triangle, edge_slot);
                horizon.push((ordered_edge(from, to), from, to, face_index, neighbor));
            }
        }
        horizon.sort_unstable_by_key(|entry| entry.0);

        for &face in &visible {
            faces[face].active = false;
            if !GEOMETRY || outside_count <= 1 {
                faces[face].outside.clear();
            }
        }

        new_faces.clear();
        new_faces.reserve(horizon.len());
        for &(_, from, to, removed_neighbor, retained_neighbor) in &horizon {
            // The eye is strictly outside every removed face, so it cannot
            // lie on that face's horizon edge. Its replacement triangle is
            // non-collinear and inherits the removed face's edge direction,
            // opposite to the retained neighbor. Exact visibility supplies
            // both facts; no second orientation decision is needed here.
            let triangle = [from, to, point];
            debug_assert!(!collinear3(
                points[from].coordinate,
                points[to].coordinate,
                points[point].coordinate
            ));
            debug_assert!(simplex_side(points, triangle, simplex) < 0);
            let mut replacement = conflict_face(points, triangle);
            replacement.birth_id = next_birth_id;
            next_birth_id += 1;
            let face = if RECYCLE && let Some(slot) = free_faces.pop() {
                debug_assert!(!faces[slot].active);
                debug_assert!(faces[slot].outside.is_empty());
                // Only slots retired in earlier insertions are reusable:
                // retained neighbors still refer to this insertion's removed
                // slots until link_new_faces has finished rewiring them.
                #[cfg(test)]
                if AUDIT {
                    assert!(!visible.contains(&slot));
                    recycled_count += 1;
                }
                std::mem::swap(&mut replacement.outside, &mut faces[slot].outside);
                faces[slot] = replacement;
                visited_epoch[slot] = 0;
                visible_epoch[slot] = 0;
                slot
            } else {
                let slot = faces.len();
                faces.push(replacement);
                slot
            };
            new_faces.push(NewFaceLink {
                face,
                horizon: ordered_edge(from, to),
                removed_neighbor,
                retained_neighbor,
            });
        }
        if !GEOMETRY || !link_short_horizon(&mut faces, &new_faces) {
            link_new_faces(&mut faces, &new_faces, &mut edge_owners);
        }
        if RECYCLE {
            free_faces.extend_from_slice(&visible);
        }
        #[cfg(test)]
        if AUDIT {
            audit_conflict_neighbors(&faces);
        }
        if GEOMETRY {
            // All owners are disjoint and the eye belongs to one of them.
            // Newly retired slots cannot be reused until the next insertion.
            if outside_count > 1 {
                start_frontier(&mut frontier, &faces, new_faces.iter().map(|link| link.face));
                for &retired in &visible {
                    let mut outside = std::mem::take(&mut faces[retired].outside);
                    for &candidate in &outside {
                        if candidate != point {
                            assign_ordered_point(points, &mut faces, &mut frontier, candidate);
                        }
                    }
                    outside.clear();
                    faces[retired].outside = outside;
                }
                enqueue_frontier(&frontier, &mut heap);
            }
        } else {
            new_face_ids.clear();
            new_face_ids.extend(new_faces.iter().map(|entry| entry.face));
            // Each outside point has exactly one owner; collecting removed faces
            // cannot duplicate it. Farthest-point ties are resolved by point ID,
            // independently of this visitation order.
            for &candidate in &reassigned {
                assign_outside_point(points, &mut faces, &new_face_ids, candidate);
            }
            for &face in &new_face_ids {
                refresh_farthest(points, &mut faces, face, &mut heap);
            }
        }
    }

    #[cfg(test)]
    if AUDIT && RECYCLE {
        assert!(
            recycled_count > 0,
            "the regression must exercise slot reuse"
        );
    }
    faces
}

/// A scheduled hull must rank the eye using the original determinant around
/// the candidate, even when the alternative fixed-face filter proves its sign.
/// Mixing those two expressions can change a near tie and hence triangle IDs.
fn assign_ordered_point(
    points: &[Point3],
    faces: &mut [ConflictFace],
    frontier: &mut [HeapCandidate],
    point: usize,
) {
    for best in frontier {
        let face = &mut faces[best.face];
        if orient3_conflict_face(points, face, point) <= 0 {
            continue;
        }
        face.outside.push(point);
        let [a, b, c] = face.triangle;
        let distance = orient3_approx(
            points[a].coordinate,
            points[b].coordinate,
            points[c].coordinate,
            points[point].coordinate,
        )
        .abs();
        if distance > best.distance || (distance == best.distance && point < best.point) {
            best.distance = distance;
            best.point = point;
        }
        return;
    }
}

fn start_frontier(
    frontier: &mut Vec<HeapCandidate>,
    faces: &[ConflictFace],
    indices: impl Iterator<Item = usize>,
) {
    frontier.clear();
    frontier.extend(indices.map(|face| HeapCandidate {
        distance: f64::NEG_INFINITY,
        point: usize::MAX,
        face,
        birth_id: faces[face].birth_id,
    }));
}

fn enqueue_frontier<Q: HullCandidateQueue>(frontier: &[HeapCandidate], queue: &mut Q) {
    for &candidate in frontier {
        if candidate.point != usize::MAX {
            queue.enqueue(candidate);
        }
    }
}

/// All replacements are [from, to, eye]. Their first edge borders the
/// retained face. Match each to -> eye edge to the next eye -> from edge
/// by vertex ID. Check the bijection before touching any adjacency, leaving
/// wide or ambiguous horizons to the general matcher.
fn link_short_horizon(faces: &mut [ConflictFace], links: &[NewFaceLink]) -> bool {
    const LIMIT: usize = 12;
    if links.len() > LIMIT {
        return false;
    }
    let mut from = [usize::MAX; LIMIT];
    for (i, link) in links.iter().enumerate() {
        if link.retained_neighbor.is_none() {
            return false;
        }
        from[i] = faces[link.face].triangle[0];
    }
    let mut next = [0; LIMIT];
    let mut used = 0_u16;
    for (i, link) in links.iter().enumerate() {
        let to = faces[link.face].triangle[1];
        let Some(j) = from[..links.len()].iter().position(|&v| v == to) else {
            return false;
        };
        if used & (1 << j) != 0 {
            return false;
        }
        used |= 1 << j;
        next[i] = links[j].face;
    }
    for (i, link) in links.iter().enumerate() {
        let retained = link.retained_neighbor.unwrap();
        let slot = faces[retained]
            .neighbors
            .iter()
            .position(|&neighbor| neighbor == Some(link.removed_neighbor))
            .expect("the retained face borders the removed visible face");
        faces[retained].neighbors[slot] = Some(link.face);
        faces[link.face].neighbors[0] = Some(retained);
        faces[link.face].neighbors[1] = Some(next[i]);
        faces[next[i]].neighbors[2] = Some(link.face);
    }
    true
}

/// [`conflict_hull_scheduled`] (slot recycling, candidate queue `Q`) that
/// keeps each face's farthest outside point up to date while points are
/// assigned, so no face list is scanned a second time. The score is the
/// filtered determinant of the assignment test, the rescan's score up
/// to rounding; near ties can therefore pick another eye point, which changes
/// the order of the construction but never the hull: every eye is strictly
/// outside its face by the exact test.
fn conflict_hull_fused<Q: HullCandidateQueue>(
    points: &[Point3],
    simplex: [usize; 4],
) -> Vec<Face> {
    conflict_hull_fused_impl::<Q, false>(points, simplex, None)
}

/// [`conflict_hull_fused`]. With `STATIC`, each face also carries the bound
/// of the filtered orientation test at the largest difference the input's
/// extent allows, so one dot product decides most assignment tests (the
/// rest take the usual filter). With `neighbors`, the adjacency of the
/// returned faces (index of the face across edge `k`, `k + 1`) is stored
/// there.
fn conflict_hull_fused_impl<Q: HullCandidateQueue, const STATIC: bool>(
    points: &[Point3],
    simplex: [usize; 4],
    neighbors: Option<&mut Vec<[usize; 3]>>,
) -> Vec<Face> {
    // Per axis, an upper bound of every computed coordinate difference:
    // rounding is monotone, so |fl(d - a)| <= fl(max - min).
    let extent = if STATIC {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for point in points {
            for axis in 0..3 {
                low[axis] = low[axis].min(point.coordinate[axis]);
                high[axis] = high[axis].max(point.coordinate[axis]);
            }
        }
        [0, 1, 2].map(|axis| high[axis] - low[axis])
    } else {
        [0.0; 3]
    };
    // The filter's bound at that extent, with room for the rounding of the
    // dot product itself.
    let static_bound = |face: &ConflictFace| {
        7.771_561_172_376_103e-16 * (1.0 + 1.0e-12) * dot3(face.orientation.permanent, extent)
    };
    const NONE: (f64, usize) = (f64::NEG_INFINITY, usize::MAX);
    let mut faces = initial_tetrahedron(points, simplex)
        .into_iter()
        .enumerate()
        .map(|(birth_id, face)| {
            let mut face = conflict_face(points, face.0);
            face.birth_id = birth_id;
            face
        })
        .collect::<Vec<_>>();
    let mut next_birth_id = faces.len();
    let mut free_faces = Vec::<usize>::new();
    let active = (0..faces.len()).collect::<Vec<_>>();
    link_initial_faces(&mut faces, &active);
    // Per face slot: the largest score of its outside points and that point.
    let mut farthest = vec![NONE; faces.len()];
    let mut bounds = if STATIC {
        faces.iter().map(static_bound).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    for point in 0..points.len() {
        if !simplex.contains(&point) {
            assign_outside_point_scored::<STATIC>(
                points,
                &mut faces,
                &mut farthest,
                &bounds,
                &active,
                point,
            );
        }
    }
    let mut heap = Q::default();
    for &face in &active {
        enqueue_farthest(&faces, &farthest, face, &mut heap);
    }
    let mut visited_epoch = vec![0_usize; faces.len()];
    let mut visible_epoch = vec![0_usize; faces.len()];
    let mut epoch = 0_usize;
    let mut visible = Vec::new();
    let mut visibility_stack = Vec::new();
    let mut horizon = Vec::<((usize, usize), usize, usize, usize, Option<usize>)>::new();
    let mut reassigned = Vec::new();
    let mut new_faces = Vec::new();
    let mut new_face_ids = Vec::new();
    let mut edge_owners = Vec::new();

    while let Some((point, owner)) = pop_farthest(&mut heap, &faces) {
        epoch += 1;
        visible_region(
            points,
            &faces,
            owner,
            point,
            epoch,
            &mut visited_epoch,
            &mut visible_epoch,
            &mut visible,
            &mut visibility_stack,
        );
        debug_assert!(visible_epoch[owner] == epoch);

        horizon.clear();
        reassigned.clear();
        for &face_index in &visible {
            let face = &faces[face_index];
            reassigned.extend(
                face.outside
                    .iter()
                    .copied()
                    .filter(|&candidate| candidate != point),
            );
            for edge_slot in 0..3 {
                let neighbor = face.neighbors[edge_slot];
                if neighbor.is_some_and(|neighbor| visible_epoch[neighbor] == epoch) {
                    continue;
                }
                let (from, to) = face_edge(face.triangle, edge_slot);
                horizon.push((ordered_edge(from, to), from, to, face_index, neighbor));
            }
        }
        horizon.sort_unstable_by_key(|entry| entry.0);

        for &face in &visible {
            faces[face].active = false;
            faces[face].outside.clear();
        }

        new_faces.clear();
        new_faces.reserve(horizon.len());
        for &(_, from, to, removed_neighbor, retained_neighbor) in &horizon {
            // As in `conflict_hull_scheduled`: the eye is strictly outside
            // every removed face, so the replacement is non-collinear and
            // inherits the removed face's edge direction.
            let mut replacement = conflict_face(points, [from, to, point]);
            replacement.birth_id = next_birth_id;
            next_birth_id += 1;
            let bound = if STATIC { static_bound(&replacement) } else { 0.0 };
            let face = if let Some(slot) = free_faces.pop() {
                debug_assert!(!faces[slot].active);
                debug_assert!(faces[slot].outside.is_empty());
                std::mem::swap(&mut replacement.outside, &mut faces[slot].outside);
                faces[slot] = replacement;
                visited_epoch[slot] = 0;
                visible_epoch[slot] = 0;
                farthest[slot] = NONE;
                if STATIC {
                    bounds[slot] = bound;
                }
                slot
            } else {
                let slot = faces.len();
                faces.push(replacement);
                farthest.push(NONE);
                if STATIC {
                    bounds.push(bound);
                }
                slot
            };
            new_faces.push(NewFaceLink {
                face,
                horizon: ordered_edge(from, to),
                removed_neighbor,
                retained_neighbor,
            });
        }
        link_new_faces(&mut faces, &new_faces, &mut edge_owners);
        free_faces.extend_from_slice(&visible);
        new_face_ids.clear();
        new_face_ids.extend(new_faces.iter().map(|entry| entry.face));
        for &candidate in &reassigned {
            assign_outside_point_scored::<STATIC>(
                points,
                &mut faces,
                &mut farthest,
                &bounds,
                &new_face_ids,
                candidate,
            );
        }
        for &face in &new_face_ids {
            enqueue_farthest(&faces, &farthest, face, &mut heap);
        }
    }

    let mut result = faces
        .iter()
        .enumerate()
        .filter(|(_, face)| face.active)
        .map(|(slot, face)| (face.birth_id, slot))
        .collect::<Vec<_>>();
    result.sort_unstable_by_key(|entry| entry.0);
    if let Some(neighbors) = neighbors {
        let mut position = vec![usize::MAX; faces.len()];
        for (index, &(_, slot)) in result.iter().enumerate() {
            position[slot] = index;
        }
        neighbors.clear();
        neighbors.extend(result.iter().map(|&(_, slot)| {
            faces[slot]
                .neighbors
                .map(|neighbor| neighbor.map_or(usize::MAX, |neighbor| position[neighbor]))
        }));
    }
    result
        .into_iter()
        .map(|(_, slot)| Face(faces[slot].triangle))
        .collect()
}

/// [`assign_outside_point`] that also records the point as its new face's
/// farthest when its score is the largest so far (ties go to the smaller
/// point index).
fn assign_outside_point_scored<const STATIC: bool>(
    points: &[Point3],
    faces: &mut [ConflictFace],
    farthest: &mut [(f64, usize)],
    bounds: &[f64],
    candidates: &[usize],
    point: usize,
) {
    for &face_index in candidates {
        let face = &faces[face_index];
        let a = points[face.triangle[0]].coordinate;
        let d = points[point].coordinate;
        let ad = subtract3(d, a);
        let determinant = dot3(face.orientation.normal, ad);
        if STATIC {
            let bound = bounds[face_index];
            if determinant < -bound {
                continue;
            }
            if determinant > bound {
                faces[face_index].outside.push(point);
                let best = &mut farthest[face_index];
                if determinant > best.0 || (determinant == best.0 && point < best.1) {
                    *best = (determinant, point);
                }
                return;
            }
        }
        let permanent = dot3(face.orientation.permanent, ad.map(f64::abs));
        let error_bound = 7.771_561_172_376_103e-16 * permanent;
        let outside = if determinant.abs() > error_bound {
            determinant > 0.0
        } else {
            orient3(
                a,
                points[face.triangle[1]].coordinate,
                points[face.triangle[2]].coordinate,
                d,
            ) > 0
        };
        if !outside {
            continue;
        }
        faces[face_index].outside.push(point);
        // An undecided determinant can be zero or negative although the
        // exact sign is positive; any score keeps the point a valid eye.
        let score = determinant.max(0.0);
        let best = &mut farthest[face_index];
        if score > best.0 || (score == best.0 && point < best.1) {
            *best = (score, point);
        }
        return;
    }
}

/// Queues `face` with its recorded farthest outside point, if it has one.
fn enqueue_farthest<Q: HullCandidateQueue>(
    faces: &[ConflictFace],
    farthest: &[(f64, usize)],
    face: usize,
    heap: &mut Q,
) {
    let (distance, point) = farthest[face];
    if point != usize::MAX {
        heap.enqueue(HeapCandidate {
            distance,
            point,
            face,
            birth_id: faces[face].birth_id,
        });
    }
}

#[cfg(test)]
fn audit_conflict_neighbors(faces: &[ConflictFace]) {
    for (index, face) in faces.iter().enumerate().filter(|(_, face)| face.active) {
        for slot in 0..3 {
            let neighbor = face.neighbors[slot].expect("every active face has three neighbors");
            assert!(faces[neighbor].active);
            let edge = face_edge(face.triangle, slot);
            let reverse = (0..3)
                .find(|&other| face_edge(faces[neighbor].triangle, other) == (edge.1, edge.0))
                .expect("neighbors share a reversed directed edge");
            assert_eq!(faces[neighbor].neighbors[reverse], Some(index));
        }
    }
}

fn face_edge(triangle: [usize; 3], slot: usize) -> (usize, usize) {
    (triangle[slot], triangle[(slot + 1) % 3])
}

fn link_initial_faces(faces: &mut [ConflictFace], active: &[usize]) {
    let mut owners = BTreeMap::<(usize, usize), (usize, usize)>::new();
    for &face in active {
        for slot in 0..3 {
            let edge = face_edge(faces[face].triangle, slot);
            let key = ordered_edge(edge.0, edge.1);
            if let Some((other, other_slot)) = owners.remove(&key) {
                faces[face].neighbors[slot] = Some(other);
                faces[other].neighbors[other_slot] = Some(face);
            } else {
                owners.insert(key, (face, slot));
            }
        }
    }
    debug_assert!(owners.is_empty());
}

fn link_new_faces(
    faces: &mut [ConflictFace],
    new_faces: &[NewFaceLink],
    owners: &mut Vec<PendingFaceEdge>,
) {
    for &NewFaceLink {
        face,
        horizon,
        removed_neighbor,
        retained_neighbor,
    } in new_faces
    {
        let new_slot = (0..3)
            .find(|&slot| {
                let edge = face_edge(faces[face].triangle, slot);
                ordered_edge(edge.0, edge.1) == horizon
            })
            .expect("a new face contains its horizon edge");
        if let Some(retained) = retained_neighbor {
            let retained_slot = faces[retained]
                .neighbors
                .iter()
                .position(|neighbor| *neighbor == Some(removed_neighbor))
                .expect("the retained face borders the removed visible face");
            faces[face].neighbors[new_slot] = Some(retained);
            faces[retained].neighbors[retained_slot] = Some(face);
        }
    }

    owners.clear();
    let wide_horizon = new_faces.len() > 64;
    for &NewFaceLink { face, .. } in new_faces {
        for slot in 0..3 {
            if faces[face].neighbors[slot].is_some() {
                continue;
            }
            let edge = face_edge(faces[face].triangle, slot);
            let key = ordered_edge(edge.0, edge.1);
            if wide_horizon {
                owners.push(PendingFaceEdge { key, face, slot });
            } else if let Some(index) = owners.iter().position(|entry| entry.key == key) {
                let other = owners.swap_remove(index);
                faces[face].neighbors[slot] = Some(other.face);
                faces[other.face].neighbors[other.slot] = Some(face);
            } else {
                owners.push(PendingFaceEdge { key, face, slot });
            }
        }
    }
    if wide_horizon {
        // Avoid quadratic matching when a single insertion exposes a large
        // horizon (for example, a pyramid apex over a many-sided base).
        owners.sort_unstable_by_key(|edge| edge.key);
        debug_assert_eq!(owners.len() % 2, 0);
        for pair in owners.chunks_exact(2) {
            let [left, right] = [pair[0], pair[1]];
            debug_assert_eq!(left.key, right.key);
            if left.key == right.key {
                faces[left.face].neighbors[left.slot] = Some(right.face);
                faces[right.face].neighbors[right.slot] = Some(left.face);
            }
        }
        owners.clear();
    }
    debug_assert!(owners.is_empty());
}

#[allow(clippy::too_many_arguments)]
fn visible_region(
    points: &[Point3],
    faces: &[ConflictFace],
    owner: usize,
    point: usize,
    epoch: usize,
    visited_epoch: &mut Vec<usize>,
    visible_epoch: &mut Vec<usize>,
    visible: &mut Vec<usize>,
    stack: &mut Vec<usize>,
) {
    visited_epoch.resize(faces.len(), 0);
    visible_epoch.resize(faces.len(), 0);
    visible.clear();
    stack.clear();
    stack.push(owner);
    while let Some(face) = stack.pop() {
        if visited_epoch[face] == epoch || !faces[face].active {
            continue;
        }
        visited_epoch[face] = epoch;
        if orient3_conflict_face(points, &faces[face], point) <= 0 {
            continue;
        }
        visible_epoch[face] = epoch;
        visible.push(face);
        for neighbor in faces[face].neighbors.into_iter().rev().flatten() {
            if visited_epoch[neighbor] != epoch {
                stack.push(neighbor);
            }
        }
    }
}

fn refresh_farthest<Q: HullCandidateQueue>(
    points: &[Point3],
    faces: &mut [ConflictFace],
    face: usize,
    heap: &mut Q,
) {
    let triangle = faces[face].triangle;
    let farthest = faces[face]
        .outside
        .iter()
        .copied()
        .map(|point| {
            let distance = orient3_approx(
                points[triangle[0]].coordinate,
                points[triangle[1]].coordinate,
                points[triangle[2]].coordinate,
                points[point].coordinate,
            )
            .abs();
            (distance, point)
        })
        .max_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| right.1.cmp(&left.1))
        });
    if let Some((distance, point)) = farthest {
        heap.enqueue(HeapCandidate {
            distance,
            point,
            face,
            birth_id: faces[face].birth_id,
        });
    }
}

fn pop_farthest<Q: HullCandidateQueue>(
    heap: &mut Q,
    faces: &[ConflictFace],
) -> Option<(usize, usize)> {
    while let Some(candidate) = heap.dequeue() {
        let face = &faces[candidate.face];
        // Each incarnation is queued once. An old entry can outlive removal
        // and slot reuse, so liveness alone does not establish ownership.
        if face.active && face.birth_id == candidate.birth_id {
            return Some((candidate.point, candidate.face));
        }
    }
    None
}

fn assign_outside_point(
    points: &[Point3],
    faces: &mut [ConflictFace],
    candidates: &[usize],
    point: usize,
) {
    for &face_index in candidates {
        let face = &faces[face_index];
        if orient3_conflict_face(points, face, point) <= 0 {
            continue;
        }
        faces[face_index].outside.push(point);
        return;
    }
}

/// Test-only census of the filtered orientation tests of the construction
/// and of their exact fallbacks (off unless a screen turns it on).
#[cfg(test)]
static ORIENT_CENSUS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static ORIENT_TESTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
static ORIENT_EXACT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn conflict_face(points: &[Point3], triangle: [usize; 3]) -> ConflictFace {
    let a = points[triangle[0]].coordinate;
    let ab = subtract3(points[triangle[1]].coordinate, a);
    let ac = subtract3(points[triangle[2]].coordinate, a);
    let normal = cross3(ab, ac);
    let permanent = [
        (ab[1] * ac[2]).abs() + (ab[2] * ac[1]).abs(),
        (ab[2] * ac[0]).abs() + (ab[0] * ac[2]).abs(),
        (ab[0] * ac[1]).abs() + (ab[1] * ac[0]).abs(),
    ];
    ConflictFace {
        triangle,
        orientation: FaceOrientationFilter { normal, permanent },
        outside: Vec::new(),
        neighbors: [None; 3],
        active: true,
        birth_id: 0,
    }
}

fn orient3_conflict_face(points: &[Point3], face: &ConflictFace, point: usize) -> i8 {
    let triangle = face.triangle;
    let a = points[triangle[0]].coordinate;
    let d = points[point].coordinate;
    let ad = subtract3(d, a);
    let determinant = dot3(face.orientation.normal, ad);
    let permanent = dot3(face.orientation.permanent, ad.map(f64::abs));
    let error_bound = 7.771_561_172_376_103e-16 * permanent;
    #[cfg(test)]
    let census = ORIENT_CENSUS.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    if census {
        ORIENT_TESTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if determinant.abs() > error_bound {
        return if determinant > 0.0 { 1 } else { -1 };
    }
    #[cfg(test)]
    if census {
        ORIENT_EXACT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    orient3(
        a,
        points[triangle[1]].coordinate,
        points[triangle[2]].coordinate,
        d,
    )
}

fn initial_tetrahedron(points: &[Point3], simplex: [usize; 4]) -> Vec<Face> {
    let candidates = [
        ([simplex[0], simplex[1], simplex[2]], simplex[3]),
        ([simplex[0], simplex[3], simplex[1]], simplex[2]),
        ([simplex[1], simplex[3], simplex[2]], simplex[0]),
        ([simplex[2], simplex[3], simplex[0]], simplex[1]),
    ];
    candidates
        .into_iter()
        .map(|(mut triangle, opposite)| {
            if orient3_points(points, triangle, opposite) > 0 {
                triangle.swap(1, 2);
            }
            Face(triangle)
        })
        .collect()
}

/// Returns the side containing the exact simplex centroid without constructing
/// that centroid in floating point. For any plane, orientation at the centroid
/// is the average of its orientations at the four simplex vertices. A hull
/// support plane cannot contain the full-dimensional simplex, and all nonzero
/// simplex-vertex signs agree.
fn simplex_side(points: &[Point3], triangle: [usize; 3], simplex: [usize; 4]) -> i8 {
    simplex
        .into_iter()
        .map(|point| orient3_points(points, triangle, point))
        .find(|&sign| sign != 0)
        .unwrap_or(0)
}

fn discover_facets_from_faces(points: &[Point3], faces: &[Face]) -> Vec<Vec<usize>> {
    // The setup cost is not a repeatable win on small incidence lists. Retain
    // their existing tuple path; compact storage enables radix sorting above it.
    if faces.len() >= HULL_EDGE_RADIX_THRESHOLD.div_ceil(3) {
        discover_facets_from_faces_impl::<true>(points, faces)
    } else {
        discover_facets_from_faces_impl::<false>(points, faces)
    }
}

const HULL_EDGE_RADIX_THRESHOLD: usize = 32_768;

#[derive(Clone, Copy, Debug)]
struct HullEdgePacking {
    vertex_bits: u32,
    face_bits: u32,
    vertex_mask: u64,
    face_mask: u64,
}

impl HullEdgePacking {
    fn for_counts(vertex_count: usize, face_count: usize) -> Option<Self> {
        let vertex_bits = (usize::BITS - vertex_count.saturating_sub(1).leading_zeros()).max(1);
        let face_bits = (usize::BITS - face_count.saturating_sub(1).leading_zeros()).max(1);
        if 2 * vertex_bits + face_bits > u64::BITS {
            return None;
        }
        Some(Self {
            vertex_bits,
            face_bits,
            vertex_mask: (1_u64 << vertex_bits) - 1,
            face_mask: (1_u64 << face_bits) - 1,
        })
    }

    fn pack(self, low: usize, high: usize, face: usize) -> u64 {
        (((low as u64) << self.vertex_bits | high as u64) << self.face_bits) | face as u64
    }
}

fn merge_coplanar_edge(
    points: &[Point3],
    faces: &[Face],
    parent: &mut [usize],
    (low, high): (usize, usize),
    [left_index, right_index]: [usize; 2],
) {
    let opposite = faces[right_index]
        .0
        .into_iter()
        .find(|vertex| *vertex != low && *vertex != high)
        .expect("an adjacent triangle has one opposite vertex");
    if orient3_points(points, faces[left_index].0, opposite) == 0 {
        union_sets(parent, left_index, right_index);
    }
}

fn sort_hull_edge_events(events: &mut Vec<u64>, packing: HullEdgePacking) {
    if events.len() < HULL_EDGE_RADIX_THRESHOLD {
        events.sort_unstable();
        return;
    }
    const RADIX_BITS: u32 = 11;
    const RADIX_SIZE: usize = 1 << RADIX_BITS;
    const RADIX_MASK: u64 = RADIX_SIZE as u64 - 1;
    let mut scratch = vec![0; events.len()];
    // The caller emits faces in increasing ID order. Stable sorting of only
    // the edge key therefore retains exactly the full (edge, face) order.
    for shift in (0..2 * packing.vertex_bits).step_by(RADIX_BITS as usize) {
        let mut offsets = [0_usize; RADIX_SIZE];
        let shift = packing.face_bits + shift;
        for &event in events.iter() {
            offsets[((event >> shift) & RADIX_MASK) as usize] += 1;
        }
        let mut offset = 0;
        for count in &mut offsets {
            let next = offset + *count;
            *count = offset;
            offset = next;
        }
        for &event in events.iter() {
            let bucket = ((event >> shift) & RADIX_MASK) as usize;
            scratch[offsets[bucket]] = event;
            offsets[bucket] += 1;
        }
        std::mem::swap(events, &mut scratch);
    }
}

/// The union-find parents of the hull faces after joining every pair of
/// neighbours that lies in one plane (exact test).
fn coplanar_face_sets<const PACKED: bool>(points: &[Point3], faces: &[Face]) -> Vec<usize> {
    let mut parent = (0..faces.len()).collect::<Vec<_>>();
    let packing = if PACKED {
        HullEdgePacking::for_counts(points.len(), faces.len())
    } else {
        None
    };
    if let Some(packing) = packing {
        // Numeric order is exactly (low vertex, high vertex, face). Packing
        // changes only temporary incidence storage, never geometry or IDs.
        let mut events = Vec::with_capacity(faces.len().saturating_mul(3));
        for (face_index, face) in faces.iter().enumerate() {
            for (from, to) in [
                (face.0[0], face.0[1]),
                (face.0[1], face.0[2]),
                (face.0[2], face.0[0]),
            ] {
                let (low, high) = ordered_edge(from, to);
                events.push(packing.pack(low, high, face_index));
            }
        }
        sort_hull_edge_events(&mut events, packing);
        let mut offset = 0;
        while offset < events.len() {
            let edge = events[offset] >> packing.face_bits;
            let mut end = offset + 1;
            while end < events.len() && events[end] >> packing.face_bits == edge {
                end += 1;
            }
            if end - offset == 2 {
                merge_coplanar_edge(
                    points,
                    faces,
                    &mut parent,
                    (
                        (edge >> packing.vertex_bits) as usize,
                        (edge & packing.vertex_mask) as usize,
                    ),
                    [
                        (events[offset] & packing.face_mask) as usize,
                        (events[offset + 1] & packing.face_mask) as usize,
                    ],
                );
            }
            offset = end;
        }
    } else {
        // Retain the full-width tuple path when IDs do not fit in one word.
        let mut edge_owners = Vec::with_capacity(faces.len().saturating_mul(3));
        for (face_index, face) in faces.iter().enumerate() {
            for edge in [
                (face.0[0], face.0[1]),
                (face.0[1], face.0[2]),
                (face.0[2], face.0[0]),
            ] {
                let (low, high) = ordered_edge(edge.0, edge.1);
                let key = ((low as u64) << u32::BITS) | high as u64;
                edge_owners.push((key, face_index));
            }
        }
        edge_owners.sort_unstable();
        let mut offset = 0;
        while offset < edge_owners.len() {
            let key = edge_owners[offset].0;
            let mut end = offset + 1;
            while end < edge_owners.len() && edge_owners[end].0 == key {
                end += 1;
            }
            if end - offset == 2 {
                let left_index = edge_owners[offset].1;
                let right_index = edge_owners[offset + 1].1;
                let left = faces[left_index].0;
                let low = (key >> u32::BITS) as usize;
                let high = key as u32 as usize;
                let opposite = faces[right_index]
                    .0
                    .into_iter()
                    .find(|vertex| *vertex != low && *vertex != high)
                    .expect("an adjacent triangle has one opposite vertex");
                if orient3_points(points, left, opposite) == 0 {
                    union_sets(&mut parent, left_index, right_index);
                }
            }
            offset = end;
        }
    }
    parent
}

fn discover_facets_from_faces_impl<const PACKED: bool>(
    points: &[Point3],
    faces: &[Face],
) -> Vec<Vec<usize>> {
    let mut parent = coplanar_face_sets::<PACKED>(points, faces);
    let mut groups = vec![Vec::new(); faces.len()];
    for (face_index, face) in faces.iter().enumerate() {
        let root = find_set(&mut parent, face_index);
        groups[root].extend(face.0);
    }
    let mut keys = groups
        .into_iter()
        .filter(|vertices| !vertices.is_empty())
        .map(|mut vertices| {
            vertices.sort_unstable();
            vertices.dedup();
            vertices
        })
        .collect::<Vec<_>>();
    keys.sort();
    keys
}

/// [`discover_facets_from_faces`] in two parts: the faces that have no
/// coplanar neighbour, as their own outward triangles (each is a whole
/// facet, and its perimeter is the face), and the sorted vertex keys of the
/// merged groups of coplanar faces. Together they are the same facets.
fn discover_facets_split(points: &[Point3], faces: &[Face]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    // The same crossover as `discover_facets_from_faces`.
    let mut parent = if faces.len() >= HULL_EDGE_RADIX_THRESHOLD.div_ceil(3) {
        coplanar_face_sets::<true>(points, faces)
    } else {
        coplanar_face_sets::<false>(points, faces)
    };

    let mut group_size = vec![0_u32; faces.len()];
    for face_index in 0..faces.len() {
        let root = find_set(&mut parent, face_index);
        group_size[root] += 1;
    }
    let mut whole = Vec::new();
    let mut groups = vec![Vec::new(); faces.len()];
    for (face_index, face) in faces.iter().enumerate() {
        let root = parent[face_index];
        if group_size[root] == 1 {
            whole.push(face.0.to_vec());
        } else {
            groups[root].extend(face.0);
        }
    }
    let mut keys = groups
        .into_iter()
        .filter(|vertices| !vertices.is_empty())
        .map(|mut vertices| {
            vertices.sort_unstable();
            vertices.dedup();
            vertices
        })
        .collect::<Vec<_>>();
    keys.sort();
    (whole, keys)
}

/// [`discover_facets_split`] from the construction's adjacency
/// (`neighbors[f][k]`: the face across edge `k`, `k + 1` of face `f`): the
/// same pairs of faces are tested, so the result is the same.
fn discover_facets_neighbors(
    points: &[Point3],
    faces: &[Face],
    neighbors: &[[usize; 3]],
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut parent = (0..faces.len()).collect::<Vec<_>>();
    for (face_index, face) in faces.iter().enumerate() {
        for slot in 0..3 {
            let other = neighbors[face_index][slot];
            if other <= face_index || other == usize::MAX {
                continue;
            }
            let (from, to) = face_edge(face.0, slot);
            merge_coplanar_edge(
                points,
                faces,
                &mut parent,
                ordered_edge(from, to),
                [face_index, other],
            );
        }
    }
    facets_from_sets(faces, &mut parent)
}

/// Whole faces and the sorted vertex keys of merged groups from the
/// union-find parents of the faces.
fn facets_from_sets(faces: &[Face], parent: &mut [usize]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut group_size = vec![0_u32; faces.len()];
    for face_index in 0..faces.len() {
        let root = find_set(parent, face_index);
        group_size[root] += 1;
    }
    let mut whole = Vec::new();
    let mut groups = vec![Vec::new(); faces.len()];
    for (face_index, face) in faces.iter().enumerate() {
        let root = parent[face_index];
        if group_size[root] == 1 {
            whole.push(face.0.to_vec());
        } else {
            groups[root].extend(face.0);
        }
    }
    let mut keys = groups
        .into_iter()
        .filter(|vertices| !vertices.is_empty())
        .map(|mut vertices| {
            vertices.sort_unstable();
            vertices.dedup();
            vertices
        })
        .collect::<Vec<_>>();
    keys.sort();
    (whole, keys)
}

fn find_set(parent: &mut [usize], index: usize) -> usize {
    if parent[index] != index {
        parent[index] = find_set(parent, parent[index]);
    }
    parent[index]
}

fn union_sets(parent: &mut [usize], left: usize, right: usize) {
    let left = find_set(parent, left);
    let right = find_set(parent, right);
    if left != right {
        let (root, child) = if left < right {
            (left, right)
        } else {
            (right, left)
        };
        parent[child] = root;
    }
}

fn discover_facets_brute_force(points: &[Point3]) -> Vec<Vec<usize>> {
    let mut keys = BTreeSet::new();
    for a in 0..points.len().saturating_sub(2) {
        for b in (a + 1)..points.len().saturating_sub(1) {
            for c in (b + 1)..points.len() {
                if let Some(key) = supporting_plane(points, [a, b, c]) {
                    keys.insert(key);
                }
            }
        }
    }
    keys.into_iter().collect()
}

fn supporting_plane(points: &[Point3], triangle: [usize; 3]) -> Option<Vec<usize>> {
    if collinear3(
        points[triangle[0]].coordinate,
        points[triangle[1]].coordinate,
        points[triangle[2]].coordinate,
    ) {
        return None;
    }
    let mut positive = false;
    let mut negative = false;
    let mut coplanar = Vec::new();
    for (index, point) in points.iter().enumerate() {
        match orient3(
            points[triangle[0]].coordinate,
            points[triangle[1]].coordinate,
            points[triangle[2]].coordinate,
            point.coordinate,
        ) {
            sign if sign > 0 => positive = true,
            sign if sign < 0 => negative = true,
            _ => coplanar.push(index),
        }
        if positive && negative {
            return None;
        }
    }
    (coplanar.len() >= 3).then_some(coplanar)
}

type SolidAssembly = (Mesh, Vec<usize>, Vec<ConvexHullFacet>, Vec<u32>);

fn mesh_from_hull_faces(points: &[Point3], faces: &[Face]) -> ConvexHullResult<Mesh> {
    let mut used = vec![false; points.len()];
    for face in faces {
        for index in face.0 {
            used[index] = true;
        }
    }
    let used = used
        .into_iter()
        .enumerate()
        .filter_map(|(index, used)| used.then_some(index))
        .collect::<Vec<_>>();
    let vertex_count = used.len();
    if vertex_count < 4 {
        return Err(ConvexHullError::ConstructionFailed);
    }
    check_point_count(vertex_count)?;
    let mut remap = vec![u32::MAX; points.len()];
    let mut vertices = Vec::new();
    reserve_exact(&mut vertices, "hull vertices", vertex_count)?;
    for old in used {
        remap[old] = vertices.len() as u32;
        vertices.push(points[old].output());
    }
    let mut triangles = Vec::new();
    reserve_exact(&mut triangles, "hull triangles", faces.len())?;
    triangles.extend(faces.iter().map(|face| face.0.map(|index| remap[index])));
    Mesh::new(vertices, triangles).map_err(|error| ConvexHullError::InvalidMesh(error.to_string()))
}

// Retain the prior borrowed assembly as an independent test oracle for buffer reuse.
#[cfg(test)]
fn assemble_solid(
    points: &[Point3],
    facet_keys: &[Vec<usize>],
    simplex: [usize; 4],
) -> ConvexHullResult<SolidAssembly> {
    let mut polygons = Vec::<Vec<usize>>::new();
    for key in facet_keys {
        if key.len() == 3 {
            let mut perimeter = key.clone();
            if simplex_side(points, [perimeter[0], perimeter[1], perimeter[2]], simplex) > 0 {
                perimeter.reverse();
            }
            rotate_smallest_first(&mut perimeter);
            polygons.push(perimeter);
            continue;
        }
        let Some(seed) = non_collinear_triple(points, key) else {
            continue;
        };
        let dropped = exact_plane_normal(
            points[seed[0]].coordinate,
            points[seed[1]].coordinate,
            points[seed[2]].coordinate,
        )
        .dominant_axis()
        .ok_or(ConvexHullError::ConstructionFailed)?;
        let projected = key
            .iter()
            .map(|&index| project(points[index].coordinate, dropped))
            .collect::<Vec<_>>();
        let projected_indices = (0..key.len()).collect::<Vec<_>>();
        let mut perimeter = planar_hull(&projected_indices, &projected)
            .into_iter()
            .map(|index| key[index])
            .collect::<Vec<_>>();
        if perimeter.len() < 3 {
            continue;
        }
        if simplex_side(points, [perimeter[0], perimeter[1], perimeter[2]], simplex) > 0 {
            perimeter.reverse();
        }
        rotate_smallest_first(&mut perimeter);
        polygons.push(perimeter);
    }
    polygons.sort();
    polygons.dedup();
    check_facet_count(polygons.len())?;

    let mut used_mask = vec![false; points.len()];
    for &index in polygons.iter().flatten() {
        used_mask[index] = true;
    }
    let used = used_mask
        .into_iter()
        .enumerate()
        .filter_map(|(index, used)| used.then_some(index))
        .collect::<Vec<_>>();
    if used.len() < 4 {
        return Err(ConvexHullError::ConstructionFailed);
    }
    let mut map = vec![u32::MAX; points.len()];
    for (new, &old) in used.iter().enumerate() {
        map[old] =
            u32::try_from(new).map_err(|_| ConvexHullError::TooManyPoints { count: used.len() })?;
    }
    let vertices = used
        .iter()
        .map(|&index| points[index].output())
        .collect::<Vec<_>>();
    let vertex_sources = used
        .iter()
        .map(|&index| points[index].source)
        .collect::<Vec<_>>();
    let polygon_sizes = polygons.iter().map(Vec::len).collect::<Vec<_>>();
    let triangle_count = checked_triangle_count(&polygon_sizes)?;
    let mut triangles = Vec::new();
    reserve_exact(&mut triangles, "hull triangles", triangle_count)?;
    let mut facets = Vec::new();
    reserve_exact(&mut facets, "hull facets", polygons.len())?;
    let mut triangle_facets = Vec::new();
    reserve_exact(
        &mut triangle_facets,
        "triangle-to-facet IDs",
        triangle_count,
    )?;
    for polygon in polygons {
        let remapped = polygon.iter().map(|&index| map[index]).collect::<Vec<_>>();
        let start = triangles.len();
        for corner in 1..(remapped.len() - 1) {
            triangles.push([remapped[0], remapped[corner], remapped[corner + 1]]);
        }
        let end = triangles.len();
        let facet_id = u32::try_from(facets.len()).map_err(|_| ConvexHullError::TooManyFacets {
            count: facets.len(),
        })?;
        triangle_facets.extend(std::iter::repeat_n(facet_id, end - start));
        facets.push(ConvexHullFacet {
            vertices: remapped,
            source_points: polygon.iter().map(|&index| points[index].source).collect(),
            triangles: start..end,
        });
    }
    let mesh = Mesh::new(vertices, triangles)
        .map_err(|error| ConvexHullError::InvalidMesh(error.to_string()))?;
    Ok((mesh, vertex_sources, facets, triangle_facets))
}

fn assemble_solid_owned(
    points: &[Point3],
    facet_keys: Vec<Vec<usize>>,
    simplex: [usize; 4],
) -> ConvexHullResult<SolidAssembly> {
    let mut polygons = Vec::<Vec<usize>>::new();
    for key in facet_keys {
        if let Some(perimeter) = facet_polygon(points, key, simplex)? {
            polygons.push(perimeter);
        }
    }
    assemble_polygons(points, polygons)
}

/// The canonical assembly of outward facet perimeters given in any point
/// order and rotation: the hull's own vertices are ranked by coordinate.
/// The sorted path's assembly compacts the used points of the sorted input,
/// which is the same order, so both give the same vertices, facets and
/// triangles.
fn assemble_ranked_polygons(
    points: &[Point3],
    mut polygons: Vec<Vec<usize>>,
) -> ConvexHullResult<SolidAssembly> {
    let mut used_mask = vec![false; points.len()];
    for &index in polygons.iter().flatten() {
        used_mask[index] = true;
    }
    let mut used = used_mask
        .into_iter()
        .enumerate()
        .filter_map(|(index, used)| used.then_some(index))
        .collect::<Vec<_>>();
    // Coordinates are unique here; the source only makes the order total.
    used.sort_unstable_by(|&left, &right| {
        compare_3d(points[left].coordinate, points[right].coordinate)
            .then_with(|| points[left].source.cmp(&points[right].source))
    });
    let mut rank = vec![usize::MAX; points.len()];
    for (new, &old) in used.iter().enumerate() {
        rank[old] = new;
    }
    let ranked = used.iter().map(|&index| points[index]).collect::<Vec<_>>();
    for polygon in &mut polygons {
        for index in polygon.iter_mut() {
            *index = rank[*index];
        }
        rotate_smallest_first(polygon);
    }
    assemble_polygons(&ranked, polygons)
}

/// The outward extreme perimeter of one coplanar facet key, starting at its
/// smallest point index; `None` for keys without a non-collinear triple.
fn facet_polygon(
    points: &[Point3],
    key: Vec<usize>,
    simplex: [usize; 4],
) -> ConvexHullResult<Option<Vec<usize>>> {
    if key.len() == 3 {
        let mut perimeter = key;
        if simplex_side(points, [perimeter[0], perimeter[1], perimeter[2]], simplex) > 0 {
            perimeter.reverse();
        }
        rotate_smallest_first(&mut perimeter);
        return Ok(Some(perimeter));
    }
    let Some(seed) = non_collinear_triple(points, &key) else {
        return Ok(None);
    };
    let dropped = exact_plane_normal(
        points[seed[0]].coordinate,
        points[seed[1]].coordinate,
        points[seed[2]].coordinate,
    )
    .dominant_axis()
    .ok_or(ConvexHullError::ConstructionFailed)?;
    let projected = key
        .iter()
        .map(|&index| project(points[index].coordinate, dropped))
        .collect::<Vec<_>>();
    let projected_indices = (0..key.len()).collect::<Vec<_>>();
    let mut perimeter = planar_hull(&projected_indices, &projected)
        .into_iter()
        .map(|index| key[index])
        .collect::<Vec<_>>();
    if perimeter.len() < 3 {
        return Ok(None);
    }
    if simplex_side(points, [perimeter[0], perimeter[1], perimeter[2]], simplex) > 0 {
        perimeter.reverse();
    }
    rotate_smallest_first(&mut perimeter);
    Ok(Some(perimeter))
}

/// Canonical solid assembly from facet perimeters: sorted facets, fan
/// triangles, and vertices in point-index order.
fn assemble_polygons(
    points: &[Point3],
    mut polygons: Vec<Vec<usize>>,
) -> ConvexHullResult<SolidAssembly> {
    polygons.sort();
    polygons.dedup();
    check_facet_count(polygons.len())?;

    let mut used_mask = vec![false; points.len()];
    for &index in polygons.iter().flatten() {
        used_mask[index] = true;
    }
    let used = used_mask
        .into_iter()
        .enumerate()
        .filter_map(|(index, used)| used.then_some(index))
        .collect::<Vec<_>>();
    if used.len() < 4 {
        return Err(ConvexHullError::ConstructionFailed);
    }
    let mut map = vec![u32::MAX; points.len()];
    for (new, &old) in used.iter().enumerate() {
        map[old] =
            u32::try_from(new).map_err(|_| ConvexHullError::TooManyPoints { count: used.len() })?;
    }
    let vertices = used
        .iter()
        .map(|&index| points[index].output())
        .collect::<Vec<_>>();
    let vertex_sources = used
        .iter()
        .map(|&index| points[index].source)
        .collect::<Vec<_>>();
    let polygon_sizes = polygons.iter().map(Vec::len).collect::<Vec<_>>();
    let triangle_count = checked_triangle_count(&polygon_sizes)?;
    let mut triangles = Vec::new();
    reserve_exact(&mut triangles, "hull triangles", triangle_count)?;
    let mut facets = Vec::new();
    reserve_exact(&mut facets, "hull facets", polygons.len())?;
    let mut triangle_facets = Vec::new();
    reserve_exact(
        &mut triangle_facets,
        "triangle-to-facet IDs",
        triangle_count,
    )?;
    for mut polygon in polygons {
        let remapped = polygon.iter().map(|&index| map[index]).collect::<Vec<_>>();
        let start = triangles.len();
        for corner in 1..(remapped.len() - 1) {
            triangles.push([remapped[0], remapped[corner], remapped[corner + 1]]);
        }
        let end = triangles.len();
        let facet_id = u32::try_from(facets.len()).map_err(|_| ConvexHullError::TooManyFacets {
            count: facets.len(),
        })?;
        triangle_facets.extend(std::iter::repeat_n(facet_id, end - start));
        for index in &mut polygon {
            *index = points[*index].source;
        }
        facets.push(ConvexHullFacet {
            vertices: remapped,
            source_points: polygon,
            triangles: start..end,
        });
    }
    let mesh = Mesh::new(vertices, triangles)
        .map_err(|error| ConvexHullError::InvalidMesh(error.to_string()))?;
    Ok((mesh, vertex_sources, facets, triangle_facets))
}

fn solid_is_valid(mesh: &Mesh) -> bool {
    hull_topology_is_valid(mesh)
        && translated_signed_volume_sign(mesh) > 0
        && mesh.triangles().iter().all(|&[a, b, c]| {
            let point = |index: u32| {
                let value = mesh.vertices()[index as usize];
                [
                    f64::from(value[0]),
                    f64::from(value[1]),
                    f64::from(value[2]),
                ]
            };
            !collinear3(point(a), point(b), point(c))
        })
}

fn hull_topology_is_valid(mesh: &Mesh) -> bool {
    let mut edges: U64Map<u8> = u64_map_with_capacity(mesh.triangle_count().saturating_mul(3) / 2);
    let mut referenced = vec![false; mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            referenced[from as usize] = true;
            let direction = if from < to { 1 } else { 2 };
            let entry = edges.entry(unordered_edge_key(from, to)).or_default();
            if *entry & direction != 0 {
                return false;
            }
            *entry |= direction;
        }
    }
    // Keep matched entries: deleting them could let four uses cancel in pairs.
    // Geometry uses the exact collinearity and translated-volume checks above,
    // not the general topology report's unused approximate diagnostics.
    referenced.into_iter().all(|used| used) && edges.values().all(|&uses| uses == 3)
}

fn translated_signed_volume_sign(mesh: &Mesh) -> i8 {
    let origin = mesh.vertices()[0].map(f64::from);
    let point = |index: u32| mesh.vertices()[index as usize].map(f64::from);
    let mut determinant_sum = 0.0_f64;
    let mut determinant_magnitude_sum = 0.0_f64;
    let mut predicate_error_sum = 0.0_f64;
    for &[a, b, c] in mesh.triangles() {
        let (determinant, permanent) =
            orient3_approx_and_permanent(origin, point(a), point(b), point(c));
        determinant_sum += determinant;
        determinant_magnitude_sum += determinant.abs();
        predicate_error_sum += 7.771_561_172_376_103e-16 * permanent;
    }

    // Each f64 determinant is covered by the standard orient3 filter bound.
    // The additional gamma term covers the sequential accumulation. Multiplying
    // the combined bound by two also covers its own positive floating-point
    // accumulation. Ambiguous totals retain the exact expansion fallback.
    let operations = mesh.triangle_count() as f64;
    let unit_roundoff = f64::EPSILON * 0.5;
    let scaled_roundoff = operations * unit_roundoff;
    if scaled_roundoff <= 0.125 {
        let gamma = scaled_roundoff / (1.0 - scaled_roundoff);
        let error_bound =
            2.0 * (predicate_error_sum * (1.0 + gamma) + gamma * determinant_magnitude_sum);
        if determinant_sum.abs() > error_bound {
            return if determinant_sum > 0.0 { 1 } else { -1 };
        }
    }

    translated_signed_volume_sign_exact(mesh, origin)
}

fn translated_signed_volume_sign_exact(mesh: &Mesh, origin: [f64; 3]) -> i8 {
    let point = |index: u32| mesh.vertices()[index as usize].map(f64::from);
    let mut total = Vec::new();
    for &[a, b, c] in mesh.triangles() {
        let contribution = orient3_exact_expansion(origin, point(a), point(b), point(c));
        for component in contribution {
            grow_expansion(&mut total, component);
        }
    }
    expansion_sign(&total)
}

fn lexicographic_extremes(points: &[Point3]) -> (usize, usize) {
    let compare = |left: usize, right: usize| {
        compare_3d(points[left].coordinate, points[right].coordinate)
            .then_with(|| points[left].source.cmp(&points[right].source))
    };
    let mut first = 0;
    let mut last = 0;
    for index in 1..points.len() {
        if compare(index, first).is_lt() {
            first = index;
        }
        if compare(index, last).is_gt() {
            last = index;
        }
    }
    (first, last)
}

fn farthest_from_line(points: &[Point3], a: usize, b: usize) -> Option<usize> {
    let direction = subtract3(points[b].coordinate, points[a].coordinate);
    let candidate = farthest_candidate(points, &[a, b], |point| {
        let cross = cross3(direction, subtract3(point.coordinate, points[a].coordinate));
        dot3(cross, cross)
    })?;
    // The maximum over all candidates is also the maximum over the exact
    // non-collinear subset if it belongs to that subset. Otherwise retain the
    // full exact scan, including approximate-zero but exactly nonzero cases.
    if !collinear3(
        points[a].coordinate,
        points[b].coordinate,
        points[candidate].coordinate,
    ) {
        return Some(candidate);
    }
    farthest_from_line_exact_scan(points, a, b)
}

fn farthest_candidate(
    points: &[Point3],
    excluded: &[usize],
    score: impl Fn(&Point3) -> f64 + Sync,
) -> Option<usize> {
    let candidate = |(index, point): (usize, &Point3)| {
        (!excluded.contains(&index)).then(|| (index, score(point)))
    };
    let compare = |left: &(usize, f64), right: &(usize, f64)| {
        left.1
            .total_cmp(&right.1)
            .then_with(|| right.0.cmp(&left.0))
    };
    let best = if points.len() >= 32_768 {
        points
            .par_iter()
            .enumerate()
            .filter_map(candidate)
            .max_by(compare)
    } else {
        points
            .iter()
            .enumerate()
            .filter_map(candidate)
            .max_by(compare)
    };
    best.map(|entry| entry.0)
}

fn farthest_from_line_exact_scan(points: &[Point3], a: usize, b: usize) -> Option<usize> {
    let direction = subtract3(points[b].coordinate, points[a].coordinate);
    points
        .iter()
        .enumerate()
        .filter(|(index, point)| {
            *index != a
                && *index != b
                && !collinear3(points[a].coordinate, points[b].coordinate, point.coordinate)
        })
        .map(|(index, point)| {
            let cross = cross3(direction, subtract3(point.coordinate, points[a].coordinate));
            (index, dot3(cross, cross))
        })
        .max_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| right.0.cmp(&left.0))
        })
        .map(|entry| entry.0)
}

fn farthest_from_plane(points: &[Point3], a: usize, b: usize, c: usize) -> Option<usize> {
    let candidate = farthest_candidate(points, &[a, b, c], |point| {
        orient3_approx(
            points[a].coordinate,
            points[b].coordinate,
            points[c].coordinate,
            point.coordinate,
        )
        .abs()
    })?;
    if orient3(
        points[a].coordinate,
        points[b].coordinate,
        points[c].coordinate,
        points[candidate].coordinate,
    ) != 0
    {
        return Some(candidate);
    }
    farthest_from_plane_exact_scan(points, a, b, c)
}

fn farthest_from_plane_exact_scan(
    points: &[Point3],
    a: usize,
    b: usize,
    c: usize,
) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .filter(|(index, point)| {
            *index != a
                && *index != b
                && *index != c
                && orient3(
                    points[a].coordinate,
                    points[b].coordinate,
                    points[c].coordinate,
                    point.coordinate,
                ) != 0
        })
        .map(|(index, point)| {
            (
                index,
                orient3_approx(
                    points[a].coordinate,
                    points[b].coordinate,
                    points[c].coordinate,
                    point.coordinate,
                )
                .abs(),
            )
        })
        .max_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| right.0.cmp(&left.0))
        })
        .map(|entry| entry.0)
}

fn non_collinear_triple(points: &[Point3], indices: &[usize]) -> Option<[usize; 3]> {
    for a in 0..indices.len().saturating_sub(2) {
        for b in (a + 1)..indices.len().saturating_sub(1) {
            for c in (b + 1)..indices.len() {
                let triangle = [indices[a], indices[b], indices[c]];
                if !collinear3(
                    points[triangle[0]].coordinate,
                    points[triangle[1]].coordinate,
                    points[triangle[2]].coordinate,
                ) {
                    return Some(triangle);
                }
            }
        }
    }
    None
}

fn planar_hull(indices: &[usize], coordinates: &[[f64; 2]]) -> Vec<usize> {
    if indices.len() <= 1 {
        return indices.to_vec();
    }
    let mut order = indices.to_vec();
    order.sort_by(|&left, &right| {
        compare_2d(coordinates[left], coordinates[right]).then_with(|| left.cmp(&right))
    });
    order.dedup_by(|left, right| coordinates[*left] == coordinates[*right]);
    if order.len() <= 1 {
        return order;
    }

    let mut lower = Vec::new();
    for &index in &order {
        while lower.len() >= 2
            && orient2(
                coordinates[lower[lower.len() - 2]],
                coordinates[lower[lower.len() - 1]],
                coordinates[index],
            ) <= 0
        {
            lower.pop();
        }
        lower.push(index);
    }
    let mut upper = Vec::new();
    for &index in order.iter().rev() {
        while upper.len() >= 2
            && orient2(
                coordinates[upper[upper.len() - 2]],
                coordinates[upper[upper.len() - 1]],
                coordinates[index],
            ) <= 0
        {
            upper.pop();
        }
        upper.push(index);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn prepare_2d(
    points: &[[f32; 2]],
    options: ConvexHullOptions,
) -> ConvexHullResult<(Vec<Point2>, Vec<InputPointDisposition>)> {
    check_point_count(points.len())?;
    let mut disposition = Vec::new();
    reserve_exact(&mut disposition, "2D input dispositions", points.len())?;
    disposition.resize(points.len(), InputPointDisposition::NotHullVertex);
    let mut seen = BTreeMap::<[u32; 2], usize>::new();
    let mut unique = Vec::new();
    reserve_exact(&mut unique, "unique 2D points", points.len())?;
    for (index, &point) in points.iter().enumerate() {
        if !point.iter().all(|value| value.is_finite()) {
            match options.non_finite {
                NonFinitePointPolicy::Reject => {
                    return Err(ConvexHullError::NonFinitePoint { index });
                }
                NonFinitePointPolicy::Ignore => {
                    disposition[index] = InputPointDisposition::IgnoredNonFinite;
                    continue;
                }
            }
        }
        let output = [canonical_zero(point[0]), canonical_zero(point[1])];
        let key = [output[0].to_bits(), output[1].to_bits()];
        if let Some(&first_index) = seen.get(&key) {
            match options.duplicates {
                DuplicatePointPolicy::Reject => {
                    return Err(ConvexHullError::DuplicatePoint { index, first_index });
                }
                DuplicatePointPolicy::MergeKeepFirst => {
                    disposition[index] = InputPointDisposition::DuplicateOf(first_index);
                    continue;
                }
            }
        }
        seen.insert(key, index);
        unique.push(Point2 {
            coordinate: [f64::from(output[0]), f64::from(output[1])],
            output,
            source: index,
        });
    }
    unique.sort_by(|left, right| {
        compare_2d(left.coordinate, right.coordinate).then_with(|| left.source.cmp(&right.source))
    });
    check_point_count(unique.len())?;
    Ok((unique, disposition))
}

fn prepare_3d(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<(Vec<Point3>, Vec<InputPointDisposition>)> {
    prepare_3d_impl::<true>(points, options)
}

fn prepare_3d_source_order(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<Vec<Point3>> {
    check_point_count(points.len())?;
    let slot_count = (points.len() * 2).next_power_of_two();
    let slot_mask = slot_count - 1;
    let mut seen = vec![usize::MAX; slot_count];
    let mut unique = Vec::new();
    reserve_exact(&mut unique, "unique 3D points", points.len())?;
    for (index, &point) in points.iter().enumerate() {
        if !point.iter().all(|value| value.is_finite()) {
            match options.non_finite {
                NonFinitePointPolicy::Reject => {
                    return Err(ConvexHullError::NonFinitePoint { index });
                }
                NonFinitePointPolicy::Ignore => continue,
            }
        }
        let output = point.map(canonical_zero);
        let key = (
            output[0].to_bits(),
            output[1].to_bits(),
            output[2].to_bits(),
        );
        let mut slot = source_order_point_hash(key) & slot_mask;
        let first_index = loop {
            let first_index = seen[slot];
            if first_index == usize::MAX {
                seen[slot] = index;
                break None;
            }
            let first = points[first_index].map(canonical_zero);
            if (first[0].to_bits(), first[1].to_bits(), first[2].to_bits()) == key {
                break Some(first_index);
            }
            slot = (slot + 1) & slot_mask;
        };
        if let Some(first_index) = first_index {
            match options.duplicates {
                DuplicatePointPolicy::Reject => {
                    return Err(ConvexHullError::DuplicatePoint { index, first_index });
                }
                DuplicatePointPolicy::MergeKeepFirst => continue,
            }
        }
        unique.push(Point3 {
            coordinate: output.map(f64::from),
            source: index,
        });
    }
    check_point_count(unique.len())?;
    Ok(unique)
}

/// [`prepare_3d`] without the sort: the unique finite points in input order
/// (the first of equal coordinates) and every input's disposition. `None`
/// when a policy rejects the input or an allocation fails; the sorted
/// preparation then reports the error.
fn prepare_3d_source_order_tracked(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> Option<(Vec<Point3>, Vec<InputPointDisposition>)> {
    check_point_count(points.len()).ok()?;
    let slot_count = points.len().checked_mul(2)?.checked_next_power_of_two()?;
    let slot_mask = slot_count - 1;
    // A slot holds the input index of its point, which fits in 32 bits.
    let mut seen = Vec::<u32>::new();
    seen.try_reserve_exact(slot_count).ok()?;
    seen.resize(slot_count, u32::MAX);
    let mut disposition = Vec::new();
    disposition.try_reserve_exact(points.len()).ok()?;
    disposition.resize(points.len(), InputPointDisposition::NotHullVertex);
    let mut unique = Vec::new();
    unique.try_reserve_exact(points.len()).ok()?;
    for (index, &point) in points.iter().enumerate() {
        if !point.iter().all(|value| value.is_finite()) {
            match options.non_finite {
                NonFinitePointPolicy::Reject => return None,
                NonFinitePointPolicy::Ignore => {
                    disposition[index] = InputPointDisposition::IgnoredNonFinite;
                    continue;
                }
            }
        }
        let output = point.map(canonical_zero);
        let key = (
            output[0].to_bits(),
            output[1].to_bits(),
            output[2].to_bits(),
        );
        let mut slot = source_order_point_hash(key) & slot_mask;
        let first_index = loop {
            let first_index = seen[slot];
            if first_index == u32::MAX {
                seen[slot] = index as u32;
                break None;
            }
            let first = points[first_index as usize].map(canonical_zero);
            if (first[0].to_bits(), first[1].to_bits(), first[2].to_bits()) == key {
                break Some(first_index as usize);
            }
            slot = (slot + 1) & slot_mask;
        };
        if let Some(first_index) = first_index {
            match options.duplicates {
                DuplicatePointPolicy::Reject => return None,
                DuplicatePointPolicy::MergeKeepFirst => {
                    disposition[index] = InputPointDisposition::DuplicateOf(first_index);
                    continue;
                }
            }
        }
        unique.push(Point3 {
            coordinate: output.map(f64::from),
            source: index,
        });
    }
    Some((unique, disposition))
}

fn source_order_point_hash(key: (u32, u32, u32)) -> usize {
    let mut hash = (u64::from(key.0) << 32) | u64::from(key.1);
    hash ^= u64::from(key.2).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    (hash ^ (hash >> 31)) as usize
}

fn prepare_3d_impl<const TRACK_DISPOSITION: bool>(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
) -> ConvexHullResult<(Vec<Point3>, Vec<InputPointDisposition>)> {
    check_point_count(points.len())?;
    let mut disposition = Vec::new();
    if TRACK_DISPOSITION {
        reserve_exact(&mut disposition, "3D input dispositions", points.len())?;
        disposition.resize(points.len(), InputPointDisposition::NotHullVertex);
    }
    let mut unique = Vec::new();
    reserve_exact(&mut unique, "unique 3D points", points.len())?;
    // A fully finite large geometry input can populate the existing checked
    // reservation in parallel. Preserve the original scan and error ordering
    // for non-finite coordinates and for tracked dispositions.
    // An invalid or mostly ignored input may return before the first
    // parallel sort. Do not initialize the global pool for such an input.
    let finite = |point: &[f32; 3]| point.iter().all(|value| value.is_finite());
    let parallel_geometry = !TRACK_DISPOSITION
        && points.len() >= PARTITION_HULL_MIN_POINTS
        && if rayon::current_thread_index().is_some() {
            rayon::current_num_threads() > 1 && points.par_iter().all(finite)
        } else {
            points.iter().all(finite) && rayon::current_num_threads() > 1
        };
    if parallel_geometry {
        points
            .par_iter()
            .enumerate()
            .map(|(source, point)| Point3 {
                coordinate: point.map(|v| f64::from(canonical_zero(v))),
                source,
            })
            .collect_into_vec(&mut unique);
    } else {
        for (index, &point) in points.iter().enumerate() {
            if !point.iter().all(|value| value.is_finite()) {
                match options.non_finite {
                    NonFinitePointPolicy::Reject => {
                        return Err(ConvexHullError::NonFinitePoint { index });
                    }
                    NonFinitePointPolicy::Ignore => {
                        if TRACK_DISPOSITION {
                            disposition[index] = InputPointDisposition::IgnoredNonFinite;
                        }
                        continue;
                    }
                }
            }
            let output = [
                canonical_zero(point[0]),
                canonical_zero(point[1]),
                canonical_zero(point[2]),
            ];
            unique.push(Point3 {
                coordinate: [
                    f64::from(output[0]),
                    f64::from(output[1]),
                    f64::from(output[2]),
                ],
                source: index,
            });
        }
    }
    let compare = |left: &Point3, right: &Point3| {
        compare_3d(left.coordinate, right.coordinate).then_with(|| left.source.cmp(&right.source))
    };
    if unique.len() >= 32_768 {
        unique.par_sort_unstable_by(compare);
    } else {
        unique.sort_unstable_by(compare);
    }
    // With no equal adjacent coordinates there is no duplicate policy to
    // apply and no reason to rewrite every record during compaction.
    if parallel_geometry
        && !unique
            .par_windows(2)
            .with_min_len(4_096)
            .any(|pair| pair[0].coordinate == pair[1].coordinate)
    {
        return Ok((unique, disposition));
    }
    let mut earliest_duplicate = None::<(usize, usize)>;
    let mut write = 0_usize;
    let mut read = 0_usize;
    while read < unique.len() {
        let first = unique[read];
        let mut end = read + 1;
        while end < unique.len() && unique[end].coordinate == first.coordinate {
            end += 1;
        }
        for duplicate in &unique[(read + 1)..end] {
            match options.duplicates {
                DuplicatePointPolicy::Reject => {
                    let candidate = (duplicate.source, first.source);
                    if earliest_duplicate.is_none_or(|current| candidate.0 < current.0) {
                        earliest_duplicate = Some(candidate);
                    }
                }
                DuplicatePointPolicy::MergeKeepFirst => {
                    if TRACK_DISPOSITION {
                        disposition[duplicate.source] =
                            InputPointDisposition::DuplicateOf(first.source);
                    }
                }
            }
        }
        unique[write] = first;
        write += 1;
        read = end;
    }
    if let Some((index, first_index)) = earliest_duplicate {
        return Err(ConvexHullError::DuplicatePoint { index, first_index });
    }
    unique.truncate(write);
    check_point_count(unique.len())?;
    Ok((unique, disposition))
}

fn mark_hull_sources(
    disposition: &mut [InputPointDisposition],
    sources: &[usize],
) -> ConvexHullResult<()> {
    for (vertex, &source) in sources.iter().enumerate() {
        let vertex = u32::try_from(vertex).map_err(|_| ConvexHullError::TooManyPoints {
            count: sources.len(),
        })?;
        disposition[source] = InputPointDisposition::HullVertex(vertex);
    }
    Ok(())
}

fn check_point_count(count: usize) -> ConvexHullResult<()> {
    if u32::try_from(count).is_err() {
        Err(ConvexHullError::TooManyPoints { count })
    } else {
        Ok(())
    }
}

fn check_facet_count(count: usize) -> ConvexHullResult<()> {
    if u32::try_from(count).is_err() {
        Err(ConvexHullError::TooManyFacets { count })
    } else {
        Ok(())
    }
}

fn checked_triangle_count(perimeter_sizes: &[usize]) -> ConvexHullResult<usize> {
    perimeter_sizes.iter().copied().enumerate().try_fold(
        0_usize,
        |accumulated, (facet, vertices)| {
            accumulated.checked_add(vertices.saturating_sub(2)).ok_or(
                ConvexHullError::TriangleCountOverflow {
                    facet,
                    vertices,
                    accumulated,
                },
            )
        },
    )
}

fn reserve_exact<T>(
    values: &mut Vec<T>,
    collection: &'static str,
    count: usize,
) -> ConvexHullResult<()> {
    values
        .try_reserve_exact(count)
        .map_err(|_| ConvexHullError::CapacityUnavailable { collection, count })
}

fn fan_triangles(vertex_count: usize) -> ConvexHullResult<Vec<[u32; 3]>> {
    check_point_count(vertex_count)?;
    let triangle_count = vertex_count.saturating_sub(2);
    let mut triangles = Vec::new();
    reserve_exact(&mut triangles, "planar hull triangles", triangle_count)?;
    for corner in 1..vertex_count.saturating_sub(1) {
        let corner = u32::try_from(corner).map_err(|_| ConvexHullError::TooManyPoints {
            count: vertex_count,
        })?;
        let next = corner
            .checked_add(1)
            .ok_or(ConvexHullError::TooManyPoints {
                count: vertex_count,
            })?;
        triangles.push([0, corner, next]);
    }
    Ok(triangles)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn validate_convex_layout_for_test(
    point_count: usize,
    facet_count: usize,
    perimeter_sizes: &[usize],
) -> ConvexHullResult<usize> {
    check_point_count(point_count)?;
    check_facet_count(facet_count)?;
    checked_triangle_count(perimeter_sizes)
}

fn project(point: [f64; 3], dropped: usize) -> [f64; 2] {
    match dropped {
        0 => [point[1], point[2]],
        1 => [point[0], point[2]],
        _ => [point[0], point[1]],
    }
}

/// Sign of the dropped component of a 3D normal induced by a counter-clockwise
/// polygon in the corresponding projected coordinate order.
fn projected_ccw_normal_sign(dropped: usize) -> i8 {
    if dropped == 1 { -1 } else { 1 }
}

#[derive(Clone, Debug)]
struct ExactPlaneNormal {
    components: [Vec<f64>; 3],
}

impl ExactPlaneNormal {
    fn dominant_axis(&self) -> Option<usize> {
        let mut best = None::<(usize, f64)>;
        for (axis, component) in self.components.iter().enumerate() {
            if expansion_sign(component) == 0 {
                continue;
            }
            let magnitude = expansion_estimate(component).abs();
            if best.is_none_or(|(_, best_magnitude)| magnitude > best_magnitude) {
                best = Some((axis, magnitude));
            }
        }
        best.map(|(axis, _)| axis)
    }

    fn canonical_unit(&self) -> Option<[f64; 3]> {
        let dominant = self.dominant_axis()?;
        let mut normal =
            std::array::from_fn(|axis| signed_expansion_estimate(&self.components[axis]));
        if expansion_sign(&self.components[dominant]) < 0 {
            for component in &mut normal {
                *component = -*component;
            }
        }
        let scale = normal
            .iter()
            .map(|component| component.abs())
            .fold(0.0_f64, f64::max);
        if !(scale > 0.0 && scale.is_finite()) {
            return None;
        }
        for component in &mut normal {
            *component /= scale;
        }
        let length = dot3(normal, normal).sqrt();
        if !(length > 0.0 && length.is_finite()) {
            return None;
        }
        Some(normal.map(|component| component / length))
    }
}

fn exact_plane_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ExactPlaneNormal {
    let x = orient2_exact_expansion([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]);
    let mut y = orient2_exact_expansion([a[0], a[2]], [b[0], b[2]], [c[0], c[2]]);
    for component in &mut y {
        *component = -*component;
    }
    let z = orient2_exact_expansion([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]);
    ExactPlaneNormal {
        components: [x, y, z],
    }
}

fn rotate_smallest_first(polygon: &mut [usize]) {
    if let Some((position, _)) = polygon.iter().enumerate().min_by_key(|entry| *entry.1) {
        polygon.rotate_left(position);
    }
}

fn ordered_edge(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

fn canonical_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

fn compare_2d(left: [f64; 2], right: [f64; 2]) -> Ordering {
    left[0]
        .total_cmp(&right[0])
        .then_with(|| left[1].total_cmp(&right[1]))
}

fn compare_3d(left: [f64; 3], right: [f64; 3]) -> Ordering {
    left[0]
        .total_cmp(&right[0])
        .then_with(|| left[1].total_cmp(&right[1]))
        .then_with(|| left[2].total_cmp(&right[2]))
}

fn subtract3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn cross3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn collinear3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    orient2([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]) == 0
        && orient2([a[0], a[2]], [b[0], b[2]], [c[0], c[2]]) == 0
        && orient2([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]) == 0
}

fn orient3_points(points: &[Point3], triangle: [usize; 3], point: usize) -> i8 {
    orient3(
        points[triangle[0]].coordinate,
        points[triangle[1]].coordinate,
        points[triangle[2]].coordinate,
        points[point].coordinate,
    )
}

fn orient3_approx(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    orient3_approx_and_permanent(a, b, c, d).0
}

fn orient3_approx_and_permanent(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> (f64, f64) {
    let ad = subtract3(a, d);
    let bd = subtract3(b, d);
    let cd = subtract3(c, d);
    let determinant = -(ad[0] * (bd[1] * cd[2] - bd[2] * cd[1])
        + ad[1] * (bd[2] * cd[0] - bd[0] * cd[2])
        + ad[2] * (bd[0] * cd[1] - bd[1] * cd[0]));
    let permanent = ((bd[1] * cd[2]).abs() + (bd[2] * cd[1]).abs()) * ad[0].abs()
        + ((bd[2] * cd[0]).abs() + (bd[0] * cd[2]).abs()) * ad[1].abs()
        + ((bd[0] * cd[1]).abs() + (bd[1] * cd[0]).abs()) * ad[2].abs();
    (determinant, permanent)
}

/// Exact orientation sign. The fast filter is followed, when necessary, by
/// products of two-term exact coordinate differences, so subtraction roundoff
/// is part of the final expansion rather than being discarded beforehand.
fn orient2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    let acx = a[0] - c[0];
    let acy = a[1] - c[1];
    let bcx = b[0] - c[0];
    let bcy = b[1] - c[1];
    let determinant_left = acx * bcy;
    let determinant_right = acy * bcx;
    let determinant = determinant_left - determinant_right;
    let error_bound =
        3.330_669_062_177_372_2e-16 * (determinant_left.abs() + determinant_right.abs());
    if determinant.abs() > error_bound {
        return if determinant > 0.0 { 1 } else { -1 };
    }
    expansion_sign(&orient2_exact_expansion(a, b, c))
}

fn orient2_exact_expansion(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Vec<f64> {
    let acx = difference_expansion(a[0], c[0]);
    let acy = difference_expansion(a[1], c[1]);
    let bcx = difference_expansion(b[0], c[0]);
    let bcy = difference_expansion(b[1], c[1]);
    let mut expansion = Vec::with_capacity(32);
    append_expansion_product(&mut expansion, &acx, &bcy, 1.0);
    append_expansion_product(&mut expansion, &acy, &bcx, -1.0);
    expansion
}

/// Exact 3D orientation sign with an adaptive filter and subtraction-tail
/// expansion fallback.
fn orient3(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    let (determinant, permanent) = orient3_approx_and_permanent(a, b, c, d);
    let error_bound = 7.771_561_172_376_103e-16 * permanent;
    if determinant.abs() > error_bound {
        return if determinant > 0.0 { 1 } else { -1 };
    }
    expansion_sign(&orient3_exact_expansion(a, b, c, d))
}

fn orient3_exact_expansion(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Vec<f64> {
    let ad: [[f64; 2]; 3] = std::array::from_fn(|axis| difference_expansion(a[axis], d[axis]));
    let bd: [[f64; 2]; 3] = std::array::from_fn(|axis| difference_expansion(b[axis], d[axis]));
    let cd: [[f64; 2]; 3] = std::array::from_fn(|axis| difference_expansion(c[axis], d[axis]));
    // `orient3_approx` is the negative determinant of the three difference
    // rows, so the signs below are the negation of the usual six-term formula.
    let terms = [
        (0, 1, 2, -1.0),
        (1, 2, 0, -1.0),
        (2, 0, 1, -1.0),
        (2, 1, 0, 1.0),
        (1, 0, 2, 1.0),
        (0, 2, 1, 1.0),
    ];
    let mut expansion = Vec::with_capacity(384);
    for (x, y, z, sign) in terms {
        append_expansion_triple(&mut expansion, &ad[x], &bd[y], &cd[z], sign);
    }
    expansion
}

fn difference_expansion(left: f64, right: f64) -> [f64; 2] {
    let (high, low) = two_sum(left, -right);
    [low, high]
}

fn append_expansion_product(expansion: &mut Vec<f64>, left: &[f64], right: &[f64], sign: f64) {
    for &left_component in left {
        for &right_component in right {
            append_product(expansion, left_component, right_component, sign);
        }
    }
}

fn append_expansion_triple(
    expansion: &mut Vec<f64>,
    first: &[f64],
    second: &[f64],
    third: &[f64],
    sign: f64,
) {
    for &first_component in first {
        for &second_component in second {
            for &third_component in third {
                append_triple_product(
                    expansion,
                    first_component,
                    second_component,
                    third_component,
                    sign,
                );
            }
        }
    }
}

fn append_product(expansion: &mut Vec<f64>, left: f64, right: f64, sign: f64) {
    if left == 0.0 || right == 0.0 {
        return;
    }
    let (high, low) = two_product(left, right);
    grow_expansion(expansion, low * sign);
    grow_expansion(expansion, high * sign);
}

fn append_triple_product(expansion: &mut Vec<f64>, first: f64, second: f64, third: f64, sign: f64) {
    if first == 0.0 || second == 0.0 || third == 0.0 {
        return;
    }
    let (product_high, product_low) = two_product(first, second);
    let mut term = Vec::with_capacity(8);
    append_product(&mut term, product_low, third, sign);
    append_product(&mut term, product_high, third, sign);
    for component in term {
        grow_expansion(expansion, component);
    }
}

fn grow_expansion(expansion: &mut Vec<f64>, value: f64) {
    if value == 0.0 {
        return;
    }
    // There is at most one output error per input component, so writes never
    // overtake the unread terms. Keep the same TwoSum order without allocating
    // a replacement vector for every added expansion component.
    let old_len = expansion.len();
    let mut write = 0;
    let mut accumulator = value;
    for read in 0..old_len {
        let component = expansion[read];
        let (sum, error) = two_sum(accumulator, component);
        if error != 0.0 {
            expansion[write] = error;
            write += 1;
        }
        accumulator = sum;
    }
    expansion.truncate(write);
    if accumulator != 0.0 || expansion.is_empty() {
        expansion.push(accumulator);
    }
}

fn expansion_sign(expansion: &[f64]) -> i8 {
    match expansion.iter().rev().find(|&&component| component != 0.0) {
        Some(&component) if component > 0.0 => 1,
        Some(_) => -1,
        None => 0,
    }
}

fn expansion_estimate(expansion: &[f64]) -> f64 {
    expansion.iter().copied().sum()
}

fn signed_expansion_estimate(expansion: &[f64]) -> f64 {
    let sign = expansion_sign(expansion);
    if sign == 0 {
        return 0.0;
    }
    let magnitude = expansion_estimate(expansion).abs();
    if sign > 0 { magnitude } else { -magnitude }
}

fn two_sum(left: f64, right: f64) -> (f64, f64) {
    let sum = left + right;
    let right_virtual = sum - left;
    let left_virtual = sum - right_virtual;
    let right_roundoff = right - right_virtual;
    let left_roundoff = left - left_virtual;
    (sum, left_roundoff + right_roundoff)
}

fn two_product(left: f64, right: f64) -> (f64, f64) {
    let product = left * right;
    let (left_high, left_low) = split(left);
    let (right_high, right_low) = split(right);
    let error = left_low * right_low
        - (((product - left_high * right_high) - left_low * right_high) - left_high * right_low);
    (product, error)
}

fn split(value: f64) -> (f64, f64) {
    let scaled = SPLITTER * value;
    let high = scaled - (scaled - value);
    (high, value - high)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn orient2_f32_for_test(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> i8 {
    orient2(a.map(f64::from), b.map(f64::from), c.map(f64::from))
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn orient3_f32_for_test(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) -> i8 {
    orient3(
        a.map(f64::from),
        b.map(f64::from),
        c.map(f64::from),
        d.map(f64::from),
    )
}

#[cfg(test)]
mod arithmetic_regressions {
    use super::*;

    #[test]
    fn packed_edge_radix_preserves_full_order_at_threshold_and_digit_boundaries() {
        // Edge widths span both sides of 11, 22, 33 and 44 bits, including
        // exact full digits and partial final digits. No vertex allocation.
        for vertex_bits in [5, 6, 11, 12, 16, 17, 22, 23, 24] {
            let vertex_count = 1_usize << vertex_bits;
            let max = vertex_count - 1;
            for count in [0_usize, 1, 3, 32_767, 32_768, 32_769, 65_539] {
                let packing = HullEdgePacking::for_counts(vertex_count, count.div_ceil(3)).unwrap();
                let mut events = (0..count)
                    .map(|index| {
                        // Three appended events per face, exactly the production
                        // precondition. Recurrent keys must retain ascending IDs.
                        let face = index / 3;
                        let (low, high) = match index % 9 {
                            0 => (max - 1, max),
                            1 | 4 => (0, max),
                            2 => (0, 1),
                            3 => (max / 2, max),
                            _ => {
                                // Repeat a bounded key pool across many faces while
                                // exercising every edge digit, including high bits.
                                let key = (face % 257) as u64 * 3 + (index % 3) as u64;
                                let a = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize & max;
                                let b = key.wrapping_mul(0xd1b5_4a32_d192_ed03).rotate_left(19)
                                    as usize
                                    & max;
                                (a.min(b), a.max(b))
                            }
                        };
                        packing.pack(low, high, face)
                    })
                    .collect::<Vec<_>>();
                assert!(
                    events
                        .windows(2)
                        .all(|pair| (pair[0] & packing.face_mask) <= (pair[1] & packing.face_mask))
                );
                let mut expected = events.clone();
                expected.sort_unstable();
                sort_hull_edge_events(&mut events, packing);
                assert_eq!(
                    events, expected,
                    "vertex bits={vertex_bits}, events={count}"
                );
            }
        }
    }

    #[test]
    fn packed_edge_radix_preserves_a_large_complete_hull() {
        let count = 6_000;
        let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let input = (0..count)
            .map(|index| {
                let z = 1.0 - 2.0 * (index as f64 + 0.5) / count as f64;
                let radius = (1.0 - z * z).sqrt();
                let angle = golden_angle * index as f64;
                [
                    (radius * angle.cos()) as f32,
                    (radius * angle.sin()) as f32,
                    z as f32,
                ]
            })
            .collect::<Vec<_>>();
        let (points, _) = prepare_3d(&input, ConvexHullOptions::default()).unwrap();
        let last = points.len() - 1;
        let third = farthest_from_line(&points, 0, last).unwrap();
        let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
        let simplex = [0, last, third, fourth];
        let faces = conflict_hull(&points, simplex);
        assert!(faces.len() * 3 >= 32_768, "exercise the radix path");
        packed_edges_test_facets(&points, &faces, "large spherical point set");
        let old_keys = discover_facets_from_faces_impl::<false>(&points, &faces);
        let new_keys = discover_facets_from_faces_impl::<true>(&points, &faces);
        let old = assemble_solid(&points, &old_keys, simplex).unwrap();
        let new = assemble_solid_owned(&points, new_keys, simplex).unwrap();
        assert_eq!(new, old, "complete mesh and all source/facet provenance");
        assert!(
            solid_is_valid(&new.0),
            "no repair can conceal an invalid hull"
        );
    }

    fn packed_edges_test_order(vertex_count: usize, face_count: usize) {
        let packing = HullEdgePacking::for_counts(vertex_count, face_count).unwrap();
        let vertex_max = vertex_count.saturating_sub(1);
        let face_max = face_count.saturating_sub(1);
        let mut tuples = Vec::new();
        for low in [0, vertex_max / 2, vertex_max] {
            for high in [low, vertex_max] {
                for face in [0, face_max / 2, face_max] {
                    tuples.push((((low as u64) << 32) | high as u64, face));
                }
            }
        }
        tuples.reverse();
        let mut packed = tuples
            .iter()
            .map(|&(edge, face)| {
                let low = (edge >> 32) as usize;
                let high = edge as u32 as usize;
                let value = packing.pack(low, high, face);
                // Decode independently, including the largest legal IDs.
                assert_eq!((value & packing.face_mask) as usize, face);
                let endpoints = value >> packing.face_bits;
                assert_eq!((endpoints & packing.vertex_mask) as usize, high);
                assert_eq!((endpoints >> packing.vertex_bits) as usize, low);
                value
            })
            .collect::<Vec<_>>();
        tuples.sort_unstable();
        packed.sort_unstable();
        let decoded = packed
            .into_iter()
            .map(|value| {
                let face = (value & packing.face_mask) as usize;
                let endpoints = value >> packing.face_bits;
                let high = endpoints & packing.vertex_mask;
                let low = endpoints >> packing.vertex_bits;
                ((low << 32) | high, face)
            })
            .collect::<Vec<_>>();
        assert_eq!(decoded, tuples, "counts {vertex_count}/{face_count}");
    }

    #[test]
    fn packed_edges_round_trip_and_sort_match_tuple_bit_boundaries() {
        for count in [0, 1, 2] {
            let packing = HullEdgePacking::for_counts(count, count).unwrap();
            assert_eq!(packing.vertex_bits, 1);
            assert_eq!(packing.face_bits, 1);
            assert_eq!(packing.vertex_mask, 1);
            assert_eq!(packing.face_mask, 1);
        }
        for bits in 1..=30 {
            let count = 1_usize << bits;
            let exact = HullEdgePacking::for_counts(count, 2).unwrap();
            assert_eq!(exact.vertex_bits, bits);
            assert_eq!(exact.vertex_mask, (1_u64 << bits) - 1);
            let next = HullEdgePacking::for_counts(count + 1, 2).unwrap();
            assert_eq!(next.vertex_bits, bits + 1);
            packed_edges_test_order(count, 2);
            packed_edges_test_order(count + 1, 2);
            let face = HullEdgePacking::for_counts(2, count).unwrap();
            assert_eq!(face.face_bits, bits);
            assert_eq!(face.face_mask, (1_u64 << bits) - 1);
            assert_eq!(
                HullEdgePacking::for_counts(2, count + 1).unwrap().face_bits,
                bits + 1
            );
            packed_edges_test_order(2, count + 1);
        }
        // 31 + 31 + 2 = 64: exercise bit 63 and a completely occupied u64.
        // The count fits 32-bit usize too, and allocates no vertices/faces.
        let vertices = 1_usize << 31;
        let exact64 = HullEdgePacking::for_counts(vertices, 4).unwrap();
        assert_eq!(exact64.pack(vertices - 1, vertices - 1, 3), u64::MAX);
        packed_edges_test_order(vertices, 2); // 63 bits
        packed_edges_test_order(vertices, 4); // 64 bits
        assert!(HullEdgePacking::for_counts(vertices, 5).is_none()); // 65 bits
        assert!(HullEdgePacking::for_counts(vertices + 1, 1).is_none());
        assert!(HullEdgePacking::for_counts(usize::MAX, usize::MAX).is_none());
        #[cfg(target_pointer_width = "64")]
        {
            let faces = 1_usize << 62;
            let widest_face = HullEdgePacking::for_counts(2, faces).unwrap();
            assert_eq!(widest_face.face_bits, 62);
            assert_eq!(widest_face.pack(1, 1, faces - 1), u64::MAX);
            packed_edges_test_order(2, faces);
            assert!(HullEdgePacking::for_counts(2, faces + 1).is_none());
        }
    }

    fn packed_edges_test_facets(points: &[Point3], faces: &[Face], label: &str) {
        let expected = discover_facets_from_faces_impl::<false>(points, faces);
        assert_eq!(
            discover_facets_from_faces_impl::<true>(points, faces),
            expected,
            "{label}"
        );
        assert_eq!(
            discover_facets_from_faces(points, faces),
            expected,
            "public: {label}"
        );
        let mut reordered = faces.iter().map(|face| Face(face.0)).collect::<Vec<_>>();
        reordered.reverse();
        for (index, face) in reordered.iter_mut().enumerate() {
            face.0.rotate_left(index % 3);
        }
        assert_eq!(
            discover_facets_from_faces_impl::<false>(points, &reordered),
            expected
        );
        assert_eq!(
            discover_facets_from_faces_impl::<true>(points, &reordered),
            expected
        );
        // Deterministic face permutation and inverted winding do not alter the
        // undirected edge counts or exact coplanarity relation.
        let mut state = 0x192e_6a34_b867_05df_u64;
        for index in (1..reordered.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            reordered.swap(index, state as usize % (index + 1));
        }
        for face in &mut reordered {
            face.0.swap(0, 1);
        }
        assert_eq!(
            discover_facets_from_faces_impl::<false>(points, &reordered),
            expected
        );
        assert_eq!(
            discover_facets_from_faces_impl::<true>(points, &reordered),
            expected
        );
    }

    #[test]
    fn packed_edges_preserve_random_and_extreme_coplanar_hull_facets() {
        let mut inputs = Vec::new();
        let mut state = 0x57d0_3481_992a_6bfe_u64;
        for count in [32, 129, 513] {
            let mut input = (0..count)
                .map(|_| {
                    std::array::from_fn(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        ((state >> 32) % 2_001) as f32 - 1_000.0
                    })
                })
                .collect::<Vec<[f32; 3]>>();
            input.extend([input[3], input[7]]);
            inputs.push(input);
        }
        for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, 1.0e30, f32::MAX] {
            inputs.push(prefilter_bypass_test_corners(scale));
        }
        for (index, input) in inputs.iter().enumerate() {
            let (points, _) = prepare_3d(input, ConvexHullOptions::default()).unwrap();
            let last = points.len() - 1;
            let third = farthest_from_line(&points, 0, last).unwrap();
            let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
            let faces = conflict_hull(&points, [0, last, third, fourth]);
            if index >= 3 {
                assert_eq!(
                    discover_facets_from_faces_impl::<false>(&points, &faces).len(),
                    6
                );
            }
            packed_edges_test_facets(&points, &faces, &format!("fixture {index}"));
        }
    }

    #[test]
    fn packed_edges_preserve_empty_duplicate_and_non_manifold_incidence() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.5, 1.0, 0.0],
        ]
        .into_iter()
        .enumerate()
        .map(|(source, coordinate)| Point3 { coordinate, source })
        .collect::<Vec<_>>();
        packed_edges_test_facets(&[], &[], "empty input");
        packed_edges_test_facets(&points, &[], "no faces");
        let pair = [Face([0, 1, 2]), Face([1, 0, 3])];
        assert_eq!(
            discover_facets_from_faces_impl::<false>(&points, &pair),
            vec![vec![0, 1, 2, 3]]
        );
        packed_edges_test_facets(&points, &pair, "open coplanar pair");
        let duplicated = [Face([0, 1, 2]), Face([0, 1, 2])];
        assert_eq!(
            discover_facets_from_faces_impl::<false>(&points, &duplicated),
            vec![vec![0, 1, 2]]
        );
        packed_edges_test_facets(&points, &duplicated, "duplicate facets");
        let non_manifold = [Face([0, 1, 2]), Face([1, 0, 3]), Face([0, 1, 4])];
        // The existing contract merges only edges of incidence exactly two.
        assert_eq!(
            discover_facets_from_faces_impl::<false>(&points, &non_manifold),
            vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 4]]
        );
        packed_edges_test_facets(&points, &non_manifold, "three owners of one edge");
    }

    fn prefilter_bypass_test_finish<Q: HullCandidateQueue>(
        points: Vec<Point3>,
        mut disposition: Vec<InputPointDisposition>,
        simplex: [usize; 4],
    ) -> ConvexHull3d {
        let faces = conflict_hull_scheduled::<true, false, Q>(&points, simplex);
        let keys = discover_facets_from_faces(&points, &faces);
        let (mesh, vertex_sources, facets, triangle_facets) =
            assemble_solid_owned(&points, keys, simplex).unwrap();
        // Deliberately do not use finish_solid_3d: exhaustive repair must neither
        // conceal an invalid direct result nor run on a 65k-point fixture.
        assert!(solid_is_valid(&mesh), "direct pipeline requires no repair");
        mark_hull_sources(&mut disposition, &vertex_sources).unwrap();
        ConvexHull3d {
            geometry: ConvexHull3dGeometry::Solid(mesh),
            vertex_sources,
            input_disposition: disposition,
            facets,
            triangle_facets,
            planar_normal: None,
        }
    }

    fn prefilter_bypass_test_pipeline(
        points: Vec<Point3>,
        disposition: Vec<InputPointDisposition>,
        simplex: [usize; 4],
        legacy: bool,
    ) -> (ConvexHull3d, usize, bool) {
        let bypass = !legacy
            && points.len() >= PARTITION_HULL_MIN_POINTS
            && rayon::current_num_threads() > 1;
        // The legacy branch is the former pipeline exactly: always coarse,
        // then choose partition/stack using the post-coarse count.
        let (points, simplex) = if bypass {
            (points, simplex)
        } else {
            prefilter_solid_points(points, simplex)
        };
        let before_partition = points.len();
        let partitioned =
            points.len() >= PARTITION_HULL_MIN_POINTS && rayon::current_num_threads() > 1;
        let hull = if partitioned {
            let (points, simplex) = prefilter_partition_hulls(points, simplex);
            prefilter_bypass_test_finish::<Vec<HeapCandidate>>(points, disposition, simplex)
        } else {
            prefilter_bypass_test_finish::<BinaryHeap<HeapCandidate>>(points, disposition, simplex)
        };
        (hull, before_partition, partitioned)
    }

    fn prefilter_bypass_test_corners(side: f32) -> Vec<[f32; 3]> {
        let mut input = Vec::new();
        for x in [-side, side] {
            for y in [-side, side] {
                for z in [-side, side] {
                    input.push([x, y, z]);
                }
            }
        }
        input
    }

    fn prefilter_bypass_test_reorder_and_duplicate(input: &mut Vec<[f32; 3]>) -> usize {
        // Deterministically permute original source IDs away from coordinate
        // order. Compare each reordered input against its own legacy provenance,
        // not against source IDs from the unpermuted cloud.
        let mut state = 0x7c16_50e9_a342_8bdf_u64;
        for index in (1..input.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            input.swap(index, (state as usize) % (index + 1));
        }
        let original_len = input.len();
        input.extend_from_within(..64);
        // Both fixture families include the origin. This must remain a duplicate
        // with canonical positive-zero storage, even when its source has moved.
        input.push([-0.0; 3]);
        original_len
    }

    fn prefilter_bypass_test_compare(
        input: &[[f32; 3]],
        expected_unique: usize,
        appended_at: usize,
        boundary: Option<bool>,
        label: &str,
    ) {
        let options = ConvexHullOptions::default();
        let mut serial = None;
        for threads in [1, 4] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let (points, disposition) = prepare_3d(input, options).unwrap();
                    assert_eq!(points.len(), expected_unique, "{label}");
                    let last = points.len() - 1;
                    let third = farthest_from_line(&points, 0, last).unwrap();
                    let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
                    let simplex = [0, last, third, fourth];
                    let (legacy, old_count, old_partitioned) = prefilter_bypass_test_pipeline(
                        points.clone(),
                        disposition.clone(),
                        simplex,
                        true,
                    );
                    let (direct, new_count, new_partitioned) =
                        prefilter_bypass_test_pipeline(points, disposition, simplex, false);
                    if boundary == Some(true) {
                        assert!(old_count >= PARTITION_HULL_MIN_POINTS);
                    } else if boundary == Some(false) {
                        assert_eq!(old_count, 8, "strict interior must be discarded");
                    }
                    assert_eq!(
                        old_partitioned,
                        old_count >= PARTITION_HULL_MIN_POINTS && threads > 1,
                        "{label}"
                    );
                    assert_eq!(
                        new_partitioned,
                        expected_unique >= PARTITION_HULL_MIN_POINTS && threads > 1,
                        "{label}"
                    );
                    if new_partitioned {
                        assert_eq!(new_count, expected_unique, "new path bypassed coarse");
                    } else {
                        assert_eq!(new_count, old_count);
                    }
                    // Full equality includes geometry/triangles, first-source IDs,
                    // all marked dispositions, facet source_points/perimeters,
                    // triangle_facets, and planar_normal.
                    assert_eq!(
                        direct, legacy,
                        "direct pipelines: {label}, workers={threads}"
                    );
                    let public = convex_hull_3d(input, options).unwrap();
                    assert_eq!(public, direct, "public path: {label}, workers={threads}");
                    assert_eq!(public.vertex_sources.len(), 8);
                    assert_eq!(public.facets.len(), 6);
                    for index in 0..64 {
                        assert_eq!(
                            public.input_disposition[appended_at + index],
                            InputPointDisposition::DuplicateOf(index),
                            "first input source must win: {label}"
                        );
                    }
                    let zero_source = input.iter().position(|point| *point == [0.0; 3]).unwrap();
                    assert_eq!(
                        public.input_disposition[input.len() - 1],
                        InputPointDisposition::DuplicateOf(zero_source)
                    );
                    for (&source, point) in public.vertex_sources.iter().zip(public.vertices()) {
                        assert_eq!(
                            point.map(f32::to_bits),
                            input[source].map(canonical_zero).map(f32::to_bits)
                        );
                    }
                    public
                });
            if let Some(expected) = &serial {
                assert_eq!(&actual, expected, "worker-count equality: {label}");
            } else {
                // Twelve output triangles only: all-point exact-sign containment
                // is bounded linear work, not exhaustive support-plane discovery.
                let mesh = actual.mesh().unwrap();
                for &[a, b, c] in mesh.triangles() {
                    let [a, b, c] =
                        [a, b, c].map(|index| mesh.vertices()[index as usize].map(f64::from));
                    for (source, point) in input.iter().enumerate() {
                        assert!(
                            orient3(a, b, c, point.map(f64::from)) <= 0,
                            "excluded source {source}: {label}"
                        );
                    }
                }
                serial = Some(actual);
            }
        }
    }

    #[test]
    fn coarse_prefilter_bypass_matches_old_public_hull_and_provenance() {
        assert_eq!(
            PARTITION_HULL_MIN_POINTS, 65_536,
            "keep boundary fixture explicit"
        );
        for count in [65_535, 65_536] {
            let mut input = prefilter_bypass_test_corners(256.0);
            for index in 0..(count - 8) {
                input.push([
                    (index % 251) as f32 - 125.0,
                    ((index / 251) % 251) as f32 - 125.0,
                    (index / (251 * 251)) as f32,
                ]);
            }
            // All interior points are distinct and strictly inside the cube.
            // On four workers, exactly 65,536 unique points now partition even
            // though the legacy coarse pass would reduce the cloud to eight.
            let appended_at = prefilter_bypass_test_reorder_and_duplicate(&mut input);
            assert!(input.len() > PARTITION_HULL_MIN_POINTS);
            prefilter_bypass_test_compare(
                &input,
                count,
                appended_at,
                Some(false),
                "interior threshold with reordered duplicates",
            );
        }

        let mut boundary = prefilter_bypass_test_corners(128.0);
        for a in -52_i32..=52 {
            for b in -52_i32..=52 {
                for side in [-128.0, 128.0] {
                    boundary.extend([
                        [side, a as f32, b as f32],
                        [a as f32, side, b as f32],
                        [a as f32, b as f32, side],
                    ]);
                }
            }
        }
        boundary.push([0.0; 3]);
        // 66,158 boundary points plus the origin. Face interiors do not overlap;
        // exact coplanar retention keeps the legacy path above the threshold.
        let count = boundary.len();
        assert_eq!(count, 66_159);
        let appended_at = prefilter_bypass_test_reorder_and_duplicate(&mut boundary);
        prefilter_bypass_test_compare(
            &boundary,
            count,
            appended_at,
            Some(true),
            "dense coplanar boundary and directional ties",
        );

        let large = 1.0e30_f32;
        let tiny = f32::from_bits(1);
        let mut thin = prefilter_bypass_test_corners(1.0)
            .into_iter()
            .map(|[x, y, z]| [x * large, y * large, z * tiny])
            .collect::<Vec<_>>();
        for index in 0..(65_536 - 8) {
            thin.push([
                ((index % 509) as f32 - 254.0) * (large / 512.0),
                ((index / 509) as f32 - 128.0) * (large / 256.0),
                0.0,
            ]);
        }
        // Distinct strict-interior xy points, including the origin, between
        // two minimum-subnormal-thickness exterior planes. Mixed-scale support
        // scores can tie, so do not assume the coarse pass retains only corners.
        let appended_at = prefilter_bypass_test_reorder_and_duplicate(&mut thin);
        prefilter_bypass_test_compare(
            &thin,
            65_536,
            appended_at,
            None,
            "mixed-scale thin exterior with dense interior",
        );
    }

    #[test]
    fn owned_solid_assembly_matches_borrowed_mesh_and_all_provenance() {
        fn compare(input: &[[f32; 3]], label: &str, require_polygon: bool) {
            let (points, _) = prepare_3d(input, ConvexHullOptions::default()).unwrap();
            let last = points.len() - 1;
            let third = farthest_from_line(&points, 0, last).unwrap();
            let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
            let simplex = [0, last, third, fourth];
            let faces = conflict_hull(&points, simplex);
            let keys = discover_facets_from_faces(&points, &faces);
            if require_polygon {
                assert!(
                    keys.iter().any(|key| key.len() > 3),
                    "polygon path: {label}"
                );
            } else {
                assert!(
                    keys.iter().any(|key| key.len() == 3),
                    "triangle reuse path: {label}"
                );
            }
            let borrowed = assemble_solid(&points, &keys, simplex).unwrap();
            let owned = assemble_solid_owned(&points, keys, simplex).unwrap();
            // SolidAssembly tuple equality covers mesh storage, source indices,
            // facet vertex/source permutations and ranges, and triangle-facet IDs.
            assert_eq!(owned, borrowed, "full SolidAssembly differential: {label}");
            assert!(solid_is_valid(&owned.0));
            // Source identifiers must refer to the original input, not the sorted
            // point indices or the in-place remapped output mesh vertex indices.
            for (vertex, &source) in owned.1.iter().enumerate() {
                assert_eq!(
                    owned.0.vertices()[vertex],
                    input[source].map(canonical_zero)
                );
            }
            for facet in &owned.2 {
                assert_eq!(facet.vertices.len(), facet.source_points.len());
                for (&vertex, &source) in facet.vertices.iter().zip(&facet.source_points) {
                    assert_eq!(source, owned.1[vertex as usize]);
                }
            }
        }

        let mut state = 0x243f_6a88_85a3_08d3_u64;
        let mut random = (0..128)
            .map(|_| {
                std::array::from_fn(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (((state >> 32) % 2_049) as i32 - 1_024) as f32
                })
            })
            .collect::<Vec<[f32; 3]>>();
        random.extend([random[17], random[31]]);
        random.reverse();
        compare(
            &random,
            "random triangular facets with reordered duplicate sources",
            false,
        );

        let mut cube = Vec::new();
        for x in -3_i32..=3 {
            for y in -3_i32..=3 {
                for z in -3_i32..=3 {
                    if x.abs() == 3 || y.abs() == 3 || z.abs() == 3 {
                        cube.push([x as f32, y as f32, z as f32]);
                    }
                }
            }
        }
        cube.extend([cube[0], [0.0; 3], [-0.0; 3]]);
        cube.reverse();
        compare(
            &cube,
            "coplanar cube perimeters and collinear edge sources",
            true,
        );

        let large = 1.0e30_f32;
        let mixed = [
            [1.0, 0.0, 0.0],
            [large, large, large],
            [0.0, -1.0, 0.0],
            [large, -large, large],
            [-1.0, 0.0, 0.0],
            [2.0 * large, 0.0, 2.0 * large],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [1.0, 0.0, 0.0],
        ];
        compare(
            &mixed,
            "mixed-scale tilted hull with noncanonical source order",
            false,
        );
    }

    fn hull_topology_test_old_structural(mesh: &Mesh) -> bool {
        let topology = mesh.topology_report();
        topology.boundary_edges == 0
            && topology.non_manifold_edges == 0
            && topology.orientation_conflicts == 0
            && topology.unreferenced_vertices == 0
    }

    fn hull_topology_test_old_full(mesh: &Mesh) -> bool {
        let topology = mesh.topology_report();
        topology.boundary_edges == 0
            && topology.non_manifold_edges == 0
            && topology.orientation_conflicts == 0
            && topology.unreferenced_vertices == 0
            && translated_signed_volume_sign(mesh) > 0
            && mesh.triangles().iter().all(|&[a, b, c]| {
                let point = |index: u32| mesh.vertices()[index as usize].map(f64::from);
                !collinear3(point(a), point(b), point(c))
            })
    }

    fn hull_topology_test_compare(mesh: &Mesh, structural: bool, full: bool, label: &str) {
        let old_structural = hull_topology_test_old_structural(mesh);
        let old_full = hull_topology_test_old_full(mesh);
        assert_eq!(
            old_structural, structural,
            "old structural fixture expectation: {label}"
        );
        assert_eq!(old_full, full, "old full fixture expectation: {label}");
        assert_eq!(
            hull_topology_is_valid(mesh),
            old_structural,
            "structural differential: {label}"
        );
        assert_eq!(
            solid_is_valid(mesh),
            old_full,
            "full predicate differential: {label}"
        );
    }

    fn hull_topology_test_tetrahedron() -> Mesh {
        Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        )
        .unwrap()
    }

    #[test]
    fn hull_topology_mask_matches_report_for_closed_and_corrupted_incidence() {
        let tetrahedron = hull_topology_test_tetrahedron();
        let vertices = tetrahedron.vertices().to_vec();
        let triangles = tetrahedron.triangles().to_vec();
        hull_topology_test_compare(&tetrahedron, true, true, "outward tetrahedron");

        let reversed = triangles.iter().map(|&[a, b, c]| [a, c, b]).collect();
        let mesh = Mesh::new(vertices.clone(), reversed).unwrap();
        hull_topology_test_compare(&mesh, true, false, "entire winding reversed");

        let mut single_reversed = triangles.clone();
        single_reversed[0].swap(1, 2);
        let mesh = Mesh::new(vertices.clone(), single_reversed).unwrap();
        hull_topology_test_compare(&mesh, false, false, "two same-direction edge uses");

        let mut missing = triangles.clone();
        missing.pop();
        let mesh = Mesh::new(vertices.clone(), missing).unwrap();
        hull_topology_test_compare(&mesh, false, false, "boundary after removing one face");

        let mut duplicate = triangles.clone();
        duplicate.push(triangles[0]);
        let mesh = Mesh::new(vertices.clone(), duplicate).unwrap();
        hull_topology_test_compare(&mesh, false, false, "three uses on duplicated-face edges");

        for copies in [2, 3] {
            let repeated = (0..copies)
                .flat_map(|_| triangles.iter().copied())
                .collect();
            let mesh = Mesh::new(vertices.clone(), repeated).unwrap();
            // Every edge has balanced orientation but FOUR/SIX uses. Removing a
            // map entry after its second use would wrongly allow these to pass.
            hull_topology_test_compare(&mesh, false, false, "balanced nonmanifold repeated shells");
        }

        let mut unused = vertices.clone();
        unused.push([10.0, 10.0, 10.0]);
        let mesh = Mesh::new(unused, triangles.clone()).unwrap();
        hull_topology_test_compare(&mesh, false, false, "unreferenced vertex");

        let mut repeated_index = triangles;
        repeated_index.push([0, 0, 1]);
        let mesh = Mesh::new(vertices, repeated_index).unwrap();
        hull_topology_test_compare(&mesh, false, false, "self-edge/repeated-index face");
    }

    #[test]
    fn hull_topology_specialization_retains_exact_collinearity_and_thin_volume_semantics() {
        let tetrahedron = hull_topology_test_tetrahedron();
        let mut vertices = tetrahedron.vertices().to_vec();
        vertices.push([0.5, 0.0, 0.0]);
        let mut triangles = tetrahedron.triangles()[1..].to_vec();
        triangles.extend([[0, 2, 4], [2, 1, 4], [1, 0, 4]]);
        let collinear_face = Mesh::new(vertices, triangles).unwrap();
        // The degenerate fan child is structurally paired and volume stays positive,
        // so only the retained final exact-collinearity check should reject it.
        assert!(translated_signed_volume_sign(&collinear_face) > 0);
        hull_topology_test_compare(
            &collinear_face,
            true,
            false,
            "positive-volume shell with collinear face",
        );

        let flat = Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            tetrahedron.triangles().to_vec(),
        )
        .unwrap();
        hull_topology_test_compare(&flat, true, false, "closed incidence but zero volume");

        let thin = Mesh::new(
            vec![
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, f32::from_bits(1)],
            ],
            tetrahedron.triangles().to_vec(),
        )
        .unwrap();
        assert!(
            thin.topology_report().degenerate_triangles > 0,
            "the ignored relative-area diagnostic must differ from exact noncollinearity"
        );
        hull_topology_test_compare(
            &thin,
            true,
            true,
            "minimum-subnormal thickness is exactly volumetric",
        );

        for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX] {
            let mesh = Mesh::new(
                vec![
                    [0.0; 3],
                    [scale, 0.0, 0.0],
                    [0.0, scale, 0.0],
                    [0.0, 0.0, scale],
                ],
                tetrahedron.triangles().to_vec(),
            )
            .unwrap();
            hull_topology_test_compare(&mesh, true, true, "uniform finite-f32 scale extremes");
        }
    }

    #[test]
    fn hull_topology_mask_matches_report_on_deterministic_valid_hulls() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for fixture in 0..6 {
            let mut input = vec![
                [-32.0, 0.0, 0.0],
                [32.0, 0.0, 0.0],
                [0.0, -32.0, 0.0],
                [0.0, 32.0, 0.0],
                [0.0, 0.0, -32.0],
                [0.0, 0.0, 32.0],
            ];
            input.extend((0..96).map(|_| {
                std::array::from_fn(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (((state >> 32) % 49) as i32 - 24) as f32
                })
            }));
            let hull = convex_hull_3d(&input, ConvexHullOptions::default()).unwrap();
            let mesh = hull.mesh().unwrap();
            hull_topology_test_compare(mesh, true, true, "deterministic random hull");
            // Edge accounting must be independent of triangle order/cyclic encoding.
            let triangles = mesh
                .triangles()
                .iter()
                .rev()
                .enumerate()
                .map(|(index, &[a, b, c])| match (index + fixture) % 3 {
                    0 => [a, b, c],
                    1 => [b, c, a],
                    _ => [c, a, b],
                })
                .collect();
            let reordered = Mesh::new(mesh.vertices().to_vec(), triangles).unwrap();
            hull_topology_test_compare(
                &reordered,
                true,
                true,
                "reordered/cyclically rotated random hull",
            );
        }
    }

    #[test]
    fn partitioned_depth_first_public_path_matches_serial_on_a_dense_cube_boundary() {
        let mut input = Vec::new();
        for a in -128_i32..=128 {
            for b in -128_i32..=128 {
                for side in [-128.0, 128.0] {
                    input.extend([
                        [side, a as f32, b as f32],
                        [a as f32, side, b as f32],
                        [a as f32, b as f32, side],
                    ]);
                }
            }
        }
        let options = ConvexHullOptions::default();
        let (prepared, _) = prepare_3d(&input, options).unwrap();
        let last = prepared.len() - 1;
        let third = farthest_from_line(&prepared, 0, last).unwrap();
        let fourth = farthest_from_plane(&prepared, 0, last, third).unwrap();
        let (coarse, _) = prefilter_solid_points(prepared, [0, last, third, fourth]);
        assert!(coarse.len() >= PARTITION_HULL_MIN_POINTS);
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| convex_hull_3d(&input, options).unwrap())
        };
        let serial = run(1);
        let parallel = run(4);
        assert_eq!(parallel, serial);
        assert_eq!(parallel.vertex_sources.len(), 8);
    }

    fn scheduling_test_hull<const AUDIT: bool, Q: HullCandidateQueue>(
        input: &[[f32; 3]],
    ) -> ConvexHull3d {
        let (points, mut disposition) = prepare_3d(input, ConvexHullOptions::default()).unwrap();
        let last = points.len() - 1;
        let third = farthest_from_line(&points, 0, last).unwrap();
        let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
        let simplex = [0, last, third, fourth];
        let faces = conflict_hull_scheduled::<true, AUDIT, Q>(&points, simplex);
        let keys = discover_facets_from_faces(&points, &faces);
        // Assemble directly: finish_solid_3d's repair fallback must not conceal a
        // scheduler regression before the differential/completeness assertions.
        let (mesh, vertex_sources, facets, triangle_facets) =
            assemble_solid(&points, &keys, simplex).unwrap();
        assert!(solid_is_valid(&mesh));

        // Exact-sign all-point halfspaces establish containment, which a closed
        // mesh/topology check alone cannot establish. This uses the shared adaptive
        // exact predicate, not an independent arithmetic oracle.
        for (triangle_id, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let a = mesh.vertices()[a as usize].map(f64::from);
            let b = mesh.vertices()[b as usize].map(f64::from);
            let c = mesh.vertices()[c as usize].map(f64::from);
            for point in &points {
                assert!(
                    orient3(a, b, c, point.coordinate) <= 0,
                    "triangle {triangle_id} excludes input source {}",
                    point.source
                );
            }
        }
        mark_hull_sources(&mut disposition, &vertex_sources).unwrap();
        ConvexHull3d {
            geometry: ConvexHull3dGeometry::Solid(mesh),
            vertex_sources,
            input_disposition: disposition,
            facets,
            triangle_facets,
            planar_normal: None,
        }
    }

    fn compare_scheduling_test_hulls<const AUDIT: bool>(input: &[[f32; 3]], label: &str) {
        let expected = scheduling_test_hull::<AUDIT, BinaryHeap<HeapCandidate>>(input);
        for threads in [1, 4] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| scheduling_test_hull::<AUDIT, Vec<HeapCandidate>>(input));
            // ConvexHull3d equality includes exact mesh storage, source indices,
            // marked dispositions, facet perimeters/provenance and triangle facets.
            assert_eq!(actual, expected, "fixture={label}, threads={threads}");
        }
    }

    #[test]
    fn depth_first_hulls_match_heap_output_on_clouds_and_coplanar_ties() {
        let mut state = 0xa076_1d64_78bd_642f_u64;
        let mut random = (0..768)
            .map(|_| {
                std::array::from_fn(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (((state >> 32) % 2_049) as i32 - 1_024) as f32
                })
            })
            .collect::<Vec<[f32; 3]>>();
        random.extend([random[17], random[101]]);
        compare_scheduling_test_hulls::<true>(&random, "integer cloud and duplicate provenance");

        let mut curved = Vec::new();
        for x in -6_i32..=6 {
            for y in -6_i32..=6 {
                let z = 100 - x * x - y * y;
                curved.push([x as f32, y as f32, z as f32]);
                curved.push([x as f32, y as f32, -z as f32]);
                curved.push([x as f32, y as f32, 0.0]);
            }
        }
        compare_scheduling_test_hulls::<true>(
            &curved,
            "symmetric extrema and coplanar side facets",
        );

        let mut cube = Vec::new();
        for x in -4_i32..=4 {
            for y in -4_i32..=4 {
                for z in -4_i32..=4 {
                    if x.abs() == 4 || y.abs() == 4 || z.abs() == 4 {
                        cube.push([x as f32, y as f32, z as f32]);
                    }
                }
            }
        }
        cube.extend([[0.0; 3], [-0.0; 3], cube[0]]);
        compare_scheduling_test_hulls::<true>(
            &cube,
            "coplanar cube, collinear edges, canonical zero",
        );
    }

    #[test]
    fn depth_first_hulls_preserve_thin_and_mixed_scale_volumes() {
        let tiny = f32::from_bits(1);
        let large = 1.0e30_f32;
        let fixtures: Vec<(&str, Vec<[f32; 3]>)> = vec![
            (
                "minimum-subnormal thickness",
                vec![
                    [-1.0, -1.0, 0.0],
                    [1.0, -1.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [-1.0, 1.0, 0.0],
                    [0.0, 0.0, tiny],
                    [0.0, 0.0, -tiny],
                    [0.0; 3],
                    [1.0, 1.0, 0.0],
                ],
            ),
            (
                "tilted mixed-scale cancellation",
                vec![
                    [large, large, large],
                    [large, -large, large],
                    [2.0 * large, 0.0, 2.0 * large],
                    [0.0; 3],
                    [1.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                ],
            ),
            (
                "maximum-finite width with subnormal thickness",
                vec![
                    [-f32::MAX, 0.0, 0.0],
                    [f32::MAX, 0.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, tiny],
                    [0.0, 0.0, -tiny],
                    [0.0; 3],
                ],
            ),
        ];
        for (label, input) in fixtures {
            // Tiny fixtures need not recycle; they still get solid validity and
            // exact all-point containment checks inside scheduling_test_hull.
            compare_scheduling_test_hulls::<false>(&input, label);
            let stack = scheduling_test_hull::<false, Vec<HeapCandidate>>(&input);
            let exhaustive =
                convex_hull_3d_support_plane_cross_check(&input, ConvexHullOptions::default())
                    .unwrap();
            assert_eq!(
                stack.mesh(),
                Some(&exhaustive),
                "exhaustive cross-check: {label}"
            );
        }
    }

    #[test]
    fn depth_first_queue_preserves_local_farthest_and_rejects_stale_incarnations() {
        let points = [
            Point3 {
                coordinate: [0.0, 0.0, 0.0],
                source: 0,
            },
            Point3 {
                coordinate: [1.0, 0.0, 0.0],
                source: 1,
            },
            Point3 {
                coordinate: [0.0, 1.0, 0.0],
                source: 2,
            },
            Point3 {
                coordinate: [0.0, 0.0, 1.0],
                source: 3,
            },
            Point3 {
                coordinate: [0.0, 0.0, 2.0],
                source: 4,
            },
        ];
        let mut faces = vec![
            conflict_face(&points, [0, 1, 2]),
            conflict_face(&points, [0, 1, 2]),
        ];
        faces[0].birth_id = 10;
        faces[0].outside.extend([3, 4]);
        faces[1].birth_id = 11;
        faces[1].outside.push(3);
        let mut stack = Vec::<HeapCandidate>::new();
        refresh_farthest(&points, &mut faces, 0, &mut stack);
        refresh_farthest(&points, &mut faces, 1, &mut stack);
        assert_eq!(
            stack[0].point, 4,
            "each face still selects its own farthest point"
        );
        assert_eq!(pop_farthest(&mut stack, &faces), Some((3, 1)));
        assert_eq!(pop_farthest(&mut stack, &faces), Some((4, 0)));

        // Keep an older active branch pending while a newer slot is reused.
        stack.enqueue(HeapCandidate {
            distance: 2.0,
            point: 4,
            face: 0,
            birth_id: 10,
        });
        faces[1].birth_id = 13;
        stack.enqueue(HeapCandidate {
            distance: 1.0,
            point: 3,
            face: 1,
            birth_id: 13,
        });
        stack.enqueue(HeapCandidate {
            distance: 100.0,
            point: 4,
            face: 1,
            birth_id: 11,
        });
        stack.enqueue(HeapCandidate {
            distance: 100.0,
            point: 3,
            face: 1,
            birth_id: 12,
        });
        assert_eq!(pop_farthest(&mut stack, &faces), Some((3, 1)));
        faces[1].active = false;
        stack.enqueue(HeapCandidate {
            distance: 100.0,
            point: 3,
            face: 1,
            birth_id: 13,
        });
        assert_eq!(pop_farthest(&mut stack, &faces), Some((4, 0)));
        assert_eq!(pop_farthest(&mut stack, &faces), None);
    }

    #[test]
    fn recycled_face_heap_rejects_stale_births_even_when_slot_is_active() {
        let points = [
            Point3 {
                coordinate: [0.0, 0.0, 0.0],
                source: 0,
            },
            Point3 {
                coordinate: [1.0, 0.0, 0.0],
                source: 1,
            },
            Point3 {
                coordinate: [0.0, 1.0, 0.0],
                source: 2,
            },
            Point3 {
                coordinate: [0.0, 0.0, 1.0],
                source: 3,
            },
            Point3 {
                coordinate: [0.0, 0.0, 2.0],
                source: 4,
            },
        ];
        let mut faces = vec![conflict_face(&points, [0, 1, 2])];
        faces[0].birth_id = 10;
        faces[0].outside.push(3);
        let mut heap = BinaryHeap::from([
            HeapCandidate {
                distance: 100.0,
                point: 4,
                face: 0,
                birth_id: 9,
            },
            HeapCandidate {
                distance: 1.0,
                point: 3,
                face: 0,
                birth_id: 10,
            },
        ]);
        assert_eq!(pop_farthest(&mut heap, &faces), Some((3, 0)));
        assert_eq!(pop_farthest(&mut heap, &faces), None);

        // A second reuse must also reject an entry with the SAME point ID.
        faces[0].birth_id = 11;
        heap.push(HeapCandidate {
            distance: 100.0,
            point: 3,
            face: 0,
            birth_id: 10,
        });
        heap.push(HeapCandidate {
            distance: 1.0,
            point: 3,
            face: 0,
            birth_id: 11,
        });
        assert_eq!(pop_farthest(&mut heap, &faces), Some((3, 0)));
        assert!(
            heap.is_empty(),
            "the stale higher-score incarnation must be consumed first"
        );

        // Matching generation is insufficient when the slot has been retired.
        faces[0].active = false;
        heap.push(HeapCandidate {
            distance: 1.0,
            point: 3,
            face: 0,
            birth_id: 11,
        });
        assert_eq!(pop_farthest(&mut heap, &faces), None);
    }

    #[test]
    fn recycled_face_heap_ties_keep_birth_order_not_storage_order() {
        // Comparator-only fixture: these synthetic entries intentionally share a
        // point ID, to exercise the final tie-break independently of owner policy.
        let older = HeapCandidate {
            distance: 7.0,
            point: 9,
            face: 12,
            birth_id: 20,
        };
        let newer = HeapCandidate {
            distance: 7.0,
            point: 9,
            face: 0,
            birth_id: 21,
        };
        assert!(
            older > newer,
            "older logical face wins even in the larger storage slot"
        );
        let lower_point = HeapCandidate {
            distance: 7.0,
            point: 8,
            face: 1,
            birth_id: 22,
        };
        let greater_distance = HeapCandidate {
            distance: 8.0,
            point: 99,
            face: 2,
            birth_id: 23,
        };
        let mut heap = BinaryHeap::from([newer, lower_point, older, greater_distance]);
        assert_eq!(heap.pop().unwrap().birth_id, 23);
        assert_eq!(heap.pop().unwrap().birth_id, 22);
        assert_eq!(heap.pop().unwrap().birth_id, 20);
        assert_eq!(heap.pop().unwrap().birth_id, 21);

        let next_incarnation = HeapCandidate {
            birth_id: older.birth_id + 1,
            ..older
        };
        assert_ne!(
            older, next_incarnation,
            "heap equality must include the birth token"
        );
        assert_ne!(older.cmp(&next_incarnation), Ordering::Equal);
    }

    #[test]
    fn recycled_conflict_faces_match_append_only_sequence_on_clouds_and_coplanar_ties() {
        fn compare(input: &[[f32; 3]], label: &str) {
            let (points, _) = prepare_3d(input, ConvexHullOptions::default()).unwrap();
            let last = points.len() - 1;
            let third = farthest_from_line(&points, 0, last).unwrap();
            let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
            let simplex = [0, last, third, fourth];
            let expected = conflict_hull_impl::<false, false>(&points, simplex)
                .into_iter()
                .map(|face| face.0)
                .collect::<Vec<_>>();
            // AUDIT must check reversed reciprocal edges and confirm actual reuse;
            // comparison is deliberately ordered, not sorted/canonicalized here.
            for threads in [1, 4] {
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        conflict_hull_impl::<true, true>(&points, simplex)
                            .into_iter()
                            .map(|face| face.0)
                            .collect::<Vec<_>>()
                    });
                assert_eq!(actual, expected, "fixture={label}, threads={threads}");
            }
        }

        // Fixed integer coordinates avoid libm/platform differences. This cloud
        // generates repeated visibility changes and outside-point reassignment.
        let mut state = 0xd1b5_4a32_d192_ed03_u64;
        let random = (0..2_048)
            .map(|_| {
                std::array::from_fn(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (((state >> 32) % 2_049) as i32 - 1_024) as f32
                })
            })
            .collect::<Vec<[f32; 3]>>();
        compare(&random, "deterministic integer cloud");

        // Symmetric opposing paraboloids produce many hull vertices and exact
        // score ties. The z=0 grid adds coplanar points on the side facets, testing
        // strict visibility without perturbing boundary points into outside lists.
        let mut curved = Vec::new();
        for x in -12_i32..=12 {
            for y in -12_i32..=12 {
                let z = 400 - x * x - y * y;
                curved.push([x as f32, y as f32, z as f32]);
                curved.push([x as f32, y as f32, -z as f32]);
                curved.push([x as f32, y as f32, 0.0]);
            }
        }
        compare(&curved, "symmetric curved cloud with coplanar side facets");

        // A dense cube boundary supplies exactly coplanar facet interiors and
        // collinear edge points, with equal-distance choices in every direction.
        let mut cube = Vec::new();
        for x in -5_i32..=5 {
            for y in -5_i32..=5 {
                for z in -5_i32..=5 {
                    if x.abs() == 5 || y.abs() == 5 || z.abs() == 5 {
                        cube.push([x as f32, y as f32, z as f32]);
                    }
                }
            }
        }
        compare(&cube, "coplanar cube boundary and collinear edges");
    }

    #[test]
    fn cached_support_faces_preserve_exact_signs_and_boundary_keep_masks() {
        let large = 1.0e30_f32;
        let mut points = [
            [large, large, large],
            [large, -large, large],
            [2.0 * large, 0.0, 2.0 * large],
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
        ]
        .into_iter()
        .enumerate()
        .map(|(source, point)| Point3 {
            coordinate: point.map(f64::from),
            source,
        })
        .collect::<Vec<_>>();
        for source in points.len()..32_768 {
            let x = (source % 257) as f32 - 128.0;
            let y = (source / 257) as f32 - 64.0;
            let z = x + (source % 3) as f32 - 1.0;
            points.push(Point3 {
                coordinate: [x, y, z].map(f64::from),
                source,
            });
        }
        let tilted = conflict_face(&points, [0, 1, 2]);
        let delta = subtract3(points[4].coordinate, points[0].coordinate);
        assert!(
            dot3(tilted.orientation.normal, delta).abs()
                <= 7.771_561_172_376_103e-16
                    * dot3(tilted.orientation.permanent, delta.map(f64::abs))
        );
        assert_eq!(orient3_conflict_face(&points, &tilted, 4), -1);
        assert_eq!(orient3_conflict_face(&points, &tilted, 5), 1);
        assert_eq!(orient3_conflict_face(&points, &tilted, 6), 0);
        let faces = initial_tetrahedron(&points, [0, 1, 2, 4])
            .into_iter()
            .map(|face| conflict_face(&points, face.0))
            .collect::<Vec<_>>();
        let expected = (0..points.len())
            .map(|point| {
                faces
                    .iter()
                    .map(|face| {
                        let [a, b, c] = face.triangle.map(|index| points[index].coordinate);
                        expansion_sign(&orient3_exact_expansion(a, b, c, points[point].coordinate))
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for threads in [1, 4] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    (0..points.len())
                        .into_par_iter()
                        .map(|point| {
                            faces
                                .iter()
                                .map(|face| orient3_conflict_face(&points, face, point))
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                });
            assert_eq!(actual, expected);
            let retained = |signs: &[Vec<i8>]| {
                signs
                    .iter()
                    .enumerate()
                    .filter_map(|(index, signs)| {
                        signs.iter().any(|&sign| sign >= 0).then_some(index)
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(retained(&actual), retained(&expected));
        }
    }

    #[test]
    fn seed_shortcuts_retain_exact_fallback_for_cancelled_scores() {
        let promote = |input: &[[f32; 3]]| {
            input
                .iter()
                .enumerate()
                .map(|(source, &point)| Point3 {
                    coordinate: point.map(f64::from),
                    source,
                })
                .collect::<Vec<_>>()
        };
        let large = 1.0e30_f32;
        let line = promote(&[
            [large, large, 0.0],
            [-large, -large, 0.0],
            [0.0; 3],
            [1.0, 0.0, 0.0],
        ]);
        assert_eq!(farthest_from_line(&line[..3], 0, 1), None);
        assert_eq!(farthest_from_line_exact_scan(&line, 0, 1), Some(3));
        assert_eq!(farthest_from_line(&line, 0, 1), Some(3));
        let plane = promote(&[
            [large, large, large],
            [large, -large, large],
            [2.0 * large, 0.0, 2.0 * large],
            [0.0; 3],
            [1.0, 0.0, 0.0],
        ]);
        assert_eq!(
            orient3_approx(
                plane[0].coordinate,
                plane[1].coordinate,
                plane[2].coordinate,
                plane[4].coordinate
            ),
            0.0
        );
        assert_eq!(farthest_from_plane(&plane[..4], 0, 1, 2), None);
        assert_eq!(farthest_from_plane_exact_scan(&plane, 0, 1, 2), Some(4));
        assert_eq!(farthest_from_plane(&plane, 0, 1, 2), Some(4));
        let padded = |mut points: Vec<Point3>| {
            points.extend((points.len()..32_768).map(|source| Point3 {
                coordinate: [0.0; 3],
                source,
            }));
            points
        };
        let line = padded(line);
        let plane = padded(plane);
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let direction = subtract3(line[1].coordinate, line[0].coordinate);
                    assert_eq!(
                        farthest_candidate(&line, &[0, 1], |point| {
                            let cross =
                                cross3(direction, subtract3(point.coordinate, line[0].coordinate));
                            dot3(cross, cross)
                        }),
                        Some(2)
                    ); // Exactly collinear: the parallel winner must trigger fallback.
                    assert_eq!(farthest_from_line(&line, 0, 1), Some(3));
                    assert_eq!(
                        farthest_candidate(&plane, &[0, 1, 2], |point| orient3_approx(
                            plane[0].coordinate,
                            plane[1].coordinate,
                            plane[2].coordinate,
                            point.coordinate
                        )
                        .abs()),
                        Some(3)
                    );
                    assert_eq!(farthest_from_plane(&plane, 0, 1, 2), Some(4));
                });
        }
    }

    #[test]
    fn seed_shortcuts_match_exact_scans_across_scales_and_worker_counts() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let points = (0..40_000)
            .map(|source| Point3 {
                coordinate: std::array::from_fn(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    // Clear an exponent bit so every generated f32 is finite.
                    f64::from(f32::from_bits((state >> 32) as u32 & 0xfeff_ffff))
                }),
                source,
            })
            .collect::<Vec<_>>();
        for count in [5, 1_024, 32_767, 32_768, 40_000] {
            let points = &points[..count];
            let line = farthest_from_line_exact_scan(points, 0, 1);
            let plane = farthest_from_plane_exact_scan(points, 0, 1, 2);
            for threads in [1, 4] {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        assert_eq!(farthest_from_line(points, 0, 1), line);
                        assert_eq!(farthest_from_plane(points, 0, 1, 2), plane);
                    });
            }
        }
        // Equal scores must select the lowest original index under parallel reduction.
        let ties = (0..40_000)
            .map(|source| Point3 {
                coordinate: [0.0, 1.0, 0.0],
                source,
            })
            .collect::<Vec<_>>();
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    assert_eq!(farthest_candidate(&ties, &[0, 1], |_| 1.0), Some(2));
                });
        }
        for scale in [f32::from_bits(1), 1.0, f32::MAX] {
            let mut points = [
                [0.0; 3],
                [scale, 0.0, 0.0],
                [0.0, scale, 0.0],
                [0.0, 0.0, scale],
                [0.0, 0.0, -scale],
            ]
            .into_iter()
            .enumerate()
            .map(|(source, point)| Point3 {
                coordinate: point.map(f64::from),
                source,
            })
            .collect::<Vec<_>>();
            points.extend((points.len()..32_768).map(|source| Point3 {
                coordinate: [0.0; 3],
                source,
            }));
            for threads in [1, 4] {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        assert_eq!(farthest_from_line(&points, 0, 1), Some(2));
                        assert_eq!(farthest_from_plane(&points, 0, 1, 2), Some(3));
                    });
            }
        }
    }

    // This mirrored serial heap diagnostic checks its face sequence against the
    // production scheduler below. Clocks and counters perturb code generation:
    // counts identify work, but absolute times are not release benchmark rows.
    #[derive(Debug, Default)]
    struct ConstructionProfileCounts {
        insertions: usize,
        heap_entries_popped: usize,
        visible_faces: usize,
        horizon_edges: usize,
        reassignment_attempts: usize,
        replacement_faces: usize,
        recycled_faces: usize,
        peak_face_slots: usize,
        peak_heap_entries: usize,
        output_faces: usize,
    }

    fn profile_heap_construction(
        points: &[Point3],
        simplex: [usize; 4],
    ) -> (
        Vec<Face>,
        [std::time::Duration; 11],
        ConstructionProfileCounts,
    ) {
        use std::time::{Duration, Instant};
        // initialization, initial assignment+refresh, queue pop, visibility,
        // collect+sort horizon, replacements, linking, reassignment, refresh,
        // extraction, and whole instrumented helper wall time.
        let total_start = Instant::now();
        let mut durations = [Duration::ZERO; 11];
        let mut counts = ConstructionProfileCounts::default();
        let start = Instant::now();
        let mut faces = initial_tetrahedron(points, simplex)
            .into_iter()
            .enumerate()
            .map(|(birth_id, face)| {
                let mut face = conflict_face(points, face.0);
                face.birth_id = birth_id;
                face
            })
            .collect::<Vec<_>>();
        let mut next_birth_id = faces.len();
        let mut free_faces = Vec::<usize>::new();
        let active = (0..faces.len()).collect::<Vec<_>>();
        link_initial_faces(&mut faces, &active);
        let simplex_set = simplex.into_iter().collect::<BTreeSet<_>>();
        durations[0] += start.elapsed();

        let start = Instant::now();
        for point in 0..points.len() {
            if !simplex_set.contains(&point) {
                assign_outside_point(points, &mut faces, &active, point);
            }
        }
        let mut heap = BinaryHeap::<HeapCandidate>::default();
        for &face in &active {
            refresh_farthest(points, &mut faces, face, &mut heap);
        }
        durations[1] += start.elapsed();

        let start = Instant::now();
        let mut visited_epoch = vec![0_usize; faces.len()];
        let mut visible_epoch = vec![0_usize; faces.len()];
        let mut epoch = 0_usize;
        let mut visible = Vec::new();
        let mut visibility_stack = Vec::new();
        let mut horizon = Vec::<((usize, usize), usize, usize, usize, Option<usize>)>::new();
        let mut reassigned = Vec::new();
        let mut new_faces = Vec::new();
        let mut new_face_ids = Vec::new();
        let mut edge_owners = Vec::new();
        durations[0] += start.elapsed();
        counts.peak_face_slots = faces.len();
        counts.peak_heap_entries = heap.len();

        loop {
            let queued_before = heap.len();
            let start = Instant::now();
            let next = pop_farthest(&mut heap, &faces);
            durations[2] += start.elapsed();
            counts.heap_entries_popped += queued_before - heap.len();
            let Some((point, owner)) = next else {
                break;
            };
            counts.insertions += 1;
            let start = Instant::now();
            epoch += 1;
            visible_region(
                points,
                &faces,
                owner,
                point,
                epoch,
                &mut visited_epoch,
                &mut visible_epoch,
                &mut visible,
                &mut visibility_stack,
            );
            debug_assert!(visible_epoch[owner] == epoch);
            durations[3] += start.elapsed();
            counts.visible_faces += visible.len();

            let start = Instant::now();
            horizon.clear();
            reassigned.clear();
            for &face_index in &visible {
                let face = &faces[face_index];
                reassigned.extend(
                    face.outside
                        .iter()
                        .copied()
                        .filter(|&candidate| candidate != point),
                );
                for edge_slot in 0..3 {
                    let neighbor = face.neighbors[edge_slot];
                    if neighbor.is_some_and(|neighbor| visible_epoch[neighbor] == epoch) {
                        continue;
                    }
                    let (from, to) = face_edge(face.triangle, edge_slot);
                    horizon.push((ordered_edge(from, to), from, to, face_index, neighbor));
                }
            }
            horizon.sort_unstable_by_key(|entry| entry.0);
            durations[4] += start.elapsed();
            counts.horizon_edges += horizon.len();
            counts.reassignment_attempts += reassigned.len();
            counts.replacement_faces += horizon.len();
            // Count without modifying the branch or adding work per face.
            counts.recycled_faces += free_faces.len().min(horizon.len());

            let start = Instant::now();
            for &face in &visible {
                faces[face].active = false;
                faces[face].outside.clear();
            }
            new_faces.clear();
            new_faces.reserve(horizon.len());
            for &(_, from, to, removed_neighbor, retained_neighbor) in &horizon {
                let triangle = [from, to, point];
                debug_assert!(!collinear3(
                    points[from].coordinate,
                    points[to].coordinate,
                    points[point].coordinate
                ));
                debug_assert!(simplex_side(points, triangle, simplex) < 0);
                let mut replacement = conflict_face(points, triangle);
                replacement.birth_id = next_birth_id;
                next_birth_id += 1;
                let face = if let Some(slot) = free_faces.pop() {
                    debug_assert!(!faces[slot].active);
                    debug_assert!(faces[slot].outside.is_empty());
                    std::mem::swap(&mut replacement.outside, &mut faces[slot].outside);
                    faces[slot] = replacement;
                    visited_epoch[slot] = 0;
                    visible_epoch[slot] = 0;
                    slot
                } else {
                    let slot = faces.len();
                    faces.push(replacement);
                    slot
                };
                new_faces.push(NewFaceLink {
                    face,
                    horizon: ordered_edge(from, to),
                    removed_neighbor,
                    retained_neighbor,
                });
            }
            durations[5] += start.elapsed();
            counts.peak_face_slots = counts.peak_face_slots.max(faces.len());

            let start = Instant::now();
            link_new_faces(&mut faces, &new_faces, &mut edge_owners);
            free_faces.extend_from_slice(&visible);
            new_face_ids.clear();
            new_face_ids.extend(new_faces.iter().map(|entry| entry.face));
            durations[6] += start.elapsed();

            let start = Instant::now();
            for &candidate in &reassigned {
                assign_outside_point(points, &mut faces, &new_face_ids, candidate);
            }
            durations[7] += start.elapsed();

            let start = Instant::now();
            for &face in &new_face_ids {
                refresh_farthest(points, &mut faces, face, &mut heap);
            }
            durations[8] += start.elapsed();
            counts.peak_heap_entries = counts.peak_heap_entries.max(heap.len());
        }

        let start = Instant::now();
        let mut result = faces
            .into_iter()
            .filter(|face| face.active)
            .map(|face| (face.birth_id, Face(face.triangle)))
            .collect::<Vec<_>>();
        result.sort_unstable_by_key(|entry| entry.0);
        let result = result.into_iter().map(|entry| entry.1).collect::<Vec<_>>();
        durations[9] += start.elapsed();
        counts.output_faces = result.len();
        durations[10] = total_start.elapsed();
        (result, durations, counts)
    }

    #[test]
    #[ignore = "manual intrusive construction diagnosis; set CRATER_CONVEX_PROFILE_OBJ"]
    fn profile_volumetric_obj_heap_construction() {
        let path = std::env::var("CRATER_CONVEX_PROFILE_OBJ")
            .expect("provide an absolute OBJ path using CRATER_CONVEX_PROFILE_OBJ");
        assert!(
            std::path::Path::new(&path).is_absolute(),
            "OBJ path must be absolute"
        );
        let text = std::fs::read_to_string(&path).unwrap();
        let input = text
            .lines()
            .filter_map(|line| {
                let mut fields = line.split_ascii_whitespace();
                (fields.next() == Some("v")).then(|| {
                    std::array::from_fn(|_| fields.next().unwrap().parse::<f32>().unwrap())
                })
            })
            .collect::<Vec<[f32; 3]>>();
        // Preparation, seeding and coarse reduction are outside construction timing.
        let (points, _) = prepare_3d(&input, ConvexHullOptions::default()).unwrap();
        assert!(points.len() >= 4, "profile requires a volumetric fixture");
        assert!(
            points.len() < PARTITION_HULL_MIN_POINTS || rayon::current_num_threads() == 1,
            "this heap diagnostic targets the unpartitioned path; use Medium or one worker"
        );
        let last = points.len() - 1;
        let third = farthest_from_line(&points, 0, last).unwrap();
        let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
        let (points, simplex) = prefilter_solid_points(points, [0, last, third, fourth]);
        let reference =
            conflict_hull_scheduled::<true, false, BinaryHeap<HeapCandidate>>(&points, simplex);
        let reference_sequence = reference.iter().map(|face| face.0).collect::<Vec<_>>();
        let mut measured = Vec::new();
        for sample in 0..6 {
            let (faces, durations, counts) = profile_heap_construction(&points, simplex);
            // Exact unsorted birth sequence, not only sorted topology, outside timing.
            assert_eq!(
                faces.iter().map(|face| face.0).collect::<Vec<_>>(),
                reference_sequence,
                "instrumented construction changed the face sequence at sample {sample}"
            );
            let milliseconds = durations.map(|duration| duration.as_secs_f64() * 1_000.0);
            eprintln!(
                "heap construction sample={sample} warmup={} input={} filtered={} init/initial_assign_refresh/pop/visibility/horizon/replacement/link/reassign/refresh/extract/total_ms={milliseconds:?} counts={counts:?}",
                sample == 0,
                input.len(),
                points.len(),
            );
            if sample != 0 {
                measured.push(milliseconds);
            }
            std::hint::black_box(faces);
        }
        let median_ms: [f64; 11] = std::array::from_fn(|stage| {
            let mut values = measured
                .iter()
                .map(|sample| sample[stage])
                .collect::<Vec<_>>();
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        });
        eprintln!(
            "heap construction five measured samples stage_medians_ms={median_ms:?}; intrusive diagnostic only, not publishable performance"
        );
    }

    #[test]
    #[ignore = "manual hull-stage diagnosis; set CRATER_CONVEX_PROFILE_OBJ"]
    fn profile_volumetric_obj_hull_stages() {
        use std::hint::black_box;
        use std::time::Instant;

        let path = std::env::var("CRATER_CONVEX_PROFILE_OBJ")
            .expect("provide an OBJ fixture using CRATER_CONVEX_PROFILE_OBJ");
        let text = std::fs::read_to_string(path).unwrap();
        let input = text
            .lines()
            .filter_map(|line| {
                let mut fields = line.split_ascii_whitespace();
                (fields.next() == Some("v")).then(|| {
                    std::array::from_fn(|_| fields.next().unwrap().parse::<f32>().unwrap())
                })
            })
            .collect::<Vec<[f32; 3]>>();
        let reference = convex_hull_3d(&input, ConvexHullOptions::default()).unwrap();
        let reference = reference
            .mesh()
            .expect("profile needs a volumetric fixture");
        for sample in 0..6 {
            let start = Instant::now();
            let (points, mut disposition) =
                prepare_3d(&input, ConvexHullOptions::default()).unwrap();
            let prepared = start.elapsed();
            let last = points.len() - 1;
            let third = farthest_from_line(&points, 0, last).unwrap();
            let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
            let simplex = [0, last, third, fourth];
            let seeded = start.elapsed();
            let partitioned_run =
                points.len() >= PARTITION_HULL_MIN_POINTS && rayon::current_num_threads() > 1;
            // Match solid_3d: the accepted partitioned path bypasses the
            // global coarse scan, so its profile must bypass that scan too.
            let (points, simplex) = if partitioned_run {
                (points, simplex)
            } else {
                prefilter_solid_points(points, simplex)
            };
            let coarse_count = points.len();
            let coarse = start.elapsed();
            let (points, simplex) = if partitioned_run {
                prefilter_partition_hulls(points, simplex)
            } else {
                (points, simplex)
            };
            let partition_count = points.len();
            let partitioned = start.elapsed();
            let faces = if partitioned_run {
                conflict_hull_scheduled::<true, false, Vec<HeapCandidate>>(&points, simplex)
            } else {
                conflict_hull(&points, simplex)
            };
            let constructed = start.elapsed();
            let facets = discover_facets_from_faces(&points, &faces);
            let grouped = start.elapsed();
            let assembled = assemble_solid_owned(&points, facets, simplex).unwrap();
            let materialized = start.elapsed();
            assert!(
                solid_is_valid(&assembled.0),
                "profile fixture requires repair fallback"
            );
            mark_hull_sources(&mut disposition, &assembled.1).unwrap();
            black_box(&disposition);
            let audited = start.elapsed();
            // Outside stage timings: the instrumented path must retain the public result.
            assert_eq!(assembled.0.vertices(), reference.vertices());
            assert_eq!(assembled.0.triangles(), reference.triangles());
            let stages = [
                prepared,
                seeded - prepared,
                coarse - seeded,
                partitioned - coarse,
                constructed - partitioned,
                grouped - constructed,
                materialized - grouped,
                audited - materialized,
            ]
            .map(|duration| duration.as_secs_f64() * 1_000.0);
            eprintln!(
                "hull stages sample={sample} warmup={} input={} coarse={coarse_count} partition={partition_count} output={} prepare/seed/coarse/partition/construct/facets/assemble/audit_ms={stages:?}",
                sample == 0,
                input.len(),
                assembled.0.vertices().len()
            );
        }
    }

    #[test]
    fn compact_points_preserve_canonical_f32_bits_and_duplicate_sources() {
        let values = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            -f32::MAX,
            1.0,
            f32::from_bits(1.0_f32.to_bits() + 1),
        ];
        let input = values.map(|value| [value, value, value]);
        let (points, dispositions) = prepare_3d(&input, ConvexHullOptions::default()).unwrap();
        assert_eq!(points.len(), values.len() - 1);
        for point in points {
            assert_eq!(
                point.output().map(f32::to_bits),
                input[point.source].map(canonical_zero).map(f32::to_bits)
            );
        }
        assert_eq!(dispositions[1], InputPointDisposition::DuplicateOf(0));
    }

    #[test]
    fn wide_horizon_links_every_apex_edge_to_its_opposite_use() {
        let count = 96;
        let mut points = (0..count)
            .map(|i| {
                let angle = i as f64 * std::f64::consts::TAU / count as f64;
                let output = [angle.cos() as f32, angle.sin() as f32, 0.0];
                Point3 {
                    coordinate: output.map(f64::from),
                    source: i,
                }
            })
            .collect::<Vec<_>>();
        points.push(Point3 {
            coordinate: [0.0, 0.0, 1.0],
            source: count,
        });
        let mut faces = (0..count)
            .map(|i| {
                let mut face = conflict_face(&points, [i, (i + 1) % count, count]);
                // The base edge was already linked to the retained side of the hull.
                face.neighbors[0] = Some(count + i);
                face
            })
            .collect::<Vec<_>>();
        let links = (0..count)
            .map(|i| NewFaceLink {
                face: i,
                horizon: ordered_edge(i, (i + 1) % count),
                removed_neighbor: usize::MAX,
                retained_neighbor: None,
            })
            .collect::<Vec<_>>();
        link_new_faces(&mut faces, &links, &mut Vec::new());
        for (i, face) in faces.iter().enumerate() {
            assert_eq!(
                face.neighbors,
                [
                    Some(count + i),
                    Some((i + 1) % count),
                    Some((i + count - 1) % count)
                ]
            );
        }
    }

    #[test]
    fn partition_reduction_matches_direct_hull_with_coplanarity_and_provenance() {
        for curved in [false, true] {
            let mut input = Vec::new();
            for x in -10..=10 {
                for y in -10..=10 {
                    let z = if curved { (x * x + y * y) as f32 } else { 0.0 };
                    input.push([x as f32, y as f32, z]);
                }
            }
            input.extend([[0.0, 0.0, -20.0], [0.0, 0.0, 250.0], input[17]]);
            let expected =
                convex_hull_3d_unfiltered_cross_check(&input, ConvexHullOptions::default())
                    .unwrap();
            for threads in [1, 4] {
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let (points, disposition) =
                            prepare_3d(&input, ConvexHullOptions::default()).unwrap();
                        let last = points.len() - 1;
                        let third = farthest_from_line(&points, 0, last).unwrap();
                        let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
                        let (points, simplex) =
                            prefilter_partition_hulls(points, [0, last, third, fourth]);
                        [
                            finish_solid_3d::<BinaryHeap<HeapCandidate>>(
                                points.clone(),
                                disposition.clone(),
                                simplex,
                            )
                            .unwrap(),
                            finish_solid_3d::<Vec<HeapCandidate>>(points, disposition, simplex)
                                .unwrap(),
                        ]
                    });
                for actual in actual {
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn volume_sign_filter_preserves_cancellation_and_extreme_scales() {
        for scale in [f32::from_bits(1), 1.0e-30, 1.0, 1.0e30, f32::MAX] {
            let tiny = f32::from_bits(1);
            let vertices = vec![
                [0.0; 3],
                [scale, 0.0, 0.0],
                [0.0, scale, 0.0],
                [0.0, 0.0, scale],
                [tiny, 0.0, 0.0],
                [0.0, tiny, 0.0],
                [0.0, 0.0, tiny],
            ];
            for sign in [-1, 0, 1] {
                let mut triangles = vec![[1, 2, 3]; 32];
                triangles.extend(std::iter::repeat_n([1, 3, 2], 32));
                match sign {
                    -1 => triangles.push([4, 6, 5]),
                    1 => triangles.push([4, 5, 6]),
                    _ => {}
                }
                let mesh = Mesh::new(vertices.clone(), triangles).unwrap();
                assert_eq!(translated_signed_volume_sign(&mesh), sign, "scale={scale}");
                assert_eq!(translated_signed_volume_sign_exact(&mesh, [0.0; 3]), sign);
            }
        }
    }

    #[test]
    fn volume_sign_filter_matches_expansions_on_mixed_scale_triangle_soups() {
        let mut state = 0x52f4_16b9_28ac_d703_u64;
        for _ in 0..128 {
            let mut vertices = Vec::new();
            for _ in 0..49 {
                vertices.push(std::array::from_fn(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let exponent = ((state >> 32) % 255) as u32;
                    f32::from_bits((state as u32 & 0x807f_ffff) | (exponent << 23))
                }));
            }
            let triangles = (0..16).map(|i| [1 + i * 3, 2 + i * 3, 3 + i * 3]).collect();
            let mesh = Mesh::new(vertices, triangles).unwrap();
            assert_eq!(
                translated_signed_volume_sign(&mesh),
                translated_signed_volume_sign_exact(&mesh, mesh.vertices()[0].map(f64::from)),
            );
        }
    }
}

/// The source-order solid path against the sorted reference: randomized
/// differential tests, and an ignored timing screen of its stages
/// (`benchmarks/reports/CPU_CONVEX_HULL_SCREEN.md`).
#[cfg(test)]
#[cfg_attr(not(feature = "gpu-core"), allow(dead_code))]
mod source_order_tests {
    use std::time::Instant;

    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            // SplitMix64.
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in `[-1, 1]` on a 24-bit grid.
        fn signed(&mut self) -> f32 {
            ((self.next() >> 40) as f32 / ((1_u32 << 24) - 1) as f32) * 2.0 - 1.0
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound.max(1) as u64) as usize
        }
    }

    /// One random input: ten point distributions, most of them degenerate in
    /// some way (coplanar facets, collinear edges, duplicates, signed zeros,
    /// mixed scales), in shuffled order.
    fn random_input(rng: &mut Rng, case: usize) -> Vec<[f32; 3]> {
        let count = match rng.below(6) {
            0 => rng.below(8),
            1 => 4 + rng.below(40),
            2 | 3 => 50 + rng.below(600),
            _ => 500 + rng.below(1800),
        };
        let grid = |rng: &mut Rng, cells: usize| rng.below(cells) as f32 - (cells / 2) as f32;
        let mut points = (0..count)
            .map(|_| match case % 10 {
                // Cube and ball clouds.
                0 => [rng.signed(), rng.signed(), rng.signed()],
                1 => loop {
                    let p = [rng.signed(), rng.signed(), rng.signed()];
                    if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1.0 {
                        break p;
                    }
                },
                // Points near a sphere: most are hull vertices.
                2 => {
                    let p = [rng.signed(), rng.signed(), rng.signed()];
                    let length = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1.0e-3);
                    p.map(|value| value / length)
                }
                // Integer lattice: coplanar facets, collinear edges, duplicates.
                3 => [grid(rng, 7), grid(rng, 5), grid(rng, 6)],
                // Box surface on a grid.
                4 => {
                    let (u, v) = (grid(rng, 17) * 0.5, grid(rng, 17) * 0.5);
                    match rng.below(6) {
                        0 => [4.0, u, v],
                        1 => [-4.0, u, v],
                        2 => [u, 4.0, v],
                        3 => [u, -4.0, v],
                        4 => [u, v, 4.0],
                        _ => [u, v, -4.0],
                    }
                }
                // A plane with a few points off it (or none: planar output).
                5 => {
                    let off = if rng.below(40) == 0 { rng.signed() } else { 0.0 };
                    [rng.signed(), rng.signed(), off]
                }
                // A line with a few points off it.
                6 => {
                    let t = rng.signed();
                    let off = if rng.below(30) == 0 { rng.signed() } else { 0.0 };
                    [t, 2.0 * t + off, -t + off * 0.5]
                }
                // Octahedron surface: every facet normal has |x| = |y| = |z|.
                7 => {
                    let a = rng.below(9) as f32 / 8.0;
                    let b = rng.below(9) as f32 / 8.0 * (1.0 - a);
                    let p = [a, b, 1.0 - a - b];
                    let signs = rng.next();
                    std::array::from_fn(|axis| {
                        if signs & (1 << axis) != 0 {
                            -p[axis]
                        } else {
                            p[axis]
                        }
                    })
                }
                // Mixed scales per coordinate.
                8 => std::array::from_fn(|_| {
                    rng.signed() * 2.0_f32.powi(rng.below(41) as i32 - 20)
                }),
                // Few distinct points, many duplicates.
                _ => [grid(rng, 3), grid(rng, 3), grid(rng, 4) * 0.25],
            })
            .collect::<Vec<_>>();
        let scale = [1.0e-30, 1.0e-3, 1.0, 1.0, 1.0e6, 1.0e20][rng.below(6)];
        for point in &mut points {
            for value in point.iter_mut() {
                *value *= scale;
                if *value == 0.0 && rng.below(2) == 0 {
                    *value = -0.0;
                }
            }
        }
        for _ in 0..rng.below(count / 8 + 1) {
            let copy = points[rng.below(points.len())];
            points.push(copy);
        }
        for index in (1..points.len()).rev() {
            points.swap(index, rng.below(index + 1));
        }
        points
    }

    /// The source-order path for every input size, with every combination of
    /// its construction switches, and the default configuration.
    fn configurations() -> Vec<SourceOrderHull> {
        let mut configurations = vec![SourceOrderHull::DEFAULT];
        for fused_farthest in [false, true] {
            for whole_face_facets in [false, true] {
                for axis_seed in [false, true] {
                    configurations.push(SourceOrderHull {
                        min_points: 0,
                        max_points: usize::MAX,
                        fused_farthest,
                        whole_face_facets,
                        axis_seed,
                        static_filter: false,
                        neighbor_facets: false,
                        partitions: 0,
                    });
                }
            }
        }
        // The new switches, alone and together, on the kept path.
        for (static_filter, neighbor_facets, partitions) in [
            (true, false, 0),
            (false, true, 0),
            (false, false, 4),
            (true, true, 0),
            (true, true, 3),
            (true, true, 8),
        ] {
            configurations.push(SourceOrderHull {
                min_points: 0,
                max_points: usize::MAX,
                fused_farthest: true,
                whole_face_facets: true,
                axis_seed: true,
                static_filter,
                neighbor_facets,
                partitions,
            });
        }
        configurations
    }

    #[test]
    fn source_order_hull_equals_the_sorted_reference_on_random_inputs() {
        let mut rng = Rng(0x5eed_c0de_2026_1116);
        let policies = [
            ConvexHullOptions::default(),
            ConvexHullOptions {
                duplicates: DuplicatePointPolicy::Reject,
                ..ConvexHullOptions::default()
            },
            ConvexHullOptions {
                non_finite: NonFinitePointPolicy::Ignore,
                ..ConvexHullOptions::default()
            },
        ];
        let mut solids = 0;
        let mut others = 0;
        let mut errors = 0;
        let mut source_order_solids = 0;
        for case in 0..600 {
            let mut points = random_input(&mut rng, case);
            // Every seventh input carries non-finite points.
            if case % 7 == 3 && !points.is_empty() {
                for _ in 0..1 + rng.below(3) {
                    let at = rng.below(points.len());
                    points[at][rng.below(3)] =
                        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][rng.below(3)];
                }
            }
            for options in policies {
                let expected = convex_hull_3d_reference(&points, options);
                let solid = matches!(
                    &expected,
                    Ok(hull) if hull.dimension() == ConvexHull3dDimension::Volume
                );
                match &expected {
                    Ok(_) if solid => solids += 1,
                    Ok(_) => others += 1,
                    Err(_) => errors += 1,
                }
                assert_eq!(convex_hull_3d(&points, options), expected, "case {case}");
                for (which, config) in configurations().into_iter().enumerate() {
                    // The source-order path itself: a result exactly for the
                    // solids, and that result is the reference's.
                    let direct = solid_3d_source_order(&points, options, usize::MAX, config);
                    assert_eq!(direct.is_some(), solid, "case {case}, configuration {which}");
                    if let Some(hull) = direct {
                        source_order_solids += 1;
                        assert_eq!(Ok(hull), expected, "case {case}, configuration {which}");
                    }
                    for (prefilter, depth_first) in [(usize::MAX, false), (0, false), (0, true)] {
                        let actual = convex_hull_3d_configured(
                            &points,
                            options,
                            prefilter,
                            depth_first,
                            config,
                            SortedHull::DEFAULT,
                        );
                        assert_eq!(
                            actual, expected,
                            "case {case}, configuration {which}, prefilter {prefilter}, depth first {depth_first}"
                        );
                    }
                }
            }
        }
        // The generator must reach every kind of outcome.
        assert!(
            solids > 200 && others > 10 && errors > 50 && source_order_solids > 2_800,
            "{solids} {others} {errors} {source_order_solids}"
        );
    }

    /// The split facet discovery returns the same facets as the plain one:
    /// whole faces as their own (sorted) triangles plus the merged keys.
    #[test]
    fn split_facet_discovery_matches_the_plain_discovery() {
        let mut rng = Rng(0xface_75e7_2026_1116);
        let mut whole_total = 0;
        let mut merged_total = 0;
        for case in 0..300 {
            let input = random_input(&mut rng, case);
            let Some((unique, _)) =
                prepare_3d_source_order_tracked(&input, ConvexHullOptions::default())
            else {
                continue;
            };
            if unique.len() < 4 {
                continue;
            }
            let (first, last) = lexicographic_extremes(&unique);
            let Some(third) = farthest_from_line(&unique, first, last) else {
                continue;
            };
            let Some(fourth) = farthest_from_plane(&unique, first, last, third) else {
                continue;
            };
            let faces = conflict_hull(&unique, [first, last, third, fourth]);
            let (whole, merged) = discover_facets_split(&unique, &faces);
            let mut neighbors = Vec::new();
            let fused = conflict_hull_fused_impl::<BinaryHeap<HeapCandidate>, true>(
                &unique,
                [first, last, third, fourth],
                Some(&mut neighbors),
            );
            assert_eq!(
                discover_facets_neighbors(&unique, &fused, &neighbors),
                discover_facets_split(&unique, &fused),
                "case {case}"
            );
            whole_total += whole.len();
            merged_total += merged.len();
            let mut keys = merged;
            keys.extend(whole.into_iter().map(|mut triangle| {
                triangle.sort_unstable();
                triangle
            }));
            keys.sort();
            assert_eq!(keys, discover_facets_from_faces(&unique, &faces), "case {case}");
        }
        assert!(whole_total > 1_000 && merged_total > 100, "{whole_total} {merged_total}");
    }

    #[cfg(feature = "gpu-core")]
    #[test]
    fn source_order_hull_equals_the_sorted_reference_on_the_screen_fixtures() {
        for (segments, rings) in [(32, 16), (160, 96)] {
            let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let options = ConvexHullOptions::default();
            let expected = convex_hull_3d_reference(mesh.vertices(), options).unwrap();
            assert_eq!(convex_hull_3d(mesh.vertices(), options).unwrap(), expected);
            for config in configurations() {
                let actual = convex_hull_3d_configured(
                    mesh.vertices(),
                    options,
                    SOLID_PREFILTER_MIN_POINTS,
                    false,
                    config,
                    SortedHull::DEFAULT,
                )
                .unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    fn ms(start: Instant) -> f64 {
        start.elapsed().as_secs_f64() * 1e3
    }

    /// Best and median of `rounds` timings of `f`, and its last result.
    fn time<T>(rounds: usize, mut f: impl FnMut() -> T) -> ((f64, f64), T) {
        let mut samples = Vec::with_capacity(rounds);
        let mut last = None;
        for _ in 0..rounds {
            let start = Instant::now();
            let value = f();
            samples.push(ms(start));
            last = Some(value);
        }
        samples.sort_by(f64::total_cmp);
        ((samples[0], samples[samples.len() / 2]), last.unwrap())
    }

    fn ball(count: usize, seed: u64) -> Vec<[f32; 3]> {
        let mut rng = Rng(seed);
        (0..count)
            .map(|_| loop {
                let p = [rng.signed(), rng.signed(), rng.signed()];
                if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1.0 {
                    break p;
                }
            })
            .collect()
    }

    fn shell(count: usize, seed: u64) -> Vec<[f32; 3]> {
        ball(count, seed)
            .into_iter()
            .map(|p| {
                let length = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1.0e-3);
                p.map(|value| value / length)
            })
            .collect()
    }

    fn screen(name: &str, points: &[[f32; 3]], rounds: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let options = ConvexHullOptions::default();
        let expected = convex_hull_3d_reference(points, options).unwrap();
        let hull_vertices = expected.vertex_sources.len();

        // Stages of the sorted reference.
        let (t_sort, (sorted, _)) = time(rounds, || prepare_3d(points, options).unwrap());
        let last = sorted.len() - 1;
        let (t_seed_sorted, sorted_simplex) = time(rounds, || {
            let third = farthest_from_line(&sorted, 0, last).unwrap();
            [0, last, third, farthest_from_plane(&sorted, 0, last, third).unwrap()]
        });
        let (t_hull_sorted, faces) = time(rounds, || conflict_hull(&sorted, sorted_simplex));
        let (t_discover, keys) = time(rounds, || discover_facets_from_faces(&sorted, &faces));
        let (t_keys, _) = time(rounds, || keys.clone());
        let (t_assemble, assembled) = time(rounds, || {
            assemble_solid_owned(&sorted, keys.clone(), sorted_simplex).unwrap()
        });
        let (t_valid, valid) = time(rounds, || solid_is_valid(&assembled.0));
        assert!(valid);
        let (t_drop, _) = time(rounds, || drop(expected.clone()));

        // Stages of the source-order path.
        let (t_hash, (unique, _)) =
            time(rounds, || prepare_3d_source_order_tracked(points, options).unwrap());
        let (t_seed, simplex) = time(rounds, || {
            let (first, last) = lexicographic_extremes(&unique);
            let third = farthest_from_line(&unique, first, last).unwrap();
            [first, last, third, farthest_from_plane(&unique, first, last, third).unwrap()]
        });
        let (t_hull, source_faces) = time(rounds, || conflict_hull(&unique, simplex));
        let (t_fused, _) = time(rounds, || {
            conflict_hull_fused::<BinaryHeap<HeapCandidate>>(&unique, simplex)
        });
        let (t_split, (whole, merged)) =
            time(rounds, || discover_facets_split(&unique, &source_faces));
        let (t_source_discover, source_keys) =
            time(rounds, || discover_facets_from_faces(&unique, &source_faces));
        let polygons = source_keys
            .iter()
            .filter_map(|key| facet_polygon(&unique, key.clone(), simplex).unwrap())
            .collect::<Vec<_>>();
        let (t_polygons, _) = time(rounds, || {
            source_keys
                .iter()
                .filter_map(|key| facet_polygon(&unique, key.clone(), simplex).unwrap())
                .collect::<Vec<_>>()
        });
        let (t_ranked, _) =
            time(rounds, || assemble_ranked_polygons(&unique, polygons.clone()).unwrap());
        let (t_polygons_clone, _) = time(rounds, || polygons.clone());
        ORIENT_TESTS.store(0, Relaxed);
        ORIENT_EXACT.store(0, Relaxed);
        ORIENT_CENSUS.store(true, Relaxed);
        let census_faces = conflict_hull(&unique, simplex);
        ORIENT_CENSUS.store(false, Relaxed);
        println!(
            "screen {name}: n={} unique={} hull_vertices={hull_vertices} faces={} | sorted: \
             prepare {:.3} seed {:.3} conflict {:.3} discover {:.3} assemble {:.3} validate {:.3} \
             result clone+drop {:.3} | source order: prepare {:.3} seed {:.3} conflict {:.3} \
             (fused farthest {:.3}) discover {:.3} (split {:.3}: {} whole faces, {} merged \
             facets) facet polygons {:.3} assemble ranked {:.3} | filtered orientation tests={} \
             exact fallbacks={} (best ms of {rounds})",
            points.len(),
            sorted.len(),
            census_faces.len(),
            t_sort.0,
            t_seed_sorted.0,
            t_hull_sorted.0,
            t_discover.0,
            (t_assemble.0 - t_keys.0).max(0.0),
            t_valid.0,
            t_drop.0,
            t_hash.0,
            t_seed.0,
            t_hull.0,
            t_fused.0,
            t_source_discover.0,
            t_split.0,
            whole.len(),
            merged.len(),
            t_polygons.0,
            (t_ranked.0 - t_polygons_clone.0).max(0.0),
            ORIENT_TESTS.load(Relaxed),
            ORIENT_EXACT.load(Relaxed),
        );

        // Whole calls, interleaved; the order reverses every round.
        let source = |fused_farthest, whole_face_facets, axis_seed| SourceOrderHull {
            min_points: 0,
            max_points: usize::MAX,
            fused_farthest,
            whole_face_facets,
            axis_seed,
            static_filter: false,
            neighbor_facets: false,
            partitions: 0,
        };
        let kept = |static_filter, neighbor_facets, partitions| SourceOrderHull {
            static_filter,
            neighbor_facets,
            partitions,
            ..source(true, true, true)
        };
        let (t_axis_seed, axis_seed) =
            time(rounds, || {
                let (first, last) = lexicographic_extremes(&unique);
                axis_extreme_seed(&unique, first, last)
            });
        println!(
            "screen {name}: axis seed {:.3} ms (found: {})",
            t_axis_seed.0,
            axis_seed.is_some(),
        );
        let arms: Vec<(&str, Option<SourceOrderHull>)> = vec![
            ("sorted reference", None),
            ("kept", Some(kept(false, false, 0))),
            ("kept + static filter", Some(kept(true, false, 0))),
            ("kept + neighbour facets", Some(kept(false, true, 0))),
            ("kept + static filter + neighbour facets", Some(kept(true, true, 0))),
            ("kept + 4 fused partitions", Some(kept(false, false, 4))),
            ("kept + all, 4 partitions", Some(kept(true, true, 4))),
            ("kept + all, 8 partitions", Some(kept(true, true, 8))),
        ];
        let mut samples = vec![Vec::new(); arms.len()];
        for round in 0..rounds {
            for step in 0..arms.len() {
                let arm = if round % 2 == 0 { step } else { arms.len() - 1 - step };
                let start = Instant::now();
                let hull = match arms[arm].1 {
                    None => convex_hull_3d_reference(points, options),
                    Some(config) => convex_hull_3d_configured(
                        points,
                        options,
                        SOLID_PREFILTER_MIN_POINTS,
                        false,
                        config,
                        SortedHull::DEFAULT,
                    ),
                }
                .unwrap();
                samples[arm].push(ms(start));
                assert!(hull == expected, "{name}: {} differs", arms[arm].0);
            }
        }
        for (arm, samples) in arms.iter().zip(samples.iter_mut()) {
            samples.sort_by(f64::total_cmp);
            println!(
                "screen {name} | {} | min {:.3} median {:.3} p95 {:.3} ms ({rounds} rounds)",
                arm.0,
                samples[0],
                samples[samples.len() / 2],
                samples[(samples.len() * 95).div_ceil(100) - 1],
            );
        }
    }

    #[cfg(feature = "gpu-core")]
    #[test]
    #[ignore = "timing screen; run with --ignored --nocapture --test-threads 1"]
    fn source_order_screen() {
        let sphere = |segments, rings| {
            crate::primitives::deformed_sphere(1.0, segments, rings)
                .unwrap()
                .vertices()
                .to_vec()
        };
        screen("small sphere 32x16", &sphere(32, 16), 301);
        screen("sphere 64x48", &sphere(64, 48), 151);
        screen("medium sphere 160x96", &sphere(160, 96), 151);
        screen("sphere 224x128", &sphere(224, 128), 41);
        screen("ball 2k", &ball(2_000, 10), 151);
        screen("ball 15k", &ball(15_000, 11), 81);
        screen("shell 1k", &shell(1_000, 14), 151);
        screen("shell 5k", &shell(5_000, 13), 61);
    }

    /// The source-order path switched off: every input takes the sorted path.
    const NO_SOURCE_ORDER: SourceOrderHull = SourceOrderHull {
        min_points: usize::MAX,
        max_points: usize::MAX,
        ..SourceOrderHull::DEFAULT
    };

    /// The default sorted path and every combination of its construction
    /// switches, with the partition reduction at its production size and
    /// forced on for every input.
    fn sorted_configurations() -> Vec<SortedHull> {
        let mut configurations = vec![SortedHull::DEFAULT];
        for partition_min_points in [PARTITION_HULL_MIN_POINTS, 0] {
            for fused_partitions in [false, true] {
                for fused_construction in [false, true] {
                    for whole_face_facets in [false, true] {
                        configurations.push(SortedHull {
                            partition_min_points,
                            fused_partitions,
                            fused_construction,
                            whole_face_facets,
                        });
                    }
                }
            }
        }
        configurations
    }

    #[test]
    fn sorted_path_switches_equal_the_reference_on_random_inputs() {
        let mut rng = Rng(0x5027_ed5e_2026_1116);
        let policies = [
            ConvexHullOptions::default(),
            ConvexHullOptions {
                duplicates: DuplicatePointPolicy::Reject,
                ..ConvexHullOptions::default()
            },
            ConvexHullOptions {
                non_finite: NonFinitePointPolicy::Ignore,
                ..ConvexHullOptions::default()
            },
        ];
        let mut solids = 0;
        let mut others = 0;
        let mut errors = 0;
        for case in 0..300 {
            let mut points = random_input(&mut rng, case);
            if case % 7 == 3 && !points.is_empty() {
                let at = rng.below(points.len());
                points[at][rng.below(3)] =
                    [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][rng.below(3)];
            }
            for options in policies {
                let expected = convex_hull_3d_reference(&points, options);
                match &expected {
                    Ok(hull) if hull.dimension() == ConvexHull3dDimension::Volume => solids += 1,
                    Ok(_) => others += 1,
                    Err(_) => errors += 1,
                }
                for (which, sorted) in sorted_configurations().into_iter().enumerate() {
                    // Below the production partition size the partition
                    // switch is idle.
                    if sorted.partition_min_points != 0 && sorted.fused_partitions {
                        continue;
                    }
                    for (prefilter, depth_first) in [(usize::MAX, false), (0, false), (0, true)] {
                        let actual = convex_hull_3d_configured(
                            &points,
                            options,
                            prefilter,
                            depth_first,
                            NO_SOURCE_ORDER,
                            sorted,
                        );
                        assert_eq!(
                            actual, expected,
                            "case {case}, configuration {which}, prefilter {prefilter}, depth first {depth_first}"
                        );
                    }
                }
            }
        }
        // The generator must reach every kind of outcome.
        assert!(
            solids > 100 && others > 5 && errors > 25,
            "{solids} {others} {errors}"
        );
    }

    /// Inputs of at least 65,536 points, where the production partition
    /// reduction runs, and one between the serial pre-filter size and that.
    #[test]
    fn sorted_path_switches_equal_the_reference_on_large_inputs() {
        // A box surface on a half-integer grid: nearly every point lies on a
        // facet or an edge of the hull.
        let mut lattice = Vec::new();
        for a in 0..106 {
            for b in 0..106 {
                let (u, v) = (a as f32 - 52.5, b as f32 - 52.5);
                lattice.extend([
                    [53.0, u, v],
                    [-53.0, u, v],
                    [u, 53.0, v],
                    [u, -53.0, v],
                    [u, v, 53.0],
                    [u, v, -53.0],
                ]);
            }
        }
        let mut cloud = ball(70_000, 21);
        cloud.extend_from_within(..2_000);
        let inputs = [
            ("box lattice", lattice),
            ("ball with duplicates", cloud),
            ("shell", shell(66_000, 22)),
            ("ball below the partition size", ball(40_000, 23)),
        ];
        for (name, points) in &inputs {
            let options = ConvexHullOptions::default();
            let expected = convex_hull_3d_reference(points, options).unwrap();
            assert!(convex_hull_3d(points, options).unwrap() == expected, "{name}");
            for (which, sorted) in sorted_configurations().into_iter().enumerate() {
                if sorted.partition_min_points == 0 {
                    continue;
                }
                for depth_first in [false, true] {
                    let actual = convex_hull_3d_configured(
                        points,
                        options,
                        SOLID_PREFILTER_MIN_POINTS,
                        depth_first,
                        SourceOrderHull::DEFAULT,
                        sorted,
                    )
                    .unwrap();
                    assert!(
                        actual == expected,
                        "{name}, configuration {which}, depth first {depth_first}"
                    );
                }
            }
        }
    }

    /// Stage times of the sorted path, and whole calls with each of its
    /// construction switches interleaved with the reference.
    fn sorted_screen(name: &str, points: &[[f32; 3]], depth_first: bool, rounds: usize) {
        let options = ConvexHullOptions::default();
        let run = |sorted: SortedHull| {
            convex_hull_3d_configured(
                points,
                options,
                SOLID_PREFILTER_MIN_POINTS,
                depth_first,
                NO_SOURCE_ORDER,
                sorted,
            )
            .unwrap()
        };
        let expected = run(SortedHull::REFERENCE);
        assert!(convex_hull_3d_reference(points, options).unwrap() == expected);

        let (t_prepare, (sorted_points, _)) = time(rounds, || prepare_3d(points, options).unwrap());
        let last = sorted_points.len() - 1;
        let (t_seed, simplex) = time(rounds, || {
            let third = farthest_from_line(&sorted_points, 0, last).unwrap();
            [0, last, third, farthest_from_plane(&sorted_points, 0, last, third).unwrap()]
        });
        let partitioned =
            sorted_points.len() >= PARTITION_HULL_MIN_POINTS && rayon::current_num_threads() > 1;
        let (t_clone, _) = time(rounds, || sorted_points.clone());
        let reduce = |fused: bool| {
            if partitioned {
                prefilter_partition_hulls_with(sorted_points.clone(), simplex, fused)
            } else {
                prefilter_solid_points_min(
                    sorted_points.clone(),
                    simplex,
                    SOLID_PREFILTER_MIN_POINTS,
                )
            }
        };
        let (t_reduce, (reduced, reduced_simplex)) = time(rounds, || reduce(false));
        let (t_reduce_fused, (reduced_fused, _)) = time(rounds, || reduce(true));
        let depth = partitioned || depth_first;
        let construct = |fused: bool| match (fused, depth) {
            (false, true) => {
                conflict_hull_scheduled::<true, false, Vec<HeapCandidate>>(&reduced, reduced_simplex)
            }
            (false, false) => conflict_hull(&reduced, reduced_simplex),
            (true, true) => conflict_hull_fused::<Vec<HeapCandidate>>(&reduced, reduced_simplex),
            (true, false) => {
                conflict_hull_fused::<BinaryHeap<HeapCandidate>>(&reduced, reduced_simplex)
            }
        };
        let (t_construct, faces) = time(rounds, || construct(false));
        let (t_construct_fused, _) = time(rounds, || construct(true));
        let (t_discover, keys) = time(rounds, || discover_facets_from_faces(&reduced, &faces));
        let (t_keys, _) = time(rounds, || keys.clone());
        let (t_assemble, assembled) = time(rounds, || {
            assemble_solid_owned(&reduced, keys.clone(), reduced_simplex).unwrap()
        });
        let (t_split, (whole, merged)) = time(rounds, || discover_facets_split(&reduced, &faces));
        let (t_split_clone, _) = time(rounds, || (whole.clone(), merged.clone()));
        let (t_split_assemble, _) = time(rounds, || {
            let mut polygons = whole.clone();
            for polygon in &mut polygons {
                rotate_smallest_first(polygon);
            }
            for key in merged.clone() {
                if let Some(perimeter) = facet_polygon(&reduced, key, reduced_simplex).unwrap() {
                    polygons.push(perimeter);
                }
            }
            assemble_polygons(&reduced, polygons).unwrap()
        });
        let (t_valid, valid) = time(rounds, || solid_is_valid(&assembled.0));
        assert!(valid);
        let (t_drop, _) = time(rounds, || drop(expected.clone()));
        println!(
            "sorted screen {name}: n={} unique={} partitioned={partitioned} depth_first={depth} \
             reduced={} (fused partitions {}) faces={} whole_faces={} merged_facets={} | \
             prepare {:.3} seed {:.3} reduce {:.3} (fused {:.3}) construct {:.3} (fused {:.3}) \
             discover {:.3} assemble {:.3} (split: discover {:.3} assemble {:.3}) validate {:.3} \
             result clone+drop {:.3} (best ms of {rounds})",
            points.len(),
            sorted_points.len(),
            reduced.len(),
            reduced_fused.len(),
            faces.len(),
            whole.len(),
            merged.len(),
            t_prepare.0,
            t_seed.0,
            (t_reduce.0 - t_clone.0).max(0.0),
            (t_reduce_fused.0 - t_clone.0).max(0.0),
            t_construct.0,
            t_construct_fused.0,
            t_discover.0,
            (t_assemble.0 - t_keys.0).max(0.0),
            t_split.0,
            (t_split_assemble.0 - t_split_clone.0).max(0.0),
            t_valid.0,
            t_drop.0,
        );

        // Whole calls, interleaved; the order reverses every round.
        let arm = |fused_partitions, fused_construction, whole_face_facets| SortedHull {
            partition_min_points: PARTITION_HULL_MIN_POINTS,
            fused_partitions,
            fused_construction,
            whole_face_facets,
        };
        let arms = [
            ("reference", SortedHull::REFERENCE),
            ("fused partition hulls", arm(true, false, false)),
            ("fused construction", arm(false, true, false)),
            ("whole-face facets", arm(false, false, true)),
            ("all three", arm(true, true, true)),
        ];
        let mut samples = vec![Vec::new(); arms.len()];
        for round in 0..rounds {
            for step in 0..arms.len() {
                let slot = if round % 2 == 0 { step } else { arms.len() - 1 - step };
                let start = Instant::now();
                let hull = run(arms[slot].1);
                samples[slot].push(ms(start));
                assert!(hull == expected, "{name}: {} differs", arms[slot].0);
            }
        }
        for (arm, samples) in arms.iter().zip(samples.iter_mut()) {
            samples.sort_by(f64::total_cmp);
            println!(
                "sorted screen {name} | {} | min {:.3} median {:.3} p95 {:.3} ms ({rounds} rounds)",
                arm.0,
                samples[0],
                samples[samples.len() / 2],
                samples[(samples.len() * 95).div_ceil(100) - 1],
            );
        }
    }

    #[cfg(feature = "gpu-core")]
    #[test]
    #[ignore = "timing screen; run with --ignored --nocapture --test-threads 1"]
    fn sorted_path_screen() {
        let sphere = |segments, rings| {
            crate::primitives::deformed_sphere(1.0, segments, rings)
                .unwrap()
                .vertices()
                .to_vec()
        };
        sorted_screen("huge sphere 512x512", &sphere(512, 512), false, 31);
        sorted_screen("giant sphere 1152x1152", &sphere(1152, 1152), false, 9);
        sorted_screen("sphere 224x200", &sphere(224, 200), false, 41);
        sorted_screen("ball 300k", &ball(300_000, 31), false, 21);
        sorted_screen("shell 100k", &shell(100_000, 32), false, 5);
        sorted_screen("shell 20k, depth first", &shell(20_000, 33), true, 31);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod ordered_geometry_tests {
    use super::*;

    fn check_queue<Q: HullCandidateQueue>(points: &[Point3], simplex: [usize; 4]) {
        let old = conflict_hull_scheduled::<true, false, Q>(points, simplex);
        let slots = conflict_hull_slots::<true, false, true, Q>(points, simplex);
        audit_conflict_neighbors(&slots);
        let new = active_faces::<true>(slots);
        assert!(old.iter().map(|f| f.0).eq(new.iter().map(|f| f.0)));
    }

    #[test]
    fn ordered_geometry_preserves_eye_ties_and_face_birth_order() {
        let sphere = crate::primitives::deformed_sphere(1.0, 64, 48).unwrap();
        let mut cases = vec![sphere.vertices().to_vec()];
        // Plane ties, a ring of equal distances, and mixed-exponent inputs.
        let mut grid = Vec::new();
        for i in -6..=6 {
            for j in -6..=6 {
                grid.push([i as f32, j as f32, (i * i + j * j) as f32]);
            }
        }
        grid.extend([[0.0, 0.0, 72.0], [0.0, 0.0, -1.0]]);
        cases.push(grid);
        cases.push(vec![
            [f32::MAX, 0.0, 0.0],
            [-f32::MAX, 0.0, 0.0],
            [0.0, f32::MIN_POSITIVE, 0.0],
            [0.0, -f32::MIN_POSITIVE, 0.0],
            [0.0, 0.0, f32::from_bits(1)],
            [0.0, 0.0, -f32::from_bits(1)],
            [1.0, 0.0, f32::from_bits(1)],
        ]);
        for input in cases {
            let (points, _) = prepare_3d(&input, ConvexHullOptions::default()).unwrap();
            let last = points.len() - 1;
            let third = farthest_from_line(&points, 0, last).unwrap();
            let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
            let seed = [0, last, third, fourth];
            check_queue::<BinaryHeap<HeapCandidate>>(&points, seed);
            check_queue::<Vec<HeapCandidate>>(&points, seed);
            let (old, old_seed) = prefilter_partition_hulls(points.clone(), seed);
            let (new, new_seed) = geometry_partition_hulls(points, seed);
            assert_eq!(old_seed, new_seed);
            assert!(old.iter().map(|p| p.source).eq(new.iter().map(|p| p.source)));
            check_queue::<Vec<HeapCandidate>>(&new, new_seed);
        }
    }

    #[test]
    fn ordered_geometry_keeps_large_mesh_bytes_and_error_priority() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        pool.install(|| {
            let sphere = crate::primitives::deformed_sphere(1.0, 260, 256).unwrap();
            let input = sphere.vertices();
            assert!(input.len() >= PARTITION_HULL_MIN_POINTS);
            let options = ConvexHullOptions::default();
            let (points, _) = prepare_3d(input, options).unwrap();
            let last = points.len() - 1;
            let third = farthest_from_line(&points, 0, last).unwrap();
            let fourth = farthest_from_plane(&points, 0, last, third).unwrap();
            let (old, seed) = prefilter_partition_hulls(points, [0, last, third, fourth]);
            let faces = conflict_hull_scheduled::<true, false, Vec<HeapCandidate>>(&old, seed);
            let expected = mesh_from_hull_faces(&old, &faces).unwrap();
            let ConvexHull3dGeometry::Solid(actual) = convex_hull_geometry_3d(input, options).unwrap()
            else {
                panic!("expected a solid");
            };
            assert_eq!(actual.triangles(), expected.triangles());
            let bits = |p: &[f32; 3]| p.map(f32::to_bits);
            assert!(actual.vertices().iter().map(bits).eq(expected.vertices().iter().map(bits)));

            let mut dirty = input.to_vec();
            dirty[1] = [0.0, -0.0, 0.0];
            dirty[3] = [-0.0, 0.0, 0.0];
            dirty[9][2] = f32::NAN;
            dirty[30][1] = f32::INFINITY;
            for non_finite in [NonFinitePointPolicy::Reject, NonFinitePointPolicy::Ignore] {
                let policy = ConvexHullOptions { non_finite, duplicates: DuplicatePointPolicy::Reject };
                let old_error = prepare_3d(&dirty, policy).unwrap_err();
                assert_eq!(convex_hull_geometry_3d(&dirty, policy).unwrap_err(), old_error);
            }
        });
    }
}
