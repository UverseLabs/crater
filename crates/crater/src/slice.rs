//! Deterministic plane slicing and per-vertex scalar isocontours.
//!
//! The contour graph is topological: intersections on a shared mesh edge use
//! that edge's vertex IDs as their identity instead of relying on a spatial
//! epsilon weld.  This keeps manifold loops fast and deterministic while also
//! preserving coincident facets, open sheets, and non-manifold branches.

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use smallvec::SmallVec;
use thiserror::Error;

use crate::{Mesh, MeshAttributes};

/// Errors specific to slicing, contour extraction, and optional capping.
#[derive(Debug, Error)]
pub enum SliceError {
    #[error("slice plane must have finite coefficients and a non-zero normal")]
    InvalidPlane,
    #[error("slice tolerance must be finite and non-negative")]
    InvalidTolerance,
    #[error("isocontour level must be finite")]
    InvalidIsoValue,
    #[error("isobands require at least two distinct finite boundaries")]
    InvalidIsobandBoundaries,
    #[error("received {count} scalar values for a mesh with {vertex_count} vertices")]
    InvalidScalarCount { count: usize, vertex_count: usize },
    #[error("scalar value {index} is not finite")]
    NonFiniteScalar { index: usize },
    #[error("{resource:?} limit exceeded: requested {requested}, limit {limit}")]
    ResourceLimit {
        resource: MultiContourResource,
        requested: usize,
        limit: usize,
    },
    #[error("slice allocation failed while reserving {requested} {resource:?}")]
    AllocationFailed {
        resource: MultiContourResource,
        requested: usize,
    },
    #[error("the slice cannot represent {count} {entity} with 32-bit IDs")]
    IndexOverflow { entity: &'static str, count: usize },
    #[error("the slice cannot be capped without changing its topology: {reason}")]
    CannotCap { reason: &'static str },
    #[error(transparent)]
    Mesh(#[from] crate::Error),
}

/// Independently bounded resources used by batched scalar contours and bands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiContourResource {
    Levels,
    Bands,
    TriangleLevelReferences,
    OutputPoints,
    OutputSegments,
    OutputTriangles,
    WorkspaceBytes,
}

/// Hard limits for batched scalar extraction.
///
/// Defaults are intentionally finite so untrusted browser content cannot turn
/// a short level list into an unbounded triangle-by-level expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiContourLimits {
    pub max_levels: usize,
    pub max_bands: usize,
    pub max_triangle_level_references: usize,
    pub max_output_points: usize,
    pub max_output_segments: usize,
    pub max_output_triangles: usize,
    pub max_workspace_bytes: usize,
}

impl Default for MultiContourLimits {
    fn default() -> Self {
        Self {
            max_levels: 4_096,
            max_bands: 4_095,
            max_triangle_level_references: 64_000_000,
            max_output_points: 64_000_000,
            max_output_segments: 64_000_000,
            max_output_triangles: 64_000_000,
            max_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// A normalized double-precision plane satisfying `dot(normal, p) + offset = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlicePlane {
    normal: [f64; 3],
    offset: f64,
}

impl SlicePlane {
    /// Constructs a plane from double-precision point and normal values.
    pub fn from_point_normal(point: [f64; 3], normal: [f64; 3]) -> Result<Self, SliceError> {
        if !point.into_iter().all(f64::is_finite) || !normal.into_iter().all(f64::is_finite) {
            return Err(SliceError::InvalidPlane);
        }
        let (normal, _, _) = normalize_plane_normal(normal)?;
        let offset = -scaled_dot(normal, point).ok_or(SliceError::InvalidPlane)?;
        Ok(Self { normal, offset })
    }

    /// Convenience constructor for the crate's ordinary single-precision vectors.
    pub fn from_vec3(point: Vec3, normal: Vec3) -> Result<Self, SliceError> {
        Self::from_point_normal(point.as_dvec3().to_array(), normal.as_dvec3().to_array())
    }

    /// Constructs and normalizes explicit plane-equation coefficients.
    pub fn from_equation(normal: [f64; 3], offset: f64) -> Result<Self, SliceError> {
        if !offset.is_finite() || !normal.into_iter().all(f64::is_finite) {
            return Err(SliceError::InvalidPlane);
        }
        let (normal, component_scale, scaled_length) = normalize_plane_normal(normal)?;
        let offset = (offset / scaled_length) / component_scale;
        if !offset.is_finite() {
            return Err(SliceError::InvalidPlane);
        }
        Ok(Self { normal, offset })
    }

    pub const fn normal(self) -> [f64; 3] {
        self.normal
    }

    pub const fn offset(self) -> f64 {
        self.offset
    }

    pub fn signed_distance(self, point: [f64; 3]) -> f64 {
        dot(self.normal, point) + self.offset
    }
}

/// Controls exact classification and coplanar-edge visibility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceOptions {
    /// Symmetric distance/value band classified as exactly on the contour.
    /// The default is zero: f32 mesh coordinates are promoted and predicates
    /// are evaluated in f64 without a scale-dependent fuzzy weld.
    pub tolerance: f64,
    /// Include triangulation edges internal to a coplanar two-manifold patch in
    /// the connected contour graph. They are always retained in
    /// [`SliceResult::on_contour_edges`] even when this is false.
    pub include_coplanar_interior_edges: bool,
}

impl Default for SliceOptions {
    fn default() -> Self {
        Self {
            tolerance: 0.0,
            include_coplanar_interior_edges: false,
        }
    }
}

/// Topological origin of an extracted contour point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlicePointSource {
    Vertex { vertex: u32 },
    Edge { vertices: [u32; 2] },
}

/// One unique point in a slice graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlicePoint {
    pub position: [f64; 3],
    pub source: SlicePointSource,
}

/// Why a segment lies on the requested contour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SliceSegmentKind {
    /// A triangle crosses from one side of the contour to the other.
    Crossing,
    /// A mesh edge lies on the contour and is exposed by a coplanar patch or
    /// by a non-coplanar incident triangle.
    OnContourBoundary,
    /// An internal triangulation edge of a two-manifold coplanar patch.
    CoplanarInterior,
    /// The on-contour edge has more than two incident triangles or an
    /// orientation-conflicting pair of incident triangles.
    OnContourNonManifold,
}

/// A segment and complete source-triangle provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceSegment {
    pub points: [u32; 2],
    pub source_triangles: Vec<u32>,
    pub kind: SliceSegmentKind,
}

/// Incidence details for a mesh edge whose two endpoints are on the contour.
///
/// These records include internal coplanar triangulation edges even when those
/// edges are omitted from the connected graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnContourEdge {
    pub vertices: [u32; 2],
    pub points: [u32; 2],
    pub source_triangles: Vec<u32>,
    pub coplanar_triangles: Vec<u32>,
    pub kind: SliceSegmentKind,
}

/// A zero-dimensional triangle/contour contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceTangent {
    pub point: u32,
    pub source_triangle: u32,
}

/// A maximal unbranched trail. Closed trails repeat their first point last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlicePolyline {
    pub points: Vec<u32>,
    pub segments: Vec<u32>,
    pub closed: bool,
}

/// A graph vertex with more than two incident contour segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceJunction {
    pub point: u32,
    pub incident_segments: Vec<u32>,
}

/// Classification counters useful for diagnostics and performance telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliceDiagnostics {
    pub positive_triangles: usize,
    pub negative_triangles: usize,
    pub crossing_triangles: usize,
    pub coplanar_triangles: usize,
    pub tangent_triangles: usize,
}

/// Deterministic contour graph produced by a plane or scalar slice.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceResult {
    pub points: Vec<SlicePoint>,
    pub segments: Vec<SliceSegment>,
    pub polylines: Vec<SlicePolyline>,
    pub junctions: Vec<SliceJunction>,
    pub tangents: Vec<SliceTangent>,
    pub coplanar_triangles: Vec<u32>,
    pub on_contour_edges: Vec<OnContourEdge>,
    pub diagnostics: SliceDiagnostics,
}

/// One requested scalar level and its complete deterministic contour graph.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarContourLevel {
    pub level: f64,
    pub contour: SliceResult,
}

/// Work counters that make single-build reuse and A/B measurements auditable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiContourDiagnostics {
    pub requested_levels: usize,
    pub unique_levels: usize,
    /// Triangle/level pairs considered after interval pruning.
    pub active_triangle_visits: usize,
    /// Triangle/level pairs a repeated single-level scan would consider.
    pub repeated_scan_triangle_visits: usize,
    pub reused_level_results: usize,
}

/// Batched contours in caller-requested order. Equal levels share one build
/// internally but are returned as independent values for ergonomic indexing.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiContourResult {
    pub levels: Vec<ScalarContourLevel>,
    pub diagnostics: MultiContourDiagnostics,
}

/// Which boundary generated an isoband edge vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IsobandBoundary {
    Lower,
    Upper,
}

/// Deterministic source of one isoband mesh vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsobandVertexSource {
    Vertex {
        vertex: u32,
    },
    Edge {
        vertices: [u32; 2],
        boundary: IsobandBoundary,
    },
}

/// One clipped surface band between consecutive sorted scalar boundaries.
#[derive(Clone, Debug)]
pub struct ScalarIsoband {
    pub lower: f64,
    pub upper: f64,
    /// `None` means no source triangle intersects this scalar interval.
    pub mesh: Option<Mesh>,
    pub vertex_provenance: Vec<IsobandVertexSource>,
    /// Source triangle for every emitted triangle, in mesh triangle order.
    pub triangle_provenance: Vec<u32>,
}

/// Diagnostics for a batched contour-and-isoband extraction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IsobandDiagnostics {
    pub active_triangle_band_visits: usize,
    pub repeated_scan_triangle_visits: usize,
    pub collapsed_triangles: usize,
}

/// Sorted unique boundaries, their contour graphs, and every adjacent band.
#[derive(Clone, Debug)]
pub struct ScalarIsobandsResult {
    pub boundaries: Vec<f64>,
    pub contours: MultiContourResult,
    pub bands: Vec<ScalarIsoband>,
    pub diagnostics: IsobandDiagnostics,
}

impl SliceResult {
    /// True when every segment belongs to a closed, unbranched loop and there
    /// are no lower-dimensional or coplanar ambiguities.
    pub fn has_proven_cap_topology(&self) -> bool {
        !self.segments.is_empty()
            && self.junctions.is_empty()
            && self.tangents.is_empty()
            && self.coplanar_triangles.is_empty()
            && self.on_contour_edges.is_empty()
            && self.polylines.iter().all(|polyline| polyline.closed)
    }
}

/// Extracts a plane/mesh intersection using precomputed f64 vertex predicates.
pub fn slice_plane(
    mesh: &Mesh,
    plane: SlicePlane,
    options: SliceOptions,
) -> Result<SliceResult, SliceError> {
    validate_options(options)?;
    if let Some(result) = slice_plane_scan(mesh, plane, options)? {
        return Ok(result);
    }
    let values = mesh
        .vertices()
        .iter()
        .map(|position| plane.signed_distance(to_f64(*position)))
        .collect::<Vec<_>>();
    validate_plane_values(&values)?;
    extract_contours(mesh, &values, EdgeInterpolation::Signed(&values), options)
}

// The cold scan stores every active source index as u32.
fn validate_slice_source_count(count: usize) -> Result<(), SliceError> {
    // Match the first ID the general extractor would reject on a 64-bit host.
    let first_invalid = (u32::MAX as usize).saturating_add(1);
    checked_u32_index(count.saturating_sub(1).min(first_invalid), "source triangles").map(|_| ())
}

/// Triangles from which [`slice_plane`] classifies the vertices and finds
/// the triangles that reach the plane on the pool threads.
const PARALLEL_SCAN_TRIANGLES: usize = 1 << 15;

/// Vertices or triangles per task of that parallel scan.
const PARALLEL_SCAN_CHUNK: usize = 1 << 14;

/// [`slice_plane`]: the vertex signs (the same f64 distance and tolerance)
/// and the triangles that are not strictly on one side are found in
/// triangle order (in parallel from [`PARALLEL_SCAN_TRIANGLES`]); only
/// those triangles go through
/// [`slice_plane_active_into`] (the prepared slicer's emit: certain
/// crossings are numbered on the host, anything else takes the general
/// classification), with the others counted, which is exactly what the
/// extraction does with them. `None` when a distance is not finite: the
/// serial path then reports the error.
fn slice_plane_scan(
    mesh: &Mesh,
    plane: SlicePlane,
    options: SliceOptions,
) -> Result<Option<SliceResult>, SliceError> {
    use rayon::prelude::*;
    const NEGATIVE: u8 = 0;
    const ZERO: u8 = 1;
    const POSITIVE: u8 = 2;
    const NOT_FINITE: u8 = 3;
    let vertices = mesh.vertices();
    let triangles = mesh.triangles();
    let tolerance = options.tolerance;
    let parallel = triangles.len() >= PARALLEL_SCAN_TRIANGLES;
    let sign = |position: &[f32; 3]| {
        let value = plane.signed_distance(to_f64(*position));
        if !value.is_finite() {
            NOT_FINITE
        } else {
            match classify(value, tolerance) {
                Sign::Negative => NEGATIVE,
                Sign::Zero => ZERO,
                Sign::Positive => POSITIVE,
            }
        }
    };
    let signs: Vec<u8> = if parallel {
        vertices.par_iter().with_min_len(PARALLEL_SCAN_CHUNK).map(sign).collect()
    } else {
        vertices.iter().map(sign).collect()
    };
    if signs.contains(&NOT_FINITE) {
        return Ok(None);
    }
    validate_slice_source_count(triangles.len())?;
    let scan = |(chunk, triangles): (usize, &[[u32; 3]])| {
        let first = chunk * PARALLEL_SCAN_CHUNK;
        let mut active = Vec::new();
        let (mut negative, mut positive) = (0_usize, 0_usize);
        for (offset, triangle) in triangles.iter().enumerate() {
            let [a, b, c] = triangle.map(|vertex| signs[vertex as usize]);
            if a == NEGATIVE && b == NEGATIVE && c == NEGATIVE {
                negative += 1;
            } else if a == POSITIVE && b == POSITIVE && c == POSITIVE {
                positive += 1;
            } else {
                active.push((first + offset) as u32);
            }
        }
        (active, negative, positive)
    };
    let chunks: Vec<(Vec<u32>, usize, usize)> = if parallel {
        triangles.par_chunks(PARALLEL_SCAN_CHUNK).enumerate().map(scan).collect()
    } else {
        triangles.chunks(PARALLEL_SCAN_CHUNK).enumerate().map(scan).collect()
    };
    let mut active = Vec::with_capacity(chunks.iter().map(|chunk| chunk.0.len()).sum());
    let (mut negative, mut positive) = (0, 0);
    for (chunk_active, chunk_negative, chunk_positive) in chunks {
        active.extend_from_slice(&chunk_active);
        negative += chunk_negative;
        positive += chunk_positive;
    }
    drop(signs);
    let mut out = empty_slice_result();
    slice_plane_active_into::<true>(
        vertices,
        triangles,
        plane,
        options,
        &active,
        negative,
        positive,
        &mut out,
        &mut ActiveSliceScratch::default(),
        None,
    )?;
    Ok(Some(out))
}

/// Triangle-redundant reference path retained only for correctness/performance
/// A/B tests. Production callers should always use [`slice_plane`].
#[cfg(test)]
pub(crate) fn slice_plane_naive_reference(
    mesh: &Mesh,
    plane: SlicePlane,
    options: SliceOptions,
) -> Result<SliceResult, SliceError> {
    validate_options(options)?;
    let mut values = vec![0.0; mesh.vertex_count()];
    let mut referenced = vec![false; mesh.vertex_count()];
    for triangle in mesh.triangles() {
        for &vertex in triangle {
            values[vertex as usize] =
                plane.signed_distance(to_f64(mesh.vertices()[vertex as usize]));
            referenced[vertex as usize] = true;
        }
    }
    for (vertex, was_referenced) in referenced.into_iter().enumerate() {
        if !was_referenced {
            values[vertex] = plane.signed_distance(to_f64(mesh.vertices()[vertex]));
        }
    }
    validate_plane_values(&values)?;
    extract_contours(mesh, &values, EdgeInterpolation::Signed(&values), options)
}

/// Extracts an isocontour from one finite f64 scalar per mesh vertex.
pub fn scalar_isocontours(
    mesh: &Mesh,
    scalars: &[f64],
    iso_value: f64,
    options: SliceOptions,
) -> Result<SliceResult, SliceError> {
    validate_options(options)?;
    if !iso_value.is_finite() {
        return Err(SliceError::InvalidIsoValue);
    }
    if scalars.len() != mesh.vertex_count() {
        return Err(SliceError::InvalidScalarCount {
            count: scalars.len(),
            vertex_count: mesh.vertex_count(),
        });
    }
    let mut values = Vec::with_capacity(scalars.len());
    for (index, &scalar) in scalars.iter().enumerate() {
        if !scalar.is_finite() {
            return Err(SliceError::NonFiniteScalar { index });
        }
        values.push(scalar - iso_value);
    }
    extract_contours(
        mesh,
        &values,
        EdgeInterpolation::Scalars { scalars, iso_value },
        options,
    )
}

/// Extracts many scalar levels with one validation and triangle-interval build.
///
/// Results retain the caller's order (including duplicate levels). Internally,
/// equal levels are extracted once, and each unique level visits only triangles
/// whose scalar interval intersects its tolerance band. This is observably the
/// same graph as repeated [`scalar_isocontours`] calls, including tangent,
/// coplanar, open, orientation-conflicting, and non-manifold provenance.
pub fn scalar_multilevel_isocontours(
    mesh: &Mesh,
    scalars: &[f64],
    levels: &[f64],
    options: SliceOptions,
    limits: MultiContourLimits,
) -> Result<MultiContourResult, SliceError> {
    validate_options(options)?;
    validate_scalars(mesh, scalars)?;
    check_limit(
        MultiContourResource::Levels,
        levels.len(),
        limits.max_levels,
    )?;
    for &level in levels {
        if !level.is_finite() {
            return Err(SliceError::InvalidIsoValue);
        }
    }
    if levels.is_empty() {
        return Ok(MultiContourResult {
            levels: Vec::new(),
            diagnostics: MultiContourDiagnostics::default(),
        });
    }

    let mut unique_levels = try_vec_with_capacity(levels.len(), MultiContourResource::Levels)?;
    unique_levels.extend(levels.iter().copied().map(canonical_level));
    unique_levels.sort_by(f64::total_cmp);
    unique_levels.dedup_by(|left, right| left.to_bits() == right.to_bits());

    let level_count = unique_levels.len();
    let triangle_count = mesh.triangle_count();
    let mut spans = try_vec_with_capacity(triangle_count, MultiContourResource::WorkspaceBytes)?;
    let mut references_per_level = try_filled(
        level_count,
        0_usize,
        MultiContourResource::TriangleLevelReferences,
    )?;
    let mut triangle_mins =
        try_vec_with_capacity(triangle_count, MultiContourResource::WorkspaceBytes)?;
    let mut triangle_maxs =
        try_vec_with_capacity(triangle_count, MultiContourResource::WorkspaceBytes)?;
    let mut total_references = 0_usize;

    for &triangle in mesh.triangles() {
        let values = triangle.map(|vertex| scalars[vertex as usize]);
        let minimum = values.into_iter().fold(f64::INFINITY, f64::min);
        let maximum = values.into_iter().fold(f64::NEG_INFINITY, f64::max);
        triangle_mins.push(minimum);
        triangle_maxs.push(maximum);
        let first = unique_levels.partition_point(|&level| level < minimum - options.tolerance);
        let end = unique_levels.partition_point(|&level| level <= maximum + options.tolerance);
        spans.push([first, end]);
        let count = end.saturating_sub(first);
        total_references =
            total_references
                .checked_add(count)
                .ok_or(SliceError::ResourceLimit {
                    resource: MultiContourResource::TriangleLevelReferences,
                    requested: usize::MAX,
                    limit: limits.max_triangle_level_references,
                })?;
        check_limit(
            MultiContourResource::TriangleLevelReferences,
            total_references,
            limits.max_triangle_level_references,
        )?;
        for count_for_level in &mut references_per_level[first..end] {
            *count_for_level += 1;
        }
    }

    let workspace_bytes = triangle_count
        .checked_mul(std::mem::size_of::<[usize; 2]>() + 2 * std::mem::size_of::<f64>())
        .and_then(|bytes| {
            bytes.checked_add(total_references.checked_mul(std::mem::size_of::<u32>())?)
        })
        .and_then(|bytes| {
            bytes.checked_add(
                level_count
                    .checked_mul(std::mem::size_of::<Vec<u32>>() + std::mem::size_of::<usize>())?,
            )
        })
        .ok_or(SliceError::ResourceLimit {
            resource: MultiContourResource::WorkspaceBytes,
            requested: usize::MAX,
            limit: limits.max_workspace_bytes,
        })?;
    check_limit(
        MultiContourResource::WorkspaceBytes,
        workspace_bytes,
        limits.max_workspace_bytes,
    )?;

    let mut active_by_level = try_vec_with_capacity(level_count, MultiContourResource::Levels)?;
    for &count in &references_per_level {
        active_by_level.push(try_vec_with_capacity(
            count,
            MultiContourResource::TriangleLevelReferences,
        )?);
    }
    for (triangle, &[first, end]) in spans.iter().enumerate() {
        let triangle = checked_u32_index(triangle, "source triangles")?;
        for active in &mut active_by_level[first..end] {
            active.push(triangle);
        }
    }
    triangle_mins.sort_by(f64::total_cmp);
    triangle_maxs.sort_by(f64::total_cmp);

    let mut unique_results = try_vec_with_capacity(level_count, MultiContourResource::Levels)?;
    let mut total_points = 0_usize;
    let mut total_segments = 0_usize;
    for (level_index, &level) in unique_levels.iter().enumerate() {
        let negative_threshold = level - options.tolerance;
        let positive_threshold = level + options.tolerance;
        let negative_inactive =
            triangle_maxs.partition_point(|&maximum| maximum < negative_threshold);
        let positive_inactive = triangle_count
            - triangle_mins.partition_point(|&minimum| minimum <= positive_threshold);
        let contour = extract_scalar_contours_subset(
            mesh,
            scalars,
            level,
            options,
            &active_by_level[level_index],
            negative_inactive,
            positive_inactive,
        )?;
        total_points = checked_output_sum(
            total_points,
            contour.points.len(),
            MultiContourResource::OutputPoints,
            limits.max_output_points,
        )?;
        total_segments = checked_output_sum(
            total_segments,
            contour.segments.len(),
            MultiContourResource::OutputSegments,
            limits.max_output_segments,
        )?;
        unique_results.push(contour);
    }

    let mut output = try_vec_with_capacity(levels.len(), MultiContourResource::Levels)?;
    let mut returned_points = 0_usize;
    let mut returned_segments = 0_usize;
    for &requested_level in levels {
        let canonical = canonical_level(requested_level);
        let index = unique_levels
            .binary_search_by(|candidate| candidate.total_cmp(&canonical))
            .expect("a requested level is present in the canonical unique list");
        returned_points = checked_output_sum(
            returned_points,
            unique_results[index].points.len(),
            MultiContourResource::OutputPoints,
            limits.max_output_points,
        )?;
        returned_segments = checked_output_sum(
            returned_segments,
            unique_results[index].segments.len(),
            MultiContourResource::OutputSegments,
            limits.max_output_segments,
        )?;
        output.push(ScalarContourLevel {
            level: requested_level,
            contour: unique_results[index].clone(),
        });
    }

    Ok(MultiContourResult {
        levels: output,
        diagnostics: MultiContourDiagnostics {
            requested_levels: levels.len(),
            unique_levels: level_count,
            active_triangle_visits: total_references,
            repeated_scan_triangle_visits: triangle_count.saturating_mul(levels.len()),
            reused_level_results: levels.len() - level_count,
        },
    })
}

/// Extracts all adjacent isobands and their shared boundary contours.
///
/// Boundary values are sorted and deduplicated (`-0.0` is canonicalized to
/// `0.0`). Each source triangle is dispatched only to overlapping bands.
/// Generated edge vertices are keyed by source edge and lower/upper boundary,
/// so open and non-manifold incidence is preserved without positional welding.
/// Vertex attributes and triangle materials are retained and interpolated.
pub fn scalar_isobands(
    mesh: &Mesh,
    scalars: &[f64],
    boundaries: &[f64],
    options: SliceOptions,
    limits: MultiContourLimits,
) -> Result<ScalarIsobandsResult, SliceError> {
    validate_options(options)?;
    validate_scalars(mesh, scalars)?;
    check_limit(
        MultiContourResource::Levels,
        boundaries.len(),
        limits.max_levels,
    )?;
    if boundaries.iter().any(|value| !value.is_finite()) {
        return Err(SliceError::InvalidIsoValue);
    }
    let mut sorted = try_vec_with_capacity(boundaries.len(), MultiContourResource::Levels)?;
    sorted.extend(boundaries.iter().copied().map(canonical_level));
    sorted.sort_by(f64::total_cmp);
    sorted.dedup_by(|left, right| left.to_bits() == right.to_bits());
    if sorted.len() < 2 {
        return Err(SliceError::InvalidIsobandBoundaries);
    }
    let band_count = sorted.len() - 1;
    check_limit(MultiContourResource::Bands, band_count, limits.max_bands)?;

    let contours = scalar_multilevel_isocontours(mesh, scalars, &sorted, options, limits)?;
    let mut builders = try_vec_with_capacity(band_count, MultiContourResource::Bands)?;
    for band in 0..band_count {
        builders.push(IsobandBuilder::new(
            mesh,
            scalars,
            sorted[band],
            sorted[band + 1],
        ));
    }

    let mut active_visits = 0_usize;
    for (triangle_index, &triangle) in mesh.triangles().iter().enumerate() {
        let values = triangle.map(|vertex| scalars[vertex as usize]);
        let minimum = values.into_iter().fold(f64::INFINITY, f64::min);
        let maximum = values.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let first_band = sorted
            .partition_point(|&boundary| boundary < minimum)
            .saturating_sub(1)
            .min(band_count);
        let end_band = sorted
            .partition_point(|&boundary| boundary <= maximum)
            .min(band_count);
        active_visits = checked_output_sum(
            active_visits,
            end_band.saturating_sub(first_band),
            MultiContourResource::TriangleLevelReferences,
            limits.max_triangle_level_references,
        )?;
        let triangle_index = checked_u32_index(triangle_index, "source triangles")?;
        for builder in &mut builders[first_band..end_band] {
            builder.add_triangle(triangle, triangle_index)?;
        }
    }

    let mut bands = try_vec_with_capacity(band_count, MultiContourResource::Bands)?;
    let mut total_points = contours.levels.iter().try_fold(0_usize, |total, level| {
        total
            .checked_add(level.contour.points.len())
            .ok_or(SliceError::ResourceLimit {
                resource: MultiContourResource::OutputPoints,
                requested: usize::MAX,
                limit: limits.max_output_points,
            })
    })?;
    check_limit(
        MultiContourResource::OutputPoints,
        total_points,
        limits.max_output_points,
    )?;
    let mut total_triangles = 0_usize;
    let mut collapsed_triangles = 0_usize;
    for builder in builders {
        let (band, collapsed) = builder.finish()?;
        total_points = checked_output_sum(
            total_points,
            band.vertex_provenance.len(),
            MultiContourResource::OutputPoints,
            limits.max_output_points,
        )?;
        total_triangles = checked_output_sum(
            total_triangles,
            band.triangle_provenance.len(),
            MultiContourResource::OutputTriangles,
            limits.max_output_triangles,
        )?;
        collapsed_triangles += collapsed;
        bands.push(band);
    }

    Ok(ScalarIsobandsResult {
        boundaries: sorted,
        contours,
        bands,
        diagnostics: IsobandDiagnostics {
            active_triangle_band_visits: active_visits,
            repeated_scan_triangle_visits: mesh.triangle_count().saturating_mul(band_count),
            collapsed_triangles,
        },
    })
}

fn validate_scalars(mesh: &Mesh, scalars: &[f64]) -> Result<(), SliceError> {
    if scalars.len() != mesh.vertex_count() {
        return Err(SliceError::InvalidScalarCount {
            count: scalars.len(),
            vertex_count: mesh.vertex_count(),
        });
    }
    for (index, &scalar) in scalars.iter().enumerate() {
        if !scalar.is_finite() {
            return Err(SliceError::NonFiniteScalar { index });
        }
    }
    Ok(())
}

fn canonical_level(level: f64) -> f64 {
    if level == 0.0 { 0.0 } else { level }
}

fn check_limit(
    resource: MultiContourResource,
    requested: usize,
    limit: usize,
) -> Result<(), SliceError> {
    if requested > limit {
        Err(SliceError::ResourceLimit {
            resource,
            requested,
            limit,
        })
    } else {
        Ok(())
    }
}

fn checked_output_sum(
    current: usize,
    addition: usize,
    resource: MultiContourResource,
    limit: usize,
) -> Result<usize, SliceError> {
    let requested = current.saturating_add(addition);
    check_limit(resource, requested, limit)?;
    Ok(requested)
}

fn try_vec_with_capacity<T>(
    capacity: usize,
    resource: MultiContourResource,
) -> Result<Vec<T>, SliceError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| SliceError::AllocationFailed {
            resource,
            requested: capacity,
        })?;
    Ok(output)
}

fn try_filled<T: Clone>(
    count: usize,
    value: T,
    resource: MultiContourResource,
) -> Result<Vec<T>, SliceError> {
    let mut output = try_vec_with_capacity(count, resource)?;
    output.resize(count, value);
    Ok(output)
}

fn validate_plane_values(values: &[f64]) -> Result<(), SliceError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(SliceError::InvalidPlane)
    }
}

fn validate_options(options: SliceOptions) -> Result<(), SliceError> {
    if !options.tolerance.is_finite() || options.tolerance < 0.0 {
        return Err(SliceError::InvalidTolerance);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sign {
    Negative,
    Zero,
    Positive,
}

fn classify(value: f64, tolerance: f64) -> Sign {
    if value > tolerance {
        Sign::Positive
    } else if value < -tolerance {
        Sign::Negative
    } else {
        Sign::Zero
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PointKey {
    Vertex(u32),
    Edge(u32, u32),
}

impl PointKey {
    fn source(self) -> SlicePointSource {
        match self {
            Self::Vertex(vertex) => SlicePointSource::Vertex { vertex },
            Self::Edge(a, b) => SlicePointSource::Edge { vertices: [a, b] },
        }
    }
}

#[derive(Clone, Copy)]
struct PointHit {
    key: PointKey,
    position: [f64; 3],
}

#[derive(Clone)]
struct RawSegment {
    endpoints: [PointHit; 2],
    source_triangles: Vec<u32>,
    kind: SliceSegmentKind,
}

#[derive(Clone, Copy)]
struct OnEdgeOwner {
    triangle: u32,
    coplanar: bool,
    forward: bool,
}

#[derive(Clone, Copy)]
enum EdgeInterpolation<'a> {
    Signed(&'a [f64]),
    Scalars {
        scalars: &'a [f64],
        iso_value: f64,
    },
    /// Signed plane distances evaluated on demand: the same values
    /// [`slice_plane`] precomputes for every vertex.
    Plane {
        plane: SlicePlane,
        vertices: &'a [[f32; 3]],
    },
}

impl EdgeInterpolation<'_> {
    fn parameter(self, first: u32, second: u32) -> f64 {
        let first = first as usize;
        let second = second as usize;
        match self {
            Self::Signed(values) => zero_crossing_parameter(values[first], values[second]),
            Self::Scalars { scalars, iso_value } => {
                scalar_crossing_parameter(scalars[first], scalars[second], iso_value)
            }
            Self::Plane { plane, vertices } => zero_crossing_parameter(
                plane.signed_distance(to_f64(vertices[first])),
                plane.signed_distance(to_f64(vertices[second])),
            ),
        }
    }
}

fn extract_contours(
    mesh: &Mesh,
    values: &[f64],
    interpolation: EdgeInterpolation<'_>,
    options: SliceOptions,
) -> Result<SliceResult, SliceError> {
    let signs = values
        .iter()
        .map(|&value| classify(value, options.tolerance))
        .collect::<Vec<_>>();
    extract_contours_classified(
        mesh.vertices(),
        mesh.triangles(),
        interpolation,
        options,
        None,
        0,
        0,
        |vertex| signs[vertex as usize],
    )
}

fn extract_scalar_contours_subset(
    mesh: &Mesh,
    scalars: &[f64],
    iso_value: f64,
    options: SliceOptions,
    active_triangles: &[u32],
    negative_inactive_triangles: usize,
    positive_inactive_triangles: usize,
) -> Result<SliceResult, SliceError> {
    extract_contours_classified(
        mesh.vertices(),
        mesh.triangles(),
        EdgeInterpolation::Scalars { scalars, iso_value },
        options,
        Some(active_triangles),
        negative_inactive_triangles,
        positive_inactive_triangles,
        |vertex| classify(scalars[vertex as usize] - iso_value, options.tolerance),
    )
}

/// [`slice_plane`] restricted to `active_triangles` (ascending), where every
/// other triangle is known to have three strictly positive or three strictly
/// negative vertices (counted by the two inactive totals). Vertex distances
/// are evaluated on demand with the same f64 expression, so the result is
/// identical to [`slice_plane`] on the whole mesh. `validate_plane_values`
/// is not needed: a unit normal, finite f32 coordinates and a finite offset
/// give finite distances.
pub(crate) fn slice_plane_active_subset(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    plane: SlicePlane,
    options: SliceOptions,
    active_triangles: &[u32],
    negative_inactive_triangles: usize,
    positive_inactive_triangles: usize,
) -> Result<SliceResult, SliceError> {
    validate_options(options)?;
    extract_contours_classified(
        vertices,
        triangles,
        EdgeInterpolation::Plane { plane, vertices },
        options,
        Some(active_triangles),
        negative_inactive_triangles,
        positive_inactive_triangles,
        |vertex| {
            classify(
                plane.signed_distance(to_f64(vertices[vertex as usize])),
                options.tolerance,
            )
        },
    )
}

#[cfg(feature = "gpu-core")]
pub(crate) fn validate_slice_options(options: SliceOptions) -> Result<(), SliceError> {
    validate_options(options)
}

/// Points above which the topology finish evaluates positions and segment
/// records in parallel chunks. Below it the finish stays on the calling
/// thread: waking the pool costs more than the work (5,908 points take
/// 0.046 ms serially and 0.073 ms in parallel), and handing only the
/// positions to one pool thread made the call slower and its tail longer
/// once the segments reuse their allocations (wave 15).
const PARALLEL_TOPOLOGY_RECORDS: usize = 1 << 15;

/// Points from which a finish that already runs on a pool thread (the
/// parallel finishes of a group) hands the positions to a second thread:
/// a join there is work stealing. On any other thread it would end in a
/// blocking wait for the pool, which costs more than it saves.
const SPLIT_TOPOLOGY_RECORDS: usize = 4096;

/// Points from which a finish on any other thread hands position chunks to
/// a [`ChunkRunner`] (a helper thread woken while the GPU ran, so no wake
/// is paid after the readback).
pub(crate) const HELPER_TOPOLOGY_RECORDS: usize = 2048;

/// Points per position chunk handed to a [`ChunkRunner`].
const HELPER_CHUNK_POINTS: usize = 512;

/// Runs `chunks` calls of a task (each index once, on any thread, in any
/// order) alongside work of the calling thread.
pub(crate) trait ChunkRunner {
    /// Calls `main` on the calling thread, then helps with the chunks left
    /// and returns once every chunk has run.
    fn run(&self, chunks: usize, task: &(dyn Fn(usize) + Sync), main: &mut dyn FnMut());
}

/// A result with no contour (the starting point of the `_into` emits).
pub(crate) fn empty_slice_result() -> SliceResult {
    SliceResult {
        points: Vec::new(),
        segments: Vec::new(),
        polylines: Vec::new(),
        junctions: Vec::new(),
        tangents: Vec::new(),
        coplanar_triangles: Vec::new(),
        on_contour_edges: Vec::new(),
        diagnostics: SliceDiagnostics::default(),
    }
}

/// Placeholder written where a record is out of range (the emit then
/// reports the records as invalid) and to touch freshly reserved points.
const UNSET_POINT: SlicePoint = SlicePoint {
    position: [0.0; 3],
    source: SlicePointSource::Vertex { vertex: 0 },
};

/// Gives `out` the allocations of a topology slice of about `expected`
/// points and segments ahead of its emit (for example while the GPU runs):
/// touched point storage, one source-triangle vector per segment and the
/// index storage of one closed polyline. [`slice_plane_from_topology_into`]
/// reuses all of it; the emitted value does not depend on this call.
#[cfg(feature = "gpu-core")]
pub(crate) fn reserve_topology_slice(out: &mut SliceResult, expected: usize) {
    if out.points.len() < expected {
        out.points.resize(expected, UNSET_POINT);
    }
    if out.segments.len() < expected {
        out.segments.resize_with(expected, || SliceSegment {
            points: [0; 2],
            source_triangles: Vec::with_capacity(1),
            kind: SliceSegmentKind::Crossing,
        });
    }
    if out.polylines.is_empty() && expected > 0 {
        out.polylines.push(SlicePolyline {
            points: vec![0; expected + 1],
            segments: vec![0; expected],
            closed: false,
        });
    }
}

/// [`slice_plane`] from a GPU-built topology in which every active triangle
/// is a certain crossing (no vertex within the tolerance of the plane, no
/// repeated vertex), written into `out`, whose allocations are reused
/// (points, each segment's `source_triangles`, polyline indices).
///
/// `point_words` holds two words per unique crossed edge in key order,
/// `(a, b | forward << 31)`, where `forward` says whether the point's first
/// occurrence traverses its edge from `a` to `b`; `segment_words` holds
/// three per segment in `slice_plane`'s segment order, `(first point,
/// second point, source triangle)`. The records are read in place (for
/// example from the mapped readback) and validated as they are used:
/// `a < b < vertex_count`, increasing point pairs below the point count and
/// triangles below `triangle_count`. Returns `Ok(false)` for records out of
/// range; `out` then holds no meaningful slice. Positions use the same f64
/// expressions as [`slice_plane`]'s edge hits, so the result is identical.
#[allow(clippy::too_many_arguments)]
pub(crate) fn slice_plane_from_topology_into(
    vertices: &[[f32; 3]],
    vertex_count: usize,
    triangle_count: usize,
    plane: SlicePlane,
    point_words: &[u32],
    segment_words: &[u32],
    negative_inactive_triangles: usize,
    positive_inactive_triangles: usize,
    out: &mut SliceResult,
    scratch: &mut LinkScratch,
    runner: Option<&dyn ChunkRunner>,
) -> Result<bool, SliceError> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    let (Ok(point_records), Ok(segment_records)) = (
        bytemuck::try_cast_slice::<u32, [u32; 2]>(point_words),
        bytemuck::try_cast_slice::<u32, [u32; 3]>(segment_words),
    ) else {
        return Ok(false);
    };
    let point_count = checked_u32_index(point_records.len(), "contour points")?;
    checked_u32_index(segment_records.len(), "contour segments")?;
    let vertex_limit = u32::try_from(vertex_count.min(vertices.len())).unwrap_or(u32::MAX);
    let triangle_limit = u32::try_from(triangle_count).unwrap_or(u32::MAX);
    // The point of a valid record; `None` for a record out of range.
    let make_point = |&[a, packed]: &[u32; 2]| {
        let b = packed & 0x7fff_ffff;
        if !(a < b && b < vertex_limit) {
            return None;
        }
        let forward = packed >> 31 == 1;
        let (first, second) = if forward { (a, b) } else { (b, a) };
        let parameter = zero_crossing_parameter(
            plane.signed_distance(to_f64(vertices[first as usize])),
            plane.signed_distance(to_f64(vertices[second as usize])),
        );
        Some(SlicePoint {
            position: edge_hit(vertices, first, second, parameter).position,
            source: SlicePointSource::Edge { vertices: [a, b] },
        })
    };
    let valid_segment = |&[first, second, triangle]: &[u32; 3]| {
        first < second && second < point_count && triangle < triangle_limit
    };
    let fill_points = |points: &mut Vec<SlicePoint>| {
        let mut valid = true;
        points.clear();
        points.extend(point_records.iter().map(|record| {
            make_point(record).unwrap_or_else(|| {
                valid = false;
                UNSET_POINT
            })
        }));
        valid
    };
    let fill_segments = |segments: &mut Vec<SliceSegment>| {
        let mut valid = true;
        segments.truncate(segment_records.len());
        let reused = segments.len();
        for (segment, record) in segments.iter_mut().zip(segment_records) {
            valid &= valid_segment(record);
            segment.points = [record[0], record[1]];
            segment.source_triangles.clear();
            segment.source_triangles.push(record[2]);
            segment.kind = SliceSegmentKind::Crossing;
        }
        segments.extend(segment_records[reused..].iter().map(|record| {
            valid &= valid_segment(record);
            SliceSegment {
                points: [record[0], record[1]],
                source_triangles: vec![record[2]],
                kind: SliceSegmentKind::Crossing,
            }
        }));
        valid
    };
    let SliceResult {
        points,
        segments,
        polylines,
        junctions,
        tangents,
        coplanar_triangles,
        on_contour_edges,
        diagnostics,
    } = out;
    junctions.clear();
    tangents.clear();
    coplanar_triangles.clear();
    on_contour_edges.clear();
    *diagnostics = SliceDiagnostics {
        positive_triangles: positive_inactive_triangles,
        negative_triangles: negative_inactive_triangles,
        crossing_triangles: segment_records.len(),
        coplanar_triangles: 0,
        tangent_triangles: 0,
    };
    // Links the polylines of valid segments (their point indices are below
    // the point count, whatever the point records hold).
    let mut link = |segments: &[SliceSegment],
                    polylines: &mut Vec<SlicePolyline>,
                    junctions: &mut Vec<SliceJunction>| {
        if !connect_cycles_into(point_records.len(), segments, polylines, scratch)? {
            (*polylines, *junctions) = connect_segments_general(point_records.len(), segments)?;
        }
        Ok::<(), SliceError>(())
    };
    if point_records.len() >= PARALLEL_TOPOLOGY_RECORDS {
        let invalid = AtomicBool::new(false);
        rayon::join(
            || {
                points.clear();
                points.par_extend(point_records.par_iter().with_min_len(1024).map(|record| {
                    make_point(record).unwrap_or_else(|| {
                        invalid.store(true, Ordering::Relaxed);
                        UNSET_POINT
                    })
                }));
            },
            || {
                segments.truncate(segment_records.len());
                segments.resize_with(segment_records.len(), || SliceSegment {
                    points: [0; 2],
                    source_triangles: Vec::with_capacity(1),
                    kind: SliceSegmentKind::Crossing,
                });
                segments
                    .par_iter_mut()
                    .zip(segment_records)
                    .with_min_len(1024)
                    .for_each(|(segment, record)| {
                        if !valid_segment(record) {
                            invalid.store(true, Ordering::Relaxed);
                        }
                        segment.points = [record[0], record[1]];
                        segment.source_triangles.clear();
                        segment.source_triangles.push(record[2]);
                        segment.kind = SliceSegmentKind::Crossing;
                    });
            },
        );
        if invalid.into_inner() {
            return Ok(false);
        }
        link(segments, polylines, junctions)?;
        return Ok(true);
    }
    if point_records.len() >= SPLIT_TOPOLOGY_RECORDS && rayon::current_thread_index().is_some() {
        let (valid_points, linked) = rayon::join(
            || fill_points(points),
            || fill_segments(segments).then(|| link(segments, polylines, junctions)),
        );
        let Some(linked) = linked else {
            return Ok(false);
        };
        linked?;
        return Ok(valid_points);
    }
    if let Some(runner) = runner.filter(|_| {
        point_records.len() >= HELPER_TOPOLOGY_RECORDS && rayon::current_thread_index().is_none()
    }) {
        // Positions in chunks (the runner's helper and this thread), the
        // segments and their links on this thread first.
        let invalid = AtomicBool::new(false);
        points.resize(point_records.len(), UNSET_POINT);
        let chunks: Vec<std::sync::Mutex<(&mut [SlicePoint], &[[u32; 2]])>> = points
            .chunks_mut(HELPER_CHUNK_POINTS)
            .zip(point_records.chunks(HELPER_CHUNK_POINTS))
            .map(std::sync::Mutex::new)
            .collect();
        let task = |index: usize| {
            let mut chunk = chunks[index]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (chunk_points, records) = &mut *chunk;
            for (point, record) in chunk_points.iter_mut().zip(records.iter()) {
                *point = make_point(record).unwrap_or_else(|| {
                    invalid.store(true, Ordering::Relaxed);
                    UNSET_POINT
                });
            }
        };
        let mut linked = None;
        runner.run(chunks.len(), &task, &mut || {
            linked = Some(fill_segments(segments).then(|| link(segments, polylines, junctions)));
        });
        drop(chunks);
        let Some(Some(linked)) = linked else {
            return Ok(false);
        };
        linked?;
        return Ok(!invalid.into_inner());
    }
    if !(fill_points(points) & fill_segments(segments)) {
        return Ok(false);
    }
    link(segments, polylines, junctions)?;
    Ok(true)
}

/// Per-triangle contour records in processing order.
struct TriangleContours {
    raw_segments: Vec<RawSegment>,
    raw_tangents: Vec<(PointHit, u32)>,
    coplanar_triangles: Vec<u32>,
    on_edge_owners: Vec<((u32, u32), OnEdgeOwner)>,
    diagnostics: SliceDiagnostics,
}

impl TriangleContours {
    fn new() -> Self {
        Self {
            raw_segments: Vec::new(),
            raw_tangents: Vec::new(),
            coplanar_triangles: Vec::new(),
            on_edge_owners: Vec::new(),
            diagnostics: SliceDiagnostics::default(),
        }
    }

    /// Appends the records of triangles processed after `self`'s.
    fn append(&mut self, mut later: Self) {
        self.raw_segments.append(&mut later.raw_segments);
        self.raw_tangents.append(&mut later.raw_tangents);
        self.coplanar_triangles.append(&mut later.coplanar_triangles);
        self.on_edge_owners.append(&mut later.on_edge_owners);
        let (into, from) = (&mut self.diagnostics, later.diagnostics);
        into.positive_triangles += from.positive_triangles;
        into.negative_triangles += from.negative_triangles;
        into.crossing_triangles += from.crossing_triangles;
        into.coplanar_triangles += from.coplanar_triangles;
        into.tangent_triangles += from.tangent_triangles;
    }

    fn process(
        &mut self,
        vertices: &[[f32; 3]],
        interpolation: EdgeInterpolation<'_>,
        sign: &impl Fn(u32) -> Sign,
        triangle_index: u32,
        triangle: [u32; 3],
    ) {
        let diagnostics = &mut self.diagnostics;
        let triangle_signs = triangle.map(sign);
        let zero_count = triangle_signs
            .iter()
            .filter(|&&sign| sign == Sign::Zero)
            .count();
        let positive_count = triangle_signs
            .iter()
            .filter(|&&sign| sign == Sign::Positive)
            .count();
        let negative_count = 3 - zero_count - positive_count;

        if zero_count == 3 {
            diagnostics.coplanar_triangles += 1;
            self.coplanar_triangles.push(triangle_index);
            for [a, b] in triangle_edges(triangle) {
                self.on_edge_owners.push((
                    ordered_edge(a, b),
                    OnEdgeOwner {
                        triangle: triangle_index,
                        coplanar: true,
                        forward: a < b,
                    },
                ));
            }
            return;
        }
        if zero_count == 2 {
            diagnostics.crossing_triangles += 1;
            let [a, b] = triangle_edges(triangle)
                .into_iter()
                .find(|[a, b]| sign(*a) == Sign::Zero && sign(*b) == Sign::Zero)
                .expect("a triangle with two zero vertices has one on-contour edge");
            self.on_edge_owners.push((
                ordered_edge(a, b),
                OnEdgeOwner {
                    triangle: triangle_index,
                    coplanar: false,
                    forward: a < b,
                },
            ));
            return;
        }
        if positive_count == 3 {
            diagnostics.positive_triangles += 1;
            return;
        }
        if negative_count == 3 {
            diagnostics.negative_triangles += 1;
            return;
        }

        // A linear triangle contributes at most two unique contour points.
        // Keep its three edge hits on the stack; a per-triangle tree
        // allocation is unnecessary on the common crossing path.
        let mut hits = [None::<PointHit>; 3];
        let mut hit_count = 0;
        for corner in 0..3 {
            let next = (corner + 1) % 3;
            let (a, b) = (triangle[corner], triangle[next]);
            let hit = match (triangle_signs[corner], triangle_signs[next]) {
                (Sign::Zero, _) => Some(vertex_hit(vertices, a)),
                (_, Sign::Zero) => Some(vertex_hit(vertices, b)),
                (Sign::Negative, Sign::Positive) | (Sign::Positive, Sign::Negative) => {
                    Some(edge_hit(vertices, a, b, interpolation.parameter(a, b)))
                }
                _ => None,
            };
            if let Some(hit) = hit
                && !hits[..hit_count]
                    .iter()
                    .flatten()
                    .any(|existing| existing.key == hit.key)
            {
                hits[hit_count] = Some(hit);
                hit_count += 1;
            }
        }

        match hit_count {
            0 => {
                if positive_count != 0 {
                    diagnostics.positive_triangles += 1;
                } else {
                    diagnostics.negative_triangles += 1;
                }
            }
            1 => {
                diagnostics.tangent_triangles += 1;
                self.raw_tangents
                    .push((hits[0].expect("one hit"), triangle_index));
            }
            2 => {
                diagnostics.crossing_triangles += 1;
                let first = hits[0].expect("first endpoint");
                let second = hits[1].expect("second endpoint");
                let endpoints = if first.key <= second.key {
                    [first, second]
                } else {
                    [second, first]
                };
                self.raw_segments.push(RawSegment {
                    endpoints,
                    source_triangles: vec![triangle_index],
                    kind: SliceSegmentKind::Crossing,
                });
            }
            _ => unreachable!("a linear triangle contour has at most two unique points"),
        }
    }
}

/// Active-triangle lists at least this long are processed in parallel
/// chunks whose records are concatenated in order.
const PARALLEL_ACTIVE_TRIANGLES: usize = 4096;
const ACTIVE_TRIANGLE_CHUNK: usize = 1024;

#[allow(clippy::too_many_arguments)]
fn extract_contours_classified(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    interpolation: EdgeInterpolation<'_>,
    options: SliceOptions,
    active_triangles: Option<&[u32]>,
    negative_inactive_triangles: usize,
    positive_inactive_triangles: usize,
    sign: impl Fn(u32) -> Sign + Sync,
) -> Result<SliceResult, SliceError> {
    let mut contours = TriangleContours::new();
    contours.diagnostics.positive_triangles = positive_inactive_triangles;
    contours.diagnostics.negative_triangles = negative_inactive_triangles;
    match active_triangles {
        Some(active) if active.len() >= PARALLEL_ACTIVE_TRIANGLES => {
            use rayon::prelude::*;
            let chunks = active
                .par_chunks(ACTIVE_TRIANGLE_CHUNK)
                .map(|chunk| {
                    let mut local = TriangleContours::new();
                    for &triangle_index in chunk {
                        local.process(
                            vertices,
                            interpolation,
                            &sign,
                            triangle_index,
                            triangles[triangle_index as usize],
                        );
                    }
                    local
                })
                .collect::<Vec<_>>();
            for chunk in chunks {
                contours.append(chunk);
            }
        }
        Some(active) => {
            for &triangle_index in active {
                contours.process(
                    vertices,
                    interpolation,
                    &sign,
                    triangle_index,
                    triangles[triangle_index as usize],
                );
            }
        }
        None => {
            for (triangle_index, &triangle) in triangles.iter().enumerate() {
                let triangle_index = checked_u32_index(triangle_index, "source triangles")?;
                contours.process(vertices, interpolation, &sign, triangle_index, triangle);
            }
        }
    }
    let TriangleContours {
        mut raw_segments,
        mut raw_tangents,
        coplanar_triangles,
        on_edge_owners: owner_records,
        diagnostics,
    } = contours;
    let mut on_edge_owners = BTreeMap::<(u32, u32), Vec<OnEdgeOwner>>::new();
    for (edge, owner) in owner_records {
        on_edge_owners.entry(edge).or_default().push(owner);
    }

    let mut raw_on_edges = Vec::with_capacity(on_edge_owners.len());
    for (&(a, b), owners) in &on_edge_owners {
        let source_triangles = owners
            .iter()
            .map(|owner| owner.triangle)
            .collect::<Vec<_>>();
        let coplanar_sources = owners
            .iter()
            .filter_map(|owner| owner.coplanar.then_some(owner.triangle))
            .collect::<Vec<_>>();
        let orientation_conflict = owners.len() == 2 && owners[0].forward == owners[1].forward;
        let kind = if owners.len() > 2 || orientation_conflict {
            SliceSegmentKind::OnContourNonManifold
        } else if owners.len() == 2 && owners.iter().all(|owner| owner.coplanar) {
            SliceSegmentKind::CoplanarInterior
        } else {
            SliceSegmentKind::OnContourBoundary
        };
        let segment = RawSegment {
            endpoints: [vertex_hit(vertices, a), vertex_hit(vertices, b)],
            source_triangles: source_triangles.clone(),
            kind,
        };
        if kind != SliceSegmentKind::CoplanarInterior || options.include_coplanar_interior_edges {
            raw_segments.push(segment.clone());
        }
        raw_on_edges.push(((a, b), segment, coplanar_sources));
    }

    raw_segments.sort_by(|left, right| raw_segment_key(left).cmp(&raw_segment_key(right)));
    raw_tangents.sort_by_key(|(hit, triangle)| (hit.key, *triangle));

    // Number the unique points in key order. Every endpoint occurrence is
    // listed in insertion order (segments, tangents, on-contour edges); a
    // sort by (key, occurrence) keeps the first occurrence's position for
    // each key, and each occurrence receives its point index directly.
    let occurrence_count = 2 * raw_segments.len() + raw_tangents.len() + 2 * raw_on_edges.len();
    let mut occurrences = Vec::with_capacity(occurrence_count);
    let mut positions = Vec::with_capacity(occurrence_count);
    for segment in &raw_segments {
        for endpoint in segment.endpoints {
            occurrences.push((endpoint.key, occurrences.len() as u32));
            positions.push(endpoint.position);
        }
    }
    for (hit, _) in &raw_tangents {
        occurrences.push((hit.key, occurrences.len() as u32));
        positions.push(hit.position);
    }
    for (_, segment, _) in &raw_on_edges {
        for endpoint in segment.endpoints {
            occurrences.push((endpoint.key, occurrences.len() as u32));
            positions.push(endpoint.position);
        }
    }
    checked_u32_index(occurrences.len(), "contour point occurrences")?;
    // Integer sort keys in `PointKey` order: variant, then its vertex IDs,
    // then the occurrence.
    let mut sort_keys = occurrences
        .iter()
        .map(|&(key, occurrence)| {
            let (variant, a, b) = match key {
                PointKey::Vertex(vertex) => (0_u128, vertex, 0),
                PointKey::Edge(a, b) => (1, a, b),
            };
            (variant << 96) | (u128::from(a) << 64) | (u128::from(b) << 32) | u128::from(occurrence)
        })
        .collect::<Vec<_>>();
    sort_keys.sort_unstable();
    let mut occurrence_points = vec![0_u32; occurrences.len()];
    let mut points = Vec::with_capacity(occurrences.len() / 2 + 1);
    let mut previous = None;
    for &sort_key in &sort_keys {
        let occurrence = sort_key as u32;
        let key_bits = sort_key >> 32;
        if previous != Some(key_bits) {
            checked_u32_index(points.len(), "contour points")?;
            points.push(SlicePoint {
                position: positions[occurrence as usize],
                source: occurrences[occurrence as usize].0.source(),
            });
            previous = Some(key_bits);
        }
        occurrence_points[occurrence as usize] = (points.len() - 1) as u32;
    }

    let segment_occurrences = 2 * raw_segments.len();
    let segments = raw_segments
        .into_iter()
        .enumerate()
        .map(|(index, segment)| SliceSegment {
            points: [occurrence_points[2 * index], occurrence_points[2 * index + 1]],
            source_triangles: segment.source_triangles,
            kind: segment.kind,
        })
        .collect::<Vec<_>>();
    let edge_occurrences = segment_occurrences + raw_tangents.len();
    let tangents = raw_tangents
        .into_iter()
        .enumerate()
        .map(|(index, (_, source_triangle))| SliceTangent {
            point: occurrence_points[segment_occurrences + index],
            source_triangle,
        })
        .collect();
    let on_contour_edges = raw_on_edges
        .into_iter()
        .enumerate()
        .map(|(index, ((a, b), segment, coplanar_sources))| OnContourEdge {
            vertices: [a, b],
            points: [
                occurrence_points[edge_occurrences + 2 * index],
                occurrence_points[edge_occurrences + 2 * index + 1],
            ],
            source_triangles: segment.source_triangles,
            coplanar_triangles: coplanar_sources,
            kind: segment.kind,
        })
        .collect::<Vec<_>>();
    let (polylines, junctions) = connect_segments(points.len(), &segments)?;

    Ok(SliceResult {
        points,
        segments,
        polylines,
        junctions,
        tangents,
        coplanar_triangles,
        on_contour_edges,
        diagnostics,
    })
}

fn raw_segment_key(segment: &RawSegment) -> (PointKey, PointKey, SliceSegmentKind, &[u32]) {
    (
        segment.endpoints[0].key,
        segment.endpoints[1].key,
        segment.kind,
        &segment.source_triangles,
    )
}

fn triangle_edges(triangle: [u32; 3]) -> [[u32; 2]; 3] {
    [
        [triangle[0], triangle[1]],
        [triangle[1], triangle[2]],
        [triangle[2], triangle[0]],
    ]
}

fn ordered_edge(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn vertex_hit(vertices: &[[f32; 3]], vertex: u32) -> PointHit {
    PointHit {
        key: PointKey::Vertex(vertex),
        position: to_f64(vertices[vertex as usize]),
    }
}

fn edge_hit(vertices: &[[f32; 3]], first: u32, second: u32, parameter: f64) -> PointHit {
    let (a, b) = ordered_edge(first, second);
    let t = if (a, b) == (first, second) {
        parameter
    } else {
        1.0 - parameter
    };
    let position_a = to_f64(vertices[a as usize]);
    let position_b = to_f64(vertices[b as usize]);
    PointHit {
        key: PointKey::Edge(a, b),
        position: lerp3(position_a, position_b, t),
    }
}

fn connect_segments(
    point_count: usize,
    segments: &[SliceSegment],
) -> Result<(Vec<SlicePolyline>, Vec<SliceJunction>), SliceError> {
    if let Some(polylines) = connect_cycles(point_count, segments)? {
        return Ok((polylines, Vec::new()));
    }
    connect_segments_general(point_count, segments)
}

fn connect_segments_general(
    point_count: usize,
    segments: &[SliceSegment],
) -> Result<(Vec<SlicePolyline>, Vec<SliceJunction>), SliceError> {
    // A regular contour has degree two at every point. Keep those two segment
    // IDs inline, spilling only at genuine non-manifold junctions.
    let mut incident = vec![SmallVec::<[u32; 2]>::new(); point_count];
    for (segment_index, segment) in segments.iter().enumerate() {
        let segment_index = checked_u32_index(segment_index, "contour segments")?;
        incident[segment.points[0] as usize].push(segment_index);
        incident[segment.points[1] as usize].push(segment_index);
    }
    for edges in &mut incident {
        edges.sort_unstable();
    }
    let junctions = incident
        .iter()
        .enumerate()
        .filter(|(_, edges)| edges.len() > 2)
        .map(|(point, edges)| {
            Ok(SliceJunction {
                point: checked_u32_index(point, "contour points")?,
                incident_segments: edges.to_vec(),
            })
        })
        .collect::<Result<Vec<_>, SliceError>>()?;

    let mut visited = vec![false; segments.len()];
    let mut polylines = Vec::new();
    for (point, edges) in incident.iter().enumerate() {
        if edges.len() == 2 {
            continue;
        }
        for &segment in edges {
            if !visited[segment as usize] {
                polylines.push(walk_trail(
                    checked_u32_index(point, "contour points")?,
                    segment,
                    segments,
                    &incident,
                    &mut visited,
                ));
            }
        }
    }
    for segment in 0..segments.len() {
        let segment = checked_u32_index(segment, "contour segments")?;
        if !visited[segment as usize] {
            let endpoints = segments[segment as usize].points;
            polylines.push(walk_trail(
                endpoints[0].min(endpoints[1]),
                segment,
                segments,
                &incident,
                &mut visited,
            ));
        }
    }
    polylines.sort_by(|left, right| {
        left.points
            .cmp(&right.points)
            .then_with(|| left.segments.cmp(&right.segments))
    });
    Ok((polylines, junctions))
}

/// Reusable arrays of [`connect_cycles_into`].
#[derive(Default)]
pub(crate) struct LinkScratch {
    incident: Vec<[u32; 2]>,
    visited: Vec<bool>,
}

/// [`connect_segments`] when every point has exactly two incident segments
/// (closed contours, the usual GPU topology case): no junctions, and every
/// trail starts at the smaller endpoint of its first unvisited segment, as
/// in the general path. Returns `None` for any other degree.
fn connect_cycles(
    point_count: usize,
    segments: &[SliceSegment],
) -> Result<Option<Vec<SlicePolyline>>, SliceError> {
    let mut polylines = Vec::new();
    let linked =
        connect_cycles_into(point_count, segments, &mut polylines, &mut LinkScratch::default())?;
    Ok(linked.then_some(polylines))
}

/// [`connect_cycles`] into `polylines`, reusing its vectors and `scratch`.
/// Returns `false`, with `polylines` untouched, for any degree other than
/// two.
fn connect_cycles_into(
    point_count: usize,
    segments: &[SliceSegment],
    polylines: &mut Vec<SlicePolyline>,
    scratch: &mut LinkScratch,
) -> Result<bool, SliceError> {
    if segments.len() != point_count || segments.is_empty() {
        return Ok(false);
    }
    // The general path's per-segment index check.
    checked_u32_index(segments.len() - 1, "contour segments")?;
    const NONE: u32 = u32::MAX;
    // Incident segment IDs, ascending (pushed in segment order).
    let incident = &mut scratch.incident;
    incident.clear();
    incident.resize(point_count, [NONE; 2]);
    for (segment_index, segment) in segments.iter().enumerate() {
        for point in segment.points {
            let slot = &mut incident[point as usize];
            if slot[0] == NONE {
                slot[0] = segment_index as u32;
            } else if slot[1] == NONE {
                slot[1] = segment_index as u32;
            } else {
                return Ok(false);
            }
        }
    }
    // Every point has two entries once none has more and the counts match.
    let visited = &mut scratch.visited;
    visited.clear();
    visited.resize(segments.len(), false);
    let mut count = 0;
    for segment in 0..segments.len() {
        if !visited[segment] {
            let endpoints = segments[segment].points;
            if count == polylines.len() {
                polylines.push(SlicePolyline {
                    points: Vec::new(),
                    segments: Vec::new(),
                    closed: false,
                });
            }
            walk_trail_into(
                endpoints[0].min(endpoints[1]),
                segment as u32,
                segments,
                incident,
                visited,
                &mut polylines[count],
            );
            count += 1;
        }
    }
    polylines.truncate(count);
    polylines.sort_by(|left, right| {
        left.points
            .cmp(&right.points)
            .then_with(|| left.segments.cmp(&right.segments))
    });
    Ok(true)
}

fn walk_trail<I: AsRef<[u32]>>(
    start: u32,
    first_segment: u32,
    segments: &[SliceSegment],
    incident: &[I],
    visited: &mut [bool],
) -> SlicePolyline {
    let mut polyline = SlicePolyline {
        points: Vec::new(),
        segments: Vec::new(),
        closed: false,
    };
    walk_trail_into(start, first_segment, segments, incident, visited, &mut polyline);
    polyline
}

/// Walks one trail into `polyline`, reusing its vectors.
fn walk_trail_into<I: AsRef<[u32]>>(
    start: u32,
    first_segment: u32,
    segments: &[SliceSegment],
    incident: &[I],
    visited: &mut [bool],
    polyline: &mut SlicePolyline,
) {
    let points = &mut polyline.points;
    let trail = &mut polyline.segments;
    points.clear();
    points.push(start);
    trail.clear();
    let mut current_point = start;
    let mut current_segment = first_segment;
    loop {
        if visited[current_segment as usize] {
            break;
        }
        visited[current_segment as usize] = true;
        trail.push(current_segment);
        let endpoints = segments[current_segment as usize].points;
        let next_point = if endpoints[0] == current_point {
            endpoints[1]
        } else {
            endpoints[0]
        };
        points.push(next_point);
        if next_point == start || incident[next_point as usize].as_ref().len() != 2 {
            break;
        }
        let next_segment = incident[next_point as usize]
            .as_ref()
            .iter()
            .copied()
            .find(|&candidate| !visited[candidate as usize]);
        let Some(next_segment) = next_segment else {
            break;
        };
        current_point = next_point;
        current_segment = next_segment;
    }
    polyline.closed = points.len() > 2 && points.first() == points.last();
}

mod caps;
#[cfg(not(target_arch = "wasm32"))]
mod emit_helper;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use emit_helper::EmitHelper;
#[cfg(not(target_arch = "wasm32"))]
mod cpu_split;
#[cfg(any(feature = "gpu-core", not(target_arch = "wasm32")))]
mod gpu_split_finish;
#[cfg(feature = "gpu-core")]
pub(crate) use gpu_split_finish::{SplitClassification, SplitSource, split_from_classification};

/// Provenance of a triangle emitted by plane splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitTriangleSource {
    Source { triangle: u32 },
    Cap { contour: u32 },
}

/// One side of a plane split. `mesh` is `None` when that half-space is empty.
#[derive(Clone, Debug)]
pub struct SplitMeshSide {
    pub mesh: Option<Mesh>,
    pub triangle_provenance: Vec<SplitTriangleSource>,
}

/// Optional plane-split and cap controls.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaneSplitOptions {
    pub slice: SliceOptions,
    pub cap: bool,
    /// Material assigned to generated caps. Supplying one also creates a
    /// material channel for an otherwise unmaterialed source mesh.
    pub cap_material: Option<u32>,
}

/// Two clipped meshes plus the exact contour graph shared by their cut edges.
#[derive(Clone, Debug)]
pub struct PlaneSplit {
    pub negative: SplitMeshSide,
    pub positive: SplitMeshSide,
    pub contour: SliceResult,
    pub capped: bool,
}

/// Splits triangles against a plane and optionally caps a proven-valid cut.
///
/// Splitting itself accepts open and non-manifold inputs and retains their
/// topology. Capping is deliberately stricter: it requires a closed manifold
/// source, simple non-nested closed contours, and no tangent/coplanar ambiguity.
pub fn split_mesh_by_plane(
    mesh: &Mesh,
    plane: SlicePlane,
    options: PlaneSplitOptions,
) -> Result<PlaneSplit, SliceError> {
    validate_options(options.slice)?;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(result) = cpu_split::sparse_split(mesh, plane, options) {
        return result;
    }
    split_mesh_by_plane_general(mesh, plane, options)
}

/// The distance from the plane that rounding hides in this mesh: one step of
/// `f32` at its largest coordinate.
///
/// As [`SliceOptions::tolerance`] of a plane split, vertices so close to the
/// plane count as lying on it. Otherwise each of them gets cut points right
/// next to it, with a row of triangles that have next to no area. It is the
/// largest tolerance with which a split can make caps.
pub fn plane_split_tolerance(mesh: &Mesh) -> f64 {
    split_tolerance_of(mesh.vertices())
}

fn split_tolerance_of(vertices: &[[f32; 3]]) -> f64 {
    let largest = vertices.as_flattened().iter().fold(0.0_f32, |all, v| all.max(v.abs()));
    f64::from(largest) * f64::from(f32::EPSILON)
}

/// [`split_mesh_by_plane`] that also closes cuts which that one refuses.
///
/// The cut faces can have holes, and the plane can run through vertices and
/// along edges. It still refuses to cap when a triangle lies on the plane, or
/// when outlines of the cut cross each other.
///
/// On a dense mesh the cut can leave triangles that rounding to mesh precision
/// flattens to a line. Without them the surface has gaps, so the strict split
/// refuses to cap it. Here they stay: both sides are closed, and
/// [`TopologyReport::degenerate_triangles`](crate::TopologyReport) can be
/// above zero. [`plane_split_tolerance`] avoids most of them.
pub fn split_mesh_by_plane_keeping_flat(
    mesh: &Mesh,
    plane: SlicePlane,
    options: PlaneSplitOptions,
) -> Result<PlaneSplit, SliceError> {
    validate_options(options.slice)?;
    split_mesh_by_plane_serial(mesh, plane, options, true)
}

// Serial reference and fallback after validating the slice options.
fn split_mesh_by_plane_general(
    mesh: &Mesh,
    plane: SlicePlane,
    options: PlaneSplitOptions,
) -> Result<PlaneSplit, SliceError> {
    split_mesh_by_plane_serial(mesh, plane, options, false)
}

fn split_mesh_by_plane_serial(
    mesh: &Mesh,
    plane: SlicePlane,
    options: PlaneSplitOptions,
    keep_flat: bool,
) -> Result<PlaneSplit, SliceError> {
    let values = mesh
        .vertices()
        .iter()
        .map(|position| plane.signed_distance(to_f64(*position)))
        .collect::<Vec<_>>();
    validate_plane_values(&values)?;
    let contour = extract_contours(
        mesh,
        &values,
        EdgeInterpolation::Signed(&values),
        options.slice,
    )?;
    let has_cut = !contour.segments.is_empty();
    let cap_loops = if options.cap && has_cut {
        if options.slice.tolerance > plane_split_tolerance(mesh) {
            return Err(SliceError::CannotCap {
                reason: "a classification band above the precision of the mesh cannot prove planar cap vertices",
            });
        }
        if !mesh.topology_report().is_closed_manifold() {
            return Err(SliceError::CannotCap {
                reason: "the source mesh is not a closed oriented manifold",
            });
        }
        if keep_flat {
            if !contour.coplanar_triangles.is_empty() {
                return Err(SliceError::CannotCap {
                    reason: "a triangle lies on the plane",
                });
            }
            Vec::new()
        } else if !contour.has_proven_cap_topology() {
            return Err(SliceError::CannotCap {
                reason: "the contour has branches, tangencies, open trails, or coplanar facets",
            });
        } else {
            validate_and_triangulate_caps(&contour, plane)?
        }
    } else {
        Vec::new()
    };

    let material_channel = mesh.triangle_materials().is_some() || options.cap_material.is_some();
    let mut negative = SideBuilder::new(mesh, &values, material_channel);
    let mut positive = SideBuilder::new(mesh, &values, material_channel);
    negative.keep_flat = keep_flat;
    positive.keep_flat = keep_flat;
    let signs = values
        .iter()
        .map(|&value| classify(value, options.slice.tolerance))
        .collect::<Vec<_>>();
    let mut cut_edges = caps::CutEdges::default();
    for (triangle_index, &triangle) in mesh.triangles().iter().enumerate() {
        let triangle_index = checked_u32_index(triangle_index, "source triangles")?;
        let negative_polygon = clip_triangle(mesh, &values, &signs, triangle, HalfSpace::Negative);
        if keep_flat && options.cap {
            cut_edges.add(&negative_polygon, |vertex| signs[vertex as usize]);
        }
        negative.add_polygon(negative_polygon, triangle_index)?;
        let positive_polygon = clip_triangle(mesh, &values, &signs, triangle, HalfSpace::Positive);
        positive.add_polygon(positive_polygon, triangle_index)?;
    }

    for (contour_index, cap) in cap_loops.iter().enumerate() {
        let contour_index = checked_u32_index(contour_index, "cap contours")?;
        for &triangle in &cap.triangles {
            negative.add_cap_triangle(
                &contour,
                triangle,
                contour_index,
                false,
                options.cap_material.unwrap_or(0),
            )?;
            positive.add_cap_triangle(
                &contour,
                triangle,
                contour_index,
                true,
                options.cap_material.unwrap_or(0),
            )?;
        }
    }

    let has_cut = if keep_flat { !cut_edges.is_empty() } else { has_cut };
    if has_cut && keep_flat && options.cap {
        // The outlines of the contour, by a point of each.
        let mut outlines = BTreeMap::new();
        for (index, polyline) in contour.polylines.iter().enumerate() {
            let index = checked_u32_index(index, "cap contours")?;
            for &point in &polyline.points {
                outlines.entry(point_key(contour.points[point as usize].source)).or_insert(index);
            }
        }
        for (first, corners) in cut_edges.triangulate(plane)? {
            let source = SplitTriangleSource::Cap {
                contour: outlines.get(&first).copied().unwrap_or(0),
            };
            let material = options.cap_material.unwrap_or(0);
            let push = |side: &mut SideBuilder<'_>, corners: [PointHit; 3]| {
                let [a, b, c] = corners.map(|hit| side.intern(hit));
                side.push_triangle([a?, b?, c?], source, material);
                Ok::<_, SliceError>(())
            };
            push(&mut negative, corners)?;
            push(&mut positive, [corners[0], corners[2], corners[1]])?;
        }
        negative.part_touching_edges(plane.normal)?;
        positive.part_touching_edges(plane.normal)?;
    }

    let negative = negative.finish()?;
    let positive = positive.finish()?;
    let capped = options.cap && has_cut;
    if capped
        && [&negative, &positive].into_iter().any(|side| {
            side.mesh.as_ref().is_none_or(|mesh| {
                let mut topology = mesh.topology_report();
                if keep_flat {
                    topology.degenerate_triangles = 0;
                }
                !topology.is_closed_manifold()
            })
        })
    {
        return Err(SliceError::CannotCap {
            reason: "the rounded split meshes do not retain closed oriented manifold topology",
        });
    }

    Ok(PlaneSplit {
        negative,
        positive,
        contour,
        capped,
    })
}

#[derive(Clone, Copy)]
enum HalfSpace {
    Negative,
    Positive,
}

impl HalfSpace {
    fn contains(self, sign: Sign) -> bool {
        match self {
            Self::Negative => sign != Sign::Positive,
            Self::Positive => sign != Sign::Negative,
        }
    }
}

fn clip_triangle(
    mesh: &Mesh,
    values: &[f64],
    signs: &[Sign],
    triangle: [u32; 3],
    half_space: HalfSpace,
) -> Vec<PointHit> {
    clip_triangle_by(
        mesh.vertices(),
        triangle,
        half_space,
        |vertex| values[vertex as usize],
        |vertex| signs[vertex as usize],
    )
}

/// [`clip_triangle`] with per-vertex values and signs supplied by closures.
fn clip_triangle_by(
    vertices: &[[f32; 3]],
    triangle: [u32; 3],
    half_space: HalfSpace,
    value: impl Fn(u32) -> f64,
    sign: impl Fn(u32) -> Sign,
) -> Vec<PointHit> {
    let mut output = Vec::with_capacity(4);
    for edge in 0..3 {
        let current = triangle[edge];
        let next = triangle[(edge + 1) % 3];
        let current_inside = half_space.contains(sign(current));
        let next_inside = half_space.contains(sign(next));
        if current_inside {
            push_distinct_hit(&mut output, vertex_hit(vertices, current));
        }
        if current_inside != next_inside {
            let hit = match (sign(current), sign(next)) {
                (Sign::Zero, _) => vertex_hit(vertices, current),
                (_, Sign::Zero) => vertex_hit(vertices, next),
                _ => edge_hit(
                    vertices,
                    current,
                    next,
                    zero_crossing_parameter(value(current), value(next)),
                ),
            };
            push_distinct_hit(&mut output, hit);
        }
    }
    if output.len() > 1 && output.first().map(|hit| hit.key) == output.last().map(|hit| hit.key) {
        output.pop();
    }
    output
}

fn push_distinct_hit(output: &mut Vec<PointHit>, hit: PointHit) {
    if output.last().is_none_or(|last| last.key != hit.key) {
        output.push(hit);
    }
}

struct SideBuilder<'a> {
    /// Keep triangles without area.
    keep_flat: bool,
    source: &'a Mesh,
    values: &'a [f64],
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    provenance: Vec<SplitTriangleSource>,
    source_vertices: Vec<Option<u32>>,
    edge_vertices: BTreeMap<(u32, u32), u32>,
    normals: Option<Vec<[f32; 3]>>,
    tangents: Option<Vec<[f32; 4]>>,
    tex_coords_0: Option<Vec<[f32; 2]>>,
    colors_0: Option<Vec<[f32; 4]>>,
    materials: Option<Vec<u32>>,
}

impl<'a> SideBuilder<'a> {
    fn new(source: &'a Mesh, values: &'a [f64], material_channel: bool) -> Self {
        let attributes = source.attributes();
        Self {
            keep_flat: false,
            source,
            values,
            vertices: Vec::new(),
            triangles: Vec::new(),
            provenance: Vec::new(),
            source_vertices: vec![None; source.vertex_count()],
            edge_vertices: BTreeMap::new(),
            normals: attributes.normals.as_ref().map(|_| Vec::new()),
            tangents: attributes.tangents.as_ref().map(|_| Vec::new()),
            tex_coords_0: attributes.tex_coords_0.as_ref().map(|_| Vec::new()),
            colors_0: attributes.colors_0.as_ref().map(|_| Vec::new()),
            materials: material_channel.then(Vec::new),
        }
    }

    fn add_polygon(
        &mut self,
        polygon: Vec<PointHit>,
        source_triangle: u32,
    ) -> Result<(), SliceError> {
        if polygon.len() < 3 {
            return Ok(());
        }
        let indices = polygon
            .into_iter()
            .map(|hit| self.intern(hit))
            .collect::<Result<Vec<_>, _>>()?;
        let mut indices = indices;
        if self.keep_flat && indices.len() == 4 {
            self.turn_quad(&mut indices);
        }
        for index in 1..indices.len() - 1 {
            self.push_triangle(
                [indices[0], indices[index], indices[index + 1]],
                SplitTriangleSource::Source {
                    triangle: source_triangle,
                },
                self.source
                    .triangle_materials()
                    .map_or(0, |materials| materials[source_triangle as usize]),
            );
        }
        Ok(())
    }

    /// Starts at the diagonal whose smaller triangle is the larger one, so that
    /// a short side does not leave a triangle without area.
    fn turn_quad(&self, quad: &mut [u32]) {
        let corner = |i: usize| to_f64(self.vertices[quad[i % 4] as usize]);
        let area = |a: usize, b: usize, c: usize| {
            squared_length(cross(subtract(corner(b), corner(a)), subtract(corner(c), corner(a))))
        };
        let smaller = |i: usize| area(i, i + 1, i + 2).min(area(i, i + 2, i + 3));
        if smaller(1) > smaller(0) {
            quad.rotate_left(1);
        }
    }

    fn add_cap_triangle(
        &mut self,
        contour: &SliceResult,
        points: [u32; 3],
        contour_index: u32,
        reverse: bool,
        material: u32,
    ) -> Result<(), SliceError> {
        let mut indices = [0; 3];
        for (output, point) in indices.iter_mut().zip(points) {
            let point = contour.points[point as usize];
            *output = self.intern(PointHit {
                key: point_key(point.source),
                position: point.position,
            })?;
        }
        if reverse {
            indices.swap(1, 2);
        }
        if !self.push_triangle(
            indices,
            SplitTriangleSource::Cap {
                contour: contour_index,
            },
            material,
        ) {
            return Err(SliceError::CannotCap {
                reason: "a generated cap triangle collapsed after conversion to mesh precision",
            });
        }
        Ok(())
    }

    fn push_triangle(
        &mut self,
        triangle: [u32; 3],
        provenance: SplitTriangleSource,
        material: u32,
    ) -> bool {
        if triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[2] == triangle[0] {
            return false;
        }
        let [a, b, c] = triangle.map(|index| to_f64(self.vertices[index as usize]));
        if !self.keep_flat && squared_length(cross(subtract(b, a), subtract(c, a))) == 0.0 {
            return false;
        }
        self.triangles.push(triangle);
        self.provenance.push(provenance);
        if let Some(materials) = &mut self.materials {
            materials.push(material);
        }
        true
    }

    fn intern(&mut self, hit: PointHit) -> Result<u32, SliceError> {
        match hit.key {
            PointKey::Vertex(vertex) => {
                if let Some(index) = self.source_vertices[vertex as usize] {
                    return Ok(index);
                }
                let index = self.push_vertex(hit.position, VertexWeights::Source(vertex))?;
                self.source_vertices[vertex as usize] = Some(index);
                Ok(index)
            }
            PointKey::Edge(a, b) => {
                if let Some(&index) = self.edge_vertices.get(&(a, b)) {
                    return Ok(index);
                }
                let t = zero_crossing_parameter(self.values[a as usize], self.values[b as usize]);
                let index = self.push_vertex(hit.position, VertexWeights::Edge(a, b, t))?;
                self.edge_vertices.insert((a, b), index);
                Ok(index)
            }
        }
    }

    fn push_vertex(
        &mut self,
        position: [f64; 3],
        weights: VertexWeights,
    ) -> Result<u32, SliceError> {
        let index = checked_u32_index(self.vertices.len(), "split vertices")?;
        self.vertices.push(position.map(|value| value as f32));
        let attributes = self.source.attributes();
        if let (Some(output), Some(source)) = (&mut self.normals, &attributes.normals) {
            output.push(split_normal(source, weights));
        }
        if let (Some(output), Some(source)) = (&mut self.tangents, &attributes.tangents) {
            output.push(split_tangent(source, weights));
        }
        if let (Some(output), Some(source)) = (&mut self.tex_coords_0, &attributes.tex_coords_0) {
            output.push(weights.interpolate(source));
        }
        if let (Some(output), Some(source)) = (&mut self.colors_0, &attributes.colors_0) {
            output.push(weights.interpolate(source));
        }
        Ok(index)
    }

    /// Parts of the mesh can touch along an edge that lies on the plane. Then
    /// two triangles of the cap and two others share it. Gives each part its
    /// own vertices there.
    fn part_touching_edges(&mut self, normal: [f64; 3]) -> Result<(), SliceError> {
        let key = |a: u32, b: u32| (a.min(b), a.max(b));
        let edges = |[a, b, c]: [u32; 3]| [(a, b, c), (b, c, a), (c, a, b)];
        let is_cap = |source: &SplitTriangleSource| matches!(source, SplitTriangleSource::Cap { .. });
        let start = self.provenance.iter().position(is_cap).unwrap_or(self.triangles.len());
        let (own, caps) = self.triangles.split_at(start);

        // The edges inside the cap, and the other triangles along them.
        let mut uses = BTreeMap::<(u32, u32), Vec<(usize, u32)>>::new();
        for (i, &triangle) in caps.iter().enumerate() {
            for (a, b, other) in edges(triangle) {
                uses.entry(key(a, b)).or_default().push((start + i, other));
            }
        }
        uses.retain(|_, all| all.len() == 2);
        let mut on_cap = vec![false; self.vertices.len()];
        for &(a, b) in uses.keys() {
            on_cap[a as usize] = true;
            on_cap[b as usize] = true;
        }
        for (i, &triangle) in own.iter().enumerate() {
            for (a, b, other) in edges(triangle) {
                if on_cap[a as usize]
                    && on_cap[b as usize]
                    && let Some(all) = uses.get_mut(&key(a, b))
                {
                    all.push((i, other));
                }
            }
        }
        uses.retain(|_, all| all.len() == 4);
        if uses.is_empty() {
            return Ok(());
        }

        // Which triangles belong together at such an edge: a cap triangle, and
        // the one that leans to its side.
        let at = |vertex: u32| to_f64(self.vertices[vertex as usize]);
        for (&(a, b), all) in &mut uses {
            let aside = cross(normal, subtract(at(b), at(a)));
            let lean = |&(_, other): &(usize, u32)| {
                let to = subtract(at(other), at(a));
                let (along, up) = (dot(to, aside), dot(to, normal).abs());
                up.atan2(along / squared_length(aside).sqrt())
            };
            all.sort_by(|x, y| lean(x).total_cmp(&lean(y)));
        }

        let mut around = BTreeMap::<u32, Vec<usize>>::new();
        for &(a, b) in uses.keys() {
            around.entry(a).or_default();
            around.entry(b).or_default();
        }
        let mut touches = vec![false; self.vertices.len()];
        around.keys().for_each(|&vertex| touches[vertex as usize] = true);
        for (i, triangle) in self.triangles.iter().enumerate() {
            for vertex in triangle {
                if touches[*vertex as usize] {
                    around.get_mut(vertex).unwrap().push(i);
                }
            }
        }
        let mut moved = Vec::new();
        for (vertex, triangles) in around {
            // Walks from triangle to triangle around the vertex.
            let mut left = triangles;
            let mut first = true;
            while let Some(seed) = left.pop() {
                let mut part = vec![seed];
                let mut next = 0;
                while next < part.len() {
                    let current = part[next];
                    next += 1;
                    let corners = self.triangles[current];
                    for end in corners.into_iter().filter(|&end| end != vertex) {
                        let pair = uses.get(&key(vertex, end)).map(|all| {
                            let place = all.iter().position(|(i, _)| *i == current).unwrap_or(0);
                            all[place ^ 1].0
                        });
                        left.retain(|&i| {
                            let same = match pair {
                                Some(pair) => i == pair,
                                None => self.triangles[i].contains(&end),
                            };
                            if same {
                                part.push(i);
                            }
                            !same
                        });
                    }
                }
                if !std::mem::take(&mut first) {
                    let copy = self.copy_vertex(vertex)?;
                    for i in part {
                        moved.push((i, vertex, copy));
                    }
                }
            }
        }
        for (i, vertex, copy) in moved {
            for corner in &mut self.triangles[i] {
                if *corner == vertex {
                    *corner = copy;
                }
            }
        }
        Ok(())
    }

    fn copy_vertex(&mut self, vertex: u32) -> Result<u32, SliceError> {
        fn copy<T: Copy>(channel: &mut Option<Vec<T>>, vertex: u32) {
            if let Some(channel) = channel {
                channel.push(channel[vertex as usize]);
            }
        }
        let index = checked_u32_index(self.vertices.len(), "split vertices")?;
        self.vertices.push(self.vertices[vertex as usize]);
        copy(&mut self.normals, vertex);
        copy(&mut self.tangents, vertex);
        copy(&mut self.tex_coords_0, vertex);
        copy(&mut self.colors_0, vertex);
        Ok(index)
    }

    fn finish(self) -> Result<SplitMeshSide, SliceError> {
        if self.triangles.is_empty() {
            return Ok(SplitMeshSide {
                mesh: None,
                triangle_provenance: Vec::new(),
            });
        }
        let mesh = Mesh::new_with_attributes(
            self.vertices,
            self.triangles,
            MeshAttributes {
                normals: self.normals,
                tangents: self.tangents,
                tex_coords_0: self.tex_coords_0,
                colors_0: self.colors_0,
            },
            self.materials,
        )?;
        Ok(SplitMeshSide {
            mesh: Some(mesh),
            triangle_provenance: self.provenance,
        })
    }
}

/// A split vertex's normal: the interpolated source normal, normalized.
fn split_normal(source: &[[f32; 3]], weights: VertexWeights) -> [f32; 3] {
    Vec3::from(weights.interpolate(source))
        .normalize_or_zero()
        .to_array()
}

/// A split vertex's tangent: normalized direction, source handedness sign.
fn split_tangent(source: &[[f32; 4]], weights: VertexWeights) -> [f32; 4] {
    let tangent = weights.interpolate(source);
    let direction = Vec3::new(tangent[0], tangent[1], tangent[2]).normalize_or_zero();
    [direction.x, direction.y, direction.z, tangent[3].signum()]
}

#[derive(Clone, Copy)]
enum VertexWeights {
    Source(u32),
    Edge(u32, u32, f64),
}

impl VertexWeights {
    fn interpolate<const N: usize>(self, source: &[[f32; N]]) -> [f32; N] {
        match self {
            Self::Source(vertex) => source[vertex as usize],
            Self::Edge(a, b, t) => std::array::from_fn(|component| {
                (f64::from(source[a as usize][component]) * (1.0 - t)
                    + f64::from(source[b as usize][component]) * t) as f32
            }),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IsobandPointKey {
    Vertex(u32),
    BoundaryEdge {
        a: u32,
        b: u32,
        boundary: IsobandBoundary,
    },
}

impl IsobandPointKey {
    fn provenance(self) -> IsobandVertexSource {
        match self {
            Self::Vertex(vertex) => IsobandVertexSource::Vertex { vertex },
            Self::BoundaryEdge { a, b, boundary } => IsobandVertexSource::Edge {
                vertices: [a, b],
                boundary,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct IsobandPoint {
    key: IsobandPointKey,
    position: [f64; 3],
    scalar: f64,
    /// Local source-triangle barycentric weights. Exact zero entries stay zero
    /// throughout clipping, which identifies the original shared mesh edge.
    weights: [f64; 3],
}

struct IsobandBuilder<'a> {
    source: &'a Mesh,
    scalars: &'a [f64],
    lower: f64,
    upper: f64,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    vertex_provenance: Vec<IsobandVertexSource>,
    triangle_provenance: Vec<u32>,
    interned: BTreeMap<IsobandPointKey, u32>,
    normals: Option<Vec<[f32; 3]>>,
    tangents: Option<Vec<[f32; 4]>>,
    tex_coords_0: Option<Vec<[f32; 2]>>,
    colors_0: Option<Vec<[f32; 4]>>,
    materials: Option<Vec<u32>>,
    collapsed_triangles: usize,
}

impl<'a> IsobandBuilder<'a> {
    fn new(source: &'a Mesh, scalars: &'a [f64], lower: f64, upper: f64) -> Self {
        let attributes = source.attributes();
        Self {
            source,
            scalars,
            lower,
            upper,
            vertices: Vec::new(),
            triangles: Vec::new(),
            vertex_provenance: Vec::new(),
            triangle_provenance: Vec::new(),
            interned: BTreeMap::new(),
            normals: attributes.normals.as_ref().map(|_| Vec::new()),
            tangents: attributes.tangents.as_ref().map(|_| Vec::new()),
            tex_coords_0: attributes.tex_coords_0.as_ref().map(|_| Vec::new()),
            colors_0: attributes.colors_0.as_ref().map(|_| Vec::new()),
            materials: source.triangle_materials().map(|_| Vec::new()),
            collapsed_triangles: 0,
        }
    }

    fn add_triangle(&mut self, triangle: [u32; 3], source_triangle: u32) -> Result<(), SliceError> {
        let mut polygon = triangle
            .into_iter()
            .enumerate()
            .map(|(local, vertex)| IsobandPoint {
                key: IsobandPointKey::Vertex(vertex),
                position: to_f64(self.source.vertices()[vertex as usize]),
                scalar: self.scalars[vertex as usize],
                weights: std::array::from_fn(|index| if index == local { 1.0 } else { 0.0 }),
            })
            .collect::<Vec<_>>();
        let context = IsobandClipContext {
            triangle,
            mesh: self.source,
            scalars: self.scalars,
        };
        polygon = clip_isoband_polygon(&polygon, context, self.lower, IsobandBoundary::Lower, true);
        polygon =
            clip_isoband_polygon(&polygon, context, self.upper, IsobandBoundary::Upper, false);
        if polygon.len() < 3 {
            return Ok(());
        }
        let mut indices = Vec::with_capacity(polygon.len());
        for point in polygon {
            indices.push(self.intern(point)?);
        }
        let material = self
            .source
            .triangle_materials()
            .map_or(0, |materials| materials[source_triangle as usize]);
        for index in 1..indices.len() - 1 {
            let triangle = [indices[0], indices[index], indices[index + 1]];
            if triangle[0] == triangle[1]
                || triangle[1] == triangle[2]
                || triangle[2] == triangle[0]
            {
                self.collapsed_triangles += 1;
                continue;
            }
            let [a, b, c] = triangle.map(|vertex| to_f64(self.vertices[vertex as usize]));
            if squared_length(cross(subtract(b, a), subtract(c, a))) == 0.0 {
                self.collapsed_triangles += 1;
                continue;
            }
            self.triangles.push(triangle);
            self.triangle_provenance.push(source_triangle);
            if let Some(materials) = &mut self.materials {
                materials.push(material);
            }
        }
        Ok(())
    }

    fn intern(&mut self, point: IsobandPoint) -> Result<u32, SliceError> {
        if let Some(&index) = self.interned.get(&point.key) {
            return Ok(index);
        }
        let index = checked_u32_index(self.vertices.len(), "isoband vertices")?;
        self.vertices
            .push(point.position.map(|component| component as f32));
        self.vertex_provenance.push(point.key.provenance());
        let weights = match point.key {
            IsobandPointKey::Vertex(vertex) => VertexWeights::Source(vertex),
            IsobandPointKey::BoundaryEdge { a, b, boundary } => VertexWeights::Edge(
                a,
                b,
                scalar_crossing_parameter(
                    self.scalars[a as usize],
                    self.scalars[b as usize],
                    match boundary {
                        IsobandBoundary::Lower => self.lower,
                        IsobandBoundary::Upper => self.upper,
                    },
                ),
            ),
        };
        let attributes = self.source.attributes();
        if let (Some(output), Some(source)) = (&mut self.normals, &attributes.normals) {
            output.push(
                Vec3::from(weights.interpolate(source))
                    .normalize_or_zero()
                    .to_array(),
            );
        }
        if let (Some(output), Some(source)) = (&mut self.tangents, &attributes.tangents) {
            let tangent = weights.interpolate(source);
            let direction = Vec3::new(tangent[0], tangent[1], tangent[2]).normalize_or_zero();
            output.push([direction.x, direction.y, direction.z, tangent[3].signum()]);
        }
        if let (Some(output), Some(source)) = (&mut self.tex_coords_0, &attributes.tex_coords_0) {
            output.push(weights.interpolate(source));
        }
        if let (Some(output), Some(source)) = (&mut self.colors_0, &attributes.colors_0) {
            output.push(weights.interpolate(source));
        }
        self.interned.insert(point.key, index);
        Ok(index)
    }

    fn finish(self) -> Result<(ScalarIsoband, usize), SliceError> {
        let collapsed = self.collapsed_triangles;
        if self.triangles.is_empty() {
            return Ok((
                ScalarIsoband {
                    lower: self.lower,
                    upper: self.upper,
                    mesh: None,
                    vertex_provenance: Vec::new(),
                    triangle_provenance: Vec::new(),
                },
                collapsed,
            ));
        }
        let mesh = Mesh::new_with_attributes(
            self.vertices,
            self.triangles,
            MeshAttributes {
                normals: self.normals,
                tangents: self.tangents,
                tex_coords_0: self.tex_coords_0,
                colors_0: self.colors_0,
            },
            self.materials,
        )?;
        Ok((
            ScalarIsoband {
                lower: self.lower,
                upper: self.upper,
                mesh: Some(mesh),
                vertex_provenance: self.vertex_provenance,
                triangle_provenance: self.triangle_provenance,
            },
            collapsed,
        ))
    }
}

#[derive(Clone, Copy)]
struct IsobandClipContext<'a> {
    triangle: [u32; 3],
    mesh: &'a Mesh,
    scalars: &'a [f64],
}

fn clip_isoband_polygon(
    polygon: &[IsobandPoint],
    context: IsobandClipContext<'_>,
    boundary_value: f64,
    boundary: IsobandBoundary,
    keep_above: bool,
) -> Vec<IsobandPoint> {
    if polygon.is_empty() {
        return Vec::new();
    }
    let mut output = Vec::with_capacity(polygon.len() + 1);
    for index in 0..polygon.len() {
        let current = polygon[index];
        let next = polygon[(index + 1) % polygon.len()];
        let current_inside = if keep_above {
            current.scalar >= boundary_value
        } else {
            current.scalar <= boundary_value
        };
        let next_inside = if keep_above {
            next.scalar >= boundary_value
        } else {
            next.scalar <= boundary_value
        };
        if current_inside {
            push_distinct_isoband_point(&mut output, current);
        }
        if current_inside != next_inside {
            let parameter = scalar_crossing_parameter(current.scalar, next.scalar, boundary_value);
            let weights = std::array::from_fn(|component| {
                current.weights[component] * (1.0 - parameter) + next.weights[component] * parameter
            });
            let key = isoband_intersection_key(context.triangle, weights, boundary);
            let position = match key {
                IsobandPointKey::Vertex(vertex) => to_f64(context.mesh.vertices()[vertex as usize]),
                IsobandPointKey::BoundaryEdge { a, b, .. } => {
                    edge_hit(
                        context.mesh.vertices(),
                        a,
                        b,
                        scalar_crossing_parameter(
                            context.scalars[a as usize],
                            context.scalars[b as usize],
                            boundary_value,
                        ),
                    )
                    .position
                }
            };
            push_distinct_isoband_point(
                &mut output,
                IsobandPoint {
                    key,
                    position,
                    scalar: boundary_value,
                    weights,
                },
            );
        }
    }
    if output.len() > 1
        && output.first().map(|point| point.key) == output.last().map(|point| point.key)
    {
        output.pop();
    }
    output
}

fn isoband_intersection_key(
    triangle: [u32; 3],
    weights: [f64; 3],
    boundary: IsobandBoundary,
) -> IsobandPointKey {
    let mut support = [u32::MAX; 2];
    let mut count = 0;
    for (local, &weight) in weights.iter().enumerate() {
        // A triangle can name a vertex twice. Then two weights belong to it.
        if weight != 0.0 && !support.contains(&triangle[local]) {
            if count < 2 {
                support[count] = triangle[local];
            }
            count += 1;
        }
    }
    if count == 1 {
        IsobandPointKey::Vertex(support[0])
    } else {
        debug_assert_eq!(
            count, 2,
            "a clipped triangle boundary lies on a source edge"
        );
        let (a, b) = ordered_edge(support[0], support[1]);
        IsobandPointKey::BoundaryEdge { a, b, boundary }
    }
}

fn push_distinct_isoband_point(output: &mut Vec<IsobandPoint>, point: IsobandPoint) {
    if output.last().is_none_or(|last| last.key != point.key) {
        output.push(point);
    }
}

fn point_key(source: SlicePointSource) -> PointKey {
    match source {
        SlicePointSource::Vertex { vertex } => PointKey::Vertex(vertex),
        SlicePointSource::Edge { vertices: [a, b] } => PointKey::Edge(a, b),
    }
}

struct CapLoop {
    triangles: Vec<[u32; 3]>,
}

/// Ear clipping takes too long for outlines with more points.
const EAR_CLIP_POINTS: usize = 128;

fn validate_and_triangulate_caps(
    contour: &SliceResult,
    plane: SlicePlane,
) -> Result<Vec<CapLoop>, SliceError> {
    let (axis_u, axis_v) = plane_basis(plane.normal);
    let mut loops = Vec::<(Vec<u32>, Vec<[f64; 2]>)>::new();
    for polyline in &contour.polylines {
        let mut points = polyline.points.clone();
        if points.first() == points.last() {
            points.pop();
        }
        if points.len() < 3 || points.iter().copied().collect::<BTreeSet<_>>().len() != points.len()
        {
            return Err(SliceError::CannotCap {
                reason: "a contour loop has fewer than three distinct vertices",
            });
        }
        let projected = points
            .iter()
            .map(|&point| {
                let position = contour.points[point as usize].position;
                [dot(position, axis_u), dot(position, axis_v)]
            })
            .collect::<Vec<_>>();
        // Long outlines are checked while they are triangulated.
        if polygon_area(&projected) == 0.0
            || (projected.len() <= EAR_CLIP_POINTS && polygon_self_intersects(&projected))
        {
            return Err(SliceError::CannotCap {
                reason: "a contour loop is degenerate or self-intersecting",
            });
        }
        loops.push((points, projected));
    }
    let bounds = loops.iter().map(|own| caps::bounds(&own.1)).collect::<Vec<_>>();
    for first in 0..loops.len() {
        for second in first + 1..loops.len() {
            let ([low_a, high_a], [low_b, high_b]) = (bounds[first], bounds[second]);
            if (0..2).any(|i| high_a[i] < low_b[i] || high_b[i] < low_a[i]) {
                continue;
            }
            if point_in_polygon(loops[first].1[0], &loops[second].1)
                || point_in_polygon(loops[second].1[0], &loops[first].1)
                || polygons_intersect(&loops[first].1, &loops[second].1)
            {
                return Err(SliceError::CannotCap {
                    reason: "nested or intersecting contours require a cap with holes",
                });
            }
        }
    }

    loops
        .into_iter()
        .map(|(mut points, mut projected)| {
            if polygon_area(&projected) < 0.0 {
                points.reverse();
                projected.reverse();
            }
            let triangles = if points.len() <= EAR_CLIP_POINTS {
                ear_clip(&points, &projected)
            } else {
                caps::triangulate_outline(&points, projected)
            };
            triangles.map(|triangles| CapLoop { triangles })
        })
        .collect()
}

fn plane_basis(normal: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let reference = if normal[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let axis_u = normalize(cross(reference, normal));
    let axis_v = cross(normal, axis_u);
    (axis_u, axis_v)
}

fn ear_clip(points: &[u32], projected: &[[f64; 2]]) -> Result<Vec<[u32; 3]>, SliceError> {
    let mut remaining = (0..points.len()).collect::<Vec<_>>();
    let mut triangles = Vec::with_capacity(points.len() - 2);
    while remaining.len() > 3 {
        let mut ear = None;
        for current in 0..remaining.len() {
            let previous = remaining[(current + remaining.len() - 1) % remaining.len()];
            let center = remaining[current];
            let next = remaining[(current + 1) % remaining.len()];
            let a = projected[previous];
            let b = projected[center];
            let c = projected[next];
            if orient2d(a, b, c) <= 0.0 {
                continue;
            }
            let blocked = remaining.iter().copied().any(|candidate| {
                if candidate == previous || candidate == center || candidate == next {
                    return false;
                }
                let point = projected[candidate];
                point_strictly_in_triangle(point, a, b, c) || point_on_segment(point, a, c)
            });
            if !blocked {
                ear = Some((current, [points[previous], points[center], points[next]]));
                break;
            }
        }
        let Some((current, triangle)) = ear else {
            return Err(SliceError::CannotCap {
                reason: "no non-degenerate existing-vertex cap triangulation exists",
            });
        };
        triangles.push(triangle);
        remaining.remove(current);
    }
    triangles.push([
        points[remaining[0]],
        points[remaining[1]],
        points[remaining[2]],
    ]);
    Ok(triangles)
}

fn polygon_area(points: &[[f64; 2]]) -> f64 {
    let mut twice_area = 0.0;
    for index in 0..points.len() {
        let next = (index + 1) % points.len();
        twice_area += points[index][0] * points[next][1] - points[next][0] * points[index][1];
    }
    twice_area * 0.5
}

fn polygon_self_intersects(points: &[[f64; 2]]) -> bool {
    for first in 0..points.len() {
        let first_next = (first + 1) % points.len();
        for second in first + 1..points.len() {
            let second_next = (second + 1) % points.len();
            if first == second
                || first == second_next
                || first_next == second
                || first_next == second_next
            {
                continue;
            }
            if segments_intersect(
                points[first],
                points[first_next],
                points[second],
                points[second_next],
            ) {
                return true;
            }
        }
    }
    false
}

fn polygons_intersect(first: &[[f64; 2]], second: &[[f64; 2]]) -> bool {
    (0..first.len()).any(|a| {
        (0..second.len()).any(|b| {
            segments_intersect(
                first[a],
                first[(a + 1) % first.len()],
                second[b],
                second[(b + 1) % second.len()],
            )
        })
    })
}

fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let ab_c = orient2d(a, b, c);
    let ab_d = orient2d(a, b, d);
    let cd_a = orient2d(c, d, a);
    let cd_b = orient2d(c, d, b);
    ((ab_c > 0.0 && ab_d < 0.0) || (ab_c < 0.0 && ab_d > 0.0))
        && ((cd_a > 0.0 && cd_b < 0.0) || (cd_a < 0.0 && cd_b > 0.0))
        || ab_c == 0.0 && point_on_segment(c, a, b)
        || ab_d == 0.0 && point_on_segment(d, a, b)
        || cd_a == 0.0 && point_on_segment(a, c, d)
        || cd_b == 0.0 && point_on_segment(b, c, d)
}

fn point_in_polygon(point: [f64; 2], polygon: &[[f64; 2]]) -> bool {
    let mut inside = false;
    for index in 0..polygon.len() {
        let a = polygon[index];
        let b = polygon[(index + 1) % polygon.len()];
        if point_on_segment(point, a, b) {
            return true;
        }
        let crosses = (a[1] > point[1]) != (b[1] > point[1]);
        if crosses {
            let x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if x > point[0] {
                inside = !inside;
            }
        }
    }
    inside
}

fn point_strictly_in_triangle(point: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    orient2d(a, b, point) > 0.0 && orient2d(b, c, point) > 0.0 && orient2d(c, a, point) > 0.0
}

fn point_on_segment(point: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    orient2d(a, b, point) == 0.0
        && point[0] >= a[0].min(b[0])
        && point[0] <= a[0].max(b[0])
        && point[1] >= a[1].min(b[1])
        && point[1] <= a[1].max(b[1])
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn normalize_plane_normal(normal: [f64; 3]) -> Result<([f64; 3], f64, f64), SliceError> {
    let component_scale = normal.into_iter().map(f64::abs).fold(0.0, f64::max);
    if component_scale == 0.0 || !component_scale.is_finite() {
        return Err(SliceError::InvalidPlane);
    }
    let scaled = normal.map(|component| component / component_scale);
    let scaled_length = dot(scaled, scaled).sqrt();
    let unit = scaled.map(|component| component / scaled_length);
    if scaled_length == 0.0 || !scaled_length.is_finite() || !unit.into_iter().all(f64::is_finite) {
        return Err(SliceError::InvalidPlane);
    }
    Ok((unit, component_scale, scaled_length))
}

fn scaled_dot(first: [f64; 3], second: [f64; 3]) -> Option<f64> {
    let scale = second.into_iter().map(f64::abs).fold(0.0, f64::max);
    if scale == 0.0 {
        return Some(0.0);
    }
    let scaled_second = second.map(|component| component / scale);
    let result = dot(first, scaled_second) * scale;
    result.is_finite().then_some(result)
}

fn zero_crossing_parameter(first: f64, second: f64) -> f64 {
    ratio_from_magnitudes(first.abs(), second.abs())
}

fn scalar_crossing_parameter(first: f64, second: f64, iso_value: f64) -> f64 {
    let first_difference = first - iso_value;
    let second_difference = second - iso_value;
    if first_difference.is_finite() && second_difference.is_finite() {
        return zero_crossing_parameter(first_difference, second_difference);
    }

    let scale = first.abs().max(second.abs()).max(iso_value.abs());
    debug_assert!(scale.is_finite() && scale != 0.0);
    let scaled_iso = iso_value / scale;
    ratio_from_magnitudes(
        (first / scale - scaled_iso).abs(),
        (second / scale - scaled_iso).abs(),
    )
}

fn ratio_from_magnitudes(first: f64, second: f64) -> f64 {
    let scale = first.max(second);
    if scale == 0.0 {
        return 0.5;
    }
    let first = first / scale;
    let second = second / scale;
    (first / (first + second)).clamp(0.0, 1.0)
}

fn checked_u32_index(index: usize, entity: &'static str) -> Result<u32, SliceError> {
    u32::try_from(index).map_err(|_| SliceError::IndexOverflow {
        entity,
        count: index.saturating_add(1),
    })
}

fn to_f64(value: [f32; 3]) -> [f64; 3] {
    value.map(f64::from)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn scale(value: [f64; 3], factor: f64) -> [f64; 3] {
    value.map(|component| component * factor)
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn squared_length(value: [f64; 3]) -> f64 {
    dot(value, value)
}

fn normalize(value: [f64; 3]) -> [f64; 3] {
    scale(value, squared_length(value).sqrt().recip())
}

/// Triangles per leaf of a [`PreparedPlaneSlicer`]'s bounding hierarchy.
const PREPARED_LEAF: usize = 8;

/// Relative margin of a [`PreparedPlaneSlicer`] bounds test, in units of
/// the term magnitudes: 2^-48, eight times the rounding of a point's and a
/// box corner's f64 distance together (about 4 units each).
const PREPARED_RELATIVE_MARGIN: f64 = 1.0 / (1_u64 << 48) as f64;

/// Absolute margin of the bounds test (subnormal products).
const PREPARED_ABSOLUTE_MARGIN: f64 = 1e-300;

/// Which side of a plane all points of a bounds box are certainly on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BoxSide {
    Positive,
    Negative,
    Straddling,
}

/// A mesh prepared for repeated exact plane slices on the CPU.
///
/// Preparation orders the triangles along a Morton curve of their
/// centroids and builds a bounding hierarchy over leaves of eight of them.
/// A slice visits only the leaves whose bounds may reach the plane: every
/// other triangle is certainly on one side (the bounds test allows for the
/// rounding of the f64 distance), and the visited triangles are classified
/// with [`slice_plane`]'s own f64 expression. When every triangle that
/// reaches the plane is a certain crossing, the contour is numbered the way
/// the GPU topology numbers it and emitted by the same host emit;
/// otherwise those triangles go through [`slice_plane`]'s general
/// classification. Either way the result equals [`slice_plane`] of the
/// mesh, for every plane and options.
pub struct PreparedPlaneSlicer<'a> {
    mesh: &'a Mesh,
    /// Every vertex is finite (otherwise slices defer to [`slice_plane`],
    /// which reports the error).
    finite: bool,
    /// Triangle indices in hierarchy order.
    order: Vec<u32>,
    /// Bounds (min xyz, max xyz) per level: level 0 holds the leaves, the
    /// last level the root.
    levels: Vec<Vec<[f32; 6]>>,
    /// Per leaf: the start of its distinct vertices in `leaf_vertices`.
    leaf_starts: Vec<u32>,
    /// Distinct vertices of each leaf (at most 24).
    leaf_vertices: Vec<u32>,
    /// Per triangle in `order`: its corners as indices into its leaf's
    /// distinct vertices.
    corners: Vec<[u8; 3]>,
    /// Untested nodes (level, index) of one level, one subtree per task.
    frontier: Vec<(u32, u32)>,
    frontier_next: Vec<(u32, u32)>,
    /// Per subtree task: its classified triangles.
    subtrees: Vec<std::sync::Mutex<SubtreeClasses>>,
    /// Straddling leaves of the previous slice.
    last_leaves: usize,
    /// Segments of the previous slice.
    last_segments: usize,
    /// Whether large slices use the helper threads.
    parallel: bool,
    scratch: ActiveSliceScratch,
}

/// Subtrees a slice is split into (about) for the helper threads.
const PREPARED_TASKS: usize = 128;

/// Straddling leaves from which a slice wakes the helper threads.
const PREPARED_PARALLEL_LEAVES: usize = 256;

/// Segments per allocation task of a [`PreparedPlaneSlicer`] output.
const PREPARED_ALLOCATION_CHUNK: usize = 1024;

/// The classified triangles of one subtree of a [`PreparedPlaneSlicer`].
#[derive(Default)]
struct SubtreeClasses {
    /// Active triangles: `index << 3 | positive corners`.
    active: Vec<u64>,
    positive: usize,
    negative: usize,
    leaves: usize,
    /// Every active triangle is a certain crossing.
    certain: bool,
}

/// Reusable arrays of the host contour numbering of certain crossings.
#[derive(Default)]
pub(crate) struct ActiveSliceScratch {
    /// Active triangles: `index << 3 | positive corners`.
    active: Vec<u64>,
    temp: Vec<u64>,
    /// Occurrences: (edge key, id | forward << 31).
    occurrences: Vec<(u64, u32)>,
    occurrences_temp: Vec<(u64, u32)>,
    point_of: Vec<u32>,
    point_keys: Vec<u64>,
    bucket: Vec<u32>,
    ranked: Vec<u32>,
    assigned: Vec<bool>,
    point_words: Vec<u32>,
    segment_words: Vec<u32>,
    link: LinkScratch,
}

impl ActiveSliceScratch {
    // Once points and segments have been numbered, the bucket offsets are dead.
    // Use that same allocation to remember the ordered triangle IDs and their
    // three corner signs. The last offset is normally the segment count, at
    // most 2^30, so these two values cannot represent an ordinary offset.
    const NUMBERED: u32 = u32::MAX;
    const NUMBERED_WITH_SWAP: u32 = u32::MAX - 1;

    fn remember_crossing_numbers(&mut self, swap: Option<bool>) {
        let Some(swap) = swap else { return };
        let count = self.active.len();
        // Both edge buffers must already accommodate every occurrence. A
        // later matching sort would then do no allocating, even on pass one.
        if count == 0 || self.bucket.len() <= count
            || self.occurrences.len() != 2 * count || self.occurrences_temp.len() != 2 * count
        {
            return;
        }
        for (saved, &entry) in self.bucket.iter_mut().zip(&self.active) {
            *saved = entry as u32; // prepared caller checked the triangle ID bound
        }
        *self.bucket.last_mut().unwrap() = if swap { Self::NUMBERED_WITH_SWAP } else { Self::NUMBERED };
    }

    fn reuse_crossing_numbers(&mut self) -> bool {
        let swap = match self.bucket.last() {
            Some(&Self::NUMBERED) => false,
            Some(&Self::NUMBERED_WITH_SWAP) => true,
            _ => return false,
        };
        if self.segment_words.len() / 3 != self.active.len()
            || !self.active.iter().zip(&self.bucket).all(|(&entry, &saved)| entry == u64::from(saved))
        {
            return false;
        }
        // Numbering depends only on these classifications and our immutable
        // mesh. Preserve the buffer ownership of the ordinary radix passes:
        // a later query may grow one of these allocations. Both are cleared
        // before receiving new edge records on the next full sort.
        if swap {
            std::mem::swap(&mut self.occurrences, &mut self.occurrences_temp);
        }
        true
    }
}

// Each query rebuilds the hierarchy frontier from the root. Before an old
// frontier node can be read, its vector has been cleared. Keep the most recent
// certain query in seven of those dead entries without growing either vector.
#[derive(Clone, Copy)]
struct PreviousPreparedCrossings {
    positive: u32,
    negative: u32,
    swap_frontier: bool,
    swap_active: bool,
}

impl PreviousPreparedCrossings {
    fn take(nodes: &mut [(u32, u32)], query: &[(u32, u32); 5]) -> Option<Self> {
        let (_, tail) = nodes.split_last_chunk_mut::<7>()?;
        // A real hierarchy level fits in five bits. Invalidate the entry
        // before the next query can return early or unwind.
        let (level, swaps) = std::mem::replace(&mut tail[6], (0, 0));
        if level != u32::MAX || tail[..5] != query[..] {
            return None;
        }
        Some(Self {
            positive: tail[5].0,
            negative: tail[5].1,
            swap_frontier: swaps & 1 != 0,
            swap_active: swaps & 2 != 0,
        })
    }

    fn remember(self, nodes: &mut [(u32, u32)], query: &[(u32, u32); 5]) {
        if let Some((_, tail)) = nodes.split_last_chunk_mut::<7>() {
            tail[..5].copy_from_slice(query);
            tail[5] = (self.positive, self.negative);
            tail[6] = (u32::MAX, u32::from(self.swap_frontier) | (u32::from(self.swap_active) << 1));
        }
    }
}

fn prepared_hierarchy_fits(triangle_count: usize) -> bool {
    // Each triangle can contribute three distinct vertices to its leaf.
    // leaf_starts stores the exclusive end offset as u32. This bound also
    // keeps the triangle order and all hierarchy node indices representable.
    triangle_count <= (u32::MAX as usize) / 3
}

impl<'a> PreparedPlaneSlicer<'a> {
    /// Prepares `mesh` (its bounding hierarchy; linear in the triangles).
    pub fn new(mesh: &'a Mesh) -> Self {
        use rayon::prelude::*;
        let vertices = mesh.vertices();
        let triangles = mesh.triangles();
        let finite = vertices.iter().flatten().all(|value| value.is_finite());
        let mut order = Vec::new();
        let mut levels = Vec::new();
        let mut leaf_starts = Vec::new();
        let mut leaf_vertices = Vec::new();
        let mut corners = Vec::new();
        if finite && !triangles.is_empty() && prepared_hierarchy_fits(triangles.len()) {
            order = (0..triangles.len() as u32).collect();
            let (low, high) = vertices.iter().fold(
                ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
                |(mut low, mut high), vertex| {
                    for axis in 0..3 {
                        low[axis] = low[axis].min(f64::from(vertex[axis]));
                        high[axis] = high[axis].max(f64::from(vertex[axis]));
                    }
                    (low, high)
                },
            );
            let codes: Vec<u32> = triangles
                .par_iter()
                .map(|triangle| {
                    let mut cell = [0_u32; 3];
                    for axis in 0..3 {
                        let sum = triangle
                            .iter()
                            .map(|&vertex| f64::from(vertices[vertex as usize][axis]))
                            .sum::<f64>();
                        let extent = high[axis] - low[axis];
                        let unit = if extent > 0.0 {
                            ((sum / 3.0 - low[axis]) / extent).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        cell[axis] = (unit * 1023.0) as u32;
                    }
                    morton3(cell)
                })
                .collect();
            order.par_sort_unstable_by_key(|&triangle| (codes[triangle as usize], triangle));
            let leaves: Vec<[f32; 6]> = order
                .par_chunks(PREPARED_LEAF)
                .map(|chunk| {
                    let mut bounds = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
                    for &triangle in chunk {
                        for &vertex in &triangles[triangle as usize] {
                            let position = vertices[vertex as usize];
                            for axis in 0..3 {
                                bounds[axis] = bounds[axis].min(position[axis]);
                                bounds[axis + 3] = bounds[axis + 3].max(position[axis]);
                            }
                        }
                    }
                    bounds
                })
                .collect();
            levels.push(leaves);
            let layouts: Vec<(SmallVec<[u32; 24]>, [[u8; 3]; PREPARED_LEAF])> = order
                .par_chunks(PREPARED_LEAF)
                .map(|chunk| {
                    let mut distinct = SmallVec::<[u32; 24]>::new();
                    let mut corners = [[0_u8; 3]; PREPARED_LEAF];
                    for (slot, &triangle) in chunk.iter().enumerate() {
                        for (corner, &vertex) in triangles[triangle as usize].iter().enumerate() {
                            let local = match distinct.iter().position(|&seen| seen == vertex) {
                                Some(local) => local,
                                None => {
                                    distinct.push(vertex);
                                    distinct.len() - 1
                                }
                            };
                            corners[slot][corner] = local as u8;
                        }
                    }
                    (distinct, corners)
                })
                .collect();
            leaf_starts.reserve(layouts.len() + 1);
            leaf_starts.push(0);
            corners.reserve(order.len());
            for (leaf, (distinct, leaf_corners)) in layouts.iter().enumerate() {
                leaf_vertices.extend_from_slice(distinct);
                leaf_starts.push(leaf_vertices.len() as u32);
                let triangles_here = (order.len() - leaf * PREPARED_LEAF).min(PREPARED_LEAF);
                corners.extend_from_slice(&leaf_corners[..triangles_here]);
            }
            while levels.last().is_some_and(|level| level.len() > 1) {
                let below = levels.last().expect("a level");
                let above = below
                    .chunks(2)
                    .map(|pair| {
                        let mut bounds = pair[0];
                        for other in &pair[1..] {
                            for axis in 0..3 {
                                bounds[axis] = bounds[axis].min(other[axis]);
                                bounds[axis + 3] = bounds[axis + 3].max(other[axis + 3]);
                            }
                        }
                        bounds
                    })
                    .collect();
                levels.push(above);
            }
        }
        Self {
            mesh,
            finite,
            order,
            levels,
            leaf_starts,
            leaf_vertices,
            corners,
            frontier: Vec::new(),
            frontier_next: Vec::new(),
            subtrees: Vec::new(),
            last_leaves: usize::MAX,
            last_segments: 0,
            parallel: true,
            scratch: ActiveSliceScratch::default(),
        }
    }

    /// Enables or disables the helper threads of large slices (default on;
    /// off: everything on the calling thread, for A/B screens).
    #[doc(hidden)]
    pub fn set_parallel(&mut self, enabled: bool) {
        self.parallel = enabled;
    }

    /// The prepared mesh.
    pub fn mesh(&self) -> &'a Mesh {
        self.mesh
    }

    /// [`slice_plane`] of the prepared mesh.
    pub fn slice(&mut self, plane: SlicePlane, options: SliceOptions) -> Result<SliceResult, SliceError> {
        let mut out = empty_slice_result();
        self.slice_into(plane, options, &mut out)?;
        Ok(out)
    }

    /// [`Self::slice`] into a caller-owned result whose allocations are
    /// reused (points, each segment's `source_triangles`, polyline
    /// indices). After an error `out` holds no meaningful slice.
    pub fn slice_into(
        &mut self,
        plane: SlicePlane,
        options: SliceOptions,
        out: &mut SliceResult,
    ) -> Result<(), SliceError> {
        validate_options(options)?;
        if !self.finite || self.levels.is_empty() {
            *out = slice_plane(self.mesh, plane, options)?;
            return Ok(());
        }
        let vertices = self.mesh.vertices();
        let triangles = self.mesh.triangles();
        let tolerance = options.tolerance;
        let normal = plane.normal();
        let offset = plane.offset();
        #[cfg(not(target_arch = "wasm32"))]
        let runner = EmitHelper::get()
            .filter(|_| self.parallel && self.last_leaves >= PREPARED_PARALLEL_LEAVES);
        #[cfg(target_arch = "wasm32")]
        let runner: Option<&dyn ChunkRunner> = None;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(helper) = runner {
            helper.arm();
        }
        let query = [normal[0], normal[1], normal[2], offset, tolerance].map(|value| {
            let bits = value.to_bits();
            ((bits >> 32) as u32, bits as u32)
        });
        let previous = PreviousPreparedCrossings::take(&mut self.frontier_next, &query);
        if let Some(history) = previous
            && runner.is_none()
            && (!history.swap_frontier || self.frontier.capacity() == self.frontier_next.capacity())
            && self.scratch.temp.capacity() >= self.scratch.active.len()
        {
            // An even number of traversal swaps revisits the same allocations.
            // With an odd number, matching capacities certify the other buffer
            // can hold every layer. Preserve ownership for subsequent queries.
            if history.swap_frontier {
                std::mem::swap(&mut self.frontier, &mut self.frontier_next);
            }
            // Only the sorted active triangles are read by emission. If the
            // radix passes swapped buffers, carry that list into the other
            // existing allocation so a later query sees the same capacities.
            let scratch = &mut self.scratch;
            if history.swap_active {
                scratch.temp.clear();
                scratch.temp.extend_from_slice(&scratch.active);
                std::mem::swap(&mut scratch.active, &mut scratch.temp);
            }
            let emitted = emit_certain_crossings::<false, true>(
                vertices, triangles, plane, history.negative as usize, history.positive as usize,
                out, scratch, None,
            )?;
            // The previous successful emission checked the index bounds on
            // these same vertices and active triangles of this immutable mesh.
            debug_assert!(emitted);
            history.remember(&mut self.frontier_next, &query);
            self.last_segments = out.segments.len();
            return Ok(());
        }
        let side = |bounds: &[f32; 6]| {
            let mut low = [0.0; 3];
            let mut high = [0.0; 3];
            let mut magnitude = offset.abs();
            for axis in 0..3 {
                let (min, max) = (f64::from(bounds[axis]), f64::from(bounds[axis + 3]));
                (low[axis], high[axis]) = if normal[axis] >= 0.0 { (min, max) } else { (max, min) };
                magnitude += normal[axis].abs() * min.abs().max(max.abs());
            }
            let margin = magnitude * PREPARED_RELATIVE_MARGIN + PREPARED_ABSOLUTE_MARGIN;
            if plane.signed_distance(low) - margin > tolerance {
                BoxSide::Positive
            } else if plane.signed_distance(high) + margin < -tolerance {
                BoxSide::Negative
            } else {
                BoxSide::Straddling
            }
        };
        let levels = &self.levels;
        let order = &self.order;
        let (leaf_starts, leaf_vertices, corners) = (&self.leaf_starts, &self.leaf_vertices, &self.corners);
        let leaf_count = levels[0].len();
        let triangle_count = triangles.len();
        // Triangles under node `index` of `level`.
        let under = |level: u32, index: u32| {
            let first = (index as usize) << level;
            let last = ((index as usize + 1) << level).min(leaf_count);
            (last * PREPARED_LEAF).min(triangle_count) - first * PREPARED_LEAF
        };
        let (mut positive, mut negative) = (0_usize, 0_usize);
        // Level by level from the root until the untested nodes are enough
        // subtrees for the helpers (or leaves).
        let frontier = &mut self.frontier;
        frontier.clear();
        frontier.push((levels.len() as u32 - 1, 0));
        while frontier[0].0 > 0 && frontier.len() < PREPARED_TASKS {
            let next = &mut self.frontier_next;
            next.clear();
            for &(level, index) in frontier.iter() {
                match side(&levels[level as usize][index as usize]) {
                    BoxSide::Positive => positive += under(level, index),
                    BoxSide::Negative => negative += under(level, index),
                    BoxSide::Straddling => {
                        let children = levels[level as usize - 1].len() as u32;
                        next.extend(
                            [2 * index, 2 * index + 1]
                                .into_iter()
                                .filter(|&child| child < children)
                                .map(|child| (level - 1, child)),
                        );
                    }
                }
            }
            std::mem::swap(frontier, next);
            if frontier.is_empty() {
                break;
            }
        }
        let frontier = &self.frontier;
        while self.subtrees.len() < frontier.len() {
            self.subtrees.push(Default::default());
        }
        let subtrees = &self.subtrees[..frontier.len()];
        let classify_subtree = |task: usize| {
            let mut classes = subtrees[task]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let classes = &mut *classes;
            classes.active.clear();
            (classes.positive, classes.negative, classes.leaves) = (0, 0, 0);
            classes.certain = true;
            let mut stack = SmallVec::<[(u32, u32); 64]>::new();
            stack.push(frontier[task]);
            while let Some((level, index)) = stack.pop() {
                match side(&levels[level as usize][index as usize]) {
                    BoxSide::Positive => classes.positive += under(level, index),
                    BoxSide::Negative => classes.negative += under(level, index),
                    BoxSide::Straddling if level > 0 => {
                        let children = levels[level as usize - 1].len() as u32;
                        for child in [2 * index + 1, 2 * index] {
                            if child < children {
                                stack.push((level - 1, child));
                            }
                        }
                    }
                    BoxSide::Straddling => {
                        classes.leaves += 1;
                        let leaf = index as usize;
                        let start = leaf * PREPARED_LEAF;
                        let end = (start + PREPARED_LEAF).min(triangle_count);
                        let distinct = &leaf_vertices
                            [leaf_starts[leaf] as usize..leaf_starts[leaf + 1] as usize];
                        // slice_plane's classification of each distinct
                        // vertex, as bit masks.
                        let (mut above, mut below) = (0_u32, 0_u32);
                        for (local, &vertex) in distinct.iter().enumerate() {
                            let distance = plane.signed_distance(to_f64(vertices[vertex as usize]));
                            above |= u32::from(distance > tolerance) << local;
                            below |= u32::from(distance < -tolerance) << local;
                        }
                        let bits = |mask: u32, [a, b, c]: [u8; 3]| {
                            (mask >> a) & 1 | ((mask >> b) & 1) << 1 | ((mask >> c) & 1) << 2
                        };
                        for (slot, &triangle_index) in order[start..end].iter().enumerate() {
                            let local = corners[start + slot];
                            let positive = bits(above, local);
                            let negative = bits(below, local);
                            if positive == 7 {
                                classes.positive += 1;
                            } else if negative == 7 {
                                classes.negative += 1;
                            } else {
                                let [a, b, c] = local;
                                classes.certain &= positive | negative == 7 && a != b && b != c && c != a;
                                classes.active.push(u64::from(triangle_index) << 3 | u64::from(positive));
                            }
                        }
                    }
                }
            }
        };
        // With the helpers: the output's segments for about the previous
        // slice's count get their source vectors allocated alongside.
        let expected = if runner.is_some() { self.last_segments } else { 0 };
        let reused = out.segments.len().min(expected);
        if out.segments.len() < expected {
            out.segments.resize_with(expected, || SliceSegment {
                points: [0; 2],
                source_triangles: Vec::new(),
                kind: SliceSegmentKind::Crossing,
            });
        }
        let allocations: Vec<std::sync::Mutex<&mut [SliceSegment]>> = out.segments[reused..expected]
            .chunks_mut(PREPARED_ALLOCATION_CHUNK)
            .map(std::sync::Mutex::new)
            .collect();
        let allocate = |chunk: usize| {
            let mut segments = allocations[chunk]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for segment in segments.iter_mut() {
                if segment.source_triangles.capacity() == 0 {
                    segment.source_triangles.reserve_exact(1);
                }
            }
        };
        let tasks = allocations.len() + frontier.len();
        let task = |index: usize| {
            if index < allocations.len() {
                allocate(index);
            } else {
                classify_subtree(index - allocations.len());
            }
        };
        match runner {
            Some(helper) if tasks > 1 => helper.run(tasks, &task, &mut || {}),
            _ => (0..tasks).for_each(task),
        }
        drop(allocations);
        let scratch = &mut self.scratch;
        scratch.active.clear();
        let mut certain = true;
        let mut leaves = 0;
        for classes in subtrees {
            let classes = classes.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            positive += classes.positive;
            negative += classes.negative;
            leaves += classes.leaves;
            certain &= classes.certain;
            scratch.active.extend_from_slice(&classes.active);
        }
        self.last_leaves = leaves;
        // Ascending triangle order: slice_plane's processing order.
        let bits = 3 + (64 - u64::from(triangle_count as u32).leading_zeros());
        let swap_active = radix_sort_by(&mut scratch.active, &mut scratch.temp, bits, |&entry| entry);
        #[cfg(not(target_arch = "wasm32"))]
        let runner = runner.map(|helper| helper as &dyn ChunkRunner);
        if certain
            && emit_certain_crossings::<false, true>(
                vertices, triangles, plane, negative, positive, out, scratch, runner,
            )?
        {
            if let Some(&(level, _)) = frontier.first() {
                PreviousPreparedCrossings {
                    positive: positive as u32,
                    negative: negative as u32,
                    swap_frontier: (levels.len() - 1 - level as usize) % 2 == 1,
                    swap_active,
                }.remember(&mut self.frontier_next, &query);
            }
            self.last_segments = out.segments.len();
            return Ok(());
        }
        let active: Vec<u32> = scratch.active.iter().map(|&entry| (entry >> 3) as u32).collect();
        *out = slice_plane_active_subset(vertices, triangles, plane, options, &active, negative, positive)?;
        Ok(())
    }
}

/// [`slice_plane_active_subset`] into `out`. When every active triangle is
/// certainly classified with distinct vertices, the triangles on one side
/// are counted and the crossings are numbered and emitted on the host like
/// the GPU topology (see [`emit_certain_crossings`]); anything else goes
/// through the general classification.
#[allow(clippy::too_many_arguments)]
pub(crate) fn slice_plane_active_into<const COMPACT_EDGES: bool>(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    plane: SlicePlane,
    options: SliceOptions,
    active: &[u32],
    negative_inactive_triangles: usize,
    positive_inactive_triangles: usize,
    out: &mut SliceResult,
    scratch: &mut ActiveSliceScratch,
    runner: Option<&dyn ChunkRunner>,
) -> Result<(), SliceError> {
    validate_options(options)?;
    let (mut negative, mut positive) = (negative_inactive_triangles, positive_inactive_triangles);
    scratch.active.clear();
    let mut certain = true;
    for &triangle_index in active {
        let triangle = triangles[triangle_index as usize];
        let signs = triangle.map(|vertex| {
            classify(
                plane.signed_distance(to_f64(vertices[vertex as usize])),
                options.tolerance,
            )
        });
        let positives = signs.iter().filter(|&&sign| sign == Sign::Positive).count();
        let negatives = signs.iter().filter(|&&sign| sign == Sign::Negative).count();
        if positives == 3 {
            positive += 1;
        } else if negatives == 3 {
            negative += 1;
        } else if positives + negatives == 3
            && triangle[0] != triangle[1]
            && triangle[1] != triangle[2]
            && triangle[2] != triangle[0]
        {
            let corners = signs.iter().enumerate().fold(0_u64, |bits, (corner, &sign)| {
                bits | u64::from(sign == Sign::Positive) << corner
            });
            scratch.active.push(u64::from(triangle_index) << 3 | corners);
        } else {
            certain = false;
            break;
        }
    }
    if certain
        && emit_certain_crossings::<COMPACT_EDGES, false>(vertices, triangles, plane, negative, positive, out, scratch, runner)?
    {
        return Ok(());
    }
    *out = slice_plane_active_subset(
        vertices,
        triangles,
        plane,
        options,
        active,
        negative_inactive_triangles,
        positive_inactive_triangles,
    )?;
    Ok(())
}

/// Emits the certain crossings in `scratch.active` (ascending triangles)
/// into `out`: numbered by [`prepared_topology`], then the topology emit.
/// Returns `false` when the crossing records need the general representation.
#[allow(clippy::too_many_arguments)]
fn emit_certain_crossings<const COMPACT_EDGES: bool, const PREPARED: bool>(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    plane: SlicePlane,
    negative: usize,
    positive: usize,
    out: &mut SliceResult,
    scratch: &mut ActiveSliceScratch,
    runner: Option<&dyn ChunkRunner>,
) -> Result<bool, SliceError> {
    if !packed_crossings_fit(vertices.len(), scratch.active.len()) {
        return Ok(false);
    }
    let allow_reuse = PREPARED && cfg!(target_pointer_width = "64") && triangles.len() <= 1 << 29;
    if !allow_reuse || !scratch.reuse_crossing_numbers() {
        let swap = prepared_topology::<COMPACT_EDGES>(vertices.len(), triangles, scratch);
        if allow_reuse {
            scratch.remember_crossing_numbers(swap);
        }
    }
    let ActiveSliceScratch {
        point_words,
        segment_words,
        link,
        ..
    } = scratch;
    slice_plane_from_topology_into(
        vertices,
        vertices.len(),
        triangles.len(),
        plane,
        point_words,
        segment_words,
        negative,
        positive,
        out,
        link,
        runner,
    )
}

/// Interleaves three 10-bit cell coordinates.
fn morton3(cell: [u32; 3]) -> u32 {
    fn spread(mut value: u32) -> u32 {
        value &= 0x3ff;
        value = (value | value << 16) & 0x0300_00ff;
        value = (value | value << 8) & 0x0300_f00f;
        value = (value | value << 4) & 0x030c_30c3;
        (value | value << 2) & 0x0924_9249
    }
    spread(cell[0]) | spread(cell[1]) << 1 | spread(cell[2]) << 2
}

/// Stable LSD radix sort of `values` by `key` (below `1 << bits`), eleven
/// bits per pass; `temp` is scratch.
fn radix_sort_by<T: Copy>(values: &mut Vec<T>, temp: &mut Vec<T>, bits: u32, key: impl Fn(&T) -> u64) -> bool {
    const DIGIT: u32 = 11;
    let Some(&fill) = values.first() else {
        return false;
    };
    let mut swapped = false;
    let mut shift = 0;
    while shift < bits {
        let mut counts = [0_usize; 1 << DIGIT];
        for value in values.iter() {
            counts[((key(value) >> shift) & 0x7ff) as usize] += 1;
        }
        if !counts.contains(&values.len()) {
            let mut sum = 0;
            for count in &mut counts {
                (*count, sum) = (sum, sum + *count);
            }
            temp.clear();
            temp.resize(values.len(), fill);
            for value in values.iter() {
                let digit = ((key(value) >> shift) & 0x7ff) as usize;
                temp[counts[digit]] = *value;
                counts[digit] += 1;
            }
            std::mem::swap(values, temp);
            swapped = !swapped;
        }
        shift += DIGIT;
    }
    swapped
}

// The packed edge-end vertex and occurrence ID each share their high bit
// with the direction flag. Every active triangle contributes two occurrences.
fn packed_crossings_fit(vertex_count: usize, active_triangles: usize) -> bool {
    vertex_count <= 1 << 31 && active_triangles <= 1 << 30
}

fn crossed_edges([v0, v1, v2]: [u32; 3], entry: u64) -> [(u32, u32); 2] {
    let change01 = (entry & 1 != 0) != (entry & 2 != 0);
    let change12 = (entry & 2 != 0) != (entry & 4 != 0);
    let first = if change01 { (v0, v1) } else { (v1, v2) };
    let second = if change01 && change12 { (v1, v2) } else { (v2, v0) };
    [first, second]
}

/// Number each occurrence by its unique source edge in lexicographic
/// endpoint order. When both vertex indices and the occurrence ID fit in a
/// word, a one-shot CPU call reuses the sorted array for the unique edge keys.
/// Queries using the prepared hierarchy and GPU-assisted emits retain their wide buffers.
fn number_crossed_edges<const COMPACT_EDGES: bool>(
    vertex_count: usize,
    triangles: &[[u32; 3]],
    scratch: &mut ActiveSliceScratch,
) -> Option<bool> {
    let vertex_bits = usize::BITS - vertex_count.saturating_sub(1).leading_zeros();
    let count = 2 * scratch.active.len();
    let occurrence_bits = usize::BITS - count.saturating_sub(1).leading_zeros();
    if COMPACT_EDGES && 2 * vertex_bits + occurrence_bits <= u64::BITS {
        let keys = &mut scratch.point_keys;
        keys.clear();
        keys.reserve(count);
        for (slot, &entry) in scratch.active.iter().enumerate() {
            let edges = crossed_edges(triangles[(entry >> 3) as usize], entry);
            for (corner, (from, to)) in edges.into_iter().enumerate() {
                let edge = u64::from(from.min(to)) << vertex_bits | u64::from(from.max(to));
                keys.push(edge << occurrence_bits | (2 * slot + corner) as u64);
            }
        }
        keys.sort_unstable();
        let occurrence_mask = (1u64 << occurrence_bits) - 1;
        let vertex_mask = (1u64 << vertex_bits) - 1;
        scratch.point_of.resize(count, 0);
        let mut unique = 0;
        for i in 0..count {
            let record = keys[i];
            let edge = record >> occurrence_bits;
            let key = ((edge >> vertex_bits) << 32) | (edge & vertex_mask);
            if unique == 0 || key != keys[unique - 1] {
                keys[unique] = key;
                unique += 1;
            }
            scratch.point_of[(record & occurrence_mask) as usize] = (unique - 1) as u32;
        }
        keys.truncate(unique);
        return None;
    }
    let active = &scratch.active;
    let occurrences = &mut scratch.occurrences;
    // Edge keys a << 32 | b (a < b).
    let key = |a: u32, b: u32| u64::from(a) << 32 | u64::from(b);
    occurrences.clear();
    for (slot, &entry) in active.iter().enumerate() {
        let edges = crossed_edges(triangles[(entry >> 3) as usize], entry);
        for (corner, (from, to)) in edges.into_iter().enumerate() {
            let id = (2 * slot + corner) as u32 | u32::from(from < to) << 31;
            occurrences.push((key(from.min(to), from.max(to)), id));
        }
    }
    // By the smaller vertex (a radix sort over the vertex index bits, stable
    // in occurrence order), then each run of one smaller vertex by its
    // larger one (runs are a few occurrences long).
    let bits = 64 - (vertex_count as u64).saturating_sub(1).leading_zeros();
    let swapped = radix_sort_by(occurrences, &mut scratch.occurrences_temp, bits, |&(key, _)| key >> 32);
    let mut has_long_run = false;
    let mut start = 0;
    while start < occurrences.len() {
        let smaller = occurrences[start].0 >> 32;
        let mut end = start + 1;
        while end < occurrences.len() && occurrences[end].0 >> 32 == smaller {
            end += 1;
        }
        let run = &mut occurrences[start..end];
        if run.len() > 32 {
            has_long_run = true;
            run.sort_by_key(|&(key, _)| key);
        } else {
            for i in 1..run.len() {
                let mut j = i;
                while j > 0 && run[j - 1].0 > run[j].0 {
                    run.swap(j - 1, j);
                    j -= 1;
                }
            }
        }
        start = end;
    }
    // Points: unique keys in ascending order.
    let point_of = &mut scratch.point_of;
    point_of.clear();
    point_of.resize(occurrences.len(), 0);
    scratch.point_keys.clear();
    for &(edge, id) in occurrences.iter() {
        if scratch.point_keys.last() != Some(&edge) {
            scratch.point_keys.push(edge);
        }
        point_of[(id & 0x7fff_ffff) as usize] = scratch.point_keys.len() as u32 - 1;
    }
    // The stable sort of a long run may allocate temporary storage.
    (!has_long_run).then_some(swapped)
}

/// The GPU topology's records (see `gpu_slice_topology.wgsl`) of active
/// triangles that are all certain crossings, in `scratch.active` order
/// (ascending triangles): unique crossed edges in key order as points
/// `(a, b | forward << 31)`, segments `(first point, second point,
/// triangle)` sorted by (first point, second point, slot), and each point
/// recorded from its first occurrence in that order.
fn prepared_topology<const COMPACT_EDGES: bool>(
    vertex_count: usize,
    triangles: &[[u32; 3]],
    scratch: &mut ActiveSliceScratch,
) -> Option<bool> {
    let swap = number_crossed_edges::<COMPACT_EDGES>(vertex_count, triangles, scratch);
    let active = &scratch.active;
    let point_of = &scratch.point_of;
    let points = scratch.point_keys.len();
    // Segments by (first point, second point, slot): a counting sort by the
    // first point (stable in slot order), then the few segments sharing one
    // by their second point.
    let bucket = &mut scratch.bucket;
    bucket.clear();
    bucket.resize(points + 1, 0);
    let ends = |slot: usize| {
        let (p, q) = (point_of[2 * slot], point_of[2 * slot + 1]);
        (p.min(q), p.max(q))
    };
    for slot in 0..active.len() {
        bucket[ends(slot).0 as usize + 1] += 1;
    }
    for point in 0..points {
        bucket[point + 1] += bucket[point];
    }
    let ranked = &mut scratch.ranked;
    ranked.clear();
    ranked.resize(active.len(), 0);
    for slot in 0..active.len() {
        let low = ends(slot).0 as usize;
        ranked[bucket[low] as usize] = slot as u32;
        bucket[low] += 1;
    }
    let mut start = 0;
    while start < ranked.len() {
        let low = ends(ranked[start] as usize).0;
        let mut end = start + 1;
        while end < ranked.len() && ends(ranked[end] as usize).0 == low {
            end += 1;
        }
        // Insertion sort by (second point, slot); slots ascend already.
        for i in start + 1..end {
            let mut j = i;
            while j > start && ends(ranked[j - 1] as usize).1 > ends(ranked[j] as usize).1 {
                ranked.swap(j - 1, j);
                j -= 1;
            }
        }
        start = end;
    }
    // Forward flags by occurrence id.
    let forward_of = |id: usize| {
        let entry = active[id / 2];
        let [v0, v1, v2] = triangles[(entry >> 3) as usize];
        let change01 = (entry & 1 != 0) != (entry & 2 != 0);
        let change12 = (entry & 2 != 0) != (entry & 4 != 0);
        let (from, to) = match (id % 2, change01, change12) {
            (0, true, _) => (v0, v1),
            (0, false, _) => (v1, v2),
            (_, true, true) => (v1, v2),
            _ => (v2, v0),
        };
        from < to
    };
    scratch.assigned.clear();
    scratch.assigned.resize(points, false);
    scratch.point_words.clear();
    scratch.point_words.resize(2 * points, 0);
    scratch.segment_words.clear();
    scratch.segment_words.reserve(3 * active.len());
    for &slot in ranked.iter() {
        let slot = slot as usize;
        let (low, high) = ends(slot);
        scratch.segment_words.extend([low, high, (active[slot] >> 3) as u32]);
        for id in [2 * slot, 2 * slot + 1] {
            let point = point_of[id] as usize;
            if !scratch.assigned[point] {
                scratch.assigned[point] = true;
                let edge = scratch.point_keys[point];
                let (a, b) = ((edge >> 32) as u32, edge as u32);
                scratch.point_words[2 * point] = a;
                scratch.point_words[2 * point + 1] = b | u32::from(forward_of(id)) << 31;
            }
        }
    }
    swap
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::primitives;

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn cold_scan_checks_source_indices_before_narrowing() {
        let full_range = 1usize << 32;
        assert!(validate_slice_source_count(0).is_ok());
        assert!(validate_slice_source_count(full_range).is_ok());
        assert!(!prepared_hierarchy_fits(full_range));
        for count in [full_range + 1, usize::MAX] {
            assert!(matches!(
                validate_slice_source_count(count),
                Err(SliceError::IndexOverflow { entity: "source triangles", count }) if count == full_range + 1
            ));
        }
    }

    #[test]
    fn prepared_hierarchy_checks_its_largest_leaf_offset() {
        let last = (u32::MAX as usize) / 3;
        assert!(prepared_hierarchy_fits(last));
        assert!(!prepared_hierarchy_fits(last + 1));
        assert!(!prepared_hierarchy_fits(usize::MAX));
    }

    #[test]
    fn prepared_slice_without_hierarchy_uses_full_cold_result() {
        let mesh = primitives::cube(2.0).unwrap();
        let plane = SlicePlane::from_equation([0.0, 0.0, 1.0], -0.125).unwrap();
        let options = SliceOptions::default();
        let mut prepared = PreparedPlaneSlicer::new(&mesh);
        prepared.levels.clear();
        assert_eq!(prepared.slice(plane, options).unwrap(), slice_plane(&mesh, plane, options).unwrap());
        let invalid = SliceOptions { tolerance: f64::NAN, ..options };
        assert!(matches!(prepared.slice(plane, invalid), Err(SliceError::InvalidTolerance)));
    }

    #[test]
    fn packed_crossings_reserve_the_high_bit_for_direction() {
        assert!(packed_crossings_fit(1 << 31, 1 << 30));
        assert!(!packed_crossings_fit((1 << 31) + 1, 1));
        assert!(!packed_crossings_fit(3, (1 << 30) + 1));
    }

    #[test]
    fn closed_contour_fast_path_matches_the_general_linking() {
        // Cycles of several lengths (one of two segments, one of a segment
        // from a point to itself), segments in a scrambled order and
        // orientation, points numbered out of cycle order.
        let mut cycles: Vec<Vec<u32>> = Vec::new();
        let mut next = 0;
        for length in [1, 2, 3, 7, 50, 4] {
            cycles.push((next..next + length).collect());
            next += length;
        }
        let point_count = next as usize;
        let relabel = |point: u32| (point * 37 + 11) % point_count as u32;
        let mut ends = Vec::new();
        for cycle in &cycles {
            for (index, &point) in cycle.iter().enumerate() {
                let other = cycle[(index + 1) % cycle.len()];
                ends.push([relabel(point), relabel(other)]);
            }
        }
        let mut order: Vec<usize> = (0..ends.len()).collect();
        order.sort_by_key(|&index| (index * 29 + 5) % ends.len());
        let segments: Vec<SliceSegment> = order
            .iter()
            .enumerate()
            .map(|(rank, &index)| {
                let [a, b] = ends[index];
                SliceSegment {
                    points: if rank % 3 == 0 { [b, a] } else { [a, b] },
                    source_triangles: vec![rank as u32],
                    kind: SliceSegmentKind::Crossing,
                }
            })
            .collect();
        let fast = connect_cycles(point_count, &segments).unwrap().expect("2-regular");
        assert_eq!(fast.len(), cycles.len());
        let general = connect_segments_general(point_count, &segments).unwrap();
        assert_eq!((fast, Vec::new()), general);
        assert_eq!(connect_segments(point_count, &segments).unwrap(), general);
        // Any other degree takes the general path.
        assert!(connect_cycles(point_count + 1, &segments).unwrap().is_none());
        assert!(connect_cycles(point_count, &segments[1..]).unwrap().is_none());
    }

    #[test]
    fn cap_builder_rejects_a_triangle_that_collapses_at_mesh_precision() {
        let source = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let values = [-1.0, 1.0, -1.0];
        let contour = SliceResult {
            points: vec![
                SlicePoint {
                    position: [0.0, 0.0, 0.0],
                    source: SlicePointSource::Edge { vertices: [0, 1] },
                },
                SlicePoint {
                    position: [1.0e-50, 0.0, 0.0],
                    source: SlicePointSource::Edge { vertices: [0, 2] },
                },
                SlicePoint {
                    position: [0.0, 1.0, 0.0],
                    source: SlicePointSource::Edge { vertices: [1, 2] },
                },
            ],
            segments: Vec::new(),
            polylines: Vec::new(),
            junctions: Vec::new(),
            tangents: Vec::new(),
            coplanar_triangles: Vec::new(),
            on_contour_edges: Vec::new(),
            diagnostics: SliceDiagnostics::default(),
        };
        let mut builder = SideBuilder::new(&source, &values, false);
        let error = builder
            .add_cap_triangle(&contour, [0, 1, 2], 0, false, 0)
            .unwrap_err();
        assert!(matches!(error, SliceError::CannotCap { .. }));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn checked_indices_reject_values_beyond_the_public_id_width() {
        let overflow = usize::try_from(u64::from(u32::MAX) + 1).unwrap();
        assert!(matches!(
            checked_u32_index(overflow, "test entities"),
            Err(SliceError::IndexOverflow {
                entity: "test entities",
                count
            }) if count == overflow + 1
        ));
    }

    #[test]
    #[ignore = "manual 11-sample optimized-vs-naive slicing distribution"]
    fn plane_slice_optimized_vs_naive_ab_eleven_samples() {
        let mesh = primitives::deformed_sphere(1.0, 320, 160).unwrap();
        let offsets = [
            -0.47, -0.39, -0.28, -0.16, -0.05, 0.0, 0.08, 0.19, 0.31, 0.42, 0.51,
        ];

        // Prime allocator and instruction-cache state outside the distribution.
        let warm_plane =
            SlicePlane::from_point_normal([0.0, offsets[0], 0.0], [0.0, 1.0, 0.0]).unwrap();
        black_box(slice_plane(&mesh, warm_plane, SliceOptions::default())).unwrap();
        black_box(slice_plane_naive_reference(
            &mesh,
            warm_plane,
            SliceOptions::default(),
        ))
        .unwrap();

        let mut optimized_times = Vec::with_capacity(offsets.len());
        let mut reference_times = Vec::with_capacity(offsets.len());
        for (sample, offset) in offsets.into_iter().enumerate() {
            let plane = SlicePlane::from_point_normal([0.0, offset, 0.0], [0.0, 1.0, 0.0]).unwrap();
            let run_optimized = || {
                let start = Instant::now();
                let result = black_box(slice_plane(
                    black_box(&mesh),
                    black_box(plane),
                    SliceOptions::default(),
                ))
                .unwrap();
                (start.elapsed(), result)
            };
            let run_reference = || {
                let start = Instant::now();
                let result = black_box(slice_plane_naive_reference(
                    black_box(&mesh),
                    black_box(plane),
                    SliceOptions::default(),
                ))
                .unwrap();
                (start.elapsed(), result)
            };
            let (optimized, reference) = if sample % 2 == 0 {
                let optimized = run_optimized();
                let reference = run_reference();
                (optimized, reference)
            } else {
                let reference = run_reference();
                let optimized = run_optimized();
                (optimized, reference)
            };
            assert_eq!(optimized.1, reference.1);
            optimized_times.push(optimized.0);
            reference_times.push(reference.0);
        }

        let optimized = distribution(&optimized_times);
        let reference = distribution(&reference_times);
        eprintln!(
            "plane slice A/B: vertices={} triangles={} samples=11\n  vertex-cached median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms\n  triangle-redundant median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms\n  median speedup={:.2}x",
            mesh.vertex_count(),
            mesh.triangle_count(),
            milliseconds(optimized.median),
            milliseconds(optimized.p95),
            milliseconds(optimized.p99),
            milliseconds(optimized.mad),
            milliseconds(reference.median),
            milliseconds(reference.p95),
            milliseconds(reference.p99),
            milliseconds(reference.mad),
            reference.median.as_secs_f64() / optimized.median.as_secs_f64(),
        );
        assert!(
            optimized.median <= reference.median.mul_f64(1.20),
            "optimized median {:?} unexpectedly exceeded reference median {:?}",
            optimized.median,
            reference.median,
        );
    }

    struct Distribution {
        median: Duration,
        p95: Duration,
        p99: Duration,
        mad: Duration,
    }

    fn distribution(samples: &[Duration]) -> Distribution {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2];
        let percentile =
            |percent: usize| sorted[(sorted.len() * percent).div_ceil(100).saturating_sub(1)];
        let mut deviations = sorted
            .iter()
            .map(|&sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        Distribution {
            median,
            p95: percentile(95),
            p99: percentile(99),
            mad: deviations[deviations.len() / 2],
        }
    }

    fn milliseconds(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }

    /// Planes through a dense torus that the strict split refuses.
    #[test]
    fn keeping_flat_triangles_closes_what_rounding_opens() {
        let mesh = crate::generators::torus(crate::generators::TorusOptions {
            major_radius: 0.75,
            minor_radius: 0.24,
            major_segments: 600,
            minor_segments: 120,
            ..Default::default()
        })
        .unwrap();
        let volume = mesh.topology_report().signed_volume;
        let options = PlaneSplitOptions { cap: true, ..Default::default() };
        let mut refused = 0;
        for step in 0..40 {
            let point = [0.001 * f64::from(step) + 0.0003, 0.0, 0.0];
            let plane = SlicePlane::from_point_normal(point, [1.0, 0.2, 0.1]).unwrap();
            refused += usize::from(split_mesh_by_plane(&mesh, plane, options).is_err());
            let split = split_mesh_by_plane_keeping_flat(&mesh, plane, options).unwrap();
            let mut sum = 0.0;
            for side in [split.negative, split.positive] {
                let topology = side.mesh.unwrap().topology_report();
                assert_eq!(
                    (topology.boundary_edges, topology.non_manifold_edges, topology.orientation_conflicts),
                    (0, 0, 0),
                );
                sum += topology.signed_volume;
            }
            assert!((sum - volume).abs() < 1.0e-5 * volume.abs());
        }
        assert!(refused > 0, "the planes no longer show the problem");
    }

}
