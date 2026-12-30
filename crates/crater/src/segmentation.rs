//! Deterministic, source-preserving segmentation of indexed triangle soups.
//!
//! Segmentation is deliberately non-mutating: it never welds vertices,
//! changes winding, removes facets, or crosses ambiguous topology. Boundary,
//! non-manifold, orientation-conflicted, duplicate, and degenerate incidences
//! are either retained as explicit barriers or rejected according to caller
//! policy. This makes the same API useful for closed solids, open game assets,
//! disconnected shells, and intentionally non-manifold triangle soups.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::mem::size_of;
use std::ops::Range;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use glam::DVec3;
use thiserror::Error;

use crate::{Mesh, MeshFingerprint};

const MAX_U32_INDEXED_COUNT: u64 = u32::MAX as u64 + 1;
const RELATIVE_AREA_SQUARED_LIMIT: f64 = 1.0e-24;
const PARALLEL_FACE_THRESHOLD: usize = 4_096;
/// Below this many triangles the region numbering of the union-find runs as
/// one sequential ascending pass: its parallel form takes four passes.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_NUMBERING_THRESHOLD: usize = 1 << 18;
const NO_NEIGHBOR: u32 = u32::MAX;

/// Whether malformed/open input is retained as an explicit barrier or rejected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentationInputPolicy {
    #[default]
    PreserveBarrier,
    Reject,
}

/// Policy for more than one topology-connected face component.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisconnectedInputPolicy {
    #[default]
    PreserveRegions,
    Reject,
}

/// What seeded segmentation does with faces unreachable from every seed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnseededFacePolicy {
    #[default]
    LeaveUnassigned,
    AutomaticRegions,
}

/// Edge-incidence implementation. The reference path is an exact A/B oracle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentationBuildStrategy {
    #[default]
    SortedEdgeEvents,
    ReferenceLinear,
}

/// Parallel execution policy. Output order is identical for every choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentationExecution {
    #[default]
    Auto,
    Sequential,
    Parallel,
}

/// Explicit resource ceilings checked before the large working allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentationLimits {
    pub max_vertices: usize,
    pub max_triangles: usize,
    pub max_edge_events: usize,
    pub max_seeds: usize,
    pub max_regions: usize,
    /// Conservative upper bound for owned working and result storage.
    pub max_working_bytes: usize,
}

impl Default for SegmentationLimits {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        let max_working_bytes = 512_usize << 20;
        #[cfg(not(target_arch = "wasm32"))]
        let max_working_bytes = (8_u64 << 30).min(usize::MAX as u64) as usize;
        Self {
            max_vertices: 50_000_000,
            max_triangles: 50_000_000,
            max_edge_events: 150_000_000,
            max_seeds: 50_000_000,
            max_regions: 50_000_000,
            max_working_bytes,
        }
    }
}

/// Pairwise face criteria used after topology has been proven traversable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentationCriteria {
    /// Barrier when the geometric face-normal angle is greater than this.
    pub max_dihedral_angle_radians: Option<f64>,
    /// Barrier when the angle between averaged vertex-normal directions is
    /// greater than this. Requires a mesh normal channel when enabled.
    pub max_shading_normal_angle_radians: Option<f64>,
    /// Barrier when caller-provided per-face curvature differs by more than
    /// this absolute value.
    pub max_curvature_difference: Option<f64>,
    /// Treat different per-face material IDs as a barrier.
    pub preserve_material_boundaries: bool,
    /// Treat different caller-provided discrete feature labels as a barrier.
    pub preserve_feature_boundaries: bool,
}

impl Default for SegmentationCriteria {
    fn default() -> Self {
        Self {
            max_dihedral_angle_radians: Some(35.0_f64.to_radians()),
            max_shading_normal_angle_radians: None,
            max_curvature_difference: None,
            preserve_material_boundaries: true,
            preserve_feature_boundaries: true,
        }
    }
}

impl SegmentationCriteria {
    /// Only indexed topology barriers remain; all valid two-face edges connect.
    pub const fn connected_components() -> Self {
        Self {
            max_dihedral_angle_radians: None,
            max_shading_normal_angle_radians: None,
            max_curvature_difference: None,
            preserve_material_boundaries: false,
            preserve_feature_boundaries: false,
        }
    }
}

/// Full topology, criteria, execution, and resource contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentationOptions {
    pub criteria: SegmentationCriteria,
    pub boundary_policy: SegmentationInputPolicy,
    pub non_manifold_policy: SegmentationInputPolicy,
    pub orientation_conflict_policy: SegmentationInputPolicy,
    pub duplicate_policy: SegmentationInputPolicy,
    pub degenerate_policy: SegmentationInputPolicy,
    pub disconnected_policy: DisconnectedInputPolicy,
    pub unseeded_face_policy: UnseededFacePolicy,
    pub build_strategy: SegmentationBuildStrategy,
    pub execution: SegmentationExecution,
    pub limits: SegmentationLimits,
}

impl Default for SegmentationOptions {
    fn default() -> Self {
        Self {
            criteria: SegmentationCriteria::default(),
            boundary_policy: SegmentationInputPolicy::PreserveBarrier,
            non_manifold_policy: SegmentationInputPolicy::PreserveBarrier,
            orientation_conflict_policy: SegmentationInputPolicy::PreserveBarrier,
            duplicate_policy: SegmentationInputPolicy::PreserveBarrier,
            degenerate_policy: SegmentationInputPolicy::PreserveBarrier,
            disconnected_policy: DisconnectedInputPolicy::PreserveRegions,
            unseeded_face_policy: UnseededFacePolicy::LeaveUnassigned,
            build_strategy: SegmentationBuildStrategy::SortedEdgeEvents,
            execution: SegmentationExecution::Auto,
            limits: SegmentationLimits::default(),
        }
    }
}

/// Optional caller-owned signals. Values are read but never changed.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaceSegmentationSignals<'a> {
    pub curvature: Option<&'a [f64]>,
    pub feature_labels: Option<&'a [u32]>,
}

/// A deterministic multi-source region-growing seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentationSeed {
    pub source_triangle: u32,
    /// Stable caller label. Labels need not be dense.
    pub label: u32,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum SegmentationError {
    #[error("{name} must be finite and in [0, pi], got {value}")]
    InvalidAngle { name: &'static str, value: f64 },
    #[error("max_curvature_difference must be finite and non-negative, got {value}")]
    InvalidCurvatureDifference { value: f64 },
    #[error("{signal} has {actual} entries, expected {expected}")]
    SignalLengthMismatch {
        signal: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("{signal} at source triangle {triangle} is non-finite")]
    NonFiniteSignal {
        signal: &'static str,
        triangle: usize,
    },
    #[error("shading-normal segmentation requires a per-vertex normal channel")]
    MissingVertexNormals,
    #[error("curvature segmentation requires caller-provided per-face curvature")]
    MissingFaceCurvature,
    #[error("seed source triangle {triangle} is outside the {triangle_count}-triangle mesh")]
    InvalidSeed {
        triangle: u32,
        triangle_count: usize,
    },
    #[error("source triangle {triangle} has conflicting seed labels {first} and {second}")]
    ConflictingSeeds {
        triangle: u32,
        first: u32,
        second: u32,
    },
    #[error("{resource} count {count} exceeds configured maximum {maximum}")]
    ResourceLimitExceeded {
        resource: &'static str,
        count: usize,
        maximum: usize,
    },
    #[error("{resource} count overflows this platform's address space")]
    CountOverflow { resource: &'static str },
    #[error("allocation failed for {resource}: {count} elements of {element_size} bytes")]
    AllocationFailed {
        resource: &'static str,
        count: usize,
        element_size: usize,
    },
    #[error("open input rejected: {count} boundary edges")]
    BoundaryRejected { count: usize },
    #[error("non-manifold input rejected: {count} non-manifold edges")]
    NonManifoldRejected { count: usize },
    #[error("orientation-conflicted input rejected: {count} conflicted edges")]
    OrientationConflictRejected { count: usize },
    #[error("duplicate input rejected: {count} duplicate triangles")]
    DuplicateRejected { count: usize },
    #[error("degenerate input rejected: {count} degenerate triangles")]
    DegenerateRejected { count: usize },
    #[error("disconnected input rejected: {count} topology-connected face components")]
    DisconnectedRejected { count: usize },
}

pub type SegmentationResult<T> = std::result::Result<T, SegmentationError>;

/// Orthogonal reasons why a source edge cannot be crossed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgeBarrierFlags {
    pub boundary: bool,
    pub non_manifold: bool,
    pub orientation_conflict: bool,
    pub duplicate_involvement: bool,
    pub degenerate_involvement: bool,
    pub material_boundary: bool,
    pub geometric_feature: bool,
    pub shading_normal_boundary: bool,
    pub invalid_shading_normal: bool,
    pub curvature_boundary: bool,
    pub feature_label_boundary: bool,
}

impl EdgeBarrierFlags {
    pub const fn any(self) -> bool {
        self.boundary
            || self.non_manifold
            || self.orientation_conflict
            || self.duplicate_involvement
            || self.degenerate_involvement
            || self.material_boundary
            || self.geometric_feature
            || self.shading_normal_boundary
            || self.invalid_shading_normal
            || self.curvature_boundary
            || self.feature_label_boundary
    }

    pub const fn topology_barrier(self) -> bool {
        self.boundary
            || self.non_manifold
            || self.orientation_conflict
            || self.duplicate_involvement
            || self.degenerate_involvement
    }
}

/// One preserved directed triangle-side incidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentationEdgeIncident {
    pub source_triangle: u32,
    pub local_edge: u8,
    pub follows_canonical_direction: bool,
}

/// One unique indexed source edge in lexicographic endpoint order.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentationEdge {
    pub source_vertices: [u32; 2],
    pub incident_range: Range<usize>,
    pub barrier: EdgeBarrierFlags,
    pub dihedral_angle_radians: Option<f64>,
    pub shading_normal_angle_radians: Option<f64>,
    pub curvature_difference: Option<f64>,
    pub topology_traversable: bool,
    pub traversable: bool,
}

/// Exact source-face provenance plus its result assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentedFace {
    pub source_triangle: u32,
    pub source_vertices: [u32; 3],
    pub source_material: Option<u32>,
    pub region: Option<u32>,
    pub seed_label: Option<u32>,
}

/// One connected output region. IDs are assigned by lowest source triangle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaceRegion {
    pub region: u32,
    pub seed_label: Option<u32>,
    pub source_triangles: Vec<u32>,
    pub source_materials: Vec<u32>,
    /// Sorted indices into [`MeshSegmentation::edges`].
    pub boundary_edges: Vec<u32>,
}

/// A barrier edge or seeded Voronoi partition between output regions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionBoundary {
    pub segmentation_edge: u32,
    pub source_vertices: [u32; 2],
    pub source_triangles: Vec<u32>,
    pub adjacent_regions: Vec<u32>,
    pub partition_boundary: bool,
}

/// A source vertex at which the boundary graph does not continue as one chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentationJunction {
    pub source_vertex: u32,
    /// Sorted indices into [`MeshSegmentation::boundaries`].
    pub boundary_edges: Vec<u32>,
    pub adjacent_regions: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentationDiagnostics {
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub orientation_conflict_edges: usize,
    pub duplicate_triangles: usize,
    pub degenerate_triangles: usize,
    pub unreferenced_vertices: usize,
    pub topology_face_components: usize,
    pub geometric_feature_edges: usize,
    pub shading_normal_boundaries: usize,
    pub invalid_shading_normal_edges: usize,
    pub curvature_boundaries: usize,
    pub material_boundaries: usize,
    pub feature_label_boundaries: usize,
    pub region_count: usize,
    pub assigned_triangles: usize,
    pub unassigned_triangles: usize,
    pub seeds: usize,
}

/// Complete segmentation result; geometry and attributes remain in the source.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSegmentation {
    pub source_fingerprint: MeshFingerprint,
    pub options: SegmentationOptions,
    pub faces: Vec<SegmentedFace>,
    pub edges: Vec<SegmentationEdge>,
    pub incidents: Vec<SegmentationEdgeIncident>,
    pub regions: Vec<FaceRegion>,
    pub boundaries: Vec<RegionBoundary>,
    pub junctions: Vec<SegmentationJunction>,
    pub diagnostics: SegmentationDiagnostics,
}

impl MeshSegmentation {
    pub fn edge_incidents(&self, edge: usize) -> Option<&[SegmentationEdgeIncident]> {
        let range = self.edges.get(edge)?.incident_range.clone();
        self.incidents.get(range)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeKey([u32; 2]);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FaceKey([u32; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeEvent {
    key: EdgeKey,
    from: u32,
    triangle: u32,
    local_edge: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct FaceFrame {
    geometric_normal: Option<DVec3>,
    shading_normal: Option<DVec3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GrowthAssignment {
    assigned: bool,
    label: u32,
    distance: u32,
    origin: u32,
}

#[derive(Debug)]
struct AssignedRegions {
    face_regions: Vec<Option<u32>>,
    seed_labels: Vec<Option<u32>>,
    region_count: usize,
}

impl Default for GrowthAssignment {
    fn default() -> Self {
        Self {
            assigned: false,
            label: u32::MAX,
            distance: u32::MAX,
            origin: u32::MAX,
        }
    }
}

#[derive(Debug)]
struct BuiltTopology {
    edges: Vec<SegmentationEdge>,
    incidents: Vec<SegmentationEdgeIncident>,
    neighbors: Vec<[u32; 3]>,
    topology_neighbors: Vec<[u32; 3]>,
    duplicate: Vec<bool>,
    degenerate: Vec<bool>,
    referenced: Vec<bool>,
}

/// Automatic feature-, normal-, curvature-, and material-aware face patches.
pub fn segment_mesh(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    options: SegmentationOptions,
) -> SegmentationResult<MeshSegmentation> {
    segment_impl(mesh, signals, &[], options, false, None)
}

/// Deterministic multi-source region growing over the same explicit barriers.
///
/// Graph distance is primary. Ties are resolved by `(seed label, source seed
/// triangle)`, independently of the order of `seeds`. Regions remain connected
/// even when one caller label is used by seeds in disconnected components.
pub fn segment_mesh_from_seeds(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
) -> SegmentationResult<MeshSegmentation> {
    segment_impl(mesh, signals, seeds, options, false, None)
}

/// The frozen sequential implementation that [`segment_mesh`] and
/// [`segment_mesh_from_seeds`] (pass no seeds for the former) must equal bit
/// for bit: one-thread sorts, one-thread edge classification and the original
/// per-edge boundary materialization. A differential-test oracle, not an API
/// to build on.
#[doc(hidden)]
pub fn segment_mesh_reference(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
) -> SegmentationResult<MeshSegmentation> {
    segment_impl(mesh, signals, seeds, options, true, None)
}

/// Wall time per phase of the complete segmentation, in milliseconds, in
/// execution order: of the frozen reference implementation (`reference`) or
/// of the current one. Benchmark instrumentation; the result is discarded.
#[doc(hidden)]
#[cfg(not(target_arch = "wasm32"))]
pub fn segment_mesh_phase_times(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
    reference: bool,
) -> SegmentationResult<Vec<(&'static str, f64)>> {
    let mut clock = PhaseClock {
        last: std::time::Instant::now(),
        phases: Vec::new(),
    };
    let result = segment_impl(mesh, signals, seeds, options, reference, Some(&mut clock))?;
    drop(result);
    clock.mark("drop result");
    Ok(clock.phases)
}

#[cfg(not(target_arch = "wasm32"))]
struct PhaseClock {
    last: std::time::Instant,
    phases: Vec<(&'static str, f64)>,
}

#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
struct PhaseClock;

impl PhaseClock {
    #[cfg(not(target_arch = "wasm32"))]
    fn mark(&mut self, phase: &'static str) {
        let now = std::time::Instant::now();
        self.phases
            .push((phase, (now - self.last).as_secs_f64() * 1.0e3));
        self.last = now;
    }

    #[cfg(target_arch = "wasm32")]
    fn mark(&mut self, _phase: &'static str) {}
}

fn mark(clock: &mut Option<&mut PhaseClock>, phase: &'static str) {
    if let Some(clock) = clock {
        clock.mark(phase);
    }
}

fn segment_impl(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
    reference: bool,
    mut clock: Option<&mut PhaseClock>,
) -> SegmentationResult<MeshSegmentation> {
    validate_inputs(mesh, signals, seeds, options)?;
    mark(&mut clock, "validate");
    let frames = build_face_frames(mesh, options)?;
    mark(&mut clock, "face frames");
    let topology = build_topology(mesh, signals, options, &frames, reference, &mut clock)?;
    let parallel = !reference && use_parallel(options, mesh.triangle_count());
    let mut diagnostics = summarize_topology(mesh, seeds.len(), &topology, parallel)?;
    enforce_policies(options, &diagnostics)?;
    mark(&mut clock, "diagnostics and topology components");

    let seed_assignments = if seeds.is_empty() {
        None
    } else {
        Some(grow_from_seeds(
            mesh.triangle_count(),
            &topology.neighbors,
            seeds,
        )?)
    };
    let assigned = if parallel && seed_assignments.is_none() {
        assign_unseeded_parallel(&topology.neighbors, options.limits)?
    } else {
        assign_connected_regions(
            &topology.neighbors,
            seed_assignments.as_deref(),
            options.unseeded_face_policy,
            options.limits,
        )?
    };
    let face_regions = assigned.face_regions;
    let seed_labels = assigned.seed_labels;
    let region_count = assigned.region_count;
    diagnostics.region_count = region_count;
    diagnostics.assigned_triangles = face_regions.iter().filter(|value| value.is_some()).count();
    diagnostics.unassigned_triangles = mesh
        .triangle_count()
        .saturating_sub(diagnostics.assigned_triangles);
    mark(&mut clock, "region labels");

    let mut faces = fallible_vec("segmented faces", mesh.triangle_count())?;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        // Triangle indices fit in u32: `validate_inputs` checked the count.
        let materials = mesh.triangle_materials();
        mesh.triangles()
            .par_iter()
            .enumerate()
            .map(|(triangle, &source_vertices)| SegmentedFace {
                source_triangle: triangle as u32,
                source_vertices,
                source_material: materials.map(|values| values[triangle]),
                region: face_regions[triangle],
                seed_label: seed_labels[triangle],
            })
            .collect_into_vec(&mut faces);
    }
    if faces.is_empty() {
        for (triangle, &source_vertices) in mesh.triangles().iter().enumerate() {
            faces.push(SegmentedFace {
                source_triangle: checked_u32("source triangles", triangle)?,
                source_vertices,
                source_material: mesh.triangle_materials().map(|values| values[triangle]),
                region: face_regions[triangle],
                seed_label: seed_labels[triangle],
            });
        }
    }
    mark(&mut clock, "face records");

    let (mut regions, boundaries) = build_regions_and_boundaries(
        mesh,
        &topology,
        &face_regions,
        &seed_labels,
        region_count,
        reference,
    )?;
    mark(&mut clock, "regions and boundaries");
    attach_region_boundaries(&mut regions, &boundaries)?;
    let junctions = build_junctions(mesh.vertex_count(), &boundaries)?;
    mark(&mut clock, "boundary links and junctions");
    drop(frames);
    mark(&mut clock, "drop working data");

    Ok(MeshSegmentation {
        source_fingerprint: mesh.fingerprint(),
        options,
        faces,
        edges: topology.edges,
        incidents: topology.incidents,
        regions,
        boundaries,
        junctions,
        diagnostics,
    })
}

fn validate_inputs(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
) -> SegmentationResult<()> {
    validate_request(
        mesh.vertex_count(),
        mesh.triangle_count(),
        mesh.attributes().normals.is_some(),
        signals,
        seeds,
        options,
    )
}

/// The input validation of [`segment_mesh`] / [`segment_mesh_from_seeds`]
/// from counts alone, so the GPU path rejects exactly the same requests.
pub(crate) fn validate_request(
    vertex_count: usize,
    triangle_count: usize,
    has_vertex_normals: bool,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
) -> SegmentationResult<()> {
    validate_angle(
        "max_dihedral_angle_radians",
        options.criteria.max_dihedral_angle_radians,
    )?;
    validate_angle(
        "max_shading_normal_angle_radians",
        options.criteria.max_shading_normal_angle_radians,
    )?;
    if let Some(value) = options.criteria.max_curvature_difference
        && (!value.is_finite() || value < 0.0)
    {
        return Err(SegmentationError::InvalidCurvatureDifference { value });
    }
    if options.criteria.max_shading_normal_angle_radians.is_some()
        && !has_vertex_normals
    {
        return Err(SegmentationError::MissingVertexNormals);
    }
    if options.criteria.max_curvature_difference.is_some() && signals.curvature.is_none() {
        return Err(SegmentationError::MissingFaceCurvature);
    }
    validate_signal_length("curvature", signals.curvature, triangle_count)?;
    validate_signal_length(
        "feature labels",
        signals.feature_labels,
        triangle_count,
    )?;
    if let Some(values) = signals.curvature {
        for (triangle, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(SegmentationError::NonFiniteSignal {
                    signal: "curvature",
                    triangle,
                });
            }
        }
    }
    check_limit(
        "source vertices",
        vertex_count,
        options.limits.max_vertices,
    )?;
    check_limit(
        "source triangles",
        triangle_count,
        options.limits.max_triangles,
    )?;
    check_u32_count("source vertices", vertex_count)?;
    check_u32_count("source triangles", triangle_count)?;
    let edge_events =
        triangle_count
            .checked_mul(3)
            .ok_or(SegmentationError::CountOverflow {
                resource: "triangle edge incidences",
            })?;
    check_limit(
        "triangle edge incidences",
        edge_events,
        options.limits.max_edge_events,
    )?;
    check_limit("segmentation seeds", seeds.len(), options.limits.max_seeds)?;
    let estimated_bytes =
        estimate_working_bytes(vertex_count, triangle_count, seeds.len())?;
    check_limit(
        "conservative working bytes",
        estimated_bytes,
        options.limits.max_working_bytes,
    )?;
    for seed in seeds {
        if seed.source_triangle as usize >= triangle_count {
            return Err(SegmentationError::InvalidSeed {
                triangle: seed.source_triangle,
                triangle_count: triangle_count,
            });
        }
    }
    let mut ordered = fallible_clone("segmentation seeds", seeds)?;
    ordered.sort_unstable_by_key(|seed| (seed.source_triangle, seed.label));
    for pair in ordered.windows(2) {
        if pair[0].source_triangle == pair[1].source_triangle && pair[0].label != pair[1].label {
            return Err(SegmentationError::ConflictingSeeds {
                triangle: pair[0].source_triangle,
                first: pair[0].label,
                second: pair[1].label,
            });
        }
    }
    Ok(())
}

fn validate_angle(name: &'static str, value: Option<f64>) -> SegmentationResult<()> {
    if let Some(value) = value
        && (!value.is_finite() || !(0.0..=std::f64::consts::PI).contains(&value))
    {
        return Err(SegmentationError::InvalidAngle { name, value });
    }
    Ok(())
}

fn validate_signal_length<T>(
    signal: &'static str,
    values: Option<&[T]>,
    expected: usize,
) -> SegmentationResult<()> {
    if let Some(values) = values
        && values.len() != expected
    {
        return Err(SegmentationError::SignalLengthMismatch {
            signal,
            actual: values.len(),
            expected,
        });
    }
    Ok(())
}

fn estimate_working_bytes(
    vertices: usize,
    triangles: usize,
    seeds: usize,
) -> SegmentationResult<usize> {
    let per_vertex = vertices
        .checked_mul(64)
        .ok_or(SegmentationError::CountOverflow {
            resource: "conservative vertex working bytes",
        })?;
    let per_triangle = triangles
        .checked_mul(768)
        .ok_or(SegmentationError::CountOverflow {
            resource: "conservative triangle working bytes",
        })?;
    let seed_bytes = seeds
        .checked_mul(32)
        .ok_or(SegmentationError::CountOverflow {
            resource: "conservative seed working bytes",
        })?;
    per_vertex
        .checked_add(per_triangle)
        .and_then(|value| value.checked_add(seed_bytes))
        .ok_or(SegmentationError::CountOverflow {
            resource: "conservative working bytes",
        })
}

fn check_limit(resource: &'static str, count: usize, maximum: usize) -> SegmentationResult<()> {
    if count > maximum {
        return Err(SegmentationError::ResourceLimitExceeded {
            resource,
            count,
            maximum,
        });
    }
    Ok(())
}

fn check_u32_count(resource: &'static str, count: usize) -> SegmentationResult<()> {
    if count as u64 > MAX_U32_INDEXED_COUNT {
        return Err(SegmentationError::ResourceLimitExceeded {
            resource,
            count,
            maximum: maximum_u32_indexed_count(),
        });
    }
    Ok(())
}

fn checked_u32(resource: &'static str, index: usize) -> SegmentationResult<u32> {
    u32::try_from(index).map_err(|_| SegmentationError::ResourceLimitExceeded {
        resource,
        count: index.saturating_add(1),
        maximum: maximum_u32_indexed_count(),
    })
}

fn maximum_u32_indexed_count() -> usize {
    usize::try_from(MAX_U32_INDEXED_COUNT).unwrap_or(usize::MAX)
}

fn fallible_vec<T>(resource: &'static str, count: usize) -> SegmentationResult<Vec<T>> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(SegmentationError::CountOverflow { resource })?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| SegmentationError::AllocationFailed {
            resource,
            count,
            element_size: size_of::<T>(),
        })?;
    Ok(result)
}

fn fallible_filled<T: Clone>(
    resource: &'static str,
    count: usize,
    value: T,
) -> SegmentationResult<Vec<T>> {
    let mut result = fallible_vec(resource, count)?;
    result.resize(count, value);
    Ok(result)
}

fn fallible_clone<T: Clone>(resource: &'static str, source: &[T]) -> SegmentationResult<Vec<T>> {
    let mut result = fallible_vec(resource, source.len())?;
    result.extend_from_slice(source);
    Ok(result)
}

fn fallible_push<T>(
    values: &mut Vec<T>,
    value: T,
    resource: &'static str,
) -> SegmentationResult<()> {
    if values.len() == values.capacity() {
        values
            .try_reserve(1)
            .map_err(|_| SegmentationError::AllocationFailed {
                resource,
                count: values.len().saturating_add(1),
                element_size: size_of::<T>(),
            })?;
    }
    values.push(value);
    Ok(())
}

fn build_face_frames(
    mesh: &Mesh,
    options: SegmentationOptions,
) -> SegmentationResult<Vec<FaceFrame>> {
    let mut frames = fallible_filled(
        "face normal frames",
        mesh.triangle_count(),
        FaceFrame::default(),
    )?;
    let want_shading = options.criteria.max_shading_normal_angle_radians.is_some();
    let compute = |(index, frame): (usize, &mut FaceFrame)| {
        *frame = face_frame(mesh, mesh.triangles()[index], want_shading);
    };
    let parallel = match options.execution {
        SegmentationExecution::Sequential => false,
        SegmentationExecution::Parallel => true,
        SegmentationExecution::Auto => mesh.triangle_count() >= PARALLEL_FACE_THRESHOLD,
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        frames.par_iter_mut().enumerate().for_each(compute);
        return Ok(frames);
    }
    let _ = parallel;
    frames.iter_mut().enumerate().for_each(compute);
    Ok(frames)
}

fn face_frame(mesh: &Mesh, triangle: [u32; 3], want_shading: bool) -> FaceFrame {
    face_frame_from(
        mesh.vertices(),
        mesh.attributes().normals.as_deref(),
        triangle,
        want_shading,
    )
}

fn face_frame_from(
    vertices: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    triangle: [u32; 3],
    want_shading: bool,
) -> FaceFrame {
    let [a, b, c] =
        triangle.map(|index| DVec3::from_array(vertices[index as usize].map(f64::from)));
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;
    let cross = ab.cross(ac);
    let longest_squared = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    let cross_squared = cross.length_squared();
    let geometric_normal = if longest_squared > 0.0
        && longest_squared.is_finite()
        && cross_squared.is_finite()
        && cross_squared > longest_squared * longest_squared * RELATIVE_AREA_SQUARED_LIMIT
    {
        safe_unit(cross)
    } else {
        None
    };
    let shading_normal = if want_shading {
        normals.and_then(|normals| {
            let sum = triangle.into_iter().fold(DVec3::ZERO, |sum, vertex| {
                sum + DVec3::from_array(normals[vertex as usize].map(f64::from))
            });
            safe_unit(sum)
        })
    } else {
        None
    };
    FaceFrame {
        geometric_normal,
        shading_normal,
    }
}

fn safe_unit(value: DVec3) -> Option<DVec3> {
    if !value.is_finite() {
        return None;
    }
    let scale = value.abs().max_element();
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let scaled = value / scale;
    let length = scaled.length();
    (length > 0.0 && length.is_finite()).then_some(scaled / length)
}

fn build_topology(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    options: SegmentationOptions,
    frames: &[FaceFrame],
    reference: bool,
    clock: &mut Option<&mut PhaseClock>,
) -> SegmentationResult<BuiltTopology> {
    let triangle_count = mesh.triangle_count();
    let parallel = !reference && use_parallel(options, triangle_count);
    let event_count = triangle_count
        .checked_mul(3)
        .ok_or(SegmentationError::CountOverflow {
            resource: "triangle edge incidences",
        })?;
    let mut referenced = fallible_filled("referenced vertex flags", mesh.vertex_count(), false)?;
    let mut degenerate = fallible_filled("degenerate triangle flags", triangle_count, false)?;
    let mut duplicate = fallible_filled("duplicate triangle flags", triangle_count, false)?;
    let mut face_keys = fallible_vec("duplicate face keys", triangle_count)?;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        for indices in mesh.triangles() {
            for &vertex in indices {
                referenced[vertex as usize] = true;
            }
        }
        degenerate
            .par_iter_mut()
            .zip(frames.par_iter())
            .for_each(|(flag, frame)| *flag = frame.geometric_normal.is_none());
        mesh.triangles()
            .par_iter()
            .enumerate()
            .map(|(triangle, &indices)| {
                let mut key = indices;
                key.sort_unstable();
                (FaceKey(key), triangle)
            })
            .collect_into_vec(&mut face_keys);
    }
    if !parallel {
        for (triangle, &indices) in mesh.triangles().iter().enumerate() {
            for &vertex in &indices {
                referenced[vertex as usize] = true;
            }
            degenerate[triangle] = frames[triangle].geometric_normal.is_none();
            let mut key = indices;
            key.sort_unstable();
            face_keys.push((FaceKey(key), triangle));
        }
    }
    mark(clock, "face keys and flags");
    sort_distinct(&mut face_keys, parallel);
    mark_duplicates(&face_keys, &mut duplicate);
    mark(clock, "duplicate sort");

    let mut events = fallible_vec("triangle edge incidences", event_count)?;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        // The order before the sort is irrelevant: the events are distinct.
        let triangles = mesh.triangles();
        (0..event_count)
            .into_par_iter()
            .map(|event| {
                let triangle = event / 3;
                let local_edge = event % 3;
                let indices = triangles[triangle];
                let (from, to) = (indices[local_edge], indices[(local_edge + 1) % 3]);
                EdgeEvent {
                    key: EdgeKey(if from <= to { [from, to] } else { [to, from] }),
                    from,
                    // Triangle indices fit in u32: `validate_inputs` checked the count.
                    triangle: triangle as u32,
                    local_edge: local_edge as u8,
                }
            })
            .collect_into_vec(&mut events);
    }
    if !parallel {
        for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let source_triangle = checked_u32("source triangles", triangle)?;
            for (local_edge, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                events.push(EdgeEvent {
                    key: EdgeKey(if from <= to { [from, to] } else { [to, from] }),
                    from,
                    triangle: source_triangle,
                    local_edge: local_edge as u8,
                });
            }
        }
    }

    let mut neighbors = fallible_filled(
        "segmentation face adjacency",
        triangle_count,
        [NO_NEIGHBOR; 3],
    )?;
    let mut topology_neighbors =
        fallible_filled("topology face adjacency", triangle_count, [NO_NEIGHBOR; 3])?;
    mark(clock, "edge events");
    let (edges, incidents) = match options.build_strategy {
        SegmentationBuildStrategy::SortedEdgeEvents => {
            sort_distinct(&mut events, parallel);
            mark(clock, "edge event sort");
            if parallel {
                classify_sorted_groups_parallel(
                    mesh,
                    signals,
                    options.criteria,
                    frames,
                    &duplicate,
                    &degenerate,
                    &events,
                    &mut neighbors,
                    &mut topology_neighbors,
                )?
            } else {
                classify_sorted_groups(
                    mesh,
                    signals,
                    options.criteria,
                    frames,
                    &duplicate,
                    &degenerate,
                    &events,
                    &mut neighbors,
                    &mut topology_neighbors,
                )?
            }
        }
        SegmentationBuildStrategy::ReferenceLinear => {
            let groups = reference_groups(events)?;
            classify_reference_groups(
                mesh,
                signals,
                options.criteria,
                frames,
                &duplicate,
                &degenerate,
                &groups,
                &mut neighbors,
                &mut topology_neighbors,
            )?
        }
    };
    check_u32_count("segmentation edges", edges.len())?;
    mark(clock, "edge classification");
    Ok(BuiltTopology {
        edges,
        incidents,
        neighbors,
        topology_neighbors,
        duplicate,
        degenerate,
        referenced,
    })
}

/// Whether the rayon paths run for this request. Every parallel path produces
/// the output of its sequential counterpart bit for bit.
fn use_parallel(options: SegmentationOptions, triangle_count: usize) -> bool {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        match options.execution {
            SegmentationExecution::Sequential => false,
            SegmentationExecution::Parallel => true,
            SegmentationExecution::Auto => triangle_count >= PARALLEL_FACE_THRESHOLD,
        }
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    {
        let _ = (options, triangle_count);
        false
    }
}

/// Sorts values that are pairwise distinct, so the unstable sequential and
/// parallel sorts have the same unique result.
fn sort_distinct<T: Ord + Send>(values: &mut [T], parallel: bool) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        values.par_sort_unstable();
        return;
    }
    let _ = parallel;
    values.sort_unstable();
}

fn mark_duplicates(face_keys: &[(FaceKey, usize)], duplicate: &mut [bool]) {
    let mut start = 0;
    while start < face_keys.len() {
        let key = face_keys[start].0;
        let mut end = start + 1;
        while end < face_keys.len() && face_keys[end].0 == key {
            end += 1;
        }
        if end - start > 1 {
            for &(_, face) in &face_keys[start..end] {
                duplicate[face] = true;
            }
        }
        start = end;
    }
}

fn reference_groups(events: Vec<EdgeEvent>) -> SegmentationResult<Vec<Vec<EdgeEvent>>> {
    let mut groups: Vec<Vec<EdgeEvent>> = fallible_vec("reference edge groups", events.len())?;
    for event in events {
        if let Some(group) = groups.iter_mut().find(|group| group[0].key == event.key) {
            fallible_push(group, event, "reference edge group incidents")?;
        } else {
            let mut group = fallible_vec("reference edge group incidents", 1)?;
            group.push(event);
            groups.push(group);
        }
    }
    for group in &mut groups {
        group.sort_unstable();
    }
    groups.sort_unstable_by_key(|group| group[0].key);
    Ok(groups)
}

#[allow(clippy::too_many_arguments)]
fn classify_sorted_groups(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    criteria: SegmentationCriteria,
    frames: &[FaceFrame],
    duplicate: &[bool],
    degenerate: &[bool],
    events: &[EdgeEvent],
    neighbors: &mut [[u32; 3]],
    topology_neighbors: &mut [[u32; 3]],
) -> SegmentationResult<(Vec<SegmentationEdge>, Vec<SegmentationEdgeIncident>)> {
    let mut edges = fallible_vec("segmentation edges", events.len())?;
    let mut incidents = fallible_vec("segmentation edge incidences", events.len())?;
    let mut start = 0;
    while start < events.len() {
        let key = events[start].key;
        let mut end = start + 1;
        while end < events.len() && events[end].key == key {
            end += 1;
        }
        edges.push(classify_edge_group(
            mesh,
            signals,
            criteria,
            frames,
            duplicate,
            degenerate,
            &events[start..end],
            &mut incidents,
            neighbors,
            topology_neighbors,
        ));
        start = end;
    }
    Ok((edges, incidents))
}

/// [`classify_sorted_groups`] with the per-edge work on the rayon pool. The
/// incident of event `i` is incident `i`, so every edge's incident range is
/// its event range; the adjacency writes stay sequential, in edge order.
#[allow(clippy::too_many_arguments)]
fn classify_sorted_groups_parallel(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    criteria: SegmentationCriteria,
    frames: &[FaceFrame],
    duplicate: &[bool],
    degenerate: &[bool],
    events: &[EdgeEvent],
    neighbors: &mut [[u32; 3]],
    topology_neighbors: &mut [[u32; 3]],
) -> SegmentationResult<(Vec<SegmentationEdge>, Vec<SegmentationEdgeIncident>)> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        let mut starts = fallible_vec("segmentation edge groups", events.len() + 1)?;
        let mut start = 0;
        while start < events.len() {
            starts.push(start);
            let key = events[start].key;
            let mut end = start + 1;
            while end < events.len() && events[end].key == key {
                end += 1;
            }
            start = end;
        }
        starts.push(events.len());
        let group_count = starts.len() - 1;
        let mut incidents = fallible_vec("segmentation edge incidences", events.len())?;
        events
            .par_iter()
            .map(|event| SegmentationEdgeIncident {
                source_triangle: event.triangle,
                local_edge: event.local_edge,
                follows_canonical_direction: event.from == event.key.0[0],
            })
            .collect_into_vec(&mut incidents);
        let mut edges = fallible_vec("segmentation edges", group_count)?;
        (0..group_count)
            .into_par_iter()
            .map(|group| {
                classify_edge_values(
                    mesh,
                    signals,
                    criteria,
                    frames,
                    duplicate,
                    degenerate,
                    &events[starts[group]..starts[group + 1]],
                    starts[group],
                )
            })
            .collect_into_vec(&mut edges);
        for (group, edge) in edges.iter().enumerate() {
            if starts[group + 1] - starts[group] != 2 {
                continue;
            }
            let a = events[starts[group]];
            let b = events[starts[group] + 1];
            if edge.topology_traversable {
                topology_neighbors[a.triangle as usize][a.local_edge as usize] = b.triangle;
                topology_neighbors[b.triangle as usize][b.local_edge as usize] = a.triangle;
            }
            if edge.traversable {
                neighbors[a.triangle as usize][a.local_edge as usize] = b.triangle;
                neighbors[b.triangle as usize][b.local_edge as usize] = a.triangle;
            }
        }
        Ok((edges, incidents))
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    {
        classify_sorted_groups(
            mesh,
            signals,
            criteria,
            frames,
            duplicate,
            degenerate,
            events,
            neighbors,
            topology_neighbors,
        )
    }
}

/// The edge record of [`classify_edge_group`] for one sorted event group whose
/// incidents start at `incident_start`, without the incident and adjacency
/// side effects.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
#[allow(clippy::too_many_arguments)]
fn classify_edge_values(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    criteria: SegmentationCriteria,
    frames: &[FaceFrame],
    duplicate: &[bool],
    degenerate: &[bool],
    group: &[EdgeEvent],
    incident_start: usize,
) -> SegmentationEdge {
    let incident_range = incident_start..incident_start + group.len();
    let pair = if group.len() == 2 {
        Some((group[0], group[1]))
    } else {
        None
    };
    let opposing = pair.is_some_and(|(a, b)| (a.from == a.key.0[0]) != (b.from == b.key.0[0]));
    let duplicate_involvement = group.iter().any(|event| duplicate[event.triangle as usize]);
    let degenerate_involvement = group
        .iter()
        .any(|event| degenerate[event.triangle as usize]);
    let mut barrier = EdgeBarrierFlags {
        boundary: group.len() == 1,
        non_manifold: group.len() > 2,
        orientation_conflict: group.len() == 2 && !opposing,
        duplicate_involvement,
        degenerate_involvement,
        ..EdgeBarrierFlags::default()
    };

    let mut dihedral_angle_radians = None;
    let mut shading_normal_angle_radians = None;
    let mut curvature_difference = None;
    if let Some((a, b)) = pair {
        let ai = a.triangle as usize;
        let bi = b.triangle as usize;
        dihedral_angle_radians = frames[ai]
            .geometric_normal
            .zip(frames[bi].geometric_normal)
            .map(|(left, right)| normal_angle(left, right));
        if let (Some(limit), Some(angle)) =
            (criteria.max_dihedral_angle_radians, dihedral_angle_radians)
        {
            barrier.geometric_feature = angle > limit;
        }
        if criteria.preserve_material_boundaries {
            barrier.material_boundary = mesh
                .triangle_materials()
                .is_some_and(|materials| materials[ai] != materials[bi]);
        }
        if criteria.preserve_feature_boundaries {
            barrier.feature_label_boundary = signals
                .feature_labels
                .is_some_and(|values| values[ai] != values[bi]);
        }
        if criteria.max_shading_normal_angle_radians.is_some() {
            shading_normal_angle_radians = frames[ai]
                .shading_normal
                .zip(frames[bi].shading_normal)
                .map(|(left, right)| normal_angle(left, right));
            match shading_normal_angle_radians {
                Some(angle) => {
                    barrier.shading_normal_boundary = angle
                        > criteria
                            .max_shading_normal_angle_radians
                            .unwrap_or_default();
                }
                None => barrier.invalid_shading_normal = true,
            }
        }
        if let (Some(limit), Some(values)) = (criteria.max_curvature_difference, signals.curvature)
        {
            let difference = (values[ai] - values[bi]).abs();
            curvature_difference = Some(difference);
            barrier.curvature_boundary = difference > limit;
        }
    }
    let topology_traversable =
        group.len() == 2 && opposing && !duplicate_involvement && !degenerate_involvement;
    let traversable = topology_traversable && !barrier.any();
    SegmentationEdge {
        source_vertices: group[0].key.0,
        incident_range,
        barrier,
        dihedral_angle_radians,
        shading_normal_angle_radians,
        curvature_difference,
        topology_traversable,
        traversable,
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_reference_groups(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    criteria: SegmentationCriteria,
    frames: &[FaceFrame],
    duplicate: &[bool],
    degenerate: &[bool],
    groups: &[Vec<EdgeEvent>],
    neighbors: &mut [[u32; 3]],
    topology_neighbors: &mut [[u32; 3]],
) -> SegmentationResult<(Vec<SegmentationEdge>, Vec<SegmentationEdgeIncident>)> {
    let incident_count = groups.iter().try_fold(0_usize, |count, group| {
        count
            .checked_add(group.len())
            .ok_or(SegmentationError::CountOverflow {
                resource: "segmentation edge incidences",
            })
    })?;
    let mut edges = fallible_vec("segmentation edges", groups.len())?;
    let mut incidents = fallible_vec("segmentation edge incidences", incident_count)?;
    for group in groups {
        edges.push(classify_edge_group(
            mesh,
            signals,
            criteria,
            frames,
            duplicate,
            degenerate,
            group,
            &mut incidents,
            neighbors,
            topology_neighbors,
        ));
    }
    Ok((edges, incidents))
}

#[allow(clippy::too_many_arguments)]
fn classify_edge_group(
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    criteria: SegmentationCriteria,
    frames: &[FaceFrame],
    duplicate: &[bool],
    degenerate: &[bool],
    group: &[EdgeEvent],
    all_incidents: &mut Vec<SegmentationEdgeIncident>,
    neighbors: &mut [[u32; 3]],
    topology_neighbors: &mut [[u32; 3]],
) -> SegmentationEdge {
    let incident_start = all_incidents.len();
    for event in group {
        all_incidents.push(SegmentationEdgeIncident {
            source_triangle: event.triangle,
            local_edge: event.local_edge,
            follows_canonical_direction: event.from == event.key.0[0],
        });
    }
    let incident_range = incident_start..all_incidents.len();
    let pair = if group.len() == 2 {
        Some((group[0], group[1]))
    } else {
        None
    };
    let opposing = pair.is_some_and(|(a, b)| (a.from == a.key.0[0]) != (b.from == b.key.0[0]));
    let duplicate_involvement = group.iter().any(|event| duplicate[event.triangle as usize]);
    let degenerate_involvement = group
        .iter()
        .any(|event| degenerate[event.triangle as usize]);
    let mut barrier = EdgeBarrierFlags {
        boundary: group.len() == 1,
        non_manifold: group.len() > 2,
        orientation_conflict: group.len() == 2 && !opposing,
        duplicate_involvement,
        degenerate_involvement,
        ..EdgeBarrierFlags::default()
    };

    let mut dihedral_angle_radians = None;
    let mut shading_normal_angle_radians = None;
    let mut curvature_difference = None;
    if let Some((a, b)) = pair {
        let ai = a.triangle as usize;
        let bi = b.triangle as usize;
        dihedral_angle_radians = frames[ai]
            .geometric_normal
            .zip(frames[bi].geometric_normal)
            .map(|(left, right)| normal_angle(left, right));
        if let (Some(limit), Some(angle)) =
            (criteria.max_dihedral_angle_radians, dihedral_angle_radians)
        {
            barrier.geometric_feature = angle > limit;
        }
        if criteria.preserve_material_boundaries {
            barrier.material_boundary = mesh
                .triangle_materials()
                .is_some_and(|materials| materials[ai] != materials[bi]);
        }
        if criteria.preserve_feature_boundaries {
            barrier.feature_label_boundary = signals
                .feature_labels
                .is_some_and(|values| values[ai] != values[bi]);
        }
        if criteria.max_shading_normal_angle_radians.is_some() {
            shading_normal_angle_radians = frames[ai]
                .shading_normal
                .zip(frames[bi].shading_normal)
                .map(|(left, right)| normal_angle(left, right));
            match shading_normal_angle_radians {
                Some(angle) => {
                    barrier.shading_normal_boundary = angle
                        > criteria
                            .max_shading_normal_angle_radians
                            .unwrap_or_default();
                }
                None => barrier.invalid_shading_normal = true,
            }
        }
        if let (Some(limit), Some(values)) = (criteria.max_curvature_difference, signals.curvature)
        {
            let difference = (values[ai] - values[bi]).abs();
            curvature_difference = Some(difference);
            barrier.curvature_boundary = difference > limit;
        }
    }
    let topology_traversable =
        group.len() == 2 && opposing && !duplicate_involvement && !degenerate_involvement;
    let traversable = topology_traversable && !barrier.any();
    if let Some((a, b)) = pair {
        if topology_traversable {
            topology_neighbors[a.triangle as usize][a.local_edge as usize] = b.triangle;
            topology_neighbors[b.triangle as usize][b.local_edge as usize] = a.triangle;
        }
        if traversable {
            neighbors[a.triangle as usize][a.local_edge as usize] = b.triangle;
            neighbors[b.triangle as usize][b.local_edge as usize] = a.triangle;
        }
    }
    SegmentationEdge {
        source_vertices: group[0].key.0,
        incident_range,
        barrier,
        dihedral_angle_radians,
        shading_normal_angle_radians,
        curvature_difference,
        topology_traversable,
        traversable,
    }
}

/// Exact CPU decision for one edge with exactly two oppositely directed
/// incidences on non-duplicate triangles `a` and `b`: whether
/// [`classify_edge_group`] would mark it traversable. The GPU path resolves
/// edges its f32 bounds cannot certify with this.
#[cfg(feature = "gpu-core")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_pair_traversable(
    vertices: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    triangles: &[[u32; 3]],
    materials: Option<&[u32]>,
    signals: FaceSegmentationSignals<'_>,
    criteria: SegmentationCriteria,
    a: usize,
    b: usize,
) -> bool {
    let want_shading = criteria.max_shading_normal_angle_radians.is_some();
    let left = face_frame_from(vertices, normals, triangles[a], want_shading);
    let right = face_frame_from(vertices, normals, triangles[b], want_shading);
    let (Some(left_normal), Some(right_normal)) = (left.geometric_normal, right.geometric_normal)
    else {
        // Degenerate involvement.
        return false;
    };
    if let Some(limit) = criteria.max_dihedral_angle_radians
        && normal_angle(left_normal, right_normal) > limit
    {
        return false;
    }
    if criteria.preserve_material_boundaries && materials.is_some_and(|m| m[a] != m[b]) {
        return false;
    }
    if criteria.preserve_feature_boundaries
        && signals.feature_labels.is_some_and(|values| values[a] != values[b])
    {
        return false;
    }
    if let Some(limit) = criteria.max_shading_normal_angle_radians {
        match left.shading_normal.zip(right.shading_normal) {
            Some((l, r)) if normal_angle(l, r) <= limit => {}
            _ => return false,
        }
    }
    if let (Some(limit), Some(values)) = (criteria.max_curvature_difference, signals.curvature)
        && (values[a] - values[b]).abs() > limit
    {
        return false;
    }
    true
}

fn normal_angle(left: DVec3, right: DVec3) -> f64 {
    left.dot(right).clamp(-1.0, 1.0).acos()
}

fn summarize_topology(
    mesh: &Mesh,
    seed_count: usize,
    topology: &BuiltTopology,
    parallel: bool,
) -> SegmentationResult<SegmentationDiagnostics> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        let count = |flags: &[bool], value: bool| flags.par_iter().filter(|&&flag| flag == value).count();
        let mut diagnostics = SegmentationDiagnostics {
            duplicate_triangles: count(&topology.duplicate, true),
            degenerate_triangles: count(&topology.degenerate, true),
            unreferenced_vertices: count(&topology.referenced, false),
            topology_face_components: count_components_parallel(&topology.topology_neighbors)?,
            seeds: seed_count,
            ..SegmentationDiagnostics::default()
        };
        let totals = topology
            .edges
            .par_iter()
            .fold(
                || [0_usize; 9],
                |mut totals, edge| {
                    let barrier = edge.barrier;
                    totals[0] += usize::from(barrier.boundary);
                    totals[1] += usize::from(barrier.non_manifold);
                    totals[2] += usize::from(barrier.orientation_conflict);
                    totals[3] += usize::from(barrier.geometric_feature);
                    totals[4] += usize::from(barrier.shading_normal_boundary);
                    totals[5] += usize::from(barrier.invalid_shading_normal);
                    totals[6] += usize::from(barrier.curvature_boundary);
                    totals[7] += usize::from(barrier.material_boundary);
                    totals[8] += usize::from(barrier.feature_label_boundary);
                    totals
                },
            )
            .reduce(
                || [0_usize; 9],
                |mut left, right| {
                    for (left, right) in left.iter_mut().zip(right) {
                        *left += right;
                    }
                    left
                },
            );
        diagnostics.boundary_edges = totals[0];
        diagnostics.non_manifold_edges = totals[1];
        diagnostics.orientation_conflict_edges = totals[2];
        diagnostics.geometric_feature_edges = totals[3];
        diagnostics.shading_normal_boundaries = totals[4];
        diagnostics.invalid_shading_normal_edges = totals[5];
        diagnostics.curvature_boundaries = totals[6];
        diagnostics.material_boundaries = totals[7];
        diagnostics.feature_label_boundaries = totals[8];
        debug_assert!(diagnostics.topology_face_components <= mesh.triangle_count());
        return Ok(diagnostics);
    }
    let _ = parallel;
    let mut diagnostics = SegmentationDiagnostics {
        duplicate_triangles: topology.duplicate.iter().filter(|&&value| value).count(),
        degenerate_triangles: topology.degenerate.iter().filter(|&&value| value).count(),
        unreferenced_vertices: topology.referenced.iter().filter(|&&value| !value).count(),
        topology_face_components: count_components(&topology.topology_neighbors)?,
        seeds: seed_count,
        ..SegmentationDiagnostics::default()
    };
    for edge in &topology.edges {
        let barrier = edge.barrier;
        diagnostics.boundary_edges += usize::from(barrier.boundary);
        diagnostics.non_manifold_edges += usize::from(barrier.non_manifold);
        diagnostics.orientation_conflict_edges += usize::from(barrier.orientation_conflict);
        diagnostics.geometric_feature_edges += usize::from(barrier.geometric_feature);
        diagnostics.shading_normal_boundaries += usize::from(barrier.shading_normal_boundary);
        diagnostics.invalid_shading_normal_edges += usize::from(barrier.invalid_shading_normal);
        diagnostics.curvature_boundaries += usize::from(barrier.curvature_boundary);
        diagnostics.material_boundaries += usize::from(barrier.material_boundary);
        diagnostics.feature_label_boundaries += usize::from(barrier.feature_label_boundary);
    }
    debug_assert!(diagnostics.topology_face_components <= mesh.triangle_count());
    Ok(diagnostics)
}

fn count_components(neighbors: &[[u32; 3]]) -> SegmentationResult<usize> {
    let mut visited = fallible_filled("topology component visited flags", neighbors.len(), false)?;
    let mut stack = fallible_vec("topology component stack", neighbors.len())?;
    let mut components = 0_usize;
    for start in 0..neighbors.len() {
        if visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        stack.push(checked_u32("source triangles", start)?);
        while let Some(face) = stack.pop() {
            for &neighbor in &neighbors[face as usize] {
                if neighbor != NO_NEIGHBOR && !visited[neighbor as usize] {
                    visited[neighbor as usize] = true;
                    stack.push(neighbor);
                }
            }
        }
    }
    Ok(components)
}

fn enforce_policies(
    options: SegmentationOptions,
    diagnostics: &SegmentationDiagnostics,
) -> SegmentationResult<()> {
    if options.boundary_policy == SegmentationInputPolicy::Reject && diagnostics.boundary_edges != 0
    {
        return Err(SegmentationError::BoundaryRejected {
            count: diagnostics.boundary_edges,
        });
    }
    if options.non_manifold_policy == SegmentationInputPolicy::Reject
        && diagnostics.non_manifold_edges != 0
    {
        return Err(SegmentationError::NonManifoldRejected {
            count: diagnostics.non_manifold_edges,
        });
    }
    if options.orientation_conflict_policy == SegmentationInputPolicy::Reject
        && diagnostics.orientation_conflict_edges != 0
    {
        return Err(SegmentationError::OrientationConflictRejected {
            count: diagnostics.orientation_conflict_edges,
        });
    }
    if options.duplicate_policy == SegmentationInputPolicy::Reject
        && diagnostics.duplicate_triangles != 0
    {
        return Err(SegmentationError::DuplicateRejected {
            count: diagnostics.duplicate_triangles,
        });
    }
    if options.degenerate_policy == SegmentationInputPolicy::Reject
        && diagnostics.degenerate_triangles != 0
    {
        return Err(SegmentationError::DegenerateRejected {
            count: diagnostics.degenerate_triangles,
        });
    }
    if options.disconnected_policy == DisconnectedInputPolicy::Reject
        && diagnostics.topology_face_components > 1
    {
        return Err(SegmentationError::DisconnectedRejected {
            count: diagnostics.topology_face_components,
        });
    }
    Ok(())
}

fn grow_from_seeds(
    triangle_count: usize,
    neighbors: &[[u32; 3]],
    seeds: &[SegmentationSeed],
) -> SegmentationResult<Vec<GrowthAssignment>> {
    let mut assignments = fallible_filled(
        "seed growth assignments",
        triangle_count,
        GrowthAssignment::default(),
    )?;
    let heap_capacity = triangle_count
        .checked_mul(3)
        .and_then(|value| value.checked_add(seeds.len()))
        .ok_or(SegmentationError::CountOverflow {
            resource: "seed growth queue",
        })?;
    let mut heap = BinaryHeap::new();
    heap.try_reserve(heap_capacity)
        .map_err(|_| SegmentationError::AllocationFailed {
            resource: "seed growth queue",
            count: heap_capacity,
            element_size: size_of::<Reverse<(u32, u32, u32, u32)>>(),
        })?;
    for seed in seeds {
        let candidate = GrowthAssignment {
            assigned: true,
            label: seed.label,
            distance: 0,
            origin: seed.source_triangle,
        };
        let current = assignments[seed.source_triangle as usize];
        if !current.assigned || growth_key(candidate) < growth_key(current) {
            assignments[seed.source_triangle as usize] = candidate;
            heap.push(Reverse((
                candidate.distance,
                candidate.label,
                candidate.origin,
                seed.source_triangle,
            )));
        }
    }
    while let Some(Reverse((distance, label, origin, face))) = heap.pop() {
        let current = assignments[face as usize];
        if growth_key(current) != (distance, label, origin) {
            continue;
        }
        let next_distance = distance.saturating_add(1);
        for &neighbor in &neighbors[face as usize] {
            if neighbor == NO_NEIGHBOR {
                continue;
            }
            let candidate = GrowthAssignment {
                assigned: true,
                label,
                distance: next_distance,
                origin,
            };
            let previous = assignments[neighbor as usize];
            if !previous.assigned || growth_key(candidate) < growth_key(previous) {
                assignments[neighbor as usize] = candidate;
                if heap.len() == heap.capacity() {
                    heap.try_reserve(1)
                        .map_err(|_| SegmentationError::AllocationFailed {
                            resource: "seed growth queue",
                            count: heap.len().saturating_add(1),
                            element_size: size_of::<Reverse<(u32, u32, u32, u32)>>(),
                        })?;
                }
                heap.push(Reverse((next_distance, label, origin, neighbor)));
            }
        }
    }
    Ok(assignments)
}

fn growth_key(value: GrowthAssignment) -> (u32, u32, u32) {
    (value.distance, value.label, value.origin)
}

fn assign_connected_regions(
    neighbors: &[[u32; 3]],
    growth: Option<&[GrowthAssignment]>,
    unseeded_policy: UnseededFacePolicy,
    limits: SegmentationLimits,
) -> SegmentationResult<AssignedRegions> {
    let mut regions = fallible_filled("per-face region labels", neighbors.len(), None)?;
    let mut seed_labels = fallible_filled("per-face seed labels", neighbors.len(), None)?;
    if let Some(growth) = growth {
        for (target, assignment) in seed_labels.iter_mut().zip(growth) {
            *target = assignment.assigned.then_some(assignment.label);
        }
    }
    let mut stack = fallible_vec("region traversal stack", neighbors.len())?;
    let mut region_count = 0_usize;
    for start in 0..neighbors.len() {
        if regions[start].is_some() || !face_is_eligible(start, growth, unseeded_policy) {
            continue;
        }
        check_limit("segmentation regions", region_count + 1, limits.max_regions)?;
        let region = checked_u32("segmentation regions", region_count)?;
        region_count += 1;
        regions[start] = Some(region);
        stack.push(checked_u32("source triangles", start)?);
        while let Some(face) = stack.pop() {
            for &neighbor in &neighbors[face as usize] {
                if neighbor == NO_NEIGHBOR || regions[neighbor as usize].is_some() {
                    continue;
                }
                let neighbor_index = neighbor as usize;
                if face_is_eligible(neighbor_index, growth, unseeded_policy)
                    && same_growth_label(face as usize, neighbor_index, growth)
                {
                    regions[neighbor_index] = Some(region);
                    stack.push(neighbor);
                }
            }
        }
    }
    Ok(AssignedRegions {
        face_regions: regions,
        seed_labels,
        region_count,
    })
}

fn face_is_eligible(
    face: usize,
    growth: Option<&[GrowthAssignment]>,
    unseeded_policy: UnseededFacePolicy,
) -> bool {
    growth.is_none_or(|values| {
        values[face].assigned || unseeded_policy == UnseededFacePolicy::AutomaticRegions
    })
}

fn same_growth_label(left: usize, right: usize, growth: Option<&[GrowthAssignment]>) -> bool {
    growth.is_none_or(|values| {
        let left = values[left];
        let right = values[right];
        left.assigned == right.assigned && (!left.assigned || left.label == right.label)
    })
}

fn build_regions_and_boundaries(
    mesh: &Mesh,
    topology: &BuiltTopology,
    face_regions: &[Option<u32>],
    seed_labels: &[Option<u32>],
    region_count: usize,
    reference: bool,
) -> SegmentationResult<(Vec<FaceRegion>, Vec<RegionBoundary>)> {
    let mut counts = fallible_filled("region triangle counts", region_count, 0_usize)?;
    for region in face_regions.iter().flatten() {
        counts[*region as usize] =
            counts[*region as usize]
                .checked_add(1)
                .ok_or(SegmentationError::CountOverflow {
                    resource: "region triangle counts",
                })?;
    }
    let mut regions = fallible_vec("face regions", region_count)?;
    for (region, count) in counts.into_iter().enumerate() {
        regions.push(FaceRegion {
            region: checked_u32("segmentation regions", region)?,
            seed_label: None,
            source_triangles: fallible_vec("region source triangles", count)?,
            source_materials: fallible_vec("region source materials", count)?,
            boundary_edges: Vec::new(),
        });
    }
    for triangle in 0..mesh.triangle_count() {
        let Some(region) = face_regions[triangle] else {
            continue;
        };
        let target = &mut regions[region as usize];
        target
            .source_triangles
            .push(checked_u32("source triangles", triangle)?);
        if target.seed_label.is_none() {
            target.seed_label = seed_labels[triangle];
        }
        if let Some(materials) = mesh.triangle_materials() {
            target.source_materials.push(materials[triangle]);
        }
    }
    for region in &mut regions {
        region.source_materials.sort_unstable();
        region.source_materials.dedup();
    }

    let mut boundaries = fallible_vec("region boundaries", topology.edges.len())?;
    for (edge_index, edge) in topology.edges.iter().enumerate() {
        let incident_slice = &topology.incidents[edge.incident_range.clone()];
        // A traversable edge whose incidents all carry one assignment (the
        // same region, or all unassigned) is interior: it has at most one
        // adjacent region and no assigned/unassigned mix, so the code below
        // would build its two lists and drop them. Most edges of a mesh are
        // of this kind; skip them without touching the allocator.
        if !reference
            && edge.traversable
            && let Some(first) = incident_slice.first()
        {
            let assignment = face_regions[first.source_triangle as usize];
            if incident_slice
                .iter()
                .all(|incident| face_regions[incident.source_triangle as usize] == assignment)
            {
                continue;
            }
        }
        let mut adjacent_regions = fallible_vec("boundary adjacent regions", incident_slice.len())?;
        let mut source_triangles = fallible_vec("boundary source triangles", incident_slice.len())?;
        let mut has_unassigned = false;
        for incident in incident_slice {
            source_triangles.push(incident.source_triangle);
            match face_regions[incident.source_triangle as usize] {
                Some(region) => adjacent_regions.push(region),
                None => has_unassigned = true,
            }
        }
        source_triangles.sort_unstable();
        source_triangles.dedup();
        adjacent_regions.sort_unstable();
        adjacent_regions.dedup();
        let partition_boundary = edge.traversable
            && (adjacent_regions.len() > 1 || (has_unassigned && !adjacent_regions.is_empty()));
        if !edge.traversable || partition_boundary {
            boundaries.push(RegionBoundary {
                segmentation_edge: checked_u32("segmentation edges", edge_index)?,
                source_vertices: edge.source_vertices,
                source_triangles,
                adjacent_regions,
                partition_boundary,
            });
        }
    }
    Ok((regions, boundaries))
}

#[cfg(test)]
fn sort_unique_pair(values: &mut [u32; 2], count: usize) -> usize {
    if count == 2 {
        if values[0] > values[1] {
            values.swap(0, 1);
        }
        if values[0] == values[1] {
            return 1;
        }
    }
    count
}

#[cfg(test)]
fn incidents_share_region(
    incidents: &[SegmentationEdgeIncident],
    face_regions: &[Option<u32>],
) -> bool {
    incidents.first().is_none_or(|first| {
        let region = face_regions[first.source_triangle as usize];
        incidents
            .iter()
            .all(|incident| face_regions[incident.source_triangle as usize] == region)
    })
}

// Frozen original materialization path for complete-output differential tests.
// It is never called by timed production code or the manual internal benchmark.
#[cfg(test)]
fn original_boundary_materialization(
    topology: &BuiltTopology,
    face_regions: &[Option<u32>],
) -> SegmentationResult<Vec<RegionBoundary>> {
    let mut boundaries = fallible_vec("region boundaries", topology.edges.len())?;
    for (edge_index, edge) in topology.edges.iter().enumerate() {
        let incident_slice = &topology.incidents[edge.incident_range.clone()];
        let mut adjacent_regions = fallible_vec("boundary adjacent regions", incident_slice.len())?;
        let mut source_triangles = fallible_vec("boundary source triangles", incident_slice.len())?;
        let mut has_unassigned = false;
        for incident in incident_slice {
            source_triangles.push(incident.source_triangle);
            match face_regions[incident.source_triangle as usize] {
                Some(region) => adjacent_regions.push(region),
                None => has_unassigned = true,
            }
        }
        source_triangles.sort_unstable();
        source_triangles.dedup();
        adjacent_regions.sort_unstable();
        adjacent_regions.dedup();
        let partition_boundary = edge.traversable
            && (adjacent_regions.len() > 1 || (has_unassigned && !adjacent_regions.is_empty()));
        if !edge.traversable || partition_boundary {
            boundaries.push(RegionBoundary {
                segmentation_edge: checked_u32("segmentation edges", edge_index)?,
                source_vertices: edge.source_vertices,
                source_triangles,
                adjacent_regions,
                partition_boundary,
            });
        }
    }
    Ok(boundaries)
}

fn attach_region_boundaries(
    regions: &mut [FaceRegion],
    boundaries: &[RegionBoundary],
) -> SegmentationResult<()> {
    let total_links = boundaries.iter().try_fold(0_usize, |count, boundary| {
        count
            .checked_add(boundary.adjacent_regions.len())
            .ok_or(SegmentationError::CountOverflow {
                resource: "region boundary links",
            })
    })?;
    for boundary in boundaries {
        for &region in &boundary.adjacent_regions {
            let target = &mut regions[region as usize].boundary_edges;
            if target.len() == target.capacity() {
                target
                    .try_reserve(1)
                    .map_err(|_| SegmentationError::AllocationFailed {
                        resource: "region boundary links",
                        count: total_links,
                        element_size: size_of::<u32>(),
                    })?;
            }
            target.push(boundary.segmentation_edge);
        }
    }
    for region in regions {
        region.boundary_edges.sort_unstable();
        region.boundary_edges.dedup();
    }
    Ok(())
}

fn build_junctions(
    vertex_count: usize,
    boundaries: &[RegionBoundary],
) -> SegmentationResult<Vec<SegmentationJunction>> {
    let mut per_vertex: Vec<Vec<u32>> = fallible_vec("boundary vertex adjacency", vertex_count)?;
    per_vertex.resize_with(vertex_count, Vec::new);
    for (boundary_index, boundary) in boundaries.iter().enumerate() {
        let id = checked_u32("region boundaries", boundary_index)?;
        for &vertex in &boundary.source_vertices {
            fallible_push(
                &mut per_vertex[vertex as usize],
                id,
                "boundary vertex adjacency entries",
            )?;
        }
    }
    let mut junctions = fallible_vec("segmentation junctions", vertex_count)?;
    for (vertex, boundary_edges) in per_vertex.iter().enumerate() {
        if boundary_edges.is_empty() {
            continue;
        }
        let adjacent_count = boundary_edges
            .iter()
            .try_fold(0_usize, |count, &boundary| {
                count
                    .checked_add(boundaries[boundary as usize].adjacent_regions.len())
                    .ok_or(SegmentationError::CountOverflow {
                        resource: "junction adjacent regions",
                    })
            })?;
        let mut adjacent_regions = fallible_vec("junction adjacent regions", adjacent_count)?;
        for &boundary in boundary_edges {
            adjacent_regions.extend_from_slice(&boundaries[boundary as usize].adjacent_regions);
        }
        adjacent_regions.sort_unstable();
        adjacent_regions.dedup();
        if boundary_edges.len() != 2 || adjacent_regions.len() >= 3 {
            junctions.push(SegmentationJunction {
                source_vertex: checked_u32("source vertices", vertex)?,
                boundary_edges: fallible_clone("junction boundary edges", boundary_edges)?,
                adjacent_regions,
            });
        }
    }
    Ok(junctions)
}

// ---------------------------------------------------------------------------
// Label-only segmentation on prepared edge incidence
// ---------------------------------------------------------------------------

/// Half-width, in cosine units, of the band around `cos(limit)` in which an
/// angle decision is taken by the reference comparison `acos(dot) > limit`.
/// Outside the band the comparison of the cosines decides, and it decides the
/// same way: `acos` falls with slope at least 1 in magnitude, so a cosine more
/// than this margin away from `cos(limit)` puts the angle more than `1e-9 -
/// 3e-16` rad on that side of `limit`, far beyond the rounding of `cos` and
/// `acos` (below 1e-15 rad each).
const ANGLE_DECISION_MARGIN: f64 = 1.0e-9;

/// Half-width of the band around `cos(limit)` in which the dihedral decision
/// of the prepared partition recomputes both unit normals in `f64` and takes
/// the [`angle_exceeds`] decision on them. Outside the band the dot product of
/// the stored `f32` roundings decides. Rounding a unit vector to `f32` moves
/// it by at most `2^-24` of its length, so that dot product is within
/// `2 * 2^-24 + 2^-48 + 1e-15 < 1.3e-7` of the `f64` one; a stored dot product
/// more than this margin from `cos(limit)` puts the `f64` dot product more
/// than [`ANGLE_DECISION_MARGIN`] from it, on the same side.
const COMPACT_NORMAL_MARGIN: f64 = 1.0e-6;

/// The region partition of a segmentation, without the edge, boundary and
/// junction report: what [`MeshSegmentation::faces`] says about regions and
/// seed labels, plus the region count.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentationPartition {
    /// Region per source triangle ([`Self::UNASSIGNED`] when unassigned).
    pub face_regions: Vec<u32>,
    /// Seeded calls: index into [`Self::seed_label_values`] per source
    /// triangle ([`Self::UNASSIGNED`] when unassigned). Empty for unseeded
    /// calls, whose labels are all `None`.
    pub seed_label_indices: Vec<u32>,
    /// The distinct seed labels in ascending order.
    pub seed_label_values: Vec<u32>,
    pub region_count: usize,
}

impl SegmentationPartition {
    pub const UNASSIGNED: u32 = u32::MAX;

    /// The partition of a complete segmentation (`seeded` keeps the seed labels).
    pub fn from_segmentation(segmentation: &MeshSegmentation, seeded: bool) -> Self {
        Self::from_assignment(
            segmentation.faces.iter().map(|face| face.region),
            segmentation.faces.iter().map(|face| face.seed_label),
            seeded,
            segmentation.diagnostics.region_count,
        )
    }

    fn from_assignment(
        regions: impl Iterator<Item = Option<u32>>,
        labels: impl Iterator<Item = Option<u32>> + Clone,
        seeded: bool,
        region_count: usize,
    ) -> Self {
        let mut seed_label_values = Vec::new();
        let mut seed_label_indices = Vec::new();
        if seeded {
            seed_label_values = labels.clone().flatten().collect();
            seed_label_values.sort_unstable();
            seed_label_values.dedup();
            seed_label_indices = labels
                .map(|label| match label {
                    Some(label) => seed_label_values.binary_search(&label).expect("label") as u32,
                    None => Self::UNASSIGNED,
                })
                .collect();
        }
        Self {
            face_regions: regions
                .map(|region| region.unwrap_or(Self::UNASSIGNED))
                .collect(),
            seed_label_indices,
            seed_label_values,
            region_count,
        }
    }

    pub fn region(&self, triangle: usize) -> Option<u32> {
        let region = self.face_regions[triangle];
        (region != Self::UNASSIGNED).then_some(region)
    }

    pub fn seed_label(&self, triangle: usize) -> Option<u32> {
        let index = *self.seed_label_indices.get(triangle)?;
        (index != Self::UNASSIGNED).then(|| self.seed_label_values[index as usize])
    }

    pub fn assigned_triangles(&self) -> usize {
        self.face_regions
            .iter()
            .filter(|&&region| region != Self::UNASSIGNED)
            .count()
    }
}

/// A mesh with its edge incidence resolved once, for repeated label-only
/// segmentation.
///
/// Preparation keeps what depends on the triangle indices alone: for every
/// triangle side, the triangle across an edge that has exactly two incidences
/// in opposite directions, neither on a duplicate triangle. Every call then
/// recomputes the face frames and the per-edge criteria from the current
/// options and signals, and labels the regions. The result equals
/// [`SegmentationPartition::from_segmentation`] of [`segment_mesh`] or
/// [`segment_mesh_from_seeds`] on the same mesh, signals, seeds and options,
/// and the same errors are returned.
#[derive(Clone, Debug)]
pub struct PreparedMeshSegmentation {
    mesh: Mesh,
    pair_neighbors: Vec<[u32; 3]>,
}

impl PreparedMeshSegmentation {
    pub fn new(mesh: &Mesh, limits: SegmentationLimits) -> SegmentationResult<Self> {
        let options = SegmentationOptions {
            criteria: SegmentationCriteria::connected_components(),
            limits,
            ..SegmentationOptions::default()
        };
        validate_inputs(mesh, FaceSegmentationSignals::default(), &[], options)?;
        let triangle_count = mesh.triangle_count();
        let parallel = use_parallel(options, triangle_count);
        let event_count = triangle_count
            .checked_mul(3)
            .ok_or(SegmentationError::CountOverflow {
                resource: "triangle edge incidences",
            })?;
        let mut duplicate = fallible_filled("duplicate triangle flags", triangle_count, false)?;
        {
            let mut face_keys = fallible_vec("duplicate face keys", triangle_count)?;
            for (triangle, &indices) in mesh.triangles().iter().enumerate() {
                let mut key = indices;
                key.sort_unstable();
                face_keys.push((FaceKey(key), triangle));
            }
            sort_distinct(&mut face_keys, parallel);
            mark_duplicates(&face_keys, &mut duplicate);
        }
        let mut events = fallible_vec("triangle edge incidences", event_count)?;
        for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let source_triangle = checked_u32("source triangles", triangle)?;
            for (local_edge, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                events.push(EdgeEvent {
                    key: EdgeKey(if from <= to { [from, to] } else { [to, from] }),
                    from,
                    triangle: source_triangle,
                    local_edge: local_edge as u8,
                });
            }
        }
        sort_distinct(&mut events, parallel);
        let mut pair_neighbors =
            fallible_filled("prepared face adjacency", triangle_count, [NO_NEIGHBOR; 3])?;
        let mut start = 0;
        while start < events.len() {
            let key = events[start].key;
            let mut end = start + 1;
            while end < events.len() && events[end].key == key {
                end += 1;
            }
            if end - start == 2 {
                let a = events[start];
                let b = events[start + 1];
                let opposing = (a.from == a.key.0[0]) != (b.from == b.key.0[0]);
                if opposing && !duplicate[a.triangle as usize] && !duplicate[b.triangle as usize] {
                    pair_neighbors[a.triangle as usize][a.local_edge as usize] = b.triangle;
                    pair_neighbors[b.triangle as usize][b.local_edge as usize] = a.triangle;
                }
            }
            start = end;
        }
        Ok(Self {
            mesh: mesh.clone(),
            pair_neighbors,
        })
    }

    /// The prepared mesh.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// The same preparation over `mesh`, which has the prepared mesh's
    /// triangles (the edge incidence depends on them alone) and new positions
    /// or attributes.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn replace_mesh(&mut self, mesh: Mesh) {
        debug_assert_eq!(mesh.triangles(), self.mesh.triangles());
        self.mesh = mesh;
    }

    /// The partition of [`segment_mesh`].
    pub fn partition(
        &self,
        signals: FaceSegmentationSignals<'_>,
        options: SegmentationOptions,
    ) -> SegmentationResult<SegmentationPartition> {
        self.partition_impl(signals, &[], options, None)
    }

    /// The partition of [`segment_mesh_from_seeds`].
    pub fn partition_from_seeds(
        &self,
        signals: FaceSegmentationSignals<'_>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> SegmentationResult<SegmentationPartition> {
        self.partition_impl(signals, seeds, options, None)
    }

    /// Phase timings of one [`Self::partition`] or
    /// [`Self::partition_from_seeds`] call, in milliseconds.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn partition_phase_times(
        &self,
        signals: FaceSegmentationSignals<'_>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> SegmentationResult<Vec<(&'static str, f64)>> {
        let mut clock = PhaseClock {
            last: std::time::Instant::now(),
            phases: Vec::new(),
        };
        let partition = self.partition_impl(signals, seeds, options, Some(&mut clock))?;
        drop(partition);
        clock.mark("drop result");
        Ok(clock.phases)
    }

    fn partition_impl(
        &self,
        signals: FaceSegmentationSignals<'_>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
        mut clock: Option<&mut PhaseClock>,
    ) -> SegmentationResult<SegmentationPartition> {
        let mesh = &self.mesh;
        validate_inputs(mesh, signals, seeds, options)?;
        mark(&mut clock, "validate");
        let reject = SegmentationInputPolicy::Reject;
        if options.boundary_policy == reject
            || options.non_manifold_policy == reject
            || options.orientation_conflict_policy == reject
            || options.duplicate_policy == reject
            || options.degenerate_policy == reject
            || options.disconnected_policy == DisconnectedInputPolicy::Reject
        {
            // A rejecting policy needs the diagnostics of the complete path.
            let complete = segment_impl(mesh, signals, seeds, options, false, None)?;
            return Ok(SegmentationPartition::from_segmentation(
                &complete,
                !seeds.is_empty(),
            ));
        }
        let criteria = options.criteria;
        let parallel = use_parallel(options, mesh.triangle_count());
        let want_shading = criteria.max_shading_normal_angle_radians.is_some();
        // The parallel unseeded partition computes the normals per block.
        let fused = cfg!(any(not(target_arch = "wasm32"), feature = "wasm-threads"))
            && parallel
            && seeds.is_empty()
            && mesh.triangle_count() > 0;
        let geometric = if fused {
            Vec::new()
        } else {
            compact_unit_normals(mesh, parallel)?
        };
        let shading = if want_shading {
            unit_normals(mesh, parallel, true)?
        } else {
            Vec::new()
        };
        mark(&mut clock, "unit normals");
        let pairs = PairCriteria {
            mesh,
            geometric: &geometric,
            shading_normals: &shading,
            dihedral: criteria
                .max_dihedral_angle_radians
                .map(|limit| (limit, limit.cos())),
            materials: if criteria.preserve_material_boundaries {
                mesh.triangle_materials()
            } else {
                None
            },
            feature_labels: if criteria.preserve_feature_boundaries {
                signals.feature_labels
            } else {
                None
            },
            shading: criteria
                .max_shading_normal_angle_radians
                .map(|limit| (limit, limit.cos())),
            curvature: criteria.max_curvature_difference.zip(signals.curvature),
        };
        if seeds.is_empty() {
            self.unseeded_partition(&pairs, parallel, options.limits, &mut clock)
        } else {
            self.seeded_partition(&pairs, parallel, seeds, options)
        }
    }

    /// Union-find over the traversable pairs. A set's root is its lowest
    /// triangle, and regions are numbered by ascending root: the numbering of
    /// the depth-first labelling in [`assign_connected_regions`], which opens
    /// a region at the lowest unvisited triangle.
    fn unseeded_partition(
        &self,
        pairs: &PairCriteria<'_>,
        parallel: bool,
        limits: SegmentationLimits,
        clock: &mut Option<&mut PhaseClock>,
    ) -> SegmentationResult<SegmentationPartition> {
        let count = self.pair_neighbors.len();
        // Every block sets its own parents to themselves before uniting.
        let mut parent: Vec<u32> = fallible_filled("region union-find parents", count, 0)?;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if parallel && count > 0 {
            // Each task owns a contiguous block of triangles and unites the
            // pairs inside it; pairs that leave the block are united below.
            // Each task computes the normals of its block and unites the
            // pairs inside it; the pairs that leave the block are tested
            // and united afterwards, with every block's normals at hand.
            let block = parallel_block(count);
            let vertices = self.mesh.vertices();
            let triangles = self.mesh.triangles();
            let blocks: Vec<(Vec<[f32; 3]>, Vec<[u32; 2]>)> = parent
                .par_chunks_mut(block)
                .enumerate()
                .map(|(index, local)| {
                    let base = index * block;
                    let mut normals = fallible_vec("face unit normals", local.len())?;
                    normals.extend(
                        triangles[base..base + local.len()]
                            .iter()
                            .map(|&triangle| compact_normal(vertices, triangle)),
                    );
                    let crossing = unite_block(
                        base,
                        local,
                        &self.pair_neighbors,
                        &|a, b| pairs.traversable_with(a, b, normals[a - base], normals[b - base]),
                        true,
                    );
                    Ok((normals, crossing))
                })
                .collect::<SegmentationResult<_>>()?;
            let normal = |face: usize| blocks[face / block].0[face % block];
            for (_, crossing) in &blocks {
                for &[low, high] in crossing {
                    let (low, high) = (low as usize, high as usize);
                    if pairs.traversable_with(low, high, normal(low), normal(high)) {
                        unite(&mut parent, 0, low, high);
                    }
                }
            }
            drop(blocks);
            mark(clock, "normals and union-find");
            let face_regions = number_roots_parallel(&mut parent, block, limits)?;
            mark(clock, "region numbering");
            return Ok(face_regions);
        }
        let _ = parallel;
        let crossing = unite_block(
            0,
            &mut parent,
            &self.pair_neighbors,
            &|a, b| pairs.traversable(a, b),
            false,
        );
        debug_assert!(crossing.is_empty());
        mark(clock, "union-find");
        let partition = number_roots_sequential(&mut parent, limits)?;
        mark(clock, "region numbering");
        Ok(partition)
    }

    fn seeded_partition(
        &self,
        pairs: &PairCriteria<'_>,
        parallel: bool,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> SegmentationResult<SegmentationPartition> {
        let count = self.pair_neighbors.len();
        let mut neighbors =
            fallible_filled("segmentation face adjacency", count, [NO_NEIGHBOR; 3])?;
        let fill = |(face, sides): (usize, &mut [u32; 3])| {
            for (side, &other) in self.pair_neighbors[face].iter().enumerate() {
                if other != NO_NEIGHBOR && pairs.traversable(face, other as usize) {
                    sides[side] = other;
                }
            }
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if parallel {
            neighbors.par_iter_mut().enumerate().for_each(fill);
        } else {
            neighbors.iter_mut().enumerate().for_each(fill);
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        {
            let _ = parallel;
            neighbors.iter_mut().enumerate().for_each(fill);
        }
        let growth = grow_from_seeds(count, &neighbors, seeds)?;
        let assigned = assign_connected_regions(
            &neighbors,
            Some(&growth),
            options.unseeded_face_policy,
            options.limits,
        )?;
        Ok(SegmentationPartition::from_assignment(
            assigned.face_regions.iter().copied(),
            assigned.seed_labels.iter().copied(),
            true,
            assigned.region_count,
        ))
    }
}

/// The per-call part of [`classify_edge_group`] for a prepared pair: whether
/// the edge between two triangles that pass the index-only topology tests is
/// traversable under the criteria.
struct PairCriteria<'a> {
    mesh: &'a Mesh,
    /// Unit geometric normal per triangle, rounded to `f32`; NaN for a
    /// degenerate triangle.
    geometric: &'a [[f32; 3]],
    /// Unit averaged vertex normal per triangle (NaN when it has none);
    /// empty unless the shading criterion is on.
    shading_normals: &'a [DVec3],
    /// `(limit, cos(limit))`.
    dihedral: Option<(f64, f64)>,
    materials: Option<&'a [u32]>,
    feature_labels: Option<&'a [u32]>,
    shading: Option<(f64, f64)>,
    curvature: Option<(f64, &'a [f64])>,
}

impl PairCriteria<'_> {
    #[inline]
    fn traversable(&self, a: usize, b: usize) -> bool {
        self.traversable_with(a, b, self.geometric[a], self.geometric[b])
    }

    /// [`Self::traversable`] with the stored normals of `a` and `b` given.
    #[inline]
    fn traversable_with(&self, a: usize, b: usize, left: [f32; 3], right: [f32; 3]) -> bool {
        // Degenerate involvement.
        if left[0].is_nan() || right[0].is_nan() {
            return false;
        }
        if let Some((limit, cosine)) = self.dihedral
            && self.dihedral_exceeds(a, b, left, right, limit, cosine)
        {
            return false;
        }
        if self.materials.is_some_and(|values| values[a] != values[b]) {
            return false;
        }
        if self.feature_labels.is_some_and(|values| values[a] != values[b]) {
            return false;
        }
        if let Some((limit, cosine)) = self.shading {
            let (left, right) = (self.shading_normals[a], self.shading_normals[b]);
            // A missing shading normal is a barrier of its own.
            if left.x.is_nan() || right.x.is_nan() || angle_exceeds(left, right, limit, cosine) {
                return false;
            }
        }
        if let Some((limit, values)) = self.curvature
            && (values[a] - values[b]).abs() > limit
        {
            return false;
        }
        true
    }

    /// The dihedral barrier test of [`classify_edge_group`] for two
    /// non-degenerate triangles, from the stored normals when their dot
    /// product is clear of `cos(limit)` (see [`COMPACT_NORMAL_MARGIN`]).
    #[inline]
    fn dihedral_exceeds(
        &self,
        a: usize,
        b: usize,
        left: [f32; 3],
        right: [f32; 3],
        limit: f64,
        cosine: f64,
    ) -> bool {
        let dot = f64::from(left[0]) * f64::from(right[0])
            + f64::from(left[1]) * f64::from(right[1])
            + f64::from(left[2]) * f64::from(right[2]);
        if dot > cosine + COMPACT_NORMAL_MARGIN {
            return false;
        }
        if dot < cosine - COMPACT_NORMAL_MARGIN {
            return true;
        }
        self.exact_dihedral_exceeds(a, b, limit, cosine)
    }

    #[cold]
    #[inline(never)]
    fn exact_dihedral_exceeds(&self, a: usize, b: usize, limit: f64, cosine: f64) -> bool {
        let triangles = self.mesh.triangles();
        let normal = |face: usize| face_frame(self.mesh, triangles[face], false).geometric_normal;
        match (normal(a), normal(b)) {
            (Some(left), Some(right)) => angle_exceeds(left, right, limit, cosine),
            // Unreachable: the stored normals of both triangles are finite.
            _ => true,
        }
    }
}

/// The unit geometric normal of every triangle, exactly as [`face_frame`]
/// computes it, rounded to `f32`, with NaN in place of `None`.
fn compact_unit_normals(mesh: &Mesh, parallel: bool) -> SegmentationResult<Vec<[f32; 3]>> {
    let count = mesh.triangle_count();
    let mut normals = fallible_vec("face unit normals", count)?;
    let vertices = mesh.vertices();
    let compute = |&triangle: &[u32; 3]| compact_normal(vertices, triangle);
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        mesh.triangles()
            .par_iter()
            .map(compute)
            .collect_into_vec(&mut normals);
        return Ok(normals);
    }
    let _ = parallel;
    normals.extend(mesh.triangles().iter().map(compute));
    Ok(normals)
}

/// One triangle's unit geometric normal as [`face_frame`] computes it,
/// rounded to `f32`, or NaN when it has none.
#[inline]
fn compact_normal(vertices: &[[f32; 3]], triangle: [u32; 3]) -> [f32; 3] {
    match face_frame_from(vertices, None, triangle, false).geometric_normal {
        Some(normal) => normal.to_array().map(|value| value as f32),
        None => [f32::NAN; 3],
    }
}

/// The region numbering of a union-find forest whose parents never exceed
/// their child: one ascending pass resolves every triangle to its root and
/// numbers the roots in order.
fn number_roots_sequential(
    parent: &mut [u32],
    limits: SegmentationLimits,
) -> SegmentationResult<SegmentationPartition> {
    let count = parent.len();
    let mut face_regions: Vec<u32> = fallible_vec("per-face region labels", count)?;
    let mut region_count = 0_usize;
    for face in 0..count {
        let up = parent[face] as usize;
        if up == face {
            check_limit("segmentation regions", region_count + 1, limits.max_regions)?;
            face_regions.push(checked_u32("segmentation regions", region_count)?);
            region_count += 1;
        } else {
            let root = parent[up] as usize;
            parent[face] = root as u32;
            face_regions.push(face_regions[root]);
        }
    }
    Ok(SegmentationPartition {
        face_regions,
        seed_label_indices: Vec::new(),
        seed_label_values: Vec::new(),
        region_count,
    })
}

/// The parallel region numbering of the unseeded partition: every triangle's
/// root (parents never exceed their child; a root is its own parent), the
/// roots numbered in ascending order, as the sequential ascending pass does.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn number_roots_parallel(
    parent: &mut [u32],
    block: usize,
    limits: SegmentationLimits,
) -> SegmentationResult<SegmentationPartition> {
    let count = parent.len();
    if count < PARALLEL_NUMBERING_THRESHOLD {
        return number_roots_sequential(parent, limits);
    }
    let mut face_regions: Vec<u32> = fallible_vec("per-face region labels", count)?;
    {
        let parent: &[u32] = parent;
        (0..count)
            .into_par_iter()
            .map(|face| {
                let mut node = face;
                loop {
                    let up = parent[node] as usize;
                    if up == node {
                        return node as u32;
                    }
                    node = up;
                }
            })
            .collect_into_vec(&mut face_regions);
    }
    let mut offsets: Vec<usize> = face_regions
        .par_chunks(block)
        .enumerate()
        .map(|(index, roots)| {
            let base = index * block;
            roots
                .iter()
                .enumerate()
                .filter(|&(offset, &root)| root as usize == base + offset)
                .count()
        })
        .collect();
    let mut region_count = 0_usize;
    for offset in &mut offsets {
        let roots = *offset;
        *offset = region_count;
        region_count += roots;
    }
    // The sequential pass fails on the first region beyond the limit.
    if region_count > limits.max_regions {
        check_limit(
            "segmentation regions",
            limits.max_regions + 1,
            limits.max_regions,
        )?;
    }
    // Each root's parent becomes its region number.
    parent
        .par_chunks_mut(block)
        .zip(face_regions.par_chunks(block))
        .zip(offsets.par_iter())
        .enumerate()
        .for_each(|(index, ((parents, roots), &first))| {
            let base = index * block;
            let mut next = first as u32;
            for (offset, (parent, &root)) in parents.iter_mut().zip(roots).enumerate() {
                if root as usize == base + offset {
                    *parent = next;
                    next = next.wrapping_add(1);
                }
            }
        });
    {
        let parent: &[u32] = parent;
        face_regions
            .par_iter_mut()
            .for_each(|region| *region = parent[*region as usize]);
    }
    Ok(SegmentationPartition {
        face_regions,
        seed_label_indices: Vec::new(),
        seed_label_values: Vec::new(),
        region_count,
    })
}

/// The geometric (`shading == false`) or shading unit normal of every
/// triangle, exactly as [`face_frame`] computes it, with NaN in place of
/// `None`. A unit normal has no NaN component, so the marker is unambiguous.
fn unit_normals(mesh: &Mesh, parallel: bool, shading: bool) -> SegmentationResult<Vec<DVec3>> {
    let count = mesh.triangle_count();
    let mut normals = fallible_vec("face unit normals", count)?;
    let compute = |&triangle: &[u32; 3]| {
        let frame = face_frame(mesh, triangle, shading);
        let normal = if shading {
            frame.shading_normal
        } else {
            frame.geometric_normal
        };
        normal.unwrap_or(DVec3::NAN)
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        mesh.triangles()
            .par_iter()
            .map(compute)
            .collect_into_vec(&mut normals);
        return Ok(normals);
    }
    let _ = parallel;
    normals.extend(mesh.triangles().iter().map(compute));
    Ok(normals)
}

/// `normal_angle(left, right) > limit`, without the `acos` when the cosine is
/// clear of `cos(limit)` (see [`ANGLE_DECISION_MARGIN`]).
#[inline]
fn angle_exceeds(left: DVec3, right: DVec3, limit: f64, limit_cosine: f64) -> bool {
    let cosine = left.dot(right).clamp(-1.0, 1.0);
    if cosine > limit_cosine + ANGLE_DECISION_MARGIN {
        return false;
    }
    if cosine < limit_cosine - ANGLE_DECISION_MARGIN {
        return true;
    }
    cosine.acos() > limit
}

/// Unites, inside `parent[base..base + local.len()]`, every traversable pair
/// whose lower triangle is in the block; returns the pairs whose higher
/// triangle lies beyond it, as `[lower, higher]`.
fn unite_block<F: Fn(usize, usize) -> bool>(
    base: usize,
    local: &mut [u32],
    pair_neighbors: &[[u32; 3]],
    traversable: &F,
    defer_crossing_test: bool,
) -> Vec<[u32; 2]> {
    let end = base + local.len();
    for (offset, parent) in local.iter_mut().enumerate() {
        *parent = (base + offset) as u32;
    }
    let mut crossing = Vec::new();
    for face in base..end {
        for &other in &pair_neighbors[face] {
            let higher = other as usize;
            // Each pair once, from its lower triangle.
            if other == NO_NEIGHBOR || higher <= face {
                continue;
            }
            if higher < end {
                if traversable(face, higher) {
                    unite(local, base, face, higher);
                }
            } else if defer_crossing_test || traversable(face, higher) {
                crossing.push([face as u32, other]);
            }
        }
    }
    crossing
}

/// The block length of the parallel union-find.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn parallel_block(count: usize) -> usize {
    count
        .div_ceil(rayon::current_num_threads().max(1) * 4)
        .max(PARALLEL_FACE_THRESHOLD)
}

/// Union-find over the pairs of the symmetric adjacency `neighbors` that
/// `traversable` accepts. Each task owns a contiguous block of `parent` and
/// unites the pairs inside it; the pairs that leave a block are united
/// afterwards. Afterwards parents never exceed their child and every set's
/// root is its lowest triangle.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn unite_blocks_parallel<F: Fn(usize, usize) -> bool + Sync>(
    parent: &mut [u32],
    block: usize,
    neighbors: &[[u32; 3]],
    traversable: &F,
) {
    let crossing: Vec<Vec<[u32; 2]>> = parent
        .par_chunks_mut(block)
        .enumerate()
        .map(|(index, local)| unite_block(index * block, local, neighbors, traversable, false))
        .collect();
    for list in &crossing {
        for &[low, high] in list {
            unite(parent, 0, low as usize, high as usize);
        }
    }
}

/// [`count_components`] by the parallel union-find: the number of roots.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn count_components_parallel(neighbors: &[[u32; 3]]) -> SegmentationResult<usize> {
    let count = neighbors.len();
    let mut parent: Vec<u32> = fallible_filled("topology component parents", count, 0)?;
    unite_blocks_parallel(&mut parent, parallel_block(count), neighbors, &|_, _| true);
    Ok(parent
        .par_iter()
        .enumerate()
        .filter(|&(face, &up)| up as usize == face)
        .count())
}

/// [`assign_connected_regions`] without seeds, by the parallel union-find:
/// a region's lowest triangle is its root, and regions are numbered by
/// ascending root, as the depth-first labelling opens them.
fn assign_unseeded_parallel(
    neighbors: &[[u32; 3]],
    limits: SegmentationLimits,
) -> SegmentationResult<AssignedRegions> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        let count = neighbors.len();
        let mut regions = fallible_vec("per-face region labels", count)?;
        let seed_labels = fallible_filled("per-face seed labels", count, None)?;
        let mut parent: Vec<u32> = fallible_filled("region union-find parents", count, 0)?;
        let block = parallel_block(count);
        if count > 0 {
            unite_blocks_parallel(&mut parent, block, neighbors, &|_, _| true);
        }
        let partition = number_roots_parallel(&mut parent, block, limits)?;
        drop(parent);
        partition
            .face_regions
            .par_iter()
            .map(|&region| Some(region))
            .collect_into_vec(&mut regions);
        Ok(AssignedRegions {
            face_regions: regions,
            seed_labels,
            region_count: partition.region_count,
        })
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    {
        assign_connected_regions(neighbors, None, UnseededFacePolicy::default(), limits)
    }
}

/// Union by lowest root with path halving on `parent`, whose element `i`
/// holds the parent of triangle `base + i`.
#[inline]
fn unite(parent: &mut [u32], base: usize, a: usize, b: usize) {
    let a = find_root(parent, base, a);
    let b = find_root(parent, base, b);
    if a != b {
        let (low, high) = if a < b { (a, b) } else { (b, a) };
        parent[high - base] = low as u32;
    }
}

#[inline]
fn find_root(parent: &mut [u32], base: usize, mut face: usize) -> usize {
    loop {
        let up = parent[face - base] as usize;
        if up == face {
            return face;
        }
        let above = parent[up - base];
        parent[face - base] = above;
        face = above as usize;
    }
}

#[cfg(test)]
mod interior_boundary_tests {
    use super::*;

    #[test]
    fn region_material_provenance_matches_original_with_and_without_channels() {
        for empty in [false, true] {
            let vertices = if empty {
                vec![]
            } else {
                vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [3.0, 1.0, 0.0],
                    [1.0, 1.0, 0.0],
                ]
            };
            let triangles = if empty {
                vec![]
            } else {
                vec![[0, 1, 2], [1, 6, 2], [3, 4, 5]]
            };
            for materials in [
                None,
                Some(vec![0; triangles.len()]),
                Some(if empty { vec![] } else { vec![9, 7, 9] }),
                Some(vec![7; triangles.len()]),
            ] {
                let constructed = Mesh::new_with_attributes(
                    vertices.clone(),
                    triangles.clone(),
                    crate::MeshAttributes::default(),
                    materials.clone(),
                );
                if empty {
                    assert_eq!(format!("{:?}", constructed.unwrap_err()), "EmptyVertices");
                    continue;
                }
                let source = constructed.unwrap();
                for preserve in [false, true] {
                    let options = SegmentationOptions {
                        criteria: SegmentationCriteria {
                            preserve_material_boundaries: preserve,
                            ..SegmentationCriteria::connected_components()
                        },
                        ..SegmentationOptions::default()
                    };
                    let frames = build_face_frames(&source, options).unwrap();
                    let topology = build_topology(
                        &source,
                        FaceSegmentationSignals::default(),
                        options,
                        &frames,
                        false,
                        &mut None,
                    )
                    .unwrap();
                    for partial in [false, true] {
                        let assignments = if empty {
                            vec![]
                        } else if partial {
                            vec![Some(0), Some(0), None]
                        } else {
                            vec![Some(0), Some(0), Some(1)]
                        };
                        let labels = vec![Some(17); triangles.len()];
                        let count = if empty {
                            0
                        } else if partial {
                            1
                        } else {
                            2
                        };
                        let (actual, _) = build_regions_and_boundaries(
                            &source,
                            &topology,
                            &assignments,
                            &labels,
                            count,
                            false,
                        )
                        .unwrap();
                        for (index, region) in actual.iter().enumerate() {
                            let faces: Vec<u32> = assignments
                                .iter()
                                .enumerate()
                                .filter(|(_, r)| **r == Some(index as u32))
                                .map(|(face, _)| face as u32)
                                .collect();
                            let mut old_materials =
                                fallible_vec("region source materials", faces.len()).unwrap();
                            if let Some(channel) = &materials {
                                for face in &faces {
                                    old_materials.push(channel[*face as usize]);
                                }
                            }
                            old_materials.sort_unstable();
                            old_materials.dedup();
                            let expected = FaceRegion {
                                region: index as u32,
                                seed_label: Some(17),
                                source_triangles: faces,
                                source_materials: old_materials,
                                boundary_edges: vec![],
                            };
                            assert_eq!(region, &expected);
                            assert_eq!(
                                region.source_materials.capacity(),
                                expected.source_materials.capacity()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn small_incidence_materialization_matches_original_for_all_bounded_assignments() {
        let source = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap();
        let options = SegmentationOptions {
            criteria: SegmentationCriteria::connected_components(),
            ..SegmentationOptions::default()
        };
        let signals = FaceSegmentationSignals::default();
        let frames = build_face_frames(&source, options).unwrap();
        for count in 0..=2 {
            for a in [None, Some(0), Some(1)] {
                for b in [None, Some(0), Some(1)] {
                    for repeated in [false, true] {
                        for traversable in [false, true] {
                            let mut topology =
                                build_topology(&source, signals, options, &frames, false, &mut None).unwrap();
                            topology.edges.truncate(1);
                            topology.edges[0].traversable = traversable;
                            topology.edges[0].incident_range = 0..count;
                            topology.incidents = (0..count)
                                .map(|i| SegmentationEdgeIncident {
                                    source_triangle: if repeated { 0 } else { i as u32 },
                                    local_edge: i as u8,
                                    follows_canonical_direction: i == 0,
                                })
                                .collect();
                            let regions = [a, b];
                            let (_, actual) = build_regions_and_boundaries(
                                &source,
                                &topology,
                                &regions,
                                &[None, None],
                                2,
                                false,
                            )
                            .unwrap();
                            let expected =
                                original_boundary_materialization(&topology, &regions).unwrap();
                            assert_eq!(actual, expected);
                            for (a, b) in actual.iter().zip(expected.iter()) {
                                assert_eq!(
                                    a.source_triangles.capacity(),
                                    b.source_triangles.capacity()
                                );
                                assert_eq!(
                                    a.adjacent_regions.capacity(),
                                    b.adjacent_regions.capacity()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stack_pair_sort_and_dedup_matches_vec_at_empty_extremes_and_duplicates() {
        for a in [0, 1, u32::MAX] {
            for b in [0, 1, u32::MAX] {
                for count in 0..=2 {
                    let mut pair = [a, b];
                    let mut expected = pair[..count].to_vec();
                    expected.sort_unstable();
                    expected.dedup();
                    let length = sort_unique_pair(&mut pair, count);
                    assert_eq!(pair[..length], expected);
                }
            }
        }
    }

    #[test]
    fn high_valence_barriers_and_repeated_incidents_retain_original_payload() {
        for count in [3, 4, 8, 32] {
            let mut vertices = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
            for i in 0..count {
                vertices.push([0.5, 1.0, i as f32]);
            }
            let mut triangles: Vec<_> = (0..count)
                .map(|i| {
                    if i % 2 == 0 {
                        [0, 1, i + 2]
                    } else {
                        [1, 0, i + 2]
                    }
                })
                .collect();
            triangles.extend([[0, 0, 1], [0, 1, 2]]);
            let source = Mesh::new(vertices, triangles).unwrap();
            let options = SegmentationOptions {
                criteria: SegmentationCriteria::connected_components(),
                ..SegmentationOptions::default()
            };
            let signals = FaceSegmentationSignals::default();
            let actual = segment_mesh(&source, signals, options).unwrap();
            let frames = build_face_frames(&source, options).unwrap();
            let topology = build_topology(&source, signals, options, &frames, false, &mut None).unwrap();
            let regions: Vec<_> = actual.faces.iter().map(|face| face.region).collect();
            let mut expected = actual.clone();
            expected.boundaries = original_boundary_materialization(&topology, &regions).unwrap();
            for region in &mut expected.regions {
                region.boundary_edges.clear();
            }
            attach_region_boundaries(&mut expected.regions, &expected.boundaries).unwrap();
            expected.junctions =
                build_junctions(source.vertex_count(), &expected.boundaries).unwrap();
            assert_eq!(actual, expected);
            let shared = actual
                .edges
                .iter()
                .find(|e| e.source_vertices == [0, 1])
                .unwrap();
            assert!(shared.barrier.non_manifold);
            assert!(!shared.traversable);
        }
    }

    #[test]
    fn distinct_seed_partition_and_disconnected_all_unassigned_patch_match_reference() {
        let source = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 1.0, 0.0],
                [3.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
        )
        .unwrap();
        let options = SegmentationOptions {
            criteria: SegmentationCriteria::connected_components(),
            unseeded_face_policy: UnseededFacePolicy::LeaveUnassigned,
            ..SegmentationOptions::default()
        };
        let signals = FaceSegmentationSignals::default();
        let actual = segment_mesh_from_seeds(
            &source,
            signals,
            &[
                SegmentationSeed {
                    source_triangle: 0,
                    label: 17,
                },
                SegmentationSeed {
                    source_triangle: 1,
                    label: 23,
                },
            ],
            options,
        )
        .unwrap();
        assert_ne!(actual.faces[0].region, actual.faces[1].region);
        assert_eq!(actual.faces[2].region, None);
        assert_eq!(actual.faces[3].region, None);
        assert!(
            actual
                .boundaries
                .iter()
                .any(|b| b.source_vertices == [0, 2] && b.partition_boundary)
        );
        assert!(
            !actual
                .boundaries
                .iter()
                .any(|b| b.source_vertices == [4, 6])
        );
        let frames = build_face_frames(&source, options).unwrap();
        let topology = build_topology(&source, signals, options, &frames, false, &mut None).unwrap();
        let regions: Vec<_> = actual.faces.iter().map(|face| face.region).collect();
        let mut expected = actual.clone();
        expected.boundaries = original_boundary_materialization(&topology, &regions).unwrap();
        for region in &mut expected.regions {
            region.boundary_edges.clear();
        }
        attach_region_boundaries(&mut expected.regions, &expected.boundaries).unwrap();
        expected.junctions = build_junctions(source.vertex_count(), &expected.boundaries).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn complete_payload_matches_original_for_seeded_signaled_and_irregular_inputs() {
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ];
        for triangles in [
            vec![[0, 1, 2], [1, 4, 2]],
            vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            vec![
                [0, 1, 2],
                [1, 0, 3],
                [0, 1, 4],
                [0, 0, 2],
                [0, 1, 2],
                [5, 6, 4],
            ],
        ] {
            let count = triangles.len();
            let source = Mesh::new_with_attributes(
                vertices.clone(),
                triangles,
                crate::MeshAttributes::default(),
                Some((0..count).map(|i| (i % 2) as u32).collect()),
            )
            .unwrap();
            let features: Vec<_> = (0..count).map(|i| (i % 3) as u32).collect();
            let curvature: Vec<_> = (0..count).map(|i| i as f64 * 0.25).collect();
            let signals = FaceSegmentationSignals {
                curvature: Some(&curvature),
                feature_labels: Some(&features),
            };
            for signaled in [false, true] {
                for seeded in [false, true] {
                    for unseeded_face_policy in [
                        UnseededFacePolicy::LeaveUnassigned,
                        UnseededFacePolicy::AutomaticRegions,
                    ] {
                        let options = SegmentationOptions {
                            criteria: if signaled {
                                SegmentationCriteria {
                                    max_curvature_difference: Some(0.1),
                                    preserve_material_boundaries: true,
                                    preserve_feature_boundaries: true,
                                    ..SegmentationCriteria::default()
                                }
                            } else {
                                SegmentationCriteria::connected_components()
                            },
                            unseeded_face_policy,
                            ..SegmentationOptions::default()
                        };
                        let seeds = if seeded {
                            vec![SegmentationSeed {
                                source_triangle: 0,
                                label: 17,
                            }]
                        } else {
                            vec![]
                        };
                        let actual =
                            segment_mesh_from_seeds(&source, signals, &seeds, options).unwrap();
                        let frames = build_face_frames(&source, options).unwrap();
                        let topology = build_topology(&source, signals, options, &frames, false, &mut None).unwrap();
                        let regions: Vec<_> = actual.faces.iter().map(|face| face.region).collect();
                        let mut expected = actual.clone();
                        expected.boundaries =
                            original_boundary_materialization(&topology, &regions).unwrap();
                        for region in &mut expected.regions {
                            region.boundary_edges.clear();
                        }
                        attach_region_boundaries(&mut expected.regions, &expected.boundaries)
                            .unwrap();
                        expected.junctions =
                            build_junctions(source.vertex_count(), &expected.boundaries).unwrap();
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn uniform_assignment_skip_matches_original_decision_exhaustively() {
        for count in 0..=7_usize {
            for mut pattern in 0..3_usize.pow(count as u32) {
                let regions: Vec<_> = (0..count)
                    .map(|_| {
                        let value = [None, Some(0), Some(u32::MAX)][pattern % 3];
                        pattern /= 3;
                        value
                    })
                    .collect();
                for repeat in [false, true] {
                    let incidents: Vec<_> = (0..count)
                        .map(|i| SegmentationEdgeIncident {
                            source_triangle: if repeat { (i / 2) as u32 } else { i as u32 },
                            local_edge: (i % 3) as u8,
                            follows_canonical_direction: i % 2 == 0,
                        })
                        .collect();
                    let mut adjacent: Vec<_> = incidents
                        .iter()
                        .filter_map(|incident| regions[incident.source_triangle as usize])
                        .collect();
                    adjacent.sort_unstable();
                    adjacent.dedup();
                    let unassigned = incidents
                        .iter()
                        .any(|incident| regions[incident.source_triangle as usize].is_none());
                    for traversable in [false, true] {
                        let original_emits = !traversable
                            || adjacent.len() > 1
                            || (unassigned && !adjacent.is_empty());
                        let fast_emits =
                            !traversable || !incidents_share_region(&incidents, &regions);
                        assert_eq!(fast_emits, original_emits);
                    }
                }
            }
        }
    }
}
