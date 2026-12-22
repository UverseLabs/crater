//! Deterministic, topology-explicit repair for indexed triangle meshes.
//!
//! This module deliberately separates *diagnosis* from *mutation*.  Defaults
//! preserve the input verbatim and only compute diagnostics.  Hole filling is
//! limited to exactly planar, simple, closed manifold boundary loops.  Boundary
//! stitching is limited to complete loop pairs and is accepted only after a
//! local structural certificate.  General self-intersections are diagnosed and
//! planned, never silently remeshed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::mem::size_of;

use glam::DVec3;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::{Mesh, MeshAttributes, TopologyReport};

// Included (not a file module) so the standalone test build of this file
// resolves it too.
mod self_intersection {
    include!("repair/self_intersection.rs");
}
mod fill_index {
    include!("repair/fill_index.rs");
}
mod lean {
    include!("repair/lean.rs");
}
mod by_buckets {
    include!("repair/by_buckets.rs");
}
#[allow(unused_imports)]
pub use lean::{LeanRepairOptions, LeanRepairResult, lean_repair_mesh};
#[allow(unused_imports)]
pub(crate) use lean::{cleanup_error, lean_limits, lean_result};

const SPLITTER: f64 = 134_217_729.0;

/// Whether an input defect is preserved or rejects the operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputDefectPolicy {
    /// Retain the defect and expose it in before/after diagnostics.
    #[default]
    Preserve,
    /// Return [`RepairError::RejectedInputDefect`] before mutation.
    Reject,
}

/// Handling for geometrically duplicate facets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DuplicateFacetPolicy {
    /// Retain every source facet and its incidence.
    #[default]
    Preserve,
    /// Reject any exact geometric duplicate.
    Reject,
    /// Keep the lowest source-triangle index in each exact geometric class.
    /// This is the only automatic self-overlap removal performed here.
    RemoveCertified,
}

/// Optional complete-loop boundary stitching.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BoundaryStitchPolicy {
    /// Do not move or merge boundary vertices.
    #[default]
    Disabled,
    /// Stitch loop pairs whose coordinates are bitwise equal (with signed zero
    /// canonicalized).  Vertex channels are deterministically averaged.
    ExactCoincidentLoops,
    /// Stitch equally-sized, oppositely directed loop pairs when every paired
    /// point is within `max_distance`.  Points and channels are averaged.
    /// This is a local topology certificate, not a global intersection proof.
    WithinDistance { max_distance: f32 },
}

/// How cap material IDs are chosen when the source has materials.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HoleMaterialPolicy {
    /// Choose the most frequent incident boundary material, breaking ties by
    /// the lowest material ID.
    #[default]
    MajorityBoundary,
    /// Require one common material around the complete loop.
    RejectMixed,
    /// Use the numerically lowest incident boundary material.
    LowestBoundary,
}

/// Handling for a closed boundary loop that cannot be safely filled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnfillableHolePolicy {
    /// Preserve the loop and report the exact reason it was skipped.
    #[default]
    Preserve,
    /// Reject the complete operation rather than returning a partial repair.
    Reject,
}

/// Optional deterministic planar hole filling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HoleFillPolicy {
    /// Do not add cap facets.
    #[default]
    Disabled,
    /// Fill exactly planar, simple, closed manifold loops using exact-sign ear
    /// clipping. `max_edges_per_hole` is an algorithmic safety limit.
    PlanarEarClipping {
        max_edges_per_hole: usize,
        material: HoleMaterialPolicy,
        unfillable: UnfillableHolePolicy,
    },
}

/// Self-intersection handling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SelfIntersectionPolicy {
    /// Skip the potentially expensive pair diagnosis.
    Disabled,
    /// Diagnose contacts and return explicit repair plans.
    #[default]
    Diagnose,
    /// Diagnose and reject when an actionable self-intersection remains.
    Reject,
}

/// Hard limits for deterministic work and retained output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairResourceLimits {
    pub max_vertices: usize,
    pub max_triangles: usize,
    pub max_boundary_edges: usize,
    /// Caps both the self-intersection candidate pairs (triangle pairs whose
    /// bounding boxes overlap on all three axes) and point comparisons in
    /// whole-loop tolerance matching. Candidates are counted before any
    /// exact test runs, and counting stops at the first pair above the
    /// limit, so it bounds the retained broad-phase output independently of
    /// how the pairs are enumerated.
    pub max_candidate_pairs: usize,
    pub max_self_intersections: usize,
    pub max_new_triangles: usize,
    /// Maximum forward ancestry entries retained across vertex and triangle
    /// provenance. Reverse maps encode the same relationships.
    pub max_provenance_contributions: usize,
}

impl Default for RepairResourceLimits {
    fn default() -> Self {
        Self {
            max_vertices: 20_000_000,
            max_triangles: 20_000_000,
            max_boundary_edges: 5_000_000,
            max_candidate_pairs: 50_000_000,
            max_self_intersections: 1_000_000,
            max_new_triangles: 5_000_000,
            max_provenance_contributions: 40_000_000,
        }
    }
}

/// Conservative repair configuration.  Defaults diagnose without mutation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshRepairOptions {
    pub boundary_stitch: BoundaryStitchPolicy,
    pub hole_fill: HoleFillPolicy,
    pub self_intersections: SelfIntersectionPolicy,
    pub non_manifold_edges: InputDefectPolicy,
    pub orientation_conflicts: InputDefectPolicy,
    pub degenerate_triangles: InputDefectPolicy,
    pub disconnected_vertex_fans: InputDefectPolicy,
    pub duplicate_facets: DuplicateFacetPolicy,
    pub limits: RepairResourceLimits,
}

impl Default for MeshRepairOptions {
    fn default() -> Self {
        Self {
            boundary_stitch: BoundaryStitchPolicy::Disabled,
            hole_fill: HoleFillPolicy::Disabled,
            self_intersections: SelfIntersectionPolicy::Diagnose,
            non_manifold_edges: InputDefectPolicy::Preserve,
            orientation_conflicts: InputDefectPolicy::Preserve,
            degenerate_triangles: InputDefectPolicy::Preserve,
            disconnected_vertex_fans: InputDefectPolicy::Preserve,
            duplicate_facets: DuplicateFacetPolicy::Preserve,
            limits: RepairResourceLimits::default(),
        }
    }
}

/// Repair-specific failure with no implicit topology downgrade.
#[derive(Debug, Error, PartialEq)]
pub enum RepairError {
    #[error("invalid mesh-repair option: {0}")]
    InvalidOption(&'static str),
    #[error("input {defect} count {count} is rejected by policy")]
    RejectedInputDefect { defect: &'static str, count: usize },
    #[error("repair resource limit `{resource}` exceeded: required {required}, limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error("allocation failed while reserving {collection}")]
    Allocation { collection: &'static str },
    #[error("repair output is not representable by 32-bit mesh indices")]
    IndexCapacity,
    #[error("unfillable boundary loop {loop_index}: {reason}")]
    UnfillableHole {
        loop_index: usize,
        reason: HoleSkipReason,
    },
    #[error("self-intersection policy rejected {count} actionable contacts")]
    SelfIntersections { count: usize },
    #[error("repair produced invalid mesh data: {0}")]
    InvalidOutput(String),
}

/// Scalar geometry diagnostics which do not imply manifoldness.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RepairGeometryDiagnostics {
    pub surface_area: f64,
    pub minimum_triangle_area: f64,
    pub maximum_triangle_area: f64,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Exact duplicate-facet relationship.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplicateFacet {
    pub kept_triangle: u32,
    pub duplicate_triangle: u32,
    pub same_winding: bool,
}

/// Exact contact classification for self-intersection diagnosis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfContactKind {
    ProperCrossing,
    CoplanarAreaOverlap,
    BoundaryOnlyContact,
}

/// One retained diagnosed triangle pair. Contacts confined to shared indexed
/// topology are counted separately and omitted from this list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelfIntersectionContact {
    pub triangle_a: u32,
    pub triangle_b: u32,
    pub kind: SelfContactKind,
    pub shared_vertices: u8,
}

/// Whether pair diagnosis ran to completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfIntersectionDiagnosisStatus {
    Disabled,
    /// All nondegenerate surface-facet pairs were diagnosed, but one or more
    /// exact zero-area facets were excluded. Lower-dimensional segment/point
    /// arrangements are outside this surface repair API, so no global
    /// self-intersection-free certificate may be issued.
    IncompleteDegenerateFacets,
    Complete,
}

/// Broad/narrow-phase evidence for self-intersection diagnosis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfIntersectionDiagnostics {
    pub status: SelfIntersectionDiagnosisStatus,
    /// Number of triangle pairs whose bounding boxes overlap on all three
    /// axes, including pairs with an exact zero-area facet.
    pub broad_phase_candidates: usize,
    /// Number of those pairs passed to the exact contact predicate (pairs
    /// with an exact zero-area facet are not).
    pub exact_narrow_phase_tests: usize,
    /// Exact contacts confined to existing shared indexed topology. These are
    /// counted but not retained in `contacts` or repair plans.
    pub shared_topology_contacts_ignored: usize,
    pub contacts: Vec<SelfIntersectionContact>,
}

impl SelfIntersectionDiagnostics {
    pub fn actionable_count(&self) -> usize {
        self.contacts.len()
    }
}

/// Complete structural and geometric diagnosis at one pipeline boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshRepairDiagnostics {
    pub topology: TopologyReport,
    pub geometry: RepairGeometryDiagnostics,
    /// Exact zero-area count over the stored `f32` coordinates. This remains
    /// authoritative when a squared `f32` area in [`TopologyReport`] underflows.
    pub exact_degenerate_triangles: usize,
    pub boundary_loops: usize,
    pub open_boundary_trails: usize,
    pub disconnected_vertex_fans: usize,
    pub duplicate_facets: Vec<DuplicateFacet>,
    pub self_intersections: SelfIntersectionDiagnostics,
}

/// Why one closed boundary loop was left open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoleSkipReason {
    TooFewVertices,
    AboveEdgeLimit,
    RepeatedVertex,
    DegeneratePlane,
    NonPlanar,
    SelfIntersectingPolygon,
    OccupiedDiagonal,
    NoExactEar,
    MixedMaterials,
    LocalTopologyCertificateFailed,
}

impl fmt::Display for HoleSkipReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

/// Outcome for one source boundary loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoleFillOutcome {
    Filled { output_triangles: Vec<u32> },
    Skipped(HoleSkipReason),
}

/// Auditable hole-fill record.
#[derive(Clone, Debug, PartialEq)]
pub struct HoleFillRecord {
    /// Loop index in the deterministic boundary table immediately before the
    /// hole-fill stage (after any duplicate removal or stitching).
    pub source_loop: usize,
    /// Vertex indices at the input of the hole-fill stage.
    pub boundary_vertices: Vec<u32>,
    /// Original source contributions for each stage boundary vertex. Stitched
    /// vertices can have more than one entry.
    pub source_vertex_contributions: Vec<Vec<RepairVertexContribution>>,
    pub source_boundary_triangles: Vec<u32>,
    pub outcome: HoleFillOutcome,
}

/// One complete-loop stitch accepted by the local certificate.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryStitchRecord {
    /// Loop indices in the deterministic boundary table immediately before
    /// stitching.
    pub loop_a: usize,
    pub loop_b: usize,
    pub vertex_pairs: Vec<[u32; 2]>,
    pub maximum_distance: f64,
    pub boundary_edges_removed: usize,
}

/// Outcome of the requested boundary-stitch stage.  A rejected local
/// certificate is reported rather than being mistaken for "no seam found".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryStitchStatus {
    Disabled,
    NoCompleteLoopPair,
    RejectedLocalTopologyCertificate,
    Accepted,
}

/// Weighted source-vertex contribution to one output vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepairVertexContribution {
    pub source_vertex: u32,
    pub weight: f64,
}

/// Full provenance for one output vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct RepairVertexProvenance {
    pub output_vertex: u32,
    pub contributions: Vec<RepairVertexContribution>,
}

/// Full provenance for one output triangle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RepairTriangleOrigin {
    Source {
        source_triangle: u32,
    },
    HoleFill {
        source_loop: usize,
        source_boundary_triangles: Vec<u32>,
    },
}

/// Full provenance for one output triangle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepairTriangleProvenance {
    pub output_triangle: u32,
    pub origin: RepairTriangleOrigin,
}

/// Proposed resolution for a diagnosed self-contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfIntersectionPlanAction {
    /// Exact geometric duplicate removal is certifiable.
    RemoveDuplicateFacet { duplicate_triangle: u32 },
    /// A general crossing requires a Boolean arrangement/remeshing operation.
    RequiresSurfaceArrangement,
}

/// Triangle-index space used by one plan entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RepairTriangleIdSpace {
    OriginalSource,
    Output,
}

/// One explicit self-intersection repair-plan entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelfIntersectionPlanEntry {
    pub triangle_id_space: RepairTriangleIdSpace,
    pub triangle_a: u32,
    pub triangle_b: u32,
    pub action: SelfIntersectionPlanAction,
}

/// Scope of the returned repair certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairCertification {
    /// Every accepted mutation was re-audited for edge incidence, orientation,
    /// degeneracy, duplicate facets, and disconnected vertex fans.
    pub local_topology_checked: bool,
    /// True only when complete self-intersection diagnosis ran after mutation
    /// and found no actionable contact.
    pub globally_self_intersection_free: bool,
    /// Convenience claim; never true merely because holes were filled.
    pub closed_oriented_two_manifold: bool,
}

/// Complete mutation and diagnosis report.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshRepairReport {
    pub options: MeshRepairOptions,
    pub before: MeshRepairDiagnostics,
    pub after: MeshRepairDiagnostics,
    pub boundary_stitch_status: BoundaryStitchStatus,
    pub boundary_stitches: Vec<BoundaryStitchRecord>,
    pub hole_fills: Vec<HoleFillRecord>,
    pub removed_duplicate_facets: Vec<DuplicateFacet>,
    pub vertex_provenance: Vec<RepairVertexProvenance>,
    pub triangle_provenance: Vec<RepairTriangleProvenance>,
    pub source_vertex_outputs: Vec<Vec<u32>>,
    pub source_triangle_outputs: Vec<Vec<u32>>,
    pub self_intersection_plan: Vec<SelfIntersectionPlanEntry>,
    pub certification: RepairCertification,
}

/// Repaired mesh plus complete audit evidence.
#[derive(Clone, Debug)]
pub struct MeshRepairResult {
    pub mesh: Mesh,
    pub report: MeshRepairReport,
}

/// Lists of `u32` in one flat buffer: list `i` is
/// `values[offsets[i]..offsets[i + 1]]`. It holds the same entries as a
/// `Vec<Vec<u32>>` with two allocations instead of one per list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RepairIndexLists {
    offsets: Vec<usize>,
    values: Vec<u32>,
}

impl RepairIndexLists {
    /// The number of lists.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// List `index`, or `None` past the end.
    pub fn get(&self, index: usize) -> Option<&[u32]> {
        let end = *self.offsets.get(index.checked_add(1)?)?;
        Some(&self.values[self.offsets[index]..end])
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[u32]> + '_ {
        self.offsets
            .windows(2)
            .map(|range| &self.values[range[0]..range[1]])
    }

    /// `len() + 1` ascending offsets into [`Self::values`], starting at 0.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Every list, concatenated in order.
    pub fn values(&self) -> &[u32] {
        &self.values
    }

    /// The same lists as one `Vec` per list.
    pub fn to_vecs(&self) -> Vec<Vec<u32>> {
        map_indices_parallel(self.len(), |index| self[index].to_vec())
    }
}

impl std::ops::Index<usize> for RepairIndexLists {
    type Output = [u32];

    fn index(&self, index: usize) -> &[u32] {
        &self.values[self.offsets[index]..self.offsets[index + 1]]
    }
}

/// The origin of one output triangle, borrowed from a
/// [`FlatRepairProvenance`]; [`Self::to_owned`] gives the
/// [`RepairTriangleOrigin`] of [`MeshRepairReport::triangle_provenance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairTriangleOriginRef<'a> {
    Source {
        source_triangle: u32,
    },
    HoleFill {
        source_loop: usize,
        source_boundary_triangles: &'a [u32],
    },
}

impl RepairTriangleOriginRef<'_> {
    pub fn to_owned(self) -> RepairTriangleOrigin {
        match self {
            Self::Source { source_triangle } => RepairTriangleOrigin::Source { source_triangle },
            Self::HoleFill {
                source_loop,
                source_boundary_triangles,
            } => RepairTriangleOrigin::HoleFill {
                source_loop,
                source_boundary_triangles: source_boundary_triangles.to_vec(),
            },
        }
    }
}

/// The weighted source contributions of one output vertex, in order.
#[derive(Clone, Debug)]
pub struct RepairVertexContributions<'a> {
    single: Option<RepairVertexContribution>,
    merged: std::slice::Iter<'a, RepairVertexContribution>,
}

impl Iterator for RepairVertexContributions<'_> {
    type Item = RepairVertexContribution;

    fn next(&mut self) -> Option<RepairVertexContribution> {
        self.single.take().or_else(|| self.merged.next().copied())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let count = usize::from(self.single.is_some()) + self.merged.len();
        (count, Some(count))
    }
}

impl ExactSizeIterator for RepairVertexContributions<'_> {}

/// The complete provenance of a repair in flat form (returned by
/// [`repair_mesh_flat`]): the same information as the four provenance
/// fields of [`MeshRepairReport`] (`vertex_provenance`,
/// `triangle_provenance`, `source_vertex_outputs`,
/// `source_triangle_outputs`), without one heap allocation per vertex,
/// triangle and source item. [`Self::to_vertex_provenance`] and the other
/// `to_*` methods expand it to exactly those fields.
#[derive(Clone, Debug)]
pub struct FlatRepairProvenance {
    vertex_sources: VertexSources,
    triangle_origins: TriangleOrigins,
    source_vertex_outputs: RepairIndexLists,
    source_triangle_outputs: RepairIndexLists,
}

impl FlatRepairProvenance {
    /// The number of output vertices.
    pub fn vertex_count(&self) -> usize {
        self.vertex_sources.len()
    }

    /// The number of output triangles.
    pub fn triangle_count(&self) -> usize {
        self.triangle_origins.len()
    }

    /// The contributions of output vertex `output_vertex` (the
    /// `contributions` of its [`RepairVertexProvenance`]). Panics past the
    /// end.
    pub fn vertex_contributions(&self, output_vertex: usize) -> RepairVertexContributions<'_> {
        self.vertex_sources.contributions(output_vertex)
    }

    /// The origin of output triangle `output_triangle`. Panics past the end.
    pub fn triangle_origin(&self, output_triangle: usize) -> RepairTriangleOriginRef<'_> {
        self.triangle_origins.origin_ref(output_triangle)
    }

    /// For every source vertex, the output vertices naming it, ascending.
    pub fn source_vertex_outputs(&self) -> &RepairIndexLists {
        &self.source_vertex_outputs
    }

    /// For every source triangle, the output triangles naming it, ascending.
    pub fn source_triangle_outputs(&self) -> &RepairIndexLists {
        &self.source_triangle_outputs
    }

    /// [`MeshRepairReport::vertex_provenance`].
    pub fn to_vertex_provenance(&self) -> Vec<RepairVertexProvenance> {
        map_indices_parallel(self.vertex_sources.len(), |output| RepairVertexProvenance {
            output_vertex: output as u32,
            contributions: self.vertex_sources.to_vec(output),
        })
    }

    /// [`MeshRepairReport::triangle_provenance`].
    pub fn to_triangle_provenance(&self) -> Vec<RepairTriangleProvenance> {
        map_indices_parallel(self.triangle_origins.len(), |output| {
            RepairTriangleProvenance {
                output_triangle: output as u32,
                origin: self.triangle_origins.origin(output),
            }
        })
    }
}

/// Equal when every expanded provenance field is equal.
impl PartialEq for FlatRepairProvenance {
    fn eq(&self, other: &Self) -> bool {
        self.vertex_count() == other.vertex_count()
            && self.triangle_count() == other.triangle_count()
            && self.source_vertex_outputs == other.source_vertex_outputs
            && self.source_triangle_outputs == other.source_triangle_outputs
            && (0..self.vertex_count())
                .all(|vertex| self.vertex_contributions(vertex).eq(other.vertex_contributions(vertex)))
            && (0..self.triangle_count())
                .all(|triangle| self.triangle_origin(triangle) == other.triangle_origin(triangle))
    }
}

/// [`MeshRepairReport`] with its provenance in flat form
/// ([`FlatRepairProvenance`]); every other field is the same.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshRepairFlatReport {
    pub options: MeshRepairOptions,
    pub before: MeshRepairDiagnostics,
    pub after: MeshRepairDiagnostics,
    pub boundary_stitch_status: BoundaryStitchStatus,
    pub boundary_stitches: Vec<BoundaryStitchRecord>,
    pub hole_fills: Vec<HoleFillRecord>,
    pub removed_duplicate_facets: Vec<DuplicateFacet>,
    pub provenance: FlatRepairProvenance,
    pub self_intersection_plan: Vec<SelfIntersectionPlanEntry>,
    pub certification: RepairCertification,
}

impl MeshRepairFlatReport {
    /// The [`MeshRepairReport`] that [`repair_mesh`] returns for the same
    /// input (identical in every field).
    pub fn into_report(self) -> MeshRepairReport {
        let provenance = self.provenance;
        let ((vertex_provenance, triangle_provenance), (source_vertex_outputs, source_triangle_outputs)) =
            join_parallel(
                usize::MAX,
                || {
                    join_parallel(
                        usize::MAX,
                        || provenance.to_vertex_provenance(),
                        || provenance.to_triangle_provenance(),
                    )
                },
                || {
                    join_parallel(
                        usize::MAX,
                        || provenance.source_vertex_outputs.to_vecs(),
                        || provenance.source_triangle_outputs.to_vecs(),
                    )
                },
            );
        MeshRepairReport {
            options: self.options,
            before: self.before,
            after: self.after,
            boundary_stitch_status: self.boundary_stitch_status,
            boundary_stitches: self.boundary_stitches,
            hole_fills: self.hole_fills,
            removed_duplicate_facets: self.removed_duplicate_facets,
            vertex_provenance,
            triangle_provenance,
            source_vertex_outputs,
            source_triangle_outputs,
            self_intersection_plan: self.self_intersection_plan,
            certification: self.certification,
        }
    }
}

/// Repaired mesh plus complete audit evidence with flat provenance
/// ([`repair_mesh_flat`]).
#[derive(Clone, Debug)]
pub struct MeshRepairFlatResult {
    pub mesh: Mesh,
    pub report: MeshRepairFlatReport,
}

impl MeshRepairFlatResult {
    /// The [`MeshRepairResult`] of [`repair_mesh`] for the same input.
    pub fn into_result(self) -> MeshRepairResult {
        MeshRepairResult {
            mesh: self.mesh,
            report: self.report.into_report(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PositionKey([u32; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct EdgeEvent {
    pub(crate) vertices: [u32; 2],
    pub(crate) triangle: u32,
    pub(crate) from: u32,
    pub(crate) to: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct BoundaryLoop {
    pub(crate) vertices: Vec<u32>,
    pub(crate) triangles: Vec<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct BoundaryAnalysis {
    pub(crate) loops: Vec<BoundaryLoop>,
    pub(crate) open_trails: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TriangleBounds {
    pub(crate) min: [f32; 3],
    pub(crate) max: [f32; 3],
    pub(crate) triangle: u32,
    pub(crate) exact_degenerate: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum BoundaryIndexStrategy {
    SortedEvents,
    OrderedMap,
}

/// Diagnoses and conservatively repairs a mesh.
pub fn repair_mesh(
    mesh: &Mesh,
    options: MeshRepairOptions,
) -> Result<MeshRepairResult, RepairError> {
    repair_mesh_with_strategy(mesh, options, BoundaryIndexStrategy::SortedEvents)
}

/// [`repair_mesh`] by the literal pipeline: every diagnosis it needs is a
/// diagnosis of the whole mesh, none is derived from an earlier one. The
/// result is the definition `repair_mesh` and the GPU repair must equal;
/// it is the reference of their tests and much slower.
#[doc(hidden)]
pub fn repair_mesh_reference(
    mesh: &Mesh,
    options: MeshRepairOptions,
) -> Result<MeshRepairResult, RepairError> {
    run_ready(repair_mesh_with(
        mesh,
        options,
        &mut CpuRepairDiagnoser::literal(BoundaryIndexStrategy::SortedEvents),
    ))
}

/// [`repair_mesh`] with the provenance in flat form: the same mesh, the
/// same errors, and a report that [`MeshRepairFlatReport::into_report`]
/// turns into the identical [`MeshRepairReport`]. It skips the millions of
/// per-vertex, per-triangle and per-source allocations of the expanded
/// provenance, which also makes the result cheap to drop.
pub fn repair_mesh_flat(
    mesh: &Mesh,
    options: MeshRepairOptions,
) -> Result<MeshRepairFlatResult, RepairError> {
    run_ready(repair_mesh_flat_with(
        mesh,
        options,
        &mut CpuRepairDiagnoser::new(BoundaryIndexStrategy::SortedEvents),
    ))
}

/// Every whole-mesh diagnosis the repair pipeline needs. The CPU
/// implementation performs exactly the original calls; an accelerated one
/// (the GPU diagnoser) must return identical values and errors.
#[allow(async_fn_in_trait)]
pub(crate) trait RepairDiagnoser {
    type Error: From<RepairError>;

    /// Full diagnosis plus the deterministic boundary-loop table.
    async fn diagnose(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> Result<(MeshRepairDiagnostics, BoundaryAnalysis), Self::Error>;

    /// The exact counts of [`Self::diagnose`] that the stitch certificate
    /// compares. An accelerated diagnoser may skip the f64 scalar sums
    /// (signed volume, geometry), which the certificate does not read.
    async fn diagnose_counts(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> Result<CertificateCounts, Self::Error> {
        Ok(CertificateCounts::of(&self.diagnose(mesh, policy, limits).await?.0))
    }

    /// A fact about the mesh `next`, which the pipeline is about to
    /// diagnose at `limits`: it is `previous` with its vertices merged and
    /// renumbered by `old_to_new` (triangle `i` of `next` is triangle `i`
    /// of `previous` with every index mapped; the new vertices keep the
    /// order of their first old vertex), and its first `equal_vertices`
    /// positions are those of `previous`, bit for bit. The pipeline states
    /// this from the operation that built `next`. A diagnoser may use it to
    /// answer the counts and boundary requests for `next` from
    /// [`derive_counts_after_stitch`], and to update a resident copy of
    /// `previous` instead of comparing and re-uploading. Ignored by
    /// default.
    fn remap_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        old_to_new: Vec<u32>,
        equal_vertices: usize,
        limits: RepairResourceLimits,
    ) {
        let _ = (previous, next, old_to_new, equal_vertices, limits);
    }

    /// A fact about the mesh `next`, which the pipeline is about to
    /// diagnose: its first `equal_vertices` positions and first
    /// `equal_triangles` triangles are those of `previous`, bit for bit
    /// (the hole fill only appends). Ignored by default.
    fn append_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        equal_vertices: usize,
        equal_triangles: usize,
    ) {
        let _ = (previous, next, equal_vertices, equal_triangles);
    }

    /// The statement of [`Self::append_hint`] from the hole fill, with what
    /// its index knows of the appended triangles (`facts`, `None` when it
    /// appended none or kept no index), for a diagnosis of `next` at
    /// `limits`. A diagnoser may answer that diagnosis from
    /// [`derive_diagnosis_after_fill`]. Ignored by default.
    #[allow(clippy::too_many_arguments)]
    fn fill_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        equal_vertices: usize,
        equal_triangles: usize,
        facts: Option<AppendFacts>,
        limits: RepairResourceLimits,
    ) {
        let _ = (previous, next, equal_vertices, equal_triangles, facts, limits);
    }

    /// A fact about the mesh `current`: it has the vertices of `previous`
    /// (a mesh this diagnoser diagnosed at `limits`) and its triangles
    /// without those at `removed` (ascending, each one a duplicate facet of
    /// that diagnosis). An accelerated diagnoser may answer the counts and
    /// boundary requests for `current` from
    /// [`derive_counts_after_removal`] instead of a whole-mesh diagnosis.
    /// Ignored by default.
    fn removal_hint(
        &mut self,
        previous: &Mesh,
        removed: &[u32],
        current: &Mesh,
        limits: RepairResourceLimits,
    ) {
        let _ = (previous, removed, current, limits);
    }

    /// [`Self::diagnose_counts`] together with the independent host work
    /// `host`. Both always run; an accelerated diagnoser runs `host` while
    /// its diagnosis is in flight.
    async fn diagnose_counts_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (Result<CertificateCounts, Self::Error>, R) {
        let host = host();
        (self.diagnose_counts(mesh, policy, limits).await, host)
    }

    /// A trace point inside a pipeline phase (`CRATER_TRACE_REPAIR`);
    /// no effect on any value.
    fn trace_step(&mut self, step: &'static str) {
        let _ = step;
    }

    /// The boundary-loop table of `mesh` (the result of `analyze_boundaries`).
    async fn boundaries(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> Result<BoundaryAnalysis, Self::Error>;

    /// The boundary-loop table plus, when a diagnosis of the same triangles
    /// at the same limits is at hand, its edge totals `[boundary,
    /// orientation conflicts, non-manifold]`.
    async fn boundaries_with_totals(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> Result<(BoundaryAnalysis, Option<[usize; 3]>), Self::Error>;

    /// [`Self::diagnose`] together with the independent host work `host`.
    /// Both always run; an accelerated diagnoser runs `host` while its
    /// diagnosis is in flight. The values are those of the two calls made
    /// one after the other.
    async fn diagnose_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (
        Result<(MeshRepairDiagnostics, BoundaryAnalysis), Self::Error>,
        R,
    ) {
        let host = host();
        (self.diagnose(mesh, policy, limits).await, host)
    }
}

/// The exact counts of a diagnosis that the stitch certificate compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CertificateCounts {
    pub(crate) boundary_edges: usize,
    pub(crate) non_manifold_edges: usize,
    pub(crate) orientation_conflicts: usize,
    pub(crate) exact_degenerate_triangles: usize,
    pub(crate) duplicate_facets: usize,
    pub(crate) disconnected_vertex_fans: usize,
}

impl CertificateCounts {
    pub(crate) fn of(diagnostics: &MeshRepairDiagnostics) -> Self {
        Self {
            boundary_edges: diagnostics.topology.boundary_edges,
            non_manifold_edges: diagnostics.topology.non_manifold_edges,
            orientation_conflicts: diagnostics.topology.orientation_conflicts,
            exact_degenerate_triangles: diagnostics.exact_degenerate_triangles,
            duplicate_facets: diagnostics.duplicate_facets.len(),
            disconnected_vertex_fans: diagnostics.disconnected_vertex_fans,
        }
    }
}

fn edge_totals(topology: &TopologyReport) -> [usize; 3] {
    [
        topology.boundary_edges,
        topology.orientation_conflicts,
        topology.non_manifold_edges,
    ]
}

pub(crate) struct CpuRepairDiagnoser {
    pub(crate) strategy: BoundaryIndexStrategy,
    /// The last successful diagnosis: a repeated diagnosis of the same
    /// geometry (same policy and limits) returns it unchanged.
    last: Option<CpuDiagnosis>,
    /// Answer the stitch's counts and boundary requests from the
    /// pipeline's hints ([`derive_counts_after_removal`],
    /// [`derive_counts_after_stitch`]) instead of a whole-mesh diagnosis.
    /// Off in the literal reference ([`repair_mesh_reference`]).
    derive: bool,
    /// The derived diagnoses of this repair (the last two).
    derived: Vec<DerivedDiagnosis>,
    /// The hole fill's statement, until the diagnosis of its result.
    fill: Option<FillStatement>,
    /// Check every derived diagnosis after a fill, and every basis, against
    /// the whole-mesh diagnosis (always in debug builds; tests).
    verify: bool,
    /// The diagnoses derived after a fill, and those not derived for want
    /// of a matching statement, of a basis, or by the derivation (tests).
    derived_after_fill: usize,
    declined_after_fill: [usize; 3],
    /// The whole-mesh diagnosis before `last`, kept for its basis: a stitch
    /// whose candidate was diagnosed whole and then rejected hands the
    /// fill the mesh diagnosed before it.
    earlier: Option<CpuDiagnosis>,
}

struct CpuDiagnosis {
    mesh: Mesh,
    policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    diagnostics: MeshRepairDiagnostics,
    boundary: BoundaryAnalysis,
    /// The boundary uses the boundary table was traced from.
    uses: Vec<EdgeEvent>,
    /// The per-triangle terms of the sums, when this was a whole-mesh
    /// diagnosis by buckets.
    terms: Option<std::sync::Arc<Vec<by_buckets::TriangleTerms>>>,
}

/// The certificate counts, the boundary table and the boundary uses of a
/// mesh, derived from those of the mesh it was made from.
pub(crate) struct DerivedDiagnosis {
    pub(crate) mesh: Mesh,
    pub(crate) limits: RepairResourceLimits,
    pub(crate) counts: CertificateCounts,
    pub(crate) boundary: BoundaryAnalysis,
    pub(crate) uses: Vec<EdgeEvent>,
    /// The rest of the whole-mesh diagnosis that a diagnosis after a hole
    /// fill needs, when known.
    pub(crate) basis: Option<DiagnosisBasis>,
}

/// What a diagnosis of a mesh `C` knows beyond its certificate counts and
/// boundary uses, so that the whole-mesh diagnosis of `C` with triangles
/// appended can be derived from it ([`derive_diagnosis_after_fill`]).
#[derive(Clone)]
pub(crate) struct DiagnosisBasis {
    /// The per-triangle terms of the whole-mesh diagnosis of a mesh `S`
    /// that `C` was made from.
    terms: std::sync::Arc<Vec<by_buckets::TriangleTerms>>,
    /// The triangles of `S` that `C` does not have (ascending): triangle
    /// `i` of `C` corresponds to the `i`-th triangle of `S` not in this
    /// list.
    removed: Vec<u32>,
    /// The triangles of `C` (ascending) whose terms may differ from those of
    /// their triangle of `S`; every other triangle has the same terms.
    recompute: Vec<u32>,
    /// The duplicate facets of `C`.
    duplicate_facets: Vec<DuplicateFacet>,
    /// The unreferenced vertices of `C`.
    unreferenced_vertices: usize,
}

impl DiagnosisBasis {
    /// The basis of a whole-mesh diagnosis of `S` itself.
    fn whole(terms: &std::sync::Arc<Vec<by_buckets::TriangleTerms>>, diagnostics: &MeshRepairDiagnostics) -> Self {
        Self {
            terms: terms.clone(),
            removed: Vec::new(),
            recompute: Vec::new(),
            duplicate_facets: diagnostics.duplicate_facets.clone(),
            unreferenced_vertices: diagnostics.topology.unreferenced_vertices,
        }
    }

    /// Visits the terms of the first `count` triangles of `mesh` (the mesh
    /// `C`, or `C` with triangles appended) in triangle order. `None` when
    /// the basis does not fit the mesh.
    fn fold(&self, mesh: &Mesh, count: usize, mut visit: impl FnMut(by_buckets::TriangleTerms)) -> Option<()> {
        let triangles = mesh.triangles();
        if count > triangles.len()
            || self.terms.len() != count + self.removed.len()
            || self.recompute.last().is_some_and(|&last| last as usize >= count)
        {
            return None;
        }
        let mut source = 0_usize;
        let mut removed = self.removed.iter().copied().peekable();
        let mut recompute = self.recompute.iter().copied().peekable();
        for (index, &triangle) in triangles[..count].iter().enumerate() {
            while removed.peek() == Some(&(source as u32)) {
                removed.next();
                source += 1;
            }
            let term = if recompute.peek() == Some(&(index as u32)) {
                recompute.next();
                by_buckets::triangle_terms(mesh, triangle)
            } else {
                self.terms[source]
            };
            visit(term);
            source += 1;
        }
        Some(())
    }
}

/// The hole fill's statement about the triangles it appended (all of them
/// accepted caps), from its index ([`fill_index::FillIndex::append_facts`]).
pub(crate) struct AppendFacts {
    /// The number of appended triangles.
    pub(crate) appended: usize,
    /// `[boundary, orientation conflicts, non-manifold]` edges of the mesh
    /// after the fill.
    pub(crate) edge_totals: [usize; 3],
    /// The disconnected fans at the caps' vertices, summed over the caps:
    /// before and after each cap.
    pub(crate) fans_before: usize,
    pub(crate) fans_after: usize,
    /// The edge keys (`fill_index::edge_key`) used by a cap, ascending.
    pub(crate) cap_edges: Vec<u64>,
    /// The cap uses of the cap edges left with exactly one use.
    pub(crate) cap_uses: Vec<EdgeEvent>,
}

/// A fill statement waiting for the diagnosis of its result.
struct FillStatement {
    previous: Mesh,
    next: Mesh,
    equal_vertices: usize,
    equal_triangles: usize,
    facts: Option<AppendFacts>,
    limits: RepairResourceLimits,
}

/// The CPU diagnoser derives a diagnosis only while at most one triangle
/// in this many would be recounted (see `benchmarks/reports/GPU_REPAIR_SCREEN.md`).
const CPU_DERIVE_NEAR_DIVISOR: usize = 4;

/// Both meshes share their vertex and triangle storage (clones of one
/// mesh).
fn same_storage(left: &Mesh, right: &Mesh) -> bool {
    std::ptr::eq(left.vertices().as_ptr(), right.vertices().as_ptr())
        && std::ptr::eq(left.triangles().as_ptr(), right.triangles().as_ptr())
        && left.vertex_count() == right.vertex_count()
        && left.triangle_count() == right.triangle_count()
}

impl CpuRepairDiagnoser {
    pub(crate) fn new(strategy: BoundaryIndexStrategy) -> Self {
        Self {
            strategy,
            last: None,
            derive: true,
            derived: Vec::new(),
            fill: None,
            verify: cfg!(debug_assertions),
            derived_after_fill: 0,
            declined_after_fill: [0; 3],
            earlier: None,
        }
    }

    /// [`Self::new`] that checks every derived diagnosis after a fill and
    /// every basis against the whole-mesh diagnosis, and panics on a
    /// difference (the test oracle).
    #[cfg(test)]
    pub(crate) fn verifying(strategy: BoundaryIndexStrategy) -> Self {
        Self {
            verify: true,
            ..Self::new(strategy)
        }
    }

    /// The diagnoser of the literal pipeline: every request is answered
    /// by a diagnosis of the whole mesh (or its cached repeat).
    pub(crate) fn literal(strategy: BoundaryIndexStrategy) -> Self {
        Self {
            derive: false,
            ..Self::new(strategy)
        }
    }

    fn cached(
        &self,
        mesh: &Mesh,
        policy: Option<SelfIntersectionPolicy>,
        limits: RepairResourceLimits,
    ) -> Option<&CpuDiagnosis> {
        self.last.as_ref().filter(|last| {
            policy.is_none_or(|policy| last.policy == policy)
                && last.limits == limits
                && same_geometry(&last.mesh, mesh)
        })
    }

    fn derived_for(&self, mesh: &Mesh, limits: RepairResourceLimits) -> Option<&DerivedDiagnosis> {
        self.derived
            .iter()
            .rev()
            .find(|derived| derived.limits == limits && same_storage(&derived.mesh, mesh))
    }

    /// The counts and boundary uses of `mesh` at `limits`, from a derived
    /// diagnosis or from the last whole-mesh one.
    fn known(&self, mesh: &Mesh, limits: RepairResourceLimits) -> Option<(CertificateCounts, &[EdgeEvent])> {
        if let Some(derived) = self.derived_for(mesh, limits) {
            return Some((derived.counts, &derived.uses));
        }
        self.last
            .as_ref()
            .filter(|last| last.limits == limits && same_storage(&last.mesh, mesh))
            .map(|last| (CertificateCounts::of(&last.diagnostics), last.uses.as_slice()))
    }

    fn remember(&mut self, derived: DerivedDiagnosis) {
        if self.verify
            && let Some(basis) = &derived.basis
        {
            check_basis(&derived.mesh, basis, derived.limits);
        }
        if self.derived.len() >= 2 {
            self.derived.remove(0);
        }
        self.derived.push(derived);
    }

    /// The counts, the boundary uses and the basis of `mesh` at `limits`,
    /// from a derived diagnosis or from the last whole-mesh one.
    fn known_basis(
        &self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> Option<(CertificateCounts, &[EdgeEvent], std::borrow::Cow<'_, DiagnosisBasis>)> {
        if let Some(derived) = self.derived_for(mesh, limits) {
            let basis = derived.basis.as_ref()?;
            return Some((derived.counts, &derived.uses, std::borrow::Cow::Borrowed(basis)));
        }
        let last = [&self.last, &self.earlier]
            .into_iter()
            .flatten()
            .find(|last| last.limits == limits && same_storage(&last.mesh, mesh))?;
        let basis = DiagnosisBasis::whole(last.terms.as_ref()?, &last.diagnostics);
        Some((
            CertificateCounts::of(&last.diagnostics),
            last.uses.as_slice(),
            std::borrow::Cow::Owned(basis),
        ))
    }

    /// The diagnosis of `mesh` derived from the fill statement that names
    /// it, when there is one and it applies.
    fn derived_after_fill(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> Option<Result<(MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>), RepairError>> {
        let statement = self.fill.take()?;
        if !self.derive || statement.limits != limits || !same_storage(&statement.next, mesh) {
            self.declined_after_fill[0] += 1;
            return None;
        }
        let Some((counts, uses, basis)) = self.known_basis(&statement.previous, limits) else {
            self.declined_after_fill[1] += 1;
            return None;
        };
        let Some(result) = derive_diagnosis_after_fill(
            &statement.previous,
            counts,
            uses,
            &basis,
            mesh,
            statement.equal_vertices,
            statement.equal_triangles,
            statement.facts.as_ref(),
            policy,
            limits,
        ) else {
            self.declined_after_fill[2] += 1;
            return None;
        };
        if self.verify
            && let Ok((diagnostics, boundary, uses)) = &result
        {
            let (expected, expected_boundary, expected_uses) =
                diagnose_mesh_with_uses(mesh, policy, limits, self.strategy)
                    .expect("the whole-mesh diagnosis of a derived one");
            assert_eq!(format!("{diagnostics:?}"), format!("{expected:?}"), "derived after the fill");
            assert_eq!(diagnostics, &expected, "derived after the fill");
            assert_eq!(boundary.open_trails, expected_boundary.open_trails);
            assert_eq!(boundary.loops.len(), expected_boundary.loops.len());
            for (actual, expected) in boundary.loops.iter().zip(&expected_boundary.loops) {
                assert_eq!(actual.vertices, expected.vertices);
                assert_eq!(actual.triangles, expected.triangles);
            }
            assert_eq!(uses, &expected_uses, "boundary uses derived after the fill");
        }
        self.derived_after_fill += 1;
        Some(result)
    }
}

/// Panics unless `basis` is that of the whole-mesh diagnosis of `mesh`
/// (the test oracle of the derived bases).
fn check_basis(mesh: &Mesh, basis: &DiagnosisBasis, limits: RepairResourceLimits) {
    let Some(Ok((expected, _, _, terms))) =
        by_buckets::diagnose_by_buckets_with_terms(mesh, SelfIntersectionPolicy::Disabled, limits)
    else {
        return;
    };
    assert_eq!(basis.duplicate_facets, expected.duplicate_facets, "derived duplicate facets");
    assert_eq!(
        basis.unreferenced_vertices, expected.topology.unreferenced_vertices,
        "derived unreferenced vertices"
    );
    let mut index = 0;
    basis
        .fold(mesh, mesh.triangle_count(), |term| {
            assert_eq!(format!("{term:?}"), format!("{:?}", terms[index]), "terms of triangle {index}");
            assert!(
                term.area().to_bits() == terms[index].area().to_bits()
                    && term.volume().to_bits() == terms[index].volume().to_bits(),
                "term bits of triangle {index}"
            );
            index += 1;
        })
        .expect("a basis that fits its mesh");
}

impl RepairDiagnoser for CpuRepairDiagnoser {
    type Error = RepairError;

    async fn diagnose(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> Result<(MeshRepairDiagnostics, BoundaryAnalysis), RepairError> {
        if self.cached(mesh, Some(policy), limits).is_some()
            && let Some(last) = self.last.as_mut()
        {
            // Equal geometry in other storage: the pipeline's later hints
            // name this mesh.
            if !same_storage(&last.mesh, mesh) {
                last.mesh = mesh.clone();
            }
            return Ok((last.diagnostics.clone(), last.boundary.clone()));
        }
        if let Some(derived) = self.derived_after_fill(mesh, policy, limits) {
            let (diagnostics, boundary, uses) = derived?;
            self.last = Some(CpuDiagnosis {
                mesh: mesh.clone(),
                policy,
                limits,
                diagnostics: diagnostics.clone(),
                boundary: boundary.clone(),
                uses,
                terms: None,
            });
            return Ok((diagnostics, boundary));
        }
        let (diagnostics, boundary, uses, terms) =
            diagnose_mesh_with_terms(mesh, policy, limits, self.strategy)?;
        if self.derive {
            self.earlier = self.last.take().filter(|last| last.terms.is_some());
        }
        self.last = Some(CpuDiagnosis {
            mesh: mesh.clone(),
            policy,
            limits,
            diagnostics: diagnostics.clone(),
            boundary: boundary.clone(),
            uses,
            terms: terms.map(std::sync::Arc::new),
        });
        Ok((diagnostics, boundary))
    }

    async fn diagnose_counts(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> Result<CertificateCounts, RepairError> {
        if let Some(derived) = self.derived_for(mesh, limits) {
            return Ok(derived.counts);
        }
        Ok(CertificateCounts::of(&self.diagnose(mesh, policy, limits).await?.0))
    }

    // The diagnosis and the independent host work run side by side on
    // native targets from `SERIAL_BELOW` triangles (both always run; the
    // values are those of the two calls one after the other).
    async fn diagnose_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (
        Result<(MeshRepairDiagnostics, BoundaryAnalysis), RepairError>,
        R,
    ) {
        join_parallel(
            mesh.triangle_count(),
            || run_ready(self.diagnose(mesh, policy, limits)),
            host,
        )
    }

    async fn diagnose_counts_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (Result<CertificateCounts, RepairError>, R) {
        join_parallel(
            mesh.triangle_count(),
            || run_ready(self.diagnose_counts(mesh, policy, limits)),
            host,
        )
    }

    fn removal_hint(
        &mut self,
        previous: &Mesh,
        removed: &[u32],
        current: &Mesh,
        limits: RepairResourceLimits,
    ) {
        // The recount is serial work per triangle near a removed one, the
        // whole-mesh diagnosis parallel work per triangle.
        let max_near = previous.triangle_count() / CPU_DERIVE_NEAR_DIVISOR;
        if !self.derive
            || removed.len() > max_near
            || current.vertex_count() != previous.vertex_count()
            || current.triangle_count() + removed.len() != previous.triangle_count()
        {
            return;
        }
        // Every removed triangle is a duplicate facet of the diagnosis of
        // `previous` (its list is ascending by duplicate triangle).
        let Some(last) = self
            .last
            .as_ref()
            .filter(|last| last.limits == limits && same_storage(&last.mesh, previous))
        else {
            return;
        };
        let duplicates = &last.diagnostics.duplicate_facets;
        if !removed.iter().all(|&triangle| {
            duplicates
                .binary_search_by_key(&triangle, |duplicate| duplicate.duplicate_triangle)
                .is_ok()
        }) {
            return;
        }
        let counts = CertificateCounts::of(&last.diagnostics);
        if let Ok(derived) =
            derive_after_removal(previous, counts, &last.uses, removed, max_near, limits)
        {
            let basis = last
                .terms
                .as_ref()
                .and_then(|terms| basis_after_removal(terms, &last.diagnostics, removed, derived.newly_unreferenced));
            self.remember(DerivedDiagnosis {
                mesh: current.clone(),
                limits,
                counts: derived.counts,
                boundary: derived.boundary,
                uses: derived.uses,
                basis,
            });
        }
    }

    fn fill_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        equal_vertices: usize,
        equal_triangles: usize,
        facts: Option<AppendFacts>,
        limits: RepairResourceLimits,
    ) {
        self.fill = self.derive.then(|| FillStatement {
            previous: previous.clone(),
            next: next.clone(),
            equal_vertices,
            equal_triangles,
            facts,
            limits,
        });
    }

    fn remap_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        old_to_new: Vec<u32>,
        _equal_vertices: usize,
        limits: RepairResourceLimits,
    ) {
        if !self.derive {
            return;
        }
        let Some((counts, uses)) = self.known(previous, limits) else {
            return;
        };
        let max_near = previous.triangle_count() / CPU_DERIVE_NEAR_DIVISOR;
        if let Ok(derived) =
            derive_after_stitch(previous, counts, uses, next, &old_to_new, max_near, limits)
        {
            let basis = self
                .known_basis(previous, limits)
                .and_then(|(_, _, basis)| basis_after_stitch(&basis, &derived));
            self.remember(DerivedDiagnosis {
                mesh: next.clone(),
                limits,
                counts: derived.counts,
                boundary: derived.boundary,
                uses: derived.uses,
                basis,
            });
        }
    }

    async fn boundaries(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> Result<BoundaryAnalysis, RepairError> {
        if let Some(derived) = self.derived_for(mesh, limits) {
            return Ok(derived.boundary.clone());
        }
        // The boundary table does not depend on the self-intersection policy.
        if let Some(last) = self.cached(mesh, None, limits) {
            return Ok(last.boundary.clone());
        }
        analyze_boundaries(mesh.triangles(), limits, self.strategy)
    }

    async fn boundaries_with_totals(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> Result<(BoundaryAnalysis, Option<[usize; 3]>), RepairError> {
        if let Some(derived) = self.derived_for(mesh, limits) {
            let counts = derived.counts;
            return Ok((
                derived.boundary.clone(),
                Some([
                    counts.boundary_edges,
                    counts.orientation_conflicts,
                    counts.non_manifold_edges,
                ]),
            ));
        }
        if let Some(last) = self.cached(mesh, None, limits) {
            return Ok((
                last.boundary.clone(),
                Some(edge_totals(&last.diagnostics.topology)),
            ));
        }
        Ok((analyze_boundaries(mesh.triangles(), limits, self.strategy)?, None))
    }
}

// Data-parallel helpers: rayon on native targets, sequential on wasm
// (no threads). Results do not depend on the schedule. Below
// `SERIAL_BELOW` items they run on the calling thread: entering the pool
// from outside costs more than such an input saves (a whole-mesh diagnosis
// of a thousand triangles spent four fifths of its time there).

#[cfg(not(target_arch = "wasm32"))]
const SERIAL_BELOW: usize = 1 << 13;

#[cfg(not(target_arch = "wasm32"))]
fn sort_parallel<T: Ord + Send>(values: &mut [T]) {
    if values.len() < SERIAL_BELOW {
        values.sort_unstable();
    } else {
        values.par_sort_unstable();
    }
}

#[cfg(target_arch = "wasm32")]
fn sort_parallel<T: Ord + Send>(values: &mut [T]) {
    values.sort_unstable();
}

#[cfg(not(target_arch = "wasm32"))]
fn map_indices_parallel<U: Send>(count: usize, map: impl Fn(usize) -> U + Sync + Send) -> Vec<U> {
    if count < SERIAL_BELOW {
        (0..count).map(map).collect()
    } else {
        (0..count).into_par_iter().map(map).collect()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn for_each_index_parallel(count: usize, visit: impl Fn(usize) + Sync + Send) {
    if count < SERIAL_BELOW {
        (0..count).for_each(visit);
    } else {
        (0..count).into_par_iter().with_min_len(4096).for_each(visit);
    }
}

#[cfg(target_arch = "wasm32")]
fn for_each_index_parallel(count: usize, visit: impl Fn(usize) + Sync + Send) {
    (0..count).for_each(visit);
}

/// `(left(), right())`, side by side on native targets when the work
/// covers at least `SERIAL_BELOW` items.
#[cfg(not(target_arch = "wasm32"))]
fn join_parallel<A: Send, B: Send>(
    items: usize,
    left: impl FnOnce() -> A + Send,
    right: impl FnOnce() -> B + Send,
) -> (A, B) {
    if items < SERIAL_BELOW {
        (left(), right())
    } else {
        rayon::join(left, right)
    }
}

#[cfg(target_arch = "wasm32")]
fn join_parallel<A: Send, B: Send>(
    _items: usize,
    left: impl FnOnce() -> A + Send,
    right: impl FnOnce() -> B + Send,
) -> (A, B) {
    (left(), right())
}

#[cfg(target_arch = "wasm32")]
fn map_indices_parallel<U: Send>(count: usize, map: impl Fn(usize) -> U + Sync + Send) -> Vec<U> {
    (0..count).map(map).collect()
}

/// Items below which a cheap per-item scan or map (a filter or an index
/// remap over the triangles) stays on the calling thread: below it the pool
/// round trip costs more than the scan (`benchmarks/reports/GPU_REPAIR_SCREEN.md`,
/// holds `w15p8` and `w15p9`).
#[cfg(not(target_arch = "wasm32"))]
const SCAN_SERIAL_BELOW: usize = 1 << 16;

/// [`map_indices_parallel`] for a cheap map (see [`SCAN_SERIAL_BELOW`]).
#[cfg(not(target_arch = "wasm32"))]
fn map_cheap<U: Send>(count: usize, map: impl Fn(usize) -> U + Sync + Send) -> Vec<U> {
    if count < SCAN_SERIAL_BELOW {
        (0..count).map(map).collect()
    } else {
        (0..count).into_par_iter().map(map).collect()
    }
}

#[cfg(target_arch = "wasm32")]
fn map_cheap<U: Send>(count: usize, map: impl Fn(usize) -> U + Sync + Send) -> Vec<U> {
    (0..count).map(map).collect()
}

/// Items `0..count` passing `test`, with per-worker scratch state.
#[cfg(not(target_arch = "wasm32"))]
fn count_parallel<S>(
    count: usize,
    scratch: impl Fn() -> S + Sync + Send,
    test: impl Fn(&mut S, usize) -> bool + Sync + Send,
) -> usize {
    if count < SERIAL_BELOW {
        let mut state = scratch();
        return (0..count).filter(|&index| test(&mut state, index)).count();
    }
    (0..count)
        .into_par_iter()
        .map_init(scratch, |state, index| usize::from(test(state, index)))
        .sum()
}

#[cfg(target_arch = "wasm32")]
fn count_parallel<S>(
    count: usize,
    scratch: impl Fn() -> S + Sync + Send,
    test: impl Fn(&mut S, usize) -> bool + Sync + Send,
) -> usize {
    let mut state = scratch();
    (0..count).filter(|&index| test(&mut state, index)).count()
}

/// Same positions (bitwise) and triangles.
fn same_geometry(left: &Mesh, right: &Mesh) -> bool {
    left.vertex_count() == right.vertex_count()
        && left.triangle_count() == right.triangle_count()
        && (std::ptr::eq(left.triangles().as_ptr(), right.triangles().as_ptr())
            || left.triangles() == right.triangles())
        && (std::ptr::eq(left.vertices().as_ptr(), right.vertices().as_ptr())
            || left
                .vertices()
                .iter()
                .zip(right.vertices())
                .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)))
}

/// Runs a future that never waits (every CPU diagnoser call is ready).
fn run_ready<T>(future: impl std::future::Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut context) {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => unreachable!("the CPU repair diagnoser never waits"),
    }
}

/// Runs the complete structural/geometry diagnosis without constructing mesh
/// or provenance output. This is the preferred low-allocation inspection path.
pub fn diagnose_mesh_repair(
    mesh: &Mesh,
    self_intersections: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
) -> Result<MeshRepairDiagnostics, RepairError> {
    limit("vertices", mesh.vertex_count(), limits.max_vertices)?;
    limit("triangles", mesh.triangle_count(), limits.max_triangles)?;
    checked_u32(mesh.vertex_count())?;
    checked_u32(mesh.triangle_count())?;
    diagnose_mesh_with_strategy(
        mesh,
        self_intersections,
        limits,
        BoundaryIndexStrategy::SortedEvents,
    )
}


fn repair_mesh_with_strategy(
    mesh: &Mesh,
    options: MeshRepairOptions,
    strategy: BoundaryIndexStrategy,
) -> Result<MeshRepairResult, RepairError> {
    run_ready(repair_mesh_with(
        mesh,
        options,
        &mut CpuRepairDiagnoser::new(strategy),
    ))
}

/// Per-phase wall times of one repair, printed to stderr when the
/// environment variable `CRATER_TRACE_REPAIR` is set (native only).
/// Diagnoser time is accumulated separately, so every phase is reported as
/// `total (of which diagnoser)`.
#[derive(Clone, Copy)]
struct HostClock(#[cfg(not(target_arch = "wasm32"))] Option<std::time::Instant>);

impl HostClock {
    /// The same clock (enabled or not) started now.
    fn restart(self) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        return HostClock(self.0.map(|_| std::time::Instant::now()));
        #[cfg(target_arch = "wasm32")]
        self
    }

    fn elapsed_ms(self) -> Option<f64> {
        #[cfg(not(target_arch = "wasm32"))]
        return self.0.map(|start| start.elapsed().as_secs_f64() * 1000.0);
        #[cfg(target_arch = "wasm32")]
        None
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct RepairTrace {
    #[cfg(not(target_arch = "wasm32"))]
    enabled: Option<(std::time::Instant, std::time::Instant)>,
    /// The last phase mark or step inside a phase.
    #[cfg(not(target_arch = "wasm32"))]
    step_last: Option<std::time::Instant>,
    phases: Vec<(&'static str, f64, f64)>,
    diagnoser_ms: f64,
    phase_diagnoser_ms: f64,
}

impl RepairTrace {
    fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            enabled: crate::screen_env::is_set("CRATER_TRACE_REPAIR").then(|| {
                let now = std::time::Instant::now();
                (now, now)
            }),
            #[cfg(not(target_arch = "wasm32"))]
            step_last: None,
            phases: Vec::new(),
            diagnoser_ms: 0.0,
            phase_diagnoser_ms: 0.0,
        }
    }

    fn mark(&mut self, phase: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((_, last)) = self.enabled.as_mut() {
            let now = std::time::Instant::now();
            let ms = (now - *last).as_secs_f64() * 1000.0;
            *last = now;
            self.step_last = Some(now);
            self.phases.push((phase, ms, self.phase_diagnoser_ms));
            self.phase_diagnoser_ms = 0.0;
        }
        let _ = phase;
    }

    /// A step inside the current phase: the wall time since the last step
    /// or phase mark (reported as `{name ms}`, not part of the phase sums).
    fn step(&mut self, name: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((start, _)) = self.enabled {
            let now = std::time::Instant::now();
            let ms = (now - self.step_last.unwrap_or(start)).as_secs_f64() * 1000.0;
            self.step_last = Some(now);
            self.phases.push((name, ms, -2.0));
        }
        let _ = name;
    }

    /// A clock for host work run inside an overlapped diagnosis.
    fn host_clock(&self) -> HostClock {
        #[cfg(not(target_arch = "wasm32"))]
        return HostClock(self.enabled.map(|_| std::time::Instant::now()));
        #[cfg(target_arch = "wasm32")]
        HostClock()
    }

    /// Records the wall time of host work that overlapped a diagnosis
    /// (reported as `[name ms]`, not part of the phase sums).
    fn host(&mut self, name: &'static str, ms: Option<f64>) {
        if let Some(ms) = ms {
            self.phases.push((name, ms, -1.0));
        }
    }

    fn report(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((start, _)) = self.enabled {
            let total = start.elapsed().as_secs_f64() * 1000.0;
            let mut line = format!(
                "repair trace: total {total:.2} ms (diagnoser {:.2})",
                self.diagnoser_ms
            );
            for (phase, ms, diagnoser) in &self.phases {
                if *diagnoser < -1.5 {
                    line.push_str(&format!("; {{{phase} {ms:.2}}}"));
                } else if *diagnoser < 0.0 {
                    line.push_str(&format!("; [{phase} {ms:.2}]"));
                } else {
                    line.push_str(&format!("; {phase} {ms:.2} ({diagnoser:.2})"));
                }
            }
            eprintln!("{line}");
        }
    }
}

/// A diagnoser that adds its call times to a [`RepairTrace`].
struct TracedDiagnoser<'a, D> {
    inner: &'a mut D,
    trace: RepairTrace,
}

impl<D> TracedDiagnoser<'_, D> {
    #[cfg(not(target_arch = "wasm32"))]
    fn start(&self) -> Option<std::time::Instant> {
        self.trace.enabled.map(|_| std::time::Instant::now())
    }

    #[cfg(target_arch = "wasm32")]
    fn start(&self) -> Option<()> {
        None
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn stop(&mut self, start: Option<std::time::Instant>) {
        if let Some(start) = start {
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            self.trace.diagnoser_ms += ms;
            self.trace.phase_diagnoser_ms += ms;
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn stop(&mut self, _: Option<()>) {}
}

impl<D: RepairDiagnoser> RepairDiagnoser for TracedDiagnoser<'_, D> {
    type Error = D::Error;

    async fn diagnose(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> Result<(MeshRepairDiagnostics, BoundaryAnalysis), Self::Error> {
        let start = self.start();
        let result = self.inner.diagnose(mesh, policy, limits).await;
        self.stop(start);
        result
    }

    async fn diagnose_counts(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
    ) -> Result<CertificateCounts, Self::Error> {
        let start = self.start();
        let result = self.inner.diagnose_counts(mesh, policy, limits).await;
        self.stop(start);
        result
    }

    async fn boundaries(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> Result<BoundaryAnalysis, Self::Error> {
        let start = self.start();
        let result = self.inner.boundaries(mesh, limits).await;
        self.stop(start);
        result
    }

    fn remap_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        old_to_new: Vec<u32>,
        equal_vertices: usize,
        limits: RepairResourceLimits,
    ) {
        let start = self.start();
        self.inner.remap_hint(previous, next, old_to_new, equal_vertices, limits);
        self.stop(start);
    }

    fn append_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        equal_vertices: usize,
        equal_triangles: usize,
    ) {
        self.inner.append_hint(previous, next, equal_vertices, equal_triangles);
    }

    fn fill_hint(
        &mut self,
        previous: &Mesh,
        next: &Mesh,
        equal_vertices: usize,
        equal_triangles: usize,
        facts: Option<AppendFacts>,
        limits: RepairResourceLimits,
    ) {
        self.inner
            .fill_hint(previous, next, equal_vertices, equal_triangles, facts, limits);
    }

    fn removal_hint(
        &mut self,
        previous: &Mesh,
        removed: &[u32],
        current: &Mesh,
        limits: RepairResourceLimits,
    ) {
        let start = self.start();
        self.inner.removal_hint(previous, removed, current, limits);
        self.stop(start);
    }

    async fn diagnose_counts_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (Result<CertificateCounts, Self::Error>, R) {
        let start = self.start();
        let result = self
            .inner
            .diagnose_counts_overlapped(mesh, policy, limits, host)
            .await;
        self.stop(start);
        result
    }

    fn trace_step(&mut self, step: &'static str) {
        self.trace.step(step);
    }

    async fn boundaries_with_totals(
        &mut self,
        mesh: &Mesh,
        limits: RepairResourceLimits,
    ) -> Result<(BoundaryAnalysis, Option<[usize; 3]>), Self::Error> {
        let start = self.start();
        let result = self.inner.boundaries_with_totals(mesh, limits).await;
        self.stop(start);
        result
    }

    async fn diagnose_overlapped<R: Send>(
        &mut self,
        mesh: &Mesh,
        policy: SelfIntersectionPolicy,
        limits: RepairResourceLimits,
        host: impl FnOnce() -> R + Send,
    ) -> (
        Result<(MeshRepairDiagnostics, BoundaryAnalysis), Self::Error>,
        R,
    ) {
        let start = self.start();
        let result = self.inner.diagnose_overlapped(mesh, policy, limits, host).await;
        self.stop(start);
        result
    }
}

/// The repair pipeline over any exact diagnoser.
pub(crate) async fn repair_mesh_with<D: RepairDiagnoser>(
    mesh: &Mesh,
    options: MeshRepairOptions,
    diagnoser: &mut D,
) -> Result<MeshRepairResult, D::Error> {
    let mut traced = TracedDiagnoser {
        inner: diagnoser,
        trace: RepairTrace::new(),
    };
    let result = repair_mesh_traced(mesh, options, &mut traced, ProvenanceForm::Expanded).await;
    traced.trace.report();
    Ok(result?.into_result())
}

/// [`repair_mesh_with`] with flat provenance ([`repair_mesh_flat`]).
pub(crate) async fn repair_mesh_flat_with<D: RepairDiagnoser>(
    mesh: &Mesh,
    options: MeshRepairOptions,
    diagnoser: &mut D,
) -> Result<MeshRepairFlatResult, D::Error> {
    let mut traced = TracedDiagnoser {
        inner: diagnoser,
        trace: RepairTrace::new(),
    };
    let result = repair_mesh_traced(mesh, options, &mut traced, ProvenanceForm::Flat).await;
    traced.trace.report();
    Ok(result?.into_flat_result())
}

/// Which provenance form a repair builds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProvenanceForm {
    /// The four expanded fields of [`MeshRepairReport`].
    Expanded,
    /// [`FlatRepairProvenance`].
    Flat,
}

enum BuiltProvenance {
    Expanded(RepairProvenance),
    Flat(FlatRepairProvenance),
}

impl BuiltProvenance {
    /// The source triangle of output triangle `index`: `None` past the
    /// end, `Some(None)` for a hole-fill cap.
    fn source_triangle_of(&self, index: usize) -> Option<Option<u32>> {
        match self {
            Self::Expanded(provenance) => {
                provenance
                    .triangle_provenance
                    .get(index)
                    .map(|entry| match entry.origin {
                        RepairTriangleOrigin::Source { source_triangle } => Some(source_triangle),
                        RepairTriangleOrigin::HoleFill { .. } => None,
                    })
            }
            Self::Flat(provenance) => (index < provenance.triangle_count())
                .then(|| provenance.triangle_origins.sources.get(index).copied()),
        }
    }
}

/// A finished repair in either provenance form; every other report field
/// is shared.
struct RepairBuilt {
    mesh: Mesh,
    report: MeshRepairFlatReportCore,
    provenance: BuiltProvenance,
}

struct MeshRepairFlatReportCore {
    options: MeshRepairOptions,
    before: MeshRepairDiagnostics,
    after: MeshRepairDiagnostics,
    boundary_stitch_status: BoundaryStitchStatus,
    boundary_stitches: Vec<BoundaryStitchRecord>,
    hole_fills: Vec<HoleFillRecord>,
    removed_duplicate_facets: Vec<DuplicateFacet>,
    self_intersection_plan: Vec<SelfIntersectionPlanEntry>,
    certification: RepairCertification,
}

impl RepairBuilt {
    fn into_flat_result(self) -> MeshRepairFlatResult {
        let core = self.report;
        let provenance = match self.provenance {
            BuiltProvenance::Flat(provenance) => provenance,
            BuiltProvenance::Expanded(_) => unreachable!("a flat repair builds flat provenance"),
        };
        MeshRepairFlatResult {
            mesh: self.mesh,
            report: MeshRepairFlatReport {
                options: core.options,
                before: core.before,
                after: core.after,
                boundary_stitch_status: core.boundary_stitch_status,
                boundary_stitches: core.boundary_stitches,
                hole_fills: core.hole_fills,
                removed_duplicate_facets: core.removed_duplicate_facets,
                provenance,
                self_intersection_plan: core.self_intersection_plan,
                certification: core.certification,
            },
        }
    }

    fn into_result(self) -> MeshRepairResult {
        let core = self.report;
        let provenance = match self.provenance {
            BuiltProvenance::Expanded(provenance) => provenance,
            BuiltProvenance::Flat(_) => unreachable!("an expanded repair builds expanded provenance"),
        };
        MeshRepairResult {
            mesh: self.mesh,
            report: MeshRepairReport {
                options: core.options,
                before: core.before,
                after: core.after,
                boundary_stitch_status: core.boundary_stitch_status,
                boundary_stitches: core.boundary_stitches,
                hole_fills: core.hole_fills,
                removed_duplicate_facets: core.removed_duplicate_facets,
                vertex_provenance: provenance.vertex_provenance,
                triangle_provenance: provenance.triangle_provenance,
                source_vertex_outputs: provenance.source_vertex_outputs,
                source_triangle_outputs: provenance.source_triangle_outputs,
                self_intersection_plan: core.self_intersection_plan,
                certification: core.certification,
            },
        }
    }
}

async fn repair_mesh_traced<D: RepairDiagnoser>(
    mesh: &Mesh,
    options: MeshRepairOptions,
    diagnoser: &mut TracedDiagnoser<'_, D>,
    form: ProvenanceForm,
) -> Result<RepairBuilt, D::Error> {
    validate_options(mesh, options)?;
    let no_mutation_requested = options.boundary_stitch == BoundaryStitchPolicy::Disabled
        && options.hole_fill == HoleFillPolicy::Disabled
        && options.duplicate_facets != DuplicateFacetPolicy::RemoveCertified;
    // The working copy of the source depends on the source alone, so it is
    // built while the before diagnosis runs; its error (if any) is still
    // returned after the diagnosis and input checks, as before.
    let clock = diagnoser.trace.host_clock();
    let (before, (state, from_source_ms)) = diagnoser
        .diagnose_overlapped(mesh, options.self_intersections, options.limits, || {
            let clock = clock.restart();
            let state = (!no_mutation_requested)
                .then(|| MutableRepairMesh::from_source(mesh, options.limits));
            (state, clock.elapsed_ms())
        })
        .await;
    let (before, _) = before?;
    reject_input_defects(&before, options)?;
    diagnoser.trace.mark("diagnose-before");
    diagnoser.trace.host("from-source", from_source_ms);

    if no_mutation_requested {
        return Ok(finish_identity_repair(mesh, options, before, form)?);
    }

    let mut state = state.expect("built whenever a mutation is requested")?;
    let (removed_duplicate_facets, removed_triangles) =
        if options.duplicate_facets == DuplicateFacetPolicy::RemoveCertified {
            state.remove_duplicate_facets(&before.duplicate_facets)?
        } else {
            (Vec::new(), Vec::new())
        };
    diagnoser.trace.mark("remove-duplicates");

    // The stitch hands over the mesh of the state it leaves (the one it
    // diagnosed), so the hole fill neither copies nor re-compares it.
    let (boundary_stitches, boundary_stitch_status, stitched_mesh) =
        if options.boundary_stitch == BoundaryStitchPolicy::Disabled {
            (Vec::new(), BoundaryStitchStatus::Disabled, None)
        } else {
            let (records, status, current) = state
                .stitch_boundaries(
                    options.boundary_stitch,
                    options.limits,
                    Some((mesh, removed_triangles.as_slice())),
                    diagnoser,
                )
                .await?;
            (records, status, Some(current))
        };
    diagnoser.trace.mark("stitch");
    // The hole fill only appends triangles to the mesh it starts from.
    let fill_base = stitched_mesh
        .clone()
        .map(|base| (base, state.vertices.len(), state.triangles.len()));

    let (hole_fills, fill_facts) = match options.hole_fill {
        HoleFillPolicy::Disabled => (Vec::new(), None),
        HoleFillPolicy::PlanarEarClipping {
            max_edges_per_hole,
            material,
            unfillable,
        } => {
            state
                .fill_planar_holes(
                    max_edges_per_hole,
                    material,
                    unfillable,
                    options.limits,
                    stitched_mesh,
                    diagnoser,
                )
                .await?
        }
    };

    diagnoser.trace.mark("fill");
    // The output mesh first; its provenance is built while the after
    // diagnosis runs (a provenance error still comes first, as when the
    // two ran one after the other).
    let (output_mesh, provenance) = state.finish_mesh()?;
    if let Some((base, vertices, triangles)) = &fill_base {
        diagnoser.append_hint(base, &output_mesh, *vertices, *triangles);
        diagnoser.fill_hint(
            base,
            &output_mesh,
            *vertices,
            *triangles,
            fill_facts,
            options.limits,
        );
    }
    drop(fill_base);
    diagnoser.trace.mark("finish-mesh");
    let clock = diagnoser.trace.host_clock();
    let (after, (provenance, provenance_ms)) = diagnoser
        .diagnose_overlapped(
            &output_mesh,
            options.self_intersections,
            options.limits,
            || {
                let clock = clock.restart();
                let built = match form {
                    ProvenanceForm::Expanded => provenance.finish(mesh).map(BuiltProvenance::Expanded),
                    ProvenanceForm::Flat => provenance.finish_flat(mesh).map(BuiltProvenance::Flat),
                };
                (built, clock.elapsed_ms())
            },
        )
        .await;
    diagnoser.trace.host("provenance", provenance_ms);
    let provenance = provenance?;
    let (after, _) = after?;
    diagnoser.trace.mark("diagnose-after-and-provenance");
    let geometry_moved = boundary_stitches
        .iter()
        .any(|stitch| stitch.maximum_distance > 0.0);
    enforce_no_unrequested_regression(
        &before,
        &after,
        &|index| provenance.source_triangle_of(index),
        geometry_moved,
    )?;

    let actionable = after.self_intersections.actionable_count();
    if options.self_intersections == SelfIntersectionPolicy::Reject && actionable != 0 {
        return Err(RepairError::SelfIntersections { count: actionable }.into());
    }
    let self_intersection_plan = build_self_intersection_plan(&after, &removed_duplicate_facets);
    let certification = certification_for(&after);
    diagnoser.trace.mark("regression-and-plan");

    Ok(RepairBuilt {
        mesh: output_mesh,
        report: MeshRepairFlatReportCore {
            options,
            before,
            after,
            boundary_stitch_status,
            boundary_stitches,
            hole_fills,
            removed_duplicate_facets,
            self_intersection_plan,
            certification,
        },
        provenance,
    })
}

fn finish_identity_repair(
    mesh: &Mesh,
    options: MeshRepairOptions,
    diagnostics: MeshRepairDiagnostics,
    form: ProvenanceForm,
) -> Result<RepairBuilt, RepairError> {
    let actionable = diagnostics.self_intersections.actionable_count();
    if options.self_intersections == SelfIntersectionPolicy::Reject && actionable != 0 {
        return Err(RepairError::SelfIntersections { count: actionable });
    }
    let provenance = match form {
        ProvenanceForm::Expanded => BuiltProvenance::Expanded(identity_provenance(mesh)?),
        ProvenanceForm::Flat => BuiltProvenance::Flat(FlatRepairProvenance::identity(mesh)?),
    };
    let self_intersection_plan = build_self_intersection_plan(&diagnostics, &[]);
    let certification = certification_for(&diagnostics);
    Ok(RepairBuilt {
        mesh: mesh.clone(),
        report: MeshRepairFlatReportCore {
            options,
            before: diagnostics.clone(),
            after: diagnostics,
            boundary_stitch_status: BoundaryStitchStatus::Disabled,
            boundary_stitches: Vec::new(),
            hole_fills: Vec::new(),
            removed_duplicate_facets: Vec::new(),
            self_intersection_plan,
            certification,
        },
        provenance,
    })
}

/// The expanded provenance of an unchanged mesh.
fn identity_provenance(mesh: &Mesh) -> Result<RepairProvenance, RepairError> {
    let mut vertex_provenance = Vec::new();
    let mut triangle_provenance = Vec::new();
    let mut source_vertex_outputs = Vec::new();
    let mut source_triangle_outputs = Vec::new();
    try_reserve(
        &mut vertex_provenance,
        mesh.vertex_count(),
        "identity vertex provenance",
    )?;
    try_reserve(
        &mut triangle_provenance,
        mesh.triangle_count(),
        "identity triangle provenance",
    )?;
    try_reserve(
        &mut source_vertex_outputs,
        mesh.vertex_count(),
        "identity source vertex outputs",
    )?;
    try_reserve(
        &mut source_triangle_outputs,
        mesh.triangle_count(),
        "identity source triangle outputs",
    )?;
    for vertex in 0..mesh.vertex_count() {
        let vertex = checked_u32(vertex)?;
        vertex_provenance.push(RepairVertexProvenance {
            output_vertex: vertex,
            contributions: vec![RepairVertexContribution {
                source_vertex: vertex,
                weight: 1.0,
            }],
        });
        source_vertex_outputs.push(vec![vertex]);
    }
    for triangle in 0..mesh.triangle_count() {
        let triangle = checked_u32(triangle)?;
        triangle_provenance.push(RepairTriangleProvenance {
            output_triangle: triangle,
            origin: RepairTriangleOrigin::Source {
                source_triangle: triangle,
            },
        });
        source_triangle_outputs.push(vec![triangle]);
    }
    Ok(RepairProvenance {
        vertex_provenance,
        triangle_provenance,
        source_vertex_outputs,
        source_triangle_outputs,
    })
}

fn certification_for(diagnostics: &MeshRepairDiagnostics) -> RepairCertification {
    let topology = &diagnostics.topology;
    let globally_self_intersection_free = matches!(
        diagnostics.self_intersections.status,
        SelfIntersectionDiagnosisStatus::Complete
    ) && diagnostics.exact_degenerate_triangles == 0
        && diagnostics.self_intersections.actionable_count() == 0;
    RepairCertification {
        local_topology_checked: true,
        globally_self_intersection_free,
        closed_oriented_two_manifold: topology.boundary_edges == 0
            && topology.non_manifold_edges == 0
            && topology.orientation_conflicts == 0
            && diagnostics.exact_degenerate_triangles == 0
            && diagnostics.disconnected_vertex_fans == 0
            && diagnostics.duplicate_facets.is_empty()
            && globally_self_intersection_free,
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn diagnose_mesh_repair_reference_for_test(
    mesh: &Mesh,
    self_intersections: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
) -> Result<MeshRepairDiagnostics, RepairError> {
    limit("vertices", mesh.vertex_count(), limits.max_vertices)?;
    limit("triangles", mesh.triangle_count(), limits.max_triangles)?;
    checked_u32(mesh.vertex_count())?;
    checked_u32(mesh.triangle_count())?;
    diagnose_mesh_with_strategy(
        mesh,
        self_intersections,
        limits,
        BoundaryIndexStrategy::OrderedMap,
    )
}

fn validate_options(mesh: &Mesh, options: MeshRepairOptions) -> Result<(), RepairError> {
    if let BoundaryStitchPolicy::WithinDistance { max_distance } = options.boundary_stitch
        && (!max_distance.is_finite() || max_distance <= 0.0)
    {
        return Err(RepairError::InvalidOption(
            "boundary stitch max_distance must be finite and positive",
        ));
    }
    if let HoleFillPolicy::PlanarEarClipping {
        max_edges_per_hole, ..
    } = options.hole_fill
        && max_edges_per_hole < 3
    {
        return Err(RepairError::InvalidOption(
            "max_edges_per_hole must be at least three",
        ));
    }
    limit("vertices", mesh.vertex_count(), options.limits.max_vertices)?;
    limit(
        "triangles",
        mesh.triangle_count(),
        options.limits.max_triangles,
    )?;
    let initial_provenance = mesh
        .vertex_count()
        .checked_add(mesh.triangle_count())
        .ok_or(RepairError::ResourceLimit {
            resource: "provenance contributions",
            required: usize::MAX,
            limit: options.limits.max_provenance_contributions,
        })?;
    limit(
        "provenance contributions",
        initial_provenance,
        options.limits.max_provenance_contributions,
    )?;
    checked_u32(mesh.vertex_count())?;
    checked_u32(mesh.triangle_count())?;
    Ok(())
}

fn reject_input_defects(
    diagnostics: &MeshRepairDiagnostics,
    options: MeshRepairOptions,
) -> Result<(), RepairError> {
    reject_count(
        "non-manifold edge",
        diagnostics.topology.non_manifold_edges,
        options.non_manifold_edges,
    )?;
    reject_count(
        "orientation conflict",
        diagnostics.topology.orientation_conflicts,
        options.orientation_conflicts,
    )?;
    reject_count(
        "degenerate triangle",
        diagnostics.exact_degenerate_triangles,
        options.degenerate_triangles,
    )?;
    reject_count(
        "disconnected vertex fan",
        diagnostics.disconnected_vertex_fans,
        options.disconnected_vertex_fans,
    )?;
    if options.duplicate_facets == DuplicateFacetPolicy::Reject
        && !diagnostics.duplicate_facets.is_empty()
    {
        return Err(RepairError::RejectedInputDefect {
            defect: "duplicate facet",
            count: diagnostics.duplicate_facets.len(),
        });
    }
    Ok(())
}

fn reject_count(
    defect: &'static str,
    count: usize,
    policy: InputDefectPolicy,
) -> Result<(), RepairError> {
    if count != 0 && policy == InputDefectPolicy::Reject {
        return Err(RepairError::RejectedInputDefect { defect, count });
    }
    Ok(())
}

pub(crate) fn limit(resource: &'static str, required: usize, maximum: usize) -> Result<(), RepairError> {
    if required > maximum {
        Err(RepairError::ResourceLimit {
            resource,
            required,
            limit: maximum,
        })
    } else {
        Ok(())
    }
}

pub(crate) fn checked_u32(count: usize) -> Result<u32, RepairError> {
    u32::try_from(count).map_err(|_| RepairError::IndexCapacity)
}

pub(crate) fn try_reserve<T>(
    vector: &mut Vec<T>,
    additional: usize,
    collection: &'static str,
) -> Result<(), RepairError> {
    let final_len = vector
        .len()
        .checked_add(additional)
        .ok_or(RepairError::Allocation { collection })?;
    if final_len > isize::MAX as usize / size_of::<T>().max(1) {
        return Err(RepairError::Allocation { collection });
    }
    vector
        .try_reserve(additional)
        .map_err(|_| RepairError::Allocation { collection })
}

fn diagnose_mesh_with_strategy(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    strategy: BoundaryIndexStrategy,
) -> Result<MeshRepairDiagnostics, RepairError> {
    Ok(diagnose_mesh_with_boundaries(mesh, self_policy, limits, strategy)?.0)
}

pub(crate) fn diagnose_mesh_with_boundaries(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    strategy: BoundaryIndexStrategy,
) -> Result<(MeshRepairDiagnostics, BoundaryAnalysis), RepairError> {
    let (diagnostics, boundary, _) = diagnose_mesh_with_uses(mesh, self_policy, limits, strategy)?;
    Ok((diagnostics, boundary))
}

/// [`diagnose_mesh_with_boundaries`], and the boundary uses its boundary
/// table was traced from.
pub(crate) fn diagnose_mesh_with_uses(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    strategy: BoundaryIndexStrategy,
) -> Result<(MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>), RepairError> {
    if strategy == BoundaryIndexStrategy::SortedEvents
        && let Some(result) = by_buckets::diagnose_by_buckets(mesh, self_policy, limits)
    {
        return result;
    }
    diagnose_mesh_with_uses_sorted(mesh, self_policy, limits, strategy)
}

/// [`diagnose_mesh_with_uses`] by sorted edge events and separate passes:
/// the reference of the bucket diagnosis, and its fallback for meshes past
/// its index range.
pub(crate) fn diagnose_mesh_with_uses_sorted(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    strategy: BoundaryIndexStrategy,
) -> Result<(MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>), RepairError> {
    let uses = match strategy {
        BoundaryIndexStrategy::SortedEvents => boundary_uses_sorted(mesh.triangles())?,
        BoundaryIndexStrategy::OrderedMap => boundary_uses_ordered(mesh.triangles())?,
    };
    limit("boundary edges", uses.len(), limits.max_boundary_edges)?;
    let boundary = trace_boundary_uses(uses.clone())?;
    let duplicate_facets = diagnose_duplicates(mesh)?;
    let disconnected_vertex_fans = disconnected_vertex_fans(mesh)?;
    let self_intersections = diagnose_self_intersections(mesh, self_policy, limits)?;
    let topology = mesh.topology_report();
    let geometry = geometry_diagnostics(mesh);
    let exact_degenerate_triangles = exact_degenerate_triangle_count(mesh);
    let diagnostics = MeshRepairDiagnostics {
        topology,
        geometry,
        exact_degenerate_triangles,
        boundary_loops: boundary.loops.len(),
        open_boundary_trails: boundary.open_trails,
        disconnected_vertex_fans,
        duplicate_facets,
        self_intersections,
    };
    Ok((diagnostics, boundary, uses))
}

fn geometry_diagnostics(mesh: &Mesh) -> RepairGeometryDiagnostics {
    let bounds = mesh.bounds();
    let mut surface_area = 0.0_f64;
    let mut minimum_triangle_area = f64::INFINITY;
    let mut maximum_triangle_area = 0.0_f64;
    for &[a, b, c] in mesh.triangles() {
        let area = triangle_area(
            mesh.vertices()[a as usize],
            mesh.vertices()[b as usize],
            mesh.vertices()[c as usize],
        );
        surface_area += area;
        minimum_triangle_area = minimum_triangle_area.min(area);
        maximum_triangle_area = maximum_triangle_area.max(area);
    }
    RepairGeometryDiagnostics {
        surface_area,
        minimum_triangle_area: if minimum_triangle_area.is_finite() {
            minimum_triangle_area
        } else {
            0.0
        },
        maximum_triangle_area,
        bounds_min: bounds.min.to_array(),
        bounds_max: bounds.max.to_array(),
    }
}

pub(crate) fn triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f64 {
    let a = DVec3::from(a.map(f64::from));
    let b = DVec3::from(b.map(f64::from));
    let c = DVec3::from(c.map(f64::from));
    (b - a).cross(c - a).length() * 0.5
}

fn exact_degenerate_triangle_count(mesh: &Mesh) -> usize {
    let triangles = mesh.triangles();
    count_parallel(triangles.len(), || (), |_, triangle| {
        let [a, b, c] = triangles[triangle];
            a == b
                || b == c
                || c == a
                || collinear3(
                    mesh.vertices()[a as usize].map(f64::from),
                    mesh.vertices()[b as usize].map(f64::from),
                    mesh.vertices()[c as usize].map(f64::from),
                )
    })
}

pub(crate) fn analyze_boundaries(
    triangles: &[[u32; 3]],
    limits: RepairResourceLimits,
    strategy: BoundaryIndexStrategy,
) -> Result<BoundaryAnalysis, RepairError> {
    let boundary_uses = match strategy {
        BoundaryIndexStrategy::SortedEvents => boundary_uses_sorted(triangles)?,
        BoundaryIndexStrategy::OrderedMap => boundary_uses_ordered(triangles)?,
    };
    limit(
        "boundary edges",
        boundary_uses.len(),
        limits.max_boundary_edges,
    )?;
    trace_boundary_uses(boundary_uses)
}

pub(crate) fn boundary_uses_sorted(triangles: &[[u32; 3]]) -> Result<Vec<EdgeEvent>, RepairError> {
    let count = triangles
        .len()
        .checked_mul(3)
        .ok_or(RepairError::Allocation {
            collection: "edge events",
        })?;
    let mut events = Vec::new();
    try_reserve(&mut events, count, "edge events")?;
    for (triangle, &[a, b, c]) in triangles.iter().enumerate() {
        let triangle = checked_u32(triangle)?;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            events.push(EdgeEvent {
                vertices: canonical_edge(from, to),
                triangle,
                from,
                to,
            });
        }
    }
    sort_parallel(&mut events);
    let mut boundary = Vec::new();
    try_reserve(&mut boundary, events.len() / 3, "boundary uses")?;
    let mut offset = 0;
    while offset < events.len() {
        let mut end = offset + 1;
        while end < events.len() && events[end].vertices == events[offset].vertices {
            end += 1;
        }
        if end - offset == 1 {
            boundary.push(events[offset]);
        }
        offset = end;
    }
    Ok(boundary)
}

fn boundary_uses_ordered(triangles: &[[u32; 3]]) -> Result<Vec<EdgeEvent>, RepairError> {
    let mut uses = BTreeMap::<[u32; 2], Vec<EdgeEvent>>::new();
    for (triangle, &[a, b, c]) in triangles.iter().enumerate() {
        let triangle = checked_u32(triangle)?;
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let event = EdgeEvent {
                vertices: canonical_edge(from, to),
                triangle,
                from,
                to,
            };
            uses.entry(event.vertices).or_default().push(event);
        }
    }
    let mut boundary = Vec::new();
    for events in uses.values() {
        if events.len() == 1 {
            boundary.push(events[0]);
        }
    }
    Ok(boundary)
}

pub(crate) fn canonical_edge(a: u32, b: u32) -> [u32; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

pub(crate) fn trace_boundary_uses(mut uses: Vec<EdgeEvent>) -> Result<BoundaryAnalysis, RepairError> {
    uses.sort_unstable_by_key(|edge| (edge.from, edge.to, edge.triangle));
    // The uses leaving a vertex are one run of the sorted list, in list
    // order; the uses entering it are counted in a sorted column.
    let mut targets = uses.iter().map(|edge| edge.to).collect::<Vec<u32>>();
    targets.sort_unstable();
    let outgoing = |vertex: u32| {
        uses.partition_point(|edge| edge.from < vertex)..uses.partition_point(|edge| edge.from <= vertex)
    };
    let incoming = |vertex: u32| {
        targets.partition_point(|&to| to <= vertex) - targets.partition_point(|&to| to < vertex)
    };
    let regular = |vertex: u32| outgoing(vertex).len() == 1 && incoming(vertex) == 1;
    let mut visited = vec![false; uses.len()];
    let mut loops = Vec::new();
    let mut open_trails = 0_usize;

    // Irregular starts are counted as trails, never coerced into loops.
    for start in 0..uses.len() {
        if visited[start] || regular(uses[start].from) {
            continue;
        }
        trace_open_boundary(start, &uses, &mut visited);
        open_trails += 1;
    }
    for start in 0..uses.len() {
        if visited[start] {
            continue;
        }
        if !regular(uses[start].from) || !regular(uses[start].to) {
            trace_open_boundary(start, &uses, &mut visited);
            open_trails += 1;
            continue;
        }
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        let mut current = start;
        loop {
            if visited[current] {
                break;
            }
            visited[current] = true;
            vertices.push(uses[current].from);
            triangles.push(uses[current].triangle);
            let next_vertex = uses[current].to;
            let Some(next) = outgoing(next_vertex).next() else {
                open_trails += 1;
                vertices.clear();
                break;
            };
            current = next;
            if current == start {
                break;
            }
        }
        if !vertices.is_empty() && uses[current].from == vertices[0] {
            canonicalize_loop(&mut vertices, &mut triangles);
            loops.push(BoundaryLoop {
                vertices,
                triangles,
            });
        }
    }
    loops.sort_by(|left, right| left.vertices.cmp(&right.vertices));
    Ok(BoundaryAnalysis { loops, open_trails })
}

/// Marks every use reachable from `start` along uses leaving the end of
/// the one before (`uses` sorted by `from`).
fn trace_open_boundary(start: usize, uses: &[EdgeEvent], visited: &mut [bool]) {
    let mut stack = vec![start];
    while let Some(current) = stack.pop() {
        if visited[current] {
            continue;
        }
        visited[current] = true;
        let vertex = uses[current].to;
        let next = uses.partition_point(|edge| edge.from < vertex)
            ..uses.partition_point(|edge| edge.from <= vertex);
        for edge in next.rev() {
            if !visited[edge] {
                stack.push(edge);
            }
        }
    }
}

fn canonicalize_loop(vertices: &mut [u32], triangles: &mut [u32]) {
    let start = vertices
        .iter()
        .enumerate()
        .min_by_key(|&(index, &vertex)| (vertex, index))
        .map_or(0, |entry| entry.0);
    vertices.rotate_left(start);
    triangles.rotate_left(start);
}

pub(crate) fn diagnose_duplicates(mesh: &Mesh) -> Result<Vec<DuplicateFacet>, RepairError> {
    let vertices = mesh.vertices();
    let triangles = mesh.triangles();
    check_index_range(triangles.len())?;
    let oriented = |indices: [u32; 3]| indices.map(|vertex| position_key(vertices[vertex as usize]));
    // (canonical key, triangle) sorted: each key's group starts at its first
    // triangle, which every later member duplicates.
    let mut keys = map_indices_parallel(triangles.len(), |triangle| {
        let mut canonical = oriented(triangles[triangle]);
        canonical.sort_unstable();
        (canonical, triangle as u32)
    });
    sort_parallel(&mut keys);
    let mut duplicates = Vec::new();
    let mut group = 0;
    for index in 1..keys.len() {
        if keys[index].0 != keys[group].0 {
            group = index;
            continue;
        }
        let kept = keys[group].1;
        let triangle = keys[index].1;
        duplicates.push(DuplicateFacet {
            kept_triangle: kept,
            duplicate_triangle: triangle,
            same_winding: cyclic_equal(
                oriented(triangles[triangle as usize]),
                oriented(triangles[kept as usize]),
            ),
        });
    }
    duplicates.sort_unstable_by_key(|duplicate| duplicate.duplicate_triangle);
    Ok(duplicates)
}

/// The `IndexCapacity` error of numbering `count` items with `u32`
/// (indices up to `count - 1`).
fn check_index_range(count: usize) -> Result<(), RepairError> {
    if let Some(last) = count.checked_sub(1) {
        checked_u32(last)?;
    }
    Ok(())
}

fn cyclic_equal<T: Copy + Eq>(left: [T; 3], right: [T; 3]) -> bool {
    left == right
        || left == [right[1], right[2], right[0]]
        || left == [right[2], right[0], right[1]]
}

fn position_key(position: [f32; 3]) -> PositionKey {
    PositionKey(position.map(|component| {
        if component == 0.0 {
            0
        } else {
            component.to_bits()
        }
    }))
}

pub(crate) fn disconnected_vertex_fans(mesh: &Mesh) -> Result<usize, RepairError> {
    let triangles = mesh.triangles();
    let vertex_count = mesh.vertex_count();
    check_index_range(triangles.len())?;
    // Incident triangles per vertex (once per corner, ascending).
    let mut offsets = Vec::new();
    try_reserve(&mut offsets, vertex_count + 1, "vertex fan offsets")?;
    offsets.resize(vertex_count + 1, 0_usize);
    for indices in triangles {
        for &vertex in indices {
            offsets[vertex as usize + 1] += 1;
        }
    }
    for vertex in 0..vertex_count {
        offsets[vertex + 1] += offsets[vertex];
    }
    let mut incident = Vec::new();
    try_reserve(&mut incident, 3 * triangles.len(), "vertex fan incidence")?;
    incident.resize(3 * triangles.len(), 0_u32);
    let mut cursor = offsets[..vertex_count].to_vec();
    for (triangle, indices) in triangles.iter().enumerate() {
        for &vertex in indices {
            incident[cursor[vertex as usize]] = triangle as u32;
            cursor[vertex as usize] += 1;
        }
    }
    drop(cursor);
    // Two incident triangles of a vertex are adjacent through the vertex
    // exactly when they share another vertex (every vertex pair of a
    // triangle is one of its edges); a fan is disconnected when that graph
    // has several components.
    let disconnected = count_parallel(
        vertex_count,
        || (Vec::<u32>::new(), Vec::<(u32, u32)>::new(), Vec::<u32>::new()),
        |(fan, links, parent), vertex| {
            let corners = &incident[offsets[vertex]..offsets[vertex + 1]];
            if corners.len() <= 1 {
                return false;
            }
            fan.clear();
            fan.extend_from_slice(corners);
            fan.dedup();
            fan_is_disconnected(vertex, fan, triangles, links, parent)
        },
    );
    Ok(disconnected)
}

/// Whether the triangles `fan` around `vertex` (each once, ascending) form
/// several fans: two of them are adjacent through the vertex exactly when
/// they share another vertex. `links` and `parent` are scratch.
fn fan_is_disconnected(
    vertex: usize,
    fan: &[u32],
    triangles: &[[u32; 3]],
    links: &mut Vec<(u32, u32)>,
    parent: &mut Vec<u32>,
) -> bool {
    if fan.len() <= 1 {
        return false;
    }
    links.clear();
    for (local, &triangle) in fan.iter().enumerate() {
        for other in triangles[triangle as usize] {
            if other as usize != vertex {
                links.push((other, local as u32));
            }
        }
    }
    links.sort_unstable();
    parent.clear();
    parent.extend(0..fan.len() as u32);
    let mut components = fan.len();
    for pair in links.windows(2) {
        if pair[0].0 == pair[1].0 {
            let a = local_root(parent, pair[0].1);
            let b = local_root(parent, pair[1].1);
            if a != b {
                parent[a.max(b) as usize] = a.min(b);
                components -= 1;
            }
        }
    }
    components != 1
}

/// The stitch-certificate counts and the boundary table of `mesh` without
/// its triangles `removed`, from the counts and the boundary uses of `mesh`
/// itself. `removed` is ascending and every entry is a duplicate facet of
/// the diagnosis of `mesh` (a later member of its position class).
///
/// Removing triangles changes the counts only locally. With `M` the
/// vertices of the removed triangles:
/// - an edge changes its use count only when a removed triangle uses it, so
///   both its ends are in `M`; every use of such an edge is in a triangle
///   that touches `M`;
/// - a vertex fan changes only at a vertex of `M`;
/// - the exact zero-area count drops by the removed zero-area triangles;
/// - every removed triangle is a later member of its class, so the
///   duplicate count drops by one per removed triangle.
///
/// So one scan collects the triangles that touch `M`, and the edge classes
/// and fans of `M` are recounted before and after with the rules of the
/// whole-mesh diagnosis. `None` when the result is not available this way
/// (the caller then diagnoses the whole mesh, which also reports the
/// boundary-edge limit).
///
/// The recount is serial work per triangle that touches `M`, so it pays
/// only while those are few: with more than `max_near` of them (a mesh
/// with many duplicates, a doubled surface) the result is `None` and the
/// whole-mesh diagnosis runs, as it did before this derivation existed.
/// The third value is the boundary uses of the reduced mesh (those its
/// boundary table is traced from).
pub(crate) fn derive_counts_after_removal(
    mesh: &Mesh,
    counts: CertificateCounts,
    boundary_uses: &[EdgeEvent],
    removed: &[u32],
    max_near: usize,
    limits: RepairResourceLimits,
) -> Result<(CertificateCounts, BoundaryAnalysis, Vec<EdgeEvent>), NotDerived> {
    derive_after_removal(mesh, counts, boundary_uses, removed, max_near, limits)
        .map(|derived| (derived.counts, derived.boundary, derived.uses))
}

/// [`derive_counts_after_removal`] with what the diagnosis after a hole
/// fill also needs.
pub(crate) struct RemovalDerived {
    pub(crate) counts: CertificateCounts,
    pub(crate) boundary: BoundaryAnalysis,
    pub(crate) uses: Vec<EdgeEvent>,
    /// The vertices that lost their last triangle. Only a vertex of a
    /// removed triangle can, and the recount holds every triangle around
    /// those, so this is the change of the unreferenced-vertex count.
    pub(crate) newly_unreferenced: usize,
}

pub(crate) fn derive_after_removal(
    mesh: &Mesh,
    counts: CertificateCounts,
    boundary_uses: &[EdgeEvent],
    removed: &[u32],
    max_near: usize,
    limits: RepairResourceLimits,
) -> Result<RemovalDerived, NotDerived> {
    let mut too_many_near = false;
    derive_counts_after_removal_within(
        mesh,
        counts,
        boundary_uses,
        removed,
        max_near,
        limits,
        &mut too_many_near,
    )
    .ok_or(if too_many_near {
        NotDerived::TooManyNear
    } else {
        NotDerived::Unavailable
    })
}

/// Why [`derive_counts_after_removal`] has no result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotDerived {
    /// More than `max_near` triangles touch a removed one: the recount
    /// would cost more than the whole-mesh diagnosis.
    TooManyNear,
    /// A count would underflow, the uses do not add up, the removal list
    /// is not ascending and in range, or the boundary-edge limit is
    /// exceeded.
    Unavailable,
}

fn derive_counts_after_removal_within(
    mesh: &Mesh,
    counts: CertificateCounts,
    boundary_uses: &[EdgeEvent],
    removed: &[u32],
    max_near: usize,
    limits: RepairResourceLimits,
    too_many_near: &mut bool,
) -> Option<RemovalDerived> {
    use fill_index::{EdgeState, PositionHashBuilder, direction, edge_class, edge_key};
    let triangles = mesh.triangles();
    let vertices = mesh.vertices();
    if removed.windows(2).any(|pair| pair[0] >= pair[1])
        || removed.last().is_some_and(|&last| last as usize >= triangles.len())
    {
        return None;
    }
    // Every removed triangle touches `M`.
    if removed.len() > max_near {
        *too_many_near = true;
        return None;
    }
    let mut member = vec![false; vertices.len()];
    for &triangle in removed {
        for vertex in triangles[triangle as usize] {
            member[vertex as usize] = true;
        }
    }
    // The triangles that touch `M`, ascending.
    let near: Vec<u32> = if removed.is_empty() {
        Vec::new()
    } else {
        triangles_where(triangles, |triangle| {
            triangle.iter().any(|&vertex| member[vertex as usize])
        })
    };
    if near.len() > max_near {
        *too_many_near = true;
        return None;
    }
    let is_removed = |triangle: u32| removed.binary_search(&triangle).is_ok();
    // Per edge between vertices of `M`: its uses before, its uses after and
    // one surviving use. Per vertex of `M`: its triangles, ascending.
    let mut edges = std::collections::HashMap::<u64, (EdgeState, EdgeState, EdgeEvent), _>::with_hasher(
        PositionHashBuilder::new(),
    );
    let mut fans = BTreeMap::<u32, Vec<u32>>::new();
    for &index in &near {
        let [a, b, c] = triangles[index as usize];
        let kept = !is_removed(index);
        for (from, to) in [(a, b), (b, c), (c, a)] {
            if !(member[from as usize] && member[to as usize]) {
                continue;
            }
            let event = EdgeEvent {
                vertices: canonical_edge(from, to),
                triangle: index,
                from,
                to,
            };
            let entry = edges
                .entry(edge_key(from, to))
                .or_insert((EdgeState::default(), EdgeState::default(), event));
            entry.0.count += 1;
            entry.0.balance += direction(from, to);
            if kept {
                entry.1.count += 1;
                entry.1.balance += direction(from, to);
                entry.2 = event;
            }
        }
        for vertex in [a, b, c] {
            if member[vertex as usize] {
                let fan = fans.entry(vertex).or_default();
                if fan.last() != Some(&index) {
                    fan.push(index);
                }
            }
        }
    }
    let mut before = [0_usize; 3];
    let mut after = [0_usize; 3];
    let mut uses = Vec::new();
    for (state_before, state_after, event) in edges.values() {
        let (class_before, class_after) = (edge_class(*state_before), edge_class(*state_after));
        for axis in 0..3 {
            before[axis] += class_before[axis];
            after[axis] += class_after[axis];
        }
        if state_after.count == 1 {
            uses.push(*event);
        }
    }
    // `edge_class` is [boundary, orientation conflict, non-manifold].
    let boundary_edges = counts.boundary_edges.checked_sub(before[0])? + after[0];
    let orientation_conflicts = counts.orientation_conflicts.checked_sub(before[1])? + after[1];
    let non_manifold_edges = counts.non_manifold_edges.checked_sub(before[2])? + after[2];
    let (mut links, mut parent, mut kept_fan) = (Vec::new(), Vec::new(), Vec::new());
    let mut fans_before = 0_usize;
    let mut fans_after = 0_usize;
    let mut newly_unreferenced = 0_usize;
    for (&vertex, fan) in &fans {
        fans_before += usize::from(fan_is_disconnected(
            vertex as usize,
            fan,
            triangles,
            &mut links,
            &mut parent,
        ));
        kept_fan.clear();
        kept_fan.extend(fan.iter().copied().filter(|&triangle| !is_removed(triangle)));
        // `fan` holds every triangle at `vertex` (each touches `M`).
        newly_unreferenced += usize::from(kept_fan.is_empty());
        fans_after += usize::from(fan_is_disconnected(
            vertex as usize,
            &kept_fan,
            triangles,
            &mut links,
            &mut parent,
        ));
    }
    let disconnected_vertex_fans =
        counts.disconnected_vertex_fans.checked_sub(fans_before)? + fans_after;
    let removed_degenerate = removed
        .iter()
        .filter(|&&triangle| {
            let [a, b, c] = triangles[triangle as usize];
            a == b
                || b == c
                || c == a
                || collinear3(
                    vertices[a as usize].map(f64::from),
                    vertices[b as usize].map(f64::from),
                    vertices[c as usize].map(f64::from),
                )
        })
        .count();
    let derived = CertificateCounts {
        boundary_edges,
        non_manifold_edges,
        orientation_conflicts,
        exact_degenerate_triangles: counts.exact_degenerate_triangles.checked_sub(removed_degenerate)?,
        duplicate_facets: counts.duplicate_facets.checked_sub(removed.len())?,
        disconnected_vertex_fans,
    };
    // Boundary uses: those of the unchanged edges, plus the recounted edges
    // left with one use, in the triangle numbering after the removal.
    uses.extend(
        boundary_uses
            .iter()
            .filter(|event| !edges.contains_key(&edge_key(event.from, event.to))),
    );
    if uses.len() != boundary_edges || uses.len() > limits.max_boundary_edges {
        return None;
    }
    for event in &mut uses {
        if is_removed(event.triangle) {
            return None;
        }
        event.triangle -= removed.partition_point(|&triangle| triangle < event.triangle) as u32;
    }
    let boundary = trace_boundary_uses(uses.clone()).ok()?;
    Some(RemovalDerived {
        counts: derived,
        boundary,
        uses,
        newly_unreferenced,
    })
}

/// The indices of the triangles passing `test`, ascending (a parallel scan
/// from `SERIAL_BELOW` triangles on native targets).
fn triangles_where(
    triangles: &[[u32; 3]],
    test: impl Fn(&[u32; 3]) -> bool + Sync + Send,
) -> Vec<u32> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if triangles.len() >= SCAN_SERIAL_BELOW {
            return triangles
                .par_iter()
                .enumerate()
                .with_min_len(4096)
                .filter(|(_, triangle)| test(triangle))
                .map(|(index, _)| index as u32)
                .collect();
        }
    }
    (0..triangles.len() as u32)
        .filter(|&index| test(&triangles[index as usize]))
        .collect()
}

/// The stitch-certificate counts, the boundary table and the boundary uses
/// of `after`, from the counts and the boundary uses of `before`, when
/// `after` is `before` with its vertices merged and renumbered by
/// `old_to_new`: triangle `i` of `after` is triangle `i` of `before` with
/// every index mapped, the new vertices keep the order of their first old
/// vertex, and a vertex that is not merged keeps its position bit for bit
/// (the stitch's average of one member is that member's value:
/// `average_position_of_one_member_keeps_its_bits`). The caller states this
/// from the stitch; the derivation checks what it reads (the triangles it
/// recounts and the positions of the merged vertices).
///
/// With `M` the old vertices that share a new vertex with another one:
/// - an edge keeps its uses and their directions unless one of its ends is
///   in `M` (the map is one to one elsewhere); every use of an edge with an
///   end in `M` is in a triangle that touches `M`;
/// - the fan of a new vertex of `M` is the union of its members' fans, all
///   of them triangles that touch `M`;
/// - the fan of another vertex has the same triangles, and two of them are
///   adjacent exactly when they share another vertex: that changes only
///   when two vertices of its triangles merge with each other. Both are in
///   `M`, so such a vertex shows among the triangles that touch `M`; only
///   then a second scan collects its whole fan;
/// - a triangle that does not touch `M` keeps its corners' distinctness
///   and positions, so its exact zero-area class;
/// - the duplicate count depends on the position classes of the facets
///   alone. It is unchanged when every merged vertex keeps its position
///   key, which is checked; a stitch that moves a position is not derived.
///
pub(crate) fn derive_counts_after_stitch(
    before: &Mesh,
    counts: CertificateCounts,
    boundary_uses: &[EdgeEvent],
    after: &Mesh,
    old_to_new: &[u32],
    max_near: usize,
    limits: RepairResourceLimits,
) -> Result<(CertificateCounts, BoundaryAnalysis, Vec<EdgeEvent>), NotDerived> {
    derive_after_stitch(before, counts, boundary_uses, after, old_to_new, max_near, limits)
        .map(|derived| (derived.counts, derived.boundary, derived.uses))
}

/// [`derive_counts_after_stitch`] with what the diagnosis after a hole
/// fill also needs.
pub(crate) struct StitchDerived {
    pub(crate) counts: CertificateCounts,
    pub(crate) boundary: BoundaryAnalysis,
    pub(crate) uses: Vec<EdgeEvent>,
    /// The triangles that touch `M` (ascending; the numbering is that of
    /// both meshes). Every other triangle keeps its corners' positions bit
    /// for bit, which of its indices are equal and their order, so its
    /// terms in the diagnosis sums (`by_buckets::TriangleTerms`).
    pub(crate) stitched: Vec<u32>,
    /// The vertices of `M` without a triangle in `before`, and the new
    /// vertices of `M` without a triangle in `after`: the unreferenced
    /// count of `after` is that of `before` minus the first plus the second
    /// (the map is one to one outside `M`).
    pub(crate) unreferenced_merged: [usize; 2],
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn derive_after_stitch(
    before: &Mesh,
    counts: CertificateCounts,
    boundary_uses: &[EdgeEvent],
    after: &Mesh,
    old_to_new: &[u32],
    max_near: usize,
    limits: RepairResourceLimits,
) -> Result<StitchDerived, NotDerived> {
    let mut too_many_near = false;
    derive_counts_after_stitch_within(
        before,
        counts,
        boundary_uses,
        after,
        old_to_new,
        max_near,
        limits,
        &mut too_many_near,
    )
    .ok_or(if too_many_near {
        NotDerived::TooManyNear
    } else {
        NotDerived::Unavailable
    })
}

#[allow(clippy::too_many_arguments)]
fn derive_counts_after_stitch_within(
    before: &Mesh,
    counts: CertificateCounts,
    boundary_uses: &[EdgeEvent],
    after: &Mesh,
    old_to_new: &[u32],
    max_near: usize,
    limits: RepairResourceLimits,
    too_many_near: &mut bool,
) -> Option<StitchDerived> {
    use fill_index::{EdgeState, PositionHashBuilder, direction, edge_class, edge_key};
    let (old_vertices, old_triangles) = (before.vertices(), before.triangles());
    let (new_vertices, new_triangles) = (after.vertices(), after.triangles());
    if old_to_new.len() != old_vertices.len() || old_triangles.len() != new_triangles.len() {
        return None;
    }
    // Members per new vertex (saturating: only "more than one" is read).
    let mut members = vec![0_u8; new_vertices.len()];
    let mut any_merged = false;
    for &new in old_to_new {
        let slot = members.get_mut(new as usize)?;
        any_merged |= *slot > 0;
        *slot = slot.saturating_add(1);
    }
    // `M`, per old vertex, and its size.
    let mut merged_count = 0_usize;
    let merged = old_to_new
        .iter()
        .map(|&new| {
            let merged = members[new as usize] > 1;
            merged_count += usize::from(merged);
            merged
        })
        .collect::<Vec<bool>>();
    // The new vertices of `M`.
    let merged_groups = if any_merged {
        members.iter().filter(|&&count| count > 1).count()
    } else {
        0
    };
    drop(members);
    // The triangles that touch `M`, ascending.
    let stitched = if any_merged {
        triangles_where(old_triangles, |triangle| {
            triangle.iter().any(|&vertex| merged[vertex as usize])
        })
    } else {
        Vec::new()
    };
    if stitched.len() > max_near {
        *too_many_near = true;
        return None;
    }
    // Edges with an end in `M`: their uses before (old numbering) and after
    // (new numbering, with one use each for the boundary table).
    let hasher = PositionHashBuilder::new();
    let mut edges_before = std::collections::HashMap::<u64, EdgeState, _>::with_hasher(hasher.clone());
    let mut edges_after =
        std::collections::HashMap::<u64, (EdgeState, EdgeEvent), _>::with_hasher(hasher);
    let exact_degenerate = |[a, b, c]: [u32; 3], vertices: &[[f32; 3]]| {
        a == b
            || b == c
            || c == a
            || collinear3(
                vertices[a as usize].map(f64::from),
                vertices[b as usize].map(f64::from),
                vertices[c as usize].map(f64::from),
            )
    };
    let mut degenerate_before = 0_usize;
    let mut degenerate_after = 0_usize;
    // (vertex, triangle) of the fans of `M`, by old and by new vertex.
    let mut fans_old = Vec::<(u32, u32)>::new();
    let mut fans_new = Vec::<(u32, u32)>::new();
    // (vertex not in `M`, new vertex of a corner in `M`, that old corner),
    // for every triangle that holds both.
    let mut links = Vec::<(u32, u32, u32)>::new();
    for &index in &stitched {
        let old = old_triangles[index as usize];
        let new = new_triangles[index as usize];
        if new != old.map(|vertex| old_to_new[vertex as usize]) {
            return None;
        }
        for corner in 0..3 {
            let (a, b) = (old[corner], old[(corner + 1) % 3]);
            if merged[a as usize] || merged[b as usize] {
                let state = edges_before.entry(edge_key(a, b)).or_default();
                state.count += 1;
                state.balance += direction(a, b);
                let (from, to) = (new[corner], new[(corner + 1) % 3]);
                let event = EdgeEvent {
                    vertices: canonical_edge(from, to),
                    triangle: index,
                    from,
                    to,
                };
                let entry = edges_after
                    .entry(edge_key(from, to))
                    .or_insert((EdgeState::default(), event));
                entry.0.count += 1;
                entry.0.balance += direction(from, to);
            }
            if merged[a as usize] {
                // A merged vertex keeps its position key.
                if position_key(old_vertices[a as usize]) != position_key(new_vertices[new[corner] as usize])
                {
                    return None;
                }
                fans_old.push((a, index));
                fans_new.push((new[corner], index));
            } else {
                for other in 0..3 {
                    if merged[old[other] as usize] {
                        links.push((a, new[other], old[other]));
                    }
                }
            }
        }
        degenerate_before += usize::from(exact_degenerate(old, old_vertices));
        degenerate_after += usize::from(exact_degenerate(new, new_vertices));
    }
    let mut class_before = [0_usize; 3];
    let mut class_after = [0_usize; 3];
    for state in edges_before.values() {
        let class = edge_class(*state);
        for axis in 0..3 {
            class_before[axis] += class[axis];
        }
    }
    let mut uses = Vec::new();
    for (state, event) in edges_after.values() {
        let class = edge_class(*state);
        for axis in 0..3 {
            class_after[axis] += class[axis];
        }
        if state.count == 1 {
            uses.push(*event);
        }
    }
    // `edge_class` is [boundary, orientation conflict, non-manifold].
    let boundary_edges = counts.boundary_edges.checked_sub(class_before[0])? + class_after[0];
    let orientation_conflicts =
        counts.orientation_conflicts.checked_sub(class_before[1])? + class_after[1];
    let non_manifold_edges = counts.non_manifold_edges.checked_sub(class_before[2])? + class_after[2];
    // The vertices outside `M` with two triangle neighbours that merge with
    // each other: their fans may join. Their whole fans take a second scan.
    links.sort_unstable();
    links.dedup();
    let mut joined = links
        .windows(2)
        .filter(|pair| pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1)
        .map(|pair| pair[0].0)
        .collect::<Vec<u32>>();
    joined.dedup();
    let mut fans_joined = Vec::<(u32, u32)>::new();
    if !joined.is_empty() {
        let mut is_joined = vec![false; old_vertices.len()];
        for &vertex in &joined {
            is_joined[vertex as usize] = true;
        }
        let near = triangles_where(old_triangles, |triangle| {
            triangle.iter().any(|&vertex| is_joined[vertex as usize])
        });
        if stitched.len() + near.len() > max_near {
            *too_many_near = true;
            return None;
        }
        for &index in &near {
            let old = old_triangles[index as usize];
            if new_triangles[index as usize] != old.map(|vertex| old_to_new[vertex as usize]) {
                return None;
            }
            for vertex in old {
                if is_joined[vertex as usize] {
                    fans_joined.push((vertex, index));
                }
            }
        }
    }
    let (mut scratch_links, mut parent, mut fan) = (Vec::new(), Vec::new(), Vec::new());
    let mut disconnected = |pairs: &mut Vec<(u32, u32)>, triangles: &[[u32; 3]]| {
        disconnected_fans_of(pairs, triangles, &mut scratch_links, &mut parent, &mut fan)
    };
    let mut fans_before = disconnected(&mut fans_old, old_triangles);
    let mut fans_after = disconnected(&mut fans_new, new_triangles);
    // Both lists are now sorted by vertex. Every triangle at a vertex of
    // `M` is among `stitched`, so a vertex of `M` (old or new) has a
    // triangle exactly when it shows in them.
    let distinct_vertices = |pairs: &[(u32, u32)]| {
        pairs.iter().enumerate().filter(|&(index, pair)| index == 0 || pairs[index - 1].0 != pair.0).count()
    };
    let unreferenced_merged = [
        merged_count - distinct_vertices(&fans_old),
        merged_groups - distinct_vertices(&fans_new),
    ];
    fans_before += disconnected(&mut fans_joined, old_triangles);
    for pair in &mut fans_joined {
        pair.0 = old_to_new[pair.0 as usize];
    }
    fans_after += disconnected(&mut fans_joined, new_triangles);
    let derived = CertificateCounts {
        boundary_edges,
        non_manifold_edges,
        orientation_conflicts,
        exact_degenerate_triangles: counts
            .exact_degenerate_triangles
            .checked_sub(degenerate_before)?
            + degenerate_after,
        duplicate_facets: counts.duplicate_facets,
        disconnected_vertex_fans: counts.disconnected_vertex_fans.checked_sub(fans_before)?
            + fans_after,
    };
    // Boundary uses: those of the edges without an end in `M`, renumbered,
    // plus the recounted edges left with one use.
    for event in boundary_uses {
        let (from, to) = (
            *old_to_new.get(event.from as usize)?,
            *old_to_new.get(event.to as usize)?,
        );
        if !(merged[event.from as usize] || merged[event.to as usize]) {
            uses.push(EdgeEvent {
                vertices: canonical_edge(from, to),
                triangle: event.triangle,
                from,
                to,
            });
        }
    }
    if uses.len() != boundary_edges || uses.len() > limits.max_boundary_edges {
        return None;
    }
    let boundary = trace_boundary_uses(uses.clone()).ok()?;
    Some(StitchDerived {
        counts: derived,
        boundary,
        uses,
        stitched,
        unreferenced_merged,
    })
}

/// The number of vertices in `pairs` (vertex, triangle of its fan; any
/// order, repeats allowed) whose fan is disconnected.
fn disconnected_fans_of(
    pairs: &mut Vec<(u32, u32)>,
    triangles: &[[u32; 3]],
    links: &mut Vec<(u32, u32)>,
    parent: &mut Vec<u32>,
    fan: &mut Vec<u32>,
) -> usize {
    pairs.sort_unstable();
    pairs.dedup();
    let mut count = 0;
    let mut start = 0;
    while start < pairs.len() {
        let vertex = pairs[start].0;
        fan.clear();
        while start < pairs.len() && pairs[start].0 == vertex {
            fan.push(pairs[start].1);
            start += 1;
        }
        count += usize::from(fan_is_disconnected(vertex as usize, fan, triangles, links, parent));
    }
    count
}

/// The basis of `S` without its triangles `removed` (ascending, each one a
/// duplicate facet of `diagnostics`, the whole-mesh diagnosis of `S`).
///
/// - Terms: the removal moves no vertex and keeps the other triangles in
///   order, so triangle `i` of the result is the `i`-th kept triangle of
///   `S`, with its terms.
/// - Duplicate facets: a group of equal position classes keeps its first
///   triangle (the kept one of its entries, never a duplicate and so never
///   removed) and loses the removed later members. The remaining entries
///   are those whose duplicate triangle is kept, with both triangles
///   renumbered by the removed ones before them; renumbering keeps their
///   order, and the winding test reads only positions.
/// - Unreferenced vertices: those of `S` plus the vertices that lost their
///   last triangle.
fn basis_after_removal(
    terms: &std::sync::Arc<Vec<by_buckets::TriangleTerms>>,
    diagnostics: &MeshRepairDiagnostics,
    removed: &[u32],
    newly_unreferenced: usize,
) -> Option<DiagnosisBasis> {
    let is_removed = |triangle: u32| removed.binary_search(&triangle).is_ok();
    let renumbered = |triangle: u32| triangle - removed.partition_point(|&other| other < triangle) as u32;
    let mut duplicate_facets = Vec::new();
    for duplicate in &diagnostics.duplicate_facets {
        if is_removed(duplicate.kept_triangle) {
            return None;
        }
        if !is_removed(duplicate.duplicate_triangle) {
            duplicate_facets.push(DuplicateFacet {
                kept_triangle: renumbered(duplicate.kept_triangle),
                duplicate_triangle: renumbered(duplicate.duplicate_triangle),
                same_winding: duplicate.same_winding,
            });
        }
    }
    Some(DiagnosisBasis {
        terms: terms.clone(),
        removed: removed.to_vec(),
        recompute: Vec::new(),
        duplicate_facets,
        unreferenced_vertices: diagnostics
            .topology
            .unreferenced_vertices
            .checked_add(newly_unreferenced)?,
    })
}

/// The basis of the mesh after a stitch, from that of the mesh before it
/// and the stitch derivation ([`derive_after_stitch`], which checked that
/// every merged vertex of a triangle keeps its position key).
///
/// - Terms: a triangle that touches `M` is recomputed; every other one
///   keeps its terms (`StitchDerived::stitched`).
/// - Duplicate facets: every vertex keeps its position key (merged ones
///   checked, the others keep their bits), so every facet keeps its
///   position classes in the same corner order, and the triangles keep
///   their numbering: the groups, their first triangles and the winding
///   tests are those before the stitch.
/// - Unreferenced vertices: see `StitchDerived::unreferenced_merged`.
fn basis_after_stitch(before: &DiagnosisBasis, derived: &StitchDerived) -> Option<DiagnosisBasis> {
    let mut recompute = Vec::with_capacity(before.recompute.len() + derived.stitched.len());
    let (mut left, mut right) = (before.recompute.iter().peekable(), derived.stitched.iter().peekable());
    loop {
        let next = match (left.peek(), right.peek()) {
            (Some(&&a), Some(&&b)) if a < b => left.next(),
            (Some(&&a), Some(&&b)) if a > b => right.next(),
            (Some(_), Some(_)) => {
                left.next();
                right.next()
            }
            (Some(_), None) => left.next(),
            (None, Some(_)) => right.next(),
            (None, None) => break,
        };
        recompute.extend(next.copied());
    }
    let [unreferenced_before, unreferenced_after] = derived.unreferenced_merged;
    Some(DiagnosisBasis {
        terms: before.terms.clone(),
        removed: before.removed.clone(),
        recompute,
        duplicate_facets: before.duplicate_facets.clone(),
        unreferenced_vertices: before
            .unreferenced_vertices
            .checked_sub(unreferenced_before)?
            .checked_add(unreferenced_after)?,
    })
}

/// The whole-mesh diagnosis of `next`, the mesh `previous` with triangles
/// appended by the hole fill, derived from what is known of `previous`: its
/// certificate counts, its boundary uses and its basis. `None` when it is
/// not available this way (the caller then diagnoses the whole mesh).
///
/// The fill states (`RepairDiagnoser::fill_hint`): `next` has the vertices
/// of `previous` bit for bit (`equal_vertices` of each) and its first
/// `equal_triangles` triangles are those of `previous`; every later one is
/// an accepted cap, and `facts` is what the fill's index knows of them.
/// Field by field, the result is that of the whole-mesh diagnosis
/// (`by_buckets::diagnose`) of `next`:
///
/// - vertex and triangle counts, bounds: read from `next` itself;
/// - the per-triangle sums: the whole diagnosis folds the terms of every
///   triangle, in triangle order, from zero ([`by_buckets::TriangleSums`]).
///   Here the same fold runs over the same terms: those of `previous`'s
///   triangles from its basis (the triangle and the positions are the same,
///   so the terms are), then the caps' terms computed as the whole
///   diagnosis computes them. Same terms in the same order give the same
///   sums bit for bit; nothing is subtracted or reassociated;
/// - boundary, orientation-conflict and non-manifold edges, and the
///   disconnected fans: the fill's index evaluated every cap with the rules
///   of the whole-mesh diagnosis from the counts of `previous`
///   ([`fill_index::FillIndex::append_facts`]);
/// - the boundary uses: the uses of `previous` on edges no cap uses (their
///   uses are unchanged), plus the cap uses left alone on their edge; the
///   boundary table is traced from them as in the whole diagnosis, and they
///   are put in its order (by edge);
/// - duplicate facets: every cap passed the fill certificate, so its
///   position class is that of no earlier triangle and of no other cap
///   (the index holds the class of every facet whose corners all sit at
///   loop-vertex positions, which any facet of a cap's class does). So no
///   cap joins or starts a group, and the list is that of `previous`;
/// - exact zero-area triangles: counted by the fold, and checked against
///   the certificate count of `previous` plus the zero-area caps;
/// - unreferenced vertices: those of `previous`, after checking that every
///   corner of a cap is an end of a boundary use of `previous` (so it has a
///   triangle there);
/// - self-intersections: the same call on `next` as in the whole diagnosis.
///
/// The boundary-edge limit is left to the whole-mesh diagnosis (`None` past
/// it), which reports it.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn derive_diagnosis_after_fill(
    previous: &Mesh,
    counts: CertificateCounts,
    previous_uses: &[EdgeEvent],
    basis: &DiagnosisBasis,
    next: &Mesh,
    equal_vertices: usize,
    equal_triangles: usize,
    facts: Option<&AppendFacts>,
    policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
) -> Option<Result<(MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>), RepairError>> {
    let vertex_count = previous.vertex_count();
    if equal_vertices != vertex_count
        || next.vertex_count() != vertex_count
        || equal_triangles != previous.triangle_count()
        || next.triangle_count() < equal_triangles
        || basis.duplicate_facets.len() != counts.duplicate_facets
    {
        return None;
    }
    let appended = &next.triangles()[equal_triangles..];
    // Edge classes, fans and boundary uses after the caps.
    let (edge_totals, disconnected_vertex_fans, mut uses) = if appended.is_empty() {
        (
            [counts.boundary_edges, counts.orientation_conflicts, counts.non_manifold_edges],
            counts.disconnected_vertex_fans,
            previous_uses.to_vec(),
        )
    } else {
        let facts = facts.filter(|facts| facts.appended == appended.len())?;
        // Every corner of a cap has a triangle in `previous`.
        let mut ends = previous_uses
            .iter()
            .flat_map(|event| [event.from, event.to])
            .collect::<Vec<u32>>();
        ends.sort_unstable();
        if !appended.iter().flatten().all(|vertex| ends.binary_search(vertex).is_ok()) {
            return None;
        }
        let mut uses = previous_uses
            .iter()
            .filter(|event| {
                facts
                    .cap_edges
                    .binary_search(&fill_index::edge_key(event.from, event.to))
                    .is_err()
            })
            .copied()
            .collect::<Vec<EdgeEvent>>();
        uses.extend_from_slice(&facts.cap_uses);
        let fans = counts
            .disconnected_vertex_fans
            .checked_sub(facts.fans_before)?
            .checked_add(facts.fans_after)?;
        (facts.edge_totals, fans, uses)
    };
    let [boundary_edges, orientation_conflicts, non_manifold_edges] = edge_totals;
    if uses.len() != boundary_edges || uses.len() > limits.max_boundary_edges {
        return None;
    }
    // The whole diagnosis lists the boundary uses by edge.
    uses.sort_unstable_by_key(|event| event.vertices);
    let boundary = trace_boundary_uses(uses.clone()).ok()?;
    let mut sums = by_buckets::TriangleSums::new();
    basis.fold(next, equal_triangles, |term| sums.add(term))?;
    let mut appended_degenerate = 0_usize;
    for &triangle in appended {
        let term = by_buckets::triangle_terms(next, triangle);
        appended_degenerate += usize::from(term.exact_degenerate());
        sums.add(term);
    }
    if counts.exact_degenerate_triangles.checked_add(appended_degenerate)? != sums.exact_degenerate_triangles {
        return None;
    }
    let self_intersections = match diagnose_self_intersections(next, policy, limits) {
        Ok(value) => value,
        Err(error) => return Some(Err(error)),
    };
    let diagnostics = by_buckets::assemble(
        next,
        &sums,
        [boundary_edges, non_manifold_edges, orientation_conflicts],
        basis.unreferenced_vertices,
        &boundary,
        disconnected_vertex_fans,
        basis.duplicate_facets.clone(),
        self_intersections,
    );
    Some(Ok((diagnostics, boundary, uses)))
}

/// [`diagnose_mesh_with_uses`], and the per-triangle terms of the bucket
/// diagnosis (`None` past its index range).
#[allow(clippy::type_complexity)]
fn diagnose_mesh_with_terms(
    mesh: &Mesh,
    self_policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
    strategy: BoundaryIndexStrategy,
) -> Result<
    (MeshRepairDiagnostics, BoundaryAnalysis, Vec<EdgeEvent>, Option<Vec<by_buckets::TriangleTerms>>),
    RepairError,
> {
    if strategy == BoundaryIndexStrategy::SortedEvents
        && let Some(result) = by_buckets::diagnose_by_buckets_with_terms(mesh, self_policy, limits)
    {
        return result.map(|(diagnostics, boundary, uses, terms)| (diagnostics, boundary, uses, Some(terms)));
    }
    let (diagnostics, boundary, uses) = diagnose_mesh_with_uses_sorted(mesh, self_policy, limits, strategy)?;
    Ok((diagnostics, boundary, uses, None))
}

fn local_root(parent: &mut [u32], mut node: u32) -> u32 {
    while parent[node as usize] != node {
        let next = parent[node as usize];
        parent[node as usize] = parent[next as usize];
        node = next;
    }
    node
}

pub(crate) fn diagnose_self_intersections(
    mesh: &Mesh,
    policy: SelfIntersectionPolicy,
    limits: RepairResourceLimits,
) -> Result<SelfIntersectionDiagnostics, RepairError> {
    if policy == SelfIntersectionPolicy::Disabled {
        return Ok(SelfIntersectionDiagnostics {
            status: SelfIntersectionDiagnosisStatus::Disabled,
            broad_phase_candidates: 0,
            exact_narrow_phase_tests: 0,
            shared_topology_contacts_ignored: 0,
            contacts: Vec::new(),
        });
    }
    self_intersection::diagnose(mesh, limits)
}

pub(crate) fn exact_triangle_contact(mesh: &Mesh, a: u32, b: u32) -> Option<(SelfIntersectionContact, bool)> {
    let a_indices = mesh.triangles()[a as usize];
    let b_indices = mesh.triangles()[b as usize];
    let shared_vertices = a_indices
        .iter()
        .filter(|vertex| b_indices.contains(vertex))
        .count() as u8;
    let ta = a_indices.map(|vertex| mesh.vertices()[vertex as usize].map(f64::from));
    let tb = b_indices.map(|vertex| mesh.vertices()[vertex as usize].map(f64::from));

    let a_to_b = ta.map(|point| orient3(tb[0], tb[1], tb[2], point));
    let b_to_a = tb.map(|point| orient3(ta[0], ta[1], ta[2], point));
    if strictly_one_side(a_to_b) || strictly_one_side(b_to_a) {
        return None;
    }
    let coplanar = a_to_b == [0; 3] && b_to_a == [0; 3];
    let kind = if coplanar {
        coplanar_triangle_contact(ta, tb)?
    } else {
        noncoplanar_triangle_contact(ta, tb)?
    };
    let actionable = match kind {
        SelfContactKind::ProperCrossing | SelfContactKind::CoplanarAreaOverlap => true,
        SelfContactKind::BoundaryOnlyContact => {
            !boundary_contact_is_confined_to_shared_topology(a_indices, b_indices, ta, tb, coplanar)
        }
    };
    Some((
        SelfIntersectionContact {
            triangle_a: a,
            triangle_b: b,
            kind,
            shared_vertices,
        },
        actionable,
    ))
}

fn strictly_one_side(signs: [i8; 3]) -> bool {
    signs.iter().all(|&sign| sign > 0) || signs.iter().all(|&sign| sign < 0)
}

fn boundary_contact_is_confined_to_shared_topology(
    a_indices: [u32; 3],
    b_indices: [u32; 3],
    a: [[f64; 3]; 3],
    b: [[f64; 3]; 3],
    coplanar: bool,
) -> bool {
    let mut shared = Vec::with_capacity(2);
    for (index, point) in a_indices.into_iter().zip(a) {
        if b_indices.contains(&index) && !shared.contains(&point) {
            shared.push(point);
        }
    }
    if shared.is_empty() {
        return false;
    }
    if coplanar {
        let Some(axis) = dominant_projection_axis(a) else {
            return false;
        };
        let projected_shared = shared
            .iter()
            .map(|&point| project2(point, axis))
            .collect::<Vec<_>>();
        return coplanar_contact_is_confined(
            a.map(|point| project2(point, axis)),
            b.map(|point| project2(point, axis)),
            &projected_shared,
        );
    }
    triangle_edges_3d(a)
        .into_iter()
        .all(|edge| segment_triangle_contact_is_confined(edge, b, &shared))
        && triangle_edges_3d(b)
            .into_iter()
            .all(|edge| segment_triangle_contact_is_confined(edge, a, &shared))
}

fn coplanar_contact_is_confined(a: [[f64; 2]; 3], b: [[f64; 2]; 3], shared: &[[f64; 2]]) -> bool {
    for point in a {
        if point_in_triangle_2d(point, b) != PointContainment::Outside
            && !point_in_shared_topology_2d(point, shared)
        {
            return false;
        }
    }
    for point in b {
        if point_in_triangle_2d(point, a) != PointContainment::Outside
            && !point_in_shared_topology_2d(point, shared)
        {
            return false;
        }
    }
    for edge_a in triangle_edges_2d(a) {
        for edge_b in triangle_edges_2d(b) {
            if !segment_pair_contact_is_confined(edge_a, edge_b, shared) {
                return false;
            }
        }
    }
    true
}

fn segment_pair_contact_is_confined(
    a: [[f64; 2]; 2],
    b: [[f64; 2]; 2],
    shared: &[[f64; 2]],
) -> bool {
    match segment_contact_2d(a, b) {
        SegmentContact::None => true,
        // A proper crossing is not indexed shared topology. Treat even a
        // coincidental crossing on a shared edge as an actionable T-junction.
        SegmentContact::Proper => false,
        SegmentContact::Boundary => {
            a.into_iter()
                .filter(|&point| orient2(b[0], b[1], point) == 0 && point_on_segment_2d(point, b))
                .chain(b.into_iter().filter(|&point| {
                    orient2(a[0], a[1], point) == 0 && point_on_segment_2d(point, a)
                }))
                .all(|point| point_in_shared_topology_2d(point, shared))
        }
    }
}

fn point_in_shared_topology_2d(point: [f64; 2], shared: &[[f64; 2]]) -> bool {
    match shared {
        [] => false,
        [only] => point == *only,
        [start, end, ..] => {
            if start == end {
                point == *start
            } else {
                orient2(*start, *end, point) == 0 && point_on_segment_2d(point, [*start, *end])
            }
        }
    }
}

fn point_in_shared_topology_3d(point: [f64; 3], shared: &[[f64; 3]]) -> bool {
    match shared {
        [] => false,
        [only] => point == *only,
        [start, end, ..] => {
            if start == end {
                return point == *start;
            }
            collinear3(*start, *end, point)
                && (0..3).all(|axis| {
                    point[axis] >= start[axis].min(end[axis])
                        && point[axis] <= start[axis].max(end[axis])
                })
        }
    }
}

fn segment_triangle_contact_is_confined(
    segment: [[f64; 3]; 2],
    triangle: [[f64; 3]; 3],
    shared: &[[f64; 3]],
) -> bool {
    let sides = [
        orient3(triangle[0], triangle[1], triangle[2], segment[0]),
        orient3(triangle[0], triangle[1], triangle[2], segment[1]),
    ];
    if sides == [0, 0] {
        let Some(axis) = dominant_projection_axis(triangle) else {
            return false;
        };
        let projected_shared = shared
            .iter()
            .map(|&point| project2(point, axis))
            .collect::<Vec<_>>();
        return coplanar_segment_triangle_contact_is_confined(
            segment.map(|point| project2(point, axis)),
            triangle.map(|point| project2(point, axis)),
            &projected_shared,
        );
    }
    match segment_triangle_contact(segment, triangle) {
        SegmentTriangleContact::None => true,
        SegmentTriangleContact::Boundary | SegmentTriangleContact::Strict => {
            (sides[0] == 0 && point_in_shared_topology_3d(segment[0], shared))
                || (sides[1] == 0 && point_in_shared_topology_3d(segment[1], shared))
        }
    }
}

fn coplanar_segment_triangle_contact_is_confined(
    segment: [[f64; 2]; 2],
    triangle: [[f64; 2]; 3],
    shared: &[[f64; 2]],
) -> bool {
    for point in segment {
        if point_in_triangle_2d(point, triangle) != PointContainment::Outside
            && !point_in_shared_topology_2d(point, shared)
        {
            return false;
        }
    }
    triangle_edges_2d(triangle)
        .into_iter()
        .all(|edge| segment_pair_contact_is_confined(segment, edge, shared))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointContainment {
    Outside,
    Boundary,
    Strict,
}

fn coplanar_triangle_contact(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> Option<SelfContactKind> {
    let axis = dominant_projection_axis(a)?;
    let a2 = a.map(|point| project2(point, axis));
    let b2 = b.map(|point| project2(point, axis));
    if triangles_have_positive_area_overlap_2d(a2, b2) {
        return Some(SelfContactKind::CoplanarAreaOverlap);
    }
    let mut boundary = false;
    for point in a2 {
        match point_in_triangle_2d(point, b2) {
            PointContainment::Strict | PointContainment::Boundary => boundary = true,
            PointContainment::Outside => {}
        }
    }
    for point in b2 {
        match point_in_triangle_2d(point, a2) {
            PointContainment::Strict | PointContainment::Boundary => boundary = true,
            PointContainment::Outside => {}
        }
    }
    for edge_a in triangle_edges_2d(a2) {
        for edge_b in triangle_edges_2d(b2) {
            match segment_contact_2d(edge_a, edge_b) {
                SegmentContact::Proper | SegmentContact::Boundary => boundary = true,
                SegmentContact::None => {}
            }
        }
    }
    boundary.then_some(SelfContactKind::BoundaryOnlyContact)
}

/// Exact-sign separating-axis test for overlap of the two open triangle
/// interiors. For convex polygons, a non-positive overlap has a supporting
/// line belonging to an edge of either polygon. Requiring the other triangle
/// to have at least one vertex strictly on the interior side of every edge
/// distinguishes positive area from coincident edges, point contacts, and
/// other boundary-only intersections. This also covers a contained triangle
/// whose every vertex happens to lie on the container's boundary.
fn triangles_have_positive_area_overlap_2d(a: [[f64; 2]; 3], b: [[f64; 2]; 3]) -> bool {
    if orient2(a[0], a[1], a[2]) == 0 || orient2(b[0], b[1], b[2]) == 0 {
        return false;
    }
    !has_non_strict_separating_edge(a, b) && !has_non_strict_separating_edge(b, a)
}

fn has_non_strict_separating_edge(triangle: [[f64; 2]; 3], other: [[f64; 2]; 3]) -> bool {
    [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        .into_iter()
        .any(|(start, end, opposite)| {
            let interior = orient2(triangle[start], triangle[end], triangle[opposite]);
            debug_assert_ne!(interior, 0);
            other.iter().all(|&point| {
                let side = orient2(triangle[start], triangle[end], point);
                side == 0 || side == -interior
            })
        })
}

fn noncoplanar_triangle_contact(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> Option<SelfContactKind> {
    let mut boundary = false;
    for edge in triangle_edges_3d(a) {
        match segment_triangle_contact(edge, b) {
            SegmentTriangleContact::Strict => return Some(SelfContactKind::ProperCrossing),
            SegmentTriangleContact::Boundary => boundary = true,
            SegmentTriangleContact::None => {}
        }
    }
    for edge in triangle_edges_3d(b) {
        match segment_triangle_contact(edge, a) {
            SegmentTriangleContact::Strict => return Some(SelfContactKind::ProperCrossing),
            SegmentTriangleContact::Boundary => boundary = true,
            SegmentTriangleContact::None => {}
        }
    }
    boundary.then_some(SelfContactKind::BoundaryOnlyContact)
}

fn triangle_edges_2d(triangle: [[f64; 2]; 3]) -> [[[f64; 2]; 2]; 3] {
    [
        [triangle[0], triangle[1]],
        [triangle[1], triangle[2]],
        [triangle[2], triangle[0]],
    ]
}

fn triangle_edges_3d(triangle: [[f64; 3]; 3]) -> [[[f64; 3]; 2]; 3] {
    [
        [triangle[0], triangle[1]],
        [triangle[1], triangle[2]],
        [triangle[2], triangle[0]],
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegmentContact {
    None,
    Boundary,
    Proper,
}

fn segment_contact_2d(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> SegmentContact {
    let o1 = orient2(a[0], a[1], b[0]);
    let o2 = orient2(a[0], a[1], b[1]);
    let o3 = orient2(b[0], b[1], a[0]);
    let o4 = orient2(b[0], b[1], a[1]);
    if o1 != 0 && o2 != 0 && o1 == -o2 && o3 != 0 && o4 != 0 && o3 == -o4 {
        return SegmentContact::Proper;
    }
    if (o1 == 0 && point_on_segment_2d(b[0], a))
        || (o2 == 0 && point_on_segment_2d(b[1], a))
        || (o3 == 0 && point_on_segment_2d(a[0], b))
        || (o4 == 0 && point_on_segment_2d(a[1], b))
    {
        SegmentContact::Boundary
    } else {
        SegmentContact::None
    }
}

fn point_on_segment_2d(point: [f64; 2], segment: [[f64; 2]; 2]) -> bool {
    (0..2).all(|axis| {
        point[axis] >= segment[0][axis].min(segment[1][axis])
            && point[axis] <= segment[0][axis].max(segment[1][axis])
    })
}

fn point_in_triangle_2d(point: [f64; 2], triangle: [[f64; 2]; 3]) -> PointContainment {
    let signs = [
        orient2(triangle[0], triangle[1], point),
        orient2(triangle[1], triangle[2], point),
        orient2(triangle[2], triangle[0], point),
    ];
    let nonnegative = signs.iter().all(|&sign| sign >= 0);
    let nonpositive = signs.iter().all(|&sign| sign <= 0);
    if !nonnegative && !nonpositive {
        PointContainment::Outside
    } else if signs.contains(&0) {
        PointContainment::Boundary
    } else {
        PointContainment::Strict
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegmentTriangleContact {
    None,
    Boundary,
    Strict,
}

fn segment_triangle_contact(
    segment: [[f64; 3]; 2],
    triangle: [[f64; 3]; 3],
) -> SegmentTriangleContact {
    let sides = [
        orient3(triangle[0], triangle[1], triangle[2], segment[0]),
        orient3(triangle[0], triangle[1], triangle[2], segment[1]),
    ];
    if sides[0] != 0 && sides[0] == sides[1] {
        return SegmentTriangleContact::None;
    }
    if sides == [0, 0] {
        let Some(axis) = dominant_projection_axis(triangle) else {
            return SegmentTriangleContact::Boundary;
        };
        let line = [project2(segment[0], axis), project2(segment[1], axis)];
        let projected = triangle.map(|point| project2(point, axis));
        if point_in_triangle_2d(line[0], projected) != PointContainment::Outside
            || point_in_triangle_2d(line[1], projected) != PointContainment::Outside
            || triangle_edges_2d(projected)
                .iter()
                .any(|&edge| segment_contact_2d(line, edge) != SegmentContact::None)
        {
            return SegmentTriangleContact::Boundary;
        }
        return SegmentTriangleContact::None;
    }
    let edge_signs = [
        orient3(segment[0], segment[1], triangle[0], triangle[1]),
        orient3(segment[0], segment[1], triangle[1], triangle[2]),
        orient3(segment[0], segment[1], triangle[2], triangle[0]),
    ];
    let inside =
        edge_signs.iter().all(|&sign| sign >= 0) || edge_signs.iter().all(|&sign| sign <= 0);
    if !inside {
        return SegmentTriangleContact::None;
    }
    if sides[0] != 0 && sides[1] != 0 && sides[0] == -sides[1] && !edge_signs.contains(&0) {
        SegmentTriangleContact::Strict
    } else {
        SegmentTriangleContact::Boundary
    }
}

fn dominant_projection_axis(triangle: [[f64; 3]; 3]) -> Option<usize> {
    let a = DVec3::from_array(triangle[0]);
    let b = DVec3::from_array(triangle[1]);
    let c = DVec3::from_array(triangle[2]);
    let normal = (b - a).cross(c - a).abs();
    let axis = if normal.x >= normal.y && normal.x >= normal.z {
        0
    } else if normal.y >= normal.z {
        1
    } else {
        2
    };
    (normal[axis] != 0.0).then_some(axis)
}

fn project2(point: [f64; 3], dropped_axis: usize) -> [f64; 2] {
    match dropped_axis {
        0 => [point[1], point[2]],
        1 => [point[0], point[2]],
        _ => [point[0], point[1]],
    }
}

#[derive(Clone)]
pub(crate) struct MutableRepairMesh {
    pub(crate) vertices: Vec<[f32; 3]>,
    pub(crate) triangles: Vec<[u32; 3]>,
    attributes: MeshAttributes,
    materials: Option<Vec<u32>>,
    vertex_sources: VertexSources,
    triangle_origins: TriangleOrigins,
    source_vertex_count: usize,
    source_triangle_count: usize,
}

/// The triangle provenance of a working state in compact form: triangle
/// `i < sources.len()` is source triangle `sources[i]`, the later ones are
/// hole-fill caps in order. Caps are only ever appended (duplicate removal
/// and stitching precede the fill), so this is the complete origin list at
/// 4 bytes per source triangle instead of a 32-byte
/// [`RepairTriangleOrigin`]; [`Self::origin`] expands one entry.
#[derive(Clone, Debug, Default, PartialEq)]
struct TriangleOrigins {
    sources: Vec<u32>,
    caps: Vec<CapOrigin>,
}

/// The origin of one hole-fill cap triangle
/// (`RepairTriangleOrigin::HoleFill`).
#[derive(Clone, Debug, PartialEq)]
struct CapOrigin {
    source_loop: usize,
    source_boundary_triangles: Vec<u32>,
}

impl TriangleOrigins {
    /// Source triangle `i` for every `i < count`.
    fn identity(count: usize) -> Result<Self, RepairError> {
        let mut sources = Vec::new();
        try_reserve(&mut sources, count, "triangle provenance")?;
        check_index_range(count)?;
        // Small meshes stay on the calling thread (no pool round trip).
        #[cfg(not(target_arch = "wasm32"))]
        if count >= 1 << 16 {
            (0..count as u32).into_par_iter().collect_into_vec(&mut sources);
        } else {
            sources.extend(0..count as u32);
        }
        #[cfg(target_arch = "wasm32")]
        sources.extend(0..count as u32);
        Ok(Self {
            sources,
            caps: Vec::new(),
        })
    }

    #[cfg(test)]
    fn from_origins(origins: &[RepairTriangleOrigin]) -> Self {
        let mut compact = Self::default();
        for origin in origins {
            match origin {
                RepairTriangleOrigin::Source { source_triangle } => {
                    assert!(compact.caps.is_empty(), "caps follow the source triangles");
                    compact.sources.push(*source_triangle);
                }
                RepairTriangleOrigin::HoleFill {
                    source_loop,
                    source_boundary_triangles,
                } => compact.caps.push(CapOrigin {
                    source_loop: *source_loop,
                    source_boundary_triangles: source_boundary_triangles.clone(),
                }),
            }
        }
        compact
    }

    fn len(&self) -> usize {
        self.sources.len() + self.caps.len()
    }

    /// The origin of triangle `index`, borrowed.
    fn origin_ref(&self, index: usize) -> RepairTriangleOriginRef<'_> {
        match self.sources.get(index) {
            Some(&source_triangle) => RepairTriangleOriginRef::Source { source_triangle },
            None => {
                let cap = &self.caps[index - self.sources.len()];
                RepairTriangleOriginRef::HoleFill {
                    source_loop: cap.source_loop,
                    source_boundary_triangles: &cap.source_boundary_triangles,
                }
            }
        }
    }

    /// The public origin of triangle `index`.
    fn origin(&self, index: usize) -> RepairTriangleOrigin {
        match self.sources.get(index) {
            Some(&source_triangle) => RepairTriangleOrigin::Source { source_triangle },
            None => {
                let cap = &self.caps[index - self.sources.len()];
                RepairTriangleOrigin::HoleFill {
                    source_loop: cap.source_loop,
                    source_boundary_triangles: cap.source_boundary_triangles.clone(),
                }
            }
        }
    }

    /// Visits the source triangles named by triangle `index`, in order.
    fn visit(&self, index: usize, visit: &mut dyn FnMut(u32)) {
        match self.sources.get(index) {
            Some(&source_triangle) => visit(source_triangle),
            None => {
                for &source_triangle in
                    &self.caps[index - self.sources.len()].source_boundary_triangles
                {
                    visit(source_triangle);
                }
            }
        }
    }

    /// The number of provenance contributions (`None` on overflow).
    fn contribution_count(&self) -> Option<usize> {
        let mut count = self.sources.len();
        for cap in &self.caps {
            count = count.checked_add(cap.source_boundary_triangles.len())?;
        }
        Some(count)
    }

    fn truncate(&mut self, length: usize) {
        if length <= self.sources.len() {
            self.sources.truncate(length);
            self.caps.clear();
        } else {
            self.caps.truncate(length - self.sources.len());
        }
    }

    /// Removes the triangles at `removed` (ascending, unique, in range),
    /// keeping the order of the rest.
    fn remove_sorted(&mut self, removed: &[usize]) {
        let source_count = self.sources.len();
        let split = removed.partition_point(|&triangle| triangle < source_count);
        compact_sorted(&mut self.sources, &removed[..split]);
        let mut holes = removed[split..].iter().peekable();
        let mut index = source_count;
        self.caps.retain(|_| {
            let hole = holes.peek() == Some(&&index);
            if hole {
                holes.next();
            }
            index += 1;
            !hole
        });
    }
}

/// Removes the items at `removed` (ascending, unique, in range), keeping
/// the order of the rest. Nothing before the first removed item moves.
fn compact_sorted<T: Copy>(items: &mut Vec<T>, removed: &[usize]) {
    let Some(&first) = removed.first() else {
        return;
    };
    let mut write = first;
    for (index, &hole) in removed.iter().enumerate() {
        let next = removed.get(index + 1).copied().unwrap_or(items.len());
        items.copy_within(hole + 1..next, write);
        write += next - hole - 1;
    }
    items.truncate(write);
}

/// The source contributions of every working vertex, in compact form:
/// `single[v]` is the one source vertex of `v`, which stands for exactly
/// `[RepairVertexContribution { source_vertex, weight: 1.0 }]`, or
/// [`Self::MERGED`] when the contributions of `v` are the list
/// `merged[&v]` (stitched vertices). Four bytes per vertex and no
/// allocation for an unmerged one, instead of a 32-byte entry: the stitch
/// and the provenance build read and write every entry.
#[derive(Clone, Debug, Default)]
struct VertexSources {
    single: Vec<u32>,
    merged: BTreeMap<u32, Vec<RepairVertexContribution>>,
}

impl VertexSources {
    /// The tag of a vertex whose contributions are in `merged`.
    const MERGED: u32 = u32::MAX;

    /// Source vertex `v` for every `v < count`.
    fn identity(count: usize, collection: &'static str) -> Result<Self, RepairError> {
        let mut sources = Self::default();
        try_reserve(&mut sources.single, count, collection)?;
        check_index_range(count)?;
        if count <= Self::MERGED as usize {
            sources.single.extend(0..count as u32);
        } else {
            for vertex in 0..=Self::MERGED {
                sources.push_single(vertex);
            }
        }
        Ok(sources)
    }

    fn len(&self) -> usize {
        self.single.len()
    }

    /// Appends a vertex with the one contribution `(source_vertex, 1.0)`.
    fn push_single(&mut self, source_vertex: u32) {
        if source_vertex == Self::MERGED {
            // The tag value itself: kept as an explicit list.
            self.push_merged(vec![RepairVertexContribution {
                source_vertex,
                weight: 1.0,
            }]);
        } else {
            self.single.push(source_vertex);
        }
    }

    /// Appends a vertex with the contributions `contributions`.
    fn push_merged(&mut self, contributions: Vec<RepairVertexContribution>) {
        self.merged.insert(self.single.len() as u32, contributions);
        self.single.push(Self::MERGED);
    }

    /// Appends vertex `vertex` of `other`.
    fn push_from(&mut self, other: &Self, vertex: usize) {
        match other.single[vertex] {
            Self::MERGED => self.push_merged(other.merged[&(vertex as u32)].clone()),
            source_vertex => self.single.push(source_vertex),
        }
    }

    /// The contributions of `vertex`, in order. Panics past the end.
    fn contributions(&self, vertex: usize) -> RepairVertexContributions<'_> {
        match self.single[vertex] {
            Self::MERGED => RepairVertexContributions {
                single: None,
                merged: self.merged[&(vertex as u32)].iter(),
            },
            source_vertex => RepairVertexContributions {
                single: Some(RepairVertexContribution {
                    source_vertex,
                    weight: 1.0,
                }),
                merged: [].iter(),
            },
        }
    }

    fn for_each(&self, vertex: usize, mut visit: impl FnMut(u32, f64)) {
        match self.single[vertex] {
            Self::MERGED => {
                for contribution in &self.merged[&(vertex as u32)] {
                    visit(contribution.source_vertex, contribution.weight);
                }
            }
            source_vertex => visit(source_vertex, 1.0),
        }
    }

    fn to_vec(&self, vertex: usize) -> Vec<RepairVertexContribution> {
        self.contributions(vertex).collect()
    }

    /// The number of contributions of all vertices.
    fn contribution_count(&self) -> usize {
        self.single.len() - self.merged.len()
            + self.merged.values().map(Vec::len).sum::<usize>()
    }
}

/// For every source item, the outputs whose provenance names it, ascending.
fn outputs_per_source(
    source_count: usize,
    output_count: usize,
    sources_of: impl Fn(usize, &mut dyn FnMut(u32)) + Sync + Send,
    collection: &'static str,
) -> Result<Vec<Vec<u32>>, RepairError> {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
    check_index_range(output_count)?;
    // Counts per source (order-free, so the outputs are visited in
    // parallel), then a counting sort: every output is written into its
    // source's slot range, and each slot range is sorted when copied out,
    // which restores the ascending output order (equal entries, from an
    // output naming a source twice, stay adjacent as before).
    let mut offsets = Vec::new();
    try_reserve(&mut offsets, source_count + 1, collection)?;
    offsets.resize_with(source_count + 1, || AtomicUsize::new(0));
    for_each_index_parallel(output_count, |output| {
        sources_of(output, &mut |source| {
            offsets[source as usize + 1].fetch_add(1, Relaxed);
        });
    });
    let mut offsets = offsets
        .into_iter()
        .map(AtomicUsize::into_inner)
        .collect::<Vec<_>>();
    for source in 0..source_count {
        offsets[source + 1] += offsets[source];
    }
    let mut outputs = Vec::new();
    try_reserve(&mut outputs, offsets[source_count], collection)?;
    outputs.resize_with(offsets[source_count], || AtomicU32::new(0));
    let cursor = offsets[..source_count]
        .iter()
        .map(|&offset| AtomicUsize::new(offset))
        .collect::<Vec<_>>();
    for_each_index_parallel(output_count, |output| {
        sources_of(output, &mut |source| {
            let slot = cursor[source as usize].fetch_add(1, Relaxed);
            outputs[slot].store(output as u32, Relaxed);
        });
    });
    Ok(map_indices_parallel(source_count, |source| {
        let mut list = outputs[offsets[source]..offsets[source + 1]]
            .iter()
            .map(|output| output.load(Relaxed))
            .collect::<Vec<u32>>();
        if list.len() > 1 {
            list.sort_unstable();
        }
        list
    }))
}

/// The flat form of [`outputs_per_source`] for outputs given directly: output
/// `o < singles.len()` names the one source `singles[o]`, unless that is
/// `skip`, and `extras` visits every further `(output, source)` pair (the
/// same pairs on every call). One counting sort on the calling thread (a
/// repair builds its two lists side by side): each list is filled from its
/// end in descending output order, so the singles come out ascending, and
/// only the lists that got a further pair are sorted.
fn index_lists_of_singles(
    source_count: usize,
    output_count: usize,
    singles: &[u32],
    skip: Option<u32>,
    extras: impl Fn(&mut dyn FnMut(u32, u32)),
    collection: &'static str,
) -> Result<RepairIndexLists, RepairError> {
    check_index_range(output_count)?;
    // Counts, then the end of every list, then (each write taking the
    // slot below its list's end) the starts; the total in the last entry.
    let mut offsets = Vec::new();
    try_reserve(&mut offsets, source_count + 1, collection)?;
    offsets.resize(source_count + 1, 0_usize);
    for &source in singles {
        if Some(source) != skip {
            offsets[source as usize] += 1;
        }
    }
    extras(&mut |_, source| offsets[source as usize] += 1);
    let mut total = 0_usize;
    for bound in &mut offsets[..source_count] {
        total += *bound;
        *bound = total;
    }
    offsets[source_count] = total;
    let mut values = Vec::new();
    try_reserve(&mut values, total, collection)?;
    values.resize(total, 0_u32);
    for (output, &source) in singles.iter().enumerate().rev() {
        if Some(source) != skip {
            let slot = &mut offsets[source as usize];
            *slot -= 1;
            values[*slot] = output as u32;
        }
    }
    let mut touched = Vec::new();
    extras(&mut |output, source| {
        let slot = &mut offsets[source as usize];
        *slot -= 1;
        values[*slot] = output;
        touched.push(source);
    });
    touched.sort_unstable();
    touched.dedup();
    for source in touched {
        values[offsets[source as usize]..offsets[source as usize + 1]].sort_unstable();
    }
    Ok(RepairIndexLists { offsets, values })
}

/// [`outputs_per_source`] in flat form: the same lists, in the same order,
/// as one [`RepairIndexLists`], by the general counting sort (the reference of
/// [`index_lists_of_singles`]).
#[cfg(test)]
fn index_lists_per_source(
    source_count: usize,
    output_count: usize,
    sources_of: impl Fn(usize, &mut dyn FnMut(u32)) + Sync + Send,
    collection: &'static str,
) -> Result<RepairIndexLists, RepairError> {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
    check_index_range(output_count)?;
    // The counting sort of `outputs_per_source`; each list is then sorted
    // in place instead of being copied out into its own allocation. One
    // array serves as counts, then as the end of every list, and (each
    // write taking the slot below its list's end) finally as the starts:
    // `bounds[source]` for a source, the total in the last entry.
    let mut bounds = Vec::new();
    try_reserve(&mut bounds, source_count + 1, collection)?;
    bounds.resize_with(source_count + 1, || AtomicUsize::new(0));
    for_each_index_parallel(output_count, |output| {
        sources_of(output, &mut |source| {
            bounds[source as usize].fetch_add(1, Relaxed);
        });
    });
    let mut total = 0_usize;
    for bound in &mut bounds[..source_count] {
        total += *bound.get_mut();
        *bound.get_mut() = total;
    }
    *bounds[source_count].get_mut() = total;
    let mut outputs = Vec::new();
    try_reserve(&mut outputs, total, collection)?;
    outputs.resize_with(total, || AtomicU32::new(0));
    for_each_index_parallel(output_count, |output| {
        sources_of(output, &mut |source| {
            let slot = bounds[source as usize].fetch_sub(1, Relaxed) - 1;
            outputs[slot].store(output as u32, Relaxed);
        });
    });
    let offsets = bounds
        .into_iter()
        .map(AtomicUsize::into_inner)
        .collect::<Vec<usize>>();
    let mut values = outputs
        .into_iter()
        .map(AtomicU32::into_inner)
        .collect::<Vec<u32>>();
    sort_lists(&offsets, &mut values);
    Ok(RepairIndexLists { offsets, values })
}

/// Sorts every list `values[offsets[i]..offsets[i + 1]]` ascending, in
/// blocks of lists in parallel.
#[cfg(test)]
fn sort_lists(offsets: &[usize], values: &mut [u32]) {
    const BLOCK: usize = 1 << 16;
    let lists = offsets.len().saturating_sub(1);
    let sort_block = |first: usize, block: &mut [u32]| {
        let base = offsets[first];
        let last = (first + BLOCK).min(lists);
        for list in first..last {
            let (start, end) = (offsets[list] - base, offsets[list + 1] - base);
            if end - start > 1 {
                block[start..end].sort_unstable();
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if lists > BLOCK {
        let mut blocks = Vec::with_capacity(lists.div_ceil(BLOCK));
        let mut rest = values;
        for first in (0..lists).step_by(BLOCK) {
            let last = (first + BLOCK).min(lists);
            let (block, tail) = rest.split_at_mut(offsets[last] - offsets[first]);
            blocks.push((first, block));
            rest = tail;
        }
        blocks
            .into_par_iter()
            .for_each(|(first, block)| sort_block(first, block));
        return;
    }
    for first in (0..lists).step_by(BLOCK) {
        let last = (first + BLOCK).min(lists);
        sort_block(first, &mut values[offsets[first]..offsets[last]]);
    }
}

impl FlatRepairProvenance {
    /// The provenance of an unchanged mesh.
    fn identity(mesh: &Mesh) -> Result<Self, RepairError> {
        let identity_lists = |count: usize, collection: &'static str| {
            check_index_range(count)?;
            let mut offsets = Vec::new();
            try_reserve(&mut offsets, count + 1, collection)?;
            offsets.extend(0..=count);
            let mut values = Vec::new();
            try_reserve(&mut values, count, collection)?;
            values.extend(0..count as u32);
            Ok::<_, RepairError>(RepairIndexLists { offsets, values })
        };
        let vertex_sources =
            VertexSources::identity(mesh.vertex_count(), "identity vertex provenance")?;
        let triangle_origins = TriangleOrigins::identity(mesh.triangle_count())?;
        Ok(Self {
            vertex_sources,
            triangle_origins,
            source_vertex_outputs: identity_lists(
                mesh.vertex_count(),
                "identity source vertex outputs",
            )?,
            source_triangle_outputs: identity_lists(
                mesh.triangle_count(),
                "identity source triangle outputs",
            )?,
        })
    }
}

impl MutableRepairMesh {
    fn from_source(mesh: &Mesh, limits: RepairResourceLimits) -> Result<Self, RepairError> {
        limit("vertices", mesh.vertex_count(), limits.max_vertices)?;
        limit("triangles", mesh.triangle_count(), limits.max_triangles)?;
        let initial_provenance = mesh
            .vertex_count()
            .checked_add(mesh.triangle_count())
            .ok_or(RepairError::ResourceLimit {
                resource: "provenance contributions",
                required: usize::MAX,
                limit: limits.max_provenance_contributions,
            })?;
        limit(
            "provenance contributions",
            initial_provenance,
            limits.max_provenance_contributions,
        )?;
        let vertex_sources = VertexSources::identity(mesh.vertex_count(), "vertex provenance")?;
        let triangle_origins = TriangleOrigins::identity(mesh.triangle_count())?;
        Ok(Self {
            vertices: mesh.vertices().to_vec(),
            triangles: mesh.triangles().to_vec(),
            attributes: mesh.attributes().clone(),
            materials: mesh.triangle_materials().map(<[u32]>::to_vec),
            vertex_sources,
            triangle_origins,
            source_vertex_count: mesh.vertex_count(),
            source_triangle_count: mesh.triangle_count(),
        })
    }

    fn as_mesh(&self) -> Result<Mesh, RepairError> {
        Mesh::new_with_attributes_deferred(
            self.vertices.clone(),
            self.triangles.clone(),
            self.attributes.clone(),
            self.materials.clone(),
        )
        .map_err(|error| RepairError::InvalidOutput(error.to_string()))
    }

    /// Removes the listed duplicates. Also returns the removed triangle
    /// indices, ascending.
    fn remove_duplicate_facets(
        &mut self,
        duplicates: &[DuplicateFacet],
    ) -> Result<(Vec<DuplicateFacet>, Vec<u32>), RepairError> {
        if duplicates.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let removed = duplicates
            .iter()
            .map(|duplicate| duplicate.duplicate_triangle)
            .collect::<BTreeSet<_>>();
        let final_count = self.triangles.len().saturating_sub(removed.len());
        if final_count == 0 {
            return Err(RepairError::InvalidOutput(
                "certified duplicate removal would remove every facet".to_owned(),
            ));
        }
        check_index_range(self.triangles.len())?;
        // Compacted in place (kept items move forward in order, and nothing
        // before the first removed triangle moves), so the triangle
        // provenance is neither cloned nor reallocated. Indices past the
        // end are ignored.
        let count = self.triangles.len();
        let in_range = removed
            .iter()
            .copied()
            .take_while(|&triangle| (triangle as usize) < count)
            .collect::<Vec<u32>>();
        let holes = in_range
            .iter()
            .map(|&triangle| triangle as usize)
            .collect::<Vec<usize>>();
        compact_sorted(&mut self.triangles, &holes);
        self.triangle_origins.remove_sorted(&holes);
        if let Some(materials) = self.materials.as_mut() {
            compact_sorted(materials, &holes);
        }
        Ok((duplicates.to_vec(), in_range))
    }

    /// Moves the geometry into a mesh, which is exactly `as_mesh()` without
    /// its copies. The state's own geometry is empty until
    /// [`Self::restore`]; an error ends the repair.
    fn lend(&mut self) -> Result<Mesh, RepairError> {
        Mesh::new_with_attributes_deferred(
            std::mem::take(&mut self.vertices),
            std::mem::take(&mut self.triangles),
            std::mem::take(&mut self.attributes),
            self.materials.take(),
        )
        .map_err(|error| RepairError::InvalidOutput(error.to_string()))
    }

    /// Copies the geometry lent to `mesh` back into the state.
    fn restore(&mut self, mesh: &Mesh) {
        self.vertices = mesh.vertices().to_vec();
        self.triangles = mesh.triangles().to_vec();
        self.attributes = mesh.attributes().clone();
        self.materials = mesh.triangle_materials().map(<[u32]>::to_vec);
    }

    /// `removal`, when given, is the mesh this state was built from and the
    /// triangles removed from it since (ascending, each a duplicate facet
    /// of its diagnosis); the vertices are unchanged.
    async fn stitch_boundaries<D: RepairDiagnoser>(
        &mut self,
        policy: BoundaryStitchPolicy,
        limits: RepairResourceLimits,
        removal: Option<(&Mesh, &[u32])>,
        diagnoser: &mut D,
    ) -> Result<(Vec<BoundaryStitchRecord>, BoundaryStitchStatus, Mesh), D::Error> {
        // The mesh takes the geometry over; the state reads it there and
        // gets a copy back only if it keeps this geometry.
        let before_mesh = self.lend()?;
        diagnoser.trace_step("s:as-mesh");
        if let Some((source, removed)) = removal {
            diagnoser.removal_hint(source, removed, &before_mesh, limits);
        }
        diagnoser.trace_step("s:removal");
        let before = diagnoser
            .diagnose_counts(&before_mesh, SelfIntersectionPolicy::Disabled, limits)
            .await?;
        diagnoser.trace_step("s:diag2");
        let boundary = diagnoser.boundaries(&before_mesh, limits).await?;
        diagnoser.trace_step("s:boundaries");
        let matches = match_boundary_loops(
            &boundary.loops,
            before_mesh.vertices(),
            policy,
            limits.max_candidate_pairs,
        )?;
        if matches.is_empty() {
            self.restore(&before_mesh);
            return Ok((Vec::new(), BoundaryStitchStatus::NoCompleteLoopPair, before_mesh));
        }
        let vertex_count = checked_u32(before_mesh.vertex_count())?;
        let mut parent = (0..vertex_count).collect::<Vec<_>>();
        let mut records = Vec::new();
        for pair in matches {
            let loop_a = &boundary.loops[pair.loop_a];
            let loop_b = &boundary.loops[pair.loop_b];
            let mut vertex_pairs = Vec::new();
            let mut maximum_distance = 0.0_f64;
            for index in 0..loop_a.vertices.len() {
                let a = loop_a.vertices[index];
                let b_index =
                    (pair.rotation + loop_b.vertices.len() - index) % loop_b.vertices.len();
                let b = loop_b.vertices[b_index];
                union_min(&mut parent, a, b);
                vertex_pairs.push([a, b]);
                maximum_distance = maximum_distance.max(position_distance(
                    before_mesh.vertices()[a as usize],
                    before_mesh.vertices()[b as usize],
                ));
            }
            records.push(BoundaryStitchRecord {
                loop_a: pair.loop_a,
                loop_b: pair.loop_b,
                vertex_pairs,
                maximum_distance,
                boundary_edges_removed: loop_a.vertices.len() * 2,
            });
        }
        compress_parents(&mut parent)?;
        diagnoser.trace_step("s:match+parent");
        // The candidate takes over the triangle provenance (unchanged by the
        // remap) instead of a copy; a rejected candidate hands it back.
        let (mut candidate, old_to_new, equal_vertices) =
            self.remapped_by_parent(&before_mesh, &parent, limits)?;
        diagnoser.trace_step("s:remap");
        let candidate_mesh = candidate.lend()?;
        diagnoser.trace_step("s:candidate-mesh");
        diagnoser.remap_hint(&before_mesh, &candidate_mesh, old_to_new, equal_vertices, limits);
        diagnoser.trace_step("s:stitch-hint");
        // The candidate gets its geometry back while it is diagnosed.
        let (after, ()) = diagnoser
            .diagnose_counts_overlapped(
                &candidate_mesh,
                SelfIntersectionPolicy::Disabled,
                limits,
                || candidate.restore(&candidate_mesh),
            )
            .await;
        let after = after?;
        diagnoser.trace_step("s:diag3");
        let expected_reduction = records
            .iter()
            .map(|record| record.boundary_edges_removed)
            .sum::<usize>();
        let certificate = before
            .boundary_edges
            .checked_sub(expected_reduction)
            == Some(after.boundary_edges)
            && after.non_manifold_edges <= before.non_manifold_edges
            && after.orientation_conflicts <= before.orientation_conflicts
            && after.exact_degenerate_triangles <= before.exact_degenerate_triangles
            && after.duplicate_facets <= before.duplicate_facets
            && after.disconnected_vertex_fans <= before.disconnected_vertex_fans;
        if !certificate {
            self.triangle_origins = std::mem::take(&mut candidate.triangle_origins);
            self.restore(&before_mesh);
            return Ok((
                Vec::new(),
                BoundaryStitchStatus::RejectedLocalTopologyCertificate,
                before_mesh,
            ));
        }
        *self = candidate;
        diagnoser.trace_step("s:accept");
        Ok((records, BoundaryStitchStatus::Accepted, candidate_mesh))
    }

    /// The state with vertices merged by `parent`, the vertex map it
    /// applied to the triangles, and the number of leading vertices whose
    /// index and position bits are unchanged. `geometry` holds the geometry
    /// of `self` ([`Self::lend`]). It takes the triangle provenance of
    /// `self` (left empty), the only field moved.
    fn remapped_by_parent(
        &mut self,
        geometry: &Mesh,
        parent: &[u32],
        limits: RepairResourceLimits,
    ) -> Result<(Self, Vec<u32>, usize), RepairError> {
        let source_vertices = geometry.vertices();
        let source_triangles = geometry.triangles();
        let source_attributes = geometry.attributes();
        let mut group_counts = Vec::new();
        try_reserve(&mut group_counts, parent.len(), "stitch group counts")?;
        group_counts.resize(parent.len(), 0_usize);
        for &root in parent {
            group_counts[root as usize] += 1;
        }
        let group_count = group_counts.iter().filter(|&&count| count != 0).count();
        limit("vertices", group_count, limits.max_vertices)?;
        checked_u32(group_count)?;
        // Retain explicit member vectors only for actual merges.  The common
        // singleton path copies channels directly and allocates nothing per
        // vertex.
        let mut merged_groups = BTreeMap::<u32, Vec<u32>>::new();
        for (vertex, &root) in parent.iter().enumerate() {
            if group_counts[root as usize] > 1 {
                merged_groups
                    .entry(root)
                    .or_default()
                    .push(checked_u32(vertex)?);
            }
        }
        let mut old_to_new = vec![0_u32; source_vertices.len()];
        let mut vertices = Vec::new();
        let mut sources = VertexSources::default();
        let mut normals = source_attributes.normals.as_ref().map(|_| Vec::new());
        let mut tangents = source_attributes.tangents.as_ref().map(|_| Vec::new());
        let mut tex_coords = source_attributes.tex_coords_0.as_ref().map(|_| Vec::new());
        let mut colors = source_attributes.colors_0.as_ref().map(|_| Vec::new());
        // Leading outputs that keep their index and their position bits.
        let mut equal_vertices = 0_usize;
        try_reserve(&mut vertices, group_count, "stitched vertices")?;
        try_reserve(&mut sources.single, group_count, "stitched provenance")?;
        if let Some(values) = normals.as_mut() {
            try_reserve(values, group_count, "stitched normals")?;
        }
        if let Some(values) = tangents.as_mut() {
            try_reserve(values, group_count, "stitched tangents")?;
        }
        if let Some(values) = tex_coords.as_mut() {
            try_reserve(values, group_count, "stitched texture coordinates")?;
        }
        if let Some(values) = colors.as_mut() {
            try_reserve(values, group_count, "stitched colors")?;
        }
        let mut index = 0_usize;
        while index < group_counts.len() {
            let count = group_counts[index];
            if count == 0 {
                index += 1;
                continue;
            }
            let root = checked_u32(index)?;
            index += 1;
            let members = if count == 1 {
                std::slice::from_ref(&root)
            } else {
                merged_groups
                    .get(&root)
                    .ok_or_else(|| {
                        RepairError::InvalidOutput(
                            "stitch group accounting lost a merged vertex".to_owned(),
                        )
                    })?
                    .as_slice()
            };
            let output = checked_u32(vertices.len())?;
            for &member in members {
                old_to_new[member as usize] = output;
            }
            let position = average_position(source_vertices, members);
            if equal_vertices == vertices.len()
                && root as usize == vertices.len()
                && position.map(f32::to_bits) == source_vertices[root as usize].map(f32::to_bits)
            {
                equal_vertices += 1;
            }
            vertices.push(position);
            push_average_source_provenance(&mut sources, &self.vertex_sources, members)?;
            if let (Some(input), Some(output)) = (&source_attributes.normals, normals.as_mut()) {
                output.push(average_direction3(input, members));
            }
            if let (Some(input), Some(output)) = (&source_attributes.tangents, tangents.as_mut()) {
                output.push(average_tangent(input, members));
            }
            if let (Some(input), Some(output)) =
                (&source_attributes.tex_coords_0, tex_coords.as_mut())
            {
                output.push(average_array2(input, members));
            }
            if let (Some(input), Some(output)) = (&source_attributes.colors_0, colors.as_mut()) {
                output.push(average_array4(input, members));
            }
        }
        let contribution_count = sources
            .contribution_count()
            .checked_add(
                self.triangle_origins.contribution_count().ok_or(
                    RepairError::ResourceLimit {
                        resource: "provenance contributions",
                        required: usize::MAX,
                        limit: limits.max_provenance_contributions,
                    },
                )?,
            )
            .ok_or(RepairError::ResourceLimit {
                resource: "provenance contributions",
                required: usize::MAX,
                limit: limits.max_provenance_contributions,
            })?;
        limit(
            "provenance contributions",
            contribution_count,
            limits.max_provenance_contributions,
        )?;
        let triangles = map_cheap(source_triangles.len(), |triangle| {
            source_triangles[triangle].map(|vertex| old_to_new[vertex as usize])
        });
        Ok((
            Self {
                vertices,
                triangles,
                attributes: MeshAttributes {
                    normals,
                    tangents,
                    tex_coords_0: tex_coords,
                    colors_0: colors,
                },
                materials: geometry.triangle_materials().map(<[u32]>::to_vec),
                vertex_sources: sources,
                triangle_origins: std::mem::take(&mut self.triangle_origins),
                source_vertex_count: self.source_vertex_count,
                source_triangle_count: self.source_triangle_count,
            },
            old_to_new,
            equal_vertices,
        ))
    }

    fn source_triangles_for_current(&self, triangles: &[u32]) -> Result<Vec<u32>, RepairError> {
        let mut sources = Vec::new();
        try_reserve(&mut sources, triangles.len(), "boundary source ancestry")?;
        for &triangle in triangles {
            self.triangle_origins
                .visit(triangle as usize, &mut |source| sources.push(source));
        }
        sources.sort_unstable();
        sources.dedup();
        Ok(sources)
    }

    async fn fill_planar_holes<D: RepairDiagnoser>(
        &mut self,
        max_edges_per_hole: usize,
        material_policy: HoleMaterialPolicy,
        unfillable: UnfillableHolePolicy,
        limits: RepairResourceLimits,
        current: Option<Mesh>,
        diagnoser: &mut D,
    ) -> Result<(Vec<HoleFillRecord>, Option<AppendFacts>), D::Error> {
        // `current`, when given, is exactly `self.as_mesh()`.
        let current = match current {
            Some(mesh) => mesh,
            None => self.as_mesh()?,
        };
        let (boundary, totals) = diagnoser.boundaries_with_totals(&current, limits).await?;
        drop(current);
        diagnoser.trace_step("f:boundaries");
        let mut records = Vec::new();
        let mut new_triangles = 0_usize;
        if boundary.loops.is_empty() {
            return Ok((records, None));
        }
        let first_cap = self.triangles.len();
        // Caps change counts only locally: certify them from an index of
        // the current state instead of diagnosing every candidate mesh.
        let mut index = match totals {
            Some(totals) => {
                fill_index::FillIndex::local(&self.vertices, &self.triangles, &boundary.loops, totals)
            }
            None => fill_index::FillIndex::new(&self.vertices, &self.triangles),
        };
        diagnoser.trace_step("f:index");
        // Vertex provenance is unchanged by caps; triangle provenance grows
        // by the accepted caps only.
        let vertex_provenance = self.vertex_sources.contribution_count();
        let mut origin_provenance = self.triangle_origins.contribution_count();
        for (loop_index, loop_data) in boundary.loops.iter().enumerate() {
            let source_boundary_triangles =
                self.source_triangles_for_current(&loop_data.triangles)?;
            let source_vertex_contributions = loop_data
                .vertices
                .iter()
                .map(|&vertex| self.vertex_sources.to_vec(vertex as usize))
                .collect::<Vec<_>>();
            let result = triangulate_boundary_loop(
                loop_data,
                &self.vertices,
                |a, b| index.occupied(a, b),
                max_edges_per_hole,
            );
            let cap = match result {
                Ok(cap) => cap,
                Err(reason) => {
                    if unfillable == UnfillableHolePolicy::Reject {
                        return Err(RepairError::UnfillableHole { loop_index, reason }.into());
                    }
                    records.push(HoleFillRecord {
                        source_loop: loop_index,
                        boundary_vertices: loop_data.vertices.clone(),
                        source_vertex_contributions,
                        source_boundary_triangles,
                        outcome: HoleFillOutcome::Skipped(reason),
                    });
                    continue;
                }
            };
            let cap_material = match cap_material(
                self.materials.as_deref(),
                &loop_data.triangles,
                material_policy,
            ) {
                Ok(value) => value,
                Err(reason) => {
                    if unfillable == UnfillableHolePolicy::Reject {
                        return Err(RepairError::UnfillableHole { loop_index, reason }.into());
                    }
                    records.push(HoleFillRecord {
                        source_loop: loop_index,
                        boundary_vertices: loop_data.vertices.clone(),
                        source_vertex_contributions,
                        source_boundary_triangles,
                        outcome: HoleFillOutcome::Skipped(reason),
                    });
                    continue;
                }
            };
            let required_new =
                new_triangles
                    .checked_add(cap.len())
                    .ok_or(RepairError::ResourceLimit {
                        resource: "new triangles",
                        required: usize::MAX,
                        limit: limits.max_new_triangles,
                    })?;
            limit("new triangles", required_new, limits.max_new_triangles)?;
            limit(
                "triangles",
                self.triangles.len() + cap.len(),
                limits.max_triangles,
            )?;
            checked_u32(self.triangles.len() + cap.len())?;
            let added_provenance = cap
                .len()
                .checked_mul(source_boundary_triangles.len())
                .ok_or(RepairError::ResourceLimit {
                    resource: "provenance contributions",
                    required: usize::MAX,
                    limit: limits.max_provenance_contributions,
                })?;
            let current_provenance = vertex_provenance
                .checked_add(origin_provenance.ok_or(RepairError::ResourceLimit {
                    resource: "provenance contributions",
                    required: usize::MAX,
                    limit: limits.max_provenance_contributions,
                })?)
                .and_then(|count| count.checked_add(added_provenance))
                .ok_or(RepairError::ResourceLimit {
                    resource: "provenance contributions",
                    required: usize::MAX,
                    limit: limits.max_provenance_contributions,
                })?;
            limit(
                "provenance contributions",
                current_provenance,
                limits.max_provenance_contributions,
            )?;

            let old_triangle_count = self.triangles.len();
            let effect = index.evaluate(&self.vertices, &self.triangles, &cap, loop_data.vertices.len());
            try_reserve(&mut self.triangles, cap.len(), "hole cap triangles")?;
            try_reserve(&mut self.triangle_origins.caps, cap.len(), "hole cap provenance")?;
            if let Some(materials) = self.materials.as_mut() {
                try_reserve(materials, cap.len(), "hole cap materials")?;
            }
            let mut outputs = Vec::new();
            for &triangle in &cap {
                let output = checked_u32(self.triangles.len())?;
                outputs.push(output);
                self.triangles.push(triangle);
                let mut source_boundary_triangles_for_cap = Vec::new();
                try_reserve(
                    &mut source_boundary_triangles_for_cap,
                    source_boundary_triangles.len(),
                    "hole cap ancestry",
                )?;
                source_boundary_triangles_for_cap.extend_from_slice(&source_boundary_triangles);
                self.triangle_origins.caps.push(CapOrigin {
                    source_loop: loop_index,
                    source_boundary_triangles: source_boundary_triangles_for_cap,
                });
                if let (Some(materials), Some(material)) = (self.materials.as_mut(), cap_material) {
                    materials.push(material);
                }
            }
            // The candidate's diagnosis would charge its boundary edges.
            limit("boundary edges", effect.boundary_edges, limits.max_boundary_edges)?;
            // The boundary must shrink by exactly the loop; the explicit
            // count comparisons avoid relying on a manifold assumption for
            // unrelated source regions.
            if !effect.certified {
                self.triangles.truncate(old_triangle_count);
                self.triangle_origins.truncate(old_triangle_count);
                if let Some(materials) = self.materials.as_mut() {
                    materials.truncate(old_triangle_count);
                }
                let reason = HoleSkipReason::LocalTopologyCertificateFailed;
                if unfillable == UnfillableHolePolicy::Reject {
                    return Err(RepairError::UnfillableHole { loop_index, reason }.into());
                }
                records.push(HoleFillRecord {
                    source_loop: loop_index,
                    boundary_vertices: loop_data.vertices.clone(),
                    source_vertex_contributions,
                    source_boundary_triangles,
                    outcome: HoleFillOutcome::Skipped(reason),
                });
                continue;
            }
            new_triangles = required_new;
            origin_provenance =
                origin_provenance.and_then(|count| count.checked_add(added_provenance));
            index.accept(&self.vertices, &cap, checked_u32(old_triangle_count)?, effect);
            records.push(HoleFillRecord {
                source_loop: loop_index,
                boundary_vertices: loop_data.vertices.clone(),
                source_vertex_contributions,
                source_boundary_triangles,
                outcome: HoleFillOutcome::Filled {
                    output_triangles: outputs,
                },
            });
        }
        let facts = index.append_facts(&self.triangles, first_cap);
        Ok((records, Some(facts)))
    }

    /// The output mesh, and the provenance still to be built
    /// ([`RepairProvenanceParts::finish`]).
    fn finish_mesh(self) -> Result<(Mesh, RepairProvenanceParts), RepairError> {
        let mesh = Mesh::new_with_attributes_deferred(
            self.vertices,
            self.triangles,
            self.attributes,
            self.materials,
        )
        .map_err(|error| RepairError::InvalidOutput(error.to_string()))?;
        Ok((
            mesh,
            RepairProvenanceParts {
                vertex_sources: self.vertex_sources,
                triangle_origins: self.triangle_origins,
                source_vertex_count: self.source_vertex_count,
                source_triangle_count: self.source_triangle_count,
            },
        ))
    }
}

/// The provenance of a finished repair state, built after its mesh.
struct RepairProvenanceParts {
    vertex_sources: VertexSources,
    triangle_origins: TriangleOrigins,
    source_vertex_count: usize,
    source_triangle_count: usize,
}

struct RepairProvenance {
    vertex_provenance: Vec<RepairVertexProvenance>,
    triangle_provenance: Vec<RepairTriangleProvenance>,
    source_vertex_outputs: Vec<Vec<u32>>,
    source_triangle_outputs: Vec<Vec<u32>>,
}

impl RepairProvenanceParts {
    /// [`Self::finish`] in flat form: only the two source-to-output lists
    /// are built (side by side, each one counting sort over the compact
    /// sources); the vertex sources and triangle origins are moved in as
    /// they are.
    fn finish_flat(self, source: &Mesh) -> Result<FlatRepairProvenance, RepairError> {
        let vertex_sources = &self.vertex_sources;
        let triangle_origins = &self.triangle_origins;
        let (source_vertex_outputs, source_triangle_outputs) = join_parallel(
            vertex_sources.len() + triangle_origins.len(),
            || {
                index_lists_of_singles(
                    self.source_vertex_count,
                    vertex_sources.len(),
                    &vertex_sources.single,
                    Some(VertexSources::MERGED),
                    |visit| {
                        for (&output, contributions) in &vertex_sources.merged {
                            for contribution in contributions {
                                visit(output, contribution.source_vertex);
                            }
                        }
                    },
                    "source vertex outputs",
                )
            },
            || {
                index_lists_of_singles(
                    self.source_triangle_count,
                    triangle_origins.len(),
                    &triangle_origins.sources,
                    None,
                    |visit| {
                        for (index, cap) in triangle_origins.caps.iter().enumerate() {
                            let output = (triangle_origins.sources.len() + index) as u32;
                            for &source_triangle in &cap.source_boundary_triangles {
                                visit(output, source_triangle);
                            }
                        }
                    },
                    "source triangle outputs",
                )
            },
        );
        let source_vertex_outputs = source_vertex_outputs?;
        let source_triangle_outputs = source_triangle_outputs?;
        debug_assert_eq!(source.vertex_count(), source_vertex_outputs.len());
        debug_assert_eq!(source.triangle_count(), source_triangle_outputs.len());
        let _ = source;
        Ok(FlatRepairProvenance {
            vertex_sources: self.vertex_sources,
            triangle_origins: self.triangle_origins,
            source_vertex_outputs,
            source_triangle_outputs,
        })
    }

    /// The four parts are independent and are built concurrently (each in
    /// parallel); an error of the vertex outputs still comes before one of
    /// the triangle outputs.
    fn finish(self, source: &Mesh) -> Result<RepairProvenance, RepairError> {
        let vertex_sources = &self.vertex_sources;
        let triangle_origins = &self.triangle_origins;
        let items = vertex_sources.len() + triangle_origins.len();
        let ((source_vertex_outputs, source_triangle_outputs), (vertex_provenance, triangle_provenance)) =
            join_parallel(
                items,
                || {
                    join_parallel(
                        items,
                        || {
                            outputs_per_source(
                                self.source_vertex_count,
                                vertex_sources.len(),
                                |output, visit| {
                                    vertex_sources.for_each(output, |source, _| visit(source))
                                },
                                "source vertex outputs",
                            )
                        },
                        || {
                            outputs_per_source(
                                self.source_triangle_count,
                                triangle_origins.len(),
                                |output, visit| triangle_origins.visit(output, visit),
                                "source triangle outputs",
                            )
                        },
                    )
                },
                || {
                    join_parallel(
                        items,
                        || {
                            map_indices_parallel(vertex_sources.len(), |output| {
                                RepairVertexProvenance {
                                    output_vertex: output as u32,
                                    contributions: vertex_sources.to_vec(output),
                                }
                            })
                        },
                        || {
                            map_indices_parallel(triangle_origins.len(), |output| {
                                RepairTriangleProvenance {
                                    output_triangle: output as u32,
                                    origin: triangle_origins.origin(output),
                                }
                            })
                        },
                    )
                },
            );
        let source_vertex_outputs = source_vertex_outputs?;
        let source_triangle_outputs = source_triangle_outputs?;
        debug_assert_eq!(source.vertex_count(), source_vertex_outputs.len());
        debug_assert_eq!(source.triangle_count(), source_triangle_outputs.len());
        let _ = source;
        Ok(RepairProvenance {
            vertex_provenance,
            triangle_provenance,
            source_vertex_outputs,
            source_triangle_outputs,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct LoopMatch {
    loop_a: usize,
    loop_b: usize,
    rotation: usize,
    maximum_distance: f64,
}

fn match_boundary_loops(
    loops: &[BoundaryLoop],
    vertices: &[[f32; 3]],
    policy: BoundaryStitchPolicy,
    max_comparisons: usize,
) -> Result<Vec<LoopMatch>, RepairError> {
    let maximum = match policy {
        BoundaryStitchPolicy::Disabled => return Ok(Vec::new()),
        BoundaryStitchPolicy::ExactCoincidentLoops => 0.0,
        BoundaryStitchPolicy::WithinDistance { max_distance } => f64::from(max_distance),
    };
    let exact = policy == BoundaryStitchPolicy::ExactCoincidentLoops;
    let mut candidates = Vec::new();
    let mut comparisons = 0_usize;
    for loop_a in 0..loops.len() {
        for loop_b in loop_a + 1..loops.len() {
            let a = &loops[loop_a];
            let b = &loops[loop_b];
            if a.vertices.len() != b.vertices.len() || a.vertices.len() < 3 {
                continue;
            }
            for rotation in 0..b.vertices.len() {
                let mut maximum_distance = 0.0_f64;
                let mut matches = true;
                for index in 0..a.vertices.len() {
                    comparisons = comparisons
                        .checked_add(1)
                        .ok_or(RepairError::ResourceLimit {
                            resource: "boundary stitch comparisons",
                            required: usize::MAX,
                            limit: max_comparisons,
                        })?;
                    limit("boundary stitch comparisons", comparisons, max_comparisons)?;
                    let left = vertices[a.vertices[index] as usize];
                    let right = vertices[b.vertices
                        [(rotation + b.vertices.len() - index) % b.vertices.len()]
                        as usize];
                    if exact {
                        if position_key(left) != position_key(right) {
                            matches = false;
                            break;
                        }
                    } else {
                        let distance = position_distance(left, right);
                        if distance > maximum {
                            matches = false;
                            break;
                        }
                        maximum_distance = maximum_distance.max(distance);
                    }
                }
                if matches {
                    candidates.push(LoopMatch {
                        loop_a,
                        loop_b,
                        rotation,
                        maximum_distance,
                    });
                }
            }
        }
    }
    candidates.sort_unstable_by(|left, right| {
        left.maximum_distance
            .total_cmp(&right.maximum_distance)
            .then_with(|| left.loop_a.cmp(&right.loop_a))
            .then_with(|| left.loop_b.cmp(&right.loop_b))
            .then_with(|| left.rotation.cmp(&right.rotation))
    });
    let mut used = vec![false; loops.len()];
    let mut selected = Vec::new();
    for candidate in candidates {
        if !used[candidate.loop_a] && !used[candidate.loop_b] {
            used[candidate.loop_a] = true;
            used[candidate.loop_b] = true;
            selected.push(candidate);
        }
    }
    selected.sort_unstable_by_key(|pair| (pair.loop_a, pair.loop_b));
    Ok(selected)
}

fn position_distance(left: [f32; 3], right: [f32; 3]) -> f64 {
    DVec3::from(left.map(f64::from)).distance(DVec3::from(right.map(f64::from)))
}

fn find_root(parent: &mut [u32], vertex: u32) -> u32 {
    let mut root = vertex;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    let mut current = vertex;
    while parent[current as usize] != current {
        let next = parent[current as usize];
        parent[current as usize] = root;
        current = next;
    }
    root
}

fn union_min(parent: &mut [u32], left: u32, right: u32) {
    let left_root = find_root(parent, left);
    let right_root = find_root(parent, right);
    let root = left_root.min(right_root);
    parent[left_root as usize] = root;
    parent[right_root as usize] = root;
}

fn compress_parents(parent: &mut [u32]) -> Result<(), RepairError> {
    for vertex in 0..parent.len() {
        parent[vertex] = find_root(parent, checked_u32(vertex)?);
    }
    Ok(())
}

fn average_position(values: &[[f32; 3]], members: &[u32]) -> [f32; 3] {
    let inverse = 1.0 / members.len() as f64;
    std::array::from_fn(|axis| {
        (members
            .iter()
            .map(|&member| f64::from(values[member as usize][axis]))
            .sum::<f64>()
            * inverse) as f32
    })
}

/// Appends to `output` the contributions of the vertex that merges the
/// vertices `members` of `values`.
fn push_average_source_provenance(
    output: &mut VertexSources,
    values: &VertexSources,
    members: &[u32],
) -> Result<(), RepairError> {
    if members.len() == 1 {
        output.push_from(values, members[0] as usize);
        return Ok(());
    }
    let inverse = 1.0 / members.len() as f64;
    let mut weights = BTreeMap::<u32, f64>::new();
    for &member in members {
        values.for_each(member as usize, |source_vertex, weight| {
            *weights.entry(source_vertex).or_default() += weight * inverse;
        });
    }
    let mut result = Vec::new();
    try_reserve(&mut result, weights.len(), "vertex contributions")?;
    result.extend(
        weights
            .into_iter()
            .map(|(source_vertex, weight)| RepairVertexContribution {
                source_vertex,
                weight,
            }),
    );
    output.push_merged(result);
    Ok(())
}

fn average_direction3(values: &[[f32; 3]], members: &[u32]) -> [f32; 3] {
    if members.len() == 1 {
        return values[members[0] as usize];
    }
    let sum = members.iter().fold(DVec3::ZERO, |sum, &member| {
        sum + DVec3::from(values[member as usize].map(f64::from))
    });
    let direction = if sum.length_squared() > 0.0 {
        sum.normalize()
    } else {
        let fallback = DVec3::from(values[members[0] as usize].map(f64::from));
        if fallback.length_squared() > 0.0 {
            fallback.normalize()
        } else {
            DVec3::ZERO
        }
    };
    direction.to_array().map(|value| value as f32)
}

fn average_tangent(values: &[[f32; 4]], members: &[u32]) -> [f32; 4] {
    let representative = values[members[0] as usize];
    if members.len() == 1 {
        return representative;
    }
    let sum = members.iter().fold(DVec3::ZERO, |sum, &member| {
        let value = values[member as usize];
        sum + DVec3::new(
            f64::from(value[0]),
            f64::from(value[1]),
            f64::from(value[2]),
        )
    });
    let fallback = DVec3::new(
        f64::from(representative[0]),
        f64::from(representative[1]),
        f64::from(representative[2]),
    );
    let direction = if sum.length_squared() > 0.0 {
        sum.normalize()
    } else if fallback.length_squared() > 0.0 {
        fallback.normalize()
    } else {
        DVec3::ZERO
    };
    let handedness_sum = members
        .iter()
        .map(|&member| f64::from(values[member as usize][3]))
        .sum::<f64>();
    let handedness = if handedness_sum > 0.0 {
        1.0
    } else if handedness_sum < 0.0 {
        -1.0
    } else {
        representative[3]
    };
    [
        direction.x as f32,
        direction.y as f32,
        direction.z as f32,
        handedness,
    ]
}

fn average_array2(values: &[[f32; 2]], members: &[u32]) -> [f32; 2] {
    let inverse = 1.0 / members.len() as f64;
    std::array::from_fn(|axis| {
        (members
            .iter()
            .map(|&member| f64::from(values[member as usize][axis]))
            .sum::<f64>()
            * inverse) as f32
    })
}

fn average_array4(values: &[[f32; 4]], members: &[u32]) -> [f32; 4] {
    let inverse = 1.0 / members.len() as f64;
    std::array::from_fn(|axis| {
        (members
            .iter()
            .map(|&member| f64::from(values[member as usize][axis]))
            .sum::<f64>()
            * inverse) as f32
    })
}

fn triangulate_boundary_loop(
    boundary: &BoundaryLoop,
    vertices: &[[f32; 3]],
    occupied: impl Fn(u32, u32) -> bool,
    max_edges: usize,
) -> Result<Vec<[u32; 3]>, HoleSkipReason> {
    let count = boundary.vertices.len();
    if count < 3 {
        return Err(HoleSkipReason::TooFewVertices);
    }
    if count > max_edges {
        return Err(HoleSkipReason::AboveEdgeLimit);
    }
    let unique = boundary.vertices.iter().copied().collect::<BTreeSet<_>>();
    let unique_positions = boundary
        .vertices
        .iter()
        .map(|&vertex| position_key(vertices[vertex as usize]))
        .collect::<BTreeSet<_>>();
    if unique.len() != count || unique_positions.len() != count {
        return Err(HoleSkipReason::RepeatedVertex);
    }
    let points = boundary
        .vertices
        .iter()
        .map(|&vertex| vertices[vertex as usize].map(f64::from))
        .collect::<Vec<_>>();
    // Boundary positions are unique, so the first edge is non-zero. One
    // linear scan finds the first exact non-collinear support point.
    let plane = points[2..]
        .iter()
        .copied()
        .find(|&point| !collinear3(points[0], points[1], point))
        .map(|point| [points[0], points[1], point]);
    let Some(plane) = plane else {
        return Err(HoleSkipReason::DegeneratePlane);
    };
    if points
        .iter()
        .any(|&point| orient3(plane[0], plane[1], plane[2], point) != 0)
    {
        return Err(HoleSkipReason::NonPlanar);
    }
    let Some(axis) = dominant_projection_axis(plane) else {
        return Err(HoleSkipReason::DegeneratePlane);
    };

    // Reverse the source boundary direction so every cap boundary use opposes
    // its source use.
    let cap_vertices = boundary.vertices.iter().rev().copied().collect::<Vec<_>>();
    let projected = cap_vertices
        .iter()
        .map(|&vertex| project2(vertices[vertex as usize].map(f64::from), axis))
        .collect::<Vec<_>>();
    if !simple_polygon(&projected) {
        return Err(HoleSkipReason::SelfIntersectingPolygon);
    }
    let winding = polygon_orientation(&projected);
    if winding == 0 {
        return Err(HoleSkipReason::DegeneratePlane);
    }
    let mut remaining = (0..count).collect::<Vec<_>>();
    let mut result = Vec::with_capacity(count - 2);
    let mut saw_occupied = false;
    while remaining.len() > 3 {
        let mut ear = None;
        for cursor in 0..remaining.len() {
            let previous = remaining[(cursor + remaining.len() - 1) % remaining.len()];
            let current = remaining[cursor];
            let next = remaining[(cursor + 1) % remaining.len()];
            if orient2(projected[previous], projected[current], projected[next]) != winding {
                continue;
            }
            let is_original_boundary =
                boundary_edge_in_loop(cap_vertices[previous], cap_vertices[next], &cap_vertices);
            if !is_original_boundary && occupied(cap_vertices[previous], cap_vertices[next]) {
                saw_occupied = true;
                continue;
            }
            let triangle = [projected[previous], projected[current], projected[next]];
            if remaining.iter().copied().any(|point| {
                point != previous
                    && point != current
                    && point != next
                    && point_in_triangle_2d(projected[point], triangle) != PointContainment::Outside
            }) {
                continue;
            }
            ear = Some((
                cursor,
                [
                    cap_vertices[previous],
                    cap_vertices[current],
                    cap_vertices[next],
                ],
            ));
            break;
        }
        let Some((cursor, triangle)) = ear else {
            return Err(if saw_occupied {
                HoleSkipReason::OccupiedDiagonal
            } else {
                HoleSkipReason::NoExactEar
            });
        };
        result.push(triangle);
        remaining.remove(cursor);
    }
    debug_assert_eq!(remaining.len(), 3);
    let final_triangle = [
        cap_vertices[remaining[0]],
        cap_vertices[remaining[1]],
        cap_vertices[remaining[2]],
    ];
    if orient2(
        project2(vertices[final_triangle[0] as usize].map(f64::from), axis),
        project2(vertices[final_triangle[1] as usize].map(f64::from), axis),
        project2(vertices[final_triangle[2] as usize].map(f64::from), axis),
    ) != winding
    {
        return Err(HoleSkipReason::NoExactEar);
    }
    result.push(final_triangle);
    Ok(result)
}

fn boundary_edge_in_loop(a: u32, b: u32, vertices: &[u32]) -> bool {
    (0..vertices.len()).any(|index| {
        canonical_edge(vertices[index], vertices[(index + 1) % vertices.len()])
            == canonical_edge(a, b)
    })
}

fn simple_polygon(points: &[[f64; 2]]) -> bool {
    for a in 0..points.len() {
        let edge_a = [points[a], points[(a + 1) % points.len()]];
        for b in a + 1..points.len() {
            if b == a || b == (a + 1) % points.len() || a == (b + 1) % points.len() {
                continue;
            }
            let edge_b = [points[b], points[(b + 1) % points.len()]];
            if segment_contact_2d(edge_a, edge_b) != SegmentContact::None {
                return false;
            }
        }
    }
    true
}

fn polygon_orientation(points: &[[f64; 2]]) -> i8 {
    let mut expansion = Vec::new();
    for index in 0..points.len() {
        let current = points[index];
        let next = points[(index + 1) % points.len()];
        append_product(&mut expansion, current[0], next[1], 1.0);
        append_product(&mut expansion, current[1], next[0], -1.0);
    }
    expansion_sign(&expansion)
}

fn cap_material(
    materials: Option<&[u32]>,
    boundary_triangles: &[u32],
    policy: HoleMaterialPolicy,
) -> Result<Option<u32>, HoleSkipReason> {
    let Some(materials) = materials else {
        return Ok(None);
    };
    let mut counts = BTreeMap::<u32, usize>::new();
    for &triangle in boundary_triangles {
        *counts.entry(materials[triangle as usize]).or_default() += 1;
    }
    match policy {
        HoleMaterialPolicy::RejectMixed if counts.len() != 1 => Err(HoleSkipReason::MixedMaterials),
        HoleMaterialPolicy::RejectMixed | HoleMaterialPolicy::LowestBoundary => {
            Ok(counts.keys().next().copied())
        }
        HoleMaterialPolicy::MajorityBoundary => Ok(counts
            .into_iter()
            .max_by_key(|&(material, count)| (count, std::cmp::Reverse(material)))
            .map(|entry| entry.0)),
    }
}

fn enforce_no_unrequested_regression(
    before: &MeshRepairDiagnostics,
    after: &MeshRepairDiagnostics,
    source_triangle_of: &dyn Fn(usize) -> Option<Option<u32>>,
    geometry_moved: bool,
) -> Result<(), RepairError> {
    let regressions = [
        (
            "non-manifold edge",
            before.topology.non_manifold_edges,
            after.topology.non_manifold_edges,
        ),
        (
            "orientation conflict",
            before.topology.orientation_conflicts,
            after.topology.orientation_conflicts,
        ),
        (
            "degenerate triangle",
            before.exact_degenerate_triangles,
            after.exact_degenerate_triangles,
        ),
        (
            "disconnected vertex fan",
            before.disconnected_vertex_fans,
            after.disconnected_vertex_fans,
        ),
        (
            "duplicate facet",
            before.duplicate_facets.len(),
            after.duplicate_facets.len(),
        ),
    ];
    for (name, before_count, after_count) in regressions {
        if after_count > before_count {
            return Err(RepairError::InvalidOutput(format!(
                "repair increased {name} count from {before_count} to {after_count}"
            )));
        }
    }
    // `IncompleteDegenerateFacets` is still exhaustive for every
    // nondegenerate surface-facet pair. Therefore it is sufficient for this
    // non-regression comparison even though it cannot support a global-free
    // certificate. Only an explicitly disabled diagnosis lacks this evidence.
    if before.self_intersections.status != SelfIntersectionDiagnosisStatus::Disabled
        && after.self_intersections.status != SelfIntersectionDiagnosisStatus::Disabled
    {
        if geometry_moved && before.self_intersections.actionable_count() != 0 {
            return Err(RepairError::InvalidOutput(
                "tolerance stitching moved geometry whose pre-existing self-intersections prevent a global non-regression certificate"
                    .to_owned(),
            ));
        }
        let before_contacts = before
            .self_intersections
            .contacts
            .iter()
            .map(|contact| {
                (
                    contact.triangle_a,
                    contact.triangle_b,
                    contact_kind_key(contact.kind),
                )
            })
            .collect::<BTreeSet<_>>();
        for contact in &after.self_intersections.contacts {
            let left = source_triangle_of(contact.triangle_a as usize).ok_or_else(|| {
                RepairError::InvalidOutput(
                    "self-contact references missing output provenance".to_owned(),
                )
            })?;
            let right = source_triangle_of(contact.triangle_b as usize).ok_or_else(|| {
                RepairError::InvalidOutput(
                    "self-contact references missing output provenance".to_owned(),
                )
            })?;
            let (Some(source_a), Some(source_b)) = (left, right) else {
                return Err(RepairError::InvalidOutput(
                    "repair introduced an actionable self-contact involving generated hole geometry"
                        .to_owned(),
                ));
            };
            let pair = if source_a <= source_b {
                (source_a, source_b)
            } else {
                (source_b, source_a)
            };
            if !before_contacts.contains(&(pair.0, pair.1, contact_kind_key(contact.kind))) {
                return Err(RepairError::InvalidOutput(format!(
                    "repair introduced actionable self-contact between source triangles {} and {}",
                    pair.0, pair.1
                )));
            }
        }
    }
    Ok(())
}

fn contact_kind_key(kind: SelfContactKind) -> u8 {
    match kind {
        SelfContactKind::ProperCrossing => 0,
        SelfContactKind::CoplanarAreaOverlap => 1,
        SelfContactKind::BoundaryOnlyContact => 2,
    }
}

fn build_self_intersection_plan(
    after: &MeshRepairDiagnostics,
    removed_duplicates: &[DuplicateFacet],
) -> Vec<SelfIntersectionPlanEntry> {
    let mut plan = Vec::new();
    let mut duplicate_pairs = BTreeSet::new();
    for duplicate in removed_duplicates {
        plan.push(SelfIntersectionPlanEntry {
            triangle_id_space: RepairTriangleIdSpace::OriginalSource,
            triangle_a: duplicate.kept_triangle,
            triangle_b: duplicate.duplicate_triangle,
            action: SelfIntersectionPlanAction::RemoveDuplicateFacet {
                duplicate_triangle: duplicate.duplicate_triangle,
            },
        });
    }
    for duplicate in &after.duplicate_facets {
        duplicate_pairs.insert((duplicate.kept_triangle, duplicate.duplicate_triangle));
        plan.push(SelfIntersectionPlanEntry {
            triangle_id_space: RepairTriangleIdSpace::Output,
            triangle_a: duplicate.kept_triangle,
            triangle_b: duplicate.duplicate_triangle,
            action: SelfIntersectionPlanAction::RemoveDuplicateFacet {
                duplicate_triangle: duplicate.duplicate_triangle,
            },
        });
    }
    for contact in &after.self_intersections.contacts {
        if duplicate_pairs.contains(&(contact.triangle_a, contact.triangle_b)) {
            continue;
        }
        plan.push(SelfIntersectionPlanEntry {
            triangle_id_space: RepairTriangleIdSpace::Output,
            triangle_a: contact.triangle_a,
            triangle_b: contact.triangle_b,
            action: SelfIntersectionPlanAction::RequiresSurfaceArrangement,
        });
    }
    plan.sort_unstable_by_key(|entry| {
        (
            entry.triangle_id_space,
            entry.triangle_a,
            entry.triangle_b,
            plan_action_key(entry.action),
        )
    });
    plan
}

fn plan_action_key(action: SelfIntersectionPlanAction) -> u8 {
    match action {
        SelfIntersectionPlanAction::RemoveDuplicateFacet { .. } => 0,
        SelfIntersectionPlanAction::RequiresSurfaceArrangement => 1,
    }
}

pub(crate) fn collinear3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    orient2([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]) == 0
        && orient2([a[0], a[2]], [b[0], b[2]], [c[0], c[2]]) == 0
        && orient2([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]) == 0
}

fn orient3_approx(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let ad = subtract3(a, d);
    let bd = subtract3(b, d);
    let cd = subtract3(c, d);
    -(ad[0] * (bd[1] * cd[2] - bd[2] * cd[1])
        + ad[1] * (bd[2] * cd[0] - bd[0] * cd[2])
        + ad[2] * (bd[0] * cd[1] - bd[1] * cd[0]))
}

fn subtract3(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

/// Adaptive exact 2D orientation sign.  Coordinate-subtraction tails are
/// included in the fallback expansion.
fn orient2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    let acx = a[0] - c[0];
    let acy = a[1] - c[1];
    let bcx = b[0] - c[0];
    let bcy = b[1] - c[1];
    let left = acx * bcy;
    let right = acy * bcx;
    let determinant = left - right;
    let error_bound = 3.330_669_062_177_372_2e-16 * (left.abs() + right.abs());
    if determinant.abs() > error_bound {
        return if determinant > 0.0 { 1 } else { -1 };
    }
    // A zero difference vector makes every expansion term vanish.
    if (acx == 0.0 && acy == 0.0) || (bcx == 0.0 && bcy == 0.0) {
        return 0;
    }
    expansion_sign(orient2_exact_expansion(a, b, c).as_slice())
}

fn orient2_exact_expansion(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Expansion<16> {
    let acx = difference_expansion(a[0], c[0]);
    let acy = difference_expansion(a[1], c[1]);
    let bcx = difference_expansion(b[0], c[0]);
    let bcy = difference_expansion(b[1], c[1]);
    let mut expansion = Expansion::new();
    append_expansion_product(&mut expansion, &acx, &bcy, 1.0);
    append_expansion_product(&mut expansion, &acy, &bcx, -1.0);
    expansion
}

/// Adaptive exact 3D orientation sign with subtraction-tail expansion.
fn orient3(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    let ad = subtract3(a, d);
    let bd = subtract3(b, d);
    let cd = subtract3(c, d);
    let determinant = orient3_approx(a, b, c, d);
    let permanent = ((bd[1] * cd[2]).abs() + (bd[2] * cd[1]).abs()) * ad[0].abs()
        + ((bd[2] * cd[0]).abs() + (bd[0] * cd[2]).abs()) * ad[1].abs()
        + ((bd[0] * cd[1]).abs() + (bd[1] * cd[0]).abs()) * ad[2].abs();
    let error_bound = 7.771_561_172_376_103e-16 * permanent;
    if determinant.abs() > error_bound {
        return if determinant > 0.0 { 1 } else { -1 };
    }
    // A zero difference vector makes every expansion term vanish.
    if ad == [0.0; 3] || bd == [0.0; 3] || cd == [0.0; 3] {
        return 0;
    }
    expansion_sign(orient3_exact_expansion(a, b, c, d).as_slice())
}

fn orient3_exact_expansion(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Expansion<192> {
    let ad: [[f64; 2]; 3] = std::array::from_fn(|axis| difference_expansion(a[axis], d[axis]));
    let bd: [[f64; 2]; 3] = std::array::from_fn(|axis| difference_expansion(b[axis], d[axis]));
    let cd: [[f64; 2]; 3] = std::array::from_fn(|axis| difference_expansion(c[axis], d[axis]));
    let terms = [
        (0, 1, 2, -1.0),
        (1, 2, 0, -1.0),
        (2, 0, 1, -1.0),
        (2, 1, 0, 1.0),
        (1, 0, 2, 1.0),
        (0, 2, 1, 1.0),
    ];
    let mut expansion = Expansion::new();
    for (x, y, z, sign) in terms {
        append_expansion_triple(&mut expansion, &ad[x], &bd[y], &cd[z], sign);
    }
    expansion
}

fn difference_expansion(left: f64, right: f64) -> [f64; 2] {
    let (high, low) = two_sum(left, -right);
    [low, high]
}

/// A nonoverlapping expansion of at most `N` components on the stack; the
/// arithmetic is the allocation-free equal of growing a `Vec`.
struct Expansion<const N: usize> {
    len: usize,
    data: [f64; N],
}

impl<const N: usize> Expansion<N> {
    fn new() -> Self {
        Self {
            len: 0,
            data: [0.0; N],
        }
    }

    fn as_slice(&self) -> &[f64] {
        &self.data[..self.len]
    }

    /// Adds `value`: one two-sum sweep, keeping nonzero errors in order.
    fn grow(&mut self, value: f64) {
        if value == 0.0 {
            return;
        }
        let mut accumulator = value;
        let mut written = 0;
        for index in 0..self.len {
            let (sum, error) = two_sum(accumulator, self.data[index]);
            if error != 0.0 {
                self.data[written] = error;
                written += 1;
            }
            accumulator = sum;
        }
        if accumulator != 0.0 || written == 0 {
            self.data[written] = accumulator;
            written += 1;
        }
        self.len = written;
    }
}

fn append_expansion_product<const N: usize>(
    expansion: &mut Expansion<N>,
    left: &[f64],
    right: &[f64],
    sign: f64,
) {
    for &left_component in left {
        for &right_component in right {
            append_product(expansion, left_component, right_component, sign);
        }
    }
}

fn append_expansion_triple<const N: usize>(
    expansion: &mut Expansion<N>,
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

/// Growable expansions (the stack one, or a `Vec` for unbounded lengths).
trait GrowExpansion {
    fn grow(&mut self, value: f64);
}

impl<const N: usize> GrowExpansion for Expansion<N> {
    fn grow(&mut self, value: f64) {
        Expansion::grow(self, value);
    }
}

impl GrowExpansion for Vec<f64> {
    fn grow(&mut self, value: f64) {
        if value == 0.0 {
            return;
        }
        let mut accumulator = value;
        let mut written = 0;
        for index in 0..self.len() {
            let (sum, error) = two_sum(accumulator, self[index]);
            if error != 0.0 {
                self[written] = error;
                written += 1;
            }
            accumulator = sum;
        }
        self.truncate(written);
        if accumulator != 0.0 || written == 0 {
            self.push(accumulator);
        }
    }
}

fn append_product(expansion: &mut impl GrowExpansion, left: f64, right: f64, sign: f64) {
    if left == 0.0 || right == 0.0 {
        return;
    }
    let (high, low) = two_product(left, right);
    expansion.grow(low * sign);
    expansion.grow(high * sign);
}

fn append_triple_product<const N: usize>(
    expansion: &mut Expansion<N>,
    first: f64,
    second: f64,
    third: f64,
    sign: f64,
) {
    if first == 0.0 || second == 0.0 || third == 0.0 {
        return;
    }
    let (product_high, product_low) = two_product(first, second);
    let mut term = Expansion::<4>::new();
    append_product(&mut term, product_low, third, sign);
    append_product(&mut term, product_high, third, sign);
    for &component in term.as_slice() {
        expansion.grow(component);
    }
}

fn expansion_sign(expansion: &[f64]) -> i8 {
    match expansion.iter().rev().find(|&&component| component != 0.0) {
        Some(&component) if component > 0.0 => 1,
        Some(_) => -1,
        None => 0,
    }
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
mod provenance_build_tests {
    use super::*;

    /// The serial build that the parallel counting sort replaced (wave 9),
    /// kept verbatim as the reference.
    fn outputs_per_source_serial(
        source_count: usize,
        output_count: usize,
        sources_of: impl Fn(usize, &mut dyn FnMut(u32)),
    ) -> Vec<Vec<u32>> {
        let mut offsets = vec![0_usize; source_count + 1];
        for output in 0..output_count {
            sources_of(output, &mut |source| offsets[source as usize + 1] += 1);
        }
        for source in 0..source_count {
            offsets[source + 1] += offsets[source];
        }
        let mut outputs = vec![0_u32; offsets[source_count]];
        let mut cursor = offsets[..source_count].to_vec();
        for output in 0..output_count {
            sources_of(output, &mut |source| {
                outputs[cursor[source as usize]] = output as u32;
                cursor[source as usize] += 1;
            });
        }
        (0..source_count)
            .map(|source| outputs[offsets[source]..offsets[source + 1]].to_vec())
            .collect()
    }

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    /// Random provenance: mostly one source per output (near the identity,
    /// as after a repair), some outputs with several sources (repeats
    /// included), some sources named by many outputs and some by none.
    fn random_sources(seed: u64, sources: usize, outputs: usize) -> Vec<Vec<u32>> {
        let mut state = seed;
        (0..outputs)
            .map(|output| {
                let pick = lcg(&mut state) % 100;
                if pick < 80 {
                    vec![(output % sources) as u32]
                } else if pick < 90 {
                    let count = 1 + lcg(&mut state) as usize % 6;
                    (0..count)
                        .map(|_| lcg(&mut state) % sources as u32)
                        .collect()
                } else if pick < 95 {
                    // Repeated source within one output, and a hot source.
                    vec![7 % sources as u32, 7 % sources as u32]
                } else {
                    Vec::new()
                }
            })
            .collect()
    }

    #[test]
    fn parallel_outputs_per_source_equals_serial_build() {
        for (seed, sources, outputs) in [
            (1_u64, 1_usize, 0_usize),
            (2, 1, 5),
            (3, 10, 37),
            (4, 1000, 999),
            (5, 50_000, 120_000),
            (6, 200_000, 150_000),
        ] {
            let provenance = random_sources(seed, sources, outputs);
            let visit = |output: usize, visit: &mut dyn FnMut(u32)| {
                for &source in &provenance[output] {
                    visit(source);
                }
            };
            let expected = outputs_per_source_serial(sources, outputs, visit);
            let actual = outputs_per_source(sources, outputs, visit, "test").unwrap();
            assert_eq!(actual, expected, "seed {seed}");
            let flat = index_lists_per_source(sources, outputs, visit, "test").unwrap();
            // The same lists from the direct form: an output with exactly
            // one source as a single, every other pair as an extra.
            const SKIP: u32 = u32::MAX;
            let singles = provenance
                .iter()
                .map(|list| if list.len() == 1 { list[0] } else { SKIP })
                .collect::<Vec<u32>>();
            let extras = |visit: &mut dyn FnMut(u32, u32)| {
                for (output, list) in provenance.iter().enumerate() {
                    if list.len() != 1 {
                        for &source in list {
                            visit(output as u32, source);
                        }
                    }
                }
            };
            let direct =
                index_lists_of_singles(sources, outputs, &singles, Some(SKIP), extras, "test")
                    .unwrap();
            assert_eq!(direct, flat, "seed {seed}");
            // Without a skip tag: every leading output is a single.
            let leading = provenance.iter().take_while(|list| list.len() == 1).count();
            let singles = provenance[..leading].iter().map(|list| list[0]).collect::<Vec<u32>>();
            let extras = |visit: &mut dyn FnMut(u32, u32)| {
                for (output, list) in provenance.iter().enumerate().skip(leading) {
                    for &source in list {
                        visit(output as u32, source);
                    }
                }
            };
            let direct =
                index_lists_of_singles(sources, outputs, &singles, None, extras, "test").unwrap();
            assert_eq!(direct, flat, "seed {seed}");
            assert_eq!(flat.len(), sources, "seed {seed}");
            assert_eq!(flat.to_vecs(), expected, "seed {seed}");
            assert!(flat.iter().eq(expected.iter().map(Vec::as_slice)), "seed {seed}");
            assert_eq!(flat.get(sources), None);
        }
    }

    #[test]
    fn in_place_duplicate_removal_equals_copying_removal() {
        let mut state = 23_u64;
        let triangle_count = 20_000_usize;
        let vertices = (0..1000).map(|v| [v as f32, 0.0, 1.0]).collect::<Vec<_>>();
        let triangles = (0..triangle_count)
            .map(|_| {
                [
                    lcg(&mut state) % 1000,
                    lcg(&mut state) % 1000,
                    lcg(&mut state) % 1000,
                ]
            })
            .collect::<Vec<_>>();
        let materials = (0..triangle_count as u32).map(|t| t * 7 % 13).collect();
        let mesh = Mesh::new_with_attributes(
            vertices,
            triangles,
            MeshAttributes::default(),
            Some(materials),
        )
        .unwrap();
        let mut duplicates = (0..300)
            .map(|_| DuplicateFacet {
                kept_triangle: 0,
                duplicate_triangle: lcg(&mut state) % (triangle_count as u32 + 50),
                same_winding: true,
            })
            .collect::<Vec<_>>();
        duplicates.push(DuplicateFacet {
            kept_triangle: 0,
            duplicate_triangle: 0,
            same_winding: false,
        });
        duplicates.push(DuplicateFacet {
            kept_triangle: 0,
            duplicate_triangle: triangle_count as u32 - 1,
            same_winding: false,
        });
        let mut actual = MutableRepairMesh::from_source(&mesh, RepairResourceLimits::default())
            .unwrap();
        // Hole-fill caps after the source triangles, some of them removed.
        for cap in 0..40_u32 {
            actual.triangles.push([cap, cap + 1, cap + 2]);
            actual.materials.as_mut().unwrap().push(cap % 5);
            actual.triangle_origins.caps.push(CapOrigin {
                source_loop: cap as usize % 3,
                source_boundary_triangles: vec![9, cap, 9],
            });
        }
        duplicates.push(DuplicateFacet {
            kept_triangle: 0,
            duplicate_triangle: triangle_count as u32 + 7,
            same_winding: true,
        });
        duplicates.push(DuplicateFacet {
            kept_triangle: 0,
            duplicate_triangle: triangle_count as u32 + 39,
            same_winding: true,
        });
        let source = MutableRepairMesh {
            vertices: actual.vertices.clone(),
            triangles: actual.triangles.clone(),
            attributes: actual.attributes.clone(),
            materials: actual.materials.clone(),
            vertex_sources: actual.vertex_sources.clone(),
            triangle_origins: actual.triangle_origins.clone(),
            source_vertex_count: actual.source_vertex_count,
            source_triangle_count: actual.source_triangle_count,
        };
        // The copying removal of wave 9, verbatim.
        let removed = duplicates
            .iter()
            .map(|duplicate| duplicate.duplicate_triangle)
            .collect::<BTreeSet<_>>();
        let mut keep = vec![true; source.triangles.len()];
        for &triangle in &removed {
            if let Some(slot) = keep.get_mut(triangle as usize) {
                *slot = false;
            }
        }
        let mut triangles = Vec::new();
        let mut origins = Vec::new();
        let mut materials = source.materials.as_ref().map(|_| Vec::new());
        let source_origins = (0..source.triangle_origins.len())
            .map(|index| source.triangle_origins.origin(index))
            .collect::<Vec<_>>();
        for (triangle, (&indices, origin)) in source
            .triangles
            .iter()
            .zip(&source_origins)
            .enumerate()
        {
            if !keep[triangle] {
                continue;
            }
            triangles.push(indices);
            origins.push(origin.clone());
            if let (Some(source), Some(output)) = (&source.materials, materials.as_mut()) {
                output.push(source[triangle]);
            }
        }
        let (reported, removed_triangles) = actual.remove_duplicate_facets(&duplicates).unwrap();
        assert_eq!(reported, duplicates);
        assert_eq!(
            removed_triangles,
            removed
                .iter()
                .copied()
                .filter(|&triangle| (triangle as usize) < source.triangles.len())
                .collect::<Vec<_>>()
        );
        assert_eq!(actual.triangles, triangles);
        assert_eq!(actual.triangle_origins, TriangleOrigins::from_origins(&origins));
        assert_eq!(
            (0..actual.triangle_origins.len())
                .map(|index| actual.triangle_origins.origin(index))
                .collect::<Vec<_>>(),
            origins
        );
        assert_eq!(actual.materials, materials);
        assert_eq!(actual.vertices, source.vertices);
    }

    /// A triangle soup on few positions: coincident vertices, repeated
    /// indices, collinear corners, shared and open edges, and duplicate
    /// facets through the same and through other vertices.
    fn defective_soup(seed: u64, vertex_count: u32, triangle_count: usize) -> Mesh {
        let mut state = seed;
        let positions = (vertex_count / 2).max(4);
        let vertices = (0..vertex_count)
            .map(|vertex| {
                // Later vertices repeat earlier positions; some zeros are -0.0.
                let point = if vertex < positions { vertex } else { lcg(&mut state) % positions };
                let zero = if vertex % 3 == 0 { -0.0 } else { 0.0 };
                [(point % 7) as f32, (point / 7) as f32, zero]
            })
            .collect::<Vec<_>>();
        let mut triangles = Vec::with_capacity(triangle_count);
        while triangles.len() < triangle_count {
            let triangle = match lcg(&mut state) % 8 {
                // A copy of an earlier triangle: rotated, flipped, or the same.
                0 | 1 if !triangles.is_empty() => {
                    let [a, b, c]: [u32; 3] =
                        triangles[lcg(&mut state) as usize % triangles.len()];
                    match lcg(&mut state) % 3 {
                        0 => [b, c, a],
                        1 => [a, c, b],
                        _ => [a, b, c],
                    }
                }
                // A copy through other vertices at the same positions.
                2 if !triangles.is_empty() => {
                    let source: [u32; 3] = triangles[lcg(&mut state) as usize % triangles.len()];
                    source.map(|vertex| {
                        let key = vertices[vertex as usize].map(|value: f32| (value + 0.0).to_bits());
                        let twins = (0..vertex_count)
                            .filter(|&other| {
                                vertices[other as usize].map(|value: f32| (value + 0.0).to_bits()) == key
                            })
                            .collect::<Vec<_>>();
                        twins[lcg(&mut state) as usize % twins.len()]
                    })
                }
                // A repeated index.
                3 => {
                    let a = lcg(&mut state) % vertex_count;
                    [a, a, lcg(&mut state) % vertex_count]
                }
                _ => [
                    lcg(&mut state) % vertex_count,
                    lcg(&mut state) % vertex_count,
                    lcg(&mut state) % vertex_count,
                ],
            };
            triangles.push(triangle);
        }
        Mesh::new(vertices, triangles).unwrap()
    }

    #[test]
    fn derived_removal_counts_equal_the_whole_mesh_diagnosis() {
        let limits = RepairResourceLimits::default();
        let strategy = BoundaryIndexStrategy::SortedEvents;
        let policy = SelfIntersectionPolicy::Disabled;
        let mut derived_cases = 0;
        let mut boundary_changes = 0;
        // (seed, vertices, triangles); the last one takes the parallel scan.
        let mut cases = (1..=60_u64)
            .map(|seed| (seed, 12 + (seed as u32 * 7) % 90, 20 + (seed as usize * 37) % 500))
            .collect::<Vec<_>>();
        cases.push((61, 3000, 70_000));
        for (seed, vertex_count, triangle_count) in cases {
            let mesh = defective_soup(seed, vertex_count, triangle_count);
            let (diagnostics, _) =
                diagnose_mesh_with_boundaries(&mesh, policy, limits, strategy).unwrap();
            let counts = CertificateCounts::of(&diagnostics);
            let uses = boundary_uses_sorted(mesh.triangles()).unwrap();
            assert_eq!(uses.len(), counts.boundary_edges, "seed {seed}");
            let duplicates = diagnostics
                .duplicate_facets
                .iter()
                .map(|duplicate| duplicate.duplicate_triangle)
                .collect::<Vec<_>>();
            assert!(duplicates.windows(2).all(|pair| pair[0] < pair[1]), "seed {seed}");
            // Every duplicate, every second one, one, none.
            let subsets = [
                duplicates.clone(),
                duplicates.iter().copied().step_by(2).collect(),
                duplicates.iter().copied().skip(duplicates.len() / 2).take(1).collect(),
                Vec::new(),
            ];
            for removed in subsets {
                let kept = mesh
                    .triangles()
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| removed.binary_search(&(*index as u32)).is_err())
                    .map(|(_, triangle)| *triangle)
                    .collect::<Vec<_>>();
                let reduced = Mesh::new(mesh.vertices().to_vec(), kept).unwrap();
                let (expected, expected_boundary) =
                    diagnose_mesh_with_boundaries(&reduced, policy, limits, strategy).unwrap();
                let (derived, boundary, derived_uses) =
                    derive_counts_after_removal(&mesh, counts, &uses, &removed, usize::MAX, limits)
                        .unwrap_or_else(|why| panic!("seed {seed}: not derived, {why:?}"));
                assert_eq!(
                    sorted_uses(derived_uses),
                    sorted_uses(boundary_uses_sorted(reduced.triangles()).unwrap()),
                    "seed {seed}"
                );
                assert_eq!(derived, CertificateCounts::of(&expected), "seed {seed}");
                assert_eq!(boundary.open_trails, expected_boundary.open_trails, "seed {seed}");
                assert_eq!(boundary.loops.len(), expected_boundary.loops.len(), "seed {seed}");
                for (actual, expected) in boundary.loops.iter().zip(&expected_boundary.loops) {
                    assert_eq!(actual.vertices, expected.vertices, "seed {seed}");
                    assert_eq!(actual.triangles, expected.triangles, "seed {seed}");
                }
                derived_cases += 1;
                boundary_changes += usize::from(derived.boundary_edges != counts.boundary_edges);
                // The boundary-edge limit is left to the whole-mesh diagnosis.
                let tight = RepairResourceLimits {
                    max_boundary_edges: derived.boundary_edges.saturating_sub(1),
                    ..limits
                };
                assert_eq!(
                    derive_counts_after_removal(&mesh, counts, &uses, &removed, usize::MAX, tight)
                        .err(),
                    (derived.boundary_edges > 0).then_some(NotDerived::Unavailable),
                    "seed {seed}"
                );
            }
            // A triangle that is not in range, or a list out of order.
            let count = mesh.triangle_count() as u32;
            let unlimited = usize::MAX;
            for removed in [&[count][..], &[1, 1][..]] {
                assert_eq!(
                    derive_counts_after_removal(&mesh, counts, &uses, removed, unlimited, limits).err(),
                    Some(NotDerived::Unavailable)
                );
            }
        }
        assert!(derived_cases >= 200, "{derived_cases}");
        assert!(boundary_changes >= 20, "{boundary_changes} cases changed the boundary");
    }

    /// `mesh` with a second copy of every `step`-th triangle appended
    /// (rotated or flipped): a doubled surface for `step` 1.
    fn with_doubled_triangles(mesh: &Mesh, step: usize) -> Mesh {
        let mut triangles = mesh.triangles().to_vec();
        for (index, &[a, b, c]) in mesh.triangles().iter().enumerate().step_by(step) {
            triangles.push(if index % 2 == 0 { [b, c, a] } else { [a, c, b] });
        }
        Mesh::new(mesh.vertices().to_vec(), triangles).unwrap()
    }

    #[test]
    fn derived_removal_counts_on_duplicate_heavy_meshes_and_their_cutoff() {
        let limits = RepairResourceLimits::default();
        let strategy = BoundaryIndexStrategy::SortedEvents;
        let policy = SelfIntersectionPolicy::Disabled;
        // Three soups, each doubled entirely and by a tenth; the last one
        // takes the parallel scan.
        let bases = [
            defective_soup(2, 30, 120),
            defective_soup(3, 60, 400),
            defective_soup(4, 4000, 40_000),
        ];
        for (case, base) in bases.iter().enumerate() {
            for step in [1_usize, 10] {
                let mesh = with_doubled_triangles(base, step);
                let (diagnostics, _) =
                    diagnose_mesh_with_boundaries(&mesh, policy, limits, strategy).unwrap();
                let counts = CertificateCounts::of(&diagnostics);
                let uses = boundary_uses_sorted(mesh.triangles()).unwrap();
                let removed = diagnostics
                    .duplicate_facets
                    .iter()
                    .map(|duplicate| duplicate.duplicate_triangle)
                    .collect::<Vec<_>>();
                assert!(removed.len() >= base.triangle_count().div_ceil(step), "case {case}");
                let kept = mesh
                    .triangles()
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| removed.binary_search(&(*index as u32)).is_err())
                    .map(|(_, triangle)| *triangle)
                    .collect::<Vec<_>>();
                let reduced = Mesh::new(mesh.vertices().to_vec(), kept).unwrap();
                let (expected, expected_boundary) =
                    diagnose_mesh_with_boundaries(&reduced, policy, limits, strategy).unwrap();
                // Without a cutoff the derivation covers (nearly) the whole
                // mesh and still equals the whole-mesh diagnosis.
                let (derived, boundary, _) =
                    derive_counts_after_removal(&mesh, counts, &uses, &removed, usize::MAX, limits)
                        .unwrap_or_else(|why| panic!("case {case} step {step}: {why:?}"));
                assert_eq!(derived, CertificateCounts::of(&expected), "case {case} step {step}");
                assert_eq!(derived.duplicate_facets, 0, "case {case} step {step}");
                assert_eq!(boundary.open_trails, expected_boundary.open_trails, "case {case}");
                assert_eq!(boundary.loops.len(), expected_boundary.loops.len(), "case {case}");
                for (actual, expected) in boundary.loops.iter().zip(&expected_boundary.loops) {
                    assert_eq!(actual.vertices, expected.vertices, "case {case} step {step}");
                    assert_eq!(actual.triangles, expected.triangles, "case {case} step {step}");
                }
                // The cutoff: declined below the number of triangles that
                // touch a removed one, derived from it on.
                let vertices_of_removed = removed
                    .iter()
                    .flat_map(|&triangle| mesh.triangles()[triangle as usize])
                    .collect::<BTreeSet<u32>>();
                let near = mesh
                    .triangles()
                    .iter()
                    .filter(|triangle| triangle.iter().any(|vertex| vertices_of_removed.contains(vertex)))
                    .count();
                assert!(near >= removed.len());
                for (max_near, expect) in [
                    (near, None),
                    (near - 1, Some(NotDerived::TooManyNear)),
                    (removed.len() - 1, Some(NotDerived::TooManyNear)),
                ] {
                    assert_eq!(
                        derive_counts_after_removal(&mesh, counts, &uses, &removed, max_near, limits)
                            .err(),
                        expect,
                        "case {case} step {step} max_near {max_near}"
                    );
                }
            }
        }
    }

    fn sorted_uses(uses: Vec<EdgeEvent>) -> Vec<(u32, u32, u32)> {
        let mut uses = uses
            .into_iter()
            .map(|event| {
                assert_eq!(event.vertices, canonical_edge(event.from, event.to));
                (event.from, event.to, event.triangle)
            })
            .collect::<Vec<_>>();
        uses.sort_unstable();
        uses
    }

    /// Two closed discs of `sides` triangles each around one centre vertex
    /// (a fan of `2 * sides` triangles in two pieces), a third disc around
    /// another vertex that shares one rim vertex with it, and a stray
    /// triangle with a repeated index.
    fn two_discs(sides: u32) -> Mesh {
        let rim = |index: u32, height: f32| {
            let angle = std::f64::consts::TAU * f64::from(index) / f64::from(sides);
            [angle.cos() as f32, angle.sin() as f32, height]
        };
        let mut vertices = vec![[0.0, 0.0, 0.0]];
        vertices.extend((0..sides).map(|index| rim(index, 0.0)));
        vertices.extend((0..sides).map(|index| rim(index, 1.0)));
        let mut triangles = Vec::new();
        for index in 0..sides {
            let next = (index + 1) % sides;
            triangles.push([0, 1 + index, 1 + next]);
            triangles.push([0, 1 + sides + next, 1 + sides + index]);
        }
        let centre = vertices.len() as u32;
        vertices.push([3.0, 0.0, 0.0]);
        for index in 0..sides {
            let next = (index + 1) % sides;
            let at = |index: u32| if index == 0 { 1 } else { centre + index };
            if index > 0 {
                vertices.push([3.0 + rim(index, 0.0)[0], rim(index, 0.0)[1], 0.0]);
            }
            triangles.push([centre, at(index), at(next)]);
        }
        triangles.push([centre, centre, 1]);
        Mesh::new(vertices, triangles).unwrap()
    }

    fn boundary_table(boundary: &BoundaryAnalysis) -> (Vec<(Vec<u32>, Vec<u32>)>, usize) {
        (
            boundary
                .loops
                .iter()
                .map(|loop_| (loop_.vertices.clone(), loop_.triangles.clone()))
                .collect(),
            boundary.open_trails,
        )
    }

    #[test]
    fn bucket_diagnosis_equals_the_sorted_events_diagnosis() {
        let strategy = BoundaryIndexStrategy::SortedEvents;
        let mut meshes = (0..60_u64)
            .map(|seed| {
                defective_soup(seed, 4 + (seed as u32 * 7) % 60, 1 + (seed as usize * 13) % 200)
            })
            .collect::<Vec<_>>();
        // Parallel bucket scans and the parallel scalar terms.
        meshes.push(defective_soup(61, 20_000, 70_000));
        // Fans of 6 to 80 triangles: the bit-set test up to 32, the sorted
        // links above; a fan of 9000 at the apexes.
        for sides in [3, 10, 16, 17, 20, 40] {
            meshes.push(two_discs(sides));
        }
        meshes.push(seamed_bipyramid(12, true));
        meshes.push(seamed_bipyramid(9000, false));
        // Exactly collinear, nearly collinear and regular triangles at every
        // scale: the exact zero-area test after the relative-area one.
        let slivers = slivers();
        assert!(slivers.triangle_count() < SERIAL_BELOW);
        let sliver_reference = diagnose_mesh_with_uses_sorted(
            &slivers,
            SelfIntersectionPolicy::Disabled,
            RepairResourceLimits::default(),
            strategy,
        )
        .unwrap()
        .0;
        let (exact, relative) = (
            sliver_reference.exact_degenerate_triangles,
            sliver_reference.topology.degenerate_triangles,
        );
        assert!(exact >= 30 && relative > exact && relative < slivers.triangle_count());
        meshes.push(slivers);
        let mut compared = 0;
        let mut disconnected = 0;
        let mut duplicates = 0;
        for mesh in &meshes {
            let small = mesh.triangle_count() <= 200;
            for policy in [SelfIntersectionPolicy::Disabled, SelfIntersectionPolicy::Diagnose] {
                if policy == SelfIntersectionPolicy::Diagnose && !small {
                    continue;
                }
                for limits in [
                    RepairResourceLimits::default(),
                    RepairResourceLimits {
                        max_boundary_edges: 5,
                        ..RepairResourceLimits::default()
                    },
                ] {
                    let fast = diagnose_mesh_with_uses(mesh, policy, limits, strategy);
                    let reference = diagnose_mesh_with_uses_sorted(mesh, policy, limits, strategy);
                    match (fast, reference) {
                        (Ok(fast), Ok(reference)) => {
                            assert_eq!(fast.0, reference.0);
                            assert_eq!(boundary_table(&fast.1), boundary_table(&reference.1));
                            assert_eq!(fast.2, reference.2);
                            compared += 1;
                            disconnected += fast.0.disconnected_vertex_fans;
                            duplicates += fast.0.duplicate_facets.len();
                        }
                        (Err(fast), Err(reference)) => {
                            assert_eq!(format!("{fast:?}"), format!("{reference:?}"));
                        }
                        (fast, reference) => panic!(
                            "bucket diagnosis {:?}, sorted events {:?}",
                            fast.map(|_| ()),
                            reference.map(|_| ())
                        ),
                    }
                }
            }
        }
        assert!(compared >= 60, "{compared}");
        assert!(disconnected >= 10, "{disconnected}");
        assert!(duplicates >= 100, "{duplicates}");
    }

    /// Corner triples at scales from `2^-140` (subnormal coordinates) to
    /// `2^100`: exactly collinear ones (integer points on a line, and a line
    /// through coordinates of very different magnitude), the same with one
    /// coordinate moved by one unit in the last place (nearly collinear, not
    /// exactly), and regular triangles.
    fn sliver_triples() -> Vec<[[f32; 3]; 3]> {
        let ulp = |value: f32| f32::from_bits(value.to_bits() + 1);
        let mut triples = Vec::new();
        for exponent in [-140, -100, -20, -1, 0, 3, 20, 100] {
            // In f64: on macOS and Linux f32 `powi` gives zero below 2^-127.
            let scale = 2.0_f64.powi(exponent) as f32;
            for (start, direction) in [
                ([1.0, -2.0, 3.0], [2.0, 1.0, -1.0]),
                ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                ([5.0, 7.0, -3.0], [0.0, 3.0, 2.0]),
                ([-4.0, 1.0, 6.0], [1.0, 0.0, 0.0]),
            ] {
                let point = |t: f32| -> [f32; 3] {
                    std::array::from_fn(|axis| (start[axis] + t * direction[axis]) * scale)
                };
                let (a, b, c) = (point(0.0), point(1.0), point(3.0));
                triples.push([a, b, c]);
                triples.push([b, c, a]);
                let mut moved = c;
                moved[1] = ulp(moved[1]);
                triples.push([a, b, moved]);
                triples.push([a, b, [c[0] + scale, c[1] - scale, c[2] + 2.0 * scale]]);
            }
        }
        let (tiny, huge) = (2.0_f32.powi(-100), 2.0_f32.powi(100));
        triples.push([[0.0, 0.0, 0.0], [tiny, 0.0, 0.0], [huge, 0.0, 0.0]]);
        triples.push([[0.0, 0.0, 0.0], [tiny, 0.0, 0.0], [huge, tiny, 0.0]]);
        triples.push([[huge, huge, 0.0], [tiny, tiny, 0.0], [-huge, -huge, 0.0]]);
        triples
    }

    /// Every [`sliver_triples`] triple as a triangle of its own.
    fn slivers() -> Mesh {
        let triples = sliver_triples();
        let vertices = triples.iter().flatten().copied().collect::<Vec<_>>();
        let triangles = (0..triples.len() as u32)
            .map(|index| [3 * index, 3 * index + 1, 3 * index + 2])
            .collect::<Vec<_>>();
        Mesh::new(vertices, triangles).unwrap()
    }

    /// The relative-area test of the topology report never passes exactly
    /// collinear corners (the reason the bucket diagnosis runs the exact
    /// test only after it): on the sliver triples, on every permutation,
    /// and on nearly collinear random triples at every scale.
    #[test]
    fn relative_area_test_never_passes_collinear_corners() {
        let mut triples = sliver_triples();
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..50_000 {
            // Coordinates up to 320 * 2^99, below f32::MAX.
            let exponent = (next() % 220) as i32 - 120;
            let scale = 2.0_f32.powi(exponent);
            let mut point = || (next() % 64) as f32 - 32.0;
            let start = [point(), point(), point()];
            let direction = [point(), point(), point()];
            let t = (next() % 9) as f32 + 1.0;
            let at = |t: f32| -> [f32; 3] {
                std::array::from_fn(|axis| (start[axis] + t * direction[axis]) * scale)
            };
            let mut c = at(t);
            let axis = (next() % 3) as usize;
            if next() % 2 == 0 {
                c[axis] = f32::from_bits(c[axis].to_bits() + 1);
            }
            triples.push([at(0.0), at(1.0), c]);
        }
        let vertices = triples.iter().flatten().copied().collect::<Vec<_>>();
        let mesh = Mesh::new(vertices.clone(), vec![[0, 1, 2]]).unwrap();
        let mut collinear = 0;
        let mut not_degenerate = 0;
        for index in 0..triples.len() as u32 {
            let [a, b, c] = [3 * index, 3 * index + 1, 3 * index + 2];
            for triangle in [[a, b, c], [b, c, a], [c, a, b], [b, a, c], [a, c, b], [c, b, a]] {
                let positions = triangle.map(|vertex| vertices[vertex as usize]);
                let exact = collinear3(
                    positions[0].map(f64::from),
                    positions[1].map(f64::from),
                    positions[2].map(f64::from),
                );
                let (degenerate, _) = mesh.topology_triangle_terms(triangle);
                assert!(degenerate || !exact, "{positions:?}");
                collinear += usize::from(exact);
                not_degenerate += usize::from(!degenerate);
            }
        }
        assert!(collinear >= 100_000, "{collinear}");
        assert!(not_degenerate >= 150, "{not_degenerate}");
    }

    /// Two cones over one ring of `sides` positions, each with its own
    /// ring vertices (two boundary loops at the same positions: a seam),
    /// a tetrahedron without its base beside them (a planar hole), and
    /// with `doubled` a second copy of one triangle.
    fn seamed_bipyramid(sides: u32, doubled: bool) -> Mesh {
        let ring = |index: u32| {
            let angle = std::f64::consts::TAU * f64::from(index) / f64::from(sides);
            [angle.cos() as f32, angle.sin() as f32, 0.0]
        };
        let mut vertices = vec![[0.0, 0.0, 1.0]];
        vertices.extend((0..sides).map(ring));
        vertices.push([0.0, 0.0, -1.0]);
        vertices.extend((0..sides).map(ring));
        let mut triangles = Vec::new();
        for index in 0..sides {
            let next = (index + 1) % sides;
            triangles.push([0, 1 + index, 1 + next]);
            triangles.push([sides + 1, sides + 2 + next, sides + 2 + index]);
        }
        let base = vertices.len() as u32;
        vertices.extend([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]]);
        triangles.extend([
            [base, base + 1, base + 3],
            [base + 1, base + 2, base + 3],
            [base + 2, base, base + 3],
        ]);
        if doubled {
            let [a, b, c] = triangles[1];
            triangles.push([b, c, a]);
        }
        Mesh::new(vertices, triangles).unwrap()
    }

    /// `mesh` with vertices at equal positions merged: `choose(vertex,
    /// twins)` picks the earlier vertex of the same position key that
    /// `vertex` joins, or none. Returns the merged mesh and the vertex map
    /// (new vertices in the order of their first old vertex, with its
    /// position).
    fn merged_at_equal_positions(
        mesh: &Mesh,
        mut choose: impl FnMut(u32, &[u32]) -> Option<u32>,
    ) -> (Mesh, Vec<u32>) {
        let mut firsts = BTreeMap::<[u32; 3], Vec<u32>>::new();
        let mut old_to_new = Vec::with_capacity(mesh.vertex_count());
        let mut vertices = Vec::new();
        for (old, &position) in mesh.vertices().iter().enumerate() {
            let twins = firsts.entry(position_key(position).0).or_default();
            match choose(old as u32, twins) {
                Some(first) => old_to_new.push(old_to_new[first as usize]),
                None => {
                    twins.push(old as u32);
                    old_to_new.push(vertices.len() as u32);
                    vertices.push(position);
                }
            }
        }
        let triangles = mesh
            .triangles()
            .iter()
            .map(|triangle| triangle.map(|vertex| old_to_new[vertex as usize]))
            .collect();
        (Mesh::new(vertices, triangles).unwrap(), old_to_new)
    }

    #[test]
    fn derived_stitch_counts_equal_the_whole_mesh_diagnosis() {
        let limits = RepairResourceLimits::default();
        let strategy = BoundaryIndexStrategy::SortedEvents;
        let policy = SelfIntersectionPolicy::Disabled;
        let mut meshes = (0..60_u64)
            .map(|seed| defective_soup(seed + 100, 12 + (seed as u32 % 9) * 6, 20 + seed as usize * 5))
            .collect::<Vec<_>>();
        // One that takes the parallel scans.
        meshes.push(defective_soup(161, 3000, 70_000));
        meshes.extend((3..12).map(|sides| seamed_bipyramid(sides, sides % 2 == 0)));
        let (mut merges, mut joined_fans, mut changed) = (0_usize, 0_usize, 0_usize);
        for (case, mesh) in meshes.iter().enumerate() {
            let (diagnostics, _, uses) = diagnose_mesh_with_uses(mesh, policy, limits, strategy).unwrap();
            let counts = CertificateCounts::of(&diagnostics);
            let mut state = case as u64 * 7919 + 1;
            // No merge, every vertex into its first twin, and two random ones.
            for round in 0..4 {
                let (after, old_to_new) = merged_at_equal_positions(mesh, |_, twins| match round {
                    0 => None,
                    1 => twins.first().copied(),
                    _ if twins.is_empty() || lcg(&mut state) % 2 == 0 => None,
                    _ => Some(twins[lcg(&mut state) as usize % twins.len()]),
                });
                let merged = mesh.vertex_count() - after.vertex_count();
                let (expected, expected_boundary) =
                    diagnose_mesh_with_boundaries(&after, policy, limits, strategy).unwrap();
                let (derived, boundary, derived_uses) = derive_counts_after_stitch(
                    mesh,
                    counts,
                    &uses,
                    &after,
                    &old_to_new,
                    usize::MAX,
                    limits,
                )
                .unwrap_or_else(|why| panic!("case {case} round {round}: {why:?}"));
                assert_eq!(derived, CertificateCounts::of(&expected), "case {case} round {round}");
                assert_eq!(boundary.open_trails, expected_boundary.open_trails, "case {case}");
                assert_eq!(boundary.loops.len(), expected_boundary.loops.len(), "case {case}");
                for (actual, expected) in boundary.loops.iter().zip(&expected_boundary.loops) {
                    assert_eq!(actual.vertices, expected.vertices, "case {case} round {round}");
                    assert_eq!(actual.triangles, expected.triangles, "case {case} round {round}");
                }
                assert_eq!(
                    sorted_uses(derived_uses),
                    sorted_uses(boundary_uses_sorted(after.triangles()).unwrap()),
                    "case {case} round {round}"
                );
                merges += usize::from(merged > 0);
                changed += usize::from(derived != counts);
                joined_fans +=
                    usize::from(derived.disconnected_vertex_fans < counts.disconnected_vertex_fans);
                // The boundary-edge limit is left to the whole-mesh diagnosis.
                let tight = RepairResourceLimits {
                    max_boundary_edges: derived.boundary_edges.saturating_sub(1),
                    ..limits
                };
                assert_eq!(
                    derive_counts_after_stitch(mesh, counts, &uses, &after, &old_to_new, usize::MAX, tight)
                        .err(),
                    (derived.boundary_edges > 0).then_some(NotDerived::Unavailable),
                    "case {case} round {round}"
                );
                // The cutoff: a merge with triangles is past a cutoff of 0.
                if mesh.triangle_count() < 1000 {
                    let touched = mesh.triangles().iter().any(|triangle| {
                        triangle.iter().any(|&vertex| {
                            old_to_new
                                .iter()
                                .filter(|&&new| new == old_to_new[vertex as usize])
                                .count()
                                > 1
                        })
                    });
                    assert_eq!(
                        derive_counts_after_stitch(mesh, counts, &uses, &after, &old_to_new, 0, limits)
                            .err(),
                        touched.then_some(NotDerived::TooManyNear),
                        "case {case} round {round}"
                    );
                }
            }
            // A map of the wrong length, and a merge of two positions.
            let (after, mut old_to_new) = merged_at_equal_positions(mesh, |_, _| None);
            old_to_new.pop();
            assert_eq!(
                derive_counts_after_stitch(mesh, counts, &uses, &after, &old_to_new, usize::MAX, limits)
                    .err(),
                Some(NotDerived::Unavailable)
            );
            let moved = mesh.triangles().iter().find_map(|&[a, b, _]| {
                (position_key(mesh.vertices()[a as usize]) != position_key(mesh.vertices()[b as usize]))
                    .then_some((a.min(b), a.max(b)))
            });
            if let Some((first, second)) = moved {
                let mut vertices = mesh.vertices().to_vec();
                vertices.remove(second as usize);
                let old_to_new = (0..mesh.vertex_count() as u32)
                    .map(|old| match old.cmp(&second) {
                        std::cmp::Ordering::Less => old,
                        std::cmp::Ordering::Equal => first,
                        std::cmp::Ordering::Greater => old - 1,
                    })
                    .collect::<Vec<_>>();
                let triangles = mesh
                    .triangles()
                    .iter()
                    .map(|triangle| triangle.map(|vertex| old_to_new[vertex as usize]))
                    .collect();
                let after = Mesh::new(vertices, triangles).unwrap();
                assert_eq!(
                    derive_counts_after_stitch(mesh, counts, &uses, &after, &old_to_new, usize::MAX, limits)
                        .err(),
                    Some(NotDerived::Unavailable),
                    "case {case}"
                );
            }
        }
        eprintln!("{merges} merges, {changed} changed a count, {joined_fans} joined fans");
        assert!(merges >= 100, "{merges}");
        assert!(changed >= 30, "{changed} merges changed a count");
        assert!(joined_fans >= 1, "{joined_fans} merges joined fans");
    }

    #[test]
    fn repair_with_derived_diagnoses_equals_the_literal_pipeline() {
        let fill = HoleFillPolicy::PlanarEarClipping {
            max_edges_per_hole: 64,
            material: HoleMaterialPolicy::MajorityBoundary,
            unfillable: UnfillableHolePolicy::Preserve,
        };
        let options = [
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
                hole_fill: fill,
                duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
                self_intersections: SelfIntersectionPolicy::Disabled,
                ..MeshRepairOptions::default()
            },
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
                duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
                self_intersections: SelfIntersectionPolicy::Disabled,
                ..MeshRepairOptions::default()
            },
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::WithinDistance { max_distance: 0.05 },
                hole_fill: fill,
                self_intersections: SelfIntersectionPolicy::Disabled,
                ..MeshRepairOptions::default()
            },
            MeshRepairOptions {
                hole_fill: fill,
                duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
                self_intersections: SelfIntersectionPolicy::Disabled,
                ..MeshRepairOptions::default()
            },
        ];
        let mut meshes = (3..40)
            .map(|sides| seamed_bipyramid(sides, sides % 3 == 0))
            .collect::<Vec<_>>();
        meshes.extend((0..40_u64).map(|seed| defective_soup(seed + 300, 16 + seed as u32, 30 + seed as usize * 3)));
        let (mut accepted, mut removed, mut filled) = (0_usize, 0_usize, 0_usize);
        for (case, mesh) in meshes.iter().enumerate() {
            for (set, &options) in options.iter().enumerate() {
                let reference = repair_mesh_reference(mesh, options);
                match (repair_mesh(mesh, options), &reference) {
                    (Ok(result), Ok(reference)) => {
                        assert_eq!(result.mesh, reference.mesh, "case {case} options {set}");
                        assert_eq!(result.report, reference.report, "case {case} options {set}");
                        let report = &reference.report;
                        accepted +=
                            usize::from(report.boundary_stitch_status == BoundaryStitchStatus::Accepted);
                        removed += usize::from(!report.removed_duplicate_facets.is_empty());
                        filled += usize::from(!report.hole_fills.is_empty());
                    }
                    (Err(error), Err(reference)) => {
                        assert_eq!(&error, reference, "case {case} options {set}")
                    }
                    (result, reference) => {
                        panic!("case {case} options {set}: {result:?} vs {reference:?}")
                    }
                }
                match (repair_mesh_flat(mesh, options), reference) {
                    (Ok(flat), Ok(reference)) => {
                        let expanded = flat.into_result();
                        assert_eq!(expanded.mesh, reference.mesh, "case {case} options {set} flat");
                        assert_eq!(expanded.report, reference.report, "case {case} options {set} flat");
                    }
                    (Err(error), Err(reference)) => {
                        assert_eq!(error, reference, "case {case} options {set} flat")
                    }
                    (flat, reference) => {
                        panic!("case {case} options {set} flat: {:?} vs {reference:?}", flat.map(|_| ()))
                    }
                }
            }
        }
        eprintln!("{accepted} stitches accepted, {removed} removals, {filled} fills");
        assert!(accepted >= 30, "{accepted} stitches accepted");
        assert!(removed >= 20, "{removed} repairs removed duplicates");
        assert!(filled >= 30, "{filled} repairs filled holes");
    }

    /// The diagnosis after the fill, derived from what is known before it
    /// (with the bases after the removal and the stitch), equals the
    /// whole-mesh diagnosis of the output in every field and bit: the
    /// verifying diagnoser compares each derived diagnosis and each basis
    /// with a whole-mesh diagnosis and panics on a difference. The repairs
    /// also equal the literal pipeline, compared through their debug text
    /// (every float in its shortest round-trip form, so `-0.0` and `0.0`
    /// differ).
    #[test]
    fn diagnosis_after_the_fill_derived_equals_the_whole_mesh_diagnosis() {
        let fill = HoleFillPolicy::PlanarEarClipping {
            max_edges_per_hole: 64,
            material: HoleMaterialPolicy::MajorityBoundary,
            unfillable: UnfillableHolePolicy::Preserve,
        };
        let full = MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
            hole_fill: fill,
            duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        };
        let options = [
            full,
            MeshRepairOptions {
                hole_fill: HoleFillPolicy::Disabled,
                ..full
            },
            MeshRepairOptions {
                duplicate_facets: DuplicateFacetPolicy::Preserve,
                ..full
            },
            MeshRepairOptions {
                boundary_stitch: BoundaryStitchPolicy::WithinDistance { max_distance: 0.05 },
                ..full
            },
            MeshRepairOptions {
                self_intersections: SelfIntersectionPolicy::Diagnose,
                ..full
            },
            MeshRepairOptions {
                hole_fill: HoleFillPolicy::PlanarEarClipping {
                    max_edges_per_hole: 3,
                    material: HoleMaterialPolicy::MajorityBoundary,
                    unfillable: UnfillableHolePolicy::Preserve,
                },
                ..full
            },
        ];
        let mut meshes = (3..40)
            .map(|sides| seamed_bipyramid(sides, sides % 3 == 0))
            .collect::<Vec<_>>();
        meshes.extend((0..40_u64).map(|seed| defective_soup(seed + 500, 16 + seed as u32, 30 + seed as usize * 3)));
        meshes.extend((3..9).map(two_discs));
        // Signed zeros, a doubled seam triangle and an unreferenced vertex.
        let mesh = seamed_bipyramid(6, true);
        let mut vertices = mesh
            .vertices()
            .iter()
            .map(|&[x, y, z]| [if x == 0.0 { -0.0 } else { x }, y, if z == 0.0 { -0.0 } else { z }])
            .collect::<Vec<_>>();
        vertices.push([9.0, 9.0, 9.0]);
        meshes.push(Mesh::new(vertices, mesh.triangles().to_vec()).unwrap());
        // Larger ones that take the parallel paths.
        meshes.push(seamed_bipyramid(9000, false));
        meshes.push(defective_soup(777, 3000, 20_000));
        let (mut derived, mut repairs, mut filled) = (0_usize, 0_usize, 0_usize);
        let mut declined = [0_usize; 3];
        for (case, mesh) in meshes.iter().enumerate() {
            for (set, &options) in options.iter().enumerate() {
                let reference = repair_mesh_reference(mesh, options);
                let mut diagnoser = CpuRepairDiagnoser::verifying(BoundaryIndexStrategy::SortedEvents);
                let result = run_ready(repair_mesh_with(mesh, options, &mut diagnoser));
                assert_eq!(
                    format!("{result:?}"),
                    format!("{reference:?}"),
                    "case {case} options {set}"
                );
                let mut flat_diagnoser = CpuRepairDiagnoser::verifying(BoundaryIndexStrategy::SortedEvents);
                let flat = run_ready(repair_mesh_flat_with(mesh, options, &mut flat_diagnoser))
                    .map(MeshRepairFlatResult::into_result);
                assert_eq!(
                    format!("{flat:?}"),
                    format!("{reference:?}"),
                    "case {case} options {set} flat"
                );
                derived += diagnoser.derived_after_fill + flat_diagnoser.derived_after_fill;
                for reason in 0..3 {
                    declined[reason] +=
                        diagnoser.declined_after_fill[reason] + flat_diagnoser.declined_after_fill[reason];
                }
                repairs += 2;
                if let Ok(reference) = &reference {
                    filled += usize::from(reference.report.hole_fills.iter().any(|fill| {
                        matches!(fill.outcome, HoleFillOutcome::Filled { .. })
                    }));
                }
            }
        }
        eprintln!(
            "{derived} of {repairs} repairs derived the diagnosis after the fill, declined {declined:?} (statement, basis, derivation), {filled} repairs filled a hole"
        );
        // Every repair that reaches the diagnosis after a fill with a new
        // mesh derives it (the others end in an error, change nothing, or
        // repeat the mesh diagnosed last).
        assert_eq!(declined, [0; 3], "declined diagnoses after the fill");
        assert!(derived >= 450, "{derived} of {repairs} derived");
        assert!(filled >= 100, "{filled} repairs filled a hole");
    }

    /// The derivation after a fill declines what it cannot vouch for: facts
    /// for another number of caps, a cap corner without a triangle before
    /// the fill, counts that do not fit, and the boundary-edge limit.
    #[test]
    fn diagnosis_after_the_fill_declines_unfit_statements() {
        let limits = RepairResourceLimits::default();
        let policy = SelfIntersectionPolicy::Disabled;
        let mesh = seamed_bipyramid(5, false);
        let (diagnostics, _, uses, terms) =
            diagnose_mesh_with_terms(&mesh, policy, limits, BoundaryIndexStrategy::SortedEvents).unwrap();
        let terms = std::sync::Arc::new(terms.unwrap());
        let basis = DiagnosisBasis::whole(&terms, &diagnostics);
        let counts = CertificateCounts::of(&diagnostics);
        // Nothing appended: the diagnosis of the same mesh.
        let same = Mesh::new(mesh.vertices().to_vec(), mesh.triangles().to_vec()).unwrap();
        let (vertices, triangles) = (mesh.vertex_count(), mesh.triangle_count());
        let (derived, boundary, _) = derive_diagnosis_after_fill(
            &mesh, counts, &uses, &basis, &same, vertices, triangles, None, policy, limits,
        )
        .unwrap()
        .unwrap();
        assert_eq!(format!("{derived:?}"), format!("{diagnostics:?}"));
        assert_eq!(boundary.loops.len(), diagnostics.boundary_loops);
        // The tetrahedron's base, closing its hole, as the fill would.
        let base = (2 + 2 * 5) as u32;
        let mut capped = mesh.triangles().to_vec();
        capped.push([base, base + 2, base + 1]);
        let next = Mesh::new(mesh.vertices().to_vec(), capped.clone()).unwrap();
        let (expected, _, _) = diagnose_mesh_with_uses(&next, policy, limits, BoundaryIndexStrategy::SortedEvents).unwrap();
        let facts = |appended: usize| AppendFacts {
            appended,
            edge_totals: [
                expected.topology.boundary_edges,
                expected.topology.orientation_conflicts,
                expected.topology.non_manifold_edges,
            ],
            fans_before: 0,
            fans_after: 0,
            cap_edges: {
                let mut keys = [(base, base + 2), (base + 2, base + 1), (base + 1, base)]
                    .map(|(a, b)| fill_index::edge_key(a, b))
                    .to_vec();
                keys.sort_unstable();
                keys
            },
            cap_uses: Vec::new(),
        };
        let derive = |next: &Mesh, facts: Option<&AppendFacts>, counts: CertificateCounts, limits| {
            derive_diagnosis_after_fill(&mesh, counts, &uses, &basis, next, vertices, triangles, facts, policy, limits)
        };
        let good = facts(1);
        let (derived, _, _) = derive(&next, Some(&good), counts, limits).unwrap().unwrap();
        assert_eq!(format!("{derived:?}"), format!("{expected:?}"));
        assert!(derive(&next, None, counts, limits).is_none());
        assert!(derive(&next, Some(&facts(2)), counts, limits).is_none());
        // A cap on a vertex that had no boundary edge.
        let mut stray = capped.clone();
        *stray.last_mut().unwrap() = [0, base + 2, base + 1];
        let stray = Mesh::new(mesh.vertices().to_vec(), stray).unwrap();
        assert!(derive(&stray, Some(&good), counts, limits).is_none());
        // Counts that do not add up, and a boundary-edge limit below the count.
        let wrong = CertificateCounts {
            exact_degenerate_triangles: counts.exact_degenerate_triangles + 1,
            ..counts
        };
        assert!(derive(&next, Some(&good), wrong, limits).is_none());
        let wrong = CertificateCounts {
            duplicate_facets: counts.duplicate_facets + 1,
            ..counts
        };
        assert!(derive(&next, Some(&good), wrong, limits).is_none());
        let tight = RepairResourceLimits {
            max_boundary_edges: expected.topology.boundary_edges - 1,
            ..limits
        };
        assert!(expected.topology.boundary_edges > 0);
        assert!(derive(&next, Some(&good), counts, tight).is_none());
    }

    /// The stitch's average of a single vertex is that vertex, bit for bit
    /// (the derived diagnoses rely on it: a vertex that merges with no other
    /// keeps its position bits).
    #[test]
    fn average_position_of_one_member_keeps_its_bits() {
        let values = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            1.0,
            -1.5e-38,
            0.1,
            -3.25e7,
        ];
        let positions = values
            .iter()
            .flat_map(|&x| values.iter().map(move |&y| [x, y, -x]))
            .collect::<Vec<_>>();
        for (index, position) in positions.iter().enumerate() {
            let average = average_position(&positions, &[index as u32]);
            assert_eq!(average.map(f32::to_bits), position.map(f32::to_bits), "{position:?}");
        }
    }

    #[test]
    fn compact_vertex_sources_keep_the_tag_value_and_copy_entries() {
        let mut sources = VertexSources::identity(5, "test").unwrap();
        let merged = vec![
            RepairVertexContribution {
                source_vertex: 7,
                weight: 0.25,
            },
            RepairVertexContribution {
                source_vertex: 9,
                weight: 0.75,
            },
        ];
        sources.push_merged(merged.clone());
        // A source vertex equal to the tag is kept as an explicit list.
        sources.push_single(u32::MAX);
        sources.push_single(3);
        assert_eq!(sources.len(), 8);
        assert_eq!(sources.contribution_count(), 9);
        let single = |source_vertex| {
            vec![RepairVertexContribution {
                source_vertex,
                weight: 1.0,
            }]
        };
        assert_eq!(sources.to_vec(4), single(4));
        assert_eq!(sources.to_vec(5), merged);
        assert_eq!(sources.to_vec(6), single(u32::MAX));
        assert_eq!(sources.to_vec(7), single(3));
        assert_eq!(sources.contributions(5).len(), 2);
        let mut copy = VertexSources::default();
        for vertex in [7, 5, 6, 0] {
            copy.push_from(&sources, vertex);
        }
        assert_eq!(copy.to_vec(0), single(3));
        assert_eq!(copy.to_vec(1), merged);
        assert_eq!(copy.to_vec(2), single(u32::MAX));
        assert_eq!(copy.to_vec(3), single(0));
        assert_eq!(copy.contribution_count(), 5);
    }

    // The boundary trace with one map entry per vertex, verbatim (the
    // implementation before the sorted runs).
    fn trace_boundary_uses_with_maps(mut uses: Vec<EdgeEvent>) -> Result<BoundaryAnalysis, RepairError> {
        uses.sort_unstable_by_key(|edge| (edge.from, edge.to, edge.triangle));
        let mut outgoing = BTreeMap::<u32, Vec<usize>>::new();
        let mut incoming = BTreeMap::<u32, Vec<usize>>::new();
        for (index, edge) in uses.iter().enumerate() {
            outgoing.entry(edge.from).or_default().push(index);
            incoming.entry(edge.to).or_default().push(index);
        }
        let regular = |vertex: u32| {
            outgoing.get(&vertex).map_or(0, Vec::len) == 1
                && incoming.get(&vertex).map_or(0, Vec::len) == 1
        };
        let mut visited = vec![false; uses.len()];
        let mut loops = Vec::new();
        let mut open_trails = 0_usize;

        // Irregular starts are counted as trails, never coerced into loops.
        for start in 0..uses.len() {
            if visited[start] || regular(uses[start].from) {
                continue;
            }
            trace_open_boundary_with_maps(start, &uses, &outgoing, &mut visited);
            open_trails += 1;
        }
        for start in 0..uses.len() {
            if visited[start] {
                continue;
            }
            if !regular(uses[start].from) || !regular(uses[start].to) {
                trace_open_boundary_with_maps(start, &uses, &outgoing, &mut visited);
                open_trails += 1;
                continue;
            }
            let mut vertices = Vec::new();
            let mut triangles = Vec::new();
            let mut current = start;
            loop {
                if visited[current] {
                    break;
                }
                visited[current] = true;
                vertices.push(uses[current].from);
                triangles.push(uses[current].triangle);
                let next_vertex = uses[current].to;
                let Some(next) = outgoing.get(&next_vertex).and_then(|items| items.first()) else {
                    open_trails += 1;
                    vertices.clear();
                    break;
                };
                current = *next;
                if current == start {
                    break;
                }
            }
            if !vertices.is_empty() && uses[current].from == vertices[0] {
                canonicalize_loop(&mut vertices, &mut triangles);
                loops.push(BoundaryLoop {
                    vertices,
                    triangles,
                });
            }
        }
        loops.sort_by(|left, right| left.vertices.cmp(&right.vertices));
        Ok(BoundaryAnalysis { loops, open_trails })
    }

    fn trace_open_boundary_with_maps(
        start: usize,
        uses: &[EdgeEvent],
        outgoing: &BTreeMap<u32, Vec<usize>>,
        visited: &mut [bool],
    ) {
        let mut stack = vec![start];
        while let Some(current) = stack.pop() {
            if visited[current] {
                continue;
            }
            visited[current] = true;
            if let Some(next) = outgoing.get(&uses[current].to) {
                for &edge in next.iter().rev() {
                    if !visited[edge] {
                        stack.push(edge);
                    }
                }
            }
        }
    }

    #[test]
    fn boundary_trace_by_sorted_runs_equals_the_map_trace() {
        let mut state = 77_u64;
        let mut loops_seen = 0;
        let mut trails_seen = 0;
        for case in 0..400_u32 {
            // Random directed uses on few vertices (irregular vertices,
            // self-edges, repeats), and the boundary of a random soup.
            let uses: Vec<EdgeEvent> = if case % 3 == 2 {
                // Disjoint directed cycles, sometimes with one extra use.
                let mut uses = Vec::new();
                let mut base = 0_u32;
                for _ in 0..1 + lcg(&mut state) % 5 {
                    let length = 1 + lcg(&mut state) % 6;
                    for step in 0..length {
                        let (from, to) = (base + step, base + (step + 1) % length);
                        uses.push(EdgeEvent {
                            vertices: canonical_edge(from, to),
                            triangle: lcg(&mut state) % 50,
                            from,
                            to,
                        });
                    }
                    base += length;
                }
                if lcg(&mut state) % 4 == 0 {
                    let (from, to) = (lcg(&mut state) % base, lcg(&mut state) % base);
                    uses.push(EdgeEvent {
                        vertices: canonical_edge(from, to),
                        triangle: 50,
                        from,
                        to,
                    });
                }
                uses
            } else if case % 3 == 0 {
                let vertex_count = 2 + lcg(&mut state) % 40;
                (0..lcg(&mut state) % 120)
                    .map(|_| {
                        let from = lcg(&mut state) % vertex_count;
                        let to = lcg(&mut state) % vertex_count;
                        EdgeEvent {
                            vertices: canonical_edge(from, to),
                            triangle: lcg(&mut state) % 50,
                            from,
                            to,
                        }
                    })
                    .collect()
            } else {
                let mesh = defective_soup(u64::from(case), 10 + case % 60, 10 + case as usize % 150);
                boundary_uses_sorted(mesh.triangles()).unwrap()
            };
            let mut shuffled = uses.clone();
            shuffled.reverse();
            let expected = trace_boundary_uses_with_maps(uses).unwrap();
            let actual = trace_boundary_uses(shuffled).unwrap();
            assert_eq!(actual.open_trails, expected.open_trails, "case {case}");
            assert_eq!(actual.loops.len(), expected.loops.len(), "case {case}");
            for (actual, expected) in actual.loops.iter().zip(&expected.loops) {
                assert_eq!(actual.vertices, expected.vertices, "case {case}");
                assert_eq!(actual.triangles, expected.triangles, "case {case}");
            }
            loops_seen += expected.loops.len();
            trails_seen += expected.open_trails;
        }
        assert!(loops_seen > 100 && trails_seen > 100, "{loops_seen} loops, {trails_seen} trails");
    }

    #[test]
    fn lent_geometry_equals_the_copied_mesh_and_restores() {
        let mesh = defective_soup(5, 40, 200);
        let limits = RepairResourceLimits::default();
        let mut state = MutableRepairMesh::from_source(&mesh, limits).unwrap();
        let copied = state.as_mesh().unwrap();
        let lent = state.lend().unwrap();
        assert_eq!(lent, copied);
        assert!(state.vertices.is_empty() && state.triangles.is_empty());
        state.restore(&lent);
        assert_eq!(state.vertices, mesh.vertices());
        assert_eq!(state.triangles, mesh.triangles());
        assert_eq!(state.as_mesh().unwrap(), copied);
    }

    #[test]
    fn concurrent_provenance_finish_equals_sequential_build() {
        let mut state = 11_u64;
        let source_vertices = 30_000_usize;
        let source_triangles = 60_000_usize;
        // The contribution list of every output vertex, and its compact form.
        let mut vertex_sources = VertexSources::default();
        let vertex_lists: Vec<Vec<RepairVertexContribution>> = (0..25_000)
            .map(|output| {
                if lcg(&mut state) % 10 == 0 {
                    let list: Vec<_> = (0..1 + lcg(&mut state) as usize % 4)
                        .map(|_| RepairVertexContribution {
                            source_vertex: lcg(&mut state) % source_vertices as u32,
                            weight: f64::from(lcg(&mut state) % 7) / 7.0,
                        })
                        .collect();
                    vertex_sources.push_merged(list.clone());
                    list
                } else {
                    vertex_sources.push_single((output + 3) as u32);
                    vec![RepairVertexContribution {
                        source_vertex: (output + 3) as u32,
                        weight: 1.0,
                    }]
                }
            })
            .collect();
        assert_eq!(vertex_sources.len(), vertex_lists.len());
        assert_eq!(
            vertex_sources.contribution_count(),
            vertex_lists.iter().map(Vec::len).sum::<usize>()
        );
        for (output, list) in vertex_lists.iter().enumerate() {
            assert_eq!(&vertex_sources.to_vec(output), list);
            assert!(vertex_sources.contributions(output).eq(list.iter().copied()));
            let mut visited = Vec::new();
            vertex_sources.for_each(output, |source_vertex, weight| {
                visited.push(RepairVertexContribution {
                    source_vertex,
                    weight,
                })
            });
            assert_eq!(&visited, list);
        }
        let triangle_origins: Vec<RepairTriangleOrigin> = (0..55_000)
            .map(|output| {
                if output >= 53_900 {
                    RepairTriangleOrigin::HoleFill {
                        source_loop: output % 9,
                        source_boundary_triangles: (0..lcg(&mut state) as usize % 5)
                            .map(|_| lcg(&mut state) % source_triangles as u32)
                            .collect(),
                    }
                } else {
                    RepairTriangleOrigin::Source {
                        source_triangle: (output * 3 % source_triangles) as u32,
                    }
                }
            })
            .collect();
        let expected_vertex_outputs =
            outputs_per_source_serial(source_vertices, vertex_lists.len(), |output, visit| {
                vertex_lists[output]
                    .iter()
                    .for_each(|contribution| visit(contribution.source_vertex))
            });
        let expected_triangle_outputs = outputs_per_source_serial(
            source_triangles,
            triangle_origins.len(),
            |output, visit| match &triangle_origins[output] {
                RepairTriangleOrigin::Source { source_triangle } => visit(*source_triangle),
                RepairTriangleOrigin::HoleFill {
                    source_boundary_triangles,
                    ..
                } => source_boundary_triangles.iter().for_each(|&t| visit(t)),
            },
        );
        let expected_vertex_provenance: Vec<_> = vertex_lists
            .iter()
            .cloned()
            .enumerate()
            .map(|(output, contributions)| RepairVertexProvenance {
                output_vertex: output as u32,
                contributions,
            })
            .collect();
        let expected_triangle_provenance: Vec<_> = triangle_origins
            .iter()
            .cloned()
            .enumerate()
            .map(|(output, origin)| RepairTriangleProvenance {
                output_triangle: output as u32,
                origin,
            })
            .collect();
        let source = Mesh::new(
            vec![[0.0; 3]; source_vertices],
            vec![[0, 1, 2]; source_triangles],
        )
        .unwrap();
        let parts = RepairProvenanceParts {
            vertex_sources,
            triangle_origins: TriangleOrigins::from_origins(&triangle_origins),
            source_vertex_count: source_vertices,
            source_triangle_count: source_triangles,
        };
        let flat_parts = RepairProvenanceParts {
            vertex_sources: parts.vertex_sources.clone(),
            triangle_origins: parts.triangle_origins.clone(),
            source_vertex_count: source_vertices,
            source_triangle_count: source_triangles,
        };
        let built = parts.finish(&source).unwrap();
        let flat = flat_parts.finish_flat(&source).unwrap();
        assert_eq!(flat.source_vertex_outputs.to_vecs(), expected_vertex_outputs);
        assert_eq!(flat.source_triangle_outputs.to_vecs(), expected_triangle_outputs);
        assert_eq!(flat.to_vertex_provenance(), expected_vertex_provenance);
        assert_eq!(flat.to_triangle_provenance(), expected_triangle_provenance);
        assert_eq!(built.source_vertex_outputs, expected_vertex_outputs);
        assert_eq!(built.source_triangle_outputs, expected_triangle_outputs);
        assert_eq!(built.vertex_provenance, expected_vertex_provenance);
        assert_eq!(built.triangle_provenance, expected_triangle_provenance);
    }
}
