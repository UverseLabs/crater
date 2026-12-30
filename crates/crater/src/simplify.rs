//! Deterministic, topology-explicit quadric mesh simplification.
//!
//! The conservative defaults simplify only ordinary two-manifold interior
//! regions. Open boundaries, non-manifold loci, orientation conflicts,
//! material borders, coincident indexed seams, and degenerate facets are held
//! fixed. Callers may opt into relaxing each constraint independently; every
//! run still reports the complete before/after topology rather than claiming
//! that an arbitrary triangle soup became manifold.

use std::cmp::Ordering;
#[cfg(test)]
use std::collections::BTreeSet;
use std::collections::{HashMap, HashSet};

use glam::{DMat3, DVec3};
use smallvec::SmallVec;

use crate::{Error, Mesh, MeshAttributes, Result, TopologyReport};

#[cfg(test)]
type FaceUses = SmallVec<[usize; 1]>;

/// The live indexed facet map (sorted key -> active triangles with that key).
///
/// Production builds keep none: the only lookup asked whether a remapped face
/// matches an active face outside the affected one-ring, and with exact live
/// incidence that is never the case (every active face with the new key
/// contains the surviving vertex, so it is incident to it and inside the
/// affected union; benchmarks/reports/SIMPLIFICATION_FACE_MAP_REDUNDANCY.md). Test
/// builds still construct, update and query the map, and the face-map shadow
/// asserts at every query that no matching face lies outside the union.
#[cfg(test)]
type LiveFaceMap = HashMap<[u32; 3], FaceUses>;
#[cfg(not(test))]
#[derive(Default)]
struct LiveFaceMap;

#[path = "simplify_exact.rs"]
mod exact;

#[path = "simplify_surface.rs"]
pub(crate) mod surface;

#[path = "simplify_parallel.rs"]
mod parallel;

// Private shared-storage candidate; not selected by production simplification.
#[cfg(test)]
#[path = "simplify_shared_topology_trial.rs"]
mod shared_topology_trial;

// Rejected runtime specialization; retain only collision/fallback regressions.
#[cfg(test)]
#[path = "simplify_facet_hash_trial.rs"]
mod facet_hash_trial;

#[cfg(all(test, feature = "experimental-simplify-midpoint"))]
#[path = "simplify_midpoint_ranking_tests.rs"]
mod midpoint_ranking_tests;

// Rejected runtime experiment; keep only analytical/fallback regressions.
#[cfg(test)]
#[path = "simplify_analytic_placement.rs"]
mod analytic_placement;

/// Desired output size for [`simplify_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimplifyTarget {
    /// Stop at this many triangles, or at the nearest larger reachable count.
    TriangleCount(usize),
    /// Retain this fraction of the source triangles. The valid range is
    /// `(0, 1]`; the resolved count is rounded up.
    TriangleRatio(f32),
}

impl Default for SimplifyTarget {
    fn default() -> Self {
        Self::TriangleRatio(0.5)
    }
}

/// Treatment of ordinary open boundary loops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplifyBoundaryPolicy {
    /// Hold every source boundary vertex fixed. This preserves the complete
    /// indexed boundary polyline, not merely its approximate shape.
    #[default]
    Preserve,
    /// Permit boundary-edge collapses when the local link and quality tests
    /// pass. The changed boundary-edge count remains visible in the report.
    Allow,
}

/// Treatment of edges with more than two facets and disconnected vertex fans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplifyNonManifoldPolicy {
    /// Hold every detected non-manifold locus fixed while simplifying regular
    /// regions around it. Loci include edges with incidence above two,
    /// disconnected vertex fans, and coincident duplicate facets regardless
    /// of their relative winding.
    #[default]
    Preserve,
    /// Reject a mesh containing a non-manifold edge, disconnected fan, or
    /// duplicate facet.
    Reject,
    /// Permit collapses at non-manifold loci. This is explicit topology change,
    /// and is counted separately in [`MeshSimplifyReport`].
    Allow,
}

/// Treatment of two-use edges whose directed incidence has the same winding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplifyOrientationConflictPolicy {
    /// Hold every conflicting edge and its endpoints fixed.
    #[default]
    Preserve,
    /// Reject a mesh containing an orientation conflict.
    Reject,
    /// Permit a collapse across a conflicting edge when all geometric tests
    /// pass. This does not reorient either source facet.
    Allow,
}

/// Treatment of indexed surface seams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplifySeamPolicy {
    /// Hold seam endpoints fixed.
    #[default]
    Preserve,
    /// Permit seam vertices to participate in otherwise legal collapses.
    Allow,
}

/// How present per-vertex channels are updated by a collapse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplifyAttributePolicy {
    /// Interpolate every channel by the collapse point's projected edge
    /// parameter. Direction channels accumulate affinely through every
    /// collapse and are normalized exactly once at output. A zero accumulated
    /// normal/tangent direction remains zero; a zero-sum tangent handedness
    /// resolves to `+1`. Thus [`SimplifyVertexProvenance::contributions`] can
    /// reconstruct every emitted channel from the source channels.
    #[default]
    Interpolate,
    /// Retain the raw channels of the lower-index live representative.
    /// Direction channels still receive the documented one-time output
    /// normalization and tangent-handedness canonicalization.
    KeepRepresentative,
}

/// How collapses are scheduled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplifyStrategy {
    /// One collapse at a time in a global cost order (lazy versioned heap),
    /// with the tolerance-based validity tests documented on the options.
    #[default]
    SequentialGreedy,
    /// Rounds of independent collapses: every local-minimum-cost edge whose
    /// affected triangles are disjoint from the other selected collapses is
    /// applied in the same round, then the mesh is re-scored. Deterministic
    /// for any thread count. Validity is decided by exact sign predicates:
    /// a collapse is rejected if an affected facet becomes degenerate (or at
    /// most `minimum_triangle_area`), if its normal turns by more than
    /// `maximum_normal_deviation_radians` (compared as squared cosines, no
    /// `acos`), if it duplicates a facet, or if the edge's link is not
    /// exactly its two opposite vertices. Supports only the `Preserve`
    /// constraint policies.
    ParallelIndependentSet,
}

/// Domain used to minimize the summed endpoint quadrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplifyPlacement {
    /// Minimize along the collapsed edge. This bounds each new point by its two
    /// current endpoints and is the robust default for arbitrary soups.
    #[default]
    EdgeConstrained,
    /// Also consider the unconstrained three-dimensional QEM minimizer. Local
    /// area and normal-deviation tests still guard every affected facet.
    Unconstrained,
}

/// Quality and topology contract for deterministic edge collapse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshSimplifyOptions {
    pub target: SimplifyTarget,
    pub boundary: SimplifyBoundaryPolicy,
    pub non_manifold: SimplifyNonManifoldPolicy,
    pub orientation_conflicts: SimplifyOrientationConflictPolicy,
    pub material_seams: SimplifySeamPolicy,
    /// Coincident but separately indexed vertices are treated as a topological
    /// or attribute seam. Exact coordinate equality is used deliberately.
    pub coincident_index_seams: SimplifySeamPolicy,
    pub attributes: SimplifyAttributePolicy,
    pub placement: SimplifyPlacement,
    /// Optional upper bound on the area-weighted squared plane error of one
    /// accepted collapse.
    pub maximum_quadric_error: Option<f64>,
    /// Maximum change of an affected non-removed facet normal, in radians.
    pub maximum_normal_deviation_radians: f64,
    /// Reject a collapse if it leaves an affected facet at or below this area.
    pub minimum_triangle_area: f64,
    /// Omit live vertices no longer referenced by an output triangle.
    pub compact_unreferenced_vertices: bool,
    /// Collapse scheduling (see [`SimplifyStrategy`]).
    pub strategy: SimplifyStrategy,
}

impl Default for MeshSimplifyOptions {
    fn default() -> Self {
        Self {
            target: SimplifyTarget::default(),
            boundary: SimplifyBoundaryPolicy::Preserve,
            non_manifold: SimplifyNonManifoldPolicy::Preserve,
            orientation_conflicts: SimplifyOrientationConflictPolicy::Preserve,
            material_seams: SimplifySeamPolicy::Preserve,
            coincident_index_seams: SimplifySeamPolicy::Preserve,
            attributes: SimplifyAttributePolicy::Interpolate,
            placement: SimplifyPlacement::EdgeConstrained,
            maximum_quadric_error: None,
            maximum_normal_deviation_radians: std::f64::consts::FRAC_PI_2,
            minimum_triangle_area: 0.0,
            compact_unreferenced_vertices: true,
            strategy: SimplifyStrategy::SequentialGreedy,
        }
    }
}

impl MeshSimplifyOptions {
    /// Conservative options targeting an absolute triangle count.
    pub fn triangle_count(target: usize) -> Self {
        Self {
            target: SimplifyTarget::TriangleCount(target),
            ..Self::default()
        }
    }

    /// Conservative options targeting a retained triangle fraction.
    pub fn triangle_ratio(ratio: f32) -> Self {
        Self {
            target: SimplifyTarget::TriangleRatio(ratio),
            ..Self::default()
        }
    }
}

/// One weighted source position used for an output vertex's interpolated
/// channels. Zero-weight vertices can still appear in `source_vertices`, which
/// records the complete collapse cluster.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimplifyVertexContribution {
    pub source_vertex: u32,
    /// Full-precision affine weight used by the simplifier. `f64` is required
    /// because products of individually representable collapse parameters can
    /// fall below the `f32` range while still materially affecting an extreme
    /// finite source channel.
    pub weight: f64,
}

/// Complete provenance for one compact output vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct SimplifyVertexProvenance {
    pub output_vertex: u32,
    /// Stable lower-index live slot that owns the collapse cluster.
    pub representative_source_vertex: u32,
    /// Every source vertex absorbed by this output vertex, sorted.
    pub source_vertices: Vec<u32>,
    /// Non-zero interpolation weights, sorted by source vertex.
    pub contributions: Vec<SimplifyVertexContribution>,
}

/// Why a source triangle disappeared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimplifyTriangleRemovalReason {
    /// The triangle used both endpoints of an accepted edge collapse.
    CollapsedEdge {
        /// Stable source-vertex slots representing the two live clusters.
        representative_edge: [u32; 2],
    },
}

/// Triangle-removal provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimplifyTriangleRemoval {
    pub source_triangle: u32,
    pub accepted_collapse: u32,
    pub reason: SimplifyTriangleRemovalReason,
}

/// Conservative source constraints detected before simplification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimplifyConstraintSummary {
    pub boundary_vertices: usize,
    pub non_manifold_vertices: usize,
    pub orientation_conflict_vertices: usize,
    pub material_seam_vertices: usize,
    pub coincident_index_seam_vertices: usize,
    pub degenerate_facet_vertices: usize,
}

/// Reasons otherwise current heap entries were rejected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimplifyRejectionSummary {
    pub stale_candidates: usize,
    pub policy_or_link_condition: usize,
    pub normal_deviation: usize,
    pub triangle_area: usize,
    pub duplicate_facet: usize,
    pub target_overshoot: usize,
}

/// Why the deterministic simplification loop stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimplifyStopReason {
    TargetReached,
    NoLegalCollapse,
    MaximumQuadricError,
}

/// Auditable structural, geometric, and source-to-output record.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSimplifyReport {
    pub topology_before: TopologyReport,
    pub topology_after: TopologyReport,
    pub requested_triangle_count: usize,
    pub achieved_triangle_count: usize,
    pub stop_reason: SimplifyStopReason,
    pub candidate_attempts: usize,
    pub accepted_collapses: usize,
    /// Accepted collapses whose source endpoint clusters or current active
    /// endpoint one-rings touched an open boundary.
    pub accepted_boundary_collapses: usize,
    /// Accepted collapses whose source endpoint clusters or current active
    /// endpoint one-rings touched a non-manifold locus. Constraint counters
    /// are intentionally non-exclusive.
    pub accepted_non_manifold_collapses: usize,
    /// Accepted collapses whose source endpoint clusters or current active
    /// endpoint one-rings touched an orientation-conflict locus. Constraint
    /// counters are intentionally non-exclusive.
    pub accepted_orientation_conflict_collapses: usize,
    pub constraints: SimplifyConstraintSummary,
    pub rejections: SimplifyRejectionSummary,
    /// Largest accepted area-weighted squared plane error.
    pub maximum_accepted_quadric_error: f64,
    pub accumulated_quadric_error: f64,
    /// Distance from each mapped source vertex to its final collapse-cluster
    /// representative. This is an auditable vertex-cluster error, not a claim
    /// of exact continuous Hausdorff distance.
    pub maximum_source_vertex_displacement: f64,
    pub rms_source_vertex_displacement: f64,
    pub surface_area_before: f64,
    pub surface_area_after: f64,
    pub signed_volume_before: f64,
    pub signed_volume_after: f64,
    /// Source vertex to output vertex. Unreferenced compacted vertices map to
    /// `None`; every absorbed vertex maps to its collapse representative.
    pub source_vertex_to_output: Vec<Option<u32>>,
    pub vertex_provenance: Vec<SimplifyVertexProvenance>,
    pub source_triangle_to_output: Vec<Option<u32>>,
    pub output_triangle_sources: Vec<u32>,
    pub triangle_removals: Vec<SimplifyTriangleRemoval>,
}

impl MeshSimplifyReport {
    pub fn reached_target(&self) -> bool {
        self.stop_reason == SimplifyStopReason::TargetReached
    }
}

/// Mesh and report produced by [`simplify_mesh`].
#[derive(Clone, Debug)]
pub struct MeshSimplifyResult {
    pub mesh: Mesh,
    pub report: MeshSimplifyReport,
}

impl Mesh {
    /// Simplifies this mesh using deterministic incremental QEM edge collapse.
    pub fn simplified(&self, options: MeshSimplifyOptions) -> Result<MeshSimplifyResult> {
        simplify_mesh(self, options)
    }

    /// Simplifies a mesh with an optional surface fit. This is a distinct
    /// placement and collapse order, so its geometry can differ from
    /// [Mesh::simplified]. It leaves the existing simplifier unchanged.
    ///
    /// On closed, consistently oriented meshes without indexed or material
    /// seams, plan contractions on independent patches. The final fit
    /// adjusts positions on smooth fans and along unbranched ridges.
    /// Attribute weights refer to the contractions before this adjustment.
    /// Quadric errors measure those contractions with area-weighted source
    /// planes. The surface integrals and displacements use the final mesh.
    ///
    /// Ineligible inputs and missed targets use ordinary unconstrained
    /// placement with the default preservation policies. For closed surfaces
    /// a failed contact, orientation or shell nesting check triggers an
    /// edge-constrained retry. If both placements fail, return the original
    /// mesh with [SimplifyStopReason::NoLegalCollapse].
    pub fn simplified_surface(&self, target: SimplifyTarget) -> Result<MeshSimplifyResult> {
        surface::simplify(self, target)
    }
}

/// Simplifies an indexed triangle surface without implicit manifold repair.
///
/// The summed source-plane quadrics are retained incrementally, while a lazy
/// versioned heap updates only the one-ring affected by each accepted collapse.
/// Equal-cost edges prefer shorter collapses, followed by stable source IDs,
/// making output independent of hash-map order.
pub fn simplify_mesh(mesh: &Mesh, options: MeshSimplifyOptions) -> Result<MeshSimplifyResult> {
    if options.strategy == SimplifyStrategy::ParallelIndependentSet {
        return parallel::simplify_parallel(mesh, options, None);
    }
    simplify_mesh_impl::<true, true>(mesh, options)
}

/// Wall-clock time of each simplification phase, in milliseconds (a
/// development profile; see [`simplify_mesh_profiled`]).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SimplifyPhaseTimes {
    /// Incidence, initial topology/constraints, mutable state, face map and
    /// per-vertex source-plane quadrics (concurrent parts on large inputs).
    pub setup_ms: f64,
    /// Waiting for externally computed (GPU) initial priorities.
    pub seed_wait_ms: f64,
    /// Initial edge scoring (placement evaluation, parallel on large inputs
    /// unless seeded) and priority-queue build.
    pub initial_queue_ms: f64,
    /// The sequential collapse loop with its local updates (the sum of the
    /// four `loop_*` parts).
    pub collapse_loop_ms: f64,
    /// Heap pops, including stale entries.
    pub loop_pop_ms: f64,
    /// Placement re-resolution and collapse validation.
    pub loop_validate_ms: f64,
    /// Accepted collapse application.
    pub loop_apply_ms: f64,
    /// Re-scoring and pushing the touched edges.
    pub loop_refresh_ms: f64,
    /// Output compaction, provenance, output topology and final metrics.
    pub output_ms: f64,
    /// Rounds of the parallel independent-set strategy (its scoring time is
    /// reported as `initial_queue_ms`, selection as `loop_pop_ms`).
    pub parallel_rounds: usize,
}

/// [`simplify_mesh`] that also reports its phase times (development
/// profiling; the result is identical).
#[doc(hidden)]
pub fn simplify_mesh_profiled(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
) -> Result<(MeshSimplifyResult, SimplifyPhaseTimes)> {
    let mut times = SimplifyPhaseTimes::default();
    if options.strategy == SimplifyStrategy::ParallelIndependentSet {
        let result = parallel::simplify_parallel(mesh, options, Some(&mut times))?;
        return Ok((result, times));
    }
    let result = simplify_mesh_core::<true, true>(mesh, options, Some(&mut times), None)?;
    Ok((result, times))
}

/// Exact external initial queue priorities (the GPU seeding): called once,
/// after the CPU setup, with the sorted source edges; returns their
/// `queue_priority` costs (NaN where the CPU must score an edge itself), or
/// `None` to score every edge on the CPU.
pub(crate) type InitialCostSource<'a> =
    &'a mut dyn FnMut(&[(u32, u32)]) -> Result<Option<Vec<f64>>>;

/// The CPU's initial queue priority of every undirected non-self source
/// edge, ascending, regardless of locks and policies: the exact values an
/// external (GPU) seeding must reproduce. Test and audit support.
#[doc(hidden)]
pub fn simplify_reference_edge_costs(
    mesh: &Mesh,
    placement: SimplifyPlacement,
) -> Vec<((u32, u32), Option<f64>)> {
    let mut vertices = make_vertices(mesh);
    accumulate_source_quadrics(mesh, &mut vertices);
    let mut edges = mesh
        .triangles()
        .iter()
        .flat_map(|&triangle| directed_edges(triangle))
        .filter(|(from, to)| from != to)
        .map(|(from, to)| sorted_edge(from, to))
        .collect::<Vec<_>>();
    edges.sort_unstable();
    edges.dedup();
    edges
        .into_iter()
        .map(|(low, high)| {
            let quadric = vertices[low as usize].quadric + vertices[high as usize].quadric;
            let start = vertices[low as usize].position;
            let end = vertices[high as usize].position;
            ((low, high), queue_priority(quadric, start, end, placement))
        })
        .collect()
}

/// Whether externally computed initial priorities can equal the CPU's
/// `queue_priority` for these options (edge-constrained placement scoring).
#[cfg_attr(not(feature = "gpu-core"), allow(dead_code))]
pub(crate) fn seeded_costs_supported(options: MeshSimplifyOptions) -> bool {
    options.placement == SimplifyPlacement::EdgeConstrained
        && options.strategy == SimplifyStrategy::SequentialGreedy
        && cfg!(not(feature = "experimental-simplify-midpoint"))
}

/// [`simplify_mesh`] whose initial edge priorities come from `costs` where
/// [`seeded_costs_supported`] (identical result for exact priorities).
#[cfg_attr(not(feature = "gpu-core"), allow(dead_code))]
pub(crate) fn simplify_mesh_with_initial_costs(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
    costs: InitialCostSource<'_>,
) -> Result<MeshSimplifyResult> {
    if !seeded_costs_supported(options) {
        return simplify_mesh(mesh, options);
    }
    simplify_mesh_core::<true, true>(mesh, options, None, Some(costs))
}

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant as PhaseInstant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant as PhaseInstant;

struct PhaseClock<'a> {
    times: Option<&'a mut SimplifyPhaseTimes>,
    last: Option<PhaseInstant>,
}

impl<'a> PhaseClock<'a> {
    fn new(times: Option<&'a mut SimplifyPhaseTimes>) -> Self {
        let last = times.is_some().then(PhaseInstant::now);
        Self { times, last }
    }

    fn lap(&mut self, field: fn(&mut SimplifyPhaseTimes) -> &mut f64) {
        if let (Some(times), Some(last)) = (self.times.as_deref_mut(), self.last.as_mut()) {
            let now = PhaseInstant::now();
            *field(times) += (now - *last).as_secs_f64() * 1000.0;
            *last = now;
        }
    }
}

fn simplify_mesh_impl<const INCREMENTAL_REFRESH: bool, const FAST_EDGE_CHECK: bool>(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
) -> Result<MeshSimplifyResult> {
    simplify_mesh_core::<INCREMENTAL_REFRESH, FAST_EDGE_CHECK>(mesh, options, None, None)
}

fn simplify_mesh_core<const INCREMENTAL_REFRESH: bool, const FAST_EDGE_CHECK: bool>(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
    profile: Option<&mut SimplifyPhaseTimes>,
    initial_costs: Option<InitialCostSource<'_>>,
) -> Result<MeshSimplifyResult> {
    // Below the existing parallel setup cutoff the queue can never hold a
    // speculative batch. Keep its larger scored-spoke and mutation paths out
    // of the serial loop, including calls with external initial priorities.
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    {
        let can_batch = mesh.triangle_count() >= PARALLEL_SETUP_TRIANGLES;
        #[cfg(test)]
        let can_batch = can_batch || LOOKAHEAD_BATCH.with(|batch| batch.get().is_some());
        if !can_batch {
            return simplify_greedy::<INCREMENTAL_REFRESH, FAST_EDGE_CHECK, false>(
                mesh, options, profile, initial_costs,
            );
        }
    }
    simplify_greedy::<INCREMENTAL_REFRESH, FAST_EDGE_CHECK, true>(
        mesh, options, profile, initial_costs,
    )
}

fn simplify_greedy<
    const INCREMENTAL_REFRESH: bool,
    const FAST_EDGE_CHECK: bool,
    const MAY_LOOK_AHEAD: bool,
>(
    mesh: &Mesh,
    options: MeshSimplifyOptions,
    profile: Option<&mut SimplifyPhaseTimes>,
    initial_costs: Option<InitialCostSource<'_>>,
) -> Result<MeshSimplifyResult> {
    let mut clock = PhaseClock::new(profile);
    validate_public_id_capacity(mesh.vertex_count(), mesh.triangle_count())?;
    if mesh.vertex_count() == 0 {
        return Err(Error::EmptyVertices);
    }
    if mesh.triangle_count() == 0 {
        return Err(Error::EmptyTriangles);
    }
    let target = validate_and_resolve_target(mesh, options)?;
    // Large inputs build their independent setup parts concurrently and score
    // the initial edges in parallel. Every part is deterministic and the
    // queue pops in its total order, so the result is unchanged. Calls made
    // from a thread-pool worker (callers simplifying many meshes at once)
    // stay sequential: a worker waiting on its nested parallel work could
    // steal another caller's whole simplification and delay its own.
    let parallel = MAY_LOOK_AHEAD && mesh.triangle_count() >= PARALLEL_SETUP_TRIANGLES
        && !sequential_setup_forced()
        && !inside_thread_pool();
    // The initial fan check and the collapse loop use the same ordered source
    // incidence. Build it once; only the loop mutates it after initialization.
    // Large inputs with threads accumulate the vertex quadrics per vertex
    // from the incidence (same additions, same order) instead of scattering.
    let vertex_quadrics = parallel && threads_available();
    let build_state = |nondegenerate| -> Result<_> {
        let vertices = (!vertex_quadrics).then(|| {
            let mut vertices = make_vertices(mesh);
            accumulate_source_quadrics_checked(mesh, &mut vertices, nondegenerate);
            vertices
        });
        let triangles = mesh
            .triangles()
            .iter()
            .enumerate()
            .map(|(source, &indices)| {
                Ok(TriangleState {
                    indices,
                    active: true,
                    source: checked_public_id(source, "source triangle")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let face_map = build_face_map(&triangles);
        let channels = ChannelState::source(mesh);
        Ok((vertices, channels, triangles, face_map))
    };
    let (((mut vertex_triangles, (fan, parallel_vertices)), (coincident_seam, scan)), state) =
        if !MAY_LOOK_AHEAD && cfg!(target_arch = "x86_64") {
            let incident = build_vertex_triangles(mesh);
            let (fan, closed) = serial_source_fans(mesh, &incident);
            let coincident_seam = coincident_vertex_seams(mesh);
            let scan = TopologyScan::new_with_fans(
                mesh,
                &coincident_seam,
                closed.then_some(incident.as_slice()),
            );
            // A degenerate triangle always marks at least one vertex. Once the
            // complete scan is clear, every source plane can be used directly.
            let state = build_state(!scan.degenerate.iter().any(|&value| value));
            (((incident, (fan, None)), (coincident_seam, scan)), state)
        } else {
            join(
                parallel,
                || {
                    join(
                        parallel,
                        || {
                            let incident = build_vertex_triangles_with(mesh, parallel);
                            let (fan, vertices) = join(
                                parallel,
                                || disconnected_fan_vertices_with(mesh, &incident, parallel),
                                || vertex_quadrics.then(|| make_vertices_with_quadrics(mesh, &incident)),
                            );
                            (incident, (fan, vertices))
                        },
                        || {
                            // Large inputs group by sorting in parallel; the outputs
                            // equal the hashed scans exactly.
                            let coincident_seam = if parallel {
                                coincident_vertex_seams_sorted(mesh)
                            } else {
                                coincident_vertex_seams(mesh)
                            };
                            let scan = if parallel {
                                TopologyScan::new_sorted(mesh, &coincident_seam)
                            } else {
                                TopologyScan::new(mesh, &coincident_seam)
                            };
                            (coincident_seam, scan)
                        },
                    )
                },
                || build_state(false),
            )
        };
    let mut initial = InitialTopology::finish(mesh, &vertex_triangles, scan, coincident_seam, fan);
    let topology_before = initial.report.clone();

    if options.non_manifold == SimplifyNonManifoldPolicy::Reject
        && initial.non_manifold.iter().any(|&value| value)
    {
        return Err(invalid(
            "input contains a non-manifold edge, disconnected vertex fan, or duplicate facet",
        ));
    }
    if options.orientation_conflicts == SimplifyOrientationConflictPolicy::Reject
        && initial.orientation_conflict.iter().any(|&value| value)
    {
        return Err(invalid("input contains a directed orientation conflict"));
    }

    let (vertices, mut channels, mut triangles, mut face_map) = state?;
    let Some(mut vertices) = vertices.or(parallel_vertices) else {
        unreachable!("one setup branch builds the vertices");
    };
    let mut cluster_parents = (0..mesh.vertex_count()).collect::<Vec<_>>();
    let mut provenance_blends = Vec::new();
    let constraints = initial.summary();
    // Collapsing an interior edge whose vertex link is exactly its two
    // opposite vertices preserves a closed oriented two-manifold. The
    // duplicate-face check below rules out the other local topology change.
    // On this input class, no boundary/non-manifold/conflict locus can arise,
    // so the repeated one-ring edge classification is unnecessary.
    let mut regular_closed = constraints.boundary_vertices == 0
        && constraints.non_manifold_vertices == 0
        && constraints.orientation_conflict_vertices == 0
        && constraints.degenerate_facet_vertices == 0;
    #[cfg(test)]
    face_map_shadow::constructed(&triangles, &vertex_triangles, &face_map, regular_closed);
    let mut live_loci = LiveConstraintLoci::from_initial(&initial);
    let locked = initial.locked(options);
    clock.lap(|t| &mut t.setup_ms);
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    let reuse_seed = parallel && initial_costs.is_none();
    let mut seeded = match initial_costs {
        Some(source) => {
            source(&initial.edges)?.filter(|costs| costs.len() == initial.edges.len())
        }
        None => None,
    };
    clock.lap(|t| &mut t.seed_wait_ms);
    #[cfg(target_arch = "x86_64")]
    let pack = FAST_EDGE_CHECK
        && regular_closed
        && constraints.material_seam_vertices == 0
        && options.placement == SimplifyPlacement::EdgeConstrained
        && !cfg!(feature = "experimental-simplify-midpoint")
        && !locked.iter().any(|&value| value)
        && std::is_x86_feature_detected!("avx");
    #[cfg(not(target_arch = "x86_64"))]
    let pack = false;
    #[cfg(target_arch = "x86_64")]
    if parallel && pack && seeded.is_none() {
        seeded = Some(packed_initial_scores(&initial.edges, &vertices));
    }
    if seeded.is_none() && parallel {
        // The same `queue_priority` per unlocked live edge, in parallel; the
        // sequential pass below still applies every other filter in order.
        seeded = Some(map_indices(initial.edges.len(), |index| {
            let (low, high) = initial.edges[index];
            if locked[low as usize] || locked[high as usize] {
                return f64::NAN;
            }
            let quadric = vertices[low as usize].quadric + vertices[high as usize].quadric;
            let start = vertices[low as usize].position;
            let end = vertices[high as usize].position;
            queue_priority(quadric, start, end, options.placement).unwrap_or(f64::NAN)
        }));
    }
    let mut heap =
        CandidateQueue::collecting_initial(if parallel { 0 } else { initial.edges.len() });
    if parallel {
        // The run is sorted under a total order, so the collection order of
        // its entries does not matter: build them in parallel.
        let regular = FAST_EDGE_CHECK && regular_closed && constraints.material_seam_vertices == 0;
        let seeded = seeded.as_deref();
        heap.initial = filter_map_indices(initial.edges.len(), |index| {
            let (low, high) = initial.edges[index];
            let cost = seeded
                .map(|costs| costs[index])
                .filter(|cost| !cost.is_nan());
            if regular {
                regular_candidate::<true>(
                    low,
                    high,
                    &vertices,
                    &triangles,
                    &vertex_triangles,
                    &locked,
                    options,
                    cost,
                )
            } else {
                general_candidate(
                    low,
                    high,
                    &vertices,
                    &triangles,
                    &vertex_triangles,
                    &locked,
                    options,
                    cost,
                )
            }
        });
    }
    let pack_initial = !parallel && pack && seeded.is_none();
    #[cfg(target_arch = "x86_64")]
    if pack_initial {
        // SAFETY: pack requires AVX and OS support.
        unsafe { push_four_at_a_time(&mut heap, &vertices, &initial.edges, |edge| edge) };
    }
    for (index, &(low, high)) in initial.edges.iter().enumerate().filter(|_| !parallel && !pack_initial) {
        let cost = seeded
            .as_ref()
            .map(|costs| costs[index])
            .filter(|cost| !cost.is_nan());
        if FAST_EDGE_CHECK && regular_closed && constraints.material_seam_vertices == 0 {
            push_candidate_regular::<true>(
                &mut heap,
                low,
                high,
                &vertices,
                &triangles,
                &vertex_triangles,
                &locked,
                options,
                cost,
            );
        } else {
            push_candidate(
                &mut heap,
                low,
                high,
                &vertices,
                &triangles,
                &vertex_triangles,
                &locked,
                options,
                cost,
            );
        }
    }
    if !MAY_LOOK_AHEAD && cfg!(target_arch = "x86_64")
        && (512..=u16::MAX as usize).contains(&heap.initial.len())
    {
        heap.seal_short_run(&mut initial.edges);
    } else {
        heap.seal_initial(parallel);
    }
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    if reuse_seed && let Some(scores) = seeded.take() {
        heap.run.seed = scores;
    }
    drop(initial);
    clock.lap(|t| &mut t.initial_queue_ms);
    #[cfg(test)]
    queue_census::snapshot(&heap, &vertices);

    let mut active_triangle_count = mesh.triangle_count();
    let mut rejections = SimplifyRejectionSummary::default();
    let mut attempts = 0_usize;
    let mut accepted = 0_usize;
    let mut accepted_boundary = 0_usize;
    let mut accepted_non_manifold = 0_usize;
    let mut accepted_conflict = 0_usize;
    let mut maximum_error = 0.0_f64;
    let mut accumulated_error = 0.0_f64;
    let mut removals = Vec::new();
    let mut hit_error_limit = false;
    let mut rejected_edges = HashSet::<(u32, u32)>::new();
    // A bit covers a contiguous range of source vertex IDs. Record each
    // rejected endpoint. Removed edges may leave extra bits until the set
    // empties, so only a negative overlap proves that no retry is local.
    let retry_shift = mesh.vertex_count().ilog2().saturating_sub(5);
    let region = |v: u32| 1_u64 << (v >> retry_shift);
    let mut retry_regions = 0_u64;
    let reject = |edges: &mut HashSet<(u32, u32)>, bits: &mut u64, edge: (u32, u32)| {
        if MAY_LOOK_AHEAD && cfg!(all(target_arch = "x86_64", target_pointer_width = "64")) {
            if edges.is_empty() {
                *bits = 0;
            }
            *bits |= region(edge.0) | region(edge.1);
        }
        edges.insert(edge);
    };
    // Large regular closed inputs pop the queue in batches and validate the
    // batch's current entries in parallel against the state at that point;
    // the loop below still takes every entry in the sequential order and uses
    // a speculative result only if no collapse since then has changed the
    // entry's closed one-ring (see [`Lookahead`]).
    let mut lookahead = Lookahead::new(parallel && worker_threads() > 1);
    #[cfg(test)]
    if let Some(batch) = LOOKAHEAD_BATCH.with(|batch| batch.get()) {
        lookahead = Lookahead::new(true);
        lookahead.batch = batch;
    }

    // Source vertex IDs and the number of accepted contractions both fit u32.
    // During a native 64-bit closed batch, the high half of each existing
    // cluster parent can record the last change to that endpoint. The parent
    // relation itself is first read when constructing the public report.
    let stamped = MAY_LOOK_AHEAD && cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
        && lookahead.enabled
        && INCREMENTAL_REFRESH
        && regular_closed
        && constraints.material_seam_vertices == 0;
    let mut pending_plans = [0; 2];
    let mut batch_start = 0;
    while active_triangle_count > target {
        let stamped_parents = (stamped && regular_closed).then_some(cluster_parents.as_slice());
        if MAY_LOOK_AHEAD && lookahead.exhausted() && lookahead.enabled && regular_closed {
            pending_plans = [0; 2];
            batch_start = accepted as u32;
            lookahead.fill_and_speculate(
                &mut heap,
                &mut clock,
                stamped_parents,
                target,
                &vertices,
                &triangles,
                &vertex_triangles,
                &face_map,
                &locked,
                &live_loci,
                mesh.triangle_materials(),
                options,
            );
            clock.lap(|t| &mut t.loop_validate_ms);
        }
        let next = if MAY_LOOK_AHEAD {
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            {
                if stamped_parents.is_some() {
                    lookahead.pop_stamped(&mut heap, &mut rejections.stale_candidates)
                } else {
                    lookahead.pop(&mut heap)
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
            {
                lookahead.pop(&mut heap)
            }
        } else {
            heap.pop().map(|candidate| (candidate, Ahead::Unknown))
        };
        let Some((candidate, ahead)) = next else {
            break;
        };
        if !MAY_LOOK_AHEAD || lookahead.exhausted() {
            heap.prefetch_upcoming(&vertices);
        } else if let Some(parents) = stamped_parents {
            if matches!(&ahead, Ahead::Speculated(_)) {
                lookahead.prefetch_stamped(
                    &mut pending_plans,
                    parents,
                    &vertices,
                    &triangles,
                    &vertex_triangles,
                );
            }
        } else {
            lookahead.prefetch_upcoming(&vertices, &triangles, &vertex_triangles);
        }
        // A speculation whose one-ring kept every version applies as is
        // (which implies that the entry is current).
        let (current, speculation) = match ahead {
            Ahead::Stale => (false, None),
            Ahead::Speculated(speculation)
                if regular_closed && speculation.holds(&vertices, stamped_parents, batch_start) =>
            {
                (true, Some(speculation))
            }
            _ => (candidate.is_current_with_stamps(&vertices, stamped_parents), None),
        };
        #[cfg(test)]
        queue_census::popped(current);
        if !current {
            rejections.stale_candidates += 1;
            continue;
        }
        if speculation.is_none() {
            // The validation below reads both endpoints' incidence rows.
            prefetch_row(&vertex_triangles[candidate.low as usize]);
            prefetch_row(&vertex_triangles[candidate.high as usize]);
        }
        clock.lap(|t| &mut t.loop_pop_ms);
        let track_rejections =
            INCREMENTAL_REFRESH && regular_closed && constraints.material_seam_vertices == 0;
        let candidate_edge = (candidate.low, candidate.high);
        // The retry set is usually empty; skip hashing the key then.
        if track_rejections && !rejected_edges.is_empty() {
            rejected_edges.remove(&candidate_edge);
        }
        #[cfg(not(feature = "experimental-simplify-midpoint"))]
        if let Some(limit) = options.maximum_quadric_error
            && candidate.cost > limit
        {
            hit_error_limit = true;
            break;
        }
        let (resolved, speculation, refresh_scores) = match speculation.map(|boxed| *boxed) {
            Some(Speculation {
                resolved,
                removes_at_overshoot_check,
                result,
                refresh,
                ..
            }) => (resolved, Some((removes_at_overshoot_check, result)), refresh),
            None => (
                candidate.resolve(&vertices, options.placement),
                None,
                RefreshScores::new(),
            ),
        };
        let Some(candidate) = resolved else {
            rejections.triangle_area += 1;
            if track_rejections {
                reject(&mut rejected_edges, &mut retry_regions, candidate_edge);
            }
            clock.lap(|t| &mut t.loop_validate_ms);
            continue;
        };
        if let Some(limit) = options.maximum_quadric_error
            && candidate.cost > limit
        {
            hit_error_limit = true;
            continue;
        }
        attempts += 1;
        let validation = match speculation {
            // The count check sits where the sequential validation has it.
            Some((removes_at_overshoot_check, result)) => match removes_at_overshoot_check {
                Some(removes) if overshoots(active_triangle_count, removes, target) => {
                    Err(CollapseRejection::TargetOvershoot)
                }
                _ => result,
            },
            None => validate_collapse::<MAY_LOOK_AHEAD>(
                &candidate,
                target,
                Some(active_triangle_count),
                &mut ValidationTrace::default(),
                &vertices,
                &triangles,
                &vertex_triangles,
                &face_map,
                &locked,
                &live_loci,
                regular_closed,
                lookahead.enabled,
                mesh.triangle_materials(),
                options,
            ),
        };
        let plan = match validation {
            Ok(plan) => plan,
            Err(reason) => {
                reason.record(&mut rejections);
                if track_rejections {
                    reject(&mut rejected_edges, &mut retry_regions, candidate_edge);
                }
                clock.lap(|t| &mut t.loop_validate_ms);
                continue;
            }
        };

        clock.lap(|t| &mut t.loop_validate_ms);
        regular_closed &=
            !plan.loci.boundary && !plan.loci.non_manifold && !plan.loci.orientation_conflict;

        accepted += 1;
        if plan.loci.boundary {
            accepted_boundary += 1;
        }
        if plan.loci.non_manifold {
            accepted_non_manifold += 1;
        }
        if plan.loci.orientation_conflict {
            accepted_conflict += 1;
        }
        maximum_error = maximum_error.max(candidate.cost);
        accumulated_error += candidate.cost;
        active_triangle_count -= plan.removed.len();
        let accepted_collapse = checked_public_id(accepted, "accepted collapse")?;
        let fast_refresh =
            INCREMENTAL_REFRESH && regular_closed && constraints.material_seam_vertices == 0;
        let kept = candidate.low;
        let retired = candidate.high;
        // A legal closed contraction keeps exactly the sorted touched neighbors,
        // apart from the two endpoints. Each shared-face opposite retains a
        // spoke through its other incident face. A current speculation already
        // scored those spokes in that order. Preserve the long-row spill path.
        let short_closed_rows = MAY_LOOK_AHEAD && cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
            && lookahead.enabled
            && fast_refresh
            && plan.removed.len() == 2
            && vertex_triangles[kept as usize].len()
                .saturating_add(vertex_triangles[candidate.high as usize].len()) <= 16;
        let prepared_spokes = short_closed_rows
            && FAST_EDGE_CHECK
            && !refresh_scores.is_empty()
            && (rejected_edges.is_empty() || {
                // The touched list is sorted and contains both endpoints.
                // The modular subtraction includes bit 63 when needed.
                // Two entries per surviving facet fit the 24 inline slots,
                // so skipping the ordinary scan also preserves its allocations.
                let touched = &plan.touched_vertices;
                let start = region(touched[0]);
                let end = region(touched[touched.len() - 1]) << 1;
                retry_regions & end.wrapping_sub(start) == 0
            });
        let touched = apply_collapse::<MAY_LOOK_AHEAD>(
            candidate,
            plan,
            accepted_collapse,
            &mut vertices,
            &mut triangles,
            &mut vertex_triangles,
            &mut face_map,
            &mut removals,
            &mut channels,
            &mut cluster_parents,
            &mut provenance_blends,
            &mut live_loci,
            mesh.vertex_count(),
            options,
            fast_refresh,
            short_closed_rows,
            prepared_spokes,
            &rejected_edges,
            &locked,
        );
        if stamped && fast_refresh {
            let tagged_parent = ((u64::from(accepted_collapse) << 32) | u64::from(kept)) as usize;
            // Kept was live (its own root); retired now points directly to kept.
            cluster_parents[kept as usize] = tagged_parent;
            cluster_parents[retired as usize] = tagged_parent;
        }
        #[cfg(test)]
        face_map_shadow::accepted(&triangles, &vertex_triangles, &face_map);
        clock.lap(|t| &mut t.loop_apply_ms);
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        if prepared_spokes {
            let kept_version = vertices[kept as usize].version;
            for spoke in &refresh_scores {
                if !locked[spoke.other as usize]
                    && let Some(candidate) = spoke.candidate(kept, kept_version)
                {
                    push_counted(&mut heap, candidate);
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if pack && fast_refresh && rejected_edges.is_empty() && refresh_scores.is_empty() {
            // With no rejected edges every entry came from an active face.
            debug_assert!(touched.iter().all(|&(_, _, known)| known));
            // SAFETY: pack requires AVX and OS support.
            unsafe {
                push_four_at_a_time(&mut heap, &vertices, &touched, |(low, high, _)| (low, high));
            }
            clock.lap(|t| &mut t.loop_refresh_ms);
            #[cfg(test)]
            queue_census::snapshot(&heap, &vertices);
            continue;
        }
        for (low, high, known) in touched {
            if fast_refresh && !rejected_edges.is_empty() {
                rejected_edges.remove(&(low, high));
            }
            if FAST_EDGE_CHECK && fast_refresh && known {
                // An edge of an active facet: the existence check holds. A
                // speculated score at the kept endpoint is the one computed
                // here (the other vertex is a one-ring vertex the collapse
                // left unchanged); a missing score never pushes either.
                let other = if low == kept { Some(high) } else if high == kept { Some(low) } else { None };
                #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
                let speculated = other.and_then(|other| {
                    refresh_scores.iter().find(|spoke| spoke.other == other).map(ScoredSpoke::score)
                });
                #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
                let speculated = other.and_then(|other| {
                    refresh_scores
                        .iter()
                        .find(|(vertex, _)| *vertex == other)
                        .map(|&(_, score)| score)
                });
                if speculated == Some(None) {
                    continue;
                }
                push_candidate_regular::<true>(
                    &mut heap,
                    low,
                    high,
                    &vertices,
                    &triangles,
                    &vertex_triangles,
                    &locked,
                    options,
                    speculated.flatten(),
                );
            } else if FAST_EDGE_CHECK && fast_refresh {
                push_candidate_regular::<false>(
                    &mut heap,
                    low,
                    high,
                    &vertices,
                    &triangles,
                    &vertex_triangles,
                    &locked,
                    options,
                    None,
                );
            } else {
                push_candidate(
                    &mut heap,
                    low,
                    high,
                    &vertices,
                    &triangles,
                    &vertex_triangles,
                    &locked,
                    options,
                    None,
                );
            }
        }
        clock.lap(|t| &mut t.loop_refresh_ms);
        #[cfg(test)]
        queue_census::snapshot(&heap, &vertices);
    }

    #[cfg(test)]
    queue_census::snapshot(&heap, &vertices);
    clock.lap(|t| &mut t.loop_pop_ms);
    if stamped {
        for parent in &mut cluster_parents {
            *parent &= u32::MAX as usize;
        }
    }
    let stop_reason = if active_triangle_count <= target {
        SimplifyStopReason::TargetReached
    } else if hit_error_limit {
        SimplifyStopReason::MaximumQuadricError
    } else {
        SimplifyStopReason::NoLegalCollapse
    };
    let output = if parallel && threads_available() {
        build_output_parallel(
            mesh,
            vertices,
            triangles,
            channels,
            cluster_parents,
            provenance_blends,
            options,
            removals,
        )?
    } else {
        build_output(
            mesh,
            vertices,
            triangles,
            channels,
            cluster_parents,
            provenance_blends,
            options,
            removals,
        )?
    };
    let emitted_triangle_count = output.mesh.triangle_count();
    if emitted_triangle_count != active_triangle_count {
        return Err(Error::InvalidOutput(format!(
            "mesh simplification tracked {active_triangle_count} active triangles but emitted {emitted_triangle_count}"
        )));
    }
    // Four independent pure reductions over the input and the output, each
    // still summed sequentially in its own order: concurrent on large inputs.
    let (
        (topology_after, (max_displacement, rms_displacement)),
        ((area_before, volume_before), (area_after, volume_after)),
    ) = join(
        parallel,
        || {
            join(
                parallel,
                || {
                    // Every accepted interior contraction preserves the two
                    // opposed uses of each remaining edge. This says nothing
                    // about the public degeneracy test or unused vertices.
                    if regular_closed {
                        TopologyReport::analyze_closed_edge_incidence(&output.mesh)
                    } else {
                        output.mesh.topology_report()
                    }
                },
                || source_displacement(mesh, &output),
            )
        },
        || {
            join(
                parallel,
                || geometric_integrals(mesh),
                || geometric_integrals(&output.mesh),
            )
        },
    );
    clock.lap(|t| &mut t.output_ms);
    if let Some(times) = clock.times {
        times.collapse_loop_ms = times.loop_pop_ms
            + times.loop_validate_ms
            + times.loop_apply_ms
            + times.loop_refresh_ms;
    }
    Ok(MeshSimplifyResult {
        mesh: output.mesh,
        report: MeshSimplifyReport {
            topology_before,
            topology_after,
            requested_triangle_count: target,
            achieved_triangle_count: emitted_triangle_count,
            stop_reason,
            candidate_attempts: attempts,
            accepted_collapses: accepted,
            accepted_boundary_collapses: accepted_boundary,
            accepted_non_manifold_collapses: accepted_non_manifold,
            accepted_orientation_conflict_collapses: accepted_conflict,
            constraints,
            rejections,
            maximum_accepted_quadric_error: maximum_error,
            accumulated_quadric_error: accumulated_error,
            maximum_source_vertex_displacement: max_displacement,
            rms_source_vertex_displacement: rms_displacement,
            surface_area_before: area_before,
            surface_area_after: area_after,
            signed_volume_before: volume_before,
            signed_volume_after: volume_after,
            source_vertex_to_output: output.source_vertex_to_output,
            vertex_provenance: output.vertex_provenance,
            source_triangle_to_output: output.source_triangle_to_output,
            output_triangle_sources: output.output_triangle_sources,
            triangle_removals: output.removals,
        },
    })
}

/// Inputs with at least this many triangles use the concurrent setup.
const PARALLEL_SETUP_TRIANGLES: usize = 16_384;

#[cfg(test)]
thread_local! {
    /// Tests compare the concurrent setup with the sequential reference.
    static SEQUENTIAL_SETUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn inside_thread_pool() -> bool {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    return rayon::current_thread_index().is_some();
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    false
}

fn sequential_setup_forced() -> bool {
    #[cfg(test)]
    return SEQUENTIAL_SETUP.with(|forced| forced.get());
    #[cfg(not(test))]
    false
}

/// Whether this build can run work on other threads.
fn threads_available() -> bool {
    cfg!(any(not(target_arch = "wasm32"), feature = "wasm-threads"))
}

/// The threads that parallel work runs on (one where this build has none).
fn worker_threads() -> usize {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    return rayon::current_num_threads();
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    1
}

/// `(a(), b())`, concurrently where threads exist and `parallel` holds.
fn join<A: Send, B: Send>(
    parallel: bool,
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        return rayon::join(a, b);
    }
    let _ = parallel;
    (a(), b())
}

/// `(0..count).map(f)`, in parallel where threads exist.
fn map_indices<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        return (0..count)
            .into_par_iter()
            .with_min_len(1024)
            .map(f)
            .collect();
    }
    #[allow(unreachable_code)]
    (0..count).map(f).collect()
}

/// `(0..count).filter_map(f)` in index order, in parallel where threads
/// exist.
fn filter_map_indices<T: Send>(
    count: usize,
    f: impl Fn(usize) -> Option<T> + Sync + Send,
) -> Vec<T> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        return (0..count)
            .into_par_iter()
            .with_min_len(1024)
            .filter_map(f)
            .collect();
    }
    #[allow(unreachable_code)]
    (0..count).filter_map(f).collect()
}

fn invalid(message: &str) -> Error {
    Error::InvalidOutput(format!("mesh simplification rejected request: {message}"))
}

fn validate_public_id_capacity(vertex_count: usize, triangle_count: usize) -> Result<()> {
    validate_public_id_count(vertex_count, "source vertices")?;
    validate_public_id_count(triangle_count, "source triangles")
}

fn validate_public_id_count(count: usize, label: &str) -> Result<()> {
    const U32_ID_CAPACITY: u128 = u32::MAX as u128 + 1;
    if count as u128 > U32_ID_CAPACITY {
        return Err(invalid(&format!(
            "{label} require {count} IDs, beyond the {}-ID public provenance capacity",
            U32_ID_CAPACITY
        )));
    }
    Ok(())
}

fn checked_public_id(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| invalid(&format!("{label} ID {value} exceeds u32")))
}

pub(crate) fn validate_and_resolve_target(mesh: &Mesh, options: MeshSimplifyOptions) -> Result<usize> {
    let target = match options.target {
        SimplifyTarget::TriangleCount(count) if count > 0 => count.min(mesh.triangle_count()),
        SimplifyTarget::TriangleCount(_) => {
            return Err(invalid("target triangle count must be positive"));
        }
        SimplifyTarget::TriangleRatio(ratio)
            if ratio.is_finite() && ratio > 0.0 && ratio <= 1.0 =>
        {
            ((mesh.triangle_count() as f64 * f64::from(ratio)).ceil() as usize)
                .clamp(1, mesh.triangle_count())
        }
        SimplifyTarget::TriangleRatio(_) => {
            return Err(invalid("target ratio must be finite and in (0, 1]"));
        }
    };
    if options
        .maximum_quadric_error
        .is_some_and(|value| !value.is_finite() || value < 0.0)
    {
        return Err(invalid(
            "maximum quadric error must be finite and non-negative",
        ));
    }
    if !options.maximum_normal_deviation_radians.is_finite()
        || !(0.0..=std::f64::consts::PI).contains(&options.maximum_normal_deviation_radians)
    {
        return Err(invalid(
            "maximum normal deviation must be finite and in [0, pi]",
        ));
    }
    if !options.minimum_triangle_area.is_finite() || options.minimum_triangle_area < 0.0 {
        return Err(invalid(
            "minimum triangle area must be finite and non-negative",
        ));
    }
    Ok(target)
}

#[derive(Clone, Copy, Debug, Default)]
struct Quadric {
    xx: f64,
    xy: f64,
    xz: f64,
    xw: f64,
    yy: f64,
    yz: f64,
    yw: f64,
    zz: f64,
    zw: f64,
    ww: f64,
}

impl Quadric {
    fn plane(normal: DVec3, d: f64, weight: f64) -> Self {
        let [x, y, z] = normal.to_array();
        Self {
            xx: x * x * weight,
            xy: x * y * weight,
            xz: x * z * weight,
            xw: x * d * weight,
            yy: y * y * weight,
            yz: y * z * weight,
            yw: y * d * weight,
            zz: z * z * weight,
            zw: z * d * weight,
            ww: d * d * weight,
        }
    }

    #[inline]
    fn evaluate(self, point: DVec3) -> f64 {
        self.polynomial(point.x, point.y, point.z).max(0.0)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn evaluate_pair(self, a: DVec3, b: DVec3) -> [f64; 2] {
        let pair = glam::DVec2::new;
        self.polynomial(pair(a.x, b.x), pair(a.y, b.y), pair(a.z, b.z))
            .to_array().map(|value| value.max(0.0))
    }

    #[inline]
    fn polynomial<T>(self, x: T, y: T, z: T) -> T
    where
        T: Copy + std::ops::Mul<Output = T> + std::ops::Add<Output = T> + std::ops::Add<f64, Output = T>,
        f64: std::ops::Mul<T, Output = T>,
    {
        #[inline]
        fn twice(value: f64) -> f64 { 2.0 * value }
        self.xx * x * x
            + twice(self.xy) * x * y
            + twice(self.xz) * x * z
            + twice(self.xw) * x
            + self.yy * y * y
            + twice(self.yz) * y * z
            + twice(self.yw) * y
            + self.zz * z * z
            + twice(self.zw) * z
            + self.ww
    }

    fn matrix(self) -> DMat3 {
        DMat3::from_cols(
            DVec3::new(self.xx, self.xy, self.xz),
            DVec3::new(self.xy, self.yy, self.yz),
            DVec3::new(self.xz, self.yz, self.zz),
        )
    }

    fn linear(self) -> DVec3 {
        DVec3::new(self.xw, self.yw, self.zw)
    }
}

impl std::ops::Add for Quadric {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            xx: self.xx + rhs.xx,
            xy: self.xy + rhs.xy,
            xz: self.xz + rhs.xz,
            xw: self.xw + rhs.xw,
            yy: self.yy + rhs.yy,
            yz: self.yz + rhs.yz,
            yw: self.yw + rhs.yw,
            zz: self.zz + rhs.zz,
            zw: self.zw + rhs.zw,
            ww: self.ww + rhs.ww,
        }
    }
}

#[derive(Clone, Debug)]
struct VertexChannels {
    normal: Option<DVec3>,
    tangent: Option<[f64; 4]>,
    tex_coord: Option<[f64; 2]>,
    color: Option<[f64; 4]>,
}

#[derive(Clone, Debug)]
struct ChannelState {
    normals: Option<Vec<DVec3>>,
    tangents: Option<Vec<[f64; 4]>>,
    tex_coords: Option<Vec<[f64; 2]>>,
    colors: Option<Vec<[f64; 4]>>,
}

impl ChannelState {
    fn source(mesh: &Mesh) -> Self {
        let attributes = mesh.attributes();
        Self {
            normals: attributes.normals.as_ref().map(|values| {
                values
                    .iter()
                    .map(|value| DVec3::from_array(value.map(f64::from)))
                    .collect()
            }),
            tangents: attributes
                .tangents
                .as_ref()
                .map(|values| values.iter().map(|value| value.map(f64::from)).collect()),
            tex_coords: attributes
                .tex_coords_0
                .as_ref()
                .map(|values| values.iter().map(|value| value.map(f64::from)).collect()),
            colors: attributes
                .colors_0
                .as_ref()
                .map(|values| values.iter().map(|value| value.map(f64::from)).collect()),
        }
    }

    fn blend(&mut self, low: usize, high: usize, t: f64) {
        if let Some(values) = &mut self.normals {
            let left = values[low];
            values[low] = (1.0 - t) * left + t * values[high];
        }
        if let Some(values) = &mut self.tangents {
            let left = values[low];
            let right = values[high];
            for axis in 0..4 {
                values[low][axis] = (1.0 - t) * left[axis] + t * right[axis];
            }
        }
        if let Some(values) = &mut self.tex_coords {
            let right = values[high];
            for axis in 0..2 {
                values[low][axis] = (1.0 - t) * values[low][axis] + t * right[axis];
            }
        }
        if let Some(values) = &mut self.colors {
            let right = values[high];
            for axis in 0..4 {
                values[low][axis] = (1.0 - t) * values[low][axis] + t * right[axis];
            }
        }
    }

    fn vertex(&self, index: usize) -> VertexChannels {
        VertexChannels {
            normal: self.normals.as_ref().map(|values| values[index]),
            tangent: self.tangents.as_ref().map(|values| values[index]),
            tex_coord: self.tex_coords.as_ref().map(|values| values[index]),
            color: self.colors.as_ref().map(|values| values[index]),
        }
    }
}

fn normalized_or_zero(value: DVec3) -> DVec3 {
    let scale = value.abs().max_element();
    if scale == 0.0 {
        DVec3::ZERO
    } else {
        let scaled = value / scale;
        scaled / scaled.length()
    }
}

/// One vertex of the collapse loop: exactly two 64-byte cache lines, aligned.
/// The first line holds what the stale check and the validation read
/// (liveness, version, position) plus the start of the quadric; an aligned
/// pair of lines is what the hardware's adjacent-line prefetch brings in.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
struct VertexState {
    position: DVec3,
    // Each accepted collapse retires one vertex and bumps a live version at
    // most once. The checked u32 source-ID domain therefore bounds every
    // generation by vertex_count - 1, so a live version cannot wrap.
    version: u32,
    active: bool,
    quadric: Quadric,
    provenance_node: usize,
}

/// Prefetches the start of an incidence row's storage.
#[inline(always)]
fn prefetch_row(row: &[usize]) {
    if let Some(first) = row.first() {
        prefetch(first);
    }
}

/// A cache prefetch hint for `value` (no effect on results; a no-op on
/// targets without one).
#[inline(always)]
fn prefetch<T>(value: &T) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: SSE is part of the x86_64 baseline, and a prefetch is
        // only a hint: it never faults and does not access memory
        // architecturally (the pointer comes from a live reference anyway).
        unsafe { _mm_prefetch::<_MM_HINT_T0>((value as *const T).cast::<i8>()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = value;
}

#[derive(Clone, Copy, Debug)]
struct ProvenanceBlend {
    left: usize,
    right: usize,
    right_weight: f64,
}

#[derive(Clone, Copy, Debug)]
struct TriangleState {
    indices: [u32; 3],
    active: bool,
    source: u32,
}

fn make_vertices(mesh: &Mesh) -> Vec<VertexState> {
    mesh.vertices()
        .iter()
        .enumerate()
        .map(|(index, &position)| VertexState {
            active: true,
            position: DVec3::from_array(position.map(f64::from)),
            quadric: Quadric::default(),
            version: 0,
            provenance_node: index,
        })
        .collect()
}

fn accumulate_source_quadrics(mesh: &Mesh, vertices: &mut [VertexState]) {
    accumulate_source_quadrics_checked(mesh, vertices, false);
}

fn accumulate_source_quadrics_checked(
    mesh: &Mesh,
    vertices: &mut [VertexState],
    nondegenerate: bool,
) {
    for &[a, b, c] in mesh.triangles() {
        let pa = vertices[a as usize].position;
        let pb = vertices[b as usize].position;
        let pc = vertices[c as usize].position;
        if !nondegenerate && triangle_is_degenerate([pa, pb, pc]) {
            continue;
        }
        let cross = (pb - pa).cross(pc - pa);
        let twice_area = cross.length();
        let normal = cross / twice_area;
        let quadric = Quadric::plane(normal, -normal.dot(pa), twice_area * 0.5);
        vertices[a as usize].quadric = vertices[a as usize].quadric + quadric;
        vertices[b as usize].quadric = vertices[b as usize].quadric + quadric;
        vertices[c as usize].quadric = vertices[c as usize].quadric + quadric;
    }
}

/// [`build_vertex_triangles`] from sorted (vertex, triangle) pairs where
/// threads exist and `parallel` holds: the same sorted rows, each with the
/// capacity the sequential pushes would have grown it to.
fn build_vertex_triangles_with(mesh: &Mesh, parallel: bool) -> Vec<Vec<usize>> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if parallel {
        use rayon::prelude::*;
        let triangles = mesh.triangles();
        // Triangle and vertex IDs fit in u32 (validated on entry).
        let mut pairs = (0..triangles.len())
            .into_par_iter()
            .with_min_len(4096)
            .flat_map_iter(|triangle| {
                distinct_indices(triangles[triangle])
                    .map(move |vertex| (u64::from(vertex) << 32) | triangle as u64)
            })
            .collect::<Vec<u64>>();
        sort_parallel(&mut pairs);
        let pairs = &pairs;
        let start = |vertex: usize| pairs.partition_point(|&pair| (pair >> 32) < vertex as u64);
        return map_indices(mesh.vertex_count(), |vertex| {
            let row = &pairs[start(vertex)..start(vertex + 1)];
            if row.is_empty() {
                return Vec::new();
            }
            let mut result = Vec::with_capacity(row.len().next_power_of_two().max(4));
            result.extend(
                row.iter()
                    .map(|&pair| (pair & u64::from(u32::MAX)) as usize),
            );
            result
        });
    }
    let _ = parallel;
    build_vertex_triangles(mesh)
}

/// The source plane quadric of `triangle`, or `None` for a degenerate one
/// (exactly what [`accumulate_source_quadrics`] adds or skips).
fn source_plane(mesh: &Mesh, triangle: usize) -> Option<Quadric> {
    let [a, b, c] = mesh.triangles()[triangle];
    let pa = dposition(mesh, a);
    let pb = dposition(mesh, b);
    let pc = dposition(mesh, c);
    if triangle_is_degenerate([pa, pb, pc]) {
        return None;
    }
    let cross = (pb - pa).cross(pc - pa);
    let twice_area = cross.length();
    let normal = cross / twice_area;
    Some(Quadric::plane(normal, -normal.dot(pa), twice_area * 0.5))
}

/// [`make_vertices`] plus [`accumulate_source_quadrics`], per vertex in
/// parallel: each vertex sums its incident non-degenerate planes in
/// ascending triangle order, starting from zero, which is the same sequence
/// of additions the triangle-order scatter performs on that vertex (a
/// non-degenerate triangle has three distinct vertices).
fn make_vertices_with_quadrics(mesh: &Mesh, incident: &[Vec<usize>]) -> Vec<VertexState> {
    map_indices(mesh.vertex_count(), |index| {
        let mut quadric = Quadric::default();
        for &triangle in &incident[index] {
            if let Some(plane) = source_plane(mesh, triangle) {
                quadric = quadric + plane;
            }
        }
        VertexState {
            active: true,
            position: dposition(mesh, index as u32),
            quadric,
            version: 0,
            provenance_node: index,
        }
    })
}

fn build_vertex_triangles(mesh: &Mesh) -> Vec<Vec<usize>> {
    // Source triangles arrive in ascending order, so compact sorted vectors
    // provide deterministic O(log valence) lookup with much less per-vertex
    // memory than allocating tree nodes for the usual small one-ring.
    let mut result = vec![Vec::new(); mesh.vertex_count()];
    for (triangle, indices) in mesh.triangles().iter().enumerate() {
        for vertex in distinct_indices(*indices) {
            result[vertex as usize].push(triangle);
        }
    }
    result
}

#[derive(Clone, Debug, Default)]
struct InitialEdge {
    count: usize,
    direction_balance: i64,
    first_material: Option<u32>,
    material_seam: bool,
}

struct InitialTopology {
    report: TopologyReport,
    edges: Vec<(u32, u32)>,
    boundary: Vec<bool>,
    non_manifold: Vec<bool>,
    orientation_conflict: Vec<bool>,
    material_seam: Vec<bool>,
    coincident_seam: Vec<bool>,
    degenerate: Vec<bool>,
}

/// The incidence-independent part of [`InitialTopology`]: one scan of the
/// source facets and edges. Disconnected-fan loci (which need the vertex
/// incidence) are OR-ed in by [`InitialTopology::finish`], so the scan and
/// the incidence build can run concurrently.
struct TopologyScan {
    report: TopologyReport,
    has_self_edge: bool,
    edges: Vec<(u32, u32)>,
    boundary: Vec<bool>,
    non_manifold: Vec<bool>,
    orientation_conflict: Vec<bool>,
    material_seam: Vec<bool>,
    degenerate: Vec<bool>,
}

impl InitialTopology {
    #[cfg(any(test, feature = "gpu-core"))]
    fn build(mesh: &Mesh, _options: MeshSimplifyOptions, incident: &[Vec<usize>]) -> Self {
        let coincident_seam = coincident_vertex_seams(mesh);
        let scan = TopologyScan::new(mesh, &coincident_seam);
        let fan = disconnected_fan_vertices(mesh, incident);
        Self::finish(mesh, incident, scan, coincident_seam, fan)
    }

    fn finish(
        mesh: &Mesh,
        incident: &[Vec<usize>],
        scan: TopologyScan,
        coincident_seam: Vec<bool>,
        fan: Vec<bool>,
    ) -> Self {
        let TopologyScan {
            mut report,
            has_self_edge,
            edges,
            boundary,
            mut non_manifold,
            orientation_conflict,
            material_seam,
            degenerate,
        } = scan;
        report.unreferenced_vertices = incident
            .iter()
            .filter(|triangles| triangles.is_empty())
            .count();
        for (value, fan) in non_manifold.iter_mut().zip(fan) {
            *value |= fan;
        }
        // The simplifier intentionally excludes self-edges from its collapse
        // constraints, whereas the public report includes them. Keep the
        // original validator for this uncommon input rather than changing
        // either interpretation or allocating another map on normal meshes.
        if has_self_edge {
            report = mesh.topology_report();
        }
        Self {
            report,
            edges,
            boundary,
            non_manifold,
            orientation_conflict,
            material_seam,
            coincident_seam,
            degenerate,
        }
    }
}

/// In a consistently wound fan, each face gives one arc of the vertex link.
/// A single cycle of at least three distinct arcs proves connectivity, exactly
/// one face in each direction per radial edge, and no duplicate indexed face.
fn source_link_is_cycle<const N: usize>(
    mesh: &Mesh,
    triangles: &[usize],
    vertex: u32,
) -> bool {
    let mut arcs = [(0, 0); N];
    let arcs = &mut arcs[..triangles.len()];
    for (arc, &face) in arcs.iter_mut().zip(triangles) {
        let [a, b, c] = mesh.triangles()[face];
        let (from, to) = if a == vertex {
            (b, c)
        } else if b == vertex {
            (c, a)
        } else {
            (a, b)
        };
        if from == to || from == vertex || to == vertex {
            return false;
        }
        *arc = (from, to);
    }
    // Matching the first outgoing arc is intentional. A duplicated start
    // makes the second occurrence unreachable in a complete traversal.
    let mut visited = 1_u64;
    let mut tip = arcs[0].1;
    for _ in 1..arcs.len() {
        let Some(next) = arcs.iter().position(|&(from, _)| from == tip) else {
            return false;
        };
        let bit = 1_u64 << next;
        if visited & bit != 0 {
            return false;
        }
        visited |= bit;
        tip = arcs[next].1;
    }
    tip == arcs[0].0
}

fn serial_source_fans(mesh: &Mesh, incident: &[Vec<usize>]) -> (Vec<bool>, bool) {
    let mut closed = mesh.triangle_materials().is_none();
    let fan = incident
        .iter()
        .enumerate()
        .map(|(vertex, row)| {
            let cycle = match row.len() {
                0 => true,
                3..=8 => source_link_is_cycle::<8>(mesh, row, vertex as u32),
                9..=64 => source_link_is_cycle::<64>(mesh, row, vertex as u32),
                _ => false,
            };
            closed &= cycle;
            // A cycle has exactly two adjacent faces per face. The original
            // work stack stays inline, unless its visited array can spill.
            if cycle && row.len() <= 16 {
                false
            } else {
                fan_is_disconnected(mesh, row, vertex)
            }
        })
        .collect();
    (fan, closed)
}

fn closed_source_edges(mesh: &Mesh, incident: &[Vec<usize>]) -> Vec<(u32, u32)> {
    // A closed oriented surface has three half-edges per face, two per edge.
    let mut edges = Vec::with_capacity(mesh.triangle_count() * 3 / 2);
    for (vertex, row) in incident.iter().enumerate() {
        let low = vertex as u32;
        let start = edges.len();
        for &face in row {
            let [a, b, c] = mesh.triangles()[face];
            let high = if a == low { b } else if b == low { c } else { a };
            if low < high {
                edges.push((low, high));
            }
        }
        edges[start..].sort_unstable();
    }
    debug_assert_eq!(edges.len(), mesh.triangle_count() * 3 / 2);
    edges
}

/// Both area predicates accept finite source corners far from collinearity.
/// With S = |u|² + |v|², the longest squared edge is at most 2S. The
/// guard below gives squared relative area above 2^-24, far from the
/// 1e-12 cutoff even after corner permutation and scale normalization.
/// Uncertain cases use both original tests in full.
#[inline]
fn well_shaped_source_face(a: DVec3, b: DVec3, c: DVec3) -> bool {
    let u = b - a;
    let v = c - a;
    let scale = u.length_squared() + v.length_squared();
    u.cross(v).length_squared() > scale * scale / 4_194_304.0
}

impl TopologyScan {
    fn new(mesh: &Mesh, coincident_seam: &[bool]) -> Self {
        Self::new_with_fans(mesh, coincident_seam, None)
    }

    fn new_with_fans(
        mesh: &Mesh,
        coincident_seam: &[bool],
        closed: Option<&[Vec<usize>]>,
    ) -> Self {
        let mut report = TopologyReport {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            ..TopologyReport::default()
        };
        let mut has_self_edge = false;
        // These identities are packed u32 endpoint pairs. Reuse the same
        // randomized integer-key map as the public structural validator;
        // sorted source edges below keep collapse order independent of hashing.
        let mut map = crate::fast_hash::u64_map_with_capacity::<InitialEdge>(
            mesh.triangle_count().saturating_mul(2),
        );
        // With globally unique positions, equal geometric facets necessarily
        // have the same indexed vertex set. The indexed map below already
        // detects those duplicates, so skip the much larger coordinate-key
        // map on ordinary welded surfaces.
        let mut first_geometric_facet = coincident_seam
            .iter()
            .any(|&seam| seam)
            .then(|| HashMap::<[[u32; 3]; 3], [u32; 3]>::with_capacity(mesh.triangle_count()));
        // Retain the original reservations and their lifetimes. A welded
        // cycle certificate avoids filling or sorting either map.
        let closed = closed.filter(|_| first_geometric_facet.is_none());
        let mut indexed_facet_counts =
            HashMap::<[u32; 3], usize>::with_capacity(mesh.triangle_count());
        let mut duplicate_facet = vec![false; mesh.vertex_count()];
        let mut degenerate = vec![false; mesh.vertex_count()];
        for (triangle_index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            // Public report arithmetic is deliberately distinct from the
            // simplifier's constraint predicate. Preserve both contracts.
            report.signed_volume += crate::topology::triangle_volume_term(mesh, a, b, c);
            let pa = dposition(mesh, a);
            let pb = dposition(mesh, b);
            let pc = dposition(mesh, c);
            if closed.is_some() && well_shaped_source_face(pa, pb, pc) {
                continue;
            }
            report.degenerate_triangles +=
                usize::from(crate::topology::triangle_is_degenerate(mesh, [a, b, c]));
            if a == b || b == c || c == a || triangle_is_degenerate([pa, pb, pc]) {
                for vertex in distinct_indices([a, b, c]) {
                    degenerate[vertex as usize] = true;
                }
            }
            if closed.is_some() {
                continue;
            }
            let indices = [a, b, c];
            let count = indexed_facet_counts.entry(face_key(indices)).or_default();
            if *count != 0 {
                for vertex in distinct_indices(indices) {
                    duplicate_facet[vertex as usize] = true;
                }
            }
            *count += 1;
            if let Some(first_geometric_facet) = &mut first_geometric_facet {
                let geometric_key = geometric_face_key(mesh, indices);
                if let Some(previous) = first_geometric_facet.get(&geometric_key) {
                    for vertex in distinct_indices(*previous).chain(distinct_indices(indices)) {
                        duplicate_facet[vertex as usize] = true;
                    }
                } else {
                    first_geometric_facet.insert(geometric_key, indices);
                }
            }
            for (from, to) in [(a, b), (b, c), (c, a)] {
                if from == to {
                    has_self_edge = true;
                    continue;
                }
                let key = edge_key(from, to);
                let entry = map.entry(key).or_default();
                entry.count += 1;
                entry.direction_balance += if from < to { 1_i64 } else { -1_i64 };
                if let Some(materials) = mesh.triangle_materials() {
                    let material = materials[triangle_index];
                    if entry.first_material.is_some_and(|first| first != material) {
                        entry.material_seam = true;
                    } else {
                        entry.first_material = Some(material);
                    }
                }
            }
        }
        let edges = if let Some(incident) = closed {
            closed_source_edges(mesh, incident)
        } else {
            let mut edges = map
                .keys()
                .map(|&key| edge_from_key(key))
                .collect::<Vec<_>>();
            edges.sort_unstable();
            edges
        };
        let mut boundary = vec![false; mesh.vertex_count()];
        let mut non_manifold = duplicate_facet;
        let mut orientation_conflict = vec![false; mesh.vertex_count()];
        let mut material_seam = vec![false; mesh.vertex_count()];
        let duplicate_index_edges = indexed_facet_counts
            .into_iter()
            .filter(|(_, count)| *count > 1)
            .flat_map(|(facet, _)| directed_edges(facet).map(|(a, b)| edge_key(a, b)))
            .collect::<HashSet<_>>();
        for (&key, edge) in &map {
            match edge.count {
                1 => report.boundary_edges += 1,
                2 if edge.direction_balance != 0 => report.orientation_conflicts += 1,
                2 => {}
                _ => report.non_manifold_edges += 1,
            }
            let (low, high) = edge_from_key(key);
            if edge.count == 1 {
                boundary[low as usize] = true;
                boundary[high as usize] = true;
            } else if duplicate_index_edges.contains(&key) || edge.count > 2 {
                non_manifold[low as usize] = true;
                non_manifold[high as usize] = true;
            } else if edge.count == 2 && edge.direction_balance != 0 {
                orientation_conflict[low as usize] = true;
                orientation_conflict[high as usize] = true;
            }
            if edge.material_seam {
                material_seam[low as usize] = true;
                material_seam[high as usize] = true;
            }
        }
        drop(map);
        Self {
            report,
            has_self_edge,
            edges,
            boundary,
            non_manifold,
            orientation_conflict,
            material_seam,
            degenerate,
        }
    }
}

/// One directed source edge for [`TopologyScan::new_sorted`]: its unordered
/// key ([`SELF_EDGE`] for a repeated endpoint), the triangle's material and
/// whether it runs from the lower to the higher endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeUse {
    key: u64,
    material: u32,
    forward: bool,
}

/// Not an [`edge_key`]: a key of two distinct endpoints has a high word below
/// `u32::MAX`.
const SELF_EDGE: u64 = u64::MAX;

impl TopologyScan {
    /// [`Self::new`] for large inputs: the per-facet terms in parallel, then
    /// sorted facet keys and sorted directed edges grouped into runs instead
    /// of hash maps. Every output is a count, a flag OR, an in-order sum of
    /// the same per-facet terms or the sorted edge list, so it equals
    /// [`Self::new`] exactly (`scan_sorted_matches_hashed`).
    fn new_sorted(mesh: &Mesh, coincident_seam: &[bool]) -> Self {
        let triangles = mesh.triangles();
        let mut report = TopologyReport {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            ..TopologyReport::default()
        };
        // Per facet: the public report's degenerate flag and volume term and
        // the simplifier's degeneracy predicate, each as in `new`.
        let terms = map_indices(triangles.len(), |index| {
            let [a, b, c] = triangles[index];
            let public_degenerate = crate::topology::triangle_is_degenerate(mesh, [a, b, c]);
            let volume = crate::topology::triangle_volume_term(mesh, a, b, c);
            let degenerate = a == b
                || b == c
                || c == a
                || triangle_is_degenerate([
                    dposition(mesh, a),
                    dposition(mesh, b),
                    dposition(mesh, c),
                ]);
            (volume, public_degenerate, degenerate)
        });
        let mut degenerate = vec![false; mesh.vertex_count()];
        let mut has_self_edge = false;
        for (&indices, &(volume, public_degenerate, simplifier_degenerate)) in
            triangles.iter().zip(&terms)
        {
            report.degenerate_triangles += usize::from(public_degenerate);
            report.signed_volume += volume;
            if simplifier_degenerate {
                for vertex in distinct_indices(indices) {
                    degenerate[vertex as usize] = true;
                }
            }
            let [a, b, c] = indices;
            has_self_edge |= a == b || b == c || c == a;
        }
        drop(terms);

        let mut duplicate_facet = vec![false; mesh.vertex_count()];
        // With globally unique positions, equal geometric facets necessarily
        // have the same indexed vertex set (see `new`).
        if coincident_seam.iter().any(|&seam| seam) {
            let mut first_geometric_facet =
                HashMap::<[[u32; 3]; 3], [u32; 3]>::with_capacity(triangles.len());
            for &indices in triangles {
                let geometric_key = geometric_face_key(mesh, indices);
                if let Some(previous) = first_geometric_facet.get(&geometric_key) {
                    for vertex in distinct_indices(*previous).chain(distinct_indices(indices)) {
                        duplicate_facet[vertex as usize] = true;
                    }
                } else {
                    first_geometric_facet.insert(geometric_key, indices);
                }
            }
        }
        let mut facets = map_indices(triangles.len(), |index| face_key(triangles[index]));
        sort_parallel(&mut facets);
        let mut duplicate_index_edges = HashSet::new();
        for run in facets.chunk_by(|left, right| left == right) {
            if run.len() > 1 {
                for vertex in distinct_indices(run[0]) {
                    duplicate_facet[vertex as usize] = true;
                }
                duplicate_index_edges.extend(directed_edges(run[0]).map(|(a, b)| edge_key(a, b)));
            }
        }
        drop(facets);

        let materials = mesh.triangle_materials();
        let mut uses = map_indices(triangles.len(), |index| {
            let material = materials.map_or(0, |materials| materials[index]);
            directed_edges(triangles[index]).map(|(from, to)| EdgeUse {
                key: if from == to {
                    SELF_EDGE
                } else {
                    edge_key(from, to)
                },
                material,
                forward: from < to,
            })
        });
        let uses = uses.as_flattened_mut();
        sort_parallel(uses);
        let mut edges = Vec::new();
        let mut boundary = vec![false; mesh.vertex_count()];
        let mut non_manifold = duplicate_facet;
        let mut orientation_conflict = vec![false; mesh.vertex_count()];
        let mut material_seam = vec![false; mesh.vertex_count()];
        for run in uses.chunk_by(|left, right| left.key == right.key) {
            let key = run[0].key;
            if key == SELF_EDGE {
                break;
            }
            let count = run.len();
            let direction_balance = run
                .iter()
                .map(|edge_use| if edge_use.forward { 1_i64 } else { -1_i64 })
                .sum::<i64>();
            match count {
                1 => report.boundary_edges += 1,
                2 if direction_balance != 0 => report.orientation_conflicts += 1,
                2 => {}
                _ => report.non_manifold_edges += 1,
            }
            let (low, high) = edge_from_key(key);
            edges.push((low, high));
            if count == 1 {
                boundary[low as usize] = true;
                boundary[high as usize] = true;
            } else if count > 2 || duplicate_index_edges.contains(&key) {
                non_manifold[low as usize] = true;
                non_manifold[high as usize] = true;
            } else if count == 2 && direction_balance != 0 {
                orientation_conflict[low as usize] = true;
                orientation_conflict[high as usize] = true;
            }
            if materials.is_some()
                && run
                    .iter()
                    .any(|edge_use| edge_use.material != run[0].material)
            {
                material_seam[low as usize] = true;
                material_seam[high as usize] = true;
            }
        }
        Self {
            report,
            has_self_edge,
            edges,
            boundary,
            non_manifold,
            orientation_conflict,
            material_seam,
            degenerate,
        }
    }
}

/// [`coincident_vertex_seams`] by sorting (position key, vertex) pairs.
fn coincident_vertex_seams_sorted(mesh: &Mesh) -> Vec<bool> {
    let positions = mesh.vertices();
    let mut keyed = map_indices(positions.len(), |index| {
        (
            positions[index].map(|value| if value == 0.0 { 0 } else { value.to_bits() }),
            index as u32,
        )
    });
    sort_parallel(&mut keyed);
    let mut seams = vec![false; positions.len()];
    for run in keyed.chunk_by(|left, right| left.0 == right.0) {
        if run.len() > 1 {
            for &(_, vertex) in run {
                seams[vertex as usize] = true;
            }
        }
    }
    seams
}

/// `values.sort_unstable_by_key(key)`, in parallel where threads exist (the
/// same result when no two values share a key).
fn sort_parallel_by_key<T: Send, K: Ord>(values: &mut [T], key: impl Fn(&T) -> K + Sync) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        values.par_sort_unstable_by_key(key);
        return;
    }
    #[allow(unreachable_code)]
    values.sort_unstable_by_key(key);
}

/// `values.sort_unstable()`, in parallel where threads exist. The order is
/// total over the whole value, so the result is the same.
fn sort_parallel<T: Ord + Send>(values: &mut [T]) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        values.par_sort_unstable();
        return;
    }
    #[allow(unreachable_code)]
    values.sort_unstable();
}

impl InitialTopology {
    fn locked(&self, options: MeshSimplifyOptions) -> Vec<bool> {
        (0..self.boundary.len())
            .map(|index| {
                self.degenerate[index]
                    || (options.boundary == SimplifyBoundaryPolicy::Preserve
                        && self.boundary[index])
                    || (options.non_manifold == SimplifyNonManifoldPolicy::Preserve
                        && self.non_manifold[index])
                    || (options.orientation_conflicts
                        == SimplifyOrientationConflictPolicy::Preserve
                        && self.orientation_conflict[index])
                    || (options.material_seams == SimplifySeamPolicy::Preserve
                        && self.material_seam[index])
                    || (options.coincident_index_seams == SimplifySeamPolicy::Preserve
                        && self.coincident_seam[index])
            })
            .collect()
    }

    fn summary(&self) -> SimplifyConstraintSummary {
        SimplifyConstraintSummary {
            boundary_vertices: count_true(&self.boundary),
            non_manifold_vertices: count_true(&self.non_manifold),
            orientation_conflict_vertices: count_true(&self.orientation_conflict),
            material_seam_vertices: count_true(&self.material_seam),
            coincident_index_seam_vertices: count_true(&self.coincident_seam),
            degenerate_facet_vertices: count_true(&self.degenerate),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ConstraintLoci {
    boundary: bool,
    non_manifold: bool,
    orientation_conflict: bool,
}

impl ConstraintLoci {
    fn union(self, other: Self) -> Self {
        Self {
            boundary: self.boundary || other.boundary,
            non_manifold: self.non_manifold || other.non_manifold,
            orientation_conflict: self.orientation_conflict || other.orientation_conflict,
        }
    }

    fn with_edge_class(mut self, class: ActiveEdgeClass) -> Self {
        match class {
            ActiveEdgeClass::Boundary => self.boundary = true,
            ActiveEdgeClass::NonManifold => self.non_manifold = true,
            ActiveEdgeClass::OrientationConflict => self.orientation_conflict = true,
            ActiveEdgeClass::Interior => {}
        }
        self
    }
}

struct LiveConstraintLoci {
    by_vertex: Vec<ConstraintLoci>,
}

impl LiveConstraintLoci {
    fn from_initial(initial: &InitialTopology) -> Self {
        Self {
            by_vertex: (0..initial.boundary.len())
                .map(|index| ConstraintLoci {
                    boundary: initial.boundary[index],
                    non_manifold: initial.non_manifold[index],
                    orientation_conflict: initial.orientation_conflict[index],
                })
                .collect(),
        }
    }

    fn endpoints(&self, low: u32, high: u32) -> ConstraintLoci {
        self.by_vertex[low as usize].union(self.by_vertex[high as usize])
    }

    fn merge(&mut self, low: u32, high: u32, affected: ConstraintLoci) {
        self.by_vertex[low as usize] = self.by_vertex[low as usize]
            .union(self.by_vertex[high as usize])
            .union(affected);
        self.by_vertex[high as usize] = ConstraintLoci::default();
    }
}

fn count_true(values: &[bool]) -> usize {
    values.iter().filter(|&&value| value).count()
}

fn disconnected_fan_vertices(mesh: &Mesh, incident: &[Vec<usize>]) -> Vec<bool> {
    (0..mesh.vertex_count())
        .map(|vertex| fan_is_disconnected(mesh, &incident[vertex], vertex))
        .collect()
}

/// [`disconnected_fan_vertices`], per vertex in parallel where `parallel`
/// holds (each entry depends only on that vertex's incidence).
fn disconnected_fan_vertices_with(
    mesh: &Mesh,
    incident: &[Vec<usize>],
    parallel: bool,
) -> Vec<bool> {
    if parallel {
        map_indices(mesh.vertex_count(), |vertex| {
            fan_is_disconnected(mesh, &incident[vertex], vertex)
        })
    } else {
        disconnected_fan_vertices(mesh, incident)
    }
}

/// Whether `vertex`'s incident `triangles` (two or more) fall into more than
/// one edge-connected fan.
fn fan_is_disconnected(mesh: &Mesh, triangles: &[usize], vertex: usize) -> bool {
    if triangles.len() <= 1 {
        return false;
    }
    let mut reached = SmallVec::<[bool; 16]>::new();
    reached.resize(triangles.len(), false);
    let mut stack = SmallVec::<[usize; 16]>::new();
    stack.push(0);
    let mut reached_count = 0;
    while let Some(local_triangle) = stack.pop() {
        if reached[local_triangle] {
            continue;
        }
        reached[local_triangle] = true;
        reached_count += 1;
        let triangle = triangles[local_triangle];
        let indices = mesh.triangles()[triangle];
        for other in distinct_indices(indices) {
            if other as usize == vertex {
                continue;
            }
            for (neighbor_index, &neighbor) in triangles.iter().enumerate() {
                if !reached[neighbor_index] && mesh.triangles()[neighbor].contains(&other) {
                    stack.push(neighbor_index);
                }
            }
        }
    }
    reached_count != triangles.len()
}

fn coincident_vertex_seams(mesh: &Mesh) -> Vec<bool> {
    let mut groups = HashMap::<[u32; 3], Vec<usize>>::with_capacity(mesh.vertex_count());
    for (index, &position) in mesh.vertices().iter().enumerate() {
        let key = position.map(|value| if value == 0.0 { 0 } else { value.to_bits() });
        groups.entry(key).or_default().push(index);
    }
    let mut seams = vec![false; mesh.vertex_count()];
    for group in groups.values().filter(|group| group.len() > 1) {
        for &vertex in group {
            seams[vertex] = true;
        }
    }
    seams
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveEdgeClass {
    Boundary,
    Interior,
    NonManifold,
    OrientationConflict,
}

#[derive(Clone, Debug)]
struct ActiveEdge {
    triangles: SmallVec<[usize; 2]>,
    class: ActiveEdgeClass,
    material_seam: bool,
}

fn active_edge(
    low: u32,
    high: u32,
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
    materials: Option<&[u32]>,
) -> Option<ActiveEdge> {
    let (smaller, larger) =
        if vertex_triangles[low as usize].len() <= vertex_triangles[high as usize].len() {
            (
                &vertex_triangles[low as usize],
                &vertex_triangles[high as usize],
            )
        } else {
            (
                &vertex_triangles[high as usize],
                &vertex_triangles[low as usize],
            )
        };
    let mut incident = SmallVec::<[usize; 2]>::new();
    let mut direction_balance = 0_i64;
    let mut first_material = None;
    let mut material_seam = false;
    for &triangle_index in smaller {
        if larger.binary_search(&triangle_index).is_err() || !triangles[triangle_index].active {
            continue;
        }
        let triangle = triangles[triangle_index].indices;
        let mut uses_edge = false;
        for (from, to) in directed_edges(triangle) {
            if edge_key(from, to) == edge_key(low, high) {
                direction_balance += if from < to { 1_i64 } else { -1_i64 };
                uses_edge = true;
            }
        }
        if uses_edge {
            incident.push(triangle_index);
            if let Some(materials) = materials {
                let material = materials[triangles[triangle_index].source as usize];
                if first_material.is_some_and(|first| first != material) {
                    material_seam = true;
                } else {
                    first_material = Some(material);
                }
            }
        }
    }
    if incident.is_empty() {
        return None;
    }
    let duplicate_facets = incident.len() == 2
        && face_key(triangles[incident[0]].indices) == face_key(triangles[incident[1]].indices);
    let class = match incident.len() {
        1 => ActiveEdgeClass::Boundary,
        2 if duplicate_facets => ActiveEdgeClass::NonManifold,
        2 if direction_balance != 0 => ActiveEdgeClass::OrientationConflict,
        2 => ActiveEdgeClass::Interior,
        _ => ActiveEdgeClass::NonManifold,
    };
    Some(ActiveEdge {
        triangles: incident,
        class,
        material_seam,
    })
}

#[derive(Clone, Debug)]
struct Candidate {
    low: u32,
    high: u32,
    low_version: u32,
    high_version: u32,
    // Queue priority, not necessarily the freshly resolved placement's error.
    cost: f64,
    edge_length_squared: f64,
}

impl Candidate {
    fn is_current_with_stamps(
        &self,
        vertices: &[VertexState],
        stamped_parents: Option<&[usize]>,
    ) -> bool {
        // A source vertex is active at version zero until its first change.
        // On the stamped path an accepted contraction records that first
        // change for both its kept and its retired endpoint.
        if self.low_version | self.high_version == 0
            && let Some(parents) = stamped_parents
        {
            let endpoints = parents[self.low as usize] | parents[self.high as usize];
            return (endpoints as u64) >> 32 == 0;
        }
        self.is_current(vertices)
    }

    fn is_current(&self, vertices: &[VertexState]) -> bool {
        vertices[self.low as usize].active
            && vertices[self.high as usize].active
            && vertices[self.low as usize].version == self.low_version
            && vertices[self.high as usize].version == self.high_version
    }

    fn resolve(
        self,
        vertices: &[VertexState],
        placement: SimplifyPlacement,
    ) -> Option<ResolvedCandidate> {
        let quadric = vertices[self.low as usize].quadric + vertices[self.high as usize].quadric;
        let start = vertices[self.low as usize].position;
        let end = vertices[self.high as usize].position;
        let (position, edge_parameter, cost) = best_position(quadric, start, end, placement)?;
        Some(ResolvedCandidate {
            low: self.low,
            high: self.high,
            position,
            edge_parameter,
            cost,
        })
    }
}

#[derive(Clone, Debug)]
struct ResolvedCandidate {
    low: u32,
    high: u32,
    position: DVec3,
    edge_parameter: f64,
    cost: f64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.low == other.low
            && self.high == other.high
            && self.low_version == other.low_version
            && self.high_version == other.high_version
            && self.cost.to_bits() == other.cost.to_bits()
            && self.edge_length_squared.to_bits() == other.edge_length_squared.to_bits()
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        #[cfg(test)]
        queue_census::comparison();
        other
            .cost
            .total_cmp(&self.cost)
            // Avoid growing a long, high-valence fan in zero-error planar
            // regions just because its first source ID is smallest.
            .then_with(|| {
                other
                    .edge_length_squared
                    .total_cmp(&self.edge_length_squared)
            })
            .then_with(|| other.low.cmp(&self.low))
            .then_with(|| other.high.cmp(&self.high))
            .then_with(|| other.low_version.cmp(&self.low_version))
            .then_with(|| other.high_version.cmp(&self.high_version))
    }
}

/// A sampled refill usually drains before another demotion. Keep its
/// promoted entries sorted and cache the largest later push separately.
/// The spent CPU scores journal the original order for the exceptional
/// case where a demotion will need to sample the exact old heap layout.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[derive(Clone, Debug, Default)]
struct RefillRun {
    seed: Vec<f64>,
    /// Journal entries 0..original are the refill, original..used the pushes.
    /// An empty journal means the hot tier is an ordinary heap.
    original: usize,
    used: usize,
    /// The sorted prefix is data[..remaining], later pushes the suffix.
    remaining: usize,
    /// Absolute index of a maximum of the suffix, if any.
    dynamic: Option<usize>,
}

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
impl RefillRun {
    // No arithmetic on the records. This preserves NaN payloads, signed
    // zeros and all bits of both IDs and both versions.
    fn encode(candidate: &Candidate, before: usize) -> [f64; 5] {
        let pair = |a: u32, b: u32| f64::from_bits(u64::from(a) | (u64::from(b) << 32));
        [
            candidate.cost,
            candidate.edge_length_squared,
            pair(candidate.low, candidate.high),
            pair(candidate.low_version, candidate.high_version),
            f64::from_bits(before as u64),
        ]
    }

    fn decode([cost, edge_length_squared, ids, versions, before]: [f64; 5]) -> (Candidate, usize) {
        let candidate = Candidate {
            cost,
            edge_length_squared,
            low: ids.to_bits() as u32,
            high: (ids.to_bits() >> 32) as u32,
            low_version: versions.to_bits() as u32,
            high_version: (versions.to_bits() >> 32) as u32,
        };
        (candidate, before.to_bits() as usize)
    }

    // Ascending words put the largest candidate last, including negative
    // values, signed zeros and NaNs under the descending total_cmp on cost.
    fn cost_word(candidate: &Candidate) -> u64 {
        let bits = candidate.cost.to_bits();
        if bits >> 63 == 0 { bits ^ i64::MAX as u64 } else { bits }
    }

    /// Two stable byte passes over adaptive cost prefixes. The tail of
    /// the score buffer is free until the first later push. Read through
    /// the journal so the sorted entries can go straight back to data.
    fn sort_prefix(
        data: &mut [Candidate],
        records: &[[f64; 5]],
        scratch: &mut [f64],
        least: u64,
        most: u64,
    ) {
        if least == most || data.len() > u32::MAX as usize || scratch.len() / 2 < data.len() {
            data.sort_unstable();
            return;
        }
        let (order, tail) = scratch.split_at_mut(data.len());
        let temporary = &mut tail[..data.len()];
        let shift = 48_u32.saturating_sub((most - least).leading_zeros());
        let mut first = [0_usize; 256];
        let mut second = [0_usize; 256];
        for (index, (value, slot)) in data.iter().zip(&mut *order).enumerate() {
            let prefix = (Self::cost_word(value) - least) >> shift;
            *slot = f64::from_bits((prefix << 32) | index as u64);
            first[(prefix & 255) as usize] += 1;
            second[(prefix >> 8) as usize] += 1;
        }
        for counts in [&mut first, &mut second] {
            let mut next = 0;
            for count in counts {
                let size = *count;
                *count = next;
                next += size;
            }
        }
        for &word in &*order {
            let to = &mut first[((word.to_bits() >> 32) & 255) as usize];
            temporary[*to] = word;
            *to += 1;
        }
        for &word in &*temporary {
            let to = &mut second[(word.to_bits() >> 40) as usize];
            order[*to] = word;
            *to += 1;
        }
        let mut rest = data;
        for tied in order.chunk_by(|a, b| a.to_bits() >> 32 == b.to_bits() >> 32) {
            let (chunk, tail) = rest.split_at_mut(tied.len());
            for (value, word) in chunk.iter_mut().zip(tied) {
                *value = Self::decode(records[word.to_bits() as u32 as usize]).0;
            }
            if chunk.len() > 1 {
                chunk.sort_unstable();
            }
            rest = tail;
        }
    }

    fn begin(&mut self, data: &mut [Candidate]) -> bool {
        if data.len() < 2048 {
            return false;
        }
        let Some((records, scratch)) = self.seed.as_chunks_mut::<5>().0.split_at_mut_checked(data.len())
        else {
            return false;
        };
        let mut least = u64::MAX;
        let mut most = u64::MIN;
        for (slot, candidate) in records.iter_mut().zip(&*data) {
            let word = Self::cost_word(candidate);
            least = least.min(word);
            most = most.max(word);
            *slot = Self::encode(candidate, 0);
        }
        Self::sort_prefix(data, records, scratch.as_flattened_mut(), least, most);
        self.original = data.len();
        self.used = data.len();
        self.remaining = data.len();
        true
    }

    fn reset(&mut self) {
        self.original = 0;
        self.used = 0;
        self.remaining = 0;
        self.dynamic = None;
    }

    fn record_push(&mut self, data: &[Candidate], candidate: &Candidate) -> bool {
        // Bound the scan when a later push wins. Exhausting either bound
        // simply switches this refill back to the four-ary heap.
        if data.len() - self.remaining >= 512 {
            return false;
        }
        let Some(slot) = self.seed.as_chunks_mut::<5>().0.get_mut(self.used) else {
            return false;
        };
        *slot = Self::encode(candidate, data.len());
        self.used += 1;
        if self.dynamic.is_none_or(|best| *candidate > data[best]) {
            self.dynamic = Some(data.len());
        }
        true
    }

    fn top(&self, data: &[Candidate]) -> usize {
        if let Some(index) = self.dynamic {
            if self.remaining == 0 || data[index] > data[self.remaining - 1] {
                return index;
            }
        }
        // Also returns the ordinary heap root when no journal is active.
        self.remaining.saturating_sub(1)
    }

    fn pop(&mut self, data: &mut Vec<Candidate>) -> Candidate {
        let index = self.top(data);
        let top = data.swap_remove(index);
        if data.is_empty() {
            self.reset();
        } else if index < self.remaining {
            // A suffix entry, if present, moved to the new prefix boundary.
            self.remaining -= 1;
            if self.dynamic == Some(data.len()) {
                self.dynamic = Some(index);
            }
        } else {
            self.dynamic = (self.remaining..data.len()).max_by(|&a, &b| data[a].cmp(&data[b]));
        }
        top
    }
}

/// The lazy candidate queue: a four-ary max-heap under [`Candidate`]'s
/// order, plus (for the collapse loop) the initial candidates as one sorted
/// run. That order is total, and candidates comparing equal are identical
/// in every field, so every max-heap of the same pushes pops the same
/// sequence as `std::collections::BinaryHeap`, and so does taking the larger
/// of the heap top and the run's largest remaining entry. The four-ary
/// layout halves the depth of the large queues' cache-missing sift paths;
/// the sorted run keeps the initial edges (most of which are never popped)
/// out of the heap, so the heap holds only the loop's refreshed candidates
/// and the run pops sequentially.
#[derive(Clone, Debug)]
struct CandidateQueue {
    /// The hot tier, normally a four-ary max-heap. Every entry is above
    /// `threshold` (when one is set).
    data: Vec<Candidate>,
    /// The cold tier, unordered: every entry is at most `threshold`. Pops
    /// take from the hot tier and the run while their best entry is at least
    /// `threshold`, so it is the maximum of all three; otherwise the cold
    /// tier's largest entries move up first.
    cold: Vec<Candidate>,
    threshold: Option<Candidate>,
    /// The hot tier's size limit before its smaller half moves cold.
    hot_limit: usize,
    hot_cap: usize,
    /// Initial candidates in ascending order (the largest is last). While
    /// `collecting`, pushes append here unsorted; [`Self::seal_initial`] sorts.
    initial: Vec<Candidate>,
    collecting: bool,
    /// When set, even the last held entry strictly outranks the settled
    /// queue. No queue entries are consumed while this proof holds.
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    held_floor: Option<Candidate>,
    // Last field so the scores are released after the queue as before.
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    run: RefillRun,
}

impl CandidateQueue {
    const ARITY: usize = 4;
    /// Hot-tier entries (32 bytes each) kept before demoting half of them.
    const HOT_LIMIT: usize = 1 << 16;

    #[cfg(test)]
    fn new() -> Self {
        Self::with_hot_limit(Self::HOT_LIMIT, 0, false)
    }

    fn with_hot_limit(hot_limit: usize, capacity: usize, collecting: bool) -> Self {
        Self {
            data: Vec::new(),
            cold: Vec::new(),
            threshold: None,
            hot_limit,
            hot_cap: hot_limit,
            initial: Vec::with_capacity(capacity),
            collecting,
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            held_floor: None,
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            run: RefillRun::default(),
        }
    }

    /// A queue whose pushes are collected as the initial run until
    /// [`Self::seal_initial`].
    fn collecting_initial(capacity: usize) -> Self {
        Self::with_hot_limit(Self::HOT_LIMIT, capacity, true)
    }

    /// Two stable byte passes sort a monotone prefix of the queue cost.
    /// The columns of the consumed edge list are the two work arrays. Each
    /// word holds a 16-bit prefix and the 16-bit original candidate number.
    /// Resolve every equal prefix with the full comparison before moving
    /// candidates. This includes signed zeros, NaNs and equal-cost planes.
    fn seal_short_run(&mut self, source_edges: &mut [(u32, u32)]) {
        fn cost_word(value: &Candidate) -> u32 {
            let high = (value.cost.to_bits() >> 32) as u32;
            // Descending total_cmp on cost is ascending candidate order.
            if high >> 31 == 0 { high ^ 0x7fff_ffff } else { high }
        }
        fn ordinal(word: u32) -> usize {
            (word & 0xffff) as usize
        }
        let values = &mut self.initial;
        debug_assert!(values.len() <= u16::MAX as usize);
        let mut least = u32::MAX;
        let mut most = u32::MIN;
        for value in &*values {
            let key = cost_word(value);
            least = least.min(key);
            most = most.max(key);
        }
        if most <= least {
            self.seal_initial(false);
            return;
        }
        let shift = 16_u32.saturating_sub((most - least).leading_zeros());
        let order = &mut source_edges[..values.len()];
        let mut first = [0_u32; 256];
        let mut second = [0_u32; 256];
        for (index, (slot, value)) in order.iter_mut().zip(&*values).enumerate() {
            let prefix = (cost_word(value) - least) >> shift;
            slot.0 = (prefix << 16) | index as u32;
            first[(prefix & 255) as usize] += 1;
            second[(prefix >> 8) as usize] += 1;
        }
        for row in [&mut first, &mut second] {
            let mut next = 0;
            for count in row {
                let size = *count;
                *count = next;
                next += size;
            }
        }
        for i in 0..order.len() {
            let word = order[i].0;
            let to = &mut first[((word >> 16) & 255) as usize];
            order[*to as usize].1 = word;
            *to += 1;
        }
        for i in 0..order.len() {
            let word = order[i].1;
            let to = &mut second[(word >> 24) as usize];
            order[*to as usize].0 = word;
            *to += 1;
        }
        for tied in order.chunk_by_mut(|a, b| a.0 >> 16 == b.0 >> 16) {
            if tied.len() > 1 {
                tied.sort_unstable_by(|a, b| values[ordinal(a.0)].cmp(&values[ordinal(b.0)]));
            }
        }
        // Close each permutation cycle, marking filled destinations with
        // their own index. There is exactly one source for each slot.
        for start in 0..values.len() {
            if ordinal(order[start].0) == start {
                continue;
            }
            let saved = values[start].clone();
            let mut to = start;
            loop {
                let from = ordinal(std::mem::replace(&mut order[to].0, to as u32));
                if from == start {
                    values[to] = saved;
                    break;
                }
                values[to] = values[from].clone();
                to = from;
            }
        }
        self.collecting = false;
    }


    /// Sorts the collected initial candidates (in parallel where `parallel`
    /// holds and threads exist; the order is total, so the result is the
    /// same) and switches later pushes to the heap.
    fn seal_initial(&mut self, parallel: bool) {
        if parallel {
            sort_parallel(&mut self.initial);
        } else {
            self.initial.sort_unstable();
        }
        self.collecting = false;
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.data.len() + self.cold.len() + self.initial.len()
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.data.capacity() + self.cold.capacity() + self.initial.capacity()
    }

    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = &Candidate> {
        self.data
            .iter()
            .chain(self.cold.iter())
            .chain(self.initial.iter())
    }

    fn push(&mut self, candidate: Candidate) {
        if self.collecting {
            self.initial.push(candidate);
            return;
        }
        if self
            .threshold
            .as_ref()
            .is_some_and(|threshold| candidate <= *threshold)
        {
            self.cold.push(candidate);
            return;
        }
        // A cold push cannot beat the settled maximum. A hot push can
        // invalidate the proof, including a tie (the queue wins ties).
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        if self.held_floor.as_ref().is_some_and(|floor| candidate >= *floor) {
            self.held_floor = None;
        }
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        if self.run.original != 0 {
            if self.data.len() < self.hot_cap && self.run.record_push(&self.data, &candidate) {
                self.data.push(candidate);
                return;
            }
            self.restore_heap();
        }
        self.data.push(candidate);
        let last = self.data.len() - 1;
        self.sift_up(last);
        if self.data.len() > self.hot_cap {
            self.demote();
        }
    }

    /// An entry of `values` near the given quantile (in eighths) of a
    /// strided sample. Any choice is exact: it only decides which tier holds
    /// which entries.
    fn sample_pivot(values: &[Candidate], numerator: usize, denominator: usize) -> Candidate {
        const SAMPLES: usize = 255;
        let stride = values.len().div_ceil(SAMPLES).max(1);
        let mut sample = values.iter().step_by(stride).collect::<Vec<_>>();
        sample.sort_unstable();
        sample[(sample.len() - 1) * numerator / denominator].clone()
    }

    /// Moves the hot entries at most a sampled median to the cold tier and
    /// raises the threshold to that median: every hot entry was above the
    /// old threshold, so every cold entry stays at most the new one.
    fn demote(&mut self) {
        // Demotion can empty the hot tier. Settle at the ordinary next
        // peek, including any refill and its allocations.
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        {
            self.held_floor = None;
        }
        let pivot = Self::sample_pivot(&self.data, 1, 2);
        let mut kept = 0;
        for index in 0..self.data.len() {
            if self.data[index] <= pivot {
                self.cold.push(self.data[index].clone());
            } else {
                self.data.swap(kept, index);
                kept += 1;
            }
        }
        self.data.truncate(kept);
        self.threshold = Some(pivot);
        self.heapify();
    }

    /// Called with an empty hot tier whose best is below the threshold:
    /// moves the cold entries above a sampled upper quantile (about an
    /// eighth of them) to the hot tier and lowers the threshold to that
    /// quantile, or moves every cold entry when few remain or none is above.
    fn refill(&mut self) {
        debug_assert!(self.data.is_empty());
        if self.cold.len() > self.hot_limit / 2 {
            let pivot = Self::sample_pivot(&self.cold, 7, 8);
            let mut kept = 0;
            for index in 0..self.cold.len() {
                if self.cold[index] > pivot {
                    self.data.push(self.cold[index].clone());
                } else {
                    self.cold.swap(kept, index);
                    kept += 1;
                }
            }
            if !self.data.is_empty() {
                self.cold.truncate(kept);
                self.threshold = Some(pivot);
                self.hot_cap = self.hot_limit.max(2 * self.data.len());
                #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
                if self.run.begin(&mut self.data) {
                    return;
                }
                self.heapify();
                return;
            }
        }
        self.data.append(&mut self.cold);
        self.threshold = None;
        self.hot_cap = self.hot_limit.max(2 * self.data.len());
        self.heapify();
    }

    /// Before a demotion, restore the physical order sampled by its pivot.
    /// Between hot pushes only hot pops modify this array. The lengths just
    /// before each push and at exit give their counts. Replay cannot grow
    /// capacity, as the array already held each of these lengths in order.
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    fn restore_heap(&mut self) {
        let end = self.data.len();
        let original = self.run.original;
        let used = self.run.used;
        self.run.reset();
        self.data.clear();
        for &record in &self.run.seed.as_chunks::<5>().0[..original] {
            self.data.push(RefillRun::decode(record).0);
        }
        self.heapify();
        for i in original..used {
            let (candidate, before) = RefillRun::decode(self.run.seed.as_chunks::<5>().0[i]);
            while self.data.len() > before {
                let _ = self.pop_heap();
            }
            self.data.push(candidate);
            self.sift_up(self.data.len() - 1);
        }
        while self.data.len() > end {
            let _ = self.pop_heap();
        }
    }

    fn hot_index(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        {
            self.run.top(&self.data)
        }
        #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
        {
            0
        }
    }

    fn heapify(&mut self) {
        let len = self.data.len();
        if len < 2 {
            return;
        }
        for position in (0..=(len - 2) / Self::ARITY).rev() {
            self.sift_down(position);
        }
    }

    /// Always choose the first child that wins the complete priority
    /// comparison. Distinct, nonnegative cost bits already decide that order.
    #[inline]
    fn best_child(&self, first: usize, end: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        if let Some([a, b, c, d]) = self.data.get(first..first + Self::ARITY) {
            let a = a.cost.to_bits();
            let b = b.cost.to_bits();
            let c = c.cost.to_bits();
            let d = d.cost.to_bits();
            if (a | b | c | d) >> 63 == 0 {
                let best = a.min(b).min(c.min(d));
                let mask = u32::from(a == best)
                    | (u32::from(b == best) << 1)
                    | (u32::from(c == best) << 2)
                    | (u32::from(d == best) << 3);
                if mask.is_power_of_two() {
                    return first + mask.trailing_zeros() as usize;
                }
            }
        }

        let mut child = first;
        for other in first + 1..(first + Self::ARITY).min(end) {
            if self.data[other] > self.data[child] {
                child = other;
            }
        }
        child
    }

    fn sift_down(&mut self, mut position: usize) {
        let end = self.data.len();
        loop {
            let first = Self::ARITY * position + 1;
            if first >= end {
                break;
            }
            let child = self.best_child(first, end);
            if self.data[child] <= self.data[position] {
                break;
            }
            self.data.swap(position, child);
            position = child;
        }
    }

    /// Prefetches the vertex records that the stale checks of the next pops
    /// will read: the endpoints of the run entry `RUN_AHEAD` places below
    /// the run's top (the run pops sequentially, and most of its entries go
    /// stale before they are popped) and of the heap's top.
    fn prefetch_upcoming(&self, vertices: &[VertexState]) {
        const RUN_AHEAD: usize = 8;
        if let Some(index) = self.initial.len().checked_sub(RUN_AHEAD + 1) {
            let upcoming = &self.initial[index];
            prefetch(&vertices[upcoming.low as usize]);
            prefetch(&vertices[upcoming.high as usize]);
        }
        if let Some(top) = self.data.get(self.hot_index()) {
            prefetch(&vertices[top.low as usize]);
            prefetch(&vertices[top.high as usize]);
        }
    }

    /// Whether the maximum is the run's last entry (`true`) or the hot
    /// top (`false`), after moving cold entries up while the cold tier may
    /// hold it.
    fn settle_top(&mut self) -> bool {
        debug_assert!(!self.collecting);
        loop {
            let take_initial = match (self.data.get(self.hot_index()), self.initial.last()) {
                (Some(top), Some(run)) => run > top,
                (None, Some(_)) => true,
                _ => false,
            };
            if let Some(threshold) = &self.threshold {
                let best = if take_initial {
                    self.initial.last()
                } else {
                    self.data.get(self.hot_index())
                };
                if best.is_none_or(|best| best < threshold) {
                    // The cold tier may hold the maximum.
                    self.refill();
                    continue;
                }
            }
            return take_initial;
        }
    }

    /// The entry [`Self::pop`] would return next.
    fn peek(&mut self) -> Option<&Candidate> {
        if self.settle_top() {
            self.initial.last()
        } else {
            self.data.get(self.hot_index())
        }
    }

    fn pop(&mut self) -> Option<Candidate> {
        if self.settle_top() {
            self.initial.pop()
        } else {
            self.pop_heap()
        }
    }

    /// With a hot root, no cold candidate can win. Strict comparison
    /// assigns a tie with the sorted run to the root, as in settle_top.
    #[cfg(target_arch = "x86_64")]
    fn pop_hot(&mut self) -> Candidate {
        if self.initial.last().is_some_and(|run| *run > self.data[self.hot_index()]) {
            self.initial.pop().unwrap()
        } else {
            self.pop_heap().unwrap()
        }
    }

    fn pop_heap(&mut self) -> Option<Candidate> {
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        if self.run.original != 0 {
            return Some(self.run.pop(&mut self.data));
        }
        let mut last = self.data.pop()?;
        if !self.data.is_empty() {
            std::mem::swap(&mut last, &mut self.data[0]);
            // Floyd: move the hole to a leaf along the larger children, then
            // sift the displaced last element back up.
            let end = self.data.len();
            let mut hole = 0;
            loop {
                let first = Self::ARITY * hole + 1;
                if first >= end {
                    break;
                }
                // The next level's group is one of these children's
                // groups; fetch all four while this level compares.
                let grandchildren = Self::ARITY * first + 1;
                let stop = (grandchildren + Self::ARITY * Self::ARITY).min(end);
                let mut next = grandchildren;
                while next < stop {
                    prefetch(&self.data[next]);
                    next += 2;
                }
                let child = self.best_child(first, end);
                self.data.swap(hole, child);
                hole = child;
            }
            self.sift_up(hole);
        }
        Some(last)
    }

    fn sift_up(&mut self, mut position: usize) {
        while position > 0 {
            let parent = (position - 1) / Self::ARITY;
            if self.data[position] <= self.data[parent] {
                break;
            }
            self.data.swap(position, parent);
            position = parent;
        }
    }
}

/// What the collapse loop would compute for a current queue entry, computed
/// ahead of time (in parallel with other entries) against the state at that
/// time, together with the entry's closed one-ring: both endpoints and every
/// vertex of their active facets, with their versions.
///
/// The speculation reads only that one-ring: the endpoints' records,
/// incidence rows and constraint loci, their active facets, and the
/// positions of those facets' vertices (with `regular_closed`, the
/// validation does not classify the endpoints' neighbouring edges). Every
/// collapse that writes any of it bumps the version of a one-ring vertex:
/// - a collapse moves only its kept endpoint and retires the other, bumping
///   both (and, outside the closed fast path, every touched vertex);
/// - it rewrites or removes only facets that contain its retired endpoint,
///   and a facet read here has all its vertices in the one-ring;
/// - it edits the rows of its two endpoints and of the third vertices of
///   its removed facets; such a third vertex's row is read here only if it
///   is an endpoint, and then the retired endpoint, a vertex of that facet,
///   is in the one-ring;
/// - it merges constraint loci of its endpoints only.
///
/// So if every recorded version is unchanged when the loop reaches the
/// entry, the entry is current and the loop's own resolution and validation
/// would read exactly the same values and return the same result. The target
/// count check is the one input outside the one-ring: the speculation records
/// how many facets the collapse would remove there, and the loop applies the
/// check with its count at that point.
struct Speculation {
    one_ring: SmallVec<[(u32, u32); 16]>,
    resolved: Option<ResolvedCandidate>,
    removes_at_overshoot_check: Option<usize>,
    result: std::result::Result<CollapsePlan, CollapseRejection>,
    refresh: RefreshScores,
}

/// For a planned collapse: the queue priority of the edge from the kept
/// endpoint to each other touched vertex after the collapse, computed the
/// way the refresh computes it (the kept endpoint at the resolved position
/// with the summed quadric; the other vertex, a one-ring vertex, unchanged).
#[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
type RefreshScores = SmallVec<[(u32, Option<f64>); 16]>;

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
type RefreshScores = SmallVec<[ScoredSpoke; 16]>;

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
struct ScoredSpoke {
    other: u32,
    version: u32,
    length_squared: f64,
    cost: f64,
}

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
impl ScoredSpoke {
    fn score(&self) -> Option<f64> {
        self.cost.is_finite().then_some(self.cost)
    }

    fn candidate(&self, kept: u32, kept_version: u32) -> Option<Candidate> {
        let cost = self.score()?;
        let (low, high, low_version, high_version) = if self.other < kept {
            (self.other, kept, self.version, kept_version)
        } else {
            (kept, self.other, kept_version, self.version)
        };
        Some(Candidate {
            low,
            high,
            low_version,
            high_version,
            cost,
            edge_length_squared: self.length_squared,
        })
    }
}


/// The queue priority of edge (`kept`, `other`) once `kept` has moved to
/// `position` with `quadric`: [`regular_candidate`]'s computation.
fn refresh_score(
    kept: u32,
    position: DVec3,
    quadric: Quadric,
    other: u32,
    vertices: &[VertexState],
    placement: SimplifyPlacement,
) -> Option<f64> {
    let other_state = &vertices[other as usize];
    if kept < other {
        queue_priority(
            quadric + other_state.quadric,
            position,
            other_state.position,
            placement,
        )
    } else {
        queue_priority(
            other_state.quadric + quadric,
            other_state.position,
            position,
            placement,
        )
    }
}

impl Speculation {
    /// Whether no vertex of the recorded one-ring changed since.
    fn holds(
        &self,
        vertices: &[VertexState],
        stamped_parents: Option<&[usize]>,
        batch_start: u32,
    ) -> bool {
        if let Some(parents) = stamped_parents {
            return self.one_ring.iter().all(|&(vertex, _)| {
                (parents[vertex as usize] as u64) >> 32 <= u64::from(batch_start)
            });
        }
        self.one_ring
            .iter()
            .all(|&(vertex, version)| vertices[vertex as usize].version == version)
    }
}

/// Queue entries popped ahead of the collapse loop, in pop order, with their
/// speculations. An entry stale when speculated stays stale: versions only
/// grow and a retired vertex never returns.
///
/// [`Self::pop`] returns the larger of the next held entry and the queue's
/// maximum. The held entries were the queue's largest when popped, and every
/// later push lands in the queue, so this is the maximum of all entries: the
/// loop takes exactly the sequence that popping the queue alone gives, stale
/// entries included.
struct Lookahead {
    enabled: bool,
    batch: usize,
    held: Vec<(Candidate, Ahead)>,
    next: usize,
}

#[cfg(test)]
thread_local! {
    /// Tests force the lookahead on, with this batch size, on any input.
    static LOOKAHEAD_BATCH: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// What a held entry's batch found out about it.
enum Ahead {
    /// Not speculated: the loop checks and validates it itself.
    Unknown,
    /// Stale when speculated, so stale for good.
    Stale,
    /// Boxed: entries move through the loop by value, and most are stale.
    Speculated(Box<Speculation>),
}

impl Lookahead {
    /// Queue entries popped per batch. Most are stale; on the large spheres a
    /// batch of 2,048 holds 350 to 400 current entries, and the loop uses
    /// 78% (Huge) to 92% (Giant) of their speculations.
    const BATCH: usize = 2048;
    /// Held entries per parallel task: a speculation takes about a
    /// microsecond, and smaller tasks spend the batch on scheduling.
    const TASK_ENTRIES: usize = 64;
    /// The held entry this many places ahead of the loop has its one-ring
    /// prefetched.
    const PREFETCH_AHEAD: usize = 2;

    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            batch: Self::BATCH,
            held: Vec::new(),
            next: 0,
        }
    }

    fn exhausted(&self) -> bool {
        self.next == self.held.len()
    }

    /// Pops the next batch of queue entries (sequentially, in order).
    fn fill(&mut self, heap: &mut CandidateQueue) {
        debug_assert!(self.exhausted());
        self.held.clear();
        self.next = 0;
        // A full batch cannot drain this hot tier before its last pop.
        // Every hot key outranks the cold threshold, so only the sorted
        // run and hot root can win. Ties still go to the hot root.
        #[cfg(target_arch = "x86_64")]
        if heap.data.len() >= self.batch {
            while self.held.len() < self.batch {
                let candidate = heap.pop_hot();
                self.held.push((candidate, Ahead::Unknown));
            }
            return;
        }
        while self.held.len() < self.batch {
            let Some(candidate) = heap.pop() else {
                break;
            };
            self.held.push((candidate, Ahead::Unknown));
        }
    }

    /// One task keeps popping in order. Completed chunks read only the
    /// unchanged mesh and write their own slots. All jobs finish before
    /// the first collapse can observe a held candidate.
    #[cfg(target_arch = "x86_64")]
    fn fill_chunks(
        slots: &mut [(Candidate, Ahead)],
        heap: &mut CandidateQueue,
        speculate: &(impl Fn(&mut (Candidate, Ahead)) + Sync),
    ) {
        use rayon::prelude::*;
        let (front, rest) = slots.split_at_mut(slots.len().min(256));
        for entry in front.iter_mut() {
            *entry = (heap.pop_hot(), Ahead::Unknown);
        }
        let mut validate = || {
            front
                .par_iter_mut()
                .with_min_len(Self::TASK_ENTRIES)
                .for_each(speculate);
        };
        if rest.is_empty() {
            validate();
        } else {
            rayon::join(|| Self::fill_chunks(rest, heap, speculate), validate);
        }
    }

    /// Speculates every held entry that is current now, in parallel. Only
    /// called while `regular_closed` holds.
    #[allow(clippy::too_many_arguments)]
    fn fill_and_speculate(
        &mut self,
        heap: &mut CandidateQueue,
        clock: &mut PhaseClock<'_>,
        stamped_parents: Option<&[usize]>,
        target: usize,
        vertices: &[VertexState],
        triangles: &[TriangleState],
        vertex_triangles: &[Vec<usize>],
        face_map: &LiveFaceMap,
        locked: &[bool],
        live_loci: &LiveConstraintLoci,
        materials: Option<&[u32]>,
        options: MeshSimplifyOptions,
    ) {
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        {
            heap.held_floor = None;
        }
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        let packed = options.placement == SimplifyPlacement::EdgeConstrained
            && !cfg!(feature = "experimental-simplify-midpoint")
            && std::is_x86_feature_detected!("avx");
        #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
        let packed = false;
        let speculate_one = |(candidate, ahead): &mut (Candidate, Ahead)| {
            if !candidate.is_current_with_stamps(vertices, stamped_parents) {
                *ahead = Ahead::Stale;
                return;
            }
            let low_row = &vertex_triangles[candidate.low as usize];
            let high_row = &vertex_triangles[candidate.high as usize];
            let mut ring = SmallVec::<[u32; 32]>::new();
            ring.push(candidate.low);
            ring.push(candidate.high);
            for &triangle in low_row.iter().chain(high_row) {
                ring.extend_from_slice(&triangles[triangle].indices);
            }
            ring.sort_unstable();
            ring.dedup();
            let one_ring = ring
                .iter()
                .map(|&vertex| {
                    let version = if stamped_parents.is_none() {
                        vertices[vertex as usize].version
                    } else {
                        0
                    };
                    (vertex, version)
                })
                .collect();
            let resolved = candidate.clone().resolve(vertices, options.placement);
            let mut trace = ValidationTrace::default();
            let result = match &resolved {
                Some(resolved) => validate_collapse::<true>(
                    resolved,
                    target,
                    None,
                    &mut trace,
                    vertices,
                    triangles,
                    vertex_triangles,
                    face_map,
                    locked,
                    live_loci,
                    true,
                    true,
                    materials,
                    options,
                ),
                None => Err(CollapseRejection::Area),
            };
            // A validation that read beyond the one-ring is left to the loop.
            if !trace.read_neighbor_rows {
                let mut refresh = RefreshScores::new();
                if let (Some(resolved), Ok(plan)) = (&resolved, &result) {
                    // The quadric the application gives the kept endpoint.
                    let quadric = vertices[resolved.low as usize].quadric
                        + vertices[resolved.high as usize].quadric;
                    if packed {
                        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
                        // SAFETY: the processor and OS both support AVX.
                        unsafe {
                            packed_spokes(resolved, quadric, &plan.touched_vertices, vertices, &mut refresh);
                        }
                    } else {
                        for &other in &plan.touched_vertices {
                            if other != resolved.low && other != resolved.high {
                                let score = refresh_score(
                                    resolved.low,
                                    resolved.position,
                                    quadric,
                                    other,
                                    vertices,
                                    options.placement,
                                );
                                #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
                                refresh.push((other, score));
                                #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
                                {
                                    let neighbor = &vertices[other as usize];
                                    let direction = if other < resolved.low {
                                        resolved.position - neighbor.position
                                    } else {
                                        neighbor.position - resolved.position
                                    };
                                    refresh.push(ScoredSpoke {
                                        other,
                                        version: neighbor.version,
                                        length_squared: direction.length_squared(),
                                        // queue_priority returns finite costs, including signed zero.
                                        cost: score.unwrap_or(f64::NAN),
                                    });
                                }
                            }
                        }
                    }
                }
                *ahead = Ahead::Speculated(Box::new(Speculation {
                    one_ring,
                    resolved,
                    removes_at_overshoot_check: trace.removes_at_overshoot_check,
                    result,
                    refresh,
                }));
            }
        };
        // Reuse only a fully consumed batch. Every prior speculation was
        // taken by pop. Enough hot keys guarantee the queue cannot refill,
        // so no queue or held-vector allocations overlap the workers.
        // Profiling retains separate timings for the two phases.
        #[cfg(target_arch = "x86_64")]
        if self.batch == Self::BATCH
            && self.held.len() == Self::BATCH
            && heap.data.len() >= Self::BATCH
            && clock.times.is_none()
        {
            debug_assert!(self.exhausted());
            self.next = 0;
            Self::fill_chunks(&mut self.held, heap, &speculate_one);
            return;
        }
        self.fill(heap);
        clock.lap(|t| &mut t.loop_pop_ms);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            use rayon::prelude::*;
            self.held
                .par_iter_mut()
                .with_min_len(Self::TASK_ENTRIES)
                .for_each(speculate_one);
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        self.held.iter_mut().for_each(speculate_one);
    }

    /// The next entry in the sequential pop order, with its speculation if
    /// it is a held one.
    fn pop(&mut self, heap: &mut CandidateQueue) -> Option<(Candidate, Ahead)> {
        if let Some((held, _)) = self.held.get(self.next)
            && heap.peek().is_none_or(|top| held > top)
        {
            let (candidate, ahead) = &mut self.held[self.next];
            self.next += 1;
            return Some((candidate.clone(), std::mem::replace(ahead, Ahead::Unknown)));
        }
        heap.pop().map(|candidate| (candidate, Ahead::Unknown))
    }

    /// In stamped mode nonterminal stale entries have no prefetch, plan
    /// or clock work. Account for them here when the entire remaining run
    /// wins. Return the last entry to the loop even when stale so that the
    /// next heap prefetch and batch transition happen at the usual cursor.
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    fn pop_stamped(
        &mut self,
        heap: &mut CandidateQueue,
        stale: &mut usize,
    ) -> Option<(Candidate, Ahead)> {
        let Some((first, _)) = self.held.get(self.next) else {
            return heap.pop().map(|candidate| (candidate, Ahead::Unknown));
        };
        let last = self.held.len() - 1;
        if heap.held_floor.is_none() {
            // This is the original peek. Do not settle earlier, since a
            // peek may refill the hot tier. Held entries are in pop order.
            let top = heap.peek();
            if top.is_some_and(|top| first <= top) {
                return heap.pop().map(|candidate| (candidate, Ahead::Unknown));
            }
            let floor = &self.held[last].0;
            if top.is_none_or(|top| floor > top) {
                heap.held_floor = Some(floor.clone());
            }
        }
        if heap.held_floor.is_some() {
            while self.next < last && matches!(&self.held[self.next].1, Ahead::Stale) {
                self.held[self.next].1 = Ahead::Unknown;
                self.next += 1;
                #[cfg(test)]
                queue_census::popped(false);
                *stale += 1;
            }
            if self.next == last {
                heap.held_floor = None;
            }
        }
        let (candidate, ahead) = &mut self.held[self.next];
        self.next += 1;
        Some((candidate.clone(), std::mem::replace(ahead, Ahead::Unknown)))
    }

    /// Look ahead by plans instead of raw slots. Most slots are stale and
    /// the loop passes them without reading the mesh. Visit each slot at
    /// most once, keeping the next two plan indices between calls.
    fn prefetch_stamped(
        &self,
        pending: &mut [usize; 2],
        parents: &[usize],
        vertices: &[VertexState],
        triangles: &[TriangleState],
        rows: &[Vec<usize>],
    ) {
        let next_plan = |from: usize| {
            (from..self.held.len())
                .find(|&i| matches!(&self.held[i].1, Ahead::Speculated(_)))
                .unwrap_or(self.held.len())
        };
        if pending[0] < self.next {
            pending[0] = next_plan(self.next);
            pending[1] = next_plan(pending[0] + 1);
        }
        let [near, middle] = *pending;
        let far = next_plan(middle + 1);
        *pending = [middle, far];

        // First request the worker-owned box, then the mesh records its
        // IDs select, then the row storage reached through those records.
        if let Some((_, Ahead::Speculated(plan))) = self.held.get(far) {
            prefetch(&plan.one_ring);
            prefetch(&plan.result);
            prefetch(&plan.refresh);
            prefetch(&plan.resolved);
        }
        if let Some((key, Ahead::Speculated(plan))) = self.held.get(middle) {
            prefetch(&vertices[key.low as usize]);
            prefetch(&vertices[key.high as usize]);
            for &(v, _) in &plan.one_ring {
                prefetch(&parents[v as usize]);
                prefetch(&rows[v as usize]);
            }
            if let Ok(edit) = &plan.result {
                for &face in edit.removed.iter().chain(edit.remapped.iter().map(|(i, _)| i)) {
                    prefetch(&triangles[face]);
                }
            }
        }
        if let Some((key, Ahead::Speculated(plan))) = self.held.get(near)
            && let Ok(edit) = &plan.result
        {
            // A closed collapse edits the two endpoint rows and the
            // opposite row of each removed triangle. A stale plan is
            // harmless here: slots and source IDs stay in range, and each
            // hint takes a fresh reference to the current row.
            prefetch_row(&rows[key.low as usize]);
            prefetch_row(&rows[key.high as usize]);
            for &face in &edit.removed {
                for v in triangles[face].indices {
                    if v != key.low && v != key.high {
                        prefetch_row(&rows[v as usize]);
                    }
                }
            }
        }
    }

    /// Prefetches what the loop will read and write for the held entry
    /// [`Self::PREFETCH_AHEAD`] places ahead: its one-ring's vertex records
    /// and, for a planned collapse, the facets and the touched rows.
    fn prefetch_upcoming(
        &self,
        vertices: &[VertexState],
        triangles: &[TriangleState],
        vertex_triangles: &[Vec<usize>],
    ) {
        let Some((_, Ahead::Speculated(speculation))) =
            self.held.get(self.next + Self::PREFETCH_AHEAD - 1)
        else {
            return;
        };
        for &(vertex, _) in &speculation.one_ring {
            prefetch(&vertices[vertex as usize]);
        }
        if let Ok(plan) = &speculation.result {
            for &triangle in plan
                .removed
                .iter()
                .chain(plan.remapped.iter().map(|(triangle, _)| triangle))
            {
                prefetch(&triangles[triangle]);
            }
            for &vertex in &plan.touched_vertices {
                prefetch_row(&vertex_triangles[vertex as usize]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_candidate(
    heap: &mut CandidateQueue,
    first: u32,
    second: u32,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
    locked: &[bool],
    options: MeshSimplifyOptions,
    precomputed_cost: Option<f64>,
) {
    if let Some(candidate) = general_candidate(
        first,
        second,
        vertices,
        triangles,
        vertex_triangles,
        locked,
        options,
        precomputed_cost,
    ) {
        push_counted(heap, candidate);
    }
}

fn push_counted(heap: &mut CandidateQueue, candidate: Candidate) {
    #[cfg(test)]
    let previous_capacity = heap.capacity();
    heap.push(candidate);
    #[cfg(test)]
    queue_census::push(heap, previous_capacity);
}

/// The queue entry [`push_candidate`] pushes, if any.
#[allow(clippy::too_many_arguments)]
fn general_candidate(
    first: u32,
    second: u32,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
    locked: &[bool],
    options: MeshSimplifyOptions,
    precomputed_cost: Option<f64>,
) -> Option<Candidate> {
    let (low, high) = sorted_edge(first, second);
    if low == high
        || !vertices[low as usize].active
        || !vertices[high as usize].active
        || locked[low as usize]
        || locked[high as usize]
    {
        return None;
    }
    let edge = active_edge(low, high, triangles, vertex_triangles, None)?;
    if !edge_policy_allows(&edge, options) {
        return None;
    }
    let quadric = vertices[low as usize].quadric + vertices[high as usize].quadric;
    let start = vertices[low as usize].position;
    let end = vertices[high as usize].position;
    let cost =
        precomputed_cost.or_else(|| queue_priority(quadric, start, end, options.placement))?;
    Some(Candidate {
        low,
        high,
        low_version: vertices[low as usize].version,
        high_version: vertices[high as usize].version,
        cost,
        edge_length_squared: (end - start).length_squared(),
    })
}

fn edge_policy_allows(edge: &ActiveEdge, options: MeshSimplifyOptions) -> bool {
    (match edge.class {
        ActiveEdgeClass::Boundary => options.boundary == SimplifyBoundaryPolicy::Allow,
        ActiveEdgeClass::NonManifold => options.non_manifold == SimplifyNonManifoldPolicy::Allow,
        ActiveEdgeClass::OrientationConflict => {
            options.orientation_conflicts == SimplifyOrientationConflictPolicy::Allow
        }
        ActiveEdgeClass::Interior => true,
    }) && (!edge.material_seam || options.material_seams == SimplifySeamPolicy::Allow)
}

fn best_position(
    quadric: Quadric,
    start: DVec3,
    end: DVec3,
    placement: SimplifyPlacement,
) -> Option<(DVec3, f64, f64)> {
    #[cfg(test)]
    queue_census::scoring();
    best_position_impl::<true>(quadric, start, end, placement)
}

fn queue_priority(
    quadric: Quadric,
    start: DVec3,
    end: DVec3,
    placement: SimplifyPlacement,
) -> Option<f64> {
    #[cfg(feature = "experimental-simplify-midpoint")]
    if let Some(midpoint) = round_to_mesh_position((start + end) * 0.5) {
        let cost = quadric.evaluate(midpoint);
        if cost.is_finite() {
            return Some(cost);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if placement == SimplifyPlacement::EdgeConstrained {
        #[cfg(test)]
        queue_census::scoring();
        return constrained_priority(quadric, start, end);
    }
    best_position(quadric, start, end, placement).map(|(_, _, cost)| cost)
}

/// Evaluate four independent edge priorities without changing the order of
/// any one polynomial. Mesh endpoints always round to themselves, including
/// after a contraction. Finite f32 endpoints bound the components of a cross
/// product by 2^259, its area by 2^260 and a plane offset by 2^132. Even
/// summing three copies of every plane in a u32 mesh, all four choices and
/// their costs stay finite in f64. Each plane has a nonnegative +0-or-larger
/// constant term. A zero score is therefore +0 and numeric minima implement
/// the same total order, including the early-zero case.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx")]
fn four_priorities(start: [&VertexState; 4], end: [&VertexState; 4]) -> [f64; 4] {
    use std::arch::x86_64::{
        _CMP_GT_OQ, _mm256_add_pd as add, _mm256_andnot_pd, _mm256_blendv_pd as blend,
        _mm256_cmp_pd, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_div_pd as div,
        _mm256_max_pd as max, _mm256_min_pd as min, _mm256_mul_pd as mul,
        _mm256_set1_pd as splat, _mm256_setr_pd, _mm256_storeu_pd, _mm256_sub_pd as sub,
    };
    macro_rules! gather {
        ($row:ident, $part:ident.$field:ident) => {
            _mm256_setr_pd(
                $row[0].$part.$field,
                $row[1].$part.$field,
                $row[2].$part.$field,
                $row[3].$part.$field,
            )
        };
    }
    macro_rules! coefficient {
        ($field:ident) => {
            add(gather!(start, quadric.$field), gather!(end, quadric.$field))
        };
    }
    let zero = splat(0.0);
    let two = splat(2.0);
    let four = splat(4.0);
    let (xx, xy, xz, xw) = (coefficient!(xx), mul(two, coefficient!(xy)),
        mul(two, coefficient!(xz)), mul(two, coefficient!(xw)));
    let (yy, yz, yw) = (coefficient!(yy), mul(two, coefficient!(yz)), mul(two, coefficient!(yw)));
    let (zz, zw, ww) = (coefficient!(zz), mul(two, coefficient!(zw)), coefficient!(ww));
    let evaluate = |x, y, z| {
        let v = mul(mul(xx, x), x);
        let v = add(v, mul(mul(xy, x), y));
        let v = add(v, mul(mul(xz, x), z));
        let v = add(v, mul(xw, x));
        let v = add(v, mul(mul(yy, y), y));
        let v = add(v, mul(mul(yz, y), z));
        let v = add(v, mul(yw, y));
        let v = add(v, mul(mul(zz, z), z));
        let v = add(v, mul(zw, z));
        max(add(v, ww), zero)
    };
    let ax = gather!(start, position.x);
    let ay = gather!(start, position.y);
    let az = gather!(start, position.z);
    let bx = gather!(end, position.x);
    let by = gather!(end, position.y);
    let bz = gather!(end, position.z);
    let middle = |a, b| mul(add(a, b), splat(0.5));
    let (mx, my, mz) = (middle(ax, bx), middle(ay, by), middle(az, bz));
    let a = evaluate(ax, ay, az);
    let b = evaluate(bx, by, bz);
    let m = evaluate(mx, my, mz);
    let denominator = mul(four, sub(add(a, b), mul(two, m)));
    let numerator = sub(add(mul(splat(3.0), a), b), mul(four, m));
    let abs = _mm256_andnot_pd(splat(-0.0), denominator);
    let valid = _mm256_cmp_pd::<_CMP_GT_OQ>(abs, splat(1.0e-30));
    // A masked-out stationary point cannot contribute a score. Use a
    // harmless divisor there to avoid dividing by zero on that lane.
    let one = splat(1.0);
    let t = min(one, max(zero, div(numerator, blend(one, denominator, valid))));
    let round = |x| _mm256_cvtps_pd(_mm256_cvtpd_ps(x));
    let stationary = |first, last| round(add(first, mul(t, sub(last, first))));
    let mid = evaluate(round(mx), round(my), round(mz));
    let interior = evaluate(stationary(ax, bx), stationary(ay, by), stationary(az, bz));
    let scores = min(min(a, b), min(mid, blend(mid, interior, valid)));
    let mut result = [0.0; 4];
    // SAFETY: storeu writes exactly four f64 values and needs no alignment.
    unsafe { _mm256_storeu_pd(result.as_mut_ptr(), scores) };
    result
}

/// These edges are live, sorted by endpoint, unlocked and unseeded. Preserve
/// insertion order and push precisely one candidate per lane, including a
/// final partial group (which repeats its first edge only for arithmetic).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn push_four_at_a_time<T: Copy>(
    heap: &mut CandidateQueue,
    vertices: &[VertexState],
    edges: &[T],
    endpoints: impl Fn(T) -> (u32, u32),
) {
    for group in edges.chunks(4) {
        let pairs: [_; 4] = std::array::from_fn(|i| endpoints(*group.get(i).unwrap_or(&group[0])));
        let start = pairs.map(|(low, _)| &vertices[low as usize]);
        let end = pairs.map(|(_, high)| &vertices[high as usize]);
        let costs = four_priorities(start, end);
        for i in 0..group.len() {
            let (low, high) = pairs[i];
            let a = start[i];
            let b = end[i];
            debug_assert!(low < high && a.active && b.active);
            #[cfg(test)]
            queue_census::scoring();
            push_counted(heap, Candidate {
                low,
                high,
                low_version: a.version,
                high_version: b.version,
                cost: costs[i],
                edge_length_squared: (b.position - a.position).length_squared(),
            });
        }
    }
}


/// A Rayon chunk can start or end in the middle of a group of four.
/// Cache one group per job, retaining the original indexed collection
/// and exact result allocation. Only the current lane enters the queue.
#[cfg(target_arch = "x86_64")]
fn packed_initial_scores(edges: &[(u32, u32)], vertices: &[VertexState]) -> Vec<f64> {
    use rayon::prelude::*;
    assert!(std::is_x86_feature_detected!("avx"));

    (0..edges.len())
        .into_par_iter()
        .with_min_len(1024)
        .map_init(
            || (usize::MAX, [0.0; 4]),
            |(start, values), index| {
                let base = index & !3;
                if base != *start {
                    let group = &edges[base..edges.len().min(base + 4)];
                    let pairs: [_; 4] = std::array::from_fn(|i| *group.get(i).unwrap_or(&group[0]));
                    let low = pairs.map(|(a, _)| &vertices[a as usize]);
                    let high = pairs.map(|(_, b)| &vertices[b as usize]);
                    // SAFETY: this helper runs only after host AVX detection.
                    *values = unsafe { four_priorities(low, high) };
                    *start = base;
                }
                #[cfg(test)]
                queue_census::scoring();
                values[index - base]
            },
        )
        .collect()
}

/// The same ordered calls as refresh_score. The temporary kept record has
/// the position and quadric that application will install, while all other
/// endpoints still have their original version from the held snapshot.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx")]
fn packed_spokes(
    resolved: &ResolvedCandidate,
    quadric: Quadric,
    touched: &[u32],
    vertices: &[VertexState],
    scores: &mut RefreshScores,
) {
    let kept = resolved.low;
    let center = VertexState {
        position: resolved.position,
        quadric,
        ..vertices[kept as usize].clone()
    };
    let mut neighbors = touched.iter().copied().filter(|&id| id != kept && id != resolved.high);
    while let Some(first) = neighbors.next() {
        let mut group = [first; 4];
        let mut count = 1;
        for slot in &mut group[1..] {
            let Some(other) = neighbors.next() else { break };
            *slot = other;
            count += 1;
        }
        let low = group.map(|id| if id < kept { &vertices[id as usize] } else { &center });
        let high = group.map(|id| if id < kept { &center } else { &vertices[id as usize] });
        let costs = four_priorities(low, high);
        for i in 0..count {
            let other = group[i];
            #[cfg(test)]
            queue_census::scoring();
            scores.push(ScoredSpoke {
                other,
                version: vertices[other as usize].version,
                length_squared: (high[i].position - low[i].position).length_squared(),
                cost: costs[i],
            });
        }
    }
}


/// A queue entry only stores cost. Its later resolution uses the full
/// placement and tie rules. Each pair below evaluates two independent points
/// in the same binary64 operation order as the scalar evaluator.
#[cfg(target_arch = "x86_64")]
fn constrained_priority(quadric: Quadric, start: DVec3, end: DVec3) -> Option<f64> {
    let direction = end - start;
    let start_cost = quadric.evaluate(start);
    let rounded_start = round_to_mesh_position(start);
    if start_cost.to_bits() == 0 && quadric.ww.is_sign_positive()
        && direction.length_squared().is_finite() && rounded_start == Some(start)
    {
        return Some(start_cost);
    }
    let midpoint = (start + end) * 0.5;
    let [end_cost, mid_cost] = quadric.evaluate_pair(end, midpoint);
    let denominator = 4.0 * (start_cost + end_cost - 2.0 * mid_cost);
    let stationary = if denominator.abs() > 1.0e-30 {
        let t = ((3.0 * start_cost + end_cost - 4.0 * mid_cost) / denominator).clamp(0.0, 1.0);
        round_to_mesh_position(start + t * direction)
    } else {
        None
    };
    let endpoint = |point, rounded: Option<DVec3>, cost| {
        rounded.map(|p| if same_bits(point, p) { cost } else { quadric.evaluate(p) })
    };
    let rounded_mid = round_to_mesh_position(midpoint);
    let (middle, interior) = match (rounded_mid, stationary) {
        (Some(a), Some(b)) => {
            let [first, second] = quadric.evaluate_pair(a, b);
            (Some(first), Some(second))
        }
        (a, b) => (endpoint(midpoint, a, mid_cost), b.map(|p| quadric.evaluate(p))),
    };
    [endpoint(start, rounded_start, start_cost), endpoint(end, round_to_mesh_position(end), end_cost), middle, interior]
        .into_iter().flatten().filter(|cost| cost.is_finite()).min_by(f64::total_cmp)
}

fn best_position_impl<const ZERO_START_SHORTCUT: bool>(
    quadric: Quadric,
    start: DVec3,
    end: DVec3,
    placement: SimplifyPlacement,
) -> Option<(DVec3, f64, f64)> {
    let direction = end - start;
    let length_squared = direction.length_squared();
    let q_start = quadric.evaluate(start);
    if ZERO_START_SHORTCUT
        && placement == SimplifyPlacement::EdgeConstrained
        && q_start.to_bits() == 0.0_f64.to_bits()
        && quadric.ww.is_sign_positive()
        && length_squared.is_finite()
        && round_to_mesh_position(start) == Some(start)
    {
        // Plane quadrics accumulate a positive-sign constant term, so zero
        // scores are +0 and no other choice can have a lower total-ordered
        // cost. Rounded edge-constrained points cannot project behind start;
        // equal score/parameter keeps the first choice. Preserve the original
        // projection expression because its zero can carry a negative sign.
        let point = start;
        let edge_parameter = if length_squared > 1.0e-30 {
            (point - start).dot(direction) / length_squared
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        return Some((start, edge_parameter, q_start));
    }
    // Every candidate has at most five placements. Keep them inline: this
    // function runs once per queued edge and again for each popped candidate.
    let mut choices = SmallVec::<[(DVec3, f64); 5]>::new();
    choices.extend([(start, 0.0), (end, 1.0), ((start + end) * 0.5, 0.5)]);
    let q_end = quadric.evaluate(end);
    let q_mid = quadric.evaluate((start + end) * 0.5);
    // For f(t)=a*t^2+b*t+c, sampled at 0, 1/2, and 1,
    // -b = 3*f(0)+f(1)-4*f(1/2) and 2*a =
    // 4*(f(0)+f(1)-2*f(1/2)).
    let denominator = 4.0 * (q_start + q_end - 2.0 * q_mid);
    if denominator.abs() > 1.0e-30 {
        let derivative_zero = ((3.0 * q_start + q_end - 4.0 * q_mid) / denominator).clamp(0.0, 1.0);
        choices.push((start + derivative_zero * direction, derivative_zero));
    }
    if placement == SimplifyPlacement::Unconstrained {
        let matrix = quadric.matrix();
        let scale = matrix
            .x_axis
            .abs()
            .max(matrix.y_axis.abs())
            .max(matrix.z_axis.abs())
            .max_element();
        let determinant = matrix.determinant();
        if scale > 0.0 && determinant.abs() > 1.0e-12 * scale.powi(3) {
            let point = matrix.inverse() * -quadric.linear();
            if point.is_finite() {
                let t = if length_squared > 1.0e-30 {
                    (point - start).dot(direction) / length_squared
                } else {
                    0.0
                }
                .clamp(0.0, 1.0);
                choices.push((point, t));
            }
        }
    }
    // A rounded choice with the very bits of start, end or the midpoint has
    // the score already computed for that point (the same function of the
    // same inputs); every other choice is scored here.
    let scored = [(start, q_start), (end, q_end), ((start + end) * 0.5, q_mid)];
    choices
        .into_iter()
        .filter_map(|(point, _)| {
            let point = round_to_mesh_position(point)?;
            let edge_parameter = if length_squared > 1.0e-30 {
                (point - start).dot(direction) / length_squared
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let cost = scored
                .iter()
                .find(|(known, _)| same_bits(*known, point))
                .map_or_else(|| quadric.evaluate(point), |&(_, cost)| cost);
            cost.is_finite().then_some((point, edge_parameter, cost))
        })
        .min_by(|left, right| {
            left.2
                .total_cmp(&right.2)
                .then_with(|| left.1.total_cmp(&right.1))
        })
}

/// Bitwise equality (distinguishes signed zeros and NaN payloads).
fn same_bits(left: DVec3, right: DVec3) -> bool {
    left.x.to_bits() == right.x.to_bits()
        && left.y.to_bits() == right.y.to_bits()
        && left.z.to_bits() == right.z.to_bits()
}

fn round_to_mesh_position(point: DVec3) -> Option<DVec3> {
    let rounded = point.to_array().map(|value| value as f32);
    rounded
        .iter()
        .all(|value| value.is_finite())
        .then(|| DVec3::from_array(rounded.map(f64::from)))
}

#[derive(Clone, Copy, Debug)]
enum CollapseRejection {
    Policy,
    Normal,
    Area,
    Duplicate,
    TargetOvershoot,
}

impl CollapseRejection {
    fn record(self, summary: &mut SimplifyRejectionSummary) {
        match self {
            Self::Policy => summary.policy_or_link_condition += 1,
            Self::Normal => summary.normal_deviation += 1,
            Self::Area => summary.triangle_area += 1,
            Self::Duplicate => summary.duplicate_facet += 1,
            Self::TargetOvershoot => summary.target_overshoot += 1,
        }
    }
}

struct CollapsePlan {
    loci: ConstraintLoci,
    removed: SmallVec<[usize; 2]>,
    remapped: SmallVec<[(usize, [u32; 3]); 12]>,
    touched_vertices: SmallVec<[u32; 16]>,
}

// Only called while the source and all accepted collapses maintain the
// regular closed, material-uniform manifold invariant. Source-scan edges are
// known present; refreshed and retried edges still need an existence check.
#[allow(clippy::too_many_arguments)]
fn push_candidate_regular<const KNOWN_EDGE: bool>(
    heap: &mut CandidateQueue,
    first: u32,
    second: u32,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
    locked: &[bool],
    options: MeshSimplifyOptions,
    precomputed_cost: Option<f64>,
) {
    if let Some(candidate) = regular_candidate::<KNOWN_EDGE>(
        first,
        second,
        vertices,
        triangles,
        vertex_triangles,
        locked,
        options,
        precomputed_cost,
    ) {
        push_counted(heap, candidate);
    }
}

/// The queue entry [`push_candidate_regular`] pushes, if any.
#[allow(clippy::too_many_arguments)]
fn regular_candidate<const KNOWN_EDGE: bool>(
    first: u32,
    second: u32,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
    locked: &[bool],
    options: MeshSimplifyOptions,
    precomputed_cost: Option<f64>,
) -> Option<Candidate> {
    let (low, high) = sorted_edge(first, second);
    if low == high
        || !vertices[low as usize].active
        || !vertices[high as usize].active
        || locked[low as usize]
        || locked[high as usize]
    {
        return None;
    }
    if !KNOWN_EDGE {
        let low_faces = &vertex_triangles[low as usize];
        let high_faces = &vertex_triangles[high as usize];
        let (smaller, larger) = if low_faces.len() <= high_faces.len() {
            (low_faces, high_faces)
        } else {
            (high_faces, low_faces)
        };
        if !smaller
            .iter()
            .any(|&triangle| triangles[triangle].active && larger.binary_search(&triangle).is_ok())
        {
            return None;
        }
    }
    let start = vertices[low as usize].position;
    let end = vertices[high as usize].position;
    let cost = precomputed_cost.or_else(|| {
        let quadric = vertices[low as usize].quadric + vertices[high as usize].quadric;
        queue_priority(quadric, start, end, options.placement)
    })?;
    Some(Candidate {
        low,
        high,
        low_version: vertices[low as usize].version,
        high_version: vertices[high as usize].version,
        cost,
        edge_length_squared: (end - start).length_squared(),
    })
}

/// A successful short star can be checked directly in its two sorted rows.
/// Any unproven case goes through the full validation in its usual order.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
fn short_closed_plan(
    candidate: &ResolvedCandidate,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    incidence: &[Vec<usize>],
) -> Option<CollapsePlan> {
    let low = candidate.low;
    let high = candidate.high;
    let left = &incidence[low as usize];
    let right = &incidence[high as usize];
    // Eight incident faces fit even the original three-entries-per-face
    // neighbor buffers. Two degree-three fans could form a tetrahedron.
    if left.len() > 8 || right.len() > 8 || left.len() + right.len() <= 6 {
        return None;
    }
    let mut touched_vertices = SmallVec::<[u32; 16]>::new();
    let mut removed = SmallVec::<[usize; 2]>::new();
    let mut remapped = SmallVec::<[(usize, [u32; 3]); 12]>::new();
    let mut opposite = [0u32; 2];
    let wedge = |[a, b, c]: [u32; 3], center: u32| {
        if a == center { (b, c) } else if b == center { (c, a) } else { (a, b) }
    };
    // A closed oriented fan has one outgoing use per neighbor. Its two
    // shared triangles occur in ascending face ID order in both rows.
    for &face in left {
        let indices = triangles[face].indices;
        let (next, prev) = wedge(indices, low);
        touched_vertices.push(next);
        if next == high || prev == high {
            if removed.len() == 2 { return None; }
            opposite[removed.len()] = if next == high { prev } else { next };
            removed.push(face);
        } else if !well_separated_face(indices, low, candidate.position, vertices) {
            return None;
        }
    }
    if removed.len() != 2 || opposite[0] == opposite[1] {
        return None;
    }
    for &face in right {
        let indices = triangles[face].indices;
        let (next, prev) = wedge(indices, high);
        if next != opposite[0] && next != opposite[1] {
            touched_vertices.push(next);
        }
        if next == low || prev == low {
            continue;
        }
        if !well_separated_face(indices, high, candidate.position, vertices) {
            return None;
        }
        remapped.push((face, indices.map(|v| if v == high { low } else { v })));
    }
    // The two opposite vertices were already counted on the left. Any
    // further common neighbor violates the link condition. With no such
    // neighbor, a duplicate would require the excluded tetrahedron.
    touched_vertices.sort_unstable();
    if touched_vertices.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    Some(CollapsePlan { loci: ConstraintLoci::default(), removed, remapped, touched_vertices })
}

/// A sufficient pass for zero minimum area and a right angle or wider.
/// Use the original corner order for both cross products. The longest
/// squared edge is at most twice the sum of the two squared edge lengths,
/// so the normalized cross exceeds 2^-13, well above 1e-6 even after the
/// degeneracy check reorders the corners. The dot bound gives a cosine
/// above 1/64 by AM-GM, far from zero after normalization. All live
/// positions are finite binary32 values promoted to binary64.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[inline]
fn well_separated_face(
    indices: [u32; 3],
    moving: u32,
    point: DVec3,
    vertices: &[VertexState],
) -> bool {
    let old = indices.map(|v| vertices[v as usize].position);
    let new = std::array::from_fn::<_, 3, _>(|i| if indices[i] == moving { point } else { old[i] });
    let previous = (old[1] - old[0]).cross(old[2] - old[0]);
    let ab = new[1] - new[0];
    let ac = new[2] - new[0];
    let normal = ab.cross(ac);
    let squared = normal.length_squared();
    let scale = ab.length_squared() + ac.length_squared();
    squared > scale * scale / 16_777_216.0
        && previous.dot(normal) > (previous.length_squared() + squared) / 128.0
}

#[allow(clippy::too_many_arguments)]
fn validate_collapse<const MAY_LOOK_AHEAD: bool>(
    candidate: &ResolvedCandidate,
    target: usize,
    active_triangle_count: Option<usize>,
    trace: &mut ValidationTrace,
    vertices: &[VertexState],
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
    face_map: &LiveFaceMap,
    locked: &[bool],
    live_loci: &LiveConstraintLoci,
    regular_closed: bool,
    parallel_specialization: bool,
    materials: Option<&[u32]>,
    options: MeshSimplifyOptions,
) -> std::result::Result<CollapsePlan, CollapseRejection> {
    if !candidate.position.is_finite()
        || round_to_mesh_position(candidate.position) != Some(candidate.position)
    {
        return Err(CollapseRejection::Area);
    }
    if locked[candidate.low as usize] || locked[candidate.high as usize] {
        return Err(CollapseRejection::Policy);
    }
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    if regular_closed
        && materials.is_none()
        && options.minimum_triangle_area == 0.0
        && options.maximum_normal_deviation_radians >= std::f64::consts::FRAC_PI_2
        && active_triangle_count.is_none_or(|count| !overshoots(count, 2, target))
        && let Some(plan) = short_closed_plan(candidate, vertices, triangles, vertex_triangles)
    {
        trace.removes_at_overshoot_check = Some(2);
        #[cfg(test)]
        {
            let mut affected = SmallVec::<[usize; 32]>::new();
            merge_sorted_unique(
                &vertex_triangles[candidate.low as usize],
                &vertex_triangles[candidate.high as usize],
                &mut affected,
            );
            for &(_, indices) in &plan.remapped {
                face_map_shadow::query(
                    [candidate.low, candidate.high],
                    face_key(indices),
                    &affected,
                    triangles,
                    vertex_triangles,
                    face_map,
                );
            }
        }
        return Ok(plan);
    }
    {
        // Issue the one-ring's cache misses together: first every incident
        // facet, then every vertex of those facets (positions for the checks
        // below, incidence rows for the application).
        let low_row = &vertex_triangles[candidate.low as usize];
        let high_row = &vertex_triangles[candidate.high as usize];
        for &triangle in low_row.iter().chain(high_row) {
            prefetch(&triangles[triangle]);
        }
        for &triangle in low_row.iter().chain(high_row) {
            for vertex in triangles[triangle].indices {
                prefetch(&vertices[vertex as usize]);
                prefetch(&vertex_triangles[vertex as usize]);
            }
        }
    }
    let edge = active_edge(
        candidate.low,
        candidate.high,
        triangles,
        vertex_triangles,
        materials,
    )
    .ok_or(CollapseRejection::Policy)?;
    if !edge_policy_allows(&edge, options) {
        return Err(CollapseRejection::Policy);
    }
    let loci = if regular_closed && edge.class == ActiveEdgeClass::Interior {
        live_loci.endpoints(candidate.low, candidate.high)
    } else {
        trace.read_neighbor_rows = true;
        live_loci
            .endpoints(candidate.low, candidate.high)
            .union(active_vertex_loci(
                candidate.low,
                triangles,
                vertex_triangles,
            ))
            .union(active_vertex_loci(
                candidate.high,
                triangles,
                vertex_triangles,
            ))
    }
    .with_edge_class(edge.class);
    if edge.class != ActiveEdgeClass::Boundary && loci.boundary {
        // BoundaryPolicy::Allow authorizes simplification along the boundary
        // curve. It does not authorize collapsing an interior chord between
        // boundary vertices, which can pinch or delete a disk region.
        return Err(CollapseRejection::Policy);
    }
    if loci.non_manifold && options.non_manifold != SimplifyNonManifoldPolicy::Allow {
        return Err(CollapseRejection::Policy);
    }
    if loci.orientation_conflict
        && options.orientation_conflicts != SimplifyOrientationConflictPolicy::Allow
    {
        return Err(CollapseRejection::Policy);
    }
    // The endpoints' active neighbours, when the link condition computed them.
    let regular_ring = if cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
        && (!MAY_LOOK_AHEAD || parallel_specialization)
        && regular_closed
        && edge.class == ActiveEdgeClass::Interior
    {
        short_closed_link(candidate.low, candidate.high, &edge, triangles, vertex_triangles)
    } else {
        None
    };
    let mut neighbors = None;
    if regular_ring.is_none() && edge.class != ActiveEdgeClass::NonManifold {
        let (holds, low_neighbors, high_neighbors) = link_condition_neighbors(
            candidate.low,
            candidate.high,
            &edge,
            triangles,
            vertex_triangles,
        );
        if !holds {
            return Err(CollapseRejection::Policy);
        }
        neighbors = Some((low_neighbors, high_neighbors));
    }
    // A speculative validation (no count) records where the count would be
    // checked; the loop applies the check with the count at that point.
    trace.removes_at_overshoot_check = Some(edge.triangles.len());
    if let Some(count) = active_triangle_count
        && overshoots(count, edge.triangles.len(), target)
    {
        return Err(CollapseRejection::TargetOvershoot);
    }

    let mut affected = SmallVec::<[usize; 32]>::new();
    // Both rows are sorted and unique: their sorted union by merging.
    merge_sorted_unique(
        &vertex_triangles[candidate.low as usize],
        &vertex_triangles[candidate.high as usize],
        &mut affected,
    );
    affected.retain(|index| triangles[*index].active);
    let removed = edge.triangles.clone();
    let minimum_normal_dot = options.maximum_normal_deviation_radians.cos();
    let mut remapped = SmallVec::new();
    // The affected one-ring is usually small. Keep duplicate-face detection
    // inline instead of allocating a hash table for every attempted collapse.
    let mut mapped_faces = SmallVec::<[[u32; 3]; 16]>::new();
    // A large one-ring (a high-valence vertex) finds the position where the
    // scan below would first meet a repeated key up front, by sorting, instead
    // of the quadratic scan; the checks then run in the same order.
    let first_duplicate = (affected.len() > LARGE_ONE_RING)
        .then(|| first_repeated_face(&affected, &removed, candidate, triangles));

    // A duplicate after identifying low and high needs two faces (low,c,d)
    // and (high,c,d). The passed link check forces c,d to be the two opposite
    // vertices of the collapsed edge. These four faces form a tetrahedron:
    // in a closed manifold each edge has two incident faces and each vertex
    // fan is connected, so the endpoints have no other incident face.
    // Keep the original scan when it would allocate or the proof is absent.
    let duplicate_impossible = MAY_LOOK_AHEAD && cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
        && parallel_specialization
        && regular_closed
        && edge.class == ActiveEdgeClass::Interior
        && affected.len() > 4
        && affected.len() <= 16 + removed.len();

    let motion_limit = (MAY_LOOK_AHEAD && cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
        && parallel_specialization
        && regular_closed
        && options.minimum_triangle_area == 0.0
        && minimum_normal_dot <= 0.25)
        .then(|| {
            [candidate.low, candidate.high].map(|vertex| {
                (candidate.position - vertices[vertex as usize].position).length_squared()
            })
        });
    for (position, &triangle_index) in affected.iter().enumerate() {
        let old = triangles[triangle_index].indices;
        if removed.contains(&triangle_index) {
            continue;
        }
        let mut new = old;
        for vertex in &mut new {
            if *vertex == candidate.high {
                *vertex = candidate.low;
            }
        }
        let old_points = old.map(|index| vertices[index as usize].position);
        let ab = old_points[1] - old_points[0];
        let ac = old_points[2] - old_points[0];
        let old_cross = ab.cross(ac);
        let geometry_preserved = motion_limit.is_some_and(|displacements| {
            let moving = |v| v == candidate.low || v == candidate.high;
            let (moving_vertex, opposite) = if moving(old[0]) {
                (old[0], old_points[2] - old_points[1])
            } else if moving(old[1]) {
                (old[1], ac)
            } else {
                (old[2], ab)
            };
            let movement = displacements[usize::from(moving_vertex == candidate.high)];
            let scale = ab.length_squared().max(ac.length_squared());
            let normal_squared = old_cross.length_squared();
            // Moving one corner adds a cross product of its displacement and
            // the opposite edge to the old normal. A change below half the old
            // length keeps the normalized dot above sqrt(3)/2. The second
            // bound keeps both the old and moved face far above the sorted
            // degeneracy threshold, including floating-point roundoff.
            normal_squared > 4.0 * movement * opposite.length_squared()
                && normal_squared > scale * scale / 4194304.0
        });
        if !geometry_preserved {
            let new_points = new.map(|index| {
                if index == candidate.low {
                    candidate.position
                } else {
                    vertices[index as usize].position
                }
            });
            let new_cross = (new_points[1] - new_points[0]).cross(new_points[2] - new_points[0]);
            let new_area = new_cross.length() * 0.5;
            if new_area <= options.minimum_triangle_area
                || !new_area.is_finite()
                || triangle_is_degenerate(new_points)
            {
                return Err(CollapseRejection::Area);
            }
            // A regular closed input starts without degenerate facets, and each
            // accepted replacement below is checked before it becomes live.
            // Rechecking the old facet on every candidate repeats that work.
            if (!regular_closed && triangle_is_degenerate(old_points))
                || old_cross.normalize().dot(new_cross.normalize()) < minimum_normal_dot
            {
                return Err(CollapseRejection::Normal);
            }
        }
        let key = face_key(new);
        match first_duplicate {
            Some(first) => {
                if first == Some(position) {
                    return Err(CollapseRejection::Duplicate);
                }
            }
            None if duplicate_impossible => {}
            None => {
                if mapped_faces.contains(&key) {
                    return Err(CollapseRejection::Duplicate);
                }
                mapped_faces.push(key);
            }
        }
        if new != old {
            #[cfg(test)]
            face_map_shadow::query(
                [candidate.low, candidate.high],
                key,
                &affected,
                triangles,
                vertex_triangles,
                face_map,
            );
            if outside_duplicate(face_map, key, &affected) {
                return Err(CollapseRejection::Duplicate);
            }
            remapped.push((triangle_index, new));
        }
    }
    let mut touched_vertices = regular_ring.unwrap_or_default();
    if let Some((low_neighbors, high_neighbors)) = neighbors {
        // The vertices of the affected facets are both endpoints (each lies
        // on the collapsed edge's active facets) and their active
        // neighbours: the sorted union of the two sorted neighbour lists and
        // the endpoints.
        let mut ends = [candidate.low, candidate.high];
        ends.sort_unstable();
        merge_union_u32(
            &low_neighbors,
            &high_neighbors,
            &ends,
            &mut touched_vertices,
        );
    } else if touched_vertices.is_empty() {
        for &triangle_index in &affected {
            touched_vertices.extend(distinct_indices(triangles[triangle_index].indices));
        }
        touched_vertices.sort_unstable();
        touched_vertices.dedup();
    }
    // The application edits these vertices' incidence rows.
    for &vertex in &touched_vertices {
        prefetch_row(&vertex_triangles[vertex as usize]);
    }
    Ok(CollapsePlan {
        loci,
        removed,
        remapped,
        touched_vertices,
    })
}

/// What a [`validate_collapse`] call read beyond its result.
#[derive(Default)]
struct ValidationTrace {
    /// The removed-facet count at the target check, if it was reached.
    removes_at_overshoot_check: Option<usize>,
    /// Whether it classified the endpoints' neighbouring edges (reading the
    /// neighbours' rows).
    read_neighbor_rows: bool,
}

/// Whether removing `removes` of `count` active facets would go below `target`.
fn overshoots(count: usize, removes: usize, target: usize) -> bool {
    count.saturating_sub(removes) < target
}

/// One-rings above this many affected facets take the sorted duplicate scan.
const LARGE_ONE_RING: usize = 32;

/// The position in `affected` at which the sequential duplicate scan of
/// [`validate_collapse`] first meets a remapped key equal to an earlier
/// non-removed facet's key, if any: for every key, the second-smallest
/// position holding it; the earliest of those.
fn first_repeated_face(
    affected: &[usize],
    removed: &[usize],
    candidate: &ResolvedCandidate,
    triangles: &[TriangleState],
) -> Option<usize> {
    let mut keys = affected
        .iter()
        .enumerate()
        .filter(|(_, triangle_index)| !removed.contains(triangle_index))
        .map(|(position, &triangle_index)| {
            let mut new = triangles[triangle_index].indices;
            for vertex in &mut new {
                if *vertex == candidate.high {
                    *vertex = candidate.low;
                }
            }
            (face_key(new), position)
        })
        .collect::<Vec<_>>();
    keys.sort_unstable();
    keys.windows(2)
        .filter(|pair| pair[0].0 == pair[1].0)
        .map(|pair| pair[1].1)
        .min()
}

/// On an oriented manifold the successor of the endpoint in each incident
/// face enumerates every neighbor exactly once. If the two stars have only
/// the edge's two opposite vertices in common, their union is the other
/// vertices touched by this collapse together with the endpoints themselves.
fn short_closed_link(
    low: u32,
    high: u32,
    edge: &ActiveEdge,
    triangles: &[TriangleState],
    incidence: &[Vec<usize>],
) -> Option<SmallVec<[u32; 16]>> {
    let low_row = &incidence[low as usize];
    let high_row = &incidence[high as usize];
    // The general path collects up to three entries per face before dedup
    // into its 24-entry inline arrays. Keep its allocation path for long fans.
    if low_row.len() > 8 || high_row.len() > 8 {
        return None;
    }
    let &[left, right] = &edge.triangles[..] else {
        return None;
    };
    let opposite = |face: usize| {
        triangles[face]
            .indices
            .into_iter()
            .find(|&v| v != low && v != high)
    };
    let (c, d) = (opposite(left)?, opposite(right)?);
    if c == d {
        return None;
    }
    let successor = |face: usize, id: u32| {
        let [a, b, c] = triangles[face].indices;
        if a == id {
            b
        } else if b == id {
            c
        } else {
            debug_assert_eq!(c, id);
            a
        }
    };
    let mut ring = SmallVec::<[u32; 16]>::new();
    for &face in low_row {
        ring.push(successor(face, low));
    }
    let first_count = ring.len();
    for &face in high_row {
        let id = successor(face, high);
        if id == c || id == d {
            continue;
        }
        if ring[..first_count].contains(&id) {
            // Extra common neighbors go through the original rejection path.
            return None;
        }
        ring.push(id);
    }
    ring.sort_unstable();
    Some(ring)
}

/// The link condition plus both endpoints' sorted active neighbours.
fn link_condition_neighbors(
    low: u32,
    high: u32,
    edge: &ActiveEdge,
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
) -> (bool, SmallVec<[u32; 24]>, SmallVec<[u32; 24]>) {
    let low_neighbors = active_neighbors(low, triangles, vertex_triangles);
    let high_neighbors = active_neighbors(high, triangles, vertex_triangles);
    let holds = link_condition_of(low, high, edge, triangles, &low_neighbors, &high_neighbors);
    (holds, low_neighbors, high_neighbors)
}

/// The sorted union of three sorted, duplicate-free slices.
fn merge_union_u32(a: &[u32], b: &[u32], c: &[u32], out: &mut SmallVec<[u32; 16]>) {
    let (mut i, mut j, mut k) = (0, 0, 0);
    loop {
        let next = [a.get(i), b.get(j), c.get(k)]
            .into_iter()
            .flatten()
            .min()
            .copied();
        let Some(value) = next else {
            break;
        };
        out.push(value);
        i += usize::from(a.get(i) == Some(&value));
        j += usize::from(b.get(j) == Some(&value));
        k += usize::from(c.get(k) == Some(&value));
    }
}

fn link_condition_of(
    low: u32,
    high: u32,
    edge: &ActiveEdge,
    triangles: &[TriangleState],
    low_neighbors: &[u32],
    high_neighbors: &[u32],
) -> bool {
    let mut common = SmallVec::<[u32; 2]>::new();
    let (mut left, mut right) = (0, 0);
    while left < low_neighbors.len() && right < high_neighbors.len() {
        match low_neighbors[left].cmp(&high_neighbors[right]) {
            Ordering::Less => left += 1,
            Ordering::Greater => right += 1,
            Ordering::Equal => {
                common.push(low_neighbors[left]);
                left += 1;
                right += 1;
            }
        }
    }
    let mut opposite = SmallVec::<[u32; 2]>::new();
    for &triangle_index in &edge.triangles {
        let mut vertices = distinct_indices(triangles[triangle_index].indices)
            .filter(|&vertex| vertex != low && vertex != high);
        let Some(vertex) = vertices.next() else {
            return false;
        };
        if vertices.next().is_some() {
            return false;
        }
        opposite.push(vertex);
    }
    opposite.sort_unstable();
    common == opposite
}

fn active_neighbors(
    vertex: u32,
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
) -> SmallVec<[u32; 24]> {
    let mut result = SmallVec::<[u32; 24]>::new();
    for &triangle in &vertex_triangles[vertex as usize] {
        if triangles[triangle].active {
            result.extend(distinct_indices(triangles[triangle].indices));
        }
    }
    result.sort_unstable();
    result.dedup();
    if let Ok(index) = result.binary_search(&vertex) {
        result.remove(index);
    }
    result
}

fn active_vertex_loci(
    vertex: u32,
    triangles: &[TriangleState],
    vertex_triangles: &[Vec<usize>],
) -> ConstraintLoci {
    active_neighbors(vertex, triangles, vertex_triangles)
        .into_iter()
        .filter_map(|neighbor| {
            active_edge(vertex, neighbor, triangles, vertex_triangles, None).map(|edge| edge.class)
        })
        .fold(ConstraintLoci::default(), ConstraintLoci::with_edge_class)
}

#[allow(clippy::too_many_arguments)]
fn apply_collapse<const MAY_LOOK_AHEAD: bool>(
    candidate: ResolvedCandidate,
    plan: CollapsePlan,
    accepted_collapse: u32,
    vertices: &mut [VertexState],
    triangles: &mut [TriangleState],
    vertex_triangles: &mut [Vec<usize>],
    face_map: &mut LiveFaceMap,
    removals: &mut Vec<SimplifyTriangleRemoval>,
    channels: &mut ChannelState,
    cluster_parents: &mut [usize],
    provenance_blends: &mut Vec<ProvenanceBlend>,
    live_loci: &mut LiveConstraintLoci,
    source_vertex_count: usize,
    options: MeshSimplifyOptions,
    fast_refresh: bool,
    short_closed_rows: bool,
    prepared_spokes: bool,
    rejected_edges: &HashSet<(u32, u32)>,
    locked: &[bool],
) -> RefreshEdges {
    #[cfg(test)]
    shared_topology_trial::mutation_before_apply(&plan, triangles);
    let affected_loci = plan.loci;
    for &triangle_index in &plan.removed {
        let old = triangles[triangle_index].indices;
        erase_face(face_map, face_key(old), triangle_index);
        for vertex in distinct_indices(old) {
            if !MAY_LOOK_AHEAD || !short_closed_rows || (vertex != candidate.low && vertex != candidate.high) {
                erase_sorted(&mut vertex_triangles[vertex as usize], triangle_index);
            }
        }
        triangles[triangle_index].active = false;
        removals.push(SimplifyTriangleRemoval {
            source_triangle: triangles[triangle_index].source,
            accepted_collapse,
            reason: SimplifyTriangleRemovalReason::CollapsedEdge {
                representative_edge: [candidate.low, candidate.high],
            },
        });
    }
    // Removing the shared facets leaves the high endpoint's row with exactly
    // the surviving facets that move to low. Both rows are sorted and disjoint.
    let (before_high, from_high) = vertex_triangles.split_at_mut(candidate.high as usize);
    let moved = &mut from_high[0];
    let kept = &mut before_high[candidate.low as usize];
    if MAY_LOOK_AHEAD && short_closed_rows {
        merge_short_closed_rows(kept, moved);
    } else {
        debug_assert!(moved.iter().copied().eq(plan.remapped.iter().map(|&(i, _)| i)));
        insert_sorted_batch(kept, moved);
    }
    moved.clear();
    for &(triangle_index, new) in &plan.remapped {
        let triangle = &mut triangles[triangle_index];
        erase_face(face_map, face_key(triangle.indices), triangle_index);
        triangle.indices = new;
        insert_face(face_map, face_key(new), triangle_index);
    }

    let high_quadric = vertices[candidate.high as usize].quadric;
    let high_provenance = vertices[candidate.high as usize].provenance_node;
    vertices[candidate.high as usize].active = false;
    vertices[candidate.high as usize].version =
        vertices[candidate.high as usize].version.wrapping_add(1);
    vertices[candidate.low as usize].position = candidate.position;
    vertices[candidate.low as usize].quadric =
        vertices[candidate.low as usize].quadric + high_quadric;
    if options.attributes == SimplifyAttributePolicy::Interpolate {
        channels.blend(
            candidate.low as usize,
            candidate.high as usize,
            candidate.edge_parameter,
        );
        let blend_index = provenance_blends.len();
        provenance_blends.push(ProvenanceBlend {
            left: vertices[candidate.low as usize].provenance_node,
            right: high_provenance,
            right_weight: candidate.edge_parameter,
        });
        vertices[candidate.low as usize].provenance_node = source_vertex_count + blend_index;
    }
    cluster_parents[candidate.high as usize] = candidate.low as usize;
    live_loci.merge(candidate.low, candidate.high, affected_loci);

    if fast_refresh {
        // Only this endpoint changed position and quadric. Edges between
        // other live vertices keep their heap score and, on a regular closed
        // material-uniform surface, their allowed edge class. A previously
        // rejected edge can become legal when a nearby facet changes, so
        // retry those whose endpoint one-ring was touched as well.
        vertices[candidate.low as usize].version =
            vertices[candidate.low as usize].version.wrapping_add(1);
    } else {
        for &vertex in &plan.touched_vertices {
            let state = &mut vertices[vertex as usize];
            if state.active {
                state.version = state.version.wrapping_add(1);
            }
        }
    }
    if MAY_LOOK_AHEAD && prepared_spokes {
        #[cfg(test)]
        shared_topology_trial::mutation_after_apply(triangles);
        return RefreshEdges::new();
    }
    // (low, high, known): `known` marks an edge of an active facet, which
    // therefore exists; retried edges from the rejection set may not.
    let mut edges = RefreshEdges::new();
    // In a regular closed contraction the two opposite vertices retain a
    // spoke through their other incident face. All other neighbors belong to
    // exactly one original fan. Removing the two endpoints from the sorted
    // union therefore gives the surviving spokes directly, in edge-key order.
    // The original traversal pushes two entries per face before deduplication.
    // Keep that path whenever it can spill or must merge a rejected edge.
    if !MAY_LOOK_AHEAD
        && cfg!(all(target_arch = "x86_64", target_pointer_width = "64"))
        && fast_refresh
        && rejected_edges.is_empty()
        && vertex_triangles[candidate.low as usize].len() <= 12
    {
        for &other in &plan.touched_vertices {
            if other != candidate.low && other != candidate.high {
                let (low, high) = sorted_edge(candidate.low, other);
                edges.push((low, high, true));
            }
        }
        #[cfg(test)]
        shared_topology_trial::mutation_after_apply(triangles);
        return edges;
    }
    if fast_refresh {
        for &triangle in &vertex_triangles[candidate.low as usize] {
            if triangles[triangle].active {
                for (from, to) in directed_edges(triangles[triangle].indices) {
                    if from == candidate.low || to == candidate.low {
                        let (low, high) = sorted_edge(from, to);
                        edges.push((low, high, true));
                    }
                }
            }
        }
        for &edge in rejected_edges {
            if plan.touched_vertices.binary_search(&edge.0).is_ok()
                || plan.touched_vertices.binary_search(&edge.1).is_ok()
            {
                edges.push((edge.0, edge.1, false));
            }
        }
    } else {
        // Each facet once (a facet at several touched vertices would add its
        // edges once per vertex; the set of edges is the same).
        let mut facets = SmallVec::<[usize; 64]>::new();
        for vertex in plan.touched_vertices {
            if vertices[vertex as usize].active {
                facets.extend_from_slice(&vertex_triangles[vertex as usize]);
            }
        }
        facets.sort_unstable();
        facets.dedup();
        {
            for &triangle in &facets {
                if !triangles[triangle].active {
                    continue;
                }
                for (from, to) in directed_edges(triangles[triangle].indices) {
                    // An edge at a locked vertex is never pushed (the
                    // general refresh rejects it first): leave it out here,
                    // where a high-valence vertex's fan of locked boundary
                    // neighbours would fill the list.
                    if from != to && !locked[from as usize] && !locked[to as usize] {
                        let (low, high) = sorted_edge(from, to);
                        edges.push((low, high, true));
                    }
                }
            }
        }
    }
    // Ascending and unique by edge, as the ordered set this replaces
    // iterated; a duplicate edge is known if any of its copies is.
    edges.sort_unstable();
    edges.dedup_by(|later, kept| {
        let same = later.0 == kept.0 && later.1 == kept.1;
        if same {
            kept.2 |= later.2;
        }
        same
    });
    #[cfg(test)]
    shared_topology_trial::mutation_after_apply(triangles);
    edges
}

/// The edges to rescore after a collapse: `(low, high, known)`, ascending
/// and unique by edge; `known` edges lie on an active facet.
type RefreshEdges = SmallVec<[(u32, u32, bool); 24]>;

struct OutputBuild {
    mesh: Mesh,
    source_vertex_to_output: Vec<Option<u32>>,
    vertex_provenance: Vec<SimplifyVertexProvenance>,
    source_triangle_to_output: Vec<Option<u32>>,
    output_triangle_sources: Vec<u32>,
    removals: Vec<SimplifyTriangleRemoval>,
}

#[allow(clippy::too_many_arguments)]
fn build_output(
    source: &Mesh,
    vertices: Vec<VertexState>,
    triangles: Vec<TriangleState>,
    channels: ChannelState,
    mut cluster_parents: Vec<usize>,
    provenance_blends: Vec<ProvenanceBlend>,
    options: MeshSimplifyOptions,
    mut removals: Vec<SimplifyTriangleRemoval>,
) -> Result<OutputBuild> {
    let mut referenced = vec![false; vertices.len()];
    for triangle in triangles.iter().filter(|triangle| triangle.active) {
        for vertex in distinct_indices(triangle.indices) {
            referenced[vertex as usize] = true;
        }
    }
    let mut live_to_output = vec![None; vertices.len()];
    let mut output_positions = Vec::new();
    let mut vertex_provenance = Vec::new();
    let mut output_channels = Vec::new();
    let mut source_vertex_to_output = vec![None; source.vertex_count()];
    for (index, vertex) in vertices.iter().enumerate() {
        if !vertex.active || (options.compact_unreferenced_vertices && !referenced[index]) {
            continue;
        }
        let output = checked_public_id(output_positions.len(), "output vertex")?;
        live_to_output[index] = Some(output);
        debug_assert_eq!(
            round_to_mesh_position(vertex.position),
            Some(vertex.position)
        );
        output_positions.push(vertex.position.to_array().map(|value| value as f32));
        output_channels.push(channels.vertex(index));
        vertex_provenance.push(SimplifyVertexProvenance {
            output_vertex: output,
            representative_source_vertex: checked_public_id(index, "representative source vertex")?,
            source_vertices: Vec::new(),
            contributions: expand_contributions(
                vertex.provenance_node,
                source.vertex_count(),
                &provenance_blends,
            )?,
        });
    }
    resolve_cluster_roots(&mut cluster_parents);
    for (source_vertex, mapping) in source_vertex_to_output.iter_mut().enumerate() {
        let representative = cluster_parents[source_vertex];
        let Some(output) = live_to_output[representative] else {
            continue;
        };
        *mapping = Some(output);
        vertex_provenance[output as usize]
            .source_vertices
            .push(checked_public_id(source_vertex, "source vertex")?);
    }
    let mut output_triangles = Vec::new();
    let mut output_triangle_sources = Vec::new();
    let mut source_triangle_to_output = vec![None; source.triangle_count()];
    for triangle in triangles.iter().filter(|triangle| triangle.active) {
        let output = checked_public_id(output_triangles.len(), "output triangle")?;
        output_triangles.push(triangle.indices.map(|vertex| {
            live_to_output[vertex as usize].expect("every active triangle vertex must be emitted")
        }));
        output_triangle_sources.push(triangle.source);
        source_triangle_to_output[triangle.source as usize] = Some(output);
    }
    let attributes = channels_to_attributes(source.attributes(), &output_channels);
    let materials = source.triangle_materials().map(|values| {
        output_triangle_sources
            .iter()
            .map(|&triangle| values[triangle as usize])
            .collect::<Vec<_>>()
    });
    removals.sort_unstable_by_key(|entry| entry.source_triangle);
    let mesh =
        Mesh::new_with_attributes(output_positions, output_triangles, attributes, materials)?;
    Ok(OutputBuild {
        mesh,
        source_vertex_to_output,
        vertex_provenance,
        source_triangle_to_output,
        output_triangle_sources,
        removals,
    })
}

/// [`build_output`] with its per-vertex work in parallel; the result is the
/// same value. Output vertices are numbered by the same sequential scan;
/// each kept vertex's contributions and absorbed source vertices are pure
/// functions of the final collapse state (the cluster roots come from one
/// ascending pass, see [`resolve_cluster_roots`]); the absorbed source vertices
/// are grouped by a counting sort in ascending source order, the order the
/// sequential pushes produce; errors are reported for the first vertex in
/// order, as the sequential loop would.
#[allow(clippy::too_many_arguments)]
fn build_output_parallel(
    source: &Mesh,
    vertices: Vec<VertexState>,
    triangles: Vec<TriangleState>,
    channels: ChannelState,
    cluster_parents: Vec<usize>,
    provenance_blends: Vec<ProvenanceBlend>,
    options: MeshSimplifyOptions,
    mut removals: Vec<SimplifyTriangleRemoval>,
) -> Result<OutputBuild> {
    let mut referenced = vec![false; vertices.len()];
    for triangle in triangles.iter().filter(|triangle| triangle.active) {
        for vertex in distinct_indices(triangle.indices) {
            referenced[vertex as usize] = true;
        }
    }
    let mut live_to_output = vec![None; vertices.len()];
    let mut kept = Vec::new();
    for (index, vertex) in vertices.iter().enumerate() {
        if !vertex.active || (options.compact_unreferenced_vertices && !referenced[index]) {
            continue;
        }
        live_to_output[index] = Some(checked_public_id(kept.len(), "output vertex")?);
        kept.push(index);
    }
    drop(referenced);
    // Source vertex -> output vertex through its cluster root (one
    // ascending pass, linear in the vertex count however long the chains).
    let mut cluster_roots = cluster_parents;
    resolve_cluster_roots(&mut cluster_roots);
    let source_vertex_to_output = map_indices(source.vertex_count(), |source_vertex| {
        live_to_output[cluster_roots[source_vertex]]
    });
    drop(cluster_roots);
    // Counting sort of the source vertices by output vertex, ascending.
    let mut starts = vec![0_usize; kept.len() + 1];
    for output in source_vertex_to_output.iter().flatten() {
        starts[*output as usize + 1] += 1;
    }
    for index in 0..kept.len() {
        starts[index + 1] += starts[index];
    }
    let mut cursor = starts.clone();
    let mut grouped = vec![0_usize; starts[kept.len()]];
    for (source_vertex, output) in source_vertex_to_output.iter().enumerate() {
        if let Some(output) = output {
            grouped[cursor[*output as usize]] = source_vertex;
            cursor[*output as usize] += 1;
        }
    }
    drop(cursor);
    let provenance = map_indices(kept.len(), |output| -> Result<SimplifyVertexProvenance> {
        let index = kept[output];
        let representative_source_vertex =
            checked_public_id(index, "representative source vertex")?;
        let contributions = expand_contributions(
            vertices[index].provenance_node,
            source.vertex_count(),
            &provenance_blends,
        )?;
        let mut source_vertices = Vec::with_capacity(starts[output + 1] - starts[output]);
        for &source_vertex in &grouped[starts[output]..starts[output + 1]] {
            source_vertices.push(checked_public_id(source_vertex, "source vertex")?);
        }
        Ok(SimplifyVertexProvenance {
            output_vertex: output as u32,
            representative_source_vertex,
            source_vertices,
            contributions,
        })
    });
    // The sequential loop fails on the first vertex in order whose
    // contributions fail (the source-vertex IDs were validated on entry).
    let mut vertex_provenance = Vec::with_capacity(provenance.len());
    for entry in provenance {
        vertex_provenance.push(entry?);
    }
    drop(grouped);
    drop(starts);
    let output_positions = kept
        .iter()
        .map(|&index| {
            debug_assert_eq!(
                round_to_mesh_position(vertices[index].position),
                Some(vertices[index].position)
            );
            vertices[index]
                .position
                .to_array()
                .map(|value| value as f32)
        })
        .collect::<Vec<_>>();
    let output_channels = kept
        .iter()
        .map(|&index| channels.vertex(index))
        .collect::<Vec<_>>();
    let mut output_triangles = Vec::new();
    let mut output_triangle_sources = Vec::new();
    let mut source_triangle_to_output = vec![None; source.triangle_count()];
    for triangle in triangles.iter().filter(|triangle| triangle.active) {
        let output = checked_public_id(output_triangles.len(), "output triangle")?;
        output_triangles.push(triangle.indices.map(|vertex| {
            live_to_output[vertex as usize].expect("every active triangle vertex must be emitted")
        }));
        output_triangle_sources.push(triangle.source);
        source_triangle_to_output[triangle.source as usize] = Some(output);
    }
    let attributes = channels_to_attributes(source.attributes(), &output_channels);
    let materials = source.triangle_materials().map(|values| {
        output_triangle_sources
            .iter()
            .map(|&triangle| values[triangle as usize])
            .collect::<Vec<_>>()
    });
    // Source triangles are removed at most once: the keys are unique, so
    // any sort gives this order.
    sort_parallel_by_key(&mut removals, |entry| entry.source_triangle);
    let mesh =
        Mesh::new_with_attributes(output_positions, output_triangles, attributes, materials)?;
    Ok(OutputBuild {
        mesh,
        source_vertex_to_output,
        vertex_provenance,
        source_triangle_to_output,
        output_triangle_sources,
        removals,
    })
}

/// Replaces every cluster parent with its cluster root, in one ascending
/// pass. Every link is `parent[high] = low` with `low < high` (a collapse
/// keeps its lower endpoint), so a vertex's parent has a smaller index and is
/// already resolved to its root when the vertex is reached. This gives the
/// same roots as walking (or path-compressing) every chain, in O(n).
fn resolve_cluster_roots(parents: &mut [usize]) {
    for vertex in 0..parents.len() {
        let parent = parents[vertex];
        debug_assert!(parent <= vertex, "cluster links point to lower slots");
        parents[vertex] = parents[parent];
    }
}

fn expand_contributions(
    root: usize,
    source_vertex_count: usize,
    blends: &[ProvenanceBlend],
) -> Result<Vec<SimplifyVertexContribution>> {
    let mut stack = SmallVec::<[(usize, f64); 16]>::new();
    let mut expanded = Vec::new();
    stack.push((root, 1.0));
    while let Some((node, weight)) = stack.pop() {
        if !weight.is_finite() {
            return Err(invalid(
                "provenance interpolation produced a non-finite weight",
            ));
        }
        if weight == 0.0 {
            continue;
        }
        if node < source_vertex_count {
            expanded.push(SimplifyVertexContribution {
                source_vertex: checked_public_id(node, "contributing source vertex")?,
                weight,
            });
        } else {
            let blend = blends[node - source_vertex_count];
            stack.push((blend.right, weight * blend.right_weight));
            stack.push((blend.left, weight * (1.0 - blend.right_weight)));
        }
    }
    expanded.sort_unstable_by_key(|entry| entry.source_vertex);
    Ok(expanded)
}

fn channels_to_attributes(source: &MeshAttributes, channels: &[VertexChannels]) -> MeshAttributes {
    MeshAttributes {
        normals: source.normals.as_ref().map(|_| {
            channels
                .iter()
                .map(|channel| {
                    normalized_or_zero(channel.normal.unwrap_or(DVec3::ZERO))
                        .to_array()
                        .map(|value| value as f32)
                })
                .collect()
        }),
        tangents: source.tangents.as_ref().map(|_| {
            channels
                .iter()
                .map(|channel| {
                    let raw = channel.tangent.unwrap_or([0.0; 4]);
                    let direction = normalized_or_zero(DVec3::new(raw[0], raw[1], raw[2]));
                    [
                        direction.x as f32,
                        direction.y as f32,
                        direction.z as f32,
                        if raw[3] < 0.0 { -1.0 } else { 1.0 },
                    ]
                })
                .collect()
        }),
        tex_coords_0: source.tex_coords_0.as_ref().map(|_| {
            channels
                .iter()
                .map(|channel| {
                    channel
                        .tex_coord
                        .unwrap_or([0.0; 2])
                        .map(|value| value as f32)
                })
                .collect()
        }),
        colors_0: source.colors_0.as_ref().map(|_| {
            channels
                .iter()
                .map(|channel| channel.color.unwrap_or([0.0; 4]).map(|value| value as f32))
                .collect()
        }),
    }
}

fn source_displacement(source: &Mesh, output: &OutputBuild) -> (f64, f64) {
    let mut maximum = 0.0_f64;
    let mut squared_sum = 0.0_f64;
    let mut count = 0_usize;
    for (source_vertex, mapped) in output.source_vertex_to_output.iter().enumerate() {
        let Some(output_vertex) = mapped else {
            continue;
        };
        let source_position = DVec3::from_array(source.vertices()[source_vertex].map(f64::from));
        let distance = source_position.distance(DVec3::from_array(
            output.mesh.vertices()[*output_vertex as usize].map(f64::from),
        ));
        maximum = maximum.max(distance);
        squared_sum += distance * distance;
        count += 1;
    }
    let rms = if count == 0 {
        0.0
    } else {
        (squared_sum / count as f64).sqrt()
    };
    (maximum, rms)
}

fn geometric_integrals(mesh: &Mesh) -> (f64, f64) {
    let mut area = 0.0;
    let mut volume = 0.0;
    for &[a, b, c] in mesh.triangles() {
        let pa = dposition(mesh, a);
        let pb = dposition(mesh, b);
        let pc = dposition(mesh, c);
        area += (pb - pa).cross(pc - pa).length() * 0.5;
        volume += pa.dot(pb.cross(pc)) / 6.0;
    }
    (area, volume)
}

fn triangle_is_degenerate([a, b, c]: [DVec3; 3]) -> bool {
    let mut points = [a, b, c];
    if points.iter().any(|point| !point.is_finite()) {
        return true;
    }
    points.sort_by(|left, right| {
        left.x
            .total_cmp(&right.x)
            .then_with(|| left.y.total_cmp(&right.y))
            .then_with(|| left.z.total_cmp(&right.z))
    });
    let [a, b, c] = points;
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;
    let longest_squared = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    if !longest_squared.is_finite() || longest_squared <= 0.0 {
        return true;
    }
    let scale = longest_squared.sqrt();
    let normalized_cross = (ab / scale).cross(ac / scale);
    !normalized_cross.is_finite() || normalized_cross.length_squared() <= 1.0e-12
}

#[cfg(not(test))]
fn build_face_map(_triangles: &[TriangleState]) -> LiveFaceMap {
    LiveFaceMap
}

#[cfg(not(test))]
fn erase_face(_map: &mut LiveFaceMap, _key: [u32; 3], _triangle: usize) {}

#[cfg(not(test))]
fn insert_face(_map: &mut LiveFaceMap, _key: [u32; 3], _triangle: usize) {}

/// Whether an active face outside `affected` has the remapped key (never, by
/// the incidence argument on [`LiveFaceMap`]).
#[cfg(not(test))]
fn outside_duplicate(_map: &LiveFaceMap, _key: [u32; 3], _affected: &[usize]) -> bool {
    false
}

#[cfg(test)]
fn outside_duplicate(map: &LiveFaceMap, key: [u32; 3], affected: &[usize]) -> bool {
    let found = map.get(&key).is_some_and(|indices| {
        indices
            .iter()
            .any(|index| affected.binary_search(index).is_err())
    });
    debug_assert!(!found, "live facet outside the affected union");
    found
}

#[cfg(test)]
fn insert_face(map: &mut LiveFaceMap, key: [u32; 3], triangle: usize) {
    face_map_shadow::insert();
    let face_uses = map.entry(key).or_default();
    if let Err(index) = face_uses.binary_search(&triangle) {
        face_uses.insert(index, triangle);
    }
}

#[cfg(test)]
fn build_face_map(triangles: &[TriangleState]) -> HashMap<[u32; 3], FaceUses> {
    let mut result: HashMap<[u32; 3], FaceUses> = HashMap::with_capacity(triangles.len());
    for (index, triangle) in triangles.iter().enumerate() {
        result
            .entry(face_key(triangle.indices))
            .or_default()
            .push(index);
    }
    result
}

#[cfg(test)]
fn erase_face(map: &mut HashMap<[u32; 3], FaceUses>, key: [u32; 3], triangle: usize) {
    face_map_shadow::erase();
    if let Some(indices) = map.get_mut(&key) {
        if let Ok(index) = indices.binary_search(&triangle) {
            indices.remove(index);
        }
        if indices.is_empty() {
            map.remove(&key);
        }
    }
}

/// The sorted union of two sorted, duplicate-free slices.
fn merge_sorted_unique(left: &[usize], right: &[usize], out: &mut SmallVec<[usize; 32]>) {
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            Ordering::Less => {
                out.push(left[i]);
                i += 1;
            }
            Ordering::Greater => {
                out.push(right[j]);
                j += 1;
            }
            Ordering::Equal => {
                out.push(left[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&left[i..]);
    out.extend_from_slice(&right[j..]);
}

/// The shared faces appear in both endpoint rows. After collapsing the edge,
/// each face present in just one old row belongs to the surviving endpoint.
fn merge_short_closed_rows(kept: &mut Vec<usize>, retired: &[usize]) {
    let mut faces = [0usize; 12];
    let (mut i, mut j, mut written) = (0, 0, 0);
    while i < kept.len() && j < retired.len() {
        match kept[i].cmp(&retired[j]) {
            Ordering::Less => {
                faces[written] = kept[i];
                written += 1;
                i += 1;
            }
            Ordering::Greater => {
                faces[written] = retired[j];
                written += 1;
                j += 1;
            }
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    let tail = if i < kept.len() { &kept[i..] } else { &retired[j..] };
    let len = written + tail.len();
    faces[written..len].copy_from_slice(tail);
    kept.resize(len, 0);
    kept.copy_from_slice(&faces[..len]);
}

fn erase_sorted(values: &mut Vec<usize>, value: usize) {
    if let Ok(index) = values.binary_search(&value) {
        values.remove(index);
    }
}

/// Inserts the sorted, unique `inserted` (none of them already in `values`)
/// into the sorted `values` by one backward merge.
fn insert_sorted_batch(values: &mut Vec<usize>, inserted: &[usize]) {
    debug_assert!(inserted.windows(2).all(|pair| pair[0] < pair[1]));
    debug_assert!(inserted.iter().all(|value| values.binary_search(value).is_err()));
    let (mut read, mut pending) = (values.len(), inserted.len());
    values.resize(values.len() + inserted.len(), 0);
    let mut write = values.len();
    while pending > 0 {
        write -= 1;
        if read > 0 && values[read - 1] > inserted[pending - 1] {
            read -= 1;
            values[write] = values[read];
        } else {
            pending -= 1;
            values[write] = inserted[pending];
        }
    }
}

#[cfg(test)]
fn insert_sorted_unique(values: &mut Vec<usize>, value: usize) {
    if let Err(index) = values.binary_search(&value) {
        values.insert(index, value);
    }
}

fn edge_key(a: u32, b: u32) -> u64 {
    let (low, high) = sorted_edge(a, b);
    (u64::from(low) << 32) | u64::from(high)
}

fn edge_from_key(key: u64) -> (u32, u32) {
    ((key >> 32) as u32, key as u32)
}

fn sorted_edge(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

fn face_key(mut triangle: [u32; 3]) -> [u32; 3] {
    triangle.sort_unstable();
    triangle
}

fn geometric_face_key(mesh: &Mesh, triangle: [u32; 3]) -> [[u32; 3]; 3] {
    let mut key = triangle.map(|vertex| {
        mesh.vertices()[vertex as usize].map(|value| if value == 0.0 { 0 } else { value.to_bits() })
    });
    key.sort_unstable();
    key
}

fn directed_edges([a, b, c]: [u32; 3]) -> [(u32, u32); 3] {
    [(a, b), (b, c), (c, a)]
}

fn distinct_indices(mut indices: [u32; 3]) -> impl Iterator<Item = u32> {
    indices.sort_unstable();
    let mut previous = None;
    indices.into_iter().filter(move |&value| {
        let distinct = previous != Some(value);
        previous = Some(value);
        distinct
    })
}

fn dposition(mesh: &Mesh, index: u32) -> DVec3 {
    DVec3::from_array(mesh.vertices()[index as usize].map(f64::from))
}

#[cfg(test)]
#[path = "simplify_contract_tests.rs"]
mod contract_tests;

#[cfg(test)]
#[path = "simplify_queue_census.rs"]
mod queue_census;

#[cfg(test)]
#[path = "simplify_face_map_shadow.rs"]
mod face_map_shadow;

// Runtime integration lost its full-query A/B; retain primitive regression
// coverage only. This module is absent from production library builds.
#[cfg(test)]
#[path = "simplify_indexed_queue_trial.rs"]
mod indexed_queue_trial;

#[cfg(test)]
mod internal_tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn four_ary_candidate_queue_pops_exactly_the_binary_heap_sequence() {
        // The default tiers, and tiny hot limits that demote and refill the
        // cold tier constantly (thresholds among many ties and duplicates).
        for hot_limit in [CandidateQueue::HOT_LIMIT, 1, 2, 3, 8, 64] {
            for with_run in [false, true] {
                queue_matches_binary_heap(hot_limit, with_run);
            }
        }
    }

    fn queue_matches_binary_heap(hot_limit: usize, with_run: bool) {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ hot_limit as u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        let costs = [0.0, -0.0, 1.0, 0.5, 1.0e-300, 2.0, f64::MAX];
        let mut random_candidate = || Candidate {
            low: next() % 6,
            high: next() % 6,
            low_version: next() % 2,
            high_version: next() % 2,
            cost: costs[next() as usize % costs.len()],
            edge_length_squared: costs[next() as usize % 3],
        };
        let mut queue = CandidateQueue::with_hot_limit(hot_limit, 0, with_run);
        let mut reference = std::collections::BinaryHeap::new();
        if with_run {
            for _ in 0..500 {
                let candidate = random_candidate();
                queue.push(candidate.clone());
                reference.push(candidate);
            }
            queue.seal_initial(false);
        }
        let mut choice = 0x2545_F491_4F6C_DD1D_u64;
        for round in 0..20_000 {
            choice ^= choice << 13;
            choice ^= choice >> 7;
            choice ^= choice << 17;
            // Few distinct values force many ties and identical duplicates.
            if choice % 3 != 0 || queue.len() == 0 {
                let candidate = random_candidate();
                queue.push(candidate.clone());
                reference.push(candidate);
            } else {
                assert_eq!(
                    queue.pop(),
                    reference.pop(),
                    "round {round}, hot limit {hot_limit}"
                );
            }
            assert_eq!(queue.len(), reference.len());
        }
        while let Some(expected) = reference.pop() {
            assert_eq!(queue.pop(), Some(expected));
        }
        assert_eq!(queue.pop(), None);
    }

    #[test]
    fn concurrent_setup_and_parallel_scoring_equal_the_sequential_reference() {
        let sphere = primitives::deformed_sphere(1.0, 128, 72).unwrap();
        let (w, h) = (150u32, 61u32);
        let grid = Mesh::new(
            (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                        [u, v, 0.08 * (u * 9.0).sin() * (v * 7.0).cos()]
                    })
                })
                .collect(),
            (0..h - 1)
                .flat_map(|y| {
                    (0..w - 1).flat_map(move |x| {
                        let a = y * w + x;
                        [[a, a + 1, a + w], [a + 1, a + w + 1, a + w]]
                    })
                })
                .collect(),
        )
        .unwrap();
        for source in [&sphere, &grid] {
            assert!(source.triangle_count() >= PARALLEL_SETUP_TRIANGLES);
            for options in [
                MeshSimplifyOptions::triangle_ratio(0.3),
                MeshSimplifyOptions {
                    placement: SimplifyPlacement::Unconstrained,
                    ..MeshSimplifyOptions::triangle_ratio(0.5)
                },
                MeshSimplifyOptions {
                    maximum_quadric_error: Some(1.0e-6),
                    boundary: SimplifyBoundaryPolicy::Allow,
                    ..MeshSimplifyOptions::triangle_ratio(0.2)
                },
            ] {
                let concurrent = simplify_mesh(source, options);
                SEQUENTIAL_SETUP.with(|forced| forced.set(true));
                let sequential = simplify_mesh(source, options);
                SEQUENTIAL_SETUP.with(|forced| forced.set(false));
                let (concurrent, sequential) = (concurrent.unwrap(), sequential.unwrap());
                assert_eq!(concurrent.mesh, sequential.mesh);
                assert_eq!(concurrent.report, sequential.report);
            }
        }
    }

    #[test]
    fn lookahead_speculation_equals_the_sequential_loop() {
        let quantized = {
            let sphere = primitives::deformed_sphere(1.0, 40, 24).unwrap();
            let vertices = sphere
                .vertices()
                .iter()
                .map(|p| p.map(|c| (c * 8.0).round() / 8.0))
                .collect();
            Mesh::new(vertices, sphere.triangles().to_vec()).unwrap()
        };
        let meshes = [
            primitives::deformed_sphere(1.0, 48, 30).unwrap(),
            quantized,
            closed_torus(36, 14),
        ];
        let d = MeshSimplifyOptions::default();
        for source in &meshes {
            let n = source.triangle_count();
            for options in [
                MeshSimplifyOptions::triangle_ratio(0.2),
                MeshSimplifyOptions::triangle_ratio(0.01),
                MeshSimplifyOptions::triangle_count(n / 2 + 1),
                MeshSimplifyOptions::triangle_count(1),
                MeshSimplifyOptions {
                    placement: SimplifyPlacement::Unconstrained,
                    ..MeshSimplifyOptions::triangle_ratio(0.1)
                },
                MeshSimplifyOptions {
                    maximum_normal_deviation_radians: 0.08,
                    minimum_triangle_area: 1.0e-4,
                    ..MeshSimplifyOptions::triangle_ratio(0.05)
                },
                MeshSimplifyOptions {
                    maximum_quadric_error: Some(1.0e-5),
                    ..MeshSimplifyOptions::triangle_ratio(0.05)
                },
                MeshSimplifyOptions {
                    attributes: SimplifyAttributePolicy::KeepRepresentative,
                    ..d
                },
            ] {
                let reference = simplify_mesh(source, options).unwrap();
                for batch in [1, 2, 3, 17, 512, 2048] {
                    LOOKAHEAD_BATCH.with(|forced| forced.set(Some(batch)));
                    let speculated = simplify_mesh(source, options);
                    LOOKAHEAD_BATCH.with(|forced| forced.set(None));
                    let speculated = speculated.unwrap();
                    assert_eq!(speculated.mesh, reference.mesh, "batch {batch} {options:?}");
                    assert_eq!(speculated.report, reference.report, "batch {batch} {options:?}");
                }
            }
        }
    }

    #[test]
    fn sorted_fan_edits_and_duplicate_scan_match_the_elementwise_ones() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..200 {
            let mut values = (0..(next() % 40) as usize)
                .map(|_| (next() % 200) as usize)
                .collect::<Vec<_>>();
            values.sort_unstable();
            values.dedup();
            let mut inserted = (0..(next() % 60) as usize)
                .map(|_| (next() % 200) as usize)
                .filter(|value| values.binary_search(value).is_err())
                .collect::<Vec<_>>();
            inserted.sort_unstable();
            inserted.dedup();
            let mut elementwise = values.clone();
            for &value in &inserted {
                insert_sorted_unique(&mut elementwise, value);
            }
            insert_sorted_batch(&mut values, &inserted);
            assert_eq!(values, elementwise);
        }
        // The first repeated remapped key, against the sequential scan.
        for _ in 0..300 {
            let count = 1 + (next() % 70) as usize;
            let triangles = (0..count)
                .map(|_| TriangleState {
                    indices: [0, 1, 2].map(|_| (next() % 7) as u32),
                    active: true,
                    source: 0,
                })
                .collect::<Vec<_>>();
            let affected = (0..count).collect::<Vec<_>>();
            let removed = (0..count)
                .filter(|_| next() % 9 == 0)
                .collect::<SmallVec<[usize; 2]>>();
            let candidate = ResolvedCandidate {
                low: 1,
                high: 4,
                position: DVec3::ZERO,
                edge_parameter: 0.0,
                cost: 0.0,
            };
            let mut seen = Vec::new();
            let mut expected = None;
            for (position, &triangle) in affected.iter().enumerate() {
                if removed.contains(&triangle) {
                    continue;
                }
                let key = face_key(triangles[triangle].indices.map(|vertex| {
                    if vertex == candidate.high { candidate.low } else { vertex }
                }));
                if seen.contains(&key) {
                    expected = Some(position);
                    break;
                }
                seen.push(key);
            }
            assert_eq!(
                first_repeated_face(&affected, &removed, &candidate, &triangles),
                expected
            );
        }
    }

    const CHAIN_4X240_R001: u64 = 0x26362c122200a426;
    const CHAIN_4X240_ALLOW: u64 = 0x7a76b62fb6e38c45;
    const CHAIN_5X160_R001: u64 = 0xaf498e888c158a06;
    const CHAIN_5X160_ALLOW: u64 = 0x4332b916a13f8477;

    /// Flat strip whose collapses chain: each row's survivor absorbs the
    /// row, so one-rings grow to hundreds of facets (the large-one-ring
    /// paths). The hashes are those of the round-3 code (`b45b3736`).
    #[test]
    fn chain_strip_results_are_unchanged() {
        fn chain_strip(rows: u32, cols: u32) -> Mesh {
            let mut xs = Vec::new();
            let mut x = 0_u32;
            for k in 0..cols {
                xs.push(x as f32);
                x += cols + 1 - k;
            }
            let mut vertices = Vec::new();
            for r in 0..rows {
                for c in 0..cols {
                    vertices.push([xs[c as usize], (r * 10 * cols) as f32, 0.0]);
                }
            }
            let mut triangles = Vec::new();
            for r in 0..rows - 1 {
                for c in 0..cols - 1 {
                    let a = r * cols + c;
                    triangles.push([a, a + 1, a + cols]);
                    triangles.push([a + 1, a + cols + 1, a + cols]);
                }
            }
            Mesh::new(vertices, triangles).unwrap()
        }
        fn fnv(text: &str) -> u64 {
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for &byte in text.as_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
            hash
        }
        let allow = MeshSimplifyOptions {
            target: SimplifyTarget::TriangleRatio(0.001),
            boundary: SimplifyBoundaryPolicy::Allow,
            ..MeshSimplifyOptions::default()
        };
        for ((rows, cols), options, expected) in [
            ((4, 240), MeshSimplifyOptions::triangle_ratio(0.01), CHAIN_4X240_R001),
            ((4, 240), allow, CHAIN_4X240_ALLOW),
            ((5, 160), MeshSimplifyOptions::triangle_ratio(0.01), CHAIN_5X160_R001),
            ((5, 160), allow, CHAIN_5X160_ALLOW),
        ] {
            let result = simplify_mesh(&chain_strip(rows, cols), options).unwrap();
            // The reference hashes predate the mesh's lazy `sliver_margin`
            // cache (exact Boolean round three). It is never filled here, so
            // dropping its `Debug` entry leaves the text the hashes were
            // taken from: mesh data, reports and the other caches.
            let text = format!("{result:?}");
            let uninit = "sliver_margin: OnceLock(<uninit>), ";
            assert!(text.contains(uninit), "sliver_margin cache filled");
            let text = text.replace(uninit, "");
            assert_eq!(fnv(&text), expected, "{rows}x{cols} {options:?}");
        }
    }

    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    #[test]
    fn short_closed_validation_matches_the_full_edge_check() {
        use CollapseRejection::{Area, Duplicate, Normal, Policy, TargetOvershoot};
        use std::mem::discriminant;

        // The square bipyramid has a legal pole-to-equator collapse.
        // In the triangular bipyramid an equator edge has an extra common
        // neighbor. The tetrahedron would retain two copies of one face.
        let poles = [[0., 0., 1.], [0., 0., -1.]];
        let bipyramid = |ring: &[[f32; 3]]| {
            let vertices = [poles.as_slice(), ring].concat();
            let mut faces = Vec::new();
            for i in 0..ring.len() as u32 {
                let j = (i + 1) % ring.len() as u32;
                faces.push([0, 2 + i, 2 + j]);
                faces.push([1, 2 + j, 2 + i]);
            }
            Mesh::new(vertices, faces).unwrap()
        };
        let square = bipyramid(&[[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]]);
        let triangle = bipyramid(&[[1., 0., 0.], [0., 1., 0.], [-1., -1., 0.]]);
        let tetrahedron = Mesh::new(
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        ).unwrap();
        for (mesh, [low, high], point, target, rejection) in [
            (&square, [0, 2], [0.5, 0., 0.5], 6, None),
            (&square, [0, 2], [0., 1., 0.], 6, Some(Area)),
            (&square, [0, 2], [-2., 0., -1.], 6, Some(Normal)),
            (&square, [0, 2], [0.5, 0., 0.5], 7, Some(TargetOvershoot)),
            (&triangle, [2, 3], [0.5, 0.5, 0.], 4, Some(Policy)),
            (&tetrahedron, [0, 1], [0.5, 0., 0.], 2, Some(Duplicate)),
        ] {
            let candidate = ResolvedCandidate {
                low, high, position: DVec3::from_array(point), edge_parameter: 0.5, cost: 0.,
            };
            let vertices = make_vertices(mesh);
            let rows = build_vertex_triangles_with(mesh, false);
            let triangles: Vec<_> = mesh.triangles().iter().enumerate().map(|(source, &indices)| {
                TriangleState { source: source as u32, active: true, indices }
            }).collect();
            assert_eq!(
                short_closed_plan(&candidate, &vertices, &triangles, &rows).is_some(),
                rejection.is_none() || matches!(rejection, Some(TargetOvershoot)),
            );
            let map = build_face_map(&triangles);
            let locked = vec![false; vertices.len()];
            let loci = LiveConstraintLoci { by_vertex: vec![ConstraintLoci::default(); vertices.len()] };
            let check = |materials| {
                let mut trace = ValidationTrace::default();
                let result = validate_collapse::<false>(
                    &candidate, target, Some(triangles.len()), &mut trace, &vertices, &triangles,
                    &rows, &map, &locked, &loci, true, false, materials, MeshSimplifyOptions::default(),
                ).map(|p| {
                    assert!(!p.loci.boundary && !p.loci.non_manifold && !p.loci.orientation_conflict);
                    (p.removed, p.remapped, p.touched_vertices)
                }).map_err(|reason| discriminant(&reason));
                (trace.removes_at_overshoot_check, trace.read_neighbor_rows, result)
            };
            // Uniform materials add no seam and force the ordinary validator.
            let full = vec![0; triangles.len()];
            let direct = check(None);
            assert_eq!(direct, check(Some(&full)));
            assert_eq!(direct.2.err(), rejection.as_ref().map(discriminant));
        }
    }

    #[test]
    fn serial_source_cycles_match_hashed_incidence_and_fan_search() {
        fn compare(mesh: &Mesh, eligible: bool) {
            let incident = build_vertex_triangles(mesh);
            let (fan, closed) = serial_source_fans(mesh, &incident);
            assert_eq!(fan, disconnected_fan_vertices(mesh, &incident));
            let seams = coincident_vertex_seams(mesh);
            assert_eq!(closed && !seams.iter().any(|&v| v), eligible);
            let fast = TopologyScan::new_with_fans(mesh, &seams, closed.then_some(incident.as_slice()));
            let reference = TopologyScan::new(mesh, &seams);
            assert_eq!(fast.report, reference.report);
            assert_eq!(fast.report.signed_volume.to_bits(), reference.report.signed_volume.to_bits());
            assert_eq!(fast.has_self_edge, reference.has_self_edge);
            assert_eq!(fast.edges, reference.edges);
            assert_eq!(fast.boundary, reference.boundary);
            assert_eq!(fast.non_manifold, reference.non_manifold);
            assert_eq!(fast.orientation_conflict, reference.orientation_conflict);
            assert_eq!(fast.material_seam, reference.material_seam);
            assert_eq!(fast.degenerate, reference.degenerate);
        }
        for degree in [8, 9, 16, 17, 32, 64, 65] {
            let sphere = primitives::deformed_sphere(1.0, degree, 8).unwrap();
            compare(&sphere, degree <= 64);
            let mut points = sphere.vertices().to_vec();
            let mut faces = sphere.triangles().to_vec();
            faces.reverse();
            for (i, face) in faces.iter_mut().enumerate() {
                face.rotate_left(i % 3);
            }
            compare(&Mesh::new(points.clone(), faces.clone()).unwrap(), degree <= 64);
            points.push(points[0]);
            compare(&Mesh::new(points.clone(), faces.clone()).unwrap(), false);
            points.pop();
            faces[0].swap(1, 2);
            compare(&Mesh::new(points.clone(), faces.clone()).unwrap(), false);
            faces.push(faces[0]);
            compare(&Mesh::new(points, faces).unwrap(), false);
        }
        // Two watertight components pinched at one vertex have balanced
        // edge uses but a disconnected link at their shared vertex.
        let points = vec![
            [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
            [-1., 0., 0.], [0., -1., 0.], [0., 0., -1.],
        ];
        let faces = vec![
            [0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2],
            [0, 4, 5], [0, 5, 6], [0, 6, 4], [4, 6, 5],
        ];
        compare(&Mesh::new(points, faces).unwrap(), false);
    }

    #[test]
    fn source_area_guard_implies_both_geometry_checks() {
        for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, f32::MAX] {
            for height in [0.0, 1.0e-7, 1.0e-6, 0.0005, 0.001, 0.5, 1.0] {
                let points = [[-0.0, 0.0, 0.0], [scale, 0.0, 0.0], [scale * 0.5, scale * height, 0.0]];
                for ids in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                    let corners = ids.map(|i| points[i]);
                    let [a, b, c] = corners.map(|p| DVec3::from_array(p.map(f64::from)));
                    if well_shaped_source_face(a, b, c) {
                        assert!(!triangle_is_degenerate([a, b, c]));
                        assert!(!crate::topology::triangle_is_degenerate_coordinates(corners));
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_priorities_equal_scalar_scores_at_mesh_precision() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
        let mut vertices = make_vertices(&mesh);
        accumulate_source_quadrics(&mesh, &mut vertices);
        let tiny = f64::from(f32::from_bits(1));
        let big = f64::from(f32::MAX);
        for scale in [0.0, tiny, big, 1.0e-10_f32 as f64] {
            let mut state = vertices[0].clone();
            state.position = DVec3::new(-scale, scale, -0.0);
            state.quadric = Quadric::plane(DVec3::X, scale, scale * scale);
            vertices.push(state);
        }
        for i in 0..vertices.len() {
            let a = std::array::from_fn(|j| &vertices[(i + j) % vertices.len()]);
            let b = std::array::from_fn(|j| &vertices[(i * 13 + j * 7) % vertices.len()]);
            // SAFETY: detected AVX above.
            let costs = unsafe { four_priorities(a, b) };
            for j in 0..4 {
                let q = a[j].quadric + b[j].quadric;
                let scalar = constrained_priority(q, a[j].position, b[j].position).unwrap();
                assert_eq!(costs[j].to_bits(), scalar.to_bits());
            }
        }
    }

    #[test]
    fn short_initial_run_preserves_full_candidate_order() {
        let mut state = 0x448c_de02_cbd0_423e_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for count in [1, 511, 512, 1440, u16::MAX as usize] {
            let mut queue = CandidateQueue::collecting_initial(count);
            for i in 0..count {
                let cost = match i % 7 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::from_bits(1.0_f64.to_bits() | (next() & 0xffff_ffff)),
                    _ => f64::from_bits(next()),
                };
                queue.initial.push(Candidate {
                    low: i as u32,
                    high: next() as u32,
                    low_version: 0,
                    high_version: 0,
                    cost,
                    edge_length_squared: f64::from_bits(next()),
                });
            }
            let mut expected = queue.initial.clone();
            expected.sort_unstable();
            queue.seal_short_run(&mut vec![(0, 0); count]);
            assert_eq!(queue.initial, expected);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_initial_scores_follow_the_scalar_edges_across_rayon_splits() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let mesh = closed_torus(64, 32);
        let mut vertices = make_vertices(&mesh);
        accumulate_source_quadrics(&mesh, &mut vertices);
        let mut edges: Vec<_> = mesh
            .triangles()
            .iter()
            .flat_map(|&face| directed_edges(face))
            .map(|(a, b)| sorted_edge(a, b))
            .collect();
        edges.sort_unstable();
        edges.dedup();
        let expected: Vec<_> = edges
            .iter()
            .map(|&(i, j)| {
                let a = &vertices[i as usize];
                let b = &vertices[j as usize];
                constrained_priority(a.quadric + b.quadric, a.position, b.position)
                    .unwrap()
                    .to_bits()
            })
            .collect();
        let check = || {
            // A Rayon split can cut through a group even when the final group is full.
            for n in (0..=5).chain(1023..=1027).chain(2047..=2051).chain(4095..=4111) {
                let scores = packed_initial_scores(&edges[..n], &vertices);
                assert!(scores.iter().map(|v| v.to_bits()).eq(expected[..n].iter().copied()),
                    "length {n}, workers {}", worker_threads());
            }
        };
        check();
        for workers in [1, 7] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            pool.install(check);
        }
    }

    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    #[test]
    fn packed_spokes_preserve_direction_version_and_partial_groups() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let mesh = closed_torus(32, 16);
        let mut vertices = make_vertices(&mesh);
        accumulate_source_quadrics(&mesh, &mut vertices);
        for (i, vertex) in vertices.iter_mut().enumerate() {
            vertex.version = (i as u32).wrapping_mul(37);
        }
        let (low, high) = (31u32, 47u32);
        let a = &vertices[low as usize];
        let b = &vertices[high as usize];
        let q = a.quadric + b.quadric;
        let (position, edge_parameter, cost) =
            best_position(q, a.position, b.position, SimplifyPlacement::EdgeConstrained).unwrap();
        let resolved = ResolvedCandidate { low, high, position, edge_parameter, cost };
        let kept_version = a.version + 1;
        for n in 0..=21u32 {
            let mut touched: Vec<_> = (0..n)
                .map(|i| if i % 2 == 0 { low - 1 - i / 2 } else { high + 1 + i / 2 })
                .collect();
            touched.extend([low, high]);
            for sorted in [false, true] {
                if sorted {
                    touched.sort_unstable();
                }
                let mut packed = RefreshScores::new();
                // SAFETY: AVX and OS support detected above.
                unsafe { packed_spokes(&resolved, q, &touched, &vertices, &mut packed) };
                assert_eq!(packed.len(), n as usize);
                let neighbors = touched.iter().copied().filter(|&v| v != low && v != high);
                for (other, spoke) in neighbors.zip(&packed) {
                    let v = &vertices[other as usize];
                    let (left, right, lv, rv, sum, start, end) = if other < low {
                        (other, low, v.version, kept_version, v.quadric + q, v.position, position)
                    } else {
                        (low, other, kept_version, v.version, q + v.quadric, position, v.position)
                    };
                    let actual = spoke.candidate(low, kept_version).unwrap();
                    assert_eq!((actual.low, actual.high), (left, right));
                    assert_eq!((actual.low_version, actual.high_version), (lv, rv));
                    assert_eq!(actual.edge_length_squared.to_bits(), (end - start).length_squared().to_bits());
                    let expected = constrained_priority(sum, start, end).unwrap();
                    assert_eq!(actual.cost.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[cfg(not(feature = "experimental-simplify-midpoint"))]
    #[test]
    fn explicit_priorities_and_errors_survive_serial_and_parallel_setup() {
        for mesh in [
            primitives::deformed_sphere(1.0, 32, 16).unwrap(),
            closed_torus(129, 65),
        ] {
            let target = if mesh.triangle_count() < PARALLEL_SETUP_TRIANGLES {
                mesh.triangle_count() / 2
            } else {
                mesh.triangle_count() - 4
            };
            let options = MeshSimplifyOptions {
                maximum_quadric_error: Some(1.0e12),
                ..MeshSimplifyOptions::triangle_count(target)
            };
            let (keys, costs): (Vec<_>, Vec<_>) = simplify_reference_edge_costs(&mesh, options.placement)
                .into_iter()
                .map(|(edge, cost)| (edge, cost.unwrap()))
                .unzip();
            let expected = simplify_mesh(&mesh, options).unwrap();
            assert!(expected.report.reached_target());
            let check = || {
                let run = |mut seed: Option<Vec<f64>>| {
                    let mut calls = 0;
                    let result = simplify_mesh_with_initial_costs(&mesh, options, &mut |edges| {
                        calls += 1;
                        assert_eq!(edges, keys.as_slice());
                        Ok(seed.take())
                    })
                    .unwrap();
                    assert_eq!(calls, 1);
                    result
                };
                // Valid priorities above the limit must stop the run. An invalid
                // length discards the whole vector, and NaNs fall back per edge.
                let stopped = run(Some(vec![1.0e15; keys.len()]));
                assert_eq!(stopped.report.accepted_collapses, 0);
                assert_eq!(stopped.report.stop_reason, SimplifyStopReason::MaximumQuadricError);
                let mut sparse = vec![1.0e15; keys.len()];
                sparse[0] = costs[0];
                let explicit = run(Some(sparse.clone()));
                sparse[0] = f64::NAN;
                let fallback = run(Some(sparse));
                assert_eq!(fallback.report, explicit.report);
                assert_eq!(fallback.mesh, explicit.mesh);
                let mut mixed = costs.clone();
                mixed.iter_mut().step_by(3).for_each(|c| *c = f64::NAN);
                for seed in [
                    None,
                    Some(vec![1.0e15; keys.len() - 1]),
                    Some(vec![f64::NAN; keys.len()]),
                    Some(mixed),
                    Some(costs.clone()),
                ] {
                    let result = run(seed);
                    assert_eq!(result.report, expected.report);
                    assert_eq!(result.mesh, expected.mesh);
                }
                let failed = simplify_mesh_with_initial_costs(&mesh, options, &mut |_| {
                    Err(Error::GpuExecution("priority readback".into()))
                });
                assert!(matches!(failed, Err(Error::GpuExecution(s)) if s == "priority readback"));
                let invalid = MeshSimplifyOptions::triangle_ratio(0.0);
                let rejected = simplify_mesh_with_initial_costs(&mesh, invalid, &mut |_| {
                    panic!("target validation must precede seed readback")
                });
                assert!(matches!(rejected, Err(Error::InvalidOutput(_))));
            };
            check();
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            for workers in [1, 7] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                pool.install(check);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn overlapped_chunks_preserve_queue_order_and_the_final_run_tie() {
        let n = Lookahead::BATCH;
        let key = |i: usize| Candidate {
            low: i as u32,
            high: i as u32 + 1,
            low_version: 0,
            high_version: 0,
            cost: (i / 8) as f64,
            edge_length_squared: (i % 8) as f64,
        };
        let queue = || {
            let mut heap = CandidateQueue::with_hot_limit(n, n, true);
            for i in 0..n {
                heap.push(key(i));
            }
            heap.seal_initial(false);
            // Equal priorities demote together, leaving a nonempty cold tier.
            for _ in 0..=n {
                heap.push(key(n + 1));
            }
            for i in (1..=n).rev() {
                heap.push(key(i));
            }
            assert!(heap.threshold.is_some());
            assert_eq!(heap.data.len(), n);
            heap
        };
        let mut reference = queue();
        let expected: Vec<_> = (0..n).map(|_| reference.pop().unwrap()).collect();
        // The run starts one key earlier, so its last tie must stay queued.
        assert_eq!(reference.initial.last(), Some(&key(n / 2)));
        for workers in [1, 4] {
            let mut heap = queue();
            let mut slots: Vec<_> = (0..n).map(|_| (key(n + 2), Ahead::Unknown)).collect();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            pool.install(|| {
                Lookahead::fill_chunks(&mut slots, &mut heap, &|(_, ahead)| {
                    assert!(matches!(ahead, Ahead::Unknown));
                    *ahead = Ahead::Stale;
                });
            });
            assert!(slots.iter().all(|(_, ahead)| matches!(ahead, Ahead::Stale)));
            assert!(slots.iter().map(|(key, _)| key).eq(&expected));
            assert_eq!(heap.threshold, reference.threshold);
            for (actual, wanted) in [
                (&heap.data, &reference.data),
                (&heap.cold, &reference.cold),
                (&heap.initial, &reference.initial),
            ] {
                assert_eq!(actual, wanted);
                assert_eq!(actual.capacity(), wanted.capacity());
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    #[test]
    fn sorted_refills_restore_the_sampled_heap_before_demotion() {
        let make = |words| {
            let mut queue = CandidateQueue::with_hot_limit(4096, 0, false);
            queue.run.seed = vec![0.0; words];
            queue.cold.extend((0..32768_u32).map(|i| {
                let x = i.wrapping_mul(0x9e37_79b9);
                Candidate {
                    cost: match x & 31 {
                        0 => f64::from_bits(0xfff0_0000_0000_0001),
                        1 => f64::NEG_INFINITY,
                        2 => -0.0,
                        3 => 0.0,
                        _ => f64::from(x),
                    },
                    edge_length_squared: f64::from_bits(u64::MAX - u64::from(i & 3)),
                    low: i,
                    high: u32::MAX,
                    low_version: x,
                    high_version: !x,
                }
            }));
            queue.refill();
            queue
        };
        let n = make(0).data.len();
        assert!(n >= 2048);
        for words in [5 * n - 1, 5 * n, 8 * n] {
            let mut heap = make(0);
            let mut merged = make(words);
            assert_eq!(merged.run.original != 0, words >= 5 * n);
            let first = heap.peek().unwrap().clone();
            let floor = heap.threshold.clone().unwrap();
            for q in [&mut heap, &mut merged] {
                q.initial.extend(std::iter::repeat_n(first.clone(), 9));
            }
            for i in 0..512 {
                if i % 8 == 0 {
                    heap.push(first.clone());
                    merged.push(first.clone());
                }
                if i % 11 == 0 {
                    heap.push(floor.clone());
                    merged.push(floor.clone());
                }
                assert_eq!(heap.peek(), merged.peek());
                if i % 3 == 0 {
                    assert_eq!(heap.pop_hot(), merged.pop_hot());
                } else {
                    assert_eq!(heap.pop(), merged.pop());
                }
                assert_eq!(heap.data.len(), merged.data.len());
                assert_eq!(heap.initial.len(), merged.initial.len());
            }
            assert_eq!(merged.run.original != 0, words > 5 * n);
            // Force the cap guard independently of the suffix size guard.
            heap.hot_cap = heap.data.len() + 32;
            merged.hot_cap = heap.hot_cap;
            for _ in 0..33 {
                heap.push(first.clone());
                merged.push(first.clone());
            }
            assert_eq!(merged.run.original, 0);
            assert_eq!(heap.threshold, merged.threshold);
            for (a, b) in [
                (&heap.data, &merged.data),
                (&heap.cold, &merged.cold),
                (&heap.initial, &merged.initial),
            ] {
                assert_eq!(a.capacity(), b.capacity());
                assert_eq!(a, b);
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    #[test]
    fn stamped_held_run_matches_individual_elections() {
        fn key(cost: f64) -> Candidate {
            Candidate {
                low: 1,
                high: 2,
                low_version: 0,
                high_version: 0,
                cost,
                edge_length_squared: 1.0,
            }
        }

        fn compare(a: &CandidateQueue, b: &CandidateQueue) {
            for (x, y) in [(&a.data, &b.data), (&a.cold, &b.cold), (&a.initial, &b.initial)] {
                assert_eq!(x, y);
                assert_eq!(x.capacity(), y.capacity());
            }
            assert_eq!(a.threshold, b.threshold);
            assert_eq!(a.hot_cap, b.hot_cap);
            assert_eq!(a.run.original, b.run.original);
            assert_eq!(a.run.used, b.run.used);
            assert_eq!(a.run.remaining, b.run.remaining);
            assert_eq!(a.run.dynamic, b.run.dynamic);
            let n = a.run.used * 5;
            assert!(a.run.seed[..n].iter().zip(&b.run.seed[..n]).all(|(x, y)| x.to_bits() == y.to_bits()));
        }

        fn run(make: impl Fn() -> CandidateQueue, mask: usize, mode: usize) -> usize {
            let start = || {
                let mut queue = make();
                let mut held = Lookahead::new(true);
                held.batch = 6;
                held.fill(&mut queue);
                assert_eq!(held.held.len(), 6);
                for (i, (_, ahead)) in held.held.iter_mut().enumerate() {
                    if mask & (1 << i) != 0 {
                        *ahead = Ahead::Stale;
                    }
                }
                (queue, held)
            };
            let ((mut slow, mut old), (mut fast, mut new)) = (start(), start());
            let mut skipped = 0;
            let mut first = true;
            while !old.exhausted() {
                let before = skipped;
                let (value, ahead) = new.pop_stamped(&mut fast, &mut skipped).unwrap();
                for _ in before..skipped {
                    let (_, previous) = old.pop(&mut slow).unwrap();
                    assert!(matches!(previous, Ahead::Stale) && !old.exhausted());
                }
                let (expected, previous) = old.pop(&mut slow).unwrap();
                assert_eq!(value, expected);
                assert_eq!(matches!(ahead, Ahead::Stale), matches!(previous, Ahead::Stale));
                assert_eq!(old.next, new.next);
                compare(&slow, &fast);
                if first && !old.exhausted() {
                    assert!(fast.held_floor.is_some());
                    first = false;
                    let pushes = match mode {
                        0 => vec![],
                        1 => vec![new.held[new.next].0.clone()],
                        2 => vec![new.held[5].0.clone()],
                        3 => vec![key(f64::from_bits(u64::MAX))],
                        4 => vec![key(f64::from_bits(i64::MAX as u64))],
                        5 => vec![key(6.0); 4],
                        6 => vec![key(30_000.0), key(12.0)],
                        _ => vec![key(12.0); 513],
                    };
                    for push in pushes {
                        slow.push(push.clone());
                        fast.push(push);
                    }
                    compare(&slow, &fast);
                    if mode == 5 {
                        assert!(fast.data.is_empty() && fast.threshold.is_some());
                    }
                    if mode == 6 {
                        assert!(fast.run.original > 0 && fast.run.used == fast.run.original + 1);
                    }
                    if mode == 7 {
                        assert_eq!(fast.run.original, 0);
                    }
                }
            }
            assert!(fast.held_floor.is_none());
            skipped
        }

        let mixed = || {
            let mut q = CandidateQueue::with_hot_limit(8, 0, true);
            for x in [f64::NEG_INFINITY, -0.0, 0.0, 1.0, 1.0, f64::INFINITY] {
                q.push(key(x));
            }
            q.seal_initial(false);
            q.push(key(1.0));
            q.push(key(2.0));
            q
        };
        for mask in 0..64 {
            for mode in 0..=4 {
                run(mixed, mask, mode);
            }
        }
        let empty = || {
            let mut q = CandidateQueue::with_hot_limit(3, 0, true);
            for i in 0..6 {
                q.push(key(i as f64));
            }
            q.seal_initial(false);
            q
        };
        assert_eq!(run(empty, 0b111110, 5), 4);
        for mode in 6..=7 {
            let active = || {
                let mut q = CandidateQueue::with_hot_limit(2048, 0, false);
                q.cold = (0..32_768).map(|i| key(i as f64)).collect();
                q.run.seed = vec![0.0; 32_768 * 8];
                q.refill();
                assert!(q.run.original >= 2048);
                q
            };
            assert_eq!(run(active, 0b111110, mode), 4);
        }
    }

    #[test]
    fn scan_sorted_matches_hashed() {
        fn assert_same(mesh: &Mesh) {
            let seams = coincident_vertex_seams(mesh);
            assert_eq!(coincident_vertex_seams_sorted(mesh), seams);
            let hashed = TopologyScan::new(mesh, &seams);
            let sorted = TopologyScan::new_sorted(mesh, &seams);
            assert_eq!(sorted.report, hashed.report);
            assert_eq!(
                sorted.report.signed_volume.to_bits(),
                hashed.report.signed_volume.to_bits()
            );
            assert_eq!(sorted.has_self_edge, hashed.has_self_edge);
            assert_eq!(sorted.edges, hashed.edges);
            assert_eq!(sorted.boundary, hashed.boundary);
            assert_eq!(sorted.non_manifold, hashed.non_manifold);
            assert_eq!(sorted.orientation_conflict, hashed.orientation_conflict);
            assert_eq!(sorted.material_seam, hashed.material_seam);
            assert_eq!(sorted.degenerate, hashed.degenerate);
        }
        let sphere = primitives::deformed_sphere(1.0, 32, 16).unwrap();
        assert_same(&sphere);
        // An open, irregular variant: boundary, a duplicate and a reversed
        // duplicate facet, a three-facet fin, a self-edge, a degenerate
        // facet, a coincident alias and per-facet materials.
        let mut vertices = sphere.vertices().to_vec();
        let mut triangles = sphere.triangles().to_vec();
        triangles.truncate(triangles.len() - 7);
        triangles.push(triangles[3]);
        let [a, b, c] = triangles[10];
        triangles.push([a, c, b]);
        let [a, b, _] = triangles[20];
        let fin = vertices.len() as u32;
        vertices.push([2.0, 2.0, 2.0]);
        triangles.push([a, b, fin]);
        triangles.push([a, a, fin]);
        let alias = vertices.len() as u32;
        vertices.push(vertices[b as usize]);
        triangles.push([alias, fin, a]);
        let flat = vertices.len() as u32;
        vertices.push([3.0, 3.0, 3.0]);
        vertices.push([4.0, 4.0, 4.0]);
        triangles.push([fin, flat, flat + 1]);
        let materials = (0..triangles.len() as u32)
            .map(|index| (index / 37) % 3)
            .collect::<Vec<_>>();
        let open = Mesh::new(vertices.clone(), triangles.clone()).unwrap();
        assert!(open.topology_report().non_manifold_edges > 0);
        assert_same(&open);
        let with_materials = Mesh::new_with_attributes(
            vertices,
            triangles,
            MeshAttributes::default(),
            Some(materials),
        )
        .unwrap();
        assert_same(&with_materials);
    }

    #[test]
    fn coincident_seams_match_all_aliases_including_signed_zero() {
        assert!(coincident_vertex_seams(&Mesh::empty_internal()).is_empty());
        let tiny = f32::from_bits(1);
        let mut positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-0.0, 0.0, -0.0],
            [0.0, -0.0, 0.0],
            [tiny, 0.0, 0.0],
            [f32::from_bits(2), 0.0, 0.0],
            [f32::MAX, -f32::MAX, tiny],
            [f32::MAX, -f32::MAX, tiny],
        ];
        for index in 0..256 {
            let point = [index as f32, 2.0, -3.0];
            positions.push(point);
            if index % 7 == 0 {
                positions.push(point);
                positions.push(point);
            }
        }
        let expected = positions
            .iter()
            .enumerate()
            .map(|(index, position)| {
                positions
                    .iter()
                    .enumerate()
                    .any(|(other, candidate)| other != index && candidate == position)
            })
            .collect::<Vec<_>>();
        let source = Mesh::new(positions, vec![[0, 1, 2]]).unwrap();
        assert_eq!(coincident_vertex_seams(&source), expected);
        assert!(expected[0] && expected[3] && expected[4]);
        assert!(!expected[5] && !expected[6]);
        assert!(expected[7] && expected[8]);
    }

    fn closed_torus(major: u32, minor: u32) -> Mesh {
        let mut points = Vec::new();
        let mut faces = Vec::new();
        for ring in 0..major {
            let u = std::f32::consts::TAU * ring as f32 / major as f32;
            for side in 0..minor {
                let v = std::f32::consts::TAU * side as f32 / minor as f32;
                let radius = 1.0 + 0.3 * v.cos();
                points.push([radius * u.cos(), radius * u.sin(), 0.3 * v.sin()]);
                let a = ring * minor + side;
                let b = ((ring + 1) % major) * minor + side;
                let c = ((ring + 1) % major) * minor + (side + 1) % minor;
                let d = ring * minor + (side + 1) % minor;
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }
        Mesh::new(points, faces).unwrap()
    }

    #[test]
    fn incremental_closed_refresh_matches_full_one_ring_reference() {
        let sources = [
            primitives::cube(2.0).unwrap(),
            primitives::uv_sphere(1.0, 18, 9).unwrap(),
            primitives::deformed_sphere(1.0, 24, 12).unwrap(),
            closed_torus(14, 10),
        ];
        for source in &sources {
            assert!(source.topology_report().is_closed_manifold());
            for ratio in [0.75, 0.5, 0.25] {
                for placement in [
                    SimplifyPlacement::EdgeConstrained,
                    SimplifyPlacement::Unconstrained,
                ] {
                    let options = MeshSimplifyOptions {
                        placement,
                        ..MeshSimplifyOptions::triangle_ratio(ratio)
                    };
                    let incremental = simplify_mesh_impl::<true, true>(source, options).unwrap();
                    let full = simplify_mesh_impl::<false, true>(source, options).unwrap();
                    assert_eq!(incremental.mesh, full.mesh);
                    assert_eq!(
                        incremental.report.topology_after,
                        full.report.topology_after
                    );
                    assert_eq!(
                        incremental.report.source_vertex_to_output,
                        full.report.source_vertex_to_output
                    );
                    assert_eq!(
                        incremental.report.vertex_provenance,
                        full.report.vertex_provenance
                    );
                    assert_eq!(
                        incremental.report.triangle_removals,
                        full.report.triangle_removals
                    );
                }
            }
        }
    }

    #[test]
    fn closed_fast_candidate_checks_match_full_classification_and_report() {
        let sources = [
            primitives::cube(2.0).unwrap(),
            primitives::uv_sphere(1.0, 18, 9).unwrap(),
            primitives::deformed_sphere(1.0, 24, 12).unwrap(),
            closed_torus(14, 10),
        ];
        for source in &sources {
            assert!(source.topology_report().is_closed_manifold());
            for ratio in [0.75, 0.5, 0.25] {
                for placement in [
                    SimplifyPlacement::EdgeConstrained,
                    SimplifyPlacement::Unconstrained,
                ] {
                    let options = MeshSimplifyOptions {
                        placement,
                        ..MeshSimplifyOptions::triangle_ratio(ratio)
                    };
                    let fast = simplify_mesh_impl::<true, true>(source, options).unwrap();
                    let full = simplify_mesh_impl::<true, false>(source, options).unwrap();
                    assert_eq!(fast.mesh, full.mesh);
                    assert_eq!(fast.report, full.report);
                }
            }
        }
    }

    #[test]
    fn open_and_non_manifold_candidate_checks_keep_full_report() {
        let points = vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let faces = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
        for count in [2, 3] {
            let source = Mesh::new(points.clone(), faces[..count].to_vec()).unwrap();
            let options = MeshSimplifyOptions {
                boundary: SimplifyBoundaryPolicy::Allow,
                non_manifold: SimplifyNonManifoldPolicy::Allow,
                ..MeshSimplifyOptions::triangle_count(count - 1)
            };
            let fast = simplify_mesh_impl::<true, true>(&source, options).unwrap();
            let full = simplify_mesh_impl::<true, false>(&source, options).unwrap();
            assert_eq!(fast.mesh, full.mesh);
            assert_eq!(fast.report, full.report);
        }
    }

    #[test]
    fn public_id_capacity_accepts_the_complete_u32_domain() {
        assert!(validate_public_id_capacity(1, 1).is_ok());
        #[cfg(target_pointer_width = "64")]
        {
            let full_domain = u32::MAX as usize + 1;
            assert!(validate_public_id_capacity(full_domain, full_domain).is_ok());
            assert!(validate_public_id_capacity(full_domain + 1, 1).is_err());
            assert!(validate_public_id_capacity(1, full_domain + 1).is_err());
        }
    }

    #[test]
    fn empty_internal_mesh_has_consistent_errors_for_both_target_forms() {
        let empty = Mesh::empty_internal();
        assert!(matches!(
            simplify_mesh(&empty, MeshSimplifyOptions::default()),
            Err(Error::EmptyVertices)
        ));
        assert!(matches!(
            simplify_mesh(&empty, MeshSimplifyOptions::triangle_count(1)),
            Err(Error::EmptyVertices)
        ));
    }

    #[test]
    fn zero_error_start_matches_full_placement_search_bitwise() {
        let endpoints = [
            (DVec3::ZERO, DVec3::ONE),
            (DVec3::ONE, DVec3::ZERO),
            (DVec3::ONE, -DVec3::ONE),
            (DVec3::new(1.0, 2.0, 3.0), DVec3::new(-1.0, 4.0, -5.0)),
            (DVec3::new(-0.0, 0.0, -0.0), DVec3::new(0.0, -0.0, 0.0)),
            (DVec3::ZERO, DVec3::splat(f64::from(f32::from_bits(1)))),
            (DVec3::ZERO, DVec3::splat(1.0e-16_f32 as f64)),
            (DVec3::splat(f32::MAX as f64), DVec3::ZERO),
            (DVec3::ZERO, DVec3::splat(f64::MAX)),
            (
                DVec3::new(16_777_217.0, 0.0, 0.0),
                DVec3::new(16_777_220.0, 0.0, 0.0),
            ),
        ];
        let bits = |value: Option<(DVec3, f64, f64)>| {
            value.map(|(point, parameter, cost)| {
                [point.x, point.y, point.z, parameter, cost].map(f64::to_bits)
            })
        };
        for (start, end) in endpoints {
            for normal in [
                DVec3::ZERO,
                DVec3::X,
                DVec3::Y,
                DVec3::Z,
                DVec3::new(1.0, -2.0, 3.0),
            ] {
                for weight in [0.0, 1.0e-80, 1.0, 1.0e80] {
                    let quadric = Quadric::plane(normal, -normal.dot(start), weight);
                    for placement in [
                        SimplifyPlacement::EdgeConstrained,
                        SimplifyPlacement::Unconstrained,
                    ] {
                        assert_eq!(
                            bits(best_position(quadric, start, end, placement)),
                            bits(best_position_impl::<false>(quadric, start, end, placement)),
                            "start={start:?}, end={end:?}, normal={normal:?}, weight={weight}, placement={placement:?}"
                        );
                    }
                }
            }
            let negative_zero_constant = Quadric {
                ww: -0.0,
                ..Quadric::default()
            };
            assert_eq!(
                bits(best_position(
                    negative_zero_constant,
                    start,
                    end,
                    SimplifyPlacement::EdgeConstrained
                )),
                bits(best_position_impl::<false>(
                    negative_zero_constant,
                    start,
                    end,
                    SimplifyPlacement::EdgeConstrained
                ))
            );
        }
    }

    #[test]
    fn best_position_is_scored_at_mesh_storage_precision() {
        let target = 16_777_217.0;
        let quadric = Quadric::plane(DVec3::X, -target, 1.0);
        let (position, _, cost) = best_position(
            quadric,
            DVec3::new(16_777_216.0, 0.0, 0.0),
            DVec3::new(16_777_220.0, 0.0, 0.0),
            SimplifyPlacement::EdgeConstrained,
        )
        .unwrap();
        assert_eq!(round_to_mesh_position(position), Some(position));
        assert_eq!(cost, quadric.evaluate(position));
        assert!(round_to_mesh_position(DVec3::splat(f64::MAX)).is_none());
    }

    #[test]
    fn triangle_degeneracy_is_permutation_and_scale_invariant() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for (height, expected) in [(2.0e-6, false), (5.0e-7, true)] {
            for scale in [1.0e-30, 1.0, 1.0e30] {
                let points = [
                    DVec3::ZERO,
                    DVec3::new(scale, 0.0, 0.0),
                    DVec3::new(0.5 * scale, height * scale, 0.0),
                ];
                for permutation in permutations {
                    assert_eq!(
                        triangle_is_degenerate(permutation.map(|index| points[index])),
                        expected,
                        "height={height}, scale={scale}, permutation={permutation:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn tiny_affine_weights_and_nonzero_directions_remain_reconstructible() {
        let tiny_weight = 1.0e-16;
        let extreme = f64::from(f32::MAX);
        let mut channels = ChannelState {
            normals: Some(vec![DVec3::X, DVec3::Y * extreme]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0], [0.0, extreme, 0.0, -1.0]]),
            tex_coords: None,
            colors: None,
        };
        channels.blend(0, 1, tiny_weight);
        let blends = [ProvenanceBlend {
            left: 0,
            right: 1,
            right_weight: tiny_weight,
        }];
        let contributions = expand_contributions(2, 2, &blends).unwrap();
        assert_eq!(contributions.len(), 2);
        assert_eq!(contributions[1].weight, tiny_weight);

        let source_normals = [DVec3::X, DVec3::Y * extreme];
        let reconstructed = contributions.iter().fold(DVec3::ZERO, |sum, entry| {
            sum + entry.weight * source_normals[entry.source_vertex as usize]
        });
        assert_eq!(reconstructed, channels.normals.as_ref().unwrap()[0]);
        assert!(reconstructed.y > 1.0e20);
        assert_eq!(normalized_or_zero(DVec3::new(1.0e-300, 0.0, 0.0)), DVec3::X);
    }
}

#[cfg(feature = "gpu-core")]
pub(crate) mod resident_report;
