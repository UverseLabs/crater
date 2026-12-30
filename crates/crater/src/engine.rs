use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use glam::{Mat4, Vec3};
use parking_lot::Mutex;
#[cfg(not(target_arch = "wasm32"))]
use rayon::ThreadPool;

use crate::bvh::Bvh;
#[cfg(target_arch = "wasm32")]
use crate::field::evaluate;
use crate::field::{
    GridSpec, SurfaceCellSample, assemble_surface_cells as assemble_surface_cells_sequential,
    extract_surface as extract_surface_sequential,
    extract_surface_masked as extract_surface_sequential_masked, make_grid,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::field::{
    assemble_surface_cells_parallel, evaluate_parallel, extract_surface_parallel,
    extract_surface_parallel_masked,
};
use crate::similarity::decompose_uniform_similarity;
// Ungated: the CPU exact Boolean candidate trace
// (`Engine::boolean_instances`) reads it in every feature set.
use crate::surface::surface_trace_enabled;
use crate::surface::{SurfaceOptimization, TriangleAdjacency, exact_surface_preview};
#[cfg(feature = "gpu-core")]
use crate::surface::{
    DeferredSurfaceChannels, SurfacePreviewPlan, materialize_compact_draw, materialize_preview_plan,
};
use crate::{
    Bounds, ComponentConnectivity, Error, Mesh, MeshComponents, MeshFingerprint, MeshQuery, Result,
    TopologyReport,
};

#[cfg(not(target_arch = "wasm32"))]
const SURFACE_CPU_PARALLEL_CROSSOVER_TRIANGLES: usize = 10_000;

/// Boolean operation applied to the two input volumes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BooleanOperation {
    Union,
    #[default]
    Difference,
    Intersection,
}

/// How an input triangle soup defines its interior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    /// Ray parity. Supports closed manifold and non-manifold triangle soups.
    #[default]
    EvenOdd,
    /// The closest oriented triangle defines the negative half-space. This
    /// lets a consistently oriented open sheet cut a volume. The Surface
    /// algorithm checks the finite sheet covers the cut across the other
    /// operand. It accepts a common strict side, a spanning height field
    /// whose certified slopes are below one in its chart frame, or one or
    /// two convex planar patches forming a spanning plane or fold. An
    /// uncertified cut returns [`Error::UnsupportedSheetExtent`].
    ///
    /// Results contain finite fragments of the two source surfaces. A solid
    /// intersected with a spanning sheet, or a solid minus that sheet, can
    /// be a closed solid. Union with a sheet, sheet minus solid, and
    /// operations on two sheets can return open surfaces.
    OrientedSheet,
}

/// Backend selection policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Backend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

/// Geometric algorithm used to compute the Boolean result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BooleanAlgorithm {
    /// Direct triangle-surface Boolean. Source triangles remain unchanged
    /// unless an intersection requires local subdivision. If rounding puts a
    /// constructed vertex on a spanning patch edge, a local diagonal change
    /// can preserve the boundary and the adjacent face's material. Retained
    /// UVs, colors and tangents must agree exactly with interpolation on that
    /// edge. If both faces have the same source triangle, each stored normal
    /// component must match the correctly rounded f32 edge sample. Other
    /// source pairs require exact normal interpolation. An incompatible
    /// retained sample produces [`Error::InvalidOutput`].
    #[default]
    Surface,
    /// Uniform signed-field sampling followed by isosurface reconstruction.
    /// This intentionally approximate backend remains available for workloads
    /// that prefer field semantics or tolerate global remeshing.
    Field,
}

/// A mesh plus a cheap rigid or uniformly scaled instance transform.
#[derive(Clone, Copy, Debug)]
pub struct MeshInstance<'a> {
    pub mesh: &'a Mesh,
    pub transform: Mat4,
}

impl<'a> MeshInstance<'a> {
    pub fn new(mesh: &'a Mesh) -> Self {
        Self {
            mesh,
            transform: Mat4::IDENTITY,
        }
    }

    pub fn with_transform(mesh: &'a Mesh, transform: Mat4) -> Self {
        Self { mesh, transform }
    }

    pub fn translated(mesh: &'a Mesh, translation: Vec3) -> Self {
        Self::with_transform(mesh, Mat4::from_translation(translation))
    }
}

/// One operand and operation in a left-associative Boolean chain.
///
/// A chain beginning with `base` evaluates as
/// `(((base op[0] operand[0]) op[1] operand[1]) ...)`. Exact Surface chains
/// keep intermediate boundaries inside the engine and expose only the final
/// result, avoiding application-level mesh copies between stages.
#[derive(Clone, Copy, Debug)]
pub struct BooleanStage<'a> {
    pub operand: MeshInstance<'a>,
    pub operation: BooleanOperation,
    pub fill_rule: FillRule,
}

impl<'a> BooleanStage<'a> {
    pub fn new(operand: &'a Mesh, operation: BooleanOperation) -> Self {
        Self {
            operand: MeshInstance::new(operand),
            operation,
            fill_rule: FillRule::EvenOdd,
        }
    }

    pub fn with_transform(operand: &'a Mesh, transform: Mat4, operation: BooleanOperation) -> Self {
        Self {
            operand: MeshInstance::with_transform(operand, transform),
            operation,
            fill_rule: FillRule::EvenOdd,
        }
    }

    pub fn translated(operand: &'a Mesh, translation: Vec3, operation: BooleanOperation) -> Self {
        Self::with_transform(operand, Mat4::from_translation(translation), operation)
    }

    pub fn with_fill_rule(mut self, fill_rule: FillRule) -> Self {
        self.fill_rule = fill_rule;
        self
    }
}

/// Parameters that participate in result identity.
#[derive(Clone, Copy, Debug)]
pub struct BooleanRequest {
    pub algorithm: BooleanAlgorithm,
    pub operation: BooleanOperation,
    pub fill_rule_a: FillRule,
    pub fill_rule_b: FillRule,
    pub backend: Backend,
    /// Number of lattice points on each side of the cubic field.
    pub resolution: u32,
}

impl Default for BooleanRequest {
    fn default() -> Self {
        Self {
            algorithm: BooleanAlgorithm::Surface,
            operation: BooleanOperation::Difference,
            fill_rule_a: FillRule::EvenOdd,
            fill_rule_b: FillRule::EvenOdd,
            backend: Backend::Auto,
            resolution: 48,
        }
    }
}

/// Cache activity for one call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheMetrics {
    pub bvh_hits: u64,
    pub bvh_misses: u64,
    pub resident_bytes: usize,
    pub entry_count: usize,
    pub gpu_scene_hits: u64,
    pub gpu_scene_misses: u64,
    pub gpu_resident_bytes: usize,
    pub gpu_entry_count: usize,
    pub gpu_field_hits: u64,
    pub gpu_field_misses: u64,
    pub gpu_field_resident_bytes: usize,
    pub gpu_field_entry_count: usize,
    pub gpu_scratch_hits: u64,
    pub gpu_scratch_misses: u64,
    pub gpu_scratch_resident_bytes: usize,
    pub gpu_scratch_entry_count: usize,
    pub surface_preview_plan_hits: u64,
    pub surface_preview_plan_misses: u64,
    pub surface_preview_plan_resident_bytes: usize,
    pub surface_preview_plan_entry_count: usize,
    /// Exact completed Surface meshes reused without extraction or validation.
    pub surface_materialized_hits: u64,
    /// Surface CPU-mesh requests that had to materialize an exact preview plan.
    pub surface_materialized_misses: u64,
}

/// Cost and cache activity for preparing immutable Boolean input geometry.
///
/// Preparation builds reusable acceleration and topology data, but never
/// computes or caches a Boolean result. Applications can call this while a
/// mesh is imported so the first visible operation does not pay that one-time
/// cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshPreparationStats {
    pub elapsed: Duration,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub resident_bytes: usize,
    pub entry_count: usize,
}

/// GPU-to-host materialization strategy selected for a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuReadbackPath {
    FullField,
    DirectMappedField,
    CompactSurface,
    CompactOverflowFallback,
    /// Read back the final GPU-emitted indexed vertex/index buffers instead
    /// of the scalar field. This skips CPU surface extraction entirely.
    RenderMesh,
    /// Read back a GPU-resident exact Surface Boolean vertex/index buffer.
    SurfaceMesh,
}

/// GPU-to-host transfer facts for a materialized result. Resident ticks that
/// intentionally keep their output on-device do not produce this record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuReadbackStats {
    pub path: GpuReadbackPath,
    /// Time from issuing the device-to-host copy until mapped bytes are ready.
    pub duration: Duration,
    pub active_surface_cells: Option<usize>,
    pub surface_capacity: Option<usize>,
    pub copied_bytes: usize,
}

/// Timings and work counts for one execution.
#[derive(Clone, Debug)]
pub struct ExecutionStats {
    pub backend: Backend,
    pub input_triangles: usize,
    pub output_triangles: usize,
    pub field_samples: usize,
    pub prepare_time: Duration,
    pub field_time: Duration,
    /// GPU timestamp for only the compute pass when supported by the adapter.
    /// CPU executions report `None` because `field_time` is already the kernel.
    pub gpu_kernel_time: Option<Duration>,
    /// Host-side packing, upload encoding, and readback overhead for GPU calls.
    pub gpu_transfer_time: Option<Duration>,
    pub gpu_readback: Option<GpuReadbackStats>,
    pub extraction_time: Duration,
    pub validation_time: Duration,
    pub total_time: Duration,
    pub cache: CacheMetrics,
}

/// Correctness-relevant diagnostics returned with every result.
#[derive(Clone, Debug)]
pub struct BooleanDiagnostics {
    pub algorithm: BooleanAlgorithm,
    pub input_a: TopologyReport,
    pub input_b: TopologyReport,
    pub output: TopologyReport,
    pub resolution: u32,
    pub voxel_size: Vec3,
    pub approximate: bool,
}

/// Source operand for a triangle retained or created by Surface Boolean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BooleanOperand {
    A,
    B,
}

/// Per-output-triangle source identity. Field reconstruction has no direct
/// source face and therefore reports no provenance table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TriangleProvenance {
    pub operand: BooleanOperand,
    pub source_triangle: u32,
    pub material_id: Option<u32>,
}

/// Immutable per-triangle source metadata shared by Boolean results and the
/// exact-result cache without copying multi-million-entry provenance tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriangleProvenanceMap(Arc<Vec<TriangleProvenance>>);

impl From<Vec<TriangleProvenance>> for TriangleProvenanceMap {
    fn from(provenance: Vec<TriangleProvenance>) -> Self {
        Self(Arc::new(provenance))
    }
}

impl Deref for TriangleProvenanceMap {
    type Target = [TriangleProvenance];

    fn deref(&self) -> &Self::Target {
        self.0.as_slice()
    }
}

impl AsRef<[TriangleProvenance]> for TriangleProvenanceMap {
    fn as_ref(&self) -> &[TriangleProvenance] {
        self
    }
}

impl<'a> IntoIterator for &'a TriangleProvenanceMap {
    type Item = &'a TriangleProvenance;
    type IntoIter = std::slice::Iter<'a, TriangleProvenance>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Clone, Debug)]
pub struct BooleanResult {
    pub mesh: Mesh,
    pub triangle_provenance: Option<TriangleProvenanceMap>,
    pub stats: ExecutionStats,
    pub diagnostics: BooleanDiagnostics,
}

pub struct EngineBuilder {
    cache_capacity_bytes: usize,
    max_field_samples: usize,
    cpu_threads: Option<usize>,
    parallel_extraction: bool,
    parallel_validation: bool,
    sorted_validation: bool,
    bvh_median_partition: bool,
    surface_region_classification: bool,
}

impl Default for EngineBuilder {
    fn default() -> Self {
        Self {
            cache_capacity_bytes: 512 * 1024 * 1024,
            max_field_samples: 512 * 512 * 512,
            cpu_threads: None,
            parallel_extraction: true,
            parallel_validation: true,
            sorted_validation: false,
            bvh_median_partition: true,
            surface_region_classification: true,
        }
    }
}

impl EngineBuilder {
    pub fn cache_capacity_bytes(mut self, bytes: usize) -> Self {
        self.cache_capacity_bytes = bytes.max(1);
        self
    }

    pub fn max_field_samples(mut self, samples: usize) -> Self {
        self.max_field_samples = samples.max(1);
        self
    }

    pub fn cpu_threads(mut self, threads: usize) -> Self {
        self.cpu_threads = Some(threads.max(1));
        self
    }

    /// Enables deterministic z-layer polygonization on the CPU worker pool.
    pub fn parallel_extraction(mut self, enabled: bool) -> Self {
        self.parallel_extraction = enabled;
        self
    }

    /// Enables deterministic sharded topology analysis on the CPU worker pool.
    pub fn parallel_validation(mut self, enabled: bool) -> Self {
        self.parallel_validation = enabled;
        self
    }

    /// Uses a contiguous sort-and-scan edge validator instead of a hash table.
    /// This is especially useful on single-threaded WebAssembly runtimes.
    pub fn sorted_validation(mut self, enabled: bool) -> Self {
        self.sorted_validation = enabled;
        self
    }

    /// Uses the fast spatial BVH builder: median partitioning for small inputs
    /// and a parallel Morton hierarchy for large inputs. Disable only for a
    /// same-binary comparison with the legacy recursive full-sort builder.
    pub fn bvh_median_partition(mut self, enabled: bool) -> Self {
        self.bvh_median_partition = enabled;
        self
    }

    /// Hands the exact Surface plan the operands' cached triangle adjacency,
    /// so each untouched connected region is classified once. Disable only
    /// for same-binary A/B measurements.
    pub fn surface_region_classification(mut self, enabled: bool) -> Self {
        self.surface_region_classification = enabled;
        self
    }

    pub fn build(self) -> Engine {
        #[cfg(not(target_arch = "wasm32"))]
        let cpu_pool = {
            let mut pool = rayon::ThreadPoolBuilder::new();
            if let Some(threads) = self.cpu_threads {
                pool = pool.num_threads(threads);
            }
            pool.thread_name(|index| format!("boolcompute-cpu-{index}"))
                .build()
                .expect("BoolCompute CPU worker pool creation failed")
        };
        Engine {
            cache: Mutex::new(MeshCache::new(self.cache_capacity_bytes)),
            exact_reuse: crate::surface::ExactReuseSlot::default(),
            candidate_envelope: Mutex::new(None),
            #[cfg(not(target_arch = "wasm32"))]
            candidate_envelope_ahead: Arc::new(Mutex::new(EnvelopeAhead::default())),
            #[cfg(not(target_arch = "wasm32"))]
            candidate_envelopes_adopted: std::sync::atomic::AtomicU64::new(0),
            max_field_samples: self.max_field_samples,
            #[cfg(not(target_arch = "wasm32"))]
            parallel_extraction: self.parallel_extraction,
            #[cfg(not(target_arch = "wasm32"))]
            parallel_validation: self.parallel_validation,
            sorted_validation: self.sorted_validation,
            bvh_median_partition: self.bvh_median_partition,
            surface_region_classification: self.surface_region_classification,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_pool,
        }
    }
}

pub struct Engine {
    cache: Mutex<MeshCache>,
    /// Exact surface Boolean: the previous call's source selection of a
    /// fixed body, patched for a moving cutter.
    exact_reuse: crate::surface::ExactReuseSlot,
    /// Exact surface Boolean: wide candidate pairs of a translating cutter.
    candidate_envelope: Mutex<Option<crate::surface::CandidateEnvelope>>,
    /// The envelope the cutter will need next, gathered on the pool before
    /// the current one runs out.
    #[cfg(not(target_arch = "wasm32"))]
    candidate_envelope_ahead: Arc<Mutex<EnvelopeAhead>>,
    /// Envelopes adopted from the pool task instead of gathered in a call.
    #[cfg(not(target_arch = "wasm32"))]
    candidate_envelopes_adopted: std::sync::atomic::AtomicU64,
    pub(crate) max_field_samples: usize,
    #[cfg(not(target_arch = "wasm32"))]
    parallel_extraction: bool,
    #[cfg(not(target_arch = "wasm32"))]
    parallel_validation: bool,
    sorted_validation: bool,
    bvh_median_partition: bool,
    surface_region_classification: bool,
    #[cfg(not(target_arch = "wasm32"))]
    cpu_pool: ThreadPool,
}

/// State of the candidate envelope gathered ahead of a translating cutter.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct EnvelopeAhead {
    /// Bumped whenever a gathering in progress is abandoned, so its result
    /// is dropped.
    generation: u64,
    state: EnvelopeAheadState,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
enum EnvelopeAheadState {
    #[default]
    Idle,
    Gathering,
    Ready(crate::surface::CandidateEnvelope),
    /// The gathering ahead would keep no envelope (over its pair budget).
    Refused,
}

/// `CRATER_EXACT_ENVELOPE_AHEAD=0` gathers every envelope inside the
/// call that needs it, as before (native A/B switch; the pairs differ, the
/// plan does not).
#[cfg(not(target_arch = "wasm32"))]
fn envelope_ahead_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !crate::screen_env::var("CRATER_EXACT_ENVELOPE_AHEAD")
            .is_some_and(|value| matches!(value.as_str(), "0" | "false" | "off"))
    })
}

/// Whether a certified Surface report equals the full audit
/// ([`Engine::surface_audit_report`]) bit for bit: every count, and the
/// exact signed volume. Both volumes are the exact sum of the same
/// per-triangle terms, so no tolerance is needed (Section 25 of
/// `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`; before it, a `k = 0` report was
/// compared with a relative tolerance that the summation order exceeded far
/// from the origin).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn certified_topology_matches_full_audit(
    certified: &TopologyReport,
    audited: &TopologyReport,
) -> bool {
    certified.vertex_count == audited.vertex_count
        && certified.triangle_count == audited.triangle_count
        && certified.degenerate_triangles == audited.degenerate_triangles
        && certified.boundary_edges == audited.boundary_edges
        && certified.non_manifold_edges == audited.non_manifold_edges
        && certified.orientation_conflicts == audited.orientation_conflicts
        && certified.unreferenced_vertices == audited.unreferenced_vertices
        && certified.signed_volume.to_bits() == audited.signed_volume.to_bits()
}

impl Default for Engine {
    fn default() -> Self {
        EngineBuilder::default().build()
    }
}

impl Engine {
    pub fn builder() -> EngineBuilder {
        EngineBuilder::default()
    }

    pub fn boolean(&self, a: &Mesh, b: &Mesh, request: BooleanRequest) -> Result<BooleanResult> {
        self.boolean_instances(MeshInstance::new(a), MeshInstance::new(b), request)
    }

    /// Evaluates a left-associative Boolean chain and returns only its final
    /// CPU-visible mesh. Exact Surface stages retain the current boundary
    /// internally because it is the input surface for the following stage;
    /// no intermediate result crosses the library boundary.
    pub fn boolean_chain(
        &self,
        base: &Mesh,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        self.boolean_chain_instances(MeshInstance::new(base), stages, request)
    }

    pub fn boolean_chain_instances(
        &self,
        base: MeshInstance<'_>,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        if stages.is_empty() {
            return Err(Error::InvalidOutput(
                "a Boolean chain requires at least one stage".into(),
            ));
        }
        let total_started = Instant::now();
        let input_triangles = base.mesh.triangle_count()
            + stages
                .iter()
                .map(|stage| stage.operand.mesh.triangle_count())
                .sum::<usize>();
        let mut current_mesh = None;
        let mut final_provenance = None;
        let mut final_diagnostics = None;
        let mut aggregate_stats = None;

        for (stage_index, stage) in stages.iter().enumerate() {
            let current = current_mesh.as_ref().map_or(base, MeshInstance::new);
            let mut stage_request = request;
            stage_request.operation = stage.operation;
            stage_request.fill_rule_a = if stage_index == 0 {
                request.fill_rule_a
            } else {
                FillRule::EvenOdd
            };
            stage_request.fill_rule_b = stage.fill_rule;
            let BooleanResult {
                mesh,
                triangle_provenance,
                stats,
                diagnostics,
            } = self.boolean_instances(current, stage.operand, stage_request)?;
            if let Some(aggregate) = aggregate_stats.as_mut() {
                merge_execution_stats(aggregate, &stats);
            } else {
                aggregate_stats = Some(stats);
            }
            current_mesh = Some(mesh);
            final_provenance = triangle_provenance;
            final_diagnostics = Some(diagnostics);
        }

        let mesh = current_mesh.expect("non-empty Boolean chain must produce a final mesh");
        let mut stats = aggregate_stats.expect("non-empty Boolean chain must produce stats");
        stats.input_triangles = input_triangles;
        stats.output_triangles = mesh.triangle_count();
        stats.total_time = total_started.elapsed();
        Ok(BooleanResult {
            mesh,
            triangle_provenance: final_provenance,
            stats,
            diagnostics: final_diagnostics
                .expect("non-empty Boolean chain must produce diagnostics"),
        })
    }

    pub fn boolean_instances(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        if request.algorithm == BooleanAlgorithm::Field && !(8..=512).contains(&request.resolution)
        {
            return Err(Error::InvalidResolution(request.resolution));
        }
        if request.backend == Backend::Gpu {
            return Err(Error::BackendUnavailable(
                "the wgpu backend is not enabled in this milestone",
            ));
        }

        let total_started = Instant::now();
        let prepare_started = Instant::now();
        let surface_difference = request.algorithm == BooleanAlgorithm::Surface
            && request.operation == BooleanOperation::Difference;
        let (prepared_a, hit_a) = self.prepare_for_request(a.mesh, surface_difference);
        let (prepared_b, hit_b) = self.prepare_for_request(b.mesh, surface_difference);
        let topology_a = prepared_a.topology.clone();
        let topology_b = prepared_b.topology.clone();
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let prepare_time = prepare_started.elapsed();

        if request.algorithm == BooleanAlgorithm::Surface {
            let surface_started = Instant::now();
            let solve = || {
                let candidates_started = surface_trace_enabled().then(Instant::now);
                let mut candidate_pairs =
                    self.exact_surface_candidate_pairs(a, b, &prepared_a.bvh, &prepared_b.bvh);
                candidate_pairs.sort_unstable();
                if let Some(started) = candidates_started {
                    eprintln!(
                        "Surface trace: CPU candidate pairs {:.3} ms",
                        started.elapsed().as_secs_f64() * 1_000.0
                    );
                }
                let optimization = self.surface_optimization(
                    &instance_a,
                    &instance_b,
                    &prepared_a,
                    &prepared_b,
                    request,
                );
                let mut plan = exact_surface_preview(
                    a,
                    b,
                    &prepared_a.bvh,
                    &prepared_b.bvh,
                    request.operation,
                    request.fill_rule_a,
                    request.fill_rule_b,
                    &candidate_pairs,
                    optimization,
                )?;
                let source_draft = plan.take_materialized_source_draft();
                let (surface, certified) = plan.materialize_with_certificate(a, b, source_draft)?;
                let certified_closed = certified.filter(|_| {
                    prepared_a.topology.is_closed_manifold()
                        && prepared_b.topology.is_closed_manifold()
                });
                Ok((surface, certified_closed))
            };
            #[cfg(not(target_arch = "wasm32"))]
            let (surface, certified_closed) = if a.mesh.triangle_count() + b.mesh.triangle_count()
                >= SURFACE_CPU_PARALLEL_CROSSOVER_TRIANGLES
            {
                self.cpu_pool.install(solve)?
            } else {
                solve()?
            };
            #[cfg(target_arch = "wasm32")]
            let (surface, certified_closed) = solve()?;
            let surface_time = surface_started.elapsed();
            let validation_started = Instant::now();
            let output = self.surface_output_report(&surface, certified_closed)?;
            let validation_time = validation_started.elapsed();
            let cache = self.cache_metrics(hit_a, hit_b);
            return Ok(BooleanResult {
                stats: ExecutionStats {
                    backend: Backend::Cpu,
                    input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                    output_triangles: surface.mesh.triangle_count(),
                    field_samples: 0,
                    prepare_time,
                    // This legacy name records the geometric kernel until the
                    // next stats schema revision makes it method-neutral.
                    field_time: surface_time,
                    gpu_kernel_time: None,
                    gpu_transfer_time: None,
                    gpu_readback: None,
                    extraction_time: Duration::ZERO,
                    validation_time,
                    total_time: total_started.elapsed(),
                    cache,
                },
                diagnostics: BooleanDiagnostics {
                    algorithm: BooleanAlgorithm::Surface,
                    input_a: topology_a,
                    input_b: topology_b,
                    output,
                    resolution: 0,
                    voxel_size: Vec3::ZERO,
                    approximate: false,
                },
                mesh: surface.mesh,
                triangle_provenance: Some(surface.triangle_provenance.into()),
            });
        }

        let Some(grid) = make_grid(
            &instance_a,
            &instance_b,
            request.operation,
            request.resolution,
        ) else {
            return Ok(self.empty_result(
                request,
                topology_a,
                topology_b,
                prepare_time,
                total_started.elapsed(),
                hit_a,
                hit_b,
            ));
        };
        let sample_count = grid.sample_count();
        if sample_count > self.max_field_samples {
            return Err(Error::GridTooLarge {
                samples: sample_count,
                limit: self.max_field_samples,
            });
        }

        let field_started = Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        let field = evaluate_parallel(
            grid,
            &instance_a,
            &instance_b,
            request.fill_rule_a,
            request.fill_rule_b,
            request.operation,
            &self.cpu_pool,
        );
        #[cfg(target_arch = "wasm32")]
        let field = evaluate(
            grid,
            &instance_a,
            &instance_b,
            request.fill_rule_a,
            request.fill_rule_b,
            request.operation,
        );
        let field_time = field_started.elapsed();

        let extraction_started = Instant::now();
        let mesh = self.extract_surface(&field, grid)?;
        let extraction_time = extraction_started.elapsed();

        let validation_started = Instant::now();
        let output = self.topology_report(&mesh);
        let validation_time = validation_started.elapsed();
        let cache = self.cache_metrics(hit_a, hit_b);

        Ok(BooleanResult {
            stats: ExecutionStats {
                backend: Backend::Cpu,
                input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                output_triangles: mesh.triangle_count(),
                field_samples: sample_count,
                prepare_time,
                field_time,
                gpu_kernel_time: None,
                gpu_transfer_time: None,
                gpu_readback: None,
                extraction_time,
                validation_time,
                total_time: total_started.elapsed(),
                cache,
            },
            diagnostics: BooleanDiagnostics {
                algorithm: BooleanAlgorithm::Field,
                input_a: topology_a,
                input_b: topology_b,
                output,
                resolution: request.resolution,
                voxel_size: grid.step,
                approximate: true,
            },
            mesh,
            triangle_provenance: None,
        })
    }

    /// `(candidate pairs of the last exact call, pairs its envelope holds)`
    /// of the translating-cutter envelope, if the engine keeps one.
    /// Diagnostics and tests.
    #[doc(hidden)]
    pub fn exact_candidate_envelope_pairs(&self) -> Option<(usize, usize)> {
        self.candidate_envelope
            .lock()
            .as_ref()
            .map(crate::surface::CandidateEnvelope::pair_counts)
    }

    /// Sorted candidate pairs of an exact Surface plan from the CPU broad
    /// phase. A translating cutter filters the engine's candidate envelope
    /// instead of traversing both BVHs (`overlapping_triangle_pairs_reusing`).
    /// Runs on the engine's pool from the size its Boolean does.
    ///
    /// On native targets the next envelope is gathered ahead of the cutter:
    /// once a pose has used half of the current envelope's reach, a pool
    /// task gathers one further along the drift, and the call that would
    /// have rebuilt the envelope adopts it instead. A call whose pose
    /// neither envelope covers gathers its own, as before. Every envelope
    /// passes the same coverage test, so the pairs always include every
    /// touching pair and the plan is the same.
    pub(crate) fn exact_surface_candidate_pairs(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        bvh_a: &Arc<Bvh>,
        bvh_b: &Arc<Bvh>,
    ) -> Vec<(u32, u32)> {
        let traverse = || {
            #[allow(unused_mut)]
            let mut previous = self.candidate_envelope.lock().take();
            #[cfg(not(target_arch = "wasm32"))]
            if envelope_ahead_enabled()
                && !previous
                    .as_ref()
                    .is_some_and(|envelope| envelope.covers_pose(a, b))
            {
                // The current envelope ran out: adopt the one gathered
                // ahead if it covers this pose; otherwise this call gathers
                // its own and whatever was prepared or in progress is void.
                let mut ahead = self.candidate_envelope_ahead.lock();
                match std::mem::take(&mut ahead.state) {
                    EnvelopeAheadState::Ready(envelope) if envelope.covers_pose(a, b) => {
                        previous = Some(envelope);
                        let adopted = 1 + self
                            .candidate_envelopes_adopted
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if surface_trace_enabled() {
                            eprintln!(
                                "Surface trace: exact candidate envelope gathered ahead adopted ({adopted})"
                            );
                        }
                    }
                    EnvelopeAheadState::Idle => {}
                    _ => ahead.generation += 1,
                }
            }
            let (pairs, envelope) =
                crate::surface::overlapping_triangle_pairs_reusing(a, b, bvh_a, bvh_b, previous);
            #[cfg(not(target_arch = "wasm32"))]
            if envelope_ahead_enabled()
                && let Some((pose, seed)) = envelope.as_ref().and_then(|envelope| {
                    envelope
                        .pose_ahead(a, b)
                        .map(|pose| (pose, envelope.budget_seed()))
                })
            {
                let mut ahead = self.candidate_envelope_ahead.lock();
                if matches!(ahead.state, EnvelopeAheadState::Idle) {
                    ahead.state = EnvelopeAheadState::Gathering;
                    let generation = ahead.generation;
                    let slot = Arc::clone(&self.candidate_envelope_ahead);
                    let (mesh_a, mesh_b) = (a.mesh.clone(), b.mesh.clone());
                    let transform_a = a.transform;
                    let (bvh_a, bvh_b) = (Arc::clone(bvh_a), Arc::clone(bvh_b));
                    self.cpu_pool.spawn(move || {
                        let envelope = seed.gather_at(
                            MeshInstance {
                                mesh: &mesh_a,
                                transform: transform_a,
                            },
                            MeshInstance {
                                mesh: &mesh_b,
                                transform: pose,
                            },
                            &bvh_a,
                            &bvh_b,
                        );
                        let mut ahead = slot.lock();
                        if ahead.generation == generation
                            && matches!(ahead.state, EnvelopeAheadState::Gathering)
                        {
                            // A refused gathering is not repeated for this
                            // envelope; the state resets when it runs out.
                            ahead.state = envelope
                                .map_or(EnvelopeAheadState::Refused, EnvelopeAheadState::Ready);
                        }
                    });
                }
            }
            if envelope.is_some() {
                *self.candidate_envelope.lock() = envelope;
            }
            pairs
        };
        #[cfg(not(target_arch = "wasm32"))]
        if a.mesh.triangle_count() + b.mesh.triangle_count()
            >= SURFACE_CPU_PARALLEL_CROSSOVER_TRIANGLES
        {
            return self.cpu_pool.install(traverse);
        }
        traverse()
    }

    /// How many candidate envelopes were adopted from the pool task.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn candidate_envelopes_adopted(&self) -> u64 {
        self.candidate_envelopes_adopted
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Builds and caches acceleration/topology data for one immutable mesh.
    /// This does not compute or populate an exact Boolean-result cache.
    pub fn prepare_mesh(&self, mesh: &Mesh) -> MeshPreparationStats {
        let started = Instant::now();
        let (_, hit) = self.prepare(mesh);
        let cache = self.cache.lock();
        MeshPreparationStats {
            elapsed: started.elapsed(),
            cache_hits: u64::from(hit),
            cache_misses: u64::from(!hit),
            resident_bytes: cache.resident_bytes,
            entry_count: cache.entries.len(),
        }
    }

    /// Returns a reusable spatial query object backed by the engine's shared
    /// immutable-mesh BVH cache. The Boolean, distance, picking, and future
    /// repair/remeshing paths therefore pay mesh preparation only once.
    pub fn mesh_query(&self, mesh: &Mesh) -> MeshQuery {
        let (prepared, _) = self.prepare(mesh);
        MeshQuery::from_cached(mesh, Arc::clone(&prepared.bvh))
    }

    /// Labels components while reusing the engine's cached surface adjacency.
    /// Edge connectivity is effectively linear after any Boolean, query, or
    /// explicit preparation call has populated that cache. Vertex connectivity
    /// uses the standalone dense-owner implementation because point contacts
    /// are intentionally absent from surface edge adjacency.
    pub fn mesh_components(
        &self,
        mesh: &Mesh,
        connectivity: ComponentConnectivity,
    ) -> MeshComponents {
        if connectivity == ComponentConnectivity::Edge {
            let (prepared, _) = self.prepare(mesh);
            if let Some(adjacency) = &prepared.surface_adjacency {
                return MeshComponents::from_triangle_labels(
                    mesh,
                    connectivity,
                    adjacency.component_labels(),
                );
            }
        }
        MeshComponents::analyze(mesh, connectivity)
    }

    /// Builds and caches reusable input data for a Boolean pair. Independent
    /// operands are prepared concurrently on native multi-core hosts.
    pub fn prepare_meshes(&self, a: &Mesh, b: &Mesh) -> MeshPreparationStats {
        let started = Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        let (hit_a, hit_b) = if a.fingerprint() == b.fingerprint() {
            (self.prepare(a).1, self.prepare(b).1)
        } else {
            self.cpu_pool
                .install(|| rayon::join(|| self.prepare(a).1, || self.prepare(b).1))
        };
        #[cfg(target_arch = "wasm32")]
        let (hit_a, hit_b) = (self.prepare(a).1, self.prepare(b).1);
        let cache = self.cache.lock();
        MeshPreparationStats {
            elapsed: started.elapsed(),
            cache_hits: u64::from(hit_a) + u64::from(hit_b),
            cache_misses: u64::from(!hit_a) + u64::from(!hit_b),
            resident_bytes: cache.resident_bytes,
            entry_count: cache.entries.len(),
        }
    }

    /// The exact Surface Boolean as a plan instead of a mesh, for a GPU that
    /// already holds the operands to draw it
    /// ([`crate::GpuEngine::prepare_surface_preview_from_payload`]): the
    /// same CPU broad phase, motion reuse and exact plan as
    /// [`Self::boolean_instances`], without materializing the mesh.
    /// Generated vertices carry their interpolated channels in the payload
    /// so materializing a transferred preview preserves its attributes.
    pub fn surface_preview_payload_instances(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<crate::surface::SurfacePreviewPayload> {
        if request.algorithm != BooleanAlgorithm::Surface {
            return Err(Error::BackendUnavailable(
                "a Surface payload requires BooleanAlgorithm::Surface",
            ));
        }
        let (prepared_a, _) = self.prepare(a.mesh);
        let (prepared_b, _) = self.prepare(b.mesh);
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let solve = || {
            let mut candidate_pairs =
                self.exact_surface_candidate_pairs(a, b, &prepared_a.bvh, &prepared_b.bvh);
            candidate_pairs.sort_unstable();
            let mut optimization = self.surface_optimization(
                &instance_a,
                &instance_b,
                &prepared_a,
                &prepared_b,
                request,
            );
            optimization.prepare_gpu_selection = true;
            let mut plan = exact_surface_preview(
                a,
                b,
                &prepared_a.bvh,
                &prepared_b.bvh,
                request.operation,
                request.fill_rule_a,
                request.fill_rule_b,
                &candidate_pairs,
                optimization,
            )?;
            let _ = plan.take_materialized_source_draft();
            let inputs_closed =
                prepared_a.topology.is_closed_manifold() && prepared_b.topology.is_closed_manifold();
            crate::surface::SurfacePreviewPayload::encode(a, b, &plan, inputs_closed)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let payload = if a.mesh.triangle_count() + b.mesh.triangle_count()
            >= SURFACE_CPU_PARALLEL_CROSSOVER_TRIANGLES
        {
            self.cpu_pool.install(solve)?
        } else {
            solve()?
        };
        #[cfg(target_arch = "wasm32")]
        let payload = solve()?;
        Ok(payload)
    }

    #[cfg(feature = "gpu-core")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn boolean_surface_gpu_candidates(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
        contact_pairs: &[(u32, u32)],
        gpu_pair_time: Duration,
        scene_cache_hit: bool,
        gpu_scene_resident_bytes: usize,
        gpu_scene_entry_count: usize,
        validate_output: bool,
    ) -> Result<(BooleanResult, Option<DeferredSurfaceChannels>)> {
        let total_started = Instant::now();
        let prepare_started = Instant::now();
        let (prepared_a, hit_a) = self.prepare(a.mesh);
        let (prepared_b, hit_b) = self.prepare(b.mesh);
        let topology_a = prepared_a.topology.clone();
        let topology_b = prepared_b.topology.clone();
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let prepare_time = prepare_started.elapsed();
        let split_started = Instant::now();
        let optimization =
            self.surface_optimization(&instance_a, &instance_b, &prepared_a, &prepared_b, request);
        let solve = || {
            let plan = exact_surface_preview(
                a,
                b,
                &prepared_a.bvh,
                &prepared_b.bvh,
                request.operation,
                request.fill_rule_a,
                request.fill_rule_b,
                contact_pairs,
                optimization,
            )?;
            if validate_output {
                Ok((materialize_preview_plan(a, b, &plan)?, None))
            } else {
                materialize_compact_draw(a, b, plan)
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (surface, deferred_channels) = if a.mesh.triangle_count() + b.mesh.triangle_count()
            >= SURFACE_CPU_PARALLEL_CROSSOVER_TRIANGLES
        {
            self.cpu_pool.install(solve)?
        } else {
            solve()?
        };
        #[cfg(target_arch = "wasm32")]
        let (surface, deferred_channels) = solve()?;
        let split_time = split_started.elapsed();
        let (output, validation_time) = if validate_output {
            let validation_started = Instant::now();
            // The full audit with the exact volume, as the cpu-only lane
            // reports it (`surface_output_report`), so both GPU lanes report
            // the cpu-only volume bit for bit.
            let output = self.surface_audit_report(&surface.mesh);
            (output, validation_started.elapsed())
        } else {
            (TopologyReport::default(), Duration::ZERO)
        };
        let mut cache = self.cache_metrics(hit_a, hit_b);
        cache.gpu_scene_hits = u64::from(scene_cache_hit);
        cache.gpu_scene_misses = u64::from(!scene_cache_hit);
        cache.gpu_resident_bytes = gpu_scene_resident_bytes;
        cache.gpu_entry_count = gpu_scene_entry_count;
        Ok((
            BooleanResult {
                stats: ExecutionStats {
                    backend: Backend::Gpu,
                    input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                    output_triangles: surface.mesh.triangle_count(),
                    field_samples: 0,
                    prepare_time,
                    field_time: gpu_pair_time + split_time,
                    gpu_kernel_time: None,
                    // Candidate-pair readback is the only device-host transfer in
                    // this hybrid correctness milestone. Production normally uses
                    // one speculative submission; the A/B control uses two.
                    gpu_transfer_time: Some(gpu_pair_time),
                    gpu_readback: None,
                    extraction_time: split_time,
                    validation_time,
                    total_time: gpu_pair_time + total_started.elapsed(),
                    cache,
                },
                diagnostics: BooleanDiagnostics {
                    algorithm: BooleanAlgorithm::Surface,
                    input_a: topology_a,
                    input_b: topology_b,
                    output,
                    resolution: 0,
                    voxel_size: Vec3::ZERO,
                    approximate: false,
                },
                mesh: surface.mesh,
                triangle_provenance: Some(surface.triangle_provenance.into()),
            },
            deferred_channels,
        ))
    }

    #[cfg(feature = "gpu-core")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn surface_preview_gpu_plan(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
        contact_pairs: &[(u32, u32)],
        prepare_gpu_selection: bool,
        gpu_pair_time: Duration,
        gpu_pair_transfer_time: Option<Duration>,
        scene_cache_hit: bool,
        gpu_scene_resident_bytes: usize,
        gpu_scene_entry_count: usize,
    ) -> Result<(SurfacePreviewPlan, ExecutionStats, BooleanDiagnostics)> {
        let total_started = Instant::now();
        let prepare_started = Instant::now();
        let (prepared_a, hit_a) = self.prepare(a.mesh);
        let (prepared_b, hit_b) = self.prepare(b.mesh);
        let topology_a = prepared_a.topology.clone();
        let topology_b = prepared_b.topology.clone();
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let prepare_time = prepare_started.elapsed();
        let split_started = Instant::now();
        let mut optimization =
            self.surface_optimization(&instance_a, &instance_b, &prepared_a, &prepared_b, request);
        optimization.prepare_gpu_selection = prepare_gpu_selection;
        #[cfg(not(target_arch = "wasm32"))]
        let solve = || {
            exact_surface_preview(
                a,
                b,
                &prepared_a.bvh,
                &prepared_b.bvh,
                request.operation,
                request.fill_rule_a,
                request.fill_rule_b,
                contact_pairs,
                optimization,
            )
        };
        #[cfg(not(target_arch = "wasm32"))]
        let plan = if a.mesh.triangle_count() + b.mesh.triangle_count()
            >= SURFACE_CPU_PARALLEL_CROSSOVER_TRIANGLES
        {
            self.cpu_pool.install(solve)?
        } else {
            solve()?
        };
        #[cfg(target_arch = "wasm32")]
        let plan = exact_surface_preview(
            a,
            b,
            &prepared_a.bvh,
            &prepared_b.bvh,
            request.operation,
            request.fill_rule_a,
            request.fill_rule_b,
            contact_pairs,
            optimization,
        )?;
        let split_time = split_started.elapsed();
        let mut cache = self.cache_metrics(hit_a, hit_b);
        cache.gpu_scene_hits = u64::from(scene_cache_hit);
        cache.gpu_scene_misses = u64::from(!scene_cache_hit);
        cache.gpu_resident_bytes = gpu_scene_resident_bytes;
        cache.gpu_entry_count = gpu_scene_entry_count;
        let output_triangles = plan.triangle_count;
        Ok((
            plan,
            ExecutionStats {
                backend: Backend::Gpu,
                input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                output_triangles,
                field_samples: 0,
                prepare_time,
                field_time: gpu_pair_time + split_time,
                gpu_kernel_time: None,
                gpu_transfer_time: gpu_pair_transfer_time,
                gpu_readback: None,
                extraction_time: split_time,
                validation_time: Duration::ZERO,
                total_time: gpu_pair_time + total_started.elapsed(),
                cache,
            },
            BooleanDiagnostics {
                algorithm: BooleanAlgorithm::Surface,
                input_a: topology_a,
                input_b: topology_b,
                output: TopologyReport::default(),
                resolution: 0,
                voxel_size: Vec3::ZERO,
                approximate: false,
            },
        ))
    }

    pub fn clear_cache(&self) {
        self.cache.lock().clear();
    }

    pub(crate) fn extract_surface(&self, field: &[f32], grid: GridSpec) -> Result<Mesh> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_extraction {
            return extract_surface_parallel(field, grid, &self.cpu_pool);
        }
        extract_surface_sequential(field, grid)
    }

    pub(crate) fn extract_surface_masked(
        &self,
        field: &[f32],
        active_cells: &[u32],
        grid: GridSpec,
    ) -> Result<Mesh> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_extraction {
            return extract_surface_parallel_masked(field, active_cells, grid, &self.cpu_pool);
        }
        extract_surface_sequential_masked(field, active_cells, grid)
    }

    pub(crate) fn assemble_surface_cells(
        &self,
        active_indices: &[u32],
        samples: &[SurfaceCellSample],
        grid: GridSpec,
    ) -> Result<Mesh> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_extraction {
            return assemble_surface_cells_parallel(active_indices, samples, grid, &self.cpu_pool);
        }
        assemble_surface_cells_sequential(active_indices, samples, grid)
    }

    pub(crate) fn topology_report(&self, mesh: &Mesh) -> TopologyReport {
        if self.sorted_validation {
            return TopologyReport::analyze_sorted(mesh);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_validation {
            return TopologyReport::analyze_parallel_sorted(mesh, &self.cpu_pool);
        }
        TopologyReport::analyze(mesh)
    }

    /// The output report of a materialized Surface plan. `certified` is the
    /// plan's output certificate (`SurfacePreviewPlan::output_certificate`),
    /// already gated by closed manifold inputs: `Some(k)` when every output
    /// edge is matched by exactly one reverse edge, with `k == 0` only when
    /// no output triangle can fail the relative-area test on the output's
    /// own coordinates (no patch sliver, and the source triangles proven
    /// clear). The edge counts of the full audit are then zero.
    /// With `k == 0` the report is the certified one (no degenerate
    /// triangles, the materializer's exact signed volume). With `k > 0` the
    /// degenerate count is recomputed as the full audit computes it (every
    /// triangle) while the edge matching is skipped. Anything else is the
    /// full audit ([`Self::surface_audit_report`]).
    ///
    /// Every Surface report carries the exact signed volume: the per-triangle
    /// terms of [`TopologyReport::analyze`], summed exactly and rounded once
    /// (Section 25 of `benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`), so it does not
    /// depend on the order or the threads that summed it.
    /// `CRATER_AUDIT_TOPOLOGY_CERTIFICATE` (native) compares every
    /// certified report with the full audit; they must be equal bit for bit.
    pub(crate) fn surface_output_report(
        &self,
        surface: &crate::surface::SurfaceOutput,
        certified: Option<usize>,
    ) -> Result<TopologyReport> {
        let output = match (certified, surface.certified_signed_volume) {
            (Some(0), Some(signed_volume)) => TopologyReport {
                vertex_count: surface.mesh.vertex_count(),
                triangle_count: surface.mesh.triangle_count(),
                signed_volume,
                ..TopologyReport::default()
            },
            (Some(0), None) => self.certified_closed_topology_report(&surface.mesh),
            (Some(_), _) => self.certified_closed_degenerate_report(&surface.mesh),
            _ => return Ok(self.surface_audit_report(&surface.mesh)),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if crate::screen_env::is_set("CRATER_AUDIT_TOPOLOGY_CERTIFICATE") {
            let audited = self.surface_audit_report(&surface.mesh);
            if !certified_topology_matches_full_audit(&output, &audited) {
                return Err(Error::InvalidOutput(format!(
                    "certified Surface topology differs from a full audit: certified={output:#?}, audited={audited:#?}"
                )));
            }
        }
        Ok(output)
    }

    /// The full audit of a Surface output: [`Self::topology_report`] with
    /// the exact signed volume ([`TopologyReport::exact_signed_volume`]).
    pub(crate) fn surface_audit_report(&self, mesh: &Mesh) -> TopologyReport {
        let mut report = self.topology_report(mesh);
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_validation {
            report.signed_volume = TopologyReport::exact_signed_volume_parallel(mesh, &self.cpu_pool);
            return report;
        }
        report.signed_volume = TopologyReport::exact_signed_volume(mesh);
        report
    }

    /// The full audit's degenerate count and signed volume of a certified
    /// closed output (see [`TopologyReport::analyze_certified_closed_with_degenerates`]).
    pub(crate) fn certified_closed_degenerate_report(&self, mesh: &Mesh) -> TopologyReport {
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_validation {
            return TopologyReport::analyze_certified_closed_with_degenerates_parallel(
                mesh,
                &self.cpu_pool,
            );
        }
        TopologyReport::analyze_certified_closed_with_degenerates(mesh)
    }

    pub(crate) fn certified_closed_topology_report(&self, mesh: &Mesh) -> TopologyReport {
        #[cfg(not(target_arch = "wasm32"))]
        if self.parallel_validation {
            return TopologyReport::analyze_certified_closed_parallel(mesh, &self.cpu_pool);
        }
        TopologyReport::analyze_certified_closed(mesh)
    }

    pub(crate) fn prepare<'a>(&self, mesh: &'a Mesh) -> (Arc<PreparedMesh<'a>>, bool) {
        self.prepare_for_request(mesh, false)
    }

    fn prepare_for_request<'a>(
        &self,
        mesh: &'a Mesh,
        surface_difference: bool,
    ) -> (Arc<PreparedMesh<'a>>, bool) {
        #[cfg(target_arch = "wasm32")]
        let _ = surface_difference;
        let fingerprint = mesh.fingerprint();
        if let Some(prepared) = self.cache.lock().get(fingerprint) {
            // SAFETY-FREE lifetime narrowing: cached records store only mesh-independent
            // BVH data. The current immutable mesh reference is installed below.
            return (
                Arc::new(PreparedMesh {
                    mesh,
                    bvh: Arc::clone(&prepared.bvh),
                    surface_adjacency: prepared.surface_adjacency.clone(),
                    bounds: prepared.bounds,
                    topology: prepared.topology.clone(),
                    byte_size: prepared.byte_size,
                }),
                true,
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        let prepare_started = Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        let (bvh_build, topology_build) = self.cpu_pool.install(|| {
            rayon::join(
                || {
                    let stage_started = Instant::now();
                    let bvh = Arc::new(if self.bvh_median_partition {
                        Bvh::build(mesh)
                    } else {
                        Bvh::build_with_median_partition(mesh, false)
                    });
                    let bvh_time = stage_started.elapsed();
                    let stage_started = Instant::now();
                    let bounds = mesh.bounds();
                    (bvh, bounds, bvh_time, stage_started.elapsed())
                },
                || {
                    // The sorted adjacency already contains every directed source edge.
                    // On the large default path its runs can supply the input edge audit.
                    if mesh.triangle_count() >= 65_536
                        && mesh.vertex_count() < (1_usize << 31)
                        && self.parallel_validation
                        && !self.sorted_validation
                        && self.cpu_pool.current_num_threads() > 1
                    {
                        let started = Instant::now();
                        let (((degenerate, volume), face_time), (prepared, adjacency_time)) =
                            rayon::join(
                                || {
                                    let stage = Instant::now();
                                    let terms = TopologyReport::prepared_face_terms(mesh);
                                    (terms, stage.elapsed())
                                },
                                || {
                                    let stage = Instant::now();
                                    let result = TriangleAdjacency::build_with_topology_edges(
                                        mesh, surface_difference,
                                    );
                                    (result, stage.elapsed())
                                },
                            );
                        if let Some((adjacency, mut report)) = prepared {
                            report.degenerate_triangles = degenerate;
                            report.signed_volume = volume;
                            return ((report, face_time), (Some(Arc::new(adjacency)), adjacency_time));
                        }
                        return ((self.topology_report(mesh), started.elapsed()), (None, adjacency_time));
                    }
                    rayon::join(
                        || {
                            let stage_started = Instant::now();
                            let topology = self.topology_report(mesh);
                            (topology, stage_started.elapsed())
                        },
                        || {
                            let stage_started = Instant::now();
                            let adjacency = TriangleAdjacency::build(mesh).map(Arc::new);
                            (adjacency, stage_started.elapsed())
                        },
                    )
                },
            )
        });
        #[cfg(not(target_arch = "wasm32"))]
        let (bvh, bounds, bvh_time, bounds_time) = bvh_build;
        #[cfg(not(target_arch = "wasm32"))]
        let ((topology, topology_time), (surface_adjacency, adjacency_time)) = topology_build;
        #[cfg(target_arch = "wasm32")]
        let bvh = Arc::new(if self.bvh_median_partition {
            Bvh::build(mesh)
        } else {
            Bvh::build_with_median_partition(mesh, false)
        });
        #[cfg(target_arch = "wasm32")]
        let bounds = mesh.bounds();
        #[cfg(target_arch = "wasm32")]
        let topology = self.topology_report(mesh);
        #[cfg(target_arch = "wasm32")]
        let surface_adjacency = TriangleAdjacency::build(mesh).map(Arc::new);
        #[cfg(not(target_arch = "wasm32"))]
        if crate::screen_env::is_set("CRATER_TRACE_PREPARE") {
            eprintln!(
                "BoolCompute prepare trace: triangles={} total={:.3} ms bvh={:.3} ms bounds={:.3} ms topology={:.3} ms adjacency={:.3} ms",
                mesh.triangle_count(),
                prepare_started.elapsed().as_secs_f64() * 1_000.0,
                bvh_time.as_secs_f64() * 1_000.0,
                bounds_time.as_secs_f64() * 1_000.0,
                topology_time.as_secs_f64() * 1_000.0,
                adjacency_time.as_secs_f64() * 1_000.0,
            );
        }
        let byte_size = bvh.byte_size()
            + surface_adjacency
                .as_deref()
                .map_or(0, TriangleAdjacency::byte_size)
            + std::mem::size_of::<Bounds>()
            + std::mem::size_of::<TopologyReport>();
        self.cache.lock().insert(
            fingerprint,
            CachedPrepared {
                bvh: Arc::clone(&bvh),
                surface_adjacency: surface_adjacency.clone(),
                bounds,
                topology: topology.clone(),
                byte_size,
            },
        );
        (
            Arc::new(PreparedMesh {
                mesh,
                bvh,
                surface_adjacency,
                bounds,
                topology,
                byte_size,
            }),
            false,
        )
    }

    fn surface_optimization<'a>(
        &'a self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        prepared_a: &'a PreparedMesh<'_>,
        prepared_b: &'a PreparedMesh<'_>,
        request: BooleanRequest,
    ) -> SurfaceOptimization<'a> {
        // The exact surface Boolean needs only combinatorial closure.
        let closed = TopologyReport::is_closed_oriented;
        let closed_a = closed(&prepared_a.topology);
        let closed_b = closed(&prepared_b.topology);
        // An OrientedSheet operand's volume is by definition behind its
        // winding, so its winding never points into it.
        let reverse_a = closed_a
            && request.fill_rule_a == FillRule::EvenOdd
            && prepared_a.topology.signed_volume * f64::from(a.orientation_sign) < 0.0;
        let reverse_b = closed_b
            && request.fill_rule_b == FillRule::EvenOdd
            && prepared_b.topology.signed_volume * f64::from(b.orientation_sign) < 0.0;
        let eligible = self.surface_region_classification
            && request.fill_rule_a == FillRule::EvenOdd
            && request.fill_rule_b == FillRule::EvenOdd
            && prepared_a.surface_adjacency.is_some()
            && prepared_b.surface_adjacency.is_some();
        if !eligible {
            return SurfaceOptimization {
                prepare_gpu_selection: false,
                adjacency_a: None,
                adjacency_b: None,
                shared_adjacency_a: None,
                shared_adjacency_b: None,
                exact_reuse: Some(&self.exact_reuse),
                reverse_a,
                reverse_b,
                closed_a,
                closed_b,
            };
        }
        SurfaceOptimization {
            prepare_gpu_selection: false,
            adjacency_a: prepared_a.surface_adjacency.as_deref(),
            adjacency_b: prepared_b.surface_adjacency.as_deref(),
            shared_adjacency_a: prepared_a.surface_adjacency.as_ref(),
            shared_adjacency_b: prepared_b.surface_adjacency.as_ref(),
            exact_reuse: Some(&self.exact_reuse),
            reverse_a,
            reverse_b,
            closed_a,
            closed_b,
        }
    }

    pub(crate) fn cache_metrics(&self, hit_a: bool, hit_b: bool) -> CacheMetrics {
        let cache = self.cache.lock();
        CacheMetrics {
            bvh_hits: hit_a as u64 + hit_b as u64,
            bvh_misses: (!hit_a) as u64 + (!hit_b) as u64,
            resident_bytes: cache.resident_bytes,
            entry_count: cache.entries.len(),
            gpu_scene_hits: 0,
            gpu_scene_misses: 0,
            gpu_resident_bytes: 0,
            gpu_entry_count: 0,
            gpu_field_hits: 0,
            gpu_field_misses: 0,
            gpu_field_resident_bytes: 0,
            gpu_field_entry_count: 0,
            gpu_scratch_hits: 0,
            gpu_scratch_misses: 0,
            gpu_scratch_resident_bytes: 0,
            gpu_scratch_entry_count: 0,
            surface_preview_plan_hits: 0,
            surface_preview_plan_misses: 0,
            surface_preview_plan_resident_bytes: 0,
            surface_preview_plan_entry_count: 0,
            surface_materialized_hits: 0,
            surface_materialized_misses: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn empty_result(
        &self,
        request: BooleanRequest,
        input_a: TopologyReport,
        input_b: TopologyReport,
        prepare_time: Duration,
        total_time: Duration,
        hit_a: bool,
        hit_b: bool,
    ) -> BooleanResult {
        let mesh = Mesh::empty_internal();
        BooleanResult {
            stats: ExecutionStats {
                backend: Backend::Cpu,
                input_triangles: input_a.triangle_count + input_b.triangle_count,
                output_triangles: 0,
                field_samples: 0,
                prepare_time,
                field_time: Duration::ZERO,
                gpu_kernel_time: None,
                gpu_transfer_time: None,
                gpu_readback: None,
                extraction_time: Duration::ZERO,
                validation_time: Duration::ZERO,
                total_time,
                cache: self.cache_metrics(hit_a, hit_b),
            },
            diagnostics: BooleanDiagnostics {
                algorithm: request.algorithm,
                input_a,
                input_b,
                output: TopologyReport::default(),
                resolution: request.resolution,
                voxel_size: Vec3::ZERO,
                approximate: request.algorithm == BooleanAlgorithm::Field,
            },
            mesh,
            triangle_provenance: None,
        }
    }
}

pub(crate) fn merge_execution_stats(aggregate: &mut ExecutionStats, stage: &ExecutionStats) {
    if stage.backend == Backend::Gpu {
        aggregate.backend = Backend::Gpu;
    }
    aggregate.input_triangles = aggregate
        .input_triangles
        .saturating_add(stage.input_triangles);
    aggregate.output_triangles = stage.output_triangles;
    aggregate.field_samples = aggregate.field_samples.saturating_add(stage.field_samples);
    aggregate.prepare_time += stage.prepare_time;
    aggregate.field_time += stage.field_time;
    if let Some(duration) = stage.gpu_kernel_time {
        *aggregate.gpu_kernel_time.get_or_insert(Duration::ZERO) += duration;
    }
    if let Some(duration) = stage.gpu_transfer_time {
        *aggregate.gpu_transfer_time.get_or_insert(Duration::ZERO) += duration;
    }
    if let Some(readback) = stage.gpu_readback {
        if let Some(aggregate_readback) = aggregate.gpu_readback.as_mut() {
            aggregate_readback.path = readback.path;
            aggregate_readback.duration += readback.duration;
            aggregate_readback.active_surface_cells = readback.active_surface_cells;
            aggregate_readback.surface_capacity = readback.surface_capacity;
            aggregate_readback.copied_bytes = aggregate_readback
                .copied_bytes
                .saturating_add(readback.copied_bytes);
        } else {
            aggregate.gpu_readback = Some(readback);
        }
    }
    aggregate.extraction_time += stage.extraction_time;
    aggregate.validation_time += stage.validation_time;
    aggregate.total_time += stage.total_time;
    merge_cache_metrics(&mut aggregate.cache, &stage.cache);
}

fn merge_cache_metrics(aggregate: &mut CacheMetrics, stage: &CacheMetrics) {
    aggregate.bvh_hits = aggregate.bvh_hits.saturating_add(stage.bvh_hits);
    aggregate.bvh_misses = aggregate.bvh_misses.saturating_add(stage.bvh_misses);
    aggregate.resident_bytes = stage.resident_bytes;
    aggregate.entry_count = stage.entry_count;
    aggregate.gpu_scene_hits = aggregate
        .gpu_scene_hits
        .saturating_add(stage.gpu_scene_hits);
    aggregate.gpu_scene_misses = aggregate
        .gpu_scene_misses
        .saturating_add(stage.gpu_scene_misses);
    aggregate.gpu_resident_bytes = stage.gpu_resident_bytes;
    aggregate.gpu_entry_count = stage.gpu_entry_count;
    aggregate.gpu_field_hits = aggregate
        .gpu_field_hits
        .saturating_add(stage.gpu_field_hits);
    aggregate.gpu_field_misses = aggregate
        .gpu_field_misses
        .saturating_add(stage.gpu_field_misses);
    aggregate.gpu_field_resident_bytes = stage.gpu_field_resident_bytes;
    aggregate.gpu_field_entry_count = stage.gpu_field_entry_count;
    aggregate.gpu_scratch_hits = aggregate
        .gpu_scratch_hits
        .saturating_add(stage.gpu_scratch_hits);
    aggregate.gpu_scratch_misses = aggregate
        .gpu_scratch_misses
        .saturating_add(stage.gpu_scratch_misses);
    aggregate.gpu_scratch_resident_bytes = stage.gpu_scratch_resident_bytes;
    aggregate.gpu_scratch_entry_count = stage.gpu_scratch_entry_count;
    aggregate.surface_preview_plan_hits = aggregate
        .surface_preview_plan_hits
        .saturating_add(stage.surface_preview_plan_hits);
    aggregate.surface_preview_plan_misses = aggregate
        .surface_preview_plan_misses
        .saturating_add(stage.surface_preview_plan_misses);
    aggregate.surface_preview_plan_resident_bytes = stage.surface_preview_plan_resident_bytes;
    aggregate.surface_preview_plan_entry_count = stage.surface_preview_plan_entry_count;
    aggregate.surface_materialized_hits = aggregate
        .surface_materialized_hits
        .saturating_add(stage.surface_materialized_hits);
    aggregate.surface_materialized_misses = aggregate
        .surface_materialized_misses
        .saturating_add(stage.surface_materialized_misses);
}

pub(crate) struct PreparedMesh<'a> {
    pub mesh: &'a Mesh,
    pub bvh: Arc<Bvh>,
    pub surface_adjacency: Option<Arc<TriangleAdjacency>>,
    pub bounds: Bounds,
    pub topology: TopologyReport,
    #[allow(dead_code)]
    pub byte_size: usize,
}

pub(crate) struct PreparedInstance<'a> {
    pub prepared: &'a PreparedMesh<'a>,
    pub world_from_local: Mat4,
    pub local_from_world: Mat4,
    pub world_bounds: Bounds,
    pub uniform_scale: f32,
    pub orientation_sign: f32,
}

impl<'a> PreparedInstance<'a> {
    pub(crate) fn new(instance: MeshInstance<'a>, prepared: &'a PreparedMesh<'a>) -> Result<Self> {
        let similarity = decompose_uniform_similarity(instance.transform)?;
        let world_bounds = prepared.bounds.transformed(instance.transform);
        if prepared.bounds.min.cmple(prepared.bounds.max).all()
            && (!world_bounds.min.is_finite() || !world_bounds.max.is_finite())
        {
            return Err(Error::UnsupportedTransform);
        }
        Ok(Self {
            prepared,
            world_from_local: instance.transform,
            local_from_world: similarity.local_from_world,
            world_bounds,
            uniform_scale: similarity.uniform_scale,
            orientation_sign: similarity.orientation_sign,
        })
    }
}

#[derive(Clone)]
struct CachedPrepared {
    bvh: Arc<Bvh>,
    surface_adjacency: Option<Arc<TriangleAdjacency>>,
    bounds: Bounds,
    topology: TopologyReport,
    byte_size: usize,
}

struct CacheEntry {
    prepared: CachedPrepared,
    last_used: u64,
}

struct MeshCache {
    entries: HashMap<MeshFingerprint, CacheEntry>,
    capacity_bytes: usize,
    resident_bytes: usize,
    clock: u64,
}

impl MeshCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity_bytes,
            resident_bytes: 0,
            clock: 0,
        }
    }

    fn get(&mut self, key: MeshFingerprint) -> Option<CachedPrepared> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(&key)?;
        entry.last_used = self.clock;
        Some(entry.prepared.clone())
    }

    fn insert(&mut self, key: MeshFingerprint, prepared: CachedPrepared) {
        self.clock = self.clock.wrapping_add(1);
        if let Some(previous) = self.entries.remove(&key) {
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(previous.prepared.byte_size);
        }
        self.resident_bytes += prepared.byte_size;
        self.entries.insert(
            key,
            CacheEntry {
                prepared,
                last_used: self.clock,
            },
        );
        while self.resident_bytes > self.capacity_bytes && self.entries.len() > 1 {
            let Some((&oldest_key, _)) =
                self.entries.iter().min_by_key(|(_, entry)| entry.last_used)
            else {
                break;
            };
            if let Some(entry) = self.entries.remove(&oldest_key) {
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.prepared.byte_size);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.resident_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use crate::primitives::{cube, uv_sphere};
    use crate::{Backend, BooleanOperation, BooleanRequest};

    use super::Engine;

    #[test]
    fn immutable_mesh_metadata_is_reused_with_the_bvh() {
        let mesh = cube(2.0).unwrap();
        let engine = Engine::default();

        let (cold, cold_hit) = engine.prepare(&mesh);
        assert!(!cold_hit);
        assert_eq!(cold.bounds, mesh.bounds());
        assert_eq!(cold.topology, mesh.topology_report());

        let (resident, resident_hit) = engine.prepare(&mesh);
        assert!(resident_hit);
        assert_eq!(resident.bounds, cold.bounds);
        assert_eq!(resident.topology, cold.topology);
    }

    #[test]
    fn median_partition_bvh_preserves_the_exact_boolean_mesh() {
        let a = cube(2.0).unwrap();
        let b = uv_sphere(0.72, 32, 16).unwrap();
        let control = Engine::builder().bvh_median_partition(false).build();
        let candidate = Engine::builder().bvh_median_partition(true).build();
        let request = BooleanRequest {
            algorithm: crate::BooleanAlgorithm::Field,
            operation: BooleanOperation::Difference,
            backend: Backend::Cpu,
            resolution: 32,
            ..BooleanRequest::default()
        };

        let control_result = control.boolean(&a, &b, request).unwrap();
        let candidate_result = candidate.boolean(&a, &b, request).unwrap();
        assert_eq!(candidate_result.mesh, control_result.mesh);
        assert_eq!(
            candidate_result.diagnostics.output,
            control_result.diagnostics.output
        );
    }
}
