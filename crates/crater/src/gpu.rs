use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

#[cfg(target_arch = "wasm32")]
use std::rc::Rc as GpuShared;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc as GpuShared;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use bytemuck::{Pod, Zeroable};
use futures_channel::oneshot;
use glam::Mat4;
use parking_lot::Mutex;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::bvh::{LEAF_BIT, PackedBvhNode};
#[cfg(all(test, not(target_arch = "wasm32")))]
use crate::engine::certified_topology_matches_full_audit;
use crate::engine::{
    Backend, BooleanAlgorithm, BooleanDiagnostics, BooleanRequest, BooleanResult, BooleanStage,
    CacheMetrics, Engine, EngineBuilder, ExecutionStats, FillRule, GpuReadbackPath,
    GpuReadbackStats, MeshInstance, PreparedInstance, merge_execution_stats,
};
use crate::field::{GridSpec, SurfaceCellSample, make_bounds_grid, make_grid};
use crate::similarity::local_b_from_local_a_f64;
use crate::surface::SurfacePreviewPlan;
use crate::{
    BooleanOperand, Bounds, Error, Mesh, MeshFingerprint, Result, TopologyReport,
    TriangleProvenance, TriangleProvenanceMap,
};

const WORKGROUP_SIZE: u32 = 256;
// Bound every invariant-field command on native and WebGPU. Giant scenes can
// make a 128K-sample BVH dispatch long enough for a driver watchdog to stop it
// without a device error. Smaller commands keep worst-case work schedulable;
// an explicit completion counter below prevents partial fields being cached.
const MAX_CACHE_DISPATCH_SAMPLES: usize = 16 * 1024;
// A chained exact Surface request pays scene packing and synchronization at
// every intermediate boundary. Keep those stages on CPU until their current
// boundary is large enough to amortize the per-stage GPU overhead; the final
// GPU Mesh stage is still always assembled into resident render buffers.
const SURFACE_CHAIN_GPU_CROSSOVER_TRIANGLES: usize = 250_000;
// A field copy costs more than the avoided traversal on smaller grids. Keep
// those on the original one-pass path and reserve region dispatch for the
// sustained-throughput tiers where the same-host A/B establishes a win.
const MIN_DIFFERENCE_REGION_SAMPLES: usize = 512 * 1024;
const MIN_SURFACE_CELL_MASK_SAMPLES: usize = 512 * 1024;
// Bound the speculative append allocation by both a smooth-surface estimate
// and the full-field transfer it replaces. Overflow is detected on the GPU and
// falls back to the ordinary exact readback.
const SURFACE_EMISSION_BOUNDARY_MULTIPLIER: usize = 2;
const SURFACE_EMISSION_STATE_WORDS: usize = 4;
const RENDER_STATE_WORDS: usize = 12;
const REMAP_DISPATCH_WORDS: usize = 3;
const RENDER_SURFACE_CELL_BOUNDARY_MULTIPLIER: u64 = 4;
const RENDER_VERTICES_PER_SURFACE_CELL: usize = 4;
const RENDER_INDICES_PER_SURFACE_CELL: usize = 36;
const PREVIEW_TRIANGLE_SOUP_MAX_SAMPLES: usize = 64 * 64 * 64;
const METAL_PREVIEW_TRIANGLE_SOUP_MAX_SAMPLES: usize = 128 * 128 * 128;
const DEFAULT_GPU_CROSSOVER_WORK: u64 = 200_000;
const SURFACE_GPU_CROSSOVER_TRIANGLES: usize = 256;
const DEFAULT_GPU_CACHE_CAPACITY_BYTES: usize = 1024 * 1024 * 1024;
const DEFAULT_GPU_FIELD_CACHE_CAPACITY_BYTES: usize = 512 * 1024 * 1024;
const DEFAULT_GPU_SCRATCH_CAPACITY_BYTES: usize = 512 * 1024 * 1024;
const DEFAULT_SURFACE_PREVIEW_PLAN_CACHE_CAPACITY_BYTES: usize = 256 * 1024 * 1024;
const SURFACE_PAIR_INITIAL_CAPACITY_SCALE: u64 = 48;
/// Triangles of both operands below which an exact Surface plan takes its
/// candidate pairs from the CPU broad phase whatever the pose: the GPU pass
/// (upload, dispatch, fence and readback) costs more than a full traversal.
/// Measured with a cutter that outruns its envelope on every call: at
/// 31,360 triangles the CPU broad phase wins (2.6 against 3.9 ms per
/// call), at 60,800 the GPU pass does (2.9 against 3.6 ms).
#[cfg(not(target_arch = "wasm32"))]
const SURFACE_CPU_CANDIDATE_SMALL_TRIANGLES: usize = 49_152;
/// The same bound for a translating cutter, whose CPU broad phase filters a
/// candidate envelope on most calls (`EXACT_BOOLEAN_DESIGN.md`, Section 22).
/// Above it the envelope's rebuild calls cost more than the GPU pass.
#[cfg(not(target_arch = "wasm32"))]
const SURFACE_CPU_CANDIDATE_ENVELOPE_TRIANGLES: usize = 131_072;

fn reusable_surface_pair_capacity(actual: u32, desired: u32) -> bool {
    actual >= desired && u64::from(actual) <= u64::from(desired).saturating_mul(2).max(256)
}

fn preview_triangle_soup_max_samples(backend: wgpu::Backend) -> usize {
    if backend == wgpu::Backend::Metal {
        METAL_PREVIEW_TRIANGLE_SOUP_MAX_SAMPLES
    } else {
        PREVIEW_TRIANGLE_SOUP_MAX_SAMPLES
    }
}

fn same_linear_transform(left: Mat4, right: Mat4) -> bool {
    [left.x_axis, left.y_axis, left.z_axis]
        .into_iter()
        .zip([right.x_axis, right.y_axis, right.z_axis])
        .all(|(left, right)| left == right)
        && left.w_axis.w == right.w_axis.w
}

/// Builds the A-local to B-local transform used by the exact Surface pair
/// shaders, rejecting values that WebGPU may flush to zero or cannot represent.
///
/// The multiplication is deliberately performed in `f64`: two individually
/// valid similarity transforms can have a relative scale outside `f32` even
/// though both input matrices and their CPU inverses are finite. Sending that
/// overflowed or subnormal matrix to WGSL would silently change the candidate
/// set. Same-scale extreme instances remain eligible because only their
/// well-conditioned relative transform is uploaded.
fn surface_gpu_relative_transform(
    world_from_local_a: Mat4,
    world_from_local_b: Mat4,
) -> Option<Mat4> {
    let values = local_b_from_local_a_f64(world_from_local_a, world_from_local_b)
        .ok()?
        .to_cols_array();
    let min_normal = f64::from(f32::MIN_POSITIVE);
    let max = f64::from(f32::MAX);
    if values.iter().any(|&value| {
        !value.is_finite() || value.abs() > max || (value != 0.0 && value.abs() < min_normal)
    }) {
        return None;
    }
    Some(Mat4::from_cols_array(&values.map(|value| value as f32)))
}

fn surface_gpu_relative_transform_for_instances(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
) -> Option<Mat4> {
    surface_gpu_relative_transform(a.transform, b.transform)
}

/// The explicit choice of an exact plan's candidate source (A/B switch):
/// `configured` is the builder's choice; without one in native screens,
/// `BOOLCOMPUTE_SURFACE_CPU_CANDIDATES=0` keeps the GPU pass and `=1` takes
/// the CPU broad phase for every exact plan. `None`: the default rules.
fn surface_cpu_candidates_forced(configured: Option<bool>) -> Option<bool> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        configured.or_else(|| {
            *FORCED.get_or_init(|| {
                crate::screen_env::var("BOOLCOMPUTE_SURFACE_CPU_CANDIDATES")
                    .map(|value| !matches!(value.as_str(), "0" | "false" | "off"))
            })
        })
    }
    #[cfg(target_arch = "wasm32")]
    configured
}

/// Whether an exact Surface plan of the GPU lanes takes its candidate pairs
/// from the CPU broad phase instead of the GPU pair pass. The plan depends
/// only on the pairs that touch, and both sources hold every one of them, so
/// the plan is the same. Native only: the browser's CPU traversal is serial.
/// The explicit switch ([`surface_cpu_candidates_forced`]) wins.
#[cfg(not(target_arch = "wasm32"))]
fn surface_cpu_candidates_preferred(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    request: BooleanRequest,
    configured: Option<bool>,
) -> bool {
    let forced = surface_cpu_candidates_forced(configured);
    let _ = request;
    if forced == Some(false) {
        return false;
    }
    let triangles = a.mesh.triangle_count() + b.mesh.triangle_count();
    forced == Some(true)
        || triangles < SURFACE_CPU_CANDIDATE_SMALL_TRIANGLES
        || (triangles < SURFACE_CPU_CANDIDATE_ENVELOPE_TRIANGLES
            && crate::surface::candidate_envelope_applies(a, b))
}

#[cfg(target_arch = "wasm32")]
fn surface_cpu_candidates_preferred(
    _a: MeshInstance<'_>,
    _b: MeshInstance<'_>,
    _request: BooleanRequest,
    _configured: Option<bool>,
) -> bool {
    false
}

/// The CPU broad phase of an exact plan, handed to the candidate stage. The
/// native futures stay `Send`; the browser's engine is single-threaded and
/// holds `Rc` handles.
#[cfg(not(target_arch = "wasm32"))]
type CpuCandidatePairs<'c> = &'c (dyn Fn() -> Vec<(u32, u32)> + Sync);
#[cfg(target_arch = "wasm32")]
type CpuCandidatePairs<'c> = &'c dyn Fn() -> Vec<(u32, u32)>;

/// The CPU broad phase of an exact plan, offered to the GPU pair pass.
#[derive(Clone, Copy)]
struct CpuCandidates<'c> {
    pairs: CpuCandidatePairs<'c>,
    /// Take it instead of the GPU pass (`surface_cpu_candidates_preferred`).
    /// Otherwise it is the fallback of a pass that would be too loose
    /// ([`surface_pair_pass_too_loose`]) or that exceeds its pair budget
    /// ([`surface_pair_pass_budget`]).
    preferred: bool,
    /// The GPU pass was asked for explicitly
    /// ([`surface_cpu_candidates_forced`] is `Some(false)`): the pass runs
    /// even where it would be too loose, and only its pair budget still
    /// sends it to the CPU broad phase. An A/B switch; the default skips it.
    pass_forced: bool,
    /// The CPU broad phase was asked for explicitly
    /// ([`surface_cpu_candidates_forced`] is `Some(true)`): it is taken for
    /// every pose, a fast cutter included. An A/B switch.
    cpu_forced: bool,
}

impl<'c> CpuCandidates<'c> {
    /// The CPU broad phase of the exact plan of `a` and `b`.
    fn for_plan(
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
        configured: Option<bool>,
        pairs: CpuCandidatePairs<'c>,
    ) -> Self {
        Self {
            pairs,
            preferred: surface_cpu_candidates_preferred(a, b, request, configured),
            pass_forced: surface_cpu_candidates_forced(configured) == Some(false),
            cpu_forced: surface_cpu_candidates_forced(configured) == Some(true),
        }
    }
}

/// The most pairs the GPU pair pass of an exact plan may return before the
/// plan takes the CPU broad phase instead: 16 per input triangle. The pass
/// tests triangles with absolute tolerances (`surface_pairs_compact.wgsl`:
/// `1.0 + magnitude`, `1.0e-5`), so for a model far below unit size it
/// reports nearly every pair of triangles; the CPU traversal's slack is
/// purely relative. A plan that is not exact has no such fallback.
fn surface_pair_pass_budget(triangles: u64) -> u64 {
    triangles.saturating_mul(16).max(65_536)
}

/// Whether the GPU pair pass's bounds tolerance, including both operands'
/// world-transform rounding slack (`surface_pairs_compact.wgsl`), exceeds 1/1024
/// of the scene: a model far below unit size (extent under about 5e-4) or far
/// from its origin relative to its size. Such a pass reports a large part of
/// all pairs of triangles, so an exact plan takes the CPU broad phase, whose
/// slack is relative, without trying it (Section 23). The explicit switch
/// for the GPU pass ([`surface_cpu_candidates_forced`]) overrides this; the
/// pass's pair budget still applies then.
fn surface_pair_pass_too_loose(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
    local_b_from_local_a: Mat4,
) -> bool {
    let scene = a
        .prepared
        .bounds
        .transformed(local_b_from_local_a)
        .union(b.prepared.bounds);
    let magnitude = scene.min.abs().max(scene.max.abs()).max_element();
    let extent = scene.extent().max_element();
    let tolerance = (1.0 + magnitude) * 4.0 * f32::EPSILON
        + surface_pair_slack(a, b, local_b_from_local_a);
    !(tolerance <= extent / 1_024.0)
}

/// Largest pair capacity the GPU pair pass allocated in this process.
static SURFACE_PAIR_PASS_PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// How often the GPU pair pass of this process gave way: a wide (envelope)
/// pass over its budget that reran as the plain pass, a plain pass of an
/// exact plan over [`surface_pair_pass_budget`] that took the CPU broad
/// phase, and a pass an exact plan skipped as too loose.
static SURFACE_PAIR_PASS_REFUSALS: [std::sync::atomic::AtomicU32; 3] = [
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
];

fn count_surface_pair_pass_refusal(kind: usize) {
    SURFACE_PAIR_PASS_REFUSALS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn require_surface_gpu_relative_transform(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
) -> Result<Mat4> {
    surface_gpu_relative_transform(a.world_from_local, b.world_from_local).ok_or_else(|| {
        Error::GpuExecution(
            "exact Surface GPU traversal cannot represent this instance scale ratio; use Backend::Auto or Backend::Cpu for a robust CPU fallback"
                .into(),
        )
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn surface_incremental_classification_enabled() -> bool {
    crate::screen_env::var("CRATER_SURFACE_INCREMENTAL_CLASSIFICATION")
        .map(|value| !matches!(value.as_str(), "0" | "false" | "disabled"))
        .unwrap_or(true)
}

#[cfg(target_arch = "wasm32")]
const fn surface_incremental_classification_enabled() -> bool {
    true
}

#[cfg(target_arch = "wasm32")]
fn surface_incremental_classification_eligible(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
) -> bool {
    if !surface_incremental_classification_enabled() {
        return false;
    }

    // Temporal propagation inherits untouched-region labels from the previous
    // pose. That is only a sound solid-classification shortcut when both
    // operands provide closed, consistently oriented boundaries. An open scan
    // can connect a current region to the exterior without crossing either the
    // old or current contact barrier, making the result depend on motion
    // history. Keep those fixtures on the full per-pose classifier.
    if !a.prepared.topology.is_closed_manifold() || !b.prepared.topology.is_closed_manifold() {
        return false;
    }

    // The compact classifier is already both fast and reliable for the
    // smaller browser fixtures. Temporal propagation is reserved for the
    // heavy meshes where classifying every untouched region dominates and
    // where the previous-plan boundary supplies the missing local seeds.
    const WASM_INCREMENTAL_TRIANGLE_THRESHOLD: usize = 500_000;
    a.prepared
        .mesh
        .triangle_count()
        .saturating_add(b.prepared.mesh.triangle_count())
        >= WASM_INCREMENTAL_TRIANGLE_THRESHOLD
}

#[cfg(not(target_arch = "wasm32"))]
fn surface_incremental_classification_eligible(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
) -> bool {
    surface_incremental_classification_enabled()
        && a.prepared.topology.is_closed_manifold()
        && b.prepared.topology.is_closed_manifold()
}

/// Stable, serializable-in-spirit adapter facts as plain strings. `wgpu` is
/// a public dependency of this crate (re-exported as [`crate::wgpu`]); this
/// summary just does not need its types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub vendor: u32,
    pub device: u32,
    pub timestamp_queries: bool,
}

/// One-time immutable input residency established before an exact Surface
/// Boolean. No Boolean result or pose-specific preview plan is computed.
#[derive(Clone, Copy, Debug)]
pub struct GpuSurfaceInputPreparationStats {
    pub elapsed: Duration,
    pub cpu: crate::MeshPreparationStats,
    pub scene_cache_hit: bool,
    pub gpu_resident_bytes: usize,
    pub gpu_entry_count: usize,
}

/// Surface inputs whose upload is not yet complete, with the times so far.
struct StartedSurfaceInputs {
    started: Instant,
    cpu: crate::MeshPreparationStats,
    scene_cache_hit: bool,
    cpu_finished: Duration,
    scene_finished: Duration,
    scratch_finished: Duration,
}

/// Timing and residency evidence for a Boolean field kept entirely on the GPU.
///
/// This path performs no full-field readback, surface extraction, or topology
/// validation. Those costs are paid once if [`GpuEngine::materialize_resident`]
/// is later called for the retained field.
#[derive(Clone, Debug)]
pub struct GpuResidentStats {
    /// `true` when this tick collected a hardware timestamp. Warm unprofiled
    /// ticks report CPU submission latency; the first cache-building tick also
    /// includes its one-time GPU residency barrier.
    pub profiled: bool,
    pub input_triangles: usize,
    pub field_samples: usize,
    pub prepare_time: Duration,
    pub dispatch_time: Duration,
    pub gpu_kernel_time: Option<Duration>,
    /// Command encoding and submission, plus a completion wait for profiling
    /// or one-time invariant-cache construction. This excludes full-field
    /// readback.
    pub gpu_overhead_time: Duration,
    pub total_time: Duration,
    pub cache: CacheMetrics,
}

/// Opaque GPU-resident Boolean field for a single transform tick.
///
/// Dropping the handle returns its buffers to the bounded scratch pool. Keep
/// only the latest handle in a real-time loop, then materialize that handle
/// when a CPU-visible indexed mesh is actually required.
pub struct GpuResidentField {
    stats: GpuResidentStats,
    request: BooleanRequest,
    input_a: TopologyReport,
    input_b: TopologyReport,
    patch_key: GpuMeshPatchKey,
    grid: Option<GridSpec>,
    field_region: GridRegion,
    allocation: Option<GpuResidentAllocation>,
}

impl GpuResidentField {
    pub fn stats(&self) -> &GpuResidentStats {
        &self.stats
    }

    pub fn request(&self) -> BooleanRequest {
        self.request
    }

    pub fn voxel_size(&self) -> glam::Vec3 {
        self.grid.map_or(glam::Vec3::ZERO, |grid| grid.step)
    }

    pub fn is_empty(&self) -> bool {
        self.grid.is_none()
    }
}

/// Host copy of a resident Boolean field, from
/// [`GpuEngine::download_resident_field`]. Sample `(x, y, z)` is
/// `values[x + dimensions[0] * (y + dimensions[1] * z)]` at
/// `origin + step * (x, y, z)`; negative values are inside the result.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuFieldSamples {
    pub values: Vec<f32>,
    pub dimensions: [u32; 3],
    pub origin: glam::Vec3,
    pub step: glam::Vec3,
}

/// One stable grid-cell update produced by incremental GPU materialization.
///
/// `cell_index` is independent of output vertex/index compaction. Consumers
/// can retain it as a page key and replace only the cells listed by a patch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSurfaceCellUpdate {
    pub cell_index: u32,
    pub distances: [f32; 8],
}

/// Transfer and patch-building evidence for one incremental materialization.
#[derive(Clone, Debug)]
pub struct GpuMeshPatchStats {
    pub full_snapshot: bool,
    pub copied_bytes: usize,
    pub full_field_bytes: usize,
    pub updated_cells: usize,
    pub removed_cells: usize,
    pub active_cells: usize,
    pub transfer_time: Duration,
    pub patch_time: Duration,
    pub total_time: Duration,
}

/// Exact changed-cell payload for a CPU-maintained paged mesh.
///
/// A full snapshot replaces all prior cell state. Later patches replace
/// `updates` and delete `removals`; no unchanged surface cell crosses the
/// GPU-to-CPU boundary.
#[derive(Clone, Debug)]
pub struct GpuMeshPatch {
    pub generation: u64,
    pub updates: Vec<GpuSurfaceCellUpdate>,
    pub removals: Vec<u32>,
    pub stats: GpuMeshPatchStats,
}

/// Persistent GPU-to-CPU patch state for a moving Boolean cutter.
///
/// The session retains the last scalar field and stable active-cell pages.
/// Call [`GpuEngine::materialize_resident_patch`] for each retained field.
/// [`Self::materialize_mesh`] reconstructs the canonical contiguous mesh only
/// when an export or full CPU consumer needs it.
#[derive(Default)]
pub struct GpuMeshPatchSession {
    generation: u64,
    cells: BTreeMap<u32, SurfaceCellSample>,
    state: Option<GpuMeshPatchState>,
}

impl GpuMeshPatchSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn active_cell_count(&self) -> usize {
        self.cells.len()
    }

    pub fn clear(&mut self) {
        self.generation = 0;
        self.cells.clear();
        self.state = None;
    }

    /// Reconstructs the exact canonical mesh represented by all applied cell
    /// pages. This intentionally remains an explicit cost rather than being
    /// paid on every patch tick.
    pub fn materialize_mesh(&self) -> Result<Mesh> {
        let Some(state) = &self.state else {
            return Ok(Mesh::empty_internal());
        };
        if self.cells.is_empty() {
            return Ok(Mesh::empty_internal());
        }
        let mut indices = Vec::with_capacity(self.cells.len());
        let mut samples = Vec::with_capacity(self.cells.len());
        for (&index, &sample) in &self.cells {
            indices.push(index);
            samples.push(sample);
        }
        crate::field::assemble_surface_cells(&indices, &samples, state.grid)
    }
}

struct GpuMeshPatchState {
    key: GpuMeshPatchKey,
    grid: GridSpec,
    previous_region: GridRegion,
    field: Vec<f32>,
    readback: Option<wgpu::Buffer>,
    readback_capacity: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuMeshPatchKey {
    mesh_a: MeshFingerprint,
    mesh_b: MeshFingerprint,
    transform_a: [u32; 16],
    operation: crate::BooleanOperation,
    fill_rule_a: FillRule,
    fill_rule_b: FillRule,
    resolution: u32,
}

impl GpuMeshPatchKey {
    fn new(a: MeshInstance<'_>, b: MeshInstance<'_>, request: BooleanRequest) -> Self {
        Self {
            mesh_a: a.mesh.fingerprint(),
            mesh_b: b.mesh.fingerprint(),
            transform_a: a.transform.to_cols_array().map(f32::to_bits),
            operation: request.operation,
            fill_rule_a: request.fill_rule_a,
            fill_rule_b: request.fill_rule_b,
            resolution: request.resolution,
        }
    }
}

/// Submission and capacity evidence for a render-ready Boolean mesh that has
/// never crossed back to host memory.
#[derive(Clone, Debug)]
pub struct GpuResidentRenderStats {
    pub field: GpuResidentStats,
    pub extraction_submit_time: Duration,
    pub triangle_soup: bool,
    pub surface_cell_capacity: usize,
    pub vertex_capacity: usize,
    pub index_capacity: usize,
}

/// Tiny explicitly synchronized snapshot of device-written render counts.
/// Normal indirect draws do not need this readback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuResidentRenderInfo {
    pub active_surface_cells: usize,
    pub vertices: usize,
    pub indices: usize,
    pub capacity_overflow: bool,
}

/// Opaque indexed mesh emitted and retained on the GPU.
///
/// Positions are tightly packed `vec4<f32>` values and indices are `u32`.
/// The indirect buffer begins with a standard [`wgpu::util::DrawIndexedIndirectArgs`]
/// record. Bind these buffers only to render passes created from
/// [`GpuEngine::device`]; wgpu resources cannot cross devices.
pub struct GpuResidentRenderMesh {
    stats: GpuResidentRenderStats,
    request: BooleanRequest,
    input_a: TopologyReport,
    input_b: TopologyReport,
    grid: Option<GridSpec>,
    allocation: Option<GpuResidentAllocation>,
}

/// Exact Surface Boolean geometry retained in render-ready wgpu buffers.
/// Vertex positions use a 16-byte `vec4<f32>` stride and indices are `u32`.
pub struct GpuResidentSurfaceMesh {
    stats: ExecutionStats,
    upload_time: Duration,
    diagnostics: BooleanDiagnostics,
    triangle_provenance: Option<TriangleProvenanceMap>,
    deferred_channels: Option<crate::surface::DeferredSurfaceChannels>,
    vertex_count: usize,
    triangle_count: usize,
    draw_ranges: GpuSurfaceDrawRanges,
    buffers: Option<GpuSurfaceRenderLease>,
    cpu_bake: Option<SurfaceCpuBake>,
    owner: GpuShared<()>,
}

struct SurfaceCpuBake {
    a: Mesh,
    b: Mesh,
    transform_a: Mat4,
    transform_b: Mat4,
    plan: GpuShared<SurfacePreviewPlan>,
    plan_key: SurfacePreviewPlanKey,
    admit_materialized_cache: bool,
}

/// Which source triangles an exact Surface result keeps, and the new triangles
/// along the cut. For renderers that already hold both inputs in GPU buffers
/// with all their attributes: they select the kept triangles there and add
/// only [`Self::patch`]. Kept triangles of an operand that the operation turns
/// inside out ([`Self::reversed`]) need the opposite winding.
pub struct SurfaceSelection {
    plan: GpuShared<SurfacePreviewPlan>,
    words: Vec<u32>,
    prefix: Vec<u32>,
    patch: Mesh,
}

impl SurfaceSelection {
    /// One bit per source triangle, those of `a` first, then those of `b`.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The number of bits set before each word.
    pub fn prefix(&self) -> &[u32] {
        &self.prefix
    }

    /// How many triangles of each operand are kept.
    pub fn kept(&self) -> [usize; 2] {
        [self.plan.kept_a, self.plan.kept_b]
    }

    pub fn reversed(&self) -> [bool; 2] {
        [self.plan.reverse_a, self.plan.reverse_b]
    }

    /// The new triangles in the space of the result. It is an open surface.
    pub fn patch(&self) -> &Mesh {
        &self.patch
    }

    /// The source triangle of every triangle in [`Self::patch`].
    pub fn patch_provenance(&self) -> &[TriangleProvenance] {
        &self.plan.patch_provenance
    }
}

impl GpuResidentSurfaceMesh {
    /// Byte stride required when binding [`Self::vertex_buffer`] to a render
    /// pipeline. Storage assembly writes aligned `vec4<f32>` positions even
    /// though shaders normally consume only xyz.
    pub const VERTEX_STRIDE: wgpu::BufferAddress = size_of::<[f32; 4]>() as wgpu::BufferAddress;

    pub fn stats(&self) -> &ExecutionStats {
        &self.stats
    }

    /// Host packing plus render-buffer creation after the exact Surface result
    /// has been produced. No device-to-host geometry transfer occurs here.
    pub fn upload_time(&self) -> Duration {
        self.upload_time
    }

    pub fn diagnostics(&self) -> &BooleanDiagnostics {
        &self.diagnostics
    }

    /// Whether construction of this resident mesh used the CPU exact-Surface
    /// stages after the GPU broad phase.
    ///
    /// This is deliberately separate from output residency. The current
    /// implementation keeps the final vertex/index buffers on the GPU and
    /// performs no output-geometry readback, but robust contact construction,
    /// constrained splitting, classification, and repair are still CPU
    /// assisted. Callers must not describe that execution as an all-GPU CSG
    /// solve merely because the returned mesh is GPU resident.
    pub const fn cpu_assisted(&self) -> bool {
        true
    }

    /// Resident previews deliberately defer the CPU edge-incidence audit.
    /// This is `false` until [`GpuEngine::materialize_surface_preview`] reads
    /// the mesh back for bake/export and validates its topology.
    pub const fn topology_validated(&self) -> bool {
        false
    }

    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    pub fn vertex_buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffers.as_ref().map(|lease| {
            &lease
                .buffers
                .as_ref()
                .expect("Surface buffer lease")
                .vertices
        })
    }

    pub fn index_buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffers.as_ref().map(|lease| {
            &lease
                .buffers
                .as_ref()
                .expect("Surface buffer lease")
                .indices
        })
    }

    pub fn indirect_buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffers.as_ref().map(|lease| {
            &lease
                .buffers
                .as_ref()
                .expect("Surface buffer lease")
                .indirect
        })
    }

    pub fn draw<'pass>(&'pass self, pass: &mut wgpu::RenderPass<'pass>) {
        let Some(lease) = &self.buffers else {
            return;
        };
        let buffers = lease.buffers.as_ref().expect("Surface buffer lease");
        pass.set_vertex_buffer(0, buffers.vertices.slice(..));
        pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed_indirect(&buffers.indirect, 0);
    }

    /// Draw only triangles originating from one Boolean operand. Surface
    /// preview assembly keeps the two source runs and the two local-patch runs
    /// contiguous, so material-aware rendering needs no geometry readback or
    /// per-fragment storage lookup.
    pub fn draw_operand<'pass>(
        &'pass self,
        pass: &mut wgpu::RenderPass<'pass>,
        operand: BooleanOperand,
    ) {
        let Some(lease) = &self.buffers else {
            return;
        };
        let buffers = lease.buffers.as_ref().expect("Surface buffer lease");
        pass.set_vertex_buffer(0, buffers.vertices.slice(..));
        pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
        for &[start, end] in self.draw_ranges.for_operand(operand) {
            if start < end {
                pass.draw_indexed(start..end, 0, 0..1);
            }
        }
    }
}

#[derive(Clone, Default)]
struct GpuSurfaceDrawRanges {
    a: Vec<[u32; 2]>,
    b: Vec<[u32; 2]>,
}

impl GpuSurfaceDrawRanges {
    fn for_operand(&self, operand: BooleanOperand) -> &[[u32; 2]] {
        match operand {
            BooleanOperand::A => &self.a,
            BooleanOperand::B => &self.b,
        }
    }

    fn from_counts(kept_a: usize, kept_b: usize, patch_a: usize, patch_b: usize) -> Result<Self> {
        let index = |triangles: usize| {
            triangles
                .checked_mul(3)
                .and_then(|indices| u32::try_from(indices).ok())
                .ok_or_else(|| Error::InvalidOutput("Surface draw range exceeds u32".into()))
        };
        let source_a_end = index(kept_a)?;
        let source_b_end = index(kept_a + kept_b)?;
        let patch_a_end = index(kept_a + kept_b + patch_a)?;
        let patch_b_end = index(kept_a + kept_b + patch_a + patch_b)?;
        Ok(Self {
            a: vec![[0, source_a_end], [source_b_end, patch_a_end]],
            b: vec![[source_a_end, source_b_end], [patch_a_end, patch_b_end]],
        })
    }

    fn from_provenance(
        provenance: Option<&[TriangleProvenance]>,
        triangle_count: usize,
    ) -> Result<Self> {
        let Some(provenance) = provenance.filter(|entries| entries.len() == triangle_count) else {
            return Self::from_counts(triangle_count, 0, 0, 0);
        };
        let mut ranges = Self::default();
        let mut start = 0_usize;
        while start < provenance.len() {
            let operand = provenance[start].operand;
            let mut end = start + 1;
            while end < provenance.len() && provenance[end].operand == operand {
                end += 1;
            }
            let start_index =
                u32::try_from(start.checked_mul(3).ok_or_else(|| {
                    Error::InvalidOutput("Surface draw range exceeds u32".into())
                })?)
                .map_err(|_| Error::InvalidOutput("Surface draw range exceeds u32".into()))?;
            let end_index =
                u32::try_from(end.checked_mul(3).ok_or_else(|| {
                    Error::InvalidOutput("Surface draw range exceeds u32".into())
                })?)
                .map_err(|_| Error::InvalidOutput("Surface draw range exceeds u32".into()))?;
            match operand {
                BooleanOperand::A => ranges.a.push([start_index, end_index]),
                BooleanOperand::B => ranges.b.push([start_index, end_index]),
            }
            start = end;
        }
        Ok(ranges)
    }
}

struct GpuSurfaceRenderBuffers {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    provenance: Option<wgpu::Buffer>,
    indirect: wgpu::Buffer,
    vertex_capacity: usize,
    index_capacity: usize,
    triangle_capacity: usize,
}

struct ReusableGpuUploadBuffer {
    buffer: wgpu::Buffer,
    capacity: usize,
    label: &'static str,
    usage: wgpu::BufferUsages,
}

impl ReusableGpuUploadBuffer {
    fn new(device: &wgpu::Device, label: &'static str, usage: wgpu::BufferUsages) -> Self {
        let capacity = 4;
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: capacity as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            capacity,
            label,
            usage,
        }
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        debug_assert!(!bytes.is_empty());
        if self.capacity < bytes.len() {
            self.capacity = bytes.len().next_power_of_two();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: self.capacity as u64,
                usage: self.usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.buffer, 0, bytes);
    }
}

struct SurfacePreviewUploadBuffers {
    params: ReusableGpuUploadBuffer,
    selected: ReusableGpuUploadBuffer,
    source_mapping: ReusableGpuUploadBuffer,
    patch_vertices: ReusableGpuUploadBuffer,
    patch_triangles: ReusableGpuUploadBuffer,
}

impl SurfacePreviewUploadBuffers {
    fn new(device: &wgpu::Device) -> Self {
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            params: ReusableGpuUploadBuffer::new(
                device,
                "BoolCompute Surface preview assembly params",
                wgpu::BufferUsages::UNIFORM,
            ),
            selected: ReusableGpuUploadBuffer::new(
                device,
                "BoolCompute selected Surface triangles",
                storage,
            ),
            source_mapping: ReusableGpuUploadBuffer::new(
                device,
                "BoolCompute Surface source mapping",
                storage,
            ),
            patch_vertices: ReusableGpuUploadBuffer::new(
                device,
                "BoolCompute Surface patch vertices",
                storage,
            ),
            patch_triangles: ReusableGpuUploadBuffer::new(
                device,
                "BoolCompute Surface patch triangles",
                storage,
            ),
        }
    }
}

struct GpuSurfaceRenderLease {
    buffers: Option<GpuSurfaceRenderBuffers>,
    pool: GpuShared<Mutex<Vec<GpuSurfaceRenderBuffers>>>,
}

impl Drop for GpuSurfaceRenderLease {
    fn drop(&mut self) {
        let Some(buffers) = self.buffers.take() else {
            return;
        };
        let mut pool = self.pool.lock();
        if pool.len() < 3 {
            pool.push(buffers);
        }
    }
}

impl GpuResidentRenderMesh {
    pub fn stats(&self) -> &GpuResidentRenderStats {
        &self.stats
    }

    pub fn is_empty(&self) -> bool {
        self.grid.is_none()
    }

    /// Byte stride for the position-only render vertex buffer.
    pub const fn vertex_stride() -> wgpu::BufferAddress {
        size_of::<[f32; 4]>() as wgpu::BufferAddress
    }

    pub const fn index_format() -> wgpu::IndexFormat {
        wgpu::IndexFormat::Uint32
    }

    pub fn vertex_buffer(&self) -> Option<&wgpu::Buffer> {
        self.render_buffers().map(|buffers| &buffers.vertices)
    }

    pub fn index_buffer(&self) -> Option<&wgpu::Buffer> {
        self.render_buffers().map(|buffers| &buffers.indices)
    }

    pub fn indirect_buffer(&self) -> Option<&wgpu::Buffer> {
        self.render_buffers().map(|buffers| &buffers.state)
    }

    /// Binds this mesh and emits one indexed indirect draw. Empty results are
    /// a no-op; capacity overflow is encoded as an indirect index count of zero.
    pub fn draw<'pass>(&'pass self, pass: &mut wgpu::RenderPass<'pass>) {
        let Some(buffers) = self.render_buffers() else {
            return;
        };
        pass.set_vertex_buffer(0, buffers.vertices.slice(..));
        pass.set_index_buffer(buffers.indices.slice(..), Self::index_format());
        pass.draw_indexed_indirect(&buffers.state, 0);
    }

    fn render_buffers(&self) -> Option<&GpuRenderEmissionBuffers> {
        self.allocation
            .as_ref()?
            .scratch
            .as_ref()?
            .render_emission
            .as_ref()
    }
}

struct GpuResidentAllocation {
    scratch: Option<GpuScratchLease>,
}

pub struct GpuEngineBuilder {
    #[cfg(not(target_arch = "wasm32"))]
    shared_device: Option<crate::gpu_share::SharedDevice>,
    cpu_builder: EngineBuilder,
    gpu_crossover_work: u64,
    gpu_cache_capacity_bytes: usize,
    gpu_field_cache_capacity_bytes: usize,
    gpu_scratch_capacity_bytes: usize,
    gpu_difference_region_dispatch: bool,
    gpu_difference_region_min_samples: usize,
    gpu_surface_cell_mask: bool,
    gpu_surface_cell_mask_min_samples: usize,
    gpu_compact_surface_readback: bool,
    gpu_direct_mapped_extraction: bool,
    gpu_preview_fast_path: bool,
    gpu_preview_triangle_soup: bool,
    gpu_preview_reuse_state_readback: bool,
    gpu_bvh_leaf_triangle_packing: bool,
    gpu_surface_pair_speculative_emit: bool,
    gpu_surface_pair_adaptive_capacity: bool,
    gpu_surface_cpu_candidates: Option<bool>,
    gpu_surface_preview_direct_source: bool,
    surface_preview_plan_cache_capacity_bytes: usize,
}

impl Default for GpuEngineBuilder {
    fn default() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            shared_device: None,
            cpu_builder: EngineBuilder::default(),
            gpu_crossover_work: DEFAULT_GPU_CROSSOVER_WORK,
            gpu_cache_capacity_bytes: DEFAULT_GPU_CACHE_CAPACITY_BYTES,
            gpu_field_cache_capacity_bytes: DEFAULT_GPU_FIELD_CACHE_CAPACITY_BYTES,
            gpu_scratch_capacity_bytes: DEFAULT_GPU_SCRATCH_CAPACITY_BYTES,
            gpu_difference_region_dispatch: true,
            gpu_difference_region_min_samples: MIN_DIFFERENCE_REGION_SAMPLES,
            gpu_surface_cell_mask: true,
            gpu_surface_cell_mask_min_samples: MIN_SURFACE_CELL_MASK_SAMPLES,
            gpu_compact_surface_readback: false,
            gpu_direct_mapped_extraction: false,
            gpu_preview_fast_path: false,
            gpu_preview_triangle_soup: true,
            gpu_preview_reuse_state_readback: true,
            gpu_bvh_leaf_triangle_packing: true,
            gpu_surface_pair_speculative_emit: true,
            gpu_surface_pair_adaptive_capacity: true,
            gpu_surface_cpu_candidates: None,
            gpu_surface_preview_direct_source: true,
            surface_preview_plan_cache_capacity_bytes:
                DEFAULT_SURFACE_PREVIEW_PLAN_CACHE_CAPACITY_BYTES,
        }
    }
}

impl GpuEngineBuilder {
    pub fn cache_capacity_bytes(mut self, bytes: usize) -> Self {
        self.cpu_builder = self.cpu_builder.cache_capacity_bytes(bytes);
        self.gpu_cache_capacity_bytes = bytes.max(1);
        self.gpu_field_cache_capacity_bytes = bytes.max(1);
        self
    }

    /// Maximum bytes retained by immutable, packed GPU scene buffers.
    pub fn gpu_cache_capacity_bytes(mut self, bytes: usize) -> Self {
        self.gpu_cache_capacity_bytes = bytes.max(1);
        self
    }

    /// Maximum bytes retained by invariant operand fields used across ticks.
    pub fn gpu_field_cache_capacity_bytes(mut self, bytes: usize) -> Self {
        self.gpu_field_cache_capacity_bytes = bytes.max(1);
        self
    }

    /// Maximum bytes retained by reusable uniform/output/readback buffers.
    pub fn gpu_scratch_capacity_bytes(mut self, bytes: usize) -> Self {
        self.gpu_scratch_capacity_bytes = bytes.max(1);
        self
    }

    /// Restricts cached even/odd difference ticks to the conservative grid
    /// region that can affect the extracted surface. Disable only for
    /// differential benchmarking.
    pub fn gpu_difference_region_dispatch(mut self, enabled: bool) -> Self {
        self.gpu_difference_region_dispatch = enabled;
        self
    }

    /// Minimum logical field size at which affected-region dispatch can
    /// replace a full cached difference pass. This is a hardware crossover,
    /// not a correctness limit.
    pub fn gpu_difference_region_min_samples(mut self, samples: usize) -> Self {
        self.gpu_difference_region_min_samples = samples;
        self
    }

    /// Uses a GPU-produced packed active-cell mask to compact CPU surface
    /// extraction after field readback. Disable for differential benchmarks.
    pub fn gpu_surface_cell_mask(mut self, enabled: bool) -> Self {
        self.gpu_surface_cell_mask = enabled;
        self
    }

    /// Minimum field size at which GPU cell classification replaces the
    /// direct CPU lattice scan during materialization.
    pub fn gpu_surface_cell_mask_min_samples(mut self, samples: usize) -> Self {
        self.gpu_surface_cell_mask_min_samples = samples.max(1);
        self
    }

    /// Prefix-compacts each active cell and its eight raw field corners in
    /// deterministic grid order, then reads the bounded stream in one
    /// materialization submission. A GPU count detects capacity overflow and
    /// falls back to the complete scalar field. This path is experimental
    /// until cross-platform A/B establishes its crossover, so production
    /// defaults keep it disabled.
    pub fn gpu_compact_surface_readback(mut self, enabled: bool) -> Self {
        self.gpu_compact_surface_readback = enabled;
        self
    }

    /// Extracts directly from wgpu's mapped field and active-cell ranges,
    /// avoiding duplicate host vectors. Disable only for differential A/B.
    pub fn gpu_direct_mapped_extraction(mut self, enabled: bool) -> Self {
        self.gpu_direct_mapped_extraction = enabled;
        self
    }

    /// Emits preview triangles in the edge-classification dispatch, eliminating
    /// deterministic cell/triangle prefix passes. Welded vertex IDs and geometry
    /// remain deterministic, while triangle ordering is intentionally
    /// unspecified. This remains opt-in until hardware crossover data justifies
    /// automatic selection; disable it for the stable-order reference path.
    pub fn gpu_preview_fast_path(mut self, enabled: bool) -> Self {
        self.gpu_preview_fast_path = enabled;
        self
    }

    /// Emits a duplicate-vertex triangle stream for Small/Medium previews,
    /// avoiding global edge welding and prefix scans in the render hot path.
    /// Explicit readback welds the stream by its exact lattice-edge IDs.
    pub fn gpu_preview_triangle_soup(mut self, enabled: bool) -> Self {
        self.gpu_preview_triangle_soup = enabled;
        self
    }

    /// Opens the graphics card of another program in this process, such as a
    /// game engine, so that both can share buffers. See [`crate::gpu_share`].
    ///
    /// # Safety
    ///
    /// The device is alive until the engine is built.
    #[cfg(not(target_arch = "wasm32"))]
    pub unsafe fn shared_device(mut self, device: crate::gpu_share::SharedDevice) -> Self {
        self.shared_device = Some(device);
        self
    }

    /// Reuses the tiny mapped count buffer used by synchronized preview
    /// profiling. Ordinary rendering never performs this readback.
    pub fn gpu_preview_reuse_state_readback(mut self, enabled: bool) -> Self {
        self.gpu_preview_reuse_state_readback = enabled;
        self
    }

    /// Packs triangles in BVH leaf order on upload so GPU traversal can fetch
    /// them directly without an intermediate triangle-order buffer lookup.
    /// Disable only for same-binary comparison with the indexed scene layout.
    pub fn gpu_bvh_leaf_triangle_packing(mut self, enabled: bool) -> Self {
        self.gpu_bvh_leaf_triangle_packing = enabled;
        self
    }

    /// Emits plane-pruned Surface contact pairs and the full unique broad-phase
    /// triangle barriers in one submission, retrying with exact counts only on
    /// overflow. Turn this off to retain the raw count-then-emit A/B control.
    pub fn gpu_surface_pair_speculative_emit(mut self, enabled: bool) -> Self {
        self.gpu_surface_pair_speculative_emit = enabled;
        self
    }

    /// Sizes compact Surface candidate transfers from the previous tick and a
    /// conservative smooth-surface estimate instead of the complete input
    /// triangle count. Overflow remains detected and retried exactly. Disable
    /// only for same-binary comparison with the legacy full-capacity transfer.
    pub fn gpu_surface_pair_adaptive_capacity(mut self, enabled: bool) -> Self {
        self.gpu_surface_pair_adaptive_capacity = enabled;
        self
    }

    /// Emits retained Surface previews directly from packed selection masks,
    /// keeping all source vertices resident and deferring indexed compaction
    /// to explicit bake/readback. Disable for the compact-remap A/B control.
    pub fn gpu_surface_preview_direct_source(mut self, enabled: bool) -> Self {
        self.gpu_surface_preview_direct_source = enabled;
        self
    }

    /// Maximum host bytes retained for exact Surface preview plans keyed by
    /// immutable operands, transforms, operation, and fill rules. Repeated
    /// editor poses can reuse classification/splitting while moving poses miss
    /// exactly and recompute. Set to zero to disable for differential A/B.
    pub fn surface_preview_plan_cache_capacity_bytes(mut self, bytes: usize) -> Self {
        self.surface_preview_plan_cache_capacity_bytes = bytes;
        self
    }

    pub fn max_field_samples(mut self, samples: usize) -> Self {
        self.cpu_builder = self.cpu_builder.max_field_samples(samples);
        self
    }

    pub fn cpu_threads(mut self, threads: usize) -> Self {
        self.cpu_builder = self.cpu_builder.cpu_threads(threads);
        self
    }

    /// Enables deterministic parallel CPU extraction after field evaluation or
    /// GPU readback. Browser workers remain sequential when threads are absent.
    pub fn parallel_extraction(mut self, enabled: bool) -> Self {
        self.cpu_builder = self.cpu_builder.parallel_extraction(enabled);
        self
    }

    /// Enables deterministic parallel CPU topology and volume validation.
    pub fn parallel_validation(mut self, enabled: bool) -> Self {
        self.cpu_builder = self.cpu_builder.parallel_validation(enabled);
        self
    }

    /// Uses contiguous sorted edge events for topology validation. This avoids
    /// random hash-table traffic on single-threaded WebAssembly workers.
    pub fn sorted_validation(mut self, enabled: bool) -> Self {
        self.cpu_builder = self.cpu_builder.sorted_validation(enabled);
        self
    }

    /// Uses linear-time median selection at each CPU BVH level. Disable only
    /// for same-binary comparison with the legacy recursive full-sort builder.
    pub fn bvh_median_partition(mut self, enabled: bool) -> Self {
        self.cpu_builder = self.cpu_builder.bvh_median_partition(enabled);
        self
    }

    /// Hands the exact Surface plan the operands' cached triangle adjacency
    /// (see [`crate::EngineBuilder::surface_region_classification`]). Disable
    /// only for same-binary A/B measurements.
    pub fn surface_region_classification(mut self, enabled: bool) -> Self {
        self.cpu_builder = self.cpu_builder.surface_region_classification(enabled);
        self
    }

    /// Source of an exact Surface plan's candidate pairs in the GPU lanes:
    /// `true` takes the CPU broad phase, `false` requests the GPU pair
    /// pass subject to its counter and allocation bounds. Unset, small
    /// operands and translating cutters of moderate size
    /// take the CPU broad phase on native targets. Both sources give the
    /// same plan; this is for same-binary comparison and tests.
    pub fn gpu_surface_cpu_candidates(mut self, enabled: bool) -> Self {
        self.gpu_surface_cpu_candidates = Some(enabled);
        self
    }

    /// Work score at which `Backend::Auto` selects GPU. The score is lattice
    /// samples multiplied by an approximation of BVH traversal depth.
    pub fn gpu_crossover_work(mut self, work: u64) -> Self {
        self.gpu_crossover_work = work.max(1);
        self
    }

    pub async fn build(self) -> Result<GpuEngine> {
        Ok(GpuEngine {
            cpu: self.cpu_builder.build(),
            gpu: GpuContext::new(GpuContextOptions {
                #[cfg(not(target_arch = "wasm32"))]
                shared_device: self.shared_device,
                cache_capacity_bytes: self.gpu_cache_capacity_bytes,
                field_cache_capacity_bytes: self.gpu_field_cache_capacity_bytes,
                scratch_capacity_bytes: self.gpu_scratch_capacity_bytes,
                difference_region_dispatch: self.gpu_difference_region_dispatch,
                difference_region_min_samples: self.gpu_difference_region_min_samples,
                surface_cell_mask: self.gpu_surface_cell_mask,
                surface_cell_mask_min_samples: self.gpu_surface_cell_mask_min_samples,
                compact_surface_readback: self.gpu_compact_surface_readback,
                direct_mapped_extraction: self.gpu_direct_mapped_extraction,
                preview_fast_path: self.gpu_preview_fast_path,
                preview_triangle_soup: self.gpu_preview_triangle_soup,
                preview_reuse_state_readback: self.gpu_preview_reuse_state_readback,
                bvh_leaf_triangle_packing: self.gpu_bvh_leaf_triangle_packing,
                surface_pair_speculative_emit: self.gpu_surface_pair_speculative_emit,
                surface_pair_adaptive_capacity: self.gpu_surface_pair_adaptive_capacity,
                surface_preview_direct_source: self.gpu_surface_preview_direct_source,
                surface_preview_plan_cache_capacity_bytes: self
                    .surface_preview_plan_cache_capacity_bytes,
            })
            .await?,
            gpu_crossover_work: self.gpu_crossover_work,
            surface_cpu_candidates: self.gpu_surface_cpu_candidates,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn build_blocking(self) -> Result<GpuEngine> {
        pollster::block_on(self.build())
    }
}

/// Adaptive CPU/wgpu execution engine.
pub struct GpuEngine {
    cpu: Engine,
    gpu: GpuContext,
    gpu_crossover_work: u64,
    /// `GpuEngineBuilder::gpu_surface_cpu_candidates`.
    surface_cpu_candidates: Option<bool>,
}

impl GpuEngine {
    pub fn builder() -> GpuEngineBuilder {
        GpuEngineBuilder::default()
    }

    /// Largest pair capacity the GPU surface-pair pass has allocated in this
    /// process, and its reset. Diagnostics and tests.
    #[doc(hidden)]
    pub fn surface_pair_pass_peak_pairs() -> u32 {
        SURFACE_PAIR_PASS_PEAK.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[doc(hidden)]
    pub fn reset_surface_pair_pass_peak() {
        SURFACE_PAIR_PASS_PEAK.store(0, std::sync::atomic::Ordering::Relaxed);
        for count in &SURFACE_PAIR_PASS_REFUSALS {
            count.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// How often the GPU pair pass gave way in this process since the last
    /// [`Self::reset_surface_pair_pass_peak`]: `[wide pass over its budget,
    /// plain pass over its budget (CPU broad phase instead), pass skipped as
    /// too loose]`. Diagnostics and tests.
    #[doc(hidden)]
    pub fn surface_pair_pass_refusals() -> [u32; 3] {
        SURFACE_PAIR_PASS_REFUSALS
            .each_ref()
            .map(|count| count.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// [`Engine::exact_candidate_envelope_pairs`] of the CPU engine the GPU
    /// lanes take their CPU broad phase from. Diagnostics and tests.
    #[doc(hidden)]
    pub fn exact_candidate_envelope_pairs(&self) -> Option<(usize, usize)> {
        self.cpu.exact_candidate_envelope_pairs()
    }

    pub async fn new() -> Result<Self> {
        Self::builder().build().await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Self> {
        Self::builder().build_blocking()
    }

    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.gpu.adapter_info
    }

    /// The wgpu instance used to create this engine. Render integrations can
    /// use it to attach a surface that shares the Boolean engine's device.
    pub fn instance(&self) -> &wgpu::Instance {
        &self.gpu.instance
    }

    /// The adapter that created [`GpuEngine::device`].
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.gpu.adapter
    }

    /// The device that owns resident field and render-mesh buffers.
    pub fn device(&self) -> &wgpu::Device {
        &self.gpu.device
    }

    /// The queue paired with [`GpuEngine::device`].
    pub fn queue(&self) -> &wgpu::Queue {
        &self.gpu.queue
    }

    /// The device of the other GPU operations, on this engine's own
    /// `wgpu::Device`, so that one renderer can draw the results of both.
    pub async fn mesh_device(
        &self,
    ) -> crate::gpu_asset::GpuMeshAssetResult<crate::gpu_asset::GpuMeshDevice> {
        let info = self.gpu.adapter.get_info();
        crate::gpu_asset::GpuMeshDevice::from_device(
            self.gpu.device.clone(),
            self.gpu.queue.clone(),
            self.gpu.device.limits(),
            info.name,
            info.backend,
        )
        .await
    }

    pub fn clear_cache(&self) {
        self.cpu.clear_cache();
        self.gpu.clear_cache();
    }

    /// Clears device-resident scenes, invariant fields, and scratch buffers
    /// while retaining CPU mesh preparation. This is useful for explicit GPU
    /// residency rebuilds and cold-GPU/warm-import benchmarking.
    pub fn clear_gpu_cache(&self) {
        self.gpu.clear_cache();
    }

    /// Clears exact Surface plans and materialized Boolean outputs while
    /// retaining immutable CPU preparation and GPU scene residency.
    ///
    /// Benchmark harnesses use this to measure a genuine first Boolean over
    /// cached inputs without accidentally timing BVH construction or scene
    /// upload again.
    pub fn clear_result_cache(&self) {
        self.gpu.clear_surface_result_cache();
    }

    /// Prepares immutable CPU-side acceleration/topology data without
    /// computing or caching a Boolean result.
    pub fn prepare_mesh(&self, mesh: &Mesh) -> crate::MeshPreparationStats {
        self.cpu.prepare_mesh(mesh)
    }

    /// Prepares both immutable inputs, concurrently on native multi-core
    /// hosts, without computing or caching a Boolean result.
    pub fn prepare_meshes(&self, a: &Mesh, b: &Mesh) -> crate::MeshPreparationStats {
        self.cpu.prepare_meshes(a, b)
    }

    /// Builds immutable CPU acceleration data and uploads the packed Surface
    /// scene. This is intended for mesh import/registration boundaries so the
    /// first visible GPU operation only computes the requested pose. Natively
    /// it blocks the thread until the upload is complete;
    /// [`Self::prepare_surface_inputs_async`] does not.
    pub fn prepare_surface_inputs(
        &self,
        a: &Mesh,
        b: &Mesh,
    ) -> Result<GpuSurfaceInputPreparationStats> {
        let prepared = self.start_surface_inputs(a, b)?;
        let fence_started = Instant::now();
        self.gpu.finish_input_preparation()?;
        Ok(self.surface_input_stats(prepared, fence_started))
    }

    /// [`Self::prepare_surface_inputs`] that gives its thread back while the
    /// GPU works. The CPU part still runs on the thread that polls it.
    pub async fn prepare_surface_inputs_async(
        &self,
        a: &Mesh,
        b: &Mesh,
    ) -> Result<GpuSurfaceInputPreparationStats> {
        let prepared = self.start_surface_inputs(a, b)?;
        let fence_started = Instant::now();
        self.gpu.finish_input_preparation_async().await?;
        Ok(self.surface_input_stats(prepared, fence_started))
    }

    /// Everything of [`Self::prepare_surface_inputs`] before the wait.
    fn start_surface_inputs(&self, a: &Mesh, b: &Mesh) -> Result<StartedSurfaceInputs> {
        let started = Instant::now();
        let cpu = self.cpu.prepare_meshes(a, b);
        let cpu_finished = started.elapsed();
        let (prepared_a, _) = self.cpu.prepare(a);
        let (prepared_b, _) = self.cpu.prepare(b);
        let instance_a = PreparedInstance::new(MeshInstance::new(a), &prepared_a)?;
        let instance_b = PreparedInstance::new(MeshInstance::new(b), &prepared_b)?;
        let scene_started = Instant::now();
        let (scene, scene_cache_hit) =
            self.gpu
                .resident_scene_with_source_mapping(&instance_a, &instance_b, true)?;
        let scene_finished = scene_started.elapsed();
        let scratch_started = Instant::now();
        self.gpu
            .prepare_surface_pair_capacity(&scene, &instance_a, &instance_b)?;
        Ok(StartedSurfaceInputs {
            started,
            cpu,
            scene_cache_hit,
            cpu_finished,
            scene_finished,
            scratch_finished: scratch_started.elapsed(),
        })
    }

    fn surface_input_stats(
        &self,
        prepared: StartedSurfaceInputs,
        fence_started: Instant,
    ) -> GpuSurfaceInputPreparationStats {
        let StartedSurfaceInputs {
            started,
            cpu,
            scene_cache_hit,
            cpu_finished,
            scene_finished,
            scratch_finished,
        } = prepared;
        let fence_finished = fence_started.elapsed();
        if crate::screen_env::is_set("CRATER_TRACE_PREPARE") {
            eprintln!(
                "BoolCompute GPU prepare trace: cpu={:.3} ms scene-pack-upload={:.3} ms scratch={:.3} ms residency-fence={:.3} ms total={:.3} ms",
                cpu_finished.as_secs_f64() * 1_000.0,
                scene_finished.as_secs_f64() * 1_000.0,
                scratch_finished.as_secs_f64() * 1_000.0,
                fence_finished.as_secs_f64() * 1_000.0,
                started.elapsed().as_secs_f64() * 1_000.0,
            );
        }
        let (gpu_resident_bytes, gpu_entry_count) = self.gpu.scene_metrics();
        GpuSurfaceInputPreparationStats {
            elapsed: started.elapsed(),
            cpu,
            scene_cache_hit,
            gpu_resident_bytes,
            gpu_entry_count,
        }
    }

    pub async fn boolean(
        &self,
        a: &Mesh,
        b: &Mesh,
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        self.boolean_instances(MeshInstance::new(a), MeshInstance::new(b), request)
            .await
    }

    /// Evaluates an exact left-associative Surface chain while keeping every
    /// intermediate result inside the engine. Only the final CPU-visible mesh
    /// is returned to the caller.
    pub async fn boolean_chain(
        &self,
        base: &Mesh,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        self.boolean_chain_instances(MeshInstance::new(base), stages, request)
            .await
    }

    pub async fn boolean_chain_instances(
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
        if request.algorithm == BooleanAlgorithm::Surface && request.backend == Backend::Auto {
            if stages.len() == 1 {
                let stage = stages[0];
                return self
                    .boolean_instances(
                        base,
                        stage.operand,
                        BooleanRequest {
                            operation: stage.operation,
                            fill_rule_b: stage.fill_rule,
                            ..request
                        },
                    )
                    .await;
            }
            let total_input_triangles = base.mesh.triangle_count()
                + stages
                    .iter()
                    .map(|stage| stage.operand.mesh.triangle_count())
                    .sum::<usize>();
            if total_input_triangles < SURFACE_CHAIN_GPU_CROSSOVER_TRIANGLES {
                return self.cpu.boolean_chain_instances(base, stages, request);
            }
            let resident = self
                .prepare_surface_preview_chain_instances(base, stages, request)
                .await?;
            return self.materialize_surface_preview(resident).await;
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
            } = self
                .boolean_instances(current, stage.operand, stage_request)
                .await?;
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

    pub async fn boolean_instances(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        if request.algorithm == BooleanAlgorithm::Surface {
            let input_triangles = a.mesh.triangle_count() + b.mesh.triangle_count();
            if request.backend == Backend::Cpu
                || (request.backend == Backend::Auto
                    && (input_triangles < SURFACE_GPU_CROSSOVER_TRIANGLES
                        || surface_gpu_relative_transform_for_instances(a, b).is_none()))
            {
                return self.cpu.boolean_instances(a, b, request);
            }
            if !mesh_has_vertex_channels(a.mesh) && !mesh_has_vertex_channels(b.mesh) {
                return self.surface_boolean_gpu_plan_bake(a, b, request).await;
            }
            return self
                .surface_boolean_gpu(a, b, request, true)
                .await
                .map(|(result, _)| result);
        }
        if request.backend == Backend::Cpu || self.auto_selects_cpu(a, b, request) {
            return self.cpu.boolean_instances(a, b, request);
        }
        self.boolean_gpu(a, b, request).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn boolean_blocking(
        &self,
        a: &Mesh,
        b: &Mesh,
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        pollster::block_on(self.boolean(a, b, request))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn boolean_instances_blocking(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        pollster::block_on(self.boolean_instances(a, b, request))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn boolean_chain_blocking(
        &self,
        base: &Mesh,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        pollster::block_on(self.boolean_chain(base, stages, request))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn boolean_chain_instances_blocking(
        &self,
        base: MeshInstance<'_>,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        pollster::block_on(self.boolean_chain_instances(base, stages, request))
    }

    /// Evaluates all but the final exact Surface stage internally, then retains
    /// the final indexed result in render-ready GPU buffers. This is the
    /// preferred multi-operation interactive path because no final geometry is
    /// copied back to the application.
    pub async fn prepare_surface_preview_chain(
        &self,
        base: &Mesh,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<GpuResidentSurfaceMesh> {
        self.prepare_surface_preview_chain_instances(MeshInstance::new(base), stages, request)
            .await
    }

    pub async fn prepare_surface_preview_chain_instances(
        &self,
        base: MeshInstance<'_>,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<GpuResidentSurfaceMesh> {
        let Some((last_stage, intermediate_stages)) = stages.split_last() else {
            return Err(Error::InvalidOutput(
                "a Boolean chain requires at least one stage".into(),
            ));
        };
        if request.algorithm != BooleanAlgorithm::Surface {
            return Err(Error::BackendUnavailable(
                "resident Boolean chains require BooleanAlgorithm::Surface",
            ));
        }
        let total_started = Instant::now();
        let input_triangles = base.mesh.triangle_count()
            + stages
                .iter()
                .map(|stage| stage.operand.mesh.triangle_count())
                .sum::<usize>();
        let mut current_mesh = None;
        let mut aggregate_stats = None;

        for (stage_index, stage) in intermediate_stages.iter().enumerate() {
            let current = current_mesh.as_ref().map_or(base, MeshInstance::new);
            let mut stage_request = request;
            stage_request.operation = stage.operation;
            stage_request.fill_rule_a = if stage_index == 0 {
                request.fill_rule_a
            } else {
                FillRule::EvenOdd
            };
            stage_request.fill_rule_b = stage.fill_rule;
            if stage_request.backend == Backend::Auto
                && current
                    .mesh
                    .triangle_count()
                    .saturating_add(stage.operand.mesh.triangle_count())
                    < SURFACE_CHAIN_GPU_CROSSOVER_TRIANGLES
            {
                stage_request.backend = Backend::Cpu;
            }
            let result = self
                .boolean_instances(current, stage.operand, stage_request)
                .await?;
            if let Some(aggregate) = aggregate_stats.as_mut() {
                merge_execution_stats(aggregate, &result.stats);
            } else {
                aggregate_stats = Some(result.stats.clone());
            }
            current_mesh = Some(result.mesh);
        }

        let current = current_mesh.as_ref().map_or(base, MeshInstance::new);
        let mut final_request = request;
        final_request.operation = last_stage.operation;
        final_request.fill_rule_a = if intermediate_stages.is_empty() {
            request.fill_rule_a
        } else {
            FillRule::EvenOdd
        };
        final_request.fill_rule_b = last_stage.fill_rule;
        let mut resident = self
            .prepare_surface_preview_instances(current, last_stage.operand, final_request)
            .await?;
        if let Some(mut aggregate) = aggregate_stats {
            merge_execution_stats(&mut aggregate, &resident.stats);
            resident.stats = aggregate;
        }
        resident.stats.input_triangles = input_triangles;
        resident.stats.output_triangles = resident.triangle_count;
        resident.stats.total_time = total_started.elapsed();
        Ok(resident)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn prepare_surface_preview_chain_instances_blocking(
        &self,
        base: MeshInstance<'_>,
        stages: &[BooleanStage<'_>],
        request: BooleanRequest,
    ) -> Result<GpuResidentSurfaceMesh> {
        pollster::block_on(self.prepare_surface_preview_chain_instances(base, stages, request))
    }

    /// Computes an exact Surface Boolean and retains its indexed geometry in
    /// render-ready wgpu buffers. CPU position/index arrays are dropped after
    /// upload and the full edge-incidence audit is deferred; call
    /// [`GpuEngine::materialize_surface_preview`] when a bake or export needs
    /// CPU geometry and validated topology.
    pub async fn prepare_surface_preview(
        &self,
        a: &Mesh,
        b: &Mesh,
        request: BooleanRequest,
    ) -> Result<GpuResidentSurfaceMesh> {
        self.prepare_surface_preview_instances(MeshInstance::new(a), MeshInstance::new(b), request)
            .await
    }

    /// Solves an exact Surface Boolean without assembling its mesh. See
    /// [`SurfaceSelection`]. Attributes of the inputs are ignored.
    pub async fn select_surface_instances(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        mut request: BooleanRequest,
    ) -> Result<SurfaceSelection> {
        if request.algorithm != BooleanAlgorithm::Surface {
            return Err(Error::BackendUnavailable(
                "a surface selection requires BooleanAlgorithm::Surface",
            ));
        }
        request.backend = Backend::Gpu;
        let plan_key = SurfacePreviewPlanKey::new(a, b, request);
        let (prepared_a, _) = self.cpu.prepare(a.mesh);
        let (prepared_b, _) = self.cpu.prepare(b.mesh);
        if prepared_a.bvh.max_depth >= 62 || prepared_b.bvh.max_depth >= 62 {
            return Err(Error::GpuExecution(
                "BVH depth exceeds the surface-pair shader traversal stack".into(),
            ));
        }
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let cached = self.gpu.surface_preview_plan_cache.lock().get_plan(plan_key);
        let plan = if let Some(plan) = cached {
            self.gpu
                .store_surface_motion_state(&instance_a, &instance_b, request, plan_key, None)?;
            plan
        } else {
            let cpu_pairs = || {
                self.cpu
                    .exact_surface_candidate_pairs(a, b, &prepared_a.bvh, &prepared_b.bvh)
            };
            let cpu_candidates =
                CpuCandidates::for_plan(a, b, request, self.surface_cpu_candidates, &cpu_pairs);
            let (mut candidates, scene_cache_hit, gpu_pair_time) = self
                .gpu
                .surface_candidate_pairs(
                    &instance_a,
                    &instance_b,
                    Some(request),
                    Some(cpu_candidates),
                )
                .await?;
            let envelope = candidates.take_envelope();
            let (scene_bytes, scene_entries) = self.gpu.scene_metrics();
            let (plan, _, _) = self.cpu.surface_preview_gpu_plan(
                a,
                b,
                request,
                &candidates.contact_pairs,
                true,
                gpu_pair_time,
                candidates.transfer_time,
                scene_cache_hit,
                scene_bytes,
                scene_entries,
            )?;
            let plan = GpuShared::new(plan);
            self.gpu.store_surface_motion_state(
                &instance_a,
                &instance_b,
                request,
                plan_key,
                envelope,
            )?;
            let mut plans = self.gpu.surface_preview_plan_cache.lock();
            if candidates.moving {
                plans.insert_temporal(plan_key, GpuShared::clone(&plan));
            } else {
                plans.insert(plan_key, GpuShared::clone(&plan));
            }
            plan
        };
        let (words, prefix) = if plan.packed_selection_words.is_empty() {
            let (words, prefix, _) =
                crate::surface::packed_preview_selection(&plan.keep_a, &plan.keep_b);
            (words, prefix)
        } else {
            (
                plan.packed_selection_words.clone(),
                plan.packed_selection_prefix.clone(),
            )
        };
        // The patch names untouched vertices by their number in the inputs.
        let (count_a, sources) = (
            a.mesh.vertex_count(),
            a.mesh.vertex_count() + b.mesh.vertex_count(),
        );
        let mut numbers = std::collections::HashMap::new();
        let mut vertices = plan.patch_vertices.clone();
        let mut number = |index: u32| -> u32 {
            let index = index as usize;
            if index >= sources {
                return (index - sources) as u32;
            }
            *numbers.entry(index).or_insert_with(|| {
                let (operand, at) = if index < count_a {
                    (a, index)
                } else {
                    (b, index - count_a)
                };
                let place = crate::Vec3::from(operand.mesh.vertices()[at]);
                vertices.push(operand.transform.transform_point3(place).to_array());
                (vertices.len() - 1) as u32
            })
        };
        let triangles: Vec<[u32; 3]> = plan
            .patch_triangles
            .iter()
            .map(|triangle| triangle.map(&mut number))
            .collect();
        let patch = if triangles.is_empty() {
            Mesh::empty_internal()
        } else {
            Mesh::new(vertices, triangles)?
        };
        Ok(SurfaceSelection {
            plan,
            words,
            prefix,
            patch,
        })
    }

    pub async fn prepare_surface_preview_instances(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        mut request: BooleanRequest,
    ) -> Result<GpuResidentSurfaceMesh> {
        let total_started = Instant::now();
        if request.algorithm != BooleanAlgorithm::Surface {
            return Err(Error::BackendUnavailable(
                "resident Surface preview requires BooleanAlgorithm::Surface",
            ));
        }
        request.backend = Backend::Gpu;
        let plan_key = SurfacePreviewPlanKey::new(a, b, request);
        let prepare_started = Instant::now();
        let (prepared_a, hit_a) = self.cpu.prepare(a.mesh);
        let (prepared_b, hit_b) = self.cpu.prepare(b.mesh);
        let prepare_time = prepare_started.elapsed();
        if prepared_a.bvh.max_depth >= 62 || prepared_b.bvh.max_depth >= 62 {
            return Err(Error::GpuExecution(
                "BVH depth exceeds the surface-pair shader traversal stack".into(),
            ));
        }
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let cached_plan = self
            .gpu
            .surface_preview_plan_cache
            .lock()
            .get_plan(plan_key);
        if let Some(plan) = cached_plan {
            self.gpu.store_surface_motion_state(
                &instance_a,
                &instance_b,
                request,
                plan_key,
                None,
            )?;
            let triangle_count = plan.triangle_count;
            let (buffers, upload_time, vertex_count, draw_ranges, scene_cache_hit) =
                if triangle_count == 0 {
                    (
                        None,
                        Duration::ZERO,
                        0,
                        GpuSurfaceDrawRanges::default(),
                        true,
                    )
                } else {
                    let (scene, scene_cache_hit) = self.gpu.resident_scene_with_source_mapping(
                        &instance_a,
                        &instance_b,
                        true,
                    )?;
                    let (buffers, upload_time, vertex_count, draw_ranges) =
                        self.gpu.assemble_surface_preview(&scene, a, b, &plan)?;
                    (
                        Some(buffers),
                        upload_time,
                        vertex_count,
                        draw_ranges,
                        scene_cache_hit,
                    )
                };
            let (scene_bytes, scene_entries) = self.gpu.scene_metrics();
            let (plan_bytes, plan_entries) = self.gpu.surface_preview_plan_metrics();
            let mut cache = self.cpu.cache_metrics(hit_a, hit_b);
            cache.gpu_scene_hits = u64::from(scene_cache_hit);
            cache.gpu_scene_misses = u64::from(!scene_cache_hit);
            cache.gpu_resident_bytes = scene_bytes;
            cache.gpu_entry_count = scene_entries;
            cache.surface_preview_plan_hits = 1;
            cache.surface_preview_plan_resident_bytes = plan_bytes;
            cache.surface_preview_plan_entry_count = plan_entries;
            let diagnostics = BooleanDiagnostics {
                algorithm: BooleanAlgorithm::Surface,
                input_a: prepared_a.topology.clone(),
                input_b: prepared_b.topology.clone(),
                output: TopologyReport::default(),
                resolution: 0,
                voxel_size: crate::Vec3::ZERO,
                approximate: false,
            };
            return Ok(GpuResidentSurfaceMesh {
                stats: ExecutionStats {
                    backend: Backend::Gpu,
                    input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                    output_triangles: triangle_count,
                    field_samples: 0,
                    prepare_time,
                    field_time: Duration::ZERO,
                    gpu_kernel_time: None,
                    gpu_transfer_time: Some(upload_time),
                    gpu_readback: None,
                    extraction_time: Duration::ZERO,
                    validation_time: Duration::ZERO,
                    total_time: total_started.elapsed(),
                    cache,
                },
                upload_time,
                diagnostics,
                triangle_provenance: None,
                deferred_channels: None,
                vertex_count,
                triangle_count,
                draw_ranges,
                buffers,
                cpu_bake: Some(SurfaceCpuBake {
                    a: a.mesh.clone(),
                    b: b.mesh.clone(),
                    transform_a: a.transform,
                    transform_b: b.transform,
                    plan,
                    plan_key,
                    admit_materialized_cache: true,
                }),
                owner: GpuShared::clone(&self.gpu.owner),
            });
        }
        // GPU assembly of a plan draws positions only; vertex channels take
        // the CPU result below.
        if !mesh_has_vertex_channels(a.mesh) && !mesh_has_vertex_channels(b.mesh) {
            let cpu_pairs = || {
                self.cpu
                    .exact_surface_candidate_pairs(a, b, &prepared_a.bvh, &prepared_b.bvh)
            };
            let cpu_candidates =
                Some(CpuCandidates::for_plan(a, b, request, self.surface_cpu_candidates, &cpu_pairs));
            let (mut candidates, scene_cache_hit, gpu_pair_time) = self
                .gpu
                .surface_candidate_pairs(&instance_a, &instance_b, Some(request), cpu_candidates)
                .await?;
            let admit_materialized_cache = !candidates.moving;
            let gpu_pair_transfer_time = candidates.transfer_time;
            let envelope = candidates.take_envelope();
            let (scene_bytes, scene_entries) = self.gpu.scene_metrics();
            let (plan, mut stats, diagnostics) = self.cpu.surface_preview_gpu_plan(
                a,
                b,
                request,
                &candidates.contact_pairs,
                true,
                gpu_pair_time,
                gpu_pair_transfer_time,
                scene_cache_hit,
                scene_bytes,
                scene_entries,
            )?;
            {
                let plan = GpuShared::new(plan);
                self.gpu.store_surface_motion_state(
                    &instance_a,
                    &instance_b,
                    request,
                    plan_key,
                    envelope,
                )?;
                let mut plan_cache = self.gpu.surface_preview_plan_cache.lock();
                if admit_materialized_cache {
                    plan_cache.insert(plan_key, GpuShared::clone(&plan));
                } else {
                    plan_cache.insert_temporal(plan_key, GpuShared::clone(&plan));
                }
                drop(plan_cache);
                let triangle_count = plan.triangle_count;
                let (buffers, upload_time, vertex_count, draw_ranges) = if triangle_count == 0 {
                    (None, Duration::ZERO, 0, GpuSurfaceDrawRanges::default())
                } else {
                    let (scene, _) = self.gpu.resident_scene_with_source_mapping(
                        &instance_a,
                        &instance_b,
                        true,
                    )?;
                    let (buffers, upload_time, vertex_count, draw_ranges) =
                        self.gpu.assemble_surface_preview(&scene, a, b, &plan)?;
                    (Some(buffers), upload_time, vertex_count, draw_ranges)
                };
                stats.total_time += upload_time;
                stats.gpu_transfer_time =
                    Some(stats.gpu_transfer_time.unwrap_or_default() + upload_time);
                let (plan_bytes, plan_entries) = self.gpu.surface_preview_plan_metrics();
                stats.cache.surface_preview_plan_misses = 1;
                stats.cache.surface_preview_plan_resident_bytes = plan_bytes;
                stats.cache.surface_preview_plan_entry_count = plan_entries;
                return Ok(GpuResidentSurfaceMesh {
                    stats,
                    upload_time,
                    diagnostics,
                    triangle_provenance: None,
                    deferred_channels: None,
                    vertex_count,
                    triangle_count,
                    draw_ranges,
                    buffers,
                    cpu_bake: Some(SurfaceCpuBake {
                        a: a.mesh.clone(),
                        b: b.mesh.clone(),
                        transform_a: a.transform,
                        transform_b: b.transform,
                        plan,
                        plan_key,
                        admit_materialized_cache,
                    }),
                    owner: GpuShared::clone(&self.gpu.owner),
                });
            }
        }

        // Preserve compact CPU-rounded vertex slots, face order and operand ranges.
        // The render buffers only consume geometry; expand vertex fields on host emit.
        let (result, deferred_channels) = self.surface_boolean_gpu(a, b, request, false).await?;
        let BooleanResult {
            mesh,
            mut stats,
            diagnostics,
            triangle_provenance,
        } = result;
        let vertex_count = mesh.vertex_count();
        let triangle_count = mesh.triangle_count();
        let draw_ranges =
            GpuSurfaceDrawRanges::from_provenance(triangle_provenance.as_deref(), triangle_count)?;
        let upload_started = Instant::now();
        let buffers = if triangle_count == 0 {
            None
        } else {
            let vertices: Vec<[f32; 4]> = mesh
                .vertices()
                .iter()
                .map(|vertex| [vertex[0], vertex[1], vertex[2], 1.0])
                .collect();
            let index_count = triangle_count * 3;
            let lease = self.gpu.surface_render_buffers(
                vertex_count,
                index_count,
                triangle_provenance.is_none(),
            );
            let render_buffers = lease.buffers.as_ref().expect("Surface buffer lease");
            self.gpu.queue.write_buffer(
                &render_buffers.vertices,
                0,
                bytemuck::cast_slice(&vertices),
            );
            self.gpu.queue.write_buffer(
                &render_buffers.indices,
                0,
                bytemuck::cast_slice(mesh.triangles()),
            );
            self.gpu.queue.write_buffer(
                &render_buffers.indirect,
                0,
                bytemuck::cast_slice(&[index_count as u32, 1_u32, 0_u32, 0_u32, 0_u32]),
            );
            Some(lease)
        };
        let upload_time = upload_started.elapsed();
        stats.total_time += upload_time;
        stats.gpu_transfer_time = Some(stats.gpu_transfer_time.unwrap_or_default() + upload_time);
        Ok(GpuResidentSurfaceMesh {
            stats,
            upload_time,
            diagnostics,
            triangle_provenance,
            deferred_channels,
            vertex_count,
            triangle_count,
            draw_ranges,
            buffers,
            cpu_bake: None,
            owner: GpuShared::clone(&self.gpu.owner),
        })
    }

    async fn surface_boolean_gpu_plan_bake(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        mut request: BooleanRequest,
    ) -> Result<BooleanResult> {
        let total_started = Instant::now();
        request.backend = Backend::Gpu;
        let plan_key = SurfacePreviewPlanKey::new(a, b, request);
        let prepare_started = Instant::now();
        let (prepared_a, hit_a) = self.cpu.prepare(a.mesh);
        let (prepared_b, hit_b) = self.cpu.prepare(b.mesh);
        let prepare_time = prepare_started.elapsed();
        if prepared_a.bvh.max_depth >= 62 || prepared_b.bvh.max_depth >= 62 {
            return Err(Error::GpuExecution(
                "BVH depth exceeds the surface-pair shader traversal stack".into(),
            ));
        }
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let cached = self
            .gpu
            .surface_preview_plan_cache
            .lock()
            .get_bake(plan_key);
        let (plan, mut stats, mut diagnostics, cached_bake, admit_materialized_cache, source_draft) =
            if let Some((plan, output)) = cached {
                let (scene_bytes, scene_entries) = self.gpu.scene_metrics();
                let (plan_bytes, plan_entries) = self.gpu.surface_preview_plan_metrics();
                let mut cache = self.cpu.cache_metrics(hit_a, hit_b);
                cache.surface_preview_plan_hits = 1;
                cache.surface_materialized_hits = output.is_some() as u64;
                cache.surface_materialized_misses = output.is_none() as u64;
                cache.surface_preview_plan_resident_bytes = plan_bytes;
                cache.surface_preview_plan_entry_count = plan_entries;
                cache.gpu_resident_bytes = scene_bytes;
                cache.gpu_entry_count = scene_entries;
                (
                    plan,
                    ExecutionStats {
                        backend: Backend::Gpu,
                        input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                        output_triangles: 0,
                        field_samples: 0,
                        prepare_time,
                        field_time: Duration::ZERO,
                        gpu_kernel_time: None,
                        gpu_transfer_time: None,
                        gpu_readback: None,
                        extraction_time: Duration::ZERO,
                        validation_time: Duration::ZERO,
                        total_time: Duration::ZERO,
                        cache,
                    },
                    BooleanDiagnostics {
                        algorithm: BooleanAlgorithm::Surface,
                        input_a: prepared_a.topology.clone(),
                        input_b: prepared_b.topology.clone(),
                        output: TopologyReport::default(),
                        resolution: 0,
                        voxel_size: crate::Vec3::ZERO,
                        approximate: false,
                    },
                    output,
                    true,
                    None,
                )
            } else {
                let cpu_pairs = || {
                    self.cpu
                        .exact_surface_candidate_pairs(a, b, &prepared_a.bvh, &prepared_b.bvh)
                };
                let cpu_candidates =
                    Some(CpuCandidates::for_plan(a, b, request, self.surface_cpu_candidates, &cpu_pairs));
                let (mut candidates, scene_cache_hit, gpu_pair_time) = self
                    .gpu
                    .surface_candidate_pairs(
                        &instance_a,
                        &instance_b,
                        Some(request),
                        cpu_candidates,
                    )
                    .await?;
                let admit_materialized_cache = !candidates.moving;
                let gpu_pair_transfer_time = candidates.transfer_time;
                let envelope = candidates.take_envelope();
                let (scene_bytes, scene_entries) = self.gpu.scene_metrics();
                let (mut plan, mut stats, diagnostics) = self.cpu.surface_preview_gpu_plan(
                    a,
                    b,
                    request,
                    &candidates.contact_pairs,
                    false,
                    gpu_pair_time,
                    gpu_pair_transfer_time,
                    scene_cache_hit,
                    scene_bytes,
                    scene_entries,
                )?;
                let source_draft = plan.take_materialized_source_draft();
                let plan = GpuShared::new(plan);
                self.gpu.store_surface_motion_state(
                    &instance_a,
                    &instance_b,
                    request,
                    plan_key,
                    envelope,
                )?;
                let mut plan_cache = self.gpu.surface_preview_plan_cache.lock();
                if admit_materialized_cache {
                    plan_cache.insert(plan_key, GpuShared::clone(&plan));
                } else {
                    plan_cache.insert_temporal(plan_key, GpuShared::clone(&plan));
                }
                drop(plan_cache);
                let (plan_bytes, plan_entries) = self.gpu.surface_preview_plan_metrics();
                stats.cache.surface_preview_plan_misses = 1;
                stats.cache.surface_materialized_misses = 1;
                stats.cache.surface_preview_plan_resident_bytes = plan_bytes;
                stats.cache.surface_preview_plan_entry_count = plan_entries;
                (
                    plan,
                    stats,
                    diagnostics,
                    None,
                    admit_materialized_cache,
                    source_draft,
                )
            };

        if let Some(output) = cached_bake {
            diagnostics.output = output.topology;
            stats.output_triangles = output.mesh.triangle_count();
            stats.total_time = total_started.elapsed();
            return Ok(BooleanResult {
                mesh: output.mesh,
                triangle_provenance: Some(output.triangle_provenance),
                stats,
                diagnostics,
            });
        }

        let bake_started = Instant::now();
        let (surface, certified) = plan.materialize_with_certificate(a, b, source_draft)?;
        let bake_time = bake_started.elapsed();
        let validation_started = Instant::now();
        let certified_closed = certified.filter(|_| {
            diagnostics.input_a.is_closed_manifold() && diagnostics.input_b.is_closed_manifold()
        });
        let output = self.cpu.surface_output_report(&surface, certified_closed)?;
        let validation_time = validation_started.elapsed();
        let triangle_provenance = TriangleProvenanceMap::from(surface.triangle_provenance);
        if admit_materialized_cache {
            self.gpu.surface_preview_plan_cache.lock().set_output(
                plan_key,
                CachedSurfaceBake {
                    mesh: surface.mesh.clone(),
                    triangle_provenance: triangle_provenance.clone(),
                    topology: output.clone(),
                },
            );
        }
        diagnostics.output = output;
        stats.output_triangles = surface.mesh.triangle_count();
        stats.extraction_time += bake_time;
        stats.validation_time += validation_time;
        stats.total_time = total_started.elapsed();
        Ok(BooleanResult {
            mesh: surface.mesh,
            triangle_provenance: Some(triangle_provenance),
            stats,
            diagnostics,
        })
    }

    async fn surface_boolean_gpu(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
        validate_output: bool,
    ) -> Result<(
        BooleanResult,
        Option<crate::surface::DeferredSurfaceChannels>,
    )> {
        let (prepared_a, _) = self.cpu.prepare(a.mesh);
        let (prepared_b, _) = self.cpu.prepare(b.mesh);
        if prepared_a.bvh.max_depth >= 62 || prepared_b.bvh.max_depth >= 62 {
            return Err(Error::GpuExecution(
                "BVH depth exceeds the surface-pair shader traversal stack".into(),
            ));
        }
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        // This lane serves meshes with vertex channels: the exact plan and
        // its materialization (channels included) run on the CPU, from the
        // CPU lane's broad phase. The plan depends only on the touching
        // pairs, so the GPU pair pass (asked for explicitly, an A/B switch)
        // gives the same result.
        let cpu_pairs = || {
            self.cpu
                .exact_surface_candidate_pairs(a, b, &prepared_a.bvh, &prepared_b.bvh)
        };
        let pass_forced = surface_cpu_candidates_forced(self.surface_cpu_candidates) == Some(false);
        if !pass_forced {
            let started = Instant::now();
            let pairs = cpu_pairs();
            let (scene_bytes, scene_entries) = self.gpu.scene_metrics();
            return self.cpu.boolean_surface_gpu_candidates(
                a,
                b,
                request,
                &pairs,
                started.elapsed(),
                false,
                scene_bytes,
                scene_entries,
                validate_output,
            );
        }
        let cpu_candidates = Some(CpuCandidates {
            pairs: &cpu_pairs,
            preferred: false,
            pass_forced,
            cpu_forced: false,
        });
        let (candidates, scene_cache_hit, gpu_pair_time) = self
            .gpu
            .surface_candidate_pairs(&instance_a, &instance_b, None, cpu_candidates)
            .await?;
        let (scene_bytes, scene_entries) = self.gpu.scene_metrics();
        self.cpu.boolean_surface_gpu_candidates(
            a,
            b,
            request,
            &candidates.contact_pairs,
            gpu_pair_time,
            scene_cache_hit,
            scene_bytes,
            scene_entries,
            validate_output,
        )
    }

    pub async fn materialize_surface_preview(
        &self,
        mut resident: GpuResidentSurfaceMesh,
    ) -> Result<BooleanResult> {
        if !GpuShared::ptr_eq(&resident.owner, &self.gpu.owner) {
            return Err(Error::GpuExecution(
                "resident Surface mesh belongs to a different GPU engine".into(),
            ));
        }
        let started = Instant::now();
        if let Some(bake) = resident.cpu_bake.take() {
            resident.stats.cache.surface_materialized_misses += 1;
            let surface = crate::surface::materialize_preview_plan(
                MeshInstance {
                    mesh: &bake.a,
                    transform: bake.transform_a,
                },
                MeshInstance {
                    mesh: &bake.b,
                    transform: bake.transform_b,
                },
                &bake.plan,
            )?;
            let extraction_time = started.elapsed();
            let validation_started = Instant::now();
            let certified_closed = bake
                .plan
                .output_certificate(
                    MeshInstance {
                        mesh: &bake.a,
                        transform: bake.transform_a,
                    },
                    MeshInstance {
                        mesh: &bake.b,
                        transform: bake.transform_b,
                    },
                )
                .filter(|_| {
                    resident.diagnostics.input_a.is_closed_manifold()
                        && resident.diagnostics.input_b.is_closed_manifold()
                });
            let output = self.cpu.surface_output_report(&surface, certified_closed)?;
            let validation_time = validation_started.elapsed();
            let triangle_provenance = TriangleProvenanceMap::from(surface.triangle_provenance);
            if bake.admit_materialized_cache {
                self.gpu.surface_preview_plan_cache.lock().set_output(
                    bake.plan_key,
                    CachedSurfaceBake {
                        mesh: surface.mesh.clone(),
                        triangle_provenance: triangle_provenance.clone(),
                        topology: output.clone(),
                    },
                );
            }
            resident.buffers.take();
            resident.diagnostics.output = output;
            resident.stats.output_triangles = surface.mesh.triangle_count();
            resident.stats.extraction_time += extraction_time;
            resident.stats.validation_time += validation_time;
            resident.stats.total_time += started.elapsed();
            return Ok(BooleanResult {
                mesh: surface.mesh,
                triangle_provenance: Some(triangle_provenance),
                stats: resident.stats,
                diagnostics: resident.diagnostics,
            });
        }
        let Some(buffer_lease) = resident.buffers.take() else {
            return Ok(BooleanResult {
                mesh: Mesh::empty_internal(),
                triangle_provenance: resident.triangle_provenance,
                stats: resident.stats,
                diagnostics: resident.diagnostics,
            });
        };
        let buffers = buffer_lease.buffers.as_ref().expect("Surface buffer lease");
        let vertex_bytes = resident.vertex_count * size_of::<[f32; 4]>();
        let index_count = resident.triangle_count * 3;
        let index_bytes = index_count * size_of::<u32>();
        let gpu_provenance = resident.triangle_provenance.is_none();
        let provenance_bytes = resident.triangle_count * size_of::<[u32; 4]>();
        let vertex_readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute Surface vertex readback"),
            size: vertex_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute Surface index readback"),
            size: index_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let provenance_readback = gpu_provenance.then(|| {
            self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute Surface provenance readback"),
                size: provenance_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute Surface mesh readback commands"),
            });
        encoder.copy_buffer_to_buffer(
            &buffers.vertices,
            0,
            &vertex_readback,
            0,
            vertex_bytes as u64,
        );
        encoder.copy_buffer_to_buffer(&buffers.indices, 0, &index_readback, 0, index_bytes as u64);
        if let Some(readback) = &provenance_readback {
            let provenance = buffers.provenance.as_ref().ok_or_else(|| {
                Error::InvalidOutput("GPU Surface provenance buffer is unavailable".into())
            })?;
            encoder.copy_buffer_to_buffer(provenance, 0, readback, 0, provenance_bytes as u64);
        }
        let submission = self.gpu.queue.submit([encoder.finish()]);
        let vertex_slice = vertex_readback.slice(..);
        let index_slice = index_readback.slice(..);
        let (vertex_sender, vertex_receiver) = oneshot::channel();
        vertex_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = vertex_sender.send(result);
        });
        let (index_sender, index_receiver) = oneshot::channel();
        index_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = index_sender.send(result);
        });
        let (provenance_receiver, provenance_slice) = if let Some(readback) = &provenance_readback {
            let slice = readback.slice(..);
            let (sender, receiver) = oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            (Some(receiver), Some(slice))
        } else {
            (None, None)
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.gpu.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        vertex_receiver
            .await
            .map_err(|_| Error::GpuExecution("Surface vertex callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        index_receiver
            .await
            .map_err(|_| Error::GpuExecution("Surface index callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        if let Some(receiver) = provenance_receiver {
            receiver
                .await
                .map_err(|_| Error::GpuExecution("Surface provenance callback was dropped".into()))?
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
        }
        let vertex_view = vertex_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let mut vertices = bytemuck::cast_slice::<u8, [f32; 4]>(&vertex_view)
            .iter()
            .map(|vertex| [vertex[0], vertex[1], vertex[2]])
            .collect();
        drop(vertex_view);
        vertex_readback.unmap();
        let index_view = index_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let mut triangles: Vec<[u32; 3]> = bytemuck::cast_slice::<u8, u32>(&index_view)
            .chunks_exact(3)
            .map(|triangle| [triangle[0], triangle[1], triangle[2]])
            .collect();
        drop(index_view);
        index_readback.unmap();
        if let Some(slice) = provenance_slice {
            let view = slice
                .get_mapped_range()
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
            resident.triangle_provenance = Some(TriangleProvenanceMap::from(
                bytemuck::cast_slice::<u8, [u32; 4]>(&view)
                    .iter()
                    .map(unpack_triangle_provenance)
                    .collect::<Result<Vec<_>>>()?,
            ));
            drop(view);
            provenance_readback
                .as_ref()
                .expect("Surface provenance readback")
                .unmap();
            compact_indexed_surface(&mut vertices, &mut triangles)?;
        }
        let decode_time = started.elapsed();
        let triangle_materials = resident
            .triangle_provenance
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|source| source.material_id)
            .collect::<Option<Vec<_>>>();
        let attributes = resident.deferred_channels.take().map_or_else(
            crate::MeshAttributes::default,
            crate::surface::DeferredSurfaceChannels::materialize,
        );
        let mesh = Mesh::new_with_attributes(vertices, triangles, attributes, triangle_materials)?;
        let validation_started = Instant::now();
        // A Surface output: the full audit with the exact volume, as the
        // cpu-only lane reports it.
        let output = self.cpu.surface_audit_report(&mesh);
        let validation_time = validation_started.elapsed();
        resident.diagnostics.output = output;
        resident.stats.output_triangles = mesh.triangle_count();
        resident.stats.extraction_time += decode_time;
        resident.stats.validation_time += validation_time;
        resident.stats.total_time += started.elapsed();
        resident.stats.gpu_transfer_time =
            Some(resident.stats.gpu_transfer_time.unwrap_or_default() + decode_time);
        resident.stats.gpu_readback = Some(GpuReadbackStats {
            path: GpuReadbackPath::SurfaceMesh,
            duration: decode_time,
            active_surface_cells: None,
            surface_capacity: None,
            copied_bytes: vertex_bytes
                + index_bytes
                + usize::from(gpu_provenance) * provenance_bytes,
        });
        Ok(BooleanResult {
            mesh,
            triangle_provenance: resident.triangle_provenance,
            stats: resident.stats,
            diagnostics: resident.diagnostics,
        })
    }

    /// Explicit GPU->CPU emit of a resident Surface preview.
    ///
    /// Copies the device-written vertex and index buffers into host memory
    /// (one mapped readback: 16 bytes per vertex slot, 12 per triangle) and
    /// drops vertex slots no triangle references. Unlike
    /// [`Self::materialize_surface_preview`] this never rebuilds the mesh
    /// from the CPU bake plan, and like [`Self::readback_render_mesh`] it
    /// returns the indexed geometry only: no provenance, attributes, or
    /// topology audit. The preview's triangle order and geometry are those
    /// of the GPU buffers that a renderer draws.
    pub async fn readback_surface_preview(
        &self,
        mut resident: GpuResidentSurfaceMesh,
    ) -> Result<Mesh> {
        if !GpuShared::ptr_eq(&resident.owner, &self.gpu.owner) {
            return Err(Error::GpuExecution(
                "resident Surface mesh belongs to a different GPU engine".into(),
            ));
        }
        let Some(buffer_lease) = resident.buffers.take() else {
            return Ok(Mesh::empty_internal());
        };
        let buffers = buffer_lease.buffers.as_ref().expect("Surface buffer lease");
        let vertex_bytes = (resident.vertex_count * size_of::<[f32; 4]>()) as u64;
        let index_bytes = (resident.triangle_count * 3 * size_of::<u32>()) as u64;
        let readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute Surface preview readback"),
            size: vertex_bytes + index_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute Surface preview readback commands"),
            });
        encoder.copy_buffer_to_buffer(&buffers.vertices, 0, &readback, 0, vertex_bytes);
        encoder.copy_buffer_to_buffer(&buffers.indices, 0, &readback, vertex_bytes, index_bytes);
        let submission = self.gpu.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.gpu.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        receiver
            .await
            .map_err(|_| Error::GpuExecution("Surface preview callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let view = slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let (vertex_view, index_view) = view.split_at(vertex_bytes as usize);
        let mut vertices: Vec<[f32; 3]> = bytemuck::cast_slice::<u8, [f32; 4]>(vertex_view)
            .iter()
            .map(|vertex| [vertex[0], vertex[1], vertex[2]])
            .collect();
        let mut triangles: Vec<[u32; 3]> =
            bytemuck::cast_slice::<u8, [u32; 3]>(index_view).to_vec();
        drop(view);
        readback.unmap();
        drop(buffer_lease);
        compact_indexed_surface(&mut vertices, &mut triangles)?;
        Mesh::new_with_attributes(
            vertices,
            triangles,
            crate::MeshAttributes::default(),
            None,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_surface_preview_blocking(
        &self,
        resident: GpuResidentSurfaceMesh,
    ) -> Result<Mesh> {
        pollster::block_on(self.readback_surface_preview(resident))
    }

    /// Draws an exact Surface result that was planned elsewhere (another
    /// thread or worker, with [`crate::Engine::surface_preview_payload_instances`]
    /// on the same operands): the plan's surviving source triangles and its
    /// seam patch are assembled into render-ready GPU buffers, as
    /// [`Self::prepare_surface_preview_instances`] does with a plan of its
    /// own. Nothing is computed or read back here. A's geometry stays
    /// resident across calls (a body that tools keep cutting is uploaded
    /// once); B's is written when it changes. The input topology reports in
    /// the diagnostics are not computed on this path (left default); the
    /// payload carries whether the result is certified closed.
    pub fn prepare_surface_preview_from_payload(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        mut request: BooleanRequest,
        payload: &crate::surface::SurfacePreviewPayload,
    ) -> Result<GpuResidentSurfaceMesh> {
        let total_started = Instant::now();
        if request.algorithm != BooleanAlgorithm::Surface {
            return Err(Error::BackendUnavailable(
                "a Surface payload requires BooleanAlgorithm::Surface",
            ));
        }
        request.backend = Backend::Gpu;
        let plan = payload.decode(a, b)?;
        let plan_key = SurfacePreviewPlanKey::new(a, b, request);
        let triangle_count = plan.triangle_count;
        let (buffers, upload_time, vertex_count, draw_ranges, scene_hit) = if triangle_count == 0
        {
            (None, Duration::ZERO, 0, GpuSurfaceDrawRanges::default(), true)
        } else {
            // The scene's B rows are shared by every call on this engine, so
            // the lock is held until the assembly that reads them is
            // submitted: a call that overlaps on another thread writes its
            // own B only after this submit, and queue order then keeps this
            // assembly on this call's B.
            let mut slot = self.gpu.payload_scene.lock();
            let scene_hit = self.gpu.payload_assembly_scene(&mut slot, a.mesh, b.mesh)?;
            let [vertices, triangles, mapping] =
                slot.as_ref().expect("payload scene").buffers();
            let (buffers, upload_time, vertex_count, draw_ranges) =
                self.gpu.assemble_surface_preview_from(
                    SurfaceAssemblySource {
                        vertices: &vertices,
                        triangles: &triangles,
                        source_triangle_mapping: &mapping,
                        leaf_triangle_packing: false,
                    },
                    a,
                    b,
                    &plan,
                )?;
            drop(slot);
            (Some(buffers), upload_time, vertex_count, draw_ranges, scene_hit)
        };
        let mut cache = CacheMetrics::default();
        cache.gpu_scene_hits = u64::from(scene_hit);
        cache.gpu_scene_misses = u64::from(!scene_hit);
        Ok(GpuResidentSurfaceMesh {
            stats: ExecutionStats {
                backend: Backend::Gpu,
                input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                output_triangles: triangle_count,
                field_samples: 0,
                prepare_time: Duration::ZERO,
                field_time: Duration::ZERO,
                gpu_kernel_time: None,
                gpu_transfer_time: Some(upload_time),
                gpu_readback: None,
                extraction_time: Duration::ZERO,
                validation_time: Duration::ZERO,
                total_time: total_started.elapsed(),
                cache,
            },
            upload_time,
            diagnostics: BooleanDiagnostics {
                algorithm: BooleanAlgorithm::Surface,
                input_a: TopologyReport::default(),
                input_b: TopologyReport::default(),
                output: TopologyReport::default(),
                resolution: 0,
                voxel_size: crate::Vec3::ZERO,
                approximate: false,
            },
            triangle_provenance: None,
            deferred_channels: None,
            vertex_count,
            triangle_count,
            draw_ranges,
            buffers,
            cpu_bake: Some(SurfaceCpuBake {
                a: a.mesh.clone(),
                b: b.mesh.clone(),
                transform_a: a.transform,
                transform_b: b.transform,
                plan: GpuShared::new(plan),
                plan_key,
                admit_materialized_cache: false,
            }),
            owner: GpuShared::clone(&self.gpu.owner),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn prepare_surface_preview_instances_blocking(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<GpuResidentSurfaceMesh> {
        pollster::block_on(self.prepare_surface_preview_instances(a, b, request))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn materialize_surface_preview_blocking(
        &self,
        resident: GpuResidentSurfaceMesh,
    ) -> Result<BooleanResult> {
        pollster::block_on(self.materialize_surface_preview(resident))
    }

    /// Dispatch a Boolean tick while keeping the composed field on the GPU.
    ///
    /// Immutable mesh packing, uploads, BVHs, and invariant operand fields are
    /// reused across calls. The returned handle owns the latest output buffer;
    /// dropping an older handle makes its allocation reusable by the next tick.
    /// The first cache-building call waits until immutable operand fields are
    /// valid; steady-state transform ticks submit without a completion wait.
    /// This method always uses wgpu and rejects an explicitly CPU request.
    pub async fn dispatch_resident(
        &self,
        a: &Mesh,
        b: &Mesh,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        self.dispatch_resident_instances(MeshInstance::new(a), MeshInstance::new(b), request)
            .await
    }

    /// Instance-transform variant of [`GpuEngine::dispatch_resident`].
    pub async fn dispatch_resident_instances(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        if request.algorithm != BooleanAlgorithm::Field {
            return Err(Error::BackendUnavailable(
                "GPU-resident triangle-surface output is not enabled yet",
            ));
        }
        if request.backend == Backend::Cpu {
            return Err(Error::BackendUnavailable(
                "GPU-resident output cannot be produced by the CPU backend",
            ));
        }
        self.dispatch_resident_gpu(a, b, request, false).await
    }

    /// Profiled resident dispatch that waits for GPU completion and collects a
    /// hardware timestamp when supported. Prefer [`GpuEngine::dispatch_resident`]
    /// in a real-time loop because it submits without a per-tick wait.
    pub async fn dispatch_resident_profiled(
        &self,
        a: &Mesh,
        b: &Mesh,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        self.dispatch_resident_instances_profiled(
            MeshInstance::new(a),
            MeshInstance::new(b),
            request,
        )
        .await
    }

    pub async fn dispatch_resident_instances_profiled(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        if request.algorithm != BooleanAlgorithm::Field {
            return Err(Error::BackendUnavailable(
                "GPU-resident triangle-surface output is not enabled yet",
            ));
        }
        if request.backend == Backend::Cpu {
            return Err(Error::BackendUnavailable(
                "GPU-resident output cannot be produced by the CPU backend",
            ));
        }
        self.dispatch_resident_gpu(a, b, request, true).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn dispatch_resident_blocking(
        &self,
        a: &Mesh,
        b: &Mesh,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        pollster::block_on(self.dispatch_resident(a, b, request))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn dispatch_resident_instances_blocking(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        pollster::block_on(self.dispatch_resident_instances(a, b, request))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn dispatch_resident_profiled_blocking(
        &self,
        a: &Mesh,
        b: &Mesh,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        pollster::block_on(self.dispatch_resident_profiled(a, b, request))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn dispatch_resident_instances_profiled_blocking(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<GpuResidentField> {
        pollster::block_on(self.dispatch_resident_instances_profiled(a, b, request))
    }

    /// Read back and extract a retained field into a validated indexed mesh.
    ///
    /// The handle is consumed so its GPU allocation returns to the pool as soon
    /// as readback completes. A handle created by another engine is rejected.
    pub async fn materialize_resident(
        &self,
        mut resident: GpuResidentField,
    ) -> Result<BooleanResult> {
        let materialize_started = Instant::now();
        let Some(grid) = resident.grid else {
            let mesh = Mesh::empty_internal();
            return Ok(BooleanResult {
                stats: ExecutionStats {
                    backend: Backend::Gpu,
                    input_triangles: resident.stats.input_triangles,
                    output_triangles: 0,
                    field_samples: 0,
                    prepare_time: resident.stats.prepare_time,
                    field_time: resident.stats.dispatch_time,
                    gpu_kernel_time: resident.stats.gpu_kernel_time,
                    gpu_transfer_time: Some(resident.stats.gpu_overhead_time),
                    gpu_readback: None,
                    extraction_time: Duration::ZERO,
                    validation_time: Duration::ZERO,
                    total_time: resident.stats.total_time + materialize_started.elapsed(),
                    cache: resident.stats.cache,
                },
                diagnostics: BooleanDiagnostics {
                    algorithm: BooleanAlgorithm::Field,
                    input_a: resident.input_a,
                    input_b: resident.input_b,
                    output: TopologyReport::default(),
                    resolution: resident.request.resolution,
                    voxel_size: glam::Vec3::ZERO,
                    approximate: true,
                },
                mesh,
                triangle_provenance: None,
            });
        };
        let mut allocation = resident.allocation.take().ok_or_else(|| {
            Error::GpuExecution("resident field has no retained GPU allocation".into())
        })?;
        let scratch = allocation
            .scratch
            .as_mut()
            .expect("resident allocation must retain scratch buffers");
        if !GpuShared::ptr_eq(&scratch.pool, &self.gpu.scratch_pool) {
            return Err(Error::GpuExecution(
                "resident field belongs to a different GPU engine".into(),
            ));
        }
        let mut mapped_mesh = None;
        let mut mapped_extraction_time = Duration::ZERO;
        let mut compact_surface = None;
        let gpu_readback;
        let (field, active_cells, readback_time) = if self.gpu.uses_compact_surface_readback(grid) {
            let (compact_readback, compact_readback_time) =
                self.gpu.readback_surface_cells(scratch, grid).await?;
            let CompactSurfaceReadback {
                cells,
                active_cell_count,
                capacity,
                copied_bytes,
            } = compact_readback;
            if let Some((active_indices, samples)) = cells {
                compact_surface = Some((active_indices, samples));
                gpu_readback = Some(GpuReadbackStats {
                    path: GpuReadbackPath::CompactSurface,
                    duration: compact_readback_time,
                    active_surface_cells: active_cell_count,
                    surface_capacity: capacity,
                    copied_bytes,
                });
                (None, None, compact_readback_time)
            } else {
                let include_surface_mask = self.gpu.uses_surface_cell_mask(grid);
                let (field, active_cells, fallback_readback_time) = self
                    .gpu
                    .readback_output(scratch, include_surface_mask, None)
                    .await?;
                let fallback_bytes = scratch.output_bytes as usize
                    + usize::from(include_surface_mask) * scratch.surface_bytes as usize;
                gpu_readback = Some(GpuReadbackStats {
                    path: GpuReadbackPath::CompactOverflowFallback,
                    duration: compact_readback_time + fallback_readback_time,
                    active_surface_cells: active_cell_count,
                    surface_capacity: capacity,
                    copied_bytes: copied_bytes.saturating_add(fallback_bytes),
                });
                (
                    field,
                    active_cells,
                    compact_readback_time + fallback_readback_time,
                )
            }
        } else if self.gpu.direct_mapped_extraction {
            let mut consumer = |field: &[f32], active_cells: Option<&[u32]>| {
                let extraction_started = Instant::now();
                let mesh = if let Some(active_cells) = active_cells {
                    self.cpu.extract_surface_masked(field, active_cells, grid)?
                } else {
                    self.cpu.extract_surface(field, grid)?
                };
                mapped_extraction_time = extraction_started.elapsed();
                mapped_mesh = Some(mesh);
                Ok(())
            };
            let include_surface_mask = self.gpu.uses_surface_cell_mask(grid);
            let readback = self
                .gpu
                .readback_output(scratch, include_surface_mask, Some(&mut consumer))
                .await?;
            gpu_readback = Some(GpuReadbackStats {
                path: GpuReadbackPath::DirectMappedField,
                duration: readback.2,
                active_surface_cells: None,
                surface_capacity: None,
                copied_bytes: scratch.output_bytes as usize
                    + usize::from(include_surface_mask) * scratch.surface_bytes as usize,
            });
            readback
        } else {
            let include_surface_mask = self.gpu.uses_surface_cell_mask(grid);
            let readback = self
                .gpu
                .readback_output(scratch, include_surface_mask, None)
                .await?;
            gpu_readback = Some(GpuReadbackStats {
                path: GpuReadbackPath::FullField,
                duration: readback.2,
                active_surface_cells: None,
                surface_capacity: None,
                copied_bytes: scratch.output_bytes as usize
                    + usize::from(include_surface_mask) * scratch.surface_bytes as usize,
            });
            readback
        };
        drop(allocation);

        let (mesh, extraction_time) = if let Some((active_indices, samples)) = compact_surface {
            let extraction_started = Instant::now();
            let mesh = self
                .cpu
                .assemble_surface_cells(&active_indices, &samples, grid)?;
            (mesh, extraction_started.elapsed())
        } else if let Some(mesh) = mapped_mesh {
            (mesh, mapped_extraction_time)
        } else {
            let extraction_started = Instant::now();
            let field = field.as_deref().ok_or_else(|| {
                Error::GpuExecution("deferred readback completed without readable output".into())
            })?;
            let mesh = if let Some(active_cells) = &active_cells {
                self.cpu.extract_surface_masked(field, active_cells, grid)?
            } else {
                self.cpu.extract_surface(field, grid)?
            };
            (mesh, extraction_started.elapsed())
        };
        let validation_started = Instant::now();
        let output = self.cpu.topology_report(&mesh);
        let validation_time = validation_started.elapsed();
        let mut cache = resident.stats.cache;
        let (scratch_bytes, scratch_entries) = self.gpu.scratch_metrics();
        cache.gpu_scratch_resident_bytes = scratch_bytes;
        cache.gpu_scratch_entry_count = scratch_entries;

        Ok(BooleanResult {
            stats: ExecutionStats {
                backend: Backend::Gpu,
                input_triangles: resident.stats.input_triangles,
                output_triangles: mesh.triangle_count(),
                field_samples: resident.stats.field_samples,
                prepare_time: resident.stats.prepare_time,
                field_time: resident.stats.dispatch_time + readback_time,
                gpu_kernel_time: resident.stats.gpu_kernel_time,
                gpu_transfer_time: Some(resident.stats.gpu_overhead_time + readback_time),
                gpu_readback,
                extraction_time,
                validation_time,
                total_time: resident.stats.total_time + materialize_started.elapsed(),
                cache,
            },
            diagnostics: BooleanDiagnostics {
                algorithm: BooleanAlgorithm::Field,
                input_a: resident.input_a,
                input_b: resident.input_b,
                output,
                resolution: resident.request.resolution,
                voxel_size: grid.step,
                approximate: true,
            },
            mesh,
            triangle_provenance: None,
        })
    }

    /// Explicit GPU->CPU emit of a resident Boolean field's samples.
    ///
    /// Reads the composed signed field (one f32 per lattice point, X
    /// fastest) into host memory without surface extraction. The field is
    /// the approximate Field contract, not an exact Surface result.
    pub async fn download_resident_field(
        &self,
        mut resident: GpuResidentField,
    ) -> Result<GpuFieldSamples> {
        let Some(grid) = resident.grid else {
            return Ok(GpuFieldSamples::default());
        };
        let allocation = resident.allocation.take().ok_or_else(|| {
            Error::GpuExecution("resident field has no retained GPU allocation".into())
        })?;
        let scratch = allocation
            .scratch
            .as_ref()
            .expect("resident allocation must retain scratch buffers");
        if !GpuShared::ptr_eq(&scratch.pool, &self.gpu.scratch_pool) {
            return Err(Error::GpuExecution(
                "resident field belongs to a different GPU engine".into(),
            ));
        }
        let (field, _, _) = self.gpu.readback_output(scratch, false, None).await?;
        drop(allocation);
        let mut values = field.ok_or_else(|| {
            Error::GpuExecution("field readback completed without readable output".into())
        })?;
        values.truncate(grid.sample_count());
        Ok(GpuFieldSamples {
            values,
            dimensions: grid.dimensions,
            origin: grid.bounds.min,
            step: grid.step,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn download_resident_field_blocking(
        &self,
        resident: GpuResidentField,
    ) -> Result<GpuFieldSamples> {
        pollster::block_on(self.download_resident_field(resident))
    }

    /// Converts a retained field into an exact stable-cell patch.
    ///
    /// The first compatible tick initializes the session with one full field
    /// snapshot. Later moving-cutter ticks read only the union of the previous
    /// and current affected sample boxes, then report changed active cells and
    /// removals. No contiguous output mesh, extraction, or topology validation
    /// is performed unless [`GpuMeshPatchSession::materialize_mesh`] is called.
    pub async fn materialize_resident_patch(
        &self,
        mut resident: GpuResidentField,
        session: &mut GpuMeshPatchSession,
    ) -> Result<GpuMeshPatch> {
        let materialize_started = Instant::now();
        let full_field_bytes = resident.stats.field_samples * size_of::<f32>();
        let Some(grid) = resident.grid else {
            session.cells.clear();
            session.state = None;
            session.generation = session.generation.wrapping_add(1);
            return Ok(GpuMeshPatch {
                generation: session.generation,
                updates: Vec::new(),
                removals: Vec::new(),
                stats: GpuMeshPatchStats {
                    full_snapshot: true,
                    copied_bytes: 0,
                    full_field_bytes,
                    updated_cells: 0,
                    removed_cells: 0,
                    active_cells: 0,
                    transfer_time: Duration::ZERO,
                    patch_time: Duration::ZERO,
                    total_time: resident.stats.total_time + materialize_started.elapsed(),
                },
            });
        };
        let mut allocation = resident.allocation.take().ok_or_else(|| {
            Error::GpuExecution("resident field has no retained GPU allocation".into())
        })?;
        let scratch = allocation
            .scratch
            .as_mut()
            .expect("resident allocation must retain scratch buffers");
        if !GpuShared::ptr_eq(&scratch.pool, &self.gpu.scratch_pool) {
            return Err(Error::GpuExecution(
                "resident field belongs to a different GPU engine".into(),
            ));
        }

        let full_snapshot = session
            .state
            .as_ref()
            .is_none_or(|state| state.key != resident.patch_key || state.grid != grid);
        let transfer_time;
        let copied_bytes;
        let patch_started;
        let cell_region;
        let active_mask;
        if full_snapshot {
            let (field, _, readback_time) = self.gpu.readback_output(scratch, false, None).await?;
            let field = field.ok_or_else(|| {
                Error::GpuExecution(
                    "incremental full snapshot completed without readable output".into(),
                )
            })?;
            transfer_time = readback_time;
            copied_bytes = full_field_bytes;
            session.cells.clear();
            session.state = Some(GpuMeshPatchState {
                key: resident.patch_key,
                grid,
                previous_region: resident.field_region,
                field,
                readback: None,
                readback_capacity: 0,
            });
            patch_started = Instant::now();
            cell_region = GridRegion::full(grid).affected_cells(grid);
            active_mask = None;
        } else {
            let state = session
                .state
                .as_mut()
                .expect("compatible incremental state must exist");
            let read_region = state.previous_region.union(resident.field_region);
            let (values, mask, readback_time) = self
                .gpu
                .readback_field_region(
                    scratch,
                    grid,
                    read_region,
                    &mut state.readback,
                    &mut state.readback_capacity,
                )
                .await?;
            transfer_time = readback_time;
            copied_bytes = (values.len() + mask.len()) * size_of::<f32>();
            patch_started = Instant::now();
            apply_field_region(&mut state.field, &values, grid, read_region)?;
            state.previous_region = resident.field_region;
            cell_region = read_region.affected_cells(grid);
            active_mask = Some(mask);
        }
        drop(allocation);

        let state = session
            .state
            .as_ref()
            .expect("incremental state was initialized");
        let (updates, removals) = if let Some(active_mask) = active_mask.as_deref() {
            update_surface_cell_pages_masked(
                &mut session.cells,
                &state.field,
                active_mask,
                grid,
                cell_region,
            )?
        } else {
            update_surface_cell_pages(&mut session.cells, &state.field, grid, cell_region)?
        };
        let patch_time = patch_started.elapsed();
        session.generation = session.generation.wrapping_add(1);
        let stats = GpuMeshPatchStats {
            full_snapshot,
            copied_bytes,
            full_field_bytes,
            updated_cells: updates.len(),
            removed_cells: removals.len(),
            active_cells: session.cells.len(),
            transfer_time,
            patch_time,
            total_time: resident.stats.total_time + materialize_started.elapsed(),
        };
        Ok(GpuMeshPatch {
            generation: session.generation,
            updates,
            removals,
            stats,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn materialize_resident_patch_blocking(
        &self,
        resident: GpuResidentField,
        session: &mut GpuMeshPatchSession,
    ) -> Result<GpuMeshPatch> {
        pollster::block_on(self.materialize_resident_patch(resident, session))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn materialize_resident_blocking(
        &self,
        resident: GpuResidentField,
    ) -> Result<BooleanResult> {
        pollster::block_on(self.materialize_resident(resident))
    }

    /// Converts a resident Boolean field into adaptive vertex/index buffers
    /// plus device-written indexed-indirect draw arguments.
    ///
    /// Small grids use a bounded triangle stream while larger grids use welded
    /// vertices. This submits GPU work but performs no wait, mapping, or
    /// readback. The field handle is consumed so the returned render handle
    /// owns the complete buffer lease for as long as it may be drawn.
    pub fn prepare_render_mesh(
        &self,
        mut resident: GpuResidentField,
    ) -> Result<GpuResidentRenderMesh> {
        let Some(grid) = resident.grid else {
            return Ok(GpuResidentRenderMesh {
                stats: GpuResidentRenderStats {
                    field: resident.stats,
                    extraction_submit_time: Duration::ZERO,
                    triangle_soup: false,
                    surface_cell_capacity: 0,
                    vertex_capacity: 0,
                    index_capacity: 0,
                },
                request: resident.request,
                input_a: resident.input_a,
                input_b: resident.input_b,
                grid: None,
                allocation: None,
            });
        };
        let mut allocation = resident.allocation.take().ok_or_else(|| {
            Error::GpuExecution("resident field has no retained GPU allocation".into())
        })?;
        let scratch = allocation
            .scratch
            .as_mut()
            .expect("resident allocation must retain scratch buffers");
        if !GpuShared::ptr_eq(&scratch.pool, &self.gpu.scratch_pool) {
            return Err(Error::GpuExecution(
                "resident field belongs to a different GPU engine".into(),
            ));
        }
        let emission = self.gpu.emit_render_mesh(scratch, grid)?;
        Ok(GpuResidentRenderMesh {
            stats: GpuResidentRenderStats {
                field: resident.stats,
                extraction_submit_time: emission.submit_time,
                triangle_soup: emission.triangle_soup,
                surface_cell_capacity: emission.surface_cell_capacity,
                vertex_capacity: emission.vertex_capacity,
                index_capacity: emission.index_capacity,
            },
            request: resident.request,
            input_a: resident.input_a,
            input_b: resident.input_b,
            grid: Some(grid),
            allocation: Some(allocation),
        })
    }

    /// Explicitly maps a GPU-emitted render mesh back into a CPU [`Mesh`].
    /// Real-time render loops should keep the handle resident and call
    /// [`GpuResidentRenderMesh::draw`] instead.
    pub async fn readback_render_mesh(&self, mut render: GpuResidentRenderMesh) -> Result<Mesh> {
        if render.grid.is_none() {
            return Ok(Mesh::empty_internal());
        }
        let mut allocation = render.allocation.take().ok_or_else(|| {
            Error::GpuExecution("resident render mesh has no retained GPU allocation".into())
        })?;
        let scratch = allocation
            .scratch
            .as_mut()
            .expect("resident render allocation must retain scratch buffers");
        if !GpuShared::ptr_eq(&scratch.pool, &self.gpu.scratch_pool) {
            return Err(Error::GpuExecution(
                "resident render mesh belongs to a different GPU engine".into(),
            ));
        }
        Ok(self.gpu.readback_render_mesh(scratch).await?.mesh)
    }

    /// Materialize the final GPU-emitted indexed buffers into a validated CPU
    /// mesh. Unlike [`Self::materialize_resident`], this path never transfers
    /// the scalar field and never polygonizes it again on the CPU.
    pub async fn materialize_render_mesh(
        &self,
        mut render: GpuResidentRenderMesh,
    ) -> Result<BooleanResult> {
        let materialize_started = Instant::now();
        let Some(grid) = render.grid else {
            let mesh = Mesh::empty_internal();
            return Ok(BooleanResult {
                stats: ExecutionStats {
                    backend: Backend::Gpu,
                    input_triangles: render.stats.field.input_triangles,
                    output_triangles: 0,
                    field_samples: 0,
                    prepare_time: render.stats.field.prepare_time,
                    field_time: render.stats.field.dispatch_time,
                    gpu_kernel_time: render.stats.field.gpu_kernel_time,
                    gpu_transfer_time: Some(render.stats.field.gpu_overhead_time),
                    gpu_readback: Some(GpuReadbackStats {
                        path: GpuReadbackPath::RenderMesh,
                        duration: Duration::ZERO,
                        active_surface_cells: Some(0),
                        surface_capacity: Some(0),
                        copied_bytes: 0,
                    }),
                    extraction_time: Duration::ZERO,
                    validation_time: Duration::ZERO,
                    total_time: render.stats.field.total_time + materialize_started.elapsed(),
                    cache: render.stats.field.cache,
                },
                diagnostics: BooleanDiagnostics {
                    algorithm: BooleanAlgorithm::Field,
                    input_a: render.input_a,
                    input_b: render.input_b,
                    output: TopologyReport::default(),
                    resolution: render.request.resolution,
                    voxel_size: glam::Vec3::ZERO,
                    approximate: true,
                },
                mesh,
                triangle_provenance: None,
            });
        };
        let mut allocation = render.allocation.take().ok_or_else(|| {
            Error::GpuExecution("resident render mesh has no retained GPU allocation".into())
        })?;
        let scratch = allocation
            .scratch
            .as_mut()
            .expect("resident render allocation must retain scratch buffers");
        if !GpuShared::ptr_eq(&scratch.pool, &self.gpu.scratch_pool) {
            return Err(Error::GpuExecution(
                "resident render mesh belongs to a different GPU engine".into(),
            ));
        }
        let readback = self.gpu.readback_render_mesh(scratch).await?;
        drop(allocation);

        let validation_started = Instant::now();
        let output = self.cpu.topology_report(&readback.mesh);
        let validation_time = validation_started.elapsed();
        let mut cache = render.stats.field.cache;
        let (scratch_bytes, scratch_entries) = self.gpu.scratch_metrics();
        cache.gpu_scratch_resident_bytes = scratch_bytes;
        cache.gpu_scratch_entry_count = scratch_entries;
        let output_triangles = readback.mesh.triangle_count();

        Ok(BooleanResult {
            stats: ExecutionStats {
                backend: Backend::Gpu,
                input_triangles: render.stats.field.input_triangles,
                output_triangles,
                field_samples: render.stats.field.field_samples,
                prepare_time: render.stats.field.prepare_time,
                field_time: render.stats.field.dispatch_time
                    + render.stats.extraction_submit_time
                    + readback.transfer_time,
                gpu_kernel_time: render.stats.field.gpu_kernel_time,
                gpu_transfer_time: Some(
                    render.stats.field.gpu_overhead_time
                        + render.stats.extraction_submit_time
                        + readback.transfer_time,
                ),
                gpu_readback: Some(GpuReadbackStats {
                    path: GpuReadbackPath::RenderMesh,
                    duration: readback.transfer_time,
                    active_surface_cells: Some(readback.info.active_surface_cells),
                    surface_capacity: Some(render.stats.surface_cell_capacity),
                    copied_bytes: readback.copied_bytes,
                }),
                extraction_time: readback.decode_time,
                validation_time,
                total_time: render.stats.field.total_time + materialize_started.elapsed(),
                cache,
            },
            diagnostics: BooleanDiagnostics {
                algorithm: BooleanAlgorithm::Field,
                input_a: render.input_a,
                input_b: render.input_b,
                output,
                resolution: render.request.resolution,
                voxel_size: grid.step,
                approximate: true,
            },
            mesh: readback.mesh,
            triangle_provenance: None,
        })
    }

    /// Waits for this render mesh and reads only its device-written counts.
    /// This is intended for profiling, diagnostics, and capacity checks.
    pub async fn inspect_render_mesh(
        &self,
        render: &GpuResidentRenderMesh,
    ) -> Result<GpuResidentRenderInfo> {
        let Some(allocation) = render.allocation.as_ref() else {
            return Ok(GpuResidentRenderInfo::default());
        };
        let scratch = allocation
            .scratch
            .as_ref()
            .expect("resident render allocation must retain scratch buffers");
        if !GpuShared::ptr_eq(&scratch.pool, &self.gpu.scratch_pool) {
            return Err(Error::GpuExecution(
                "resident render mesh belongs to a different GPU engine".into(),
            ));
        }
        self.gpu.inspect_render_mesh(scratch).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_render_mesh_blocking(&self, render: GpuResidentRenderMesh) -> Result<Mesh> {
        pollster::block_on(self.readback_render_mesh(render))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn materialize_render_mesh_blocking(
        &self,
        render: GpuResidentRenderMesh,
    ) -> Result<BooleanResult> {
        pollster::block_on(self.materialize_render_mesh(render))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn inspect_render_mesh_blocking(
        &self,
        render: &GpuResidentRenderMesh,
    ) -> Result<GpuResidentRenderInfo> {
        pollster::block_on(self.inspect_render_mesh(render))
    }

    fn auto_selects_cpu(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> bool {
        if request.backend != Backend::Auto {
            return false;
        }
        let triangles = a.mesh.triangle_count() + b.mesh.triangle_count();
        let traversal_depth = usize::BITS - triangles.max(1).leading_zeros();
        let samples = u64::from(request.resolution).pow(3);
        samples.saturating_mul(u64::from(traversal_depth)) < self.gpu_crossover_work
    }

    async fn dispatch_resident_gpu(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
        profile: bool,
    ) -> Result<GpuResidentField> {
        if !(8..=512).contains(&request.resolution) {
            return Err(Error::InvalidResolution(request.resolution));
        }
        let total_started = Instant::now();
        let patch_key = GpuMeshPatchKey::new(a, b, request);
        let prepare_started = Instant::now();
        let (prepared_a, hit_a) = self.cpu.prepare(a.mesh);
        let (prepared_b, hit_b) = self.cpu.prepare(b.mesh);
        let topology_a = prepared_a.topology.clone();
        let topology_b = prepared_b.topology.clone();
        if prepared_a.bvh.max_depth >= 62 || prepared_b.bvh.max_depth >= 62 {
            return Err(Error::GpuExecution(
                "BVH depth exceeds the shader traversal stack".into(),
            ));
        }
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let prepare_time = prepare_started.elapsed();
        let input_triangles = a.mesh.triangle_count() + b.mesh.triangle_count();

        let Some(grid) = make_grid(
            &instance_a,
            &instance_b,
            request.operation,
            request.resolution,
        ) else {
            return Ok(GpuResidentField {
                stats: GpuResidentStats {
                    profiled: profile,
                    input_triangles,
                    field_samples: 0,
                    prepare_time,
                    dispatch_time: Duration::ZERO,
                    gpu_kernel_time: None,
                    gpu_overhead_time: Duration::ZERO,
                    total_time: total_started.elapsed(),
                    cache: self.cpu.cache_metrics(hit_a, hit_b),
                },
                request,
                input_a: topology_a,
                input_b: topology_b,
                patch_key,
                grid: None,
                field_region: GridRegion::empty(),
                allocation: None,
            });
        };
        let sample_count = grid.sample_count();
        if sample_count > self.cpu.max_field_samples {
            return Err(Error::GridTooLarge {
                samples: sample_count,
                limit: self.cpu.max_field_samples,
            });
        }

        let mut dispatch = self
            .gpu
            .dispatch(
                &instance_a,
                &instance_b,
                grid,
                request,
                GpuDispatchOptions {
                    readback_field: false,
                    profile,
                    retain_surface_mask: true,
                    readback_consumer: None,
                },
            )
            .await?;
        let mut cache = self.cpu.cache_metrics(hit_a, hit_b);
        dispatch.update_cache_metrics(&mut cache);
        let scratch = dispatch
            .scratch
            .take()
            .expect("completed GPU dispatch must retain its scratch buffers");
        Ok(GpuResidentField {
            stats: GpuResidentStats {
                profiled: profile,
                input_triangles,
                field_samples: sample_count,
                prepare_time,
                dispatch_time: dispatch.wall_time,
                gpu_kernel_time: dispatch.kernel_time,
                gpu_overhead_time: dispatch.transfer_time,
                total_time: total_started.elapsed(),
                cache,
            },
            request,
            input_a: topology_a,
            input_b: topology_b,
            patch_key,
            grid: Some(grid),
            field_region: dispatch.main_region,
            allocation: Some(GpuResidentAllocation {
                scratch: Some(scratch),
            }),
        })
    }

    async fn boolean_gpu(
        &self,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        request: BooleanRequest,
    ) -> Result<BooleanResult> {
        if !(8..=512).contains(&request.resolution) {
            return Err(Error::InvalidResolution(request.resolution));
        }
        let total_started = Instant::now();
        let prepare_started = Instant::now();
        let (prepared_a, hit_a) = self.cpu.prepare(a.mesh);
        let (prepared_b, hit_b) = self.cpu.prepare(b.mesh);
        let topology_a = prepared_a.topology.clone();
        let topology_b = prepared_b.topology.clone();
        if prepared_a.bvh.max_depth >= 62 || prepared_b.bvh.max_depth >= 62 {
            return Err(Error::GpuExecution(
                "BVH depth exceeds the shader traversal stack".into(),
            ));
        }
        let instance_a = PreparedInstance::new(a, &prepared_a)?;
        let instance_b = PreparedInstance::new(b, &prepared_b)?;
        let prepare_time = prepare_started.elapsed();

        let Some(grid) = make_grid(
            &instance_a,
            &instance_b,
            request.operation,
            request.resolution,
        ) else {
            return Ok(self.cpu.empty_result(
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
        if sample_count > self.cpu.max_field_samples {
            return Err(Error::GridTooLarge {
                samples: sample_count,
                limit: self.cpu.max_field_samples,
            });
        }

        let mut mapped_mesh = None;
        let mut mapped_extraction_time = Duration::ZERO;
        let field_execution = if self.gpu.direct_mapped_extraction {
            let mut consumer = |field: &[f32], active_cells: Option<&[u32]>| {
                let extraction_started = Instant::now();
                let mesh = if let Some(active_cells) = active_cells {
                    self.cpu.extract_surface_masked(field, active_cells, grid)?
                } else {
                    self.cpu.extract_surface(field, grid)?
                };
                mapped_extraction_time = extraction_started.elapsed();
                mapped_mesh = Some(mesh);
                Ok(())
            };
            self.gpu
                .evaluate(&instance_a, &instance_b, grid, request, Some(&mut consumer))
                .await?
        } else {
            self.gpu
                .evaluate(&instance_a, &instance_b, grid, request, None)
                .await?
        };

        let (mesh, extraction_time) = if let Some(mesh) = mapped_mesh {
            (mesh, mapped_extraction_time)
        } else {
            let extraction_started = Instant::now();
            let field = field_execution.field.as_deref().ok_or_else(|| {
                Error::GpuExecution("field dispatch completed without readable output".into())
            })?;
            let mesh = if let Some(active_cells) = &field_execution.active_cells {
                self.cpu.extract_surface_masked(field, active_cells, grid)?
            } else {
                self.cpu.extract_surface(field, grid)?
            };
            (mesh, extraction_started.elapsed())
        };

        let validation_started = Instant::now();
        let output = self.cpu.topology_report(&mesh);
        let validation_time = validation_started.elapsed();
        let mut cache = self.cpu.cache_metrics(hit_a, hit_b);
        field_execution.update_cache_metrics(&mut cache);

        Ok(BooleanResult {
            stats: ExecutionStats {
                backend: Backend::Gpu,
                input_triangles: a.mesh.triangle_count() + b.mesh.triangle_count(),
                output_triangles: mesh.triangle_count(),
                field_samples: sample_count,
                prepare_time,
                field_time: field_execution.wall_time,
                gpu_kernel_time: field_execution.kernel_time,
                gpu_transfer_time: Some(field_execution.transfer_time),
                gpu_readback: Some(GpuReadbackStats {
                    path: GpuReadbackPath::FullField,
                    // The immediate path intentionally combines dispatch and
                    // copy in one submission. Timestamped kernel time is
                    // removed, leaving encoding/upload/copy/map/sync overhead.
                    duration: field_execution.transfer_time,
                    active_surface_cells: None,
                    surface_capacity: None,
                    copied_bytes: sample_count * size_of::<f32>()
                        + usize::from(field_execution.active_cells.is_some())
                            * grid.cell_word_count()
                            * size_of::<u32>(),
                }),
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
}

type ReadbackConsumer<'a> = dyn FnMut(&[f32], Option<&[u32]>) -> Result<()> + 'a;
type OwnedReadback = (Option<Vec<f32>>, Option<Vec<u32>>);

struct GpuContextOptions {
    #[cfg(not(target_arch = "wasm32"))]
    shared_device: Option<crate::gpu_share::SharedDevice>,
    cache_capacity_bytes: usize,
    field_cache_capacity_bytes: usize,
    scratch_capacity_bytes: usize,
    difference_region_dispatch: bool,
    difference_region_min_samples: usize,
    surface_cell_mask: bool,
    surface_cell_mask_min_samples: usize,
    compact_surface_readback: bool,
    direct_mapped_extraction: bool,
    preview_fast_path: bool,
    preview_triangle_soup: bool,
    preview_reuse_state_readback: bool,
    bvh_leaf_triangle_packing: bool,
    surface_pair_speculative_emit: bool,
    surface_pair_adaptive_capacity: bool,
    surface_preview_direct_source: bool,
    surface_preview_plan_cache_capacity_bytes: usize,
}

struct GpuDispatchOptions<'a> {
    readback_field: bool,
    profile: bool,
    retain_surface_mask: bool,
    readback_consumer: Option<&'a mut ReadbackConsumer<'a>>,
}

fn consume_mapped_output(
    scratch: &GpuScratchBuffers,
    include_surface_cells: bool,
    consumer: Option<&mut ReadbackConsumer<'_>>,
) -> Result<OwnedReadback> {
    let field_view = scratch
        .readback
        .slice(..)
        .get_mapped_range()
        .map_err(|error| Error::GpuExecution(error.to_string()))?;
    let surface_view = if include_surface_cells {
        Some(
            scratch
                .surface_readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| Error::GpuExecution(error.to_string()))?,
        )
    } else {
        None
    };
    let field = bytemuck::cast_slice::<u8, f32>(&field_view);
    let surface_cells = surface_view
        .as_ref()
        .map(|view| bytemuck::cast_slice::<u8, u32>(view));

    let (owned_field, owned_surface_cells, result) = if field.iter().any(|value| !value.is_finite())
    {
        (
            None,
            None,
            Err(Error::GpuExecution(
                "compute shader produced a non-finite field sample".into(),
            )),
        )
    } else if let Some(consumer) = consumer {
        (None, None, consumer(field, surface_cells))
    } else {
        (
            Some(field.to_vec()),
            surface_cells.map(<[u32]>::to_vec),
            Ok(()),
        )
    };

    drop(surface_view);
    drop(field_view);
    if include_surface_cells {
        scratch.surface_readback.unmap();
    }
    scratch.readback.unmap();
    result?;
    Ok((owned_field, owned_surface_cells))
}

struct GpuRenderPipelines {
    stable: Option<GpuStableRenderPipelines>,
    edge_word_scan: wgpu::ComputePipeline,
    edge_block_scan: wgpu::ComputePipeline,
    vertex_emit: wgpu::ComputePipeline,
    fast_mark_edges: wgpu::ComputePipeline,
    fast_index_remap: wgpu::ComputePipeline,
    triangle_soup_emit: wgpu::ComputePipeline,
    triangle_soup_finalize: wgpu::ComputePipeline,
}

struct RenderMeshReadback {
    mesh: Mesh,
    info: GpuResidentRenderInfo,
    copied_bytes: usize,
    transfer_time: Duration,
    decode_time: Duration,
}

struct GpuStableRenderPipelines {
    cell_word_scan: wgpu::ComputePipeline,
    cell_block_scan: wgpu::ComputePipeline,
    mark_edges: wgpu::ComputePipeline,
    triangle_scan: wgpu::ComputePipeline,
    triangle_block_scan: wgpu::ComputePipeline,
    triangle_emit: wgpu::ComputePipeline,
}

impl GpuRenderPipelines {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        stable_order_supported: bool,
    ) -> Self {
        let pipeline = |label: &'static str, entry_point: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            stable: stable_order_supported.then(|| GpuStableRenderPipelines {
                cell_word_scan: pipeline(
                    "BoolCompute render cell-word prefix pipeline",
                    "scan_cell_word_blocks",
                ),
                cell_block_scan: pipeline(
                    "BoolCompute render cell-block prefix pipeline",
                    "scan_cell_blocks",
                ),
                mark_edges: pipeline(
                    "BoolCompute render edge-mark pipeline",
                    "mark_edges_and_count_triangles",
                ),
                triangle_scan: pipeline(
                    "BoolCompute render triangle prefix pipeline",
                    "scan_triangle_blocks",
                ),
                triangle_block_scan: pipeline(
                    "BoolCompute render triangle-block prefix pipeline",
                    "scan_triangle_block_offsets",
                ),
                triangle_emit: pipeline(
                    "BoolCompute render index emission pipeline",
                    "emit_triangle_indices",
                ),
            }),
            edge_word_scan: pipeline(
                "BoolCompute render edge-word prefix pipeline",
                "scan_edge_word_blocks",
            ),
            edge_block_scan: pipeline(
                "BoolCompute render edge-block prefix pipeline",
                "scan_edge_blocks",
            ),
            vertex_emit: pipeline(
                "BoolCompute render vertex emission pipeline",
                "emit_vertices",
            ),
            fast_mark_edges: pipeline(
                "BoolCompute fast render edge/index emission pipeline",
                "mark_edges_and_emit_triangle_edges",
            ),
            fast_index_remap: pipeline(
                "BoolCompute fast render index-remap pipeline",
                "remap_triangle_edge_ids",
            ),
            triangle_soup_emit: pipeline(
                "BoolCompute preview triangle-soup emission pipeline",
                "emit_triangle_soup",
            ),
            triangle_soup_finalize: pipeline(
                "BoolCompute preview triangle-soup finalize pipeline",
                "finalize_triangle_soup",
            ),
        }
    }
}

struct GpuContext {
    #[cfg(not(target_arch = "wasm32"))]
    waiter: crate::gpu_wait::GpuWaiter,
    owner: GpuShared<()>,
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    full_pipeline: wgpu::ComputePipeline,
    cached_ab_pipeline: wgpu::ComputePipeline,
    cache_a_pipeline: wgpu::ComputePipeline,
    cache_b_pipeline: wgpu::ComputePipeline,
    surface_cells_pipeline: wgpu::ComputePipeline,
    surface_word_scan_pipeline: wgpu::ComputePipeline,
    surface_block_scan_pipeline: wgpu::ComputePipeline,
    surface_record_emit_pipeline: wgpu::ComputePipeline,
    surface_pairs_pipeline: wgpu::ComputePipeline,
    surface_pairs_compact_pipeline: wgpu::ComputePipeline,
    surface_preview_pipeline: wgpu::ComputePipeline,
    render_pipelines: GpuRenderPipelines,
    adapter_info: GpuAdapterInfo,
    timestamp_queries: bool,
    scene_cache: Mutex<GpuSceneCache>,
    surface_render_pool: GpuShared<Mutex<Vec<GpuSurfaceRenderBuffers>>>,
    surface_preview_upload_buffers: Mutex<SurfacePreviewUploadBuffers>,
    field_cache: Mutex<GpuFieldCache>,
    scratch_pool: GpuShared<Mutex<GpuScratchPool>>,
    difference_region_dispatch: bool,
    difference_region_min_samples: usize,
    surface_cell_mask: bool,
    surface_cell_mask_min_samples: usize,
    compact_surface_readback: bool,
    direct_mapped_extraction: bool,
    preview_fast_path: bool,
    preview_triangle_soup: bool,
    preview_triangle_soup_max_samples: usize,
    preview_reuse_state_readback: bool,
    bvh_leaf_triangle_packing: bool,
    surface_pair_speculative_emit: bool,
    surface_pair_adaptive_capacity: bool,
    surface_preview_direct_source: bool,
    surface_preview_plan_cache: Mutex<SurfacePreviewPlanCache>,
    payload_scene: Mutex<Option<PayloadAssemblyScene>>,
}

impl GpuContext {
    async fn new(options: GpuContextOptions) -> Result<Self> {
        let GpuContextOptions {
            #[cfg(not(target_arch = "wasm32"))]
            shared_device,
            cache_capacity_bytes,
            field_cache_capacity_bytes,
            scratch_capacity_bytes,
            difference_region_dispatch,
            difference_region_min_samples,
            surface_cell_mask,
            surface_cell_mask_min_samples,
            compact_surface_readback,
            direct_mapped_extraction,
            preview_fast_path,
            preview_triangle_soup,
            preview_reuse_state_readback,
            bvh_leaf_triangle_packing,
            surface_pair_speculative_emit,
            surface_pair_adaptive_capacity,
            surface_preview_direct_source,
            surface_preview_plan_cache_capacity_bytes,
        } = options;
        // Vulkan first, as `GpuMeshDevice::request`: an all-backends request
        // made while other devices are being created can land on D3D12.
        #[cfg(target_arch = "wasm32")]
        let shared = None;
        #[cfg(not(target_arch = "wasm32"))]
        let shared = match shared_device {
            // SAFETY: `GpuEngineBuilder::shared_device` asks for the same.
            Some(device) => Some(
                unsafe { crate::gpu_share::adapter_of(device) }
                    .await
                    .map_err(|error| Error::GpuInitialization(error.to_string()))?,
            ),
            None => None,
        };
        let (instance, adapter) = match shared {
            Some(found) => found,
            None => crate::gpu_asset::request_instance_adapter(wgpu::Backends::all())
                .await
                .ok_or_else(|| Error::GpuInitialization(crate::gpu_asset::no_adapter().into()))?,
        };
        let raw_info = adapter.get_info();
        let preview_triangle_soup_max_samples = preview_triangle_soup_max_samples(raw_info.backend);
        let timestamp_queries = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut required_features = if timestamp_queries {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        // On the web a renderer shares this device, and what it was not asked
        // for at the start stays off: compressed textures, for example.
        if cfg!(target_arch = "wasm32") {
            required_features |= adapter.features()
                & (wgpu::Features::TEXTURE_COMPRESSION_BC
                    | wgpu::Features::TEXTURE_COMPRESSION_ETC2
                    | wgpu::Features::TEXTURE_COMPRESSION_ASTC
                    | wgpu::Features::FLOAT32_FILTERABLE
                    | wgpu::Features::FLOAT32_BLENDABLE
                    | wgpu::Features::DEPTH32FLOAT_STENCIL8
                    | wgpu::Features::DEPTH_CLIP_CONTROL
                    | wgpu::Features::INDIRECT_FIRST_INSTANCE
                    | wgpu::Features::RG11B10UFLOAT_RENDERABLE
                    | wgpu::Features::BGRA8UNORM_STORAGE
                    | wgpu::Features::SHADER_F16
                    | wgpu::Features::DUAL_SOURCE_BLENDING
                    | wgpu::Features::CLIP_DISTANCES);
        }
        let adapter_limits = adapter.limits();
        let stable_render_supported = adapter_limits.max_storage_buffers_per_shader_stage >= 12;
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("BoolCompute device"),
            required_features,
            required_limits: adapter_limits,
            ..Default::default()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let shared = match shared_device {
            // SAFETY: As above.
            Some(other) => Some(
                unsafe { crate::gpu_share::device_of(other, &adapter, &descriptor) }
                    .await
                    .map_err(|error| Error::GpuInitialization(error.to_string()))?,
            ),
            None => None,
        };
        #[cfg(target_arch = "wasm32")]
        let shared = None;
        let (device, queue) = match shared {
            Some(made) => made,
            None => adapter
                .request_device(&descriptor)
                .await
                .map_err(|error| Error::GpuInitialization(error.to_string()))?,
        };

        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute Boolean field shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/boolean_field.wgsl").into()),
        });
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute resident surface mesh shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/surface_mesh.wgsl").into()),
        });
        let surface_pairs_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute surface BVH-pair shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/surface_pairs.wgsl").into()),
        });
        let surface_pairs_compact_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute compact surface contact-pair shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/surface_pairs_compact.wgsl").into(),
                ),
            });
        let surface_preview_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute Surface preview assembly shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/surface_preview.wgsl").into()),
        });
        let leaf_triangle_constants = [(
            "LEAF_PACKED_TRIANGLES",
            f64::from(u32::from(bvh_leaf_triangle_packing)),
        )];
        let field_compilation_options = || wgpu::PipelineCompilationOptions {
            constants: &leaf_triangle_constants,
            ..Default::default()
        };
        let full_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute full Boolean field pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main_full"),
            compilation_options: field_compilation_options(),
            cache: None,
        });
        let cached_ab_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute cached-AB Boolean field pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main_cached_ab"),
            compilation_options: field_compilation_options(),
            cache: None,
        });
        let cache_a_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute operand-A field cache pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("cache_a"),
            compilation_options: field_compilation_options(),
            cache: None,
        });
        let cache_b_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute local operand-B field cache pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("cache_b_local"),
            compilation_options: field_compilation_options(),
            cache: None,
        });
        let surface_cells_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute surface-cell classifier pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("classify_surface_cells"),
                compilation_options: Default::default(),
                cache: None,
            });
        let surface_word_scan_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute surface-word prefix pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("scan_surface_word_blocks"),
                compilation_options: Default::default(),
                cache: None,
            });
        let surface_block_scan_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute surface-block prefix pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("scan_surface_block_offsets"),
                compilation_options: Default::default(),
                cache: None,
            });
        let surface_record_emit_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute ordered surface-record emission pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("emit_ordered_surface_cell_records"),
                compilation_options: Default::default(),
                cache: None,
            });
        let surface_pairs_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute surface BVH-pair pipeline"),
                layout: None,
                module: &surface_pairs_shader,
                entry_point: Some("main"),
                compilation_options: field_compilation_options(),
                cache: None,
            });
        let surface_pairs_compact_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute compact surface contact-pair pipeline"),
                layout: None,
                module: &surface_pairs_compact_shader,
                entry_point: Some(if cfg!(target_arch = "wasm32") {
                    "main_stack"
                } else {
                    "main_stackless"
                }),
                compilation_options: field_compilation_options(),
                cache: None,
            });
        let surface_preview_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute Surface preview assembly pipeline"),
                layout: None,
                module: &surface_preview_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let render_pipelines =
            GpuRenderPipelines::new(&device, &render_shader, stable_render_supported);
        let surface_preview_upload_buffers = Mutex::new(SurfacePreviewUploadBuffers::new(&device));
        if let Some(error) = validation_scope.pop().await {
            return Err(Error::GpuInitialization(error.to_string()));
        }
        Ok(Self {
            #[cfg(not(target_arch = "wasm32"))]
            waiter: Default::default(),
            owner: GpuShared::new(()),
            instance,
            adapter,
            device,
            queue,
            full_pipeline,
            cached_ab_pipeline,
            cache_a_pipeline,
            cache_b_pipeline,
            surface_cells_pipeline,
            surface_word_scan_pipeline,
            surface_block_scan_pipeline,
            surface_record_emit_pipeline,
            surface_pairs_pipeline,
            surface_pairs_compact_pipeline,
            surface_preview_pipeline,
            render_pipelines,
            adapter_info: GpuAdapterInfo {
                name: raw_info.name,
                backend: format!("{:?}", raw_info.backend),
                device_type: format!("{:?}", raw_info.device_type),
                driver: raw_info.driver,
                driver_info: raw_info.driver_info,
                vendor: raw_info.vendor,
                device: raw_info.device,
                timestamp_queries,
            },
            timestamp_queries,
            scene_cache: Mutex::new(GpuSceneCache::new(cache_capacity_bytes)),
            surface_render_pool: GpuShared::new(Mutex::new(Vec::new())),
            surface_preview_upload_buffers,
            field_cache: Mutex::new(GpuFieldCache::new(field_cache_capacity_bytes)),
            scratch_pool: GpuShared::new(Mutex::new(GpuScratchPool::new(scratch_capacity_bytes))),
            difference_region_dispatch,
            difference_region_min_samples,
            surface_cell_mask,
            surface_cell_mask_min_samples,
            compact_surface_readback,
            direct_mapped_extraction,
            preview_fast_path: preview_fast_path || !stable_render_supported,
            preview_triangle_soup,
            preview_triangle_soup_max_samples,
            preview_reuse_state_readback,
            bvh_leaf_triangle_packing,
            surface_pair_speculative_emit,
            surface_pair_adaptive_capacity,
            surface_preview_direct_source,
            surface_preview_plan_cache: Mutex::new(SurfacePreviewPlanCache::new(
                surface_preview_plan_cache_capacity_bytes,
            )),
            payload_scene: Mutex::new(None),
        })
    }

    /// Source geometry for drawing a payload plan: both operands' vertices
    /// and triangles in source order (no BVH). A's part stays on the device
    /// across calls (a body that tools keep cutting is uploaded once); only
    /// B's part is written, and only when B changes. Returns whether A's
    /// part was already resident.
    fn payload_assembly_scene(
        &self,
        slot: &mut Option<PayloadAssemblyScene>,
        a: &Mesh,
        b: &Mesh,
    ) -> Result<bool> {
        let (a_vertices, a_triangles) = (a.vertex_count() as u64, a.triangle_count() as u64);
        let (b_vertices, b_triangles) = (b.vertex_count() as u64, b.triangle_count() as u64);
        let row = size_of::<[u32; 4]>() as u64;
        let limits = self.device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if (a_vertices + b_vertices) * row > limit || (a_triangles + b_triangles) * row > limit {
            return Err(Error::GpuExecution(format!(
                "Surface payload source exceeds the adapter binding limit of {limit} bytes"
            )));
        }
        let a_key = a.fingerprint();
        let fits = slot.as_ref().is_some_and(|scene| {
            scene.a == a_key
                && scene.vertex_capacity >= a_vertices + b_vertices
                && scene.triangle_capacity >= a_triangles + b_triangles
        });
        if !fits {
            // Room for B to grow, within the binding limit.
            let vertex_capacity = (a_vertices + (b_vertices * 2).max(4_096)).min(limit / row);
            let triangle_capacity = (a_triangles + (b_triangles * 2).max(8_192)).min(limit / row);
            let buffer = |label: &'static str, rows: u64| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: rows * row,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            let vertices = buffer("BoolCompute payload source vertices", vertex_capacity);
            let triangles = buffer("BoolCompute payload source triangles", triangle_capacity);
            let mapping = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("BoolCompute payload source mapping"),
                    contents: bytemuck::cast_slice(&[0_u32]),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let packed_vertices: Vec<[f32; 4]> =
                a.vertices().iter().map(|v| [v[0], v[1], v[2], 0.0]).collect();
            let packed_triangles: Vec<[u32; 4]> = a
                .triangles()
                .iter()
                .enumerate()
                .map(|(index, t)| [t[0], t[1], t[2], index as u32])
                .collect();
            if !packed_vertices.is_empty() {
                self.queue
                    .write_buffer(&vertices, 0, bytemuck::cast_slice(&packed_vertices));
            }
            if !packed_triangles.is_empty() {
                self.queue
                    .write_buffer(&triangles, 0, bytemuck::cast_slice(&packed_triangles));
            }
            *slot = Some(PayloadAssemblyScene {
                a: a_key,
                a_vertices,
                a_triangles,
                vertex_capacity,
                triangle_capacity,
                vertices,
                triangles,
                mapping,
                b: None,
                b_vertices: 0,
                b_triangles: 0,
            });
        }
        let scene = slot.as_mut().expect("payload scene was just made");
        let b_key = b.fingerprint();
        if scene.b != Some(b_key) {
            let offset = scene.a_vertices as u32;
            let packed_vertices: Vec<[f32; 4]> =
                b.vertices().iter().map(|v| [v[0], v[1], v[2], 0.0]).collect();
            let packed_triangles: Vec<[u32; 4]> = b
                .triangles()
                .iter()
                .enumerate()
                .map(|(index, t)| [t[0] + offset, t[1] + offset, t[2] + offset, index as u32])
                .collect();
            if !packed_vertices.is_empty() {
                self.queue.write_buffer(
                    &scene.vertices,
                    scene.a_vertices * row,
                    bytemuck::cast_slice(&packed_vertices),
                );
            }
            if !packed_triangles.is_empty() {
                self.queue.write_buffer(
                    &scene.triangles,
                    scene.a_triangles * row,
                    bytemuck::cast_slice(&packed_triangles),
                );
            }
            scene.b = Some(b_key);
            scene.b_vertices = b_vertices;
            scene.b_triangles = b_triangles;
        }
        Ok(fits)
    }

    fn uses_surface_cell_mask(&self, grid: GridSpec) -> bool {
        self.surface_cell_mask && grid.sample_count() >= self.surface_cell_mask_min_samples
    }

    fn uses_compact_surface_readback(&self, _grid: GridSpec) -> bool {
        self.compact_surface_readback
    }

    fn clear_cache(&self) {
        self.scene_cache.lock().clear();
        self.surface_preview_plan_cache.lock().clear();
        self.surface_render_pool.lock().clear();
        *self.surface_preview_upload_buffers.lock() =
            SurfacePreviewUploadBuffers::new(&self.device);
        self.field_cache.lock().clear();
        self.scratch_pool.lock().clear();
    }

    fn clear_surface_result_cache(&self) {
        self.surface_preview_plan_cache.lock().clear();
    }

    fn scratch_metrics(&self) -> (usize, usize) {
        let pool = self.scratch_pool.lock();
        (pool.resident_bytes(), pool.entry_count())
    }

    /// Waits for a submission without blocking the thread.
    #[cfg(not(target_arch = "wasm32"))]
    async fn finish(&self, submission: wgpu::SubmissionIndex) -> Result<()> {
        self.waiter
            .wait::<false>(&self.device, &self.queue, submission, || false)
            .await
            .map_err(|error| Error::GpuExecution(error.to_string()))
    }

    fn finish_input_preparation(&self) -> Result<()> {
        // BufferInit uploads are queued lazily. Submit them at the import
        // boundary so the first Boolean cannot inherit an arbitrary portion
        // of scene-upload latency. Native benchmarks wait for a real residency
        // fence; browsers naturally yield back to the Worker event loop after
        // registration and observe the submitted upload before compute.
        let submission = self.queue.submit(std::iter::empty());
        #[cfg(not(target_arch = "wasm32"))]
        crate::gpu_wait::wait_blocking(&self.device, submission)
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        Ok(())
    }

    /// [`Self::finish_input_preparation`] without blocking the thread.
    async fn finish_input_preparation_async(&self) -> Result<()> {
        let submission = self.queue.submit(std::iter::empty());
        #[cfg(not(target_arch = "wasm32"))]
        return self.finish(submission).await;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = submission;
            let (sender, done) = futures_channel::oneshot::channel();
            self.queue.on_submitted_work_done(move || {
                let _ = sender.send(());
            });
            done.await
                .map_err(|_| Error::GpuExecution("submitted work callback dropped".into()))
        }
    }

    fn scene_metrics(&self) -> (usize, usize) {
        let cache = self.scene_cache.lock();
        let surface_pair_scratch_bytes = cache
            .entries
            .values()
            .filter_map(|entry| {
                entry
                    .scene
                    .surface_compact_pair_scratch
                    .lock()
                    .as_ref()
                    .map(SurfaceCompactPairScratch::byte_size)
            })
            .sum::<usize>();
        (
            cache.resident_bytes + surface_pair_scratch_bytes,
            cache.entries.len(),
        )
    }

    fn surface_preview_plan_metrics(&self) -> (usize, usize) {
        self.surface_preview_plan_cache.lock().metrics()
    }

    fn surface_render_buffers(
        &self,
        vertex_count: usize,
        index_count: usize,
        with_provenance: bool,
    ) -> GpuSurfaceRenderLease {
        let triangle_count = index_count / 3;
        let mut pool = self.surface_render_pool.lock();
        let reusable = pool
            .iter()
            .enumerate()
            .filter(|(_, buffers)| {
                buffers.vertex_capacity >= vertex_count
                    && buffers.index_capacity >= index_count
                    && buffers.triangle_capacity >= triangle_count
                    && (!with_provenance || buffers.provenance.is_some())
            })
            .min_by_key(|(_, buffers)| buffers.vertex_capacity + buffers.index_capacity)
            .map(|(index, _)| index);
        let buffers = reusable
            .map(|index| pool.swap_remove(index))
            .unwrap_or_else(|| GpuSurfaceRenderBuffers {
                vertices: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute pooled resident Surface vertices"),
                    size: (vertex_count * size_of::<[f32; 4]>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX
                        | wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                indices: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute pooled resident Surface indices"),
                    size: (index_count * size_of::<u32>()) as u64,
                    usage: wgpu::BufferUsages::INDEX
                        | wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                provenance: with_provenance.then(|| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("BoolCompute pooled resident Surface provenance"),
                        size: (triangle_count * size_of::<[u32; 4]>()) as u64,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                }),
                indirect: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute pooled resident Surface indirect draw"),
                    size: size_of::<[u32; 5]>() as u64,
                    usage: wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                vertex_capacity: vertex_count,
                index_capacity: index_count,
                triangle_capacity: triangle_count,
            });
        drop(pool);
        GpuSurfaceRenderLease {
            buffers: Some(buffers),
            pool: GpuShared::clone(&self.surface_render_pool),
        }
    }

    fn assemble_surface_preview(
        &self,
        scene: &ResidentScene,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        plan: &SurfacePreviewPlan,
    ) -> Result<(GpuSurfaceRenderLease, Duration, usize, GpuSurfaceDrawRanges)> {
        scene.trace_surface_plan_churn(plan);
        self.assemble_surface_preview_from(
            SurfaceAssemblySource {
                vertices: &scene.vertices,
                triangles: &scene.triangles,
                source_triangle_mapping: &scene.source_triangle_mapping,
                leaf_triangle_packing: scene.leaf_triangle_packing,
            },
            a,
            b,
            plan,
        )
    }

    fn assemble_surface_preview_from(
        &self,
        scene: SurfaceAssemblySource<'_>,
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        plan: &SurfacePreviewPlan,
    ) -> Result<(GpuSurfaceRenderLease, Duration, usize, GpuSurfaceDrawRanges)> {
        let started = Instant::now();
        let mut trace_started = crate::surface::surface_trace_enabled().then(Instant::now);
        let direct_source = self.surface_preview_direct_source;
        let triangle_offset_b = u32::try_from(a.mesh.triangle_count())
            .map_err(|_| Error::InvalidOutput("Surface preview exceeds u32 triangles".into()))?;
        let source_vertex_count = a
            .mesh
            .vertex_count()
            .checked_add(b.mesh.vertex_count())
            .ok_or_else(|| Error::InvalidOutput("Surface preview vertex count overflow".into()))?;
        let source_triangle_count = a
            .mesh
            .triangle_count()
            .checked_add(b.mesh.triangle_count())
            .ok_or_else(|| {
                Error::InvalidOutput("Surface preview triangle count overflow".into())
            })?;
        let (selected_storage, source_mapping, selected_vertex_count, selected_triangle_count) =
            if direct_source {
                if plan.packed_selection_words.is_empty() {
                    let (words, prefix, selected_triangle_count) =
                        crate::surface::packed_preview_selection(&plan.keep_a, &plan.keep_b);
                    (
                        Cow::Owned(nonempty_u32_storage(words)),
                        Cow::Owned(nonempty_u32_storage(prefix)),
                        source_vertex_count,
                        selected_triangle_count,
                    )
                } else {
                    let selected_triangle_count = plan
                        .triangle_count
                        .saturating_sub(plan.patch_triangles.len());
                    (
                        Cow::Borrowed(plan.packed_selection_words.as_slice()),
                        Cow::Borrowed(plan.packed_selection_prefix.as_slice()),
                        source_vertex_count,
                        selected_triangle_count,
                    )
                }
            } else {
                let mut selected_triangles = Vec::with_capacity(
                    plan.triangle_count
                        .saturating_sub(plan.patch_triangles.len()),
                );
                selected_triangles.extend(
                    plan.keep_a
                        .iter()
                        .enumerate()
                        .filter_map(|(triangle, &keep)| keep.then_some(triangle as u32)),
                );
                selected_triangles.extend(
                    plan.keep_b
                        .iter()
                        .enumerate()
                        .filter(|&(_, &keep)| keep)
                        .map(|(triangle, _)| {
                            triangle_offset_b
                                .checked_add(triangle as u32)
                                .expect("validated Surface triangle count")
                        }),
                );
                let vertex_offset_b = a.mesh.vertex_count() as u32;
                let mut referenced = vec![false; source_vertex_count];
                for &triangle in &selected_triangles {
                    let indices = if triangle < triangle_offset_b {
                        a.mesh.triangles()[triangle as usize]
                    } else {
                        b.mesh.triangles()[(triangle - triangle_offset_b) as usize]
                            .map(|index| index + vertex_offset_b)
                    };
                    for index in indices {
                        referenced[index as usize] = true;
                    }
                }
                for triangle in &plan.patch_triangles {
                    for &index in triangle {
                        if (index as usize) < source_vertex_count {
                            referenced[index as usize] = true;
                        }
                    }
                }
                let mut source_vertex_remap = vec![u32::MAX; source_vertex_count];
                let mut selected_vertex_count = 0_usize;
                for (source, &keep) in referenced.iter().enumerate() {
                    if keep {
                        source_vertex_remap[source] = u32::try_from(selected_vertex_count)
                            .map_err(|_| {
                                Error::InvalidOutput("Surface preview exceeds u32 vertices".into())
                            })?;
                        selected_vertex_count += 1;
                    }
                }
                let selected_triangle_count = selected_triangles.len();
                (
                    Cow::Owned(nonempty_u32_storage(selected_triangles)),
                    Cow::Owned(nonempty_u32_storage(source_vertex_remap)),
                    selected_vertex_count,
                    selected_triangle_count,
                )
            };
        if let Some(stage) = trace_started.as_mut() {
            eprintln!(
                "Surface trace: GPU preview pack source selection {:.3} ms",
                stage.elapsed().as_secs_f64() * 1_000.0,
            );
            *stage = Instant::now();
        }
        if selected_triangle_count + plan.patch_triangles.len() != plan.triangle_count {
            return Err(Error::InvalidOutput(
                "Surface preview plan triangle count is inconsistent".into(),
            ));
        }
        let vertex_count = selected_vertex_count
            .checked_add(plan.patch_vertices.len())
            .ok_or_else(|| Error::InvalidOutput("Surface preview vertex count overflow".into()))?;
        let index_count = plan
            .triangle_count
            .checked_mul(3)
            .ok_or_else(|| Error::InvalidOutput("Surface preview index count overflow".into()))?;
        let lease = self.surface_render_buffers(vertex_count, index_count, false);
        let render = lease.buffers.as_ref().expect("Surface buffer lease");

        let params = GpuSurfacePreviewParams::new(
            a,
            b,
            selected_vertex_count,
            selected_triangle_count,
            plan,
            direct_source,
            scene.leaf_triangle_packing,
        )?;
        let patch_vertices = if plan.patch_vertices.is_empty() {
            vec![[0.0_f32; 4]]
        } else {
            plan.patch_vertices
                .iter()
                .map(|vertex| [vertex[0], vertex[1], vertex[2], 1.0])
                .collect()
        };
        let patch_a = plan
            .patch_provenance
            .iter()
            .filter(|source| source.operand == BooleanOperand::A)
            .count();
        let patch_b = plan.patch_triangles.len().saturating_sub(patch_a);
        let draw_ranges =
            GpuSurfaceDrawRanges::from_counts(plan.kept_a, plan.kept_b, patch_a, patch_b)?;
        let patch_triangles = if plan.patch_triangles.is_empty() {
            vec![[0_u32; 4]]
        } else {
            [BooleanOperand::A, BooleanOperand::B]
                .into_iter()
                .flat_map(|operand| {
                    plan.patch_triangles
                        .iter()
                        .zip(&plan.patch_provenance)
                        .filter(move |(_, provenance)| provenance.operand == operand)
                })
                .map(|(triangle, provenance)| {
                    [
                        triangle[0],
                        triangle[1],
                        triangle[2],
                        u32::from(provenance.operand == BooleanOperand::B),
                    ]
                })
                .collect()
        };
        if let Some(stage) = trace_started.as_mut() {
            eprintln!(
                "Surface trace: GPU preview pack patch payload {:.3} ms",
                stage.elapsed().as_secs_f64() * 1_000.0,
            );
            *stage = Instant::now();
        }
        let mut upload = self.surface_preview_upload_buffers.lock();
        upload
            .params
            .write(&self.device, &self.queue, bytemuck::bytes_of(&params));
        upload.selected.write(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(&selected_storage),
        );
        upload.source_mapping.write(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(&source_mapping),
        );
        upload.patch_vertices.write(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(&patch_vertices),
        );
        upload.patch_triangles.write(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(&patch_triangles),
        );
        if let Some(stage) = trace_started.as_mut() {
            eprintln!(
                "Surface trace: GPU preview create upload buffers {:.3} ms",
                stage.elapsed().as_secs_f64() * 1_000.0,
            );
            *stage = Instant::now();
        }
        let layout = self.surface_preview_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute Surface preview assembly bind group"),
            layout: &layout,
            entries: &[
                binding(0, &upload.params.buffer),
                scene.vertices.binding(1),
                scene.triangles.binding(2),
                binding(3, &upload.selected.buffer),
                binding(4, &upload.source_mapping.buffer),
                binding(5, &upload.patch_vertices.buffer),
                binding(6, &upload.patch_triangles.buffer),
                scene.source_triangle_mapping.binding(7),
                binding(8, &render.vertices),
                binding(9, &render.indices),
            ],
        });
        self.queue.write_buffer(
            &render.indirect,
            0,
            bytemuck::cast_slice(&[index_count as u32, 1_u32, 0_u32, 0_u32, 0_u32]),
        );
        if let Some(stage) = trace_started.as_mut() {
            eprintln!(
                "Surface trace: GPU preview bind and indirect update {:.3} ms",
                stage.elapsed().as_secs_f64() * 1_000.0,
            );
            *stage = Instant::now();
        }
        let work_items = source_vertex_count
            .saturating_add(plan.patch_vertices.len())
            .max(if direct_source {
                source_triangle_count
            } else {
                selected_triangle_count
            })
            .max(plan.patch_triangles.len());
        let work_items = u32::try_from(work_items)
            .map_err(|_| Error::InvalidOutput("Surface preview dispatch exceeds u32".into()))?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute Surface preview assembly commands"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute Surface preview assembly"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_preview_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(work_items.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        if let Some(stage) = trace_started {
            eprintln!(
                "Surface trace: GPU preview encode and submit {:.3} ms",
                stage.elapsed().as_secs_f64() * 1_000.0,
            );
        }
        Ok((lease, started.elapsed(), vertex_count, draw_ranges))
    }

    fn cache_dispatch_chunks(
        &self,
        pipeline: &wgpu::ComputePipeline,
        label: &'static str,
        params: GpuParams,
        scene: &ResidentScene,
        output: &wgpu::Buffer,
        completion: &wgpu::Buffer,
    ) -> Vec<CacheDispatchChunk> {
        let layout = pipeline.get_bind_group_layout(0);
        cache_dispatch_ranges(params.sample_count())
            .into_iter()
            .map(|(base, count)| {
                let chunk_params = params.with_dispatch_base(base);
                let params_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(label),
                            contents: bytemuck::bytes_of(&chunk_params),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &layout,
                    entries: &[
                        binding(0, &params_buffer),
                        scene.vertices.binding(1),
                        scene.triangles.binding(2),
                        scene.nodes.binding(3),
                        scene.triangle_order.binding(4),
                        binding(5, output),
                        binding(8, completion),
                    ],
                });
                CacheDispatchChunk {
                    _params: params_buffer,
                    bind_group,
                    workgroups: count.div_ceil(WORKGROUP_SIZE),
                }
            })
            .collect()
    }

    async fn readback_output(
        &self,
        scratch: &GpuScratchBuffers,
        classify_surface_cells: bool,
        readback_consumer: Option<&mut ReadbackConsumer<'_>>,
    ) -> Result<(Option<Vec<f32>>, Option<Vec<u32>>, Duration)> {
        let started = Instant::now();
        let direct_mapped = readback_consumer.is_some();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute deferred field readback"),
            });
        if classify_surface_cells {
            let layout = self.surface_cells_pipeline.get_bind_group_layout(0);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute deferred surface-cell classifier bind group"),
                layout: &layout,
                entries: &[
                    binding(0, &scratch.params),
                    binding(5, &scratch.output),
                    binding(9, &scratch.surface_cells),
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute deferred surface-cell classifier pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_cells_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let word_count = scratch.surface_bytes as u32 / size_of::<u32>() as u32;
            pass.dispatch_workgroups(word_count.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &scratch.output,
            0,
            &scratch.readback,
            0,
            scratch.output_bytes,
        );
        if classify_surface_cells {
            encoder.copy_buffer_to_buffer(
                &scratch.surface_cells,
                0,
                &scratch.surface_readback,
                0,
                scratch.surface_bytes,
            );
        }
        let submission = self.queue.submit([encoder.finish()]);
        let output_slice = scratch.readback.slice(..);
        let surface_slice = scratch.surface_readback.slice(..);
        let (output_sender, output_receiver) = oneshot::channel();
        output_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = output_sender.send(result);
        });
        let surface_receiver = classify_surface_cells.then(|| {
            let (surface_sender, surface_receiver) = oneshot::channel();
            surface_slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = surface_sender.send(result);
            });
            surface_receiver
        });

        let pending = crate::gpu_pending_map::PendingMap::new(&scratch.readback);
        #[cfg(not(target_arch = "wasm32"))]
        self.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;

        output_receiver
            .await
            .map_err(|_| Error::GpuExecution("deferred readback callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        if let Some(receiver) = surface_receiver {
            receiver
                .await
                .map_err(|_| {
                    Error::GpuExecution("deferred surface-mask callback was dropped".into())
                })?
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
        }
        pending.settled();
        let mapped_ready_time = started.elapsed();
        let (field, active_cells) =
            consume_mapped_output(scratch, classify_surface_cells, readback_consumer)?;
        let readback_time = if direct_mapped {
            mapped_ready_time
        } else {
            started.elapsed()
        };
        Ok((field, active_cells, readback_time))
    }

    async fn readback_field_region(
        &self,
        scratch: &GpuScratchBuffers,
        grid: GridSpec,
        region: GridRegion,
        readback: &mut Option<wgpu::Buffer>,
        readback_capacity: &mut u64,
    ) -> Result<(Vec<f32>, Vec<u32>, Duration)> {
        let started = Instant::now();
        if region.sample_count() == 0 {
            return Ok((Vec::new(), Vec::new(), Duration::ZERO));
        }
        for axis in 0..3 {
            if region.origin[axis].saturating_add(region.dimensions[axis]) > grid.dimensions[axis] {
                return Err(Error::GpuExecution(
                    "incremental field region exceeds its resident grid".to_owned(),
                ));
            }
        }
        let copied_bytes = (region.sample_count() * size_of::<f32>()) as u64;
        if readback.is_none() || *readback_capacity < copied_bytes {
            *readback = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute incremental field readback"),
                size: copied_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            *readback_capacity = copied_bytes;
        }
        let readback = readback
            .as_ref()
            .expect("incremental readback buffer was initialized");
        let [width, height, _] = grid.dimensions.map(u64::from);
        let [x, y, z] = region.origin.map(u64::from);
        let [region_width, region_height, region_depth] = region.dimensions.map(u64::from);
        let scalar_bytes = size_of::<f32>() as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute incremental field-copy commands"),
            });
        let expected_surface_bytes = (grid.cell_word_count() * size_of::<u32>()) as u64;
        if scratch.surface_bytes != expected_surface_bytes {
            return Err(Error::GpuExecution(format!(
                "incremental surface mask has {} bytes, expected {expected_surface_bytes}",
                scratch.surface_bytes
            )));
        }
        let classifier_layout = self.surface_cells_pipeline.get_bind_group_layout(0);
        let classifier_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute incremental surface classifier bind group"),
            layout: &classifier_layout,
            entries: &[
                binding(0, &scratch.params),
                binding(5, &scratch.output),
                binding(9, &scratch.surface_cells),
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute incremental surface classifier pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_cells_pipeline);
            pass.set_bind_group(0, &classifier_bind_group, &[]);
            pass.dispatch_workgroups(
                (grid.cell_word_count() as u32).div_ceil(WORKGROUP_SIZE),
                1,
                1,
            );
        }
        let mut destination_offset = 0;
        if x == 0 && region_width == width && y == 0 && region_height == height {
            let source_offset = z * width * height * scalar_bytes;
            encoder.copy_buffer_to_buffer(
                &scratch.output,
                source_offset,
                readback,
                0,
                copied_bytes,
            );
        } else if x == 0 && region_width == width {
            let slice_bytes = region_width * region_height * scalar_bytes;
            for layer in z..z + region_depth {
                let source_offset = (layer * width * height + y * width) * scalar_bytes;
                encoder.copy_buffer_to_buffer(
                    &scratch.output,
                    source_offset,
                    readback,
                    destination_offset,
                    slice_bytes,
                );
                destination_offset += slice_bytes;
            }
        } else {
            let row_bytes = region_width * scalar_bytes;
            for layer in z..z + region_depth {
                for row in y..y + region_height {
                    let source_offset = (layer * width * height + row * width + x) * scalar_bytes;
                    encoder.copy_buffer_to_buffer(
                        &scratch.output,
                        source_offset,
                        readback,
                        destination_offset,
                        row_bytes,
                    );
                    destination_offset += row_bytes;
                }
            }
        }
        encoder.copy_buffer_to_buffer(
            &scratch.surface_cells,
            0,
            &scratch.surface_readback,
            0,
            expected_surface_bytes,
        );
        let submission = self.queue.submit([encoder.finish()]);
        let readback_slice = readback.slice(..copied_bytes);
        let (sender, receiver) = oneshot::channel();
        readback_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let surface_slice = scratch.surface_readback.slice(..expected_surface_bytes);
        let (surface_sender, surface_receiver) = oneshot::channel();
        surface_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = surface_sender.send(result);
        });

        let pending = crate::gpu_pending_map::PendingMap::new(readback);
        let pending1 = crate::gpu_pending_map::PendingMap::new(&scratch.surface_readback);
        #[cfg(not(target_arch = "wasm32"))]
        self.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;

        receiver
            .await
            .map_err(|_| Error::GpuExecution("incremental readback callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        surface_receiver
            .await
            .map_err(|_| {
                Error::GpuExecution("incremental surface-mask callback was dropped".into())
            })?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        pending.settled();
        pending1.settled();
        let view = readback_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let values = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
        drop(view);
        readback.unmap();
        let surface_view = surface_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let active_mask = bytemuck::cast_slice::<u8, u32>(&surface_view).to_vec();
        drop(surface_view);
        scratch.surface_readback.unmap();
        Ok((values, active_mask, started.elapsed()))
    }

    fn surface_emission_capacity(&self, grid: GridSpec) -> Option<usize> {
        let [width, height, depth] = grid.dimensions.map(u64::from);
        let [cell_width, cell_height, cell_depth] = [width - 1, height - 1, depth - 1];
        let cell_count = cell_width
            .saturating_mul(cell_height)
            .saturating_mul(cell_depth);
        if cell_count == 0 || cell_count > u64::from(u32::MAX) {
            return None;
        }
        let boundary_estimate = cell_width
            .saturating_mul(cell_height)
            .saturating_add(cell_width.saturating_mul(cell_depth))
            .saturating_add(cell_height.saturating_mul(cell_depth))
            .saturating_mul(SURFACE_EMISSION_BOUNDARY_MULTIPLIER as u64);
        let state_bytes = size_of::<[u32; SURFACE_EMISSION_STATE_WORDS]>() as u64;
        let record_bytes = size_of::<GpuSurfaceCellRecord>() as u64;
        let full_field_budget =
            (grid.sample_count() as u64).saturating_mul(size_of::<f32>() as u64);
        let limits = self.device.limits();
        let storage_limit = limits.max_storage_buffer_binding_size;
        let buffer_limit = limits.max_buffer_size;
        let budget_capacity = full_field_budget.saturating_sub(state_bytes) / record_bytes;
        let buffer_capacity = buffer_limit.saturating_sub(state_bytes) / record_bytes;
        let capacity = cell_count
            .min(boundary_estimate)
            .min(budget_capacity)
            .min(buffer_capacity)
            .min(storage_limit / record_bytes)
            .min(u64::from(u32::MAX));
        usize::try_from(capacity)
            .ok()
            .filter(|capacity| *capacity > 0)
    }

    fn render_layout(&self, grid: GridSpec, triangle_soup: bool) -> Result<GpuRenderLayout> {
        let [width, height, depth] = grid.dimensions.map(u64::from);
        let cell_count = (width - 1)
            .saturating_mul(height - 1)
            .saturating_mul(depth - 1);
        let boundary_capacity = (width - 1)
            .saturating_mul(height - 1)
            .saturating_add((width - 1).saturating_mul(depth - 1))
            .saturating_add((height - 1).saturating_mul(depth - 1))
            .saturating_mul(RENDER_SURFACE_CELL_BOUNDARY_MULTIPLIER);
        let limits = self.device.limits();
        let binding_limit = limits.max_storage_buffer_binding_size;
        let buffer_limit = limits.max_buffer_size;
        let capacity_limit = binding_limit.min(buffer_limit);
        let surface_cell_capacity = cell_count
            .min(boundary_capacity)
            .min(capacity_limit / (RENDER_VERTICES_PER_SURFACE_CELL * size_of::<[f32; 4]>()) as u64)
            .min(capacity_limit / (RENDER_INDICES_PER_SURFACE_CELL * size_of::<u32>()) as u64)
            .min(u64::from(u32::MAX));
        let surface_cell_capacity = usize::try_from(surface_cell_capacity)
            .ok()
            .filter(|capacity| *capacity > 0)
            .ok_or_else(|| {
                Error::GpuExecution("grid cannot be represented by resident render buffers".into())
            })?;
        let edge_count = (width - 1)
            .saturating_mul(height)
            .saturating_mul(depth)
            .saturating_add(width.saturating_mul(height - 1).saturating_mul(depth))
            .saturating_add(width.saturating_mul(height).saturating_mul(depth - 1))
            .saturating_add((width - 1).saturating_mul(height - 1).saturating_mul(depth))
            .saturating_add((width - 1).saturating_mul(height).saturating_mul(depth - 1))
            .saturating_add(width.saturating_mul(height - 1).saturating_mul(depth - 1))
            .saturating_add(
                (width - 1)
                    .saturating_mul(height - 1)
                    .saturating_mul(depth - 1),
            );
        if edge_count == 0 || edge_count > u64::from(u32::MAX) {
            return Err(Error::GpuExecution(
                "resident render edge universe exceeds u32::MAX".into(),
            ));
        }
        let edge_count = edge_count as usize;
        let vertices_per_cell = if triangle_soup {
            RENDER_INDICES_PER_SURFACE_CELL
        } else {
            RENDER_VERTICES_PER_SURFACE_CELL
        };
        let vertex_capacity = surface_cell_capacity
            .checked_mul(vertices_per_cell)
            .filter(|capacity| *capacity <= u32::MAX as usize)
            .ok_or_else(|| Error::GpuExecution("render vertex capacity overflowed".into()))?;
        let index_capacity = surface_cell_capacity
            .checked_mul(RENDER_INDICES_PER_SURFACE_CELL)
            .filter(|capacity| *capacity <= u32::MAX as usize)
            .ok_or_else(|| Error::GpuExecution("render index capacity overflowed".into()))?;
        let cell_word_count = grid.cell_word_count();
        let edge_word_count = edge_count.div_ceil(u32::BITS as usize);
        let layout = GpuRenderLayout {
            triangle_soup,
            surface_cell_capacity,
            vertex_capacity,
            index_capacity,
            cell_word_count,
            cell_block_count: cell_word_count.div_ceil(WORKGROUP_SIZE as usize),
            edge_count,
            edge_word_count,
            edge_block_count: edge_word_count.div_ceil(WORKGROUP_SIZE as usize),
            triangle_block_count: surface_cell_capacity.div_ceil(WORKGROUP_SIZE as usize),
        };
        let storage_limit = binding_limit;
        for (label, bytes) in [
            (
                "cell word offsets",
                layout.cell_word_count * size_of::<u32>(),
            ),
            ("edge words", layout.edge_word_count * size_of::<u32>()),
            (
                "edge word offsets",
                layout.edge_word_count * size_of::<u32>(),
            ),
            (
                "triangle counts",
                layout.surface_cell_capacity * size_of::<u32>(),
            ),
            (
                "triangle offsets",
                layout.surface_cell_capacity * size_of::<u32>(),
            ),
            (
                "render vertices",
                layout.vertex_capacity * size_of::<[f32; 4]>(),
            ),
            ("render indices", layout.index_capacity * size_of::<u32>()),
        ] {
            if bytes as u64 > storage_limit {
                return Err(Error::GpuExecution(format!(
                    "resident {label} require {bytes} bytes, adapter binding limit is {storage_limit}"
                )));
            }
        }
        Ok(layout)
    }

    fn emit_render_mesh(
        &self,
        scratch: &mut GpuScratchLease,
        grid: GridSpec,
    ) -> Result<RenderEmissionSubmission> {
        let started = Instant::now();
        let triangle_soup = self.preview_triangle_soup
            && grid.sample_count() <= self.preview_triangle_soup_max_samples;
        let layout = self.render_layout(grid, triangle_soup)?;
        let expected_surface_bytes = (layout.cell_word_count * size_of::<u32>()) as u64;
        if scratch.surface_bytes != expected_surface_bytes {
            return Err(Error::GpuExecution(format!(
                "resident render mask has {} bytes, expected {expected_surface_bytes}",
                scratch.surface_bytes
            )));
        }
        if scratch
            .render_emission
            .as_ref()
            .is_none_or(|buffers| buffers.layout != layout)
        {
            scratch.render_emission = Some(GpuRenderEmissionBuffers::new(&self.device, layout));
            scratch.reconcile_size();
        }
        let buffers = scratch
            .render_emission
            .as_ref()
            .expect("render emission buffers were initialized");
        if !triangle_soup {
            self.queue.write_buffer(
                &buffers.surface_state,
                0,
                bytemuck::cast_slice(&buffers.surface_state_words()),
            );
        }
        self.queue.write_buffer(
            &buffers.state,
            0,
            bytemuck::cast_slice(&buffers.render_state_words()),
        );

        let classifier = (!triangle_soup).then(|| {
            let classifier_layout = self.surface_cells_pipeline.get_bind_group_layout(0);
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute render surface classifier bind group"),
                layout: &classifier_layout,
                entries: &[
                    binding(0, &scratch.params),
                    binding(5, &scratch.output),
                    binding(9, &scratch.surface_cells),
                ],
            })
        });
        let bind_group = |pipeline: &wgpu::ComputePipeline,
                          label: &'static str,
                          entries: &[wgpu::BindGroupEntry<'_>]| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipeline.get_bind_group_layout(0),
                entries,
            })
        };
        let stable_pipelines = self.render_pipelines.stable.as_ref();
        let cell_word_scan = (!triangle_soup && !self.preview_fast_path).then(|| {
            bind_group(
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .cell_word_scan,
                "BoolCompute render cell-word prefix bind group",
                &[
                    binding(2, &scratch.surface_cells),
                    binding(3, &buffers.cell_word_offsets),
                    binding(4, &buffers.cell_block_offsets),
                ],
            )
        });
        let cell_block_scan = (!triangle_soup && !self.preview_fast_path).then(|| {
            bind_group(
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .cell_block_scan,
                "BoolCompute render cell-block prefix bind group",
                &[
                    binding(4, &buffers.cell_block_offsets),
                    binding(5, &buffers.surface_state),
                    binding(14, &buffers.state),
                ],
            )
        });
        let mark_edges = (!triangle_soup && !self.preview_fast_path).then(|| {
            bind_group(
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .mark_edges,
                "BoolCompute render edge-mark bind group",
                &[
                    binding(0, &scratch.params),
                    binding(1, &scratch.output),
                    binding(2, &scratch.surface_cells),
                    binding(3, &buffers.cell_word_offsets),
                    binding(4, &buffers.cell_block_offsets),
                    binding(5, &buffers.surface_state),
                    binding(6, &buffers.edge_words),
                    binding(9, &buffers.triangle_counts),
                    binding(14, &buffers.state),
                ],
            )
        });
        let edge_word_scan = (!triangle_soup).then(|| {
            bind_group(
                &self.render_pipelines.edge_word_scan,
                "BoolCompute render edge-word prefix bind group",
                &[
                    binding(6, &buffers.edge_words),
                    binding(7, &buffers.edge_word_offsets),
                    binding(8, &buffers.edge_block_offsets),
                ],
            )
        });
        let edge_block_scan = (!triangle_soup).then(|| {
            bind_group(
                &self.render_pipelines.edge_block_scan,
                "BoolCompute render edge-block prefix bind group",
                &[
                    binding(5, &buffers.surface_state),
                    binding(8, &buffers.edge_block_offsets),
                    binding(14, &buffers.state),
                    binding(15, &buffers.remap_dispatch),
                ],
            )
        });
        let vertex_emit = (!triangle_soup).then(|| {
            bind_group(
                &self.render_pipelines.vertex_emit,
                "BoolCompute render vertex emission bind group",
                &[
                    binding(0, &scratch.params),
                    binding(1, &scratch.output),
                    binding(6, &buffers.edge_words),
                    binding(7, &buffers.edge_word_offsets),
                    binding(8, &buffers.edge_block_offsets),
                    binding(12, &buffers.vertices),
                    binding(14, &buffers.state),
                ],
            )
        });
        let triangle_scan = (!triangle_soup && !self.preview_fast_path).then(|| {
            bind_group(
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .triangle_scan,
                "BoolCompute render triangle prefix bind group",
                &[
                    binding(5, &buffers.surface_state),
                    binding(9, &buffers.triangle_counts),
                    binding(10, &buffers.triangle_offsets),
                    binding(11, &buffers.triangle_block_offsets),
                ],
            )
        });
        let triangle_block_scan = (!triangle_soup && !self.preview_fast_path).then(|| {
            bind_group(
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .triangle_block_scan,
                "BoolCompute render triangle-block prefix bind group",
                &[
                    binding(11, &buffers.triangle_block_offsets),
                    binding(14, &buffers.state),
                ],
            )
        });
        let triangle_emit = (!triangle_soup && !self.preview_fast_path).then(|| {
            bind_group(
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .triangle_emit,
                "BoolCompute render index emission bind group",
                &[
                    binding(0, &scratch.params),
                    binding(1, &scratch.output),
                    binding(2, &scratch.surface_cells),
                    binding(3, &buffers.cell_word_offsets),
                    binding(4, &buffers.cell_block_offsets),
                    binding(5, &buffers.surface_state),
                    binding(6, &buffers.edge_words),
                    binding(7, &buffers.edge_word_offsets),
                    binding(8, &buffers.edge_block_offsets),
                    binding(10, &buffers.triangle_offsets),
                    binding(11, &buffers.triangle_block_offsets),
                    binding(13, &buffers.indices),
                    binding(14, &buffers.state),
                ],
            )
        });
        let fast_mark_edges = (!triangle_soup && self.preview_fast_path).then(|| {
            bind_group(
                &self.render_pipelines.fast_mark_edges,
                "BoolCompute fast render edge/index emission bind group",
                &[
                    binding(0, &scratch.params),
                    binding(1, &scratch.output),
                    binding(2, &scratch.surface_cells),
                    binding(5, &buffers.surface_state),
                    binding(6, &buffers.edge_words),
                    binding(13, &buffers.indices),
                    binding(14, &buffers.state),
                ],
            )
        });
        let fast_index_remap = (!triangle_soup && self.preview_fast_path).then(|| {
            bind_group(
                &self.render_pipelines.fast_index_remap,
                "BoolCompute fast render index-remap bind group",
                &[
                    binding(6, &buffers.edge_words),
                    binding(7, &buffers.edge_word_offsets),
                    binding(8, &buffers.edge_block_offsets),
                    binding(13, &buffers.indices),
                    binding(14, &buffers.state),
                ],
            )
        });
        let triangle_soup_emit = triangle_soup.then(|| {
            bind_group(
                &self.render_pipelines.triangle_soup_emit,
                "BoolCompute preview triangle-soup emission bind group",
                &[
                    binding(0, &scratch.params),
                    binding(1, &scratch.output),
                    binding(12, &buffers.vertices),
                    binding(13, &buffers.indices),
                    binding(14, &buffers.state),
                    binding(
                        16,
                        buffers
                            .soup_edge_ids
                            .as_ref()
                            .expect("triangle-soup edge-ID buffer"),
                    ),
                ],
            )
        });
        let triangle_soup_finalize = triangle_soup.then(|| {
            bind_group(
                &self.render_pipelines.triangle_soup_finalize,
                "BoolCompute preview triangle-soup finalize bind group",
                &[binding(14, &buffers.state)],
            )
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute resident render mesh emission"),
            });
        if !triangle_soup {
            encoder.clear_buffer(&buffers.edge_words, 0, None);
        }
        let cell_word_workgroups = (layout.cell_word_count as u32).div_ceil(WORKGROUP_SIZE);
        let edge_word_workgroups = (layout.edge_word_count as u32).div_ceil(WORKGROUP_SIZE);
        let mut dispatch = |label: &'static str,
                            pipeline: &wgpu::ComputePipeline,
                            group: &wgpu::BindGroup,
                            workgroups: u32| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        };
        if triangle_soup {
            dispatch(
                "BoolCompute preview triangle-soup emission pass",
                &self.render_pipelines.triangle_soup_emit,
                triangle_soup_emit
                    .as_ref()
                    .expect("triangle-soup preview bind group"),
                cell_word_workgroups,
            );
            dispatch(
                "BoolCompute preview triangle-soup finalize pass",
                &self.render_pipelines.triangle_soup_finalize,
                triangle_soup_finalize
                    .as_ref()
                    .expect("triangle-soup preview bind group"),
                1,
            );
        } else {
            dispatch(
                "BoolCompute render surface classifier pass",
                &self.surface_cells_pipeline,
                classifier.as_ref().expect("render classifier bind group"),
                cell_word_workgroups,
            );
        }
        if !triangle_soup && self.preview_fast_path {
            dispatch(
                "BoolCompute fast render edge/index emission pass",
                &self.render_pipelines.fast_mark_edges,
                fast_mark_edges.as_ref().expect("fast preview bind group"),
                cell_word_workgroups,
            );
        } else if !triangle_soup {
            dispatch(
                "BoolCompute render cell-word prefix pass",
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .cell_word_scan,
                cell_word_scan.as_ref().expect("stable preview bind group"),
                layout.cell_block_count as u32,
            );
            dispatch(
                "BoolCompute render cell-block prefix pass",
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .cell_block_scan,
                cell_block_scan.as_ref().expect("stable preview bind group"),
                1,
            );
            dispatch(
                "BoolCompute render edge-mark pass",
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .mark_edges,
                mark_edges.as_ref().expect("stable preview bind group"),
                cell_word_workgroups,
            );
        }
        if !triangle_soup {
            dispatch(
                "BoolCompute render edge-word prefix pass",
                &self.render_pipelines.edge_word_scan,
                edge_word_scan.as_ref().expect("edge-word scan bind group"),
                layout.edge_block_count as u32,
            );
            dispatch(
                "BoolCompute render edge-block prefix pass",
                &self.render_pipelines.edge_block_scan,
                edge_block_scan
                    .as_ref()
                    .expect("edge-block scan bind group"),
                1,
            );
            dispatch(
                "BoolCompute render vertex emission pass",
                &self.render_pipelines.vertex_emit,
                vertex_emit.as_ref().expect("vertex emission bind group"),
                edge_word_workgroups,
            );
        }
        if !triangle_soup && self.preview_fast_path {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute fast render index-remap pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.render_pipelines.fast_index_remap);
            pass.set_bind_group(
                0,
                fast_index_remap.as_ref().expect("fast preview bind group"),
                &[],
            );
            pass.dispatch_workgroups_indirect(&buffers.remap_dispatch, 0);
        } else if !triangle_soup {
            dispatch(
                "BoolCompute render triangle prefix pass",
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .triangle_scan,
                triangle_scan.as_ref().expect("stable preview bind group"),
                layout.triangle_block_count as u32,
            );
            dispatch(
                "BoolCompute render triangle-block prefix pass",
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .triangle_block_scan,
                triangle_block_scan
                    .as_ref()
                    .expect("stable preview bind group"),
                1,
            );
            dispatch(
                "BoolCompute render index emission pass",
                &stable_pipelines
                    .expect("stable preview pipeline support")
                    .triangle_emit,
                triangle_emit.as_ref().expect("stable preview bind group"),
                cell_word_workgroups,
            );
        }
        self.queue.submit([encoder.finish()]);
        Ok(RenderEmissionSubmission {
            submit_time: started.elapsed(),
            triangle_soup,
            surface_cell_capacity: layout.surface_cell_capacity,
            vertex_capacity: layout.vertex_capacity,
            index_capacity: layout.index_capacity,
        })
    }

    async fn inspect_render_mesh(
        &self,
        scratch: &GpuScratchBuffers,
    ) -> Result<GpuResidentRenderInfo> {
        let buffers = scratch.render_emission.as_ref().ok_or_else(|| {
            Error::GpuExecution("resident render buffers were not emitted".into())
        })?;
        let state_bytes = size_of::<[u32; RENDER_STATE_WORDS]>() as u64;
        let transient_readback = (!self.preview_reuse_state_readback).then(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute transient resident render count readback"),
                size: state_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let readback = transient_readback
            .as_ref()
            .unwrap_or(&buffers.state_readback);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute resident render count readback"),
            });
        encoder.copy_buffer_to_buffer(&buffers.state, 0, readback, 0, state_bytes);
        let submission = self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(readback);
        #[cfg(not(target_arch = "wasm32"))]
        self.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        receiver
            .await
            .map_err(|_| Error::GpuExecution("render count callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        pending.settled();
        let view = slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let state =
            *bytemuck::from_bytes::<[u32; RENDER_STATE_WORDS]>(&view[..state_bytes as usize]);
        let info = render_info_from_state(state);
        drop(view);
        readback.unmap();
        Ok(info)
    }

    async fn readback_render_mesh(
        &self,
        scratch: &GpuScratchBuffers,
    ) -> Result<RenderMeshReadback> {
        let started = Instant::now();
        let buffers = scratch.render_emission.as_ref().ok_or_else(|| {
            Error::GpuExecution("resident render buffers were not emitted".into())
        })?;
        // Read the device-written counts first and then copy only the emitted
        // prefix of each buffer: the capacities are conservative worst cases,
        // and over PCIe the bytes moved dominate this emit.
        let info = self.inspect_render_mesh(scratch).await?;
        let index_count = info.indices;
        let vertex_count = info.vertices;
        if info.capacity_overflow {
            return Err(Error::GpuExecution(format!(
                "resident render capacity overflowed: {} active cells, {vertex_count} vertices; capacities are {} cells and {} vertices",
                info.active_surface_cells,
                buffers.layout.surface_cell_capacity,
                buffers.layout.vertex_capacity
            )));
        }
        if vertex_count > buffers.layout.vertex_capacity
            || index_count > buffers.layout.index_capacity
            || !index_count.is_multiple_of(3)
            || (buffers.layout.triangle_soup && vertex_count > buffers.layout.index_capacity)
        {
            return Err(Error::GpuExecution(
                "resident render state contains invalid output counts".into(),
            ));
        }
        let vertex_bytes = (vertex_count * size_of::<[f32; 4]>()) as u64;
        let index_bytes = (index_count * size_of::<u32>()) as u64;
        let vertex_offset = 0u64;
        let index_offset = vertex_offset + vertex_bytes;
        let soup_edge_offset = index_offset + index_bytes;
        let soup_edge_bytes = if buffers.layout.triangle_soup {
            (vertex_count * size_of::<u32>()) as u64
        } else {
            0
        };
        let readback_bytes = soup_edge_offset + soup_edge_bytes;
        if readback_bytes == 0 {
            return Ok(RenderMeshReadback {
                mesh: Mesh::empty_internal(),
                info,
                copied_bytes: size_of::<[u32; RENDER_STATE_WORDS]>(),
                transfer_time: started.elapsed(),
                decode_time: Duration::ZERO,
            });
        }
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute explicit resident render readback"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute explicit resident render readback"),
            });
        if vertex_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &buffers.vertices,
                0,
                &readback,
                vertex_offset,
                vertex_bytes,
            );
        }
        if index_bytes > 0 {
            encoder.copy_buffer_to_buffer(&buffers.indices, 0, &readback, index_offset, index_bytes);
        }
        if let Some(edge_ids) = buffers.soup_edge_ids.as_ref().filter(|_| soup_edge_bytes > 0) {
            encoder.copy_buffer_to_buffer(
                edge_ids,
                0,
                &readback,
                soup_edge_offset,
                soup_edge_bytes,
            );
        }
        let submission = self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        receiver
            .await
            .map_err(|_| Error::GpuExecution("render readback callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let view = slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let transfer_time = started.elapsed();
        let vertex_end = vertex_offset as usize + vertex_count * size_of::<[f32; 4]>();
        let packed_vertices =
            bytemuck::cast_slice::<u8, [f32; 4]>(&view[vertex_offset as usize..vertex_end]);
        let index_end = index_offset as usize + index_count * size_of::<u32>();
        let packed_indices =
            bytemuck::cast_slice::<u8, u32>(&view[index_offset as usize..index_end]);
        let decode_started = Instant::now();
        let mesh = if buffers.layout.triangle_soup {
            let edge_end = soup_edge_offset as usize + vertex_count * size_of::<u32>();
            let packed_edge_ids =
                bytemuck::cast_slice::<u8, u32>(&view[soup_edge_offset as usize..edge_end]);
            weld_triangle_soup(packed_vertices, packed_indices, packed_edge_ids)
        } else {
            let vertices = packed_vertices
                .iter()
                .map(|vertex| [vertex[0], vertex[1], vertex[2]])
                .collect::<Vec<_>>();
            let triangles = packed_indices
                .chunks_exact(3)
                .map(|triangle| [triangle[0], triangle[1], triangle[2]])
                .collect::<Vec<_>>();
            Mesh::new(vertices, triangles)
        }?;
        let decode_time = decode_started.elapsed();
        drop(view);
        readback.unmap();
        Ok(RenderMeshReadback {
            mesh,
            info,
            copied_bytes: readback_bytes as usize + size_of::<[u32; RENDER_STATE_WORDS]>(),
            transfer_time,
            decode_time,
        })
    }

    /// Returns `None` when the conservative append capacity overflows. The
    /// caller then performs the ordinary full-field materialization, keeping
    /// arbitrary high-frequency/non-manifold inputs correct.
    async fn readback_surface_cells(
        &self,
        scratch: &mut GpuScratchBuffers,
        grid: GridSpec,
    ) -> Result<(CompactSurfaceReadback, Duration)> {
        let started = Instant::now();
        let Some(capacity) = self.surface_emission_capacity(grid) else {
            return Ok((
                CompactSurfaceReadback {
                    cells: None,
                    active_cell_count: None,
                    capacity: None,
                    copied_bytes: 0,
                },
                started.elapsed(),
            ));
        };
        let word_count = grid.cell_word_count();
        let expected_surface_bytes = (word_count * size_of::<u32>()) as u64;
        if scratch.surface_bytes != expected_surface_bytes {
            return Err(Error::GpuExecution(format!(
                "compact surface mask has {} bytes, expected {expected_surface_bytes}",
                scratch.surface_bytes
            )));
        }
        let must_replace = scratch
            .surface_emission
            .as_ref()
            .is_none_or(|buffers| buffers.capacity != capacity || buffers.word_count != word_count);
        if must_replace {
            scratch.surface_emission = Some(SurfaceEmissionBuffers::new(
                &self.device,
                capacity,
                word_count,
            ));
        }
        let buffers = scratch
            .surface_emission
            .as_ref()
            .expect("surface emission buffers were initialized");
        let classifier_layout = self.surface_cells_pipeline.get_bind_group_layout(0);
        let classifier_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute compact surface classifier bind group"),
            layout: &classifier_layout,
            entries: &[
                binding(0, &scratch.params),
                binding(5, &scratch.output),
                binding(9, &scratch.surface_cells),
            ],
        });
        let word_scan_layout = self.surface_word_scan_pipeline.get_bind_group_layout(0);
        let word_scan_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute surface-word prefix bind group"),
            layout: &word_scan_layout,
            entries: &[
                binding(9, &scratch.surface_cells),
                binding(13, &buffers.word_offsets),
                binding(14, &buffers.block_offsets),
            ],
        });
        let block_scan_layout = self.surface_block_scan_pipeline.get_bind_group_layout(0);
        let block_scan_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute surface-block prefix bind group"),
            layout: &block_scan_layout,
            entries: &[
                binding(11, &buffers.state),
                binding(14, &buffers.block_offsets),
            ],
        });
        let emit_layout = self.surface_record_emit_pipeline.get_bind_group_layout(0);
        let emit_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute ordered surface-record bind group"),
            layout: &emit_layout,
            entries: &[
                binding(0, &scratch.params),
                binding(5, &scratch.output),
                binding(9, &scratch.surface_cells),
                binding(10, &buffers.records),
                binding(11, &buffers.state),
                binding(13, &buffers.word_offsets),
                binding(14, &buffers.block_offsets),
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute single-sync surface materialization"),
            });
        let word_count = u32::try_from(word_count)
            .map_err(|_| Error::GpuExecution("surface-cell word count exceeds u32::MAX".into()))?;
        let block_count = u32::try_from(buffers.block_count)
            .map_err(|_| Error::GpuExecution("surface block count exceeds u32::MAX".into()))?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute compact surface classifier pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_cells_pipeline);
            pass.set_bind_group(0, &classifier_bind_group, &[]);
            pass.dispatch_workgroups(word_count.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute surface-word prefix pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_word_scan_pipeline);
            pass.set_bind_group(0, &word_scan_bind_group, &[]);
            pass.dispatch_workgroups(block_count, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute surface-block prefix pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_block_scan_pipeline);
            pass.set_bind_group(0, &block_scan_bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute ordered surface-record emission pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_record_emit_pipeline);
            pass.set_bind_group(0, &emit_bind_group, &[]);
            pass.dispatch_workgroups(word_count.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        let state_bytes = size_of::<[u32; SURFACE_EMISSION_STATE_WORDS]>() as u64;
        encoder.copy_buffer_to_buffer(&buffers.state, 0, &buffers.readback, 0, state_bytes);
        encoder.copy_buffer_to_buffer(
            &buffers.records,
            0,
            &buffers.readback,
            buffers.record_offset(),
            buffers.record_bytes,
        );
        let submission = self.queue.submit([encoder.finish()]);
        let readback_slice = buffers.readback.slice(..buffers.readback_bytes);
        let (sender, receiver) = oneshot::channel();
        readback_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });

        let pending = crate::gpu_pending_map::PendingMap::new(&buffers.readback);
        #[cfg(not(target_arch = "wasm32"))]
        self.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;

        receiver
            .await
            .map_err(|_| Error::GpuExecution("surface append callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        pending.settled();
        let view = readback_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let state = *bytemuck::from_bytes::<[u32; SURFACE_EMISSION_STATE_WORDS]>(
            &view[..state_bytes as usize],
        );
        let emitted_count = state[0] as usize;
        if state[1] as usize != capacity {
            drop(view);
            buffers.readback.unmap();
            return Err(Error::GpuExecution(format!(
                "surface append capacity changed from {capacity} to {}",
                state[1]
            )));
        }
        if emitted_count > capacity {
            drop(view);
            buffers.readback.unmap();
            return Ok((
                CompactSurfaceReadback {
                    cells: None,
                    active_cell_count: Some(emitted_count),
                    capacity: Some(capacity),
                    copied_bytes: buffers.readback_bytes as usize,
                },
                started.elapsed(),
            ));
        }

        let record_start = buffers.record_offset() as usize;
        let record_end = record_start + emitted_count * size_of::<GpuSurfaceCellRecord>();
        let mut cells =
            bytemuck::cast_slice::<u8, GpuSurfaceCellRecord>(&view[record_start..record_end])
                .to_vec();
        drop(view);
        buffers.readback.unmap();

        if cells
            .windows(2)
            .any(|pair| pair[0].cell_index >= pair[1].cell_index)
        {
            cells.sort_unstable_by_key(|record| record.cell_index);
        }
        let mut active_indices = Vec::with_capacity(cells.len());
        let mut samples = Vec::with_capacity(cells.len());
        for record in cells {
            active_indices.push(record.cell_index);
            samples.push(SurfaceCellSample {
                distances: record.distances,
            });
        }
        Ok((
            CompactSurfaceReadback {
                cells: Some((active_indices, samples)),
                active_cell_count: Some(emitted_count),
                capacity: Some(capacity),
                copied_bytes: buffers.readback_bytes as usize,
            },
            started.elapsed(),
        ))
    }

    fn resident_scene(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
    ) -> Result<(GpuShared<ResidentScene>, bool)> {
        self.resident_scene_with_source_mapping(a, b, false)
    }

    fn resident_scene_with_source_mapping(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        source_triangle_mapping: bool,
    ) -> Result<(GpuShared<ResidentScene>, bool)> {
        let key = SceneKey {
            a: a.prepared.mesh.fingerprint(),
            b: b.prepared.mesh.fingerprint(),
            source_triangle_mapping,
        };
        if let Some(scene) = self.scene_cache.lock().get(key) {
            return Ok((scene, true));
        }

        let packed = PackedScene::new(
            a,
            b,
            self.bvh_leaf_triangle_packing,
            source_triangle_mapping,
        );
        let limit = self.device.limits().max_storage_buffer_binding_size;
        for (name, bytes) in packed.binding_sizes() {
            if bytes as u64 > limit {
                return Err(Error::GpuExecution(format!(
                    "{name} buffer requires {bytes} bytes, adapter binding limit is {limit}"
                )));
            }
        }
        let scene = GpuShared::new(ResidentScene::upload(&self.device, packed));

        // A concurrent request can populate the same key while packing occurs.
        // Reuse that winner so the cache retains one canonical allocation.
        let mut cache = self.scene_cache.lock();
        if let Some(existing) = cache.get(key) {
            return Ok((existing, true));
        }
        cache.insert(key, GpuShared::clone(&scene));
        Ok((scene, false))
    }

    fn prepare_surface_pair_capacity(
        &self,
        scene: &ResidentScene,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
    ) -> Result<()> {
        if !self.surface_pair_speculative_emit || !self.surface_pair_adaptive_capacity {
            return Ok(());
        }
        if scene.surface_compact_pair_scratch.lock().is_some() {
            return Ok(());
        }
        let triangle_count_a = a.prepared.mesh.triangle_count() as u64;
        let triangle_count_b = b.prepared.mesh.triangle_count() as u64;
        if triangle_count_a == 0 || triangle_count_b == 0 {
            return Ok(());
        }
        let limits = self.device.limits();
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let pair_limit = (binding_limit / size_of::<[u32; 2]>() as u64).min(u64::from(u32::MAX));
        let theoretical_pairs = triangle_count_a
            .saturating_mul(triangle_count_b)
            .min(u64::from(u32::MAX));
        let pair_capacity = triangle_count_a
            .saturating_add(triangle_count_b)
            .isqrt()
            .saturating_mul(SURFACE_PAIR_INITIAL_CAPACITY_SCALE)
            .max(256)
            .min(theoretical_pairs)
            .min(pair_limit) as u32;
        let barrier_capacity = u64::from(pair_capacity).max(256);
        let barrier_a_capacity = barrier_capacity.min(triangle_count_a) as u32;
        let barrier_b_capacity = barrier_capacity.min(triangle_count_b) as u32;
        if pair_capacity == 0 || barrier_a_capacity == 0 || barrier_b_capacity == 0 {
            return Err(Error::GpuExecution(
                "adapter cannot allocate compact Surface candidate buffers".into(),
            ));
        }
        let mask_words = (triangle_count_b as u32).div_ceil(32);
        let layout = self.surface_pairs_compact_pipeline.get_bind_group_layout(0);
        let scratch = SurfaceCompactPairScratch::new(
            &self.device,
            &layout,
            scene,
            pair_capacity,
            barrier_a_capacity,
            barrier_b_capacity,
            1,
            1,
            mask_words,
        );
        *scene.surface_compact_pair_scratch.lock() = Some(scratch);
        Ok(())
    }

    fn store_surface_motion_state(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        request: BooleanRequest,
        plan_key: SurfacePreviewPlanKey,
        envelope: Option<SurfaceCandidateEnvelope>,
    ) -> Result<()> {
        if !surface_incremental_classification_eligible(a, b) {
            return Ok(());
        }
        let local_b_from_local_a = require_surface_gpu_relative_transform(a, b)?;
        let (scene, _) = self.resident_scene_with_source_mapping(a, b, true)?;
        *scene.surface_motion_state.lock() = Some(SurfaceMotionState {
            local_b_from_local_a,
            operation: request.operation,
            fill_rule_a: request.fill_rule_a,
            fill_rule_b: request.fill_rule_b,
            plan_key,
            envelope,
        });
        Ok(())
    }

    /// `cpu_candidates`, when given, is the CPU broad phase of an exact plan.
    /// It replaces the GPU pair pass when preferred
    /// (`surface_cpu_candidates_preferred`) and when the pass exceeds its
    /// pair budget.
    async fn surface_candidate_pairs(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        motion_request: Option<BooleanRequest>,
        cpu_candidates: Option<CpuCandidates<'_>>,
    ) -> Result<(SurfaceCandidates, bool, Duration)> {
        let local_b_from_local_a = require_surface_gpu_relative_transform(a, b)?;
        let result = if self.surface_pair_speculative_emit {
            self.surface_candidate_pairs_compact(
                a,
                b,
                motion_request,
                local_b_from_local_a,
                cpu_candidates,
            )
            .await
        } else {
            self.surface_candidate_pairs_two_pass(a, b, local_b_from_local_a, cpu_candidates)
                .await
        }?;
        Ok(result)
    }

    async fn surface_candidate_pairs_compact(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        motion_request: Option<BooleanRequest>,
        local_b_from_local_a: Mat4,
        cpu_candidates: Option<CpuCandidates<'_>>,
    ) -> Result<(SurfaceCandidates, bool, Duration)> {
        let started = Instant::now();
        let (scene, scene_cache_hit) =
            self.resident_scene_with_source_mapping(a, b, motion_request.is_some())?;
        let (motion_previous_transform, moving, previous_envelope) =
            if surface_incremental_classification_eligible(a, b) {
                let previous = motion_request.and_then(|request| {
                    let mut motion = scene.surface_motion_state.lock();
                    let compatible = motion.as_ref().is_some_and(|previous| {
                        previous.operation == request.operation
                            && previous.fill_rule_a == request.fill_rule_a
                            && previous.fill_rule_b == request.fill_rule_b
                            && same_linear_transform(
                                previous.local_b_from_local_a,
                                local_b_from_local_a,
                            )
                    });
                    compatible.then(|| motion.take().expect("compatible motion state exists"))
                });
                previous.map_or((None, false, None), |previous| {
                    self.surface_preview_plan_cache
                        .lock()
                        .remove(previous.plan_key);
                    (Some(previous.local_b_from_local_a), true, previous.envelope)
                })
            } else {
                (None, false, None)
            };
        // The CPU broad phase of a translating cutter pays through its
        // candidate envelope. A cutter that outruns the envelope (more than
        // half its radius per call) would gather a new one on every call,
        // which costs more than the GPU pass, so from 49,152 triangles those
        // poses keep the pass (the CPU broad phase stays its fallback). The
        // explicit switch for the CPU broad phase still wins.
        #[cfg(not(target_arch = "wasm32"))]
        let cpu_candidates = cpu_candidates.map(|cpu| CpuCandidates {
            preferred: cpu.preferred
                && (cpu.cpu_forced
                    || a.prepared.mesh.triangle_count() + b.prepared.mesh.triangle_count()
                    < SURFACE_CPU_CANDIDATE_SMALL_TRIANGLES
                    || motion_previous_transform.is_none_or(|previous| {
                        same_linear_transform(previous, local_b_from_local_a)
                            && (previous.w_axis.truncate() - local_b_from_local_a.w_axis.truncate())
                                .abs()
                                .max_element()
                                <= 0.5 * surface_candidate_envelope_radius(a, b, local_b_from_local_a)
                    })),
            ..cpu
        });
        let from_cpu = |contact_pairs: Vec<(u32, u32)>| SurfaceCandidates {
            contact_pairs,
            moving,
            envelope: None,
            transfer_time: None,
        };
        if let Some(cpu) = cpu_candidates {
            // Preferred, the pass would be too loose for this scene, or the
            // pass of this scene went over its pair budget a moment ago
            // (retried after 1, 3, 7, ... calls).
            // A forced screen may exercise a loose GPU pass only while
            // its theoretical pair count fits the shader's u32 counter.
            let possible_pairs = (a.prepared.mesh.triangle_count() as u64)
                .saturating_mul(b.prepared.mesh.triangle_count() as u64);
            let too_loose = !cpu.preferred
                && (!cpu.pass_forced || possible_pairs > u64::from(u32::MAX))
                && surface_pair_pass_too_loose(a, b, local_b_from_local_a);
            if too_loose {
                count_surface_pair_pass_refusal(2);
            }
            let skip_pass = cpu.preferred
                || too_loose
                || {
                let mut backoff = scene.surface_pair_backoff.lock();
                let skip = backoff[3] > 0;
                backoff[3] = backoff[3].saturating_sub(1);
                skip
            };
            if skip_pass {
                return Ok((
                    from_cpu((cpu.pairs)()),
                    scene_cache_hit,
                    started.elapsed(),
                ));
            }
        }
        if let Some(mut envelope) = previous_envelope
            && surface_candidate_envelope_contains(&envelope, local_b_from_local_a)
        {
            let (contact_pairs, barriers_a, barriers_b) =
                filter_surface_candidate_envelope(a, b, local_b_from_local_a, &envelope.pairs);
            envelope.barriers_a = barriers_a;
            envelope.barriers_b = barriers_b;
            return Ok((
                SurfaceCandidates {
                    contact_pairs,
                    moving,
                    envelope: Some(envelope),
                    transfer_time: None,
                },
                scene_cache_hit,
                started.elapsed(),
            ));
        }
        let candidate_envelope_radius =
            surface_candidate_envelope_radius(a, b, local_b_from_local_a);
        let mut envelope_radius = (surface_candidate_envelope_enabled()
            && candidate_envelope_radius.is_finite()
            && candidate_envelope_radius > 0.0
            && moving
            && motion_previous_transform.is_some_and(|previous| {
                same_linear_transform(previous, local_b_from_local_a)
                    && (previous.w_axis.truncate() - local_b_from_local_a.w_axis.truncate())
                        .abs()
                        .max_element()
                        <= candidate_envelope_radius / 64.0
            }))
        .then_some(candidate_envelope_radius);
        if envelope_radius.is_some() {
            // A wide pass that went over its pair budget is not tried again
            // at once (retried after 1, 3, 7, ... wanted envelopes).
            let mut backoff = scene.surface_pair_backoff.lock();
            if backoff[1] > 0 {
                backoff[1] -= 1;
                envelope_radius = None;
            }
        }
        // The swept (shader motion) pass ran only with zero dirty rings, an
        // A/B switch that is gone (`SURFACE_INCREMENTAL_DIRTY_RINGS` is 1);
        // only the trace still asks the shader for swept triangles.
        let previous_local_b_from_local_a = if !moving
            && crate::surface::surface_trace_enabled()
        {
            let mut previous = scene.surface_motion_transform_trace.lock();
            let compatible =
                previous.filter(|&previous| same_linear_transform(previous, local_b_from_local_a));
            *previous = Some(local_b_from_local_a);
            compatible
        } else {
            None
        };
        let swept = previous_local_b_from_local_a.is_some();
        let triangle_count_a = a.prepared.mesh.triangle_count() as u64;
        let triangle_count_b = b.prepared.mesh.triangle_count() as u64;
        if triangle_count_a == 0 || triangle_count_b == 0 {
            return Ok((
                SurfaceCandidates::raw(Vec::new()),
                scene_cache_hit,
                started.elapsed(),
            ));
        }
        let pair_stride = size_of::<[u32; 2]>() as u64;
        let limits = self.device.limits();
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let pair_limit = (binding_limit / pair_stride).min(u64::from(u32::MAX));
        let barrier_limit = (binding_limit / size_of::<u32>() as u64).min(u64::from(u32::MAX));
        let theoretical_pairs = triangle_count_a
            .saturating_mul(triangle_count_b)
            .min(u64::from(u32::MAX));
        let legacy_capacity = triangle_count_a
            .saturating_add(triangle_count_b)
            .max(256)
            .min(theoretical_pairs)
            .min(pair_limit) as u32;
        let estimated_capacity = triangle_count_a
            .saturating_add(triangle_count_b)
            .isqrt()
            .saturating_mul(SURFACE_PAIR_INITIAL_CAPACITY_SCALE)
            .max(256)
            .min(theoretical_pairs)
            .min(pair_limit) as u32;
        let initial_barrier_capacity = u64::from(estimated_capacity).max(256);
        let cached_capacities = *scene.surface_compact_pair_capacities.lock();
        let mut capacities = if self.surface_pair_adaptive_capacity {
            if cached_capacities[0] == 0 {
                [
                    estimated_capacity,
                    initial_barrier_capacity.min(triangle_count_a) as u32,
                    initial_barrier_capacity.min(triangle_count_b) as u32,
                    if swept {
                        initial_barrier_capacity.min(triangle_count_a) as u32
                    } else {
                        1
                    },
                    if swept {
                        initial_barrier_capacity.min(triangle_count_b) as u32
                    } else {
                        1
                    },
                ]
            } else {
                cached_capacities
            }
        } else {
            [
                legacy_capacity,
                triangle_count_a.min(u64::from(u32::MAX)) as u32,
                triangle_count_b.min(u64::from(u32::MAX)) as u32,
                if swept {
                    triangle_count_a.min(u64::from(u32::MAX)) as u32
                } else {
                    1
                },
                if swept {
                    triangle_count_b.min(u64::from(u32::MAX)) as u32
                } else {
                    1
                },
            ]
        };
        if swept {
            capacities[3] =
                capacities[3].max(initial_barrier_capacity.min(triangle_count_a) as u32);
            capacities[4] =
                capacities[4].max(initial_barrier_capacity.min(triangle_count_b) as u32);
        }
        capacities[0] = capacities[0].min(pair_limit as u32);
        capacities[1] = capacities[1].min(triangle_count_a as u32);
        capacities[2] = capacities[2].min(triangle_count_b as u32);
        capacities[3] = capacities[3].min(triangle_count_a as u32).max(1);
        capacities[4] = capacities[4].min(triangle_count_b as u32).max(1);
        if capacities[0] == 0
            || capacities[1] == 0
            || capacities[2] == 0
            || u64::from(capacities[1]) + u64::from(capacities[2]) > barrier_limit
            || u64::from(capacities[3]) + u64::from(capacities[4]) > barrier_limit
        {
            return Err(Error::GpuExecution(
                "adapter cannot allocate compact Surface candidate buffers".into(),
            ));
        }
        let mask_words = (triangle_count_b as u32).div_ceil(32);
        let layout = self.surface_pairs_compact_pipeline.get_bind_group_layout(0);

        loop {
            let cached_scratch = scene.surface_compact_pair_scratch.lock().take();
            let scratch = cached_scratch
                .filter(|scratch| {
                    reusable_surface_pair_capacity(scratch.pair_capacity, capacities[0])
                        && reusable_surface_pair_capacity(scratch.barrier_a_capacity, capacities[1])
                        && reusable_surface_pair_capacity(scratch.barrier_b_capacity, capacities[2])
                        && reusable_surface_pair_capacity(scratch.dirty_a_capacity, capacities[3])
                        && reusable_surface_pair_capacity(scratch.dirty_b_capacity, capacities[4])
                        && scratch.barrier_b_mask_words >= mask_words
                })
                .inspect(|scratch| {
                    capacities = [
                        scratch.pair_capacity,
                        scratch.barrier_a_capacity,
                        scratch.barrier_b_capacity,
                        scratch.dirty_a_capacity,
                        scratch.dirty_b_capacity,
                    ];
                })
                .unwrap_or_else(|| {
                    SurfaceCompactPairScratch::new(
                        &self.device,
                        &layout,
                        &scene,
                        capacities[0],
                        capacities[1],
                        capacities[2],
                        capacities[3],
                        capacities[4],
                        mask_words,
                    )
                });
            SURFACE_PAIR_PASS_PEAK.fetch_max(capacities[0], std::sync::atomic::Ordering::Relaxed);
            let pair_bytes = u64::from(capacities[0]) * pair_stride;
            let barrier_bytes =
                (u64::from(capacities[1]) + u64::from(capacities[2])) * size_of::<u32>() as u64;
            let dirty_bytes =
                (u64::from(capacities[3]) + u64::from(capacities[4])) * size_of::<u32>() as u64;
            let state_bytes = size_of::<[u32; 8]>() as u64;
            let readback_bytes = state_bytes + pair_bytes + barrier_bytes + dirty_bytes;
            if readback_bytes > limits.max_buffer_size {
                return Err(Error::GpuExecution(format!(
                    "compact Surface candidate readback requires {readback_bytes} bytes, adapter limit is {}",
                    limits.max_buffer_size
                )));
            }
            self.queue
                .write_buffer(&scratch.state, 0, bytemuck::cast_slice(&[0_u32; 8]));
            self.queue.write_buffer(
                &scratch.params,
                0,
                bytemuck::bytes_of(&GpuSurfaceCompactPairParams::new(
                    a,
                    b,
                    scene.root_b,
                    scratch.pair_capacity,
                    scratch.barrier_a_capacity,
                    scratch.barrier_b_capacity,
                    scratch.dirty_a_capacity,
                    scratch.dirty_b_capacity,
                    previous_local_b_from_local_a,
                    envelope_radius,
                    local_b_from_local_a,
                )),
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute compact surface-pair commands"),
                });
            encoder.clear_buffer(&scratch.barrier_b_mask, 0, None);
            encoder.clear_buffer(&scratch.dirty_b_mask, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BoolCompute compact surface-pair pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.surface_pairs_compact_pipeline);
                pass.set_bind_group(0, &scratch.bind_group, &[]);
                pass.dispatch_workgroups((triangle_count_a as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&scratch.state, 0, &scratch.readback, 0, state_bytes);
            encoder.copy_buffer_to_buffer(
                &scratch.output_pairs,
                0,
                &scratch.readback,
                state_bytes,
                pair_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &scratch.output_barriers,
                0,
                &scratch.readback,
                state_bytes + pair_bytes,
                barrier_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &scratch.output_dirty,
                0,
                &scratch.readback,
                state_bytes + pair_bytes + barrier_bytes,
                dirty_bytes,
            );
            let submission = self.queue.submit([encoder.finish()]);
            let readback_slice = scratch.readback.slice(..readback_bytes);
            let (sender, receiver) = oneshot::channel();
            readback_slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            let pending = crate::gpu_pending_map::PendingMap::new(&scratch.readback);
            #[cfg(not(target_arch = "wasm32"))]
            self.finish(submission).await?;
            #[cfg(target_arch = "wasm32")]
            let _ = submission;
            receiver
                .await
                .map_err(|_| Error::GpuExecution("surface-pair callback was dropped".into()))?
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
            pending.settled();
            let view = readback_slice
                .get_mapped_range()
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
            let state_bytes = state_bytes as usize;
            let emit_state = *bytemuck::from_bytes::<[u32; 8]>(&view[..state_bytes]);
            let pair_count = emit_state[0];
            let barrier_a_count = emit_state[1];
            let barrier_b_count = emit_state[2];
            let dirty_a_count = emit_state[6];
            let dirty_b_count = emit_state[7];
            if emit_state[5] != 0 {
                drop(view);
                scratch.readback.unmap();
                *scene.surface_compact_pair_scratch.lock() = Some(scratch);
                return Err(Error::GpuExecution(
                    "surface-pair BVH traversal exceeded its shader stack".into(),
                ));
            }
            if pair_count > scratch.pair_capacity
                || barrier_a_count > scratch.barrier_a_capacity
                || barrier_b_count > scratch.barrier_b_capacity
                || dirty_a_count > scratch.dirty_a_capacity
                || dirty_b_count > scratch.dirty_b_capacity
                || emit_state[4] != 0
            {
                drop(view);
                scratch.readback.unmap();
                let triangles = triangle_count_a + triangle_count_b;
                if envelope_radius.is_some()
                    && pair_count as usize
                        > crate::surface::candidate_envelope_pair_budget(
                            cached_capacities[0] as usize,
                            triangles as usize,
                        )
                {
                    // The wide pass would need more than its pair budget
                    // (eight times the pairs this scene's passes returned so
                    // far): run the plain pass, in the buffers at hand.
                    envelope_radius = None;
                    scene.refuse_surface_pairs(0);
                    count_surface_pair_pass_refusal(0);
                    *scene.surface_compact_pair_scratch.lock() = Some(scratch);
                    continue;
                }
                if envelope_radius.is_none()
                    && let Some(cpu) = cpu_candidates
                    && u64::from(pair_count) > surface_pair_pass_budget(triangles)
                {
                    // The pass reports more pairs than an exact plan's
                    // budget: its absolute tolerances swallow a tiny model.
                    // The CPU broad phase holds every touching pair too.
                    scene.refuse_surface_pairs(2);
                    count_surface_pair_pass_refusal(1);
                    *scene.surface_compact_pair_scratch.lock() = Some(scratch);
                    return Ok((
                        from_cpu((cpu.pairs)()),
                        scene_cache_hit,
                        started.elapsed(),
                    ));
                }
                if u64::from(pair_count) > pair_limit {
                    return Err(Error::GpuExecution(format!(
                        "surface-pair output requires {} bytes, adapter limit is {}",
                        u64::from(pair_count) * pair_stride,
                        pair_limit * pair_stride
                    )));
                }
                if u64::from(barrier_a_count) + u64::from(barrier_b_count) > barrier_limit {
                    return Err(Error::GpuExecution(format!(
                        "Surface barrier output requires {} bytes, adapter limit is {binding_limit}",
                        (u64::from(barrier_a_count) + u64::from(barrier_b_count))
                            * size_of::<u32>() as u64
                    )));
                }
                if u64::from(dirty_a_count) + u64::from(dirty_b_count) > barrier_limit {
                    return Err(Error::GpuExecution(format!(
                        "swept Surface dirty output requires {} bytes, adapter limit is {binding_limit}",
                        (u64::from(dirty_a_count) + u64::from(dirty_b_count))
                            * size_of::<u32>() as u64
                    )));
                }
                capacities = [
                    pair_count.max(1),
                    barrier_a_count.max(1),
                    barrier_b_count.max(1),
                    dirty_a_count.max(1),
                    dirty_b_count.max(1),
                ];
                continue;
            }
            let mut pairs: Vec<_> = bytemuck::cast_slice::<u8, [u32; 2]>(
                &view[state_bytes..state_bytes + pair_bytes as usize],
            )[..pair_count as usize]
                .iter()
                .map(|pair| (pair[0], pair[1]))
                .collect();
            let barriers_offset = state_bytes + pair_bytes as usize;
            let barrier_a_bytes = scratch.barrier_a_capacity as usize * size_of::<u32>();
            let mut barriers_a = bytemuck::cast_slice::<u8, u32>(
                &view[barriers_offset..barriers_offset + barrier_a_bytes],
            )[..barrier_a_count as usize]
                .to_vec();
            let barrier_b_offset = barriers_offset + barrier_a_bytes;
            let mut barriers_b = bytemuck::cast_slice::<u8, u32>(
                &view[barrier_b_offset
                    ..barrier_b_offset + scratch.barrier_b_capacity as usize * size_of::<u32>()],
            )[..barrier_b_count as usize]
                .to_vec();
            let dirty_offset = barriers_offset
                + (scratch.barrier_a_capacity as usize + scratch.barrier_b_capacity as usize)
                    * size_of::<u32>();
            let dirty_a_bytes = scratch.dirty_a_capacity as usize * size_of::<u32>();
            let mut dirty_a =
                bytemuck::cast_slice::<u8, u32>(&view[dirty_offset..dirty_offset + dirty_a_bytes])
                    [..dirty_a_count as usize]
                    .to_vec();
            let dirty_b_offset = dirty_offset + dirty_a_bytes;
            let mut dirty_b = bytemuck::cast_slice::<u8, u32>(
                &view[dirty_b_offset
                    ..dirty_b_offset + scratch.dirty_b_capacity as usize * size_of::<u32>()],
            )[..dirty_b_count as usize]
                .to_vec();
            drop(view);
            scratch.readback.unmap();
            pairs.sort_unstable();
            pairs.dedup();
            // Each compact-shader invocation owns one A triangle, while the
            // B-side mask admits only the first atomic emitter. Barrier output
            // is therefore unique by construction, and its consumer writes
            // dense cut state before sorting affected triangles. Avoid these
            // two latency-critical CPU sorts; trace mode restores ordering
            // solely so its temporal set-difference report remains meaningful.
            if crate::surface::surface_trace_enabled() || envelope_radius.is_some() {
                barriers_a.sort_unstable();
                barriers_a.dedup();
                barriers_b.sort_unstable();
                barriers_b.dedup();
            }
            // Incremental region propagation is semantically order-independent
            // but a stable spatial order keeps its tail latency bounded.
            dirty_a.sort_unstable();
            dirty_b.sort_unstable();
            let envelope = envelope_radius.map(|radius| {
                let envelope_pairs = std::mem::take(&mut pairs);
                let (current_pairs, current_barriers_a, current_barriers_b) =
                    filter_surface_candidate_envelope(a, b, local_b_from_local_a, &envelope_pairs);
                pairs = current_pairs;
                barriers_a = current_barriers_a;
                barriers_b = current_barriers_b;
                SurfaceCandidateEnvelope {
                    center: local_b_from_local_a,
                    radius,
                    pairs: envelope_pairs,
                    barriers_a: barriers_a.clone(),
                    barriers_b: barriers_b.clone(),
                }
            });
            // An envelope far larger than the pairs of this pose is not
            // kept: filtering it costs more than the pass. The filtered
            // pairs and barriers of this call stand either way.
            let envelope = envelope.filter(|envelope| {
                let keep = envelope.pairs.len()
                    <= crate::surface::candidate_envelope_pair_budget(
                        pairs.len(),
                        (triangle_count_a + triangle_count_b) as usize,
                    );
                if !keep {
                    scene.refuse_surface_pairs(0);
                }
                keep
            });
            {
                // This pass stayed within its budget.
                let mut backoff = scene.surface_pair_backoff.lock();
                if envelope.is_some() {
                    backoff[0] = 0;
                }
                if envelope_radius.is_none() {
                    backoff[2] = 0;
                }
            }
            scene.trace_surface_candidate_churn(&pairs, &barriers_a, &barriers_b);
            if self.surface_pair_adaptive_capacity {
                let grow = |count: u32, limit: u32| {
                    count
                        .saturating_add(count / 2)
                        .saturating_add(256)
                        .max(256)
                        .min(limit)
                };
                let mut next = [
                    grow(pair_count, pair_limit as u32),
                    grow(barrier_a_count, triangle_count_a as u32),
                    grow(barrier_b_count, triangle_count_b as u32),
                    if swept {
                        grow(dirty_a_count, triangle_count_a as u32)
                    } else {
                        1
                    },
                    if swept {
                        grow(dirty_b_count, triangle_count_b as u32)
                    } else {
                        1
                    },
                ];
                if u64::from(next[1]) + u64::from(next[2]) > barrier_limit {
                    next[1] = barrier_a_count.max(1);
                    next[2] = barrier_b_count.max(1);
                }
                if u64::from(next[3]) + u64::from(next[4]) > barrier_limit {
                    next[3] = dirty_a_count.max(1);
                    next[4] = dirty_b_count.max(1);
                }
                *scene.surface_compact_pair_capacities.lock() = next;
            }
            *scene.surface_compact_pair_scratch.lock() = Some(scratch);
            let elapsed = started.elapsed();
            return Ok((
                SurfaceCandidates {
                    contact_pairs: pairs,
                    moving,
                    envelope,
                    transfer_time: Some(elapsed),
                },
                scene_cache_hit,
                elapsed,
            ));
        }
    }

    async fn surface_candidate_pairs_two_pass(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        local_b_from_local_a: Mat4,
        cpu_candidates: Option<CpuCandidates<'_>>,
    ) -> Result<(SurfaceCandidates, bool, Duration)> {
        let started = Instant::now();
        let triangles_a = a.prepared.mesh.triangle_count() as u64;
        let triangles_b = b.prepared.mesh.triangle_count() as u64;
        let fallback = |reason, scene_hit| {
            let cpu = cpu_candidates.ok_or_else(|| {
                Error::GpuExecution("Surface pair count exceeds the GPU traversal budget".into())
            })?;
            count_surface_pair_pass_refusal(reason);
            Ok((SurfaceCandidates::raw((cpu.pairs)()), scene_hit, started.elapsed()))
        };
        // The raw count dispatch cannot report u32 wrap. Its worst-case
        // count must fit even when a caller explicitly requests this path.
        if triangles_a.saturating_mul(triangles_b) > u64::from(u32::MAX) {
            return fallback(1, false);
        }
        if cpu_candidates.is_some_and(|cpu| !cpu.pass_forced)
            && surface_pair_pass_too_loose(a, b, local_b_from_local_a)
        {
            return fallback(2, false);
        }
        let (scene, scene_cache_hit) = self.resident_scene(a, b)?;
        let state = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute surface-pair state"),
                contents: bytemuck::cast_slice(&[0_u32; 4]),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });
        let state_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute surface-pair state readback"),
            size: size_of::<[u32; 4]>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_pairs = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute surface-pair count dummy"),
            size: size_of::<[u32; 2]>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let count_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute surface-pair count params"),
                contents: bytemuck::bytes_of(&GpuSurfacePairParams::new(
                    a,
                    b,
                    scene.root_b,
                    0,
                    false,
                    local_b_from_local_a,
                )),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let layout = self.surface_pairs_pipeline.get_bind_group_layout(0);
        let count_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute surface-pair count bind group"),
            layout: &layout,
            entries: &[
                binding(0, &count_params),
                scene.vertices.binding(1),
                scene.triangles.binding(2),
                scene.nodes.binding(3),
                scene.triangle_order.binding(4),
                binding(5, &state),
                binding(6, &dummy_pairs),
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute surface-pair count commands"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute surface-pair count pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_pairs_pipeline);
            pass.set_bind_group(0, &count_bind_group, &[]);
            pass.dispatch_workgroups(
                (a.prepared.mesh.triangle_count() as u32).div_ceil(WORKGROUP_SIZE),
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&state, 0, &state_readback, 0, size_of::<[u32; 4]>() as u64);
        let submission = self.queue.submit([encoder.finish()]);
        let state_slice = state_readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        state_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        receiver
            .await
            .map_err(|_| Error::GpuExecution("surface-pair count callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let state_view = state_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let count_state = *bytemuck::from_bytes::<[u32; 4]>(&state_view);
        drop(state_view);
        state_readback.unmap();
        if count_state[2] != 0 {
            return Err(Error::GpuExecution(
                "surface-pair BVH traversal exceeded its shader stack".into(),
            ));
        }
        let pair_count = count_state[0];
        if u64::from(pair_count) > surface_pair_pass_budget(triangles_a + triangles_b) {
            return fallback(1, scene_cache_hit);
        }
        if pair_count == 0 {
            let elapsed = started.elapsed();
            let mut candidates = SurfaceCandidates::raw(Vec::new());
            candidates.transfer_time = Some(elapsed);
            return Ok((candidates, scene_cache_hit, elapsed));
        }

        let pair_bytes = u64::from(pair_count) * size_of::<[u32; 2]>() as u64;
        let binding_limit = self.device.limits().max_storage_buffer_binding_size;
        if pair_bytes > binding_limit || pair_bytes > self.device.limits().max_buffer_size {
            return Err(Error::GpuExecution(format!(
                "surface-pair output requires {pair_bytes} bytes, adapter limit is {}",
                binding_limit.min(self.device.limits().max_buffer_size)
            )));
        }
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute surface-pair output"),
            size: pair_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let output_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute surface-pair output readback"),
            size: pair_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&state, 0, bytemuck::cast_slice(&[0_u32; 4]));
        let emit_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute surface-pair emit params"),
                contents: bytemuck::bytes_of(&GpuSurfacePairParams::new(
                    a,
                    b,
                    scene.root_b,
                    pair_count,
                    true,
                    local_b_from_local_a,
                )),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let emit_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute surface-pair emit bind group"),
            layout: &layout,
            entries: &[
                binding(0, &emit_params),
                scene.vertices.binding(1),
                scene.triangles.binding(2),
                scene.nodes.binding(3),
                scene.triangle_order.binding(4),
                binding(5, &state),
                binding(6, &output),
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute surface-pair emit commands"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute surface-pair emit pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_pairs_pipeline);
            pass.set_bind_group(0, &emit_bind_group, &[]);
            pass.dispatch_workgroups(
                (a.prepared.mesh.triangle_count() as u32).div_ceil(WORKGROUP_SIZE),
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &output_readback, 0, pair_bytes);
        encoder.copy_buffer_to_buffer(&state, 0, &state_readback, 0, size_of::<[u32; 4]>() as u64);
        let submission = self.queue.submit([encoder.finish()]);
        let output_slice = output_readback.slice(..);
        let state_slice = state_readback.slice(..);
        let (output_sender, output_receiver) = oneshot::channel();
        output_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = output_sender.send(result);
        });
        let (state_sender, state_receiver) = oneshot::channel();
        state_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = state_sender.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.finish(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        output_receiver
            .await
            .map_err(|_| Error::GpuExecution("surface-pair output callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        state_receiver
            .await
            .map_err(|_| Error::GpuExecution("surface-pair state callback was dropped".into()))?
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let state_view = state_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let emit_state = *bytemuck::from_bytes::<[u32; 4]>(&state_view);
        drop(state_view);
        state_readback.unmap();
        if emit_state[0] != pair_count || emit_state[2] != 0 {
            return Err(Error::GpuExecution(format!(
                "surface-pair emission wrote {} of {pair_count} pairs (overflow={})",
                emit_state[0], emit_state[2]
            )));
        }
        let output_view = output_slice
            .get_mapped_range()
            .map_err(|error| Error::GpuExecution(error.to_string()))?;
        let mut pairs: Vec<_> = bytemuck::cast_slice::<u8, [u32; 2]>(&output_view)
            .iter()
            .map(|pair| (pair[0], pair[1]))
            .collect();
        drop(output_view);
        output_readback.unmap();
        pairs.sort_unstable();
        pairs.dedup();
        scene.trace_surface_candidate_churn(&pairs, &[], &[]);
        let elapsed = started.elapsed();
        let mut candidates = SurfaceCandidates::raw(pairs);
        candidates.transfer_time = Some(elapsed);
        Ok((candidates, scene_cache_hit, elapsed))
    }

    fn operand_a_field(
        &self,
        a: &PreparedInstance<'_>,
        grid: GridSpec,
        request: BooleanRequest,
        output_bytes: u64,
    ) -> Option<(GpuFieldKey, GpuShared<ResidentField>, bool)> {
        if request.operation != crate::BooleanOperation::Difference {
            return None;
        }
        let key = GpuFieldKey::world(a, grid, request.fill_rule_a);
        if let Some(field) = self.field_cache.lock().get(key) {
            return Some((key, field, true));
        }
        let field = GpuShared::new(ResidentField {
            buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident operand-A field"),
                size: output_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            byte_size: output_bytes as usize,
        });
        Some((key, field, false))
    }

    fn operand_b_local_field(
        &self,
        b: &PreparedInstance<'_>,
        grid: GridSpec,
        request: BooleanRequest,
        output_bytes: u64,
    ) -> Option<(GpuFieldKey, GpuShared<ResidentField>, bool)> {
        if request.operation != crate::BooleanOperation::Difference {
            return None;
        }
        let key = GpuFieldKey::local(b, grid, request.fill_rule_b);
        if let Some(field) = self.field_cache.lock().get(key) {
            return Some((key, field, true));
        }
        let field = GpuShared::new(ResidentField {
            buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident local operand-B field"),
                size: output_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            byte_size: output_bytes as usize,
        });
        Some((key, field, false))
    }

    async fn evaluate<'a>(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        grid: GridSpec,
        request: BooleanRequest,
        readback_consumer: Option<&'a mut ReadbackConsumer<'a>>,
    ) -> Result<GpuFieldExecution> {
        let direct_mapped = readback_consumer.is_some();
        let GpuDispatchExecution {
            field,
            active_cells,
            mut scratch,
            wall_time,
            kernel_time,
            transfer_time,
            scene_cache_hit,
            gpu_resident_bytes,
            gpu_entry_count,
            field_cache_hits,
            field_cache_misses,
            gpu_field_resident_bytes,
            gpu_field_entry_count,
            scratch_cache_hit,
            ..
        } = self
            .dispatch(
                a,
                b,
                grid,
                request,
                GpuDispatchOptions {
                    readback_field: true,
                    profile: true,
                    retain_surface_mask: false,
                    readback_consumer,
                },
            )
            .await?;
        if field.is_none() && !direct_mapped {
            return Err(Error::GpuExecution(
                "field dispatch completed without a readback result".into(),
            ));
        }
        drop(
            scratch
                .take()
                .expect("completed GPU dispatch must retain its scratch buffers"),
        );
        let (gpu_scratch_resident_bytes, gpu_scratch_entry_count) = self.scratch_metrics();
        Ok(GpuFieldExecution {
            field,
            active_cells,
            wall_time,
            kernel_time,
            transfer_time,
            scene_cache_hit,
            gpu_resident_bytes,
            gpu_entry_count,
            field_cache_hits,
            field_cache_misses,
            gpu_field_resident_bytes,
            gpu_field_entry_count,
            scratch_cache_hit,
            gpu_scratch_resident_bytes,
            gpu_scratch_entry_count,
        })
    }

    async fn dispatch(
        &self,
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        grid: GridSpec,
        request: BooleanRequest,
        options: GpuDispatchOptions<'_>,
    ) -> Result<GpuDispatchExecution> {
        let GpuDispatchOptions {
            readback_field,
            profile,
            retain_surface_mask,
            readback_consumer,
        } = options;
        let started = Instant::now();
        let direct_mapped = readback_field && readback_consumer.is_some();
        let (scene, scene_cache_hit) = self.resident_scene(a, b)?;
        let local_b_grid = make_bounds_grid(b.prepared.mesh.bounds(), request.resolution);
        let output_bytes = (grid.sample_count() * size_of::<f32>()) as u64;
        let use_surface_cell_mask = self.uses_surface_cell_mask(grid);
        let allocate_surface_cell_mask =
            use_surface_cell_mask || self.compact_surface_readback || retain_surface_mask;
        let surface_bytes = if allocate_surface_cell_mask {
            (grid.cell_word_count() * size_of::<u32>()) as u64
        } else {
            size_of::<u32>() as u64
        };
        let limit = self.device.limits().max_storage_buffer_binding_size;
        if output_bytes > limit || surface_bytes > limit {
            return Err(Error::GpuExecution(format!(
                "materialization buffers require {output_bytes} field bytes and {surface_bytes} surface-mask bytes, adapter binding limit is {limit}"
            )));
        }
        let operand_a_field = self.operand_a_field(a, grid, request, output_bytes);
        let operand_b_field = self.operand_b_local_field(b, local_b_grid, request, output_bytes);
        let full_region = GridRegion::full(grid);
        let candidate_region = GridRegion::around_bounds(grid, b.world_bounds);
        let use_difference_region = self.difference_region_dispatch
            && request.operation == crate::BooleanOperation::Difference
            && request.fill_rule_a == FillRule::EvenOdd
            && request.fill_rule_b == FillRule::EvenOdd
            && grid.sample_count() >= self.difference_region_min_samples
            && operand_a_field.is_some()
            && operand_b_field.is_some()
            && candidate_region.sample_count() < full_region.sample_count();
        let main_region = if use_difference_region {
            candidate_region
        } else {
            full_region
        };
        let params = GpuParams::new(a, b, grid, local_b_grid, main_region, request, scene.root_b);
        let cache_a_required = operand_a_field.as_ref().is_some_and(|(_, _, hit)| !hit);
        let cache_b_required = operand_b_field.as_ref().is_some_and(|(_, _, hit)| !hit);
        let cache_chunk_count = cache_dispatch_chunk_count(grid.sample_count());
        let cache_workgroup_count = cache_dispatch_workgroup_count(grid.sample_count());
        let cache_completion = (cache_a_required || cache_b_required).then(|| {
            CacheBuildCompletion::new(
                &self.device,
                (u32::from(cache_a_required) + u32::from(cache_b_required)) * cache_workgroup_count,
            )
        });
        let pass_count = 1
            + u32::from(cache_a_required) * cache_chunk_count
            + u32::from(cache_b_required) * cache_chunk_count
            + u32::from(readback_field && use_surface_cell_mask);
        let timestamp_query_count = (self.timestamp_queries && profile).then_some(pass_count * 2);

        let acquired = self
            .scratch_pool
            .lock()
            .acquire(output_bytes, surface_bytes);
        let (buffers, generation, scratch_cache_hit) = if let Some((buffers, generation)) = acquired
        {
            (buffers, generation, true)
        } else {
            let buffers = GpuScratchBuffers::new(
                &self.device,
                output_bytes,
                surface_bytes,
                timestamp_query_count,
            );
            let generation = self.scratch_pool.lock().register_new(buffers.byte_size());
            (buffers, generation, false)
        };
        let mut scratch =
            GpuScratchLease::new(buffers, GpuShared::clone(&self.scratch_pool), generation);
        if scratch.timestamp_query_count() != timestamp_query_count {
            scratch.timestamp =
                timestamp_query_count.map(|count| TimestampResources::new(&self.device, count));
            scratch.reconcile_size();
        }
        self.queue
            .write_buffer(&scratch.params, 0, bytemuck::bytes_of(&params));

        let main_pipeline = if operand_a_field.is_some() && operand_b_field.is_some() {
            &self.cached_ab_pipeline
        } else {
            &self.full_pipeline
        };
        let main_layout = main_pipeline.get_bind_group_layout(0);
        let mut main_entries = vec![
            binding(0, &scratch.params),
            scene.vertices.binding(1),
            scene.triangles.binding(2),
            scene.nodes.binding(3),
            scene.triangle_order.binding(4),
            binding(5, &scratch.output),
        ];
        if let Some((_, field, _)) = &operand_a_field {
            main_entries.push(binding(6, &field.buffer));
        }
        if let Some((_, field, _)) = &operand_b_field {
            main_entries.push(binding(7, &field.buffer));
        }
        let main_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute field bind group"),
            layout: &main_layout,
            entries: &main_entries,
        });
        let surface_bind_group = (readback_field && use_surface_cell_mask).then(|| {
            let layout = self.surface_cells_pipeline.get_bind_group_layout(0);
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute surface-cell classifier bind group"),
                layout: &layout,
                entries: &[
                    binding(0, &scratch.params),
                    binding(5, &scratch.output),
                    binding(9, &scratch.surface_cells),
                ],
            })
        });
        let cache_a_chunks =
            operand_a_field
                .as_ref()
                .filter(|(_, _, hit)| !hit)
                .map(|(_, field, _)| {
                    self.cache_dispatch_chunks(
                        &self.cache_a_pipeline,
                        "BoolCompute operand-A cache chunk",
                        params,
                        &scene,
                        &field.buffer,
                        &cache_completion
                            .as_ref()
                            .expect("a required cache build must track completion")
                            .counter,
                    )
                });
        let cache_b_chunks =
            operand_b_field
                .as_ref()
                .filter(|(_, _, hit)| !hit)
                .map(|(_, field, _)| {
                    self.cache_dispatch_chunks(
                        &self.cache_b_pipeline,
                        "BoolCompute local operand-B cache chunk",
                        params,
                        &scene,
                        &field.buffer,
                        &cache_completion
                            .as_ref()
                            .expect("a required cache build must track completion")
                            .counter,
                    )
                });

        let timestamp = scratch.timestamp.as_ref();
        let workgroups = (main_region.sample_count().max(1) as u32).div_ceil(WORKGROUP_SIZE);
        let mut timestamp_offset = 0;
        for (label, pipeline, chunks) in [
            (
                "BoolCompute operand-A cache pass",
                &self.cache_a_pipeline,
                cache_a_chunks.as_deref().unwrap_or_default(),
            ),
            (
                "BoolCompute local operand-B cache pass",
                &self.cache_b_pipeline,
                cache_b_chunks.as_deref().unwrap_or_default(),
            ),
        ] {
            for chunk in chunks {
                let mut cache_encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
                {
                    let timestamp_writes =
                        timestamp
                            .as_ref()
                            .map(|timestamp| wgpu::ComputePassTimestampWrites {
                                query_set: &timestamp.query_set,
                                beginning_of_pass_write_index: Some(timestamp_offset),
                                end_of_pass_write_index: Some(timestamp_offset + 1),
                            });
                    let mut pass = cache_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes,
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &chunk.bind_group, &[]);
                    pass.dispatch_workgroups(chunk.workgroups, 1, 1);
                }
                self.queue.submit([cache_encoder.finish()]);
                timestamp_offset += 2;
            }
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute field commands"),
            });
        if use_difference_region {
            let cached_a = &operand_a_field
                .as_ref()
                .expect("affected-region dispatch requires cached operand A")
                .1
                .buffer;
            encoder.copy_buffer_to_buffer(cached_a, 0, &scratch.output, 0, output_bytes);
        }
        {
            let timestamp_writes =
                timestamp
                    .as_ref()
                    .map(|timestamp| wgpu::ComputePassTimestampWrites {
                        query_set: &timestamp.query_set,
                        beginning_of_pass_write_index: Some(timestamp_offset),
                        end_of_pass_write_index: Some(timestamp_offset + 1),
                    });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute Boolean field pass"),
                timestamp_writes,
            });
            pass.set_pipeline(main_pipeline);
            pass.set_bind_group(0, &main_bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        timestamp_offset += 2;
        if let Some(surface_bind_group) = &surface_bind_group {
            let timestamp_writes =
                timestamp
                    .as_ref()
                    .map(|timestamp| wgpu::ComputePassTimestampWrites {
                        query_set: &timestamp.query_set,
                        beginning_of_pass_write_index: Some(timestamp_offset),
                        end_of_pass_write_index: Some(timestamp_offset + 1),
                    });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute surface-cell classifier pass"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.surface_cells_pipeline);
            pass.set_bind_group(0, surface_bind_group, &[]);
            pass.dispatch_workgroups(
                (u32::try_from(grid.cell_word_count()).unwrap_or(u32::MAX))
                    .div_ceil(WORKGROUP_SIZE),
                1,
                1,
            );
            drop(pass);
            encoder.copy_buffer_to_buffer(
                &scratch.surface_cells,
                0,
                &scratch.surface_readback,
                0,
                surface_bytes,
            );
        }
        if readback_field {
            encoder.copy_buffer_to_buffer(&scratch.output, 0, &scratch.readback, 0, output_bytes);
        }
        if let Some(timestamp) = &timestamp {
            encoder.resolve_query_set(
                &timestamp.query_set,
                0..timestamp.query_count,
                &timestamp.resolve,
                0,
            );
            encoder.copy_buffer_to_buffer(
                &timestamp.resolve,
                0,
                &timestamp.readback,
                0,
                u64::from(timestamp.query_count) * size_of::<u64>() as u64,
            );
        }
        if let Some(completion) = &cache_completion {
            encoder.copy_buffer_to_buffer(
                &completion.counter,
                0,
                &completion.readback,
                0,
                size_of::<u32>() as u64,
            );
        }

        let submission = self.queue.submit([encoder.finish()]);
        let output_receiver = readback_field.then(|| {
            let output_slice = scratch.readback.slice(..);
            let (output_sender, output_receiver) = oneshot::channel();
            output_slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = output_sender.send(result);
            });
            output_receiver
        });
        let surface_receiver = (readback_field && use_surface_cell_mask).then(|| {
            let slice = scratch.surface_readback.slice(..);
            let (sender, receiver) = oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            receiver
        });
        let timestamp_receiver = timestamp.as_ref().map(|timestamp| {
            let slice = timestamp.readback.slice(..);
            let (sender, receiver) = oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            receiver
        });
        let cache_completion_receiver = cache_completion.as_ref().map(|completion| {
            let slice = completion.readback.slice(..);
            let (sender, receiver) = oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            receiver
        });
        let wait_for_cache_build = cache_a_required || cache_b_required;
        let completion_receiver = ((profile || wait_for_cache_build)
            && output_receiver.is_none()
            && surface_receiver.is_none()
            && timestamp_receiver.is_none()
            && cache_completion_receiver.is_none())
        .then(|| {
            let (sender, receiver) = oneshot::channel();
            self.queue.on_submitted_work_done(move || {
                let _ = sender.send(());
            });
            receiver
        });

        // Only the scratch buffers outlive this call.
        let pending = readback_field.then(|| crate::gpu_pending_map::PendingMap::new(&scratch.readback));
        let pending_surface =
            surface_receiver.is_some().then(|| crate::gpu_pending_map::PendingMap::new(&scratch.surface_readback));
        let pending_timestamp = timestamp
            .as_ref()
            .map(|timestamp| crate::gpu_pending_map::PendingMap::new(&timestamp.readback));
        #[cfg(not(target_arch = "wasm32"))]
        if readback_field || profile || wait_for_cache_build {
            self.finish(submission).await?;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = submission;

        if let Some(receiver) = output_receiver {
            receiver
                .await
                .map_err(|_| Error::GpuExecution("field readback callback was dropped".into()))?
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
        }
        if let Some(receiver) = surface_receiver {
            receiver
                .await
                .map_err(|_| {
                    Error::GpuExecution("surface-mask readback callback was dropped".into())
                })?
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
        }
        if let Some(receiver) = timestamp_receiver {
            receiver
                .await
                .map_err(|_| Error::GpuExecution("timestamp callback was dropped".into()))?
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
        }
        if let Some(receiver) = cache_completion_receiver {
            receiver
                .await
                .map_err(|_| Error::GpuExecution("cache completion callback was dropped".into()))?
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
        }
        if let Some(receiver) = completion_receiver {
            receiver
                .await
                .map_err(|_| Error::GpuExecution("submission callback was dropped".into()))?;
        }

        for pending in [pending, pending_surface, pending_timestamp].into_iter().flatten() {
            pending.settled();
        }

        if let Some(completion) = &cache_completion {
            let mapped = completion
                .readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| Error::GpuExecution(error.to_string()))?;
            let completed_workgroups = bytemuck::cast_slice::<u8, u32>(&mapped)[0];
            drop(mapped);
            completion.readback.unmap();
            if completed_workgroups != completion.expected_workgroups {
                return Err(Error::GpuExecution(format!(
                    "invariant-field cache completed {completed_workgroups} of {} workgroups; the GPU command was interrupted",
                    completion.expected_workgroups
                )));
            }
        }

        let mapped_ready_time = started.elapsed();
        let (field, active_cells) = if readback_field {
            consume_mapped_output(&scratch, use_surface_cell_mask, readback_consumer)?
        } else {
            (None, None)
        };
        drop(main_entries);

        let kernel_time = timestamp.as_ref().map(|timestamp| {
            let mapped = timestamp
                .readback
                .slice(..)
                .get_mapped_range()
                .expect("mapped timestamp range must remain readable");
            let ticks = bytemuck::cast_slice::<u8, u64>(&mapped);
            let duration = timestamp_span(ticks, self.queue.get_timestamp_period());
            drop(mapped);
            timestamp.readback.unmap();
            duration
        });
        let wall_time = if direct_mapped {
            mapped_ready_time
        } else {
            started.elapsed()
        };
        let transfer_time = kernel_time
            .map(|kernel| wall_time.saturating_sub(kernel))
            .unwrap_or(wall_time);
        if let Some((key, field, false)) = &operand_a_field {
            self.field_cache
                .lock()
                .insert(*key, GpuShared::clone(field));
        }
        if let Some((key, field, false)) = &operand_b_field {
            self.field_cache
                .lock()
                .insert(*key, GpuShared::clone(field));
        }
        let (gpu_resident_bytes, gpu_entry_count) = {
            let cache = self.scene_cache.lock();
            (cache.resident_bytes, cache.entries.len())
        };
        let (gpu_field_resident_bytes, gpu_field_entry_count) = {
            let cache = self.field_cache.lock();
            (cache.resident_bytes, cache.entries.len())
        };
        let (gpu_scratch_resident_bytes, gpu_scratch_entry_count) = {
            let pool = self.scratch_pool.lock();
            (pool.resident_bytes(), pool.entry_count())
        };
        Ok(GpuDispatchExecution {
            field,
            active_cells,
            scratch: Some(scratch),
            main_region,
            wall_time,
            kernel_time,
            transfer_time,
            scene_cache_hit,
            gpu_resident_bytes,
            gpu_entry_count,
            field_cache_hits: [&operand_a_field, &operand_b_field]
                .into_iter()
                .filter(|field| field.as_ref().is_some_and(|(_, _, hit)| *hit))
                .count() as u64,
            field_cache_misses: [&operand_a_field, &operand_b_field]
                .into_iter()
                .filter(|field| field.as_ref().is_some_and(|(_, _, hit)| !hit))
                .count() as u64,
            gpu_field_resident_bytes,
            gpu_field_entry_count,
            scratch_cache_hit,
            gpu_scratch_resident_bytes,
            gpu_scratch_entry_count,
        })
    }
}

struct CacheDispatchChunk {
    _params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    workgroups: u32,
}

struct CacheBuildCompletion {
    counter: wgpu::Buffer,
    readback: wgpu::Buffer,
    expected_workgroups: u32,
}

impl CacheBuildCompletion {
    fn new(device: &wgpu::Device, expected_workgroups: u32) -> Self {
        let counter = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BoolCompute cache completion counter"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute cache completion readback"),
            size: size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            counter,
            readback,
            expected_workgroups,
        }
    }
}

fn cache_dispatch_ranges(sample_count: usize) -> Vec<(u32, u32)> {
    dispatch_chunk_ranges(sample_count, MAX_CACHE_DISPATCH_SAMPLES)
}

fn cache_dispatch_chunk_count(sample_count: usize) -> u32 {
    cache_dispatch_ranges(sample_count).len() as u32
}

fn cache_dispatch_workgroup_count(sample_count: usize) -> u32 {
    cache_dispatch_ranges(sample_count)
        .into_iter()
        .map(|(_, count)| count.div_ceil(WORKGROUP_SIZE))
        .sum()
}

fn dispatch_chunk_ranges(sample_count: usize, max_chunk_samples: usize) -> Vec<(u32, u32)> {
    let chunk_size = max_chunk_samples.max(1);
    (0..sample_count)
        .step_by(chunk_size)
        .map(|base| {
            let count = (sample_count - base).min(chunk_size);
            (base as u32, count as u32)
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GridRegion {
    origin: [u32; 3],
    dimensions: [u32; 3],
}

impl GridRegion {
    fn full(grid: GridSpec) -> Self {
        Self {
            origin: [0; 3],
            dimensions: grid.dimensions,
        }
    }

    fn empty() -> Self {
        Self {
            origin: [0; 3],
            dimensions: [0; 3],
        }
    }

    fn around_bounds(grid: GridSpec, bounds: Bounds) -> Self {
        // Outside a bounded even/odd cutter, difference has the same sign as
        // A. Flooring the first lattice coordinate and ceiling the last keeps
        // every corner of every extraction cell intersecting the root bounds;
        // a second explicit halo would only add cells that cannot contain B.
        let Some(intersection) = grid.bounds.intersection(bounds) else {
            return Self::empty();
        };
        let mut origin = [0; 3];
        let mut dimensions = [0; 3];
        for axis in 0..3 {
            let last_grid_index = (grid.dimensions[axis] - 1) as f32;
            let first = ((intersection.min[axis] - grid.bounds.min[axis]) / grid.step[axis])
                .floor()
                .clamp(0.0, last_grid_index) as u32;
            let last = ((intersection.max[axis] - grid.bounds.min[axis]) / grid.step[axis])
                .ceil()
                .clamp(0.0, last_grid_index) as u32;
            origin[axis] = first;
            dimensions[axis] = last - first + 1;
        }
        Self { origin, dimensions }
    }

    fn sample_count(self) -> usize {
        self.dimensions
            .into_iter()
            .map(|dimension| dimension as usize)
            .product()
    }

    fn union(self, other: Self) -> Self {
        if self.sample_count() == 0 {
            return other;
        }
        if other.sample_count() == 0 {
            return self;
        }
        let mut origin = [0; 3];
        let mut dimensions = [0; 3];
        for axis in 0..3 {
            origin[axis] = self.origin[axis].min(other.origin[axis]);
            let end = self.origin[axis]
                .saturating_add(self.dimensions[axis])
                .max(other.origin[axis].saturating_add(other.dimensions[axis]));
            dimensions[axis] = end - origin[axis];
        }
        Self { origin, dimensions }
    }

    /// Every cell with at least one corner inside this sample region.
    fn affected_cells(self, grid: GridSpec) -> Self {
        if self.sample_count() == 0 {
            return Self::empty();
        }
        let mut origin = [0; 3];
        let mut dimensions = [0; 3];
        for axis in 0..3 {
            let cell_count = grid.dimensions[axis].saturating_sub(1);
            let first = self.origin[axis].saturating_sub(1).min(cell_count);
            let end = self.origin[axis]
                .saturating_add(self.dimensions[axis])
                .min(cell_count);
            origin[axis] = first;
            dimensions[axis] = end.saturating_sub(first);
        }
        Self { origin, dimensions }
    }
}

fn surface_cell_sample(field: &[f32], grid: GridSpec, cell_index: u32) -> SurfaceCellSample {
    let [width, height, _] = grid.dimensions;
    let cell_width = width - 1;
    let cell_height = height - 1;
    let index = cell_index as usize;
    let x = index % cell_width as usize;
    let y = (index / cell_width as usize) % cell_height as usize;
    let z = index / (cell_width as usize * cell_height as usize);
    let width = width as usize;
    let layer = width * height as usize;
    let base = z * layer + y * width + x;
    SurfaceCellSample {
        distances: [
            field[base],
            field[base + 1],
            field[base + width],
            field[base + width + 1],
            field[base + layer],
            field[base + layer + 1],
            field[base + layer + width],
            field[base + layer + width + 1],
        ],
    }
}

fn surface_cell_is_active(sample: SurfaceCellSample) -> bool {
    let first_inside = sample.distances[0] < 0.0;
    sample
        .distances
        .iter()
        .skip(1)
        .any(|&distance| (distance < 0.0) != first_inside)
}

fn surface_cell_samples_equal(a: SurfaceCellSample, b: SurfaceCellSample) -> bool {
    a.distances
        .iter()
        .zip(b.distances)
        .all(|(a, b)| a.to_bits() == b.to_bits())
}

fn update_surface_cell_pages(
    cells: &mut BTreeMap<u32, SurfaceCellSample>,
    field: &[f32],
    grid: GridSpec,
    region: GridRegion,
) -> Result<(Vec<GpuSurfaceCellUpdate>, Vec<u32>)> {
    let mut updates = Vec::new();
    let mut removals = Vec::new();
    if region.sample_count() == 0 {
        return Ok((updates, removals));
    }
    let cell_dimensions = grid.dimensions.map(|dimension| dimension.saturating_sub(1));
    let [cell_width, cell_height, _] = cell_dimensions;
    for z in region.origin[2]..region.origin[2] + region.dimensions[2] {
        for y in region.origin[1]..region.origin[1] + region.dimensions[1] {
            for x in region.origin[0]..region.origin[0] + region.dimensions[0] {
                let index = z as usize * cell_width as usize * cell_height as usize
                    + y as usize * cell_width as usize
                    + x as usize;
                let cell_index = u32::try_from(index).map_err(|_| {
                    Error::InvalidOutput("incremental cell index exceeds u32::MAX".to_owned())
                })?;
                let sample = surface_cell_sample(field, grid, cell_index);
                if surface_cell_is_active(sample) {
                    let changed = cells
                        .get(&cell_index)
                        .is_none_or(|previous| !surface_cell_samples_equal(*previous, sample));
                    if changed {
                        cells.insert(cell_index, sample);
                        updates.push(GpuSurfaceCellUpdate {
                            cell_index,
                            distances: sample.distances,
                        });
                    }
                } else if cells.remove(&cell_index).is_some() {
                    removals.push(cell_index);
                }
            }
        }
    }
    Ok((updates, removals))
}

fn cell_index_in_region(cell_index: u32, grid: GridSpec, region: GridRegion) -> bool {
    let [width, height, _] = grid.dimensions.map(|dimension| dimension - 1);
    let index = cell_index as usize;
    let x = (index % width as usize) as u32;
    let y = ((index / width as usize) % height as usize) as u32;
    let z = (index / (width as usize * height as usize)) as u32;
    [x, y, z].into_iter().enumerate().all(|(axis, value)| {
        value >= region.origin[axis]
            && value < region.origin[axis].saturating_add(region.dimensions[axis])
    })
}

fn surface_mask_contains(mask: &[u32], cell_index: u32) -> bool {
    let word = cell_index as usize / u32::BITS as usize;
    let bit = cell_index % u32::BITS;
    mask.get(word)
        .is_some_and(|packed| packed & (1_u32 << bit) != 0)
}

fn update_surface_cell_pages_masked(
    cells: &mut BTreeMap<u32, SurfaceCellSample>,
    field: &[f32],
    active_mask: &[u32],
    grid: GridSpec,
    region: GridRegion,
) -> Result<(Vec<GpuSurfaceCellUpdate>, Vec<u32>)> {
    if region.sample_count() == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if active_mask.len() != grid.cell_word_count() {
        return Err(Error::InvalidOutput(format!(
            "incremental surface mask has {} words, expected {}",
            active_mask.len(),
            grid.cell_word_count()
        )));
    }
    let removals = cells
        .keys()
        .copied()
        .filter(|&cell_index| {
            cell_index_in_region(cell_index, grid, region)
                && !surface_mask_contains(active_mask, cell_index)
        })
        .collect::<Vec<_>>();
    for cell_index in &removals {
        cells.remove(cell_index);
    }

    let mut updates = Vec::new();
    for (word_index, &packed) in active_mask.iter().enumerate() {
        let mut remaining = packed;
        while remaining != 0 {
            let bit = remaining.trailing_zeros();
            remaining &= remaining - 1;
            let index = word_index * u32::BITS as usize + bit as usize;
            if index >= grid.cell_count() {
                break;
            }
            let cell_index = u32::try_from(index).map_err(|_| {
                Error::InvalidOutput("incremental cell index exceeds u32::MAX".to_owned())
            })?;
            if !cell_index_in_region(cell_index, grid, region) {
                continue;
            }
            let sample = surface_cell_sample(field, grid, cell_index);
            let changed = cells
                .get(&cell_index)
                .is_none_or(|previous| !surface_cell_samples_equal(*previous, sample));
            if changed {
                cells.insert(cell_index, sample);
                updates.push(GpuSurfaceCellUpdate {
                    cell_index,
                    distances: sample.distances,
                });
            }
        }
    }
    Ok((updates, removals))
}

fn apply_field_region(
    field: &mut [f32],
    values: &[f32],
    grid: GridSpec,
    region: GridRegion,
) -> Result<()> {
    if values.len() != region.sample_count() {
        return Err(Error::InvalidOutput(format!(
            "incremental field region has {} samples, expected {}",
            values.len(),
            region.sample_count()
        )));
    }
    let [width, height, _] = grid.dimensions.map(|value| value as usize);
    let row_width = region.dimensions[0] as usize;
    let mut source = 0;
    for z in region.origin[2] as usize..(region.origin[2] + region.dimensions[2]) as usize {
        for y in region.origin[1] as usize..(region.origin[1] + region.dimensions[1]) as usize {
            let destination = z * width * height + y * width + region.origin[0] as usize;
            field[destination..destination + row_width]
                .copy_from_slice(&values[source..source + row_width]);
            source += row_width;
        }
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSurfaceCellRecord {
    cell_index: u32,
    distances: [f32; 8],
}

struct CompactSurfaceReadback {
    cells: Option<(Vec<u32>, Vec<SurfaceCellSample>)>,
    active_cell_count: Option<usize>,
    capacity: Option<usize>,
    copied_bytes: usize,
}

struct RenderEmissionSubmission {
    submit_time: Duration,
    triangle_soup: bool,
    surface_cell_capacity: usize,
    vertex_capacity: usize,
    index_capacity: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    dimensions_operation: [u32; 4],
    dispatch_base: [u32; 4],
    dispatch_region_dimensions: [u32; 4],
    grid_min: [f32; 4],
    grid_step: [f32; 4],
    roots_fill: [u32; 4],
    local_b_grid_min: [f32; 4],
    local_b_grid_step: [f32; 4],
    local_from_world_a: [[f32; 4]; 4],
    local_from_world_b: [[f32; 4]; 4],
    scales: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSurfacePairParams {
    triangle_count_a: u32,
    root_b: u32,
    capacity: u32,
    emit: u32,
    local_b_from_local_a: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSurfaceCompactPairParams {
    counts0: [u32; 4],
    counts1: [u32; 4],
    local_b_from_local_a: [[f32; 4]; 4],
    previous_local_b_from_local_a: [[f32; 4]; 4],
    envelope: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSurfacePreviewParams {
    counts0: [u32; 4],
    counts1: [u32; 4],
    world_from_local_a: [[f32; 4]; 4],
    world_from_local_b: [[f32; 4]; 4],
}

impl GpuSurfacePreviewParams {
    fn new(
        a: MeshInstance<'_>,
        b: MeshInstance<'_>,
        selected_vertex_count: usize,
        selected_triangle_count: usize,
        plan: &SurfacePreviewPlan,
        direct_source: bool,
        leaf_triangle_packing: bool,
    ) -> Result<Self> {
        let count = |value: usize, label: &str| {
            u32::try_from(value).map_err(|_| {
                Error::InvalidOutput(format!("Surface preview {label} exceeds u32 capacity"))
            })
        };
        Ok(Self {
            counts0: [
                count(a.mesh.vertex_count(), "A vertex count")?,
                count(
                    a.mesh
                        .vertex_count()
                        .checked_add(b.mesh.vertex_count())
                        .ok_or_else(|| {
                            Error::InvalidOutput("Surface preview vertex count overflow".into())
                        })?,
                    "source vertex count",
                )?,
                count(a.mesh.triangle_count(), "A triangle count")?,
                count(selected_triangle_count, "selected triangle count")?,
            ],
            counts1: [
                count(plan.patch_vertices.len(), "patch vertex count")?,
                count(plan.patch_triangles.len(), "patch triangle count")?,
                count(selected_vertex_count, "selected vertex count")?,
                // Bit 31 stays zero: the shader XORs it into intermediates
                // as a zero the compiler cannot fold (no fused transform).
                u32::from(plan.reverse_a)
                    | (u32::from(plan.reverse_b) << 1)
                    | (u32::from(direct_source) << 2)
                    | (u32::from(leaf_triangle_packing) << 3),
            ],
            world_from_local_a: a.transform.to_cols_array_2d(),
            world_from_local_b: b.transform.to_cols_array_2d(),
        })
    }
}

/// Conservative slack (B-local units) for the GPU surface-pair filters: it
/// covers the rounding of this f32 relative transform and of both world f32
/// transforms that produce the exact predicates' input, so no pair that
/// touches exactly is rejected (`EXACT_BOOLEAN_DESIGN.md` §5).
fn surface_pair_slack(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
    local_b_from_local_a: Mat4,
) -> f32 {
    let magnitude =
        |bounds: Bounds| f64::from(bounds.min.abs().max(bounds.max.abs()).max_element());
    let scale = |transform: Mat4| f64::from(transform.x_axis.truncate().length());
    let (scale_a, scale_b) = (scale(a.world_from_local), scale(b.world_from_local));
    let translation = |transform: Mat4| f64::from(transform.w_axis.truncate().abs().max_element());
    let extent = magnitude(b.prepared.mesh.bounds())
        + magnitude(a.prepared.mesh.bounds()) * scale_a / scale_b
        + (translation(a.world_from_local) + translation(b.world_from_local)) / scale_b
        + translation(local_b_from_local_a);
    // Scale-invariant, with one f32 subnormal-range floor (as on the CPU).
    let slack = extent * 2.0_f64.powi(-17) + f64::from(f32::MIN_POSITIVE);
    if slack.is_finite() {
        slack as f32
    } else {
        f32::MAX
    }
}

impl GpuSurfacePairParams {
    fn new(
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        root_b: u32,
        capacity: u32,
        emit: bool,
        local_b_from_local_a: Mat4,
    ) -> Self {
        Self {
            triangle_count_a: a.prepared.mesh.triangle_count() as u32,
            root_b,
            capacity,
            emit: u32::from(emit),
            local_b_from_local_a: {
                // Row 3 of column 0 is unused by the affine transform; it
                // carries the conservative pair slack.
                let mut matrix = local_b_from_local_a.to_cols_array_2d();
                matrix[0][3] = surface_pair_slack(a, b, local_b_from_local_a);
                matrix
            },
        }
    }
}

impl GpuSurfaceCompactPairParams {
    #[allow(clippy::too_many_arguments)]
    fn new(
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        root_b: u32,
        pair_capacity: u32,
        barrier_a_capacity: u32,
        barrier_b_capacity: u32,
        dirty_a_capacity: u32,
        dirty_b_capacity: u32,
        previous_local_b_from_local_a: Option<Mat4>,
        envelope_radius: Option<f32>,
        local_b_from_local_a: Mat4,
    ) -> Self {
        Self {
            counts0: [
                a.prepared.mesh.triangle_count() as u32,
                root_b,
                pair_capacity,
                barrier_a_capacity,
            ],
            counts1: [
                barrier_b_capacity,
                1 | (u32::from(previous_local_b_from_local_a.is_some()) << 1)
                    | (u32::from(envelope_radius.is_some()) << 2),
                dirty_a_capacity,
                dirty_b_capacity,
            ],
            local_b_from_local_a: local_b_from_local_a.to_cols_array_2d(),
            previous_local_b_from_local_a: previous_local_b_from_local_a
                .unwrap_or(local_b_from_local_a)
                .to_cols_array_2d(),
            envelope: [
                envelope_radius.unwrap_or_default(),
                surface_pair_slack(a, b, local_b_from_local_a),
                0.0,
                0.0,
            ],
        }
    }
}

impl GpuParams {
    fn new(
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        grid: GridSpec,
        local_b_grid: GridSpec,
        main_region: GridRegion,
        request: BooleanRequest,
        root_b: u32,
    ) -> Self {
        Self {
            dimensions_operation: [
                grid.dimensions[0],
                grid.dimensions[1],
                grid.dimensions[2],
                match request.operation {
                    crate::BooleanOperation::Union => 0,
                    crate::BooleanOperation::Difference => 1,
                    crate::BooleanOperation::Intersection => 2,
                },
            ],
            dispatch_base: [
                0,
                main_region.origin[0],
                main_region.origin[1],
                main_region.origin[2],
            ],
            dispatch_region_dimensions: [
                main_region.dimensions[0],
                main_region.dimensions[1],
                main_region.dimensions[2],
                0,
            ],
            grid_min: [grid.bounds.min.x, grid.bounds.min.y, grid.bounds.min.z, 0.0],
            grid_step: [grid.step.x, grid.step.y, grid.step.z, 0.0],
            roots_fill: [
                0,
                root_b,
                fill_rule_value(request.fill_rule_a),
                fill_rule_value(request.fill_rule_b),
            ],
            local_b_grid_min: [
                local_b_grid.bounds.min.x,
                local_b_grid.bounds.min.y,
                local_b_grid.bounds.min.z,
                0.0,
            ],
            local_b_grid_step: [
                local_b_grid.step.x,
                local_b_grid.step.y,
                local_b_grid.step.z,
                0.0,
            ],
            local_from_world_a: a.local_from_world.to_cols_array_2d(),
            local_from_world_b: b.local_from_world.to_cols_array_2d(),
            scales: [a.uniform_scale, b.uniform_scale, 0.0, 0.0],
        }
    }

    fn with_dispatch_base(mut self, base: u32) -> Self {
        self.dispatch_base[0] = base;
        self
    }

    fn sample_count(self) -> usize {
        self.dimensions_operation[..3]
            .iter()
            .map(|dimension| *dimension as usize)
            .product()
    }
}

fn fill_rule_value(fill: FillRule) -> u32 {
    match fill {
        FillRule::EvenOdd => 0,
        FillRule::OrientedSheet => 1,
    }
}

fn mesh_has_vertex_channels(mesh: &Mesh) -> bool {
    let attributes = mesh.attributes();
    attributes.normals.is_some()
        || attributes.tangents.is_some()
        || attributes.tex_coords_0.is_some()
        || attributes.colors_0.is_some()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SceneKey {
    a: MeshFingerprint,
    b: MeshFingerprint,
    source_triangle_mapping: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SurfacePreviewPlanKey {
    a: MeshFingerprint,
    b: MeshFingerprint,
    transform_a: [u32; 16],
    transform_b: [u32; 16],
    operation: crate::BooleanOperation,
    fill_rule_a: FillRule,
    fill_rule_b: FillRule,
}

impl SurfacePreviewPlanKey {
    fn new(a: MeshInstance<'_>, b: MeshInstance<'_>, request: BooleanRequest) -> Self {
        Self {
            a: a.mesh.fingerprint(),
            b: b.mesh.fingerprint(),
            transform_a: a.transform.to_cols_array().map(f32::to_bits),
            transform_b: b.transform.to_cols_array().map(f32::to_bits),
            operation: request.operation,
            fill_rule_a: request.fill_rule_a,
            fill_rule_b: request.fill_rule_b,
        }
    }
}

struct SurfacePreviewPlanCacheEntry {
    plan: GpuShared<SurfacePreviewPlan>,
    output: Option<CachedSurfaceBake>,
    byte_size: usize,
    last_used: u64,
}

#[derive(Clone)]
struct CachedSurfaceBake {
    mesh: Mesh,
    triangle_provenance: TriangleProvenanceMap,
    topology: TopologyReport,
}

impl CachedSurfaceBake {
    fn byte_size(&self) -> usize {
        self.mesh.byte_size() + self.triangle_provenance.len() * size_of::<TriangleProvenance>()
    }
}

struct SurfacePreviewPlanCache {
    entries: HashMap<SurfacePreviewPlanKey, SurfacePreviewPlanCacheEntry>,
    temporal_key: Option<SurfacePreviewPlanKey>,
    capacity_bytes: usize,
    resident_bytes: usize,
    clock: u64,
}

impl SurfacePreviewPlanCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            temporal_key: None,
            capacity_bytes,
            resident_bytes: 0,
            clock: 0,
        }
    }

    fn get_plan(&mut self, key: SurfacePreviewPlanKey) -> Option<GpuShared<SurfacePreviewPlan>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(&key)?;
        entry.last_used = self.clock;
        Some(GpuShared::clone(&entry.plan))
    }

    fn get_bake(
        &mut self,
        key: SurfacePreviewPlanKey,
    ) -> Option<(GpuShared<SurfacePreviewPlan>, Option<CachedSurfaceBake>)> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(&key)?;
        entry.last_used = self.clock;
        Some((GpuShared::clone(&entry.plan), entry.output.clone()))
    }

    fn insert(&mut self, key: SurfacePreviewPlanKey, plan: GpuShared<SurfacePreviewPlan>) {
        self.insert_impl(key, plan, false);
    }

    /// Retains only the latest genuinely moving plan in addition to ordinary
    /// exact-result entries. A continuous pose stream otherwise pins a fresh
    /// multi-megabyte classification/patch allocation on every frame until
    /// the byte-capacity LRU finally turns over. Keeping the newest temporal
    /// key still makes an immediate stationary repeat an exact cache hit while
    /// allowing the allocator to recycle the previous moving plan on the next
    /// frame.
    fn insert_temporal(&mut self, key: SurfacePreviewPlanKey, plan: GpuShared<SurfacePreviewPlan>) {
        if let Some(previous) = self.temporal_key.take()
            && previous != key
        {
            self.remove(previous);
        }
        self.temporal_key = Some(key);
        self.insert_impl(key, plan, true);
    }

    fn insert_impl(
        &mut self,
        key: SurfacePreviewPlanKey,
        plan: GpuShared<SurfacePreviewPlan>,
        temporal: bool,
    ) {
        let byte_size = plan.byte_size();
        if self.capacity_bytes == 0 || byte_size > self.capacity_bytes {
            if temporal && self.temporal_key == Some(key) {
                self.temporal_key = None;
            }
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        if let Some(previous) = self.entries.remove(&key) {
            self.resident_bytes = self.resident_bytes.saturating_sub(previous.byte_size);
        }
        self.resident_bytes = self.resident_bytes.saturating_add(byte_size);
        self.entries.insert(
            key,
            SurfacePreviewPlanCacheEntry {
                plan,
                output: None,
                byte_size,
                last_used: self.clock,
            },
        );
        while self.resident_bytes > self.capacity_bytes {
            let Some((&oldest, _)) = self.entries.iter().min_by_key(|(_, entry)| entry.last_used)
            else {
                break;
            };
            if let Some(entry) = self.entries.remove(&oldest) {
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.byte_size);
                if self.temporal_key == Some(oldest) {
                    self.temporal_key = None;
                }
            }
        }
    }

    fn remove(&mut self, key: SurfacePreviewPlanKey) {
        if let Some(entry) = self.entries.remove(&key) {
            self.resident_bytes = self.resident_bytes.saturating_sub(entry.byte_size);
        }
        if self.temporal_key == Some(key) {
            self.temporal_key = None;
        }
    }

    fn metrics(&self) -> (usize, usize) {
        (self.resident_bytes, self.entries.len())
    }

    fn set_output(&mut self, key: SurfacePreviewPlanKey, output: CachedSurfaceBake) {
        let output_bytes = output.byte_size();
        if let Some(entry) = self.entries.get_mut(&key) {
            let previous_bytes = entry
                .output
                .as_ref()
                .map_or(0, CachedSurfaceBake::byte_size);
            if entry
                .byte_size
                .saturating_sub(previous_bytes)
                .saturating_add(output_bytes)
                > self.capacity_bytes
            {
                return;
            }
            entry.byte_size = entry
                .byte_size
                .saturating_sub(previous_bytes)
                .saturating_add(output_bytes);
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(previous_bytes)
                .saturating_add(output_bytes);
            entry.output = Some(output);
        }
        while self.resident_bytes > self.capacity_bytes {
            let Some((&oldest, _)) = self.entries.iter().min_by_key(|(_, entry)| entry.last_used)
            else {
                break;
            };
            if let Some(entry) = self.entries.remove(&oldest) {
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.byte_size);
                if self.temporal_key == Some(oldest) {
                    self.temporal_key = None;
                }
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.temporal_key = None;
        self.resident_bytes = 0;
        self.clock = self.clock.wrapping_add(1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GpuFieldKey {
    World(GpuWorldFieldKey),
    Local(GpuLocalFieldKey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GpuWorldFieldKey {
    mesh: MeshFingerprint,
    local_from_world: [u32; 16],
    dimensions: [u32; 3],
    grid_min: [u32; 3],
    grid_step: [u32; 3],
    fill_rule: u32,
    uniform_scale: u32,
}

impl GpuFieldKey {
    fn world(a: &PreparedInstance<'_>, grid: GridSpec, fill_rule: FillRule) -> Self {
        Self::World(GpuWorldFieldKey {
            mesh: a.prepared.mesh.fingerprint(),
            local_from_world: a.local_from_world.to_cols_array().map(f32::to_bits),
            dimensions: grid.dimensions,
            grid_min: grid.bounds.min.to_array().map(f32::to_bits),
            grid_step: grid.step.to_array().map(f32::to_bits),
            fill_rule: fill_rule_value(fill_rule),
            uniform_scale: a.uniform_scale.to_bits(),
        })
    }

    fn local(b: &PreparedInstance<'_>, grid: GridSpec, fill_rule: FillRule) -> Self {
        Self::Local(GpuLocalFieldKey {
            mesh: b.prepared.mesh.fingerprint(),
            dimensions: grid.dimensions,
            grid_min: grid.bounds.min.to_array().map(f32::to_bits),
            grid_step: grid.step.to_array().map(f32::to_bits),
            fill_rule: fill_rule_value(fill_rule),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GpuLocalFieldKey {
    mesh: MeshFingerprint,
    dimensions: [u32; 3],
    grid_min: [u32; 3],
    grid_step: [u32; 3],
    fill_rule: u32,
}

struct GpuScratchBuffers {
    params: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    surface_cells: wgpu::Buffer,
    surface_readback: wgpu::Buffer,
    surface_emission: Option<SurfaceEmissionBuffers>,
    render_emission: Option<GpuRenderEmissionBuffers>,
    timestamp: Option<TimestampResources>,
    output_bytes: u64,
    surface_bytes: u64,
}

impl GpuScratchBuffers {
    fn new(
        device: &wgpu::Device,
        output_bytes: u64,
        surface_bytes: u64,
        timestamp_query_count: Option<u32>,
    ) -> Self {
        Self {
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute reusable field parameters"),
                size: size_of::<GpuParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            output: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute reusable GPU field"),
                size: output_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute reusable field readback"),
                size: output_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            surface_cells: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute packed surface cells"),
                size: surface_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            surface_readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute packed surface-cell readback"),
                size: surface_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            surface_emission: None,
            render_emission: None,
            timestamp: timestamp_query_count.map(|count| TimestampResources::new(device, count)),
            output_bytes,
            surface_bytes,
        }
    }

    fn byte_size(&self) -> usize {
        let timestamp_bytes = self
            .timestamp
            .as_ref()
            .map(|timestamp| timestamp.byte_size())
            .unwrap_or(0);
        size_of::<GpuParams>()
            + self.output_bytes as usize * 2
            + self.surface_bytes as usize * 2
            + self
                .surface_emission
                .as_ref()
                .map(SurfaceEmissionBuffers::byte_size)
                .unwrap_or(0)
            + self
                .render_emission
                .as_ref()
                .map(GpuRenderEmissionBuffers::byte_size)
                .unwrap_or(0)
            + timestamp_bytes
    }

    fn timestamp_query_count(&self) -> Option<u32> {
        self.timestamp
            .as_ref()
            .map(|timestamp| timestamp.query_count)
    }
}

struct SurfaceEmissionBuffers {
    state: wgpu::Buffer,
    records: wgpu::Buffer,
    word_offsets: wgpu::Buffer,
    block_offsets: wgpu::Buffer,
    readback: wgpu::Buffer,
    capacity: usize,
    word_count: usize,
    block_count: usize,
    record_bytes: u64,
    offset_bytes: u64,
    block_bytes: u64,
    readback_bytes: u64,
}

impl SurfaceEmissionBuffers {
    fn new(device: &wgpu::Device, capacity: usize, word_count: usize) -> Self {
        debug_assert!(capacity > 0);
        debug_assert!(word_count > 0);
        let capacity_u32 = u32::try_from(capacity).expect("surface capacity must fit in u32");
        let block_count = word_count.div_ceil(WORKGROUP_SIZE as usize);
        let state_words = [0_u32, capacity_u32, 0, 0];
        let state = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BoolCompute surface append state"),
            contents: bytemuck::cast_slice(&state_words),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let record_bytes = (capacity * size_of::<GpuSurfaceCellRecord>()) as u64;
        let offset_bytes = (word_count * size_of::<u32>()) as u64;
        let block_bytes = (block_count * size_of::<u32>()) as u64;
        let readback_bytes = size_of::<[u32; SURFACE_EMISSION_STATE_WORDS]>() as u64 + record_bytes;
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute ordered surface records"),
            size: record_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let word_offsets = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute surface-word offsets"),
            size: offset_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let block_offsets = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute surface-block offsets"),
            size: block_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute single-sync surface readback"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            state,
            records,
            word_offsets,
            block_offsets,
            readback,
            capacity,
            word_count,
            block_count,
            record_bytes,
            offset_bytes,
            block_bytes,
            readback_bytes,
        }
    }

    fn byte_size(&self) -> usize {
        size_of::<[u32; SURFACE_EMISSION_STATE_WORDS]>()
            + self.record_bytes as usize
            + self.offset_bytes as usize
            + self.block_bytes as usize
            + self.readback_bytes as usize
    }

    fn record_offset(&self) -> u64 {
        size_of::<[u32; SURFACE_EMISSION_STATE_WORDS]>() as u64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuRenderLayout {
    triangle_soup: bool,
    surface_cell_capacity: usize,
    vertex_capacity: usize,
    index_capacity: usize,
    cell_word_count: usize,
    cell_block_count: usize,
    edge_count: usize,
    edge_word_count: usize,
    edge_block_count: usize,
    triangle_block_count: usize,
}

struct GpuRenderEmissionBuffers {
    layout: GpuRenderLayout,
    surface_state: wgpu::Buffer,
    cell_word_offsets: wgpu::Buffer,
    cell_block_offsets: wgpu::Buffer,
    edge_words: wgpu::Buffer,
    edge_word_offsets: wgpu::Buffer,
    edge_block_offsets: wgpu::Buffer,
    triangle_counts: wgpu::Buffer,
    triangle_offsets: wgpu::Buffer,
    triangle_block_offsets: wgpu::Buffer,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    soup_edge_ids: Option<wgpu::Buffer>,
    state: wgpu::Buffer,
    state_readback: wgpu::Buffer,
    remap_dispatch: wgpu::Buffer,
}

impl GpuRenderEmissionBuffers {
    fn new(device: &wgpu::Device, layout: GpuRenderLayout) -> Self {
        let surface_state_words = [0_u32, layout.surface_cell_capacity as u32, 0, 0];
        let render_state_words = [
            0_u32,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            layout.vertex_capacity as u32,
            layout.index_capacity as u32,
            0,
            0,
        ];
        let remap_dispatch_words = [0_u32, 1, 1];
        let storage = |label: &'static str, words: usize, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (words * size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        Self {
            layout,
            surface_state: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute render surface state"),
                contents: bytemuck::cast_slice(&surface_state_words),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            }),
            cell_word_offsets: storage(
                "BoolCompute render cell-word offsets",
                layout.cell_word_count,
                wgpu::BufferUsages::empty(),
            ),
            cell_block_offsets: storage(
                "BoolCompute render cell-block offsets",
                layout.cell_block_count,
                wgpu::BufferUsages::empty(),
            ),
            edge_words: storage(
                "BoolCompute render active-edge words",
                layout.edge_word_count,
                wgpu::BufferUsages::COPY_DST,
            ),
            edge_word_offsets: storage(
                "BoolCompute render edge-word offsets",
                layout.edge_word_count,
                wgpu::BufferUsages::empty(),
            ),
            edge_block_offsets: storage(
                "BoolCompute render edge-block offsets",
                layout.edge_block_count,
                wgpu::BufferUsages::empty(),
            ),
            triangle_counts: storage(
                "BoolCompute render triangle counts",
                layout.surface_cell_capacity,
                wgpu::BufferUsages::empty(),
            ),
            triangle_offsets: storage(
                "BoolCompute render triangle offsets",
                layout.surface_cell_capacity,
                wgpu::BufferUsages::empty(),
            ),
            triangle_block_offsets: storage(
                "BoolCompute render triangle-block offsets",
                layout.triangle_block_count,
                wgpu::BufferUsages::empty(),
            ),
            vertices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident render vertices"),
                size: (layout.vertex_capacity * size_of::<[f32; 4]>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            indices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident render indices"),
                size: (layout.index_capacity * size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDEX
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            soup_edge_ids: layout.triangle_soup.then(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute preview triangle-soup lattice-edge IDs"),
                    size: (layout.index_capacity * size_of::<u32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            }),
            state: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute resident indexed-indirect state"),
                contents: bytemuck::cast_slice(&render_state_words),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            }),
            state_readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute reusable resident render count readback"),
                size: size_of::<[u32; RENDER_STATE_WORDS]>() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            remap_dispatch: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute render remap indirect dispatch"),
                contents: bytemuck::cast_slice(&remap_dispatch_words),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            }),
        }
    }

    fn byte_size(&self) -> usize {
        size_of::<[u32; SURFACE_EMISSION_STATE_WORDS]>()
            + self.layout.cell_word_count * size_of::<u32>()
            + self.layout.cell_block_count * size_of::<u32>()
            + self.layout.edge_word_count * size_of::<u32>() * 2
            + self.layout.edge_block_count * size_of::<u32>()
            + self.layout.surface_cell_capacity * size_of::<u32>() * 2
            + self.layout.triangle_block_count * size_of::<u32>()
            + self.layout.vertex_capacity * size_of::<[f32; 4]>()
            + self.layout.index_capacity * size_of::<u32>()
            + self
                .soup_edge_ids
                .as_ref()
                .map_or(0, |_| self.layout.index_capacity * size_of::<u32>())
            + size_of::<[u32; RENDER_STATE_WORDS]>()
            + size_of::<[u32; RENDER_STATE_WORDS]>()
            + size_of::<[u32; REMAP_DISPATCH_WORDS]>()
    }

    fn surface_state_words(&self) -> [u32; SURFACE_EMISSION_STATE_WORDS] {
        [0, self.layout.surface_cell_capacity as u32, 0, 0]
    }

    fn render_state_words(&self) -> [u32; RENDER_STATE_WORDS] {
        [
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            self.layout.vertex_capacity as u32,
            self.layout.index_capacity as u32,
            0,
            0,
        ]
    }
}

struct GpuScratchLease {
    buffers: Option<GpuScratchBuffers>,
    pool: GpuShared<Mutex<GpuScratchPool>>,
    generation: u64,
    tracked_bytes: usize,
}

impl GpuScratchLease {
    fn new(
        buffers: GpuScratchBuffers,
        pool: GpuShared<Mutex<GpuScratchPool>>,
        generation: u64,
    ) -> Self {
        let tracked_bytes = buffers.byte_size();
        Self {
            buffers: Some(buffers),
            pool,
            generation,
            tracked_bytes,
        }
    }

    fn reconcile_size(&mut self) {
        let current_bytes = self
            .buffers
            .as_ref()
            .expect("live scratch lease must retain buffers")
            .byte_size();
        if current_bytes != self.tracked_bytes {
            self.pool
                .lock()
                .resize_lease(self.tracked_bytes, current_bytes);
            self.tracked_bytes = current_bytes;
        }
    }
}

impl std::ops::Deref for GpuScratchLease {
    type Target = GpuScratchBuffers;

    fn deref(&self) -> &Self::Target {
        self.buffers
            .as_ref()
            .expect("live scratch lease must retain buffers")
    }
}

impl std::ops::DerefMut for GpuScratchLease {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buffers
            .as_mut()
            .expect("live scratch lease must retain buffers")
    }
}

impl Drop for GpuScratchLease {
    fn drop(&mut self) {
        self.reconcile_size();
        if let Some(buffers) = self.buffers.take() {
            self.pool
                .lock()
                .release(buffers, self.generation, self.tracked_bytes);
        }
    }
}

struct GpuScratchEntry {
    buffers: GpuScratchBuffers,
    last_used: u64,
}

struct GpuScratchPool {
    entries: Vec<GpuScratchEntry>,
    capacity_bytes: usize,
    idle_bytes: usize,
    leased_bytes: usize,
    leased_count: usize,
    clock: u64,
    generation: u64,
}

impl GpuScratchPool {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            capacity_bytes,
            idle_bytes: 0,
            leased_bytes: 0,
            leased_count: 0,
            clock: 0,
            generation: 0,
        }
    }

    fn acquire(
        &mut self,
        output_bytes: u64,
        surface_bytes: u64,
    ) -> Option<(GpuScratchBuffers, u64)> {
        self.clock = self.clock.wrapping_add(1);
        let index = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.buffers.output_bytes == output_bytes
                    && entry.buffers.surface_bytes == surface_bytes
            })
            .max_by_key(|(_, entry)| entry.last_used)
            .map(|(index, _)| index)?;
        let entry = self.entries.swap_remove(index);
        let byte_size = entry.buffers.byte_size();
        self.idle_bytes = self.idle_bytes.saturating_sub(byte_size);
        self.leased_bytes = self.leased_bytes.saturating_add(byte_size);
        self.leased_count += 1;
        Some((entry.buffers, self.generation))
    }

    fn register_new(&mut self, byte_size: usize) -> u64 {
        self.leased_bytes = self.leased_bytes.saturating_add(byte_size);
        self.leased_count += 1;
        self.generation
    }

    fn resize_lease(&mut self, old_bytes: usize, new_bytes: usize) {
        self.leased_bytes = self
            .leased_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_bytes);
    }

    fn release(&mut self, buffers: GpuScratchBuffers, generation: u64, tracked_bytes: usize) {
        self.clock = self.clock.wrapping_add(1);
        self.leased_bytes = self.leased_bytes.saturating_sub(tracked_bytes);
        self.leased_count = self.leased_count.saturating_sub(1);
        let byte_size = buffers.byte_size();
        if generation != self.generation || byte_size > self.capacity_bytes {
            return;
        }
        self.idle_bytes = self.idle_bytes.saturating_add(byte_size);
        self.entries.push(GpuScratchEntry {
            buffers,
            last_used: self.clock,
        });
        while self.resident_bytes() > self.capacity_bytes {
            let Some((oldest_index, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_used)
            else {
                break;
            };
            let entry = self.entries.swap_remove(oldest_index);
            self.idle_bytes = self.idle_bytes.saturating_sub(entry.buffers.byte_size());
        }
    }

    fn resident_bytes(&self) -> usize {
        self.idle_bytes.saturating_add(self.leased_bytes)
    }

    fn entry_count(&self) -> usize {
        self.entries.len().saturating_add(self.leased_count)
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.idle_bytes = 0;
        self.generation = self.generation.wrapping_add(1);
    }
}

struct ResidentField {
    buffer: wgpu::Buffer,
    byte_size: usize,
}

struct GpuFieldCacheEntry {
    field: GpuShared<ResidentField>,
    last_used: u64,
}

struct GpuFieldCache {
    entries: HashMap<GpuFieldKey, GpuFieldCacheEntry>,
    capacity_bytes: usize,
    resident_bytes: usize,
    clock: u64,
}

impl GpuFieldCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity_bytes,
            resident_bytes: 0,
            clock: 0,
        }
    }

    fn get(&mut self, key: GpuFieldKey) -> Option<GpuShared<ResidentField>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(&key)?;
        entry.last_used = self.clock;
        Some(GpuShared::clone(&entry.field))
    }

    fn insert(&mut self, key: GpuFieldKey, field: GpuShared<ResidentField>) {
        self.clock = self.clock.wrapping_add(1);
        if let Some(previous) = self.entries.remove(&key) {
            self.resident_bytes = self.resident_bytes.saturating_sub(previous.field.byte_size);
        }
        self.resident_bytes = self.resident_bytes.saturating_add(field.byte_size);
        self.entries.insert(
            key,
            GpuFieldCacheEntry {
                field,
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
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.field.byte_size);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.resident_bytes = 0;
    }
}

/// What the Surface preview assembly reads of the operands.
struct SurfaceAssemblySource<'a> {
    vertices: &'a ResidentBuffer,
    triangles: &'a ResidentBuffer,
    source_triangle_mapping: &'a ResidentBuffer,
    leaf_triangle_packing: bool,
}

/// Operand geometry for payload assembly (see
/// `GpuContext::payload_assembly_scene`).
struct PayloadAssemblyScene {
    a: MeshFingerprint,
    a_vertices: u64,
    a_triangles: u64,
    vertex_capacity: u64,
    triangle_capacity: u64,
    vertices: wgpu::Buffer,
    triangles: wgpu::Buffer,
    mapping: wgpu::Buffer,
    b: Option<MeshFingerprint>,
    b_vertices: u64,
    b_triangles: u64,
}

impl PayloadAssemblyScene {
    fn buffers(&self) -> [ResidentBuffer; 3] {
        let row = size_of::<[u32; 4]>() as u64;
        // Bound to the used rows only: the shader takes the source triangle
        // count from the binding's length.
        [
            ResidentBuffer {
                buffer: self.vertices.clone(),
                offset: 0,
                size: ((self.a_vertices + self.b_vertices) * row).max(row),
            },
            ResidentBuffer {
                buffer: self.triangles.clone(),
                offset: 0,
                size: ((self.a_triangles + self.b_triangles) * row).max(row),
            },
            ResidentBuffer {
                buffer: self.mapping.clone(),
                offset: 0,
                size: size_of::<u32>() as u64,
            },
        ]
    }
}

struct ResidentScene {
    vertices: ResidentBuffer,
    triangles: ResidentBuffer,
    source_triangle_mapping: ResidentBuffer,
    nodes: ResidentBuffer,
    #[cfg(not(target_arch = "wasm32"))]
    node_escapes: ResidentBuffer,
    triangle_order: ResidentBuffer,
    surface_compact_pair_capacities: Mutex<[u32; 5]>,
    /// Pair passes of this scene that went over their budget, and the calls
    /// that skip the next attempt: `[envelope refusals, envelope skips,
    /// plain pass refusals, plain pass skips]`.
    surface_pair_backoff: Mutex<[u32; 4]>,
    surface_compact_pair_scratch: Mutex<Option<SurfaceCompactPairScratch>>,
    surface_motion_state: Mutex<Option<SurfaceMotionState>>,
    surface_motion_transform_trace: Mutex<Option<Mat4>>,
    surface_candidate_trace: Mutex<Option<SurfaceCandidateTraceSnapshot>>,
    surface_plan_trace: Mutex<Option<SurfacePlanTraceSnapshot>>,
    root_b: u32,
    leaf_triangle_packing: bool,
    byte_size: usize,
}

#[derive(Clone)]
struct ResidentBuffer {
    buffer: wgpu::Buffer,
    offset: u64,
    size: u64,
}

impl ResidentBuffer {
    fn binding(&self, binding: u32) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.buffer,
                offset: self.offset,
                size: wgpu::BufferSize::new(self.size),
            }),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn immutable_scene_arena_enabled() -> bool {
    !crate::screen_env::is_set("BOOLCOMPUTE_GPU_DISABLE_SCENE_ARENA")
}

#[cfg(target_arch = "wasm32")]
const fn immutable_scene_arena_enabled() -> bool {
    true
}

impl ResidentScene {
    /// Books a pair pass that went over its budget (`slot` 0: the wide
    /// envelope pass, 2: the plain pass) and spaces out the next attempt.
    fn refuse_surface_pairs(&self, slot: usize) {
        let mut backoff = self.surface_pair_backoff.lock();
        backoff[slot] = backoff[slot].saturating_add(1);
        backoff[slot + 1] = (1_u32 << backoff[slot].min(10)) - 1;
    }

    fn upload(device: &wgpu::Device, packed: PackedScene) -> Self {
        let alignment = u64::from(device.limits().min_storage_buffer_offset_alignment);
        let data = [
            bytemuck::cast_slice(packed.vertices.as_slice()),
            bytemuck::cast_slice(packed.triangles.as_slice()),
            bytemuck::cast_slice(packed.source_triangle_mapping.as_slice()),
            bytemuck::cast_slice(packed.nodes.as_slice()),
            bytemuck::cast_slice(packed.node_escapes.as_slice()),
            bytemuck::cast_slice(packed.triangle_order.as_slice()),
        ];
        let (ranges, arena_size) = storage_arena_layout(data.map(<[u8]>::len), alignment);
        let arena = (immutable_scene_arena_enabled()
            && arena_size <= device.limits().max_buffer_size)
            .then(|| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute immutable scene arena"),
                    size: arena_size,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: true,
                });
                {
                    let mut mapped = buffer
                        .slice(..)
                        .get_mapped_range_mut()
                        .expect("a newly created mapped scene arena must be writable");
                    for (source, range) in data.iter().zip(ranges) {
                        let beginning = range.offset as usize;
                        let end = beginning + source.len();
                        mapped.slice(beginning..end).copy_from_slice(source);
                    }
                }
                buffer.unmap();
                buffer
            });
        let resident = |index: usize, label: &'static str| {
            if let Some(arena) = &arena {
                ResidentBuffer {
                    buffer: arena.clone(),
                    offset: ranges[index].offset,
                    size: ranges[index].size,
                }
            } else {
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: data[index],
                    usage: wgpu::BufferUsages::STORAGE,
                });
                ResidentBuffer {
                    buffer,
                    offset: 0,
                    size: data[index].len() as u64,
                }
            }
        };
        let byte_size = arena
            .as_ref()
            .map_or_else(|| packed.byte_size(), |_| arena_size as usize);
        Self {
            vertices: resident(0, "BoolCompute vertices"),
            triangles: resident(1, "BoolCompute triangles"),
            source_triangle_mapping: resident(2, "BoolCompute Surface source triangle mapping"),
            nodes: resident(3, "BoolCompute BVH nodes"),
            #[cfg(not(target_arch = "wasm32"))]
            node_escapes: resident(4, "BoolCompute BVH escape links"),
            triangle_order: resident(5, "BoolCompute triangle order"),
            surface_compact_pair_capacities: Mutex::new([0; 5]),
            surface_pair_backoff: Mutex::new([0; 4]),
            surface_compact_pair_scratch: Mutex::new(None),
            surface_motion_state: Mutex::new(None),
            surface_motion_transform_trace: Mutex::new(None),
            surface_candidate_trace: Mutex::new(None),
            surface_plan_trace: Mutex::new(None),
            root_b: packed.root_b,
            leaf_triangle_packing: packed.leaf_triangle_packing,
            byte_size,
        }
    }

    fn trace_surface_candidate_churn(
        &self,
        pairs: &[(u32, u32)],
        barriers_a: &[u32],
        barriers_b: &[u32],
    ) {
        if !crate::surface::surface_trace_enabled() {
            return;
        }
        let current = SurfaceCandidateTraceSnapshot {
            pairs: pairs.to_vec(),
            barriers_a: barriers_a.to_vec(),
            barriers_b: barriers_b.to_vec(),
        };
        let mut previous = self.surface_candidate_trace.lock();
        if let Some(previous) = previous.as_ref() {
            trace_sorted_set_churn("candidate pairs", &previous.pairs, &current.pairs);
            trace_sorted_set_churn("barrier A", &previous.barriers_a, &current.barriers_a);
            trace_sorted_set_churn("barrier B", &previous.barriers_b, &current.barriers_b);
        }
        *previous = Some(current);
    }

    fn trace_surface_plan_churn(&self, plan: &SurfacePreviewPlan) {
        if !crate::surface::surface_trace_enabled() {
            return;
        }
        let mut patch_sources = plan
            .patch_provenance
            .iter()
            .map(|provenance| {
                (u64::from(matches!(provenance.operand, BooleanOperand::B)) << 32)
                    | u64::from(provenance.source_triangle)
            })
            .collect::<Vec<_>>();
        patch_sources.sort_unstable();
        patch_sources.dedup();
        let current = SurfacePlanTraceSnapshot {
            keep_a: plan.keep_a.clone(),
            keep_b: plan.keep_b.clone(),
            patch_sources,
            patch_triangles: plan.patch_triangles.len(),
        };
        let mut previous = self.surface_plan_trace.lock();
        if let Some(previous) = previous.as_ref() {
            let changed_a = bool_slice_difference_count(&previous.keep_a, &current.keep_a);
            let changed_b = bool_slice_difference_count(&previous.keep_b, &current.keep_b);
            eprintln!(
                "Surface temporal: source selection A current={} changed={changed_a}; B current={} changed={changed_b}",
                current.keep_a.iter().filter(|&&keep| keep).count(),
                current.keep_b.iter().filter(|&&keep| keep).count(),
            );
            trace_sorted_set_churn(
                "patch source triangles",
                &previous.patch_sources,
                &current.patch_sources,
            );
            eprintln!(
                "Surface temporal: patch triangles current={} changed-count={}",
                current.patch_triangles,
                current.patch_triangles.abs_diff(previous.patch_triangles),
            );
        }
        *previous = Some(current);
    }
}

struct SurfaceCandidateTraceSnapshot {
    pairs: Vec<(u32, u32)>,
    barriers_a: Vec<u32>,
    barriers_b: Vec<u32>,
}

struct SurfacePlanTraceSnapshot {
    keep_a: Vec<bool>,
    keep_b: Vec<bool>,
    patch_sources: Vec<u64>,
    patch_triangles: usize,
}

fn bool_slice_difference_count(left: &[bool], right: &[bool]) -> usize {
    left.iter()
        .zip(right)
        .filter(|(left, right)| left != right)
        .count()
        + left.len().abs_diff(right.len())
}

#[cfg(not(target_arch = "wasm32"))]
fn surface_candidate_envelope_enabled() -> bool {
    !crate::screen_env::is_set("BOOLCOMPUTE_SURFACE_DISABLE_CANDIDATE_ENVELOPE")
}

#[cfg(target_arch = "wasm32")]
const fn surface_candidate_envelope_enabled() -> bool {
    true
}

fn surface_candidate_envelope_contains(
    envelope: &SurfaceCandidateEnvelope,
    transform: Mat4,
) -> bool {
    same_linear_transform(envelope.center, transform)
        && (envelope.center.w_axis.truncate() - transform.w_axis.truncate())
            .abs()
            .max_element()
            <= envelope.radius
}

fn surface_candidate_envelope_radius(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
    local_b_from_local_a: Mat4,
) -> f32 {
    // Purely relative to the operands' extent, as on the CPU: an absolute
    // floor of one unit made the envelope of a millimetre-scale model hold
    // nearly every pair (`EXACT_BOOLEAN_DESIGN.md`, Section 23).
    crate::surface::candidate_envelope_radius(
        a.prepared.bounds.transformed(local_b_from_local_a),
        b.prepared.bounds,
    )
}

fn filter_surface_candidate_envelope(
    a: &PreparedInstance<'_>,
    b: &PreparedInstance<'_>,
    local_b_from_local_a: Mat4,
    envelope: &[(u32, u32)],
) -> (Vec<(u32, u32)>, Vec<u32>, Vec<u32>) {
    let slack = surface_pair_slack(a, b, local_b_from_local_a);
    let evaluate = |(triangle_a, triangle_b): (u32, u32)| {
        let triangle_a_vertices = a
            .prepared
            .mesh
            .triangle_vertices(triangle_a)
            .map(|vertex| local_b_from_local_a.transform_point3(vertex));
        let triangle_b_vertices = b.prepared.mesh.triangle_vertices(triangle_b);
        let bounds_a =
            triangle_a_vertices
                .into_iter()
                .fold(Bounds::empty(), |mut bounds, vertex| {
                    bounds.include_point(vertex);
                    bounds
                });
        let bounds_b =
            triangle_b_vertices
                .into_iter()
                .fold(Bounds::empty(), |mut bounds, vertex| {
                    bounds.include_point(vertex);
                    bounds
                });
        let magnitude = bounds_a
            .min
            .abs()
            .max(bounds_a.max.abs())
            .max(bounds_b.min.abs().max(bounds_b.max.abs()))
            .max_element();
        let inflation = crate::Vec3::splat((1.0 + magnitude) * 4.0 * f32::EPSILON + slack);
        let bounds_a = Bounds::new(bounds_a.min - inflation, bounds_a.max + inflation);
        bounds_a.intersection(bounds_b).map(|_| {
            (
                (triangle_a, triangle_b),
                surface_triangles_may_contact(triangle_a_vertices, triangle_b_vertices, slack),
            )
        })
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let current = envelope
        .par_iter()
        .copied()
        .filter_map(evaluate)
        .collect::<Vec<_>>();
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    let current = envelope
        .iter()
        .copied()
        .filter_map(evaluate)
        .collect::<Vec<_>>();
    let mut pairs = Vec::with_capacity(current.len());
    let mut barriers_a = Vec::new();
    let mut barriers_b = Vec::with_capacity(current.len());
    let mut previous_a = u32::MAX;
    for &((triangle_a, triangle_b), may_contact) in &current {
        if triangle_a != previous_a {
            barriers_a.push(triangle_a);
            previous_a = triangle_a;
        }
        barriers_b.push(triangle_b);
        if may_contact {
            pairs.push((triangle_a, triangle_b));
        }
    }
    barriers_b.sort_unstable();
    barriers_b.dedup();
    (pairs, barriers_a, barriers_b)
}

/// CPU mirror of `may_contact_with_margin` in `surface_pairs_compact.wgsl`
/// (rejection only; conservative for exact contacts, see that shader).
fn surface_triangles_may_contact(a: [crate::Vec3; 3], b: [crate::Vec3; 3], slack: f32) -> bool {
    let coordinate_magnitude = a
        .into_iter()
        .chain(b)
        .map(crate::Vec3::abs)
        .fold(crate::Vec3::ZERO, crate::Vec3::max)
        .max_element();
    let magnitude = 1.0 + coordinate_magnitude;
    let distance_tolerance = magnitude * 1.0e-5 + slack;
    let separated_by_plane = |subject: [crate::Vec3; 3], other: [crate::Vec3; 3]| {
        let e1 = subject[1] - subject[0];
        let e2 = subject[2] - subject[0];
        let normal = e1.cross(e2);
        let normal_length = normal.length();
        if normal_length <= 1.0e-20 {
            return false;
        }
        let extent = other
            .iter()
            .map(|&vertex| (vertex - subject[0]).length())
            .fold(0.0_f32, f32::max);
        let epsilon = normal_length * (1.0e-5 + slack)
            + e1.length() * e2.length() * (extent + slack) * 1.0e-5;
        let distances = other.map(|vertex| normal.dot(vertex - subject[0]));
        distances.into_iter().all(|distance| distance > epsilon)
            || distances.into_iter().all(|distance| distance < -epsilon)
    };
    if separated_by_plane(a, b) || separated_by_plane(b, a) {
        return false;
    }
    let edges_a = [a[1] - a[0], a[2] - a[1], a[0] - a[2]];
    let edges_b = [b[1] - b[0], b[2] - b[1], b[0] - b[2]];
    for edge_a in edges_a {
        for edge_b in edges_b {
            let axis = edge_a.cross(edge_b);
            let axis_length_squared = axis.length_squared();
            if axis_length_squared <= 1.0e-30 {
                continue;
            }
            let axis_error = edge_a.length() * edge_b.length() * magnitude * 1.0e-5;
            let projection_a = a.map(|vertex| axis.dot(vertex));
            let projection_b = b.map(|vertex| axis.dot(vertex));
            let minimum_a = projection_a.into_iter().reduce(f32::min).unwrap();
            let maximum_a = projection_a.into_iter().reduce(f32::max).unwrap();
            let minimum_b = projection_b.into_iter().reduce(f32::min).unwrap();
            let maximum_b = projection_b.into_iter().reduce(f32::max).unwrap();
            let separation = (minimum_b - maximum_a).max(minimum_a - maximum_b);
            if separation > 0.0
                && separation > axis_length_squared.sqrt() * distance_tolerance + axis_error
            {
                return false;
            }
        }
    }
    true
}

fn trace_sorted_set_churn<T: Ord>(label: &str, previous: &[T], current: &[T]) {
    let changed = sorted_set_symmetric_difference_count(previous, current);
    let retained = (previous.len() + current.len() - changed) / 2;
    eprintln!(
        "Surface temporal: {label} current={} retained={retained} changed={changed}",
        current.len(),
    );
}

fn sorted_set_symmetric_difference_count<T: Ord>(left: &[T], right: &[T]) -> usize {
    let (mut left_index, mut right_index, mut changed) = (0, 0, 0);
    while left_index < left.len() && right_index < right.len() {
        match left[left_index].cmp(&right[right_index]) {
            std::cmp::Ordering::Less => {
                left_index += 1;
                changed += 1;
            }
            std::cmp::Ordering::Greater => {
                right_index += 1;
                changed += 1;
            }
            std::cmp::Ordering::Equal => {
                left_index += 1;
                right_index += 1;
            }
        }
    }
    changed + left.len() - left_index + right.len() - right_index
}

struct SurfaceCompactPairScratch {
    pair_capacity: u32,
    barrier_a_capacity: u32,
    barrier_b_capacity: u32,
    dirty_a_capacity: u32,
    dirty_b_capacity: u32,
    barrier_b_mask_words: u32,
    state: wgpu::Buffer,
    output_pairs: wgpu::Buffer,
    output_barriers: wgpu::Buffer,
    barrier_b_mask: wgpu::Buffer,
    output_dirty: wgpu::Buffer,
    dirty_b_mask: wgpu::Buffer,
    readback: wgpu::Buffer,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct SurfaceCandidates {
    contact_pairs: Vec<(u32, u32)>,
    /// The pose continues a moving stream (a compatible motion state was
    /// taken): its plan is cached as temporal.
    moving: bool,
    envelope: Option<SurfaceCandidateEnvelope>,
    transfer_time: Option<Duration>,
}

struct SurfaceCandidateEnvelope {
    center: Mat4,
    radius: f32,
    pairs: Vec<(u32, u32)>,
    barriers_a: Vec<u32>,
    barriers_b: Vec<u32>,
}

struct SurfaceMotionState {
    local_b_from_local_a: Mat4,
    operation: crate::BooleanOperation,
    fill_rule_a: FillRule,
    fill_rule_b: FillRule,
    plan_key: SurfacePreviewPlanKey,
    envelope: Option<SurfaceCandidateEnvelope>,
}

impl SurfaceCandidates {
    fn raw(contact_pairs: Vec<(u32, u32)>) -> Self {
        Self {
            contact_pairs,
            moving: false,
            envelope: None,
            transfer_time: None,
        }
    }

    fn take_envelope(&mut self) -> Option<SurfaceCandidateEnvelope> {
        self.envelope.take()
    }
}

impl SurfaceCompactPairScratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        scene: &ResidentScene,
        pair_capacity: u32,
        barrier_a_capacity: u32,
        barrier_b_capacity: u32,
        dirty_a_capacity: u32,
        dirty_b_capacity: u32,
        barrier_b_mask_words: u32,
    ) -> Self {
        let pair_bytes = u64::from(pair_capacity) * size_of::<[u32; 2]>() as u64;
        let barrier_bytes = (u64::from(barrier_a_capacity) + u64::from(barrier_b_capacity))
            * size_of::<u32>() as u64;
        let dirty_bytes =
            (u64::from(dirty_a_capacity) + u64::from(dirty_b_capacity)) * size_of::<u32>() as u64;
        let mask_bytes = u64::from(barrier_b_mask_words.max(1)) * size_of::<u32>() as u64;
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable compact Surface-pair state"),
            size: size_of::<[u32; 8]>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output_pairs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable compact Surface contact-pair output"),
            size: pair_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let output_barriers = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable compact Surface barrier output"),
            size: barrier_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let barrier_b_mask = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable compact Surface B-barrier mask"),
            size: mask_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output_dirty = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable swept Surface dirty output"),
            size: dirty_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dirty_b_mask = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable swept Surface B mask"),
            size: mask_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable compact Surface-pair readback"),
            size: size_of::<[u32; 8]>() as u64 + pair_bytes + barrier_bytes + dirty_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute reusable compact Surface-pair params"),
            size: size_of::<GpuSurfaceCompactPairParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let entries = vec![
            binding(0, &params),
            scene.vertices.binding(1),
            scene.triangles.binding(2),
            scene.nodes.binding(3),
            scene.triangle_order.binding(4),
            binding(5, &state),
            binding(6, &output_pairs),
            binding(7, &output_barriers),
            binding(8, &barrier_b_mask),
            binding(10, &output_dirty),
            binding(11, &dirty_b_mask),
        ];
        #[cfg(not(target_arch = "wasm32"))]
        let entries = {
            let mut entries = entries;
            entries.push(scene.node_escapes.binding(9));
            entries
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute reusable compact Surface-pair bind group"),
            layout,
            entries: &entries,
        });
        Self {
            pair_capacity,
            barrier_a_capacity,
            barrier_b_capacity,
            dirty_a_capacity,
            dirty_b_capacity,
            barrier_b_mask_words,
            state,
            output_pairs,
            output_barriers,
            barrier_b_mask,
            output_dirty,
            dirty_b_mask,
            readback,
            params,
            bind_group,
        }
    }

    fn byte_size(&self) -> usize {
        size_of::<[u32; 8]>()
            + size_of::<GpuSurfaceCompactPairParams>()
            + self.pair_capacity as usize * size_of::<[u32; 2]>() * 2
            + (self.barrier_a_capacity as usize + self.barrier_b_capacity as usize)
                * size_of::<u32>()
                * 2
            + (self.dirty_a_capacity as usize + self.dirty_b_capacity as usize)
                * size_of::<u32>()
                * 2
            + self.barrier_b_mask_words as usize * size_of::<u32>() * 2
    }
}

struct GpuSceneCacheEntry {
    scene: GpuShared<ResidentScene>,
    last_used: u64,
}

struct GpuSceneCache {
    entries: HashMap<SceneKey, GpuSceneCacheEntry>,
    capacity_bytes: usize,
    resident_bytes: usize,
    clock: u64,
}

impl GpuSceneCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity_bytes,
            resident_bytes: 0,
            clock: 0,
        }
    }

    fn get(&mut self, key: SceneKey) -> Option<GpuShared<ResidentScene>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(&key)?;
        entry.last_used = self.clock;
        Some(GpuShared::clone(&entry.scene))
    }

    fn insert(&mut self, key: SceneKey, scene: GpuShared<ResidentScene>) {
        self.clock = self.clock.wrapping_add(1);
        if let Some(previous) = self.entries.remove(&key) {
            self.resident_bytes = self.resident_bytes.saturating_sub(previous.scene.byte_size);
        }
        self.resident_bytes = self.resident_bytes.saturating_add(scene.byte_size);
        self.entries.insert(
            key,
            GpuSceneCacheEntry {
                scene,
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
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.scene.byte_size);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.resident_bytes = 0;
    }
}

struct PackedScene {
    vertices: Vec<[f32; 4]>,
    triangles: Vec<[u32; 4]>,
    source_triangle_mapping: Vec<u32>,
    nodes: Vec<PackedBvhNode>,
    node_escapes: Vec<u32>,
    triangle_order: Vec<u32>,
    root_b: u32,
    leaf_triangle_packing: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn assign_bvh_escape_links(
    nodes: &[PackedBvhNode],
    node_index: u32,
    escape: u32,
    node_escapes: &mut [u32],
) {
    node_escapes[node_index as usize] = escape;
    let node = nodes[node_index as usize];
    if node.is_leaf() {
        return;
    }
    assign_bvh_escape_links(nodes, node.left_or_first, node.right_or_count, node_escapes);
    assign_bvh_escape_links(nodes, node.right_or_count, escape, node_escapes);
}

impl PackedScene {
    fn new(
        a: &PreparedInstance<'_>,
        b: &PreparedInstance<'_>,
        leaf_triangle_packing: bool,
        source_triangle_mapping: bool,
    ) -> Self {
        let vertex_offset_b = a.prepared.mesh.vertex_count() as u32;
        let triangle_offset_b = a.prepared.mesh.triangle_count() as u32;
        let node_offset_b = a.prepared.bvh.nodes.len() as u32;
        let order_offset_b = a.prepared.bvh.triangle_order.len() as u32;
        #[cfg(not(target_arch = "wasm32"))]
        let node_escapes = {
            let mut escapes = vec![u32::MAX; b.prepared.bvh.nodes.len()];
            assign_bvh_escape_links(&b.prepared.bvh.nodes, 0, u32::MAX, &mut escapes);
            escapes
        };
        #[cfg(target_arch = "wasm32")]
        let node_escapes = vec![u32::MAX];

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let vertices = a
            .prepared
            .mesh
            .vertices()
            .par_iter()
            .chain(b.prepared.mesh.vertices().par_iter())
            .map(|vertex| [vertex[0], vertex[1], vertex[2], 0.0])
            .collect();
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let vertices = a
            .prepared
            .mesh
            .vertices()
            .iter()
            .chain(b.prepared.mesh.vertices())
            .map(|vertex| [vertex[0], vertex[1], vertex[2], 0.0])
            .collect();
        let pack_a = |triangle_index: u32| {
            let triangle = a.prepared.mesh.triangles()[triangle_index as usize];
            [triangle[0], triangle[1], triangle[2], triangle_index]
        };
        let pack_b = |triangle_index: u32| {
            let triangle = b.prepared.mesh.triangles()[triangle_index as usize];
            [
                triangle[0] + vertex_offset_b,
                triangle[1] + vertex_offset_b,
                triangle[2] + vertex_offset_b,
                triangle_index,
            ]
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let triangles = if leaf_triangle_packing {
            a.prepared
                .bvh
                .triangle_order
                .par_iter()
                .copied()
                .map(&pack_a)
                .chain(
                    b.prepared
                        .bvh
                        .triangle_order
                        .par_iter()
                        .copied()
                        .map(&pack_b),
                )
                .collect()
        } else {
            (0..a.prepared.mesh.triangle_count() as u32)
                .into_par_iter()
                .map(pack_a)
                .chain(
                    (0..b.prepared.mesh.triangle_count() as u32)
                        .into_par_iter()
                        .map(pack_b),
                )
                .collect()
        };
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let triangles = if leaf_triangle_packing {
            a.prepared
                .bvh
                .triangle_order
                .iter()
                .copied()
                .map(pack_a)
                .chain(b.prepared.bvh.triangle_order.iter().copied().map(pack_b))
                .collect()
        } else {
            (0..a.prepared.mesh.triangle_count() as u32)
                .map(pack_a)
                .chain((0..b.prepared.mesh.triangle_count() as u32).map(pack_b))
                .collect()
        };
        let source_triangle_mapping = if leaf_triangle_packing && source_triangle_mapping {
            let mut mapping =
                vec![u32::MAX; triangle_offset_b as usize + b.prepared.mesh.triangle_count()];
            for (slot, &triangle) in a.prepared.bvh.triangle_order.iter().enumerate() {
                mapping[triangle as usize] = slot as u32;
            }
            for (slot, &triangle) in b.prepared.bvh.triangle_order.iter().enumerate() {
                mapping[triangle_offset_b as usize + triangle as usize] =
                    triangle_offset_b + slot as u32;
            }
            mapping
        } else {
            vec![0]
        };

        let mut nodes = a.prepared.bvh.nodes.clone();
        nodes.extend(b.prepared.bvh.nodes.iter().copied().map(|mut node| {
            if node.right_or_count & LEAF_BIT != 0 {
                node.left_or_first += order_offset_b;
            } else {
                node.left_or_first += node_offset_b;
                node.right_or_count += node_offset_b;
            }
            node
        }));
        let triangle_order = if leaf_triangle_packing {
            vec![0]
        } else {
            a.prepared
                .bvh
                .triangle_order
                .iter()
                .copied()
                .chain(
                    b.prepared
                        .bvh
                        .triangle_order
                        .iter()
                        .map(|triangle| triangle + triangle_offset_b),
                )
                .collect()
        };
        Self {
            vertices,
            triangles,
            source_triangle_mapping,
            nodes,
            node_escapes,
            triangle_order,
            root_b: node_offset_b,
            leaf_triangle_packing,
        }
    }

    fn binding_sizes(&self) -> [(&'static str, usize); 6] {
        [
            ("vertices", self.vertices.len() * size_of::<[f32; 4]>()),
            ("triangles", self.triangles.len() * size_of::<[u32; 4]>()),
            (
                "Surface source triangle mapping",
                self.source_triangle_mapping.len() * size_of::<u32>(),
            ),
            ("BVH nodes", self.nodes.len() * size_of::<PackedBvhNode>()),
            (
                "BVH escape links",
                self.node_escapes.len() * size_of::<u32>(),
            ),
            (
                "triangle order",
                self.triangle_order.len() * size_of::<u32>(),
            ),
        ]
    }

    fn byte_size(&self) -> usize {
        self.binding_sizes()
            .into_iter()
            .map(|(_, bytes)| bytes)
            .sum()
    }
}

struct TimestampResources {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    query_count: u32,
}

impl TimestampResources {
    fn new(device: &wgpu::Device, query_count: u32) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("BoolCompute timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: query_count,
        });
        let size = u64::from(query_count) * size_of::<u64>() as u64;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute timestamp resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute timestamp readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve,
            readback,
            query_count,
        }
    }

    fn byte_size(&self) -> usize {
        self.query_count as usize * size_of::<u64>() * 2
    }
}

struct GpuFieldExecution {
    field: Option<Vec<f32>>,
    active_cells: Option<Vec<u32>>,
    wall_time: Duration,
    kernel_time: Option<Duration>,
    transfer_time: Duration,
    scene_cache_hit: bool,
    gpu_resident_bytes: usize,
    gpu_entry_count: usize,
    field_cache_hits: u64,
    field_cache_misses: u64,
    gpu_field_resident_bytes: usize,
    gpu_field_entry_count: usize,
    scratch_cache_hit: bool,
    gpu_scratch_resident_bytes: usize,
    gpu_scratch_entry_count: usize,
}

struct GpuDispatchExecution {
    field: Option<Vec<f32>>,
    active_cells: Option<Vec<u32>>,
    scratch: Option<GpuScratchLease>,
    main_region: GridRegion,
    wall_time: Duration,
    kernel_time: Option<Duration>,
    transfer_time: Duration,
    scene_cache_hit: bool,
    gpu_resident_bytes: usize,
    gpu_entry_count: usize,
    field_cache_hits: u64,
    field_cache_misses: u64,
    gpu_field_resident_bytes: usize,
    gpu_field_entry_count: usize,
    scratch_cache_hit: bool,
    gpu_scratch_resident_bytes: usize,
    gpu_scratch_entry_count: usize,
}

impl GpuFieldExecution {
    fn update_cache_metrics(&self, cache: &mut CacheMetrics) {
        cache.gpu_scene_hits = self.scene_cache_hit as u64;
        cache.gpu_scene_misses = (!self.scene_cache_hit) as u64;
        cache.gpu_resident_bytes = self.gpu_resident_bytes;
        cache.gpu_entry_count = self.gpu_entry_count;
        cache.gpu_field_hits = self.field_cache_hits;
        cache.gpu_field_misses = self.field_cache_misses;
        cache.gpu_field_resident_bytes = self.gpu_field_resident_bytes;
        cache.gpu_field_entry_count = self.gpu_field_entry_count;
        cache.gpu_scratch_hits = self.scratch_cache_hit as u64;
        cache.gpu_scratch_misses = (!self.scratch_cache_hit) as u64;
        cache.gpu_scratch_resident_bytes = self.gpu_scratch_resident_bytes;
        cache.gpu_scratch_entry_count = self.gpu_scratch_entry_count;
    }
}

impl GpuDispatchExecution {
    fn update_cache_metrics(&self, cache: &mut CacheMetrics) {
        cache.gpu_scene_hits = self.scene_cache_hit as u64;
        cache.gpu_scene_misses = (!self.scene_cache_hit) as u64;
        cache.gpu_resident_bytes = self.gpu_resident_bytes;
        cache.gpu_entry_count = self.gpu_entry_count;
        cache.gpu_field_hits = self.field_cache_hits;
        cache.gpu_field_misses = self.field_cache_misses;
        cache.gpu_field_resident_bytes = self.gpu_field_resident_bytes;
        cache.gpu_field_entry_count = self.gpu_field_entry_count;
        cache.gpu_scratch_hits = self.scratch_cache_hit as u64;
        cache.gpu_scratch_misses = (!self.scratch_cache_hit) as u64;
        cache.gpu_scratch_resident_bytes = self.gpu_scratch_resident_bytes;
        cache.gpu_scratch_entry_count = self.gpu_scratch_entry_count;
    }
}

fn weld_triangle_soup(
    packed_vertices: &[[f32; 4]],
    packed_indices: &[u32],
    packed_edge_ids: &[u32],
) -> Result<Mesh> {
    // One welded vertex per lattice edge, in ascending edge order. Corners
    // are sorted as (edge, soup vertex) keys instead of going through an
    // ordered map; vertices, triangles and checks are the same.
    let packed_indices = &packed_indices[..packed_indices.len() / 3 * 3];
    let mut corners = Vec::with_capacity(packed_indices.len());
    for raw_index in packed_indices.iter().copied() {
        if packed_vertices.get(raw_index as usize).is_none() {
            return Err(Error::GpuExecution(
                "triangle-soup preview contains an invalid vertex index".into(),
            ));
        }
        let edge = *packed_edge_ids.get(raw_index as usize).ok_or_else(|| {
            Error::GpuExecution("triangle-soup preview is missing a lattice-edge ID".into())
        })?;
        corners.push((u64::from(edge) << 32) | u64::from(raw_index));
    }
    corners.sort_unstable();
    corners.dedup();
    let mut vertices = Vec::<[f32; 3]>::new();
    let mut welded = vec![u32::MAX; packed_vertices.len()];
    let mut previous_edge = None;
    for key in corners {
        let (edge, raw_index) = ((key >> 32) as u32, key as u32 as usize);
        let vertex = packed_vertices[raw_index];
        let position = [vertex[0], vertex[1], vertex[2]];
        if previous_edge == Some(edge) {
            let existing = vertices.last().expect("a previous edge has a vertex");
            if existing.map(f32::to_bits) != position.map(f32::to_bits) {
                return Err(Error::GpuExecution(
                    "triangle-soup preview disagrees on a lattice-edge position".into(),
                ));
            }
        } else {
            vertices.push(position);
            previous_edge = Some(edge);
        }
        welded[raw_index] = (vertices.len() - 1) as u32;
    }
    let mut triangles = packed_indices
        .chunks_exact(3)
        .map(|triangle| {
            [
                welded[triangle[0] as usize],
                welded[triangle[1] as usize],
                welded[triangle[2] as usize],
            ]
        })
        .collect::<Vec<_>>();
    triangles.sort_unstable_by_key(|triangle| {
        let mut key = *triangle;
        key.sort_unstable();
        key
    });
    Mesh::new(vertices, triangles)
}

#[derive(Clone, Copy)]
struct StorageArenaRange {
    offset: u64,
    size: u64,
}

fn storage_arena_layout(sizes: [usize; 6], alignment: u64) -> ([StorageArenaRange; 6], u64) {
    let alignment = alignment.max(1);
    let mut offset = 0_u64;
    let ranges = sizes.map(|size| {
        offset = offset.div_ceil(alignment) * alignment;
        let range = StorageArenaRange {
            offset,
            size: size as u64,
        };
        offset += size as u64;
        range
    });
    (ranges, offset.div_ceil(4) * 4)
}

fn nonempty_u32_storage(mut values: Vec<u32>) -> Vec<u32> {
    if values.is_empty() {
        values.push(0);
    }
    values
}

/// Packs the two source keep arrays into source-triangle order and records the
/// exclusive selected-triangle count at the beginning of every 32-bit word.
/// The GPU combines this prefix with `countOneBits` to recover stable output
/// triangle IDs without uploading a dense selected-triangle list.
#[cfg(test)]
fn packed_surface_selection(keep_a: &[bool], keep_b: &[bool]) -> (Vec<u32>, Vec<u32>, usize) {
    crate::surface::packed_preview_selection(keep_a, keep_b)
}

fn unpack_triangle_provenance(packed: &[u32; 4]) -> Result<TriangleProvenance> {
    let operand = match packed[0] {
        0 => BooleanOperand::A,
        1 => BooleanOperand::B,
        value => {
            return Err(Error::InvalidOutput(format!(
                "GPU Surface provenance has invalid operand {value}"
            )));
        }
    };
    Ok(TriangleProvenance {
        operand,
        source_triangle: packed[1],
        material_id: (packed[2] != u32::MAX).then_some(packed[2]),
    })
}

fn compact_indexed_surface(vertices: &mut Vec<[f32; 3]>, triangles: &mut [[u32; 3]]) -> Result<()> {
    let mut referenced = vec![false; vertices.len()];
    for triangle in triangles.iter() {
        for &index in triangle {
            let Some(slot) = referenced.get_mut(index as usize) else {
                return Err(Error::InvalidOutput(
                    "GPU Surface output references an invalid vertex".into(),
                ));
            };
            *slot = true;
        }
    }
    let mut remap = vec![u32::MAX; vertices.len()];
    let mut write = 0_usize;
    for read in 0..vertices.len() {
        if !referenced[read] {
            continue;
        }
        remap[read] = u32::try_from(write)
            .map_err(|_| Error::InvalidOutput("GPU Surface exceeds u32 vertices".into()))?;
        vertices[write] = vertices[read];
        write += 1;
    }
    vertices.truncate(write);
    for triangle in triangles {
        *triangle = triangle.map(|index| remap[index as usize]);
    }
    Ok(())
}

fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn timestamp_span(ticks: &[u64], period_nanoseconds: f32) -> Duration {
    let mut pairs = ticks.chunks_exact(2);
    let Some(first) = pairs.next() else {
        return Duration::ZERO;
    };
    let mut beginning = first[0];
    let mut end = first[1];
    for pair in pairs {
        beginning = beginning.min(pair[0]);
        end = end.max(pair[1]);
    }
    let elapsed_ticks = end.saturating_sub(beginning);
    Duration::from_secs_f64(elapsed_ticks as f64 * f64::from(period_nanoseconds) / 1_000_000_000.0)
}

fn render_info_from_state(state: [u32; RENDER_STATE_WORDS]) -> GpuResidentRenderInfo {
    GpuResidentRenderInfo {
        active_surface_cells: state[6] as usize,
        vertices: state[5] as usize,
        indices: state[0] as usize,
        capacity_overflow: state[7] != 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, uv_sphere};

    #[test]
    fn surface_gpu_relative_transform_rejects_only_unrepresentable_ratios() {
        for scale in [1.0e-20, 1.0e20, f32::MAX] {
            let transform = Mat4::from_scale(glam::Vec3::splat(scale));
            let relative = surface_gpu_relative_transform(transform, transform).unwrap();
            assert!(relative.abs_diff_eq(Mat4::IDENTITY, 2.0e-6));
        }

        let tiny = Mat4::from_scale(glam::Vec3::splat(1.0e-20));
        let huge = Mat4::from_scale(glam::Vec3::splat(1.0e20));
        assert!(surface_gpu_relative_transform(huge, tiny).is_none());
        assert!(surface_gpu_relative_transform(tiny, huge).is_none());

        let rotation_a = glam::Quat::from_rotation_y(0.37) * glam::Quat::from_rotation_x(-0.21);
        let rotation_b = glam::Quat::from_rotation_z(-0.42) * glam::Quat::from_rotation_x(0.19);
        let transformed = |scale: f32| {
            (
                Mat4::from_scale_rotation_translation(
                    glam::Vec3::new(-scale, scale, scale),
                    rotation_a,
                    glam::Vec3::ZERO,
                ),
                Mat4::from_scale_rotation_translation(
                    glam::Vec3::splat(scale),
                    rotation_b,
                    glam::Vec3::ZERO,
                ),
            )
        };
        let (reference_a, reference_b) = transformed(1.0);
        let expected = surface_gpu_relative_transform(reference_a, reference_b).unwrap();
        let (extreme_a, extreme_b) = transformed(f32::MAX);
        let extreme = surface_gpu_relative_transform(extreme_a, extreme_b).unwrap();
        assert!(extreme.abs_diff_eq(expected, 3.0e-6));

        let mesh = cube(1.0).unwrap();
        let cpu = Engine::default();
        let (prepared, _) = cpu.prepare(&mesh);
        let tiny_instance = MeshInstance::with_transform(&mesh, tiny);
        let huge_instance = MeshInstance::with_transform(&mesh, huge);
        assert!(
            surface_gpu_relative_transform_for_instances(huge_instance, tiny_instance).is_none(),
            "Backend::Auto must select its robust CPU fallback",
        );
        let prepared_tiny = PreparedInstance::new(tiny_instance, &prepared).unwrap();
        let prepared_huge = PreparedInstance::new(huge_instance, &prepared).unwrap();
        assert!(matches!(
            require_surface_gpu_relative_transform(&prepared_huge, &prepared_tiny),
            Err(Error::GpuExecution(_)),
        ));
    }

    #[test]
    fn immutable_scene_arena_keeps_every_binding_aligned_and_disjoint() {
        let sizes = [16, 511, 4, 1_024, 4, 260];
        let (ranges, total) = storage_arena_layout(sizes, 256);
        for (index, range) in ranges.iter().enumerate() {
            assert_eq!(range.offset % 256, 0);
            assert_eq!(range.size, sizes[index] as u64);
            if let Some(next) = ranges.get(index + 1) {
                assert!(range.offset + range.size <= next.offset);
            }
        }
        assert_eq!(total % 4, 0);
        assert!(ranges.last().unwrap().offset + ranges.last().unwrap().size <= total);
    }

    #[test]
    fn sorted_set_churn_counts_only_entries_that_enter_or_leave() {
        assert_eq!(
            sorted_set_symmetric_difference_count(&[1, 2, 4, 8], &[2, 3, 4, 5, 8]),
            3
        );
        assert_eq!(sorted_set_symmetric_difference_count::<u32>(&[], &[]), 0);
        assert_eq!(sorted_set_symmetric_difference_count(&[1, 2], &[]), 2);
        assert_eq!(sorted_set_symmetric_difference_count(&[], &[1, 2]), 2);
        assert_eq!(
            bool_slice_difference_count(&[true, false, true], &[true, true, false]),
            2
        );
        assert_eq!(bool_slice_difference_count(&[true], &[true, false]), 1);
    }

    #[test]
    fn surface_pair_scratch_reuse_has_capacity_and_hysteresis_guards() {
        assert!(reusable_surface_pair_capacity(1_500, 1_000));
        assert!(reusable_surface_pair_capacity(256, 1));
        assert!(!reusable_surface_pair_capacity(999, 1_000));
        assert!(!reusable_surface_pair_capacity(2_001, 1_000));
        assert!(!reusable_surface_pair_capacity(257, 1));
    }

    #[test]
    fn surface_selection_words_preserve_stable_cross_operand_ranks() {
        let keep_a = [true, false, true, true, false];
        let mut keep_b = vec![false; 31];
        keep_b[0] = true;
        keep_b[27] = true;
        keep_b[30] = true;
        let (words, prefix, selected) = packed_surface_selection(&keep_a, &keep_b);
        assert_eq!(words.len(), 2);
        assert_eq!(prefix, [0, 4]);
        assert_eq!(selected, 6);

        let mut stable_ids = Vec::new();
        for (word_id, &word) in words.iter().enumerate() {
            for bit in 0..32 {
                if word & (1_u32 << bit) != 0 {
                    stable_ids.push((
                        word_id * 32 + bit,
                        prefix[word_id] + (word & ((1_u32 << bit) - 1)).count_ones(),
                    ));
                }
            }
        }
        assert_eq!(
            stable_ids,
            [(0, 0), (2, 1), (3, 2), (5, 3), (32, 4), (35, 5)]
        );
    }

    #[test]
    fn surface_draw_ranges_partition_source_and_patch_operands() {
        let ranges = GpuSurfaceDrawRanges::from_counts(3, 2, 4, 1).unwrap();
        assert_eq!(ranges.for_operand(BooleanOperand::A), &[[0, 9], [15, 27]]);
        assert_eq!(ranges.for_operand(BooleanOperand::B), &[[9, 15], [27, 30]]);
    }

    #[test]
    fn materialized_surface_draw_ranges_preserve_discontiguous_provenance() {
        let provenance = [
            BooleanOperand::A,
            BooleanOperand::A,
            BooleanOperand::B,
            BooleanOperand::A,
            BooleanOperand::B,
            BooleanOperand::B,
        ]
        .map(|operand| TriangleProvenance {
            operand,
            source_triangle: 0,
            material_id: None,
        });
        let ranges =
            GpuSurfaceDrawRanges::from_provenance(Some(&provenance), provenance.len()).unwrap();
        assert_eq!(ranges.for_operand(BooleanOperand::A), &[[0, 6], [9, 12]]);
        assert_eq!(ranges.for_operand(BooleanOperand::B), &[[6, 9], [12, 18]]);
    }

    #[test]
    fn packed_scenes_retain_original_triangle_ids_for_surface_pairs() {
        let a = cube(2.0).unwrap();
        let b = uv_sphere(0.8, 12, 8).unwrap();
        let engine = Engine::default();
        let (prepared_a, _) = engine.prepare(&a);
        let (prepared_b, _) = engine.prepare(&b);
        let instance_a = PreparedInstance::new(MeshInstance::new(&a), &prepared_a).unwrap();
        let instance_b = PreparedInstance::new(MeshInstance::new(&b), &prepared_b).unwrap();

        for packed_leaves in [false, true] {
            let scene = PackedScene::new(&instance_a, &instance_b, packed_leaves, true);
            let mut ids_a: Vec<_> = scene.triangles[..a.triangle_count()]
                .iter()
                .map(|triangle| triangle[3])
                .collect();
            let mut ids_b: Vec<_> = scene.triangles[a.triangle_count()..]
                .iter()
                .map(|triangle| triangle[3])
                .collect();
            ids_a.sort_unstable();
            ids_b.sort_unstable();
            assert_eq!(ids_a, (0..a.triangle_count() as u32).collect::<Vec<_>>());
            assert_eq!(ids_b, (0..b.triangle_count() as u32).collect::<Vec<_>>());
        }
    }

    #[test]
    fn open_operands_never_reuse_temporal_surface_classification() {
        let closed = cube(2.0).unwrap();
        let open = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let engine = Engine::default();
        let (prepared_closed, _) = engine.prepare(&closed);
        let (prepared_open, _) = engine.prepare(&open);
        let instance_closed =
            PreparedInstance::new(MeshInstance::new(&closed), &prepared_closed).unwrap();
        let instance_open =
            PreparedInstance::new(MeshInstance::new(&open), &prepared_open).unwrap();

        assert!(!surface_incremental_classification_eligible(
            &instance_closed,
            &instance_open,
        ));
        assert!(!surface_incremental_classification_eligible(
            &instance_open,
            &instance_closed,
        ));
    }

    #[test]
    fn bvh_escape_links_match_recursive_pruned_traversal() {
        fn recursive(nodes: &[PackedBvhNode], node_index: u32, visited: &mut Vec<u32>) {
            visited.push(node_index);
            let node = nodes[node_index as usize];
            if node.is_leaf() || node_index.is_multiple_of(5) {
                return;
            }
            recursive(nodes, node.left_or_first, visited);
            recursive(nodes, node.right_or_count, visited);
        }

        let mesh = uv_sphere(1.0, 24, 16).unwrap();
        let engine = Engine::default();
        let (prepared, _) = engine.prepare(&mesh);
        let nodes = &prepared.bvh.nodes;
        let mut escapes = vec![u32::MAX; nodes.len()];
        assign_bvh_escape_links(nodes, 0, u32::MAX, &mut escapes);

        let mut expected = Vec::new();
        recursive(nodes, 0, &mut expected);
        let mut actual = Vec::new();
        let mut node_index = 0_u32;
        while node_index != u32::MAX {
            actual.push(node_index);
            let node = nodes[node_index as usize];
            node_index = if node.is_leaf() || node_index.is_multiple_of(5) {
                escapes[node_index as usize]
            } else {
                node.left_or_first
            };
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn timestamp_span_reports_overlapped_critical_path() {
        let duration = timestamp_span(&[10, 30, 20, 40, 35, 50], 1.0);
        assert_eq!(duration, Duration::from_nanos(40));
    }

    #[test]
    fn preview_triangle_stream_crossover_and_cache_are_backend_calibrated() {
        assert_eq!(
            preview_triangle_soup_max_samples(wgpu::Backend::Metal),
            128 * 128 * 128
        );
        assert_eq!(
            preview_triangle_soup_max_samples(wgpu::Backend::BrowserWebGpu),
            64 * 64 * 64
        );
        assert_eq!(
            preview_triangle_soup_max_samples(wgpu::Backend::Vulkan),
            64 * 64 * 64
        );
        assert_eq!(
            GpuEngineBuilder::default().gpu_scratch_capacity_bytes,
            512 * 1024 * 1024
        );
    }

    #[test]
    fn dispatch_chunks_cover_every_sample_once() {
        let ranges = dispatch_chunk_ranges(1_025, 256);
        assert_eq!(
            ranges,
            vec![(0, 256), (256, 256), (512, 256), (768, 256), (1024, 1)]
        );
        assert_eq!(
            ranges
                .iter()
                .map(|(_, count)| usize::try_from(*count).unwrap())
                .sum::<usize>(),
            1_025
        );
    }

    #[test]
    fn invariant_field_commands_are_watchdog_bounded() {
        let sample_count = MAX_CACHE_DISPATCH_SAMPLES * 2 + 17;
        let ranges = cache_dispatch_ranges(sample_count);
        assert_eq!(ranges.len(), 3);
        assert_eq!(ranges[0], (0, MAX_CACHE_DISPATCH_SAMPLES as u32));
        assert_eq!(
            ranges[1],
            (
                MAX_CACHE_DISPATCH_SAMPLES as u32,
                MAX_CACHE_DISPATCH_SAMPLES as u32
            )
        );
        assert_eq!(ranges[2], ((MAX_CACHE_DISPATCH_SAMPLES * 2) as u32, 17));
        assert!(
            ranges
                .iter()
                .all(|(_, count)| *count as usize <= MAX_CACHE_DISPATCH_SAMPLES)
        );
        assert_eq!(
            cache_dispatch_workgroup_count(sample_count),
            (MAX_CACHE_DISPATCH_SAMPLES as u32 / WORKGROUP_SIZE) * 2 + 1
        );
    }

    #[test]
    fn affected_region_includes_intersecting_cell_corners_and_clamps_to_the_grid() {
        let grid = GridSpec {
            dimensions: [101; 3],
            bounds: Bounds::new(glam::Vec3::ZERO, glam::Vec3::splat(100.0)),
            step: glam::Vec3::ONE,
        };
        let region = GridRegion::around_bounds(
            grid,
            Bounds::new(glam::Vec3::splat(40.0), glam::Vec3::splat(50.0)),
        );
        assert_eq!(region.origin, [40; 3]);
        assert_eq!(region.dimensions, [11; 3]);
        assert_eq!(region.sample_count(), 11_usize.pow(3));

        let between_samples = GridRegion::around_bounds(
            grid,
            Bounds::new(glam::Vec3::splat(40.2), glam::Vec3::splat(50.2)),
        );
        assert_eq!(between_samples.origin, [40; 3]);
        assert_eq!(between_samples.dimensions, [12; 3]);

        let outside = GridRegion::around_bounds(
            grid,
            Bounds::new(glam::Vec3::splat(120.0), glam::Vec3::splat(130.0)),
        );
        assert_eq!(outside, GridRegion::empty());

        let covering = GridRegion::around_bounds(
            grid,
            Bounds::new(glam::Vec3::splat(-10.0), glam::Vec3::splat(110.0)),
        );
        assert_eq!(covering, GridRegion::full(grid));
    }

    /// Both reports carry the exact volume, so the audit allows no roundoff.
    #[test]
    fn certified_topology_audit_is_bit_for_bit() {
        let certified = TopologyReport {
            vertex_count: 12,
            triangle_count: 20,
            signed_volume: 2.5,
            ..TopologyReport::default()
        };
        let mut audited = certified.clone();
        assert!(certified_topology_matches_full_audit(&certified, &audited));
        audited.signed_volume = f64::from_bits(2.5_f64.to_bits() + 1);
        assert!(!certified_topology_matches_full_audit(&certified, &audited));
        audited = certified.clone();
        audited.boundary_edges = 1;
        assert!(!certified_topology_matches_full_audit(&certified, &audited));
    }

    /// The ordered-map weld that `weld_triangle_soup` replaced, kept as the
    /// reference for its output.
    fn reference_weld(vertices: &[[f32; 4]], indices: &[u32], edges: &[u32]) -> Option<Mesh> {
        let mut by_edge = BTreeMap::<u32, [f32; 3]>::new();
        let mut triangle_edges = Vec::new();
        for triangle in indices.chunks_exact(3) {
            let mut corner_edges = [0_u32; 3];
            for (corner, raw) in triangle.iter().copied().enumerate() {
                let vertex = vertices.get(raw as usize)?;
                let edge = *edges.get(raw as usize)?;
                let position = [vertex[0], vertex[1], vertex[2]];
                if let Some(existing) = by_edge.insert(edge, position)
                    && existing.map(f32::to_bits) != position.map(f32::to_bits)
                {
                    return None;
                }
                corner_edges[corner] = edge;
            }
            triangle_edges.push(corner_edges);
        }
        let welded = by_edge.values().copied().collect::<Vec<_>>();
        let index_of = by_edge
            .keys()
            .enumerate()
            .map(|(index, edge)| (*edge, index as u32))
            .collect::<HashMap<_, _>>();
        let mut triangles = triangle_edges
            .into_iter()
            .map(|triangle| triangle.map(|edge| index_of[&edge]))
            .collect::<Vec<_>>();
        triangles.sort_unstable_by_key(|triangle| {
            let mut key = *triangle;
            key.sort_unstable();
            key
        });
        Mesh::new(welded, triangles).ok()
    }

    #[test]
    fn triangle_soup_weld_matches_ordered_map_reference() {
        // A strip of quads over a lattice: soup corners share lattice edges.
        let columns = 37_u32;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut edges = Vec::new();
        let mut corner = |edge: u32, indices: &mut Vec<u32>| {
            let x = (edge % 101) as f32 * 0.25;
            let y = (edge / 101) as f32 * 0.5;
            indices.push(vertices.len() as u32);
            vertices.push([x, y, (edge % 7) as f32, 1.0]);
            edges.push(edge * 3 + 1);
        };
        for row in 0..5_u32 {
            for column in 0..columns {
                let at = |r: u32, c: u32| (r * 101 + c) * 13 % 4099;
                let (a, b) = (at(row, column), at(row, column + 1));
                let (c, d) = (at(row + 1, column), at(row + 1, column + 1));
                for edge in [a, b, d, a, d, c] {
                    corner(edge, &mut indices);
                }
            }
        }
        let welded = weld_triangle_soup(&vertices, &indices, &edges).unwrap();
        let reference = reference_weld(&vertices, &indices, &edges).unwrap();
        assert_eq!(welded.vertices(), reference.vertices());
        assert_eq!(welded.triangles(), reference.triangles());

        // A corner that disagrees on a shared edge's position is rejected.
        vertices[4][0] += 1.0;
        assert!(reference_weld(&vertices, &indices, &edges).is_none());
        assert!(weld_triangle_soup(&vertices, &indices, &edges).is_err());
        vertices[4][0] -= 1.0;
        indices[7] = vertices.len() as u32;
        assert!(weld_triangle_soup(&vertices, &indices, &edges).is_err());
    }
}
