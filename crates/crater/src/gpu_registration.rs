//! GPU-resident point-to-surface rigid ICP (`gpu_registration.wgsl`): the
//! [`register_points_to_prepared_surface`] loop with closest points, the
//! exact trimmed selection, robust weights, Horn's rotation and the
//! convergence test all on the GPU. Every iteration of a run is encoded into
//! one submission and one readback returns the transform and the report;
//! converged or failed runs stop launching work through indirect dispatch.
//!
//! The same loop serves proper-similarity ICP
//! ([`GpuPreparedMeshQuery::prepare_similarity_icp`]) and point-to-plane ICP
//! ([`GpuPreparedMeshQuery::prepare_point_to_plane_icp`], the
//! [`register_points_point_to_plane_prepared`] loop: target normals by the
//! CPU's normal policy, |signed plane distance| trimming and weights, and the
//! damped 6x6 normal equations).
//!
//! Precision: f32 closest points and transforms with compensated sums
//! (opaque TwoSum and Dekker products), where the CPU certifies f64 closest
//! points. Point-to-plane rows take the triangle the CPU's f64 rule picks
//! (smallest f64 squared distance, then lowest source triangle) among the
//! GPU's choice and the triangles sharing a vertex with it: f32 distances
//! with error bounds decide where they can, projections certified onto one
//! shared vertex tie exactly as in f64, and only the remaining near-ties
//! replay the CPU's arithmetic in software binary64
//! (`gpu_registration_ties.wgsl`), so samples nearest a shared vertex or
//! edge get the CPU's face normal. Rank, eigengap and reflection
//! tolerances below [`GPU_DEGENERACY_TOLERANCE_FLOOR`] are raised to it.
//! The per-sample provenance of the CPU report is not produced.
//!
//! [`register_points_to_prepared_surface`]: crate::registration::register_points_to_prepared_surface
//! [`register_points_point_to_plane_prepared`]: crate::registration::register_points_point_to_plane_prepared
use futures_channel::oneshot;
use glam::{Mat4, Quat, Vec3};

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::gpu_mesh_query::{GpuPreparedClosestPointBatch, GpuPreparedMeshQuery};
use crate::registration::{
    IcpIteration, IcpTermination, PointToPlaneIcpOptions, PointToPlaneNormalPolicy,
    PointToPlaneSolve,
    ReflectionHandling, RegistrationError, RegistrationPointSet, RigidIcpOptions, RobustKernel,
    point_to_plane_vertex_normals, preflight_point_to_plane, sample_indices, validate_points,
};
use crate::similarity_registration::{
    ScaleBoundHandling, SimilarityError, SimilarityIcpIteration, SimilarityIcpOptions,
    preflight_icp_source_count, similarity_components, validate_icp_source_points,
};

/// Smallest rank, eigengap and reflection tolerance the f32 solve resolves.
pub const GPU_DEGENERACY_TOLERANCE_FLOOR: f64 = 1.0e-6;

/// Iterations encoded per submission; longer runs check for convergence
/// between chunks.
const ITERATIONS_PER_SUBMISSION: usize = 64;
/// Pipelined runs: chunks double from `pipelined_first_chunk` up to this
/// many iterations (point-to-plane runs: `PIPELINE_PLANE_CHUNK_LIMIT`);
/// from `PIPELINE_FLAGGED_CHUNK` on, each ends with a done-flag readback.
const PIPELINE_CHUNK_LIMIT: usize = 8;
/// A point-to-plane iteration costs about twice a rigid one, and such runs
/// usually stop on the step test well before the iteration limit: smaller
/// chunks leave fewer halted iterations queued behind the last flag read
/// (Medium: 15 of 50 iterations encoded instead of 23). Rigid runs, which
/// often run to the limit, keep 8: smaller chunks cost them more
/// submission boundaries than they save.
const PIPELINE_PLANE_CHUNK_LIMIT: usize = 4;
const PIPELINE_FLAGGED_CHUNK: usize = 4;

/// Up to this many samples one workgroup runs everything after the closest
/// points of an iteration (`iteration_fused`): three dispatches per
/// iteration instead of about thirty.
const FUSED_MAX_SAMPLES: usize = 1 << 15;

const STATE_BYTES: u64 = 8 * 16 + 32 * 4 + 16 * 4 + 16;
const RECORD_BYTES: u64 = 64;
const HISTOGRAM_BINS: u64 = 256;
const PARTIAL_STRIDE: u64 = 32;
const MAX_REDUCTION_GROUPS: usize = 1024;

/// Errors of a GPU registration run.
#[derive(Debug)]
pub enum GpuRegistrationError {
    Gpu(GpuMeshAssetError),
    Registration(RegistrationError),
    Similarity(SimilarityError),
}

impl std::fmt::Display for GpuRegistrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Registration(error) => write!(f, "{error:?}"),
            Self::Similarity(error) => write!(f, "{error:?}"),
        }
    }
}

impl std::error::Error for GpuRegistrationError {}

impl From<GpuMeshAssetError> for GpuRegistrationError {
    fn from(error: GpuMeshAssetError) -> Self {
        Self::Gpu(error)
    }
}

impl From<SimilarityError> for GpuRegistrationError {
    fn from(error: SimilarityError) -> Self {
        match error {
            SimilarityError::Registration(error) => Self::Registration(error),
            other => Self::Similarity(other),
        }
    }
}

impl From<RegistrationError> for GpuRegistrationError {
    fn from(error: RegistrationError) -> Self {
        Self::Registration(error)
    }
}

pub type GpuRegistrationResult<T> = Result<T, GpuRegistrationError>;

/// The CPU `RigidIcpReport` without per-sample provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuRigidIcpReport {
    pub termination: IcpTermination,
    pub iterations: Vec<IcpIteration>,
    pub source_point_count: usize,
    pub sampled_point_count: usize,
    pub final_correspondence_count: usize,
    pub final_positive_weight_correspondence_count: usize,
    pub final_zero_weight_correspondence_count: usize,
    pub final_rejected_by_distance: usize,
    pub final_rejected_by_trimming: usize,
    pub initial_root_mean_square_error: f64,
    pub final_root_mean_square_error: f64,
    pub final_median_error: f64,
    pub final_maximum_error: f64,
    pub reflection_candidate_observed: bool,
    pub reflection_indeterminate_observed: bool,
}

impl GpuRigidIcpReport {
    pub fn converged(&self) -> bool {
        self.termination != IcpTermination::MaximumIterations
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GpuRigidIcpResult {
    pub transform: Mat4,
    pub report: GpuRigidIcpReport,
}

/// Only the pipelines of the chosen path are created: browsers compile
/// every pipeline (FXC on Windows takes seconds per registration kernel).
struct Pipelines {
    transform: wgpu::ComputePipeline,
    /// Point-to-plane: the per-sample normals after the closest points.
    normals: Option<wgpu::ComputePipeline>,
    /// Fused runs: `iteration_fused` and `final_fused`.
    fused: Option<[wgpu::ComputePipeline; 2]>,
    /// Multi-dispatch runs.
    multi: Option<MultiPipelines>,
}

struct MultiPipelines {
    gate: wgpu::ComputePipeline,
    select: [wgpu::ComputePipeline; 3],
    histogram: [wgpu::ComputePipeline; 8],
    pick: [wgpu::ComputePipeline; 8],
    moments_a: wgpu::ComputePipeline,
    reduce_a: wgpu::ComputePipeline,
    moments_b: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    final_stats: wgpu::ComputePipeline,
}

/// A prepared GPU ICP run of fixed source samples against a prepared mesh.
/// Similarity-run settings (SIMILARITY pipelines).
#[derive(Clone, Copy, Debug)]
struct SimilaritySettings {
    minimum_scale: f64,
    maximum_scale: f64,
    scale_tolerance: f64,
    clamp: bool,
    correlation_tolerance: f64,
    initial_scale: f64,
    initial_rotation: Quat,
    initial_translation: Vec3,
}

/// Point-to-plane settings (PLANE pipelines).
#[derive(Clone, Copy, Debug)]
struct PlaneSettings {
    normal_policy: PointToPlaneNormalPolicy,
    solve: PointToPlaneSolve,
    damping: f64,
    maximum_rotation_step: f64,
    maximum_translation_step: f64,
    rank_tolerance: f64,
    /// The CPU's `point_to_plane_length_unit` of the query's current
    /// positions (1 after a refit from a GPU buffer); every run start
    /// refreshes it from the query (`PlaneUnit`).
    length_unit: f64,
}

/// The length unit a point-to-plane run's parameters hold, and where it
/// comes from: each run start (`reset`) rewrites the parameters' 1/u word
/// when a refit of `query` changed the unit since, so a run uses the CPU's
/// unit of the positions it reads.
struct PlaneUnit {
    query: GpuPreparedMeshQuery,
    unit: f64,
    /// The iteration and final-pass parameter buffers.
    params: [wgpu::Buffer; 2],
}

/// Byte offset of `Params.inverse_length_unit` (word 31).
const PARAMS_INVERSE_LENGTH_UNIT_OFFSET: u64 = 31 * 4;

/// One registration of a prepared run: its source point count, its samples
/// and their first index in the concatenated sample buffers.
#[derive(Clone, Copy, Debug)]
struct RegistrationRange {
    source_count: usize,
    sample_count: usize,
    base: usize,
}

pub struct GpuPreparedRigidIcp {
    device: GpuMeshDevice,
    options: RigidIcpOptions,
    similarity: Option<SimilaritySettings>,
    plane: Option<PlaneSettings>,
    /// Point-to-plane: follows the query's length unit across refits.
    plane_unit: Option<PlaneUnit>,
    /// One entry per registration; several only for fused runs (a batch).
    registrations: Vec<RegistrationRange>,
    /// Per registration: the initial transform (rotation, translation and
    /// scale of the first queries).
    initial: Vec<(Quat, Vec3, f32)>,
    sample_count: usize,
    // Owns the query and projection buffers the dispatches bind.
    _closest: GpuPreparedClosestPointBatch,
    closest_dispatches: Vec<ClosestDispatch>,
    pipelines: Pipelines,
    // Per pipeline: iteration bind group (and the final-pass one where the
    // parameters differ). Multi-dispatch runs: the G_ indices; fused runs:
    // only the transform's.
    groups: Vec<wgpu::BindGroup>,
    reduce_a_final: Option<wgpu::BindGroup>,
    select_final: Vec<wgpu::BindGroup>,
    /// Fused runs: the iteration and final-pass bind groups.
    fused_groups: Option<[wgpu::BindGroup; 2]>,
    /// Point-to-plane normals: iteration and final-pass bind groups.
    normals_groups: Option<[wgpu::BindGroup; 2]>,
    // Owns the point-to-plane per-sample and normal buffers.
    _plane_buffers: Vec<wgpu::Buffer>,
    state: wgpu::Buffer,
    records: wgpu::Buffer,
    arguments: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Pipelined runs: two small readbacks of every registration's state,
    /// which tell the host between chunks whether the run is done.
    flags: [wgpu::Buffer; 2],
    /// Flag readbacks in flight: (flag buffer, its mapping). A run returns
    /// with its last checks in flight; the next `reset` drains them.
    flag_checks: std::collections::VecDeque<(usize, FlagRead)>,
    /// The first chunk of pipelined runs (0: one submission).
    pipeline: usize,
    initial_arguments: Vec<u32>,
    point_dispatch: (u32, u32),
    /// Point-to-plane `plane_normals`: PLANE_NORMAL_SAMPLES per workgroup.
    normals_dispatch: (u32, u32),
    reduction_groups: u32,
    fused: bool,
}

// Bind group indices in `GpuPreparedRigidIcp::groups`.
const G_TRANSFORM: usize = 0;
const G_GATE: usize = 1;
const G_SELECT: usize = 2; // 3
const G_HISTOGRAM: usize = 5; // 8
const G_PICK: usize = 13; // 8
const G_MOMENTS_A: usize = 21;
const G_REDUCE_A: usize = 22;
const G_MOMENTS_B: usize = 23;
const G_SOLVE: usize = 24;
const G_RESIDUAL: usize = 25;
const G_FINISH: usize = 26;
const G_FINAL_STATS: usize = 27;

/// Samples per `plane_normals` workgroup (`TIE_SLOTS` of
/// `gpu_registration_ties.wgsl`: 256 threads, `TIE_LANES` per sample).
const PLANE_NORMAL_SAMPLES: usize = 32;

// Indirect argument slots.
const SLOT_POINTS: u64 = 0;
const SLOT_GROUPS: u64 = 1;
const SLOT_ONE: u64 = 2;
const SLOT_CLOSEST: u64 = 3;

/// Fused iterations up to `FUSED_MAX_SAMPLES`. In native `screen` builds,
/// `CRATER_ICP_FUSED=0|1` forces either path.
fn fused_iterations(samples: usize) -> bool {
    if let Some(value) = crate::screen_env::var("CRATER_ICP_FUSED") {
        return value != "0";
    }
    samples <= FUSED_MAX_SAMPLES
}

fn kernel_code(kernel: RobustKernel) -> (u32, f32) {
    match kernel {
        RobustKernel::None => (0, 1.0),
        RobustKernel::Huber { delta } => (1, delta as f32),
        RobustKernel::Cauchy { scale } => (2, scale as f32),
        RobustKernel::Tukey { cutoff } => (3, cutoff as f32),
    }
}

/// `trim` as mantissa * 2^-shift (normal f32 in (0, 1]).
fn trim_parts(trim: f32) -> (u32, u32) {
    let bits = trim.to_bits();
    let exponent = (bits >> 23) & 0xff;
    let fraction = bits & 0x7f_ffff;
    if exponent == 0 {
        // Subnormal: fraction * 2^-149.
        (fraction, 149)
    } else {
        (fraction | 0x80_0000, 150 - exponent)
    }
}

impl GpuPreparedMeshQuery {
    /// Prepares GPU point-to-surface ICP of `source_points` onto this mesh
    /// with `options` (validated as on the CPU; the samples are the CPU's
    /// evenly spaced `maximum_samples`).
    pub fn prepare_rigid_icp(
        &self,
        source_points: &[Vec3],
        options: RigidIcpOptions,
    ) -> GpuRegistrationResult<GpuPreparedRigidIcp> {
        let options = options.validate()?;
        validate_points(source_points, RegistrationPointSet::Source)?;
        self.prepare_icp(&[source_points], options, None, None)
    }

    /// Prepares GPU proper-similarity ICP of `source_points` onto this mesh
    /// with `options` (validated as on the CPU), the
    /// `register_points_similarity_to_prepared_surface` loop with a uniform
    /// scale. Per-sample provenance is not produced.
    pub fn prepare_similarity_icp(
        &self,
        source_points: &[Vec3],
        options: SimilarityIcpOptions,
    ) -> GpuRegistrationResult<GpuPreparedSimilarityIcp> {
        let options = options.validate()?;
        preflight_icp_source_count(source_points.len(), options)?;
        validate_icp_source_points(source_points)?;
        let initial = similarity_components(options.initial_transform)?;
        let shared = RigidIcpOptions {
            initial_transform: Mat4::IDENTITY,
            maximum_iterations: options.maximum_iterations,
            minimum_correspondences: options.minimum_correspondences,
            maximum_samples: options.maximum_samples,
            maximum_correspondence_distance: options.maximum_correspondence_distance,
            trim_fraction: options.trim_fraction,
            robust_kernel: options.robust_kernel,
            translation_tolerance: options.translation_tolerance,
            rotation_tolerance_radians: options.rotation_tolerance_radians,
            root_mean_square_tolerance: options.root_mean_square_tolerance,
            reflection_handling: options.reflection_handling,
            degeneracy_tolerance: options.degeneracy_tolerance,
        };
        let settings = SimilaritySettings {
            minimum_scale: options.minimum_scale,
            maximum_scale: options.maximum_scale,
            scale_tolerance: options.scale_tolerance,
            clamp: options.scale_bound_handling == ScaleBoundHandling::Clamp,
            correlation_tolerance: options.positive_scale_correlation_tolerance,
            initial_scale: initial.scale,
            initial_rotation: initial.rotation,
            initial_translation: initial.translation,
        };
        Ok(GpuPreparedSimilarityIcp {
            inner: self.prepare_icp(&[source_points], shared, Some(settings), None)?,
        })
    }

    /// Prepares GPU point-to-plane ICP of `source_points` onto this mesh,
    /// the `register_points_point_to_plane_prepared` loop with `options`
    /// (validated as on the CPU) against a `PreparedRegistrationSurface` of
    /// the same mesh. `vertex_normals` are that mesh's vertex normals
    /// (`Mesh::attributes().normals`), one per vertex, used by the normal
    /// policy; geometric normals come from the query's live positions, so a
    /// [`GpuRefittableMeshQuery`](crate::gpu_mesh_query::GpuRefittableMeshQuery)
    /// refit applies to runs submitted after it (pass the refitted mesh's
    /// vertex normals when preparing). Per-sample provenance is not
    /// produced. The CPU's rank test is kept; in addition, the f32 solve
    /// needs the pivots of the normal equations about the sample mean,
    /// equilibrated to a unit diagonal, above
    /// [`GPU_DEGENERACY_TOLERANCE_FLOOR`].
    pub fn prepare_point_to_plane_icp(
        &self,
        vertex_normals: Option<&[[f32; 3]]>,
        source_points: &[Vec3],
        options: PointToPlaneIcpOptions,
    ) -> GpuRegistrationResult<GpuPreparedPointToPlaneIcp> {
        let (options, _) =
            preflight_point_to_plane(source_points, self.triangle_count(), options)?;
        if vertex_normals.is_some_and(|normals| normals.len() != self.vertex_count()) {
            return Err(RegistrationError::InvalidOptions(
                "point-to-plane vertex normals must have one entry per query vertex",
            )
            .into());
        }
        let rigid = RigidIcpOptions {
            minimum_correspondences: options.rigid.minimum_correspondences.max(6),
            ..options.rigid
        };
        let settings = PlaneSettings {
            normal_policy: options.normal_policy,
            solve: options.solve,
            damping: options.damping,
            maximum_rotation_step: options.maximum_rotation_step_radians,
            maximum_translation_step: options.maximum_translation_step,
            rank_tolerance: options.rank_tolerance,
            length_unit: self.point_to_plane_length_unit(),
        };
        // The policy never reads vertex normals for geometric faces.
        let vertex_normals = vertex_normals
            .filter(|_| options.normal_policy != PointToPlaneNormalPolicy::GeometricFaces);
        Ok(GpuPreparedPointToPlaneIcp {
            inner: self.prepare_icp(
                &[source_points],
                rigid,
                None,
                Some((settings, vertex_normals)),
            )?,
        })
    }

    /// Prepares a batch of GPU point-to-surface ICP runs, one per source in
    /// `sources`, onto this mesh with shared `options` (validated as on the
    /// CPU; the first invalid source's error is returned). Each
    /// registration's result is the one [`Self::prepare_rigid_icp`] of that
    /// source returns. When every source has at most 2^15 samples the batch
    /// is one submission whose dispatches serve all registrations (one
    /// workgroup each in the fused kernels); otherwise its runs are submitted
    /// one after another.
    pub fn prepare_rigid_icp_batch(
        &self,
        sources: &[&[Vec3]],
        options: RigidIcpOptions,
    ) -> GpuRegistrationResult<GpuPreparedRigidIcpBatch> {
        let options = options.validate()?;
        for source_points in sources {
            validate_points(source_points, RegistrationPointSet::Source)?;
        }
        Ok(GpuPreparedRigidIcpBatch {
            batch: self.prepare_batch(sources, options, None)?,
        })
    }

    /// Prepares a batch of GPU point-to-plane ICP runs, one per source in
    /// `sources`, with shared `options` and `vertex_normals` (see
    /// [`Self::prepare_point_to_plane_icp`] and
    /// [`Self::prepare_rigid_icp_batch`]).
    pub fn prepare_point_to_plane_icp_batch(
        &self,
        vertex_normals: Option<&[[f32; 3]]>,
        sources: &[&[Vec3]],
        options: PointToPlaneIcpOptions,
    ) -> GpuRegistrationResult<GpuPreparedPointToPlaneIcpBatch> {
        let mut validated = options;
        for source_points in sources {
            validated = preflight_point_to_plane(source_points, self.triangle_count(), options)?.0;
        }
        let options = validated;
        if vertex_normals.is_some_and(|normals| normals.len() != self.vertex_count()) {
            return Err(RegistrationError::InvalidOptions(
                "point-to-plane vertex normals must have one entry per query vertex",
            )
            .into());
        }
        let rigid = RigidIcpOptions {
            minimum_correspondences: options.rigid.minimum_correspondences.max(6),
            ..options.rigid
        };
        let settings = PlaneSettings {
            normal_policy: options.normal_policy,
            solve: options.solve,
            damping: options.damping,
            maximum_rotation_step: options.maximum_rotation_step_radians,
            maximum_translation_step: options.maximum_translation_step,
            rank_tolerance: options.rank_tolerance,
            length_unit: self.point_to_plane_length_unit(),
        };
        let vertex_normals = vertex_normals
            .filter(|_| options.normal_policy != PointToPlaneNormalPolicy::GeometricFaces);
        Ok(GpuPreparedPointToPlaneIcpBatch {
            batch: self.prepare_batch(sources, rigid, Some((settings, vertex_normals)))?,
        })
    }

    /// One fused run of every source, or (above the fused sample limit, or
    /// in native screens with `CRATER_ICP_FUSED=0`) one run per source.
    fn prepare_batch(
        &self,
        sources: &[&[Vec3]],
        options: RigidIcpOptions,
        plane_target: Option<(PlaneSettings, Option<&[[f32; 3]]>)>,
    ) -> GpuRegistrationResult<IcpBatch> {
        let mut fused = true;
        for source_points in sources {
            let samples = sample_indices(source_points.len(), options.maximum_samples)?.len();
            fused &= fused_iterations(samples);
        }
        let runs = if sources.len() == 1 || (fused && !sources.is_empty()) {
            BatchRuns::Fused(self.prepare_icp(sources, options, None, plane_target)?)
        } else {
            BatchRuns::Separate(
                sources
                    .iter()
                    .map(|source_points| {
                        self.prepare_icp(&[source_points], options, None, plane_target)
                    })
                    .collect::<GpuRegistrationResult<_>>()?,
            )
        };
        Ok(IcpBatch { options, runs })
    }

    /// The uploaded vertex normals: the CPU's normalized f64 normals rounded
    /// to f32, `w` 1 for a usable normal and 0 for a zero or non-finite one.
    fn plane_normal_data(&self, normals: &[[f32; 3]]) -> GpuRegistrationResult<Vec<[f32; 4]>> {
        let data: Vec<[f32; 4]> = point_to_plane_vertex_normals(normals)
            .into_iter()
            .map(|normal| match normal {
                Some([x, y, z]) => [x as f32, y as f32, z as f32, 1.0],
                None => [0.0; 4],
            })
            .collect();
        let bytes = data.len() as u64 * 16;
        let limit = self.device().raw_limits().max_storage_buffer_binding_size as u64;
        if bytes > limit {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "point-to-plane vertex normal bytes",
                required: bytes,
                limit,
            }
            .into());
        }
        Ok(data)
    }

    /// Prepares one run of every source in `sources` (several only for a
    /// fused batch, see [`batch_fused`]) with shared `options`.
    fn prepare_icp(
        &self,
        sources: &[&[Vec3]],
        options: RigidIcpOptions,
        similarity: Option<SimilaritySettings>,
        plane_target: Option<(PlaneSettings, Option<&[[f32; 3]]>)>,
    ) -> GpuRegistrationResult<GpuPreparedRigidIcp> {
        let plane = plane_target.map(|(settings, _)| settings);
        let mut samples: Vec<Vec3> = Vec::new();
        let mut registrations = Vec::with_capacity(sources.len());
        for source_points in sources {
            let indices = sample_indices(source_points.len(), options.maximum_samples)?;
            if indices.len() < options.minimum_correspondences {
                return Err(RegistrationError::InsufficientCorrespondences {
                    required: options.minimum_correspondences,
                    found: indices.len(),
                }
                .into());
            }
            registrations.push(RegistrationRange {
                source_count: source_points.len(),
                sample_count: indices.len(),
                base: samples.len(),
            });
            samples.extend(indices.iter().map(|&i| source_points[i]));
        }
        let largest = registrations
            .iter()
            .map(|registration| registration.sample_count)
            .max()
            .unwrap_or(0);
        let fused = fused_iterations(largest);
        assert!(
            registrations.len() == 1 || fused,
            "batched registration runs are fused"
        );
        let device = self.device().clone();
        device.check_device()?;
        let closest = if plane.is_some() {
            self.prepare_closest_points_with_triangles(&samples)?
        } else {
            self.prepare_closest_points(&samples)?
        };
        let raw = device.raw_device();
        let count = samples.len();
        let limits = device.raw_limits();
        let max = limits.max_compute_workgroups_per_dimension as usize;
        if registrations.len() > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "registration batch size",
                required: registrations.len() as u64,
                limit: max as u64,
            }
            .into());
        }
        // Per-sample kernels: the largest registration's samples in (x, y),
        // the registration in z.
        let groups_total = largest.div_ceil(256);
        let x = groups_total.min(max);
        let y = groups_total.div_ceil(x);
        if y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "registration dispatch dimensions",
                required: y as u64,
                limit: max as u64,
            }
            .into());
        }
        let point_dispatch = (x as u32, y as u32);
        // `plane_normals` spreads each sample over several threads.
        let normal_groups = largest.div_ceil(PLANE_NORMAL_SAMPLES);
        let normals_x = normal_groups.clamp(1, max);
        let normals_y = normal_groups.div_ceil(normals_x).max(1);
        if normals_y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "registration dispatch dimensions",
                required: normals_y as u64,
                limit: max as u64,
            }
            .into());
        }
        let normals_dispatch = (normals_x as u32, normals_y as u32);
        let registration_count = registrations.len() as u64;
        let reduction_groups = groups_total.min(MAX_REDUCTION_GROUPS) as u32;

        let storage = wgpu::BufferUsages::STORAGE;
        let buffer = |label, size: u64, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let packed: Vec<[f32; 4]> = samples.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();
        let source = crate::gpu_kept::KeptDevice::create_buffer_init(
            raw,
            &wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute registration source samples"),
                contents: bytemuck::cast_slice(&packed),
                usage: storage,
            },
        );
        let state = buffer(
            "BoolCompute registration state",
            registration_count * STATE_BYTES,
            storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let keys = buffer("BoolCompute registration keys", count as u64 * 4, storage);
        let histogram = buffer(
            "BoolCompute registration histogram",
            HISTOGRAM_BINS * 4,
            storage,
        );
        let partials = buffer(
            "BoolCompute registration partial sums",
            u64::from(reduction_groups) * PARTIAL_STRIDE * 4,
            storage,
        );
        let records = buffer(
            "BoolCompute registration iteration records",
            registration_count * options.maximum_iterations as u64 * RECORD_BYTES,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        // Point-to-plane: (normal, signed distance) per sample and the
        // normal table; one-entry dummies otherwise.
        let mut plane_buffers = Vec::new();
        let mut has_vertex_normals = false;
        if let Some((_, normals)) = plane_target {
            plane_buffers.push(buffer(
                "BoolCompute registration plane samples",
                count as u64 * 16,
                storage,
            ));
            if let Some(normals) = normals {
                has_vertex_normals = true;
                let data = self.plane_normal_data(normals)?;
                plane_buffers.push(crate::gpu_kept::KeptDevice::create_buffer_init(
                    raw,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("BoolCompute registration plane vertex normals"),
                        contents: bytemuck::cast_slice(&data),
                        usage: storage,
                    },
                ));
            } else {
                plane_buffers.push(buffer("BoolCompute registration plane dummy", 16, storage));
            }
            // Vertex-to-triangle adjacency and the f64 program for the
            // closest-triangle ties (`gpu_registration_ties.wgsl`).
            let (program, ends) = ties_program();
            let mut adjacency = self.ordered_vertex_adjacency(ends.len() + program.len())?;
            adjacency[1] = u32::try_from(adjacency.len())
                .map_err(|_| GpuMeshAssetError::IndexCapacity)?;
            adjacency.extend_from_slice(&ends);
            adjacency.extend_from_slice(&program);
            let bytes = adjacency.len() as u64 * 4;
            let limit = limits.max_storage_buffer_binding_size as u64;
            if bytes > limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource: "point-to-plane triangle adjacency bytes",
                    required: bytes,
                    limit,
                }
                .into());
            }
            plane_buffers.push(crate::gpu_kept::KeptDevice::create_buffer_init(
                raw,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("BoolCompute registration plane triangle adjacency"),
                    contents: bytemuck::cast_slice(&adjacency),
                    usage: storage,
                },
            ));
        } else {
            for _ in 0..3 {
                plane_buffers.push(buffer("BoolCompute registration plane dummy", 16, storage));
            }
        }
        let closest_dispatches = closest_dispatches(&closest);
        // The closest-point slots, then `plane_normals`' slot.
        let slots = SLOT_CLOSEST as usize + closest_dispatches.len() + 1;
        let mut initial_arguments = vec![
            point_dispatch.0,
            point_dispatch.1,
            1,
            reduction_groups,
            1,
            1,
            1,
            1,
            1,
        ];
        for (_, _, (x, y)) in &closest_dispatches {
            initial_arguments.extend([*x, *y, 1]);
        }
        initial_arguments.extend([normals_dispatch.0, normals_dispatch.1, 1]);
        let arguments = buffer(
            "BoolCompute registration indirect arguments",
            slots as u64 * 12,
            storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );
        let readback = buffer(
            "BoolCompute registration readback",
            registration_count * (STATE_BYTES + options.maximum_iterations as u64 * RECORD_BYTES),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let flags = [0, 1].map(|_| {
            buffer(
                "BoolCompute registration done flags",
                registration_count * STATE_BYTES,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
        });
        let tolerance = options
            .degeneracy_tolerance
            .max(GPU_DEGENERACY_TOLERANCE_FLOOR) as f32;
        let (trim_mantissa, trim_shift) = trim_parts(options.trim_fraction);
        let (kernel, kernel_scale) = kernel_code(options.robust_kernel);
        let scale = similarity.unwrap_or(SimilaritySettings {
            minimum_scale: 1.0,
            maximum_scale: 1.0,
            scale_tolerance: 0.0,
            clamp: false,
            correlation_tolerance: 0.0,
            initial_scale: 1.0,
            initial_rotation: Quat::IDENTITY,
            initial_translation: Vec3::ZERO,
        });
        let plane_parameters = plane.unwrap_or(PlaneSettings {
            normal_policy: PointToPlaneNormalPolicy::default(),
            solve: PointToPlaneSolve::default(),
            damping: 0.0,
            maximum_rotation_step: 0.0,
            maximum_translation_step: 0.0,
            rank_tolerance: 0.0,
            length_unit: 1.0,
        });
        let policy = match plane_parameters.normal_policy {
            PointToPlaneNormalPolicy::RequireVertexNormals => 0u32,
            PointToPlaneNormalPolicy::GeometricFaces => 1,
            PointToPlaneNormalPolicy::PreferVertexNormals => 2,
        };
        let parameters = |final_pass: u32| -> [u32; 32] {
            [
                count as u32,
                reduction_groups,
                trim_mantissa,
                trim_shift,
                (options.maximum_correspondence_distance as f32).to_bits(),
                kernel,
                kernel_scale.to_bits(),
                options.minimum_correspondences as u32,
                (options.translation_tolerance as f32).to_bits(),
                (options.rotation_tolerance_radians as f32).to_bits(),
                (options.root_mean_square_tolerance as f32).to_bits(),
                tolerance.to_bits(),
                u32::from(options.reflection_handling == ReflectionHandling::Reject),
                slots as u32,
                final_pass,
                options.maximum_iterations as u32,
                (scale.minimum_scale as f32).to_bits(),
                (scale.maximum_scale as f32).to_bits(),
                (scale.scale_tolerance as f32).to_bits(),
                u32::from(scale.clamp),
                (scale.correlation_tolerance as f32).to_bits(),
                0,
                0,
                0,
                policy,
                u32::from(has_vertex_normals),
                u32::from(plane_parameters.solve == PointToPlaneSolve::V2CentredRows),
                (plane_parameters.damping as f32).to_bits(),
                (plane_parameters.maximum_rotation_step as f32).to_bits(),
                (plane_parameters.maximum_translation_step as f32).to_bits(),
                (plane_parameters.rank_tolerance as f32).to_bits(),
                // A power of two in [2^-120, 2^120]: exact in f32.
                (plane_parameters.length_unit.recip() as f32).to_bits(),
            ]
        };
        let uniform = |label, values: [u32; 32]| {
            crate::gpu_kept::KeptDevice::create_buffer_init(
                raw,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(&values),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                },
            )
        };
        let initial = match similarity {
            Some(settings) => (
                settings.initial_rotation,
                settings.initial_translation,
                settings.initial_scale as f32,
            ),
            None => rigid_initial(options.initial_transform),
        };
        let params = uniform("BoolCompute registration parameters", parameters(0));
        let final_params = uniform("BoolCompute registration final parameters", parameters(1));
        let plane_unit = plane.map(|settings| PlaneUnit {
            query: self.clone(),
            unit: settings.length_unit,
            params: [params.clone(), final_params.clone()],
        });

        // Point-to-plane runs decide closest-triangle ties by the CPU's f64
        // rule (software binary64); the others keep the kernel's triangle.
        let source_text = if plane.is_some() {
            [
                include_str!("shaders/gpu_registration.wgsl"),
                include_str!("shaders/gpu_softf64.wgsl"),
                include_str!("shaders/gpu_registration_ties.wgsl"),
            ]
            .join("\n")
        } else {
            [
                include_str!("shaders/gpu_registration.wgsl"),
                include_str!("shaders/gpu_registration_ties_stub.wgsl"),
            ]
            .join("\n")
        };
        let shader = raw.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU registration shader"),
            source: wgpu::ShaderSource::Wgsl(source_text.into()),
        });
        let similarity_constant = if similarity.is_some() { 1.0 } else { 0.0 };
        let plane_constant = if plane.is_some() { 1.0 } else { 0.0 };
        let pipeline = |entry: &str, constants: &[(&str, f64)]| {
            let mut constants = constants.to_vec();
            constants.push(("SIMILARITY", similarity_constant));
            constants.push(("PLANE", plane_constant));
            let constants = constants.as_slice();
            raw.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU registration pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        // Point-to-plane replaces the kernels that read the pairs.
        let entry = |rigid: &'static str, point_to_plane: &'static str| {
            if plane.is_some() { point_to_plane } else { rigid }
        };
        let multi = (!fused).then(|| MultiPipelines {
            gate: pipeline(entry("gate_keys", "gate_keys_plane"), &[]),
            select: [0.0, 1.0, 2.0].map(|mode| pipeline("select_init", &[("MODE", mode)])),
            histogram: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
                .map(|pass| pipeline("histogram_pass", &[("PASS", pass)])),
            pick: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
                .map(|pass| pipeline("pick_pass", &[("PASS", pass)])),
            moments_a: pipeline("moments_a", &[]),
            reduce_a: pipeline("reduce_a", &[]),
            moments_b: pipeline(entry("moments_b", "moments_b_plane"), &[]),
            solve: pipeline(entry("solve", "solve_plane_pass"), &[]),
            residual: pipeline(entry("residual_c", "residual_plane"), &[]),
            finish: pipeline("finish", &[]),
            final_stats: pipeline("final_stats", &[]),
        });
        let pipelines = Pipelines {
            transform: pipeline("transform_points", &[]),
            normals: plane.map(|_| pipeline("plane_normals", &[])),
            fused: fused.then(|| {
                [
                    pipeline(entry("iteration_fused", "iteration_fused_plane"), &[]),
                    pipeline("final_fused", &[]),
                ]
            }),
            multi,
        };
        let queries = closest.point_buffer();
        let projections = closest.output_buffer();
        let [mesh_positions, mesh_triangles, _] = self.buffers();
        let iteration_buffers: [&wgpu::Buffer; 16] = [
            &params,
            &state,
            &source,
            queries,
            projections,
            &keys,
            &histogram,
            &partials,
            &records,
            &arguments,
            &plane_buffers[0],
            closest.triangle_buffer(),
            mesh_positions,
            mesh_triangles,
            &plane_buffers[1],
            &plane_buffers[2],
        ];
        let mut final_buffers = iteration_buffers;
        final_buffers[0] = &final_params;
        let bind =
            |pipeline: &wgpu::ComputePipeline, bindings: &[u32], buffers: &[&wgpu::Buffer; 16]| {
                let entries: Vec<_> = bindings
                    .iter()
                    .map(|&binding| wgpu::BindGroupEntry {
                        binding,
                        resource: buffers[binding as usize].as_entire_binding(),
                    })
                    .collect();
                raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU registration bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            };
        let moments: &[u32] = &[0, 1, 3, 4, 5, 7];
        let point_to_plane = plane.is_some();
        // Bindings of the kernels point-to-plane replaces.
        let pick = |rigid: &'static [u32], point_to_plane_bindings: &'static [u32]| {
            if point_to_plane { point_to_plane_bindings } else { rigid }
        };
        let mut groups = vec![bind(&pipelines.transform, &[1, 2, 3], &iteration_buffers)];
        let mut reduce_a_final = None;
        let mut select_final = Vec::new();
        if let Some(m) = &pipelines.multi {
            groups.push(bind(
                &m.gate,
                pick(&[0, 1, 4, 5], &[0, 1, 4, 5, 10]),
                &iteration_buffers,
            ));
            for select in &m.select {
                groups.push(bind(select, &[0, 1, 9], &iteration_buffers));
            }
            for histogram in &m.histogram {
                groups.push(bind(histogram, &[0, 1, 5, 6], &iteration_buffers));
            }
            for pick in &m.pick {
                groups.push(bind(pick, &[1, 6], &iteration_buffers));
            }
            groups.push(bind(&m.moments_a, moments, &iteration_buffers));
            groups.push(bind(&m.reduce_a, &[0, 1, 7, 9], &iteration_buffers));
            let plane_moments = pick(moments, &[0, 1, 3, 5, 7, 10]);
            groups.push(bind(&m.moments_b, plane_moments, &iteration_buffers));
            groups.push(bind(&m.solve, &[0, 1, 7, 9], &iteration_buffers));
            groups.push(bind(&m.residual, plane_moments, &iteration_buffers));
            groups.push(bind(&m.finish, &[0, 1, 7, 8, 9], &iteration_buffers));
            groups.push(bind(&m.final_stats, &[1], &iteration_buffers));
            reduce_a_final = Some(bind(&m.reduce_a, &[0, 1, 7, 9], &final_buffers));
            select_final = m
                .select
                .iter()
                .map(|select| bind(select, &[0, 1, 9], &final_buffers))
                .collect();
        }
        let fused_groups = pipelines.fused.as_ref().map(|[iteration, last]| {
            [
                bind(
                    iteration,
                    pick(&[0, 1, 2, 3, 4, 5, 8, 9], &[0, 1, 2, 3, 4, 5, 8, 9, 10]),
                    &iteration_buffers,
                ),
                bind(last, &[0, 1, 3, 4, 5, 9, 10], &final_buffers),
            ]
        });
        let normal_bindings = [0, 1, 3, 10, 11, 12, 13, 14, 15];
        let normals_groups = pipelines.normals.as_ref().map(|normals| {
            [
                bind(normals, &normal_bindings, &iteration_buffers),
                bind(normals, &normal_bindings, &final_buffers),
            ]
        });
        Ok(GpuPreparedRigidIcp {
            device,
            options,
            similarity,
            plane,
            plane_unit,
            initial: vec![initial; registrations.len()],
            registrations,
            sample_count: count,
            _closest: closest,
            closest_dispatches,
            pipelines,
            groups,
            reduce_a_final,
            select_final,
            fused_groups,
            normals_groups,
            _plane_buffers: plane_buffers,
            state,
            records,
            arguments,
            readback,
            flags,
            flag_checks: std::collections::VecDeque::new(),
            pipeline: pipelined_first_chunk(),
            initial_arguments,
            point_dispatch,
            normals_dispatch,
            reduction_groups,
            fused,
        })
    }
}

type ClosestDispatch = (wgpu::ComputePipeline, wgpu::BindGroup, (u32, u32));

/// The closest-point dispatches of an ICP iteration (near-surface queries):
/// the warm-start pipelines, whose queries written by a fused iteration
/// (`w = WARM_QUERY`) seed their search with the distance to the row's
/// previous projection. The seed only prunes and a search that finds nothing
/// within it re-runs unbounded in the same dispatch, so results equal the
/// unseeded kernels'. (An earlier design that flagged rows for a separate
/// re-run pass was slower: Medium 4096 samples 6.8 vs 6.5 ms.)
// Registers of the closest-triangle ties program; keep in sync with the
// RT_ constants of `gpu_registration_ties.wgsl` (the shader names the ones
// it reads or sets; register 0 holds zero).
const RT_ONE: u32 = 1;
const RT_A: u32 = 2;
const RT_B: u32 = 5;
const RT_C: u32 = 8;
const RT_P: u32 = 11;
const RT_AB: u32 = 14;
const RT_AC: u32 = 17;
const RT_AP: u32 = 20;
const RT_BP: u32 = 23;
const RT_CP: u32 = 26;
const RT_N: u32 = 29;
const RT_NN: u32 = 32;
const RT_D1: u32 = 33;
const RT_D2: u32 = 34;
const RT_D3: u32 = 35;
const RT_D4: u32 = 36;
const RT_D5: u32 = 37;
const RT_D6: u32 = 38;
const RT_VC: u32 = 39;
const RT_VB: u32 = 40;
const RT_VA: u32 = 41;
const RT_E43: u32 = 42;
const RT_E56: u32 = 43;
const RT_T_AB: u32 = 44;
const RT_T_AC: u32 = 45;
const RT_T_BC: u32 = 46;
const RT_INVERSE: u32 = 47;
const RT_SECOND: u32 = 48;
const RT_THIRD: u32 = 49;
const RT_FIRST: u32 = 50;
const RT_OMT_AB: u32 = 51;
const RT_OMT_AC: u32 = 52;
const RT_OMT_BC: u32 = 53;
const RT_DENOMINATOR: u32 = 54;
const RT_T1: u32 = 55;
const RT_T2: u32 = 56;
const RT_W: u32 = 59;
const RT_POSITION: u32 = 62;
const RT_DIFFERENCE: u32 = 65;
const RT_DISTANCE: u32 = 68;
const RT_SA: u32 = 69;
const RT_SB: u32 = 72;
const RT_WA: u32 = 75;
const RT_WB: u32 = 78;
const RT_EDGE: u32 = 81;
const RT_Q: u32 = 84;
const RT_SDEN: u32 = 87;
const RT_SNUM: u32 = 88;
const RT_ST: u32 = 89;
const RT_DA: u32 = 90;
const RT_DB: u32 = 91;
const RT_DC: u32 = 92;

/// The CPU's `closest_triangle_barycentric_f64`, `barycentric_position`
/// and `squared_distance_f64` as a straight-line f64 register program,
/// operation for operation in the CPU's order: segment A (every quantity of
/// the non-degenerate case; the shader picks the region), C (squared
/// distance of the weighted point), B1 / B2 (a degenerate facet's segment
/// parameter and weights) and D (corner distances). Then one segment per
/// Voronoi region the shader certifies in f32 (the CPU's earlier tests all
/// certainly false, its region test certainly true, the facet certainly
/// not zero-area): only that region's quantities and the squared distance
/// of its point, with the zero weights' terms left out of the position
/// (they add a signed zero, which leaves the squared distance unchanged):
/// edge ab, edge ac, edge bc, the face, and a vertex (the corner loaded
/// as a). Returns the words (op | dst << 8 | a << 16 | b << 24; ops add 0,
/// sub 1, mul 2, div 3) and the end of each segment.
fn ties_program() -> (Vec<u32>, [u32; 10]) {
    struct Program(Vec<u32>);
    impl Program {
        fn op(&mut self, code: u32, dst: u32, a: u32, b: u32) {
            self.0.push(code | dst << 8 | a << 16 | b << 24);
        }
        fn add(&mut self, dst: u32, a: u32, b: u32) {
            self.op(0, dst, a, b);
        }
        fn sub(&mut self, dst: u32, a: u32, b: u32) {
            self.op(1, dst, a, b);
        }
        fn mul(&mut self, dst: u32, a: u32, b: u32) {
            self.op(2, dst, a, b);
        }
        fn div(&mut self, dst: u32, a: u32, b: u32) {
            self.op(3, dst, a, b);
        }
        // (l0 r0 + l1 r1) + l2 r2, as `dot3` and `squared_distance_f64`.
        fn dot(&mut self, dst: u32, l: u32, r: u32) {
            self.mul(RT_T1, l, r);
            self.mul(RT_T2, l + 1, r + 1);
            self.add(RT_T1, RT_T1, RT_T2);
            self.mul(RT_T2, l + 2, r + 2);
            self.add(dst, RT_T1, RT_T2);
        }
        fn sub3(&mut self, dst: u32, l: u32, r: u32) {
            for axis in 0..3 {
                self.sub(dst + axis, l + axis, r + axis);
            }
        }
        fn end(&self) -> u32 {
            self.0.len() as u32
        }
    }
    let mut p = Program(Vec::new());
    let mut ends = [0u32; 10];
    // A: `closest_triangle_barycentric_f64`'s non-degenerate quantities.
    p.sub3(RT_AB, RT_B, RT_A);
    p.sub3(RT_AC, RT_C, RT_A);
    // `cross3`: l1 r2 - l2 r1, l2 r0 - l0 r2, l0 r1 - l1 r0.
    for (axis, (l1, r1, l2, r2)) in [(1, 2, 2, 1), (2, 0, 0, 2), (0, 1, 1, 0)]
        .into_iter()
        .enumerate()
    {
        p.mul(RT_T1, RT_AB + l1, RT_AC + r1);
        p.mul(RT_T2, RT_AB + l2, RT_AC + r2);
        p.sub(RT_N + axis as u32, RT_T1, RT_T2);
    }
    p.dot(RT_NN, RT_N, RT_N);
    p.sub3(RT_AP, RT_P, RT_A);
    p.dot(RT_D1, RT_AB, RT_AP);
    p.dot(RT_D2, RT_AC, RT_AP);
    p.sub3(RT_BP, RT_P, RT_B);
    p.dot(RT_D3, RT_AB, RT_BP);
    p.dot(RT_D4, RT_AC, RT_BP);
    // vc = d1 d4 - d3 d2; interpolation d1 / (d1 - d3).
    p.mul(RT_T1, RT_D1, RT_D4);
    p.mul(RT_T2, RT_D3, RT_D2);
    p.sub(RT_VC, RT_T1, RT_T2);
    p.sub(RT_T1, RT_D1, RT_D3);
    p.div(RT_T_AB, RT_D1, RT_T1);
    p.sub(RT_OMT_AB, RT_ONE, RT_T_AB);
    p.sub3(RT_CP, RT_P, RT_C);
    p.dot(RT_D5, RT_AB, RT_CP);
    p.dot(RT_D6, RT_AC, RT_CP);
    // vb = d5 d2 - d1 d6; interpolation d2 / (d2 - d6).
    p.mul(RT_T1, RT_D5, RT_D2);
    p.mul(RT_T2, RT_D1, RT_D6);
    p.sub(RT_VB, RT_T1, RT_T2);
    p.sub(RT_T1, RT_D2, RT_D6);
    p.div(RT_T_AC, RT_D2, RT_T1);
    p.sub(RT_OMT_AC, RT_ONE, RT_T_AC);
    // va = d3 d6 - d5 d4; (d4 - d3) / ((d4 - d3) + (d5 - d6)).
    p.mul(RT_T1, RT_D3, RT_D6);
    p.mul(RT_T2, RT_D5, RT_D4);
    p.sub(RT_VA, RT_T1, RT_T2);
    p.sub(RT_E43, RT_D4, RT_D3);
    p.sub(RT_E56, RT_D5, RT_D6);
    p.add(RT_T1, RT_E43, RT_E56);
    p.div(RT_T_BC, RT_E43, RT_T1);
    p.sub(RT_OMT_BC, RT_ONE, RT_T_BC);
    // (va + vb) + vc, its reciprocal, then (1 - second) - third.
    p.add(RT_T1, RT_VA, RT_VB);
    p.add(RT_DENOMINATOR, RT_T1, RT_VC);
    p.div(RT_INVERSE, RT_ONE, RT_DENOMINATOR);
    p.mul(RT_SECOND, RT_VB, RT_INVERSE);
    p.mul(RT_THIRD, RT_VC, RT_INVERSE);
    p.sub(RT_T1, RT_ONE, RT_SECOND);
    p.sub(RT_FIRST, RT_T1, RT_THIRD);
    ends[0] = p.end();
    // C: `barycentric_position` (a w0 + b w1) + c w2 per axis, then
    // `squared_distance_f64` to the point.
    for axis in 0..3 {
        p.mul(RT_T1, RT_A + axis, RT_W);
        p.mul(RT_T2, RT_B + axis, RT_W + 1);
        p.add(RT_T1, RT_T1, RT_T2);
        p.mul(RT_T2, RT_C + axis, RT_W + 2);
        p.add(RT_POSITION + axis, RT_T1, RT_T2);
    }
    p.sub3(RT_DIFFERENCE, RT_P, RT_POSITION);
    p.dot(RT_DISTANCE, RT_DIFFERENCE, RT_DIFFERENCE);
    ends[1] = p.end();
    // B1: `closest_segment_barycentric_f64`'s parameter.
    p.sub3(RT_EDGE, RT_SB, RT_SA);
    p.dot(RT_SDEN, RT_EDGE, RT_EDGE);
    p.sub3(RT_Q, RT_P, RT_SA);
    p.dot(RT_SNUM, RT_Q, RT_EDGE);
    p.div(RT_ST, RT_SNUM, RT_SDEN);
    ends[2] = p.end();
    // B2: wa + (wb - wa) t per axis (t clamped by the shader).
    for axis in 0..3 {
        p.sub(RT_T1, RT_WB + axis, RT_WA + axis);
        p.mul(RT_T1, RT_T1, RT_ST);
        p.add(RT_W + axis, RT_WA + axis, RT_T1);
    }
    ends[3] = p.end();
    // D: corner distances (p - a) · (p - a) etc.
    p.dot(RT_DA, RT_AP, RT_AP);
    p.dot(RT_DB, RT_BP, RT_BP);
    p.dot(RT_DC, RT_CP, RT_CP);
    ends[4] = p.end();
    // The squared distance of the point first w0 + second w1 (the region's
    // two nonzero weights, in the CPU's order).
    let distance2 = |p: &mut Program, first: u32, w0: u32, second: u32, w1: u32| {
        for axis in 0..3 {
            p.mul(RT_T1, first + axis, w0);
            p.mul(RT_T2, second + axis, w1);
            p.add(RT_POSITION + axis, RT_T1, RT_T2);
        }
        p.sub3(RT_DIFFERENCE, RT_P, RT_POSITION);
        p.dot(RT_DISTANCE, RT_DIFFERENCE, RT_DIFFERENCE);
    };
    // Edge ab: d1 / (d1 - d3), weights (1 - t, t, 0).
    p.sub3(RT_AB, RT_B, RT_A);
    p.sub3(RT_AP, RT_P, RT_A);
    p.dot(RT_D1, RT_AB, RT_AP);
    p.sub3(RT_BP, RT_P, RT_B);
    p.dot(RT_D3, RT_AB, RT_BP);
    p.sub(RT_T1, RT_D1, RT_D3);
    p.div(RT_T_AB, RT_D1, RT_T1);
    p.sub(RT_OMT_AB, RT_ONE, RT_T_AB);
    distance2(&mut p, RT_A, RT_OMT_AB, RT_B, RT_T_AB);
    ends[5] = p.end();
    // Edge ac: d2 / (d2 - d6), weights (1 - t, 0, t).
    p.sub3(RT_AC, RT_C, RT_A);
    p.sub3(RT_AP, RT_P, RT_A);
    p.dot(RT_D2, RT_AC, RT_AP);
    p.sub3(RT_CP, RT_P, RT_C);
    p.dot(RT_D6, RT_AC, RT_CP);
    p.sub(RT_T1, RT_D2, RT_D6);
    p.div(RT_T_AC, RT_D2, RT_T1);
    p.sub(RT_OMT_AC, RT_ONE, RT_T_AC);
    distance2(&mut p, RT_A, RT_OMT_AC, RT_C, RT_T_AC);
    ends[6] = p.end();
    // Edge bc: (d4 - d3) / ((d4 - d3) + (d5 - d6)), weights (0, 1 - t, t).
    p.sub3(RT_AB, RT_B, RT_A);
    p.sub3(RT_AC, RT_C, RT_A);
    p.sub3(RT_BP, RT_P, RT_B);
    p.dot(RT_D3, RT_AB, RT_BP);
    p.dot(RT_D4, RT_AC, RT_BP);
    p.sub3(RT_CP, RT_P, RT_C);
    p.dot(RT_D5, RT_AB, RT_CP);
    p.dot(RT_D6, RT_AC, RT_CP);
    p.sub(RT_E43, RT_D4, RT_D3);
    p.sub(RT_E56, RT_D5, RT_D6);
    p.add(RT_T1, RT_E43, RT_E56);
    p.div(RT_T_BC, RT_E43, RT_T1);
    p.sub(RT_OMT_BC, RT_ONE, RT_T_BC);
    distance2(&mut p, RT_B, RT_OMT_BC, RT_C, RT_T_BC);
    ends[7] = p.end();
    // The face: (va + vb) + vc, its reciprocal, (1 - second) - third.
    p.sub3(RT_AB, RT_B, RT_A);
    p.sub3(RT_AC, RT_C, RT_A);
    p.sub3(RT_AP, RT_P, RT_A);
    p.dot(RT_D1, RT_AB, RT_AP);
    p.dot(RT_D2, RT_AC, RT_AP);
    p.sub3(RT_BP, RT_P, RT_B);
    p.dot(RT_D3, RT_AB, RT_BP);
    p.dot(RT_D4, RT_AC, RT_BP);
    p.mul(RT_T1, RT_D1, RT_D4);
    p.mul(RT_T2, RT_D3, RT_D2);
    p.sub(RT_VC, RT_T1, RT_T2);
    p.sub3(RT_CP, RT_P, RT_C);
    p.dot(RT_D5, RT_AB, RT_CP);
    p.dot(RT_D6, RT_AC, RT_CP);
    p.mul(RT_T1, RT_D5, RT_D2);
    p.mul(RT_T2, RT_D1, RT_D6);
    p.sub(RT_VB, RT_T1, RT_T2);
    p.mul(RT_T1, RT_D3, RT_D6);
    p.mul(RT_T2, RT_D5, RT_D4);
    p.sub(RT_VA, RT_T1, RT_T2);
    p.add(RT_T1, RT_VA, RT_VB);
    p.add(RT_DENOMINATOR, RT_T1, RT_VC);
    p.div(RT_INVERSE, RT_ONE, RT_DENOMINATOR);
    p.mul(RT_SECOND, RT_VB, RT_INVERSE);
    p.mul(RT_THIRD, RT_VC, RT_INVERSE);
    p.sub(RT_T1, RT_ONE, RT_SECOND);
    p.sub(RT_FIRST, RT_T1, RT_THIRD);
    for axis in 0..3 {
        p.mul(RT_T1, RT_A + axis, RT_FIRST);
        p.mul(RT_T2, RT_B + axis, RT_SECOND);
        p.add(RT_T1, RT_T1, RT_T2);
        p.mul(RT_T2, RT_C + axis, RT_THIRD);
        p.add(RT_POSITION + axis, RT_T1, RT_T2);
    }
    p.sub3(RT_DIFFERENCE, RT_P, RT_POSITION);
    p.dot(RT_DISTANCE, RT_DIFFERENCE, RT_DIFFERENCE);
    ends[8] = p.end();
    // A vertex (loaded as a): the CPU's point is the vertex itself.
    p.sub3(RT_DIFFERENCE, RT_P, RT_A);
    p.dot(RT_DISTANCE, RT_DIFFERENCE, RT_DIFFERENCE);
    ends[9] = p.end();
    (p.0, ends)
}

fn closest_dispatches(closest: &GpuPreparedClosestPointBatch) -> Vec<ClosestDispatch> {
    if warm_start() {
        return closest.warm_projection_dispatches();
    }
    closest
        .projection_dispatches(true)
        .into_iter()
        .map(|(pipeline, group, dims)| (pipeline.clone(), group.clone(), dims))
        .collect()
}

#[cfg(test)]
thread_local! {
    /// Tests: registrations prepared on this thread use the unseeded
    /// closest-point kernels.
    pub(crate) static COLD_CLOSEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether ICP closest points use the warm start: natively, with the
/// `screen` feature, `CRATER_ICP_WARM=0` turns it off for A/B runs.
fn warm_start() -> bool {
    #[cfg(test)]
    if COLD_CLOSEST.with(std::cell::Cell::get) {
        return false;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static WARM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *WARM.get_or_init(|| crate::screen_env::var("CRATER_ICP_WARM").is_none_or(|value| value != "0"))
    }
    #[cfg(target_arch = "wasm32")]
    true
}

/// The first chunk of a pipelined submission (`submit_leading`), 0 for one
/// submission. Native only; with the `screen` feature
/// `CRATER_ICP_PIPELINE=N` sets it (0 turns pipelining off).
fn pipelined_first_chunk() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static FIRST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *FIRST.get_or_init(|| {
            crate::screen_env::var("CRATER_ICP_PIPELINE")
                .and_then(|value| value.parse().ok())
                .unwrap_or(1)
        })
    }
    #[cfg(target_arch = "wasm32")]
    0
}

/// The largest chunk of a pipelined submission (`submit_chunk`): natively
/// `CRATER_ICP_CHUNK_LIMIT=N` (at least `PIPELINE_FLAGGED_CHUNK`,
/// `screen` feature) overrides `default` for A/B runs; results are
/// bit-identical either way.
fn pipelined_chunk_limit(default: usize) -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static LIMIT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        LIMIT
            .get_or_init(|| {
                crate::screen_env::var("CRATER_ICP_CHUNK_LIMIT")
                    .and_then(|value| value.parse().ok())
            })
            .unwrap_or(default)
            .max(PIPELINE_FLAGGED_CHUNK)
    }
    #[cfg(target_arch = "wasm32")]
    default
}

/// The rotation and translation of a rigid initial transform (scale 1).
fn rigid_initial(initial: Mat4) -> (Quat, Vec3, f32) {
    (
        Quat::from_mat4(&initial).normalize(),
        initial.w_axis.truncate(),
        1.0,
    )
}

/// How a dispatch is launched: through an indirect slot, or directly.
#[derive(Clone, Copy)]
enum Launch {
    Indirect(u64),
    Direct((u32, u32)),
    Grid((u32, u32, u32)),
}

impl GpuPreparedRigidIcp {
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        launch: Launch,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        match launch {
            Launch::Indirect(slot) => pass.dispatch_workgroups_indirect(&self.arguments, slot * 12),
            Launch::Direct((x, y)) => pass.dispatch_workgroups(x, y, 1),
            Launch::Grid((x, y, z)) => pass.dispatch_workgroups(x, y, z),
        }
    }

    /// Transform, closest points, gate and the MODE-0 trimmed selection.
    fn encode_correspondences(&self, pass: &mut wgpu::ComputePass<'_>, indirect: bool) {
        let points = if indirect {
            Launch::Indirect(SLOT_POINTS)
        } else {
            Launch::Direct(self.point_dispatch)
        };
        let p = self.multi();
        self.dispatch(pass, &self.pipelines.transform, &self.groups[G_TRANSFORM], points);
        for (index, (pipeline, group, dims)) in self.closest_dispatches.iter().enumerate() {
            let launch = if indirect {
                Launch::Indirect(SLOT_CLOSEST + index as u64)
            } else {
                Launch::Direct(*dims)
            };
            self.dispatch(pass, pipeline, group, launch);
        }
        // The iteration's or the final pass's normals.
        let normals = if indirect {
            Launch::Indirect(SLOT_CLOSEST + self.closest_dispatches.len() as u64)
        } else {
            Launch::Direct(self.normals_dispatch)
        };
        self.encode_normals(pass, normals, usize::from(!indirect));
        self.dispatch(pass, &p.gate, &self.groups[G_GATE], points);
        self.encode_selection(pass, 0, indirect);
    }

    fn encode_selection(&self, pass: &mut wgpu::ComputePass<'_>, mode: usize, indirect: bool) {
        // The histogram is grid-stride over the reduction groups.
        let (groups, one) = if indirect {
            (Launch::Indirect(SLOT_GROUPS), Launch::Indirect(SLOT_ONE))
        } else {
            (
                Launch::Direct((self.reduction_groups, 1)),
                Launch::Direct((1, 1)),
            )
        };
        let p = self.multi();
        let select = if indirect {
            &self.groups[G_SELECT + mode]
        } else {
            &self.select_final[mode]
        };
        self.dispatch(pass, &p.select[mode], select, Launch::Direct((1, 1)));
        for digit in 0..8 {
            self.dispatch(
                pass,
                &p.histogram[digit],
                &self.groups[G_HISTOGRAM + digit],
                groups,
            );
            self.dispatch(pass, &p.pick[digit], &self.groups[G_PICK + digit], one);
        }
    }

    fn fused(&self) -> bool {
        self.fused
    }

    /// Per-sample kernels of fused runs: every registration's samples.
    fn sample_grid(&self) -> Launch {
        let (x, y) = self.point_dispatch;
        Launch::Grid((x, y, self.registrations.len() as u32))
    }

    /// One workgroup per registration.
    fn registration_groups(&self) -> Launch {
        Launch::Direct((self.registrations.len() as u32, 1))
    }

    /// `plane_normals` of fused runs: every registration's samples.
    fn normals_grid(&self) -> Launch {
        let (x, y) = self.normals_dispatch;
        Launch::Grid((x, y, self.registrations.len() as u32))
    }

    /// Point-to-plane: each sample's normal and signed plane distance after
    /// the closest points (`group` 0 iterations, 1 the final pass).
    fn encode_normals(&self, pass: &mut wgpu::ComputePass<'_>, launch: Launch, group: usize) {
        if let (Some(pipeline), Some(groups)) = (&self.pipelines.normals, &self.normals_groups) {
            self.dispatch(pass, pipeline, &groups[group], launch);
        }
    }

    /// Fused iterations: closest points, then one workgroup for the rest,
    /// which also writes the next iteration's queries.
    fn encode_fused_iteration(&self, pass: &mut wgpu::ComputePass<'_>) {
        // Direct: a finished run parks its queries (`park_queries`), which
        // costs browsers less than validating an indirect dispatch.
        for (pipeline, group, dims) in &self.closest_dispatches {
            self.dispatch(pass, pipeline, group, Launch::Direct(*dims));
        }
        self.encode_normals(pass, self.normals_grid(), 0);
        let (pipelines, groups) = self.fused_kernels();
        self.dispatch(pass, &pipelines[0], &groups[0], self.registration_groups());
    }

    fn multi(&self) -> &MultiPipelines {
        self.pipelines.multi.as_ref().expect("multi-dispatch run")
    }

    fn fused_kernels(&self) -> (&[wgpu::ComputePipeline; 2], &[wgpu::BindGroup; 2]) {
        (
            self.pipelines.fused.as_ref().expect("fused run"),
            self.fused_groups.as_ref().expect("fused run"),
        )
    }

    /// The final pass of fused runs: the queries of the final transform,
    /// their closest points (and normals), then one `final_fused` workgroup
    /// per registration.
    fn encode_final_fused(&self, pass: &mut wgpu::ComputePass<'_>) {
        let p = &self.pipelines;
        self.dispatch(pass, &p.transform, &self.groups[G_TRANSFORM], self.sample_grid());
        let (fused, fused_groups) = self.fused_kernels();
        for (pipeline, group, dims) in &self.closest_dispatches {
            self.dispatch(pass, pipeline, group, Launch::Direct(*dims));
        }
        self.encode_normals(pass, self.normals_grid(), 1);
        self.dispatch(pass, &fused[1], &fused_groups[1], self.registration_groups());
    }

    fn encode_iteration(&self, pass: &mut wgpu::ComputePass<'_>) {
        let p = self.multi();
        let groups = Launch::Indirect(SLOT_GROUPS);
        self.encode_correspondences(pass, true);
        self.dispatch(pass, &p.moments_a, &self.groups[G_MOMENTS_A], groups);
        self.dispatch(
            pass,
            &p.reduce_a,
            &self.groups[G_REDUCE_A],
            Launch::Direct((1, 1)),
        );
        self.dispatch(pass, &p.moments_b, &self.groups[G_MOMENTS_B], groups);
        self.dispatch(
            pass,
            &p.solve,
            &self.groups[G_SOLVE],
            Launch::Direct((1, 1)),
        );
        self.dispatch(pass, &p.residual, &self.groups[G_RESIDUAL], groups);
        self.dispatch(
            pass,
            &p.finish,
            &self.groups[G_FINISH],
            Launch::Direct((1, 1)),
        );
    }

    fn encode_final(&self, pass: &mut wgpu::ComputePass<'_>) {
        if self.fused() {
            self.encode_final_fused(pass);
            return;
        }
        let p = self.multi();
        self.encode_correspondences(pass, false);
        self.dispatch(
            pass,
            &p.moments_a,
            &self.groups[G_MOMENTS_A],
            Launch::Direct((self.reduction_groups, 1)),
        );
        self.dispatch(
            pass,
            &p.reduce_a,
            self.reduce_a_final.as_ref().expect("multi-dispatch run"),
            Launch::Direct((1, 1)),
        );
        if self.plane.is_none() {
            // The median's two ranks (point-to-plane reports only the RMS).
            self.encode_selection(pass, 1, false);
            self.encode_selection(pass, 2, false);
        }
        self.dispatch(
            pass,
            &p.final_stats,
            &self.groups[G_FINAL_STATS],
            Launch::Direct((1, 1)),
        );
    }

    /// Runs the prepared ICP from `options.initial_transform`.
    pub async fn run(&mut self) -> GpuRegistrationResult<GpuRigidIcpResult> {
        self.submit_async().await?.finish().await
    }

    /// Submits a run without waiting, so several prepared registrations
    /// can be in flight; finish with [`GpuRigidIcpRun::finish`]. Runs of up
    /// to 64 iterations are submitted whole by `submit`: natively pipelined
    /// (see `submit_leading` and `continue_run`: the host waits on small
    /// done-flag readbacks, with a chunk always queued ahead, and stops
    /// encoding once the run is done, so `submit` returns about one chunk
    /// before the run completes); in browsers as one submission. Longer
    /// runs are submitted in chunks by `finish`, which stops early once
    /// the run converged.
    ///
    /// Natively, a run of more than a few chunks blocks the thread here while
    /// it reads back which registrations are done. [`Self::submit_async`] does
    /// not.
    pub fn submit(&mut self) -> GpuRegistrationResult<GpuRigidIcpRun<'_>> {
        pollster::block_on(self.submit_async())
    }

    /// [`Self::submit`] that gives its thread back while the GPU works.
    pub async fn submit_async(&mut self) -> GpuRegistrationResult<GpuRigidIcpRun<'_>> {
        self.reset().await?;
        let total = self.options.maximum_iterations;
        let pending = if total <= ITERATIONS_PER_SUBMISSION {
            let mut progress = self.submit_leading(total);
            let encoder = self.continue_run(&mut progress).await?;
            // The last flag checks stay in flight (the next `reset` drains
            // them), so the next run's submissions queue behind this one.
            Some(self.submit_final(encoder))
        } else {
            None
        };
        Ok(GpuRigidIcpRun {
            prepared: self,
            pending,
        })
    }

    /// Submits a run whose result stays on the GPU (see
    /// [`GpuResidentRigidIcpRun`]): every iteration and the final pass,
    /// without a readback of the result. When it returns, the whole run is
    /// submitted, so later submissions on the queue see the final state.
    /// Natively the run is pipelined (see `submit_leading`): the host waits
    /// on small done-flag readbacks between chunks and stops encoding once
    /// every registration is done, so this call returns about one chunk
    /// before the run completes. In browsers it is one submission, in
    /// which a finished run's remaining iterations launch no work.
    ///
    /// Natively these waits block the thread;
    /// [`Self::submit_resident_async`] does not.
    pub fn submit_resident(&mut self) -> GpuRegistrationResult<GpuResidentRigidIcpRun<'_>> {
        pollster::block_on(self.submit_resident_async())
    }

    /// [`Self::submit_resident`] that gives its thread back while the GPU
    /// works.
    pub async fn submit_resident_async(
        &mut self,
    ) -> GpuRegistrationResult<GpuResidentRigidIcpRun<'_>> {
        self.reset().await?;
        let mut progress = self.submit_leading(self.options.maximum_iterations);
        let mut encoder = self.continue_run(&mut progress).await?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU registration final pass"),
                timestamp_writes: None,
            });
            self.encode_final(&mut pass);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentRigidIcpRun {
            fence: Fence::start(&self.device, submission),
            prepared: self,
        })
    }

    /// The per-registration run state on the GPU: registration r's 336-byte
    /// block starts at r × 336, with its rotation (x, y, z, w f32) at byte
    /// 0, translation (x, y, z) at 16 and, for similarity runs, its scale at
    /// 96 (f32); the termination at 144 (u32: 0 iteration limit, 1 step,
    /// 2 error) and an error code at 132 (u32, 0 none). Valid after a
    /// resident run's fence.
    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.state
    }

    /// Testing: the first chunk of pipelined runs (0: every iteration and
    /// the final pass in one submission, as in browsers). Results are
    /// bit-identical either way.
    #[doc(hidden)]
    pub fn set_pipeline_first_chunk(&mut self, chunk: usize) {
        self.pipeline = chunk;
    }

    /// Writes every registration's initial state and the indirect
    /// arguments.
    async fn reset(&mut self) -> GpuRegistrationResult<()> {
        self.device.check_device()?;
        // A run dropped before `finish` may have left flag readbacks.
        self.drain().await?;
        let words = (STATE_BYTES / 4) as usize;
        let mut states = vec![0u32; words * self.registrations.len()];
        for ((state, registration), &(rotation, translation, scale)) in states
            .chunks_exact_mut(words)
            .zip(&self.registrations)
            .zip(&self.initial)
        {
            state[..4].copy_from_slice(&rotation.to_array().map(f32::to_bits));
            state[4..7].copy_from_slice(&translation.to_array().map(f32::to_bits));
            // v[6] = (scale, fit scale, unconstrained fit scale, 0).
            state[24..27].copy_from_slice(&[scale, 1.0, 1.0].map(f32::to_bits));
            // u[28..30]: the registration's samples (U_BASE, U_COUNT).
            state[32 + 28] = registration.base as u32;
            state[32 + 29] = registration.sample_count as u32;
        }
        let queue = self.device.raw_queue();
        if let Some(plane_unit) = &mut self.plane_unit {
            let unit = plane_unit.query.point_to_plane_length_unit();
            if unit.to_bits() != plane_unit.unit.to_bits() {
                // A power of two in [2^-120, 2^120]: exact in f32.
                let inverse = (unit.recip() as f32).to_bits();
                for buffer in &plane_unit.params {
                    queue.write_buffer(
                        buffer,
                        PARAMS_INVERSE_LENGTH_UNIT_OFFSET,
                        bytemuck::bytes_of(&inverse),
                    );
                }
                plane_unit.unit = unit;
            }
        }
        queue.write_buffer(&self.state, 0, bytemuck::cast_slice(&states));
        queue.write_buffer(
            &self.arguments,
            0,
            bytemuck::cast_slice(&self.initial_arguments),
        );
        Ok(())
    }

    /// Copies the states and records of a finished run to the host.
    async fn download_raw(&self) -> GpuRegistrationResult<Vec<u8>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU registration download"),
                });
        let states = self.states_bytes();
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.readback, 0, states);
        encoder.copy_buffer_to_buffer(&self.records, 0, &self.readback, states, self.records_bytes());
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let size = self.readback_size();
        PendingRead::start(&self.readback, size, submission)
            .finish(&self.device, &self.readback, size)
            .await
    }

    /// Pipelined runs (native): submits the leading iterations of a run in
    /// growing chunks (1, 2, 4, 8 iterations; `continue_run` submits the
    /// rest). The GPU starts on the first iteration while the host encodes
    /// the next ones, instead of waiting for the whole run's encoding
    /// (about 5 µs of host time per dispatch, 150 dispatches for 50
    /// point-to-plane iterations). Submissions on one queue run in order,
    /// so every iteration sees the same state as in one submission.
    fn submit_leading(&mut self, total: usize) -> Progress {
        let mut progress = Progress {
            submitted: 0,
            total,
            chunk: self.pipeline,
            next_flag: 0,
        };
        while progress.chunk > 0
            && progress.submitted + progress.chunk < total
            && self.flag_checks.len() < self.flags.len()
        {
            self.submit_chunk(&mut progress);
        }
        progress
    }

    /// Submits `progress`'s next chunk. Chunks of `PIPELINE_FLAGGED_CHUNK`
    /// iterations or more end with a copy of the states into a flag buffer,
    /// mapped for the host.
    fn submit_chunk(&mut self, progress: &mut Progress) {
        let count = progress.chunk.min(progress.total - progress.submitted);
        let mut encoder = self.encode_chunk(progress.submitted, count);
        let flagged = progress.chunk >= PIPELINE_FLAGGED_CHUNK;
        if flagged {
            let flag = &self.flags[progress.next_flag];
            encoder.copy_buffer_to_buffer(&self.state, 0, flag, 0, self.states_bytes());
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        progress.submitted += count;
        if flagged {
            let flag = progress.next_flag;
            let pending = FlagRead::start(&self.flags[flag], self.states_bytes(), submission);
            self.flag_checks.push_back((flag, pending));
            progress.next_flag = (flag + 1) % self.flags.len();
        }
        let limit = if self.pipelines.normals.is_some() {
            PIPELINE_PLANE_CHUNK_LIMIT
        } else {
            PIPELINE_CHUNK_LIMIT
        };
        progress.chunk = (progress.chunk * 2).min(pipelined_chunk_limit(limit));
    }

    /// Submits the rest of a pipelined run: while the run is still going,
    /// the next chunk after the oldest flag check (a chunk stays queued
    /// ahead of the check, so the GPU does not wait for the host). Once
    /// every registration is done, the remaining iterations, which would
    /// launch no work, are not encoded at all. Returns the encoder for the
    /// final pass (with the iterations still to encode, if any).
    async fn continue_run(
        &mut self,
        progress: &mut Progress,
    ) -> GpuRegistrationResult<wgpu::CommandEncoder> {
        if progress.chunk == 0 {
            let rest = progress.total - progress.submitted;
            return Ok(self.encode_chunk(progress.submitted, rest));
        }
        while progress.submitted < progress.total {
            if self.flag_checks.len() == self.flags.len() {
                let (flag, bytes) = self.finish_flag_check().await?.expect("a flag check");
                let words: &[u32] = bytemuck::cast_slice(&bytes);
                if words
                    .chunks_exact((STATE_BYTES / 4) as usize)
                    .all(|state| state[32] != 0)
                {
                    break;
                }
                progress.next_flag = flag;
            }
            self.submit_chunk(progress);
        }
        Ok(self.encode_chunk(progress.submitted, 0))
    }

    /// Waits for the flag checks still in flight (unmapping their buffers).
    async fn drain(&mut self) -> GpuRegistrationResult<()> {
        while self.finish_flag_check().await?.is_some() {}
        Ok(())
    }

    /// Reads the oldest flag check in flight. It leaves the queue only after
    /// the wait, so that a dropped future does not lose it.
    async fn finish_flag_check(&mut self) -> GpuRegistrationResult<Option<(usize, Vec<u8>)>> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((_, pending)) = self.flag_checks.front() {
            pending.wait(&self.device).await?;
        }
        let Some((flag, pending)) = self.flag_checks.pop_front() else {
            return Ok(None);
        };
        let bytes = pending.finish(&self.flags[flag], self.states_bytes())?;
        Ok(Some((flag, bytes)))
    }

    /// Encodes iterations `first..first + count` into a new encoder.
    fn encode_chunk(&self, first: usize, count: usize) -> wgpu::CommandEncoder {
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU registration"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU registration"),
                timestamp_writes: None,
            });
            if self.fused() {
                if first == 0 {
                    // The first queries; each fused iteration writes the next.
                    self.dispatch(
                        &mut pass,
                        &self.pipelines.transform,
                        &self.groups[G_TRANSFORM],
                        self.sample_grid(),
                    );
                }
                for _ in 0..count {
                    self.encode_fused_iteration(&mut pass);
                }
            } else {
                for _ in 0..count {
                    self.encode_iteration(&mut pass);
                }
            }
        }
        encoder
    }

    /// Chunked submission of runs longer than one submission.
    async fn run_chunked(&mut self) -> GpuRegistrationResult<Vec<u8>> {
        let total = self.options.maximum_iterations;
        let mut encoded = 0;
        loop {
            let chunk = (total - encoded).min(ITERATIONS_PER_SUBMISSION);
            let mut encoder = self.encode_chunk(encoded, chunk);
            encoded += chunk;
            if encoded < total {
                // Between chunks: stop early when every run is done (U_DONE).
                let states = self.states_bytes();
                encoder.copy_buffer_to_buffer(&self.state, 0, &self.readback, 0, states);
                let submission = self.device.raw_queue().submit([encoder.finish()]);
                let bytes = PendingRead::start(&self.readback, states, submission)
                    .finish(&self.device, &self.readback, states)
                    .await?;
                let words: &[u32] = bytemuck::cast_slice(&bytes);
                let done = words
                    .chunks_exact((STATE_BYTES / 4) as usize)
                    .all(|state| state[32] != 0);
                if !done {
                    continue;
                }
                encoder = self.device.raw_device().create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute GPU registration final pass"),
                    },
                );
            }
            let pending = self.submit_final(encoder);
            let size = self.readback_size();
            let bytes = pending.finish(&self.device, &self.readback, size).await?;
            return Ok(bytes);
        }
    }

    fn states_bytes(&self) -> u64 {
        self.registrations.len() as u64 * STATE_BYTES
    }

    fn records_bytes(&self) -> u64 {
        self.registrations.len() as u64 * self.options.maximum_iterations as u64 * RECORD_BYTES
    }

    /// Every registration's state, then every registration's records.
    fn readback_size(&self) -> u64 {
        self.states_bytes() + self.records_bytes()
    }

    /// Registration `index`'s state and iteration records in a readback.
    fn registration_words<'b>(&self, bytes: &'b [u8], index: usize) -> (&'b [u32], &'b [u32]) {
        let words: &[u32] = bytemuck::cast_slice(bytes);
        let state = (STATE_BYTES / 4) as usize;
        let records = self.options.maximum_iterations * (RECORD_BYTES / 4) as usize;
        let records_start = state * self.registrations.len() + records * index;
        (
            &words[state * index..state * (index + 1)],
            &words[records_start..records_start + records],
        )
    }

    /// Appends the final pass and the readback copy, submits, and maps.
    fn submit_final(&self, mut encoder: wgpu::CommandEncoder) -> PendingRead {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU registration final pass"),
                timestamp_writes: None,
            });
            self.encode_final(&mut pass);
        }
        let states = self.states_bytes();
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.readback, 0, states);
        encoder.copy_buffer_to_buffer(&self.records, 0, &self.readback, states, self.records_bytes());
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        PendingRead::start(&self.readback, self.readback_size(), submission)
    }

    /// Registration `index`'s result from a readback.
    fn decode(&self, bytes: &[u8], index: usize) -> GpuRegistrationResult<GpuRigidIcpResult> {
        let (words, records) = self.registration_words(bytes, index);
        let registration = self.registrations[index];
        let float = |word: usize| f32::from_bits(words[word]);
        let u = |index: usize| words[32 + index];
        let f = |index: usize| f64::from(float(64 + index));
        let error = u(1);
        let detail = u(2) as usize;
        if error != 0 {
            return Err(match error {
                1 => RegistrationError::NoUsableCorrespondences { iteration: detail },
                2 => RegistrationError::InsufficientCorrespondences {
                    required: self.options.minimum_correspondences,
                    found: detail,
                },
                3 => RegistrationError::DegenerateSourceConstraints,
                4 => RegistrationError::DegenerateTargetConstraints,
                5 => RegistrationError::DegenerateCrossCovariance,
                6 => RegistrationError::ReflectedCorrespondences,
                7 => RegistrationError::IndeterminateReflectionConstraints,
                11 => RegistrationError::MissingTargetNormals,
                12 => RegistrationError::DegeneratePointToPlaneConstraints,
                13 => RegistrationError::PointToPlaneUpdateOutsideTrustRegion,
                14 => RegistrationError::UnrepresentableTransform,
                _ => RegistrationError::EigenSolveFailed,
            }
            .into());
        }
        let iteration_count = u(3) as usize;
        let iterations = (0..iteration_count)
            .map(|iteration| {
                let r = &records[iteration * 16..iteration * 16 + 16];
                let value = |word: usize| f64::from(f32::from_bits(r[word]));
                IcpIteration {
                    iteration,
                    distance_candidates: r[0] as usize,
                    retained_correspondences: r[1] as usize,
                    rejected_by_distance: r[2] as usize,
                    rejected_by_trimming: r[3] as usize,
                    zero_weight_correspondences: r[4] as usize,
                    positive_weight_correspondences: r[5] as usize,
                    root_mean_square_error_before: value(6),
                    root_mean_square_error_after: value(7),
                    translation_step: value(8),
                    rotation_step_radians: value(9),
                    reflection_candidate: r[10] != 0,
                    reflection_indeterminate: r[11] != 0,
                }
            })
            .collect();
        let rotation = Quat::from_xyzw(float(0), float(1), float(2), float(3)).normalize();
        let translation = Vec3::new(float(4), float(5), float(6));
        let transform = Mat4::from_rotation_translation(rotation, translation);
        let candidates = u(7) as usize;
        let retained = u(5) as usize;
        Ok(GpuRigidIcpResult {
            transform,
            report: GpuRigidIcpReport {
                termination: match u(4) {
                    1 => IcpTermination::ConvergedStep,
                    2 => IcpTermination::ConvergedError,
                    _ => IcpTermination::MaximumIterations,
                },
                iterations,
                source_point_count: registration.source_count,
                sampled_point_count: registration.sample_count,
                final_correspondence_count: retained,
                final_positive_weight_correspondence_count: u(24) as usize,
                final_zero_weight_correspondence_count: u(6) as usize,
                final_rejected_by_distance: registration.sample_count - candidates,
                final_rejected_by_trimming: candidates - retained,
                initial_root_mean_square_error: f(4),
                final_root_mean_square_error: f(5),
                final_median_error: f(6),
                final_maximum_error: f(7),
                reflection_candidate_observed: u(14) != 0,
                reflection_indeterminate_observed: u(15) != 0,
            },
        })
    }
}

/// A submitted registration run.
pub struct GpuRigidIcpRun<'a> {
    prepared: &'a mut GpuPreparedRigidIcp,
    /// The final readback of runs of up to `ITERATIONS_PER_SUBMISSION`
    /// iterations (longer ones are chunked by `run_chunked`).
    pending: Option<PendingRead>,
}

/// A pipelined run's submissions so far (see `submit_leading`).
struct Progress {
    submitted: usize,
    total: usize,
    /// The next chunk's iteration count (0: one submission).
    chunk: usize,
    next_flag: usize,
}

impl GpuRigidIcpRun<'_> {
    /// Waits for the run (submitting the remaining chunks of long runs).
    pub async fn finish(self) -> GpuRegistrationResult<GpuRigidIcpResult> {
        let GpuRigidIcpRun { prepared, pending } = self;
        let bytes = Self::raw(prepared, pending).await?;
        prepared.decode(&bytes, 0)
    }

    async fn finish_raw(self) -> GpuRegistrationResult<Vec<u8>> {
        Self::raw(self.prepared, self.pending).await
    }

    async fn raw(
        prepared: &mut GpuPreparedRigidIcp,
        pending: Option<PendingRead>,
    ) -> GpuRegistrationResult<Vec<u8>> {
        match pending {
            Some(pending) => {
                let size = prepared.readback_size();
                Ok(pending
                    .finish(&prepared.device, &prepared.readback, size)
                    .await?)
            }
            None => prepared.run_chunked().await,
        }
    }
}

/// A done-flag readback in flight (pipelined runs, native). Its wait ends
/// when its own mapping callback fired, while later chunks keep the queue
/// busy.
struct FlagRead {
    submission: wgpu::SubmissionIndex,
    /// 0 pending, 1 mapped, 2 failed.
    state: std::sync::Arc<std::sync::atomic::AtomicU32>,
}

impl FlagRead {
    fn start(buffer: &wgpu::Buffer, size: u64, submission: wgpu::SubmissionIndex) -> Self {
        let state = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let callback = state.clone();
        buffer
            .slice(..size)
            .map_async(wgpu::MapMode::Read, move |result| {
                let value = if result.is_ok() { 1 } else { 2 };
                callback.store(value, std::sync::atomic::Ordering::Release);
            });
        Self { submission, state }
    }

    /// Waits until the check's mapping was served.
    #[cfg(not(target_arch = "wasm32"))]
    async fn wait(&self, device: &GpuMeshDevice) -> GpuRegistrationResult<()> {
        use std::sync::atomic::Ordering;
        device
            .finish_polled_until(self.submission.clone(), || {
                self.state.load(Ordering::Acquire) != 0
            })
            .await?;
        Ok(())
    }

    fn finish(self, buffer: &wgpu::Buffer, size: u64) -> GpuRegistrationResult<Vec<u8>> {
        use std::sync::atomic::Ordering;
        #[cfg(target_arch = "wasm32")]
        let _ = self.submission;
        if self.state.load(Ordering::Acquire) != 1 {
            if self.state.load(Ordering::Acquire) == 2 {
                buffer.unmap();
            }
            return Err(GpuMeshAssetError::Execution("registration flag mapping failed".into()).into());
        }
        let bytes = buffer
            .slice(..size)
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?
            .to_vec();
        buffer.unmap();
        Ok(bytes)
    }
}

/// A mapped readback in flight. Dropped before `finish` settled its mapping
/// (a run dropped without `finish`, or a cancelled `finish`), it releases
/// the buffer: a mapping still pending is aborted and a completed one
/// unmapped, so the next run can copy into the buffer and map it again.
struct PendingRead {
    submission: wgpu::SubmissionIndex,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
    /// The buffer being mapped, until `finish` takes over its mapping.
    buffer: Option<wgpu::Buffer>,
}

impl PendingRead {
    fn start(buffer: &wgpu::Buffer, size: u64, submission: wgpu::SubmissionIndex) -> Self {
        let (sender, receiver) = oneshot::channel();
        buffer
            .slice(..size)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        Self {
            submission,
            receiver,
            buffer: Some(buffer.clone()),
        }
    }

    async fn finish(
        mut self,
        device: &GpuMeshDevice,
        buffer: &wgpu::Buffer,
        size: u64,
    ) -> GpuRegistrationResult<Vec<u8>> {
        #[cfg(not(target_arch = "wasm32"))]
        device.finish_polled(self.submission.clone()).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = &self.submission;
        let mapped = (&mut self.receiver).await.map_err(|_| {
            GpuMeshAssetError::Execution("registration map callback dropped".into())
        })?;
        // The mapping is settled; from here on this function releases it.
        self.buffer = None;
        if let Err(error) = mapped {
            buffer.unmap();
            return Err(GpuMeshAssetError::Execution(error.to_string()).into());
        }
        let bytes = buffer
            .slice(..size)
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?
            .to_vec();
        buffer.unmap();
        device.check_device()?;
        Ok(bytes)
    }
}

impl Drop for PendingRead {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        // Pending (`unmap` aborts it) or mapped; a failed or cancelled
        // mapping left nothing mapped.
        if matches!(self.receiver.try_recv(), Ok(None | Some(Ok(())))) {
            buffer.unmap();
        }
    }
}

/// A prepared GPU proper-similarity ICP run (see
/// [`GpuPreparedMeshQuery::prepare_similarity_icp`]).
pub struct GpuPreparedSimilarityIcp {
    inner: GpuPreparedRigidIcp,
}

/// The CPU `SimilarityIcpReport` without per-sample provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSimilarityIcpReport {
    pub termination: IcpTermination,
    pub iterations: Vec<SimilarityIcpIteration>,
    pub source_point_count: usize,
    pub sampled_point_count: usize,
    pub final_correspondence_count: usize,
    pub final_positive_weight_correspondence_count: usize,
    pub final_zero_weight_correspondence_count: usize,
    pub final_rejected_by_distance: usize,
    pub final_rejected_by_trimming: usize,
    pub initial_root_mean_square_error: f64,
    pub final_root_mean_square_error: f64,
    pub final_median_error: f64,
    pub final_maximum_error: f64,
    pub final_scale: f64,
    pub scale_clamp_observed: bool,
    pub reflection_candidate_observed: bool,
    pub reflection_indeterminate_observed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GpuSimilarityIcpResult {
    pub transform: Mat4,
    pub report: GpuSimilarityIcpReport,
}

impl GpuPreparedSimilarityIcp {
    pub fn sample_count(&self) -> usize {
        self.inner.sample_count
    }

    /// Runs the prepared similarity ICP from `options.initial_transform`.
    pub async fn run(&mut self) -> GpuRegistrationResult<GpuSimilarityIcpResult> {
        let bytes = self.inner.submit_async().await?.finish_raw().await?;
        decode_similarity(&self.inner, &bytes, 0)
    }
}

/// Registration `index`'s similarity result from a readback.
fn decode_similarity(
    inner: &GpuPreparedRigidIcp,
    bytes: &[u8],
    index: usize,
) -> GpuRegistrationResult<GpuSimilarityIcpResult> {
    let settings = inner.similarity.expect("similarity run");
    let (words, records) = inner.registration_words(bytes, index);
    let u = |index: usize| words[32 + index];
    if u(1) == 9 {
        return Err(SimilarityError::NonPositiveScale.into());
    }
    if u(1) == 10 {
        return Err(SimilarityError::ScaleOutsideBounds {
            scale: f64::from(f32::from_bits(u(2))),
            minimum: settings.minimum_scale,
            maximum: settings.maximum_scale,
        }
        .into());
    }
    // Everything shared with the rigid report (and its error mapping).
    let rigid = inner.decode(bytes, index)?;
    let iterations = rigid
        .report
        .iterations
        .iter()
        .map(|iteration| {
            let r = &records[iteration.iteration * 16..iteration.iteration * 16 + 16];
            let value = |word: usize| f64::from(f32::from_bits(r[word]));
            SimilarityIcpIteration {
                iteration: iteration.iteration,
                distance_candidates: iteration.distance_candidates,
                retained_correspondences: iteration.retained_correspondences,
                rejected_by_distance: iteration.rejected_by_distance,
                rejected_by_trimming: iteration.rejected_by_trimming,
                zero_weight_correspondences: iteration.zero_weight_correspondences,
                positive_weight_correspondences: iteration.positive_weight_correspondences,
                root_mean_square_error_before: iteration.root_mean_square_error_before,
                root_mean_square_error_after: iteration.root_mean_square_error_after,
                translation_step: iteration.translation_step,
                rotation_step_radians: iteration.rotation_step_radians,
                unconstrained_scale_step: value(12),
                applied_scale_step: value(13),
                scale_step_log_magnitude: value(13).ln().abs(),
                composed_scale: value(14),
                scale_was_clamped: r[15] != 0,
                reflection_candidate: iteration.reflection_candidate,
                reflection_indeterminate: iteration.reflection_indeterminate,
            }
        })
        .collect();
    let float = |word: usize| f32::from_bits(words[word]);
    let scale = float(24);
    let rotation = Quat::from_xyzw(float(0), float(1), float(2), float(3)).normalize();
    let translation = Vec3::new(float(4), float(5), float(6));
    let r = rigid.report;
    Ok(GpuSimilarityIcpResult {
        transform: Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            rotation,
            translation,
        ),
        report: GpuSimilarityIcpReport {
            termination: r.termination,
            iterations,
            source_point_count: r.source_point_count,
            sampled_point_count: r.sampled_point_count,
            final_correspondence_count: r.final_correspondence_count,
            final_positive_weight_correspondence_count: r
                .final_positive_weight_correspondence_count,
            final_zero_weight_correspondence_count: r.final_zero_weight_correspondence_count,
            final_rejected_by_distance: r.final_rejected_by_distance,
            final_rejected_by_trimming: r.final_rejected_by_trimming,
            initial_root_mean_square_error: r.initial_root_mean_square_error,
            final_root_mean_square_error: r.final_root_mean_square_error,
            final_median_error: r.final_median_error,
            final_maximum_error: r.final_maximum_error,
            final_scale: f64::from(scale),
            scale_clamp_observed: u(26) != 0,
            reflection_candidate_observed: r.reflection_candidate_observed,
            reflection_indeterminate_observed: r.reflection_indeterminate_observed,
        },
    })
}

/// The CPU `PointToPlaneIcpResult` without per-sample provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuPointToPlaneIcpResult {
    pub transform: Mat4,
    pub termination: IcpTermination,
    pub iterations: Vec<IcpIteration>,
    pub source_point_count: usize,
    pub sampled_point_count: usize,
    pub final_root_mean_square_plane_error: f64,
}

/// A prepared GPU point-to-plane ICP run (see
/// [`GpuPreparedMeshQuery::prepare_point_to_plane_icp`]): every iteration in
/// one submission and one readback, as the point-to-surface run.
pub struct GpuPreparedPointToPlaneIcp {
    inner: GpuPreparedRigidIcp,
}

impl GpuPreparedPointToPlaneIcp {
    pub fn sample_count(&self) -> usize {
        self.inner.sample_count
    }

    /// Runs the prepared point-to-plane ICP from the initial transform.
    pub async fn run(&mut self) -> GpuRegistrationResult<GpuPointToPlaneIcpResult> {
        GpuPointToPlaneIcpRun { run: self.inner.submit_async().await? }.finish().await
    }

    /// Testing: see [`GpuPreparedRigidIcp::set_pipeline_first_chunk`].
    #[doc(hidden)]
    pub fn set_pipeline_first_chunk(&mut self, chunk: usize) {
        self.inner.set_pipeline_first_chunk(chunk);
    }

    /// Submits a run without waiting (see [`GpuPreparedRigidIcp::submit`]).
    pub fn submit(&mut self) -> GpuRegistrationResult<GpuPointToPlaneIcpRun<'_>> {
        Ok(GpuPointToPlaneIcpRun {
            run: self.inner.submit()?,
        })
    }

    /// [`Self::submit`] that gives its thread back while the GPU works.
    pub async fn submit_async(&mut self) -> GpuRegistrationResult<GpuPointToPlaneIcpRun<'_>> {
        Ok(GpuPointToPlaneIcpRun {
            run: self.inner.submit_async().await?,
        })
    }
}

/// A submitted point-to-plane run.
pub struct GpuPointToPlaneIcpRun<'a> {
    run: GpuRigidIcpRun<'a>,
}

impl GpuPointToPlaneIcpRun<'_> {
    pub async fn finish(self) -> GpuRegistrationResult<GpuPointToPlaneIcpResult> {
        let GpuRigidIcpRun { prepared, pending } = self.run;
        let bytes = GpuRigidIcpRun::raw(prepared, pending).await?;
        decode_plane(prepared, &bytes, 0)
    }
}

/// Registration `index`'s point-to-plane result from a readback.
fn decode_plane(
    inner: &GpuPreparedRigidIcp,
    bytes: &[u8],
    index: usize,
) -> GpuRegistrationResult<GpuPointToPlaneIcpResult> {
    let rigid = inner.decode(bytes, index)?;
    Ok(GpuPointToPlaneIcpResult {
        transform: rigid.transform,
        termination: rigid.report.termination,
        iterations: rigid.report.iterations,
        source_point_count: rigid.report.source_point_count,
        sampled_point_count: rigid.report.sampled_point_count,
        final_root_mean_square_plane_error: rigid.report.final_root_mean_square_error,
    })
}

/// The runs of a registration batch.
enum BatchRuns {
    /// One run serving every registration (one workgroup each).
    Fused(GpuPreparedRigidIcp),
    /// One run per registration, submitted one after another.
    Separate(Vec<GpuPreparedRigidIcp>),
}

struct IcpBatch {
    options: RigidIcpOptions,
    runs: BatchRuns,
}

impl IcpBatch {
    fn len(&self) -> usize {
        match &self.runs {
            BatchRuns::Fused(run) => run.registrations.len(),
            BatchRuns::Separate(runs) => runs.len(),
        }
    }

    fn sample_counts(&self) -> Vec<usize> {
        match &self.runs {
            BatchRuns::Fused(run) => run
                .registrations
                .iter()
                .map(|registration| registration.sample_count)
                .collect(),
            BatchRuns::Separate(runs) => runs.iter().map(|run| run.sample_count).collect(),
        }
    }

    fn set_initial_transforms(&mut self, transforms: &[Mat4]) -> GpuRegistrationResult<()> {
        if transforms.len() != self.len() {
            return Err(RegistrationError::InvalidOptions(
                "one initial transform per registration of the batch is required",
            )
            .into());
        }
        let mut initial = Vec::with_capacity(transforms.len());
        for &transform in transforms {
            let options = RigidIcpOptions {
                initial_transform: transform,
                ..self.options
            };
            initial.push(rigid_initial(options.validate()?.initial_transform));
        }
        match &mut self.runs {
            BatchRuns::Fused(run) => run.initial = initial,
            BatchRuns::Separate(runs) => {
                for (run, initial) in runs.iter_mut().zip(initial) {
                    run.initial = vec![initial];
                }
            }
        }
        Ok(())
    }

    fn submit(&mut self) -> GpuRegistrationResult<IcpBatchRun<'_>> {
        pollster::block_on(self.submit_async())
    }

    async fn submit_async(&mut self) -> GpuRegistrationResult<IcpBatchRun<'_>> {
        Ok(match &mut self.runs {
            BatchRuns::Fused(run) => IcpBatchRun::Fused(run.submit_async().await?),
            BatchRuns::Separate(runs) => {
                let mut started = Vec::with_capacity(runs.len());
                for run in runs {
                    started.push(run.submit_async().await?);
                }
                IcpBatchRun::Separate(started)
            }
        })
    }
}

enum IcpBatchRun<'a> {
    Fused(GpuRigidIcpRun<'a>),
    Separate(Vec<GpuRigidIcpRun<'a>>),
}

/// Per registration of a batch: its result, or its registration error.
pub type GpuIcpBatchResults<T> = Vec<GpuRegistrationResult<T>>;

type BatchDecode<T> = fn(&GpuPreparedRigidIcp, &[u8], usize) -> GpuRegistrationResult<T>;

impl IcpBatchRun<'_> {
    /// Every registration's result in order; device errors fail the batch.
    async fn finish_with<T>(
        self,
        decode: BatchDecode<T>,
    ) -> GpuRegistrationResult<GpuIcpBatchResults<T>> {
        let runs = match self {
            IcpBatchRun::Fused(run) => vec![run],
            IcpBatchRun::Separate(runs) => runs,
        };
        let mut results = Vec::new();
        for GpuRigidIcpRun { prepared, pending } in runs {
            let bytes = GpuRigidIcpRun::raw(prepared, pending).await?;
            for index in 0..prepared.registrations.len() {
                results.push(decode(prepared, &bytes, index));
            }
        }
        Ok(results)
    }
}

/// A prepared batch of GPU point-to-surface ICP runs (see
/// [`GpuPreparedMeshQuery::prepare_rigid_icp_batch`]).
pub struct GpuPreparedRigidIcpBatch {
    batch: IcpBatch,
}

impl GpuPreparedRigidIcpBatch {
    /// The number of registrations.
    pub fn len(&self) -> usize {
        self.batch.len()
    }

    pub fn is_empty(&self) -> bool {
        self.batch.len() == 0
    }

    /// Each registration's sample count.
    pub fn sample_counts(&self) -> Vec<usize> {
        self.batch.sample_counts()
    }

    /// Replaces every registration's initial transform (one per
    /// registration, validated as `RigidIcpOptions::initial_transform`) for
    /// the following runs.
    pub fn set_initial_transforms(&mut self, transforms: &[Mat4]) -> GpuRegistrationResult<()> {
        self.batch.set_initial_transforms(transforms)
    }

    /// Runs every registration; per registration its result or its CPU
    /// registration error.
    pub async fn run(&mut self) -> GpuRegistrationResult<GpuIcpBatchResults<GpuRigidIcpResult>> {
        GpuRigidIcpBatchRun { run: self.batch.submit_async().await? }.finish().await
    }

    /// Submits the batch without waiting (see [`GpuPreparedRigidIcp::submit`]).
    pub fn submit(&mut self) -> GpuRegistrationResult<GpuRigidIcpBatchRun<'_>> {
        Ok(GpuRigidIcpBatchRun {
            run: self.batch.submit()?,
        })
    }

    /// [`Self::submit`] that gives its thread back while the GPU works.
    pub async fn submit_async(&mut self) -> GpuRegistrationResult<GpuRigidIcpBatchRun<'_>> {
        Ok(GpuRigidIcpBatchRun {
            run: self.batch.submit_async().await?,
        })
    }
}

/// A submitted point-to-surface ICP batch.
pub struct GpuRigidIcpBatchRun<'a> {
    run: IcpBatchRun<'a>,
}

impl GpuRigidIcpBatchRun<'_> {
    pub async fn finish(self) -> GpuRegistrationResult<GpuIcpBatchResults<GpuRigidIcpResult>> {
        self.run.finish_with(GpuPreparedRigidIcp::decode).await
    }
}

/// A prepared batch of GPU point-to-plane ICP runs (see
/// [`GpuPreparedMeshQuery::prepare_point_to_plane_icp_batch`]).
pub struct GpuPreparedPointToPlaneIcpBatch {
    batch: IcpBatch,
}

impl GpuPreparedPointToPlaneIcpBatch {
    /// The number of registrations.
    pub fn len(&self) -> usize {
        self.batch.len()
    }

    pub fn is_empty(&self) -> bool {
        self.batch.len() == 0
    }

    /// Each registration's sample count.
    pub fn sample_counts(&self) -> Vec<usize> {
        self.batch.sample_counts()
    }

    /// Replaces every registration's initial transform (see
    /// [`GpuPreparedRigidIcpBatch::set_initial_transforms`]).
    pub fn set_initial_transforms(&mut self, transforms: &[Mat4]) -> GpuRegistrationResult<()> {
        self.batch.set_initial_transforms(transforms)
    }

    /// Runs every registration; per registration its result or its CPU
    /// registration error.
    pub async fn run(
        &mut self,
    ) -> GpuRegistrationResult<GpuIcpBatchResults<GpuPointToPlaneIcpResult>> {
        GpuPointToPlaneIcpBatchRun { run: self.batch.submit_async().await? }.finish().await
    }

    /// Submits the batch without waiting.
    pub fn submit(&mut self) -> GpuRegistrationResult<GpuPointToPlaneIcpBatchRun<'_>> {
        Ok(GpuPointToPlaneIcpBatchRun {
            run: self.batch.submit()?,
        })
    }

    /// [`Self::submit`] that gives its thread back while the GPU works.
    pub async fn submit_async(&mut self) -> GpuRegistrationResult<GpuPointToPlaneIcpBatchRun<'_>> {
        Ok(GpuPointToPlaneIcpBatchRun {
            run: self.batch.submit_async().await?,
        })
    }
}

/// A submitted point-to-plane ICP batch.
pub struct GpuPointToPlaneIcpBatchRun<'a> {
    run: IcpBatchRun<'a>,
}

impl GpuPointToPlaneIcpBatchRun<'_> {
    pub async fn finish(
        self,
    ) -> GpuRegistrationResult<GpuIcpBatchResults<GpuPointToPlaneIcpResult>> {
        self.run.finish_with(decode_plane).await
    }
}

/// Completion of a submission without a readback (the GPU-only fence).
struct Fence {
    submission: Option<wgpu::SubmissionIndex>,
    #[cfg(target_arch = "wasm32")]
    done: Option<oneshot::Receiver<()>>,
}

impl Fence {
    fn start(device: &GpuMeshDevice, submission: wgpu::SubmissionIndex) -> Self {
        #[cfg(target_arch = "wasm32")]
        let done = {
            let (sender, receiver) = oneshot::channel();
            device.raw_queue().on_submitted_work_done(move || {
                let _ = sender.send(());
            });
            Some(receiver)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let _ = device;
        Self {
            submission: Some(submission),
            #[cfg(target_arch = "wasm32")]
            done,
        }
    }

    /// Waits until the submission completed (once; later calls return).
    async fn wait(&mut self, device: &GpuMeshDevice) -> GpuRegistrationResult<()> {
        let Some(submission) = self.submission.clone() else {
            return Ok(());
        };
        #[cfg(not(target_arch = "wasm32"))]
        device.finish_polled(submission).await?;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = submission;
            if let Some(done) = &mut self.done {
                done.await.map_err(|_| {
                    GpuMeshAssetError::Execution("registration fence callback dropped".into())
                })?;
                self.done = None;
            }
        }
        self.submission = None;
        device.check_device()?;
        Ok(())
    }
}

/// A registration run whose result stays on the GPU: [`Self::wait`] is the
/// completion fence (the pose is then in
/// [`GpuPreparedRigidIcp::state_buffer`]), [`Self::download`] emits the
/// result to the host (the same result as [`GpuRigidIcpRun::finish`]).
pub struct GpuResidentRigidIcpRun<'a> {
    prepared: &'a mut GpuPreparedRigidIcp,
    fence: Fence,
}

impl GpuResidentRigidIcpRun<'_> {
    /// Waits for the run to complete on the GPU, without a readback.
    pub async fn wait(&mut self) -> GpuRegistrationResult<()> {
        self.fence.wait(&self.prepared.device).await
    }

    /// The run state on the GPU (see [`GpuPreparedRigidIcp::state_buffer`]).
    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.state
    }

    /// Waits, then copies the result to the host.
    pub async fn download(mut self) -> GpuRegistrationResult<GpuRigidIcpResult> {
        let bytes = self.download_raw().await?;
        self.prepared.decode(&bytes, 0)
    }

    async fn download_raw(&mut self) -> GpuRegistrationResult<Vec<u8>> {
        self.wait().await?;
        self.prepared.download_raw().await
    }
}

impl GpuPreparedSimilarityIcp {
    /// Submits a run whose result stays on the GPU (see
    /// [`GpuPreparedRigidIcp::submit_resident`]).
    pub fn submit_resident(&mut self) -> GpuRegistrationResult<GpuResidentSimilarityIcpRun<'_>> {
        Ok(GpuResidentSimilarityIcpRun {
            run: self.inner.submit_resident()?,
        })
    }

    /// [`Self::submit_resident`] that gives its thread back while the GPU
    /// works.
    pub async fn submit_resident_async(
        &mut self,
    ) -> GpuRegistrationResult<GpuResidentSimilarityIcpRun<'_>> {
        Ok(GpuResidentSimilarityIcpRun {
            run: self.inner.submit_resident_async().await?,
        })
    }
}

/// A similarity run whose result stays on the GPU.
pub struct GpuResidentSimilarityIcpRun<'a> {
    run: GpuResidentRigidIcpRun<'a>,
}

impl GpuResidentSimilarityIcpRun<'_> {
    pub async fn wait(&mut self) -> GpuRegistrationResult<()> {
        self.run.wait().await
    }

    pub fn state_buffer(&self) -> &wgpu::Buffer {
        self.run.state_buffer()
    }

    pub async fn download(mut self) -> GpuRegistrationResult<GpuSimilarityIcpResult> {
        let bytes = self.run.download_raw().await?;
        decode_similarity(self.run.prepared, &bytes, 0)
    }
}

impl GpuPreparedPointToPlaneIcp {
    /// Submits a run whose result stays on the GPU (see
    /// [`GpuPreparedRigidIcp::submit_resident`]).
    pub fn submit_resident(&mut self) -> GpuRegistrationResult<GpuResidentPointToPlaneIcpRun<'_>> {
        Ok(GpuResidentPointToPlaneIcpRun {
            run: self.inner.submit_resident()?,
        })
    }

    /// [`Self::submit_resident`] that gives its thread back while the GPU
    /// works.
    pub async fn submit_resident_async(
        &mut self,
    ) -> GpuRegistrationResult<GpuResidentPointToPlaneIcpRun<'_>> {
        Ok(GpuResidentPointToPlaneIcpRun {
            run: self.inner.submit_resident_async().await?,
        })
    }
}

/// A point-to-plane run whose result stays on the GPU.
pub struct GpuResidentPointToPlaneIcpRun<'a> {
    run: GpuResidentRigidIcpRun<'a>,
}

impl GpuResidentPointToPlaneIcpRun<'_> {
    pub async fn wait(&mut self) -> GpuRegistrationResult<()> {
        self.run.wait().await
    }

    pub fn state_buffer(&self) -> &wgpu::Buffer {
        self.run.state_buffer()
    }

    pub async fn download(mut self) -> GpuRegistrationResult<GpuPointToPlaneIcpResult> {
        let bytes = self.run.download_raw().await?;
        decode_plane(self.run.prepared, &bytes, 0)
    }
}

/// A batch whose results stay on the GPU: one resident run (fused), or one
/// per registration.
pub struct GpuResidentIcpBatchRun<'a> {
    runs: Vec<GpuResidentRigidIcpRun<'a>>,
}

impl IcpBatch {
    async fn submit_resident_async(
        &mut self,
    ) -> GpuRegistrationResult<GpuResidentIcpBatchRun<'_>> {
        let runs = match &mut self.runs {
            BatchRuns::Fused(run) => vec![run.submit_resident_async().await?],
            BatchRuns::Separate(runs) => {
                let mut submitted = Vec::with_capacity(runs.len());
                for run in runs {
                    submitted.push(run.submit_resident_async().await?);
                }
                submitted
            }
        };
        Ok(GpuResidentIcpBatchRun { runs })
    }
}

impl GpuResidentIcpBatchRun<'_> {
    /// Waits for every registration to complete on the GPU.
    pub async fn wait(&mut self) -> GpuRegistrationResult<()> {
        for run in &mut self.runs {
            run.wait().await?;
        }
        Ok(())
    }

    /// The state buffers on the GPU: one for a fused batch (registration
    /// r's block at r × 336 bytes), else one per registration.
    pub fn state_buffers(&self) -> Vec<&wgpu::Buffer> {
        self.runs.iter().map(GpuResidentRigidIcpRun::state_buffer).collect()
    }

    async fn download_with<T>(
        self,
        decode: BatchDecode<T>,
    ) -> GpuRegistrationResult<GpuIcpBatchResults<T>> {
        let mut results = Vec::new();
        for mut run in self.runs {
            let bytes = run.download_raw().await?;
            for index in 0..run.prepared.registrations.len() {
                results.push(decode(run.prepared, &bytes, index));
            }
        }
        Ok(results)
    }

    /// Point-to-surface results (a rigid batch).
    pub async fn download_rigid(
        self,
    ) -> GpuRegistrationResult<GpuIcpBatchResults<GpuRigidIcpResult>> {
        self.download_with(GpuPreparedRigidIcp::decode).await
    }

    /// Point-to-plane results (a point-to-plane batch).
    pub async fn download_point_to_plane(
        self,
    ) -> GpuRegistrationResult<GpuIcpBatchResults<GpuPointToPlaneIcpResult>> {
        self.download_with(decode_plane).await
    }
}

impl GpuPreparedRigidIcpBatch {
    /// Submits the batch with its results staying on the GPU; download with
    /// [`GpuResidentIcpBatchRun::download_rigid`].
    pub fn submit_resident(&mut self) -> GpuRegistrationResult<GpuResidentIcpBatchRun<'_>> {
        pollster::block_on(self.submit_resident_async())
    }

    /// [`Self::submit_resident`] that gives its thread back while the GPU
    /// works.
    pub async fn submit_resident_async(
        &mut self,
    ) -> GpuRegistrationResult<GpuResidentIcpBatchRun<'_>> {
        self.batch.submit_resident_async().await
    }
}

impl GpuPreparedPointToPlaneIcpBatch {
    /// Submits the batch with its results staying on the GPU; download with
    /// [`GpuResidentIcpBatchRun::download_point_to_plane`].
    pub fn submit_resident(&mut self) -> GpuRegistrationResult<GpuResidentIcpBatchRun<'_>> {
        pollster::block_on(self.submit_resident_async())
    }

    /// [`Self::submit_resident`] that gives its thread back while the GPU
    /// works.
    pub async fn submit_resident_async(
        &mut self,
    ) -> GpuRegistrationResult<GpuResidentIcpBatchRun<'_>> {
        self.batch.submit_resident_async().await
    }
}

#[cfg(test)]
#[path = "gpu_registration_warm_tests.rs"]
mod warm_tests;
