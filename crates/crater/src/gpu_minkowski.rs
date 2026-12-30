//! GPU-accelerated exact convex Minkowski sums and differences, equal to
//! [`crate::minkowski::convex_minkowski_prepared`] (and the other CPU entry
//! points) bit for bit.
//!
//! The CPU result is the convex hull of every distinct rounded candidate
//! `a Ãƒâ€šÃ‚Â± b` of the unique operand points, with ranks among the sorted distinct
//! candidates as hull sources, one disposition per distinct candidate, and
//! complete point-pair provenance. The GPU path (`gpu_minkowski.wgsl`)
//! reproduces it as follows:
//!
//! 1. Each operand's extreme points for fixed directions are found on the GPU
//!    once per prepared operand. Pairing the extremes of both operands gives
//!    candidates near the extremes of the sum; their exact hulls are a coarse
//!    and a fine inner polytope of the candidate set (`convex/gpu_support.rs`,
//!    the machinery of [`crate::gpu_convex::GpuConvexHull`]).
//! 2. The GPU rounds every pair's candidate exactly like the CPU (inputs whose
//!    sums could be subnormal or overflow are not served) and keeps the pairs
//!    not certified strictly inside both polytopes, with their direction
//!    cells. Every hull vertex and every pair equal to one survives.
//! 3. The CPU sorts the distinct surviving candidates (an order-preserving
//!    subsequence of the CPU's sorted candidates) and builds their hull with
//!    the GPU hull's per-cell assembly; the canonical hull only depends on
//!    the relative order of its points, so it equals the CPU hull up to the
//!    source indices.
//! 4. Meanwhile the GPU inserts every candidate into a hash table (one entry
//!    per distinct candidate) and then, while the CPU builds the hull,
//!    counts for every distinct candidate the sorted surviving candidates
//!    below it. The prefix sums are the survivors' ranks among the distinct
//!    candidates (the hull vertices are survivors) and their total is the
//!    distinct candidate count, so the CPU maps the hull's sources back,
//!    fills the dispositions and expands the provenance of the surviving
//!    pairs. Only the survivor readback blocks; the rank readback is
//!    normally complete when the hull is.
//!
//! [`GpuConvexMinkowski::minkowski_prepared_group`] runs several calls with
//! one call's CPU hull overlapping the next call's GPU passes.
//!
//! Inputs below [`GPU_MINIMUM_PAIRS`], with coordinates above 2^59 or nonzero
//! coordinates below 2^-100 in magnitude, with fewer than three affine
//! dimensions, or beyond the device's buffer limits run the CPU path, so every
//! call returns the CPU's result or error. GPU failures (a lost device, a
//! failed readback) are returned as [`GpuConvexMinkowskiError::Gpu`].
#[path = "gpu_minkowski_resident.rs"]
mod resident;
pub use resident::{
    GpuMinkowskiReportOutput, GpuOwnedMinkowskiBuilder, GpuOwnedMinkowskiReport,
    GpuResidentMinkowskiBuilder,
};

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use futures_channel::oneshot;
use rayon::prelude::*;

use crate::Mesh;
use crate::convex::gpu_support::{self, GpuHullFace, InnerPolytope};
use crate::convex::{
    ConvexHull3d, ConvexHull3dGeometry, ConvexHullOptions, InputPointDisposition, convex_hull_3d,
};
use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice};
use crate::minkowski::{
    ConvexMinkowskiError, ConvexMinkowskiOperation, ConvexMinkowskiOptions,
    ConvexMinkowskiResult, MinkowskiOperand, MinkowskiSourcePair, MinkowskiVertexProvenance,
    PreparedMinkowskiOperand, candidate_point, compare_points, convex_minkowski_prepared,
    prepared_pair_counts,
};

/// Directions of the coarse inner polytope (at most 508 faces, two tiles).
pub const COARSE_DIRECTIONS: usize = 256;
/// Directions of the fine inner polytope (at most 4092 faces, 16 tiles).
pub const FINE_DIRECTIONS: usize = 2048;
const DIRECTION_COUNT: usize = COARSE_DIRECTIONS + FINE_DIRECTIONS;
const COARSE_TILES: usize = 2 * COARSE_DIRECTIONS / 256;
const FINE_TILES: usize = 2 * FINE_DIRECTIONS / 256;
/// Points per `extremes_partial` workgroup (the shader's `CHUNK`).
const CHUNK: usize = 4096;
/// Table slots per `rank` workgroup (256 threads, 16 slots each).
const RANK_SLOTS_PER_GROUP: usize = 4096;
/// Hull vertex counts below this aggregate the rank histogram in workgroup
/// memory (the shader's `HISTOGRAM_SLOTS`).
const LOCAL_HISTOGRAM_SLOTS: usize = 2048;
/// Survivor sets up to this size are hulled directly by `convex_hull_3d`
/// rather than per direction cell (measured crossover, same result).
const DIRECT_HULL_MAX_POINTS: usize = 8192;
/// Idle scratch buffer sets kept between calls (grouped calls run up to
/// this many members at once).
const MAX_POOLED_SCRATCH: usize = 3;
/// Host loops shorter than this run on the calling thread: waking the
/// thread pool costs more than the work.
const PARALLEL_MIN_ITEMS: usize = 16_384;
/// Below this many candidate pairs the CPU is faster than the round trips.
pub const GPU_MINIMUM_PAIRS: usize = 65_536;
/// Largest operand coordinate magnitude served (2^59): candidates stay
/// within 2^60, where the certified f32 face tests are valid.
const MAX_GPU_COORDINATE_BITS: u32 = 0x5d00_0000;
/// Smallest nonzero operand coordinate magnitude served (2^-100): every
/// nonzero candidate is then at least 2^-123, a normal f32, so GPUs that
/// flush subnormals round candidates exactly like the CPU.
const MIN_GPU_COORDINATE_BITS: u32 = 0x0d80_0000;
/// Counter slots (u32): candidates, survivors, table failures, spare.
const COUNTERS_BYTES: u64 = 16;
/// Largest speculative survivor list read with the counters.
const MAX_SURVIVOR_CAPACITY: usize = 1 << 23;

/// Errors of GPU Minkowski operations: GPU failures or the CPU contract's own
/// errors.
#[derive(Debug)]
pub enum GpuConvexMinkowskiError {
    Gpu(GpuMeshAssetError),
    Minkowski(ConvexMinkowskiError),
}

impl std::fmt::Display for GpuConvexMinkowskiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Minkowski(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GpuConvexMinkowskiError {}

impl From<GpuMeshAssetError> for GpuConvexMinkowskiError {
    fn from(error: GpuMeshAssetError) -> Self {
        Self::Gpu(error)
    }
}

impl From<ConvexMinkowskiError> for GpuConvexMinkowskiError {
    fn from(error: ConvexMinkowskiError) -> Self {
        Self::Minkowski(error)
    }
}

impl From<crate::convex::ConvexHullError> for GpuConvexMinkowskiError {
    fn from(error: crate::convex::ConvexHullError) -> Self {
        Self::Minkowski(ConvexMinkowskiError::ConvexHull(error))
    }
}

/// Member index and result, from one worker of a group.
#[cfg(not(target_arch = "wasm32"))]
type GroupResults = Vec<(usize, GpuResult<ConvexMinkowskiResult>)>;

type GpuResult<T> = Result<T, GpuConvexMinkowskiError>;

/// One member of [`GpuConvexMinkowski::minkowski_prepared_group`]: left
/// operand, right operand, operation.
pub type GpuMinkowskiMember<'a> = (
    &'a GpuMinkowskiOperand,
    &'a GpuMinkowskiOperand,
    ConvexMinkowskiOperation,
);

/// A prepared operand with its unique points resident on one device.
pub struct GpuMinkowskiOperand {
    device: GpuMeshDevice,
    /// Identifies the operand in the inner-polytope cache.
    id: u64,
    prepared: Arc<PreparedMinkowskiOperand>,
    /// Unique points as `[f32; 4]`, `None` when the operand is not served.
    points: Option<wgpu::Buffer>,
    /// Extreme unique-point indices for the directions and, after them, for
    /// the negated directions (`2 * DIRECTION_COUNT` entries).
    extremes: Arc<Vec<u32>>,
}

impl GpuMinkowskiOperand {
    /// The same operand for another thread, without copying its points.
    #[cfg(not(target_arch = "wasm32"))]
    fn share(&self) -> Self {
        Self {
            device: self.device.clone(),
            id: self.id,
            prepared: self.prepared.clone(),
            points: self.points.clone(),
            extremes: self.extremes.clone(),
        }
    }

    /// The CPU operand (for CPU calls and provenance).
    pub fn prepared(&self) -> &PreparedMinkowskiOperand {
        &self.prepared
    }

    /// Whether the GPU path can serve this operand (coordinate range and
    /// device buffer limits).
    pub fn is_served(&self) -> bool {
        self.points.is_some()
    }
}

/// The hull geometry of a Minkowski operation with its mesh resident on the
/// device (the hull assembly runs on the CPU, so a host copy exists too).
pub struct GpuMinkowskiGeometry {
    /// `convex_minkowski_prepared(..)?.candidate_hull.geometry`.
    pub geometry: ConvexHull3dGeometry,
    /// The planar or solid hull mesh on the device, uploads complete; `None`
    /// for lower affine dimensions.
    pub resident: Option<GpuMinkowskiMesh>,
}

/// A hull mesh resident on the device: `[f32; 4]` positions (w = 1) and
/// `[u32; 3]` triangles, usable as storage, vertex and index buffers.
pub struct GpuMinkowskiMesh {
    device: GpuMeshDevice,
    positions: wgpu::Buffer,
    triangles: wgpu::Buffer,
    vertex_count: usize,
    triangle_count: usize,
}

impl GpuMinkowskiMesh {
    fn upload(device: &GpuMeshDevice, mesh: &Mesh) -> Self {
        let raw = device.raw_device();
        let positions = mesh
            .vertices()
            .iter()
            .map(|p| [p[0], p[1], p[2], 1.0])
            .collect::<Vec<[f32; 4]>>();
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_SRC;
        let create = |label, contents: &[u8], usage| {
            crate::gpu_kept::KeptDevice::create_buffer_init(
                raw,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                },
            )
        };
        Self {
            device: device.clone(),
            positions: create(
                "BoolCompute Minkowski hull positions",
                bytemuck::cast_slice(&positions),
                usage,
            ),
            triangles: create(
                "BoolCompute Minkowski hull triangles",
                bytemuck::cast_slice(mesh.triangles()),
                usage | wgpu::BufferUsages::INDEX,
            ),
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
        }
    }

    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.positions
    }

    pub fn triangle_buffer(&self) -> &wgpu::Buffer {
        &self.triangles
    }

    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    /// Emits the resident mesh to host memory (GPU->CPU readback).
    pub async fn download(&self) -> Result<Mesh, GpuMeshAssetError> {
        let raw = self.device.raw_device();
        let position_bytes = self.positions.size();
        let triangle_bytes = self.triangles.size();
        let readback = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute Minkowski hull readback"),
            size: position_bytes + triangle_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("BoolCompute Minkowski hull download"),
        });
        encoder.copy_buffer_to_buffer(&self.positions, 0, &readback, 0, position_bytes);
        encoder.copy_buffer_to_buffer(&self.triangles, 0, &readback, position_bytes, triangle_bytes);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let slice = readback.slice(..);
        let receiver = map_read(&slice);
        #[cfg(not(target_arch = "wasm32"))]
        self.device.finish_polled(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        receiver
            .await
            .map_err(|_| GpuMeshAssetError::Execution("Minkowski map callback dropped".into()))?
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let words = read_words(&slice)?;
        readback.unmap();
        let split = position_bytes as usize / 4;
        let vertices = bytemuck::cast_slice::<u32, [f32; 4]>(&words[..split])
            [..self.vertex_count]
            .iter()
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        let triangles =
            bytemuck::cast_slice::<u32, [u32; 3]>(&words[split..])[..self.triangle_count].to_vec();
        Mesh::new(vertices, triangles).map_err(|error| GpuMeshAssetError::Execution(error.to_string()))
    }
}

/// Reusable GPU Minkowski kernels and buffers for one device.
pub struct GpuConvexMinkowski {
    device: GpuMeshDevice,
    extremes_partial: wgpu::ComputePipeline,
    extremes_reduce: wgpu::ComputePipeline,
    classify_coarse: wgpu::ComputePipeline,
    classify_fine: wgpu::ComputePipeline,
    fine_args: wgpu::ComputePipeline,
    insert: wgpu::ComputePipeline,
    rank_global: wgpu::ComputePipeline,
    rank_local: wgpu::ComputePipeline,
    /// The fixed directions followed by their negations.
    directions: wgpu::Buffer,
    /// Idle scratch buffers (one per concurrent call, at most
    /// `MAX_POOLED_SCRATCH` kept).
    scratch: Arc<Mutex<Vec<Scratch>>>,
    /// The inner polytopes of the most recent operand pair.
    polytopes: Arc<PolytopeCache>,
    survivor_hint: Arc<AtomicUsize>,
    last_used_gpu: Arc<AtomicBool>,
}

type PolytopeCache = Mutex<Option<(PolytopeKey, Arc<Option<Polytopes>>)>>;

/// Left operand, right operand, difference.
type PolytopeKey = (u64, u64, bool);

static NEXT_OPERAND_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The coarse and fine inner polytopes of one operand pair, with the face
/// lists padded to whole tiles.
struct Polytopes {
    coarse_faces: Vec<GpuHullFace>,
    fine_faces: Vec<GpuHullFace>,
    fine: InnerPolytope,
    fine_points: Vec<[f32; 3]>,
}

impl Polytopes {
    /// `None` when the paired extremes do not span a volume.
    #[allow(clippy::new_ret_no_self)]
    fn new(
        left: &[[f32; 3]],
        right: &[[f32; 3]],
        operation: ConvexMinkowskiOperation,
        left_extreme: impl Fn(usize) -> usize,
        right_extreme: impl Fn(usize) -> usize,
    ) -> Option<Self> {
        let points = (0..DIRECTION_COUNT)
            .map(|direction| {
                candidate_point(
                    left[left_extreme(direction)],
                    right[right_extreme(direction)],
                    operation,
                )
            })
            .collect::<Vec<_>>();
        let (coarse_points, fine_points) = points.split_at(COARSE_DIRECTIONS);
        // The operands are tested unscaled, so the face planes use scale 1.
        let coarse =
            gpu_support::inner_polytope(coarse_points, 0..COARSE_DIRECTIONS, false, [1.0; 3])?;
        let fine = gpu_support::inner_polytope(fine_points, 0..FINE_DIRECTIONS, true, [1.0; 3])?;
        if coarse.faces.len() > COARSE_TILES * 256 || fine.faces.len() > FINE_TILES * 256 {
            return None;
        }
        let mut coarse_faces = coarse.faces;
        coarse_faces.resize(COARSE_TILES * 256, GpuHullFace::PADDING);
        let mut fine_faces = fine.faces.clone();
        fine_faces.resize(FINE_TILES * 256, GpuHullFace::PADDING);
        Some(Self {
            coarse_faces,
            fine_faces,
            fine,
            fine_points: fine_points.to_vec(),
        })
    }
}

/// Per-call buffers for up to `pairs` candidate pairs.
struct Scratch {
    /// The operand pair whose faces the face buffers hold.
    faces_key: Option<PolytopeKey>,
    pairs: usize,
    table_slots: usize,
    candidate_capacity: usize,
    survivor_capacity: usize,
    hull_capacity: usize,
    params: wgpu::Buffer,
    coarse_faces: wgpu::Buffer,
    fine_faces: wgpu::Buffer,
    counters: wgpu::Buffer,
    candidates: wgpu::Buffer,
    survivors: wgpu::Buffer,
    table: wgpu::Buffer,
    dispatch_args: wgpu::Buffer,
    hull_keys: wgpu::Buffer,
    histogram: wgpu::Buffer,
    small_readback: wgpu::Buffer,
    survivor_readback: wgpu::Buffer,
    histogram_readback: wgpu::Buffer,
}

/// What a call produces.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    Full,
    Geometry,
}

/// The GPU-filtered hull of the distinct surviving candidates.
struct SurvivorHull {
    /// The hull with sources indexing `points`.
    hull: ConvexHull3d,
    points: Vec<[f32; 3]>,
    /// `pairs[pair_starts[k]..pair_starts[k + 1]]`: pair indices whose
    /// candidate is `points[k]`.
    pair_starts: Vec<usize>,
    pairs: Vec<u32>,
}

fn init_words<const CHECKED: bool>(
    device: &GpuMeshDevice,
    desc: &wgpu::util::BufferInitDescriptor<'_>,
) -> wgpu::Buffer {
    if CHECKED {
        crate::gpu_convex::upload_words(device, desc.contents, desc.usage)
    } else {
        crate::gpu_kept::KeptDevice::create_buffer_init(device.raw_device(), desc)
    }
}

impl GpuConvexMinkowski {
    /// Compiles the Minkowski kernels on `device`.
    pub fn new(device: &GpuMeshDevice) -> Result<Self, GpuMeshAssetError> {
        Self::with_uploads::<false>(device)
    }

    /// Constructs the solver with scoped pipeline and unmapped upload errors for owned reports.
    pub async fn new_for_owned_reports(device: &GpuMeshDevice) -> Result<Self, GpuMeshAssetError> {
        crate::gpu_convex::checked_gpu_batch(device, "Minkowski solver pipelines", || {
            Self::with_uploads::<true>(device)
        })
        .await?
    }

    fn with_uploads<const CHECKED: bool>(
        device: &GpuMeshDevice,
    ) -> Result<Self, GpuMeshAssetError> {
        device.check_device()?;
        let raw = device.raw_device();
        let shader = raw.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU Minkowski shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_minkowski.wgsl").into()),
        });
        let pipeline = |entry_point, constants: &[(&str, f64)]| {
            raw.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU Minkowski pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let mut directions = fibonacci_directions(COARSE_DIRECTIONS);
        directions.extend(fibonacci_directions(FINE_DIRECTIONS));
        let negated = directions
            .iter()
            .map(|d| [-d[0], -d[1], -d[2], 0.0])
            .collect::<Vec<_>>();
        directions.extend(negated);
        let directions = init_words::<CHECKED>(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute Minkowski directions"),
                contents: bytemuck::cast_slice(&directions),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let minkowski = Self {
            device: device.clone(),
            extremes_partial: pipeline("extremes_partial", &[]),
            extremes_reduce: pipeline("extremes_reduce", &[]),
            classify_coarse: pipeline("classify", &[("FACE_TILES", COARSE_TILES as f64)]),
            classify_fine: pipeline(
                "classify",
                &[("FACE_TILES", FINE_TILES as f64), ("FINE", 1.0)],
            ),
            fine_args: pipeline("fine_args", &[]),
            insert: pipeline("insert", &[]),
            rank_global: pipeline("rank", &[]),
            rank_local: pipeline("rank", &[("LOCAL_HISTOGRAM", 1.0)]),
            directions,
            scratch: Arc::new(Mutex::new(Vec::new())),
            polytopes: Arc::new(Mutex::new(None)),
            survivor_hint: Arc::new(AtomicUsize::new(0)),
            last_used_gpu: Arc::new(AtomicBool::new(false)),
        };
        device.check_device()?;
        Ok(minkowski)
    }

    /// Uploads a prepared operand's unique points and finds their extreme
    /// points (one round trip). Operands outside the served coordinate range
    /// are kept for the CPU path.
    pub async fn prepare_operand(
        &self,
        operand: &PreparedMinkowskiOperand,
    ) -> Result<GpuMinkowskiOperand, GpuMeshAssetError> {
        self.prepare_operand_signs(operand.clone(), [true, true])
            .await
    }

    /// Validates `points` like [`PreparedMinkowskiOperand::from_points`] and
    /// prepares them with [`Self::prepare_operand`].
    pub async fn prepare_points(
        &self,
        points: &[[f32; 3]],
        operand: MinkowskiOperand,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<GpuMinkowskiOperand> {
        let prepared = PreparedMinkowskiOperand::from_points(points, operand, options.limits)?;
        Ok(self.prepare_operand_signs(prepared, [true, true]).await?)
    }

    /// [`Self::prepare_points`] of a resident asset's vertex positions.
    pub async fn prepare_asset(
        &self,
        asset: &GpuMeshAsset,
        operand: MinkowskiOperand,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<GpuMinkowskiOperand> {
        if !self.device.owns_asset(asset) {
            return Err(GpuMeshAssetError::Execution(
                "the asset belongs to a different GPU device".into(),
            )
            .into());
        }
        self.prepare_points(asset.positions(), operand, options)
            .await
    }

    /// `signs[0]`: extremes for the directions, `signs[1]`: for their
    /// negations (only a difference's right operand needs them).
    async fn prepare_operand_signs(
        &self,
        prepared: PreparedMinkowskiOperand,
        signs: [bool; 2],
    ) -> Result<GpuMinkowskiOperand, GpuMeshAssetError> {
        self.prepare_with_uploads::<false>(prepared, signs).await
    }

    /// Prepares the same operand via scoped GPU allocations for complete resident reports.
    pub async fn prepare_owned_operand(
        &self,
        operand: PreparedMinkowskiOperand,
    ) -> Result<GpuMinkowskiOperand, GpuMeshAssetError> {
        self.prepare_with_uploads::<true>(operand, [true, true])
            .await
    }

    async fn prepare_with_uploads<const CHECKED: bool>(
        &self,
        prepared: PreparedMinkowskiOperand,
        signs: [bool; 2],
    ) -> Result<GpuMinkowskiOperand, GpuMeshAssetError> {
        let unique = prepared.unique_points();
        let count = unique.len();
        let limits = self.device.raw_limits();
        let binding = binding_limit(limits);
        let chunk_count = count.div_ceil(CHUNK);
        let max_groups = limits.max_compute_workgroups_per_dimension as usize;
        let served = count > 0
            && u32::try_from(count).is_ok()
            && (count as u64) * 16 <= binding
            && (chunk_count * DIRECTION_COUNT * 8) as u64 <= binding
            && chunk_count <= max_groups
            && unique
                .par_iter()
                .all(|point| point.iter().all(|&v| served_coordinate(v)));
        if !served {
            return Ok(GpuMinkowskiOperand {
                device: self.device.clone(),
                id: NEXT_OPERAND_ID.fetch_add(1, Ordering::Relaxed),
                prepared: Arc::new(prepared),
                points: None,
                extremes: Arc::new(Vec::new()),
            });
        }
        self.device.check_device()?;
        let raw = self.device.raw_device();
        let queue = self.device.raw_queue();
        let padded = if CHECKED {
            let mut rows = Vec::new();
            rows.try_reserve_exact(count)
                .map_err(|_| GpuMeshAssetError::Allocation {
                    resource: "Minkowski padded operand positions",
                })?;
            rows.extend(unique.iter().map(|p| [p[0], p[1], p[2], 0.0]));
            rows
        } else {
            unique
                .par_iter()
                .map(|p| [p[0], p[1], p[2], 0.0])
                .collect::<Vec<[f32; 4]>>()
        };
        let total = 2 * DIRECTION_COUNT;
        let submit = || {
            let points = init_words::<CHECKED>(
                &self.device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("BoolCompute Minkowski operand points"),
                    contents: bytemuck::cast_slice(&padded),
                    usage: wgpu::BufferUsages::STORAGE,
                },
            );
            drop(padded);
            let buffer = |label, size: u64, usage| {
                raw.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size.max(16),
                    usage,
                    mapped_at_creation: false,
                })
            };
            let partials = buffer(
                "BoolCompute Minkowski extreme partials",
                (chunk_count * DIRECTION_COUNT * 8) as u64,
                wgpu::BufferUsages::STORAGE,
            );
            let extremes = buffer(
                "BoolCompute Minkowski extremes",
                (total * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let readback = buffer(
                "BoolCompute Minkowski extreme readback",
                (total * 4) as u64,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
            let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute Minkowski operand extremes"),
            });
            let mut param_buffers = Vec::new();
            for (sign, &needed) in signs.iter().enumerate() {
                if !needed {
                    continue;
                }
                let mut params = [0_u32; 16];
                params[9] = DIRECTION_COUNT as u32;
                params[10] = chunk_count as u32;
                params[11] = count as u32;
                let params_buffer = init_words::<CHECKED>(
                    &self.device,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("BoolCompute Minkowski extreme parameters"),
                        contents: bytemuck::cast_slice(&params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    },
                );
                let direction_bytes = (DIRECTION_COUNT * 16) as u64;
                let direction_binding = wgpu::BufferBinding {
                    buffer: &self.directions,
                    offset: sign as u64 * direction_bytes,
                    size: NonZeroU64::new(direction_bytes),
                };
                let extremes_binding = wgpu::BufferBinding {
                    buffer: &extremes,
                    offset: (sign * DIRECTION_COUNT * 4) as u64,
                    size: NonZeroU64::new((DIRECTION_COUNT * 4) as u64),
                };
                let partial_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute Minkowski extremes bind group"),
                    layout: &self.extremes_partial.get_bind_group_layout(0),
                    entries: &[
                        entry(0, params_buffer.as_entire_binding()),
                        entry(1, points.as_entire_binding()),
                        entry(11, wgpu::BindingResource::Buffer(direction_binding)),
                        entry(12, partials.as_entire_binding()),
                    ],
                });
                let reduce_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute Minkowski extremes reduce bind group"),
                    layout: &self.extremes_reduce.get_bind_group_layout(0),
                    entries: &[
                        entry(0, params_buffer.as_entire_binding()),
                        entry(12, partials.as_entire_binding()),
                        entry(13, wgpu::BindingResource::Buffer(extremes_binding)),
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.extremes_partial);
                    pass.set_bind_group(0, &partial_group, &[]);
                    pass.dispatch_workgroups(chunk_count as u32, (DIRECTION_COUNT / 256) as u32, 1);
                    pass.set_pipeline(&self.extremes_reduce);
                    pass.set_bind_group(0, &reduce_group, &[]);
                    pass.dispatch_workgroups((DIRECTION_COUNT / 256) as u32, 1, 1);
                }
                param_buffers.push(params_buffer);
            }
            encoder.copy_buffer_to_buffer(&extremes, 0, &readback, 0, (total * 4) as u64);
            let submission = queue.submit([encoder.finish()]);
            (points, readback, submission)
        };
        let (points, readback, submission) = if CHECKED {
            crate::gpu_convex::checked_gpu_batch(&self.device, "Minkowski operand extremes", submit)
                .await?
        } else {
            submit()
        };
        let slice = readback.slice(..);
        let receiver = map_read(&slice);
        self.finish(submission, [receiver]).await?;
        let mut words = if CHECKED {
            let bytes = slice
                .get_mapped_range()
                .map_err(|e| GpuMeshAssetError::Execution(e.to_string()))?;
            let mut words = Vec::new();
            words
                .try_reserve_exact(total)
                .map_err(|_| GpuMeshAssetError::Allocation {
                    resource: "Minkowski operand support directions",
                })?;
            words.extend_from_slice(bytemuck::cast_slice(&bytes));
            words
        } else {
            read_words(&slice)?
        };
        readback.unmap();
        for (sign, &needed) in signs.iter().enumerate() {
            if !needed {
                words[sign * DIRECTION_COUNT..(sign + 1) * DIRECTION_COUNT].fill(u32::MAX);
            }
        }
        self.device.check_device()?;
        Ok(GpuMinkowskiOperand {
            device: self.device.clone(),
            id: NEXT_OPERAND_ID.fetch_add(1, Ordering::Relaxed),
            prepared: Arc::new(prepared),
            points: Some(points),
            extremes: Arc::new(words),
        })
    }

    /// [`crate::minkowski::convex_minkowski_prepared`] of resident operands
    /// with the candidate work on the GPU; the same result or error.
    pub async fn minkowski_prepared(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<ConvexMinkowskiResult> {
        self.check_operands(left, right)?;
        match self.run(left, right, operation, options, Output::Full).await? {
            Some(Ok(result)) => Ok(result),
            Some(Err(_)) => unreachable!("full output"),
            None => Ok(convex_minkowski_prepared(
                &left.prepared,
                &right.prepared,
                operation,
                options,
            )?),
        }
    }

    /// [`Self::minkowski_prepared`] of several operand pairs, results in
    /// member order. Natively up to `MAX_POOLED_SCRATCH` members run at once
    /// on their own threads, each with its own scratch buffers, so one
    /// member's CPU hull and assembly overlap the next member's GPU passes
    /// and readbacks. Every member's result (or error) equals its single
    /// call's.
    pub async fn minkowski_prepared_group(
        &self,
        members: &[GpuMinkowskiMember<'_>],
        options: ConvexMinkowskiOptions,
    ) -> Vec<GpuResult<ConvexMinkowskiResult>> {
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut results = (0..members.len()).map(|_| None).collect::<Vec<_>>();
        #[cfg(not(target_arch = "wasm32"))]
        if members.len() > 1 {
            for (finished, worker) in self.spawn_group(members, options) {
                match finished.await {
                    Ok(done) => {
                        for (index, result) in done {
                            results[index] = Some(result);
                        }
                    }
                    // The worker went away without an answer: it panicked.
                    Err(_) => {
                        if let Err(panic) = worker.join() {
                            std::panic::resume_unwind(panic);
                        }
                    }
                }
            }
        }
        let mut group = Vec::with_capacity(members.len());
        for (&(left, right, operation), result) in members.iter().zip(results) {
            group.push(match result {
                Some(result) => result,
                None => self.minkowski_prepared(left, right, operation, options).await,
            });
        }
        group
    }

    /// The threads of [`Self::minkowski_prepared_group`], each with the
    /// channel for its results. They own what they use, so the caller only
    /// awaits them, and they stop after their current member when it is
    /// dropped. Fewer (or none) when the system has no threads left.
    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_group(
        &self,
        members: &[GpuMinkowskiMember<'_>],
        options: ConvexMinkowskiOptions,
    ) -> Vec<(futures_channel::oneshot::Receiver<GroupResults>, std::thread::JoinHandle<()>)> {
        let shared = Arc::new((
            members
                .iter()
                .map(|&(left, right, operation)| (left.share(), right.share(), operation))
                .collect::<Vec<_>>(),
            AtomicUsize::new(0),
        ));
        (0..members.len().min(MAX_POOLED_SCRATCH))
            .map_while(|_| {
                let (minkowski, shared) = (self.share(), shared.clone());
                let (sender, receiver) = futures_channel::oneshot::channel();
                let worker = std::thread::Builder::new()
                    .name("crater-minkowski".into())
                    .spawn(move || {
                        let mut done = Vec::new();
                        while !sender.is_canceled() {
                            let index = shared.1.fetch_add(1, Ordering::Relaxed);
                            let Some((left, right, operation)) = shared.0.get(index) else {
                                break;
                            };
                            let result = pollster::block_on(
                                minkowski.minkowski_prepared(left, right, *operation, options),
                            );
                            done.push((index, result));
                        }
                        // Before the answer, so the caller drops the device last.
                        drop((minkowski, shared));
                        let _ = sender.send(done);
                    })
                    .ok()?;
                Some((receiver, worker))
            })
            .collect()
    }

    /// The same pipelines and scratch pool for another thread.
    #[cfg(not(target_arch = "wasm32"))]
    fn share(&self) -> Self {
        Self {
            device: self.device.clone(),
            extremes_partial: self.extremes_partial.clone(),
            extremes_reduce: self.extremes_reduce.clone(),
            classify_coarse: self.classify_coarse.clone(),
            classify_fine: self.classify_fine.clone(),
            fine_args: self.fine_args.clone(),
            insert: self.insert.clone(),
            rank_global: self.rank_global.clone(),
            rank_local: self.rank_local.clone(),
            directions: self.directions.clone(),
            scratch: self.scratch.clone(),
            polytopes: self.polytopes.clone(),
            survivor_hint: self.survivor_hint.clone(),
            last_used_gpu: self.last_used_gpu.clone(),
        }
    }

    /// The geometry of [`Self::minkowski_prepared`] with its mesh uploaded
    /// to the device, skipping the distinct-candidate ranks, dispositions,
    /// and provenance. Their resource limits (unique candidates and output
    /// provenance pairs) are not evaluated; every other error is the CPU's.
    pub async fn minkowski_geometry_resident(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<GpuMinkowskiGeometry> {
        self.check_operands(left, right)?;
        let geometry = match self
            .run(left, right, operation, options, Output::Geometry)
            .await?
        {
            Some(Err(geometry)) => geometry,
            Some(Ok(result)) => result.candidate_hull.geometry,
            None => {
                let options = ConvexMinkowskiOptions {
                    limits: crate::minkowski::ConvexMinkowskiLimits {
                        maximum_unique_candidates: usize::MAX,
                        maximum_output_provenance_pairs: usize::MAX,
                        ..options.limits
                    },
                };
                convex_minkowski_prepared(&left.prepared, &right.prepared, operation, options)?
                    .candidate_hull
                    .geometry
            }
        };
        let resident = match &geometry {
            ConvexHull3dGeometry::Planar(mesh) | ConvexHull3dGeometry::Solid(mesh) => {
                let resident = GpuMinkowskiMesh::upload(&self.device, mesh);
                // A resident result is complete at the upload fence.
                let submission = self.device.raw_queue().submit([]);
                self.finish(submission, []).await?;
                Some(resident)
            }
            _ => None,
        };
        Ok(GpuMinkowskiGeometry { geometry, resident })
    }

    /// [`crate::minkowski::convex_minkowski_points`] on the GPU (operands
    /// are prepared and uploaded per call).
    pub async fn minkowski_points(
        &self,
        left: &[[f32; 3]],
        right: &[[f32; 3]],
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<ConvexMinkowskiResult> {
        let left = PreparedMinkowskiOperand::from_points(left, MinkowskiOperand::Left, options.limits)?;
        let right =
            PreparedMinkowskiOperand::from_points(right, MinkowskiOperand::Right, options.limits)?;
        self.minkowski_owned(left, right, operation, options).await
    }

    /// [`crate::minkowski::convex_minkowski_mesh_vertices`] on the GPU.
    pub async fn minkowski_mesh_vertices(
        &self,
        left: &Mesh,
        right: &Mesh,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<ConvexMinkowskiResult> {
        self.minkowski_points(left.vertices(), right.vertices(), operation, options)
            .await
    }

    /// Prepares owned CPU operands for one call (only the extreme
    /// directions the operation needs) unless the CPU path is certain.
    async fn minkowski_owned(
        &self,
        left: PreparedMinkowskiOperand,
        right: PreparedMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
    ) -> GpuResult<ConvexMinkowskiResult> {
        let (_, pair_count) = prepared_pair_counts(&left, &right, options)?;
        if pair_count < GPU_MINIMUM_PAIRS {
            self.last_used_gpu.store(false, Ordering::Relaxed);
            return Ok(convex_minkowski_prepared(&left, &right, operation, options)?);
        }
        let negate = operation == ConvexMinkowskiOperation::Difference;
        let left = self.prepare_operand_signs(left, [true, false]).await?;
        let right = self
            .prepare_operand_signs(right, [!negate, negate])
            .await?;
        self.minkowski_prepared(&left, &right, operation, options)
            .await
    }

    /// Whether the most recent call returned a GPU-reduced result rather
    /// than running the CPU path.
    pub fn last_call_used_gpu(&self) -> bool {
        self.last_used_gpu.load(Ordering::Relaxed)
    }

    fn check_operands(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
    ) -> Result<(), GpuMeshAssetError> {
        if !self.device.same_device(&left.device) || !self.device.same_device(&right.device) {
            return Err(GpuMeshAssetError::Execution(
                "the operand belongs to a different GPU device".into(),
            ));
        }
        Ok(())
    }

    /// The GPU path: `None` selects the CPU path, `Some(Err(geometry))` is a
    /// geometry-only result.
    async fn run(
        &self,
        left: &GpuMinkowskiOperand,
        right: &GpuMinkowskiOperand,
        operation: ConvexMinkowskiOperation,
        options: ConvexMinkowskiOptions,
        output: Output,
    ) -> GpuResult<Option<Result<ConvexMinkowskiResult, ConvexHull3dGeometry>>> {
        self.last_used_gpu.store(false, Ordering::Relaxed);
        let (source_pair_count, pair_count) =
            prepared_pair_counts(&left.prepared, &right.prepared, options)?;
        let (Some(left_points), Some(right_points)) = (&left.points, &right.points) else {
            return Ok(None);
        };
        let right_sign = usize::from(operation == ConvexMinkowskiOperation::Difference);
        let extremes = |operand: &GpuMinkowskiOperand, sign: usize, direction: usize| {
            operand.extremes[sign * DIRECTION_COUNT + direction]
        };
        if pair_count < GPU_MINIMUM_PAIRS
            || u32::try_from(pair_count + 1).is_err()
            || extremes(left, 0, 0) == u32::MAX
            || extremes(right, right_sign, 0) == u32::MAX
        {
            return Ok(None);
        }
        let limits = self.device.raw_limits();
        let binding = binding_limit(limits);
        let max_groups = limits.max_compute_workgroups_per_dimension as usize;
        let table_slots = (2 * pair_count).next_power_of_two();
        if table_slots as u64 * 4 > binding
            || u32::try_from(table_slots).is_err()
            || grid(pair_count.div_ceil(256), max_groups).1 > max_groups
            || grid(table_slots.div_ceil(RANK_SLOTS_PER_GROUP), max_groups).1 > max_groups
        {
            return Ok(None);
        }

        // Inner polytopes from paired operand extremes.
        let left_unique = left.prepared.unique_points();
        let right_unique = right.prepared.unique_points();
        let mut trace = Trace::start();
        let key = (left.id, right.id, right_sign == 1);
        let cached = self
            .polytopes
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().filter(|(k, _)| *k == key).map(|(_, p)| p.clone()));
        let polytopes = match cached {
            Some(polytopes) => polytopes,
            None => {
                let polytopes = Arc::new(Polytopes::new(
                    left_unique,
                    right_unique,
                    operation,
                    |direction| extremes(left, 0, direction) as usize,
                    |direction| extremes(right, right_sign, direction) as usize,
                ));
                if let Ok(mut slot) = self.polytopes.lock() {
                    *slot = Some((key, polytopes.clone()));
                }
                polytopes
            }
        };
        let Some(polytopes) = polytopes.as_ref() else {
            return Ok(None);
        };
        let (fine, fine_points) = (&polytopes.fine, &polytopes.fine_points[..]);
        trace.mark("inner polytopes");
        self.device.check_device()?;

        // The all-`NotHullVertex` dispositions (at most one per pair) fill on
        // another thread while the GPU works.
        #[cfg(not(target_arch = "wasm32"))]
        let disposition = (output == Output::Full).then(|| {
            std::thread::spawn(move || {
                let mut disposition = Vec::new();
                disposition.try_reserve_exact(pair_count).ok()?;
                disposition.resize(pair_count, InputPointDisposition::NotHullVertex);
                Some(disposition)
            })
        });

        let candidate_capacity = pair_count.min((binding / 4) as usize);
        let survivor_capacity = pair_count
            .min((binding / 8) as usize)
            .min(MAX_SURVIVOR_CAPACITY);
        let raw = self.device.raw_device();
        let queue = self.device.raw_queue();
        // A scratch leaves the pool for the whole call (no lock across an
        // await) and returns only after a successful call.
        let taken = {
            let mut pool = self
                .scratch
                .lock()
                .map_err(|_| GpuMeshAssetError::Execution("Minkowski scratch poisoned".into()))?;
            let fits = pool.iter().position(|scratch| {
                scratch.pairs >= pair_count
                    && scratch.table_slots >= table_slots
                    && scratch.candidate_capacity >= candidate_capacity
                    && scratch.survivor_capacity >= survivor_capacity
            });
            match fits {
                Some(index) => Ok(pool.swap_remove(index)),
                None => Err(pool.pop()),
            }
        };
        let scratch = match taken {
            Ok(scratch) => scratch,
            Err(previous) => Scratch::new(
                raw,
                pair_count,
                table_slots,
                candidate_capacity,
                survivor_capacity,
                previous.map_or(0, |scratch| scratch.hull_capacity),
            ),
        };
        let mut scratch = scratch;
        let result = async {
            let s = &mut scratch;
            let params = |hull_count: usize| {
                let words: [u32; 16] = [
                    left_unique.len() as u32,
                    right_unique.len() as u32,
                    pair_count as u32,
                    (table_slots - 1) as u32,
                    right_sign as u32,
                    0,
                    candidate_capacity as u32,
                    survivor_capacity as u32,
                    hull_count as u32,
                    0,
                    0,
                    0,
                    max_groups as u32,
                    0,
                    0,
                    0,
                ];
                words
            };
            queue.write_buffer(&s.params, 0, bytemuck::cast_slice(&params(0)));
            if s.faces_key != Some(key) {
                queue.write_buffer(&s.coarse_faces, 0, bytemuck::cast_slice(&polytopes.coarse_faces));
                queue.write_buffer(&s.fine_faces, 0, bytemuck::cast_slice(&polytopes.fine_faces));
                s.faces_key = Some(key);
            }

            let classify_group = |pipeline: &wgpu::ComputePipeline, faces: &wgpu::Buffer| {
                // Both variants reference every binding (`FINE` branches).
                raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute Minkowski classify bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        entry(0, s.params.as_entire_binding()),
                        entry(1, left_points.as_entire_binding()),
                        entry(2, right_points.as_entire_binding()),
                        entry(3, faces.as_entire_binding()),
                        entry(4, s.counters.as_entire_binding()),
                        entry(5, s.candidates.as_entire_binding()),
                        entry(6, s.survivors.as_entire_binding()),
                    ],
                })
            };
            let coarse_group = classify_group(&self.classify_coarse, &s.coarse_faces);
            let fine_group = classify_group(&self.classify_fine, &s.fine_faces);
            let args_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute Minkowski dispatch bind group"),
                layout: &self.fine_args.get_bind_group_layout(0),
                entries: &[
                    entry(0, s.params.as_entire_binding()),
                    entry(4, s.counters.as_entire_binding()),
                    entry(10, s.dispatch_args.as_entire_binding()),
                ],
            });

            // Round trip 1: coarse and fine classification, survivor prefix.
            let survivor_hint = self
                .survivor_hint
                .load(Ordering::Relaxed)
                .clamp(1024, survivor_capacity.max(1024))
                .min(survivor_capacity);
            let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute Minkowski classification"),
            });
            encoder.clear_buffer(&s.counters, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let groups = grid(pair_count.div_ceil(1024), max_groups);
                pass.set_pipeline(&self.classify_coarse);
                pass.set_bind_group(0, &coarse_group, &[]);
                pass.dispatch_workgroups(groups.0 as u32, groups.1 as u32, 1);
                pass.set_pipeline(&self.fine_args);
                pass.set_bind_group(0, &args_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.classify_fine);
                pass.set_bind_group(0, &fine_group, &[]);
                pass.dispatch_workgroups_indirect(&s.dispatch_args, 0);
            }
            encoder.copy_buffer_to_buffer(&s.counters, 0, &s.small_readback, 0, COUNTERS_BYTES);
            encoder.copy_buffer_to_buffer(
                &s.survivors,
                0,
                &s.survivor_readback,
                0,
                survivor_hint as u64 * 8,
            );
            let submission = queue.submit([encoder.finish()]);
            let counters_slice = s.small_readback.slice(..COUNTERS_BYTES);
            let survivor_slice = s.survivor_readback.slice(..survivor_hint as u64 * 8);
            let receivers = [map_read(&counters_slice), map_read(&survivor_slice)];

            // The distinct-candidate table fills while the CPU builds the hull.
            if output == Output::Full {
                let insert_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute Minkowski insert bind group"),
                    layout: &self.insert.get_bind_group_layout(0),
                    entries: &[
                        entry(0, s.params.as_entire_binding()),
                        entry(1, left_points.as_entire_binding()),
                        entry(2, right_points.as_entire_binding()),
                        entry(4, s.counters.as_entire_binding()),
                        entry(7, s.table.as_entire_binding()),
                    ],
                });
                let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute Minkowski distinct candidates"),
                });
                encoder.clear_buffer(&s.table, 0, Some(table_slots as u64 * 4));
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    let groups = grid(pair_count.div_ceil(256), max_groups);
                    pass.set_pipeline(&self.insert);
                    pass.set_bind_group(0, &insert_group, &[]);
                    pass.dispatch_workgroups(groups.0 as u32, groups.1 as u32, 1);
                }
                queue.submit([encoder.finish()]);
            }
            self.finish(submission, receivers).await?;
            let counters = read_words(&counters_slice)?;
            s.small_readback.unmap();
            let candidate_count = counters[0] as usize;
            let survivor_count = counters[1] as usize;
            let mut survivors = read_pairs(&survivor_slice, survivor_count.min(survivor_hint))?;
            s.survivor_readback.unmap();
            self.survivor_hint
                .store(survivor_count + survivor_count / 4 + 1024, Ordering::Relaxed);
            if candidate_count > candidate_capacity || survivor_count > survivor_capacity {
                return Ok(None);
            }
            // Round trip 1b, only when the survivor list outgrew its prefix.
            let survivor_rest = survivor_count.saturating_sub(survivor_hint);
            if survivor_rest > 0 {
                let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute Minkowski survivor tail"),
                });
                encoder.copy_buffer_to_buffer(
                    &s.survivors,
                    survivor_hint as u64 * 8,
                    &s.survivor_readback,
                    0,
                    survivor_rest as u64 * 8,
                );
                let submission = queue.submit([encoder.finish()]);
                let tail = s.survivor_readback.slice(..survivor_rest as u64 * 8);
                let receiver = map_read(&tail);
                self.finish(submission, [receiver]).await?;
                survivors.extend(read_pairs(&tail, survivor_rest)?);
                s.survivor_readback.unmap();
            }

            trace.mark("classify readback");
            let set = survivor_set(left_unique, right_unique, operation, &survivors, fine_points);
            let survivor_total = survivors.len();
            drop(survivors);
            trace.mark("survivor sort");
            if output == Output::Geometry {
                let Some(hull) = survivor_set_hull(&set, fine, &mut trace)? else {
                    return Ok(None);
                };
                trace.mark("survivor hull");
                trace.report(pair_count, survivor_total);
                self.last_used_gpu.store(true, Ordering::Relaxed);
                let ConvexHull3d {
                    geometry,
                    vertex_sources,
                    input_disposition,
                    facets,
                    triangle_facets,
                    ..
                } = hull;
                // About 10^5 small allocations on Giant; freed off the
                // caller's critical path.
                drop_in_background((vertex_sources, input_disposition, facets, triangle_facets, set));
                return Ok(Some(Err(geometry)));
            }

            // Round trip 2 overlaps the CPU hull: every survivor point's rank
            // among the distinct candidates (the hull's vertices are among
            // them, so their ranks follow without waiting for the hull).
            let hull_count = set.points.len();
            let key = |&point: &[f32; 3]| {
                let key = ordered_key(point);
                [key[0], key[1], key[2], 0]
            };
            let keys: Vec<[u32; 4]> = if hull_count < PARALLEL_MIN_ITEMS {
                set.points.iter().map(key).collect()
            } else {
                set.points.par_iter().map(key).collect()
            };
            if s.hull_capacity < hull_count + 1 {
                s.grow_hull(raw, hull_count + 1);
            }
            queue.write_buffer(&s.params, 0, bytemuck::cast_slice(&params(hull_count)));
            queue.write_buffer(&s.hull_keys, 0, bytemuck::cast_slice(&keys));
            let local = hull_count < LOCAL_HISTOGRAM_SLOTS;
            let rank = if local { &self.rank_local } else { &self.rank_global };
            let rank_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute Minkowski rank bind group"),
                layout: &rank.get_bind_group_layout(0),
                entries: &[
                    entry(0, s.params.as_entire_binding()),
                    entry(1, left_points.as_entire_binding()),
                    entry(2, right_points.as_entire_binding()),
                    entry(7, s.table.as_entire_binding()),
                    entry(8, s.hull_keys.as_entire_binding()),
                    entry(9, s.histogram.as_entire_binding()),
                ],
            });
            let histogram_bytes = ((hull_count + 1) * 4) as u64;
            let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute Minkowski ranks"),
            });
            encoder.clear_buffer(&s.histogram, 0, Some(histogram_bytes.next_multiple_of(4)));
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let groups = grid(table_slots.div_ceil(RANK_SLOTS_PER_GROUP), max_groups);
                pass.set_pipeline(rank);
                pass.set_bind_group(0, &rank_group, &[]);
                pass.dispatch_workgroups(groups.0 as u32, groups.1 as u32, 1);
            }
            encoder.copy_buffer_to_buffer(&s.counters, 0, &s.small_readback, 0, COUNTERS_BYTES);
            encoder.copy_buffer_to_buffer(
                &s.histogram,
                0,
                &s.histogram_readback,
                0,
                histogram_bytes,
            );
            let submission = queue.submit([encoder.finish()]);
            let counters_slice = s.small_readback.slice(..COUNTERS_BYTES);
            let histogram_slice = s.histogram_readback.slice(..histogram_bytes);
            let receivers = [map_read(&counters_slice), map_read(&histogram_slice)];
            trace.mark("rank submit");
            let hull = survivor_set_hull(&set, fine, &mut trace);
            trace.mark("survivor hull");
            // Wait for the rank pass even when the hull failed, so the
            // readback buffers are unmapped before the scratch is reused.
            self.finish(submission, receivers).await?;
            let counters = read_words(&counters_slice)?;
            s.small_readback.unmap();
            let histogram = read_words(&histogram_slice)?;
            s.histogram_readback.unmap();
            let Some(hull) = hull? else {
                return Ok(None);
            };
            if counters[2] != 0 {
                return Ok(None);
            }
            let survivor_hull = SurvivorHull {
                hull,
                points: set.points,
                pair_starts: set.pair_starts,
                pairs: set.pairs,
            };
            self.device.check_device()?;
            #[cfg(not(target_arch = "wasm32"))]
            let disposition = disposition.and_then(|thread| thread.join().ok().flatten());
            #[cfg(target_arch = "wasm32")]
            let disposition = None;
            trace.mark("histogram readback");
            let assembled = assemble_result(
                left,
                right,
                operation,
                options,
                survivor_hull,
                &histogram,
                source_pair_count,
                pair_count,
                disposition,
            )?;
            trace.mark("assembly");
            trace.report(pair_count, survivor_total);
            if assembled.is_some() {
                self.last_used_gpu.store(true, Ordering::Relaxed);
            }
            Ok(assembled.map(Ok))
        }
        .await;
        if result.is_ok()
            && let Ok(mut pool) = self.scratch.lock()
            && pool.len() < MAX_POOLED_SCRATCH
        {
            pool.push(scratch);
        }
        result
    }

    async fn finish(
        &self,
        submission: wgpu::SubmissionIndex,
        receivers: impl IntoIterator<Item = MapReceiver>,
    ) -> Result<(), GpuMeshAssetError> {
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut receivers = receivers
            .into_iter()
            .map(|receiver| (receiver, None))
            .collect::<Vec<_>>();
        // Done as soon as this submission's readbacks are mapped, even while
        // later submissions (the candidate table) keep the queue busy; with
        // no readbacks, when the submission itself completes.
        #[cfg(not(target_arch = "wasm32"))]
        self.device.finish_polled_until(submission, || {
            !receivers.is_empty() && receivers.iter_mut().all(|(receiver, result)| {
                if result.is_none()
                    && let Ok(Some(value)) = receiver.try_recv()
                {
                    *result = Some(value);
                }
                result.is_some()
            })
        }).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        for (receiver, result) in receivers {
            let result = match result {
                Some(result) => result,
                None => receiver.await.map_err(|_| {
                    GpuMeshAssetError::Execution("Minkowski map callback dropped".into())
                })?,
            };
            result.map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        }
        Ok(())
    }
}

/// The distinct surviving candidates (and the fine polytope's points), sorted
/// like the CPU's candidates, with their direction cells and source pairs.
struct SurvivorSet {
    points: Vec<[f32; 3]>,
    /// `[index, cells]` per point, for the per-cell hull.
    cells: Vec<[u32; 2]>,
    pair_starts: Vec<usize>,
    pairs: Vec<u32>,
}

/// Drops `value` on a short-lived thread (natively), so freeing many small
/// allocations does not delay the caller.
fn drop_in_background<T: Send + 'static>(value: T) {
    // A failed spawn drops the closure, and `value` with it, right here.
    #[cfg(not(target_arch = "wasm32"))]
    let _ = std::thread::Builder::new()
        .name("minkowski-drop".into())
        .spawn(move || drop(value));
    #[cfg(target_arch = "wasm32")]
    drop(value);
}

/// Sorts the distinct surviving candidates.
fn survivor_set(
    left: &[[f32; 3]],
    right: &[[f32; 3]],
    operation: ConvexMinkowskiOperation,
    survivors: &[[u32; 2]],
    fine_points: &[[f32; 3]],
) -> SurvivorSet {
    let right_count = right.len();
    // (candidate, pair, cells); the fine polytope's points join with no pair
    // (`u32::MAX`, sorted last) and no cells, so its simplex is present.
    let entry = |&[pair, cells]: &[u32; 2]| {
        let (i, j) = (pair as usize / right_count, pair as usize % right_count);
        (candidate_point(left[i], right[j], operation), pair, cells)
    };
    let order = |a: &([f32; 3], u32, u32), b: &([f32; 3], u32, u32)| {
        compare_points(&a.0, &b.0).then(a.1.cmp(&b.1))
    };
    // Small sets skip the thread pool (its wake-up costs more than the work).
    let parallel = survivors.len() + fine_points.len() >= PARALLEL_MIN_ITEMS;
    let mut entries: Vec<([f32; 3], u32, u32)> = if parallel {
        survivors.par_iter().map(entry).collect()
    } else {
        survivors.iter().map(entry).collect()
    };
    entries.extend(fine_points.iter().map(|&point| (point, u32::MAX, 0)));
    if parallel {
        entries.par_sort_unstable_by(order);
    } else {
        entries.sort_unstable_by(order);
    }
    let mut points = Vec::with_capacity(entries.len());
    let mut masks = Vec::<u32>::with_capacity(entries.len());
    let mut pair_starts = Vec::with_capacity(entries.len() + 1);
    let mut pairs = Vec::with_capacity(survivors.len());
    for (point, pair, cells) in entries {
        if points.last() != Some(&point) {
            points.push(point);
            masks.push(0);
            pair_starts.push(pairs.len());
        }
        *masks.last_mut().expect("pushed above") |= cells;
        if pair != u32::MAX {
            pairs.push(pair);
        }
    }
    pair_starts.push(pairs.len());
    let cells = masks
        .iter()
        .enumerate()
        .map(|(index, &mask)| [index as u32, mask])
        .collect::<Vec<_>>();
    SurvivorSet {
        points,
        cells,
        pair_starts,
        pairs,
    }
}

/// The exact hull of the survivor set, which is the candidates' hull; `None`
/// when it is not a solid or an invariant fails.
fn survivor_set_hull(
    set: &SurvivorSet,
    fine: &InnerPolytope,
    trace: &mut Trace,
) -> GpuResult<Option<ConvexHull3d>> {
    let options = ConvexHullOptions::default();
    let points = &set.points[..];
    // Small survivor sets are faster without the per-cell split (same hull).
    let hull = if points.len() <= DIRECT_HULL_MAX_POINTS {
        // Survivors are concentrated on their own hull boundary (about 96%
        // hull vertices at Medium), so build depth first (same result).
        crate::convex::convex_hull_3d_boundary_points(points, options)?
    } else {
        match gpu_support::hull_3d_from_survivors(points, options, &set.cells, &[], fine, None)? {
            Some(hull) => hull,
            // Every candidate on the hull's boundary survived, so the hull of
            // the survivors is still the candidates' hull.
            None => {
                trace.mark("cell hulls failed");
                convex_hull_3d(points, options)?
            }
        }
    };
    if !matches!(hull.geometry, ConvexHull3dGeometry::Solid(_)) {
        return Ok(None);
    }
    Ok(Some(hull))
}

/// Maps the survivor hull back to distinct-candidate ranks and expands the
/// provenance; `None` when a GPU invariant fails.
#[allow(clippy::too_many_arguments)]
fn assemble_result(
    left: &GpuMinkowskiOperand,
    right: &GpuMinkowskiOperand,
    operation: ConvexMinkowskiOperation,
    options: ConvexMinkowskiOptions,
    survivor_hull: SurvivorHull,
    histogram: &[u32],
    source_pair_count: usize,
    pair_count: usize,
    disposition: Option<Vec<InputPointDisposition>>,
) -> GpuResult<Option<ConvexMinkowskiResult>> {
    // The histogram counts distinct candidates per survivor point (sorted
    // order): those above the previous point, up to and including this one.
    let point_count = survivor_hull.points.len();
    if histogram.len() < point_count + 1 || histogram[..point_count].contains(&0) {
        return Ok(None);
    }
    // ranks[k]: the rank of survivor point k among the distinct candidates.
    let mut ranks = Vec::with_capacity(point_count);
    let mut total = 0_usize;
    for &count in &histogram[..point_count] {
        total += count as usize;
        ranks.push(total - 1);
    }
    let unique_count = total + histogram[point_count] as usize;
    if unique_count > pair_count {
        return Ok(None);
    }
    let limits = options.limits;
    if unique_count > limits.maximum_unique_candidates {
        return Err(ConvexMinkowskiError::ResourceLimit {
            resource: "unique candidate",
            actual: limits.maximum_unique_candidates + 1,
            limit: limits.maximum_unique_candidates,
        }
        .into());
    }
    let rank_of = |index: usize| -> usize { ranks[index] };
    let SurvivorHull {
        hull,
        pair_starts,
        pairs,
        ..
    } = survivor_hull;
    let ConvexHull3d {
        geometry,
        vertex_sources,
        facets,
        triangle_facets,
        planar_normal,
        ..
    } = hull;

    // Provenance: every pair whose candidate is a hull vertex survived.
    let left_sources = left.prepared.point_sources();
    let right_sources = right.prepared.point_sources();
    let right_count = right.prepared.unique_point_count();
    let mut provenance_total = 0_usize;
    for &source in &vertex_sources {
        let group = &pairs[pair_starts[source]..pair_starts[source + 1]];
        if group.is_empty() {
            return Ok(None);
        }
        for &pair in group {
            let (i, j) = (pair as usize / right_count, pair as usize % right_count);
            provenance_total += left_sources[i].len() * right_sources[j].len();
        }
    }
    if provenance_total > limits.maximum_output_provenance_pairs {
        return Err(ConvexMinkowskiError::ResourceLimit {
            resource: "output provenance pair",
            actual: limits.maximum_output_provenance_pairs + 1,
            limit: limits.maximum_output_provenance_pairs,
        }
        .into());
    }
    let provenance = |(output_vertex, &source): (usize, &usize)| {
            let mut source_pairs = Vec::new();
            for &pair in &pairs[pair_starts[source]..pair_starts[source + 1]] {
                let (i, j) = (pair as usize / right_count, pair as usize % right_count);
                for &left_point in &left_sources[i] {
                    for &right_point in &right_sources[j] {
                        source_pairs.push(MinkowskiSourcePair {
                            left_point,
                            right_point,
                        });
                    }
                }
            }
            source_pairs.sort_unstable();
            MinkowskiVertexProvenance {
                output_vertex: output_vertex as u32,
                source_pairs,
            }
    };
    let parallel = vertex_sources.len() >= PARALLEL_MIN_ITEMS / 4;
    let vertex_provenance: Vec<MinkowskiVertexProvenance> = if parallel {
        vertex_sources.par_iter().enumerate().map(provenance).collect()
    } else {
        vertex_sources.iter().enumerate().map(provenance).collect()
    };

    let mut input_disposition = match disposition {
        Some(mut disposition) if disposition.len() >= unique_count => {
            disposition.truncate(unique_count);
            disposition
        }
        _ => {
            let mut disposition = Vec::new();
            disposition
                .try_reserve_exact(unique_count)
                .map_err(|_| ConvexMinkowskiError::CapacityUnavailable {
                    collection: "3D input dispositions",
                    count: unique_count,
                })?;
            disposition.par_extend(
                (0..unique_count)
                    .into_par_iter()
                    .map(|_| InputPointDisposition::NotHullVertex),
            );
            disposition
        }
    };
    let vertex_sources = vertex_sources
        .iter()
        .map(|&source| rank_of(source))
        .collect::<Vec<_>>();
    for (output_vertex, &rank) in vertex_sources.iter().enumerate() {
        input_disposition[rank] = InputPointDisposition::HullVertex(output_vertex as u32);
    }
    let rank_facet = |mut facet: crate::convex::ConvexHullFacet| {
        for source in &mut facet.source_points {
            *source = rank_of(*source);
        }
        facet
    };
    let facets: Vec<_> = if parallel {
        facets.into_par_iter().map(rank_facet).collect()
    } else {
        facets.into_iter().map(rank_facet).collect()
    };
    Ok(Some(ConvexMinkowskiResult {
        operation,
        candidate_hull: ConvexHull3d {
            geometry,
            vertex_sources,
            input_disposition,
            facets,
            triangle_facets,
            planar_normal,
        },
        vertex_provenance,
        source_pair_count,
        candidate_pair_count: pair_count,
        unique_candidate_count: unique_count,
    }))
}

impl Scratch {
    fn new(
        raw: &wgpu::Device,
        pairs: usize,
        table_slots: usize,
        candidate_capacity: usize,
        survivor_capacity: usize,
        hull_capacity: usize,
    ) -> Self {
        let buffer = |label, size: u64, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let copy_dst = wgpu::BufferUsages::COPY_DST;
        let copy_src = wgpu::BufferUsages::COPY_SRC;
        let readback = wgpu::BufferUsages::MAP_READ | copy_dst;
        let hull_capacity = hull_capacity.max(4096);
        let face_bytes = std::mem::size_of::<GpuHullFace>() as u64 * 256;
        Self {
            faces_key: None,
            pairs,
            table_slots,
            candidate_capacity,
            survivor_capacity,
            hull_capacity,
            params: buffer(
                "BoolCompute Minkowski parameters",
                64,
                wgpu::BufferUsages::UNIFORM | copy_dst,
            ),
            coarse_faces: buffer(
                "BoolCompute Minkowski coarse faces",
                COARSE_TILES as u64 * face_bytes,
                storage | copy_dst,
            ),
            fine_faces: buffer(
                "BoolCompute Minkowski fine faces",
                FINE_TILES as u64 * face_bytes,
                storage | copy_dst,
            ),
            counters: buffer(
                "BoolCompute Minkowski counters",
                COUNTERS_BYTES,
                storage | copy_src | copy_dst,
            ),
            candidates: buffer(
                "BoolCompute Minkowski coarse candidates",
                candidate_capacity as u64 * 4,
                storage,
            ),
            survivors: buffer(
                "BoolCompute Minkowski survivors",
                survivor_capacity as u64 * 8,
                storage | copy_src,
            ),
            table: buffer(
                "BoolCompute Minkowski candidate table",
                table_slots as u64 * 4,
                storage | copy_dst,
            ),
            dispatch_args: buffer(
                "BoolCompute Minkowski dispatch arguments",
                16,
                storage | wgpu::BufferUsages::INDIRECT,
            ),
            hull_keys: buffer(
                "BoolCompute Minkowski hull keys",
                hull_capacity as u64 * 16,
                storage | copy_dst,
            ),
            histogram: buffer(
                "BoolCompute Minkowski rank histogram",
                hull_capacity as u64 * 4,
                storage | copy_src | copy_dst,
            ),
            small_readback: buffer("BoolCompute Minkowski small readback", COUNTERS_BYTES, readback),
            survivor_readback: buffer(
                "BoolCompute Minkowski survivor readback",
                survivor_capacity as u64 * 8,
                readback,
            ),
            histogram_readback: buffer(
                "BoolCompute Minkowski histogram readback",
                hull_capacity as u64 * 4,
                readback,
            ),
        }
    }

    fn grow_hull(&mut self, raw: &wgpu::Device, needed: usize) {
        let capacity = needed.next_power_of_two();
        let buffer = |label, size: u64, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let copy_dst = wgpu::BufferUsages::COPY_DST;
        self.hull_capacity = capacity;
        self.hull_keys = buffer(
            "BoolCompute Minkowski hull keys",
            capacity as u64 * 16,
            storage | copy_dst,
        );
        self.histogram = buffer(
            "BoolCompute Minkowski rank histogram",
            capacity as u64 * 4,
            storage | wgpu::BufferUsages::COPY_SRC | copy_dst,
        );
        self.histogram_readback = buffer(
            "BoolCompute Minkowski histogram readback",
            capacity as u64 * 4,
            wgpu::BufferUsages::MAP_READ | copy_dst,
        );
    }
}

/// Stage times on stderr when `CRATER_MINKOWSKI_TRACE` is set
/// (native only; development screens).
struct Trace {
    #[cfg(not(target_arch = "wasm32"))]
    last: Option<std::time::Instant>,
    #[cfg(not(target_arch = "wasm32"))]
    stages: Vec<(&'static str, f64)>,
}

impl Trace {
    fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            last: crate::screen_env::is_set("CRATER_MINKOWSKI_TRACE")
                .then(std::time::Instant::now),
            #[cfg(not(target_arch = "wasm32"))]
            stages: Vec::new(),
        }
    }

    fn mark(&mut self, _stage: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(last) = &mut self.last {
            let now = std::time::Instant::now();
            self.stages
                .push((_stage, (now - *last).as_secs_f64() * 1000.0));
            *last = now;
        }
    }

    fn report(&self, _pairs: usize, _survivors: usize) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.last.is_some() {
            let stages = self
                .stages
                .iter()
                .map(|(stage, ms)| format!("{stage} {ms:.2}"))
                .collect::<Vec<_>>();
            eprintln!(
                "minkowski trace pairs {_pairs} survivors {_survivors}: {}",
                stages.join(", ")
            );
        }
    }
}

fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

fn binding_limit(limits: &wgpu::Limits) -> u64 {
    u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size)
}

/// A 2D dispatch grid `(row, rows)` for `groups` workgroups.
fn grid(groups: usize, max_groups: usize) -> (usize, usize) {
    let row = groups.clamp(1, max_groups.max(1));
    (row, groups.div_ceil(row))
}

/// Zero, or a finite magnitude in `[2^-100, 2^59]`.
fn served_coordinate(value: f32) -> bool {
    let magnitude = value.to_bits() & 0x7fff_ffff;
    magnitude == 0
        || (MIN_GPU_COORDINATE_BITS..=MAX_GPU_COORDINATE_BITS).contains(&magnitude)
}

/// The shader's `ordered` keys: unsigned, in the numeric order of finite f32.
fn ordered_key(point: [f32; 3]) -> [u32; 3] {
    point.map(|value| {
        let bits = value.to_bits();
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    })
}

type MapReceiver = oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>;

fn map_read(slice: &wgpu::BufferSlice) -> MapReceiver {
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    receiver
}

fn read_words(slice: &wgpu::BufferSlice) -> Result<Vec<u32>, GpuMeshAssetError> {
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    Ok(bytemuck::cast_slice::<u8, u32>(&bytes).to_vec())
}

fn read_pairs(slice: &wgpu::BufferSlice, len: usize) -> Result<Vec<[u32; 2]>, GpuMeshAssetError> {
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    Ok(bytemuck::cast_slice::<u8, [u32; 2]>(&bytes)[..len].to_vec())
}

/// Unit directions on a Fibonacci sphere.
fn fibonacci_directions(count: usize) -> Vec<[f32; 4]> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|index| {
            let z = 1.0 - 2.0 * (index as f64 + 0.5) / count as f64;
            let radius = (1.0 - z * z).sqrt();
            let angle = golden * index as f64;
            [
                (radius * angle.cos()) as f32,
                (radius * angle.sin()) as f32,
                z as f32,
                0.0,
            ]
        })
        .collect()
}

/// One-shot [`GpuConvexMinkowski::minkowski_points`] (compiles the kernels
/// per call).
pub async fn convex_minkowski_points_gpu(
    left: &[[f32; 3]],
    right: &[[f32; 3]],
    operation: ConvexMinkowskiOperation,
    options: ConvexMinkowskiOptions,
    device: &GpuMeshDevice,
) -> GpuResult<ConvexMinkowskiResult> {
    if left.len().saturating_mul(right.len()) < GPU_MINIMUM_PAIRS {
        return Ok(crate::minkowski::convex_minkowski_points(
            left, right, operation, options,
        )?);
    }
    GpuConvexMinkowski::new(device)?
        .minkowski_points(left, right, operation, options)
        .await
}
