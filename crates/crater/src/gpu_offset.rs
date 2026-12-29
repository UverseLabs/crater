//! GPU embedding check for [`PreparedMeshOffset`]: the conservative
//! non-adjacent AABB-overlap pairs of the offset output come from one GPU
//! BVH walk (`gpu_offset_embedding.wgsl`) over the refitted output, and the
//! sweep's counts and first failure are replayed exactly on the CPU from
//! sorted x-intervals ([`crate::offset`]). The report is identical to
//! [`PreparedMeshOffset::apply`]'s, without visiting every x-active pair.
//!
//! For the exact policies (`DiagnoseExact` / `RejectExact`) the same GPU
//! walk finds the index-disjoint box-overlap pairs (no cutoff), and a second
//! kernel walks the index-adjacent pairs. Both run the certified `f32` pair
//! screen (`gpu_offset_pair_screen.wgsl`, host reference
//! [`crate::offset_screen`]) and return only the pairs it cannot certify as
//! "no contact", plus the count of all box pairs for the pair-test budget.
//! The CPU decides those pairs with exact predicates. Every certified pair is
//! an exact `None`, so the report and errors equal
//! [`PreparedMeshOffset::apply`]'s. Outside the screen's domain
//! (coordinates above `2^40`, subnormal, or not finite) every pair goes to
//! the exact test, as before.
mod resident;
pub use resident::{GpuCertifiedSurfaceOffset, GpuPreparedCertifiedOffset, GpuContactSurfaceOffset, GpuPreparedContactSurfaceOffset};

use std::sync::Arc;

use futures_channel::oneshot;

use crate::Mesh;
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::gpu_mesh_query::{GpuRefittableMeshQuery, MAX_GPU_QUERY_COORDINATE};
use crate::offset::{
    EmbeddingSweep, MeshOffsetOptions, MeshOffsetResult, OffsetEmbeddingDiagnostics, OffsetError,
    OffsetIntersectionPolicy, OffsetOperation, LocalExactContacts, PhaseTrace,
    PotentialOffsetIntersection, PreparedMeshOffset, diagnose_embedding,
    diagnose_exact_embedding, diagnose_screened_exact_embedding,
};
use crate::offset_exact::{ExactTriangles, TriangleAdjacency};
use crate::offset_screen::{coordinate_in_domain, screen_domain};

/// Smallest pair readback window (8 KiB).
const MIN_WINDOW: u32 = 1024;

/// Header of the screened readback: the four pair counters.
const SCREEN_HEADER: u64 = 16;

/// Errors of a GPU-checked offset.
#[derive(Debug)]
pub enum GpuOffsetError {
    Gpu(GpuMeshAssetError),
    Offset(OffsetError),
}

impl std::fmt::Display for GpuOffsetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Offset(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GpuOffsetError {}

impl From<GpuMeshAssetError> for GpuOffsetError {
    fn from(error: GpuMeshAssetError) -> Self {
        Self::Gpu(error)
    }
}

impl From<OffsetError> for GpuOffsetError {
    fn from(error: OffsetError) -> Self {
        Self::Offset(error)
    }
}

/// GPU pair search over one output topology (fixed for a prepared offset
/// and operation kind; positions change with the distance).
pub struct GpuPreparedOffsetEmbedding {
    device: GpuMeshDevice,
    query: GpuRefittableMeshQuery,
    triangles: Vec<[u32; 3]>,
    adjacency: Arc<TriangleAdjacency>,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    pairs: wgpu::Buffer,
    count: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
    window: u32,
    capacity: u32,
    dispatch: (u32, u32),
    screen: ScreenStorage,
    /// Most pairs one pair list may hold: its buffer and binding stay within
    /// the device's `max_buffer_size` and `max_storage_buffer_binding_size`.
    pair_limit: u32,
    /// The device's `max_buffer_size` (bounds the combined screen readback).
    buffer_limit: u64,
    /// Persistent mapped upload buffer of the positions, or `None` (then
    /// `queue.write_buffer` uploads them).
    staging: Option<MappedUpload>,
    /// The last source mesh whose triangles equaled the prepared ones (see
    /// [`Self::upload_positions`]).
    verified_source: Option<Mesh>,
    /// Per BVH node, the exclusive end of the BVH-ordered triangle slots in
    /// its subtree (`node_slot_ends`).
    node_ends: wgpu::Buffer,
    /// The screen of the last uploaded positions, submitted right after
    /// their refit (`Self::upload_positions` with `early_screen`), with its
    /// readback mapping requested: `search_screened` reads it instead of
    /// dispatching again. Any other upload or search waits for it first.
    early_screen: Option<PendingRead>,
}

/// A submitted readback whose mapping was requested.
type PendingRead = (
    wgpu::SubmissionIndex,
    oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
);

/// Per BVH node, one past the largest triangle slot (BVH order) in its
/// subtree. A pair is walked from its lower slot, so a thread skips every
/// subtree that ends at or before its own slot. Children follow their parent
/// in `nodes`; otherwise no subtree is skipped (`u32::MAX`).
fn node_slot_ends(nodes: &[crate::bvh::PackedBvhNode]) -> Vec<u32> {
    const LEAF: u32 = 0x8000_0000;
    let mut ends = vec![0u32; nodes.len()];
    for index in (0..nodes.len()).rev() {
        let node = &nodes[index];
        ends[index] = if node.right_or_count & LEAF != 0 {
            node.left_or_first.saturating_add(node.right_or_count & !LEAF)
        } else {
            let (left, right) = (node.left_or_first as usize, node.right_or_count as usize);
            if left <= index || right <= index || left >= nodes.len() || right >= nodes.len() {
                return vec![u32::MAX; nodes.len()];
            }
            ends[left].max(ends[right])
        };
    }
    ends
}

/// The persistent upload buffer of the positions (`MAP_WRITE | COPY_SRC`,
/// 12 bytes per vertex): the CPU writes the validated positions straight
/// into its mapping in parallel, the GPU copies them into the refit's upload
/// target, and the buffer is remapped behind that copy. No per-call staging
/// allocation and no single-threaded copy.
struct MappedUpload {
    buffer: wgpu::Buffer,
    /// The remap requested after the last copy and that copy's submission;
    /// `None` while the buffer is mapped.
    pending: Option<(
        oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
        wgpu::SubmissionIndex,
    )>,
}

/// Fewest vertices per parallel block of a staged upload.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const UPLOAD_CHUNK: usize = 1 << 14;

/// Parallel blocks of a staged upload. The writes go to host-visible device
/// memory over PCIe (`MAP_WRITE` buffers live there on Vulkan with resizable
/// BAR), so a few writers fill the link and the other threads stay free for
/// the report beside the upload. `CRATER_OFFSET_STAGE_BLOCKS`
/// (`screen` feature): measurement aid.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn upload_blocks() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static BLOCKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *BLOCKS.get_or_init(|| {
            crate::screen_env::var("CRATER_OFFSET_STAGE_BLOCKS")
                .and_then(|value| value.parse().ok())
                .filter(|&blocks| blocks >= 1)
                .unwrap_or(4)
        })
    }
    #[cfg(target_arch = "wasm32")]
    4
}

/// Whether a surface offset submits the certified screen right behind the
/// refit of its streamed upload (see `upload_positions`).
/// `CRATER_OFFSET_EARLY_SCREEN=0` (`screen` feature): measurement aid,
/// the screen is submitted when the embedding check starts, as before.
#[cfg(not(target_arch = "wasm32"))]
fn early_screen() -> bool {
    static EARLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EARLY.get_or_init(|| {
        !crate::screen_env::var("CRATER_OFFSET_EARLY_SCREEN").is_some_and(|value| value == "0")
    })
}

impl MappedUpload {
    fn new(device: &GpuMeshDevice, vertices: usize) -> Option<Self> {
        let size = (vertices as u64).checked_mul(12)?;
        // `CRATER_OFFSET_STAGING=0` (`screen` feature): measurement aid,
        // the queue upload.
        #[cfg(not(target_arch = "wasm32"))]
        if crate::screen_env::var("CRATER_OFFSET_STAGING").is_some_and(|value| value == "0") {
            return None;
        }
        // Larger than the device allows: the queue upload.
        if size == 0 || size > device.raw_limits().max_buffer_size {
            return None;
        }
        let buffer = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute offset position upload"),
            size,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        Some(Self {
            buffer,
            pending: None,
        })
    }

    /// Ends a pending remap. `Err` when it failed (the buffer is unusable).
    /// On the web it may stay pending: WebGPU maps from the event loop.
    async fn settle(&mut self, device: &GpuMeshDevice) -> Result<(), ()> {
        let Some((receiver, submission)) = &mut self.pending else {
            return Ok(());
        };
        #[allow(unused_mut)]
        let mut received = receiver.try_recv();
        #[cfg(not(target_arch = "wasm32"))]
        if matches!(received, Ok(None)) {
            // The copy was submitted before the previous screen, so this
            // rarely waits.
            let _ = device.finish_polled(submission.clone()).await;
            received = receiver.try_recv();
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (device, &submission);
        match received {
            Ok(Some(Ok(()))) => {
                self.pending = None;
                Ok(())
            }
            Ok(None) => Ok(()),
            Ok(Some(Err(_))) | Err(_) => Err(()),
        }
    }
}

/// Output positions written into the mapped upload buffer while they are
/// computed (`PreparedMeshOffset::surface_mesh_with`'s sink), then submitted
/// by `GpuPreparedOffsetEmbedding::upload_positions`.
#[cfg(not(target_arch = "wasm32"))]
struct StagedPositions {
    /// Start and length (bytes) of the mapping `view` holds.
    base: std::ptr::NonNull<u8>,
    len: usize,
    /// Positions written, and their flags (as `stage_positions`).
    written: std::sync::atomic::AtomicUsize,
    invalid: std::sync::atomic::AtomicBool,
    outside: std::sync::atomic::AtomicBool,
    view: std::sync::Mutex<Option<wgpu::BufferViewMut>>,
}

// SAFETY: `base` points into the mapping that `view` keeps alive; `write`
// only creates `WriteOnly` views of the disjoint blocks its caller hands it
// (each block written by one thread), and nothing reads the mapping.
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Sync for StagedPositions {}
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Send for StagedPositions {}

#[cfg(not(target_arch = "wasm32"))]
impl StagedPositions {
    /// Writes the positions of vertices `first..first + positions.len()`.
    /// Concurrent calls must write disjoint vertex ranges.
    fn write(&self, first: usize, positions: &[[f32; 3]]) {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = positions.len() * 12;
        let Some(start) = first.checked_mul(12).filter(|start| {
            start.checked_add(bytes).is_some_and(|end| end <= self.len)
        }) else {
            // Out of range: never written, so `take` re-stages everything.
            return;
        };
        // SAFETY: `start..start + bytes` lies in the live mapping (checked
        // above), and concurrent calls write disjoint ranges (see `Sync`).
        let mut target = unsafe {
            wgpu::WriteOnly::new(std::ptr::NonNull::slice_from_raw_parts(
                self.base.add(start),
                bytes,
            ))
        };
        target.copy_from_slice(bytemuck::cast_slice(positions));
        let (invalid, inside) =
            positions.iter().flatten().fold((false, true), |(invalid, inside), &c| {
                (invalid | invalid_coordinate(c), inside & coordinate_in_domain(c))
            });
        if invalid {
            self.invalid.store(true, Relaxed);
        }
        if !inside {
            self.outside.store(true, Relaxed);
        }
        self.written.fetch_add(positions.len(), Relaxed);
    }

    /// Releases the mapping view: the flags (invalid, inside) when exactly
    /// `count` positions were written, else `None`.
    fn take(&self, count: usize) -> Option<(bool, bool)> {
        use std::sync::atomic::Ordering::Relaxed;
        self.view.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take()?;
        (self.written.load(Relaxed) == count && count * 12 == self.len)
            .then(|| (self.invalid.load(Relaxed), !self.outside.load(Relaxed)))
    }
}

#[cfg(target_arch = "wasm32")]
struct StagedPositions;

#[cfg(target_arch = "wasm32")]
impl StagedPositions {
    fn take(&self, _count: usize) -> Option<(bool, bool)> {
        None
    }
}

fn topology_differs() -> GpuOffsetError {
    GpuMeshAssetError::Execution("the offset output topology differs from the prepared one".into())
        .into()
}

/// A coordinate the GPU query rejects (`GpuRefittableMeshQuery::update_positions`).
fn invalid_coordinate(c: f32) -> bool {
    !(c.is_finite() && c.abs() <= MAX_GPU_QUERY_COORDINATE)
}

/// Writes `positions` into `target` (12 bytes each) in parallel blocks and
/// returns (some coordinate is invalid for the GPU query, every coordinate
/// is inside [`screen_domain`]).
fn stage_positions(target: wgpu::WriteOnly<'_, [u8]>, positions: &[[f32; 3]]) -> (bool, bool) {
    let block = |mut target: wgpu::WriteOnly<'_, [u8]>, positions: &[[f32; 3]]| {
        target.copy_from_slice(bytemuck::cast_slice(positions));
        positions.iter().flatten().fold((false, true), |(invalid, inside), &c| {
            (invalid | invalid_coordinate(c), inside & coordinate_in_domain(c))
        })
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if positions.len() > UPLOAD_CHUNK {
        use rayon::prelude::*;
        let combine = |a: (bool, bool), b: (bool, bool)| (a.0 | b.0, a.1 & b.1);
        /// A block of the mapping: disjoint from every other block (from
        /// `split_at`) and alive for the whole parallel loop.
        struct Block(std::ptr::NonNull<[u8]>);
        // SAFETY: each block is written by exactly one task, as a
        // `WriteOnly` over its own disjoint bytes of the borrowed mapping.
        unsafe impl Send for Block {}
        let chunk = positions.len().div_ceil(upload_blocks()).max(UPLOAD_CHUNK);
        let mut blocks = Vec::with_capacity(positions.len().div_ceil(chunk));
        let mut rest = target;
        for chunk in positions.chunks(chunk) {
            let (mut head, tail) = rest.split_at(chunk.len() * 12);
            blocks.push((Block(head.as_raw_ptr()), chunk));
            rest = tail;
        }
        return blocks
            .into_par_iter()
            .map(|(target, positions)| {
                // SAFETY: see `Block`; `target` outlives this loop.
                let target = unsafe { wgpu::WriteOnly::new(target.0) };
                block(target, positions)
            })
            .reduce(|| (false, true), combine);
    }
    block(target, positions)
}

/// The largest pair list (8 bytes per pair) whose buffer and storage binding
/// fit the device limits.
fn device_pair_limit(limits: &wgpu::Limits) -> u32 {
    // The single-list readback adds an 8-byte header to a full list.
    let bytes = u64::from(limits.max_storage_buffer_binding_size)
        .min(limits.max_buffer_size.saturating_sub(SCREEN_HEADER));
    (bytes / 8).min(u64::from(u32::MAX)) as u32
}

/// The capacity a pair list grows to for `count` pairs: the next power of
/// two within `limit`, or `None` when `count` pairs exceed the device limits
/// (then the caller takes a path that needs no such list).
fn grown_capacity(count: u32, limit: u32) -> Option<u32> {
    (count <= limit).then(|| count.checked_next_power_of_two().unwrap_or(limit).min(limit))
}

/// The index-adjacent pair screen: topology on the GPU (uploaded once), the
/// uncertain-pair list, and the readback of both uncertain lists.
struct ScreenStorage {
    pipeline: wgpu::ComputePipeline,
    source_triangles: wgpu::Buffer,
    incidence_offsets: wgpu::Buffer,
    incidence: wgpu::Buffer,
    pairs: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity: u32,
    readback: wgpu::Buffer,
    /// Readback windows (pairs) of the box and adjacent lists.
    windows: (u32, u32),
}

fn readback_buffer(device: &wgpu::Device, window: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute offset embedding readback"),
        size: 8 + u64::from(window) * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

impl GpuMeshDevice {
    /// Prepares the GPU embedding check for offsets whose output has
    /// `output`'s triangles (any result of the same operation kind).
    pub fn prepare_offset_embedding(
        &self,
        output: &Mesh,
    ) -> Result<GpuPreparedOffsetEmbedding, GpuOffsetError> {
        let limits = self.raw_limits();
        self.prepare_offset_embedding_within(output, device_pair_limit(limits), limits.max_buffer_size)
    }

    /// [`Self::prepare_offset_embedding`] with pair lists of at most
    /// `pair_limit` pairs and buffers of at most `buffer_limit` bytes (the
    /// device limits, or smaller ones in tests).
    fn prepare_offset_embedding_within(
        &self,
        output: &Mesh,
        pair_limit: u32,
        buffer_limit: u64,
    ) -> Result<GpuPreparedOffsetEmbedding, GpuOffsetError> {
        self.check_device()?;
        if pair_limit < MIN_WINDOW || buffer_limit < SCREEN_HEADER + 2 * u64::from(MIN_WINDOW) * 8 {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "offset embedding pair list",
                required: u64::from(MIN_WINDOW) * 8,
                limit: u64::from(pair_limit) * 8,
            }
            .into());
        }
        let (query, bvh) = self.prepare_refittable_mesh_query_and_bvh(output)?;
        let node_ends = {
            use wgpu::util::DeviceExt;
            self.raw_device().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute offset embedding node ends"),
                contents: bytemuck::cast_slice(&node_slot_ends(&bvh.nodes)),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        drop(bvh);
        let adjacency = Arc::new(TriangleAdjacency::new(output));
        let device = self.raw_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU offset embedding shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_offset_embedding.wgsl"),
                    include_str!("shaders/gpu_offset_pair_filter.wgsl"),
                    include_str!("shaders/gpu_offset_pair_screen.wgsl"),
                )
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU offset embedding pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("embedding_pairs"),
            compilation_options: Default::default(),
            cache: None,
        });
        let count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute offset embedding pair count"),
            size: SCREEN_HEADER,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute offset embedding parameters"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups = output.triangle_count().div_ceil(64).max(1);
        let max = self.raw_limits().max_compute_workgroups_per_dimension as usize;
        let x = groups.min(max);
        let y = groups.div_ceil(x);
        if y > max {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "offset embedding dispatch dimensions",
                required: y as u64,
                limit: max as u64,
            }
            .into());
        }
        let capacity = (output.triangle_count() as u32).clamp(MIN_WINDOW, 1 << 24).min(pair_limit);
        let (pairs, bind_group) =
            pair_storage(&query, &pipeline, &count, &params, &node_ends, capacity);
        let screen =
            ScreenStorage::new(&query, &shader, &adjacency, output, &count, &params, pair_limit)?;
        Ok(GpuPreparedOffsetEmbedding {
            screen,
            device: self.clone(),
            triangles: output.triangles().to_vec(),
            adjacency,
            readback: readback_buffer(device, MIN_WINDOW),
            staging: MappedUpload::new(self, output.vertex_count()),
            verified_source: None,
            node_ends,
            early_screen: None,
            window: MIN_WINDOW,
            capacity,
            dispatch: (x as u32, y as u32),
            pair_limit,
            buffer_limit,
            query,
            pipeline,
            bind_group,
            pairs,
            count,
            params,
        })
    }
}

impl ScreenStorage {
    fn new(
        query: &GpuRefittableMeshQuery,
        shader: &wgpu::ShaderModule,
        adjacency: &TriangleAdjacency,
        output: &Mesh,
        count: &wgpu::Buffer,
        params: &wgpu::Buffer,
        pair_limit: u32,
    ) -> Result<Self, GpuOffsetError> {
        use wgpu::util::DeviceExt;
        let gpu = query.query().device();
        let device = gpu.raw_device();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU offset adjacent pair screen"),
            layout: None,
            module: shader,
            entry_point: Some("adjacent_screen"),
            compilation_options: Default::default(),
            cache: None,
        });
        let (offsets, incident) = adjacency.incidence();
        let limit = u64::from(gpu.raw_limits().max_storage_buffer_binding_size);
        let upload = |label: &'static str, data: &[u32]| -> Result<wgpu::Buffer, GpuOffsetError> {
            // A zero-length storage binding is invalid; pad empty lists.
            let data: &[u32] = if data.is_empty() { &[0] } else { data };
            let size = std::mem::size_of_val(data) as u64;
            if size > limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource: label,
                    required: size,
                    limit,
                }
                .into());
            }
            Ok(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            }))
        };
        let source_triangles =
            upload("offset screen triangles", bytemuck::cast_slice(output.triangles()))?;
        let incidence_offsets = upload("offset screen incidence offsets", offsets)?;
        let incidence = upload("offset screen incidence", incident)?;
        // Room for one uncertain pair per 32 triangles; grows on overflow.
        let capacity = (output.triangle_count() as u32 / 32).clamp(MIN_WINDOW, 1 << 24).min(pair_limit);
        let (pairs, bind_group) = Self::pair_storage(
            device,
            &pipeline,
            query,
            [&source_triangles, &incidence_offsets, &incidence],
            count,
            params,
            capacity,
        );
        Ok(Self {
            readback: screen_readback_buffer(device, (MIN_WINDOW, MIN_WINDOW)),
            windows: (MIN_WINDOW, MIN_WINDOW),
            pipeline,
            source_triangles,
            incidence_offsets,
            incidence,
            pairs,
            bind_group,
            capacity,
        })
    }

    fn pair_storage(
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        query: &GpuRefittableMeshQuery,
        topology: [&wgpu::Buffer; 3],
        count: &wgpu::Buffer,
        params: &wgpu::Buffer,
        capacity: u32,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let pairs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute offset screen adjacent pairs"),
            size: u64::from(capacity) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let [positions, _, _] = query.query().buffers();
        let [source_triangles, incidence_offsets, incidence] = topology;
        let entries = [
            (0, positions),
            (4, count),
            (5, params),
            (6, source_triangles),
            (7, incidence_offsets),
            (8, incidence),
            (9, &pairs),
        ]
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute offset screen bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        (pairs, bind_group)
    }
}

fn screen_readback_buffer(device: &wgpu::Device, windows: (u32, u32)) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute offset screen readback"),
        size: SCREEN_HEADER + u64::from(windows.0 + windows.1) * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

/// A readback window of about twice `count` pairs, within `capacity`.
fn fitted_window(count: u32, capacity: u32) -> u32 {
    count
        .saturating_mul(2)
        .next_power_of_two()
        .clamp(MIN_WINDOW, capacity.max(MIN_WINDOW))
}

fn pair_storage(
    query: &GpuRefittableMeshQuery,
    pipeline: &wgpu::ComputePipeline,
    count: &wgpu::Buffer,
    params: &wgpu::Buffer,
    node_ends: &wgpu::Buffer,
    capacity: u32,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let device = query.query().device().raw_device();
    let pairs = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute offset embedding pairs"),
        size: u64::from(capacity) * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let [positions, triangles, nodes] = query.query().buffers();
    let buffers = [positions, triangles, nodes, &pairs, count, params];
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| (binding as u32, *buffer))
        .chain([(10, node_ends)])
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("BoolCompute offset embedding bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    (pairs, bind_group)
}

impl GpuPreparedOffsetEmbedding {
    /// Every non-adjacent AABB-overlapping pair of `output` (each once,
    /// lower triangle first, unsorted).
    pub async fn potential_pairs(
        &mut self,
        output: &Mesh,
    ) -> Result<Vec<PotentialOffsetIntersection>, GpuOffsetError> {
        self.pairs_up_to(output, None).await
    }

    /// The pairs whose triangles both start (min.x) at or before `cutoff`,
    /// or all pairs.
    async fn pairs_up_to(
        &mut self,
        output: &Mesh,
        cutoff: Option<f32>,
    ) -> Result<Vec<PotentialOffsetIntersection>, GpuOffsetError> {
        self.settle_staging().await;
        let _inside = self.upload(output)?;
        let pair_limit = self.pair_limit;
        self.search(cutoff).await?.ok_or_else(|| {
            GpuMeshAssetError::DeviceLimit {
                resource: "offset embedding pair list",
                required: u64::from(pair_limit) * 8 + 8,
                limit: u64::from(pair_limit) * 8,
            }
            .into()
        })
    }

    /// Uploads `output`'s positions and submits the BVH refit, which runs
    /// while the caller continues. Returns whether every coordinate is inside
    /// the certified screen's domain ([`screen_domain`]).
    fn upload(&mut self, output: &Mesh) -> Result<bool, GpuOffsetError> {
        self.upload_positions(output.vertices(), output.triangles(), None, None, false)
    }

    /// The persistent upload buffer for `vertices` positions, when it is
    /// mapped now (see [`Self::settle_staging`]), as the target of
    /// positions written while they are computed. `None`: the upload stages
    /// the positions itself.
    #[cfg(not(target_arch = "wasm32"))]
    fn begin_staged_upload(&mut self, vertices: usize) -> Option<StagedPositions> {
        let staging = self.staging.as_mut()?;
        let len = vertices.checked_mul(12)?;
        if staging.pending.is_some()
            || staging.buffer.size() != len as u64
            || self.device.check_device().is_err()
        {
            return None;
        }
        let mut view = staging.buffer.slice(..).get_mapped_range_mut().ok()?;
        let base = view.slice(..).as_raw_ptr().cast::<u8>();
        Some(StagedPositions {
            base,
            len,
            written: Default::default(),
            invalid: Default::default(),
            outside: Default::default(),
            view: std::sync::Mutex::new(Some(view)),
        })
    }

    /// [`Self::upload`] of the `positions` of an output with `triangles`.
    /// `source`, when given, is a mesh whose triangles `triangles` are (a
    /// surface offset's source). The topology check then runs once per
    /// source mesh: a source whose data this embedding holds and already
    /// found equal to the prepared topology is not compared again (mesh data
    /// are immutable, and the held clone keeps them alive). The errors are
    /// the topology check's, then `GpuRefittableMeshQuery::update_positions`'s.
    ///
    /// `staged`: the positions already written into the mapped upload
    /// buffer (from [`Self::begin_staged_upload`]); they are written again
    /// unless every position was.
    ///
    /// `early_screen`: when the positions are inside the screen's domain,
    /// the certified screen is submitted right behind the refit (natively,
    /// on the mapped upload path), so it runs on the GPU while the caller
    /// continues; [`Self::search_screened`] then reads its result.
    fn upload_positions(
        &mut self,
        positions: &[[f32; 3]],
        triangles: &[[u32; 3]],
        source: Option<&Mesh>,
        staged: Option<&StagedPositions>,
        early_screen: bool,
    ) -> Result<bool, GpuOffsetError> {
        // Releases the mapping view before anything else maps the buffer.
        let staged_flags = staged.and_then(|staged| staged.take(positions.len()));
        self.drop_early_screen();
        self.device.check_device()?;
        debug_assert!(source.is_none_or(|source| std::ptr::eq(source.triangles(), triangles)));
        let verified = source.is_some_and(|source| {
            self.verified_source.as_ref().is_some_and(|verified| verified.shares_data(source))
        });
        let bytes = positions.len() as u64 * 12;
        let staging = match &mut self.staging {
            Some(staging) if staging.pending.is_none() && staging.buffer.size() == bytes => {
                Some(staging)
            }
            _ => None,
        };
        let Some(staging) = staging else {
            // The queue upload (no mapped buffer, or a length the refit
            // rejects with its own error).
            if !verified && !triangles_equal(triangles, &self.triangles) {
                return Err(topology_differs());
            }
            if !verified {
                self.verified_source = source.cloned();
            }
            #[cfg(not(target_arch = "wasm32"))]
            let (uploaded, inside) = rayon::join(
                || self.query.update_positions(positions),
                || screen_domain(positions),
            );
            #[cfg(target_arch = "wasm32")]
            let (uploaded, inside) =
                (self.query.update_positions(positions), screen_domain(positions));
            uploaded?;
            return Ok(inside);
        };
        let prepared = &self.triangles;
        let stage = || {
            if let Some(flags) = staged_flags {
                return Ok(flags);
            }
            let mut view = staging
                .buffer
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            Ok::<_, GpuMeshAssetError>(stage_positions(view.slice(..), positions))
        };
        let same = || verified || triangles_equal(triangles, prepared);
        #[cfg(not(target_arch = "wasm32"))]
        let (same, staged_flags) = if PhaseTrace::gpu_waits() || verified {
            // Nothing to compare (or trace level 2, a measurement aid: the
            // two halves one after the other).
            let mut trace = PhaseTrace::new("apply_gpu");
            let same = same();
            trace.mark("upload:topology_check");
            let staged = stage();
            trace.mark("upload:stage_positions");
            (same, staged)
        } else {
            rayon::join(same, stage)
        };
        #[cfg(target_arch = "wasm32")]
        let (same, staged_flags) = (same(), stage());
        if !same {
            return Err(topology_differs());
        }
        let checked_source = (!verified).then(|| source.cloned()).flatten();
        let (invalid, inside) = staged_flags?;
        if invalid {
            // The buffer stays mapped for the next call.
            let index = positions
                .iter()
                .position(|p| p.iter().any(|&c| invalid_coordinate(c)))
                .unwrap_or(0);
            return Err(GpuMeshAssetError::InvalidQueryPoint { index }.into());
        }
        staging.buffer.unmap();
        let device = self.device.raw_device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("BoolCompute offset position upload"),
        });
        encoder.copy_buffer_to_buffer(
            &staging.buffer,
            0,
            self.query.packed_upload_buffer(),
            0,
            bytes,
        );
        #[cfg(not(target_arch = "wasm32"))]
        if PhaseTrace::gpu_waits() {
            // Measurement aid: the copy alone, then the expansion and refit.
            let mut trace = PhaseTrace::new("apply_gpu");
            self.device.raw_queue().submit([encoder.finish()]);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            trace.mark("upload:gpu_copy(waited)");
            encoder = device.create_command_encoder(&Default::default());
        }
        let submission = self.query.submit_packed_refit(encoder);
        let (sender, receiver) = oneshot::channel();
        staging.buffer.slice(..).map_async(wgpu::MapMode::Write, move |result| {
            let _ = sender.send(result);
        });
        staging.pending = Some((receiver, submission));
        if checked_source.is_some() {
            self.verified_source = checked_source;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if early_screen && inside && !PhaseTrace::gpu_waits() {
            self.early_screen = Some(self.submit_screen());
        }
        #[cfg(target_arch = "wasm32")]
        let _ = early_screen;
        Ok(inside)
    }

    /// Takes back the mapping of an early screen that was not read (an error
    /// between its upload and its search).
    fn drop_early_screen(&mut self) {
        if self.early_screen.take().is_some() {
            self.screen.readback.unmap();
        }
    }

    /// Waits until the upload buffer of the previous call is mapped again.
    /// Every call does this once, before its upload.
    async fn settle_staging(&mut self) {
        if let Some(staging) = &mut self.staging
            && staging.settle(&self.device).await.is_err()
        {
            self.staging = None;
        }
    }

    /// The pair search over the last uploaded positions, or `None` when the
    /// pair list would exceed the device limits.
    async fn search(
        &mut self,
        cutoff: Option<f32>,
    ) -> Result<Option<Vec<PotentialOffsetIntersection>>, GpuOffsetError> {
        Ok(self.search_pairs(cutoff, None).await?.map(|pairs| {
            pairs
                .into_iter()
                .map(|[triangle_a, triangle_b]| PotentialOffsetIntersection {
                    triangle_a,
                    triangle_b,
                })
                .collect()
        }))
    }

    /// Submits the pair search over the last uploaded positions and requests
    /// its readback.
    fn submit_pairs(&self, cutoff: Option<f32>) -> PairsRead {
        let queue = self.device.raw_queue();
        let (enabled, cutoff_x) = match cutoff {
            Some(x) => (1u32, x),
            None => (0, 0.0),
        };
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[self.capacity, enabled, cutoff_x.to_bits(), 0]),
        );
        queue.write_buffer(&self.count, 0, &0u32.to_le_bytes());
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU offset embedding"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU offset embedding"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        let window = self.window.min(self.capacity);
        encoder.copy_buffer_to_buffer(&self.count, 0, &self.readback, 0, 4);
        encoder.copy_buffer_to_buffer(&self.pairs, 0, &self.readback, 8, u64::from(window) * 8);
        let submission = queue.submit([encoder.finish()]);
        let (sender, receiver) = oneshot::channel();
        self.readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        PairsRead {
            submission,
            receiver,
            mapping: crate::gpu_pending_map::PendingMap::new(&self.readback),
        }
    }

    /// [`Self::search`] as `[a, b]` index pairs. `submitted`: the search when
    /// it runs already.
    async fn search_pairs(
        &mut self,
        cutoff: Option<f32>,
        mut submitted: Option<PairsRead>,
    ) -> Result<Option<Vec<[u32; 2]>>, GpuOffsetError> {
        self.drop_early_screen();
        loop {
            let window = self.window.min(self.capacity);
            let PairsRead { submission, receiver, mapping } =
                submitted.take().unwrap_or_else(|| self.submit_pairs(cutoff));
            let queue = self.device.raw_queue();
            let bytes =
                read_requested(&self.device, &self.readback, submission, receiver, mapping).await?;
            let count = u32::from_le_bytes(bytes[..4].try_into().expect("four bytes"));
            if count > self.capacity {
                // Grow to the reported count and rerun, unless the list
                // would exceed the device limits.
                let Some(capacity) = grown_capacity(count, self.pair_limit) else {
                    return Ok(None);
                };
                self.capacity = capacity;
                let (pairs, bind_group) = pair_storage(
                    &self.query,
                    &self.pipeline,
                    &self.count,
                    &self.params,
                    &self.node_ends,
                    self.capacity,
                );
                self.pairs = pairs;
                self.bind_group = bind_group;
                self.resize_window(count);
                continue;
            }
            let mut flat: Vec<[u32; 2]> = Vec::with_capacity(count as usize);
            let found = count.min(window) as usize;
            flat.extend_from_slice(bytemuck::cast_slice(&bytes[8..8 + found * 8]));
            if count > window {
                let rest = u64::from(count - window) * 8;
                let extra = self
                    .device
                    .raw_device()
                    .create_buffer(&wgpu::BufferDescriptor {
                        label: Some("BoolCompute offset embedding overflow readback"),
                        size: rest,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    });
                let mut encoder = self
                    .device
                    .raw_device()
                    .create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&self.pairs, u64::from(window) * 8, &extra, 0, rest);
                let submission = queue.submit([encoder.finish()]);
                let bytes = read(&self.device, &extra, submission).await?;
                flat.extend_from_slice(bytemuck::cast_slice(&bytes));
            }
            self.resize_window(count);
            return Ok(Some(flat));
        }
    }

    /// The screened search over the last uploaded positions: the count of
    /// all index-disjoint box pairs, and the box and index-adjacent pairs
    /// (`a < b`) the certified screen leaves uncertain. Its certificates
    /// hold only for positions inside [`screen_domain`]. `None` when a pair
    /// list would exceed the device limits (nothing oversized is created).
    async fn search_screened(
        &mut self,
    ) -> Result<Option<(usize, Vec<[u32; 2]>)>, GpuOffsetError> {
        let mut early = self.early_screen.take();
        loop {
            let (submission, receiver) = match early.take() {
                Some(pending) => pending,
                None => self.submit_screen(),
            };
            let (box_window, adjacent_window) = self.screen.windows;
            let mapping = crate::gpu_pending_map::PendingMap::new(&self.screen.readback);
            let bytes = read_requested(
                &self.device,
                &self.screen.readback,
                submission,
                receiver,
                mapping,
            )
            .await?;
            let counter = |slot: usize| {
                u32::from_le_bytes(bytes[4 * slot..4 * slot + 4].try_into().expect("four bytes"))
            };
            let (box_count, box_total, adjacent_count) = (counter(0), counter(1), counter(2));
            let mut grown = false;
            let fits = |count: u32, capacity: u32| {
                count <= capacity || grown_capacity(count, self.pair_limit).is_some()
            };
            if !fits(box_count, self.capacity) || !fits(adjacent_count, self.screen.capacity) {
                return Ok(None);
            }
            if box_count > self.capacity {
                self.capacity = grown_capacity(box_count, self.pair_limit).expect("fits");
                let (pairs, bind_group) = pair_storage(
                    &self.query,
                    &self.pipeline,
                    &self.count,
                    &self.params,
                    &self.node_ends,
                    self.capacity,
                );
                self.pairs = pairs;
                self.bind_group = bind_group;
                grown = true;
            }
            if adjacent_count > self.screen.capacity {
                let screen = &mut self.screen;
                screen.capacity = grown_capacity(adjacent_count, self.pair_limit).expect("fits");
                let (pairs, bind_group) = ScreenStorage::pair_storage(
                    self.device.raw_device(),
                    &screen.pipeline,
                    &self.query,
                    [&screen.source_triangles, &screen.incidence_offsets, &screen.incidence],
                    &self.count,
                    &self.params,
                    screen.capacity,
                );
                screen.pairs = pairs;
                screen.bind_group = bind_group;
                grown = true;
            }
            if grown {
                self.resize_screen_windows(box_count, adjacent_count);
                continue;
            }
            let mut uncertain: Vec<[u32; 2]> =
                Vec::with_capacity(box_count as usize + adjacent_count as usize);
            let header = SCREEN_HEADER as usize;
            let found = box_count.min(box_window) as usize;
            uncertain.extend_from_slice(bytemuck::cast_slice(&bytes[header..header + found * 8]));
            if box_count > box_window {
                uncertain.extend(self.read_rest(&self.pairs, box_window, box_count).await?);
            }
            let start = header + box_window as usize * 8;
            let found = adjacent_count.min(adjacent_window) as usize;
            uncertain.extend_from_slice(bytemuck::cast_slice(&bytes[start..start + found * 8]));
            if adjacent_count > adjacent_window {
                uncertain.extend(
                    self.read_rest(&self.screen.pairs, adjacent_window, adjacent_count)
                        .await?,
                );
            }
            self.resize_screen_windows(box_count, adjacent_count);
            return Ok(Some((box_total as usize, uncertain)));
        }
    }

    /// Submits the certified screen over the last uploaded positions (both
    /// kernels and the copies into the combined readback) and requests the
    /// readback mapping.
    fn submit_screen(&self) -> PendingRead {
        let queue = self.device.raw_queue();
        let triangles = self.triangles.len() as u32;
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[
                self.capacity,
                0,
                0,
                1,
                0,
                triangles,
                self.screen.capacity,
                0,
            ]),
        );
        queue.write_buffer(&self.count, 0, &[0; SCREEN_HEADER as usize]);
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU offset pair screen"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU offset pair screen"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
            #[cfg(not(target_arch = "wasm32"))]
            if PhaseTrace::gpu_waits() {
                // Measurement aid: each kernel waited for on its own.
                drop(pass);
                let mut trace = PhaseTrace::new("apply_gpu");
                queue.submit([encoder.finish()]);
                let _ = self.device.raw_device().poll(wgpu::PollType::wait_indefinitely());
                trace.mark("screen:box_kernel(waited)");
                encoder = self.device.raw_device().create_command_encoder(&Default::default());
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.screen.pipeline);
                pass.set_bind_group(0, &self.screen.bind_group, &[]);
                pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
                drop(pass);
                queue.submit([encoder.finish()]);
                let _ = self.device.raw_device().poll(wgpu::PollType::wait_indefinitely());
                trace.mark("screen:adjacent_kernel(waited)");
                encoder = self.device.raw_device().create_command_encoder(&Default::default());
            } else {
                pass.set_pipeline(&self.screen.pipeline);
                pass.set_bind_group(0, &self.screen.bind_group, &[]);
                pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
            }
            #[cfg(target_arch = "wasm32")]
            {
                pass.set_pipeline(&self.screen.pipeline);
                pass.set_bind_group(0, &self.screen.bind_group, &[]);
                pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
            }
        }
        let (box_window, adjacent_window) = self.screen.windows;
        let readback = &self.screen.readback;
        encoder.copy_buffer_to_buffer(&self.count, 0, readback, 0, SCREEN_HEADER);
        encoder.copy_buffer_to_buffer(
            &self.pairs,
            0,
            readback,
            SCREEN_HEADER,
            u64::from(box_window) * 8,
        );
        encoder.copy_buffer_to_buffer(
            &self.screen.pairs,
            0,
            readback,
            SCREEN_HEADER + u64::from(box_window) * 8,
            u64::from(adjacent_window) * 8,
        );
        let submission = queue.submit([encoder.finish()]);
        let (sender, receiver) = oneshot::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        (submission, receiver)
    }

    /// Pairs `from..to` of a pair list (beyond the readback window).
    async fn read_rest(
        &self,
        pairs: &wgpu::Buffer,
        from: u32,
        to: u32,
    ) -> Result<Vec<[u32; 2]>, GpuOffsetError> {
        let rest = u64::from(to - from) * 8;
        let extra = self
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute offset screen overflow readback"),
                size: rest,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(pairs, u64::from(from) * 8, &extra, 0, rest);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let bytes = read(&self.device, &extra, submission).await?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    fn resize_screen_windows(&mut self, box_count: u32, adjacent_count: u32) {
        let mut fitted = (
            fitted_window(box_count, self.capacity),
            fitted_window(adjacent_count, self.screen.capacity),
        );
        // The combined readback stays within `max_buffer_size`: halve the
        // larger window (pairs beyond a window are read separately).
        let size = |(a, b): (u32, u32)| SCREEN_HEADER + (u64::from(a) + u64::from(b)) * 8;
        while size(fitted) > self.buffer_limit {
            if fitted.0 >= fitted.1 {
                fitted.0 /= 2;
            } else {
                fitted.1 /= 2;
            }
        }
        let (box_window, adjacent_window) = self.screen.windows;
        let changes = |fitted: u32, window: u32| {
            fitted > window || fitted.saturating_mul(8) <= window
        };
        if changes(fitted.0, box_window) || changes(fitted.1, adjacent_window) {
            self.screen.windows = fitted;
            debug_assert!(size(fitted) <= self.buffer_limit);
            self.screen.readback = screen_readback_buffer(self.device.raw_device(), fitted);
        }
    }

    fn resize_window(&mut self, count: u32) {
        let fitted = count
            .saturating_mul(2)
            .next_power_of_two()
            .clamp(MIN_WINDOW, self.capacity.max(MIN_WINDOW));
        if fitted > self.window || fitted.saturating_mul(8) <= self.window {
            self.window = fitted;
            self.readback = readback_buffer(self.device.raw_device(), fitted);
        }
    }
}

impl PreparedMeshOffset {
    /// [`Self::apply`] with the embedding check on the GPU: the same result
    /// and report, or the same error. `embedding` must be prepared for this
    /// operation kind's output topology.
    pub async fn apply_gpu(
        &self,
        operation: OffsetOperation,
        embedding: &mut GpuPreparedOffsetEmbedding,
    ) -> Result<MeshOffsetResult, GpuOffsetError> {
        let options = self.options();
        embedding.settle_staging().await;
        if let OffsetOperation::Surface { distance } = operation
            && options.intersections.is_exact()
        {
            // Surface offsets with the exact check: the CPU assembles the
            // report (provenance, topology) while the GPU checks the
            // embedding. A report error comes first, as in `apply`.
            let mut trace = PhaseTrace::new("apply_gpu");
            // The output's triangles are the source's.
            let source = self.source_mesh();
            // Large meshes: the positions are written into the mapped upload
            // buffer while they are computed (over PCIe, beside the
            // computation); the refit is submitted beside the table copies
            // and the provenance tables. Smaller ones upload beside the
            // report (handing the work around costs more than it overlaps).
            #[cfg(not(target_arch = "wasm32"))]
            let (mesh, moved_vertices, early) =
                if source.vertex_count() >= crate::offset::STREAMED_SURFACE_VERTICES {
                    let staged = embedding.begin_staged_upload(source.vertex_count());
                    let sink = |first: usize, positions: &[[f32; 3]]| {
                        if let Some(staged) = &staged {
                            staged.write(first, positions);
                        }
                    };
                    let (mesh, moved_vertices, early) = self.surface_mesh_with(
                        distance,
                        staged.as_ref().map(|_| &sink as &crate::offset::PositionSink<'_>),
                        |positions| {
                            rayon::join(
                                || {
                                    let mut trace = PhaseTrace::new("apply_gpu");
                                    let uploaded = embedding.upload_positions(
                                        positions,
                                        source.triangles(),
                                        Some(source),
                                        staged.as_ref(),
                                        early_screen(),
                                    );
                                    trace.mark("upload(beside_copies)");
                                    uploaded
                                },
                                || {
                                    // The report's coordinate terms (the
                                    // output triangles are the source's).
                                    rayon::join(
                                        || self.surface_provenance(),
                                        || {
                                            crate::offset::coordinate_topology_of(
                                                positions,
                                                source.triangles(),
                                            )
                                        },
                                    )
                                },
                            )
                        },
                    )?;
                    (mesh, moved_vertices, Some(early))
                } else {
                    let (mesh, moved_vertices) = self.surface_mesh(distance)?;
                    (mesh, moved_vertices, None)
                };
            #[cfg(target_arch = "wasm32")]
            let (mesh, moved_vertices) = self.surface_mesh(distance)?;
            trace.mark("surface_mesh");
            #[cfg(not(target_arch = "wasm32"))]
            let (uploaded, (provenance, coordinates)) = match early {
                Some((uploaded, (provenance, coordinates))) => {
                    (Some(uploaded), (Some(provenance), Some(coordinates)))
                }
                None => (None, (None, None)),
            };
            #[cfg(not(target_arch = "wasm32"))]
            let (started, report) = rayon::join(
                || {
                    let uploaded = uploaded.unwrap_or_else(|| {
                        embedding.upload_positions(
                            mesh.vertices(),
                            source.triangles(),
                            Some(source),
                            None,
                            false,
                        )
                    });
                    Ok::<_, GpuOffsetError>(StartedCheck::new(&mesh, embedding, uploaded?))
                },
                || {
                    self.surface_report(
                        &mesh,
                        distance,
                        moved_vertices,
                        false,
                        provenance,
                        coordinates,
                    )
                },
            );
            #[cfg(target_arch = "wasm32")]
            let (started, report) = {
                let report =
                    self.surface_report(&mesh, distance, moved_vertices, false, None, None)?;
                let uploaded = embedding.upload_positions(
                    mesh.vertices(),
                    source.triangles(),
                    Some(source),
                    None,
                    false,
                );
                (
                    uploaded.map(|inside| StartedCheck::new(&mesh, embedding, inside)),
                    Ok::<_, OffsetError>(report),
                )
            };
            let mut report = report?;
            trace.mark("report+exact_data");
            report.embedding = started?.finish(&mesh, options, embedding).await?;
            trace.mark("report+embedding");
            return Ok(MeshOffsetResult { mesh, report });
        }
        let mut trace = PhaseTrace::new("apply_gpu");
        let mut result = self.apply_without_embedding(operation)?;
        trace.mark("apply_without_embedding");
        if options.intersections.is_exact() {
            // The upload checks the screen's domain while it writes the
            // positions; the refit runs on the GPU while the CPU continues.
            let inside = embedding.upload(&result.mesh)?;
            result.report.embedding = StartedCheck::new(&result.mesh, embedding, inside)
                .finish(&result.mesh, options, embedding)
                .await?;
        } else if options.intersections != OffsetIntersectionPolicy::Unchecked {
            // The upload and refit run on the GPU during the sweep summary.
            let _inside = embedding.upload(&result.mesh)?;
            let sweep = EmbeddingSweep::new(&result.mesh);
            // A run that fails the test budget only needs the pairs up to
            // the failing test's sweep position.
            let cutoff = sweep.pair_cutoff(options.limits);
            result.report.embedding = match embedding.search(cutoff).await? {
                Some(pairs) => sweep.diagnose(
                    options.intersections,
                    options.limits,
                    embedding.adjacency.pair_count(),
                    pairs,
                )?,
                // The pair list would exceed the device limits: the CPU sweep.
                None => diagnose_embedding(&result.mesh, options.intersections, options.limits)?,
            };
        }
        Ok(result)
    }
}

/// A pair search on the GPU with its readback mapping requested.
struct PairsRead {
    submission: wgpu::SubmissionIndex,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
    mapping: crate::gpu_pending_map::PendingMap,
}

/// The exact embedding check of a mesh (an exact policy) whose positions are
/// uploaded: the GPU searches the candidate pairs while the CPU computes what
/// the check needs beside them. No thread waits for the GPU; [`Self::finish`]
/// awaits it.
enum StartedCheck<'a> {
    /// The certified screen runs (`early_screen` of the embedding).
    Screen(ExactTriangles<'a>),
    /// Every pair takes the exact test. The index-adjacent contacts need no
    /// broad phase, so the CPU computes them.
    Pairs(LocalExactContacts<'a>, PairsRead),
}

impl<'a> StartedCheck<'a> {
    /// `inside`: the positions are in the screen's domain.
    fn new(mesh: &'a Mesh, embedding: &mut GpuPreparedOffsetEmbedding, inside: bool) -> Self {
        if inside {
            if embedding.early_screen.is_none() {
                embedding.early_screen = Some(embedding.submit_screen());
            }
            Self::Screen(ExactTriangles::new(mesh))
        } else {
            let pairs = embedding.submit_pairs(None);
            Self::Pairs(LocalExactContacts::new(mesh, &embedding.adjacency), pairs)
        }
    }

    async fn finish(
        self,
        mesh: &'a Mesh,
        options: MeshOffsetOptions,
        embedding: &mut GpuPreparedOffsetEmbedding,
    ) -> Result<OffsetEmbeddingDiagnostics, GpuOffsetError> {
        let mut trace = PhaseTrace::new("apply_gpu");
        let adjacency = Arc::clone(&embedding.adjacency);
        let (local, pairs) = match self {
            Self::Screen(triangles) => {
                let screened = embedding.search_screened().await?;
                trace.mark("screen(rest)");
                if let Some((box_pairs, uncertain)) = screened {
                    let diagnostics = diagnose_screened_exact_embedding(
                        options.intersections,
                        options.limits,
                        &adjacency,
                        box_pairs,
                        &uncertain,
                        &triangles,
                    )?;
                    trace.mark("exact_remainder");
                    return Ok(diagnostics);
                }
                // A pair list would exceed the device limits: unscreened.
                let pairs = embedding.submit_pairs(None);
                (LocalExactContacts::new(mesh, &adjacency), pairs)
            }
            Self::Pairs(local, pairs) => (local, pairs),
        };
        // `None`: the pairs do not fit, and the CPU searches them.
        let pairs = embedding.search_pairs(None, Some(pairs)).await?;
        Ok(diagnose_exact_embedding(
            mesh,
            options.intersections,
            options.limits,
            &adjacency,
            pairs,
            Some(local),
        )?)
    }
}

/// `left == right`, compared in parallel blocks for large topologies.
fn triangles_equal(left: &[[u32; 3]], right: &[[u32; 3]]) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if left.len() >= 1 << 16 {
        use rayon::prelude::*;
        const BLOCK: usize = 1 << 14;
        return left.len() == right.len()
            && left
                .par_chunks(BLOCK)
                .zip(right.par_chunks(BLOCK))
                .all(|(left, right)| left == right);
    }
    left == right
}

async fn read(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
) -> Result<Vec<u8>, GpuMeshAssetError> {
    let (sender, receiver) = oneshot::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let mapping = crate::gpu_pending_map::PendingMap::new(buffer);
    read_requested(device, buffer, submission, receiver, mapping).await
}

/// Waits until a readback whose mapping was requested is mapped. `Err`:
/// the mapping failed or the device was lost.
async fn finish_read(
    device: &GpuMeshDevice,
    submission: wgpu::SubmissionIndex,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> Result<(), GpuMeshAssetError> {
    #[cfg(not(target_arch = "wasm32"))]
    device.finish_polled(submission).await?;
    #[cfg(target_arch = "wasm32")]
    let _ = (device, submission);
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("offset map callback dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))
}

/// [`read`] of `buffer` after its mapping was requested (`receiver`).
async fn read_requested(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
    pending: crate::gpu_pending_map::PendingMap,
) -> Result<Vec<u8>, GpuMeshAssetError> {
    let mapped = finish_read(device, submission, receiver).await;
    pending.settled();
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(error);
    }
    let slice = buffer.slice(..);
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?
        .to_vec();
    buffer.unmap();
    device.check_device()?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::generators::{PlaneOptions, plane};
    use crate::offset::{MeshOffsetOptions, OffsetResourceLimits, ShellPlacement, offset_mesh};
    use crate::offset_exact::index_disjoint_box_pairs;

    fn device() -> Option<GpuMeshDevice> {
        match pollster::block_on(GpuMeshDevice::request()) {
            Ok(device) => Some(device),
            Err(GpuMeshAssetError::AdapterUnavailable) => None,
            Err(error) => panic!("unexpected GPU initialization failure: {error}"),
        }
    }

    /// Runs the GPU screen on `mesh` and checks it pair by pair: the box
    /// count equals the CPU broad phase's, every uncertain pair is a
    /// candidate listed once, and every candidate the kernel certifies is an
    /// exact `None`. Returns (candidates, uncertain).
    fn check_screen(device: &GpuMeshDevice, mesh: &Mesh) -> (usize, usize) {
        assert!(screen_domain(mesh.vertices()));
        let mut embedding = device.prepare_offset_embedding(mesh).unwrap();
        embedding.upload(mesh).unwrap();
        let (box_pairs, uncertain) =
            pollster::block_on(embedding.search_screened()).unwrap().unwrap();
        let mut candidates = index_disjoint_box_pairs(mesh, usize::MAX).unwrap();
        assert_eq!(box_pairs, candidates.len());
        let adjacency = TriangleAdjacency::new(mesh);
        for index in 0..mesh.triangle_count() {
            adjacency.for_each_later_neighbor(index, |other| candidates.push([index as u32, other]));
        }
        let all: HashSet<[u32; 2]> = candidates.iter().copied().collect();
        assert_eq!(all.len(), candidates.len());
        let unsure: HashSet<[u32; 2]> = uncertain.iter().copied().collect();
        assert_eq!(unsure.len(), uncertain.len(), "an uncertain pair is listed twice");
        assert!(unsure.is_subset(&all), "an uncertain pair is not a candidate");
        let exact = ExactTriangles::new(mesh);
        for &[a, b] in &candidates {
            if !unsure.contains(&[a, b]) {
                assert_eq!(exact.test(a, b), None, "certified pair {a} {b}");
            }
        }
        (candidates.len(), uncertain.len())
    }

    /// Every candidate pair the GPU kernels certify is an exact `None`:
    /// offset fixtures (embedded and self-intersecting) and lattice soups
    /// with index- and coordinate-shared corners, coplanar and touching
    /// contacts, folds, coincident facets and degenerate triangles.
    #[test]
    fn gpu_screen_certifies_only_exact_none_pairs() {
        let Some(device) = device() else {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        };
        for (segments, rings, distance) in
            [(24, 12, 0.01f64), (64, 32, 0.01), (64, 32, -0.3), (64, 32, -0.6), (48, 24, 0.5)]
        {
            let sphere = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let mesh = offset_mesh(
                &sphere,
                OffsetOperation::Surface { distance },
                MeshOffsetOptions {
                    intersections: OffsetIntersectionPolicy::Unchecked,
                    ..Default::default()
                },
            )
            .unwrap()
            .mesh;
            let (candidates, uncertain) = check_screen(&device, &mesh);
            eprintln!("{segments}x{rings} at {distance}: {uncertain} of {candidates} uncertain");
            if distance == 0.01 {
                assert!(uncertain * 100 < candidates.max(100), "{uncertain} of {candidates}");
            }
        }
        // Lattice soups over a shared vertex pool (index-shared corners) whose
        // coordinates repeat (coordinate-shared corners).
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = move |n: u64| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d) % n
        };
        let (mut candidates, mut uncertain) = (0, 0);
        for soup in 0..60u64 {
            let side = 3 + soup % 3;
            let scale = [1.0f32, 0.125, 1024.0, 3.0e-9][soup as usize % 4];
            let vertices: Vec<[f32; 3]> = (0..18)
                .map(|_| std::array::from_fn(|_| next(side) as f32 * scale))
                .collect();
            let mut triangles = Vec::new();
            while triangles.len() < 24 {
                let t = [next(18) as u32, next(18) as u32, next(18) as u32];
                if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                    triangles.push(t);
                }
            }
            let mesh = Mesh::new(vertices, triangles).unwrap();
            let (c, u) = check_screen(&device, &mesh);
            candidates += c;
            uncertain += u;
        }
        eprintln!("lattice soups: {uncertain} of {candidates} uncertain");
        assert!(uncertain < candidates);
    }

    /// Pair lists that would exceed the device limits are never created:
    /// with a forced small cap the screen reports `None`, the GPU-checked
    /// offset takes the unscreened path (or the CPU broad phase) and still
    /// equals `apply` exactly, and the combined screen readback stays within
    /// the buffer cap.
    #[test]
    fn small_pair_cap_falls_back_to_the_unscreened_path() {
        let Some(device) = device() else {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        };
        let pair_limit = 2 * MIN_WINDOW;
        // Room for one full list and half of the other in the readback.
        let buffer_limit = SCREEN_HEADER + u64::from(pair_limit + MIN_WINDOW) * 8;
        let sheet = plane(PlaneOptions {
            x_segments: 48,
            z_segments: 40,
            ..Default::default()
        })
        .unwrap();
        let sphere = crate::primitives::deformed_sphere(1.0, 48, 24).unwrap();
        let thicken = OffsetOperation::ThickenOpenSheets {
            thickness: 0.05,
            placement: ShellPlacement::Centered,
        };
        let cases = [
            (&sheet, thicken),
            (&sphere, OffsetOperation::Surface { distance: 0.01 }),
            // Folds over: many box pairs, beyond the cap.
            (&sphere, OffsetOperation::Surface { distance: -0.6 }),
        ];
        let mut screen_fallbacks = 0;
        for (source, operation) in cases {
            let shape = offset_mesh(
                source,
                operation,
                MeshOffsetOptions {
                    intersections: OffsetIntersectionPolicy::Unchecked,
                    ..Default::default()
                },
            )
            .unwrap()
            .mesh;
            let mut embedding = device
                .prepare_offset_embedding_within(&shape, pair_limit, buffer_limit)
                .unwrap();
            embedding.upload(&shape).unwrap();
            if pollster::block_on(embedding.search_screened()).unwrap().is_none() {
                screen_fallbacks += 1;
            }
            let size = SCREEN_HEADER + u64::from(embedding.screen.windows.0 + embedding.screen.windows.1) * 8;
            assert!(size <= buffer_limit, "screen readback of {size} bytes");
            assert!(embedding.capacity <= pair_limit && embedding.screen.capacity <= pair_limit);
            for intersections in [
                OffsetIntersectionPolicy::DiagnoseExact,
                OffsetIntersectionPolicy::RejectExact,
                OffsetIntersectionPolicy::DiagnosePotential,
                OffsetIntersectionPolicy::RejectPotential,
            ] {
                for limits in [
                    OffsetResourceLimits::default(),
                    OffsetResourceLimits {
                        maximum_candidate_pair_tests: 20_000,
                        ..Default::default()
                    },
                ] {
                    let prepared = PreparedMeshOffset::new(
                        source,
                        MeshOffsetOptions {
                            intersections,
                            limits,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    let cpu = prepared.apply(operation);
                    let gpu = pollster::block_on(prepared.apply_gpu(operation, &mut embedding));
                    let label = format!("{operation:?} {intersections:?} {limits:?}");
                    match (cpu, gpu) {
                        (Ok(cpu), Ok(gpu)) => {
                            assert_eq!(gpu.report, cpu.report, "{label}");
                            assert_eq!(gpu.mesh.vertices(), cpu.mesh.vertices(), "{label}");
                        }
                        (Err(cpu), Err(GpuOffsetError::Offset(gpu))) => {
                            assert_eq!(format!("{gpu:?}"), format!("{cpu:?}"), "{label}");
                        }
                        (cpu, gpu) => panic!("{label}: CPU {cpu:?} vs GPU {gpu:?}"),
                    }
                    assert!(embedding.capacity <= pair_limit && embedding.screen.capacity <= pair_limit);
                }
            }
            device.check_device().unwrap();
        }
        assert!(screen_fallbacks > 0, "the cap never forced the unscreened path");
    }

    /// A screen submitted right behind the refit (`early_screen`) gives the
    /// result of a screen submitted when the search starts; one that is not
    /// read is waited for and dropped by the next upload or unscreened
    /// search, which then see their own positions.
    #[test]
    fn early_screen_equals_the_late_screen() {
        let Some(device) = device() else {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        };
        let sphere = crate::primitives::deformed_sphere(1.0, 64, 32).unwrap();
        let surface = |distance: f64| {
            offset_mesh(
                &sphere,
                OffsetOperation::Surface { distance },
                MeshOffsetOptions {
                    intersections: OffsetIntersectionPolicy::Unchecked,
                    ..Default::default()
                },
            )
            .unwrap()
            .mesh
        };
        let (near, far) = (surface(0.01), surface(-0.6));
        let late = |mesh: &Mesh| {
            let mut embedding = device.prepare_offset_embedding(mesh).unwrap();
            assert!(embedding.upload(mesh).unwrap());
            let (box_pairs, mut uncertain) =
                pollster::block_on(embedding.search_screened()).unwrap().unwrap();
            uncertain.sort_unstable();
            let mut pairs = pollster::block_on(embedding.search_pairs(None, None)).unwrap().unwrap();
            pairs.sort_unstable();
            (box_pairs, uncertain, pairs)
        };
        let (expected_near, expected_far) = (late(&near), late(&far));
        let mut embedding = device.prepare_offset_embedding(&near).unwrap();
        let upload = |embedding: &mut GpuPreparedOffsetEmbedding, mesh: &Mesh| {
            let inside = embedding
                .upload_positions(mesh.vertices(), mesh.triangles(), None, None, true)
                .unwrap();
            assert!(inside);
        };
        let screened = |embedding: &mut GpuPreparedOffsetEmbedding| {
            let (box_pairs, mut uncertain) =
                pollster::block_on(embedding.search_screened()).unwrap().unwrap();
            uncertain.sort_unstable();
            (box_pairs, uncertain)
        };
        for round in 0..3 {
            // Read right away.
            upload(&mut embedding, &near);
            assert_eq!(screened(&mut embedding), (expected_near.0, expected_near.1.clone()));
            // Not read: dropped by the next upload.
            upload(&mut embedding, &near);
            upload(&mut embedding, &far);
            assert_eq!(screened(&mut embedding), (expected_far.0, expected_far.1.clone()));
            // Not read: dropped by the unscreened search.
            upload(&mut embedding, &near);
            let mut pairs = pollster::block_on(embedding.search_pairs(None, None)).unwrap().unwrap();
            pairs.sort_unstable();
            assert_eq!(pairs, expected_near.2, "round {round}");
            // A late screen after that one.
            assert_eq!(screened(&mut embedding), (expected_near.0, expected_near.1.clone()));
        }
    }

    #[test]
    fn grown_capacity_stays_within_the_limit() {
        assert_eq!(grown_capacity(5, 1 << 20), Some(8));
        assert_eq!(grown_capacity(3 << 20, 4 << 20), Some(4 << 20));
        assert_eq!(grown_capacity(3 << 20, 3 << 20), Some(3 << 20));
        assert_eq!(grown_capacity((3 << 20) + 1, 3 << 20), None);
        assert_eq!(grown_capacity(u32::MAX, u32::MAX), Some(u32::MAX));
        let webgpu = wgpu::Limits::default();
        let limit = device_pair_limit(&webgpu);
        assert!(u64::from(limit) * 8 <= u64::from(webgpu.max_storage_buffer_binding_size));
        assert!(u64::from(limit) * 8 + SCREEN_HEADER <= webgpu.max_buffer_size);
    }

    #[test]
    fn node_slot_ends_bound_every_subtree() {
        use crate::bvh::PackedBvhNode;
        let node = |left_or_first: u32, right_or_count: u32| PackedBvhNode {
            min: [0.0; 3],
            left_or_first,
            max: [0.0; 3],
            right_or_count,
        };
        const LEAF: u32 = 0x8000_0000;
        // Root 0 -> (1, 2); 1 -> leaves 3 (slots 0..2) and 4 (2..5);
        // 2 -> leaf 5 (5..6) and an empty leaf 6 (at slot 6).
        let nodes = [
            node(1, 2),
            node(3, 4),
            node(5, 6),
            node(0, LEAF | 2),
            node(2, LEAF | 3),
            node(5, LEAF | 1),
            node(6, LEAF),
        ];
        assert_eq!(node_slot_ends(&nodes), [6, 5, 6, 2, 5, 6, 6]);
        // A child before its parent: nothing is skipped.
        let unordered = [node(1, 2), node(0, LEAF | 1), node(0, 1)];
        assert_eq!(node_slot_ends(&unordered), [u32::MAX; 3]);
        let out_of_range = [node(1, 7), node(0, LEAF | 1)];
        assert_eq!(node_slot_ends(&out_of_range), [u32::MAX; 2]);
    }
}
