//! Explicit resident GPU copy, subset, transform, and concatenation candidate.
//!
//! This module is deliberately not selected by an automatic backend. It keeps
//! every source vertex, supports an ordered triangle subset, and writes stable
//! source provenance beside the resident result. Compact-vertex extraction is
//! rejected until a stable scan/scatter implementation passes the same gate.

use std::mem::{ManuallyDrop, size_of};
use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use futures_channel::oneshot;
use glam::{Mat3, Mat4};
use rayon::prelude::*;
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice};
use crate::mesh_ops::{
    ConcatenationSource, MeshConcatenation, MeshElementSource, MeshOpsError, MeshOpsLimits,
    MeshSourceView, VertexIndexingPolicy, compact_source, concatenate_sources, first_invalid_id,
};
use crate::subdivision::plan::{PlanError, subdivision_plan};
use crate::subdivision::{
    MeshSubdivisionOptions, MeshSubdivisionResult, SubdivisionScheme,
    SubdivisionTriangleProvenance, SubdivisionVertexOrigin,
};
use crate::{Mesh, MeshAttributes};

const WORKGROUP_SIZE: u32 = 128;
const FLAG_NORMALS: u32 = 1;
const FLAG_TANGENTS: u32 = 2;
const FLAG_UVS: u32 = 4;
const FLAG_COLORS: u32 = 8;
const FLAG_MATERIALS: u32 = 16;
const FLAG_SELECTION: u32 = 32;
const FLAG_REFLECTION: u32 = 64;
const FLAG_REVERSE_WINDING: u32 = 128;
/// Compact vertex indexing through the copy's vertex map.
const FLAG_COMPACT: u32 = 256;
/// Source vertices per block of the compaction scan.
const COMPACT_BLOCK: usize = 1024;

/// Uniforms of `gpu_mesh_copy_compact.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompactParams {
    vertex_count: u32,
    selected_count: u32,
    vertex_blocks: u32,
    selection: u32,
    mark_span: u32,
    pad: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuReflectionWinding {
    /// Match [`crate::concatenate_mesh_instances`]: retain each source
    /// triangle's corner order while tangent handedness follows reflection.
    #[default]
    PreserveSourceOrder,
    /// Swap the final two corners for reflected instances so geometric output
    /// orientation remains aligned with transformed normal attributes.
    PreserveGeometricOrientation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMeshCopyOptions {
    pub vertex_indexing: VertexIndexingPolicy,
    pub reflection_winding: GpuReflectionWinding,
    pub limits: MeshOpsLimits,
}

impl Default for GpuMeshCopyOptions {
    fn default() -> Self {
        Self {
            vertex_indexing: VertexIndexingPolicy::Preserve,
            reflection_winding: GpuReflectionWinding::PreserveSourceOrder,
            limits: MeshOpsLimits::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum GpuTriangleSelection<'a> {
    All,
    /// Triangle IDs are retained in caller order and may repeat.
    Ids(&'a [u32]),
}

#[derive(Clone, Copy)]
pub struct GpuMeshCopyInstance<'a> {
    pub asset: &'a GpuMeshAsset,
    pub transform: Mat4,
    pub triangles: GpuTriangleSelection<'a>,
}

impl<'a> GpuMeshCopyInstance<'a> {
    pub fn all(asset: &'a GpuMeshAsset, transform: Mat4) -> Self {
        Self {
            asset,
            transform,
            triangles: GpuTriangleSelection::All,
        }
    }

    pub fn subset(asset: &'a GpuMeshAsset, transform: Mat4, triangles: &'a [u32]) -> Self {
        Self {
            asset,
            transform,
            triangles: GpuTriangleSelection::Ids(triangles),
        }
    }
}

#[derive(Debug, Error)]
pub enum GpuMeshCopyError {
    #[error(transparent)]
    Asset(#[from] GpuMeshAssetError),
    /// The CPU kernel of [`GpuMeshCopyEngine::copy_instances_host`] failed.
    #[error(transparent)]
    Host(#[from] MeshOpsError),
    #[error("resident GPU mesh copy requires at least one input")]
    EmptyInputs,
    #[error("input {input} belongs to another GPU device")]
    ForeignDevice { input: usize },
    #[error("input {input} transform is not a finite, invertible affine transform")]
    InvalidTransform { input: usize },
    #[error("input {input} has an empty triangle selection")]
    EmptySelection { input: usize },
    #[error(
        "input {input} selection entry {selection_index} refers to triangle {triangle}, but only {triangle_count} exist"
    )]
    InvalidTriangleId {
        input: usize,
        selection_index: usize,
        triangle: u32,
        triangle_count: usize,
    },
    #[error(
        "input {input} has incompatible {channel} presence (expected {expected}, found {actual})"
    )]
    IncompatibleChannelLayout {
        input: usize,
        channel: &'static str,
        expected: bool,
        actual: bool,
    },
    #[error("resident GPU mesh copy does not yet support {policy:?} vertex indexing")]
    UnsupportedVertexIndexing { policy: VertexIndexingPolicy },
    #[error("resident GPU mesh copy count overflowed for {resource}")]
    CountOverflow { resource: &'static str },
    #[error("resident GPU mesh copy {entity} count {count} exceeds u32 indexing")]
    IndexOverflow { entity: &'static str, count: usize },
    #[error("resident GPU mesh copy requires {required} {resource}, limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        required: usize,
        limit: usize,
    },
    #[error(
        "resident GPU mesh copy requires {required} bytes for {resource}, device limit {limit}"
    )]
    DeviceLimit {
        resource: &'static str,
        required: u64,
        limit: u64,
    },
    #[error("resident GPU mesh copy could not allocate {resource}")]
    Allocation { resource: &'static str },
    #[error(
        "resident GPU mesh copy produced non-finite transformed channels (status 0x{status:x})"
    )]
    NonFiniteOutput { status: u32 },
    #[error("resident GPU mesh copy execution failed: {0}")]
    Execution(String),
    #[error("resident GPU mesh copy output mesh is invalid: {0}")]
    Mesh(#[from] crate::Error),
    #[error(
        "resident GPU mesh copy {resource} provenance has {actual} entries, expected {expected}"
    )]
    InvalidProvenanceCount {
        resource: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("CPU midpoint-subdivision upload does not match the prepared {resource}")]
    InvalidSubdivisionOutput { resource: &'static str },
    #[error("GPU midpoint-subdivision output contains invalid {resource} provenance")]
    InvalidSubdivisionProvenance { resource: &'static str },
    #[error("derived mesh-copy download input {input} differs from the dispatched input")]
    DerivedInputMismatch { input: usize },
}

pub type GpuMeshCopyResult<T> = Result<T, GpuMeshCopyError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChannelLayout {
    normals: bool,
    tangents: bool,
    uvs: bool,
    colors: bool,
    materials: bool,
}

impl ChannelLayout {
    fn of(asset: &GpuMeshAsset) -> Self {
        Self {
            normals: asset.attributes().normals.is_some(),
            tangents: asset.attributes().tangents.is_some(),
            uvs: asset.attributes().tex_coords_0.is_some(),
            colors: asset.attributes().colors_0.is_some(),
            materials: asset.triangle_materials().is_some(),
        }
    }

    fn of_mesh(mesh: &Mesh) -> Self {
        Self {
            normals: mesh.attributes().normals.is_some(),
            tangents: mesh.attributes().tangents.is_some(),
            uvs: mesh.attributes().tex_coords_0.is_some(),
            colors: mesh.attributes().colors_0.is_some(),
            materials: mesh.triangle_materials().is_some(),
        }
    }

    fn flags(self) -> u32 {
        (u32::from(self.normals) * FLAG_NORMALS)
            | (u32::from(self.tangents) * FLAG_TANGENTS)
            | (u32::from(self.uvs) * FLAG_UVS)
            | (u32::from(self.colors) * FLAG_COLORS)
            | (u32::from(self.materials) * FLAG_MATERIALS)
    }

    fn check(self, input: usize, asset: &GpuMeshAsset) -> GpuMeshCopyResult<()> {
        let actual = Self::of(asset);
        for (channel, expected, actual) in [
            ("normals", self.normals, actual.normals),
            ("tangents", self.tangents, actual.tangents),
            ("texture coordinates", self.uvs, actual.uvs),
            ("colors", self.colors, actual.colors),
            ("triangle materials", self.materials, actual.materials),
        ] {
            if expected != actual {
                return Err(GpuMeshCopyError::IncompatibleChannelLayout {
                    input,
                    channel,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyParams {
    transform: [[f32; 4]; 4],
    normal_columns: [[f32; 4]; 3],
    linear_columns: [[f32; 4]; 3],
    counts_offsets: [u32; 4],
    metadata: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SubdivisionParams {
    counts: [u32; 4],
    dispatch_spans: [u32; 4],
    flags: [u32; 4],
}

pub struct GpuMeshCopyEngine {
    device: GpuMeshDevice,
    positions_pipeline: wgpu::ComputePipeline,
    frames_pipeline: wgpu::ComputePipeline,
    channels_pipeline: wgpu::ComputePipeline,
    triangles_pipeline: wgpu::ComputePipeline,
    subdivision_vertices_pipeline: wgpu::ComputePipeline,
    subdivision_frames_pipeline: wgpu::ComputePipeline,
    subdivision_channels_pipeline: wgpu::ComputePipeline,
    subdivision_triangles_pipeline: wgpu::ComputePipeline,
    /// Loop vertex, frame and channel kernels, compiled on first use.
    loop_pipelines: OnceLock<[wgpu::ComputePipeline; 4]>,
    dummy_vec4: wgpu::Buffer,
    dummy_vec2: wgpu::Buffer,
    dummy_u32: wgpu::Buffer,
    /// Output buffers of dropped resident copies (see [`BufferCache`]).
    cache: Arc<BufferCache>,
    /// Staging memory for triangle selections, reused across dispatches: a
    /// fresh staging buffer per upload costs the commit of its pages.
    #[cfg(not(target_arch = "wasm32"))]
    upload: Mutex<wgpu::util::StagingBelt>,
    /// Compact indexing: mark, count, scan and assign passes.
    compact_pipelines: [wgpu::ComputePipeline; 4],
}

/// The output buffers of dropped resident copies, kept for later copies with
/// the same buffer sizes: an allocator cache for device memory. Creating a
/// large buffer costs the commit and zero fill of fresh device pages, which
/// at Giant sizes takes longer than the copy itself; every output element of
/// a copy is written by its passes, so a recycled buffer needs neither.
/// Holds at most [`BUFFER_CACHE_BYTES`]; [`GpuMeshCopyEngine::clear_buffer_cache`]
/// releases it.
#[derive(Default)]
struct BufferCache {
    free: Mutex<CachedBuffers>,
}

#[derive(Default)]
struct CachedBuffers {
    buffers: Vec<(u64, wgpu::BufferUsages, wgpu::Buffer)>,
    bytes: u64,
}

/// The staging belt of selection uploads (1 MiB chunks; a larger selection
/// gets a chunk of its size, reused by later selections that fit).
#[cfg(not(target_arch = "wasm32"))]
fn selection_upload_belt(device: &GpuMeshDevice) -> wgpu::util::StagingBelt {
    wgpu::util::StagingBelt::new(wgpu::Device::clone(device.raw_device()), 1 << 20)
}

/// The device memory the output buffer cache of one engine may hold.
const BUFFER_CACHE_BYTES: u64 = 1 << 30;

impl BufferCache {
    /// A cached buffer of exactly `size` bytes and `usage`.
    fn take(&self, size: u64, usage: wgpu::BufferUsages) -> Option<wgpu::Buffer> {
        let mut free = self.free.lock().ok()?;
        let index = free
            .buffers
            .iter()
            .position(|(cached_size, cached_usage, _)| *cached_size == size && *cached_usage == usage)?;
        let (_, _, buffer) = free.buffers.swap_remove(index);
        free.bytes -= size;
        Some(buffer)
    }

    /// Keeps the buffers of a dropped copy while the cache has room.
    fn put(&self, buffers: impl Iterator<Item = wgpu::Buffer>) {
        let Ok(mut free) = self.free.lock() else {
            return;
        };
        for buffer in buffers {
            let size = buffer.size();
            if free.bytes + size <= BUFFER_CACHE_BYTES {
                free.bytes += size;
                free.buffers.push((size, buffer.usage(), buffer));
            }
        }
    }

    fn clear(&self) {
        if let Ok(mut free) = self.free.lock() {
            free.buffers.clear();
            free.bytes = 0;
        }
    }
}

impl GpuMeshCopyEngine {
    /// Releases the device memory of the output buffers that dropped
    /// resident copies left for reuse (at most 1 GiB per engine).
    pub fn clear_buffer_cache(&self) {
        self.cache.clear();
        #[cfg(not(target_arch = "wasm32"))]
        {
            *self.upload.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                selection_upload_belt(&self.device);
        }
    }
    pub async fn new(device: GpuMeshDevice) -> GpuMeshCopyResult<Self> {
        device.check_device()?;
        let limits = device.raw_limits();
        if limits.max_storage_buffers_per_shader_stage < 7 {
            return Err(GpuMeshCopyError::DeviceLimit {
                resource: "storage buffers per mesh-copy shader stage",
                required: 7,
                limit: u64::from(limits.max_storage_buffers_per_shader_stage),
            });
        }
        if limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
        {
            return Err(GpuMeshCopyError::DeviceLimit {
                resource: "mesh-copy workgroup size",
                required: u64::from(WORKGROUP_SIZE),
                limit: u64::from(
                    limits
                        .max_compute_workgroup_size_x
                        .min(limits.max_compute_invocations_per_workgroup),
                ),
            });
        }
        let raw = device.raw_device();
        let validation_scope = raw.push_error_scope(wgpu::ErrorFilter::Validation);
        let positions_pipeline = create_pipeline(
            raw,
            "BoolCompute resident mesh-copy positions",
            include_str!("shaders/gpu_mesh_copy_positions.wgsl"),
            "copy_positions",
        );
        let frames_pipeline = create_pipeline(
            raw,
            "BoolCompute resident mesh-copy frames",
            include_str!("shaders/gpu_mesh_copy_frames.wgsl"),
            "copy_frames",
        );
        let channels_pipeline = create_pipeline(
            raw,
            "BoolCompute resident mesh-copy channels",
            include_str!("shaders/gpu_mesh_copy_channels.wgsl"),
            "copy_channels",
        );
        let triangles_pipeline = create_pipeline(
            raw,
            "BoolCompute resident mesh-copy triangles",
            include_str!("shaders/gpu_mesh_copy_triangles.wgsl"),
            "copy_triangles",
        );
        let subdivision_vertices_pipeline = create_pipeline(
            raw,
            "BoolCompute resident midpoint-subdivision vertices",
            include_str!("shaders/gpu_midpoint_subdivision_vertices.wgsl"),
            "subdivide_vertices",
        );
        let subdivision_frames_pipeline = create_pipeline(
            raw,
            "BoolCompute resident midpoint-subdivision frames",
            include_str!("shaders/gpu_midpoint_subdivision_frames.wgsl"),
            "subdivide_frames",
        );
        let subdivision_channels_pipeline = create_pipeline(
            raw,
            "BoolCompute resident midpoint-subdivision channels",
            include_str!("shaders/gpu_midpoint_subdivision_channels.wgsl"),
            "subdivide_channels",
        );
        let subdivision_triangles_pipeline = create_pipeline(
            raw,
            "BoolCompute resident midpoint-subdivision triangles",
            include_str!("shaders/gpu_midpoint_subdivision_triangles.wgsl"),
            "subdivide_triangles",
        );
        let compact_pipelines = ["mark_vertices", "count_blocks", "scan_blocks", "assign_vertices"]
            .map(|entry_point| {
                create_pipeline(
                    raw,
                    "BoolCompute resident mesh-copy compaction",
                    include_str!("shaders/gpu_mesh_copy_compact.wgsl"),
                    entry_point,
                )
            });
        if let Some(error) = validation_scope.pop().await {
            return Err(GpuMeshCopyError::Execution(error.to_string()));
        }
        let dummy_vec4 = create_init_storage(raw, "BoolCompute mesh-copy vec4 dummy", &[0; 16]);
        let dummy_vec2 = create_init_storage(raw, "BoolCompute mesh-copy vec2 dummy", &[0; 8]);
        let dummy_u32 = create_init_storage(raw, "BoolCompute mesh-copy u32 dummy", &[0; 4]);
        #[cfg(not(target_arch = "wasm32"))]
        let upload = Mutex::new(selection_upload_belt(&device));
        Ok(Self {
            device,
            positions_pipeline,
            frames_pipeline,
            channels_pipeline,
            triangles_pipeline,
            subdivision_vertices_pipeline,
            subdivision_frames_pipeline,
            subdivision_channels_pipeline,
            subdivision_triangles_pipeline,
            loop_pipelines: OnceLock::new(),
            dummy_vec4,
            dummy_vec2,
            dummy_u32,
            cache: Arc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            upload,
            compact_pipelines,
        })
    }

    /// Dispatches stable preserve-vertex subset/transform/concatenation work.
    /// No automatic scheduler selects this candidate and no readback occurs.
    pub fn copy_instances_resident(
        &self,
        inputs: &[GpuMeshCopyInstance<'_>],
        options: GpuMeshCopyOptions,
    ) -> GpuMeshCopyResult<GpuResidentMeshCopy> {
        let plan = self.plan_copy(inputs, options)?;
        self.dispatch_copy(plan, inputs, options)
    }

    /// Validates one copy call and sizes its output.
    fn plan_copy(
        &self,
        inputs: &[GpuMeshCopyInstance<'_>],
        options: GpuMeshCopyOptions,
    ) -> GpuMeshCopyResult<CopyPlan> {
        self.device.check_device()?;
        if inputs.is_empty() {
            return Err(GpuMeshCopyError::EmptyInputs);
        }
        // Compact indexing numbers the output vertices on the GPU, so it is
        // offered for one instance (a subset), whose output starts at 0.
        if options.vertex_indexing == VertexIndexingPolicy::Compact && inputs.len() != 1 {
            return Err(GpuMeshCopyError::UnsupportedVertexIndexing {
                policy: options.vertex_indexing,
            });
        }
        check_limit("inputs", inputs.len(), options.limits.max_inputs)?;
        let layout = ChannelLayout::of(inputs[0].asset);
        let mut vertex_count = 0_usize;
        let mut triangle_count = 0_usize;
        let mut vertex_offsets = Vec::new();
        let mut triangle_offsets = Vec::new();
        vertex_offsets
            .try_reserve_exact(inputs.len() + 1)
            .map_err(|_| GpuMeshCopyError::Allocation {
                resource: "vertex offsets",
            })?;
        triangle_offsets
            .try_reserve_exact(inputs.len() + 1)
            .map_err(|_| GpuMeshCopyError::Allocation {
                resource: "triangle offsets",
            })?;
        for (input, instance) in inputs.iter().enumerate() {
            if !self.device.owns_asset(instance.asset) {
                return Err(GpuMeshCopyError::ForeignDevice { input });
            }
            layout.check(input, instance.asset)?;
            validate_transform(input, instance.transform)?;
            let selected = selection_count(input, instance)?;
            vertex_offsets.push(vertex_count);
            triangle_offsets.push(triangle_count);
            vertex_count = checked_add("vertices", vertex_count, instance.asset.vertex_count())?;
            triangle_count = checked_add("triangles", triangle_count, selected)?;
        }
        vertex_offsets.push(vertex_count);
        triangle_offsets.push(triangle_count);
        check_limit(
            "output vertices",
            vertex_count,
            options.limits.max_output_vertices,
        )?;
        check_limit(
            "output triangles",
            triangle_count,
            options.limits.max_output_triangles,
        )?;
        check_u32("output vertices", vertex_count)?;
        check_u32("output triangles", triangle_count)?;

        let output_bytes = output_byte_count(vertex_count, triangle_count, layout)?;
        check_limit(
            "resident output bytes",
            usize::try_from(output_bytes).unwrap_or(usize::MAX),
            options.limits.max_workspace_bytes,
        )?;
        Ok(CopyPlan {
            compact: options.vertex_indexing == VertexIndexingPolicy::Compact,
            layout,
            vertex_count,
            triangle_count,
            vertex_offsets,
            triangle_offsets,
            output_bytes,
        })
    }

    /// Creates the output of a planned copy and submits its passes.
    fn dispatch_copy(
        &self,
        plan: CopyPlan,
        inputs: &[GpuMeshCopyInstance<'_>],
        options: GpuMeshCopyOptions,
    ) -> GpuMeshCopyResult<GpuResidentMeshCopy> {
        let CopyPlan {
            compact,
            layout,
            vertex_count,
            triangle_count,
            vertex_offsets,
            triangle_offsets,
            output_bytes,
        } = plan;
        let output = OutputBuffers::new(
            &self.device,
            vertex_count,
            triangle_count,
            layout,
            Some(&self.cache),
        )?;
        let status = create_output_buffer(
            &self.device,
            "BoolCompute resident mesh-copy status",
            4,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        self.device.raw_queue().write_buffer(&status, 0, &[0; 4]);
        let completion = self
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident mesh-copy completion"),
                // Status, then the output vertex count of a compact copy.
                size: 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut recycled = Vec::new();
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(inputs.len() * 2)
            .map_err(|_| GpuMeshCopyError::Allocation {
                resource: "dispatch scratch table",
            })?;
        let mut identities = Vec::new();
        identities
            .try_reserve_exact(inputs.len())
            .map_err(|_| GpuMeshCopyError::Allocation {
                resource: "input identity table",
            })?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident mesh-copy dispatch"),
                });
        // Held until the submission: the belt's chunks close on it.
        #[cfg(not(target_arch = "wasm32"))]
        let mut upload = self.upload.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for (input, instance) in inputs.iter().enumerate() {
            let selected_count = triangle_offsets[input + 1] - triangle_offsets[input];
            let vertex_dispatch = dispatch_dimensions(&self.device, instance.asset.vertex_count())?;
            let triangle_dispatch = dispatch_dimensions(&self.device, selected_count)?;
            let linear = Mat3::from_mat4(instance.transform);
            let reflected = linear.determinant().is_sign_negative();
            let normal = linear.inverse().transpose();
            let mut flags = layout.flags();
            if matches!(instance.triangles, GpuTriangleSelection::Ids(_)) {
                flags |= FLAG_SELECTION;
            }
            if reflected {
                flags |= FLAG_REFLECTION;
            }
            if winding_reversed(instance.transform, options) {
                flags |= FLAG_REVERSE_WINDING;
            }
            if compact {
                flags |= FLAG_COMPACT;
            }
            identities.push(InputIdentity::of(
                instance,
                flags & FLAG_REVERSE_WINDING != 0,
            ));
            let params = CopyParams {
                transform: instance.transform.to_cols_array_2d(),
                normal_columns: padded_columns(normal),
                linear_columns: padded_columns(linear),
                counts_offsets: [
                    as_u32("source vertices", instance.asset.vertex_count())?,
                    as_u32("selected triangles", selected_count)?,
                    as_u32("vertex offset", vertex_offsets[input])?,
                    as_u32("triangle offset", triangle_offsets[input])?,
                ],
                metadata: [
                    as_u32("input ID", input)?,
                    flags,
                    vertex_dispatch.2,
                    triangle_dispatch.2,
                ],
            };
            let params_buffer =
                self.device
                    .raw_device()
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("BoolCompute resident mesh-copy parameters"),
                        contents: bytemuck::bytes_of(&params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
            // The selection goes to a recycled buffer when the cache has
            // one of its size, through the engine's staging belt (the
            // queue's staging copy on wasm32).
            let selection_buffer = match instance.triangles {
                GpuTriangleSelection::All => None,
                GpuTriangleSelection::Ids(ids) => {
                    let label = "BoolCompute resident mesh-copy selection";
                    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                    let size =
                        check_device_buffer_size(&self.device, label, bytes::<u32>(ids.len())?, true)?;
                    let buffer = match self.cache.take(size, usage) {
                        Some(buffer) => buffer,
                        None => create_output_buffer(&self.device, label, size, usage)?,
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(size) = wgpu::BufferSize::new(size_of_val(ids) as u64) {
                        upload
                            .write_buffer(&mut encoder, &buffer, 0, size)
                            .copy_from_slice(bytemuck::cast_slice(ids));
                    }
                    #[cfg(target_arch = "wasm32")]
                    if !ids.is_empty() {
                        self.device
                            .raw_queue()
                            .write_buffer(&buffer, 0, bytemuck::cast_slice(ids));
                    }
                    Some(buffer)
                }
            };
            let vertex_map = if compact {
                let (vertex_map, counts) = self.encode_compaction(
                    &mut encoder,
                    instance,
                    selection_buffer.as_ref(),
                    selected_count,
                    &mut recycled,
                    &mut scratch,
                )?;
                encoder.copy_buffer_to_buffer(&counts, 0, &completion, 4, 4);
                scratch.push(counts);
                Some(vertex_map)
            } else {
                None
            };
            self.encode_instance(
                &mut encoder,
                instance,
                &params_buffer,
                selection_buffer.as_ref(),
                vertex_map.as_ref().unwrap_or(&self.dummy_u32),
                &output,
                &status,
                vertex_dispatch,
                triangle_dispatch,
                layout,
            );
            recycled.extend(vertex_map);
            scratch.push(params_buffer);
            recycled.extend(selection_buffer);
        }
        encoder.copy_buffer_to_buffer(&status, 0, &completion, 0, 4);
        #[cfg(not(target_arch = "wasm32"))]
        upload.finish_and_recall_on_submit(&encoder);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        #[cfg(not(target_arch = "wasm32"))]
        drop(upload);
        scratch.push(status);
        Ok(GpuResidentMeshCopy {
            device: self.device.clone(),
            buffers: ManuallyDrop::new(output),
            cache: Some(Arc::clone(&self.cache)),
            compact,
            recycled,
            completion,
            submission: Some(submission),
            completion_checked: false,
            vertex_count,
            triangle_count,
            layout,
            vertex_offsets,
            triangle_offsets,
            resident_bytes: output_bytes + 8,
            identities,
            _scratch: scratch,
        })
    }

    /// Uploads the CPU reference result into the exact same resident buffer
    /// contract as [`Self::copy_instances_resident`]. This is the unbiased
    /// control lane for deciding whether GPU transform/copy work earns use.
    pub fn upload_cpu_concatenation_resident(
        &self,
        source: &MeshConcatenation,
    ) -> GpuMeshCopyResult<GpuResidentMeshCopy> {
        self.device.check_device()?;
        let mesh = &source.mesh;
        if source.maps.output_vertex_sources.len() != mesh.vertex_count() {
            return Err(GpuMeshCopyError::InvalidProvenanceCount {
                resource: "vertex",
                expected: mesh.vertex_count(),
                actual: source.maps.output_vertex_sources.len(),
            });
        }
        if source.maps.output_triangle_sources.len() != mesh.triangle_count() {
            return Err(GpuMeshCopyError::InvalidProvenanceCount {
                resource: "triangle",
                expected: mesh.triangle_count(),
                actual: source.maps.output_triangle_sources.len(),
            });
        }
        let layout = ChannelLayout {
            normals: mesh.attributes().normals.is_some(),
            tangents: mesh.attributes().tangents.is_some(),
            uvs: mesh.attributes().tex_coords_0.is_some(),
            colors: mesh.attributes().colors_0.is_some(),
            materials: mesh.triangle_materials().is_some(),
        };
        // Fresh buffers: the upload writes the channels of the CPU result.
        let buffers = OutputBuffers::new(
            &self.device,
            mesh.vertex_count(),
            mesh.triangle_count(),
            layout,
            None,
        )?;
        let positions: Vec<[f32; 4]> = mesh
            .vertices()
            .iter()
            .map(|position| [position[0], position[1], position[2], 0.0])
            .collect();
        self.device.raw_queue().write_buffer(
            &buffers.positions,
            0,
            bytemuck::cast_slice(&positions),
        );
        self.device.raw_queue().write_buffer(
            &buffers.indices,
            0,
            bytemuck::cast_slice(mesh.triangles()),
        );
        if let Some(values) = &mesh.attributes().normals {
            let packed: Vec<[f32; 4]> = values
                .iter()
                .map(|value| [value[0], value[1], value[2], 0.0])
                .collect();
            self.device.raw_queue().write_buffer(
                &buffers.normals,
                0,
                bytemuck::cast_slice(&packed),
            );
        }
        if let Some(values) = &mesh.attributes().tangents {
            self.device.raw_queue().write_buffer(
                &buffers.tangents,
                0,
                bytemuck::cast_slice(values),
            );
        }
        if let Some(values) = &mesh.attributes().tex_coords_0 {
            self.device
                .raw_queue()
                .write_buffer(&buffers.uvs, 0, bytemuck::cast_slice(values));
        }
        if let Some(values) = &mesh.attributes().colors_0 {
            self.device
                .raw_queue()
                .write_buffer(&buffers.colors, 0, bytemuck::cast_slice(values));
        }
        if let Some(values) = mesh.triangle_materials() {
            self.device.raw_queue().write_buffer(
                &buffers.materials,
                0,
                bytemuck::cast_slice(values),
            );
        }
        let vertex_sources: Vec<[u32; 2]> = source
            .maps
            .output_vertex_sources
            .iter()
            .map(|source| [source.input, source.element])
            .collect();
        let triangle_sources: Vec<[u32; 2]> = source
            .maps
            .output_triangle_sources
            .iter()
            .map(|source| [source.input, source.element])
            .collect();
        self.device.raw_queue().write_buffer(
            &buffers.vertex_provenance,
            0,
            bytemuck::cast_slice(&vertex_sources),
        );
        self.device.raw_queue().write_buffer(
            &buffers.triangle_provenance,
            0,
            bytemuck::cast_slice(&triangle_sources),
        );
        let status = create_output_buffer(
            &self.device,
            "BoolCompute CPU-reference mesh-copy status",
            4,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        self.device.raw_queue().write_buffer(&status, 0, &[0; 4]);
        let completion = self
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute CPU-reference mesh-copy completion"),
                size: 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute CPU-reference mesh-copy upload"),
                });
        encoder.copy_buffer_to_buffer(&status, 0, &completion, 0, 4);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentMeshCopy {
            device: self.device.clone(),
            buffers: ManuallyDrop::new(buffers),
            cache: Some(Arc::clone(&self.cache)),
            compact: false,
            recycled: Vec::new(),
            completion,
            submission: Some(submission),
            completion_checked: false,
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            layout,
            vertex_offsets: source.maps.vertex_offsets.clone(),
            triangle_offsets: source.maps.triangle_offsets.clone(),
            resident_bytes: output_byte_count(mesh.vertex_count(), mesh.triangle_count(), layout)?
                + 8,
            identities: Vec::new(),
            _scratch: vec![status],
        })
    }

    /// Builds immutable edge/topology metadata and reusable output storage for
    /// midpoint subdivision. Preparation performs no subdivision dispatch and
    /// is intended to be amortized across position or attribute updates.
    ///
    /// Bind groups retain the prepared asset's immutable GPU buffers. Replacing
    /// an asset's topology creates a different asset and requires a new plan.
    pub fn prepare_midpoint_subdivision(
        &self,
        asset: &GpuMeshAsset,
        limits: MeshOpsLimits,
    ) -> GpuMeshCopyResult<GpuPreparedMidpointSubdivision> {
        self.prepare_subdivision(asset, MeshSubdivisionOptions::default(), limits)
    }

    /// [`Self::prepare_midpoint_subdivision`] for any
    /// [`MeshSubdivisionOptions`]: in Loop mode every output vertex and
    /// channel uses the stencil that [`crate::subdivision::subdivide_mesh`] records,
    /// built at preparation from the asset's positions and topology
    /// (degenerate facets are geometric, so prepare again after position
    /// updates that may change them). Connectivity, materials and
    /// provenance are the midpoint plan's. Positions and linear channels
    /// match the CPU's f64 weighted sums rounded to f32 (double-f32 here);
    /// normals and tangents are normalized as on the CPU, within a few ulps.
    /// Loop errors (such as [`crate::subdivision::LoopIrregularRule::Reject`]) are the
    /// CPU's, returned here as [`GpuMeshCopyError::Mesh`].
    pub fn prepare_subdivision(
        &self,
        asset: &GpuMeshAsset,
        options: MeshSubdivisionOptions,
        limits: MeshOpsLimits,
    ) -> GpuMeshCopyResult<GpuPreparedMidpointSubdivision> {
        self.device.check_device()?;
        if !self.device.owns_asset(asset) {
            return Err(GpuMeshCopyError::ForeignDevice { input: 0 });
        }
        let triangle_count =
            asset
                .triangle_count()
                .checked_mul(4)
                .ok_or(GpuMeshCopyError::CountOverflow {
                    resource: "subdivision output triangles",
                })?;
        check_limit(
            "output triangles",
            triangle_count,
            limits.max_output_triangles,
        )?;
        check_u32("output triangles", triangle_count)?;
        check_limit(
            "output vertices",
            asset.vertex_count(),
            limits.max_output_vertices,
        )?;
        preflight_midpoint_workspace(asset, triangle_count, options.scheme, limits)?;
        // One parallel pass builds the edges and, in Loop mode, the compact
        // stencils (see `subdivision_plan`).
        let plan = subdivision_plan(asset.positions(), asset.triangles(), options).map_err(
            |error| match error {
                PlanError::Mesh(error) => GpuMeshCopyError::Mesh(error),
                PlanError::Allocation(resource) => GpuMeshCopyError::Allocation { resource },
            },
        )?;
        let (edges, triangle_edges) = (plan.edges, plan.triangle_edges);
        let vertex_count = checked_add(
            "subdivision output vertices",
            asset.vertex_count(),
            edges.len(),
        )?;
        check_limit("output vertices", vertex_count, limits.max_output_vertices)?;
        check_u32("output vertices", vertex_count)?;
        let source_vertices = as_u32("source vertices", asset.vertex_count())?;
        let source_triangles = as_u32("source triangles", asset.triangle_count())?;
        let edge_count = as_u32("source edges", edges.len())?;
        let output_vertices = as_u32("output vertices", vertex_count)?;
        let layout = ChannelLayout::of(asset);
        let output_bytes = output_byte_count(vertex_count, triangle_count, layout)?;
        let plan_bytes = bytes::<[u32; 2]>(edges.len())?
            .checked_add(bytes::<[u32; 4]>(triangle_edges.len())?)
            .and_then(|value| value.checked_add(size_of::<SubdivisionParams>() as u64 + 8))
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "midpoint-subdivision resident bytes",
            })?;
        let resident_bytes =
            output_bytes
                .checked_add(plan_bytes)
                .ok_or(GpuMeshCopyError::CountOverflow {
                    resource: "midpoint-subdivision resident bytes",
                })?;
        check_limit(
            "resident output bytes",
            usize::try_from(resident_bytes).unwrap_or(usize::MAX),
            limits.max_workspace_bytes,
        )?;

        let output =
            OutputBuffers::new(&self.device, vertex_count, triangle_count, layout, None)?;
        let edge_buffer = create_init_storage_checked(
            &self.device,
            "BoolCompute midpoint-subdivision edge plan",
            bytemuck::cast_slice(&edges),
        )?;
        let mut packed_triangle_edges = reserve_vec(
            triangle_edges.len(),
            "packed midpoint-subdivision triangle-edge plan",
        )?;
        packed_triangle_edges.extend(
            triangle_edges
                .iter()
                .map(|edge| [edge[0], edge[1], edge[2], 0]),
        );
        let triangle_edge_buffer = create_init_storage_checked(
            &self.device,
            "BoolCompute midpoint-subdivision triangle-edge plan",
            bytemuck::cast_slice(&packed_triangle_edges),
        )?;
        let vertex_dispatch = dispatch_dimensions(&self.device, vertex_count)?;
        let triangle_dispatch = dispatch_dimensions(&self.device, asset.triangle_count())?;
        let params = SubdivisionParams {
            counts: [
                source_vertices,
                source_triangles,
                edge_count,
                output_vertices,
            ],
            dispatch_spans: [vertex_dispatch.2, triangle_dispatch.2, 0, 0],
            flags: [
                layout.flags(),
                0,
                as_u32("Loop-subdivision plan", plan.edge_opposites_base)?,
                0,
            ],
        };
        let params_buffer =
            self.device
                .raw_device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("BoolCompute midpoint-subdivision parameters"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
        let status = create_output_buffer(
            &self.device,
            "BoolCompute midpoint-subdivision status",
            4,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        let completion = self
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute midpoint-subdivision completion"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let vertex_bind_group = bind_group(
            &self.device,
            &self.subdivision_vertices_pipeline,
            "BoolCompute midpoint-subdivision vertex bind group",
            &[
                params_buffer.as_entire_binding(),
                asset.position_buffer().as_entire_binding(),
                edge_buffer.as_entire_binding(),
                output.positions.as_entire_binding(),
                output.vertex_provenance.as_entire_binding(),
                status.as_entire_binding(),
            ],
        );
        let frame_bind_group = bind_group(
            &self.device,
            &self.subdivision_frames_pipeline,
            "BoolCompute midpoint-subdivision frame bind group",
            &[
                params_buffer.as_entire_binding(),
                asset
                    .normal_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                asset
                    .tangent_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                edge_buffer.as_entire_binding(),
                output.normals.as_entire_binding(),
                output.tangents.as_entire_binding(),
                status.as_entire_binding(),
            ],
        );
        let channel_bind_group = bind_group(
            &self.device,
            &self.subdivision_channels_pipeline,
            "BoolCompute midpoint-subdivision channel bind group",
            &[
                params_buffer.as_entire_binding(),
                asset
                    .tex_coords_0_attribute_buffer()
                    .unwrap_or(&self.dummy_vec2)
                    .as_entire_binding(),
                asset
                    .colors_0_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                edge_buffer.as_entire_binding(),
                output.uvs.as_entire_binding(),
                output.colors.as_entire_binding(),
            ],
        );
        let triangle_bind_group = bind_group(
            &self.device,
            &self.subdivision_triangles_pipeline,
            "BoolCompute midpoint-subdivision triangle bind group",
            &[
                params_buffer.as_entire_binding(),
                asset.triangle_buffer().as_entire_binding(),
                triangle_edge_buffer.as_entire_binding(),
                asset
                    .triangle_material_buffer()
                    .unwrap_or(&self.dummy_u32)
                    .as_entire_binding(),
                output.indices.as_entire_binding(),
                output.materials.as_entire_binding(),
                output.triangle_provenance.as_entire_binding(),
            ],
        );
        let mut prepared = GpuPreparedMidpointSubdivision {
            device: self.device.clone(),
            subdivision_vertices_pipeline: self.subdivision_vertices_pipeline.clone(),
            subdivision_frames_pipeline: self.subdivision_frames_pipeline.clone(),
            subdivision_channels_pipeline: self.subdivision_channels_pipeline.clone(),
            subdivision_triangles_pipeline: self.subdivision_triangles_pipeline.clone(),
            source_vertex_count: asset.vertex_count(),
            source_triangle_count: asset.triangle_count(),
            source_triangles: asset.triangles().to_vec(),
            source_materials: asset.triangle_materials().map(<[u32]>::to_vec),
            edges,
            triangle_edges,
            output,
            _edge_buffer: edge_buffer,
            _triangle_edge_buffer: triangle_edge_buffer,
            _params_buffer: params_buffer,
            status,
            completion,
            vertex_bind_group,
            frame_bind_group,
            frames_finish: None,
            channel_bind_group,
            triangle_bind_group,
            vertex_dispatch,
            triangle_dispatch,
            vertex_count,
            triangle_count,
            layout,
            resident_bytes,
            scheme: SubdivisionScheme::Midpoint,
            _stencil_buffers: Vec::new(),
            readback: None,
        };
        let Some(stencils) = plan.loop_stencils else {
            return Ok(prepared);
        };
        let stencil_buffer = create_init_storage_checked(
            &self.device,
            "BoolCompute Loop-subdivision stencil plan",
            bytemuck::cast_slice(&stencils),
        )?;
        drop(stencils);
        let [vertices_pipeline, frames_pipeline, channels_pipeline, finish_pipeline] =
            self.loop_pipelines();
        let vertex_bind_group = bind_group(
            &self.device,
            vertices_pipeline,
            "BoolCompute Loop-subdivision vertex bind group",
            &[
                prepared._params_buffer.as_entire_binding(),
                stencil_buffer.as_entire_binding(),
                prepared._edge_buffer.as_entire_binding(),
                asset.position_buffer().as_entire_binding(),
                prepared.output.positions.as_entire_binding(),
                prepared.output.vertex_provenance.as_entire_binding(),
                prepared.status.as_entire_binding(),
            ],
        );
        let frame_bind_group = bind_group(
            &self.device,
            frames_pipeline,
            "BoolCompute Loop-subdivision frame bind group",
            &[
                prepared._params_buffer.as_entire_binding(),
                stencil_buffer.as_entire_binding(),
                prepared._edge_buffer.as_entire_binding(),
                asset
                    .normal_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                asset
                    .tangent_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                prepared.output.normals.as_entire_binding(),
                prepared.output.tangents.as_entire_binding(),
                prepared.status.as_entire_binding(),
            ],
        );
        let finish_bind_group = bind_group(
            &self.device,
            finish_pipeline,
            "BoolCompute Loop-subdivision frame normalization bind group",
            &[
                prepared._params_buffer.as_entire_binding(),
                stencil_buffer.as_entire_binding(),
                prepared._edge_buffer.as_entire_binding(),
                asset
                    .normal_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                asset
                    .tangent_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                prepared.output.normals.as_entire_binding(),
                prepared.output.tangents.as_entire_binding(),
                prepared.status.as_entire_binding(),
            ],
        );
        let channel_bind_group = bind_group(
            &self.device,
            channels_pipeline,
            "BoolCompute Loop-subdivision channel bind group",
            &[
                prepared._params_buffer.as_entire_binding(),
                stencil_buffer.as_entire_binding(),
                prepared._edge_buffer.as_entire_binding(),
                asset
                    .tex_coords_0_attribute_buffer()
                    .unwrap_or(&self.dummy_vec2)
                    .as_entire_binding(),
                asset
                    .colors_0_attribute_buffer()
                    .unwrap_or(&self.dummy_vec4)
                    .as_entire_binding(),
                prepared.output.uvs.as_entire_binding(),
                prepared.output.colors.as_entire_binding(),
            ],
        );
        prepared.resident_bytes = prepared
            .resident_bytes
            .checked_add(stencil_buffer.size())
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "Loop-subdivision resident bytes",
            })?;
        prepared.subdivision_vertices_pipeline = vertices_pipeline.clone();
        prepared.subdivision_frames_pipeline = frames_pipeline.clone();
        prepared.subdivision_channels_pipeline = channels_pipeline.clone();
        prepared.vertex_bind_group = vertex_bind_group;
        prepared.frame_bind_group = frame_bind_group;
        prepared.frames_finish = Some((finish_pipeline.clone(), finish_bind_group));
        prepared.channel_bind_group = channel_bind_group;
        prepared.scheme = SubdivisionScheme::Loop;
        prepared._stencil_buffers = vec![stencil_buffer];
        Ok(prepared)
    }

    fn loop_pipelines(&self) -> &[wgpu::ComputePipeline; 4] {
        self.loop_pipelines.get_or_init(|| {
            let raw = self.device.raw_device();
            // Software binary64 for the lanes the certificate leaves open.
            let softf64 = include_str!("shaders/gpu_softf64.wgsl");
            let common = include_str!("shaders/gpu_loop_subdivision_common.wgsl");
            [
                (
                    "BoolCompute resident Loop-subdivision vertices",
                    include_str!("shaders/gpu_loop_subdivision_vertices.wgsl"),
                    "loop_vertices",
                ),
                (
                    "BoolCompute resident Loop-subdivision frames",
                    include_str!("shaders/gpu_loop_subdivision_frames.wgsl"),
                    "loop_frames",
                ),
                (
                    "BoolCompute resident Loop-subdivision channels",
                    include_str!("shaders/gpu_loop_subdivision_channels.wgsl"),
                    "loop_channels",
                ),
                (
                    "BoolCompute resident Loop-subdivision frame normalization",
                    include_str!("shaders/gpu_loop_subdivision_frames.wgsl"),
                    "loop_frames_finish",
                ),
            ]
            .map(|(label, kernel, entry)| {
                create_pipeline(raw, label, &format!("{softf64}\n{common}{kernel}"), entry)
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// Encodes the compaction of one subset instance: marks the vertices
    /// of the selected triangles, numbers them in ascending source order
    /// and returns the vertex map (output index or UNMAPPED per source
    /// vertex) and the 4-byte output vertex count.
    fn encode_compaction(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        instance: &GpuMeshCopyInstance<'_>,
        selection: Option<&wgpu::Buffer>,
        selected_count: usize,
        recycled: &mut Vec<wgpu::Buffer>,
        scratch: &mut Vec<wgpu::Buffer>,
    ) -> GpuMeshCopyResult<(wgpu::Buffer, wgpu::Buffer)> {
        let vertex_count = instance.asset.vertex_count();
        let blocks = vertex_count.div_ceil(COMPACT_BLOCK).max(1);
        let mark_dispatch = dispatch_dimensions(&self.device, selected_count)?;
        let params = CompactParams {
            vertex_count: as_u32("source vertices", vertex_count)?,
            selected_count: as_u32("selected triangles", selected_count)?,
            vertex_blocks: as_u32("compaction blocks", blocks)?,
            selection: u32::from(selection.is_some()),
            mark_span: mark_dispatch.2,
            pad: [0; 3],
        };
        let params = self
            .device
            .raw_device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute mesh-copy compaction parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let map_bytes = bytes::<u32>(vertex_count)?;
        let cached = |label: &'static str, size: u64, usage: wgpu::BufferUsages| {
            let size = check_device_buffer_size(&self.device, label, size, true)?;
            match self.cache.take(size, usage) {
                Some(buffer) => Ok(buffer),
                None => create_output_buffer(&self.device, label, size, usage),
            }
        };
        let marks = cached(
            "BoolCompute mesh-copy compaction marks",
            map_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let block_offsets = cached(
            "BoolCompute mesh-copy compaction blocks",
            bytes::<u32>(blocks)?,
            wgpu::BufferUsages::STORAGE,
        )?;
        let vertex_map = cached(
            "BoolCompute mesh-copy vertex map",
            map_bytes,
            wgpu::BufferUsages::STORAGE,
        )?;
        let counts = create_output_buffer(
            &self.device,
            "BoolCompute mesh-copy compaction count",
            4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        encoder.clear_buffer(&marks, 0, None);
        let [mark, count, scan, assign] = &self.compact_pipelines;
        let groups = |pipeline: &wgpu::ComputePipeline,
                      bindings: &[(u32, wgpu::BindingResource<'_>)]| {
            let entries: Vec<_> = bindings
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect();
            self.device
                .raw_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute mesh-copy compaction bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
        };
        let block_dispatch = block_dimensions(&self.device, blocks)?;
        let mark_group = groups(
            mark,
            &[
                (0, params.as_entire_binding()),
                (1, instance.asset.triangle_buffer().as_entire_binding()),
                (2, selection.unwrap_or(&self.dummy_u32).as_entire_binding()),
                (3, marks.as_entire_binding()),
            ],
        );
        dispatch(encoder, mark, &mark_group, mark_dispatch);
        let count_group = groups(
            count,
            &[
                (0, params.as_entire_binding()),
                (3, marks.as_entire_binding()),
                (4, block_offsets.as_entire_binding()),
            ],
        );
        dispatch(encoder, count, &count_group, block_dispatch);
        let scan_group = groups(
            scan,
            &[
                (0, params.as_entire_binding()),
                (4, block_offsets.as_entire_binding()),
                (6, counts.as_entire_binding()),
            ],
        );
        dispatch(encoder, scan, &scan_group, (1, 1, 0));
        let assign_group = groups(
            assign,
            &[
                (0, params.as_entire_binding()),
                (3, marks.as_entire_binding()),
                (4, block_offsets.as_entire_binding()),
                (5, vertex_map.as_entire_binding()),
            ],
        );
        dispatch(encoder, assign, &assign_group, block_dispatch);
        scratch.push(params);
        recycled.push(marks);
        recycled.push(block_offsets);
        Ok((vertex_map, counts))
    }

    fn encode_instance(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        instance: &GpuMeshCopyInstance<'_>,
        params: &wgpu::Buffer,
        selection: Option<&wgpu::Buffer>,
        vertex_map: &wgpu::Buffer,
        output: &OutputBuffers,
        status: &wgpu::Buffer,
        vertex_dispatch: (u32, u32, u32),
        triangle_dispatch: (u32, u32, u32),
        layout: ChannelLayout,
    ) {
        let positions = bind_group(
            &self.device,
            &self.positions_pipeline,
            "BoolCompute mesh-copy positions bind group",
            &[
                params.as_entire_binding(),
                instance.asset.position_buffer().as_entire_binding(),
                output.positions.as_entire_binding(),
                output.vertex_provenance.as_entire_binding(),
                status.as_entire_binding(),
                vertex_map.as_entire_binding(),
            ],
        );
        dispatch(
            encoder,
            &self.positions_pipeline,
            &positions,
            vertex_dispatch,
        );
        if layout.normals || layout.tangents {
            let frames = bind_group(
                &self.device,
                &self.frames_pipeline,
                "BoolCompute mesh-copy frames bind group",
                &[
                    params.as_entire_binding(),
                    instance
                        .asset
                        .normal_attribute_buffer()
                        .unwrap_or(&self.dummy_vec4)
                        .as_entire_binding(),
                    instance
                        .asset
                        .tangent_attribute_buffer()
                        .unwrap_or(&self.dummy_vec4)
                        .as_entire_binding(),
                    output.normals.as_entire_binding(),
                    output.tangents.as_entire_binding(),
                    status.as_entire_binding(),
                    vertex_map.as_entire_binding(),
                ],
            );
            dispatch(encoder, &self.frames_pipeline, &frames, vertex_dispatch);
        }
        if layout.uvs || layout.colors {
            let channels = bind_group(
                &self.device,
                &self.channels_pipeline,
                "BoolCompute mesh-copy channels bind group",
                &[
                    params.as_entire_binding(),
                    instance
                        .asset
                        .tex_coords_0_attribute_buffer()
                        .unwrap_or(&self.dummy_vec2)
                        .as_entire_binding(),
                    instance
                        .asset
                        .colors_0_attribute_buffer()
                        .unwrap_or(&self.dummy_vec4)
                        .as_entire_binding(),
                    output.uvs.as_entire_binding(),
                    output.colors.as_entire_binding(),
                    vertex_map.as_entire_binding(),
                ],
            );
            dispatch(encoder, &self.channels_pipeline, &channels, vertex_dispatch);
        }
        let triangles = bind_group(
            &self.device,
            &self.triangles_pipeline,
            "BoolCompute mesh-copy triangles bind group",
            &[
                params.as_entire_binding(),
                instance.asset.triangle_buffer().as_entire_binding(),
                instance
                    .asset
                    .triangle_material_buffer()
                    .unwrap_or(&self.dummy_u32)
                    .as_entire_binding(),
                selection.unwrap_or(&self.dummy_u32).as_entire_binding(),
                output.indices.as_entire_binding(),
                output.materials.as_entire_binding(),
                output.triangle_provenance.as_entire_binding(),
                vertex_map.as_entire_binding(),
            ],
        );
        dispatch(
            encoder,
            &self.triangles_pipeline,
            &triangles,
            triangle_dispatch,
        );
    }
}

struct OutputBuffers {
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
    normals: wgpu::Buffer,
    tangents: wgpu::Buffer,
    uvs: wgpu::Buffer,
    colors: wgpu::Buffer,
    materials: wgpu::Buffer,
    vertex_provenance: wgpu::Buffer,
    triangle_provenance: wgpu::Buffer,
}

impl Drop for GpuResidentMeshCopy {
    fn drop(&mut self) {
        // SAFETY: `buffers` is taken exactly once, here, and not used after.
        let buffers = unsafe { ManuallyDrop::take(&mut self.buffers) };
        if let Some(cache) = &self.cache {
            cache.put(buffers.into_array().into_iter().chain(self.recycled.drain(..)));
        }
    }
}

impl OutputBuffers {
    fn into_array(self) -> [wgpu::Buffer; 9] {
        [
            self.positions,
            self.indices,
            self.normals,
            self.tangents,
            self.uvs,
            self.colors,
            self.materials,
            self.vertex_provenance,
            self.triangle_provenance,
        ]
    }

    fn new(
        device: &GpuMeshDevice,
        vertices: usize,
        triangles: usize,
        layout: ChannelLayout,
        cache: Option<&BufferCache>,
    ) -> GpuMeshCopyResult<Self> {
        let create_output_buffer = |device: &GpuMeshDevice,
                                    label: &'static str,
                                    requested: u64,
                                    usage: wgpu::BufferUsages|
         -> GpuMeshCopyResult<wgpu::Buffer> {
            let size = check_device_buffer_size(
                device,
                label,
                requested,
                usage.contains(wgpu::BufferUsages::STORAGE),
            )?;
            match cache.and_then(|cache| cache.take(size, usage)) {
                Some(buffer) => Ok(buffer),
                None => create_output_buffer(device, label, requested, usage),
            }
        };
        let vertex_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        Ok(Self {
            positions: create_output_buffer(
                device,
                "BoolCompute mesh-copy positions",
                bytes::<[f32; 4]>(vertices)?,
                vertex_usage,
            )?,
            indices: create_output_buffer(
                device,
                "BoolCompute mesh-copy indices",
                bytes::<[u32; 3]>(triangles)?,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDEX
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )?,
            normals: create_output_buffer(
                device,
                "BoolCompute mesh-copy normals",
                optional_bytes::<[f32; 4]>(layout.normals, vertices)?,
                vertex_usage,
            )?,
            tangents: create_output_buffer(
                device,
                "BoolCompute mesh-copy tangents",
                optional_bytes::<[f32; 4]>(layout.tangents, vertices)?,
                vertex_usage,
            )?,
            uvs: create_output_buffer(
                device,
                "BoolCompute mesh-copy texture coordinates",
                optional_bytes::<[f32; 2]>(layout.uvs, vertices)?,
                vertex_usage,
            )?,
            colors: create_output_buffer(
                device,
                "BoolCompute mesh-copy colors",
                optional_bytes::<[f32; 4]>(layout.colors, vertices)?,
                vertex_usage,
            )?,
            materials: create_output_buffer(
                device,
                "BoolCompute mesh-copy materials",
                optional_bytes::<u32>(layout.materials, triangles)?,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )?,
            vertex_provenance: create_output_buffer(
                device,
                "BoolCompute mesh-copy vertex provenance",
                bytes::<[u32; 2]>(vertices)?,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )?,
            triangle_provenance: create_output_buffer(
                device,
                "BoolCompute mesh-copy triangle provenance",
                bytes::<[u32; 2]>(triangles)?,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )?,
        })
    }
}

pub struct GpuResidentMeshCopy {
    device: GpuMeshDevice,
    /// Returned to `cache` on drop.
    buffers: ManuallyDrop<OutputBuffers>,
    cache: Option<Arc<BufferCache>>,
    /// Compact vertex indexing: `vertex_count` is the capacity until
    /// [`Self::wait`] reads the output count.
    compact: bool,
    /// Compaction buffers, returned to `cache` on drop.
    recycled: Vec<wgpu::Buffer>,
    completion: wgpu::Buffer,
    submission: Option<wgpu::SubmissionIndex>,
    completion_checked: bool,
    vertex_count: usize,
    triangle_count: usize,
    layout: ChannelLayout,
    vertex_offsets: Vec<usize>,
    triangle_offsets: Vec<usize>,
    resident_bytes: u64,
    /// One entry per dispatched input; empty for CPU-reference uploads.
    identities: Vec<InputIdentity>,
    _scratch: Vec<wgpu::Buffer>,
}

/// What [`GpuResidentMeshCopy::download_derived`] needs to recognize the
/// dispatched inputs: the asset's host topology allocation and counts, the
/// caller's selection slice, and whether the kernel reversed the winding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InputIdentity {
    triangles: usize,
    vertex_count: usize,
    triangle_count: usize,
    selection: Option<(usize, usize)>,
    reversed: bool,
}

impl InputIdentity {
    fn of(instance: &GpuMeshCopyInstance<'_>, reversed: bool) -> Self {
        Self {
            triangles: instance.asset.triangles().as_ptr() as usize,
            vertex_count: instance.asset.vertex_count(),
            triangle_count: instance.asset.triangle_count(),
            selection: match instance.triangles {
                GpuTriangleSelection::All => None,
                GpuTriangleSelection::Ids(ids) => Some((ids.as_ptr() as usize, ids.len())),
            },
            reversed,
        }
    }
}

impl GpuResidentMeshCopy {
    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.positions
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.indices
    }

    pub fn normal_buffer(&self) -> Option<&wgpu::Buffer> {
        self.layout.normals.then_some(&self.buffers.normals)
    }

    pub fn tangent_buffer(&self) -> Option<&wgpu::Buffer> {
        self.layout.tangents.then_some(&self.buffers.tangents)
    }

    pub fn tex_coord_0_buffer(&self) -> Option<&wgpu::Buffer> {
        self.layout.uvs.then_some(&self.buffers.uvs)
    }

    pub fn color_0_buffer(&self) -> Option<&wgpu::Buffer> {
        self.layout.colors.then_some(&self.buffers.colors)
    }

    pub fn triangle_material_buffer(&self) -> Option<&wgpu::Buffer> {
        self.layout.materials.then_some(&self.buffers.materials)
    }

    pub fn vertex_provenance_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.vertex_provenance
    }

    pub fn triangle_provenance_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.triangle_provenance
    }

    pub async fn wait(&mut self) -> GpuMeshCopyResult<()> {
        if self.completion_checked {
            return Ok(());
        }
        let slice = self.completion.slice(..8);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&self.completion);
        let mapped = finish_submission(&self.device, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshCopyError::Execution(error.to_string()))?;
        let status = u32::from_ne_bytes(mapped[..4].try_into().expect("four-byte status"));
        let output_vertices = u32::from_ne_bytes(mapped[4..8].try_into().expect("four-byte count"));
        drop(mapped);
        self.completion.unmap();
        if status != 0 {
            return Err(GpuMeshCopyError::NonFiniteOutput { status });
        }
        if self.compact {
            // The capacity was the source vertex count; at most that many
            // vertices can be referenced.
            let output_vertices = output_vertices as usize;
            if output_vertices > self.vertex_count {
                return Err(GpuMeshCopyError::Execution(
                    "compaction counted more vertices than the source has".into(),
                ));
            }
            self.vertex_count = output_vertices;
            self.vertex_offsets = vec![0, output_vertices];
        }
        self.completion_checked = true;
        Ok(())
    }

    /// The host result of a planned copy from the CPU kernel, over the
    /// assets' host arrays.
    fn host_result(
        inputs: &[GpuMeshCopyInstance<'_>],
        options: GpuMeshCopyOptions,
    ) -> GpuMeshCopyResult<GpuDownloadedMeshCopy> {
        let mut sources = Vec::new();
        sources
            .try_reserve_exact(inputs.len())
            .map_err(|_| GpuMeshCopyError::Allocation {
                resource: "host copy sources",
            })?;
        sources.extend(inputs.iter().map(|instance| ConcatenationSource {
            view: MeshSourceView {
                vertices: instance.asset.positions(),
                triangles: instance.asset.triangles(),
                attributes: instance.asset.attributes(),
                triangle_materials: instance.asset.triangle_materials(),
            },
            transform: instance.transform,
            copied: instance.transform == Mat4::IDENTITY,
            triangle_ids: match instance.triangles {
                GpuTriangleSelection::All => None,
                GpuTriangleSelection::Ids(ids) => Some(ids),
            },
            // The winding the dispatch gives this instance.
            reversed: winding_reversed(instance.transform, options),
        }));
        let MeshConcatenation { mesh, maps } =
            if options.vertex_indexing == VertexIndexingPolicy::Compact {
                compact_source(&sources[0], options.limits)?
            } else {
                concatenate_sources(&sources, options.limits)?
            };
        Ok(GpuDownloadedMeshCopy {
            mesh,
            maps: GpuMeshCopyMaps {
                vertex_offsets: maps.vertex_offsets,
                triangle_offsets: maps.triangle_offsets,
                output_vertex_sources: maps.output_vertex_sources,
                output_triangle_sources: maps.output_triangle_sources,
            },
        })
    }

    pub async fn download(mut self) -> GpuMeshCopyResult<GpuDownloadedMeshCopy> {
        self.wait().await?;
        let layout =
            ReadbackLayout::new(self.vertex_count, self.triangle_count, self.layout, false)?;
        let readback_size = check_device_buffer_size(
            &self.device,
            "BoolCompute explicit resident mesh-copy readback",
            layout.total,
            false,
        )?;
        let readback = self
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute explicit resident mesh-copy readback"),
                size: readback_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident mesh-copy readback"),
                });
        layout.encode_copies(&mut encoder, &self.buffers, &readback);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let slice = readback.slice(..layout.total);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&readback);
        let mapped = finish_submission(&self.device, Some(submission), receiver).await;
        pending.settled();
        mapped?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshCopyError::Execution(error.to_string()))?;
        let result = layout.decode(
            &mapped,
            self.vertex_offsets.clone(),
            self.triangle_offsets.clone(),
            None,
        )?;
        drop(mapped);
        readback.unmap();
        Ok(result)
    }
}

impl GpuResidentMeshCopy {
    /// [`Self::download`] that reads back only the transformed vertex
    /// channels (positions, normals, tangents, UVs, colors) and derives the
    /// indices, materials and both provenance maps on the host from
    /// `inputs`, exactly as the triangle kernel writes them. `inputs` must be
    /// the slice passed to [`GpuMeshCopyEngine::copy_instances_resident`]
    /// (same assets and selection slices); a different input is rejected.
    /// This moves 8 bytes per vertex and 24 per triangle less over PCIe.
    pub async fn download_derived(
        mut self,
        inputs: &[GpuMeshCopyInstance<'_>],
    ) -> GpuMeshCopyResult<GpuDownloadedMeshCopy> {
        if self.compact {
            // The host cannot derive the compact topology without the
            // GPU's vertex map: read every array back.
            return self.download().await;
        }
        if inputs.len() != self.identities.len() {
            return Err(GpuMeshCopyError::DerivedInputMismatch {
                input: inputs.len().min(self.identities.len()),
            });
        }
        for (input, (instance, identity)) in inputs.iter().zip(&self.identities).enumerate() {
            if InputIdentity::of(instance, identity.reversed) != *identity
                || !self.device.owns_asset(instance.asset)
            {
                return Err(GpuMeshCopyError::DerivedInputMismatch { input });
            }
        }
        self.wait().await?;
        let layout = ReadbackLayout::new(self.vertex_count, self.triangle_count, self.layout, true)?;
        let readback_size = check_device_buffer_size(
            &self.device,
            "BoolCompute derived resident mesh-copy readback",
            layout.total,
            false,
        )?;
        let readback = self
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute derived resident mesh-copy readback"),
                size: readback_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute derived resident mesh-copy readback"),
                });
        layout.encode_copies(&mut encoder, &self.buffers, &readback);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let slice = readback.slice(..layout.total);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        // Derive the topology while the copy is in flight.
        let derived = self.derive_topology(inputs)?;
        let (vertex_sources, triangle_sources) = self.derive_sources(inputs)?;
        let pending = crate::gpu_pending_map::PendingMap::new(&readback);
        let mapped = finish_submission(&self.device, Some(submission), receiver).await;
        pending.settled();
        mapped?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshCopyError::Execution(error.to_string()))?;
        let mut result = layout.decode(
            &mapped,
            self.vertex_offsets.clone(),
            self.triangle_offsets.clone(),
            Some(derived),
        )?;
        drop(mapped);
        readback.unmap();
        result.maps.output_vertex_sources = vertex_sources;
        result.maps.output_triangle_sources = triangle_sources;
        Ok(result)
    }

    fn derive_topology(
        &self,
        inputs: &[GpuMeshCopyInstance<'_>],
    ) -> GpuMeshCopyResult<DerivedTopology> {
        let mut triangles = reserve_vec(self.triangle_count, "derived copy triangles")?;
        let mut materials = self
            .layout
            .materials
            .then(|| reserve_vec(self.triangle_count, "derived copy materials"))
            .transpose()?;
        for (input, (instance, identity)) in inputs.iter().zip(&self.identities).enumerate() {
            let offset = self.vertex_offsets[input] as u32;
            let source = instance.asset.triangles();
            let reversed = identity.reversed;
            let map = move |triangle: &[u32; 3]| {
                let [a, b, c] = triangle.map(|index| index + offset);
                if reversed { [a, c, b] } else { [a, b, c] }
            };
            match instance.triangles {
                GpuTriangleSelection::All => extend_mapped(&mut triangles, source, map),
                GpuTriangleSelection::Ids(ids) => {
                    extend_mapped(&mut triangles, ids, |&id| map(&source[id as usize]))
                }
            }
            if let Some(materials) = materials.as_mut() {
                let source = instance.asset.triangle_materials().ok_or(
                    GpuMeshCopyError::DerivedInputMismatch { input },
                )?;
                match instance.triangles {
                    GpuTriangleSelection::All => extend_mapped(materials, source, |&m| m),
                    GpuTriangleSelection::Ids(ids) => {
                        extend_mapped(materials, ids, |&id| source[id as usize])
                    }
                }
            }
        }
        Ok(DerivedTopology {
            triangles,
            materials,
        })
    }

    #[allow(clippy::type_complexity)]
    fn derive_sources(
        &self,
        inputs: &[GpuMeshCopyInstance<'_>],
    ) -> GpuMeshCopyResult<(Vec<MeshElementSource>, Vec<MeshElementSource>)> {
        let mut vertices = reserve_vec(self.vertex_count, "derived vertex provenance")?;
        let mut triangles = reserve_vec(self.triangle_count, "derived triangle provenance")?;
        for (input, instance) in inputs.iter().enumerate() {
            let input = input as u32;
            extend_indexed(&mut vertices, 0..instance.asset.vertex_count(), |element| {
                MeshElementSource {
                    input,
                    element: element as u32,
                }
            });
            match instance.triangles {
                GpuTriangleSelection::All => extend_indexed(
                    &mut triangles,
                    0..instance.asset.triangle_count(),
                    |element| MeshElementSource {
                        input,
                        element: element as u32,
                    },
                ),
                GpuTriangleSelection::Ids(ids) => {
                    extend_mapped(&mut triangles, ids, |&element| MeshElementSource {
                        input,
                        element,
                    })
                }
            }
        }
        Ok((vertices, triangles))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuMeshCopyMaps {
    pub vertex_offsets: Vec<usize>,
    pub triangle_offsets: Vec<usize>,
    pub output_vertex_sources: Vec<MeshElementSource>,
    pub output_triangle_sources: Vec<MeshElementSource>,
}

#[derive(Clone, Debug)]
pub struct GpuDownloadedMeshCopy {
    pub mesh: Mesh,
    pub maps: GpuMeshCopyMaps,
}

/// The validated shape of one copy call.
struct CopyPlan {
    /// Compact vertex indexing; `vertex_count` is then the capacity.
    compact: bool,
    layout: ChannelLayout,
    vertex_count: usize,
    triangle_count: usize,
    vertex_offsets: Vec<usize>,
    triangle_offsets: Vec<usize>,
    output_bytes: u64,
}

/// Whether the copy of an instance reverses its triangle winding: a
/// reflection under [`GpuReflectionWinding::PreserveGeometricOrientation`].
fn winding_reversed(transform: Mat4, options: GpuMeshCopyOptions) -> bool {
    Mat3::from_mat4(transform).determinant().is_sign_negative()
        && options.reflection_winding == GpuReflectionWinding::PreserveGeometricOrientation
}

/// The host result and the resident copy of one mesh operation
/// ([`GpuMeshCopyEngine::copy_instances_host`]).
pub struct GpuHostMeshCopy {
    /// The CPU functions' result, bit for bit.
    pub host: GpuDownloadedMeshCopy,
    /// The same operation on the GPU, complete and checked.
    pub resident: GpuResidentMeshCopy,
}

impl GpuMeshCopyEngine {
    /// [`Self::copy_instances_resident`] together with its result in host
    /// memory: the GPU -> CPU emit of a copy, subset or concatenation.
    ///
    /// The output of these operations is as large as their work, and host
    /// memory is faster than the host link, so the host result is not read
    /// back: the CPU kernel computes it from the assets' host arrays while
    /// the GPU builds the resident copy, and the call returns when both are
    /// complete. After validation the dispatch (output buffers, uploads,
    /// submission) runs on a pool thread while the calling thread runs the
    /// kernel, in sequence on wasm32. The host mesh and maps equal the CPU
    /// functions' bit for bit:
    /// [`crate::concatenate_mesh_instances`] for transformed instances (with
    /// the selection, in caller order, and the winding of the options), and
    /// block copies of the source channels for identity instances, as
    /// [`crate::extract_mesh_triangles`] with the vertex indexing of the
    /// options (preserved, or compact for one instance). The
    /// resident copy holds the same topology, UVs, colours and materials and
    /// the GPU's own transform arithmetic (see `download`).
    ///
    /// A value the GPU reports as not finite is its error; otherwise an error
    /// of the CPU kernel is returned as [`GpuMeshCopyError::Host`].
    pub async fn copy_instances_host(
        &self,
        inputs: &[GpuMeshCopyInstance<'_>],
        options: GpuMeshCopyOptions,
    ) -> GpuMeshCopyResult<GpuHostMeshCopy> {
        let plan = self.plan_copy(inputs, options)?;
        // The dispatch goes to a pool thread while the calling thread runs
        // the host kernel in place (a join from outside the pool would hand
        // both halves to pool threads and block the caller).
        #[cfg(not(target_arch = "wasm32"))]
        let (resident, host) = {
            let mut resident = None;
            let host = rayon::in_place_scope(|scope| {
                scope.spawn(|_| resident = Some(self.dispatch_copy(plan, inputs, options)));
                GpuResidentMeshCopy::host_result(inputs, options)
            });
            (resident, host)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut resident = resident.expect("the scope ran the dispatch")?;
        // wasm32 has no thread pool: the host kernel runs after the dispatch
        // is submitted, while the GPU executes it.
        #[cfg(target_arch = "wasm32")]
        let mut resident = self.dispatch_copy(plan, inputs, options)?;
        #[cfg(target_arch = "wasm32")]
        let host = GpuResidentMeshCopy::host_result(inputs, options);
        resident.wait().await?;
        Ok(GpuHostMeshCopy {
            host: host?,
            resident,
        })
    }
}

/// Immutable first-occurrence edge plan and reusable destination for one
/// prepared asset's midpoint subdivision. Both manifold and arbitrary
/// non-manifold indexed triangle soups retain every source edge occurrence;
/// one output midpoint is shared by every occurrence of the same index pair.
pub struct GpuPreparedMidpointSubdivision {
    device: GpuMeshDevice,
    subdivision_vertices_pipeline: wgpu::ComputePipeline,
    subdivision_frames_pipeline: wgpu::ComputePipeline,
    subdivision_channels_pipeline: wgpu::ComputePipeline,
    subdivision_triangles_pipeline: wgpu::ComputePipeline,
    source_vertex_count: usize,
    source_triangle_count: usize,
    source_triangles: Vec<[u32; 3]>,
    source_materials: Option<Vec<u32>>,
    edges: Vec<[u32; 2]>,
    triangle_edges: Vec<[u32; 3]>,
    output: OutputBuffers,
    _edge_buffer: wgpu::Buffer,
    _triangle_edge_buffer: wgpu::Buffer,
    _params_buffer: wgpu::Buffer,
    status: wgpu::Buffer,
    completion: wgpu::Buffer,
    vertex_bind_group: wgpu::BindGroup,
    frame_bind_group: wgpu::BindGroup,
    /// Loop: the second frames pass (normalization and copies), a kernel
    /// of its own (`gpu_loop_subdivision_frames.wgsl`).
    frames_finish: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
    channel_bind_group: wgpu::BindGroup,
    triangle_bind_group: wgpu::BindGroup,
    vertex_dispatch: (u32, u32, u32),
    triangle_dispatch: (u32, u32, u32),
    vertex_count: usize,
    triangle_count: usize,
    layout: ChannelLayout,
    resident_bytes: u64,
    scheme: SubdivisionScheme,
    _stencil_buffers: Vec<wgpu::Buffer>,
    readback: Option<wgpu::Buffer>,
}

struct DerivedTopology {
    triangles: Vec<[u32; 3]>,
    materials: Option<Vec<u32>>,
}

impl GpuPreparedMidpointSubdivision {
    /// The output triangles and materials, exactly as the triangle kernel
    /// (and `subdivide_mesh`) write them.
    fn derived_topology(&self) -> GpuMeshCopyResult<DerivedTopology> {
        debug_assert_eq!(self.source_triangles.len(), self.source_triangle_count);
        let base = self.source_vertex_count as u32;
        // Plain slices: the plan itself holds GPU handles that are not Sync
        // on wasm.
        let (source_triangles, triangle_edges) = (&self.source_triangles, &self.triangle_edges);
        let mut triangles = reserve_vec(self.triangle_count, "derived subdivision triangles")?;
        extend_indexed(&mut triangles, 0..self.triangle_count, |output| {
            let [a, b, c] = source_triangles[output / 4];
            let [ab, bc, ca] = triangle_edges[output / 4].map(|edge| base + edge);
            match output % 4 {
                0 => [a, ab, ca],
                1 => [b, bc, ab],
                2 => [c, ca, bc],
                _ => [ab, bc, ca],
            }
        });
        let materials = match &self.source_materials {
            Some(source) => {
                let mut materials =
                    reserve_vec(self.triangle_count, "derived subdivision materials")?;
                extend_indexed(&mut materials, 0..self.triangle_count, |output| {
                    source[output / 4]
                });
                Some(materials)
            }
            None => None,
        };
        Ok(DerivedTopology {
            triangles,
            materials,
        })
    }

    /// Midpoint, or Loop for a plan from
    /// [`GpuMeshCopyEngine::prepare_subdivision`].
    pub fn scheme(&self) -> SubdivisionScheme {
        self.scheme
    }

    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    pub fn source_edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn source_edges(&self) -> &[[u32; 2]] {
        &self.edges
    }

    /// Recomputes all midpoint geometry, attributes, materials, topology, and
    /// compact source provenance into the plan's reusable resident buffers.
    pub fn subdivide_resident(&mut self) -> GpuMeshCopyResult<GpuResidentMidpointSubdivision<'_>> {
        self.device.check_device()?;
        self.device
            .raw_queue()
            .write_buffer(&self.status, 0, &[0; 4]);
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute resident midpoint-subdivision dispatch"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute resident midpoint subdivision"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.subdivision_vertices_pipeline);
            pass.set_bind_group(0, &self.vertex_bind_group, &[]);
            pass.dispatch_workgroups(self.vertex_dispatch.0, self.vertex_dispatch.1, 1);
            if self.layout.normals || self.layout.tangents {
                pass.set_pipeline(&self.subdivision_frames_pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.dispatch_workgroups(self.vertex_dispatch.0, self.vertex_dispatch.1, 1);
                if let Some((pipeline, group)) = &self.frames_finish {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(self.vertex_dispatch.0, self.vertex_dispatch.1, 1);
                }
            }
            if self.layout.uvs || self.layout.colors {
                pass.set_pipeline(&self.subdivision_channels_pipeline);
                pass.set_bind_group(0, &self.channel_bind_group, &[]);
                pass.dispatch_workgroups(self.vertex_dispatch.0, self.vertex_dispatch.1, 1);
            }
            pass.set_pipeline(&self.subdivision_triangles_pipeline);
            pass.set_bind_group(0, &self.triangle_bind_group, &[]);
            pass.dispatch_workgroups(self.triangle_dispatch.0, self.triangle_dispatch.1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.completion, 0, 4);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentMidpointSubdivision {
            plan: self,
            submission: Some(submission),
            completion_checked: false,
        })
    }

    /// Uploads the exact CPU subdivision result into the same reusable
    /// destination. This is the matching-residency control for CPU/GPU A/Bs.
    pub fn upload_cpu_result_resident(
        &mut self,
        source: &MeshSubdivisionResult,
    ) -> GpuMeshCopyResult<GpuResidentMidpointSubdivision<'_>> {
        self.device.check_device()?;
        let mesh = &source.mesh;
        if mesh.vertex_count() != self.vertex_count {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "vertex count",
            });
        }
        if mesh.triangle_count() != self.triangle_count {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "triangle count",
            });
        }
        if ChannelLayout::of_mesh(mesh) != self.layout {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "attribute layout",
            });
        }
        validate_cpu_subdivision_provenance(self, source)?;
        let derived = self.derived_topology()?;
        if mesh.triangles() != derived.triangles.as_slice() {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "triangles",
            });
        }
        if mesh.triangle_materials() != derived.materials.as_deref() {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "materials",
            });
        }

        let mut positions = reserve_vec(self.vertex_count, "CPU subdivision position upload")?;
        positions.extend(
            mesh.vertices()
                .iter()
                .map(|value| [value[0], value[1], value[2], 0.0]),
        );
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.output.positions, 0, bytemuck::cast_slice(&positions));
        queue.write_buffer(
            &self.output.indices,
            0,
            bytemuck::cast_slice(mesh.triangles()),
        );
        if let Some(values) = &mesh.attributes().normals {
            let mut packed = reserve_vec(self.vertex_count, "CPU subdivision normal upload")?;
            packed.extend(
                values
                    .iter()
                    .map(|value| [value[0], value[1], value[2], 0.0]),
            );
            queue.write_buffer(&self.output.normals, 0, bytemuck::cast_slice(&packed));
        }
        if let Some(values) = &mesh.attributes().tangents {
            queue.write_buffer(&self.output.tangents, 0, bytemuck::cast_slice(values));
        }
        if let Some(values) = &mesh.attributes().tex_coords_0 {
            queue.write_buffer(&self.output.uvs, 0, bytemuck::cast_slice(values));
        }
        if let Some(values) = &mesh.attributes().colors_0 {
            queue.write_buffer(&self.output.colors, 0, bytemuck::cast_slice(values));
        }
        if let Some(values) = mesh.triangle_materials() {
            queue.write_buffer(&self.output.materials, 0, bytemuck::cast_slice(values));
        }
        let mut vertex_provenance = reserve_vec(
            self.vertex_count,
            "CPU subdivision vertex provenance upload",
        )?;
        for origin in &source.report.vertex_provenance {
            let encoded = match origin.origin {
                SubdivisionVertexOrigin::SourceVertex(source) => [0, source],
                SubdivisionVertexOrigin::SourceEdge(_) => {
                    [1, origin.output_vertex - self.source_vertex_count as u32]
                }
            };
            vertex_provenance.push(encoded);
        }
        let mut triangle_provenance = reserve_vec(
            self.triangle_count,
            "CPU subdivision triangle provenance upload",
        )?;
        triangle_provenance.extend(
            source
                .report
                .triangle_provenance
                .iter()
                .map(|entry| [entry.source_triangle, u32::from(entry.child)]),
        );
        queue.write_buffer(
            &self.output.vertex_provenance,
            0,
            bytemuck::cast_slice(&vertex_provenance),
        );
        queue.write_buffer(
            &self.output.triangle_provenance,
            0,
            bytemuck::cast_slice(&triangle_provenance),
        );
        queue.write_buffer(&self.status, 0, &[0; 4]);
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute CPU midpoint-subdivision upload completion"),
                });
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.completion, 0, 4);
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentMidpointSubdivision {
            plan: self,
            submission: Some(submission),
            completion_checked: false,
        })
    }
}

/// One generation of midpoint-subdivision output kept in reusable resident
/// buffers. The mutable plan borrow prevents a later dispatch from replacing
/// the data until this handle is waited on or downloaded.
pub struct GpuResidentMidpointSubdivision<'plan> {
    plan: &'plan mut GpuPreparedMidpointSubdivision,
    submission: Option<wgpu::SubmissionIndex>,
    completion_checked: bool,
}

impl GpuResidentMidpointSubdivision<'_> {
    pub fn vertex_count(&self) -> usize {
        self.plan.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.plan.triangle_count
    }

    pub fn resident_bytes(&self) -> u64 {
        self.plan.resident_bytes
    }

    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.plan.output.positions
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.plan.output.indices
    }

    pub fn normal_buffer(&self) -> Option<&wgpu::Buffer> {
        self.plan
            .layout
            .normals
            .then_some(&self.plan.output.normals)
    }

    pub fn tangent_buffer(&self) -> Option<&wgpu::Buffer> {
        self.plan
            .layout
            .tangents
            .then_some(&self.plan.output.tangents)
    }

    pub fn tex_coord_0_buffer(&self) -> Option<&wgpu::Buffer> {
        self.plan.layout.uvs.then_some(&self.plan.output.uvs)
    }

    pub fn color_0_buffer(&self) -> Option<&wgpu::Buffer> {
        self.plan.layout.colors.then_some(&self.plan.output.colors)
    }

    pub fn triangle_material_buffer(&self) -> Option<&wgpu::Buffer> {
        self.plan
            .layout
            .materials
            .then_some(&self.plan.output.materials)
    }

    pub fn vertex_provenance_buffer(&self) -> &wgpu::Buffer {
        &self.plan.output.vertex_provenance
    }

    pub fn triangle_provenance_buffer(&self) -> &wgpu::Buffer {
        &self.plan.output.triangle_provenance
    }

    pub async fn wait(mut self) -> GpuMeshCopyResult<()> {
        self.wait_retain().await
    }

    pub async fn wait_retain(&mut self) -> GpuMeshCopyResult<()> {
        if self.completion_checked {
            return Ok(());
        }
        let slice = self.plan.completion.slice(..4);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let pending = crate::gpu_pending_map::PendingMap::new(&self.plan.completion);
        let mapped = finish_submission(&self.plan.device, self.submission.take(), receiver).await;
        pending.settled();
        mapped?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshCopyError::Execution(error.to_string()))?;
        let status = u32::from_ne_bytes(mapped[..4].try_into().expect("four-byte status"));
        drop(mapped);
        self.plan.completion.unmap();
        if status != 0 {
            return Err(GpuMeshCopyError::NonFiniteOutput { status });
        }
        self.completion_checked = true;
        Ok(())
    }

    pub async fn download(mut self) -> GpuMeshCopyResult<GpuDownloadedMidpointSubdivision> {
        // Subdivision connectivity, materials and provenance are index
        // arithmetic of the plan (vertex v: source vertex or edge v - n;
        // triangle t: source t / 4, child t % 4), so they are rebuilt here and
        // only computed values cross the bus (about a third of the bytes).
        // The resident buffers still hold all of it for GPU consumers.
        let layout = ReadbackLayout::new(
            self.plan.vertex_count,
            self.plan.triangle_count,
            self.plan.layout,
            true,
        )?;
        // The status word rides behind the values: one round trip.
        let status_offset = layout.total;
        let readback_size = check_device_buffer_size(
            &self.plan.device,
            "BoolCompute explicit midpoint-subdivision readback",
            status_offset
                .checked_add(4)
                .ok_or(GpuMeshCopyError::CountOverflow {
                    resource: "midpoint-subdivision readback bytes",
                })?,
            false,
        )?;
        // Reused across downloads: a fresh mapped buffer of this size costs
        // more than the copy itself.
        let readback = match self.plan.readback.take() {
            Some(buffer) => buffer,
            None => self
                .plan
                .device
                .raw_device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute explicit midpoint-subdivision readback"),
                    size: readback_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
        };
        let mut encoder =
            self.plan
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute midpoint-subdivision readback"),
                });
        layout.encode_copies(&mut encoder, &self.plan.output, &readback);
        encoder.copy_buffer_to_buffer(&self.plan.status, 0, &readback, status_offset, 4);
        // Queued behind the dispatch, so its completion implies the dispatch's.
        self.submission = None;
        let submission = self.plan.device.raw_queue().submit([encoder.finish()]);
        let slice = readback.slice(..status_offset + 4);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        // The plan arithmetic overlaps the transfer.
        let derived = self.plan.derived_topology()?;
        let mut vertex_origins = reserve_vec(
            self.plan.vertex_count,
            "downloaded midpoint-subdivision vertex provenance",
        )?;
        extend_indexed(&mut vertex_origins, 0..self.plan.source_vertex_count, |vertex| {
            SubdivisionVertexOrigin::SourceVertex(vertex as u32)
        });
        extend_mapped(&mut vertex_origins, &self.plan.edges, |&edge| {
            SubdivisionVertexOrigin::SourceEdge(edge)
        });
        let mut triangle_provenance = reserve_vec(
            self.plan.triangle_count,
            "downloaded midpoint-subdivision triangle provenance",
        )?;
        extend_indexed(
            &mut triangle_provenance,
            0..self.plan.triangle_count,
            |output| SubdivisionTriangleProvenance {
                output_triangle: output as u32,
                source_triangle: (output / 4) as u32,
                child: (output % 4) as u8,
            },
        );
        let pending = crate::gpu_pending_map::PendingMap::new(&readback);
        let mapped = finish_submission(&self.plan.device, Some(submission), receiver).await;
        pending.settled();
        mapped?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshCopyError::Execution(error.to_string()))?;
        let at = status_offset as usize;
        let status = u32::from_ne_bytes(mapped[at..at + 4].try_into().expect("four-byte status"));
        let downloaded = if status == 0 {
            layout.decode(
                &mapped,
                vec![0, self.plan.vertex_count],
                vec![0, self.plan.triangle_count],
                Some(derived),
            )
        } else {
            Err(GpuMeshCopyError::NonFiniteOutput { status })
        };
        drop(mapped);
        readback.unmap();
        self.plan.readback = Some(readback);
        self.completion_checked = status == 0;
        let downloaded = downloaded?;
        Ok(GpuDownloadedMidpointSubdivision {
            mesh: downloaded.mesh,
            vertex_origins,
            triangle_provenance,
        })
    }
}

/// Upper bound of the host workspace and resident output of a subdivision
/// plan, over at most three edges per triangle: the outputs, the uploaded
/// plan arrays and the plan builder's (see `subdivision_plan`).
fn preflight_midpoint_workspace(
    asset: &GpuMeshAsset,
    output_triangles: usize,
    scheme: SubdivisionScheme,
    limits: MeshOpsLimits,
) -> GpuMeshCopyResult<()> {
    // Builder: a u64 bucket key and a u32 rank per edge slot (three per
    // triangle), and u32 cursors and offsets per vertex.
    const BUILDER_BYTES_PER_EDGE: u64 = 3 * (8 + 4);
    const BUILDER_BYTES_PER_VERTEX: u64 = 8;
    // Loop: per edge its class, incidence, opposites (also in the plan),
    // two adjacency entries and two stencil sources; per vertex its flag,
    // kind, length, weights, cursors, offsets, plan header and own source;
    // per triangle its degenerate flag.
    const LOOP_BYTES_PER_EDGE: u64 = 1 + 8 + 8 + 8 + 16 + 8;
    const LOOP_BYTES_PER_VERTEX: u64 = 1 + 1 + 4 + 8 + 4 + 4 + 8 + 12 + 4;
    const LOOP_BYTES_PER_TRIANGLE: u64 = 1;
    let maximum_edges =
        asset
            .triangle_count()
            .checked_mul(3)
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "midpoint-subdivision maximum edge count",
            })?;
    let maximum_vertices = checked_add(
        "midpoint-subdivision maximum vertex count",
        asset.vertex_count(),
        maximum_edges,
    )?;
    let layout = ChannelLayout::of(asset);
    let mut required = output_byte_count(maximum_vertices, output_triangles, layout)?;
    if scheme == SubdivisionScheme::Loop {
        let loop_bytes = (maximum_edges as u64)
            .checked_mul(LOOP_BYTES_PER_EDGE)
            .zip((asset.vertex_count() as u64).checked_mul(LOOP_BYTES_PER_VERTEX))
            .zip((asset.triangle_count() as u64).checked_mul(LOOP_BYTES_PER_TRIANGLE))
            .and_then(|((edges, vertices), triangles)| {
                edges.checked_add(vertices)?.checked_add(triangles)
            })
            .and_then(|bytes| required.checked_add(bytes))
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "Loop-subdivision plan bytes",
            })?;
        required = loop_bytes;
    }
    for bytes in [
        bytes::<[u32; 2]>(maximum_edges)?,
        bytes::<[u32; 4]>(asset.triangle_count())?,
        bytes::<[u32; 2]>(maximum_edges)?,
        bytes::<[u32; 3]>(asset.triangle_count())?,
        bytes::<[u32; 4]>(asset.triangle_count())?,
        (asset.triangle_count() as u64)
            .checked_mul(BUILDER_BYTES_PER_EDGE)
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "midpoint-subdivision edge lookup bytes",
            })?,
        (asset.vertex_count() as u64)
            .checked_mul(BUILDER_BYTES_PER_VERTEX)
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "midpoint-subdivision edge lookup bytes",
            })?,
        size_of::<SubdivisionParams>() as u64 + 8,
    ] {
        required = required
            .checked_add(bytes)
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "midpoint-subdivision conservative workspace bytes",
            })?;
    }
    check_limit(
        "midpoint-subdivision conservative workspace bytes",
        usize::try_from(required).unwrap_or(usize::MAX),
        limits.max_workspace_bytes,
    )
}

#[derive(Clone, Debug)]
pub struct GpuDownloadedMidpointSubdivision {
    pub mesh: Mesh,
    pub vertex_origins: Vec<SubdivisionVertexOrigin>,
    pub triangle_provenance: Vec<SubdivisionTriangleProvenance>,
}

#[derive(Clone, Copy)]
struct ReadbackRange {
    offset: u64,
    bytes: u64,
}

struct ReadbackLayout {
    positions: ReadbackRange,
    indices: Option<ReadbackRange>,
    normals: Option<ReadbackRange>,
    tangents: Option<ReadbackRange>,
    uvs: Option<ReadbackRange>,
    colors: Option<ReadbackRange>,
    materials: Option<ReadbackRange>,
    vertex_provenance: Option<ReadbackRange>,
    triangle_provenance: Option<ReadbackRange>,
    total: u64,
    vertex_count: usize,
    triangle_count: usize,
}

impl ReadbackLayout {
    /// With `derived_topology` the indices, materials and provenance are not
    /// read back: the caller derives them and passes them to `decode`, and
    /// the source maps decode empty.
    fn new(
        vertices: usize,
        triangles: usize,
        layout: ChannelLayout,
        derived_topology: bool,
    ) -> GpuMeshCopyResult<Self> {
        let provenance = !derived_topology;
        let mut cursor = 0_u64;
        let positions = take_range(&mut cursor, bytes::<[f32; 4]>(vertices)?)?;
        let indices = provenance
            .then(|| take_range(&mut cursor, bytes::<[u32; 3]>(triangles)?))
            .transpose()?;
        let normals = layout
            .normals
            .then(|| take_range(&mut cursor, bytes::<[f32; 4]>(vertices)?))
            .transpose()?;
        let tangents = layout
            .tangents
            .then(|| take_range(&mut cursor, bytes::<[f32; 4]>(vertices)?))
            .transpose()?;
        let uvs = layout
            .uvs
            .then(|| take_range(&mut cursor, bytes::<[f32; 2]>(vertices)?))
            .transpose()?;
        let colors = layout
            .colors
            .then(|| take_range(&mut cursor, bytes::<[f32; 4]>(vertices)?))
            .transpose()?;
        let materials = (layout.materials && provenance)
            .then(|| take_range(&mut cursor, bytes::<u32>(triangles)?))
            .transpose()?;
        let vertex_provenance = provenance
            .then(|| take_range(&mut cursor, bytes::<[u32; 2]>(vertices)?))
            .transpose()?;
        let triangle_provenance = provenance
            .then(|| take_range(&mut cursor, bytes::<[u32; 2]>(triangles)?))
            .transpose()?;
        Ok(Self {
            positions,
            indices,
            normals,
            tangents,
            uvs,
            colors,
            materials,
            vertex_provenance,
            triangle_provenance,
            total: cursor,
            vertex_count: vertices,
            triangle_count: triangles,
        })
    }

    fn encode_copies(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &OutputBuffers,
        destination: &wgpu::Buffer,
    ) {
        copy_range(encoder, &source.positions, destination, self.positions);
        if let Some(range) = self.indices {
            copy_range(encoder, &source.indices, destination, range);
        }
        if let Some(range) = self.normals {
            copy_range(encoder, &source.normals, destination, range);
        }
        if let Some(range) = self.tangents {
            copy_range(encoder, &source.tangents, destination, range);
        }
        if let Some(range) = self.uvs {
            copy_range(encoder, &source.uvs, destination, range);
        }
        if let Some(range) = self.colors {
            copy_range(encoder, &source.colors, destination, range);
        }
        if let Some(range) = self.materials {
            copy_range(encoder, &source.materials, destination, range);
        }
        if let Some(range) = self.vertex_provenance {
            copy_range(encoder, &source.vertex_provenance, destination, range);
        }
        if let Some(range) = self.triangle_provenance {
            copy_range(encoder, &source.triangle_provenance, destination, range);
        }
    }

    fn decode(
        &self,
        bytes: &[u8],
        vertex_offsets: Vec<usize>,
        triangle_offsets: Vec<usize>,
        derived: Option<DerivedTopology>,
    ) -> GpuMeshCopyResult<GpuDownloadedMeshCopy> {
        let packed_positions: &[[f32; 4]] = cast_range(bytes, self.positions);
        // Parallel: large readbacks are decoded at memory, not core, speed.
        let mut positions = reserve_vec(self.vertex_count, "downloaded positions")?;
        extend_mapped(&mut positions, packed_positions, |value| {
            [value[0], value[1], value[2]]
        });
        let derived_topology = derived.is_some();
        let (triangles, derived_materials) = match (self.indices, derived) {
            (Some(range), _) => {
                let packed: &[[u32; 3]] = cast_range(bytes, range);
                let mut triangles = reserve_vec(self.triangle_count, "downloaded triangles")?;
                extend_mapped(&mut triangles, packed, |value| *value);
                (triangles, None)
            }
            (None, Some(derived)) => (derived.triangles, derived.materials),
            (None, None) => {
                return Err(GpuMeshCopyError::Execution(
                    "derived readback requires the derived topology".into(),
                ));
            }
        };
        let normals = self
            .normals
            .map(|range| {
                let packed: &[[f32; 4]] = cast_range(bytes, range);
                let mut values = reserve_vec(self.vertex_count, "downloaded normals")?;
                extend_mapped(&mut values, packed, |value| [value[0], value[1], value[2]]);
                Ok::<_, GpuMeshCopyError>(values)
            })
            .transpose()?;
        let tangents = self
            .tangents
            .map(|range| copy_cast(bytes, range, self.vertex_count, "downloaded tangents"))
            .transpose()?;
        let tex_coords_0 = self
            .uvs
            .map(|range| {
                copy_cast(
                    bytes,
                    range,
                    self.vertex_count,
                    "downloaded texture coordinates",
                )
            })
            .transpose()?;
        let colors_0 = self
            .colors
            .map(|range| copy_cast(bytes, range, self.vertex_count, "downloaded colors"))
            .transpose()?;
        let materials = match self.materials {
            Some(range) => Some(copy_cast(
                bytes,
                range,
                self.triangle_count,
                "downloaded materials",
            )?),
            None => derived_materials,
        };
        let vertex_sources: Vec<[u32; 2]> = match self.vertex_provenance {
            Some(range) => copy_cast(
                bytes,
                range,
                self.vertex_count,
                "downloaded vertex provenance",
            )?,
            None => Vec::new(),
        };
        let triangle_sources: Vec<[u32; 2]> = match self.triangle_provenance {
            Some(range) => copy_cast(
                bytes,
                range,
                self.triangle_count,
                "downloaded triangle provenance",
            )?,
            None => Vec::new(),
        };
        let attributes = MeshAttributes {
            normals,
            tangents,
            tex_coords_0,
            colors_0,
        };
        let mesh = if derived_topology {
            // Plan topology is valid by construction, and the kernels' status
            // already rejected non-finite positions, normals and tangents;
            // only the unchecked linear channels are validated here.
            if let Some(index) = first_non_finite(attributes.tex_coords_0.as_deref()) {
                return Err(crate::Error::NonFiniteVertexAttribute {
                    attribute: "tex_coords_0",
                    index,
                }
                .into());
            }
            if let Some(index) = first_non_finite(attributes.colors_0.as_deref()) {
                return Err(crate::Error::NonFiniteVertexAttribute {
                    attribute: "color_0",
                    index,
                }
                .into());
            }
            Mesh::from_boolean_output(positions, triangles, attributes, materials)
        } else {
            Mesh::new_with_attributes(positions, triangles, attributes, materials)?
        };
        Ok(GpuDownloadedMeshCopy {
            mesh,
            maps: GpuMeshCopyMaps {
                vertex_offsets,
                triangle_offsets,
                output_vertex_sources: vertex_sources
                    .into_iter()
                    .map(|source| MeshElementSource {
                        input: source[0],
                        element: source[1],
                    })
                    .collect(),
                output_triangle_sources: triangle_sources
                    .into_iter()
                    .map(|source| MeshElementSource {
                        input: source[0],
                        element: source[1],
                    })
                    .collect(),
            },
        })
    }
}

fn validate_cpu_subdivision_provenance(
    plan: &GpuPreparedMidpointSubdivision,
    source: &MeshSubdivisionResult,
) -> GpuMeshCopyResult<()> {
    if source.report.vertex_provenance.len() != plan.vertex_count {
        return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
            resource: "vertex provenance count",
        });
    }
    for (output, entry) in source.report.vertex_provenance.iter().enumerate() {
        if entry.output_vertex as usize != output {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "vertex provenance order",
            });
        }
        let valid = if output < plan.source_vertex_count {
            entry.origin == SubdivisionVertexOrigin::SourceVertex(output as u32)
        } else {
            entry.origin
                == SubdivisionVertexOrigin::SourceEdge(
                    plan.edges[output - plan.source_vertex_count],
                )
        };
        if !valid {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "vertex provenance",
            });
        }
    }
    if source.report.triangle_provenance.len() != plan.triangle_count {
        return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
            resource: "triangle provenance count",
        });
    }
    for (output, entry) in source.report.triangle_provenance.iter().enumerate() {
        if entry.output_triangle as usize != output
            || entry.source_triangle as usize != output / 4
            || usize::from(entry.child) != output % 4
        {
            return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
                resource: "triangle provenance",
            });
        }
    }
    if source.report.source_triangle_children.len() != plan.triangle_edges.len() {
        return Err(GpuMeshCopyError::InvalidSubdivisionOutput {
            resource: "source triangle children",
        });
    }
    Ok(())
}

fn create_pipeline(
    device: &crate::gpu_kept::KeptDevice,
    label: &str,
    source: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_init_storage(device: &wgpu::Device, label: &str, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn create_init_storage_checked(
    device: &GpuMeshDevice,
    label: &'static str,
    contents: &[u8],
) -> GpuMeshCopyResult<wgpu::Buffer> {
    let required = u64::try_from(contents.len())
        .map_err(|_| GpuMeshCopyError::CountOverflow { resource: label })?;
    check_device_buffer_size(device, label, required, true)?;
    Ok(create_init_storage(device.raw_device(), label, contents))
}

fn check_device_buffer_size(
    device: &GpuMeshDevice,
    resource: &'static str,
    requested: u64,
    storage: bool,
) -> GpuMeshCopyResult<u64> {
    let size = requested.max(4);
    let limits = device.raw_limits();
    if size > limits.max_buffer_size {
        return Err(GpuMeshCopyError::DeviceLimit {
            resource,
            required: size,
            limit: limits.max_buffer_size,
        });
    }
    if storage && size > limits.max_storage_buffer_binding_size {
        return Err(GpuMeshCopyError::DeviceLimit {
            resource,
            required: size,
            limit: limits.max_storage_buffer_binding_size,
        });
    }
    Ok(size)
}

fn create_output_buffer(
    device: &GpuMeshDevice,
    label: &'static str,
    requested: u64,
    usage: wgpu::BufferUsages,
) -> GpuMeshCopyResult<wgpu::Buffer> {
    let size = check_device_buffer_size(
        device,
        label,
        requested,
        usage.contains(wgpu::BufferUsages::STORAGE),
    )?;
    Ok(device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    }))
}

fn bind_group(
    device: &GpuMeshDevice,
    pipeline: &wgpu::ComputePipeline,
    label: &str,
    resources: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries: Vec<_> = resources
        .iter()
        .enumerate()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: resource.clone(),
        })
        .collect();
    device
        .raw_device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    dimensions: (u32, u32, u32),
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("BoolCompute resident mesh-copy pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(dimensions.0, dimensions.1, 1);
}

/// Workgroup grid for `groups` workgroups (x by y, x at most the device's
/// per-dimension limit; the shader recovers the group from both).
fn block_dimensions(device: &GpuMeshDevice, groups: usize) -> GpuMeshCopyResult<(u32, u32, u32)> {
    let groups = (groups as u64).max(1);
    let maximum = u64::from(device.raw_limits().max_compute_workgroups_per_dimension);
    let x = groups.min(maximum);
    let y = groups.div_ceil(x);
    if y > maximum {
        return Err(GpuMeshCopyError::DeviceLimit {
            resource: "mesh-copy compaction workgroups",
            required: y,
            limit: maximum,
        });
    }
    Ok((x as u32, y as u32, 0))
}

fn dispatch_dimensions(device: &GpuMeshDevice, count: usize) -> GpuMeshCopyResult<(u32, u32, u32)> {
    let groups = (count as u64).div_ceil(u64::from(WORKGROUP_SIZE)).max(1);
    let maximum = u64::from(device.raw_limits().max_compute_workgroups_per_dimension);
    let x = groups.min(maximum);
    let y = groups.div_ceil(x);
    if y > maximum {
        return Err(GpuMeshCopyError::DeviceLimit {
            resource: "mesh-copy dispatch workgroups",
            required: y,
            limit: maximum,
        });
    }
    let span = x
        .checked_mul(u64::from(WORKGROUP_SIZE))
        .and_then(|value| u32::try_from(value).ok())
        .ok_or(GpuMeshCopyError::IndexOverflow {
            entity: "mesh-copy dispatch row",
            count,
        })?;
    Ok((x as u32, y as u32, span))
}

fn validate_transform(input: usize, transform: Mat4) -> GpuMeshCopyResult<()> {
    let affine = transform.x_axis.w == 0.0
        && transform.y_axis.w == 0.0
        && transform.z_axis.w == 0.0
        && transform.w_axis.w == 1.0;
    let linear = Mat3::from_mat4(transform);
    if !transform.is_finite()
        || !affine
        || linear.determinant() == 0.0
        || !linear.inverse().is_finite()
    {
        return Err(GpuMeshCopyError::InvalidTransform { input });
    }
    Ok(())
}

fn selection_count(input: usize, instance: &GpuMeshCopyInstance<'_>) -> GpuMeshCopyResult<usize> {
    match instance.triangles {
        GpuTriangleSelection::All => Ok(instance.asset.triangle_count()),
        GpuTriangleSelection::Ids(ids) => {
            if ids.is_empty() {
                return Err(GpuMeshCopyError::EmptySelection { input });
            }
            if let Some(selection_index) = first_invalid_id(ids, instance.asset.triangle_count()) {
                return Err(GpuMeshCopyError::InvalidTriangleId {
                    input,
                    selection_index,
                    triangle: ids[selection_index],
                    triangle_count: instance.asset.triangle_count(),
                });
            }
            Ok(ids.len())
        }
    }
}

fn padded_columns(matrix: Mat3) -> [[f32; 4]; 3] {
    [
        [matrix.x_axis.x, matrix.x_axis.y, matrix.x_axis.z, 0.0],
        [matrix.y_axis.x, matrix.y_axis.y, matrix.y_axis.z, 0.0],
        [matrix.z_axis.x, matrix.z_axis.y, matrix.z_axis.z, 0.0],
    ]
}

async fn finish_submission(
    device: &GpuMeshDevice,
    submission: Option<wgpu::SubmissionIndex>,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> GpuMeshCopyResult<()> {
    // Short work finishes in tens of microseconds: spinning first avoids the
    // blocking wait's wake-up latency, and ends as soon as this mapping is
    // ready (as in gpu_mesh_query).
    #[cfg(not(target_arch = "wasm32"))]
    let mut receiver = receiver;
    #[cfg(not(target_arch = "wasm32"))]
    let mut early = None;
    #[cfg(not(target_arch = "wasm32"))]
    let poll = if let Some(submission) = submission {
        device
            .finish_polled_until(submission, || {
                if let Ok(Some(result)) = receiver.try_recv() {
                    early = Some(result);
                }
                early.is_some()
            }).await
            .map_err(GpuMeshCopyError::from)
    } else {
        // A repeated wait: poll until the new mapping is served.
        device.finish_all().await.map_err(GpuMeshCopyError::from)
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(result) = early {
        poll?;
        device.check_device()?;
        return result.map_err(|error| GpuMeshCopyError::Execution(error.to_string()));
    }
    #[cfg(target_arch = "wasm32")]
    let poll: GpuMeshCopyResult<()> = {
        let _ = submission;
        Ok(())
    };
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshCopyError::Execution("mapping callback was dropped".into()))?
        .map_err(|error| GpuMeshCopyError::Execution(error.to_string()));
    device.check_device()?;
    poll?;
    mapped
}

fn output_byte_count(
    vertices: usize,
    triangles: usize,
    layout: ChannelLayout,
) -> GpuMeshCopyResult<u64> {
    let mut total = bytes::<[f32; 4]>(vertices)?
        .checked_add(bytes::<[u32; 3]>(triangles)?)
        .and_then(|value| value.checked_add(bytes::<[u32; 2]>(vertices).ok()?))
        .and_then(|value| value.checked_add(bytes::<[u32; 2]>(triangles).ok()?))
        .ok_or(GpuMeshCopyError::CountOverflow {
            resource: "resident output bytes",
        })?;
    for bytes in [
        optional_bytes::<[f32; 4]>(layout.normals, vertices)?,
        optional_bytes::<[f32; 4]>(layout.tangents, vertices)?,
        optional_bytes::<[f32; 2]>(layout.uvs, vertices)?,
        optional_bytes::<[f32; 4]>(layout.colors, vertices)?,
        optional_bytes::<u32>(layout.materials, triangles)?,
    ] {
        total = total
            .checked_add(bytes)
            .ok_or(GpuMeshCopyError::CountOverflow {
                resource: "resident output bytes",
            })?;
    }
    Ok(total)
}

fn optional_bytes<T>(present: bool, count: usize) -> GpuMeshCopyResult<u64> {
    if present {
        bytes::<T>(count)
    } else {
        bytes::<T>(1)
    }
}

fn bytes<T>(count: usize) -> GpuMeshCopyResult<u64> {
    count
        .checked_mul(size_of::<T>())
        .and_then(|value| u64::try_from(value).ok())
        .ok_or(GpuMeshCopyError::CountOverflow {
            resource: "buffer bytes",
        })
}

fn checked_add(resource: &'static str, left: usize, right: usize) -> GpuMeshCopyResult<usize> {
    left.checked_add(right)
        .ok_or(GpuMeshCopyError::CountOverflow { resource })
}

fn check_limit(resource: &'static str, required: usize, limit: usize) -> GpuMeshCopyResult<()> {
    if required > limit {
        Err(GpuMeshCopyError::ResourceLimit {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

fn check_u32(entity: &'static str, count: usize) -> GpuMeshCopyResult<()> {
    let maximum = (u32::MAX as usize).saturating_add(1);
    if count > maximum {
        Err(GpuMeshCopyError::IndexOverflow { entity, count })
    } else {
        Ok(())
    }
}

fn as_u32(entity: &'static str, count: usize) -> GpuMeshCopyResult<u32> {
    u32::try_from(count).map_err(|_| GpuMeshCopyError::IndexOverflow { entity, count })
}

fn take_range(cursor: &mut u64, bytes: u64) -> GpuMeshCopyResult<ReadbackRange> {
    let range = ReadbackRange {
        offset: *cursor,
        bytes,
    };
    *cursor = cursor
        .checked_add(bytes)
        .ok_or(GpuMeshCopyError::CountOverflow {
            resource: "readback bytes",
        })?;
    Ok(range)
}

fn copy_range(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    destination: &wgpu::Buffer,
    range: ReadbackRange,
) {
    encoder.copy_buffer_to_buffer(source, 0, destination, range.offset, range.bytes);
}

fn cast_range<T: Pod>(bytes: &[u8], range: ReadbackRange) -> &[T] {
    let start = range.offset as usize;
    let end = start + range.bytes as usize;
    bytemuck::cast_slice(&bytes[start..end])
}

/// Elements below which readback decoding stays serial: waking the rayon
/// pool costs more than small copies.
const PARALLEL_DECODE_MIN: usize = 1 << 18;

/// Appends `map` of every `source` element, in parallel for large inputs.
fn extend_mapped<T: Sync, U: Send>(
    output: &mut Vec<U>,
    source: &[T],
    map: impl Fn(&T) -> U + Sync + Send,
) {
    if source.len() < PARALLEL_DECODE_MIN {
        output.extend(source.iter().map(map));
    } else {
        output.par_extend(source.par_iter().map(map));
    }
}

/// Appends `map(i)` for `i` in `range`, in parallel for large ranges.
fn extend_indexed<U: Send>(
    output: &mut Vec<U>,
    range: std::ops::Range<usize>,
    map: impl Fn(usize) -> U + Sync + Send,
) {
    if range.len() < PARALLEL_DECODE_MIN {
        output.extend(range.map(map));
    } else {
        output.par_extend(range.into_par_iter().map(map));
    }
}

/// The first index of a value with a non-finite component.
fn first_non_finite<const N: usize>(values: Option<&[[f32; N]]>) -> Option<usize> {
    let values = values?;
    let finite = |value: &[f32; N]| value.iter().all(|component| component.is_finite());
    if values.len() < PARALLEL_DECODE_MIN {
        values.iter().position(|value| !finite(value))
    } else {
        values.par_iter().position_first(|value| !finite(value))
    }
}

fn copy_cast<T: Pod + Copy + Send + Sync>(
    bytes: &[u8],
    range: ReadbackRange,
    count: usize,
    resource: &'static str,
) -> GpuMeshCopyResult<Vec<T>> {
    let source: &[T] = cast_range(bytes, range);
    debug_assert_eq!(source.len(), count);
    let mut output = reserve_vec(count, resource)?;
    extend_mapped(&mut output, source, |value| *value);
    Ok(output)
}

fn reserve_vec<T>(count: usize, resource: &'static str) -> GpuMeshCopyResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshCopyError::Allocation { resource })?;
    Ok(output)
}
