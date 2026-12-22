//! Experimental triangle-only GPU edge/face incidence construction.
//!
//! Upload performs range validation only. Every execution emits and exactly
//! orders all source edge uses on GPU, including self edges and multiplicity
//! (bucketed by lower vertex with in-bucket ranks, or a stable radix sort for
//! sources with highly skewed vertex valence).
//! This bounded prototype is not the full MeshAdjacency API or a performance
//! recommendation. Offsets are resident little-word-first u64 pairs; counts
//! are deliberately bounded to u32. No coordinates or CPU topology are needed.

use futures_channel::oneshot;
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};

const ENTRIES: [&str; 8] = [
    "emit",
    "digit_flags",
    "scan_blocks",
    "add_parents",
    "radix_scatter",
    "edge_flags",
    "finalize",
    "pack",
];
/// Entry points of `gpu_adjacency_bucket.wgsl`, pipelines 8.. in order
/// (`small_all` last, created only for sources that use it).
const BUCKET_ENTRIES: [&str; 5] = [
    "bucket_clear",
    "bucket_count",
    "bucket_scatter",
    "bucket_rank",
    "small_all",
];
const BUCKET_CLEAR: usize = 8;
const BUCKET_COUNT: usize = 9;
const BUCKET_SCATTER: usize = 10;
const BUCKET_RANK: usize = 11;
/// Every stage of a bucketed source with at most `SMALL_COUNT` uses and
/// vertices in one 256-lane workgroup.
const SMALL_ALL: usize = 12;
const SMALL_COUNT: u32 = 4096;

/// `(base, parent, count)` scan levels and total scratch words.
type ScanLevels = (Vec<(u32, u32, u32)>, u32);

/// Multi-level inclusive scan layout over `count` words starting at word 0:
/// `(base, parent, count)` per level, plus the total scratch word count.
fn scan_levels(count: u32) -> Result<ScanLevels> {
    let mut levels = Vec::new();
    let mut count = count.max(1);
    let mut base = 0u32;
    loop {
        let parent = base
            .checked_add(count)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        levels.push((base, parent, count));
        base = parent;
        if count <= 128 {
            break;
        }
        count = count.div_ceil(128);
    }
    let words = base
        .checked_add(1)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    Ok((levels, words))
}

/// Bucketed ordering ranks every use against its whole lower-vertex bucket,
/// so its work is the sum of squared bucket sizes. Sources whose buckets are
/// too skewed (huge fans around one vertex) keep the stable radix sort.
fn bucket_ordering_fits(vertex_count: u32, triangles: &[[u32; 3]], uses: u32) -> bool {
    if uses == 0 || u64::from(vertex_count) > u64::from(uses) * 4 + 1024 {
        return false;
    }
    let mut sizes = vec![0u32; vertex_count as usize];
    for &[a, b, c] in triangles {
        for (x, y) in [(a, b), (b, c), (c, a)] {
            sizes[x.min(y) as usize] += 1;
        }
    }
    let work: u64 = sizes.iter().map(|&k| u64::from(k) * u64::from(k)).sum();
    work <= 64 * u64::from(uses) + (1 << 20)
}

#[derive(Debug, Error)]
pub enum GpuAdjacencyError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error("unsupported GPU adjacency configuration: {0}")]
    Unsupported(&'static str),
    #[error("invalid CPU adjacency upload: {0}")]
    InvalidUpload(&'static str),
    #[error("GPU adjacency needs {required} edges, capacity is {capacity}")]
    OutputQuota { required: u32, capacity: u32 },
    #[error("GPU adjacency has not completed successfully or returned invalid status")]
    InvalidStatus,
    #[error("GPU adjacency group is empty")]
    EmptyGroup,
    #[error("GPU adjacency group member {index} belongs to a different device")]
    ForeignGroupMember { index: usize },
    #[error("GPU adjacency group member {member} is out of range for {len} members")]
    GroupMemberRange { member: usize, len: usize },
}
type Result<T> = std::result::Result<T, GpuAdjacencyError>;

/// Complete owned canonical CSR; every one of the 3F edge uses is retained.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuEdgeFaceCsr {
    pub edges: Vec<[u32; 2]>,
    pub offsets: Vec<u64>,
    pub face_ids: Vec<u32>,
}

struct Stage {
    pipeline: usize,
    bindings: wgpu::BindGroup,
    groups: [u32; 2],
}

/// Immutable triangle upload plus reusable scratch/output allocations. No
/// execution results are cached. A resident handle exclusively borrows storage.
pub struct GpuPreparedAdjacency {
    device: GpuMeshDevice,
    buffers: [wgpu::Buffer; 8],
    completion: wgpu::Buffer,
    pipelines: Vec<wgpu::ComputePipeline>,
    stages: Vec<Stage>,
    vertex_count: u32,
    uses: u32,
    capacity: u32,
    resident_bytes: u64,
    emit_packed: bool,
    pack: Option<AdjacencyPack>,
    /// Per-vertex edge starts of the packed decode, reused by
    /// `emit_decode_into` (a decode scratch, not a result cache).
    emit_starts: std::sync::Mutex<Vec<u64>>,
    /// The source triangles of a mesh small enough for the host-emit route
    /// (see [`ADJACENCY_HOST_ROUTE_MAX_TRIANGLES`]); `None` above it.
    host_triangles: Option<Vec<[u32; 3]>>,
    /// Whether an eligible source takes the host route (default on).
    host_route: bool,
}

/// Up to this many triangles a [`crate::gpu_host_emit::GpuHostEmitter`]
/// frame of the adjacency builds the CSR on the CPU (bit-identical: the
/// canonical CSR is unique), where one GPU submit-and-map round trip costs
/// more than the whole CPU build. `CRATER_HOST_EMIT_CPU_MAX_TRIANGLES`
/// overrides it at preparation.
pub const ADJACENCY_HOST_ROUTE_MAX_TRIANGLES: usize = 4096;

/// The canonical source-edge -> face CSR on the CPU, into `output`: edges
/// sorted by (low, high) vertex, each edge's faces in source-use order, as
/// the GPU builder. Unique edges above `capacity` fail like the GPU build.
fn host_csr(
    triangles: &[[u32; 3]],
    capacity: u32,
    output: &mut GpuEdgeFaceCsr,
) -> Result<()> {
    let mut uses: Vec<(u64, u32)> = Vec::with_capacity(triangles.len() * 3);
    for (face, &[a, b, c]) in triangles.iter().enumerate() {
        for (local, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let key = (u64::from(from.min(to)) << 32) | u64::from(from.max(to));
            uses.push((key, face as u32 * 3 + local as u32));
        }
    }
    uses.sort_unstable();
    let edges = uses
        .iter()
        .enumerate()
        .filter(|(index, (key, _))| *index == 0 || uses[index - 1].0 != *key)
        .count();
    if edges > capacity as usize {
        return Err(GpuAdjacencyError::OutputQuota {
            required: edges as u32,
            capacity,
        });
    }
    output.edges.clear();
    output.offsets.clear();
    output.face_ids.clear();
    output.edges.reserve(edges);
    output.offsets.reserve(edges + 1);
    output.face_ids.reserve(uses.len());
    output.offsets.push(0);
    for (index, &(key, used)) in uses.iter().enumerate() {
        if index > 0 && uses[index - 1].0 != key {
            output.offsets.push(index as u64);
        }
        if index == 0 || uses[index - 1].0 != key {
            output.edges.push([(key >> 32) as u32, key as u32]);
        }
        output.face_ids.push(used / 3);
    }
    if !uses.is_empty() {
        output.offsets.push(uses.len() as u64);
    }
    Ok(())
}

/// Packed host-emit encoding of the CSR (`shaders/gpu_host_pack.wgsl`): u8
/// faces per edge, u16 edges per low vertex and u16 high-minus-low vertex
/// per edge; face IDs stay u32. A value outside its field sets a flag and
/// that frame is emitted in the wide layout instead.
struct AdjacencyPack {
    status: wgpu::Buffer,
    packed: wgpu::Buffer,
    passes: Vec<crate::gpu_host_emit::PackPass>,
    counts_base: u64,
    deltas_base: u64,
}

/// Count-hint bit of a frame emitted in the wide layout.
const EMIT_WIDE: u64 = 1 << 63;

impl GpuMeshDevice {
    /// Upload indexed triangles, validate source IDs and allocate a bounded
    /// exact GPU builder. `edge_capacity` is an explicit unique-edge quota.
    /// Only host-supplied triangles are supported; no external buffer import.
    pub async fn prepare_adjacency(
        &self,
        vertex_count: u32,
        triangles: &[[u32; 3]],
        edge_capacity: u32,
    ) -> Result<GpuPreparedAdjacency> {
        self.check_device()?;
        let faces = u32::try_from(triangles.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        let uses = faces
            .checked_mul(3)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        // This validation must precede reducing radix width from source counts.
        for (triangle, vertices) in triangles.iter().enumerate() {
            for &index in vertices {
                if index >= vertex_count {
                    return Err(GpuMeshAssetError::InvalidIndex {
                        triangle,
                        index,
                        vertex_count: vertex_count as usize,
                    }
                    .into());
                }
            }
        }
        let limits = self.raw_limits();
        if limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_bindings_per_bind_group < 9
            || limits.max_compute_workgroup_size_x < 128
            || limits.max_compute_invocations_per_workgroup < 128
            || limits.max_compute_workgroup_storage_size < 512
        {
            return Err(GpuAdjacencyError::Unsupported(
                "requires eight storage bindings and 128-lane scans",
            ));
        }
        let (levels, use_words) = scan_levels(uses)?;
        let bucketed = bucket_ordering_fits(vertex_count, triangles, uses);
        // Only the bucketed path scans vertices; it bounds the vertex count.
        let (vertex_levels, vertex_words) = if bucketed {
            scan_levels(vertex_count)?
        } else {
            (Vec::new(), 0)
        };
        let scratch_words = use_words.max(vertex_words);
        let sizes = [
            u64::from(uses).max(1) * 4,
            u64::from(uses).max(1) * 16,
            u64::from(uses).max(1) * 16,
            u64::from(scratch_words) * 4,
            u64::from(edge_capacity).max(1) * 8,
            (u64::from(edge_capacity) + 1) * 8,
            u64::from(uses).max(1) * 4,
            16,
        ];
        for &size in &sizes {
            let limit = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            if size > limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource: "GPU adjacency storage",
                    required: size,
                    limit,
                }
                .into());
            }
        }
        let max_groups = limits.max_compute_workgroups_per_dimension;
        // Prevalidate all dispatches before creating any device resources.
        dispatch(uses.max(1), max_groups)?;
        if bucketed {
            dispatch(vertex_count.max(1), max_groups)?;
        }
        let device = self.raw_device();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let buffers = std::array::from_fn(|i| {
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let usage = if i >= 4 {
                usage | wgpu::BufferUsages::COPY_DST
            } else {
                usage
            };
            if i == 0 && uses > 0 {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("adjacency source triangles"),
                    contents: bytemuck::cast_slice(triangles),
                    usage,
                })
            } else {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("adjacency storage"),
                    size: sizes[i],
                    usage,
                    mapped_at_creation: false,
                })
            }
        });
        let completion = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adjacency completion"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let entries: [_; 9] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: i == 1 }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("adjacency layout"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("adjacency pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("experimental exact adjacency"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_adjacency.wgsl").into()),
        });
        let bucket_shader = bucketed.then(|| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bucketed exact adjacency ordering"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/gpu_adjacency_bucket.wgsl").into(),
                ),
            })
        });
        let pipeline = |module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let mut pipelines: Vec<_> = ENTRIES
            .iter()
            .map(|entry| pipeline(&shader, entry))
            .collect();
        // The 256-lane `small_all` pipeline exists only where it is used.
        let small = bucketed
            && uses <= SMALL_COUNT
            && vertex_count <= SMALL_COUNT
            && limits.max_compute_invocations_per_workgroup >= 256
            && limits.max_compute_workgroup_size_x >= 256
            && limits.max_compute_workgroup_storage_size >= 1024;
        if let Some(module) = &bucket_shader {
            let entries = if small {
                &BUCKET_ENTRIES[..]
            } else {
                &BUCKET_ENTRIES[..SMALL_ALL - BUCKET_CLEAR]
            };
            pipelines.extend(entries.iter().map(|entry| pipeline(module, entry)));
        }
        let mut stages = Vec::new();
        let mut uniform_bytes = 0u64;
        // `extent` sizes the dispatch; `level.2` is the stage's word count.
        let mut stage = |pipeline: usize,
                         parity: usize,
                         bit: u32,
                         component: u32,
                         level: (u32, u32, u32),
                         extent: u32| {
            // Every extent is at most an already validated root dispatch.
            let groups = if pipeline == 6 || pipeline == SMALL_ALL {
                [1, 1]
            } else {
                dispatch(extent, max_groups).expect("root dispatch validated")
            };
            let params = [
                uses,
                edge_capacity,
                bit,
                component,
                level.0,
                level.1,
                level.2,
                groups[0],
            ];
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("adjacency stage parameters"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            uniform_bytes += 32;
            let entries: [_; 9] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: if i == 0 {
                    uniform.as_entire_binding()
                } else {
                    let index = match i {
                        2 => 1 + parity,
                        3 => 2 - parity,
                        _ => i - 1,
                    };
                    buffers[index].as_entire_binding()
                },
            });
            stages.push(Stage {
                pipeline,
                groups,
                bindings: device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("adjacency stage"),
                    layout: &layout,
                    entries: &entries,
                }),
            });
        };
        let root = levels[0];
        let mut parity = 0;
        if small {
            stage(SMALL_ALL, 0, 0, 0, (0, 0, vertex_count), 1);
        } else if bucketed {
            // Bucket by lower vertex, then rank exactly inside each bucket.
            let vertices = (0, 0, vertex_count);
            stage(BUCKET_CLEAR, 0, 0, 0, vertices, vertex_count);
            stage(BUCKET_COUNT, 0, 0, 0, vertices, uses);
            for &level in &vertex_levels {
                stage(2, 0, 0, 0, level, level.2);
            }
            for &level in vertex_levels.iter().rev().skip(1) {
                stage(3, 0, 0, 0, level, level.2);
            }
            stage(BUCKET_SCATTER, 0, 0, 0, vertices, uses);
            stage(BUCKET_RANK, 0, 0, 0, vertices, uses);
        } else {
            stage(0, 0, 0, 0, root, root.2);
            let bits = 32 - vertex_count.saturating_sub(1).leading_zeros();
            for component in [1, 0] {
                for bit in 0..bits {
                    stage(1, parity, bit, component, root, root.2);
                    for &level in &levels {
                        stage(2, parity, bit, component, level, level.2);
                    }
                    for &level in levels.iter().rev().skip(1) {
                        stage(3, parity, bit, component, level, level.2);
                    }
                    stage(4, parity, bit, component, root, root.2);
                    parity ^= 1;
                }
            }
        }
        if !small {
            stage(5, parity, 0, 0, root, root.2);
            for &level in &levels {
                stage(2, parity, 0, 0, level, level.2);
            }
            for &level in levels.iter().rev().skip(1) {
                stage(3, parity, 0, 0, level, level.2);
            }
            stage(6, parity, 0, 0, root, root.2);
            stage(7, parity, 0, 0, root, root.2);
        }
        let internal_result = internal.pop();
        let memory_result = memory.pop();
        let validation_result = validation.pop();
        let errors = [
            internal_result.await,
            memory_result.await,
            validation_result.await,
        ];
        if let Some(error) = errors.into_iter().flatten().next() {
            return Err(GpuMeshAssetError::Execution(error.to_string()).into());
        }
        self.check_device()?;
        Ok(GpuPreparedAdjacency {
            device: self.clone(),
            buffers,
            completion,
            pipelines,
            stages,
            vertex_count,
            uses,
            capacity: edge_capacity,
            resident_bytes: sizes.iter().sum::<u64>() + 16 + uniform_bytes,
            emit_packed: true,
            pack: None,
            emit_starts: std::sync::Mutex::new(Vec::new()),
            host_triangles: crate::gpu_host_emit::sealed::host_route_fits(
                triangles.len(),
                ADJACENCY_HOST_ROUTE_MAX_TRIANGLES,
            )
            .then(|| triangles.to_vec()),
            host_route: true,
        })
    }
}

fn dispatch(count: u32, limit: u32) -> Result<[u32; 2]> {
    if limit == 0 {
        return Err(GpuAdjacencyError::Unsupported("zero dispatch limit"));
    }
    let groups = count.div_ceil(128).max(1);
    let x = groups.min(limit);
    let y = groups.div_ceil(x);
    // WGSL flattened invocation arithmetic must fit, including padded groups.
    if y > limit || u64::from(x) * u64::from(y) * 128 > u64::from(u32::MAX) {
        return Err(GpuAdjacencyError::Unsupported(
            "dispatch dimensions exceed bounded prototype",
        ));
    }
    Ok([x, y])
}

impl GpuPreparedAdjacency {
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }
    pub fn face_count(&self) -> u32 {
        self.uses / 3
    }
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
    /// Transport caller-owned CPU canonical CSR into the same output layout
    /// and completion contract as `compute_resident`. This is CPU-result upload,
    /// not GPU adjacency computation. Queue writes copy the supplied arrays
    /// before returning, so the caller may immediately drop its owned result.
    ///
    /// Checks source counts, canonical ordering, ID ranges, CSR shape, total
    /// 3F multiplicity and quota before any queue write. It does not reconstruct
    /// topology or prove edge/face membership against the source triangles; the
    /// caller must supply the correct result for this prepared source. Repeated
    /// face IDs within a row remain legal and are preserved without repair.
    pub fn upload_cpu_csr_resident(
        &mut self,
        vertex_count: u32,
        face_count: u32,
        input: &GpuEdgeFaceCsr,
    ) -> Result<GpuResidentAdjacency<'_>> {
        self.upload_cpu_csr_slices_resident(
            vertex_count,
            face_count,
            &input.edges,
            &input.offsets,
            &input.face_ids,
        )
    }

    /// [`Self::upload_cpu_csr_resident`] for a CSR held in caller-owned slices,
    /// so any CPU producer can return its result to the GPU without first
    /// building a [`GpuEdgeFaceCsr`]. Validation and layout are identical.
    pub fn upload_cpu_csr_slices_resident(
        &mut self,
        vertex_count: u32,
        face_count: u32,
        edges: &[[u32; 2]],
        offsets: &[u64],
        face_ids: &[u32],
    ) -> Result<GpuResidentAdjacency<'_>> {
        self.device.check_device()?;
        if vertex_count != self.vertex_count || face_count != self.face_count() {
            return Err(GpuAdjacencyError::InvalidUpload("source counts differ"));
        }
        let edge_count = u32::try_from(edges.len())
            .map_err(|_| GpuAdjacencyError::InvalidUpload("edge count exceeds u32"))?;
        if offsets.len().checked_sub(1) != Some(edges.len())
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&u64::from(self.uses))
            || face_ids.len() as u64 != u64::from(self.uses)
        {
            return Err(GpuAdjacencyError::InvalidUpload(
                "CSR lengths or total multiplicity differ",
            ));
        }
        if edges.iter().any(|&[a, b]| a > b || b >= vertex_count)
            || edges.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(GpuAdjacencyError::InvalidUpload(
                "edges must be canonical, unique and in range",
            ));
        }
        for range in offsets.windows(2) {
            if range[0] >= range[1] || range[1] > u64::from(self.uses) {
                return Err(GpuAdjacencyError::InvalidUpload(
                    "edge rows must be nonempty and bounded",
                ));
            }
            let row = &face_ids[range[0] as usize..range[1] as usize];
            if row.iter().any(|&face| face >= face_count)
                || row.windows(2).any(|pair| pair[0] > pair[1])
            {
                return Err(GpuAdjacencyError::InvalidUpload(
                    "face IDs must be ascending and in range",
                ));
            }
        }
        if edge_count > self.capacity {
            return Err(GpuAdjacencyError::OutputQuota {
                required: edge_count,
                capacity: self.capacity,
            });
        }
        // Explicit low/high words match the resident WGSL vec2<u32> layout.
        let mut packed = reserve(offsets.len())?;
        packed.extend(
            offsets
                .iter()
                .map(|&offset| [offset as u32, (offset >> 32) as u32]),
        );
        let queue = self.device.raw_queue();
        if edge_count > 0 {
            queue.write_buffer(&self.buffers[4], 0, bytemuck::cast_slice(edges));
        }
        queue.write_buffer(&self.buffers[5], 0, bytemuck::cast_slice(&packed));
        if self.uses > 0 {
            queue.write_buffer(&self.buffers[6], 0, bytemuck::cast_slice(face_ids));
        }
        queue.write_buffer(
            &self.buffers[7],
            0,
            bytemuck::cast_slice(&[1, edge_count, self.uses, self.capacity]),
        );
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CPU adjacency upload completion"),
                });
        encoder.copy_buffer_to_buffer(&self.buffers[7], 0, &self.completion, 0, 16);
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentAdjacency {
            batch: self,
            submission: Some(submission),
            status: None,
        })
    }

    pub fn compute_resident(&mut self) -> Result<GpuResidentAdjacency<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("GPU adjacency build"),
                });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GPU adjacency build stages"),
            timestamp_writes: None,
        });
        self.encode_stages(&mut pass);
        drop(pass);
        encoder.copy_buffer_to_buffer(&self.buffers[7], 0, &self.completion, 0, 16);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentAdjacency {
            batch: self,
            submission: Some(submission),
            status: None,
        })
    }

    /// Build every member in ONE command buffer, compute pass and submission.
    /// Members are independently prepared sources on the same device; each
    /// keeps its own scratch, outputs and status fence. One host wait covers
    /// the whole group, so the GPU round trip is paid once, not per member.
    pub fn compute_resident_group<'a>(
        batches: impl IntoIterator<Item = &'a mut GpuPreparedAdjacency>,
    ) -> Result<GpuResidentAdjacencyGroup<'a>> {
        let batches: Vec<_> = batches.into_iter().collect();
        let first = batches.first().ok_or(GpuAdjacencyError::EmptyGroup)?;
        first.device.check_device()?;
        if let Some(index) = batches
            .iter()
            .position(|batch| !batch.device.same_device(&first.device))
        {
            return Err(GpuAdjacencyError::ForeignGroupMember { index });
        }
        let mut encoder =
            first
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("GPU adjacency group build"),
                });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GPU adjacency group build stages"),
            timestamp_writes: None,
        });
        for batch in &batches {
            batch.encode_stages(&mut pass);
        }
        drop(pass);
        for batch in &batches {
            encoder.copy_buffer_to_buffer(&batch.buffers[7], 0, &batch.completion, 0, 16);
        }
        let submission = first.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentAdjacencyGroup {
            batches,
            submission: Some(submission),
            statuses: None,
        })
    }

    fn encode_stages(&self, pass: &mut wgpu::ComputePass<'_>) {
        for stage in &self.stages {
            pass.set_pipeline(&self.pipelines[stage.pipeline]);
            pass.set_bind_group(0, &stage.bindings, &[]);
            pass.dispatch_workgroups(stage.groups[0], stage.groups[1], 1);
        }
    }

    /// Validate a status fence against this prepared source.
    fn status_counts(&self, status: Option<[u32; 4]>) -> Result<(u32, u32)> {
        self.device.check_device()?;
        let [code, edges, uses, capacity] = status.ok_or(GpuAdjacencyError::InvalidStatus)?;
        if uses != self.uses
            || capacity != self.capacity
            || edges > uses
            || (uses > 0 && edges == 0)
        {
            return Err(GpuAdjacencyError::InvalidStatus);
        }
        match code {
            1 if edges <= capacity => Ok((edges, uses)),
            2 if edges > capacity => Err(GpuAdjacencyError::OutputQuota {
                required: edges,
                capacity,
            }),
            _ => Err(GpuAdjacencyError::InvalidStatus),
        }
    }

    fn output_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) {
        (&self.buffers[4], &self.buffers[5], &self.buffers[6])
    }

    async fn download_output(&self, edges: u32, uses: u32) -> Result<GpuEdgeFaceCsr> {
        let layout = DownloadLayout::new(edges, uses)?;
        if layout.fits(self.device.raw_limits().max_buffer_size) {
            match download_csr(&self.device, &self.buffers[4..7], layout).await? {
                CombinedDownload::Complete(csr) => return Ok(csr),
                CombinedDownload::AllocationOutOfMemory => {}
            }
        }
        // A device may accept each output separately but not their concatenation.
        // Preserve that supported domain with the original separate-copy path,
        // also when the larger single staging allocation runs out of memory.
        let edge_words =
            download_words(&self.device, &self.buffers[4], u64::from(edges) * 2).await?;
        let offset_words =
            download_words(&self.device, &self.buffers[5], (u64::from(edges) + 1) * 2).await?;
        let face_ids = download_words(&self.device, &self.buffers[6], u64::from(uses)).await?;
        let mut pairs = reserve(edges as usize)?;
        pairs.extend(edge_words.chunks_exact(2).map(|p| [p[0], p[1]]));
        let mut offsets = reserve(edges as usize + 1)?;
        offsets.extend(
            offset_words
                .chunks_exact(2)
                .map(|p| u64::from(p[0]) | (u64::from(p[1]) << 32)),
        );
        Ok(GpuEdgeFaceCsr {
            edges: pairs,
            offsets,
            face_ids,
        })
    }
}

/// One submission of N member builds. Every member's output is exposed only
/// after the group's status fences are read; a failed member (for example an
/// output quota) fails the group wait but leaves the other members readable.
pub struct GpuResidentAdjacencyGroup<'a> {
    batches: Vec<&'a mut GpuPreparedAdjacency>,
    submission: Option<wgpu::SubmissionIndex>,
    statuses: Option<Vec<[u32; 4]>>,
}

impl GpuResidentAdjacencyGroup<'_> {
    pub fn len(&self) -> usize {
        self.batches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    /// Wait once for the whole submission, then read every member's fence.
    /// Returns the first member error, if any.
    pub async fn wait_retain(&mut self) -> Result<()> {
        let device = self.batches[0].device.clone();
        device.check_device()?;
        if self.statuses.is_none() {
            let mut receivers = Vec::with_capacity(self.batches.len());
            let mut guards = Vec::with_capacity(self.batches.len());
            for batch in &self.batches {
                let (sender, receiver) = oneshot::channel();
                batch
                    .completion
                    .slice(..16)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = sender.send(result);
                    });
                guards.push(UnmapOnDrop(&batch.completion));
                receivers.push(receiver);
            }
            // A retry after a failed wait has no submission left; it must
            // still poll so the new mapping callbacks fire.
            #[cfg(not(target_arch = "wasm32"))]
            match self.submission.take() {
                Some(submission) => device.finish_polled(submission)?,
                None => {
                    device
                        .raw_device()
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                }
            }
            #[cfg(target_arch = "wasm32")]
            let _ = self.submission.take();
            let mut statuses = Vec::with_capacity(self.batches.len());
            for (batch, receiver) in self.batches.iter().zip(receivers) {
                receiver
                    .await
                    .map_err(|_| {
                        GpuMeshAssetError::Execution("adjacency map callback dropped".into())
                    })?
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                device.check_device()?;
                let mapped = batch
                    .completion
                    .slice(..16)
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                let words: &[u32] = bytemuck::cast_slice(&mapped);
                statuses.push(
                    <[u32; 4]>::try_from(words).map_err(|_| GpuAdjacencyError::InvalidStatus)?,
                );
            }
            drop(guards);
            self.statuses = Some(statuses);
        }
        for member in 0..self.batches.len() {
            self.counts(member)?;
        }
        Ok(())
    }

    fn member(&self, member: usize) -> Result<&GpuPreparedAdjacency> {
        self.batches
            .get(member)
            .map(|batch| &**batch)
            .ok_or(GpuAdjacencyError::GroupMemberRange {
                member,
                len: self.batches.len(),
            })
    }

    /// Logical (unique edges, incidence uses) of one member.
    pub fn counts(&self, member: usize) -> Result<(u32, u32)> {
        let batch = self.member(member)?;
        let status = self
            .statuses
            .as_ref()
            .and_then(|statuses| statuses.get(member).copied());
        batch.status_counts(status)
    }

    /// (edge pairs, E+1 u64 low/high-word offsets, 3F source face IDs) of one
    /// member, with the same layout as [`GpuResidentAdjacency::buffers`].
    pub fn buffers(&self, member: usize) -> Result<(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer)> {
        self.counts(member)?;
        Ok(self.member(member)?.output_buffers())
    }

    /// Download every member's CSR in member order.
    pub async fn download_all(mut self) -> Result<Vec<GpuEdgeFaceCsr>> {
        self.wait_retain().await?;
        let mut outputs = Vec::with_capacity(self.batches.len());
        for member in 0..self.batches.len() {
            let (edges, uses) = self.counts(member)?;
            outputs.push(self.batches[member].download_output(edges, uses).await?);
        }
        Ok(outputs)
    }
}

/// Successful output is exposed only after an explicit status fence. Borrowed
/// buffers are for read-only consumption; do not clone or mutate their storage.
pub struct GpuResidentAdjacency<'a> {
    batch: &'a mut GpuPreparedAdjacency,
    submission: Option<wgpu::SubmissionIndex>,
    status: Option<[u32; 4]>,
}
impl GpuResidentAdjacency<'_> {
    pub async fn wait_retain(&mut self) -> Result<()> {
        self.batch.device.check_device()?;
        if self.status.is_none() {
            self.status = Some(
                read_words(
                    &self.batch.device,
                    &self.batch.completion,
                    4,
                    self.submission.take(),
                )
                .await?
                .try_into()
                .map_err(|_| GpuAdjacencyError::InvalidStatus)?,
            );
        }
        self.counts().map(|_| ())
    }
    /// Logical (unique edges, incidence uses), independent of allocation sizes.
    pub fn counts(&self) -> Result<(u32, u32)> {
        self.batch.status_counts(self.status)
    }
    /// (edge pairs, E+1 u64 low/high-word offsets, 3F source face IDs).
    /// Buffers can contain spare capacity; use `counts` for logical lengths.
    /// This prototype requires the host status fence in `wait_retain`; it does
    /// not yet expose fully asynchronous device-status-gated chaining.
    pub fn buffers(&self) -> Result<(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer)> {
        self.counts()?;
        Ok(self.batch.output_buffers())
    }
    pub async fn download(mut self) -> Result<GpuEdgeFaceCsr> {
        self.wait_retain().await?;
        let (edges, uses) = self.counts()?;
        self.batch.download_output(edges, uses).await
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DownloadLayout {
    starts: [u64; 3],
    sizes: [u64; 3],
    total: u64,
}

impl DownloadLayout {
    fn new(edges: u32, uses: u32) -> Result<Self> {
        let overflow = || GpuMeshAssetError::IndexCapacity;
        let edge_bytes = u64::from(edges).checked_mul(8).ok_or_else(overflow)?;
        let offset_bytes = u64::from(edges)
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(overflow)?;
        let face_bytes = u64::from(uses).checked_mul(4).ok_or_else(overflow)?;
        let face_start = edge_bytes.checked_add(offset_bytes).ok_or_else(overflow)?;
        let total = face_start.checked_add(face_bytes).ok_or_else(overflow)?;
        Ok(Self {
            starts: [0, edge_bytes, face_start],
            sizes: [edge_bytes, offset_bytes, face_bytes],
            total,
        })
    }

    fn fits(self, max_buffer_size: u64) -> bool {
        self.total <= max_buffer_size
    }

    fn decode(self, words: &[u32]) -> Result<GpuEdgeFaceCsr> {
        let word_index = |bytes: u64| {
            usize::try_from(bytes / 4)
                .map_err(|_| GpuAdjacencyError::Gpu(GpuMeshAssetError::IndexCapacity))
        };
        if words.len() != word_index(self.total)? {
            return Err(GpuAdjacencyError::InvalidStatus);
        }
        let offset_start = word_index(self.starts[1])?;
        let face_start = word_index(self.starts[2])?;
        let mut edges = reserve(offset_start / 2)?;
        let mut offsets = reserve((face_start - offset_start) / 2)?;
        let mut face_ids = reserve(words.len() - face_start)?;
        // Decode directly from the mapped staging view; no intermediate word
        // vectors or bytemuck u64 alignment assumptions for the CSR channels.
        edges.extend(words[..offset_start].chunks_exact(2).map(|p| [p[0], p[1]]));
        offsets.extend(
            words[offset_start..face_start]
                .chunks_exact(2)
                .map(|p| u64::from(p[0]) | (u64::from(p[1]) << 32)),
        );
        face_ids.extend_from_slice(&words[face_start..]);
        Ok(GpuEdgeFaceCsr {
            edges,
            offsets,
            face_ids,
        })
    }
}

enum CombinedDownload {
    Complete(GpuEdgeFaceCsr),
    AllocationOutOfMemory,
}

async fn download_csr(
    device: &GpuMeshDevice,
    sources: &[wgpu::Buffer],
    layout: DownloadLayout,
) -> Result<CombinedDownload> {
    device.check_device()?;
    let memory = device
        .raw_device()
        .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let staging = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("adjacency combined explicit download"),
        size: layout.total,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    match memory.pop().await {
        Some(wgpu::Error::OutOfMemory { .. }) => {
            // Release the failed combined allocation before trying smaller
            // buffers. A lost device is not an allocation fallback condition.
            drop(staging);
            device.check_device()?;
            return Ok(CombinedDownload::AllocationOutOfMemory);
        }
        Some(error) => return Err(GpuMeshAssetError::Execution(error.to_string()).into()),
        None => device.check_device()?,
    }
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    for (i, source) in sources.iter().enumerate() {
        if layout.sizes[i] > 0 {
            encoder.copy_buffer_to_buffer(source, 0, &staging, layout.starts[i], layout.sizes[i]);
        }
    }
    let submission = device.raw_queue().submit([encoder.finish()]);
    read_words_with(device, &staging, layout.total, Some(submission), |words| {
        layout.decode(words)
    })
    .await
    .map(CombinedDownload::Complete)
}

fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "adjacency CPU download",
        })?;
    Ok(values)
}
struct UnmapOnDrop<'a>(&'a wgpu::Buffer);
impl Drop for UnmapOnDrop<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}
async fn read_words(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    count: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> Result<Vec<u32>> {
    let bytes = count
        .checked_mul(4)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    read_words_with(device, buffer, bytes, submission, |mapped| {
        let mut words =
            reserve(usize::try_from(count).map_err(|_| GpuMeshAssetError::IndexCapacity)?)?;
        words.extend_from_slice(mapped);
        Ok(words)
    })
    .await
}

async fn read_words_with<T>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    bytes: u64,
    submission: Option<wgpu::SubmissionIndex>,
    read: impl FnOnce(&[u32]) -> Result<T>,
) -> Result<T> {
    let slice = buffer.slice(..bytes);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _unmap = UnmapOnDrop(buffer);
    // Spin-poll (bounded) instead of a blocking wait: the wake-up of a
    // blocking fence wait costs more than these small builds.
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled(submission)?,
        None => {
            device
                .raw_device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("adjacency map callback dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    device.check_device()?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    read(bytemuck::cast_slice(&mapped))
}
async fn download_words(
    device: &GpuMeshDevice,
    source: &wgpu::Buffer,
    count: u64,
) -> Result<Vec<u32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = count
        .checked_mul(4)
        .ok_or(GpuMeshAssetError::IndexCapacity)?;
    device.check_device()?;
    let memory = device
        .raw_device()
        .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let staging = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("adjacency explicit download"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    if let Some(error) = memory.pop().await {
        return Err(GpuMeshAssetError::Execution(error.to_string()).into());
    }
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes);
    let submission = device.raw_queue().submit([encoder.finish()]);
    read_words(device, &staging, count, Some(submission)).await
}

impl crate::gpu_host_emit::sealed::EmitSource for GpuPreparedAdjacency {
    type Params = ();
    type Output = GpuEdgeFaceCsr;
    type Error = GpuAdjacencyError;

    fn emit_device(&self) -> &GpuMeshDevice {
        &self.device
    }

    fn emit_prepare(&mut self, (): ()) -> Result<()> {
        self.ensure_pack();
        Ok(())
    }

    fn emit_stage_count(&self) -> usize {
        self.stages.len() + self.pack.as_ref().map_or(0, |pack| pack.passes.len())
    }

    fn emit_stage(&self, pass: &mut wgpu::ComputePass<'_>, stage: usize, _group: usize) {
        if let Some(index) = stage.checked_sub(self.stages.len()) {
            let pack = self.pack.as_ref().expect("pack stage");
            let (pipeline, bindings, groups) = &pack.passes[index];
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
            return;
        }
        let stage = &self.stages[stage];
        pass.set_pipeline(&self.pipelines[stage.pipeline]);
        pass.set_bind_group(0, &stage.bindings, &[]);
        pass.dispatch_workgroups(stage.groups[0], stage.groups[1], 1);
    }

    /// The build status, plus the pack's wide flag when packing.
    fn emit_status(&self) -> crate::gpu_host_emit::sealed::Region<'_> {
        match &self.pack {
            Some(pack) => (&pack.status, 0, 20),
            None => (&self.buffers[7], 0, 16),
        }
    }

    fn emit_count(&self, status: &[u32]) -> Result<u64> {
        let (build, flags) = match status.len() {
            4 => (status, 0),
            5 => (&status[..4], status[4]),
            _ => return Err(GpuAdjacencyError::InvalidStatus),
        };
        let build = <[u32; 4]>::try_from(build).map_err(|_| GpuAdjacencyError::InvalidStatus)?;
        let edges = u64::from(self.status_counts(Some(build))?.0);
        Ok(if flags != 0 { edges | EMIT_WIDE } else { edges })
    }

    /// Closed manifold sources have exactly 3F/2 unique edges.
    fn emit_initial_hint(&self) -> u64 {
        u64::from(self.uses / 2 + self.uses / 32)
    }

    fn emit_max_hint(&self) -> u64 {
        let wide = if self.pack.is_some() { EMIT_WIDE } else { 0 };
        u64::from(self.capacity) | wide
    }

    /// Packed: u8 face counts, u16 low-vertex edge counts and u16 vertex
    /// deltas for `hint` edges. Wide: edge pairs and u64 offsets. Then the 3F
    /// face IDs.
    fn emit_regions(&self, hint: u64) -> Vec<crate::gpu_host_emit::sealed::Region<'_>> {
        let uses = u64::from(self.uses) * 4;
        if let Some(pack) = self.pack.as_ref().filter(|_| hint & EMIT_WIDE == 0) {
            // The packed streams hold `capacity` edges.
            let hint = hint.min(u64::from(self.capacity));
            let vertices = u64::from(self.vertex_count);
            return vec![
                (&pack.packed, 0, hint.div_ceil(4) * 4),
                (&pack.packed, pack.counts_base * 4, vertices.div_ceil(2) * 4),
                (&pack.packed, pack.deltas_base * 4, hint.div_ceil(2) * 4),
                (&self.buffers[6], 0, uses),
            ];
        }
        let hint = hint & !EMIT_WIDE;
        vec![
            (&self.buffers[4], 0, hint * 8),
            (&self.buffers[5], 0, (hint + 1) * 8),
            (&self.buffers[6], 0, uses),
        ]
    }

    fn emit_decode(
        &self,
        status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
    ) -> Result<GpuEdgeFaceCsr> {
        let count = count & !EMIT_WIDE;
        if status.len() == 5 && hint & EMIT_WIDE == 0 {
            let hint = hint.min(u64::from(self.capacity));
            return self.decode_packed(count as usize, hint as usize, payload);
        }
        let (count, hint) = (count as usize, (hint & !EMIT_WIDE) as usize);
        let offsets_start = hint * 2;
        let faces_start = offsets_start + (hint + 1) * 2;
        use crate::gpu_host_emit::{decode_pairs, decode_u64, decode_words};
        let edges = decode_pairs(&payload[..count * 2])?;
        let offsets = decode_u64(&payload[offsets_start..offsets_start + (count + 1) * 2])?;
        let uses = self.uses as usize;
        let face_ids = decode_words(&payload[faces_start..faces_start + uses])?;
        Ok(GpuEdgeFaceCsr {
            edges,
            offsets,
            face_ids,
        })
    }

    fn emit_decode_into(
        &self,
        status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
        output: &mut GpuEdgeFaceCsr,
    ) -> Result<()> {
        use crate::gpu_host_emit::map_into;
        let count = count & !EMIT_WIDE;
        if status.len() == 5 && hint & EMIT_WIDE == 0 {
            let hint = hint.min(u64::from(self.capacity));
            return self.decode_packed_into(count as usize, hint as usize, payload, output);
        }
        let (count, hint) = (count as usize, (hint & !EMIT_WIDE) as usize);
        let offsets_start = hint * 2;
        let faces_start = offsets_start + (hint + 1) * 2;
        let uses = self.uses as usize;
        let pairs: &[[u32; 2]] = bytemuck::cast_slice(&payload[..count * 2]);
        map_into(pairs, &mut output.edges, |pair| *pair)?;
        let words: &[[u32; 2]] =
            bytemuck::cast_slice(&payload[offsets_start..offsets_start + (count + 1) * 2]);
        map_into(words, &mut output.offsets, |p| u64::from(p[0]) | (u64::from(p[1]) << 32))?;
        map_into(&payload[faces_start..faces_start + uses], &mut output.face_ids, |w| *w)?;
        Ok(())
    }

    fn emit_host_eligible(&self, (): ()) -> bool {
        self.host_route && self.host_triangles.is_some()
    }

    fn emit_host(&self, (): (), into: Option<&mut GpuEdgeFaceCsr>) -> Result<Option<GpuEdgeFaceCsr>> {
        let triangles = self
            .host_triangles
            .as_deref()
            .ok_or(GpuAdjacencyError::Unsupported("host route above its cutoff"))?;
        match into {
            Some(output) => host_csr(triangles, self.capacity, output).map(|()| None),
            None => {
                let mut output = GpuEdgeFaceCsr::default();
                host_csr(triangles, self.capacity, &mut output)?;
                Ok(Some(output))
            }
        }
    }
}

impl GpuPreparedAdjacency {
    /// Whether host-emit frames of a source at or below
    /// [`ADJACENCY_HOST_ROUTE_MAX_TRIANGLES`] build the CSR on the CPU (the
    /// default; bit-identical) or always run on the GPU.
    pub fn set_host_emit_route(&mut self, enabled: bool) {
        self.host_route = enabled;
    }

    /// Selects the packed host-emit encoding (the default) or the wide one.
    /// Call only while no emit frame of this source is in flight.
    pub fn set_emit_packed(&mut self, packed: bool) {
        self.emit_packed = packed;
        if !packed {
            self.pack = None;
        }
    }

    /// Creates the pack passes on first use; devices whose limits do not fit
    /// them emit the wide layout.
    fn ensure_pack(&mut self) {
        use crate::gpu_host_emit::{pack_buffer, pack_fits, pack_passes};
        if !self.emit_packed || self.pack.is_some() {
            return;
        }
        let capacity = u64::from(self.capacity);
        let vertices = u64::from(self.vertex_count);
        let counts_base = capacity.div_ceil(4);
        let deltas_base = counts_base + vertices.div_ceil(2);
        let words = deltas_base + capacity.div_ceil(2);
        if !pack_fits(&self.device, words) {
            self.emit_packed = false;
            return;
        }
        let status = pack_buffer(&self.device, "adjacency emit pack status", 8);
        let packed = pack_buffer(&self.device, "adjacency emit packed CSR", words);
        let params = [
            1,
            self.vertex_count,
            4,
            0,
            counts_base as u32,
            deltas_base as u32,
            self.capacity,
            0,
        ];
        let (source, offsets, edges) = (&self.buffers[7], &self.buffers[5], &self.buffers[4]);
        let passes = pack_passes(
            &self.device,
            params,
            &[
                ("copy_status", 1, &[(0, source), (1, &status)]),
                ("edge_lengths", counts_base, &[(0, source), (1, &status), (2, offsets), (6, &packed)]),
                ("low_counts", vertices.div_ceil(2), &[(0, source), (1, &status), (3, edges), (6, &packed)]),
                ("edge_deltas", capacity.div_ceil(2), &[(0, source), (1, &status), (3, edges), (6, &packed)]),
            ],
        );
        let Some(passes) = passes else {
            self.emit_packed = false;
            return;
        };
        self.pack = Some(AdjacencyPack {
            status,
            packed,
            passes,
            counts_base,
            deltas_base,
        });
    }

    /// Rebuilds the CSR from the packed payload of `emit_regions(hint)`.
    fn decode_packed(&self, count: usize, hint: usize, payload: &[u32]) -> Result<GpuEdgeFaceCsr> {
        use crate::gpu_host_emit::{decode_words, parallel_fill, prefix_sums};
        let vertices = self.vertex_count as usize;
        let uses = self.uses as usize;
        let lengths_words = hint.div_ceil(4);
        let counts_words = vertices.div_ceil(2);
        let deltas_words = hint.div_ceil(2);
        if count > hint || payload.len() < lengths_words + counts_words + deltas_words + uses {
            return Err(GpuAdjacencyError::InvalidStatus);
        }
        let (lengths, rest) = payload.split_at(lengths_words);
        let (counts, rest) = rest.split_at(counts_words);
        let (deltas, faces) = rest.split_at(deltas_words);
        let lengths: &[u8] = bytemuck::cast_slice(lengths);
        let counts: &[u16] = bytemuck::cast_slice(counts);
        let deltas: &[u16] = bytemuck::cast_slice(deltas);
        let offsets = prefix_sums(count, |edge| u64::from(lengths[edge]))?;
        let starts = prefix_sums(vertices, |vertex| u64::from(counts[vertex]))?;
        if offsets[count] != uses as u64 || starts[vertices] != count as u64 {
            return Err(GpuAdjacencyError::InvalidStatus);
        }
        let edges = parallel_fill(count, 1 << 15, |first, out: &mut [[u32; 2]]| {
            // The low vertex of edge `first`: the last start at most `first`.
            let mut vertex = starts.partition_point(|&start| start <= first as u64) - 1;
            for (k, slot) in out.iter_mut().enumerate() {
                let edge = (first + k) as u64;
                while starts[vertex + 1] <= edge {
                    vertex += 1;
                }
                let low = vertex as u32;
                *slot = [low, low.wrapping_add(u32::from(deltas[first + k]))];
            }
        })?;
        // A contiguous copy of a bounded frame does not need Rayon jobs.
        let face_ids = if uses <= 1 << 18 {
            let mut face_ids = crate::gpu_host_emit::try_vec(uses)?;
            face_ids.extend_from_slice(&faces[..uses]);
            face_ids
        } else {
            decode_words(&faces[..uses])?
        };
        Ok(GpuEdgeFaceCsr {
            edges,
            offsets,
            face_ids,
        })
    }

    /// [`Self::decode_packed`] into reused vectors; identical values.
    fn decode_packed_into(
        &self,
        count: usize,
        hint: usize,
        payload: &[u32],
        output: &mut GpuEdgeFaceCsr,
    ) -> Result<()> {
        use crate::gpu_host_emit::{fill_into, map_into, prefix_sums_into};
        let vertices = self.vertex_count as usize;
        let uses = self.uses as usize;
        let lengths_words = hint.div_ceil(4);
        let counts_words = vertices.div_ceil(2);
        let deltas_words = hint.div_ceil(2);
        if count > hint || payload.len() < lengths_words + counts_words + deltas_words + uses {
            return Err(GpuAdjacencyError::InvalidStatus);
        }
        let (lengths, rest) = payload.split_at(lengths_words);
        let (counts, rest) = rest.split_at(counts_words);
        let (deltas, faces) = rest.split_at(deltas_words);
        let lengths: &[u8] = bytemuck::cast_slice(lengths);
        let counts: &[u16] = bytemuck::cast_slice(counts);
        let deltas: &[u16] = bytemuck::cast_slice(deltas);
        let mut starts = self
            .emit_starts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let total = prefix_sums_into(count, |edge| u64::from(lengths[edge]), |v| v, &mut output.offsets)?;
        let edges_total = prefix_sums_into(vertices, |vertex| u64::from(counts[vertex]), |v| v, &mut starts)?;
        if total != uses as u64 || edges_total != count as u64 {
            return Err(GpuAdjacencyError::InvalidStatus);
        }
        let starts = &*starts;
        fill_into(count, 1 << 15, &mut output.edges, |first, out: &mut [[u32; 2]]| {
            // The low vertex of edge `first`: the last start at most `first`.
            let mut vertex = starts.partition_point(|&start| start <= first as u64) - 1;
            for (k, slot) in out.iter_mut().enumerate() {
                let edge = (first + k) as u64;
                while starts[vertex + 1] <= edge {
                    vertex += 1;
                }
                let low = vertex as u32;
                *slot = [low, low.wrapping_add(u32::from(deltas[first + k]))];
            }
        })?;
        map_into(&faces[..uses], &mut output.face_ids, |w| *w)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{DownloadLayout, GpuEdgeFaceCsr, dispatch};

    #[test]
    fn combined_download_layout_and_device_limit_fallback() {
        let empty = DownloadLayout::new(0, 0).unwrap();
        assert_eq!(empty.starts, [0, 0, 8]);
        assert_eq!(empty.sizes, [0, 8, 0]);
        assert_eq!(empty.total, 8);
        assert_eq!(
            empty.decode(&[0, 0]).unwrap(),
            GpuEdgeFaceCsr {
                edges: vec![],
                offsets: vec![0],
                face_ids: vec![],
            }
        );
        let layout = DownloadLayout::new(2, 3).unwrap();
        assert_eq!(layout.starts, [0, 16, 40]);
        assert_eq!(layout.sizes, [16, 24, 12]);
        assert_eq!(layout.total, 52);
        assert!(layout.fits(52));
        assert!(!layout.fits(51));
        // Every separate output fits 24 bytes; concatenation must fall back.
        assert!(layout.sizes.into_iter().all(|size| size <= 24));
        assert!(!layout.fits(24));
        assert_eq!(
            layout
                .decode(&[0, 1, 2, 2, 0, 0, 2, 0, 3, 0, 0, 0, 0])
                .unwrap(),
            GpuEdgeFaceCsr {
                edges: vec![[0, 1], [2, 2]],
                offsets: vec![0, 2, 3],
                face_ids: vec![0, 0, 0],
            }
        );
        assert!(layout.decode(&[0; 12]).is_err());
        assert!(layout.decode(&[0; 14]).is_err());
        let maximum = DownloadLayout::new(u32::MAX, u32::MAX).unwrap();
        assert_eq!(maximum.total, u64::from(u32::MAX) * 20 + 8);
        assert_eq!(maximum.starts[2], u64::from(u32::MAX) * 16 + 8);
    }

    #[test]
    fn checked_two_dimensional_dispatch() {
        assert_eq!(dispatch(0, 65535).unwrap(), [1, 1]);
        assert_eq!(dispatch(128, 65535).unwrap(), [1, 1]);
        assert_eq!(dispatch(129, 65535).unwrap(), [2, 1]);
        assert_eq!(dispatch(65535 * 128, 65535).unwrap(), [65535, 1]);
        assert_eq!(dispatch(65535 * 128 + 1, 65535).unwrap(), [65535, 2]);
        assert!(dispatch(1, 0).is_err());
        assert!(dispatch(513, 2).is_err());
        assert!(dispatch(u32::MAX, 65535).is_err());
    }
}
