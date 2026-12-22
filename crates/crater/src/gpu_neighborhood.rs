//! Exact GPU-resident, all-vertex within-two-hop neighbor ID sets.
//!
//! Connectivity is prepared on CPU with [`VertexNeighborhoodIndex`] and uploaded
//! once. Each execution recomputes sorted, unique source IDs, excluding the
//! center. Open/non-manifold connectivity and isolated vertices are retained.
//! This is not a Boolean operation, general k-ring query, or hop-distance API.
//! Only a 32-byte completion/status record is read back unless explicitly asked
//! to download the sets. Work-limit failures require an explicit CPU retry;
//! partial GPU output is never exposed as a successful result.

use futures_channel::oneshot;
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::{
    KRingNeighborhoods, KRingSelection, VertexNeighborhoodIndex,
    gpu_asset::{GpuMeshAssetError, GpuMeshDevice},
};

const MAX_VERTICES: u32 = 4_000_000;
const MAX_MERGE_STEPS: u32 = 262_144;
const CRLF: &str = "\r\n";
/// Merged IDs retained per center by the optional merge scratch.
const MERGE_SCRATCH_IDS: u32 = 32;
const SCRATCH_STUB: &str = "// MERGE_SCRATCH_BEGIN
const MERGE_SCRATCH: u32 = 0u;
fn scratch_store(index: u32, id: u32) {}
fn scratch_load(index: u32) -> u32 { return 0u; }
// MERGE_SCRATCH_END";
const SCRATCH_STORE: &str = "const MERGE_SCRATCH: u32 = 32u;
@group(0) @binding(9) var<storage, read_write> scratch: array<u32>;
fn scratch_store(index: u32, id: u32) { scratch[index] = id; }
fn scratch_load(index: u32) -> u32 { return scratch[index]; }";
const ENTRIES: [&str; 10] = [
    "init_status",
    "count",
    "scan_blocks",
    "scan_block_totals",
    "add_block_offsets",
    "finalize_status",
    "fill",
    "heavy_count",
    "heavy_fill",
    "small_all",
];
/// Execution order of `ENTRIES`; the heavy passes run only with heavy rows.
const DISPATCH_ORDER: [usize; 10] = [0, 1, 7, 2, 3, 4, 5, 6, 8, SMALL_ALL];
/// Single-dispatch path for sources of at most `SMALL_MAX_VERTICES` vertices.
const SMALL_ALL: usize = 9;
const SMALL_MAX_VERTICES: u32 = 4096;
const HEAVY_COUNT: usize = 7;
const HEAVY_FILL: usize = 8;
/// Rows built by the workgroup bitmap instead of a one-thread heap merge:
/// more lists than the 16-slot local heap holds, or many candidate entries.
const HEAVY_MIN_LISTS: u64 = 17;
const HEAVY_MIN_ENTRIES: u64 = 128;
/// Workgroup bytes of the heavy kernels (bitmap, prefixes and broadcasts).
const HEAVY_WORKGROUP_BYTES: u32 = 2048 * 4 + 64 * 4 + 64;

/// Explicit output and per-row work budgets; neither is silently increased.
#[derive(Clone, Copy, Debug)]
pub struct GpuNeighborhoodOptions {
    /// Opt into a 16-slot function-local heap for low-valence rows. High-valence
    /// rows still use the general heap. This is a performance choice, not a
    /// correctness/domain restriction; it can regress small workloads/devices.
    pub local_heap: bool,
    /// Maximum total neighbor IDs across all source vertices.
    pub output_capacity: u32,
    /// Budget per row, independently applied to count and fill. At most 262144.
    /// Zero is legal, but every nonempty vertex batch then fails with WorkLimit.
    /// This bounds algorithmic work, not execution time on every GPU.
    pub max_merge_steps: u32,
    /// Retain up to 32 merged IDs per center from the counting pass so the
    /// fill pass copies them instead of merging again (larger rows still
    /// merge again). Output, failures and work budgets are unchanged. Costs
    /// 128 bytes per vertex and a ninth storage binding; prepare rejects it
    /// with `InvalidConfiguration` on devices without that binding.
    pub merge_scratch: bool,
}

#[derive(Debug, Error)]
pub enum GpuNeighborhoodError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error("invalid GPU neighborhood configuration: {0}")]
    InvalidConfiguration(&'static str),
    #[error("invalid CPU neighborhood upload: {0}")]
    InvalidUpload(&'static str),
    #[error("GPU neighborhood work budget exceeded at center {center}")]
    WorkLimit { center: u32 },
    #[error(
        "GPU neighborhood output at center {center} requires {required} IDs, capacity {capacity}"
    )]
    OutputQuota {
        center: u32,
        required: u64,
        capacity: u32,
    },
    #[error("GPU neighborhood result is incomplete or has invalid status")]
    InvalidStatus,
    #[error("GPU neighborhood group is empty")]
    EmptyGroup,
    #[error("GPU neighborhood group member {index} belongs to a different device")]
    ForeignGroupMember { index: usize },
    #[error("GPU neighborhood group member {member} is out of range for {len} members")]
    GroupMemberRange { member: usize, len: usize },
}

type Result<T> = std::result::Result<T, GpuNeighborhoodError>;

/// CPU-visible CSR ID sets, returned only by an explicit download.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuVertexNeighborhoodSets {
    pub offsets: Vec<u32>,
    pub vertices: Vec<u32>,
}

/// Immutable uploaded adjacency and reusable count/scan/merge/output storage.
/// A resident handle exclusively borrows this batch, preventing another query
/// from overwriting its output. Allocation reuse is not result caching.
pub struct GpuPreparedVertexNeighborhoods {
    device: GpuMeshDevice,
    buffers: [wgpu::Buffer; 9],
    /// Keeps the optional merge scratch alive with its bind group.
    _scratch: Option<wgpu::Buffer>,
    completion: wgpu::Buffer,
    download_staging: Option<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    pipelines: [wgpu::ComputePipeline; ENTRIES.len()],
    vertex_count: u32,
    options: GpuNeighborhoodOptions,
    groups: u32,
    heavy_rows: u32,
    /// Small enough for `small_all`: in a group of several members, one
    /// 256-invocation workgroup runs every stage. A single query (or a group
    /// of one) keeps the multi-pass path,
    /// which spreads one source over many SMs and is faster on its own.
    fusable: bool,
    resident_bytes: u64,
    upload_offsets: Vec<u32>,
    emit_packed: bool,
    pack: Option<NeighborhoodPack>,
}

/// Packed host-emit encoding of the ID sets (`shaders/gpu_host_pack.wgsl`):
/// u16 row lengths and every ID as an i16 offset from its center vertex. A
/// value outside its field sets a flag and that frame is emitted wide.
struct NeighborhoodPack {
    status: wgpu::Buffer,
    packed: wgpu::Buffer,
    passes: Vec<crate::gpu_host_emit::PackPass>,
    deltas_base: u64,
}

/// Count-hint bit of a frame emitted in the wide layout.
const EMIT_WIDE: u64 = 1 << 63;

impl GpuMeshDevice {
    /// Prepare CPU-built exact source connectivity for repeated GPU execution.
    /// No CPU neighborhood results are computed or cached here.
    pub async fn prepare_vertex_neighborhoods(
        &self,
        index: &VertexNeighborhoodIndex,
        options: GpuNeighborhoodOptions,
    ) -> Result<GpuPreparedVertexNeighborhoods> {
        self.check_device()?;
        let n = u32::try_from(index.vertex_count())
            .map_err(|_| GpuNeighborhoodError::InvalidConfiguration("too many vertices"))?;
        if n > MAX_VERTICES || options.max_merge_steps > MAX_MERGE_STEPS {
            return Err(GpuNeighborhoodError::InvalidConfiguration(
                "vertex or work budget exceeds supported bound",
            ));
        }
        let mut edges = 0u32;
        for v in 0..n {
            edges = edges
                .checked_add(
                    index
                        .adjacent_vertices(v)
                        .expect("index owns all vertices")
                        .len() as u32,
                )
                .ok_or(GpuNeighborhoodError::InvalidConfiguration(
                    "adjacency exceeds u32",
                ))?;
        }
        let heap_entries =
            edges
                .checked_add(n)
                .ok_or(GpuNeighborhoodError::InvalidConfiguration(
                    "heap exceeds u32",
                ))?;
        let groups = n.div_ceil(64).max(1);
        let (heavy_flags, heavy) = select_heavy_rows(index, n, &options, self.raw_limits());
        let sizes = [
            16,
            (u64::from(n) + 1 + heavy_flags.len() as u64 + heavy.len() as u64) * 4,
            u64::from(edges).max(1) * 4,
            u64::from(heap_entries).max(1) * 8,
            u64::from(n).max(1) * 4,
            (u64::from(n) + 1) * 4,
            u64::from(groups) * 8,
            u64::from(options.output_capacity).max(1) * 4,
            32,
        ];
        check_limits(self.raw_limits(), &sizes, groups)?;
        let scratch_size = u64::from(n).max(1) * u64::from(MERGE_SCRATCH_IDS) * 4;
        if options.merge_scratch {
            let limits = self.raw_limits();
            if limits.max_storage_buffers_per_shader_stage < 9
                || limits.max_bindings_per_bind_group < 10
            {
                return Err(GpuNeighborhoodError::InvalidConfiguration(
                    "merge scratch needs a ninth storage binding",
                ));
            }
            let limit = limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size);
            if scratch_size > limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource: "neighborhood merge scratch",
                    required: scratch_size,
                    limit,
                }
                .into());
            }
        }
        let mut offsets = reserve(n as usize + 1 + heavy_flags.len() + heavy.len())?;
        let mut ids = reserve(edges as usize)?;
        offsets.push(0u32);
        for v in 0..n {
            ids.extend_from_slice(index.adjacent_vertices(v).expect("index owns all vertices"));
            offsets.push(ids.len() as u32);
        }
        // Heavy-row flags and IDs follow the CSR offsets (see the shader).
        offsets.extend_from_slice(&heavy_flags);
        offsets.extend_from_slice(&heavy);
        let device = self.raw_device();
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let params = [n, edges, options.output_capacity, options.max_merge_steps];
        let buffers = std::array::from_fn(|i| {
            let initial = match i {
                0 => Some(bytemuck::cast_slice(&params)),
                1 => Some(bytemuck::cast_slice(&offsets)),
                2 if !ids.is_empty() => Some(bytemuck::cast_slice(&ids)),
                _ => None,
            };
            let usage = if i == 0 {
                wgpu::BufferUsages::UNIFORM
            } else {
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC
            };
            let usage = if matches!(i, 5 | 7 | 8) {
                usage | wgpu::BufferUsages::COPY_DST
            } else {
                usage
            };
            #[cfg(test)]
            let usage = usage | wgpu::BufferUsages::COPY_DST;
            if let Some(contents) = initial {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("BoolCompute neighborhood input"),
                    contents,
                    usage,
                })
            } else {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute neighborhood storage"),
                    size: sizes[i],
                    usage,
                    mapped_at_creation: false,
                })
            }
        });
        let scratch = options.merge_scratch.then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute neighborhood merge scratch"),
                size: scratch_size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let completion = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute neighborhood completion"),
            size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let binding_count = if scratch.is_some() { 10 } else { 9 };
        let layout_entries: Vec<_> = (0..binding_count)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: i <= 2 }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("BoolCompute neighborhood layout"),
            entries: &layout_entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("BoolCompute neighborhood pipelines"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let source = include_str!("shaders/gpu_neighborhood.wgsl");
        let source = if scratch.is_some() {
            // Checkouts may convert line endings; match the stub on LF text.
            let source = source.replace(CRLF, "\n");
            assert_eq!(source.matches(SCRATCH_STUB).count(), 1, "scratch stub");
            source.replace(SCRATCH_STUB, SCRATCH_STORE)
        } else {
            source.to_owned()
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute exact within-two-hop query"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let constants = [("use_local_heap", if options.local_heap { 1.0 } else { 0.0 })];
        let pipelines = ENTRIES.map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: if matches!(entry, "count" | "fill" | "small_all") {
                        &constants
                    } else {
                        &[]
                    },
                    ..Default::default()
                },
                cache: None,
            })
        });
        let mut bindings: Vec<_> = (0..9)
            .map(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            })
            .collect();
        if let Some(scratch) = &scratch {
            bindings.push(wgpu::BindGroupEntry {
                binding: 9,
                resource: scratch.as_entire_binding(),
            });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute neighborhood bindings"),
            layout: &layout,
            entries: &bindings,
        });
        // Pop every scope before returning, including when more than one failed.
        // Remove all scopes synchronously before yielding: unrelated async
        // work on this device must not be captured by our remaining scopes.
        let internal_result = internal.pop();
        let memory_result = memory.pop();
        let validation_result = validation.pop();
        let internal_error = internal_result.await;
        let memory_error = memory_result.await;
        let validation_error = validation_result.await;
        if let Some(error) = internal_error.or(memory_error).or(validation_error) {
            return Err(GpuMeshAssetError::Execution(error.to_string()).into());
        }
        self.check_device()?;
        Ok(GpuPreparedVertexNeighborhoods {
            device: self.clone(),
            buffers,
            completion,
            download_staging: None,
            bind_group,
            pipelines,
            vertex_count: n,
            options,
            groups,
            heavy_rows: heavy.len() as u32,
            fusable: n <= SMALL_MAX_VERTICES
                && self.raw_limits().max_compute_invocations_per_workgroup >= 256
                && self.raw_limits().max_compute_workgroup_size_x >= 256,
            resident_bytes: sizes.iter().sum::<u64>()
                + 32
                + scratch.as_ref().map_or(0, wgpu::Buffer::size),
            _scratch: scratch,
            upload_offsets: Vec::new(),
            emit_packed: true,
            pack: None,
        })
    }
}

impl GpuPreparedVertexNeighborhoods {
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }
    /// Allocated input, scratch, output, status and lazy download staging bytes
    /// (not driver overhead). Resident-only execution allocates no full readback.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes + self.download_staging.as_ref().map_or(0, wgpu::Buffer::size)
    }

    /// Copies caller-computed CPU ID sets into the same resident CSR destination
    /// as [`Self::compute_resident`]. This is explicitly CPU-assisted transport,
    /// not a GPU query. No CPU result is retained or cached. Input data is copied
    /// before this method returns, so the caller can immediately drop its result.
    ///
    /// Vertex count, within-two-hop metadata, center exclusion and capacity are
    /// checked before any queue writes. Private CPU CSR invariants supply sorted,
    /// in-range IDs. This method does not recompute membership: the caller must
    /// supply results for the desired source connectivity. The GPU work budget
    /// does not restrict an explicit CPU-computed upload.
    pub fn upload_cpu_sets_resident(
        &mut self,
        input: &KRingNeighborhoods,
    ) -> Result<GpuResidentVertexNeighborhoods<'_>> {
        self.device.check_device()?;
        if input.rings != 2 || input.selection != KRingSelection::Within {
            return Err(GpuNeighborhoodError::InvalidUpload(
                "expected within-two-hop sets",
            ));
        }
        let mut offsets = std::mem::take(&mut self.upload_offsets);
        offsets.clear();
        let reserved = offsets.try_reserve_exact(input.packed_offsets().len());
        if reserved.is_err() {
            self.upload_offsets = offsets;
            return Err(GpuMeshAssetError::Allocation {
                resource: "CPU-upload neighborhood offsets",
            }
            .into());
        }
        offsets.extend(input.packed_offsets().iter().map(|&offset| offset as u32));
        let result = self.upload_sets_checked(&offsets, input.packed_neighbor_vertices());
        self.upload_offsets = offsets;
        result?;
        Ok(self.finish_upload(input.entry_count() as u32))
    }

    /// Copies caller-owned within-two-hop sets, given as CSR slices, into the
    /// same resident destination as [`Self::compute_resident`]. This lets any
    /// CPU producer return its result to the GPU without first converting it
    /// into [`KRingNeighborhoods`]. Rows must be sorted ascending, as every
    /// consumer of the resident sets assumes; this checks the CSR shape, ID
    /// range, center exclusion and output quota, but not that the sets are the
    /// correct neighborhoods of this prepared source.
    pub fn upload_sorted_sets_resident(
        &mut self,
        offsets: &[u32],
        neighbors: &[u32],
    ) -> Result<GpuResidentVertexNeighborhoods<'_>> {
        self.device.check_device()?;
        self.upload_sets_checked(offsets, neighbors)?;
        Ok(self.finish_upload(neighbors.len() as u32))
    }

    /// Validates CPU sets and writes them; nothing is written on rejection.
    fn upload_sets_checked(&mut self, offsets: &[u32], neighbors: &[u32]) -> Result<()> {
        let n = self.vertex_count;
        if offsets.len() != n as usize + 1 {
            return Err(GpuNeighborhoodError::InvalidUpload(
                "source vertex count differs",
            ));
        }
        if offsets[0] != 0
            || offsets[n as usize] as usize != neighbors.len()
            || offsets.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(GpuNeighborhoodError::InvalidUpload(
                "offsets must start at zero, ascend and end at the ID count",
            ));
        }
        if neighbors.iter().any(|&id| id >= n) {
            return Err(GpuNeighborhoodError::InvalidUpload(
                "neighbor ID out of range",
            ));
        }
        // Validate first; a rejected upload must leave the resident destination
        // untouched.
        for center in 0..n {
            let row = &neighbors
                [offsets[center as usize] as usize..offsets[center as usize + 1] as usize];
            if row.binary_search(&center).is_ok() {
                return Err(GpuNeighborhoodError::InvalidUpload(
                    "source center must be excluded",
                ));
            }
            let end = offsets[center as usize + 1];
            if u64::from(end) > u64::from(self.options.output_capacity) {
                return Err(GpuNeighborhoodError::OutputQuota {
                    center,
                    required: u64::from(end),
                    capacity: self.options.output_capacity,
                });
            }
        }
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.buffers[5], 0, bytemuck::cast_slice(offsets));
        if !neighbors.is_empty() {
            queue.write_buffer(&self.buffers[7], 0, bytemuck::cast_slice(neighbors));
        }
        Ok(())
    }

    fn finish_upload(&mut self, count: u32) -> GpuResidentVertexNeighborhoods<'_> {
        let queue = self.device.raw_queue();
        queue.write_buffer(
            &self.buffers[8],
            0,
            bytemuck::cast_slice(&[0, u32::MAX, 0, 0, count, 0, 1, 0]),
        );
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute CPU neighborhood upload completion"),
                });
        encoder.copy_buffer_to_buffer(&self.buffers[8], 0, &self.completion, 0, 32);
        let submission = queue.submit([encoder.finish()]);
        GpuResidentVertexNeighborhoods {
            batch: self,
            submission: Some(submission),
            status: None,
        }
    }

    pub fn compute_resident(&mut self) -> Result<GpuResidentVertexNeighborhoods<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute exact neighborhood execution"),
                });
        self.encode(&mut encoder);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentVertexNeighborhoods {
            batch: self,
            submission: Some(submission),
            status: None,
        })
    }

    /// Query every member in ONE command buffer and submission. Members are
    /// independently prepared batches on the same device; each keeps its own
    /// storage and status. One host wait covers the group, so the GPU round
    /// trip is paid once instead of per member.
    pub fn compute_resident_group<'a>(
        batches: impl IntoIterator<Item = &'a mut GpuPreparedVertexNeighborhoods>,
    ) -> Result<GpuResidentNeighborhoodGroup<'a>> {
        let batches: Vec<_> = batches.into_iter().collect();
        let first = batches.first().ok_or(GpuNeighborhoodError::EmptyGroup)?;
        first.device.check_device()?;
        if let Some(index) = batches
            .iter()
            .position(|batch| !batch.device.same_device(&first.device))
        {
            return Err(GpuNeighborhoodError::ForeignGroupMember { index });
        }
        let mut encoder =
            first
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute exact neighborhood group execution"),
                });
        // Record stage by stage across members: members use disjoint buffers,
        // so the dispatches of one stage need no barrier between each other,
        // only before the next stage. A group of one keeps the multi-pass
        // path, like a single query (Small: 0.20 instead of 0.41 ms).
        let fuse = batches.len() > 1;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute exact neighborhood group stages"),
                timestamp_writes: None,
            });
            for i in DISPATCH_ORDER {
                for batch in &batches {
                    batch.encode_stage(&mut pass, i, fuse && batch.fusable);
                }
            }
        }
        for batch in &batches {
            encoder.copy_buffer_to_buffer(&batch.buffers[8], 0, &batch.completion, 0, 32);
        }
        let submission = first.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentNeighborhoodGroup {
            batches,
            submission: Some(submission),
            statuses: None,
        })
    }

    /// Record every pass of one query plus its status copy.
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        // One pass: dispatches remain ordered with storage barriers between
        // them, without a pass boundary per stage.
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("BoolCompute exact neighborhood stages"),
            timestamp_writes: None,
        });
        for i in DISPATCH_ORDER {
            self.encode_stage(&mut pass, i, false);
        }
        drop(pass);
        encoder.copy_buffer_to_buffer(&self.buffers[8], 0, &self.completion, 0, 32);
    }

    /// Record one stage (`ENTRIES[i]`) of this query, if it has any work.
    fn encode_stage(&self, pass: &mut wgpu::ComputePass<'_>, i: usize, fused: bool) {
        if fused != (i == SMALL_ALL) {
            return;
        }
        let groups = match i {
            SMALL_ALL => 1,
            0 | 3 | 5 => 1,
            HEAVY_COUNT | HEAVY_FILL => self.heavy_rows,
            _ => self.groups,
        };
        if groups == 0 {
            return;
        }
        pass.set_pipeline(&self.pipelines[i]);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
}

/// One submission of N member queries. Member results are exposed only after
/// the group's status records are read; a failed member (work limit or
/// quota) fails the group wait while the other members stay readable.
pub struct GpuResidentNeighborhoodGroup<'a> {
    batches: Vec<&'a mut GpuPreparedVertexNeighborhoods>,
    submission: Option<wgpu::SubmissionIndex>,
    statuses: Option<Vec<[u32; 8]>>,
}

impl GpuResidentNeighborhoodGroup<'_> {
    pub fn len(&self) -> usize {
        self.batches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    /// Wait once for the whole submission, then read every member's status.
    /// Returns the first member error, if any. Repeated waits are idempotent.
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
                    .slice(..32)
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
                        GpuMeshAssetError::Execution("neighborhood map callback dropped".into())
                    })?
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                device.check_device()?;
                let mapped = batch
                    .completion
                    .slice(..32)
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                let words: &[u32] = bytemuck::cast_slice(&mapped);
                statuses.push(
                    <[u32; 8]>::try_from(words).map_err(|_| GpuNeighborhoodError::InvalidStatus)?,
                );
            }
            drop(guards);
            self.statuses = Some(statuses);
        }
        for member in 0..self.batches.len() {
            self.output_count(member)?;
        }
        Ok(())
    }

    fn member(&self, member: usize) -> Result<&GpuPreparedVertexNeighborhoods> {
        self.batches.get(member).map(|batch| &**batch).ok_or(
            GpuNeighborhoodError::GroupMemberRange {
                member,
                len: self.batches.len(),
            },
        )
    }

    /// Logical neighbor-ID count of one member after a successful wait.
    pub fn output_count(&self, member: usize) -> Result<u32> {
        let batch = self.member(member)?;
        batch.device.check_device()?;
        let status = self
            .statuses
            .as_ref()
            .and_then(|statuses| statuses.get(member).copied())
            .ok_or(GpuNeighborhoodError::InvalidStatus)?;
        validate_status(status, batch.vertex_count, batch.options.output_capacity)
    }

    /// (N+1 CSR offsets, output-capacity IDs) of one member, with the same
    /// layout and read-only contract as [`GpuResidentVertexNeighborhoods::buffers`].
    pub fn buffers(&self, member: usize) -> Result<(&wgpu::Buffer, &wgpu::Buffer)> {
        self.output_count(member)?;
        let batch = self.member(member)?;
        Ok((&batch.buffers[5], &batch.buffers[7]))
    }

    /// Download every member's sets in member order.
    pub async fn download_all(mut self) -> Result<Vec<GpuVertexNeighborhoodSets>> {
        self.wait_retain().await?;
        let statuses = self
            .statuses
            .take()
            .ok_or(GpuNeighborhoodError::InvalidStatus)?;
        let mut outputs = Vec::with_capacity(self.batches.len());
        for (batch, status) in self.batches.into_iter().zip(statuses) {
            let resident = GpuResidentVertexNeighborhoods {
                batch,
                submission: None,
                status: Some(status),
            };
            outputs.push(resident.download().await?);
        }
        Ok(outputs)
    }
}

/// Pending or validated resident output, exclusively borrowing its storage.
pub struct GpuResidentVertexNeighborhoods<'a> {
    batch: &'a mut GpuPreparedVertexNeighborhoods,
    submission: Option<wgpu::SubmissionIndex>,
    status: Option<[u32; 8]>,
}

impl GpuResidentVertexNeighborhoods<'_> {
    /// Fence the operation and validate status. Repeated waits are idempotent.
    pub async fn wait_retain(&mut self) -> Result<()> {
        self.batch.device.check_device()?;
        if self.status.is_none() {
            let words = read_words(
                &self.batch.device,
                &self.batch.completion,
                8,
                self.submission.take(),
            )
            .await?;
            self.status = Some(
                words
                    .try_into()
                    .map_err(|_| GpuNeighborhoodError::InvalidStatus)?,
            );
        }
        self.output_count().map(|_| ())
    }

    /// Available only after a successful wait; both buffers are read-only to
    /// consumers. Never retain or mutate their storage beyond this handle.
    /// The tuple is (N+1 CSR offsets, output-capacity IDs); use output_count for
    /// the logical ID length, not the allocation size.
    pub fn buffers(&self) -> Result<(&wgpu::Buffer, &wgpu::Buffer)> {
        self.output_count()?;
        Ok((&self.batch.buffers[5], &self.batch.buffers[7]))
    }

    pub fn output_count(&self) -> Result<u32> {
        self.batch.device.check_device()?;
        let s = self.status.ok_or(GpuNeighborhoodError::InvalidStatus)?;
        validate_status(
            s,
            self.batch.vertex_count,
            self.batch.options.output_capacity,
        )
    }

    /// Explicit full readback; invalid/partial output cannot be downloaded.
    pub async fn download(mut self) -> Result<GpuVertexNeighborhoodSets> {
        self.wait_retain().await?;
        let count = self.output_count()?;
        let offset_count = self.batch.vertex_count + 1;
        let total_bytes = (u64::from(offset_count) + u64::from(count)) * 4;
        if total_bytes <= self.batch.device.raw_limits().max_buffer_size {
            // Allocate lazily only for explicit downloads. Reuse staging, not
            // query results, and copy both CSR arrays through one map/fence.
            if self
                .batch
                .download_staging
                .as_ref()
                .is_none_or(|buffer| buffer.size() < total_bytes)
            {
                let device = self.batch.device.raw_device();
                let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute reusable neighborhood download"),
                    size: total_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                if let Some(error) = memory.pop().await {
                    return Err(GpuMeshAssetError::Execution(error.to_string()).into());
                }
                self.batch.download_staging = Some(staging);
            }
            let staging = self
                .batch
                .download_staging
                .as_ref()
                .expect("allocated above");
            let device = &self.batch.device;
            let mut encoder = device
                .raw_device()
                .create_command_encoder(&Default::default());
            let offset_bytes = u64::from(offset_count) * 4;
            encoder.copy_buffer_to_buffer(&self.batch.buffers[5], 0, staging, 0, offset_bytes);
            if count != 0 {
                encoder.copy_buffer_to_buffer(
                    &self.batch.buffers[7],
                    0,
                    staging,
                    offset_bytes,
                    u64::from(count) * 4,
                );
            }
            let submission = device.raw_queue().submit([encoder.finish()]);
            return read_words_with(device, staging, total_bytes, Some(submission), |words| {
                let mut offsets = reserve(offset_count as usize)?;
                let mut vertices = reserve(count as usize)?;
                offsets.extend_from_slice(&words[..offset_count as usize]);
                vertices.extend_from_slice(&words[offset_count as usize..]);
                Ok(GpuVertexNeighborhoodSets { offsets, vertices })
            })
            .await;
        }
        // Retain support when the individual arrays fit but their combined
        // staging size exceeds the device's maximum single-buffer allocation.
        let offsets = download_words(
            &self.batch.device,
            &self.batch.buffers[5],
            self.batch.vertex_count + 1,
        )
        .await?;
        let vertices = download_words(&self.batch.device, &self.batch.buffers[7], count).await?;
        Ok(GpuVertexNeighborhoodSets { offsets, vertices })
    }
}

impl crate::gpu_host_emit::sealed::EmitSource for GpuPreparedVertexNeighborhoods {
    type Params = ();
    type Output = GpuVertexNeighborhoodSets;
    type Error = GpuNeighborhoodError;

    fn emit_device(&self) -> &GpuMeshDevice {
        &self.device
    }

    fn emit_prepare(&mut self, (): ()) -> Result<()> {
        self.ensure_pack();
        Ok(())
    }

    fn emit_stage_count(&self) -> usize {
        DISPATCH_ORDER.len() + self.pack.as_ref().map_or(0, |pack| pack.passes.len())
    }

    /// Groups of several members fuse small members, as
    /// [`GpuPreparedVertexNeighborhoods::compute_resident_group`] does.
    fn emit_stage(&self, pass: &mut wgpu::ComputePass<'_>, stage: usize, group: usize) {
        if let Some(index) = stage.checked_sub(DISPATCH_ORDER.len()) {
            let pack = self.pack.as_ref().expect("pack stage");
            let (pipeline, bindings, groups) = &pack.passes[index];
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
            return;
        }
        self.encode_stage(pass, DISPATCH_ORDER[stage], group > 1 && self.fusable);
    }

    /// The status record, plus the pack's wide flag when packing.
    fn emit_status(&self) -> crate::gpu_host_emit::sealed::Region<'_> {
        match &self.pack {
            Some(pack) => (&pack.status, 0, 36),
            None => (&self.buffers[8], 0, 32),
        }
    }

    fn emit_count(&self, status: &[u32]) -> Result<u64> {
        let (record, flags) = match status.len() {
            8 => (status, 0),
            9 => (&status[..8], status[8]),
            _ => return Err(GpuNeighborhoodError::InvalidStatus),
        };
        let record = <[u32; 8]>::try_from(record).map_err(|_| GpuNeighborhoodError::InvalidStatus)?;
        let count = u64::from(validate_status(
            record,
            self.vertex_count,
            self.options.output_capacity,
        )?);
        Ok(if flags != 0 { count | EMIT_WIDE } else { count })
    }

    fn emit_initial_hint(&self) -> u64 {
        (u64::from(self.vertex_count) * 20).min(u64::from(self.options.output_capacity))
    }

    fn emit_max_hint(&self) -> u64 {
        let wide = if self.pack.is_some() { EMIT_WIDE } else { 0 };
        u64::from(self.options.output_capacity) | wide
    }

    /// Packed: u16 row lengths, then i16 offsets of the first `hint` IDs.
    /// Wide: N+1 offsets, then the first `hint` IDs.
    fn emit_regions(&self, hint: u64) -> Vec<crate::gpu_host_emit::sealed::Region<'_>> {
        let rows = u64::from(self.vertex_count);
        if let Some(pack) = self.pack.as_ref().filter(|_| hint & EMIT_WIDE == 0) {
            let hint = hint.min(u64::from(self.options.output_capacity));
            return vec![
                (&pack.packed, 0, rows.div_ceil(2) * 4),
                (&pack.packed, pack.deltas_base * 4, hint.div_ceil(2) * 4),
            ];
        }
        let hint = hint & !EMIT_WIDE;
        vec![
            (&self.buffers[5], 0, (rows + 1) * 4),
            (&self.buffers[7], 0, hint * 4),
        ]
    }

    fn emit_decode(
        &self,
        status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
    ) -> Result<GpuVertexNeighborhoodSets> {
        use crate::gpu_host_emit::decode_words;
        let count = count & !EMIT_WIDE;
        if status.len() == 9 && hint & EMIT_WIDE == 0 {
            let hint = hint.min(u64::from(self.options.output_capacity));
            return self.decode_packed(count as usize, hint as usize, payload);
        }
        let offset_count = self.vertex_count as usize + 1;
        let offsets = decode_words(&payload[..offset_count])?;
        let vertices = decode_words(&payload[offset_count..offset_count + count as usize])?;
        Ok(GpuVertexNeighborhoodSets { offsets, vertices })
    }

    fn emit_decode_into(
        &self,
        status: &[u32],
        count: u64,
        hint: u64,
        payload: &[u32],
        output: &mut GpuVertexNeighborhoodSets,
    ) -> Result<()> {
        use crate::gpu_host_emit::map_into;
        let count = count & !EMIT_WIDE;
        if status.len() == 9 && hint & EMIT_WIDE == 0 {
            let hint = hint.min(u64::from(self.options.output_capacity));
            return self.decode_packed_into(count as usize, hint as usize, payload, output);
        }
        let offset_count = self.vertex_count as usize + 1;
        map_into(&payload[..offset_count], &mut output.offsets, |w| *w)?;
        map_into(
            &payload[offset_count..offset_count + count as usize],
            &mut output.vertices,
            |w| *w,
        )?;
        Ok(())
    }
}

impl GpuPreparedVertexNeighborhoods {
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
        let rows = u64::from(self.vertex_count);
        let capacity = u64::from(self.options.output_capacity);
        let deltas_base = rows.div_ceil(2);
        let words = deltas_base + capacity.div_ceil(2);
        if !pack_fits(&self.device, words) {
            self.emit_packed = false;
            return;
        }
        let status = pack_buffer(&self.device, "neighborhood emit pack status", 12);
        let packed = pack_buffer(&self.device, "neighborhood emit packed sets", words);
        let params = [
            4,
            self.vertex_count,
            8,
            0,
            0,
            deltas_base as u32,
            self.options.output_capacity,
            0,
        ];
        let (source, offsets, ids) = (&self.buffers[8], &self.buffers[5], &self.buffers[7]);
        let passes = pack_passes(
            &self.device,
            params,
            &[
                ("copy_status", 1, &[(0, source), (1, &status)]),
                ("row_lengths", rows.div_ceil(2), &[(1, &status), (4, offsets), (6, &packed)]),
                (
                    "row_deltas",
                    capacity.div_ceil(2),
                    &[(0, source), (1, &status), (4, offsets), (5, ids), (6, &packed)],
                ),
            ],
        );
        let Some(passes) = passes else {
            self.emit_packed = false;
            return;
        };
        self.pack = Some(NeighborhoodPack {
            status,
            packed,
            passes,
            deltas_base,
        });
    }

    /// Rebuilds the sets from the packed payload of `emit_regions(hint)`.
    fn decode_packed(
        &self,
        count: usize,
        hint: usize,
        payload: &[u32],
    ) -> Result<GpuVertexNeighborhoodSets> {
        use crate::gpu_host_emit::{parallel_fill, prefix_sums};
        let rows = self.vertex_count as usize;
        let lengths_words = rows.div_ceil(2);
        if count > hint || payload.len() < lengths_words + hint.div_ceil(2) {
            return Err(GpuNeighborhoodError::InvalidStatus);
        }
        let (lengths, deltas) = payload.split_at(lengths_words);
        let lengths: &[u16] = bytemuck::cast_slice(lengths);
        let deltas: &[i16] = bytemuck::cast_slice(deltas);
        let starts = prefix_sums(rows, |row| u64::from(lengths[row]))?;
        if starts[rows] != count as u64 {
            return Err(GpuNeighborhoodError::InvalidStatus);
        }
        let offsets = parallel_fill(rows + 1, 1 << 15, |first, out: &mut [u32]| {
            for (k, slot) in out.iter_mut().enumerate() {
                *slot = starts[first + k] as u32;
            }
        })?;
        let vertices = parallel_fill(count, 1 << 15, |first, out: &mut [u32]| {
            // The row of entry `first`: the last start at most `first`.
            let mut row = starts.partition_point(|&start| start <= first as u64) - 1;
            for (k, slot) in out.iter_mut().enumerate() {
                let entry = (first + k) as u64;
                while starts[row + 1] <= entry {
                    row += 1;
                }
                *slot = (row as u32).wrapping_add_signed(i32::from(deltas[first + k]));
            }
        })?;
        Ok(GpuVertexNeighborhoodSets { offsets, vertices })
    }

    /// [`Self::decode_packed`] into reused vectors; identical values. The
    /// u32 row offsets double as the row starts once their u64 total is
    /// checked against `count` (so no running total exceeds u32).
    fn decode_packed_into(
        &self,
        count: usize,
        hint: usize,
        payload: &[u32],
        output: &mut GpuVertexNeighborhoodSets,
    ) -> Result<()> {
        use crate::gpu_host_emit::{fill_into, prefix_sums_into};
        let rows = self.vertex_count as usize;
        let lengths_words = rows.div_ceil(2);
        if count > hint || payload.len() < lengths_words + hint.div_ceil(2) {
            return Err(GpuNeighborhoodError::InvalidStatus);
        }
        let (lengths, deltas) = payload.split_at(lengths_words);
        let lengths: &[u16] = bytemuck::cast_slice(lengths);
        let deltas: &[i16] = bytemuck::cast_slice(deltas);
        let total = prefix_sums_into(rows, |row| u64::from(lengths[row]), |v| v as u32, &mut output.offsets)?;
        if total != count as u64 {
            return Err(GpuNeighborhoodError::InvalidStatus);
        }
        let starts = &output.offsets;
        fill_into(count, 1 << 15, &mut output.vertices, |first, out: &mut [u32]| {
            // The row of entry `first`: the last start at most `first`.
            let mut row = starts.partition_point(|&start| start as usize <= first) - 1;
            for (k, slot) in out.iter_mut().enumerate() {
                let entry = first + k;
                while starts[row + 1] as usize <= entry {
                    row += 1;
                }
                *slot = (row as u32).wrapping_add_signed(i32::from(deltas[first + k]));
            }
        })?;
        Ok(())
    }
}

fn validate_status(s: [u32; 8], n: u32, capacity: u32) -> Result<u32> {
    if s[7] != 0 || s[0] & !7 != 0 || s[0] & 2 != 0 {
        return Err(GpuNeighborhoodError::InvalidStatus);
    }
    if s[0] != 0 {
        if s[6] != 0 || s[1] >= n {
            return Err(GpuNeighborhoodError::InvalidStatus);
        }
        if s[0] & 1 != 0 {
            return Err(GpuNeighborhoodError::WorkLimit { center: s[1] });
        }
        let required = u64::from(s[2]) | (u64::from(s[3]) << 32);
        if required <= u64::from(capacity) {
            return Err(GpuNeighborhoodError::InvalidStatus);
        }
        return Err(GpuNeighborhoodError::OutputQuota {
            center: s[1],
            required,
            capacity,
        });
    }
    if s[6] != 1 || s[1] != u32::MAX || s[5] != 0 || s[4] > capacity || s[2] != 0 || s[3] != 0 {
        return Err(GpuNeighborhoodError::InvalidStatus);
    }
    Ok(s[4])
}

/// Choose rows for the workgroup bitmap path. A row qualifies only when the
/// heap merge provably cannot exceed `max_merge_steps`: every list insert and
/// every pop spends one step plus at most floor(log2(lists)) sift steps, so
/// (lists + entries) * (1 + floor(log2(lists))) bounds its work. Its output
/// and every work-limit outcome are therefore unchanged. Returns the flag
/// words (one bit per vertex) and the heavy row IDs in ascending order.
fn select_heavy_rows(
    index: &VertexNeighborhoodIndex,
    n: u32,
    options: &GpuNeighborhoodOptions,
    limits: &wgpu::Limits,
) -> (Vec<u32>, Vec<u32>) {
    let mut flags = vec![0u32; n.div_ceil(32) as usize];
    let mut heavy = Vec::new();
    if limits.max_compute_workgroup_storage_size < HEAVY_WORKGROUP_BYTES {
        return (flags, heavy);
    }
    let max_rows = limits.max_compute_workgroups_per_dimension as usize;
    let degree = |v: u32| {
        index
            .adjacent_vertices(v)
            .expect("index owns all vertices")
            .len() as u64
    };
    for v in 0..n {
        if heavy.len() >= max_rows {
            break;
        }
        let row = index.adjacent_vertices(v).expect("index owns all vertices");
        let lists = row.len() as u64 + 1;
        let entries = row.len() as u64 + row.iter().map(|&u| degree(u)).sum::<u64>();
        if lists < HEAVY_MIN_LISTS && entries <= HEAVY_MIN_ENTRIES {
            continue;
        }
        let bound = (lists + entries) * (1 + u64::from(lists.ilog2()));
        if bound <= u64::from(options.max_merge_steps) {
            flags[(v / 32) as usize] |= 1 << (v % 32);
            heavy.push(v);
        }
    }
    (flags, heavy)
}

fn check_limits(limits: &wgpu::Limits, sizes: &[u64; 9], groups: u32) -> Result<()> {
    if limits.max_storage_buffers_per_shader_stage < 8
        || limits.max_bindings_per_bind_group < 9
        || limits.max_compute_invocations_per_workgroup < 64
        || limits.max_compute_workgroup_size_x < 64
        || limits.max_compute_workgroup_storage_size < 512
        || groups > limits.max_compute_workgroups_per_dimension
    {
        return Err(GpuNeighborhoodError::InvalidConfiguration(
            "device lacks neighborhood binding/dispatch limits",
        ));
    }
    for (i, &size) in sizes.iter().enumerate() {
        let binding_limit = if i == 0 {
            limits.max_uniform_buffer_binding_size
        } else {
            limits.max_storage_buffer_binding_size
        };
        let limit = limits.max_buffer_size.min(binding_limit);
        if size > limit {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "neighborhood buffer",
                required: size,
                limit,
            }
            .into());
        }
    }
    Ok(())
}

fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "neighborhood CPU staging",
        })?;
    Ok(values)
}

// Cancelling an async wait or failing after mapping must leave reusable buffers
// unmapped. BufferView is dropped before this guard on all return paths.
struct UnmapOnDrop<'a>(&'a wgpu::Buffer);
impl Drop for UnmapOnDrop<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

async fn read_words(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    count: u32,
    submission: Option<wgpu::SubmissionIndex>,
) -> Result<Vec<u32>> {
    read_words_with(device, buffer, u64::from(count) * 4, submission, |words| {
        let mut values = reserve(count as usize)?;
        values.extend_from_slice(words);
        Ok(values)
    })
    .await
}

async fn read_words_with<T>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    byte_count: u64,
    submission: Option<wgpu::SubmissionIndex>,
    read: impl FnOnce(&[u32]) -> Result<T>,
) -> Result<T> {
    let slice = buffer.slice(..byte_count);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _unmap = UnmapOnDrop(buffer);
    // Spin-poll (bounded) instead of a blocking wait: the wake-up of a
    // blocking fence wait costs more than these small queries.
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
        .map_err(|_| GpuMeshAssetError::Execution("neighborhood map callback dropped".into()))?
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
    count: u32,
) -> Result<Vec<u32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    device.check_device()?;
    let memory = device
        .raw_device()
        .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let staging = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute explicit neighborhood download"),
        size: u64::from(count) * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    if let Some(error) = memory.pop().await {
        return Err(GpuMeshAssetError::Execution(error.to_string()).into());
    }
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, u64::from(count) * 4);
    let submission = device.raw_queue().submit([encoder.finish()]);
    read_words(device, &staging, count, Some(submission)).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mesh, NeighborhoodLimits};

    #[test]
    fn status_and_device_limits_fail_closed() {
        assert_eq!(
            validate_status([0, u32::MAX, 0, 0, 3, 0, 1, 0], 2, 3).unwrap(),
            3
        );
        for status in [
            [0, u32::MAX, 0, 0, 3, 0, 0, 0],
            [0, u32::MAX, 0, 0, 4, 0, 1, 0],
            [0, u32::MAX, 0, 0, 0, 1, 1, 0],
            [0, u32::MAX, 0, 0, 0, 0, 1, 1],
            [8, 0, 0, 0, 0, 0, 0, 0],
            [4, 2, 4, 0, 4, 0, 0, 0],
            [4, 0, 3, 0, 4, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 1, 0],
        ] {
            assert!(validate_status(status, 2, 3).is_err());
        }
        assert!(matches!(
            validate_status([4, 1, 5, 1, 5, 1, 0, 0], 2, u32::MAX),
            Err(GpuNeighborhoodError::OutputQuota {
                center: 1,
                required: 4_294_967_301,
                ..
            })
        ));
        let sizes = [16, 4, 4, 8, 4, 4, 8, 4, 32];
        let limits = wgpu::Limits::default();
        check_limits(&limits, &sizes, 1).unwrap();
        let mut too_small = limits.clone();
        too_small.max_storage_buffers_per_shader_stage = 7;
        assert!(check_limits(&too_small, &sizes, 1).is_err());
        assert!(
            check_limits(
                &limits,
                &sizes,
                limits.max_compute_workgroups_per_dimension + 1
            )
            .is_err()
        );
        too_small = limits.clone();
        too_small.max_storage_buffer_binding_size = 16;
        assert!(check_limits(&too_small, &sizes, 1).is_err());
    }

    #[test]
    fn gpu_prefix_scan_preserves_u64_quota_and_total_without_huge_output() {
        let device = match pollster::block_on(GpuMeshDevice::request()) {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => {
                eprintln!("no GPU adapter; skipped");
                return;
            }
            Err(error) => panic!("GPU initialization: {error}"),
        };
        eprintln!("GPU prefix adapter: {}", device.adapter_name());
        pollster::block_on(async {
            let n = 100_003u32;
            let mesh = Mesh::new(vec![[0.0; 3]; n as usize], vec![[0, 0, 0]]).unwrap();
            let index = VertexNeighborhoodIndex::new(&mesh, NeighborhoodLimits::default()).unwrap();
            let batch = device
                .prepare_vertex_neighborhoods(
                    &index,
                    GpuNeighborhoodOptions {
                        local_heap: false,
                        output_capacity: 0,
                        max_merge_steps: 0,
                        merge_scratch: false,
                    },
                )
                .await
                .unwrap();
            // Exercise scan/status kernels independently using synthetic legal
            // per-row counts. Deliberately never dispatch merge/fill: the physical
            // output is a dummy, and no 16+ GB allocation is needed for overflow.
            for (row_count, capacity) in [
                (50_000u32, u32::MAX),
                (99_999, u32::MAX),
                (50_000, 3_300_000),
            ] {
                device.raw_queue().write_buffer(
                    &batch.buffers[0],
                    0,
                    bytemuck::cast_slice(&[n, 0, capacity, 0]),
                );
                let counts = vec![row_count; n as usize];
                device.raw_queue().write_buffer(
                    &batch.buffers[4],
                    0,
                    bytemuck::cast_slice(&counts),
                );
                let mut encoder = device
                    .raw_device()
                    .create_command_encoder(&Default::default());
                for i in [0, 2, 3, 4, 5] {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(ENTRIES[i]),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&batch.pipelines[i]);
                    pass.set_bind_group(0, &batch.bind_group, &[]);
                    pass.dispatch_workgroups(
                        if matches!(i, 0 | 3 | 5) {
                            1
                        } else {
                            batch.groups
                        },
                        1,
                        1,
                    );
                }
                encoder.copy_buffer_to_buffer(&batch.buffers[8], 0, &batch.completion, 0, 32);
                let submission = device.raw_queue().submit([encoder.finish()]);
                let s = read_words(&device, &batch.completion, 8, Some(submission))
                    .await
                    .unwrap();
                let first = capacity / row_count;
                let required = u64::from(first + 1) * u64::from(row_count);
                let total = u64::from(n) * u64::from(row_count);
                assert_eq!(
                    s,
                    [
                        4,
                        first,
                        required as u32,
                        (required >> 32) as u32,
                        total as u32,
                        (total >> 32) as u32,
                        0,
                        0
                    ]
                );
            }
            let mut healthy = device
                .prepare_vertex_neighborhoods(
                    &index,
                    GpuNeighborhoodOptions {
                        local_heap: false,
                        output_capacity: 0,
                        max_merge_steps: 1,
                        merge_scratch: false,
                    },
                )
                .await
                .unwrap();
            let mut resident = healthy.compute_resident().unwrap();
            resident.wait_retain().await.unwrap();
            device.inject_device_error_for_test("simulated neighborhood device failure");
            assert!(matches!(
                resident.buffers(),
                Err(GpuNeighborhoodError::Gpu(
                    GpuMeshAssetError::DeviceUnavailable(_)
                ))
            ));
            assert!(resident.wait_retain().await.is_err());
            assert!(resident.download().await.is_err());
            assert!(healthy.compute_resident().is_err());
        });
    }
}
