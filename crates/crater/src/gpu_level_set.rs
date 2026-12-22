//! GPU-resident level-set extraction with the exact result of
//! [`PreparedLevelSet::extract`]: the same vertices (bit-identical f32
//! positions, in the CPU's first-occurrence order), triangles, counts,
//! errors and topology report.
//!
//! The dense f64 samples are uploaded once. Each extraction classifies the
//! samples against the isovalue, counts and compacts the active cells with
//! GPU prefix scans, and emits vertices and triangles straight into
//! resident buffers (`gpu_level_set.wgsl`). Every f64 operation of the CPU
//! path runs as exact integer IEEE-754 binary64 arithmetic on the GPU, so
//! the output needs no CPU finish; downloading it only adds the sequential
//! f64 signed-volume sum of the topology report. The two sign decisions
//! (triangle orientation and degeneracy) first try an f32 evaluation with
//! a rigorous error bound and run the binary64 code only when the bound
//! cannot certify the f64 sign.
//!
//! Downloads stream in chunks (each its own submission) so the host copies
//! and sums chunk k while chunk k+1 crosses the bus; triangles travel as u16
//! offsets from 64-triangle block bases whenever every block allows it. The
//! host output is pre-faulted while the GPU works, and in a group every
//! member but the last sums its signed volume on its own thread. A large
//! last member streams: its vertex and triangle slices alternate and the
//! sequential volume sum advances with the download.
//!
//! Output buffers grow on demand: an extraction whose output exceeds them
//! reruns only its emit passes after growing them.
use std::sync::Arc;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use futures_channel::oneshot;
use thiserror::Error;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::level_set::{
    LevelSetError, LevelSetExtractionCounts, LevelSetMesh, LevelSetOptions, PreparedLevelSet,
    level_set_volume_term,
};

/// Cells per count/emit workgroup (`CELLS_PER_BLOCK` in the shader).
const CELLS_PER_BLOCK: usize = 1024;
/// Threads per per-active-cell workgroup (`ACTIVE_GROUP`).
const SAMPLES_PER_GROUP: usize = 256;
const COUNTER_WORDS: usize = 16;
const COUNTER_INSIDE: usize = 0;
const COUNTER_ACTIVE: usize = 1;
const COUNTER_VERTICES: usize = 2;
const COUNTER_TRIANGLES: usize = 3;
const COUNTER_TETRAHEDRA: usize = 4;
const COUNTER_BOUNDARY: usize = 5;
const COUNTER_CONFLICTS: usize = 6;
const COUNTER_DEGENERATE: usize = 7;
const COUNTER_OVERFLOW: usize = 8;
const COUNTER_PACK_OVERFLOW: usize = 9;
/// Bytes of the counters cleared before a rerun of the emit passes.
const EMIT_COUNTERS: std::ops::Range<u64> = 20..40;
const MIN_FRACTION: f64 = 5.0e-3;
const DEGENERATE_RATIO: f64 = 1.0e-12;

/// A GPU failure, or the level-set contract's own error (identical to the
/// CPU path's).
#[derive(Debug, Error)]
pub enum GpuLevelSetError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error(transparent)]
    LevelSet(#[from] LevelSetError),
}

pub type GpuLevelSetResult<T> = Result<T, GpuLevelSetError>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    Classify,
    CountCells,
    ScanBlocks,
    DispatchArgs,
    EmitCells,
    Vertices,
    EmitTriangles,
    FaceConflicts,
    Degenerate,
    PackTriangles,
}

/// Entry point and the bindings it uses.
const ENTRIES: [(Entry, &str, &[u32]); 10] = [
    (Entry::Classify, "classify", &[0, 1, 2, 3, 4]),
    (Entry::CountCells, "count_cells", &[0, 3, 5]),
    (Entry::ScanBlocks, "scan_blocks", &[0, 4, 5]),
    (Entry::DispatchArgs, "dispatch_args", &[0, 5, 6]),
    (Entry::EmitCells, "emit_cells", &[0, 3, 5, 7, 8]),
    (Entry::Vertices, "vertices", &[0, 1, 2, 4, 8, 9, 10, 11]),
    (Entry::EmitTriangles, "emit_triangles", &[0, 4, 7, 8, 9, 10, 12]),
    (Entry::FaceConflicts, "face_conflicts", &[0, 4, 7, 8, 12]),
    (Entry::Degenerate, "degenerate", &[0, 4, 11, 12]),
    (Entry::PackTriangles, "pack_triangles", &[0, 4, 12, 13]),
];
const COUNT_PHASE: [Entry; 3] = [Entry::Classify, Entry::CountCells, Entry::ScanBlocks];
const EMIT_PHASE: [Entry; 7] = [
    Entry::DispatchArgs,
    Entry::EmitCells,
    Entry::Vertices,
    Entry::EmitTriangles,
    Entry::FaceConflicts,
    Entry::Degenerate,
    Entry::PackTriangles,
];

struct Kernels {
    device: GpuMeshDevice,
    pipelines: Vec<wgpu::ComputePipeline>,
}

/// Compiled level-set kernels, shared by every prepared field of a device.
#[derive(Clone)]
pub struct GpuLevelSetKernels {
    kernels: Arc<Kernels>,
}

impl GpuMeshDevice {
    /// Compiles the level-set kernels once for [`GpuLevelSetKernels::prepare`].
    pub fn level_set_kernels(&self) -> GpuMeshAssetResult<GpuLevelSetKernels> {
        self.check_device()?;
        let device = self.raw_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU level-set shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_level_set.wgsl").into()),
        });
        let pipelines = ENTRIES
            .iter()
            .map(|(_, entry_point, _)| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        self.check_device()?;
        Ok(GpuLevelSetKernels {
            kernels: Arc::new(Kernels {
                device: self.clone(),
                pipelines,
            }),
        })
    }

    /// Uploads `prepared`'s samples (see [`GpuLevelSetKernels::prepare`]).
    pub fn prepare_level_set(
        &self,
        prepared: PreparedLevelSet,
    ) -> GpuMeshAssetResult<GpuPreparedLevelSet> {
        self.level_set_kernels()?.prepare(prepared)
    }
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> GpuMeshAssetResult<(u32, u32)> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "level-set dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

fn f64_words(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [bits as u32, (bits >> 32) as u32]
}

/// Output capacities: active cells, vertices, triangles.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Capacity([usize; 3]);

impl Capacity {
    fn bytes(self) -> [u64; 5] {
        let [active, vertices, triangles] = self.0.map(|count| count.max(1) as u64);
        [
            active * 16,
            vertices * 24,
            vertices * 12,
            triangles * 12,
            (Self::packed_base_words(triangles) + triangles.div_ceil(2) * 3) * 4,
        ]
    }

    /// Words of block bases ahead of the packed offsets (`pack_triangles`).
    fn packed_base_words(triangles: u64) -> u64 {
        triangles.min(u64::from(u32::MAX)).div_ceil(64)
    }
}

struct Outputs {
    capacity: Capacity,
    active: wgpu::Buffer,
    vertex_norm: wgpu::Buffer,
    vertex_world: wgpu::Buffer,
    triangles: wgpu::Buffer,
    packed: wgpu::Buffer,
}

/// A dense field resident on the GPU with its CPU original, ready for
/// repeated extraction.
pub struct GpuPreparedLevelSet {
    kernels: Arc<Kernels>,
    cpu: PreparedLevelSet,
    params: wgpu::Buffer,
    params_words: [u32; 40],
    uploaded_iso: Option<u64>,
    sample_hi: wgpu::Buffer,
    sample_lo: wgpu::Buffer,
    signs: wgpu::Buffer,
    counters: wgpu::Buffer,
    block_sums: wgpu::Buffer,
    indirect: wgpu::Buffer,
    cell_active: wgpu::Buffer,
    axes: wgpu::Buffer,
    outputs: Outputs,
    bind_groups: Vec<wgpu::BindGroup>,
    sample_dispatch: (u32, u32),
    block_dispatch: (u32, u32),
    count_readback: wgpu::Buffer,
    /// Download chunks, reused across calls.
    readbacks: Vec<wgpu::Buffer>,
    /// Vertex and triangle counts of the last download: the next download
    /// pre-faults host output of that size while the GPU still works.
    last_sizes: Option<[usize; 2]>,
    /// Signed-volume terms of the last member of a download, reused across
    /// calls (fresh pages fault).
    volume_terms: Vec<f64>,
    /// Whether [`Self::extract_download_group`] extracts this field on the
    /// CPU (small fields, on by default).
    host_route: bool,
}

/// Up to this many grid cells per CPU thread (rayon's pool; one thread on
/// wasm32 without threads), counted over the whole group,
/// [`GpuPreparedLevelSet::extract_download_group`] (the GPU->CPU emit)
/// extracts on the CPU ([`PreparedLevelSet::extract`], the result the GPU
/// reproduces bit for bit), where the CPU extraction finishes before a GPU
/// submission plus readback would. Measured on a 32-thread host with an RTX
/// 4090 (`benchmarks/reports/GPU_LEVEL_SET_SCREEN.md`, wave 16), CPU route against
/// GPU route: 128^3 cells 1.82 against 2.34 ms, ten 32^3 fields 2.69
/// against 3.22 ms; ten 64^3 fields (2.6M cells) 5.42 against 4.67-5.02 ms
/// and ten 128^3 fields 18.2 against 14.7 ms. The cutoff scales with the
/// threads, so a host with fewer cores keeps more fields on the GPU.
/// `CRATER_LEVEL_SET_HOST_EMIT_MAX_CELLS` overrides the whole cutoff
/// (native screens; `0` turns the route off), and
/// [`GpuPreparedLevelSet::set_host_emit_route`] turns it off per field. The
/// resident calls always run on the GPU.
pub const LEVEL_SET_HOST_ROUTE_CELLS_PER_THREAD: usize = 1 << 16;

/// Whether a field of `cells` takes the host route.
fn host_route_fits(cells: usize) -> bool {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let threads = rayon::current_num_threads().max(1);
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let threads = 1;
    let max = crate::screen_env::var("CRATER_LEVEL_SET_HOST_EMIT_MAX_CELLS")
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or_else(|| LEVEL_SET_HOST_ROUTE_CELLS_PER_THREAD.saturating_mul(threads));
    max > 0 && cells <= max
}

impl GpuLevelSetKernels {
    /// Uploads the field's samples. The CPU original stays available
    /// through [`GpuPreparedLevelSet::cpu`] and decides exact errors.
    pub fn prepare(&self, cpu: PreparedLevelSet) -> GpuMeshAssetResult<GpuPreparedLevelSet> {
        let kernels = &self.kernels;
        let gpu = &kernels.device;
        gpu.check_device()?;
        let grid = cpu.grid();
        let [width, height, depth] = grid.dimensions();
        let samples = grid.sample_count();
        let cells = grid.cell_count();
        // Triangle totals reach 12 per cell; keep every count in u32.
        if cells.checked_mul(12).is_none_or(|count| count > u32::MAX as usize) {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        let limits = gpu.raw_limits();
        let max_binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let check = |resource, bytes: u64| -> GpuMeshAssetResult<()> {
            if bytes > max_binding {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: bytes,
                    limit: max_binding,
                });
            }
            Ok(())
        };
        check("level-set samples", samples as u64 * 4)?;
        check("level-set cell map", cells as u64 * 4)?;
        let words = samples.div_ceil(32);
        let blocks = cells.div_ceil(CELLS_PER_BLOCK);
        let sample_dispatch = dispatch(limits, samples.div_ceil(SAMPLES_PER_GROUP))?;
        let block_dispatch = dispatch(limits, blocks)?;
        let device = gpu.raw_device();
        let storage = |label, size: u64, extra| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let copy_dst = wgpu::BufferUsages::COPY_DST;
        let sample_hi = storage("BoolCompute level-set sample high words", samples as u64 * 4, copy_dst);
        let sample_lo = storage("BoolCompute level-set sample low words", samples as u64 * 4, copy_dst);
        let (hi, lo): (Vec<u32>, Vec<u32>) = cpu
            .samples()
            .iter()
            .map(|value| {
                let [lo, hi] = f64_words(*value);
                (hi, lo)
            })
            .unzip();
        let queue = gpu.raw_queue();
        queue.write_buffer(&sample_hi, 0, bytemuck::cast_slice(&hi));
        queue.write_buffer(&sample_lo, 0, bytemuck::cast_slice(&lo));
        let axes_values: Vec<u32> = (0..3)
            .flat_map(|axis| grid.normalized_axis(axis))
            .flat_map(f64_words)
            .collect();
        let axes = storage("BoolCompute level-set axes", axes_values.len() as u64 * 4, copy_dst);
        queue.write_buffer(&axes, 0, bytemuck::cast_slice(&axes_values));
        let signs = storage("BoolCompute level-set signs", words as u64 * 4, wgpu::BufferUsages::empty());
        let counters = storage(
            "BoolCompute level-set counters",
            COUNTER_WORDS as u64 * 4,
            wgpu::BufferUsages::COPY_SRC | copy_dst,
        );
        let block_sums = storage(
            "BoolCompute level-set block sums",
            (blocks as u64 + 1) * 16,
            wgpu::BufferUsages::empty(),
        );
        let indirect = storage("BoolCompute level-set dispatch", 36, wgpu::BufferUsages::INDIRECT);
        let cell_active = storage("BoolCompute level-set cell map", cells as u64 * 4, wgpu::BufferUsages::empty());
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute level-set parameters"),
            size: 40 * 4,
            usage: wgpu::BufferUsages::UNIFORM | copy_dst,
            mapped_at_creation: false,
        });
        let count_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute level-set counter readback"),
            size: COUNTER_WORDS as u64 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (world_min, extent) = grid.world_min_extent();
        let mut params_words = [0_u32; 40];
        params_words[0..4].copy_from_slice(&[width, height, depth, samples as u32]);
        params_words[4..8].copy_from_slice(&[width - 1, height - 1, depth - 1, cells as u32]);
        params_words[11] = words as u32;
        params_words[14] = blocks as u32;
        let doubles = [
            world_min[0],
            world_min[1],
            world_min[2],
            extent[0],
            extent[1],
            extent[2],
            MIN_FRACTION,
            1.0 - MIN_FRACTION,
            DEGENERATE_RATIO,
        ];
        for (slot, value) in doubles.into_iter().enumerate() {
            params_words[16 + slot * 2..18 + slot * 2].copy_from_slice(&f64_words(value));
        }
        // Loop trip counts (`Params::loops`).
        params_words[36..40].copy_from_slice(&[56, 19, 6, 4]);
        // Initial output capacity for a surface-like field: a few times the
        // cells of one grid slice.
        let slice = (cells as f64).powf(2.0 / 3.0).ceil() as usize;
        let active = (4 * slice).clamp(1024.min(cells), cells);
        let outputs = create_outputs(gpu, Capacity([active, 4 * active, 8 * active]))?;
        let mut prepared = GpuPreparedLevelSet {
            kernels: kernels.clone(),
            cpu,
            params,
            params_words,
            uploaded_iso: None,
            sample_hi,
            sample_lo,
            signs,
            counters,
            block_sums,
            indirect,
            cell_active,
            axes,
            outputs,
            bind_groups: Vec::new(),
            sample_dispatch,
            block_dispatch,
            count_readback,
            readbacks: Vec::new(),
            last_sizes: None,
            volume_terms: Vec::new(),
            host_route: host_route_fits(cells),
        };
        prepared.write_capacity();
        prepared.rebuild_bind_groups();
        gpu.check_device()?;
        Ok(prepared)
    }
}

fn create_outputs(gpu: &GpuMeshDevice, capacity: Capacity) -> GpuMeshAssetResult<Outputs> {
    let limits = gpu.raw_limits();
    let max_binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    let bytes = capacity.bytes();
    if let Some(&required) = bytes.iter().find(|&&size| size > max_binding) {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "level-set output",
            required,
            limit: max_binding,
        });
    }
    let device = gpu.raw_device();
    let storage = |label, size: u64| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    Ok(Outputs {
        capacity,
        active: storage("BoolCompute level-set active cells", bytes[0]),
        vertex_norm: storage("BoolCompute level-set normalized vertices", bytes[1]),
        vertex_world: storage("BoolCompute level-set vertices", bytes[2]),
        triangles: storage("BoolCompute level-set triangles", bytes[3]),
        packed: storage("BoolCompute level-set packed triangles", bytes[4]),
    })
}

impl GpuPreparedLevelSet {
    /// The CPU field this extraction reproduces.
    pub fn cpu(&self) -> &PreparedLevelSet {
        &self.cpu
    }

    pub fn into_cpu(self) -> PreparedLevelSet {
        self.cpu
    }

    /// Whether [`Self::extract_download_group`] extracts this field on the
    /// CPU when it is small enough ([`LEVEL_SET_HOST_ROUTE_CELLS_PER_THREAD`];
    /// the default) or always on the GPU.
    pub fn set_host_emit_route(&mut self, enabled: bool) {
        self.host_route = enabled && host_route_fits(self.cpu.grid().cell_count());
    }

    /// Whether [`Self::extract_download_group`] takes the CPU route for this
    /// field alone (a group takes it when its fields together fit).
    pub fn host_emit_route(&self) -> bool {
        self.host_route
    }

    /// Whether [`Self::extract_download_group`] of these fields takes the CPU
    /// route: every field's route is on and their cells together fit
    /// [`LEVEL_SET_HOST_ROUTE_CELLS_PER_THREAD`].
    pub fn host_emit_route_group<'a>(members: impl IntoIterator<Item = &'a GpuPreparedLevelSet>) -> bool {
        let mut cells = 0_usize;
        let mut any = false;
        for member in members {
            if !member.host_route {
                return false;
            }
            any = true;
            cells = cells.saturating_add(member.cpu.grid().cell_count());
        }
        any && host_route_fits(cells)
    }

    /// GPU->CPU emit: every field's [`LevelSetMesh`] in host memory,
    /// [`Self::extract_resident_group`] then
    /// [`GpuResidentLevelSet::download_all`]. When the fields' cells together
    /// are few enough ([`LEVEL_SET_HOST_ROUTE_CELLS_PER_THREAD`]) and every
    /// field's route is on, the meshes are extracted on the CPU instead: the
    /// same values and errors.
    pub async fn extract_download_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedLevelSet>,
        options: LevelSetOptions,
    ) -> GpuLevelSetResult<Vec<LevelSetMesh>> {
        let members: Vec<_> = members.into_iter().collect();
        if Self::host_emit_route_group(members.iter().map(|member| &**member)) {
            // The GPU route's group checks first, in its order (device, group
            // members, every member's options), so a group fails with the
            // same error on both routes.
            let device = members[0].device().clone();
            device.check_device()?;
            if let Some(index) = members
                .iter()
                .position(|member| !member.device().same_device(&device))
            {
                return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
            }
            for member in &members {
                member.cpu.validate_extract(options)?;
            }
            return members
                .iter()
                .map(|member| member.cpu.extract(options).map_err(Into::into))
                .collect();
        }
        let residents = Self::extract_resident_group(members, options)?;
        GpuResidentLevelSet::download_all(residents).await
    }

    fn device(&self) -> &GpuMeshDevice {
        &self.kernels.device
    }

    fn write_capacity(&mut self) {
        let [active, vertices, triangles] = self.outputs.capacity.0;
        self.params_words[8] = active.min(u32::MAX as usize) as u32;
        self.params_words[9] = vertices.min(u32::MAX as usize) as u32;
        self.params_words[10] = triangles.min(u32::MAX as usize) as u32;
        self.uploaded_iso = None;
    }

    fn buffer(&self, binding: u32) -> &wgpu::Buffer {
        match binding {
            0 => &self.params,
            1 => &self.sample_hi,
            2 => &self.sample_lo,
            3 => &self.signs,
            4 => &self.counters,
            5 => &self.block_sums,
            6 => &self.indirect,
            7 => &self.cell_active,
            8 => &self.outputs.active,
            9 => &self.axes,
            10 => &self.outputs.vertex_norm,
            11 => &self.outputs.vertex_world,
            12 => &self.outputs.triangles,
            _ => &self.outputs.packed,
        }
    }

    fn rebuild_bind_groups(&mut self) {
        let device = self.device().raw_device();
        self.bind_groups = ENTRIES
            .iter()
            .zip(&self.kernels.pipelines)
            .map(|((_, label, bindings), pipeline)| {
                let entries: Vec<_> = bindings
                    .iter()
                    .map(|&binding| wgpu::BindGroupEntry {
                        binding,
                        resource: self.buffer(binding).as_entire_binding(),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            })
            .collect();
    }

    fn upload_params(&mut self, iso_value: f64) {
        if self.uploaded_iso == Some(iso_value.to_bits()) {
            return;
        }
        self.params_words[12..14].copy_from_slice(&f64_words(iso_value));
        self.device()
            .raw_queue()
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&self.params_words));
        self.uploaded_iso = Some(iso_value.to_bits());
    }

    fn encode_stage(&self, pass: &mut wgpu::ComputePass<'_>, entry: Entry) {
        let index = ENTRIES
            .iter()
            .position(|(candidate, _, _)| *candidate == entry)
            .expect("known entry");
        pass.set_pipeline(&self.kernels.pipelines[index]);
        pass.set_bind_group(0, &self.bind_groups[index], &[]);
        match entry {
            Entry::Classify => pass.dispatch_workgroups(self.sample_dispatch.0, self.sample_dispatch.1, 1),
            Entry::CountCells | Entry::EmitCells => {
                pass.dispatch_workgroups(self.block_dispatch.0, self.block_dispatch.1, 1)
            }
            Entry::ScanBlocks | Entry::DispatchArgs => pass.dispatch_workgroups(1, 1, 1),
            // Indirect slots: active cells, triangles, vertices.
            Entry::FaceConflicts => pass.dispatch_workgroups_indirect(&self.indirect, 0),
            Entry::EmitTriangles | Entry::Degenerate | Entry::PackTriangles => {
                pass.dispatch_workgroups_indirect(&self.indirect, 12)
            }
            Entry::Vertices => pass.dispatch_workgroups_indirect(&self.indirect, 24),
        }
    }

    /// Records the members' stages in one compute pass, stage by stage (the
    /// members' buffers are disjoint), between counter clears and copies.
    fn encode(
        members: &[&GpuPreparedLevelSet],
        stages: &[Entry],
        encoder: &mut wgpu::CommandEncoder,
        shared_counts: Option<&wgpu::Buffer>,
    ) {
        let full = stages.len() > EMIT_PHASE.len();
        for member in members {
            if full {
                encoder.clear_buffer(&member.counters, 0, None);
            } else {
                encoder.clear_buffer(
                    &member.counters,
                    EMIT_COUNTERS.start,
                    Some(EMIT_COUNTERS.end - EMIT_COUNTERS.start),
                );
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU level set"),
                timestamp_writes: None,
            });
            for &stage in stages {
                for member in members {
                    member.encode_stage(&mut pass, stage);
                }
            }
        }
        for (index, member) in members.iter().enumerate() {
            let (target, offset) = match shared_counts {
                Some(buffer) => (buffer, index as u64 * COUNTER_WORDS as u64 * 4),
                None => (&member.count_readback, 0),
            };
            encoder.copy_buffer_to_buffer(&member.counters, 0, target, offset, COUNTER_WORDS as u64 * 4);
        }
    }

    /// Extracts `options.iso_value` into the resident output buffers in one
    /// submission.
    pub fn extract_resident(
        &mut self,
        options: LevelSetOptions,
    ) -> GpuLevelSetResult<GpuResidentLevelSet<'_>> {
        let mut residents = Self::extract_resident_group([self], options)?;
        Ok(residents.pop().expect("one member"))
    }

    /// Extracts the same isovalue from several fields (one device) in ONE
    /// submission.
    pub fn extract_resident_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedLevelSet>,
        options: LevelSetOptions,
    ) -> GpuLevelSetResult<Vec<GpuResidentLevelSet<'a>>> {
        let mut members: Vec<_> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.device().clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|member| !member.device().same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
        }
        for member in members.iter_mut() {
            member.cpu.validate_extract(options)?;
            member.upload_params(options.iso_value);
        }
        let started = Instant::now();
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU level set"),
                });
        let stages: Vec<Entry> = COUNT_PHASE.into_iter().chain(EMIT_PHASE).collect();
        // A group reads every member's counters with one mapping.
        let shared = (members.len() > 1).then(|| {
            device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute level-set group counter readback"),
                size: members.len() as u64 * COUNTER_WORDS as u64 * 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let views: Vec<&GpuPreparedLevelSet> = members.iter().map(|m| &**m).collect();
        Self::encode(&views, &stages, &mut encoder, shared.as_ref());
        let submission = device.raw_queue().submit([encoder.finish()]);
        let shared = shared.map(|buffer| {
            Arc::new(SharedCounts {
                buffer,
                submission: submission.clone(),
                words: std::sync::Mutex::new(None),
            })
        });
        Ok(members
            .into_iter()
            .enumerate()
            .map(|(index, batch)| GpuResidentLevelSet {
                batch,
                options,
                started,
                submission: Some(submission.clone()),
                shared: shared.clone().map(|counts| (counts, index)),
                result: None,
            })
            .collect())
    }

    fn grow(&mut self, required: [usize; 3]) -> GpuMeshAssetResult<()> {
        let current = self.outputs.capacity.0;
        let capacity = Capacity(std::array::from_fn(|index| {
            if required[index] > current[index] {
                required[index] + required[index] / 4
            } else {
                current[index]
            }
        }));
        self.outputs = create_outputs(self.device(), capacity)?;
        self.write_capacity();
        self.rebuild_bind_groups();
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Retained {
    counts: LevelSetExtractionCounts,
    boundary_edges: usize,
    orientation_conflicts: usize,
    degenerate_triangles: usize,
    extraction_time: Duration,
    /// Every 64-triangle block fits u16 offsets (`pack_triangles`).
    packed: bool,
}

/// An extraction submitted into the resident buffers.
pub struct GpuResidentLevelSet<'a> {
    batch: &'a mut GpuPreparedLevelSet,
    options: LevelSetOptions,
    started: Instant,
    submission: Option<wgpu::SubmissionIndex>,
    /// The group's shared counter readback and this member's slot.
    shared: Option<(Arc<SharedCounts>, usize)>,
    result: Option<Retained>,
}

struct SharedCounts {
    buffer: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    words: std::sync::Mutex<Option<Vec<u32>>>,
}

impl GpuResidentLevelSet<'_> {
    /// Waits for the extraction (an emit rerun if the output outgrew the
    /// buffers) and returns its counts, or the CPU path's exact error.
    pub async fn wait_retain(&mut self) -> GpuLevelSetResult<LevelSetExtractionCounts> {
        if let Some(result) = self.result {
            return Ok(result.counts);
        }
        loop {
            let words: Vec<u32> = match self.shared.take() {
                Some((shared, index)) => {
                    self.submission = None;
                    let cached = shared.words.lock().expect("counter lock").clone();
                    let all = match cached {
                        Some(all) => all,
                        None => {
                            let size = shared.buffer.size();
                            let all: Vec<u32> = read_with(
                                self.batch.device(),
                                &shared.buffer,
                                size,
                                Some(shared.submission.clone()),
                                bytemuck::pod_collect_to_vec,
                            )
                            .await?;
                            *shared.words.lock().expect("counter lock") = Some(all.clone());
                            all
                        }
                    };
                    all[index * COUNTER_WORDS..(index + 1) * COUNTER_WORDS].to_vec()
                }
                None => {
                    read_with(
                        self.batch.device(),
                        &self.batch.count_readback,
                        COUNTER_WORDS as u64 * 4,
                        self.submission.take(),
                        bytemuck::pod_collect_to_vec,
                    )
                    .await?
                }
            };
            let inside = words[COUNTER_INSIDE] as usize;
            if inside == 0 || inside == self.batch.cpu.samples().len() {
                return Err(LevelSetError::NoSurface.into());
            }
            let required = [
                words[COUNTER_ACTIVE] as usize,
                words[COUNTER_VERTICES] as usize,
                words[COUNTER_TRIANGLES] as usize,
            ];
            if !self
                .batch
                .cpu
                .output_within_limits(required[1], required[2], self.options.limits)
            {
                return Err(self.cpu_error());
            }
            let capacity = self.batch.outputs.capacity.0;
            if required.iter().zip(capacity).any(|(&need, have)| need > have) {
                self.batch.grow(required)?;
                let device = self.batch.device().clone();
                let mut encoder = device
                    .raw_device()
                    .create_command_encoder(&Default::default());
                GpuPreparedLevelSet::encode(&[&*self.batch], &EMIT_PHASE, &mut encoder, None);
                self.batch.upload_params(self.options.iso_value);
                self.submission = Some(device.raw_queue().submit([encoder.finish()]));
                continue;
            }
            if words[COUNTER_OVERFLOW] != 0 {
                return Err(self.cpu_error());
            }
            let counts = LevelSetExtractionCounts {
                visited_cells: self.batch.cpu.grid().cell_count(),
                intersected_cells: required[0],
                polygonized_tetrahedra: words[COUNTER_TETRAHEDRA] as usize,
                output_vertices: required[1],
                output_triangles: required[2],
            };
            self.result = Some(Retained {
                counts,
                boundary_edges: words[COUNTER_BOUNDARY] as usize,
                orientation_conflicts: words[COUNTER_CONFLICTS] as usize,
                degenerate_triangles: words[COUNTER_DEGENERATE] as usize,
                extraction_time: self.started.elapsed(),
                packed: words[COUNTER_PACK_OVERFLOW] == 0,
            });
            return Ok(counts);
        }
    }

    /// The error the CPU path reports for this extraction.
    fn cpu_error(&self) -> GpuLevelSetError {
        match self.batch.cpu.extract(self.options) {
            Err(error) => error.into(),
            Ok(_) => GpuMeshAssetError::Execution(
                "GPU level-set limits disagree with the CPU extraction".into(),
            )
            .into(),
        }
    }

    /// Packed f32 xyz positions (the first `output_vertices`).
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.batch.outputs.vertex_world
    }

    /// Packed u32 triangle vertex triples (the first `output_triangles`).
    pub fn triangle_buffer(&self) -> &wgpu::Buffer {
        &self.batch.outputs.triangles
    }

    /// Downloads the extraction as [`PreparedLevelSet::extract`]'s result.
    pub async fn download(self) -> GpuLevelSetResult<LevelSetMesh> {
        let mut meshes = Self::download_all(vec![self]).await?;
        Ok(meshes.pop().expect("one member"))
    }

    /// Downloads several extractions. Every output is copied in chunks with
    /// their own submissions, so the host decodes chunk k while chunk k+1
    /// still crosses the bus. Triangles travel as u16 offsets from
    /// 64-triangle block bases when every block allows it (half the bytes),
    /// else as plain indices. Every member but the last sums its signed
    /// volume on its own thread. The last member, when large, streams: its
    /// vertex and triangle slices alternate, each triangle's volume term is
    /// computed while it is unpacked, and the CPU's sequential f64 sum (in
    /// triangle order) advances with the download, so only the last slice's
    /// work follows the last byte.
    pub async fn download_all(
        mut residents: Vec<GpuResidentLevelSet<'_>>,
    ) -> GpuLevelSetResult<Vec<LevelSetMesh>> {
        let Some(first) = residents.first() else {
            return Ok(Vec::new());
        };
        let device = first.batch.device().clone();
        // Fresh output pages fault on first touch. Touch output of the last
        // download's size on other threads while the GPU extraction and the
        // counter round trip run (the host is idle then).
        let mut outputs: Vec<MemberDecode> = residents
            .iter()
            .map(|resident| MemberDecode::new(resident.batch.last_sizes))
            .collect();
        let mut sizes = Vec::with_capacity(residents.len());
        for resident in residents.iter_mut() {
            let counts = resident.wait_retain().await?;
            sizes.push([counts.output_vertices, counts.output_triangles]);
        }
        // Plan the pieces (member, part, element range) in download order and
        // group them into chunks; a chunk never spans members.
        let mut chunks: Vec<Chunk> = Vec::new();
        for (member, (resident, &[vertex_count, triangle_count])) in
            residents.iter_mut().zip(&sizes).enumerate()
        {
            let packed = resident.result.expect("retained counts").packed;
            let batch = &mut *resident.batch;
            batch.last_sizes = Some([vertex_count, triangle_count]);
            let base_words = Capacity::packed_base_words(batch.outputs.capacity.0[2] as u64);
            let (triangle_part, triangle_stride, triangle_origin) = if packed {
                (Part::Offsets, 6, base_words * 4)
            } else {
                (Part::Triangles, 12, 0)
            };
            // (part, elements, source offset of element 0, last piece of its chunk)
            let mut pieces: Vec<(Part, std::ops::Range<usize>, u64, bool)> = Vec::new();
            let stream = member + 1 == sizes.len() && triangle_count >= STREAM_MIN_TRIANGLES;
            if stream {
                if packed {
                    pieces.push((Part::Bases, 0..triangle_count.div_ceil(64), 0, false));
                }
                for (triangles, range) in
                    stream_plan(vertex_count, triangle_count, triangle_stride)
                {
                    if triangles {
                        pieces.push((triangle_part, range, triangle_origin, true));
                    } else {
                        pieces.push((Part::Vertices, range, 0, false));
                    }
                }
            } else {
                // Offsets chunks start at even triangles (whole words).
                let per_chunk = |stride: u64| ((READBACK_CHUNK / stride) as usize) & !1;
                let mut split = |part, count: usize, stride, origin| {
                    for start in (0..count).step_by(per_chunk(stride)) {
                        let end = (start + per_chunk(stride)).min(count);
                        pieces.push((part, start..end, origin, false));
                    }
                };
                split(Part::Vertices, vertex_count, 12, 0);
                if packed {
                    split(Part::Bases, triangle_count.div_ceil(64), 4, 0);
                }
                split(triangle_part, triangle_count, triangle_stride, triangle_origin);
                // Consecutive pieces share a chunk up to READBACK_CHUNK bytes:
                // a small member is one submission and one mapping, not one
                // per part. The last member keeps its triangles apart from
                // its vertices and bases, so their decode overlaps the
                // triangles' transfer.
                let last = member + 1 == sizes.len();
                let mut filled = 0_u64;
                for index in 0..pieces.len() {
                    filled += pieces[index].0.bytes(pieces[index].1.len());
                    let next = pieces.get(index + 1);
                    let split = last
                        && next.is_some_and(|piece| matches!(piece.0, Part::Triangles | Part::Offsets))
                        && !matches!(pieces[index].0, Part::Triangles | Part::Offsets);
                    let next = next.map_or(u64::MAX, |piece| piece.0.bytes(piece.1.len()));
                    if split || filled.saturating_add(next) > READBACK_CHUNK {
                        pieces[index].3 = true;
                        filled = 0;
                    }
                }
            }
            outputs[member].counts = [vertex_count, triangle_count];
            // The last member decodes on the critical path: spread it over
            // the whole pool unless it is small (rayon's fork and join would
            // cost more than it saves).
            let fine = member + 1 == sizes.len() && triangle_count >= FINE_GRAIN_MIN_TRIANGLES;
            outputs[member].grain = if fine { STREAM_GRAIN } else { CHUNK_GRAIN };
            outputs[member].pieces_left = pieces.len();
            let mut open = false;
            for (part, range, origin, close) in pieces {
                let stride = part.stride();
                let bytes = part.bytes(range.len());
                if !open {
                    chunks.push(Chunk {
                        member,
                        buffer: 0,
                        bytes: 0,
                        pieces: Vec::new(),
                    });
                }
                let chunk = chunks.last_mut().expect("a chunk");
                chunk.pieces.push(Piece {
                    part,
                    source: origin + range.start as u64 * stride,
                    target: chunk.bytes,
                    bytes,
                    range,
                });
                chunk.bytes += bytes;
                open = !close;
            }
        }
        // Readback buffers: each member's chunks use its own, in order.
        let mut slots = vec![0_usize; residents.len()];
        for chunk in chunks.iter_mut() {
            let batch = &mut *residents[chunk.member].batch;
            let used = slots[chunk.member];
            slots[chunk.member] += 1;
            chunk.buffer = used;
            let bytes = chunk.bytes;
            if batch.readbacks.get(used).is_none_or(|buffer| buffer.size() < bytes) {
                let size = (bytes + bytes / 4).next_multiple_of(4);
                let buffer = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute level-set readback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                if used < batch.readbacks.len() {
                    batch.readbacks[used] = buffer;
                } else {
                    batch.readbacks.push(buffer);
                }
            }
        }
        let last_member = residents.len() - 1;
        let mut terms = std::mem::take(&mut residents[last_member].batch.volume_terms);
        let batches: Vec<&GpuPreparedLevelSet> =
            residents.iter().map(|resident| &*resident.batch).collect();
        let submissions: Vec<wgpu::SubmissionIndex> = chunks
            .iter()
            .map(|chunk| {
                let batch = batches[chunk.member];
                let mut encoder = device
                    .raw_device()
                    .create_command_encoder(&Default::default());
                for piece in &chunk.pieces {
                    let source = match piece.part {
                        Part::Vertices => &batch.outputs.vertex_world,
                        Part::Triangles => &batch.outputs.triangles,
                        Part::Bases | Part::Offsets => &batch.outputs.packed,
                    };
                    encoder.copy_buffer_to_buffer(
                        source,
                        piece.source,
                        &batch.readbacks[chunk.buffer],
                        piece.target,
                        piece.bytes,
                    );
                }
                device.raw_queue().submit([encoder.finish()])
            })
            .collect();
        for (chunk, submission) in chunks.iter().zip(submissions) {
            let buffer = &batches[chunk.member].readbacks[chunk.buffer];
            // The last member sums its volume while decoding (always on
            // wasm, which has no helper threads); the others hand it to a
            // thread once complete.
            let inline = chunk.member == last_member || cfg!(target_arch = "wasm32");
            let output = &mut outputs[chunk.member];
            read_with(&device, buffer, chunk.bytes, Some(submission), |mapped| {
                for piece in &chunk.pieces {
                    let bytes = &mapped[piece.target as usize..(piece.target + piece.bytes) as usize];
                    output.piece(piece, bytes, inline, &mut terms)?;
                }
                if output.pieces_left == 0 && !inline {
                    output.defer();
                }
                Ok::<(), GpuMeshAssetError>(())
            })
            .await??;
        }
        drop(batches);
        let mut meshes = Vec::with_capacity(residents.len());
        for ((resident, output), &[vertex_count, triangle_count]) in
            residents.iter().zip(outputs.iter_mut()).zip(&sizes)
        {
            let (vertices, triangles, signed_volume, topology_time) =
                output.finish(vertex_count, triangle_count)?;
            let retained = resident.result.expect("retained counts");
            meshes.push(resident.batch.cpu.assemble_gpu_result(
                vertices,
                triangles,
                retained.counts,
                retained.boundary_edges,
                retained.orientation_conflicts,
                retained.degenerate_triangles,
                signed_volume,
                retained.extraction_time,
                topology_time,
            )?);
        }
        residents[last_member].batch.volume_terms = terms;
        Ok(meshes)
    }
}

/// The download order of a streaming member: `(is triangles, elements)`
/// pieces. Vertices and triangles are cut into the same number of slices of
/// at most about [`STREAM_SLICE`] bytes; vertex slice k+1 comes before
/// triangle slice k, so a triangle slice usually finds every vertex it uses.
/// Triangle slices start at even triangles (whole offset words). Both lists
/// cover their elements exactly once, in order.
fn stream_plan(
    vertex_count: usize,
    triangle_count: usize,
    triangle_stride: u64,
) -> Vec<(bool, std::ops::Range<usize>)> {
    let slices = (vertex_count as u64 * 12)
        .max(triangle_count as u64 * triangle_stride)
        .div_ceil(STREAM_SLICE)
        .max(1);
    let mut plan = Vec::with_capacity(2 * slices as usize);
    for slice in 0..=slices {
        if slice < slices {
            let vertices = slice_bound(vertex_count, slice, slices)
                ..slice_bound(vertex_count, slice + 1, slices);
            if !vertices.is_empty() {
                plan.push((false, vertices));
            }
        }
        let Some(slice) = slice.checked_sub(1) else {
            continue;
        };
        let triangles = slice_bound(triangle_count, slice, slices) & !1
            ..if slice + 1 == slices {
                triangle_count
            } else {
                slice_bound(triangle_count, slice + 1, slices) & !1
            };
        if !triangles.is_empty() {
            plan.push((true, triangles));
        }
    }
    plan
}

/// `count * slice / slices` for `slice <= slices`, the start of slice
/// `slice` of `count` elements. The product runs in u64: usize is 32 bits on
/// wasm32, where `count * slice` passes 2^32 for outputs of a few million
/// elements. Counts are u32 GPU counters and `slices` stays below 2^17, so
/// the product stays below 2^49; the quotient is at most `count`, so the cast
/// back is lossless.
fn slice_bound(count: usize, slice: u64, slices: u64) -> usize {
    debug_assert!(slices > 0 && slice <= slices);
    (count as u64 * slice / slices) as usize
}

/// Bytes per download chunk of a member that does not stream: a multiple of
/// the 12-, 6- and 4-byte records.
const READBACK_CHUNK: u64 = 12 << 18;
/// Bytes of one vertex or triangle slice of a streaming member (one chunk
/// holds a triangle slice and the next vertex slice).
const STREAM_SLICE: u64 = 12 << 16;
/// The last member streams from this many triangles on.
const STREAM_MIN_TRIANGLES: usize = 1 << 16;
/// The last member decodes in small rayon tasks from this many triangles on.
const FINE_GRAIN_MIN_TRIANGLES: usize = 1 << 15;
/// Host output of fewer bytes is not pre-faulted.
#[cfg(not(target_arch = "wasm32"))]
const PREFAULT_MIN_BYTES: usize = 1 << 19;
/// Rayon task sizes (triangles, copied bytes) of the last member's decode:
/// a slice must spread over the whole pool.
const STREAM_GRAIN: Grain = Grain {
    triangles: 1 << 11,
    bytes: 1 << 16,
};
/// Rayon task sizes of the other members' decode.
const CHUNK_GRAIN: Grain = Grain {
    triangles: 1 << 14,
    bytes: 1 << 18,
};

/// Rayon task sizes of a decode (unused on wasm).
#[derive(Clone, Copy)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct Grain {
    triangles: usize,
    bytes: usize,
}

#[derive(Clone, Copy)]
enum Part {
    Vertices,
    Triangles,
    Bases,
    Offsets,
}

impl Part {
    /// Bytes per element.
    fn stride(self) -> u64 {
        match self {
            Part::Vertices | Part::Triangles => 12,
            Part::Bases => 4,
            Part::Offsets => 6,
        }
    }

    /// Copied bytes of `elements` elements (whole words).
    fn bytes(self, elements: usize) -> u64 {
        (elements as u64 * self.stride()).next_multiple_of(4)
    }
}

/// Elements `range` of `part`, copied from byte `source` of the member's
/// output buffer to byte `target` of the chunk's readback buffer.
struct Piece {
    part: Part,
    range: std::ops::Range<usize>,
    source: u64,
    target: u64,
    bytes: u64,
}

/// One submission: pieces of `member` copied into its readback buffer
/// `buffer`.
struct Chunk {
    member: usize,
    buffer: usize,
    bytes: u64,
    pieces: Vec<Piece>,
}

/// One member's host output: vertices, triangles, signed volume and the
/// time spent summing it.
type HostOutput = (Vec<[f32; 3]>, Vec<[u32; 3]>, f64, Duration);

#[cfg(not(target_arch = "wasm32"))]
type Pending<T> = Option<std::thread::JoinHandle<T>>;
#[cfg(target_arch = "wasm32")]
type Pending<T> = Option<std::marker::PhantomData<T>>;

/// A member's host output while its pieces arrive.
struct MemberDecode {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    prefaulted: Pending<(Vec<[f32; 3]>, Vec<[u32; 3]>)>,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    allocated: bool,
    bases: Vec<u32>,
    /// Output vertices and triangles.
    counts: [usize; 2],
    grain: Grain,
    pieces_left: usize,
    /// Vertices `0..vertices_ready` have arrived.
    vertices_ready: usize,
    /// Triangles `0..arrived` have arrived; `0..summed` are in the sum.
    arrived: usize,
    summed: usize,
    signed_volume: f64,
    topology_time: Duration,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    deferred: Pending<HostOutput>,
}

impl MemberDecode {
    fn new(last_sizes: Option<[usize; 2]>) -> Self {
        // Small outputs fault fewer pages than a thread spawn costs.
        #[cfg(not(target_arch = "wasm32"))]
        let prefaulted = last_sizes
            .filter(|[vertices, triangles]| (vertices + triangles) * 12 >= PREFAULT_MIN_BYTES)
            .map(|[vertices, triangles]| {
                std::thread::spawn(move || {
                    (touched_vec::<[f32; 3]>(vertices), touched_vec::<[u32; 3]>(triangles))
                })
            });
        #[cfg(target_arch = "wasm32")]
        let prefaulted = {
            let _ = last_sizes;
            None
        };
        Self {
            prefaulted,
            vertices: Vec::new(),
            triangles: Vec::new(),
            allocated: false,
            bases: Vec::new(),
            counts: [0; 2],
            grain: CHUNK_GRAIN,
            pieces_left: 0,
            vertices_ready: 0,
            arrived: 0,
            summed: 0,
            signed_volume: 0.0,
            topology_time: Duration::ZERO,
            deferred: None,
        }
    }

    /// Sizes the output vectors, from the pre-faulted ones when they fit.
    fn allocate(&mut self) -> GpuMeshAssetResult<()> {
        if self.allocated {
            return Ok(());
        }
        self.allocated = true;
        let [vertex_count, triangle_count] = self.counts;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(handle) = self.prefaulted.take() {
            let (mut vertices, mut triangles) = handle.join().map_err(|_| {
                GpuMeshAssetError::Execution("level-set output pre-fault panicked".into())
            })?;
            if vertices.len() >= vertex_count {
                vertices.truncate(vertex_count);
                self.vertices = vertices;
            }
            if triangles.len() >= triangle_count {
                triangles.truncate(triangle_count);
                self.triangles = triangles;
            }
        }
        if self.vertices.len() != vertex_count {
            self.vertices = vec![[0.0; 3]; vertex_count];
        }
        if self.triangles.len() != triangle_count {
            self.triangles = vec![[0; 3]; triangle_count];
        }
        Ok(())
    }

    /// Decodes one arrived piece. `inline` members sum their signed volume
    /// while they arrive: each triangle's term is computed with its decode
    /// when its vertices have arrived (else marked NaN, a value no term of
    /// finite vertices takes, and computed later), and the terms are added
    /// in triangle order (the CPU's sequential sum). `terms` holds them.
    fn piece(
        &mut self,
        piece: &Piece,
        bytes: &[u8],
        inline: bool,
        terms: &mut Vec<f64>,
    ) -> GpuMeshAssetResult<()> {
        self.allocate()?;
        self.pieces_left -= 1;
        let range = piece.range.clone();
        match piece.part {
            Part::Vertices => {
                copy_mapped(&mut self.vertices[range.clone()], bytes, self.grain);
                self.vertices_ready = range.end;
            }
            Part::Bases => {
                self.bases.resize(range.end, 0);
                copy_mapped(&mut self.bases[range], bytes, self.grain);
            }
            Part::Triangles | Part::Offsets => {
                let target = &mut self.triangles[range.clone()];
                let volume = if inline {
                    if terms.len() < self.counts[1] {
                        terms.resize(self.counts[1], 0.0);
                    }
                    Some((&self.vertices[..self.vertices_ready], &mut terms[range.clone()]))
                } else {
                    None
                };
                let started = Instant::now();
                match piece.part {
                    Part::Offsets => {
                        unpack_triangles(target, range.start, &self.bases, bytes, volume, self.grain)
                    }
                    _ => {
                        copy_mapped(target, bytes, self.grain);
                        if let Some((vertices, terms)) = volume {
                            triangle_terms(vertices, target, terms, self.grain);
                        }
                    }
                }
                if inline {
                    self.topology_time += started.elapsed();
                }
                self.arrived = range.end;
            }
        }
        if inline {
            if self.pieces_left == 0 {
                self.vertices_ready = self.counts[0];
            }
            self.sum_arrived(terms);
        }
        Ok(())
    }

    /// Adds the terms of the arrived triangles to the sum, in order, until a
    /// triangle uses a vertex that has not arrived yet. Terms left NaN by an
    /// earlier decode are computed (in parallel) once their vertices arrive.
    fn sum_arrived(&mut self, terms: &mut [f64]) {
        let started = Instant::now();
        let vertices = &self.vertices;
        let mut signed_volume = self.signed_volume;
        let mut index = self.summed;
        while index < self.arrived {
            let mut term = terms[index];
            if term.is_nan() {
                let triangle = self.triangles[index];
                if triangle.iter().any(|&vertex| vertex as usize >= self.vertices_ready) {
                    break;
                }
                refresh_terms(
                    &vertices[..self.vertices_ready],
                    &self.triangles[index + 1..self.arrived],
                    &mut terms[index + 1..self.arrived],
                    self.grain,
                );
                term = level_set_volume_term(vertices, triangle);
            }
            signed_volume += term;
            index += 1;
        }
        self.signed_volume = signed_volume;
        self.summed = index;
        self.topology_time += started.elapsed();
    }

    /// Moves a complete member to its own thread for the signed-volume sum.
    fn defer(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let vertices = std::mem::take(&mut self.vertices);
            let triangles = std::mem::take(&mut self.triangles);
            self.deferred = Some(std::thread::spawn(move || {
                let started = Instant::now();
                let mut terms = Vec::new();
                volume_terms(&vertices, &triangles, &mut terms);
                let mut signed_volume = 0.0_f64;
                for &term in &terms {
                    signed_volume += term;
                }
                (vertices, triangles, signed_volume, started.elapsed())
            }));
        }
    }

    /// The member's output once every piece has arrived.
    fn finish(&mut self, vertex_count: usize, triangle_count: usize) -> GpuMeshAssetResult<HostOutput> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(handle) = self.deferred.take() {
            return handle
                .join()
                .map_err(|_| GpuMeshAssetError::Execution("level-set volume sum panicked".into()));
        }
        self.allocate()?;
        if self.summed != triangle_count || self.vertices.len() != vertex_count {
            return Err(GpuMeshAssetError::Execution(
                "level-set download ended before every triangle was summed".into(),
            ));
        }
        Ok((
            std::mem::take(&mut self.vertices),
            std::mem::take(&mut self.triangles),
            self.signed_volume,
            self.topology_time,
        ))
    }
}

/// A zeroed vector whose pages are already faulted in (in parallel).
#[cfg(not(target_arch = "wasm32"))]
fn touched_vec<T: bytemuck::Pod + Send>(len: usize) -> Vec<T> {
    use rayon::prelude::*;
    let mut values = vec![T::zeroed(); len];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut values);
    bytes.par_chunks_mut(1 << 16).for_each(|chunk| {
        for page in (0..chunk.len()).step_by(4096) {
            // SAFETY: `page` is in bounds; a volatile store of the value the
            // byte already holds only forces the page in.
            unsafe { std::ptr::write_volatile(chunk.as_mut_ptr().add(page), 0) };
        }
    });
    values
}

/// Copies mapped bytes into `target` (in parallel on native).
fn copy_mapped<T: bytemuck::Pod>(target: &mut [T], mapped: &[u8], grain: Grain) {
    let target: &mut [u8] = bytemuck::cast_slice_mut(target);
    let mapped = &mapped[..target.len()];
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        target
            .par_chunks_mut(grain.bytes)
            .zip(mapped.par_chunks(grain.bytes))
            .for_each(|(target, source)| target.copy_from_slice(source));
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = grain;
        target.copy_from_slice(mapped);
    }
}

/// The volume term of `triangle`, or NaN when it uses a vertex beyond
/// `vertices` (the vertices that have arrived).
fn arrived_term(vertices: &[[f32; 3]], triangle: [u32; 3]) -> f64 {
    if triangle.iter().all(|&vertex| (vertex as usize) < vertices.len()) {
        level_set_volume_term(vertices, triangle)
    } else {
        f64::NAN
    }
}

/// Triangles `first..` from their u16 offsets and 64-triangle block bases,
/// with their volume terms (see [`arrived_term`]) when `volume` is given.
fn unpack_triangles(
    target: &mut [[u32; 3]],
    first: usize,
    bases: &[u32],
    mapped: &[u8],
    volume: Option<(&[[f32; 3]], &mut [f64])>,
    grain: Grain,
) {
    let offsets: &[u16] = bytemuck::cast_slice(&mapped[..target.len() * 6]);
    let unpack = |index: usize, triangle: &mut [u32; 3]| {
        let base = bases[(first + index) / 64];
        let offsets = &offsets[index * 3..index * 3 + 3];
        *triangle = [
            base + u32::from(offsets[0]),
            base + u32::from(offsets[1]),
            base + u32::from(offsets[2]),
        ];
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        match volume {
            Some((vertices, terms)) => target
                .par_iter_mut()
                .zip(terms.par_iter_mut())
                .with_min_len(grain.triangles)
                .enumerate()
                .for_each(|(index, (triangle, term))| {
                    unpack(index, triangle);
                    *term = arrived_term(vertices, *triangle);
                }),
            None => target
                .par_iter_mut()
                .with_min_len(grain.triangles)
                .enumerate()
                .for_each(|(index, triangle)| unpack(index, triangle)),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (index, triangle) in target.iter_mut().enumerate() {
            unpack(index, triangle);
        }
        if let Some((vertices, terms)) = volume {
            triangle_terms(vertices, target, terms, grain);
        }
    }
}

/// Computes the terms of `triangles` still marked NaN (see [`arrived_term`]).
fn refresh_terms(vertices: &[[f32; 3]], triangles: &[[u32; 3]], terms: &mut [f64], grain: Grain) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        triangles
            .par_iter()
            .zip(terms.par_iter_mut())
            .with_min_len(grain.triangles)
            .filter(|(_, term)| term.is_nan())
            .for_each(|(&triangle, term)| *term = arrived_term(vertices, triangle));
    }
    #[cfg(target_arch = "wasm32")]
    let _ = grain;
    #[cfg(target_arch = "wasm32")]
    for (&triangle, term) in triangles.iter().zip(terms.iter_mut()) {
        if term.is_nan() {
            *term = arrived_term(vertices, triangle);
        }
    }
}

/// The volume terms of `triangles` (see [`arrived_term`]).
fn triangle_terms(vertices: &[[f32; 3]], triangles: &[[u32; 3]], terms: &mut [f64], grain: Grain) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        triangles
            .par_iter()
            .zip(terms.par_iter_mut())
            .with_min_len(grain.triangles)
            .for_each(|(&triangle, term)| *term = arrived_term(vertices, triangle));
    }
    #[cfg(target_arch = "wasm32")]
    let _ = grain;
    #[cfg(target_arch = "wasm32")]
    for (&triangle, term) in triangles.iter().zip(terms.iter_mut()) {
        *term = arrived_term(vertices, triangle);
    }
}

/// The signed-volume terms of `triangles`, in order.
#[cfg(not(target_arch = "wasm32"))]
fn volume_terms(vertices: &[[f32; 3]], triangles: &[[u32; 3]], terms: &mut Vec<f64>) {
    use rayon::prelude::*;
    triangles
        .par_iter()
        .with_min_len(1 << 14)
        .map(|&triangle| level_set_volume_term(vertices, triangle))
        .collect_into_vec(terms);
}

/// Maps `buffer[..size]` once the submission completes and hands the
/// mapped bytes to `consume` (no intermediate copy).
async fn read_with<T>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
    consume: impl FnOnce(&[u8]) -> T,
) -> GpuMeshAssetResult<T> {
    let slice = buffer.slice(..size.max(4));
    let (sender, receiver) = oneshot::channel();
    let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = fired.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        flag.store(true, std::sync::atomic::Ordering::Release);
        let _ = sender.send(result);
    });
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        // Later download chunks keep the queue busy: stop polling as soon
        // as this buffer's own mapping callback fired.
        Some(submission) => device.finish_polled_until(submission, || {
            fired.load(std::sync::atomic::Ordering::Acquire)
        })?,
        None => {
            device
                .raw_device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (submission, fired);
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("level-set map callback dropped".into()))?;
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let output = {
        let view = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        consume(&view[..size as usize])
    };
    buffer.unmap();
    device.check_device()?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks one streaming plan: both lists cover their elements once, in
    /// order; triangle slices start at even triangles; slices stay near
    /// [`STREAM_SLICE`] bytes; vertex slice k+1 precedes triangle slice k.
    fn check_plan(vertex_count: usize, triangle_count: usize, stride: u64) -> u64 {
        let plan = stream_plan(vertex_count, triangle_count, stride);
        let slices = (vertex_count as u64 * 12)
            .max(triangle_count as u64 * stride)
            .div_ceil(STREAM_SLICE)
            .max(1);
        let (mut vertices, mut triangles) = (0_usize, 0_usize);
        let mut triangle_slices = 0_u64;
        for (is_triangles, range) in plan {
            assert!(!range.is_empty());
            if is_triangles {
                assert_eq!(range.start, triangles, "triangles in order, no gap");
                assert_eq!(range.start % 2, 0, "whole offset words");
                assert!(range.len() as u64 * stride <= STREAM_SLICE + 3 * stride);
                // Vertex slice k+1 (or the last one) came first.
                let ahead = (triangle_slices + 2).min(slices);
                assert!(vertices >= slice_bound(vertex_count, ahead, slices));
                triangles = range.end;
                triangle_slices += 1;
            } else {
                assert_eq!(range.start, vertices, "vertices in order, no gap");
                assert!(range.len() as u64 * 12 <= STREAM_SLICE + 12);
                vertices = range.end;
            }
        }
        assert_eq!(vertices, vertex_count);
        assert_eq!(triangles, triangle_count);
        slices
    }

    #[test]
    fn stream_plan_covers_small_and_large_outputs() {
        for (vertex_count, triangle_count, stride) in [
            (0, 65_536, 6),
            (1, 65_537, 12),
            (33_000, 65_536, 6),
            (358_140, 716_280, 6),
            (358_140, 716_280, 12),
            (8_400_000, 16_800_000, 12),
        ] {
            check_plan(vertex_count, triangle_count, stride);
        }
    }

    /// The counts of the wasm32 overflow: `count * slice` passes 2^32 (it
    /// wrapped in a 32-bit usize before the plan used u64 products), up to
    /// the largest u32 output counts.
    #[test]
    fn stream_plan_products_beyond_32_bits() {
        for (vertex_count, triangle_count, stride) in [
            (12_000_000, 24_000_000, 6),
            (20_000_000, 40_000_000, 6),
            (20_000_000, 40_000_000, 12),
            (u32::MAX as usize / 12, u32::MAX as usize / 6, 6),
            (u32::MAX as usize, u32::MAX as usize, 12),
        ] {
            let slices = check_plan(vertex_count, triangle_count, stride);
            assert!(triangle_count as u64 * (slices - 1) > u64::from(u32::MAX));
        }
        let (count, slices) = (u32::MAX as usize, 1_u64 << 17);
        for slice in [0, 1, slices / 2, slices - 1, slices] {
            let exact = (count as u128 * slice as u128 / slices as u128) as usize;
            assert_eq!(slice_bound(count, slice, slices), exact);
        }
    }
}
