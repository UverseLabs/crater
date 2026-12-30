//! GPU-resident point-cloud voxel downsampling and exact-duplicate
//! consolidation with exactly the results of the CPU
//! [`crate::pointcloud_filters::voxel_downsample`] and
//! [`crate::pointcloud_filters::consolidate_exact_duplicates`]: the same
//! errors, output order (by each output's lowest source), ascending source
//! lists, f64 voxel cells and compensated f64 centroids (evaluated in exact
//! software binary64, `gpu_softf64.wgsl`). Samples are uploaded once; every
//! run keeps its outputs on the GPU (source map, CSR rows, positions, cells,
//! representatives) until downloaded. Grouping is a hash table of lowest
//! sources, a block scan and a stable radix sort (`gpu_point_filters.wgsl`).
//! `DuplicateNormalPolicy::WithinAngle` (platform `atan2`) stays CPU-only.
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_channel::oneshot;
use glam::Vec3;
use thiserror::Error;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::pointcloud_filters::{
    ConsolidatedPoint, DownsampledPoint, DuplicateConsolidationOptions,
    DuplicateConsolidationResult, DuplicateNormalPolicy, PointCloudFilterError,
    VoxelDownsampleOptions, VoxelDownsampleResult, VoxelRepresentativePolicy, check_work,
    check_workspace, duplicate_consolidation_workspace_upper_bound, robust_normalize,
    validate_count, voxel_cell, voxel_representative, voxel_workspace_bytes,
};

/// Samples per scan/radix block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
/// Bounds the single-workgroup chunk scan's sequential part.
const MAX_BLOCKS: usize = 1 << 22;
/// Longest voxel the GPU represents (`LONG_VOXEL` in the shader); longer
/// voxels are finished on the host, so no GPU invocation runs a sequential
/// sum long enough to reach a driver watchdog.
const LONG_VOXEL: usize = 2048;
/// Status bytes read back: the output count, then the four status words.
const STATUS_READBACK_BYTES: u64 = 32;
/// Duplicate clouds below this many samples record their bit-packed source
/// map in the run's own submission (`consolidate_remap`); larger clouds
/// download head bits and non-head outputs after the run, fewer bytes than
/// the fixed-width map once its round trip no longer dominates.
const REMAP_RECORD_SAMPLES: usize = 1 << 17;

#[derive(Debug, Error)]
pub enum GpuPointFilterError {
    /// The CPU contract's own error, for the same input and options.
    #[error(transparent)]
    Filter(#[from] PointCloudFilterError),
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error("the GPU point filters do not support {0}")]
    Unsupported(&'static str),
}

pub type GpuPointFilterResult<T> = Result<T, GpuPointFilterError>;

/// Downloaded groups in output order (the order of each output's lowest
/// source): `sources[offsets[o]..offsets[o + 1]]` ascending.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuPointGroups {
    pub offsets: Vec<u32>,
    pub sources: Vec<u32>,
    pub source_to_output: Vec<u32>,
    pub points: Vec<Vec3>,
    /// Selected source per output; `None` for voxel centroids.
    pub representatives: Option<Vec<u32>>,
}

impl GpuPointGroups {
    pub fn output_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn sources_of(&self, output: usize) -> &[u32] {
        &self.sources[self.offsets[output] as usize..self.offsets[output + 1] as usize]
    }
}

/// A duplicate run emitted as a first-occurrence remap
/// ([`GpuResidentPointGroups::download_remap_into`]): no rows, only the
/// source map and the outputs. Reuse one value across calls to keep its
/// allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuDuplicateRemap {
    /// Output of every sample (outputs in order of their lowest source).
    pub source_to_output: Vec<u32>,
    /// Lowest source of every output (the CPU `representative_source`).
    pub representatives: Vec<u32>,
    /// Position of every output (its representative's sample).
    pub points: Vec<Vec3>,
}

/// (binding, buffer, bound size in bytes or the entire buffer).
type Binding<'a> = (u32, &'a wgpu::Buffer, Option<u64>);

struct Step {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> Result<(u32, u32), GpuMeshAssetError> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "point filter dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn vec3_words(values: &[Vec3]) -> Vec<u32> {
    values
        .iter()
        .flat_map(|value| value.to_array().map(f32::to_bits))
        .collect()
}

fn f64_words(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [(bits >> 32) as u32, bits as u32]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Voxels,
    Duplicates { normals: bool },
}

/// Uploaded samples, outputs and recorded passes of one prepared filter.
struct Engine {
    device: GpuMeshDevice,
    sample_count: usize,
    params: wgpu::Buffer,
    status: wgpu::Buffer,
    status_readback: wgpu::Buffer,
    /// `pack_download`, `pack_rows`, their output and the reused staging
    /// buffer (head bits, non-head outputs, non-head row sources, then
    /// centroids or representatives).
    pack: [Step; 2],
    /// `pack_remap` (duplicates below `REMAP_RECORD_SAMPLES` samples): the
    /// source map at `remap_bits` bits per sample in `packed`.
    remap: Option<Step>,
    packed: wgpu::Buffer,
    readback: wgpu::Buffer,
    table: wgpu::Buffer,
    head_sums: wgpu::Buffer,
    source_to_output: wgpu::Buffer,
    offsets: wgpu::Buffer,
    sources: wgpu::Buffer,
    out_points: wgpu::Buffer,
    /// Voxel cells (6 words per output) or duplicate normals (3).
    out_extra: wgpu::Buffer,
    out_representatives: wgpu::Buffer,
    /// Voxels the host finishes: (output, row start, row end) triples.
    long_voxels: wgpu::Buffer,
    /// `voxel_keys` (voxels) or `count_positions`, `work_reduce` (ExactBits).
    prefix: Vec<Step>,
    /// ExactBits position table and counts, cleared per run.
    position_table: Option<(wgpu::Buffer, wgpu::Buffer)>,
    steps: Vec<Step>,
    /// Output count of the last voxel emit (0 before the first): the
    /// capacity the next `downsample_emit` records for its rows readback.
    emit_outputs: AtomicUsize,
}

/// What a run's own submission also copies into `readback`.
#[derive(Clone, Copy)]
enum Recorded {
    None,
    /// Status, then the bit-packed source map (`pack_remap`).
    Remap,
    /// Status, every row source, `capacity + 1` offsets, then `capacity`
    /// outputs of `extra_words` words each from `out_points` (3) or
    /// `out_representatives` (1); see [`Engine::copy_rows`].
    Rows { capacity: usize, extra_words: usize },
}

struct Recorder<'a> {
    device: &'a crate::gpu_kept::KeptDevice,
    module: wgpu::ShaderModule,
}

impl Recorder<'_> {
    fn step(&self, entry_point: &str, bindings: &[Binding<'_>], dispatch: (u32, u32)) -> Step {
        let pipeline = self
            .device
            .kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &self.module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            });
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(binding, buffer, size)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: size.and_then(NonZeroU64::new),
                }),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry_point),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Step {
            pipeline,
            bind_group,
            dispatch,
        }
    }

    /// In-place exclusive scan of `length` words of `data`; `sums` ends with
    /// the total.
    fn scan(
        &self,
        limits: &wgpu::Limits,
        data: &wgpu::Buffer,
        length: usize,
        sums: &wgpu::Buffer,
    ) -> Result<[Step; 3], GpuMeshAssetError> {
        let chunks = dispatch(limits, length.div_ceil(BLOCK))?;
        let data_size = Some(length as u64 * 4);
        let sums_size = Some((length.div_ceil(BLOCK) as u64 + 1) * 4);
        Ok([
            self.step(
                "scan_reduce",
                &[(8, data, data_size), (9, sums, sums_size)],
                chunks,
            ),
            self.step("scan_chunks", &[(9, sums, sums_size)], (1, 1)),
            self.step(
                "scan_apply",
                &[(8, data, data_size), (9, sums, sums_size)],
                chunks,
            ),
        ])
    }
}

impl Engine {
    fn new(
        device: &GpuMeshDevice,
        points: &[Vec3],
        normals: Option<&[Vec3]>,
        kind: Kind,
    ) -> Result<Self, GpuMeshAssetError> {
        device.check_device()?;
        let sample_count = points.len();
        let blocks = sample_count.div_ceil(BLOCK).max(1);
        if blocks > MAX_BLOCKS || sample_count >= (1 << 30) {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        let voxels = kind == Kind::Voxels;
        let limits = device.raw_limits();
        let raw = device.raw_device();
        let n = sample_count as u64;
        let table_slots = (sample_count * 2).next_power_of_two().max(2) as u64;
        let hist_length = 256 * blocks;
        let max_binding = u64::from(limits.max_storage_buffer_binding_size);
        for (resource, required) in [
            ("point filter hash table", table_slots * 4),
            ("point filter voxel keys", if voxels { n * 24 } else { 0 }),
            ("point filter samples", n * 12),
            ("point filter radix histogram", hist_length as u64 * 4),
        ] {
            if required > max_binding {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required,
                    limit: max_binding,
                });
            }
        }
        let recorder = Recorder {
            device: raw,
            module: raw.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute GPU point filters shader"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        include_str!("shaders/gpu_softf64.wgsl"),
                        include_str!("shaders/gpu_point_filters.wgsl")
                    )
                    .into(),
                ),
            }),
        };
        let queue = device.raw_queue();
        let uniform = |label, contents: &[u32]| {
            let buffer = raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (contents.len() as u64 * 4).max(16),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(contents));
            buffer
        };
        let has_normals = matches!(kind, Kind::Duplicates { normals: true });
        let mut params_words = [0u32; 16];
        params_words[0] = sample_count as u32;
        params_words[1] = table_slots as u32 - 1;
        params_words[12] = blocks as u32;
        params_words[13] = u32::from(has_normals);
        let params = uniform("BoolCompute point filter params", &params_words);
        let words = n * 4;
        let points_buffer = storage(raw, "BoolCompute point filter samples", n * 12);
        queue.write_buffer(&points_buffer, 0, bytemuck::cast_slice(&vec3_words(points)));
        let normals_buffer = storage(
            raw,
            "BoolCompute point filter normals",
            if has_normals { n * 12 } else { 0 },
        );
        if let (true, Some(normals)) = (has_normals, normals) {
            queue.write_buffer(&normals_buffer, 0, bytemuck::cast_slice(&vec3_words(normals)));
        }
        let keys = storage(
            raw,
            "BoolCompute point filter voxel keys",
            if voxels { n * 24 } else { 0 },
        );
        let status = storage(raw, "BoolCompute point filter status", 16);
        let table = storage(raw, "BoolCompute point filter table", table_slots * 4);
        let head_sums = storage(
            raw,
            "BoolCompute point filter head sums",
            (blocks as u64 + 1) * 4,
        );
        let source_to_output = storage(raw, "BoolCompute point filter source map", words);
        let offsets = storage(raw, "BoolCompute point filter offsets", words + 4);
        let out_points = storage(raw, "BoolCompute point filter positions", n * 12);
        let out_extra = storage(
            raw,
            "BoolCompute point filter cells or normals",
            match kind {
                Kind::Voxels => n * 24,
                Kind::Duplicates { normals: true } => n * 12,
                Kind::Duplicates { normals: false } => 0,
            },
        );
        let out_representatives = storage(
            raw,
            "BoolCompute point filter representatives",
            if voxels { words } else { 0 },
        );
        let group_slot = storage(raw, "BoolCompute point filter slots", words);
        let ranks = storage(raw, "BoolCompute point filter ranks", words);
        let keys_a = storage(raw, "BoolCompute point filter radix keys A", words);
        let values_a = storage(raw, "BoolCompute point filter radix sources A", words);
        let keys_b = storage(raw, "BoolCompute point filter radix keys B", words);
        let values_b = storage(raw, "BoolCompute point filter radix sources B", words);
        let histogram = storage(
            raw,
            "BoolCompute point filter histogram",
            hist_length as u64 * 4,
        );
        let hist_sums = storage(
            raw,
            "BoolCompute point filter histogram sums",
            (hist_length.div_ceil(BLOCK) as u64 + 1) * 4,
        );
        // The scan total is its last word; bind exactly that many.
        let head_sums_size = Some((blocks as u64 + 1) * 4);
        let samples = dispatch(limits, sample_count.div_ceil(256))?;
        let block_groups = dispatch(limits, blocks)?;
        let p = &params;

        let mut prefix = Vec::new();
        let mut position_table = None;
        match kind {
            Kind::Voxels => prefix.push(recorder.step(
                "voxel_keys",
                &[
                    (0, p, None),
                    (2, &points_buffer, None),
                    (4, &keys, None),
                    (23, &status, None),
                ],
                samples,
            )),
            Kind::Duplicates { normals: true } => {
                let second = storage(
                    raw,
                    "BoolCompute point filter position table",
                    table_slots * 4,
                );
                let counts = storage(
                    raw,
                    "BoolCompute point filter position counts",
                    table_slots * 4,
                );
                prefix.push(recorder.step(
                    "count_positions",
                    &[
                        (0, p, None),
                        (2, &points_buffer, None),
                        (3, &normals_buffer, None),
                        (4, &keys, None),
                        (5, &second, None),
                        (23, &status, None),
                        (24, &counts, None),
                    ],
                    samples,
                ));
                prefix.push(recorder.step(
                    "work_reduce",
                    &[(24, &counts, None), (23, &status, None)],
                    dispatch(limits, (table_slots as usize).div_ceil(256))?,
                ));
                position_table = Some((second, counts));
            }
            Kind::Duplicates { normals: false } => {}
        }

        let mut steps = vec![
            recorder.step(
                "insert",
                &[
                    (0, p, None),
                    (2, &points_buffer, None),
                    (3, &normals_buffer, None),
                    (4, &keys, None),
                    (5, &table, None),
                    (6, &group_slot, None),
                    (23, &status, None),
                ],
                samples,
            ),
            recorder.step(
                "heads",
                &[
                    (0, p, None),
                    (5, &table, None),
                    (6, &group_slot, None),
                    (7, &ranks, None),
                ],
                samples,
            ),
        ];
        steps.extend(recorder.scan(limits, &ranks, sample_count, &head_sums)?);
        steps.push(recorder.step(
            "assign",
            &[
                (0, p, None),
                (5, &table, None),
                (6, &group_slot, None),
                (7, &ranks, None),
                (11, &source_to_output, None),
                (14, &keys_a, None),
                (15, &values_a, None),
            ],
            samples,
        ));
        // Output IDs are below the sample count: 8 bits per radix pass.
        let bits = (usize::BITS - sample_count.saturating_sub(1).leading_zeros()).max(1);
        let passes = bits.div_ceil(8) as usize;
        let ping = [(&keys_a, &values_a), (&keys_b, &values_b)];
        let hist_size = Some(hist_length as u64 * 4);
        for pass in 0..passes {
            let pass_uniform = uniform(
                "BoolCompute point filter radix pass",
                &[pass as u32 * 8, blocks as u32, 0, 0],
            );
            let (keys_in, values_in) = ping[pass % 2];
            let (keys_out, values_out) = ping[(pass + 1) % 2];
            steps.push(recorder.step(
                "radix_hist",
                &[
                    (0, p, None),
                    (1, &pass_uniform, None),
                    (12, keys_in, None),
                    (8, &histogram, hist_size),
                ],
                block_groups,
            ));
            steps.extend(recorder.scan(limits, &histogram, hist_length, &hist_sums)?);
            steps.push(recorder.step(
                "radix_scatter",
                &[
                    (0, p, None),
                    (1, &pass_uniform, None),
                    (12, keys_in, None),
                    (13, values_in, None),
                    (14, keys_out, None),
                    (15, values_out, None),
                    (16, &histogram, hist_size),
                ],
                block_groups,
            ));
        }
        let (final_keys, final_values) = ping[passes % 2];
        let long_voxels = storage(
            raw,
            "BoolCompute point filter long voxels",
            if voxels {
                (sample_count / (LONG_VOXEL + 1) + 1) as u64 * 12
            } else {
                0
            },
        );
        steps.push(recorder.step(
            "row_offsets",
            &[(0, p, None), (12, final_keys, None), (17, &offsets, None)],
            samples,
        ));
        if voxels {
            steps.push(recorder.step(
                "represent_voxels",
                &[
                    (0, p, None),
                    (2, &points_buffer, None),
                    (4, &keys, None),
                    (10, &head_sums, head_sums_size),
                    (17, &offsets, None),
                    (18, final_values, None),
                    (19, &out_points, None),
                    (20, &out_extra, None),
                    (21, &out_representatives, None),
                ],
                dispatch(limits, sample_count.div_ceil(64))?,
            ));
            steps.push(recorder.step(
                "long_voxel_list",
                &[
                    (10, &head_sums, head_sums_size),
                    (17, &offsets, None),
                    (23, &status, None),
                    (26, &long_voxels, None),
                ],
                samples,
            ));
        } else {
            let mut bindings = vec![
                (0, p, None),
                (2, &points_buffer, None),
                (3, &normals_buffer, None),
                (10, &head_sums, head_sums_size),
                (17, &offsets, None),
                (18, final_values, None),
                (19, &out_points, None),
                (22, &out_extra, None),
            ];
            bindings.sort_by_key(|binding| binding.0);
            steps.push(recorder.step("represent_duplicates", &bindings, samples));
        }
        let packed = storage(
            raw,
            "BoolCompute point filter packed download",
            (sample_count.div_ceil(32) as u64 + 2 * n) * 4,
        );
        let pack_samples = recorder.step(
            "pack_download",
            &[
                (0, p, None),
                (5, &table, None),
                (6, &group_slot, None),
                (7, &ranks, None),
                (11, &source_to_output, None),
                (25, &packed, None),
            ],
            dispatch(limits, sample_count.div_ceil(32 * 256))?,
        );
        let pack_rows = recorder.step(
            "pack_rows",
            &[
                (0, p, None),
                (5, &table, None),
                (6, &group_slot, None),
                (10, &head_sums, head_sums_size),
                (11, &source_to_output, None),
                (18, final_values, None),
                (25, &packed, None),
            ],
            samples,
        );
        let pack = [pack_samples, pack_rows];
        let remap = match remap_words(sample_count) {
            Some(words) if !voxels && sample_count < REMAP_RECORD_SAMPLES => Some(recorder.step(
                "pack_remap",
                &[(0, p, None), (11, &source_to_output, None), (25, &packed, None)],
                dispatch(limits, words.div_ceil(256))?,
            )),
            _ => None,
        };
        let sources = final_values.clone();
        Ok(Self {
            device: device.clone(),
            sample_count,
            params,
            status,
            status_readback: raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute point filter status readback"),
                size: STATUS_READBACK_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            pack,
            remap,
            packed,
            readback: raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute point filter readback"),
                // The remap download puts the status words first.
                size: (sample_count.div_ceil(32) as u64 + 5 * n) * 4 + STATUS_READBACK_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            table,
            head_sums,
            source_to_output,
            offsets,
            sources,
            out_points,
            out_extra,
            out_representatives,
            long_voxels,
            prefix,
            position_table,
            steps,
            emit_outputs: AtomicUsize::new(0),
        })
    }

    /// Writes the run's parameters and submits every pass. With `remap`,
    /// the same submission also packs the source map and copies it, after
    /// the status words, into `readback` (one map emits the run).
    fn submit(
        &self,
        mode: u32,
        policy: u32,
        origin_size: [u32; 8],
        work: bool,
        recorded: Recorded,
    ) -> Result<wgpu::SubmissionIndex, GpuMeshAssetError> {
        self.device.check_device()?;
        let queue = self.device.raw_queue();
        let mut header = [0u32; 12];
        header[0] = self.sample_count as u32;
        header[1] = (self.table.size() / 4) as u32 - 1;
        header[2] = mode;
        header[3] = policy;
        header[4..12].copy_from_slice(&origin_size);
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&header));
        queue.write_buffer(
            &self.status,
            0,
            bytemuck::cast_slice(&[u32::MAX, 0u32, 0, 0]),
        );
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU point filters"),
                });
        encoder.clear_buffer(&self.table, 0, None);
        if let (true, Some((second, counts))) = (work, &self.position_table) {
            encoder.clear_buffer(second, 0, None);
            encoder.clear_buffer(counts, 0, None);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU point filters"),
                timestamp_writes: None,
            });
            let prefix = self
                .prefix
                .iter()
                .filter(|_| mode == 2 || work);
            let remap = matches!(recorded, Recorded::Remap);
            let remap_step = self.remap.as_ref().filter(|_| remap);
            for step in prefix.chain(&self.steps).chain(remap_step) {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
        }
        self.copy_status(&mut encoder, &self.status_readback);
        match recorded {
            Recorded::None => {}
            Recorded::Remap => self.copy_remap(&mut encoder)?,
            Recorded::Rows {
                capacity,
                extra_words,
            } => self.copy_rows(&mut encoder, capacity, extra_words)?,
        }
        Ok(queue.submit([encoder.finish()]))
    }

    /// Readback layout of [`Recorded::Rows`]: byte offsets of the sources,
    /// offsets and extra words, and the total, or `None` if it would not
    /// fit `readback`.
    fn rows_layout(&self, capacity: usize, extra_words: usize) -> Option<[u64; 4]> {
        let n = self.sample_count as u64;
        let capacity = capacity as u64;
        let sources = STATUS_READBACK_BYTES;
        let offsets = sources + n * 4;
        let extra = offsets + (capacity + 1) * 4;
        let total = extra + capacity * extra_words as u64 * 4;
        (capacity <= n && extra_words <= 3 && total <= self.readback.size())
            .then_some([sources, offsets, extra, total])
    }

    /// Status words, every row source, the first `capacity + 1` offsets and
    /// the first `capacity` outputs' extra words into `readback`, in the
    /// run's own submission (the output count is not known yet).
    fn copy_rows(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        capacity: usize,
        extra_words: usize,
    ) -> Result<(), GpuMeshAssetError> {
        let [sources, offsets, extra, total] = self
            .rows_layout(capacity, extra_words)
            .ok_or_else(|| GpuMeshAssetError::Execution("no rows download".into()))?;
        self.copy_status(encoder, &self.readback);
        let n = self.sample_count as u64;
        encoder.copy_buffer_to_buffer(&self.sources, 0, &self.readback, sources, n * 4);
        encoder.copy_buffer_to_buffer(&self.offsets, 0, &self.readback, offsets, extra - offsets);
        if total > extra {
            let source = if extra_words == 3 {
                &self.out_points
            } else {
                &self.out_representatives
            };
            encoder.copy_buffer_to_buffer(source, 0, &self.readback, extra, total - extra);
        }
        Ok(())
    }

    /// The output count, then the four status words, into `target[..20]`.
    fn copy_status(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) {
        encoder.copy_buffer_to_buffer(
            &self.head_sums,
            self.sample_count.div_ceil(BLOCK) as u64 * 4,
            target,
            0,
            4,
        );
        encoder.copy_buffer_to_buffer(&self.status, 0, target, 4, 16);
    }

    /// Status words, then the packed source map, into `readback` (after
    /// `pack_remap` ran).
    fn copy_remap(&self, encoder: &mut wgpu::CommandEncoder) -> Result<(), GpuMeshAssetError> {
        let words = remap_words(self.sample_count)
            .filter(|_| self.remap.is_some())
            .ok_or_else(|| GpuMeshAssetError::Execution("no remap download".into()))?;
        self.copy_status(encoder, &self.readback);
        encoder.copy_buffer_to_buffer(
            &self.packed,
            0,
            &self.readback,
            STATUS_READBACK_BYTES,
            words as u64 * 4,
        );
        Ok(())
    }
}

/// Bits per sample of the remap download: enough for every output index.
fn remap_bits(samples: usize) -> u32 {
    32 - (samples.saturating_sub(1).max(1) as u32).leading_zeros()
}

/// Words of the bit-packed source map, or `None` when its bit offsets
/// (with a word of slack) would not fit u32 (`pack_remap` indexes bits in
/// u32).
fn remap_words(samples: usize) -> Option<usize> {
    let bits = samples as u64 * u64::from(remap_bits(samples));
    (bits + 64 <= u64::from(u32::MAX)).then(|| bits.div_ceil(32) as usize)
}

/// Voxel downsampling of fixed samples, prepared once; see the module docs.
pub struct GpuPreparedVoxelDownsample {
    points: Vec<Vec3>,
    first_non_finite: Option<usize>,
    engine: Option<Engine>,
}

/// Exact-duplicate consolidation of fixed samples (and optional normals),
/// prepared once; see the module docs.
pub struct GpuPreparedDuplicateConsolidation {
    points: Vec<Vec3>,
    normals: Option<Vec<Vec3>>,
    first_non_finite: Option<usize>,
    /// First non-finite normal, and the first finite zero normal.
    first_non_finite_normal: Option<usize>,
    first_zero_normal: Option<usize>,
    engine: Option<Engine>,
}

impl GpuMeshDevice {
    /// Uploads `points` for repeated [`GpuPreparedVoxelDownsample`] runs.
    /// Non-finite samples are accepted here; a run reports them exactly as
    /// the CPU does.
    pub fn prepare_voxel_downsample(
        &self,
        points: &[Vec3],
    ) -> Result<GpuPreparedVoxelDownsample, GpuMeshAssetError> {
        let engine = if points.is_empty() {
            None
        } else {
            Some(Engine::new(self, points, None, Kind::Voxels)?)
        };
        Ok(GpuPreparedVoxelDownsample {
            points: points.to_vec(),
            first_non_finite: points.iter().position(|point| !point.is_finite()),
            engine,
        })
    }

    /// Uploads `points` (and `normals` when their count matches) for repeated
    /// [`GpuPreparedDuplicateConsolidation`] runs.
    pub fn prepare_duplicate_consolidation(
        &self,
        points: &[Vec3],
        normals: Option<&[Vec3]>,
    ) -> Result<GpuPreparedDuplicateConsolidation, GpuMeshAssetError> {
        let usable = normals.filter(|normals| normals.len() == points.len());
        let engine = if points.is_empty() {
            None
        } else {
            Some(Engine::new(
                self,
                points,
                usable,
                Kind::Duplicates {
                    normals: usable.is_some(),
                },
            )?)
        };
        let normals = normals.map(<[Vec3]>::to_vec);
        let first_non_finite_normal = normals
            .as_ref()
            .and_then(|normals| normals.iter().position(|normal| !normal.is_finite()));
        let first_zero_normal = normals.as_ref().and_then(|normals| {
            normals
                .iter()
                .position(|&normal| normal.is_finite() && robust_normalize(normal).is_none())
        });
        Ok(GpuPreparedDuplicateConsolidation {
            points: points.to_vec(),
            normals,
            first_non_finite: points.iter().position(|point| !point.is_finite()),
            first_non_finite_normal,
            first_zero_normal,
            engine,
        })
    }
}

#[derive(Clone, Copy)]
enum Run {
    Voxels(VoxelDownsampleOptions),
    Duplicates(DuplicateConsolidationOptions),
}

impl GpuPreparedVoxelDownsample {
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Validates `options` exactly as `voxel_downsample` and submits one
    /// run; outputs stay resident.
    pub fn downsample_resident(
        &mut self,
        options: VoxelDownsampleOptions,
    ) -> GpuPointFilterResult<GpuResidentPointGroups<'_>> {
        self.start(options, false)
    }

    /// [`Self::downsample_resident`] for an emit with
    /// [`GpuResidentPointGroups::download`] or
    /// [`GpuResidentPointGroups::download_voxels`]: the run's own submission
    /// also copies the status, every row source, and the offsets and
    /// centroids (or representatives) of as many outputs as the previous
    /// emit of this cloud returned into the readback, so the emit is one map
    /// with no further GPU round trip. A run with more outputs than that, or
    /// with voxels the host finishes, downloads again after the run (the
    /// result is the same).
    pub fn downsample_emit(
        &mut self,
        options: VoxelDownsampleOptions,
    ) -> GpuPointFilterResult<GpuResidentPointGroups<'_>> {
        self.start(options, true)
    }

    fn start(
        &mut self,
        options: VoxelDownsampleOptions,
        emit: bool,
    ) -> GpuPointFilterResult<GpuResidentPointGroups<'_>> {
        if !options.voxel_size.is_finite() || options.voxel_size <= 0.0 {
            return Err(PointCloudFilterError::InvalidVoxelSize.into());
        }
        if !options.grid_origin.is_finite() {
            return Err(PointCloudFilterError::InvalidGridOrigin.into());
        }
        validate_count(self.points.len(), options.limits)?;
        if let Some(index) = self.first_non_finite {
            return Err(PointCloudFilterError::NonFinitePoint { index }.into());
        }
        check_workspace(voxel_workspace_bytes(self.points.len())?, options.limits)?;
        let mut rows_pending = None;
        let submission = match &self.engine {
            Some(engine) => {
                let [x, y, z] = options.grid_origin.to_array().map(f64_words);
                let size = f64_words(options.voxel_size);
                let (policy, extra_words) = match options.representative {
                    VoxelRepresentativePolicy::Centroid => (0, 3),
                    VoxelRepresentativePolicy::FirstSource => (1, 0),
                    VoxelRepresentativePolicy::NearestToCentroid => (2, 1),
                };
                let samples = engine.sample_count;
                // The previous emit's output count with some slack, or a
                // quarter of the samples before the first.
                let capacity = match engine.emit_outputs.load(Ordering::Relaxed) {
                    0 => samples.div_ceil(4),
                    last => last + last / 16 + 16,
                }
                .min(samples);
                let recorded = match engine.rows_layout(capacity, extra_words) {
                    Some(_) if emit => {
                        rows_pending = Some(capacity);
                        Recorded::Rows {
                            capacity,
                            extra_words,
                        }
                    }
                    _ => Recorded::None,
                };
                Some(engine.submit(
                    2,
                    policy,
                    [x[0], x[1], y[0], y[1], z[0], z[1], size[0], size[1]],
                    false,
                    recorded,
                )?)
            }
            None => None,
        };
        Ok(GpuResidentPointGroups {
            engine: self.engine.as_ref(),
            points: &self.points,
            normals: None,
            run: Run::Voxels(options),
            submission,
            output_count: None,
            remap_pending: false,
            rows_pending,
        })
    }
}

impl GpuPreparedDuplicateConsolidation {
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Validates the inputs and options exactly as
    /// `consolidate_exact_duplicates` and submits one run; outputs stay
    /// resident. `WithinAngle` is unsupported.
    pub fn consolidate_resident(
        &mut self,
        options: DuplicateConsolidationOptions,
    ) -> GpuPointFilterResult<GpuResidentPointGroups<'_>> {
        self.start(options, false)
    }

    /// [`Self::consolidate_resident`] for an emit with
    /// [`GpuResidentPointGroups::download_remap_into`]. Below 131,072
    /// samples the submission also packs the source map (just enough bits
    /// per sample for every output index) and copies it with the status into
    /// the readback buffer, so the emit is one map with no further GPU round
    /// trip. Larger clouds run exactly as `consolidate_resident`.
    pub fn consolidate_remap(
        &mut self,
        options: DuplicateConsolidationOptions,
    ) -> GpuPointFilterResult<GpuResidentPointGroups<'_>> {
        self.start(options, true)
    }

    fn start(
        &mut self,
        options: DuplicateConsolidationOptions,
        remap: bool,
    ) -> GpuPointFilterResult<GpuResidentPointGroups<'_>> {
        let count = self.points.len();
        validate_count(count, options.limits)?;
        if let Some(index) = self.first_non_finite {
            return Err(PointCloudFilterError::NonFinitePoint { index }.into());
        }
        let requires_normals = !matches!(options.normal_policy, DuplicateNormalPolicy::Ignore);
        match &self.normals {
            None if requires_normals => {
                return Err(PointCloudFilterError::NormalCountMismatch {
                    expected: count,
                    actual: 0,
                }
                .into());
            }
            Some(normals) if normals.len() != count => {
                return Err(PointCloudFilterError::NormalCountMismatch {
                    expected: count,
                    actual: normals.len(),
                }
                .into());
            }
            _ => {}
        }
        let zero = self.first_zero_normal.filter(|_| requires_normals);
        match (self.first_non_finite_normal, zero) {
            (Some(bad), Some(zero)) if zero < bad => {
                return Err(PointCloudFilterError::ZeroNormal { index: zero }.into());
            }
            (Some(index), _) => {
                return Err(PointCloudFilterError::NonFiniteNormal { index }.into());
            }
            (None, Some(index)) => {
                return Err(PointCloudFilterError::ZeroNormal { index }.into());
            }
            (None, None) => {}
        }
        if let DuplicateNormalPolicy::WithinAngle { maximum_radians } = options.normal_policy {
            if !maximum_radians.is_finite()
                || !(0.0..=std::f64::consts::PI).contains(&maximum_radians)
            {
                return Err(PointCloudFilterError::InvalidNormalAngle.into());
            }
        }
        if count > 0 {
            let required =
                duplicate_consolidation_workspace_upper_bound(count, options.normal_policy)?;
            check_workspace(required, options.limits)?;
            if matches!(options.normal_policy, DuplicateNormalPolicy::Ignore) {
                check_work(count as u64, options.limits)?;
            }
        }
        let exact_bits = match options.normal_policy {
            DuplicateNormalPolicy::Ignore => false,
            DuplicateNormalPolicy::ExactBits => true,
            // An empty cloud has the empty result under every policy.
            DuplicateNormalPolicy::WithinAngle { .. } if count == 0 => false,
            DuplicateNormalPolicy::WithinAngle { .. } => {
                return Err(GpuPointFilterError::Unsupported(
                    "the WithinAngle duplicate normal policy",
                ));
            }
        };
        let submission = match &self.engine {
            Some(engine) => {
                let remap = remap && engine.remap.is_some();
                let recorded = if remap { Recorded::Remap } else { Recorded::None };
                Some((
                    engine.submit(u32::from(exact_bits), 1, [0; 8], exact_bits, recorded)?,
                    remap,
                ))
            }
            None => None,
        };
        let (submission, remap_pending) = match submission {
            Some((submission, remap)) => (Some(submission), remap),
            None => (None, false),
        };
        Ok(GpuResidentPointGroups {
            engine: self.engine.as_ref(),
            points: &self.points,
            normals: self.normals.as_deref(),
            run: Run::Duplicates(options),
            submission,
            output_count: None,
            remap_pending,
            rows_pending: None,
        })
    }
}

/// One run's outputs, resident on the GPU until downloaded. Buffers hold
/// the first [`Self::wait_retain`] outputs once it returned (it finishes
/// voxels longer than 2048 samples on the host): positions as packed f32 xyz,
/// voxel cells as three (high, low) i64 word pairs, representatives as u32
/// (`u32::MAX` for centroids), CSR offsets (outputs + 1) and sources.
pub struct GpuResidentPointGroups<'a> {
    engine: Option<&'a Engine>,
    points: &'a [Vec3],
    normals: Option<&'a [Vec3]>,
    run: Run,
    submission: Option<wgpu::SubmissionIndex>,
    output_count: Option<usize>,
    /// The run's submission also filled the readback with the status and
    /// the packed source map (`consolidate_remap`), not yet read.
    remap_pending: bool,
    /// The run's submission also copied the status and the rows of up to
    /// this many outputs into the readback (`downsample_emit`), not yet read.
    rows_pending: Option<usize>,
}

impl GpuResidentPointGroups<'_> {
    fn engine(&self) -> GpuPointFilterResult<&Engine> {
        self.engine
            .ok_or(GpuPointFilterError::Unsupported("buffers of an empty cloud"))
    }

    pub fn source_to_output_buffer(&self) -> GpuPointFilterResult<&wgpu::Buffer> {
        Ok(&self.engine()?.source_to_output)
    }

    pub fn offsets_buffer(&self) -> GpuPointFilterResult<&wgpu::Buffer> {
        Ok(&self.engine()?.offsets)
    }

    pub fn sources_buffer(&self) -> GpuPointFilterResult<&wgpu::Buffer> {
        Ok(&self.engine()?.sources)
    }

    pub fn points_buffer(&self) -> GpuPointFilterResult<&wgpu::Buffer> {
        Ok(&self.engine()?.out_points)
    }

    /// Voxel cells, or representative normals of duplicates with normals.
    pub fn cells_or_normals_buffer(&self) -> GpuPointFilterResult<&wgpu::Buffer> {
        Ok(&self.engine()?.out_extra)
    }

    pub fn representatives_buffer(&self) -> GpuPointFilterResult<&wgpu::Buffer> {
        Ok(&self.engine()?.out_representatives)
    }

    /// Wait for WebGPU group buffers without completing long voxels on the host.
    /// A caller needing the standard host-assisted result may still use wait_retain.
    #[cfg(target_arch = "wasm32")]
    pub async fn try_wait_on_gpu(&mut self) -> GpuPointFilterResult<Option<usize>> {
        let Some(engine) = self.engine else {
            return Ok(None);
        };
        let bytes = read(
            &engine.device,
            &engine.status_readback,
            STATUS_READBACK_BYTES,
            self.submission.clone(),
        )
        .await?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let count = checked_status(self.run, words)?;
        if let Run::Voxels(options) = self.run
            && options.representative != VoxelRepresentativePolicy::FirstSource
            && words[2] != 0
        {
            return Ok(None);
        }
        self.output_count = Some(count);
        Ok(Some(count))
    }

    /// Waits for the run and returns its output count, or the CPU
    /// contract's error the run detected (voxel overflow, ExactBits work).
    pub async fn wait_retain(&mut self) -> GpuPointFilterResult<usize> {
        if let Some(count) = self.output_count {
            return Ok(count);
        }
        let Some(engine) = self.engine else {
            self.output_count = Some(0);
            return Ok(0);
        };
        // The marker stays: a recorded remap readback is mapped later and
        // must still be able to poll for this submission.
        let bytes = read(
            &engine.device,
            &engine.status_readback,
            STATUS_READBACK_BYTES,
            self.submission.clone(),
        )
        .await?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let count = checked_status(self.run, words)?;
        if let Run::Voxels(options) = self.run
            && options.representative != VoxelRepresentativePolicy::FirstSource
            && words[2] != 0
        {
            // Reads through the readback: a recorded rows copy is gone.
            self.rows_pending = None;
            finish_long_voxels(engine, self.points, options.representative, words[2] as usize)
                .await?;
        }
        self.output_count = Some(count);
        Ok(count)
    }

    /// Emits a duplicate run into `out`, reusing its allocations: the
    /// source map, every output's representative (its lowest source) and
    /// position, exactly the CPU result's `source_to_output`,
    /// `representative_source`s and `points`. Small runs from
    /// [`GpuPreparedDuplicateConsolidation::consolidate_remap`] are read
    /// with one map of the readback their own submission filled; other small
    /// runs pack and copy the bit-packed map now. Clouds of 131,072 samples
    /// or more download one head bit per sample plus every non-head's output
    /// after the run. Large maps are decoded on all cores. After an error
    /// `out` holds unspecified values.
    pub async fn download_remap_into(
        mut self,
        out: &mut GpuDuplicateRemap,
    ) -> GpuPointFilterResult<()> {
        if !matches!(self.run, Run::Duplicates(_)) {
            return Err(GpuPointFilterError::Unsupported(
                "a duplicate remap download of a voxel run",
            ));
        }
        let Some(engine) = self.engine else {
            out.source_to_output.clear();
            out.representatives.clear();
            out.points.clear();
            return Ok(());
        };
        let samples = engine.sample_count;
        let points = self.points;
        let Some(words) = remap_words(samples).filter(|_| engine.remap.is_some()) else {
            // Large cloud: head bits, then every non-head's output.
            let outputs = self.wait_retain().await?;
            let bit_words = samples.div_ceil(32);
            let others = samples - outputs;
            let bytes = (bit_words + others) as u64 * 4;
            let mut encoder = engine
                .device
                .raw_device()
                .create_command_encoder(&Default::default());
            {
                let step = &engine.pack[0];
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
            encoder.copy_buffer_to_buffer(&engine.packed, 0, &engine.readback, 0, bytes);
            let submission = engine.device.raw_queue().submit([encoder.finish()]);
            let valid = read_with(&engine.device, &engine.readback, bytes, Some(submission), |bytes| {
                let all: &[u32] = bytemuck::cast_slice(bytes);
                let (bits, other_outputs) = all.split_at(bit_words);
                decode_heads_into(bits, other_outputs, samples, outputs, points, out)
            })
            .await?;
            if !valid {
                return Err(GpuMeshAssetError::Execution(
                    "inconsistent point filter remap download".into(),
                )
                .into());
            }
            return Ok(());
        };
        let submission = if self.remap_pending {
            self.remap_pending = false;
            self.submission.take()
        } else {
            self.wait_retain().await?;
            let mut encoder = engine
                .device
                .raw_device()
                .create_command_encoder(&Default::default());
            if let Some(step) = &engine.remap {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
            engine.copy_remap(&mut encoder)?;
            Some(engine.device.raw_queue().submit([encoder.finish()]))
        };
        let total = STATUS_READBACK_BYTES + words as u64 * 4;
        let run = self.run;
        let decoded = read_with(&engine.device, &engine.readback, total, submission, |bytes| {
            let all: &[u32] = bytemuck::cast_slice(bytes);
            let (status, map) = all.split_at(STATUS_READBACK_BYTES as usize / 4);
            let outputs = checked_status(run, status)?;
            if outputs == 0 || outputs > samples || !decode_remap(map, samples, outputs, points, out)
            {
                return Err(GpuPointFilterError::Gpu(GpuMeshAssetError::Execution(
                    "inconsistent point filter remap download".into(),
                )));
            }
            Ok(outputs)
        })
        .await?;
        self.output_count = Some(decoded?);
        Ok(())
    }

    /// Downloads the groups (CSR rows plus centroids or representatives);
    /// the source map and selected positions are rebuilt from them.
    pub async fn download(mut self) -> GpuPointFilterResult<GpuPointGroups> {
        if let Some(capacity) = self.rows_pending.take()
            && let Some(groups) = self.download_recorded_rows(capacity).await?
        {
            return Ok(groups);
        }
        let outputs = self.wait_retain().await?;
        let Some(engine) = self.engine else {
            return Ok(GpuPointGroups {
                offsets: vec![0],
                sources: Vec::new(),
                source_to_output: Vec::new(),
                points: Vec::new(),
                representatives: match self.run {
                    Run::Voxels(VoxelDownsampleOptions {
                        representative: VoxelRepresentativePolicy::Centroid,
                        ..
                    }) => None,
                    _ => Some(Vec::new()),
                },
            });
        };
        let samples = engine.sample_count;
        let words = samples.div_ceil(32);
        let others = samples - outputs;
        // Few outputs (voxels): the rows themselves are smaller than the
        // packed form, and the source map is rebuilt from them.
        let packed = words + 2 * others < outputs + 1 + samples;
        let packed_bytes = if packed {
            (words + 2 * others) as u64 * 4
        } else {
            (outputs + 1 + samples) as u64 * 4
        };
        let (extra, extra_bytes) = match self.run {
            Run::Voxels(VoxelDownsampleOptions {
                representative: VoxelRepresentativePolicy::Centroid,
                ..
            }) => (Some(&engine.out_points), outputs as u64 * 12),
            Run::Voxels(VoxelDownsampleOptions {
                representative: VoxelRepresentativePolicy::NearestToCentroid,
                ..
            }) => (Some(&engine.out_representatives), outputs as u64 * 4),
            _ => (None, 0),
        };
        let total = packed_bytes + extra_bytes;
        let device = &engine.device;
        let readback = &engine.readback;
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        if packed {
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for step in &engine.pack {
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, &step.bind_group, &[]);
                    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
                }
            }
            encoder.copy_buffer_to_buffer(&engine.packed, 0, readback, 0, packed_bytes);
        } else {
            let offsets_bytes = (outputs as u64 + 1) * 4;
            encoder.copy_buffer_to_buffer(&engine.offsets, 0, readback, 0, offsets_bytes);
            encoder.copy_buffer_to_buffer(
                &engine.sources,
                0,
                readback,
                offsets_bytes,
                samples as u64 * 4,
            );
        }
        if let (Some(extra), true) = (extra, extra_bytes > 0) {
            encoder.copy_buffer_to_buffer(extra, 0, readback, packed_bytes, extra_bytes);
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        // Heads are numbered in source order; every other sample reads its
        // output from the first compact list. Each row is its head followed
        // by its slice of the second list; every pass streams.
        let groups = read_with(device, readback, total, Some(submission), |bytes| {
            let words_in: &[u32] = bytemuck::cast_slice(bytes);
            if !packed {
                let (offsets, rest) = words_in.split_at(outputs + 1);
                let (sources, extra) = rest.split_at(samples);
                let (source_to_output, heads) = decode_rows(offsets, sources)?;
                return Some((
                    copy_words(offsets),
                    copy_words(sources),
                    source_to_output,
                    heads,
                    copy_words(extra),
                ));
            }
            let (bits, rest) = words_in.split_at(words);
            let (other_outputs, rest) = rest.split_at(others);
            let (other_sources, extra) = rest.split_at(others);
            let decode = if matches!(self.run, Run::Duplicates(_)) && samples <= DECODE_CHUNK {
                decode_packed::<true>
            } else {
                decode_packed::<false>
            };
            let (offsets, sources, source_to_output, heads) =
                decode(bits, other_outputs, other_sources, samples, outputs)?;
            Some((offsets, sources, source_to_output, heads, copy_words(extra)))
        })
        .await?;
        let Some((offsets, sources, source_to_output, heads, extra)) = groups else {
            return Err(GpuMeshAssetError::Execution(
                "inconsistent point filter download".into(),
            )
            .into());
        };
        Ok(groups_from_rows(
            self.run,
            self.points,
            [offsets, sources, source_to_output, heads, extra],
        ))
    }

    /// Reads the rows a `downsample_emit` submission copied into the
    /// readback. `None` (nothing consumed but the status) when the run has
    /// more outputs than were copied or voxels the host must finish; the
    /// caller then downloads after [`Self::wait_retain`].
    async fn download_recorded_rows(
        &mut self,
        capacity: usize,
    ) -> GpuPointFilterResult<Option<GpuPointGroups>> {
        let engine = self.engine()?;
        let Run::Voxels(options) = self.run else {
            return Ok(None);
        };
        let extra_words = match options.representative {
            VoxelRepresentativePolicy::Centroid => 3,
            VoxelRepresentativePolicy::FirstSource => 0,
            VoxelRepresentativePolicy::NearestToCentroid => 1,
        };
        let Some([sources_at, offsets_at, extra_at, total]) =
            engine.rows_layout(capacity, extra_words)
        else {
            return Ok(None);
        };
        let samples = engine.sample_count;
        let run = self.run;
        let inconsistent = || {
            GpuPointFilterError::from(GpuMeshAssetError::Execution(
                "inconsistent point filter rows download".into(),
            ))
        };
        let decoded = read_with(
            &engine.device,
            &engine.readback,
            total,
            self.submission.clone(),
            |bytes| {
                let words: &[u32] = bytemuck::cast_slice(bytes);
                let status = &words[..STATUS_READBACK_BYTES as usize / 4];
                let outputs = checked_status(run, status)?;
                let long = options.representative != VoxelRepresentativePolicy::FirstSource
                    && status[2] != 0;
                if outputs > capacity || long {
                    return Ok((outputs, None));
                }
                if outputs == 0 || outputs > samples {
                    return Err(inconsistent());
                }
                let at = |byte: u64| byte as usize / 4;
                let sources = &words[at(sources_at)..at(offsets_at)];
                let offsets = &words[at(offsets_at)..at(offsets_at) + outputs + 1];
                let extra = &words[at(extra_at)..at(extra_at) + outputs * extra_words];
                let (source_to_output, heads) =
                    decode_rows(offsets, sources).ok_or_else(inconsistent)?;
                Ok((
                    outputs,
                    Some([
                        copy_words(offsets),
                        copy_words(sources),
                        source_to_output,
                        heads,
                        copy_words(extra),
                    ]),
                ))
            },
        )
        .await?;
        let (outputs, rows) = decoded?;
        engine.emit_outputs.store(outputs, Ordering::Relaxed);
        let Some(rows) = rows else {
            return Ok(None);
        };
        self.output_count = Some(outputs);
        Ok(Some(groups_from_rows(self.run, self.points, rows)))
    }

    /// [`Self::download`] as the CPU `voxel_downsample` result.
    pub async fn download_voxels(self) -> GpuPointFilterResult<VoxelDownsampleResult> {
        let Run::Voxels(options) = self.run else {
            return Err(GpuPointFilterError::Unsupported(
                "a voxel download of a duplicate run",
            ));
        };
        let points = self.points;
        let groups = self.download().await?;
        let cells = map_indices(groups.output_count(), |output| {
            let first = groups.sources_of(output)[0] as usize;
            voxel_cell(points[first], options.grid_origin, options.voxel_size, first)
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let samples = map_indices(groups.output_count(), |output| DownsampledPoint {
            position: groups.points[output],
            cell: cells[output],
            source_indices: groups.sources_of(output).to_vec(),
            representative_source: groups
                .representatives
                .as_ref()
                .map(|representatives| representatives[output]),
        });
        Ok(VoxelDownsampleResult {
            points: groups.points,
            samples,
            source_to_output: groups.source_to_output,
        })
    }

    /// [`Self::download`] as the CPU `consolidate_exact_duplicates` result.
    pub async fn download_duplicates(self) -> GpuPointFilterResult<DuplicateConsolidationResult> {
        if !matches!(self.run, Run::Duplicates(_)) {
            return Err(GpuPointFilterError::Unsupported(
                "a duplicate download of a voxel run",
            ));
        }
        let normals = self.normals;
        if self.remap_pending {
            // `consolidate_remap` run: one map of the recorded source map,
            // then the rows on the host.
            let mut remap = GpuDuplicateRemap::default();
            self.download_remap_into(&mut remap).await?;
            return Ok(duplicates_from_remap(remap, normals));
        }
        let groups = self.download().await?;
        let representatives = groups.representatives.as_deref().unwrap_or(&[]);
        let samples = map_indices(groups.output_count(), |output| {
            let representative_source = representatives[output];
            ConsolidatedPoint {
                position: groups.points[output],
                representative_source,
                representative_normal: normals
                    .map(|normals| normals[representative_source as usize]),
                source_indices: groups.sources_of(output).to_vec(),
            }
        });
        Ok(DuplicateConsolidationResult {
            points: groups.points,
            samples,
            source_to_output: groups.source_to_output,
        })
    }

    /// Downloads the resident voxel cells (verification of the GPU keys).
    pub async fn download_cells(&mut self) -> GpuPointFilterResult<Vec<[i64; 3]>> {
        let outputs = self.wait_retain().await?;
        let Some(engine) = self.engine else {
            return Ok(Vec::new());
        };
        if !matches!(self.run, Run::Voxels(_)) {
            return Err(GpuPointFilterError::Unsupported("cells of a duplicate run"));
        }
        let size = (outputs as u64 * 24).max(4);
        let device = &engine.device;
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute point filter cell readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&engine.out_extra, 0, &readback, 0, size);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let bytes = read(device, &readback, size, Some(submission)).await?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        Ok((0..outputs)
            .map(|output| {
                [0, 1, 2].map(|axis| {
                    let at = output * 6 + axis * 2;
                    ((u64::from(words[at]) << 32) | u64::from(words[at + 1])) as i64
                })
            })
            .collect())
    }
}

/// The CPU duplicate result from a decoded remap, in one pass over the
/// sources: outputs are numbered by first occurrence (`decode_remap` checked
/// it), so a sample opens its output's row or appends to an earlier one, and
/// rows ascend. Rows are allocated at their final length on this thread
/// (the caller's allocator cache, where the result is also freed).
fn duplicates_from_remap(
    remap: GpuDuplicateRemap,
    normals: Option<&[Vec3]>,
) -> DuplicateConsolidationResult {
    let GpuDuplicateRemap {
        source_to_output,
        representatives,
        points,
    } = remap;
    let outputs = representatives.len();
    let mut counts = vec![0u32; outputs];
    for &output in &source_to_output {
        counts[output as usize] += 1;
    }
    let mut samples: Vec<ConsolidatedPoint> = Vec::with_capacity(outputs);
    for (source, &output) in source_to_output.iter().enumerate() {
        let output = output as usize;
        if output == samples.len() {
            let mut source_indices = Vec::with_capacity(counts[output] as usize);
            source_indices.push(source as u32);
            samples.push(ConsolidatedPoint {
                position: points[output],
                representative_source: representatives[output],
                representative_normal: normals
                    .map(|normals| normals[representatives[output] as usize]),
                source_indices,
            });
        } else {
            samples[output].source_indices.push(source as u32);
        }
    }
    DuplicateConsolidationResult {
        points,
        samples,
        source_to_output,
    }
}

/// The downloaded groups of a run from its CSR offsets, sources, source
/// map, heads and extra words (centroids or representatives).
fn groups_from_rows(run: Run, samples: &[Vec3], rows: [Vec<u32>; 5]) -> GpuPointGroups {
    let [offsets, sources, source_to_output, heads, extra] = rows;
    let gather = |sources: &[u32]| -> Vec<Vec3> {
        // Consecutive representatives can be copied directly from the input.
        // Check every ID: callers can write new row contents via the public buffers.
        if matches!(run, Run::Duplicates(_)) && samples.len() <= DECODE_CHUNK
            && let Some(&first) = sources.first()
            && let Some(tail) = samples.get(first as usize..)
            && let Some(points) = tail.get(..sources.len())
            && sources.iter().enumerate().all(|(i, &id)| id as usize == first as usize + i)
        {
            // The indexed Rayon collector reserves its final storage before
            // entering the pool, including the first call in a process.
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            if sources.len() >= 4096 {
                let mut positions = Vec::with_capacity(points.len());
                rayon::current_num_threads();
                positions.extend_from_slice(points);
                return positions;
            }
            return points.to_vec();
        }
        map_indices(sources.len(), |k| samples[sources[k] as usize])
    };
    let (points, representatives) = match run {
        Run::Voxels(VoxelDownsampleOptions {
            representative: VoxelRepresentativePolicy::Centroid,
            ..
        }) => (
            extra
                .chunks_exact(3)
                .map(|xyz| Vec3::from_array([0, 1, 2].map(|axis| f32::from_bits(xyz[axis]))))
                .collect(),
            None,
        ),
        Run::Voxels(VoxelDownsampleOptions {
            representative: VoxelRepresentativePolicy::NearestToCentroid,
            ..
        }) => (gather(&extra), Some(extra)),
        _ => (gather(&heads), Some(heads)),
    };
    GpuPointGroups {
        offsets,
        sources,
        source_to_output,
        points,
        representatives,
    }
}

/// Represents the `count` voxels longer than [`LONG_VOXEL`] on the host,
/// with the CPU's own sums, and patches the resident positions and
/// representatives (visible to every later submission).
async fn finish_long_voxels(
    engine: &Engine,
    points: &[Vec3],
    policy: VoxelRepresentativePolicy,
    count: usize,
) -> GpuPointFilterResult<()> {
    let device = &engine.device;
    let inconsistent = || {
        GpuPointFilterError::from(GpuMeshAssetError::Execution(
            "inconsistent long voxel list".into(),
        ))
    };
    if count > engine.sample_count / (LONG_VOXEL + 1) {
        return Err(inconsistent());
    }
    let list_bytes = count as u64 * 12;
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&engine.long_voxels, 0, &engine.readback, 0, list_bytes);
    let submission = device.raw_queue().submit([encoder.finish()]);
    let list = read_with(device, &engine.readback, list_bytes, Some(submission), |bytes| {
        bytemuck::cast_slice::<u8, [u32; 3]>(bytes).to_vec()
    })
    .await?;
    // Every long row's sources, back to back (at most every sample).
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    let mut member_bytes = 0u64;
    for &[_, start, end] in &list {
        if start >= end || end as usize > engine.sample_count {
            return Err(inconsistent());
        }
        let bytes = u64::from(end - start) * 4;
        if member_bytes + bytes > engine.sample_count as u64 * 4 {
            return Err(inconsistent());
        }
        encoder.copy_buffer_to_buffer(
            &engine.sources,
            u64::from(start) * 4,
            &engine.readback,
            member_bytes,
            bytes,
        );
        member_bytes += bytes;
    }
    let submission = device.raw_queue().submit([encoder.finish()]);
    let sources = read(device, &engine.readback, member_bytes, Some(submission)).await?;
    let sources: &[u32] = bytemuck::cast_slice(&sources);
    if sources.iter().any(|&source| source as usize >= points.len()) {
        return Err(inconsistent());
    }
    let mut rows = Vec::with_capacity(list.len());
    let mut at = 0usize;
    for &[output, start, end] in &list {
        let length = (end - start) as usize;
        rows.push((output, &sources[at..at + length]));
        at += length;
    }
    let represented = map_indices(rows.len(), |row| {
        let (output, members) = rows[row];
        let (position, representative) =
            voxel_representative(points, members.iter().copied(), policy);
        (output, position, representative.unwrap_or(u32::MAX))
    });
    let queue = device.raw_queue();
    for (output, position, representative) in represented {
        let output = u64::from(output);
        queue.write_buffer(
            &engine.out_points,
            output * 12,
            bytemuck::cast_slice(&position.to_array().map(f32::to_bits)),
        );
        queue.write_buffer(
            &engine.out_representatives,
            output * 4,
            bytemuck::bytes_of(&representative),
        );
    }
    Ok(())
}

/// Samples (and rows) per parallel download-decode task.
const DECODE_CHUNK: usize = 1 << 16;

/// Runs every task, in parallel where threads exist; false if any failed.
fn all_tasks<T: Send>(tasks: Vec<T>, f: impl Fn(T) -> bool + Sync + Send) -> bool {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if tasks.len() > 1 {
            return tasks.into_par_iter().all(f);
        }
    }
    tasks.into_iter().all(f)
}

/// A copy of `words` (large copies in parallel, so their pages fault in on
/// several threads).
fn copy_words(words: &[u32]) -> Vec<u32> {
    let mut copy = vec![0u32; words.len()];
    let tasks: Vec<_> = copy
        .chunks_mut(DECODE_CHUNK)
        .zip(words.chunks(DECODE_CHUNK))
        .collect();
    all_tasks(tasks, |(target, source)| {
        target.copy_from_slice(source);
        true
    });
    copy
}

/// Splits `values` into consecutive mutable pieces of the given lengths.
fn split_lengths<'a, T>(mut values: &'a mut [T], lengths: &[usize]) -> Option<Vec<&'a mut [T]>> {
    let mut pieces = Vec::with_capacity(lengths.len());
    for &length in lengths {
        if length > values.len() {
            return None;
        }
        let (piece, rest) = std::mem::take(&mut values).split_at_mut(length);
        pieces.push(piece);
        values = rest;
    }
    Some(pieces)
}

/// The source map and row heads of downloaded CSR rows, or `None` if the
/// rows are not a partition of the samples into non-empty rows.
fn decode_rows(offsets: &[u32], sources: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
    use std::sync::atomic::{AtomicU32, Ordering};
    let outputs = offsets.len() - 1;
    let samples = sources.len();
    if offsets[0] != 0 || offsets[outputs] as usize != samples {
        return None;
    }
    let mut heads = vec![0u32; outputs];
    // Rows scatter their sources concurrently; a valid partition writes
    // every slot exactly once, and anything else is rejected below.
    let source_to_output: Vec<AtomicU32> = (0..samples).map(|_| AtomicU32::new(u32::MAX)).collect();
    let tasks: Vec<_> = heads.chunks_mut(DECODE_CHUNK).enumerate().collect();
    let written = std::sync::atomic::AtomicUsize::new(0);
    let valid = all_tasks(tasks, |(chunk, heads)| {
        let first = chunk * DECODE_CHUNK;
        let mut count = 0usize;
        for (k, head) in heads.iter_mut().enumerate() {
            let output = first + k;
            let (start, end) = (offsets[output] as usize, offsets[output + 1] as usize);
            if start >= end || end > samples {
                return false;
            }
            *head = sources[start];
            for &source in &sources[start..end] {
                let Some(slot) = source_to_output.get(source as usize) else {
                    return false;
                };
                if slot.swap(output as u32, Ordering::Relaxed) != u32::MAX {
                    return false;
                }
            }
            count += end - start;
        }
        written.fetch_add(count, Ordering::Relaxed);
        true
    });
    if !valid || written.into_inner() != samples {
        return None;
    }
    let source_to_output = source_to_output
        .into_iter()
        .map(AtomicU32::into_inner)
        .collect();
    Some((source_to_output, heads))
}

/// The source map and heads (lowest source per output) from one head bit
/// per sample (heads numbered in source order) and every non-head's output
/// in source order; `false` if they are inconsistent (a non-head's output
/// must belong to an earlier head).
fn decode_heads<const COPY_UNIFORM_WORDS: bool>(
    bits: &[u32],
    other_outputs: &[u32],
    samples: usize,
    outputs: usize,
    source_to_output: &mut [u32],
    heads: &mut [u32],
) -> bool {
    let chunks = samples.div_ceil(DECODE_CHUNK);
    let head_counts = map_indices(chunks, |chunk| {
        let start = chunk * DECODE_CHUNK;
        (start..(start + DECODE_CHUNK).min(samples))
            .step_by(32)
            .map(|first| {
                let valid = (samples - first).min(32);
                let mask = if valid == 32 { u32::MAX } else { (1u32 << valid) - 1 };
                (bits[first / 32] & mask).count_ones() as usize
            })
            .sum::<usize>()
    });
    if head_counts.iter().sum::<usize>() != outputs
        || source_to_output.len() != samples
        || heads.len() != outputs
    {
        return false;
    }
    let Some(head_pieces) = split_lengths(heads, &head_counts) else {
        return false;
    };
    let mut head_base = 0usize;
    let tasks: Vec<_> = source_to_output
        .chunks_mut(DECODE_CHUNK)
        .zip(head_pieces)
        .zip(&head_counts)
        .enumerate()
        .map(|(chunk, ((map, heads), &count))| {
            let base = head_base;
            head_base += count;
            (chunk, base, map, heads)
        })
        .collect();
    all_tasks(tasks, |(chunk, head_base, map, heads)| {
        let start = chunk * DECODE_CHUNK;
        let mut other = start - head_base;
        let mut head = 0usize;
        for (word, map) in map.chunks_mut(32).enumerate() {
            let bits = bits[start / 32 + word];
            // Uniform words need no per-bit dispatch. Both cases advance the
            // same source and head cursors as the mixed-word loop below.
            if COPY_UNIFORM_WORDS && map.len() == 32 && bits == u32::MAX {
                for (i, (value, source)) in map.iter_mut().zip(&mut heads[head..head + 32]).enumerate() {
                    *value = (head_base + head + i) as u32;
                    *source = (start + word * 32 + i) as u32;
                }
                head += 32;
                continue;
            }
            if COPY_UNIFORM_WORDS && bits == 0 {
                let Some(values) = other_outputs.get(other..other + map.len()) else {
                    return false;
                };
                if values.iter().any(|&output| output as usize >= head_base + head) {
                    return false;
                }
                map.copy_from_slice(values);
                other += map.len();
                continue;
            }
            for (bit, value) in map.iter_mut().enumerate() {
                if (bits >> bit) & 1 == 1 {
                    *value = (head_base + head) as u32;
                    heads[head] = (start + word * 32 + bit) as u32;
                    head += 1;
                } else {
                    let Some(&output) = other_outputs.get(other) else {
                        return false;
                    };
                    if output as usize >= head_base + head {
                        return false;
                    }
                    *value = output;
                    other += 1;
                }
            }
        }
        true
    })
}

/// [`decode_heads`] into reused remap buffers, then every output's
/// position (its head's sample).
fn decode_heads_into(
    bits: &[u32],
    other_outputs: &[u32],
    samples: usize,
    outputs: usize,
    points: &[Vec3],
    out: &mut GpuDuplicateRemap,
) -> bool {
    fit(&mut out.source_to_output, samples, 0);
    fit(&mut out.representatives, outputs, 0);
    fit(&mut out.points, outputs, Vec3::ZERO);
    if !decode_heads::<false>(
        bits,
        other_outputs,
        samples,
        outputs,
        &mut out.source_to_output,
        &mut out.representatives,
    ) {
        return false;
    }
    let tasks: Vec<_> = out
        .points
        .chunks_mut(DECODE_CHUNK)
        .zip(out.representatives.chunks(DECODE_CHUNK))
        .collect();
    all_tasks(tasks, |(positions, heads)| {
        for (position, &head) in positions.iter_mut().zip(heads) {
            let Some(&point) = points.get(head as usize) else {
                return false;
            };
            *position = point;
        }
        true
    })
}

/// Rebuilds the CSR rows, source map and heads from the packed download:
/// one head bit per sample (heads numbered in source order), every
/// non-head's output in source order, then the non-head sources in row
/// order (each row is its head followed by its non-heads). `None` if the
/// parts are inconsistent.
fn decode_packed<const COPY_UNIFORM_WORDS: bool>(
    bits: &[u32],
    other_outputs: &[u32],
    other_sources: &[u32],
    samples: usize,
    outputs: usize,
) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> {
    let others = samples - outputs;
    let mut source_to_output = vec![0u32; samples];
    let mut heads = vec![0u32; outputs];
    if !decode_heads::<COPY_UNIFORM_WORDS>(bits, other_outputs, samples, outputs, &mut source_to_output, &mut heads) {
        return None;
    }
    // Non-heads are in row order: rows below `output` hold the first
    // `before(output)` of them.
    let row_of = |j: usize| -> usize {
        other_sources
            .get(j)
            .and_then(|&source| source_to_output.get(source as usize))
            .map_or(usize::MAX, |&output| output as usize)
    };
    let before = |output: usize| -> usize {
        let (mut low, mut high) = (0usize, others);
        while low < high {
            let middle = low + (high - low) / 2;
            if row_of(middle) < output {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    };
    let row_chunks = outputs.div_ceil(DECODE_CHUNK);
    let bounds = map_indices(row_chunks + 1, |chunk| {
        if chunk == row_chunks {
            others
        } else {
            before(chunk * DECODE_CHUNK)
        }
    });
    if bounds.windows(2).any(|pair| pair[0] > pair[1]) {
        return None;
    }
    let mut offsets = vec![0u32; outputs + 1];
    offsets[outputs] = samples as u32;
    let mut sources = vec![0u32; samples];
    let row_lengths: Vec<usize> = (0..row_chunks)
        .map(|chunk| {
            let rows = (outputs - chunk * DECODE_CHUNK).min(DECODE_CHUNK);
            rows + bounds[chunk + 1] - bounds[chunk]
        })
        .collect();
    let source_pieces = split_lengths(&mut sources, &row_lengths)?;
    let tasks: Vec<_> = offsets[..outputs]
        .chunks_mut(DECODE_CHUNK)
        .zip(source_pieces)
        .enumerate()
        .collect();
    let valid = all_tasks(tasks, |(chunk, (offsets, sources))| {
        let first = chunk * DECODE_CHUNK;
        let (mut j, end) = (bounds[chunk], bounds[chunk + 1]);
        let mut at = 0usize;
        for (k, offset) in offsets.iter_mut().enumerate() {
            let output = first + k;
            *offset = (output + j) as u32;
            sources[at] = heads[output];
            at += 1;
            while j < end && row_of(j) == output {
                sources[at] = other_sources[j];
                at += 1;
                j += 1;
            }
        }
        j == end
    });
    if !valid {
        return None;
    }
    Some((offsets, sources, source_to_output, heads))
}

/// The output count of a run's status readback (output count, then the
/// four status words), or the error the run detected.
fn checked_status(run: Run, words: &[u32]) -> GpuPointFilterResult<usize> {
    if words[4] != 0 {
        return Err(
            GpuMeshAssetError::Execution("point filter hash table probe exhausted".into()).into(),
        );
    }
    match run {
        Run::Voxels(_) if words[1] != u32::MAX => {
            return Err(PointCloudFilterError::VoxelCoordinateOverflow {
                index: (words[1] / 3) as usize,
                axis: (words[1] % 3) as usize,
            }
            .into());
        }
        Run::Duplicates(options)
            if matches!(options.normal_policy, DuplicateNormalPolicy::ExactBits) =>
        {
            check_work((u64::from(words[3]) << 32) | u64::from(words[2]), options.limits)?;
        }
        _ => {}
    }
    Ok(words[0] as usize)
}

/// Gives `values` length `length`, keeping (not clearing) its contents when
/// the length already matches.
fn fit<T: Clone>(values: &mut Vec<T>, length: usize, fill: T) {
    if values.len() != length {
        values.clear();
        values.resize(length, fill);
    }
}

/// Decodes the bit-packed source map (`remap_bits(samples)` bits per
/// sample, little-endian bit order) into `out`. Outputs are numbered by
/// first occurrence, so a sample is its output's representative exactly
/// when its output exceeds every earlier sample's: chunks unpack and take
/// their maxima, then each chunk numbers its own heads from the maxima
/// before it. `false` if the map is not such a numbering of `outputs`.
fn decode_remap(
    words: &[u32],
    samples: usize,
    outputs: usize,
    points: &[Vec3],
    out: &mut GpuDuplicateRemap,
) -> bool {
    let bits = remap_bits(samples);
    let mask = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
    let value = |sample: usize| -> u32 {
        let bit = sample as u64 * u64::from(bits);
        let (word, offset) = ((bit / 32) as usize, (bit % 32) as u32);
        let mut value = words[word] >> offset;
        if offset + bits > 32 {
            value |= words[word + 1] << (32 - offset);
        }
        value & mask
    };
    let chunks = samples.div_ceil(DECODE_CHUNK);
    // Every slot is overwritten below (and checked), so reused buffers of
    // the right length are not cleared first.
    fit(&mut out.source_to_output, samples, 0);
    let mut maxima = vec![0u32; chunks];
    let tasks: Vec<_> = out
        .source_to_output
        .chunks_mut(DECODE_CHUNK)
        .zip(maxima.iter_mut())
        .enumerate()
        .collect();
    all_tasks(tasks, |(chunk, (map, maximum))| {
        let start = chunk * DECODE_CHUNK;
        for (k, slot) in map.iter_mut().enumerate() {
            *slot = value(start + k);
            *maximum = (*maximum).max(*slot);
        }
        true
    });
    // Outputs numbered before each chunk (heads of earlier chunks).
    let mut before = Vec::with_capacity(chunks);
    let mut numbered = 0usize;
    for &maximum in &maxima {
        before.push(numbered);
        numbered = numbered.max(maximum as usize + 1);
    }
    if numbered != outputs {
        return false;
    }
    let lengths: Vec<usize> = (0..chunks)
        .map(|chunk| before.get(chunk + 1).copied().unwrap_or(outputs) - before[chunk])
        .collect();
    fit(&mut out.representatives, outputs, 0);
    fit(&mut out.points, outputs, Vec3::ZERO);
    let (Some(representatives), Some(positions)) = (
        split_lengths(&mut out.representatives, &lengths),
        split_lengths(&mut out.points, &lengths),
    ) else {
        return false;
    };
    let map = &out.source_to_output;
    let tasks: Vec<_> = representatives
        .into_iter()
        .zip(positions)
        .enumerate()
        .collect();
    all_tasks(tasks, |(chunk, (representatives, positions))| {
        let start = chunk * DECODE_CHUNK;
        let end = (start + DECODE_CHUNK).min(samples);
        let mut next = before[chunk];
        for (sample, &output) in map[start..end].iter().enumerate() {
            let output = output as usize;
            if output == next {
                let at = output - before[chunk];
                let Some(slot) = representatives.get_mut(at) else {
                    return false;
                };
                *slot = (start + sample) as u32;
                positions[at] = points[start + sample];
                next += 1;
            } else if output > next {
                return false;
            }
        }
        next == before[chunk] + representatives.len()
    })
}

/// `(0..count).map(f)`, in parallel where threads exist (result assembly
/// allocates one provenance list per output).
fn map_indices<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    {
        use rayon::prelude::*;
        if count >= 4096 {
            return (0..count).into_par_iter().map(f).collect();
        }
    }
    (0..count).map(f).collect()
}

async fn read(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> Result<Vec<u8>, GpuMeshAssetError> {
    read_with(device, buffer, size, submission, <[u8]>::to_vec).await
}

/// Maps `buffer[..size]` once the submission is done and parses it in place.
async fn read_with<T>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
    parse: impl FnOnce(&[u8]) -> T,
) -> Result<T, GpuMeshAssetError> {
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&buffer);
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled(submission).await?,
        // A repeated wait: poll until the new mapping is served.
        None => device.finish_all().await?,
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("point filter map callback dropped".into()))?;
    pending.settled();
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let parsed = parse(
        &slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?,
    );
    buffer.unmap();
    device.check_device()?;
    Ok(parsed)
}
