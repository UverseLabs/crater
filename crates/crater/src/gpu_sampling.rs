//! GPU replay of [`PreparedSurfaceSampler::sample`] with resident output.
//!
//! The area distribution is prepared once on the CPU ([`PreparedSurfaceSampler`],
//! the same exact preparation) and uploaded once. Every request then evaluates
//! the counter-based proposal sequence, the alias selection and the
//! interpolation of every channel on the GPU, one thread per sample
//! (`shaders/gpu_surface_sampling.wgsl`). WebGPU has no f64, so each f64
//! operation of the CPU sampler is evaluated in software on binary64 bit
//! patterns with round-to-nearest-even: the samples are bitwise identical to
//! the CPU's for the same mesh, seed, count and pattern.
//!
//! Results stay resident ([`GpuResidentSurfaceSamples`]): positions,
//! geometric normals, provenance (source triangle, barycentric f64) and the
//! present attribute channels, in chunks that respect the storage-binding
//! limit. [`GpuResidentSurfaceSamples::download`] reads only a 20-byte
//! selection record per sample (alias record, `sqrt` of the third coordinate,
//! fourth coordinate) and rebuilds each [`SurfaceSample`] with the CPU's own
//! f64 interpolation, which moves 20 instead of 40+ bytes per sample over
//! the bus. [`GpuResidentSurfaceSamples::download_resident`] reads every
//! resident channel instead, as computed by the GPU.
//!
//! Minimum-distance requests are sequential greedy rejection on the CPU and
//! are not replayed on the GPU ([`GpuSurfaceSamplingError::Unsupported`]).
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_channel::oneshot;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::Mesh;
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::sampling::{
    PreparedSurfaceSampler, SurfaceSample, SurfaceSampleProvenance, SurfaceSampleSet,
    SurfaceSamplerPreparationOptions, SurfaceSamplingError, SurfaceSamplingOptions,
    SurfaceSamplingPattern, radical_inverse_terms, sequence_replay_constants,
};

const WORKGROUP_SIZE: usize = 64;
const POSITION_WORDS: usize = 3;
const NORMAL_WORDS: usize = 3;
const PROVENANCE_WORDS: usize = 7;
const SELECTION_WORDS: usize = 5;
const RECORD_WORDS: usize = 8;
const SELECT_WORDS: usize = 3;
const PARAMS_BYTES: u64 = 160;
/// Radical-inverse digit positions for u32 indices in bases 2, 3, 5 and 7.
const TERM_LEVELS: [(u64, usize); 4] = [(2, 32), (3, 21), (5, 14), (7, 12)];
const TERM_ENTRIES: usize = 282;
/// The shader's run-time loop bounds (see `Params::p8` in the shader).
const LOOP_BOUNDS: [u32; 8] = [3, 4, 32, 62, 55, 0, 0, 0];
/// The shader evaluates `index + 1` in u32.
const MAX_GPU_SAMPLE_COUNT: usize = u32::MAX as usize - 1;
const CHANNEL_NORMALS: u32 = 1;
const CHANNEL_TANGENTS: u32 = 2;
const CHANNEL_TEX_COORDS: u32 = 4;
const CHANNEL_COLORS: u32 = 8;
const CHANNEL_MATERIALS: u32 = 16;
/// Samples per pipelined readback slice (2.6 MB) and slices in flight: the
/// host rebuilds one slice while the next ones cross the bus.
const READBACK_SLICE: usize = 1 << 17;
const READBACK_RING: usize = 6;
/// Words per sample of a readback ring slot: the selection plus positions
/// of `download`, or the positions plus provenance of `download_compact_into`.
const READBACK_SLOT_WORDS: usize = POSITION_WORDS + PROVENANCE_WORDS;
const _: () = assert!(SELECTION_WORDS + POSITION_WORDS <= READBACK_SLOT_WORDS);
/// Samples per parallel host-rebuild task.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const REBUILD_GRAIN: usize = 4_096;

/// Failure of a GPU sampling request.
#[derive(Debug, Error)]
pub enum GpuSurfaceSamplingError {
    /// The same contract failure the CPU sampler reports.
    #[error(transparent)]
    Sampling(#[from] SurfaceSamplingError),
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error("GPU surface sampling does not support {0}; use the CPU sampler")]
    Unsupported(&'static str),
}

pub type GpuSurfaceSamplingResult<T> = Result<T, GpuSurfaceSamplingError>;

/// Compiled sampling kernel of one device, shared by every prepared sampler.
#[derive(Clone)]
pub struct GpuSurfaceSamplingKernel {
    device: GpuMeshDevice,
    pipeline: wgpu::ComputePipeline,
    terms: Arc<wgpu::Buffer>,
}

impl GpuMeshDevice {
    /// Compiles the sampling kernel; reuse it for every sampler of this device.
    pub fn surface_sampling_kernel(&self) -> GpuSurfaceSamplingResult<GpuSurfaceSamplingKernel> {
        self.check_device()?;
        let limits = self.raw_limits();
        if limits.max_storage_buffers_per_shader_stage < 8 {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "surface-sampling storage bindings",
                required: 8,
                limit: u64::from(limits.max_storage_buffers_per_shader_stage),
            }
            .into());
        }
        let device = self.raw_device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU surface sampling shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_surface_sampling.wgsl").into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU surface sampling pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("sample_surface"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut words = Vec::with_capacity(TERM_ENTRIES * 2);
        for (base, levels) in TERM_LEVELS {
            for term in radical_inverse_terms(base, levels) {
                let bits = term.to_bits();
                words.extend([bits as u32, (bits >> 32) as u32]);
            }
        }
        words.resize(TERM_ENTRIES * 2, 0);
        let terms = create_buffer_init(
            self,
            "BoolCompute surface sampling radical-inverse terms",
            &words,
            wgpu::BufferUsages::UNIFORM,
        );
        self.check_device()?;
        Ok(GpuSurfaceSamplingKernel {
            device: self.clone(),
            pipeline,
            terms: Arc::new(terms),
        })
    }

    /// [`GpuSurfaceSamplingKernel::prepare`] with a kernel of its own.
    pub fn prepare_surface_sampler(
        &self,
        sampler: PreparedSurfaceSampler,
    ) -> GpuSurfaceSamplingResult<GpuPreparedSurfaceSampler> {
        self.surface_sampling_kernel()?.prepare(sampler)
    }
}

impl GpuSurfaceSamplingKernel {
    pub fn device(&self) -> &GpuMeshDevice {
        &self.device
    }

    /// Uploads the alias table, area records and source channels of an
    /// exactly prepared CPU sampler.
    pub fn prepare(
        &self,
        sampler: PreparedSurfaceSampler,
    ) -> GpuSurfaceSamplingResult<GpuPreparedSurfaceSampler> {
        let device = &self.device;
        device.check_device()?;
        let limits = device.raw_limits();
        let max_binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let mesh = sampler.source_mesh();
        let records = sampler.replay_records();
        let (probability, alias) = sampler.replay_alias();

        let attributes = mesh.attributes();
        let vertex_count = mesh.vertex_count();
        let mut channels = 0;
        let mut attribute_stride = 0;
        // (offset in `source`, values) of every present channel after positions.
        let mut sections: Vec<(usize, &[u32])> =
            vec![(0, bytemuck::cast_slice(mesh.vertices()))];
        let mut source_len = vertex_count * 3;
        let mut offsets = [0_u32; 4];
        let mut material_offset = 0_u32;
        let vertex_channels: [(u32, Option<&[u32]>, usize); 4] = [
            (
                CHANNEL_NORMALS,
                attributes.normals.as_deref().map(bytemuck::cast_slice),
                3,
            ),
            (
                CHANNEL_TANGENTS,
                attributes.tangents.as_deref().map(bytemuck::cast_slice),
                4,
            ),
            (
                CHANNEL_TEX_COORDS,
                attributes.tex_coords_0.as_deref().map(bytemuck::cast_slice),
                2,
            ),
            (
                CHANNEL_COLORS,
                attributes.colors_0.as_deref().map(bytemuck::cast_slice),
                4,
            ),
        ];
        for ((channel, values, width), slot) in vertex_channels.into_iter().zip(&mut offsets) {
            if let Some(values) = values {
                channels |= channel;
                attribute_stride += width;
                *slot = word_offset(source_len)?;
                sections.push((source_len, values));
                source_len += values.len();
            }
        }
        if let Some(values) = mesh.triangle_materials() {
            channels |= CHANNEL_MATERIALS;
            attribute_stride += 1;
            material_offset = word_offset(source_len)?;
            sections.push((source_len, values));
            source_len += values.len();
        }
        word_offset(source_len)?;
        for (resource, words) in [
            ("surface-sampling alias table", records.len() * SELECT_WORDS),
            ("surface-sampling area records", records.len() * RECORD_WORDS),
            ("surface-sampling source channels", source_len),
        ] {
            let required = words as u64 * 4;
            if required > max_binding {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required,
                    limit: max_binding,
                }
                .into());
            }
        }
        // Tables are written straight into the mapped upload memory, in
        // parallel where the threads exist.
        let storage = wgpu::BufferUsages::STORAGE;
        let select = create_buffer_filled(
            device,
            "BoolCompute sampling alias table",
            records.len() * SELECT_WORDS,
            storage,
            |words| {
                for_each_row(words, SELECT_WORDS, |column, row| {
                    let bits = probability[column].to_bits();
                    row.copy_from_slice(&[bits as u32, (bits >> 32) as u32, alias[column]]);
                })
            },
        );
        let records_buffer = create_buffer_filled(
            device,
            "BoolCompute sampling area records",
            records.len() * RECORD_WORDS,
            storage,
            |words| {
                for_each_row(words, RECORD_WORDS, |index, row| {
                    let record = &records[index];
                    let corners = record
                        .canonical_corners
                        .iter()
                        .enumerate()
                        .fold(0_u32, |packed, (slot, &corner)| {
                            packed | (u32::from(corner) << (slot * 2))
                        });
                    row[..3].copy_from_slice(&record.vertices);
                    row[3] = record.source_triangle;
                    row[4] = corners;
                    for (word, value) in row[5..].iter_mut().zip(record.geometric_normal) {
                        *word = value.to_bits();
                    }
                })
            },
        );
        let source = create_buffer_filled(
            device,
            "BoolCompute sampling source",
            source_len,
            storage,
            |words| {
                for &(offset, values) in &sections {
                    words[offset..offset + values.len()].copy_from_slice(values);
                }
            },
        );
        let attribute_placeholder = create_buffer(
            device,
            "BoolCompute sampling attribute placeholder",
            16,
            storage,
        );
        let completion = create_buffer(
            device,
            "BoolCompute sampling completion readback",
            4,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        // Every chunk channel must fit one binding; the widest bounds the chunk.
        let widest_words = PROVENANCE_WORDS.max(attribute_stride);
        let max_dimension = u64::from(limits.max_compute_workgroups_per_dimension);
        let by_binding = max_binding / (widest_words as u64 * 4);
        let by_dispatch = max_dimension * max_dimension * WORKGROUP_SIZE as u64;
        let chunk_capacity = (by_binding.min(by_dispatch) as usize / WORKGROUP_SIZE)
            * WORKGROUP_SIZE;
        if chunk_capacity == 0 {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "surface-sampling output binding",
                required: (widest_words * 4 * WORKGROUP_SIZE) as u64,
                limit: max_binding,
            }
            .into());
        }
        device.check_device()?;
        Ok(GpuPreparedSurfaceSampler {
            kernel: self.clone(),
            sampler,
            select,
            records: records_buffer,
            source,
            attribute_placeholder,
            completion,
            channels,
            attribute_stride,
            offsets,
            material_offset,
            chunk_capacity,
            chunks: Vec::new(),
            readback_ring: Vec::new(),
            readback_in_use: false,
            completion_in_use: false,
        })
    }

    /// GPU counterpart of [`crate::sampling::sample_surface`]: exact CPU
    /// preparation, upload, GPU sampling and [`GpuResidentSurfaceSamples::download`].
    pub async fn sample_surface(
        &self,
        mesh: &Mesh,
        preparation: SurfaceSamplerPreparationOptions,
        sampling: SurfaceSamplingOptions,
    ) -> GpuSurfaceSamplingResult<SurfaceSampleSet> {
        let sampler = PreparedSurfaceSampler::new(mesh, preparation)?;
        let mut prepared = self.prepare(sampler)?;
        prepared.sample_resident(sampling)?.download().await
    }
}

/// An uploaded sampler with reusable resident output chunks.
pub struct GpuPreparedSurfaceSampler {
    kernel: GpuSurfaceSamplingKernel,
    sampler: PreparedSurfaceSampler,
    select: wgpu::Buffer,
    records: wgpu::Buffer,
    source: wgpu::Buffer,
    attribute_placeholder: wgpu::Buffer,
    /// The browser's completion fence (native waits by polling).
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    completion: wgpu::Buffer,
    channels: u32,
    attribute_stride: usize,
    offsets: [u32; 4],
    material_offset: u32,
    chunk_capacity: usize,
    chunks: Vec<SampleChunk>,
    readback_ring: Vec<wgpu::Buffer>,
    /// A download that may have left ring buffers mapped (an error or a
    /// dropped future) is still marked; the next download replaces the
    /// ring instead of copying into a mapped buffer.
    readback_in_use: bool,
    /// The same for the browser's completion fence.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    completion_in_use: bool,
}

struct SampleChunk {
    capacity: usize,
    params: wgpu::Buffer,
    positions: wgpu::Buffer,
    geometric_normals: wgpu::Buffer,
    provenance: wgpu::Buffer,
    attributes: Option<wgpu::Buffer>,
    selection: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// One chunk of resident samples: `len` consecutive samples from `first`.
/// Each buffer holds u32 words per sample, f32 and f64 as their bits:
/// positions (3), geometric normals (3), provenance (source triangle, then
/// barycentric f64 low/high words, 7), attributes (`attribute_stride`
/// words: normal 3, tangent 4, tex_coords_0 2, color_0 4, material 1, each
/// only when the source has that channel) and selection (5).
pub struct GpuSurfaceSampleChunk<'a> {
    pub first: usize,
    pub len: usize,
    pub positions: &'a wgpu::Buffer,
    pub geometric_normals: &'a wgpu::Buffer,
    pub provenance: &'a wgpu::Buffer,
    pub attributes: Option<&'a wgpu::Buffer>,
    pub attribute_stride: usize,
    pub selection: &'a wgpu::Buffer,
}

struct RequestPlan {
    count: usize,
    chunk_counts: Vec<usize>,
    /// The CPU's `used_parallel_execution` for the same options.
    parallel: bool,
}

impl GpuPreparedSurfaceSampler {
    pub fn cpu_sampler(&self) -> &PreparedSurfaceSampler {
        &self.sampler
    }

    /// Samples per resident chunk under this device's binding limits.
    pub fn chunk_capacity(&self) -> usize {
        self.chunk_capacity
    }

    /// Lowers the chunk capacity (rounded to the 64-sample workgroup) so tests
    /// exercise multi-chunk requests without device-sized outputs.
    #[doc(hidden)]
    pub fn limit_chunk_capacity_for_test(&mut self, capacity: usize) {
        let capacity = capacity.next_multiple_of(WORKGROUP_SIZE).max(WORKGROUP_SIZE);
        self.chunk_capacity = self.chunk_capacity.min(capacity);
        self.chunks.clear();
    }

    /// Resident bytes of the uploaded tables plus the allocated output chunks.
    pub fn resident_bytes(&self) -> u64 {
        let mut bytes = self.select.size() + self.records.size() + self.source.size();
        for chunk in &self.chunks {
            bytes += chunk.positions.size()
                + chunk.geometric_normals.size()
                + chunk.provenance.size()
                + chunk.selection.size()
                + chunk.attributes.as_ref().map_or(0, wgpu::Buffer::size);
        }
        bytes
    }

    /// Samples `options` into the resident chunks in one submission. The
    /// same options give the CPU's [`PreparedSurfaceSampler::sample`] result.
    pub fn sample_resident(
        &mut self,
        options: SurfaceSamplingOptions,
    ) -> GpuSurfaceSamplingResult<GpuResidentSurfaceSamples<'_>> {
        let plan = self.plan(options)?;
        let device = self.kernel.device.clone();
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU surface sampling"),
                });
        self.encode(&mut encoder, &plan);
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentSurfaceSamples {
            sampler: self,
            count: plan.count,
            chunk_counts: plan.chunk_counts,
            submission: Some(submission),
            selection_valid: true,
            parallel: plan.parallel,
        })
    }

    /// Every member samples `options` in ONE submission; each keeps its
    /// output in its own resident chunks.
    pub fn sample_resident_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedSurfaceSampler>,
        options: SurfaceSamplingOptions,
    ) -> GpuSurfaceSamplingResult<Vec<GpuResidentSurfaceSamples<'a>>> {
        let mut members: Vec<_> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.kernel.device.clone();
        let mut plans = Vec::with_capacity(members.len());
        for (index, member) in members.iter_mut().enumerate() {
            if !member.kernel.device.same_device(&device) {
                return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
            }
            plans.push(member.plan(options)?);
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU surface sampling group"),
                });
        for (member, plan) in members.iter().zip(&plans) {
            member.encode(&mut encoder, plan);
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(members
            .into_iter()
            .zip(plans)
            .map(|(sampler, plan)| GpuResidentSurfaceSamples {
                sampler,
                count: plan.count,
                chunk_counts: plan.chunk_counts,
                submission: Some(submission.clone()),
                selection_valid: true,
                parallel: plan.parallel,
            })
            .collect())
    }

    /// Writes a CPU [`SurfaceSampleSet`] of this sampler into the same
    /// resident positions, geometric normals, provenance and attributes, for
    /// a same-destination A/B against [`Self::sample_resident`]. The
    /// selection channel is not reconstructed, so `download` of the result
    /// reads the uploaded channels.
    pub fn upload_cpu_samples_resident(
        &mut self,
        set: &SurfaceSampleSet,
    ) -> GpuSurfaceSamplingResult<GpuResidentSurfaceSamples<'_>> {
        let count = set.samples.len();
        if count > MAX_GPU_SAMPLE_COUNT {
            return Err(GpuSurfaceSamplingError::Unsupported("more than 2^32 - 2 samples"));
        }
        self.kernel.device.check_device()?;
        self.reset_completion();
        let chunk_counts = self.ensure_chunks(count)?;
        let stride = self.attribute_stride;
        let queue = self.kernel.device.raw_queue();
        let mut first = 0;
        for (chunk, &len) in self.chunks.iter().zip(&chunk_counts) {
            let samples = &set.samples[first..first + len];
            let mut positions = try_words("uploaded positions", len * POSITION_WORDS)?;
            let mut normals = try_words("uploaded geometric normals", len * NORMAL_WORDS)?;
            let mut provenance = try_words("uploaded provenance", len * PROVENANCE_WORDS)?;
            let mut attributes = try_words("uploaded attributes", len * stride)?;
            for sample in samples {
                positions.extend(sample.position.map(f32::to_bits));
                normals.extend(sample.geometric_normal.map(f32::to_bits));
                provenance.push(sample.provenance.triangle);
                for weight in sample.provenance.barycentric {
                    let bits = weight.to_bits();
                    provenance.extend([bits as u32, (bits >> 32) as u32]);
                }
                if let Some(normal) = sample.normal {
                    attributes.extend(normal.map(f32::to_bits));
                }
                if let Some(tangent) = sample.tangent {
                    attributes.extend(tangent.map(f32::to_bits));
                }
                if let Some(uv) = sample.tex_coords_0 {
                    attributes.extend(uv.map(f32::to_bits));
                }
                if let Some(color) = sample.color_0 {
                    attributes.extend(color.map(f32::to_bits));
                }
                if let Some(material) = sample.material {
                    attributes.push(material);
                }
            }
            if attributes.len() != len * stride {
                return Err(GpuMeshAssetError::Execution(
                    "uploaded samples do not match this sampler's attribute channels".into(),
                )
                .into());
            }
            queue.write_buffer(&chunk.positions, 0, bytemuck::cast_slice(&positions));
            queue.write_buffer(&chunk.geometric_normals, 0, bytemuck::cast_slice(&normals));
            queue.write_buffer(&chunk.provenance, 0, bytemuck::cast_slice(&provenance));
            if let Some(buffer) = &chunk.attributes {
                queue.write_buffer(buffer, 0, bytemuck::cast_slice(&attributes));
            }
            first += len;
        }
        #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))]
        let mut encoder = self
            .kernel
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        #[cfg(target_arch = "wasm32")]
        if let Some(chunk) = self.chunks.first().filter(|_| count != 0) {
            encoder.copy_buffer_to_buffer(&chunk.positions, 0, &self.completion, 0, 4);
        }
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentSurfaceSamples {
            sampler: self,
            count,
            chunk_counts,
            submission: Some(submission),
            selection_valid: false,
            parallel: set.used_parallel_execution,
        })
    }

    fn plan(&mut self, options: SurfaceSamplingOptions) -> GpuSurfaceSamplingResult<RequestPlan> {
        self.reset_completion();
        if options.minimum_distance.is_some() {
            return Err(GpuSurfaceSamplingError::Unsupported(
                "minimum-distance (sequential greedy) requests",
            ));
        }
        self.kernel.device.check_device()?;
        if options.count == 0 {
            return Ok(RequestPlan {
                count: 0,
                chunk_counts: Vec::new(),
                parallel: false,
            });
        }
        let record_count = self.sampler.replay_records().len();
        if record_count == 0 {
            return Err(SurfaceSamplingError::NoSampleableArea.into());
        }
        if options.count > MAX_GPU_SAMPLE_COUNT {
            return Err(GpuSurfaceSamplingError::Unsupported("more than 2^32 - 2 samples"));
        }
        let chunk_counts = self.ensure_chunks(options.count)?;
        let constants = sequence_replay_constants(options.count, options.seed);
        let pattern = match options.pattern {
            SurfaceSamplingPattern::Stratified => 0,
            SurfaceSamplingPattern::QuasiRandom => 1,
        };
        let split = |value: u64| [value as u32, (value >> 32) as u32];
        let f64_words = |value: f64| split(value.to_bits());
        let max_dimension = self.kernel.device.raw_limits().max_compute_workgroups_per_dimension;
        let queue = self.kernel.device.raw_queue();
        let mut first = 0;
        for (chunk, &len) in self.chunks.iter().zip(&chunk_counts) {
            let groups = len.div_ceil(WORKGROUP_SIZE) as u32;
            let dispatch_x = groups.min(max_dimension);
            let mut words = [0_u32; 40];
            words[..4].copy_from_slice(&[
                options.count as u32,
                first as u32,
                len as u32,
                record_count as u32,
            ]);
            words[4..8].copy_from_slice(&[
                constants.multiplier as u32,
                constants.offset as u32,
                pattern,
                self.channels,
            ]);
            words[8..10].copy_from_slice(&f64_words(constants.jitter));
            words[10..12].copy_from_slice(&split(constants.alias_key));
            for (dimension, rotation) in constants.rotations.into_iter().enumerate() {
                words[12 + dimension * 2..14 + dimension * 2].copy_from_slice(&f64_words(rotation));
            }
            words[20..22].copy_from_slice(&f64_words(options.count as f64));
            words[22..24].copy_from_slice(&f64_words(record_count as f64));
            words[24..28].copy_from_slice(&[
                dispatch_x,
                self.attribute_stride as u32,
                0,
                self.material_offset,
            ]);
            words[28..32].copy_from_slice(&self.offsets);
            words[32..40].copy_from_slice(&LOOP_BOUNDS);
            queue.write_buffer(&chunk.params, 0, bytemuck::cast_slice(&words));
            first += len;
        }
        Ok(RequestPlan {
            count: options.count,
            chunk_counts,
            parallel: crate::sampling::parallel_requested(options.execution, options.count),
        })
    }

    /// Replaces the browser's completion fence when an earlier wait left it
    /// mapped (an error or a dropped future), so the next copy into it is
    /// valid.
    fn reset_completion(&mut self) {
        if self.completion_in_use {
            self.completion = create_buffer(
                &self.kernel.device,
                "BoolCompute sampling completion readback",
                4,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
            self.completion_in_use = false;
        }
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, plan: &RequestPlan) {
        if plan.count == 0 {
            return;
        }
        let max_dimension = self.kernel.device.raw_limits().max_compute_workgroups_per_dimension;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU surface sampling"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.kernel.pipeline);
            for (chunk, &len) in self.chunks.iter().zip(&plan.chunk_counts) {
                let groups = len.div_ceil(WORKGROUP_SIZE) as u32;
                let x = groups.min(max_dimension);
                pass.set_bind_group(0, &chunk.bind_group, &[]);
                pass.dispatch_workgroups(x, groups.div_ceil(x), 1);
            }
        }
        // The completion fence of `wait_retain` in the browser.
        #[cfg(target_arch = "wasm32")]
        encoder.copy_buffer_to_buffer(&self.chunks[0].selection, 0, &self.completion, 0, 4);
    }

    /// Sample counts per chunk for `count`, (re)allocating chunk buffers that
    /// are too small. Repeated requests of one size reuse every buffer.
    fn ensure_chunks(&mut self, count: usize) -> GpuSurfaceSamplingResult<Vec<usize>> {
        let mut counts = Vec::new();
        let mut remaining = count;
        while remaining != 0 {
            let len = remaining.min(self.chunk_capacity);
            counts.push(len);
            remaining -= len;
        }
        for (index, &len) in counts.iter().enumerate() {
            if self.chunks.get(index).is_some_and(|chunk| chunk.capacity >= len) {
                continue;
            }
            let capacity = len.next_multiple_of(WORKGROUP_SIZE).min(self.chunk_capacity);
            let chunk = self.create_chunk(capacity);
            if index < self.chunks.len() {
                self.chunks[index] = chunk;
            } else {
                self.chunks.push(chunk);
            }
        }
        self.kernel.device.check_device()?;
        Ok(counts)
    }

    fn create_chunk(&self, capacity: usize) -> SampleChunk {
        let device = &self.kernel.device;
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let buffer = |label, words: usize| create_buffer(device, label, words as u64 * 4, usage);
        let params = create_buffer(
            device,
            "BoolCompute sampling chunk parameters",
            PARAMS_BYTES,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let positions = buffer("BoolCompute resident sample positions", capacity * POSITION_WORDS);
        let geometric_normals = buffer(
            "BoolCompute resident sample geometric normals",
            capacity * NORMAL_WORDS,
        );
        let provenance = buffer(
            "BoolCompute resident sample provenance",
            capacity * PROVENANCE_WORDS,
        );
        let attributes = (self.attribute_stride != 0).then(|| {
            buffer(
                "BoolCompute resident sample attributes",
                capacity * self.attribute_stride,
            )
        });
        let selection = buffer("BoolCompute resident sample selection", capacity * SELECTION_WORDS);
        let entries = [
            (0, &params),
            (1, self.kernel.terms.as_ref()),
            (2, &self.select),
            (3, &self.records),
            (4, &self.source),
            (5, &positions),
            (6, &geometric_normals),
            (7, &provenance),
            (8, attributes.as_ref().unwrap_or(&self.attribute_placeholder)),
            (9, &selection),
        ];
        let entries: Vec<_> = entries
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device
            .raw_device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute surface sampling bind group"),
                layout: &self.kernel.pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        SampleChunk {
            capacity,
            params,
            positions,
            geometric_normals,
            provenance,
            attributes,
            selection,
            bind_group,
        }
    }
}

/// Samples resident in the sampler's chunks once the submission completes.
/// The mutable borrow keeps the next request from overwriting them.
pub struct GpuResidentSurfaceSamples<'a> {
    sampler: &'a mut GpuPreparedSurfaceSampler,
    count: usize,
    chunk_counts: Vec<usize>,
    submission: Option<wgpu::SubmissionIndex>,
    selection_valid: bool,
    /// The CPU's `used_parallel_execution` for the same request.
    parallel: bool,
}

impl GpuResidentSurfaceSamples<'_> {
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn chunk_count(&self) -> usize {
        self.chunk_counts.len()
    }

    pub fn chunk(&self, index: usize) -> Option<GpuSurfaceSampleChunk<'_>> {
        let len = *self.chunk_counts.get(index)?;
        let chunk = &self.sampler.chunks[index];
        Some(GpuSurfaceSampleChunk {
            first: self.chunk_counts[..index].iter().sum(),
            len,
            positions: &chunk.positions,
            geometric_normals: &chunk.geometric_normals,
            provenance: &chunk.provenance,
            attributes: chunk.attributes.as_ref(),
            attribute_stride: self.sampler.attribute_stride,
            selection: &chunk.selection,
        })
    }

    /// Waits for completion of the sampling submission.
    pub async fn wait_retain(&mut self) -> GpuSurfaceSamplingResult<()> {
        let device = self.sampler.kernel.device.clone();
        // Native polling is the fence, so group members after the first
        // return at once; the browser needs a mapping to observe completion.
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(submission) = self.submission.clone() {
                device.finish_polled(submission).await?;
                self.submission = None;
            }
            device.check_device()?;
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        self.wait_mapped(device).await
    }

    #[cfg(target_arch = "wasm32")]
    async fn wait_mapped(&mut self, device: GpuMeshDevice) -> GpuSurfaceSamplingResult<()> {
        self.sampler.completion_in_use = true;
        let slice = self.sampler.completion.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let result = finish_mapped(&device, self.submission.take(), vec![receiver]).await;
        if result.is_ok() {
            self.sampler.completion.unmap();
            self.sampler.completion_in_use = false;
        }
        result
    }

    /// The CPU-contract result. Reads the 20-byte selection of every sample
    /// and rebuilds it with the CPU's f64 interpolation.
    pub async fn download(self) -> GpuSurfaceSamplingResult<SurfaceSampleSet> {
        let mut sets = Self::download_group(vec![self]).await?;
        Ok(sets.pop().expect("one result per member"))
    }

    /// [`Self::download`] of several members (for example of one
    /// [`GpuPreparedSurfaceSampler::sample_resident_group`]) with every
    /// member's readback slices in one pipeline: one round trip, not one
    /// per member.
    pub async fn download_group(
        members: Vec<Self>,
    ) -> GpuSurfaceSamplingResult<Vec<SurfaceSampleSet>> {
        let reuse = members.iter().map(|_| Vec::new()).collect();
        Self::download_group_reusing(members, reuse).await
    }

    /// [`Self::download`] into `set`, reusing its sample storage: a stream
    /// of downloads of one size writes into memory that is already mapped
    /// instead of faulting in a fresh allocation every call.
    pub async fn download_into(self, set: &mut SurfaceSampleSet) -> GpuSurfaceSamplingResult<()> {
        let reuse = vec![std::mem::take(&mut set.samples)];
        let mut sets = Self::download_group_reusing(vec![self], reuse).await?;
        *set = sets.pop().expect("one result per member");
        Ok(())
    }

    /// [`Self::download_group`] into `sets` (one per member, resized),
    /// reusing their sample storage like [`Self::download_into`].
    pub async fn download_group_into(
        members: Vec<Self>,
        sets: &mut Vec<SurfaceSampleSet>,
    ) -> GpuSurfaceSamplingResult<()> {
        let mut reuse: Vec<Vec<SurfaceSample>> = sets
            .iter_mut()
            .map(|set| std::mem::take(&mut set.samples))
            .collect();
        reuse.resize_with(members.len(), Vec::new);
        reuse.truncate(members.len());
        *sets = Self::download_group_reusing(members, reuse).await?;
        Ok(())
    }

    /// The samples as flat host arrays ([`GpuSampleArrays`]): the exact
    /// `f32` positions and the provenance (source triangle and f64
    /// barycentric weights), bitwise equal to the CPU's `position` and
    /// `provenance` of the same request. The resident position and
    /// provenance channels are copied as they are, so the host only
    /// de-interleaves them: no per-sample struct, no record or vertex
    /// lookups. `arrays` is overwritten and its storage reused.
    pub async fn download_compact_into(
        self,
        arrays: &mut GpuSampleArrays,
    ) -> GpuSurfaceSamplingResult<()> {
        let mut group = vec![std::mem::take(arrays)];
        Self::download_group_compact_into(vec![self], &mut group).await?;
        *arrays = group.pop().expect("one result per member");
        Ok(())
    }

    /// [`Self::download_compact_into`] of several members into `arrays`
    /// (one per member, resized) with every member's readback slices in one
    /// pipeline.
    pub async fn download_group_compact_into(
        mut members: Vec<Self>,
        arrays: &mut Vec<GpuSampleArrays>,
    ) -> GpuSurfaceSamplingResult<()> {
        arrays.resize_with(members.len(), GpuSampleArrays::default);
        arrays.truncate(members.len());
        for (output, member) in arrays.iter_mut().zip(&members) {
            output.clear();
            output.used_parallel_execution = member.parallel;
            output.reserve(member.count)?;
        }
        Self::download_group_channels(&mut members, true, |member, words, len, triangles| {
            arrays[member].append_words(words, len, triangles)
        })
        .await
    }

    /// The GPU->CPU emit of the sample positions alone, bitwise equal to the
    /// CPU's `position` of the same request and in the same order: the
    /// resident position channel is copied as it is (12 bytes per sample
    /// cross the host link, against 40 for [`Self::download_compact_into`]),
    /// for hosts that need the points and not their provenance. `positions`
    /// is overwritten and its storage reused; the provenance stays resident.
    pub async fn download_positions_into(
        self,
        positions: &mut Vec<[f32; 3]>,
    ) -> GpuSurfaceSamplingResult<()> {
        let mut group = vec![std::mem::take(positions)];
        Self::download_group_positions_into(vec![self], &mut group).await?;
        *positions = group.pop().expect("one result per member");
        Ok(())
    }

    /// [`Self::download_positions_into`] of several members into `positions`
    /// (one vector per member, resized) with every member's readback slices
    /// in one pipeline.
    pub async fn download_group_positions_into(
        mut members: Vec<Self>,
        positions: &mut Vec<Vec<[f32; 3]>>,
    ) -> GpuSurfaceSamplingResult<()> {
        positions.resize_with(members.len(), Vec::new);
        positions.truncate(members.len());
        for (output, member) in positions.iter_mut().zip(&members) {
            output.clear();
            output.try_reserve_exact(member.count).map_err(|_| {
                SurfaceSamplingError::CapacityUnavailable {
                    collection: "sample positions",
                    count: member.count,
                }
            })?;
        }
        Self::download_group_channels(&mut members, false, |member, words, _, _| {
            positions[member].extend_from_slice(bytemuck::cast_slice(words));
            Ok(())
        })
        .await
    }

    /// The pipelined readback of the resident position channel, with the
    /// provenance channel after it when `provenance` is set: `append`
    /// receives (member, the slice's words, its samples, the member's source
    /// triangle count) in member and sample order.
    async fn download_group_channels(
        members: &mut [Self],
        provenance: bool,
        mut append: impl FnMut(usize, &[u32], usize, usize) -> GpuSurfaceSamplingResult<()>,
    ) -> GpuSurfaceSamplingResult<()> {
        // The same samples per slice with and without provenance: a slice of
        // positions alone (1.5 MB) maps well inside the completion spin, while
        // a slot filled with positions (5.2 MB, 436,906 samples) took just
        // over it and fell into the blocking wait (Huge was bimodal, 3.1 or
        // 7.8 ms).
        let slice_samples = READBACK_SLICE;
        let Some(first) = members.iter().find(|member| member.count != 0) else {
            return Ok(());
        };
        let device = first.sampler.kernel.device.clone();
        device.check_device()?;
        // Slices (member, chunk, first sample in the chunk, samples, ring slot).
        let mut slices = Vec::new();
        let mut rings = Vec::with_capacity(members.len());
        for (index, member) in members.iter_mut().enumerate() {
            if member.count == 0 {
                rings.push(0);
                continue;
            }
            if !member.sampler.kernel.device.same_device(&device) {
                return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
            }
            if member.sampler.readback_in_use {
                member.sampler.readback_ring.clear();
            }
            member.sampler.readback_in_use = true;
            let mut member_slices = 0;
            for (chunk, &len) in member.chunk_counts.iter().enumerate() {
                let mut first = 0;
                while first < len {
                    let take = (len - first).min(slice_samples);
                    slices.push((index, chunk, first, take, member_slices));
                    member_slices += 1;
                    first += take;
                }
            }
            let ring = member_slices.min(READBACK_RING);
            while member.sampler.readback_ring.len() < ring {
                let buffer = create_buffer(
                    &device,
                    "BoolCompute sample selection readback",
                    (READBACK_SLICE * READBACK_SLOT_WORDS * 4) as u64,
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                );
                member.sampler.readback_ring.push(buffer);
            }
            rings.push(ring);
            member.submission = None;
        }
        let samplers: Vec<&GpuPreparedSurfaceSampler> =
            members.iter().map(|member| &*member.sampler).collect();
        let readback = |index: usize| {
            let (member, _, _, _, slot) = slices[index];
            &samplers[member].readback_ring[slot % rings[member]]
        };
        let submit = |index: usize| -> PendingSlice {
            let (member, chunk, first, len, _) = slices[index];
            let position_bytes = (len * POSITION_WORDS * 4) as u64;
            let provenance_bytes = if provenance {
                (len * PROVENANCE_WORDS * 4) as u64
            } else {
                0
            };
            let target = readback(index);
            let chunk = &samplers[member].chunks[chunk];
            let mut encoder = device.raw_device().create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(
                &chunk.positions,
                (first * POSITION_WORDS * 4) as u64,
                target,
                0,
                position_bytes,
            );
            if provenance {
                encoder.copy_buffer_to_buffer(
                    &chunk.provenance,
                    (first * PROVENANCE_WORDS * 4) as u64,
                    target,
                    position_bytes,
                    provenance_bytes,
                );
            }
            let submission = device.raw_queue().submit([encoder.finish()]);
            let bytes = position_bytes + provenance_bytes;
            let (sender, receiver) = oneshot::channel();
            let mapped = Arc::new(AtomicBool::new(false));
            let flag = mapped.clone();
            target
                .slice(..bytes)
                .map_async(wgpu::MapMode::Read, move |result| {
                    flag.store(true, Ordering::Release);
                    let _ = sender.send(result);
                });
            PendingSlice {
                submission,
                receiver,
                mapped,
                bytes,
            }
        };
        // While the host de-interleaves slice k from its mapped ring slot,
        // the copies and mappings of the next window slices proceed.
        let window = slices.len().min(READBACK_RING);
        let mut pending: std::collections::VecDeque<_> = (0..window).map(submit).collect();
        let mut filled = vec![0_usize; members.len()];
        for index in 0..slices.len() {
            let slice = pending.pop_front().expect("one pending slice per index");
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mapped = slice.mapped.clone();
                device.finish_polled_until(slice.submission, move || mapped.load(Ordering::Acquire)).await?;
            }
            #[cfg(target_arch = "wasm32")]
            let _ = (slice.submission, slice.mapped);
            slice
                .receiver
                .await
                .map_err(|_| GpuMeshAssetError::Execution("sampling map callback dropped".into()))?
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            let (member, _, _, len, _) = slices[index];
            let target = readback(index);
            {
                let view = target
                    .slice(..slice.bytes)
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                let triangle_count = samplers[member].sampler.source_mesh().triangle_count();
                append(member, bytemuck::cast_slice(&view), len, triangle_count)?;
            }
            target.unmap();
            filled[member] += len;
            if index + window < slices.len() {
                pending.push_back(submit(index + window));
            }
        }
        device.check_device()?;
        for (member, count) in members.iter_mut().zip(filled) {
            debug_assert_eq!(count, member.count);
            member.sampler.readback_in_use = false;
        }
        Ok(())
    }

    async fn download_group_reusing(
        members: Vec<Self>,
        mut reuse: Vec<Vec<SurfaceSample>>,
    ) -> GpuSurfaceSamplingResult<Vec<SurfaceSampleSet>> {
        let mut results: Vec<Option<SurfaceSampleSet>> = members.iter().map(|_| None).collect();
        let mut selected = Vec::new();
        for (position, member) in members.into_iter().enumerate() {
            if member.count == 0 {
                results[position] = Some(empty_set(0));
            } else if !member.selection_valid {
                results[position] = Some(member.download_resident().await?);
            } else {
                selected.push((position, member));
            }
        }
        if let Some((_, first)) = selected.first() {
            let device = first.sampler.kernel.device.clone();
            device.check_device()?;
            // Slices (member, chunk, first sample in the chunk, samples, ring
            // slot) in member and sample order.
            let mut slices = Vec::new();
            let mut rings = Vec::with_capacity(selected.len());
            for (index, (_, member)) in selected.iter_mut().enumerate() {
                if !member.sampler.kernel.device.same_device(&device) {
                    return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
                }
                // A ring an earlier download left mapped (error or dropped
                // future) is replaced, not copied into.
                if member.sampler.readback_in_use {
                    member.sampler.readback_ring.clear();
                }
                member.sampler.readback_in_use = true;
                let mut member_slices = 0;
                for (chunk, &len) in member.chunk_counts.iter().enumerate() {
                    let mut first = 0;
                    while first < len {
                        let take = (len - first).min(READBACK_SLICE);
                        slices.push((index, chunk, first, take, member_slices));
                        member_slices += 1;
                        first += take;
                    }
                }
                let ring = member_slices.min(READBACK_RING);
                while member.sampler.readback_ring.len() < ring {
                    let buffer = create_buffer(
                        &device,
                        "BoolCompute sample selection readback",
                        (READBACK_SLICE * READBACK_SLOT_WORDS * 4) as u64,
                        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    );
                    member.sampler.readback_ring.push(buffer);
                }
                rings.push(ring);
                // The first copy also waits for the sampling kernel (queue order).
                member.submission = None;
            }
            let samplers: Vec<&GpuPreparedSurfaceSampler> =
                selected.iter().map(|(_, member)| &*member.sampler).collect();
            let readback = |index: usize| {
                let (member, _, _, _, slot) = slices[index];
                &samplers[member].readback_ring[slot % rings[member]]
            };
            // Natively, samples without interpolated attributes also read
            // the GPU's (bitwise equal) positions after the selection words,
            // so the host rebuild fetches no vertex positions.
            let with_positions: Vec<bool> = samplers
                .iter()
                .map(|member| {
                    cfg!(not(target_arch = "wasm32")) && !member.sampler.has_interpolated_attributes()
                })
                .collect();
            let submit = |index: usize| -> PendingSlice {
                let (member, chunk, first, len, _) = slices[index];
                let selection_bytes = (len * SELECTION_WORDS * 4) as u64;
                let position_bytes = (len * POSITION_WORDS * 4) as u64;
                let bytes = selection_bytes + if with_positions[member] { position_bytes } else { 0 };
                let target = readback(index);
                let mut encoder = device.raw_device().create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(
                    &samplers[member].chunks[chunk].selection,
                    (first * SELECTION_WORDS * 4) as u64,
                    target,
                    0,
                    selection_bytes,
                );
                if with_positions[member] {
                    encoder.copy_buffer_to_buffer(
                        &samplers[member].chunks[chunk].positions,
                        (first * POSITION_WORDS * 4) as u64,
                        target,
                        selection_bytes,
                        position_bytes,
                    );
                }
                let submission = device.raw_queue().submit([encoder.finish()]);
                let (sender, receiver) = oneshot::channel();
                let mapped = Arc::new(AtomicBool::new(false));
                let flag = mapped.clone();
                target
                    .slice(..bytes)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        flag.store(true, Ordering::Release);
                        let _ = sender.send(result);
                    });
                PendingSlice {
                    submission,
                    receiver,
                    mapped,
                    bytes,
                }
            };
            // A member reuses ring slot k only after its slice k was read: a
            // member with READBACK_RING slots has that many slices in flight
            // at most, and the global window is READBACK_RING slices.
            let window = slices.len().min(READBACK_RING);
            let mut pending: std::collections::VecDeque<_> = (0..window).map(submit).collect();
            let mut outputs = Vec::with_capacity(selected.len());
            for (position, member) in &selected {
                let mut samples = std::mem::take(&mut reuse[*position]);
                samples.clear();
                if samples.capacity() < member.count {
                    samples = try_samples(member.count)?;
                }
                outputs.push(samples);
            }
            // Native: each slice's words are copied out (the ring slot is
            // released at once) and rebuilt by a pool task straight into its
            // own range of the output while the main thread waits for the
            // next slices, so the CPU rebuild overlaps the transfers.
            #[cfg(not(target_arch = "wasm32"))]
            {
                let failure = std::sync::Mutex::new(None);
                let mut spare: Vec<&mut [std::mem::MaybeUninit<SurfaceSample>]> = outputs
                    .iter_mut()
                    .zip(&selected)
                    .map(|(output, (_, member))| &mut output.spare_capacity_mut()[..member.count])
                    .collect();
                // The first slice waits for the sampling itself, so without
                // blocking; the ones after it only for their transfers.
                if let Some(first) = pending.front() {
                    let mapped = first.mapped.clone();
                    device
                        .finish_polled_until(first.submission.clone(), move || {
                            mapped.load(Ordering::Acquire)
                        })
                        .await?;
                }
                rayon::in_place_scope(|scope| -> GpuSurfaceSamplingResult<()> {
                    for index in 0..slices.len() {
                        let mut slice = pending.pop_front().expect("one pending slice per index");
                        let mapped = slice.mapped.clone();
                        device.finish_polled_blocking_until(slice.submission, move || {
                            mapped.load(Ordering::Acquire)
                        })?;
                        match slice.receiver.try_recv() {
                            Ok(Some(Ok(()))) => {}
                            Ok(Some(Err(error))) => {
                                return Err(GpuMeshAssetError::Execution(error.to_string()).into());
                            }
                            _ => {
                                return Err(GpuMeshAssetError::Execution(
                                    "sampling map callback dropped".into(),
                                )
                                .into());
                            }
                        }
                        let (member, _, _, len, _) = slices[index];
                        let target = readback(index);
                        let words: Vec<u32> = {
                            let view = target
                                .slice(..slice.bytes)
                                .get_mapped_range()
                                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                            bytemuck::cast_slice(&view).to_vec()
                        };
                        target.unmap();
                        if index + window < slices.len() {
                            pending.push_back(submit(index + window));
                        }
                        let (destination, rest) = std::mem::take(&mut spare[member]).split_at_mut(len);
                        spare[member] = rest;
                        let sampler = &samplers[member].sampler;
                        let failure = &failure;
                        let positions = with_positions[member];
                        scope.spawn(move |_| {
                            if let Err(error) = rebuild_into(sampler, &words, positions, destination) {
                                *failure.lock().unwrap_or_else(|poison| poison.into_inner()) =
                                    Some(error);
                            }
                        });
                    }
                    Ok(())
                })?;
                drop(spare);
                if let Some(error) = failure.into_inner().unwrap_or_else(|poison| poison.into_inner()) {
                    return Err(error);
                }
                for (output, (_, member)) in outputs.iter_mut().zip(&selected) {
                    // SAFETY: the slices of every member tile its first
                    // `count` spare elements, and every task wrote its range
                    // (the scope waited for them; a failed task returned above).
                    unsafe { output.set_len(member.count) };
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
            for index in 0..slices.len() {
                let slice = pending.pop_front().expect("one pending slice per index");
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let mapped = slice.mapped.clone();
                    device.finish_polled_until(slice.submission, move || {
                        mapped.load(Ordering::Acquire)
                    }).await?;
                }
                #[cfg(target_arch = "wasm32")]
                let _ = (slice.submission, slice.mapped);
                slice
                    .receiver
                    .await
                    .map_err(|_| {
                        GpuMeshAssetError::Execution("sampling map callback dropped".into())
                    })?
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                let member = slices[index].0;
                let target = readback(index);
                {
                    let view = target
                        .slice(..slice.bytes)
                        .get_mapped_range()
                        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                    rebuild_from_selection(
                        &samplers[member].sampler,
                        bytemuck::cast_slice(&view),
                        &mut outputs[member],
                    )?;
                }
                target.unmap();
                if index + window < slices.len() {
                    pending.push_back(submit(index + window));
                }
            }
            }
            device.check_device()?;
            for ((position, member), samples) in selected.iter_mut().zip(outputs) {
                results[*position] = Some(sample_set(samples, member.parallel));
                member.sampler.readback_in_use = false;
            }
        }
        Ok(results
            .into_iter()
            .map(|result| result.expect("every member downloaded"))
            .collect())
    }

    /// The CPU-contract result read from every resident channel as the GPU
    /// computed it (positions, geometric normals, provenance, attributes).
    pub async fn download_resident(self) -> GpuSurfaceSamplingResult<SurfaceSampleSet> {
        if self.count == 0 {
            return Ok(empty_set(0));
        }
        let device = self.sampler.kernel.device.clone();
        device.check_device()?;
        let stride = self.sampler.attribute_stride;
        let mut encoder = device.raw_device().create_command_encoder(&Default::default());
        let mut staging = Vec::with_capacity(self.chunk_counts.len());
        for (chunk, &len) in self.sampler.chunks.iter().zip(&self.chunk_counts) {
            let mut channel = |source: &wgpu::Buffer, words: usize| {
                let bytes = (len * words * 4) as u64;
                let readback = create_buffer(
                    &device,
                    "BoolCompute resident sample readback",
                    bytes.max(4),
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                );
                if bytes != 0 {
                    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, bytes);
                }
                (readback, bytes)
            };
            let positions = channel(&chunk.positions, POSITION_WORDS);
            let normals = channel(&chunk.geometric_normals, NORMAL_WORDS);
            let provenance = channel(&chunk.provenance, PROVENANCE_WORDS);
            let attributes = chunk
                .attributes
                .as_ref()
                .map(|buffer| channel(buffer, stride));
            staging.push((positions, normals, provenance, attributes));
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        let mut receivers = Vec::new();
        for (positions, normals, provenance, attributes) in &staging {
            for (buffer, bytes) in [Some(positions), Some(normals), Some(provenance), attributes.as_ref()]
                .into_iter()
                .flatten()
            {
                let (sender, receiver) = oneshot::channel();
                buffer
                    .slice(..(*bytes).max(4))
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = sender.send(result);
                    });
                receivers.push(receiver);
            }
        }
        finish_mapped(&device, Some(submission), receivers).await?;
        let mesh = self.sampler.sampler.source_mesh();
        let channels = self.sampler.channels;
        let mut samples = try_samples(self.count)?;
        for (positions, normals, provenance, attributes) in &staging {
            let read = |(buffer, bytes): &(wgpu::Buffer, u64)| -> GpuSurfaceSamplingResult<Vec<u32>> {
                let view = buffer
                    .slice(..(*bytes).max(4))
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                let words: &[u32] = bytemuck::cast_slice(&view);
                Ok(words[..(*bytes / 4) as usize].to_vec())
            };
            let positions = read(positions)?;
            let normals = read(normals)?;
            let provenance = read(provenance)?;
            let attributes = attributes.as_ref().map(read).transpose()?;
            for slot in 0..positions.len() / POSITION_WORDS {
                let word = |values: &[u32], offset: usize| f32::from_bits(values[offset]);
                let pair = |offset: usize| {
                    f64::from_bits(
                        u64::from(provenance[offset]) | (u64::from(provenance[offset + 1]) << 32),
                    )
                };
                let base = slot * PROVENANCE_WORDS;
                let triangle = provenance[base];
                let vertices = *mesh
                    .triangles()
                    .get(triangle as usize)
                    .ok_or_else(|| GpuMeshAssetError::Execution("invalid resident triangle".into()))?;
                let mut sample = SurfaceSample {
                    position: std::array::from_fn(|axis| word(&positions, slot * 3 + axis)),
                    geometric_normal: std::array::from_fn(|axis| word(&normals, slot * 3 + axis)),
                    normal: None,
                    tangent: None,
                    tex_coords_0: None,
                    color_0: None,
                    material: None,
                    provenance: SurfaceSampleProvenance {
                        triangle,
                        vertices,
                        barycentric: [pair(base + 1), pair(base + 3), pair(base + 5)],
                    },
                };
                if let Some(attributes) = &attributes {
                    let mut cursor = slot * stride;
                    if channels & CHANNEL_NORMALS != 0 {
                        sample.normal = Some(f32_words(attributes, cursor));
                        cursor += 3;
                    }
                    if channels & CHANNEL_TANGENTS != 0 {
                        sample.tangent = Some(f32_words(attributes, cursor));
                        cursor += 4;
                    }
                    if channels & CHANNEL_TEX_COORDS != 0 {
                        sample.tex_coords_0 = Some(f32_words(attributes, cursor));
                        cursor += 2;
                    }
                    if channels & CHANNEL_COLORS != 0 {
                        sample.color_0 = Some(f32_words(attributes, cursor));
                        cursor += 4;
                    }
                    if channels & CHANNEL_MATERIALS != 0 {
                        sample.material = Some(attributes[cursor]);
                    }
                }
                samples.push(sample);
            }
        }
        for (positions, normals, provenance, attributes) in &staging {
            for (buffer, _) in [Some(positions), Some(normals), Some(provenance), attributes.as_ref()]
                .into_iter()
                .flatten()
            {
                buffer.unmap();
            }
        }
        device.check_device()?;
        Ok(sample_set(samples, self.parallel))
    }
}

/// Samples as flat host arrays, from
/// [`GpuResidentSurfaceSamples::download_compact_into`]. Index `i` of every
/// array is sample `i`; the values are bitwise equal to the CPU's
/// [`SurfaceSample::position`] and [`SurfaceSample::provenance`] (the
/// barycentric weights align with the source triangle's vertex row, and
/// `vertices`, `geometric_normal` and `material` follow from `triangles`).
/// Interpolated vertex attributes are not included; use
/// [`GpuResidentSurfaceSamples::download`] for them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuSampleArrays {
    pub positions: Vec<[f32; 3]>,
    /// Source triangle row of each sample.
    pub triangles: Vec<u32>,
    pub barycentric: Vec<[f64; 3]>,
    /// The CPU's `used_parallel_execution` for the same request.
    pub used_parallel_execution: bool,
}

impl GpuSampleArrays {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    fn clear(&mut self) {
        self.positions.clear();
        self.triangles.clear();
        self.barycentric.clear();
    }

    fn reserve(&mut self, count: usize) -> GpuSurfaceSamplingResult<()> {
        let unavailable = |collection: &'static str| SurfaceSamplingError::CapacityUnavailable {
            collection,
            count,
        };
        self.positions
            .try_reserve_exact(count)
            .map_err(|_| unavailable("sample positions"))?;
        self.triangles
            .try_reserve_exact(count)
            .map_err(|_| unavailable("sample triangles"))?;
        self.barycentric
            .try_reserve_exact(count)
            .map_err(|_| unavailable("sample barycentric weights"))?;
        Ok(())
    }

    /// Appends `len` samples from a ring slot holding `len` positions (3
    /// words each) followed by `len` provenance records (7 words each); a
    /// triangle out of range (a corrupt readback) is an error and appends
    /// nothing.
    fn append_words(
        &mut self,
        words: &[u32],
        len: usize,
        triangle_count: usize,
    ) -> GpuSurfaceSamplingResult<()> {
        let (positions, provenance) = words.split_at(len * POSITION_WORDS);
        let provenance = &provenance[..len * PROVENANCE_WORDS];
        let start = self.len();
        let positions_out = &mut self.positions.spare_capacity_mut()[..len];
        let triangles_out = &mut self.triangles.spare_capacity_mut()[..len];
        let barycentric_out = &mut self.barycentric.spare_capacity_mut()[..len];
        let fill = |positions_out: &mut [std::mem::MaybeUninit<[f32; 3]>],
                    triangles_out: &mut [std::mem::MaybeUninit<u32>],
                    barycentric_out: &mut [std::mem::MaybeUninit<[f64; 3]>],
                    positions: &[u32],
                    provenance: &[u32]|
         -> bool {
            let mut valid = true;
            for (slot, ((position, triangle), barycentric)) in positions_out
                .iter_mut()
                .zip(triangles_out.iter_mut())
                .zip(barycentric_out.iter_mut())
                .enumerate()
            {
                let at = slot * POSITION_WORDS;
                position.write(std::array::from_fn(|axis| f32::from_bits(positions[at + axis])));
                let record = &provenance[slot * PROVENANCE_WORDS..(slot + 1) * PROVENANCE_WORDS];
                valid &= (record[0] as usize) < triangle_count;
                triangle.write(record[0]);
                barycentric.write(std::array::from_fn(|corner| {
                    f64::from_bits(
                        u64::from(record[1 + 2 * corner]) | (u64::from(record[2 + 2 * corner]) << 32),
                    )
                }));
            }
            valid
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let valid = positions_out
            .par_chunks_mut(REBUILD_GRAIN)
            .zip(triangles_out.par_chunks_mut(REBUILD_GRAIN))
            .zip(barycentric_out.par_chunks_mut(REBUILD_GRAIN))
            .zip(positions.par_chunks(REBUILD_GRAIN * POSITION_WORDS))
            .zip(provenance.par_chunks(REBUILD_GRAIN * PROVENANCE_WORDS))
            .map(|((((positions_out, triangles_out), barycentric_out), positions), provenance)| {
                fill(positions_out, triangles_out, barycentric_out, positions, provenance)
            })
            .reduce(|| true, |left, right| left & right);
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let valid = fill(positions_out, triangles_out, barycentric_out, positions, provenance);
        if !valid {
            return Err(GpuMeshAssetError::Execution(
                "sample provenance names no source triangle".into(),
            )
            .into());
        }
        // SAFETY: `fill` wrote all `len` spare elements after `start` of
        // each array (every chunk ran to completion).
        unsafe {
            self.positions.set_len(start + len);
            self.triangles.set_len(start + len);
            self.barycentric.set_len(start + len);
        }
        Ok(())
    }
}

fn f32_words<const N: usize>(words: &[u32], start: usize) -> [f32; N] {
    std::array::from_fn(|index| f32::from_bits(words[start + index]))
}

struct PendingSlice {
    submission: wgpu::SubmissionIndex,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
    mapped: Arc<AtomicBool>,
    bytes: u64,
}

/// Rebuilds the samples of one slice's selection words into `destination`
/// (one element per selection) in parallel; a record index out of range (a
/// corrupt readback) is an error, not a panic.
#[cfg(not(target_arch = "wasm32"))]
fn rebuild_into(
    sampler: &PreparedSurfaceSampler,
    words: &[u32],
    with_positions: bool,
    destination: &mut [std::mem::MaybeUninit<SurfaceSample>],
) -> GpuSurfaceSamplingResult<()> {
    let record_count = sampler.replay_records().len();
    let len = destination.len();
    let (selections, positions) = words.split_at(words.len().min(len * SELECTION_WORDS));
    let position_words = if with_positions { len * POSITION_WORDS } else { 0 };
    if selections.len() != len * SELECTION_WORDS
        || positions.len() != position_words
        || selections
            .chunks_exact(SELECTION_WORDS)
            .any(|selection| selection[0] as usize >= record_count)
    {
        return Err(
            GpuMeshAssetError::Execution("sample selection names no sampler record".into()).into(),
        );
    }
    destination
        .par_chunks_mut(REBUILD_GRAIN)
        .zip(selections.par_chunks(REBUILD_GRAIN * SELECTION_WORDS))
        .enumerate()
        .for_each(|(block, (samples, selections))| {
            for (slot, (sample, selection)) in samples
                .iter_mut()
                .zip(selections.chunks_exact(SELECTION_WORDS))
                .enumerate()
            {
                let pair = |offset: usize| {
                    f64::from_bits(
                        u64::from(selection[offset]) | (u64::from(selection[offset + 1]) << 32),
                    )
                };
                let record = selection[0] as usize;
                sample.write(if with_positions {
                    let at = (block * REBUILD_GRAIN + slot) * POSITION_WORDS;
                    let position = std::array::from_fn(|axis| f32::from_bits(positions[at + axis]));
                    sampler.replay_sample_at(record, pair(1), pair(3), position)
                } else {
                    sampler.replay_sample(record, pair(1), pair(3))
                });
            }
        });
    Ok(())
}

/// Appends the samples of one chunk's selection words; a record index out
/// of range (a corrupt readback) is an error, not a panic.
#[cfg(target_arch = "wasm32")]
fn rebuild_from_selection(
    sampler: &PreparedSurfaceSampler,
    words: &[u32],
    samples: &mut Vec<SurfaceSample>,
) -> GpuSurfaceSamplingResult<()> {
    let record_count = sampler.replay_records().len();
    if words
        .chunks_exact(SELECTION_WORDS)
        .any(|selection| selection[0] as usize >= record_count)
    {
        return Err(
            GpuMeshAssetError::Execution("sample selection names no sampler record".into()).into(),
        );
    }
    let rebuild = |slot: usize| {
        let base = slot * SELECTION_WORDS;
        let pair = |offset: usize| {
            f64::from_bits(u64::from(words[offset]) | (u64::from(words[offset + 1]) << 32))
        };
        sampler.replay_sample(words[base] as usize, pair(base + 1), pair(base + 3))
    };
    let len = words.len() / SELECTION_WORDS;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if len >= REBUILD_GRAIN {
        samples.par_extend(
            (0..len)
                .into_par_iter()
                .with_min_len(REBUILD_GRAIN)
                .map(rebuild),
        );
        return Ok(());
    }
    samples.extend((0..len).map(rebuild));
    Ok(())
}

async fn finish_mapped(
    device: &GpuMeshDevice,
    submission: Option<wgpu::SubmissionIndex>,
    receivers: Vec<oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>>,
) -> GpuSurfaceSamplingResult<()> {
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled(submission).await?,
        // A repeated wait: poll until the new mapping is served.
        None => device.finish_all().await?,
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    for receiver in receivers {
        receiver
            .await
            .map_err(|_| GpuMeshAssetError::Execution("sampling map callback dropped".into()))?
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    }
    device.check_device()?;
    Ok(())
}

fn sample_set(samples: Vec<SurfaceSample>, parallel: bool) -> SurfaceSampleSet {
    let count = samples.len();
    SurfaceSampleSet {
        samples,
        requested_count: count,
        candidate_count: count,
        rejected_by_minimum_distance: 0,
        exact_count: true,
        guaranteed_minimum_distance: None,
        used_parallel_execution: parallel,
    }
}

fn empty_set(requested_count: usize) -> SurfaceSampleSet {
    SurfaceSampleSet {
        samples: Vec::new(),
        requested_count,
        candidate_count: 0,
        rejected_by_minimum_distance: 0,
        exact_count: true,
        guaranteed_minimum_distance: None,
        used_parallel_execution: false,
    }
}

fn try_samples(count: usize) -> GpuSurfaceSamplingResult<Vec<SurfaceSample>> {
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|_| SurfaceSamplingError::CapacityUnavailable {
            collection: "surface samples",
            count,
        })?;
    Ok(samples)
}

fn try_words(resource: &'static str, count: usize) -> GpuSurfaceSamplingResult<Vec<u32>> {
    let mut words = Vec::new();
    words
        .try_reserve_exact(count)
        .map_err(|_| GpuMeshAssetError::Allocation { resource })?;
    Ok(words)
}

fn word_offset(offset: usize) -> GpuSurfaceSamplingResult<u32> {
    u32::try_from(offset).map_err(|_| GpuMeshAssetError::IndexCapacity.into())
}

fn create_buffer(
    device: &GpuMeshDevice,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16).next_multiple_of(4),
        usage,
        mapped_at_creation: false,
    })
}

/// A buffer of `len` words packed by `fill`, uploaded while mapped at creation.
fn create_buffer_filled(
    device: &GpuMeshDevice,
    label: &'static str,
    len: usize,
    usage: wgpu::BufferUsages,
    fill: impl FnOnce(&mut [u32]),
) -> wgpu::Buffer {
    let buffer = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (len as u64 * 4).max(16),
        usage,
        mapped_at_creation: true,
    });
    if len != 0 {
        // Mapped memory is write-only (possibly write-combining): pack on
        // the host, then one sequential copy.
        let mut words = vec![0_u32; len];
        fill(&mut words);
        buffer
            .slice(..len as u64 * 4)
            .get_mapped_range_mut()
            .expect("mapped at creation")
            .copy_from_slice(bytemuck::cast_slice(&words));
    }
    buffer.unmap();
    buffer
}

/// Calls `write(index, row)` for every `width`-word row of `words`.
fn for_each_row(words: &mut [u32], width: usize, write: impl Fn(usize, &mut [u32]) + Sync) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if words.len() >= REBUILD_GRAIN * width {
        words
            .par_chunks_mut(width)
            .with_min_len(REBUILD_GRAIN)
            .enumerate()
            .for_each(|(index, row)| write(index, row));
        return;
    }
    for (index, row) in words.chunks_mut(width).enumerate() {
        write(index, row);
    }
}

fn create_buffer_init(
    device: &GpuMeshDevice,
    label: &'static str,
    words: &[u32],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let buffer = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (words.len() as u64 * 4).max(16),
        usage,
        mapped_at_creation: true,
    });
    if !words.is_empty() {
        buffer
            .slice(..words.len() as u64 * 4)
            .get_mapped_range_mut()
            .expect("mapped at creation")
            .copy_from_slice(bytemuck::cast_slice(words));
    }
    buffer.unmap();
    buffer
}
