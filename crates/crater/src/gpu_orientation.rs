//! GPU-resident consistent and positive orientation of a [`GpuMeshAsset`]
//! with exactly the result of [`crate::orient_mesh`]: the same per-face
//! flips, propagation regions (numbered in order of their lowest triangle)
//! and positive-volume decisions (`gpu_orientation.wgsl`).
//!
//! Regions and their flips come from a lock-free union-find with parity over
//! the asset's resident edge incidence. The positive-volume decision of each
//! region is certified on the GPU: f32 volume terms with rigorous error
//! bounds are summed as exact fixed-point integers and a region is flipped
//! only when the sign of the CPU's f64 volume is certain. Inputs the GPU
//! cannot decide exactly (non-orientable regions, near-zero volumes, nearly
//! degenerate triangles, coordinates outside zero or `[2^-60, 2^40)` in
//! magnitude) fall back to the CPU [`crate::orient_mesh`] on the asset's
//! captured mesh, whose result is uploaded into the same resident buffers.
//!
//! The resident output is the oriented triangle list (three tight `u32` per
//! triangle) and one `region << 1 | flipped` word per triangle. It stays on
//! the GPU until explicitly downloaded; [`GpuResidentOrientation::download_result`]
//! rebuilds the complete [`OrientationResult`], report included.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_channel::oneshot;
use thiserror::Error;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice, GpuMeshGenerations};
use crate::orientation::{OrientationTopology, finish_orientation, is_degenerate};
use crate::{
    FaceOrientationProvenance, Mesh, NonManifoldEdgePolicy, OrientationEdge, OrientationError,
    OrientationOptions, OrientationResult, orient_mesh,
};

/// Triangles per root-counting block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
/// Largest block count `scan_blocks` handles in one 256-thread workgroup.
const MAX_BLOCKS: usize = 1 << 22;
/// Status words: region count, fallback bits, non-manifold edges, flipped
/// triangles, largest term bound and padding.
const STATUS_WORDS: usize = 8;

#[derive(Debug, Error)]
pub enum GpuOrientationError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    /// The CPU contract's error, e.g. non-manifold edges under
    /// [`NonManifoldEdgePolicy::Reject`].
    #[error(transparent)]
    Orientation(#[from] OrientationError),
    #[error("GPU orientation asset differs from the prepared one: {0}")]
    AssetMismatch(&'static str),
    #[error("GPU orientation returned an invalid result: {0}")]
    InvalidResult(&'static str),
}

pub type GpuOrientationResult<T> = Result<T, GpuOrientationError>;

/// Completion summary of one resident orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuOrientationSummary {
    pub region_count: usize,
    pub flipped_triangle_count: usize,
    /// The GPU could not decide every region exactly; the resident result
    /// was computed by the CPU `orient_mesh` and uploaded.
    pub cpu_fallback: bool,
}

/// Downloaded oriented faces and their provenance, equal to
/// `orient_mesh(..).mesh.triangles()` and `report.provenance`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuOrientationOutput {
    pub triangles: Vec<[u32; 3]>,
    pub provenance: Vec<FaceOrientationProvenance>,
    pub summary: GpuOrientationSummary,
}

/// Entry point, its (binding, buffer) entries and workgroup counts.
type PassSpec<'a> = (&'a str, Vec<(u32, &'a wgpu::Buffer)>, (u32, u32));

struct Pass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// Reusable orientation buffers and passes for one asset and options.
pub struct GpuPreparedOrientation {
    device: GpuMeshDevice,
    options: OrientationOptions,
    /// The asset's mesh as prepared, for exact CPU fallback and reports.
    mesh: Mesh,
    generations: GpuMeshGenerations,
    out_triangles: wgpu::Buffer,
    provenance: wgpu::Buffer,
    flip_bits: wgpu::Buffer,
    status: wgpu::Buffer,
    status_readback: wgpu::Buffer,
    passes: Vec<Pass>,
    /// Region count of the last completed call (0 before the first). It
    /// depends on topology only, so it plans the emit copies of later calls.
    known_regions: Arc<AtomicUsize>,
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> Result<(u32, u32), GpuMeshAssetError> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "orientation dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

impl GpuMeshDevice {
    /// Prepares orientation of `asset` as it is now. The asset's CPU mirror
    /// is captured for exact fallback and reports: prepare again after
    /// updating the asset's positions or topology.
    pub fn prepare_orientation(
        &self,
        asset: &GpuMeshAsset,
        options: OrientationOptions,
    ) -> GpuOrientationResult<GpuPreparedOrientation> {
        self.check_device()?;
        let triangle_count = asset.triangle_count();
        if triangle_count == 0 {
            return Err(GpuMeshAssetError::EmptyTopology.into());
        }
        let blocks = triangle_count.div_ceil(BLOCK);
        if blocks > MAX_BLOCKS || triangle_count >= 1 << 31 {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let mesh = Mesh::new_with_attributes(
            asset.positions().to_vec(),
            asset.triangles().to_vec(),
            asset.attributes().clone(),
            asset.triangle_materials().map(<[u32]>::to_vec),
        )
        .map_err(|_| GpuOrientationError::AssetMismatch("asset is not a valid mesh"))?;
        let limits = self.raw_limits();
        let largest = triangle_count as u64 * 12;
        let binding_limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        if largest > binding_limit {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "orientation storage",
                required: largest,
                limit: binding_limit,
            }
            .into());
        }
        let device = self.raw_device();
        let storage = |label, size: u64, extra| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let words = triangle_count as u64 * 4;
        let none = wgpu::BufferUsages::empty();
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let parent = storage("BoolCompute orientation parents", words, none);
        let labels = storage("BoolCompute orientation labels", words, none);
        let flags = storage("BoolCompute orientation region flags", words, none);
        let terms = storage("BoolCompute orientation volume terms", words, none);
        let acc = storage("BoolCompute orientation volume sums", words * 3, none);
        let block_roots = storage(
            "BoolCompute orientation block roots",
            (blocks as u64 + 1) * 4,
            none,
        );
        let status = storage(
            "BoolCompute orientation status",
            STATUS_WORDS as u64 * 4,
            copy,
        );
        let out_triangles = storage("BoolCompute oriented triangles", words * 3, copy);
        let provenance = storage("BoolCompute orientation provenance", words, copy);
        let flip_bits = storage(
            "BoolCompute orientation flip bits",
            triangle_count.div_ceil(32) as u64 * 4,
            copy,
        );
        let status_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute orientation status readback"),
            size: STATUS_WORDS as u64 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU orientation shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_orientation.wgsl").into()),
        });
        let triangles = dispatch(limits, triangle_count.div_ceil(256))?;
        let edges = dispatch(limits, asset.incidence().edges().len().div_ceil(256))?;
        let block_dispatch = dispatch(limits, blocks)?;
        let (edge_buffer, incident_buffer) = (asset.edge_buffer(), asset.edge_incident_buffer());
        let (triangle_buffer, position_buffer) = (asset.triangle_buffer(), asset.position_buffer());
        let mut specs: Vec<PassSpec<'_>> = vec![
            (
                "init",
                vec![
                    (0, &parent),
                    (6, &flags),
                    (8, &acc),
                    (10, &status),
                    (13, &flip_bits),
                ],
                triangles,
            ),
            (
                "union_edges",
                vec![
                    (0, &parent),
                    (1, edge_buffer),
                    (2, incident_buffer),
                    (10, &status),
                ],
                edges,
            ),
            (
                "flatten",
                vec![
                    (0, &parent),
                    (3, triangle_buffer),
                    (4, position_buffer),
                    (5, &labels),
                    (6, &flags),
                    (7, &terms),
                    (10, &status),
                ],
                triangles,
            ),
            (
                "edge_flags",
                vec![
                    (1, edge_buffer),
                    (2, incident_buffer),
                    (5, &labels),
                    (6, &flags),
                    (10, &status),
                ],
                edges,
            ),
        ];
        if options.ensure_positive_volume {
            specs.push((
                "accumulate",
                vec![(5, &labels), (7, &terms), (8, &acc), (10, &status)],
                triangles,
            ));
        }
        specs.extend([
            (
                "count_roots",
                vec![(5, &labels), (9, &block_roots)],
                block_dispatch,
            ),
            ("scan_blocks", vec![(9, &block_roots), (10, &status)], (1, 1)),
            (
                "rank_roots",
                vec![
                    (0, &parent),
                    (5, &labels),
                    (6, &flags),
                    (8, &acc),
                    (9, &block_roots),
                    (10, &status),
                ],
                block_dispatch,
            ),
            (
                "finalize",
                vec![
                    (0, &parent),
                    (3, triangle_buffer),
                    (5, &labels),
                    (6, &flags),
                    (10, &status),
                    (11, &out_triangles),
                    (12, &provenance),
                    (13, &flip_bits),
                ],
                triangles,
            ),
        ]);
        let constants = [(
            "positive",
            if options.ensure_positive_volume { 1.0 } else { 0.0 },
        )];
        let passes = specs
            .into_iter()
            .map(|(entry_point, buffers, dispatch)| {
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute GPU orientation pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                });
                let entries: Vec<_> = buffers
                    .iter()
                    .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU orientation bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                Pass {
                    pipeline,
                    bind_group,
                    dispatch,
                }
            })
            .collect();
        Ok(GpuPreparedOrientation {
            device: self.clone(),
            options,
            mesh,
            generations: asset.generations(),
            out_triangles,
            provenance,
            flip_bits,
            status,
            status_readback,
            passes,
            known_regions: Arc::new(AtomicUsize::new(0)),
        })
    }
}

impl GpuPreparedOrientation {
    pub fn triangle_count(&self) -> usize {
        self.mesh.triangle_count()
    }

    /// The asset's mesh as captured by `prepare_orientation`.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Records the members' passes stage by stage in one compute pass (the
    /// members' buffers are disjoint), then each member's status copy.
    fn encode(members: &[&GpuPreparedOrientation], encoder: &mut wgpu::CommandEncoder) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU orientation"),
                timestamp_writes: None,
            });
            let stages = members.iter().map(|m| m.passes.len()).max().unwrap_or(0);
            for stage in 0..stages {
                for step in members.iter().filter_map(|m| m.passes.get(stage)) {
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, &step.bind_group, &[]);
                    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
                }
            }
        }
        for member in members {
            encoder.copy_buffer_to_buffer(
                &member.status,
                0,
                &member.status_readback,
                0,
                STATUS_WORDS as u64 * 4,
            );
        }
    }

    /// Orients every triangle into the resident buffers, in one submission.
    pub fn orient_resident(&mut self) -> GpuOrientationResult<GpuResidentOrientation<'_>> {
        self.device.check_device()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU orientation"),
                });
        Self::encode(&[&*self], &mut encoder);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentOrientation {
            batch: self,
            submission: Some(submission),
            summary: None,
        })
    }

    /// Several orientations (each its own asset) in ONE submission.
    pub fn orient_resident_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedOrientation>,
    ) -> GpuOrientationResult<Vec<GpuResidentOrientation<'a>>> {
        let members: Vec<_> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.device.clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|member| !member.device.same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU orientation group"),
                });
        let views: Vec<&GpuPreparedOrientation> = members.iter().map(|m| &**m).collect();
        Self::encode(&views, &mut encoder);
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(members
            .into_iter()
            .map(|batch| GpuResidentOrientation {
                batch,
                submission: Some(submission.clone()),
                summary: None,
            })
            .collect())
    }

    /// Uploads a CPU result (`orient_mesh` of the prepared mesh) into the
    /// same resident buffers, for a same-destination A/B.
    pub fn upload_cpu_orientation_resident(
        &mut self,
        result: &OrientationResult,
    ) -> GpuOrientationResult<GpuResidentOrientation<'_>> {
        self.device.check_device()?;
        self.write_cpu_result(result)?;
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.status,
            0,
            &self.status_readback,
            0,
            STATUS_WORDS as u64 * 4,
        );
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentOrientation {
            batch: self,
            submission: Some(submission),
            summary: None,
        })
    }

    /// Queues the resident layout of a CPU result.
    fn write_cpu_result(
        &self,
        result: &OrientationResult,
    ) -> GpuOrientationResult<GpuOrientationSummary> {
        let triangle_count = self.triangle_count();
        if result.mesh.triangle_count() != triangle_count
            || result.report.provenance.len() != triangle_count
        {
            return Err(GpuOrientationError::InvalidResult(
                "orientation upload does not match the triangle count",
            ));
        }
        let words: Vec<u32> = result
            .report
            .provenance
            .iter()
            .map(|face| (face.region << 1) | u32::from(face.flipped))
            .collect();
        let summary = GpuOrientationSummary {
            region_count: result.report.region_count,
            flipped_triangle_count: result.report.flipped_triangles.len(),
            cpu_fallback: true,
        };
        let queue = self.device.raw_queue();
        queue.write_buffer(
            &self.out_triangles,
            0,
            bytemuck::cast_slice(result.mesh.triangles()),
        );
        queue.write_buffer(&self.provenance, 0, bytemuck::cast_slice(&words));
        let mut bits = vec![0u32; triangle_count.div_ceil(32)];
        for &triangle in &result.report.flipped_triangles {
            bits[triangle as usize / 32] |= 1 << (triangle % 32);
        }
        queue.write_buffer(&self.flip_bits, 0, bytemuck::cast_slice(&bits));
        let status: [u32; STATUS_WORDS] = [
            summary.region_count as u32,
            0,
            result.report.blocked_non_manifold_edges.len() as u32,
            summary.flipped_triangle_count as u32,
            0,
            0,
            0,
            0,
        ];
        queue.write_buffer(&self.status, 0, bytemuck::cast_slice(&status));
        Ok(summary)
    }
}

impl GpuPreparedOrientation {
    /// Orients and emits to host memory in ONE submission: the compute
    /// passes, then copies of the status and the result words (the flip
    /// bitmask of a single-region result, else `region << 1 | flipped`
    /// words) into a staging buffer owned by the returned emit. The emit does
    /// not borrow `self`, so the next call can be submitted before this one
    /// is waited for (pipelined frames).
    pub fn orient_emit(&mut self) -> GpuOrientationResult<GpuOrientationEmit> {
        Self::orient_emit_group([self])
    }

    /// [`Self::orient_emit`] for several members in one submission and one
    /// staging buffer.
    pub fn orient_emit_group<'a>(
        members: impl IntoIterator<Item = &'a mut GpuPreparedOrientation>,
    ) -> GpuOrientationResult<GpuOrientationEmit> {
        let members: Vec<_> = members.into_iter().collect();
        let Some(first) = members.first() else {
            return Err(GpuOrientationError::InvalidResult("empty emit group"));
        };
        let device = first.device.clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|member| !member.device.same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
        }
        // Region counts are topological; before the first completed call
        // both the bitmask and the words are copied.
        let mut plans = Vec::with_capacity(members.len());
        let mut total = 0u64;
        for member in &members {
            let n = member.triangle_count() as u64;
            let known = member.known_regions.load(Ordering::Relaxed);
            let status_offset = total;
            total += STATUS_WORDS as u64 * 4;
            let bits_offset = (known <= 1).then_some(total);
            if known <= 1 {
                total += n.div_ceil(32) * 4;
            }
            let words_offset = (known != 1).then_some(total);
            if known != 1 {
                total += n * 4;
            }
            plans.push((status_offset, bits_offset, words_offset));
        }
        let staging = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute orientation emit staging"),
            size: total,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU orientation emit"),
                });
        let views: Vec<&GpuPreparedOrientation> = members.iter().map(|m| &**m).collect();
        Self::encode(&views, &mut encoder);
        for (member, &(status_offset, bits_offset, words_offset)) in views.iter().zip(&plans) {
            let n = member.triangle_count() as u64;
            encoder.copy_buffer_to_buffer(
                &member.status,
                0,
                &staging,
                status_offset,
                STATUS_WORDS as u64 * 4,
            );
            if let Some(offset) = bits_offset {
                encoder.copy_buffer_to_buffer(
                    &member.flip_bits,
                    0,
                    &staging,
                    offset,
                    n.div_ceil(32) * 4,
                );
            }
            if let Some(offset) = words_offset {
                encoder.copy_buffer_to_buffer(&member.provenance, 0, &staging, offset, n * 4);
            }
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(GpuOrientationEmit {
            device,
            staging,
            total,
            submission: Some(submission),
            members: views
                .iter()
                .zip(plans)
                .map(|(member, plan)| EmitMember {
                    mesh: member.mesh.clone(),
                    options: member.options,
                    known_regions: member.known_regions.clone(),
                    plan,
                })
                .collect(),
        })
    }
}

struct EmitMember {
    mesh: Mesh,
    options: OrientationOptions,
    known_regions: Arc<AtomicUsize>,
    /// Staging offsets of the status, flip bitmask and words.
    plan: (u64, Option<u64>, Option<u64>),
}

/// A submitted orientation whose results are on their way to host memory.
/// It owns its staging buffer; [`Self::wait`] maps it and expands the
/// oriented faces and provenance (equal to `orient_mesh`). Inputs the GPU
/// cannot decide exactly are answered by `orient_mesh` on the captured mesh;
/// the emit then leaves the resident buffers as the GPU wrote them (use
/// `orient_resident` for an exact resident result).
pub struct GpuOrientationEmit {
    device: GpuMeshDevice,
    staging: wgpu::Buffer,
    total: u64,
    submission: Option<wgpu::SubmissionIndex>,
    members: Vec<EmitMember>,
}

impl GpuOrientationEmit {
    pub async fn wait(mut self) -> GpuOrientationResult<Vec<GpuOrientationOutput>> {
        let raw = read(&self.device, &self.staging, self.total, self.submission.take()).await?;
        let raw: &[u32] = bytemuck::cast_slice(&raw);
        let finish = |member: &EmitMember| -> GpuOrientationResult<GpuOrientationOutput> {
            let n = member.mesh.triangle_count();
            let (status_offset, bits_offset, words_offset) = member.plan;
            let at = |offset: u64| (offset / 4) as usize;
            let status = &raw[at(status_offset)..at(status_offset) + STATUS_WORDS];
            let reject = member.options.non_manifold_edges == NonManifoldEdgePolicy::Reject;
            if status[1] != 0 || (reject && status[2] != 0) {
                let result = orient_mesh(&member.mesh, member.options)?;
                member
                    .known_regions
                    .store(result.report.region_count, Ordering::Relaxed);
                return Ok(GpuOrientationOutput {
                    summary: GpuOrientationSummary {
                        region_count: result.report.region_count,
                        flipped_triangle_count: result.report.flipped_triangles.len(),
                        cpu_fallback: true,
                    },
                    triangles: result.mesh.triangles().to_vec(),
                    provenance: result.report.provenance,
                });
            }
            let summary = GpuOrientationSummary {
                region_count: status[0] as usize,
                flipped_triangle_count: status[3] as usize,
                cpu_fallback: false,
            };
            if summary.region_count == 0
                || summary.region_count > n
                || summary.flipped_triangle_count > n
            {
                return Err(GpuOrientationError::InvalidResult("status out of range"));
            }
            member
                .known_regions
                .store(summary.region_count, Ordering::Relaxed);
            let words: Vec<u32> = match (summary.region_count == 1, bits_offset, words_offset) {
                (true, Some(offset), _) => {
                    let bits = &raw[at(offset)..at(offset) + n.div_ceil(32)];
                    (0..n).map(|t| (bits[t / 32] >> (t % 32)) & 1).collect()
                }
                (false, _, Some(offset)) => raw[at(offset)..at(offset) + n].to_vec(),
                _ => {
                    return Err(GpuOrientationError::InvalidResult(
                        "emit copy plan does not match the region count",
                    ));
                }
            };
            let regions = summary.region_count as u32;
            if words.iter().any(|&word| word >> 1 >= regions) {
                return Err(GpuOrientationError::InvalidResult("region out of range"));
            }
            let (triangles, provenance) = expand(member.mesh.triangles(), &words);
            Ok(GpuOrientationOutput {
                triangles,
                provenance,
                summary,
            })
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            use rayon::prelude::*;
            self.members.par_iter().map(finish).collect()
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        self.members.iter().map(finish).collect()
    }
}

/// Resident oriented triangles ([`Self::triangles_buffer`]) and provenance
/// ([`Self::provenance_buffer`]) once complete.
pub struct GpuResidentOrientation<'a> {
    batch: &'a mut GpuPreparedOrientation,
    submission: Option<wgpu::SubmissionIndex>,
    summary: Option<GpuOrientationSummary>,
}

impl GpuResidentOrientation<'_> {
    /// Oriented triangles, three tight `u32` per source triangle.
    pub fn triangles_buffer(&self) -> &wgpu::Buffer {
        &self.batch.out_triangles
    }

    /// `region << 1 | flipped` per source triangle.
    pub fn provenance_buffer(&self) -> &wgpu::Buffer {
        &self.batch.provenance
    }

    /// Waits for the status fence (32 bytes). If the GPU could not decide
    /// every region exactly, runs the CPU `orient_mesh` and uploads its
    /// result into the resident buffers first.
    pub async fn wait_retain(&mut self) -> GpuOrientationResult<GpuOrientationSummary> {
        if let Some(summary) = self.summary {
            return Ok(summary);
        }
        let batch = &*self.batch;
        let bytes = read(
            &batch.device,
            &batch.status_readback,
            STATUS_WORDS as u64 * 4,
            self.submission.take(),
        )
        .await?;
        let status: &[u32] = bytemuck::cast_slice(&bytes);
        let reject = batch.options.non_manifold_edges == NonManifoldEdgePolicy::Reject;
        let summary = if status[1] != 0 || (reject && status[2] != 0) {
            // The CPU contract decides: an error under `Reject`, otherwise
            // the exact result for the regions the GPU could not certify.
            let result = orient_mesh(&batch.mesh, batch.options)?;
            batch.write_cpu_result(&result)?
        } else {
            let region_count = status[0] as usize;
            let flipped = status[3] as usize;
            if region_count == 0
                || region_count > batch.triangle_count()
                || flipped > batch.triangle_count()
            {
                return Err(GpuOrientationError::InvalidResult("status out of range"));
            }
            GpuOrientationSummary {
                region_count,
                flipped_triangle_count: flipped,
                cpu_fallback: false,
            }
        };
        batch
            .known_regions
            .store(summary.region_count, Ordering::Relaxed);
        self.summary = Some(summary);
        Ok(summary)
    }

    /// Provenance words; a single-region result moves only its flip bits.
    async fn download_provenance(&mut self) -> GpuOrientationResult<(Vec<u32>, GpuOrientationSummary)> {
        let mut words = Self::download_words(std::slice::from_mut(self)).await?;
        Ok(words.pop().expect("one member"))
    }

    /// The members' result words in ONE copy submission and one mapping:
    /// the flip bitmask of single-region results (1 bit per face), the
    /// `region << 1 | flipped` words otherwise.
    async fn download_words(
        members: &mut [GpuResidentOrientation<'_>],
    ) -> GpuOrientationResult<Vec<(Vec<u32>, GpuOrientationSummary)>> {
        let mut summaries = Vec::with_capacity(members.len());
        for member in members.iter_mut() {
            summaries.push(member.wait_retain().await?);
        }
        let Some(first) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.batch.device.clone();
        if let Some(index) = members
            .iter()
            .position(|member| !member.batch.device.same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
        }
        let mut layout = Vec::with_capacity(members.len());
        let mut total = 0u64;
        for (member, summary) in members.iter().zip(&summaries) {
            let n = member.batch.triangle_count();
            let compact = summary.region_count == 1;
            let bytes = if compact { n.div_ceil(32) as u64 * 4 } else { n as u64 * 4 };
            layout.push((total, bytes, compact));
            total += bytes;
        }
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute orientation result readback"),
            size: total,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        for (member, &(offset, bytes, compact)) in members.iter().zip(&layout) {
            let source = if compact {
                &member.batch.flip_bits
            } else {
                &member.batch.provenance
            };
            encoder.copy_buffer_to_buffer(source, 0, &readback, offset, bytes);
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        let raw = read(&device, &readback, total, Some(submission)).await?;
        let raw: &[u32] = bytemuck::cast_slice(&raw);
        Ok(members
            .iter()
            .zip(layout)
            .zip(summaries)
            .map(|((member, (offset, bytes, compact)), summary)| {
                let words = &raw[(offset / 4) as usize..((offset + bytes) / 4) as usize];
                let n = member.batch.triangle_count();
                let words = if compact {
                    (0..n).map(|t| (words[t / 32] >> (t % 32)) & 1).collect()
                } else {
                    words.to_vec()
                };
                (words, summary)
            })
            .collect())
    }

    /// [`Self::download`] of several resident results (e.g. one
    /// `orient_resident_group`) with one copy submission and one mapping.
    pub async fn download_group(
        mut members: Vec<GpuResidentOrientation<'_>>,
    ) -> GpuOrientationResult<Vec<GpuOrientationOutput>> {
        let words = Self::download_words(&mut members).await?;
        let sources: Vec<&[[u32; 3]]> = members
            .iter()
            .map(|member| member.batch.mesh.triangles())
            .collect();
        let finish = |(source, (words, summary)): (&&[[u32; 3]], &(Vec<u32>, GpuOrientationSummary))| {
            let regions = summary.region_count as u32;
            if words.iter().any(|&word| word >> 1 >= regions) {
                return Err(GpuOrientationError::InvalidResult("region out of range"));
            }
            let (triangles, provenance) = expand(source, words);
            Ok(GpuOrientationOutput {
                triangles,
                provenance,
                summary: *summary,
            })
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            use rayon::prelude::*;
            sources.par_iter().zip(words.par_iter()).map(finish).collect()
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        sources.iter().zip(words.iter()).map(finish).collect()
    }

    /// Downloads the resident oriented triangle buffer itself (12 bytes per
    /// triangle; [`Self::download`] moves a third of that).
    pub async fn download_triangles(mut self) -> GpuOrientationResult<Vec<[u32; 3]>> {
        self.wait_retain().await?;
        let device = &self.batch.device;
        let bytes = self.batch.triangle_count() as u64 * 12;
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute oriented triangle readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.batch.out_triangles, 0, &readback, 0, bytes);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let words = read(device, &readback, bytes, Some(submission)).await?;
        Ok(bytemuck::cast_slice(&words).to_vec())
    }

    /// Downloads the result words (the 1-bit flip mask of a single-region
    /// result, else 4 bytes per face) and expands the oriented faces from the
    /// source faces and their flips, which is exactly the resident triangle
    /// buffer, and the provenance.
    pub async fn download(self) -> GpuOrientationResult<GpuOrientationOutput> {
        let mut outputs = Self::download_group(vec![self]).await?;
        Ok(outputs.pop().expect("one member"))
    }

    /// Downloads the result and rebuilds the complete [`OrientationResult`]
    /// of `orient_mesh`, report included, using `asset`'s edge incidence.
    /// `asset` must be the asset this orientation was prepared from.
    pub async fn download_result(
        mut self,
        asset: &GpuMeshAsset,
    ) -> GpuOrientationResult<OrientationResult> {
        let mesh = self.batch.mesh.clone();
        if asset.generations() != self.batch.generations
            || asset.triangles() != mesh.triangles()
        {
            return Err(GpuOrientationError::AssetMismatch(
                "asset changed since prepare_orientation",
            ));
        }
        let options = self.batch.options;
        let (words, summary) = self.download_provenance().await?;
        if summary.cpu_fallback {
            // The resident result is the CPU's; non-orientable regions'
            // conflicts depend on its traversal, so its report is rebuilt
            // the same way.
            let result = orient_mesh(&mesh, options)?;
            if result
                .report
                .provenance
                .iter()
                .zip(&words)
                .any(|(face, &word)| (face.region << 1 | u32::from(face.flipped)) != word)
            {
                return Err(GpuOrientationError::InvalidResult(
                    "resident fallback differs from the CPU",
                ));
            }
            return Ok(result);
        }
        let topology = topology_from_gpu(&mesh, asset, &words, summary.region_count)?;
        let expected_flips: Vec<bool> = words.iter().map(|&word| word & 1 == 1).collect();
        let result = finish_orientation(&mesh, options, topology);
        if result
            .report
            .provenance
            .iter()
            .zip(&expected_flips)
            .any(|(face, &flipped)| face.flipped != flipped)
        {
            return Err(GpuOrientationError::InvalidResult(
                "positive-orientation decision differs from the CPU",
            ));
        }
        Ok(result)
    }
}

/// Below this many triangles the owned expansion stays on one thread.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_EXPAND_THRESHOLD: usize = 1 << 16;

fn oriented(&[a, b, c]: &[u32; 3], word: u32) -> [u32; 3] {
    if word & 1 == 1 { [a, c, b] } else { [a, b, c] }
}

fn face(index: usize, word: u32) -> FaceOrientationProvenance {
    FaceOrientationProvenance {
        source_triangle: index as u32,
        region: word >> 1,
        flipped: word & 1 == 1,
    }
}

/// Oriented faces and provenance from the source faces and result words.
fn expand(source: &[[u32; 3]], words: &[u32]) -> (Vec<[u32; 3]>, Vec<FaceOrientationProvenance>) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if source.len() >= PARALLEL_EXPAND_THRESHOLD {
        use rayon::prelude::*;
        return rayon::join(
            || {
                source
                    .par_iter()
                    .zip(words)
                    .map(|(triangle, &word)| oriented(triangle, word))
                    .collect()
            },
            || {
                words
                    .par_iter()
                    .enumerate()
                    .map(|(index, &word)| face(index, word))
                    .collect()
            },
        );
    }
    (
        source
            .iter()
            .zip(words)
            .map(|(triangle, &word)| oriented(triangle, word))
            .collect(),
        words.iter().enumerate().map(|(index, &word)| face(index, word)).collect(),
    )
}

/// The CPU topology of `orient_mesh` from GPU regions and final flips: the
/// consistent flips are the final ones relative to each region's first
/// triangle (whose consistent flip is false), and the edge classes come from
/// the asset's exact incidence, ordered like the CPU's sorted edge events.
fn topology_from_gpu(
    mesh: &Mesh,
    asset: &GpuMeshAsset,
    words: &[u32],
    region_count: usize,
) -> GpuOrientationResult<OrientationTopology> {
    let triangle_count = mesh.triangle_count();
    let mut region_triangles: Vec<Vec<u32>> = vec![Vec::new(); region_count];
    let mut triangle_regions = Vec::with_capacity(triangle_count);
    for (triangle, &word) in words.iter().enumerate() {
        let region = (word >> 1) as usize;
        let Some(members) = region_triangles.get_mut(region) else {
            return Err(GpuOrientationError::InvalidResult("region out of range"));
        };
        if members.is_empty() && region != 0 && region_triangles[region - 1].is_empty() {
            return Err(GpuOrientationError::InvalidResult(
                "regions are not ordered by their first triangle",
            ));
        }
        region_triangles[region].push(triangle as u32);
        triangle_regions.push(region as u32);
    }
    if region_triangles.iter().any(Vec::is_empty) {
        return Err(GpuOrientationError::InvalidResult("empty region"));
    }
    let flips = words
        .iter()
        .zip(&triangle_regions)
        .map(|(&word, &region)| {
            let first = region_triangles[region as usize][0] as usize;
            (word ^ words[first]) & 1 == 1
        })
        .collect();
    let incidence = asset.incidence();
    let incidents = incidence.edge_incidents();
    let mut boundary_edges = Vec::new();
    let mut non_manifold_edges = Vec::new();
    let mut degenerate_edges = Vec::new();
    for edge in incidence.edges() {
        let start = edge.incident_offset as usize;
        let uses = &incidents[start..start + edge.incident_count as usize];
        let describe = || OrientationEdge {
            vertices: edge.vertices,
            incident_triangles: uses.iter().map(|incident| incident.triangle).collect(),
        };
        if edge.vertices[0] == edge.vertices[1]
            || (uses.len() == 2 && uses[0].triangle == uses[1].triangle)
        {
            degenerate_edges.push(describe());
        } else if uses.len() == 1 {
            boundary_edges.push(describe());
        } else if uses.len() > 2 {
            non_manifold_edges.push(describe());
        }
    }
    let degenerate_triangles = mesh
        .triangles()
        .iter()
        .enumerate()
        .filter(|&(_, &triangle)| is_degenerate(mesh, triangle))
        .map(|(index, _)| index as u32)
        .collect();
    Ok(OrientationTopology {
        boundary_edges,
        non_manifold_edges,
        degenerate_edges,
        degenerate_triangles,
        conflicts: Vec::new(),
        flips,
        triangle_regions,
        region_triangles,
    })
}

async fn read(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuOrientationResult<Vec<u8>> {
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    // Without a submission (a retry after a failed wait) still poll, so
    // the new mapping callback fires.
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
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("orientation map callback dropped".into()))?;
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()).into());
    }
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?
        .to_vec();
    buffer.unmap();
    device.check_device()?;
    Ok(bytes)
}
