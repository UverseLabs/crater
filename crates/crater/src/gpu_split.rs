//! Prepared GPU plane splitting of a [`GpuMeshAsset`] with exactly the
//! [`crate::split_mesh_by_plane`] result.
//!
//! The GPU classifies every vertex as certainly positive, certainly negative
//! or uncertain against the plane with the certified f32 thresholds of
//! [`crate::gpu_slice`]. A triangle whose three vertices are certainly on one
//! side and whose f32 cross product proves a nonzero f64 area is "passive":
//! the CPU split would emit it unchanged on that side. Every other triangle
//! is "active". For passive triangles the GPU also computes each side's
//! first-occurrence vertex numbering (the CPU split's vertex order restricted
//! to passive triangles) and, for every active triangle, how many passive
//! first occurrences precede it on each side (`gpu_split_plane.wgsl`).
//!
//! The classification stays resident. [`GpuResidentPlaneSplit::download`]
//! reads back the per-vertex ranks (4 bytes per source vertex), the block
//! counts and the active list, clips only the active triangles exactly in
//! f64 on the CPU (the same code as [`crate::split_mesh_by_plane`]), merges
//! their vertices into the passive numbering and writes both side meshes,
//! their attributes, materials and provenance in parallel; the contour is
//! [`crate::slice_plane`]'s result from the same active triangles.
mod meshes;
pub use meshes::{GpuOwnedPlaneSplit, GpuPlaneSplitOutput, GpuPreparedSplitMeshes, GpuSplitContourBuffers, GpuSplitMeshPair, GpuSplitSideBuffers};

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_channel::oneshot;
use thiserror::Error;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::gpu_slice::certified_thresholds;
use crate::slice::{SplitClassification, SplitSource, split_from_classification};
use crate::{Mesh, PlaneSplit, PlaneSplitOptions, SliceError, SlicePlane, split_mesh_by_plane};

/// Triangles per counting block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
/// Smallest active-list prefix read back with the ranks.
const MIN_PREFIX: usize = 1024;
/// Coordinates up to this magnitude keep every f32 cross product finite.
const MAX_CERTIFIED_MAGNITUDE: f32 = 1.152_921_5e18; // 2^60
/// Plane offsets up to this magnitude keep every f64 vertex distance finite.
const MAX_CERTIFIED_OFFSET: f64 = 1.0e300;
/// u32 words per active entry: triangle, negative and positive firsts before.
const ACTIVE_WORDS: usize = 3;

/// Failure of a GPU plane split.
#[derive(Debug, Error)]
pub enum GpuSplitError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error(transparent)]
    Slice(#[from] SliceError),
    #[error("the asset's buffers are not the ones this splitter was prepared for")]
    ForeignAsset,
}

/// Entry point, its (binding, buffer) entries and workgroup counts.
type PassSpec<'a> = (&'a str, Vec<(u32, &'a wgpu::Buffer)>, (u32, u32));

struct Pass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// Reusable plane-split buffers and passes for one asset.
pub struct GpuPreparedPlaneSplitter {
    device: GpuMeshDevice,
    positions: wgpu::Buffer,
    triangles: wgpu::Buffer,
    vertex_count: usize,
    triangle_count: usize,
    triangle_classes: wgpu::Buffer,
    block_counts: wgpu::Buffer,
    first_slots: wgpu::Buffer,
    active: wgpu::Buffer,
    vertex_ranks: wgpu::Buffer,
    params: wgpu::Buffer,
    counts_readback: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Active entries that fit in `readback` after the counts and ranks.
    prefix: usize,
    passes: Vec<Pass>,
}

/// Counts of one GPU plane split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuPlaneSplitCounts {
    /// Triangles clipped exactly on the CPU at download (ascending in
    /// [`GpuResidentPlaneSplit::active_triangle_buffer`]).
    pub active_triangles: u32,
    /// Triangles emitted unchanged on the negative side.
    pub negative_triangles: u32,
    /// Triangles emitted unchanged on the positive side.
    pub positive_triangles: u32,
    /// Distinct vertices of the negative passive triangles.
    pub negative_vertices: u32,
    /// Distinct vertices of the positive passive triangles.
    pub positive_vertices: u32,
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> GpuMeshAssetResult<(u32, u32)> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "plane split dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

fn readback_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

impl GpuMeshDevice {
    /// Prepares plane splitting over `asset`'s topology; positions may
    /// change between splits.
    pub fn prepare_plane_splitter(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuMeshAssetResult<GpuPreparedPlaneSplitter> {
        self.check_device()?;
        let vertex_count = asset.vertex_count();
        let triangle_count = asset.triangle_count();
        if triangle_count == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        let blocks = triangle_count.div_ceil(BLOCK);
        let limits = self.raw_limits();
        let device = self.raw_device();
        let max_binding = limits.max_storage_buffer_binding_size;
        for (resource, bytes) in [
            ("plane split vertex ranks", vertex_count as u64 * 4),
            ("plane split triangle classes", triangle_count as u64 * 4),
            (
                "plane split active triangles",
                (triangle_count * ACTIVE_WORDS) as u64 * 4,
            ),
            ("plane split block counts", (blocks as u64 + 1) * 16),
        ] {
            if bytes > max_binding {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: bytes,
                    limit: max_binding,
                });
            }
        }
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let vertices = vertex_count.max(1) as u64 * 4;
        let vertex_states = buffer(
            "BoolCompute plane split vertex states",
            vertices,
            wgpu::BufferUsages::STORAGE,
        );
        let first_slots = buffer(
            "BoolCompute plane split first slots",
            vertices,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let vertex_ranks = buffer(
            "BoolCompute resident plane split vertex ranks",
            vertices,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let triangle_classes = buffer(
            "BoolCompute resident plane split triangle classes",
            triangle_count as u64 * 4,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let block_counts = buffer(
            "BoolCompute plane split block counts",
            (blocks as u64 + 1) * 16,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let active = buffer(
            "BoolCompute resident plane split active triangles",
            (triangle_count * ACTIVE_WORDS) as u64 * 4,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let params = buffer(
            "BoolCompute plane split parameters",
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let prefix = ((8.0 * (triangle_count as f64).sqrt()) as usize)
            .next_power_of_two()
            .max(MIN_PREFIX)
            .min(triangle_count);
        let counts_readback = readback_buffer(device, "BoolCompute plane split counts", 16);
        let readback = readback_buffer(
            device,
            "BoolCompute plane split readback",
            data_size(blocks, vertex_count, prefix),
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU plane split shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_split_plane.wgsl").into()),
        });
        let vertex_dispatch = dispatch(limits, vertex_count.max(1).div_ceil(256))?;
        let triangle_dispatch = dispatch(limits, triangle_count.div_ceil(256))?;
        let block_dispatch = dispatch(limits, blocks)?;
        let specs: [PassSpec<'_>; 5] = [
            (
                "classify_vertices",
                vec![
                    (0, asset.position_buffer()),
                    (2, &vertex_states),
                    (7, &vertex_ranks),
                    (8, &params),
                ],
                vertex_dispatch,
            ),
            (
                "classify_triangles",
                vec![
                    (0, asset.position_buffer()),
                    (1, asset.triangle_buffer()),
                    (2, &vertex_states),
                    (3, &triangle_classes),
                    (5, &first_slots),
                ],
                triangle_dispatch,
            ),
            (
                "count_blocks",
                vec![
                    (1, asset.triangle_buffer()),
                    (3, &triangle_classes),
                    (4, &block_counts),
                    (5, &first_slots),
                ],
                block_dispatch,
            ),
            ("scan_blocks", vec![(4, &block_counts)], (1, 1)),
            (
                "scatter",
                vec![
                    (1, asset.triangle_buffer()),
                    (3, &triangle_classes),
                    (4, &block_counts),
                    (5, &first_slots),
                    (6, &active),
                    (7, &vertex_ranks),
                ],
                block_dispatch,
            ),
        ];
        let passes = specs
            .into_iter()
            .map(|(entry_point, buffers, dispatch)| {
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute GPU plane split pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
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
                    label: Some("BoolCompute GPU plane split bind group"),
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
        Ok(GpuPreparedPlaneSplitter {
            device: self.clone(),
            positions: asset.position_buffer().clone(),
            triangles: asset.triangle_buffer().clone(),
            vertex_count,
            triangle_count,
            triangle_classes,
            block_counts,
            first_slots,
            active,
            vertex_ranks,
            params,
            counts_readback,
            readback,
            prefix,
            passes,
        })
    }
}

/// Bytes of the download: block counts, vertex ranks, active prefix.
fn data_size(blocks: usize, vertex_count: usize, prefix: usize) -> u64 {
    (blocks as u64 + 1) * 16 + vertex_count as u64 * 4 + (prefix * ACTIVE_WORDS) as u64 * 4
}

impl GpuPreparedPlaneSplitter {
    fn blocks(&self) -> usize {
        self.triangle_count.div_ceil(BLOCK)
    }

    /// Classifies `asset` against `plane` and leaves the vertex ranks and
    /// the active list resident, in one submission. `asset` must be the
    /// asset this splitter was prepared for.
    pub fn split_resident<'a>(
        &'a mut self,
        asset: &'a GpuMeshAsset,
        plane: SlicePlane,
        options: PlaneSplitOptions,
    ) -> Result<GpuResidentPlaneSplit<'a>, GpuSplitError> {
        self.device.check_device()?;
        crate::slice::validate_slice_options(options.slice)?;
        if asset.position_buffer() != &self.positions
            || asset.triangle_buffer() != &self.triangles
            || asset.triangle_count() != self.triangle_count
            || asset.vertex_count() != self.vertex_count
        {
            return Err(GpuSplitError::ForeignAsset);
        }
        let magnitude = asset.maximum_position_magnitude();
        let thresholds = (magnitude <= MAX_CERTIFIED_MAGNITUDE
            && plane.offset().abs() <= MAX_CERTIFIED_OFFSET)
            .then(|| certified_thresholds(plane, options.slice.tolerance, magnitude))
            .flatten();
        let Some((normal, positive, negative)) = thresholds else {
            return Ok(GpuResidentPlaneSplit {
                splitter: self,
                asset,
                plane,
                options,
                submission: None,
                state: State::CpuOnly,
            });
        };
        let queue = self.device.raw_queue();
        let params = [normal[0], normal[1], normal[2], positive, negative, 0.0, 0.0, 0.0];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU plane split"),
                });
        encoder.clear_buffer(&self.first_slots, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU plane split"),
                timestamp_writes: None,
            });
            for step in &self.passes {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
        }
        let totals = self.block_counts.size() - 16;
        encoder.copy_buffer_to_buffer(&self.block_counts, totals, &self.counts_readback, 0, 16);
        let submission = queue.submit([encoder.finish()]);
        Ok(GpuResidentPlaneSplit {
            splitter: self,
            asset,
            plane,
            options,
            submission: Some(submission),
            state: State::Pending,
        })
    }
}

enum State {
    /// Too large to certify; the CPU splits everything.
    CpuOnly,
    Pending,
    Ready(GpuPlaneSplitCounts),
}

/// A resident plane split: the per-vertex passive ranks
/// ([`Self::vertex_rank_buffer`]), the ascending active triangles and the
/// triangle classes stay on the GPU; [`Self::download`] returns the exact
/// [`PlaneSplit`].
pub struct GpuResidentPlaneSplit<'a> {
    splitter: &'a mut GpuPreparedPlaneSplitter,
    asset: &'a GpuMeshAsset,
    plane: SlicePlane,
    options: PlaneSplitOptions,
    submission: Option<wgpu::SubmissionIndex>,
    state: State,
}

/// A mapped download waiting for its CPU finish.
struct Finalization<'a> {
    asset: &'a GpuMeshAsset,
    plane: SlicePlane,
    options: PlaneSplitOptions,
    kind: FinalizationKind,
}

enum FinalizationKind {
    CpuOnly,
    Mapped {
        buffer: wgpu::Buffer,
        view: wgpu::BufferView,
        blocks: usize,
        vertex_count: usize,
        /// Active entries beyond the mapped prefix.
        extra_active: Vec<u32>,
        active_count: usize,
    },
}

impl<'a> GpuResidentPlaneSplit<'a> {
    /// Per source vertex: the passive rank on its side, bit 31 set on the
    /// negative side, `u32::MAX` when no passive triangle uses it.
    pub fn vertex_rank_buffer(&self) -> &wgpu::Buffer {
        &self.splitter.vertex_ranks
    }

    /// Ascending active triangles, three `u32` each: the triangle index and
    /// the negative and positive passive first occurrences before it.
    pub fn active_triangle_buffer(&self) -> &wgpu::Buffer {
        &self.splitter.active
    }

    /// Per triangle: 0 passive positive, 1 passive negative, 2 active.
    pub fn triangle_class_buffer(&self) -> &wgpu::Buffer {
        &self.splitter.triangle_classes
    }

    /// True when the asset's coordinates or the plane offset are too large
    /// for the certified f32 filter, so [`Self::download`] splits on the CPU.
    pub fn is_cpu_only(&self) -> bool {
        matches!(self.state, State::CpuOnly)
    }

    /// Waits for the split and reads its counts (16 bytes).
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<GpuPlaneSplitCounts> {
        match self.state {
            State::Ready(counts) => return Ok(counts),
            State::CpuOnly => {
                return Ok(GpuPlaneSplitCounts {
                    active_triangles: self.splitter.triangle_count as u32,
                    ..Default::default()
                });
            }
            State::Pending => {}
        }
        let splitter = &*self.splitter;
        let view = map(
            &splitter.device,
            &splitter.counts_readback,
            16,
            self.submission.take(),
        )
        .await?;
        let words: [u32; 4] = bytemuck::cast_slice(&view[..16])
            .try_into()
            .expect("16 bytes");
        drop(view);
        splitter.counts_readback.unmap();
        let counts = validated_counts(words, splitter.triangle_count, splitter.vertex_count)?;
        self.state = State::Ready(counts);
        Ok(counts)
    }

    /// The exact [`crate::split_mesh_by_plane`] result.
    pub async fn download(self) -> Result<PlaneSplit, GpuSplitError> {
        self.into_finalization().await?.finish()
    }

    /// Downloads several resident splits (for example one per asset of a
    /// group): every readback is submitted first, then each is waited in
    /// order and the exact CPU finishes run in parallel.
    pub async fn download_all(
        splits: Vec<GpuResidentPlaneSplit<'_>>,
    ) -> Result<Vec<PlaneSplit>, GpuSplitError> {
        let mut submitted = Vec::with_capacity(splits.len());
        for mut split in splits {
            let submission = split.submit_download();
            submitted.push((split, submission));
        }
        let mut finalizations = Vec::with_capacity(submitted.len());
        for (split, submission) in submitted {
            finalizations.push(split.finalization_after(submission).await?);
        }
        // Every member finishes before an error is returned: `finish` unmaps
        // the readback that the splitter's next call copies into.
        // Mapped views are not `Send` on the web, where finishes run in turn.
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            finalizations
                .into_par_iter()
                .map(Finalization::finish)
                .collect::<Vec<_>>()
                .into_iter()
                .collect()
        }
        #[cfg(target_arch = "wasm32")]
        finalizations
            .into_iter()
            .map(Finalization::finish)
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    }

    async fn into_finalization(mut self) -> Result<Finalization<'a>, GpuSplitError> {
        let submission = self.submit_download();
        self.finalization_after(submission).await
    }

    /// Copies the block counts, vertex ranks and an active prefix into the
    /// readback buffer (nothing for a CPU-only split).
    fn submit_download(&mut self) -> Option<wgpu::SubmissionIndex> {
        if self.is_cpu_only() {
            return None;
        }
        let splitter = &*self.splitter;
        let mut encoder = splitter
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        let counts_bytes = splitter.block_counts.size();
        let rank_bytes = splitter.vertex_count as u64 * 4;
        encoder.copy_buffer_to_buffer(&splitter.block_counts, 0, &splitter.readback, 0, counts_bytes);
        if rank_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &splitter.vertex_ranks,
                0,
                &splitter.readback,
                counts_bytes,
                rank_bytes,
            );
        }
        encoder.copy_buffer_to_buffer(
            &splitter.active,
            0,
            &splitter.readback,
            counts_bytes + rank_bytes,
            (splitter.prefix * ACTIVE_WORDS) as u64 * 4,
        );
        Some(splitter.device.raw_queue().submit([encoder.finish()]))
    }

    async fn finalization_after(
        mut self,
        submission: Option<wgpu::SubmissionIndex>,
    ) -> Result<Finalization<'a>, GpuSplitError> {
        let (asset, plane, options) = (self.asset, self.plane, self.options);
        if self.is_cpu_only() {
            return Ok(Finalization {
                asset,
                plane,
                options,
                kind: FinalizationKind::CpuOnly,
            });
        }
        // The download copy follows the split in queue order, so its map
        // also covers the split; the counts come from the same bytes.
        self.submission = None;
        let splitter = &mut *self.splitter;
        let blocks = splitter.blocks();
        let vertex_count = splitter.vertex_count;
        let size = data_size(blocks, vertex_count, splitter.prefix);
        let view = map(&splitter.device, &splitter.readback, size, submission).await?;
        let totals_offset = blocks * 16;
        let words: [u32; 4] = bytemuck::cast_slice(&view[totals_offset..totals_offset + 16])
            .try_into()
            .expect("16 bytes");
        let counts = validated_counts(words, splitter.triangle_count, vertex_count)?;
        self.state = State::Ready(counts);
        let active_count = counts.active_triangles as usize;
        let mut extra_active = Vec::new();
        if active_count > splitter.prefix {
            let start = (splitter.prefix * ACTIVE_WORDS) as u64 * 4;
            let bytes = ((active_count - splitter.prefix) * ACTIVE_WORDS) as u64 * 4;
            let device = &splitter.device;
            let extra = readback_buffer(
                device.raw_device(),
                "BoolCompute plane split active readback",
                bytes,
            );
            let mut encoder = device.raw_device().create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&splitter.active, start, &extra, 0, bytes);
            let submission = device.raw_queue().submit([encoder.finish()]);
            let extra_view = map(device, &extra, bytes, Some(submission)).await?;
            extra_active = bytemuck::cast_slice(&extra_view[..]).to_vec();
            drop(extra_view);
            extra.unmap();
        }
        let buffer = splitter.readback.clone();
        // Size the next readback for about twice this many active triangles.
        let wanted = active_count
            .saturating_mul(2)
            .next_power_of_two()
            .max(MIN_PREFIX)
            .min(splitter.triangle_count);
        if wanted > splitter.prefix || wanted * 8 < splitter.prefix {
            splitter.prefix = wanted;
            splitter.readback = readback_buffer(
                splitter.device.raw_device(),
                "BoolCompute plane split readback",
                data_size(blocks, vertex_count, wanted),
            );
        }
        Ok(Finalization {
            asset,
            plane,
            options,
            kind: FinalizationKind::Mapped {
                buffer,
                view,
                blocks,
                vertex_count,
                extra_active,
                active_count,
            },
        })
    }
}

fn validated_counts(
    words: [u32; 4],
    triangle_count: usize,
    vertex_count: usize,
) -> GpuMeshAssetResult<GpuPlaneSplitCounts> {
    let [active, negative, negative_vertices, positive_vertices] = words;
    let total = triangle_count as u64;
    if u64::from(active) + u64::from(negative) > total
        || u64::from(negative_vertices) + u64::from(positive_vertices) > vertex_count as u64
    {
        return Err(GpuMeshAssetError::Execution(
            "plane split counts exceed the mesh size".into(),
        ));
    }
    Ok(GpuPlaneSplitCounts {
        active_triangles: active,
        negative_triangles: negative,
        positive_triangles: triangle_count as u32 - active - negative,
        negative_vertices,
        positive_vertices,
    })
}

impl Finalization<'_> {
    fn finish(self) -> Result<PlaneSplit, GpuSplitError> {
        let asset = self.asset;
        let FinalizationKind::Mapped {
            buffer,
            view,
            blocks,
            vertex_count,
            extra_active,
            active_count,
        } = self.kind
        else {
            let mesh = Mesh::new_with_attributes(
                asset.positions().to_vec(),
                asset.triangles().to_vec(),
                asset.attributes().clone(),
                asset.triangle_materials().map(<[u32]>::to_vec),
            )
            .map_err(SliceError::from)?;
            return Ok(split_mesh_by_plane(&mesh, self.plane, self.options)?);
        };
        let result = {
            let bytes: &[u8] = &view;
            let counts_end = (blocks + 1) * 16;
            let ranks_end = counts_end + vertex_count * 4;
            let block_counts: &[[u32; 4]] = bytemuck::cast_slice(&bytes[..counts_end]);
            let vertex_ranks: &[u32] = bytemuck::cast_slice(&bytes[counts_end..ranks_end]);
            let mapped_active = active_count.min(
                (bytes.len() - ranks_end) / (ACTIVE_WORDS * 4),
            );
            let mapped: &[u32] = bytemuck::cast_slice(
                &bytes[ranks_end..ranks_end + mapped_active * ACTIVE_WORDS * 4],
            );
            let joined;
            let active_words = if extra_active.is_empty() {
                mapped
            } else {
                joined = [mapped, &extra_active].concat();
                &joined[..]
            };
            let active: &[[u32; 3]] = bytemuck::cast_slice(active_words);
            validate_classification(asset, block_counts, active)?;
            split_from_classification(
                SplitSource {
                    vertices: asset.positions(),
                    triangles: asset.triangles(),
                    attributes: asset.attributes(),
                    triangle_materials: asset.triangle_materials(),
                },
                self.plane,
                self.options,
                &SplitClassification {
                    vertex_ranks,
                    block_counts,
                    active,
                },
            )
        };
        drop(view);
        buffer.unmap();
        Ok(result?)
    }
}

/// Rejects corrupt GPU output before the CPU finish indexes with it.
fn validate_classification(
    asset: &GpuMeshAsset,
    block_counts: &[[u32; 4]],
    active: &[[u32; 3]],
) -> GpuMeshAssetResult<()> {
    let triangle_count = asset.triangle_count();
    let mut previous = None;
    for entry in active {
        if entry[0] as usize >= triangle_count || previous.is_some_and(|last| last >= entry[0]) {
            return Err(GpuMeshAssetError::Execution(
                "plane split active triangles are not ascending".into(),
            ));
        }
        previous = Some(entry[0]);
    }
    let totals = block_counts[block_counts.len() - 1];
    if totals[0] as usize != active.len() {
        return Err(GpuMeshAssetError::Execution(
            "plane split active count mismatch".into(),
        ));
    }
    Ok(())
}

async fn map(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuMeshAssetResult<wgpu::BufferView> {
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    let ready = Arc::new(AtomicBool::new(false));
    let signal = ready.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        signal.store(true, Ordering::Release);
        let _ = sender.send(result);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&buffer);
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled_until(submission, || ready.load(Ordering::Acquire)).await?,
        // A repeated wait: poll until the new mapping is served.
        None => device.finish_all().await?,
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (submission, &ready);
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("plane split map callback dropped".into()))?;
    pending.settled();
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let view = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    device.check_device()?;
    Ok(view)
}
