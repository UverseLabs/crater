//! Prepared GPU plane slicing of a [`GpuMeshAsset`] with exactly the
//! [`crate::slice_plane`] result.
//!
//! The GPU estimates every vertex's signed distance in f32 and compares it
//! with thresholds that include rigorous bounds on the f32 estimate's error
//! and on the CPU's own f64 rounding, so a vertex is classified as certainly
//! positive, certainly negative, or uncertain (the bounds assume correctly
//! rounded f32 `*` and `+`, as WGSL, Vulkan and D3D12 require, flushing of
//! subnormals allowed). A triangle whose three
//! vertices are certainly on the same side only adds to that side's
//! diagnostic counter in [`crate::slice_plane`]; every other triangle is
//! "active". The active triangle indices are compacted on the GPU in
//! ascending order (the CPU's processing order) and stay resident
//! (`gpu_slice_plane.wgsl`).
//!
//! When every active triangle is a certain crossing (the usual case away
//! from vertices on the plane), the GPU also builds the contour topology
//! (`gpu_slice_topology.wgsl`): the unique edge hits numbered in key order,
//! the segments in `slice_plane`'s order and, per point, the edge direction
//! of its first occurrence. The download then only evaluates each point's
//! f64 position and links the polylines on the CPU. Otherwise the download
//! reads the active triangles back and classifies them exactly in f64 on
//! the CPU. Both produce the same points, segments, polylines, junctions,
//! tangents, coplanar and on-contour records and diagnostics as
//! [`crate::slice_plane`].
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_channel::oneshot;
use thiserror::Error;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::slice::LinkScratch;
use crate::{SliceError, SliceOptions, SlicePlane, SliceResult};

mod complete;
pub use complete::GpuClosedPlaneContour;
mod stream;
pub use stream::GpuPlaneSliceStream;


/// Triangles per counting block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
/// Smallest active-list prefix read back with the counts.
const MIN_PREFIX: usize = 1024;
/// Coordinates above this magnitude could overflow the f32 estimate; such
/// assets are sliced entirely on the CPU.
const MAX_CERTIFIED_MAGNITUDE: f32 = 1.0e37;
/// Bytes of the readback header: active count, negative count, topology
/// flags, topology point count.
const HEADER: u64 = 16;
/// Default [`GpuPreparedPlaneSlicer::set_topology_min_active`].
const TOPOLOGY_MIN_ACTIVE: usize = 1024;
/// Smallest and largest occurrence capacity of the GPU topology (two
/// occurrences per active triangle).
const MIN_TOPOLOGY_CAPACITY: usize = 1024;
const MAX_TOPOLOGY_CAPACITY: usize = 1 << 22;
/// Slices that use the CPU classification after a topology fallback before
/// the GPU topology is tried again.
const TOPOLOGY_COOLDOWN: u32 = 8;
/// Bytes per point record (a, b | forward << 31) and per segment record
/// (first point, second point, source triangle).
const POINT_RECORD: u64 = 8;
const SEGMENT_RECORD: u64 = 12;

/// Failure of a GPU plane slice.
#[derive(Debug, Error)]
pub enum GpuSliceError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error(transparent)]
    Slice(#[from] SliceError),
    #[error("the asset's buffers are not the ones this slicer was prepared for")]
    ForeignAsset,
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

fn build_pass(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    resources: Vec<(u32, wgpu::BindingResource<'_>)>,
    dispatch: (u32, u32),
) -> Pass {
    let entries: Vec<_> = resources
        .into_iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("BoolCompute GPU plane slice bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    Pass {
        pipeline: pipeline.clone(),
        bind_group,
        dispatch,
    }
}

fn compute_pipeline(
    device: &crate::gpu_kept::KeptDevice,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("BoolCompute GPU plane slice pipeline"),
        layout: None,
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// Entry points of `gpu_slice_plane.wgsl`: the classification passes in
/// order, then the block-bounds passes.
const PLANE_ENTRY_POINTS: [&str; 5] = [
    "classify_vertices",
    "classify_triangles",
    "scatter",
    "vertex_bounds",
    "triangle_bounds",
];
/// Vertices per bounds block (the classification workgroup size).
const VERTEX_BLOCK: usize = 256;

/// Entry points of `gpu_slice_topology.wgsl`.
const TOPOLOGY_ENTRY_POINTS: [&str; 4] = [
    "sort_local",
    "sort_merge_runs",
    "topo_points",
    "topo_segments",
];
/// Sorted runs merged at once by `sort_merge_runs` (`FAN_IN`).
const MERGE_FAN_IN: usize = 16;

/// GPU contour topology buffers and passes for one occurrence capacity.
struct Topology {
    /// Occurrences (two per active triangle); a power of two.
    capacity: usize,
    /// Flags, point count, active count, unused.
    atomics: wgpu::Buffer,
    point_records: wgpu::Buffer,
    segment_records: wgpu::Buffer,
    passes: Vec<Pass>,
    /// Points and segments that fit in `readback` after the header.
    prefix: usize,
    readback: wgpu::Buffer,
}

/// Topology readback entries for about `expected` points and segments:
/// records are 20 bytes each, so the margin is small (a larger slice reads
/// the rest in a second readback).
fn topology_prefix(expected: usize) -> usize {
    (expected + expected / 8 + 256).next_multiple_of(256)
}

fn topology_readback(device: &wgpu::Device, prefix: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute plane slice topology readback"),
        size: HEADER + prefix as u64 * (POINT_RECORD + SEGMENT_RECORD),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

/// Reusable plane-slice buffers and passes for one asset.
pub struct GpuPreparedPlaneSlicer {
    device: GpuMeshDevice,
    positions: wgpu::Buffer,
    triangles: wgpu::Buffer,
    triangle_count: usize,
    vertex_count: usize,
    vertex_states: wgpu::Buffer,
    block_counts: wgpu::Buffer,
    negative_count: wgpu::Buffer,
    active: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Active indices that fit in `readback` after the header.
    prefix: usize,
    passes: Vec<Pass>,
    /// Rebuild the vertex and triangle block boxes.
    bounds_passes: Vec<Pass>,
    /// (positions generation, magnitude bits) the block boxes hold, if any.
    bounds_key: Option<(u64, u32)>,
    /// Key of the previous slice: boxes are rebuilt for a key that a
    /// previous slice already used, so positions updated before every
    /// slice never pay for them.
    last_key: Option<(u64, u32)>,
    block_cull: bool,
    topology: Option<Topology>,
    topology_min_active: usize,
    /// Active triangles of the previous GPU slice (an estimate before).
    expected_active: usize,
    /// Whether axis-aligned planes use their exact thresholds.
    axis_exact: bool,
    /// Slices left before the GPU topology is tried again.
    topology_cooldown: u32,
    stats: GpuPlaneSliceStats,
    /// Slices submitted so far: the resident buffers hold the slice with
    /// this serial.
    submissions: u64,
    /// Polyline linking arrays reused by the host emits.
    link_scratch: LinkScratch,
    /// Readback slots of [`GpuPlaneSliceStream`]s.
    slots: stream::SlotRing,
    /// Whether single GPU → CPU calls split their emit with the helper
    /// thread (woken while the GPU runs).
    emit_helper: bool,
    /// The helper was armed for the emit in progress.
    helper_armed: bool,
    /// Host numbering arrays of [`Self::classify_active`].
    active_scratch: crate::slice::ActiveSliceScratch,
}

/// One submitted slice.
struct Submitted {
    submission: wgpu::SubmissionIndex,
    topology: bool,
    /// Entries staged after the readback header (points and segments of
    /// the GPU topology, or active triangle indices) and the staged bytes.
    prefix: usize,
    bytes: u64,
    /// The stream slot the readback was staged into (instead of the
    /// slicer's own readback).
    slot: Option<wgpu::Buffer>,
    /// The slicer's submission count with this slice.
    serial: u64,
}

/// What a staged readback gave.
enum Emit {
    /// The whole result was written.
    Done,
    /// The active triangles are to be classified exactly on the CPU: the
    /// GPU topology was not usable, or more triangles are active than the
    /// staged prefix holds.
    Active(GpuPlaneSliceCounts),
    /// The GPU topology is complete but larger than the staged prefix.
    Records {
        counts: GpuPlaneSliceCounts,
        points: usize,
    },
}

/// Triangle counts of one GPU plane slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuPlaneSliceCounts {
    /// Triangles classified exactly on the CPU at download (ascending in
    /// [`GpuResidentPlaneSlice::active_triangle_buffer`]).
    pub active_triangles: u32,
    /// Triangles with three certainly negative vertices.
    pub negative_triangles: u32,
    /// Triangles with three certainly positive vertices.
    pub positive_triangles: u32,
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> GpuMeshAssetResult<(u32, u32)> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "plane slice dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

fn readback_buffer(device: &wgpu::Device, prefix: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute plane slice readback"),
        size: HEADER + prefix as u64 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

impl GpuMeshDevice {
    /// Prepares plane slicing over `asset`'s topology; positions may change
    /// between slices. Natively this blocks the thread until the GPU has run
    /// every pass once; [`Self::prepare_plane_slicer_async`] does not.
    pub fn prepare_plane_slicer(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuMeshAssetResult<GpuPreparedPlaneSlicer> {
        let (slicer, submission) = self.start_plane_slicer(asset)?;
        #[cfg(not(target_arch = "wasm32"))]
        self.finish_polled_blocking(submission)?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        self.check_device()?;
        Ok(slicer)
    }

    /// [`Self::prepare_plane_slicer`] that gives its thread back while the
    /// GPU works.
    pub async fn prepare_plane_slicer_async(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuMeshAssetResult<GpuPreparedPlaneSlicer> {
        let (slicer, submission) = self.start_plane_slicer(asset)?;
        self.finish_submitted(submission).await?;
        Ok(slicer)
    }

    fn start_plane_slicer(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuMeshAssetResult<(GpuPreparedPlaneSlicer, wgpu::SubmissionIndex)> {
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
            ("plane slice vertex states", vertex_count as u64 * 4),
            ("plane slice triangle flags", triangle_count as u64 * 4),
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
        let vertex_states = buffer(
            "BoolCompute plane slice vertex states",
            vertex_count.max(1) as u64 * 4,
            wgpu::BufferUsages::STORAGE,
        );
        let flags = buffer(
            "BoolCompute plane slice triangle flags",
            triangle_count as u64 * 4,
            wgpu::BufferUsages::STORAGE,
        );
        let block_counts = buffer(
            "BoolCompute plane slice block counts",
            (blocks as u64 + 1) * 4,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let negative_count = buffer(
            "BoolCompute plane slice negative count",
            4,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let vertex_blocks = vertex_count.max(1).div_ceil(VERTEX_BLOCK);
        let vertex_boxes = buffer(
            "BoolCompute plane slice vertex block boxes",
            vertex_blocks as u64 * 32,
            wgpu::BufferUsages::STORAGE,
        );
        let triangle_boxes = buffer(
            "BoolCompute plane slice triangle block boxes",
            blocks as u64 * 32,
            wgpu::BufferUsages::STORAGE,
        );
        let active = buffer(
            "BoolCompute resident plane slice active triangles",
            triangle_count as u64 * 4,
            wgpu::BufferUsages::STORAGE | copy,
        );
        // vec3 normal, two f32 thresholds, the corner mask, the cull flag
        // and the magnitude: a 32-byte uniform struct.
        let params = buffer(
            "BoolCompute plane slice parameters",
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        // A plane through a closed surface crosses on the order of
        // sqrt(triangles) of them; size the first readback for 8 sqrt(T) so
        // a typical first slice needs no second readback.
        let prefix = ((8.0 * (triangle_count as f64).sqrt()) as usize)
            .next_power_of_two()
            .max(MIN_PREFIX)
            .min(triangle_count);
        let readback = readback_buffer(device, prefix);
        let pipelines = self.slice_pipelines(0, |device| {
            let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute GPU plane slice shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/gpu_slice_plane.wgsl").into(),
                ),
            });
            PLANE_ENTRY_POINTS
                .iter()
                .map(|entry_point| compute_pipeline(device, &shader, entry_point))
                .collect()
        });
        let vertices = dispatch(limits, vertex_count.max(1).div_ceil(256))?;
        let block_dispatch = dispatch(limits, blocks)?;
        let specs: [(Vec<(u32, &wgpu::Buffer)>, (u32, u32)); 5] = [
            (
                vec![
                    (0, asset.position_buffer()),
                    (2, &vertex_states),
                    (7, &params),
                    (8, &vertex_boxes),
                ],
                vertices,
            ),
            (
                vec![
                    (1, asset.triangle_buffer()),
                    (2, &vertex_states),
                    (3, &flags),
                    (4, &block_counts),
                    (6, &negative_count),
                    (7, &params),
                    (9, &triangle_boxes),
                ],
                block_dispatch,
            ),
            (
                vec![(3, &flags), (4, &block_counts), (5, &active)],
                block_dispatch,
            ),
            (
                vec![
                    (0, asset.position_buffer()),
                    (2, &vertex_states),
                    (7, &params),
                    (8, &vertex_boxes),
                    (9, &triangle_boxes),
                ],
                vertices,
            ),
            (
                vec![
                    (0, asset.position_buffer()),
                    (1, asset.triangle_buffer()),
                    (7, &params),
                    (8, &vertex_boxes),
                    (9, &triangle_boxes),
                ],
                block_dispatch,
            ),
        ];
        let mut passes: Vec<Pass> = specs
            .into_iter()
            .zip(pipelines)
            .map(|((buffers, dispatch), pipeline)| {
                let resources = buffers
                    .into_iter()
                    .map(|(binding, buffer)| (binding, buffer.as_entire_binding()))
                    .collect();
                build_pass(device, pipeline, resources, dispatch)
            })
            .collect();
        let bounds_passes = passes.split_off(3);
        let mut slicer = GpuPreparedPlaneSlicer {
            device: self.clone(),
            positions: asset.position_buffer().clone(),
            triangles: asset.triangle_buffer().clone(),
            triangle_count,
            vertex_count,
            vertex_states,
            block_counts,
            negative_count,
            active,
            params,
            readback,
            prefix,
            passes,
            bounds_passes,
            bounds_key: None,
            last_key: None,
            block_cull: true,
            topology: None,
            topology_min_active: TOPOLOGY_MIN_ACTIVE,
            expected_active: (4.0 * (triangle_count as f64).sqrt()) as usize,
            axis_exact: true,
            topology_cooldown: 0,
            stats: GpuPlaneSliceStats::default(),
            submissions: 0,
            link_scratch: LinkScratch::default(),
            slots: stream::SlotRing::default(),
            emit_helper: true,
            helper_armed: false,
            active_scratch: Default::default(),
        };
        let submission = slicer.warm_up(asset);
        Ok((slicer, submission))
    }
}

/// f32 thresholds `(positive, negative)` such that an f32 estimate
/// `fl(a·p)` with `a = normal as f32` strictly above `positive` proves the
/// CPU's f64 `dot(normal, p) + offset > tolerance`, and strictly below
/// `negative` proves `< -tolerance`, for every |p_i| <= `magnitude`.
pub(crate) fn certified_thresholds(
    plane: SlicePlane,
    tolerance: f64,
    magnitude: f32,
) -> Option<([f32; 3], f32, f32)> {
    if magnitude.is_nan() || magnitude > MAX_CERTIFIED_MAGNITUDE {
        return None;
    }
    let normal = plane.normal();
    let offset = plane.offset();
    let magnitude = f64::from(magnitude);
    let a = normal.map(|component| component as f32);
    let l1 = normal.iter().map(|component| component.abs()).sum::<f64>();
    let u32_unit = f64::from(f32::EPSILON) * 0.5;
    let u64_unit = f64::EPSILON * 0.5;
    // f32: normal rounding (u per term) plus any three-term evaluation
    // order or contraction (gamma_3 < 3.01u), with subnormal flushing
    // covered by the absolute term; taken with a factor 1.5 margin.
    let f32_error = 6.0 * u32_unit * l1 * magnitude + (magnitude + 1.0) * 2f64.powi(-110);
    // f64: three products, two sums and the offset addition (gamma_4).
    let f64_error = 8.0 * u64_unit * (l1 * magnitude + offset.abs()) + 2f64.powi(-1000);
    let slack = |value: f64| value.abs() * 2f64.powi(-48) + (tolerance + offset.abs()) * 2f64.powi(-48);
    let high = tolerance - offset + f32_error + f64_error;
    let high = high + slack(high);
    let low = -tolerance - offset - f32_error - f64_error;
    let low = low - slack(low);
    if !high.is_finite() || !low.is_finite() {
        return None;
    }
    let mut positive = high as f32;
    if f64::from(positive) < high {
        positive = positive.next_up();
    }
    let mut negative = low as f32;
    if f64::from(negative) > low {
        negative = negative.next_down();
    }
    // The estimate is finite and below f32::MAX in magnitude, so a clamped
    // threshold still never certifies a vertex it should not.
    Some((
        a,
        positive.clamp(-f32::MAX, f32::MAX),
        negative.clamp(-f32::MAX, f32::MAX),
    ))
}

/// The slicer's thresholds: [`axis_thresholds`] for an axis-aligned plane,
/// else [`certified_thresholds`]. `None`: the coordinates cannot be
/// certified.
fn slice_thresholds(
    plane: SlicePlane,
    tolerance: f64,
    magnitude: f32,
    axis_exact: bool,
) -> Option<([f32; 3], f32, f32)> {
    if magnitude.is_nan() || magnitude > MAX_CERTIFIED_MAGNITUDE {
        return None;
    }
    axis_exact
        .then(|| axis_thresholds(plane, tolerance))
        .flatten()
        .or_else(|| certified_thresholds(plane, tolerance, magnitude))
}

/// [`certified_thresholds`] of a plane whose normal is exactly plus or minus
/// a coordinate axis: thresholds that classify every vertex exactly as the
/// CPU does, so only vertices the CPU itself puts on the plane (within the
/// tolerance) stay uncertain.
///
/// With `a = normal as f32 = (0, 0, +-1)` (any axis), every product of the
/// f32 estimate `a.x p.x + a.y p.y + a.z p.z` is exact (a zero or plus or
/// minus a coordinate) and so is every sum (a value plus zeros), in any
/// evaluation order and with or without contraction: the estimate is
/// exactly `e = +-p_axis`. The CPU's f64 `dot(normal, p)` is the same value
/// for the same reason, so its distance is `fl(e + offset)`, a monotone
/// function of `e`. `positive` is therefore the largest f32 `e` whose CPU
/// distance is not above the tolerance and `negative` the smallest whose
/// CPU distance is not below minus the tolerance: "estimate > positive" and
/// "estimate < negative" are then exactly the CPU's positive and negative
/// classes for every finite f32 estimate (a box corner's estimate is a
/// coordinate bound, so block culling stays monotone). A device that
/// flushes subnormals may read a subnormal coordinate, or a subnormal
/// threshold, as zero; each threshold is required to be zero or beyond
/// 2^-100 in magnitude. A flushed coordinate then compares like zero,
/// which either is on the same side of the threshold as the coordinate
/// (thresholds beyond 2^-100) or leaves the vertex uncertain (a zero
/// threshold: strict comparisons with zero fail). `None` (the general
/// bounds apply) for any other normal or thresholds.
fn axis_thresholds(plane: SlicePlane, tolerance: f64) -> Option<([f32; 3], f32, f32)> {
    let normal = plane.normal();
    let offset = plane.offset();
    let axis = normal.iter().filter(|component| **component != 0.0).count() == 1
        && normal
            .iter()
            .all(|component| *component == 0.0 || component.abs() == 1.0);
    if !axis || !offset.is_finite() || !tolerance.is_finite() {
        return None;
    }
    let a = normal.map(|component| component as f32);
    let above = |estimate: f32| f64::from(estimate) + offset > tolerance;
    let below = |estimate: f32| f64::from(estimate) + offset < -tolerance;
    // The boundary is within an ulp or two of the rounded f64 threshold;
    // anything else leaves the plane to the general bounds.
    const STEPS: usize = 8;
    let mut positive = (tolerance - offset) as f32;
    let mut negative = (-tolerance - offset) as f32;
    for _ in 0..STEPS {
        if positive.is_finite() && !above(positive.next_up()) {
            positive = positive.next_up();
        }
        if negative.is_finite() && !below(negative.next_down()) {
            negative = negative.next_down();
        }
    }
    for _ in 0..STEPS {
        if positive.is_finite() && above(positive) {
            positive = positive.next_down();
        }
        if negative.is_finite() && below(negative) {
            negative = negative.next_up();
        }
    }
    let settled =
        |value: f32| value.is_finite() && (value == 0.0 || value.abs() >= 2f32.powi(-100));
    let exact = settled(positive)
        && settled(negative)
        && !above(positive)
        && above(positive.next_up())
        && !below(negative)
        && below(negative.next_down());
    exact.then_some((a, positive, negative))
}

/// How a slicer's slices were completed (diagnostics; counts since the
/// slicer was prepared).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuPlaneSliceStats {
    /// Host results built from the GPU contour topology.
    pub topology: u64,
    /// Host results classified on the CPU from the active triangles with
    /// no GPU topology attempted (few active triangles, or a cooldown).
    pub classified: u64,
    /// GPU topologies that were not usable and fell back to the CPU
    /// classification of the active triangles.
    pub topology_fallbacks: u64,
    /// The fallbacks' reasons, combined: 1 an uncertain or repeated vertex,
    /// 2 topology capacity, 4 more than 64 occurrences of one edge.
    pub fallback_flags: u32,
    /// Slices whose staged readback did not hold the whole result
    /// (completed by a second readback or by slicing again).
    pub incomplete_readbacks: u64,
    /// Stream slices that were sliced again on their own.
    pub resliced: u64,
}

impl GpuPreparedPlaneSlicer {
    /// How this slicer's slices were completed so far.
    pub fn stats(&self) -> GpuPlaneSliceStats {
        self.stats
    }

    /// Expected active triangles from which the GPU also builds the contour
    /// topology (default 1024; 0 always, `usize::MAX` never). Below it the
    /// CPU's classification of the few active triangles is cheaper than the
    /// extra GPU passes.
    pub fn set_topology_min_active(&mut self, active_triangles: usize) {
        self.topology_min_active = active_triangles;
    }

    /// Submits every pass once on a plane that leaves no triangle active, so
    /// the first real slice does not pay first-use costs (pipeline
    /// compilation, buffer initialization and residency) and the topology
    /// pipelines exist when the first slice is expected to use them.
    fn warm_up(&mut self, asset: &GpuMeshAsset) -> wgpu::SubmissionIndex {
        let topology = self.expected_active >= self.topology_min_active
            && self.vertex_count < 1 << 31
            && self.ensure_topology(2 * self.expected_active).is_ok();
        // A zero normal with a negative "certainly positive" threshold:
        // every vertex is certainly positive, nothing is active. No culling,
        // so every pass touches its buffers; the block boxes are built
        // first for the asset's current positions.
        let magnitude = asset.maximum_position_magnitude();
        let bounds = self.bounds_key_for(asset);
        let mut params = [0_u32; 8];
        params[3] = (-1.0_f32).to_bits();
        params[4] = (-2.0_f32).to_bits();
        params[7] = magnitude.to_bits();
        self.device
            .raw_queue()
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.negative_count, 0, None);
        if let Some(key) = bounds {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in &self.bounds_passes {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
            self.bounds_key = Some(key);
            self.last_key = Some(key);
        }
        if let (Some(state), true) = (&self.topology, topology) {
            encoder.clear_buffer(&state.atomics, 0, None);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let topology_steps = self
                .topology
                .iter()
                .filter(|_| topology)
                .flat_map(|state| &state.passes);
            for step in self.passes.iter().chain(topology_steps) {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
        }
        self.device.raw_queue().submit([encoder.finish()])
    }

    /// Trace probe: wall time of one submission that repeats the
    /// classification passes (and, with `topology`, the topology passes)
    /// `repeats` times for `plane`, with the current culling state. The
    /// difference of two repeat counts is the per-slice GPU time.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn probe_pass_time(
        &mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
        topology: bool,
        repeats: usize,
    ) -> Result<std::time::Duration, GpuSliceError> {
        // A normal slice first: builds the boxes and topology buffers.
        let mut slice = self.slice_resident(asset, plane, options)?;
        pollster::block_on(slice.wait_retain())?;
        drop(slice);
        let cull = self.block_cull && self.bounds_key.is_some();
        let magnitude = asset.maximum_position_magnitude();
        let (normal, positive, negative) =
            slice_thresholds(plane, options.tolerance, magnitude, self.axis_exact)
                .ok_or(GpuSliceError::ForeignAsset)?;
        let upper = plane
            .normal()
            .iter()
            .enumerate()
            .filter(|(_, component)| **component > 0.0)
            .fold(0_u32, |mask, (axis, _)| mask | 1 << axis);
        let params = [
            normal[0].to_bits(),
            normal[1].to_bits(),
            normal[2].to_bits(),
            positive.to_bits(),
            negative.to_bits(),
            upper,
            u32::from(cull),
            asset.maximum_position_magnitude().to_bits(),
        ];
        self.device
            .raw_queue()
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for _ in 0..repeats {
                let topology_steps = self
                    .topology
                    .iter()
                    .filter(|_| topology)
                    .flat_map(|state| &state.passes);
                for step in self.passes.iter().chain(topology_steps) {
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, &step.bind_group, &[]);
                    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
                }
            }
        }
        let start = std::time::Instant::now();
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        self.device.finish_polled_blocking(submission)?;
        Ok(start.elapsed())
    }

    /// Enables or disables block culling (default on; for A/B screens).
    #[doc(hidden)]
    pub fn set_block_cull(&mut self, enabled: bool) {
        self.block_cull = enabled;
    }

    /// Enables or disables the exact thresholds of axis-aligned planes
    /// (default on; off: the general certified bounds, for A/B screens).
    #[doc(hidden)]
    pub fn set_exact_axis_classification(&mut self, enabled: bool) {
        self.axis_exact = enabled;
    }

    /// Enables or disables the emit helper thread of single GPU → CPU
    /// calls (default on; off: the whole emit on the calling thread, for
    /// A/B screens).
    #[doc(hidden)]
    pub fn set_emit_helper(&mut self, enabled: bool) {
        self.emit_helper = enabled;
    }

    /// Wakes the emit helper for a slice of about `expected` points, so it
    /// is spinning when the readback arrives.
    fn arm_helper(&mut self, expected: usize) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.emit_helper && expected >= crate::slice::HELPER_TOPOLOGY_RECORDS {
            if let Some(helper) = crate::slice::EmitHelper::get() {
                helper.arm();
                self.helper_armed = true;
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (expected, self.emit_helper);
    }

    /// The runner of an armed emit (and disarms it).
    fn take_runner(&mut self) -> Option<&'static dyn crate::slice::ChunkRunner> {
        if !std::mem::take(&mut self.helper_armed) {
            return None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        return crate::slice::EmitHelper::get().map(|helper| helper as &dyn crate::slice::ChunkRunner);
        #[cfg(target_arch = "wasm32")]
        None
    }

    /// The bounds key of `asset`'s current positions, or `None` when its
    /// boxes cannot be certified: a non-finite coordinate (also of an
    /// unreferenced vertex) could make the min/max reduction drop values.
    fn bounds_key_for(&self, asset: &GpuMeshAsset) -> Option<(u64, u32)> {
        let magnitude = asset.maximum_position_magnitude();
        let finite = magnitude <= MAX_CERTIFIED_MAGNITUDE
            && asset.positions()[..self.vertex_count]
                .iter()
                .flatten()
                .all(|coordinate| coordinate.is_finite());
        finite.then(|| (asset.generations().positions, magnitude.to_bits()))
    }

    /// Topology buffers and passes for at least `occurrences` capacity.
    fn ensure_topology(&mut self, occurrences: usize) -> GpuMeshAssetResult<()> {
        // Keep the current capacity unless it is too small or 8 times too
        // large, so active counts around a power of two do not rebuild it.
        if self.topology.as_ref().is_some_and(|topology| {
            occurrences <= topology.capacity
                && occurrences.saturating_mul(8) >= topology.capacity
        }) {
            return Ok(());
        }
        let capacity = occurrences
            .next_power_of_two()
            .clamp(MIN_TOPOLOGY_CAPACITY, MAX_TOPOLOGY_CAPACITY);
        let device = self.device.raw_device();
        let limits = self.device.raw_limits();
        if capacity as u64 * 16 > limits.max_storage_buffer_binding_size {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "plane slice topology occurrences",
                required: capacity as u64 * 16,
                limit: limits.max_storage_buffer_binding_size,
            });
        }
        let pipelines = self.device.slice_pipelines(1, |device| {
            let shader = device.kept_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("BoolCompute GPU plane slice topology shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/gpu_slice_topology.wgsl").into(),
                ),
            });
            TOPOLOGY_ENTRY_POINTS
                .iter()
                .map(|entry_point| compute_pipeline(device, &shader, entry_point))
                .collect()
        });
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let c = capacity as u64;
        let blocks = capacity / 1024;
        let occurrences_buffers = [
            buffer("BoolCompute plane slice occurrences", c * 16, storage),
            buffer("BoolCompute plane slice merged occurrences", c * 16, storage),
        ];
        let atomics = buffer("BoolCompute plane slice topology atomics", 16, storage | copy);
        let topo_blocks = buffer("BoolCompute plane slice topology blocks", blocks as u64 * 4, storage);
        let point_of_occurrence = buffer("BoolCompute plane slice point of occurrence", c * 4, storage);
        let runs = buffer("BoolCompute plane slice runs", (c + 1) * 8, storage);
        let point_records = buffer(
            "BoolCompute resident plane slice points",
            c * POINT_RECORD,
            storage | copy,
        );
        let segment_records = buffer(
            "BoolCompute resident plane slice segments",
            c / 2 * SEGMENT_RECORD,
            storage | copy,
        );
        // Merges after the 1024-wide local sorts: runs of 1024, 16384, ...
        // merged 16 at a time until one run covers the capacity (at least
        // one merge, which also counts the point flags).
        let mut merges = Vec::new();
        let mut run = 1024;
        loop {
            merges.push(run as u32);
            run *= MERGE_FAN_IN;
            if run >= capacity {
                break;
            }
        }
        let stride = limits.min_uniform_buffer_offset_alignment.max(16) as u64;
        let step_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute plane slice merge steps"),
            size: stride * merges.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        {
            let mut mapped = step_buffer
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            for (index, &run) in merges.iter().enumerate() {
                let at = index * stride as usize;
                let last = u32::from(index + 1 == merges.len());
                mapped
                    .slice(at..at + 8)
                    .copy_from_slice(bytemuck::cast_slice(&[run, last]));
            }
        }
        step_buffer.unmap();
        let half = dispatch(limits, capacity / 512)?;
        let whole = dispatch(limits, blocks)?;
        let full = dispatch(limits, capacity / 256)?;
        fn e(binding: u32, buffer: &wgpu::Buffer) -> (u32, wgpu::BindingResource<'_>) {
            (binding, buffer.as_entire_binding())
        }
        let [local_pipeline, merge_pipeline, points_pipeline, segments_pipeline] = pipelines else {
            unreachable!("one pipeline per topology entry point");
        };
        let mut passes = vec![build_pass(
            device,
            local_pipeline,
            vec![
                e(0, &self.triangles),
                e(1, &self.vertex_states),
                e(2, &self.active),
                e(3, &self.block_counts),
                e(4, &occurrences_buffers[0]),
                e(5, &atomics),
                e(6, &topo_blocks),
            ],
            whole,
        )];
        // Merge `index` reads buffer `index % 2` and writes the other one.
        for index in 0..merges.len() {
            let step = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &step_buffer,
                offset: index as u64 * stride,
                size: wgpu::BufferSize::new(8),
            });
            passes.push(build_pass(
                device,
                merge_pipeline,
                vec![
                    e(3, &self.block_counts),
                    e(4, &occurrences_buffers[index % 2]),
                    e(6, &topo_blocks),
                    (13, step),
                    e(14, &occurrences_buffers[(index + 1) % 2]),
                ],
                full,
            ));
        }
        let sorted = &occurrences_buffers[merges.len() % 2];
        passes.extend([
            build_pass(
                device,
                points_pipeline,
                vec![
                    e(3, &self.block_counts),
                    e(4, sorted),
                    e(5, &atomics),
                    e(6, &topo_blocks),
                    e(8, &point_of_occurrence),
                    e(9, &runs),
                ],
                whole,
            ),
            build_pass(
                device,
                segments_pipeline,
                vec![
                    e(2, &self.active),
                    e(4, sorted),
                    e(5, &atomics),
                    e(8, &point_of_occurrence),
                    e(9, &runs),
                    e(11, &point_records),
                    e(12, &segment_records),
                ],
                half,
            ),
        ]);
        let prefix = self
            .topology
            .as_ref()
            .map_or_else(|| topology_prefix(self.expected_active), |topology| topology.prefix)
            .min(capacity / 2);
        self.topology = Some(Topology {
            capacity,
            atomics,
            point_records,
            segment_records,
            passes,
            prefix,
            readback: topology_readback(device, prefix),
        });
        Ok(())
    }

    /// Classifies `asset` against `plane` and compacts the active triangles
    /// into the resident list, in one submission. `asset` must be the asset
    /// this slicer was prepared for.
    pub fn slice_resident<'a>(
        &'a mut self,
        asset: &'a GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
    ) -> Result<GpuResidentPlaneSlice<'a>, GpuSliceError> {
        self.slice_impl(asset, plane, options, true)
    }

    /// Produces the same resident slice while copying only its 16-byte
    /// completion/count header to the host. Use [`GpuResidentPlaneSlice::wait_resident`]
    /// for resident consumers; [`GpuResidentPlaneSlice::download`] stages
    /// the full records lazily when a host result is requested.
    ///
    /// [`Self::slice_resident`] stages the records in the initial submission
    /// and remains preferable when every result will be downloaded.
    pub fn slice_resident_deferred<'a>(
        &'a mut self,
        asset: &'a GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
    ) -> Result<GpuResidentPlaneSlice<'a>, GpuSliceError> {
        self.slice_impl(asset, plane, options, false)
    }

    fn slice_impl<'a>(
        &'a mut self,
        asset: &'a GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
        stage_records: bool,
    ) -> Result<GpuResidentPlaneSlice<'a>, GpuSliceError> {
        let submitted = self.submit_slice(asset, plane, options, false, stage_records, false)?;
        let (submission, state, records_staged, staged) = match submitted {
            Some(submitted) => (
                Some(submitted.submission),
                Readback::Pending {
                    topology: submitted.topology,
                },
                stage_records,
                (submitted.prefix, submitted.bytes),
            ),
            None => (None, Readback::CpuOnly, true, (0, 0)),
        };
        Ok(GpuResidentPlaneSlice {
            slicer: self,
            asset,
            plane,
            options,
            submission,
            state,
            records_staged,
            staged,
            resident_counts: None,
        })
    }

    /// Submits one slice whose complete readback is staged into a stream
    /// slot of its own. `None`: the coordinates are too large to certify.
    fn submit_staged(
        &mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
    ) -> Result<Option<stream::StagedSlot>, GpuSliceError> {
        let submitted = self.submit_slice(asset, plane, options, true, true, false)?;
        Ok(submitted.map(|submitted| {
            let slot = submitted.slot.expect("a stream slot was requested");
            stream::StagedSlot::new(
                submitted.submission,
                submitted.topology,
                submitted.prefix,
                submitted.bytes,
                slot,
                submitted.serial,
            )
        }))
    }

    /// Entries staged after the readback header (points and segments of the
    /// GPU topology, or active triangle indices) and the readback's bytes.
    fn staged_layout(&self, topology: bool) -> (usize, u64) {
        match self.topology.as_ref().filter(|_| topology) {
            Some(state) => (
                state.prefix,
                HEADER + state.prefix as u64 * (POINT_RECORD + SEGMENT_RECORD),
            ),
            None => (self.prefix, HEADER + self.prefix as u64 * 4),
        }
    }

    /// Records and submits one slice. `None` (nothing submitted): the
    /// coordinates are too large to certify, the CPU slices everything.
    /// `to_slot` stages the readback into a stream slot instead of the
    /// slicer's own readback buffer.
    fn submit_slice(
        &mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
        to_slot: bool,
        stage_records: bool,
        require_topology: bool,
    ) -> Result<Option<Submitted>, GpuSliceError> {
        self.device.check_device()?;
        crate::slice::validate_slice_options(options)?;
        if asset.position_buffer() != &self.positions
            || asset.triangle_buffer() != &self.triangles
            || asset.triangle_count() != self.triangle_count
        {
            return Err(GpuSliceError::ForeignAsset);
        }
        let magnitude = asset.maximum_position_magnitude();
        let Some((normal, positive, negative)) =
            slice_thresholds(plane, options.tolerance, magnitude, self.axis_exact)
        else {
            return Ok(None);
        };
        let topology = if require_topology {
            if self.vertex_count >= 1 << 31 {
                return Ok(None);
            }
            // The previous query may exceed the topology representation. A subsequent
            // smaller slice must still classify and measure its own active set.
            let estimated = if self.expected_active <= MAX_TOPOLOGY_CAPACITY / 2 {
                2 * self.expected_active
            } else {
                MIN_TOPOLOGY_CAPACITY
            };
            self.ensure_topology(estimated)?;
            true
        } else if self.topology_cooldown > 0 {
            self.topology_cooldown -= 1;
            false
        } else {
            // Point records pack the vertex index into 31 bits.
            self.expected_active >= self.topology_min_active
                && self.vertex_count < 1 << 31
                && 2 * self.expected_active <= MAX_TOPOLOGY_CAPACITY
                && self.ensure_topology(2 * self.expected_active).is_ok()
        };
        // Block culling once the positions stayed for a second slice (the
        // boxes are then built in this submission), or with current boxes.
        let magnitude = asset.maximum_position_magnitude();
        let key = (asset.generations().positions, magnitude.to_bits());
        let rebuild_bounds = self.block_cull
            && self.bounds_key != Some(key)
            && self.last_key == Some(key)
            && self.bounds_key_for(asset) == Some(key);
        let cull = self.block_cull && (rebuild_bounds || self.bounds_key == Some(key));
        self.last_key = Some(key);
        if rebuild_bounds {
            self.bounds_key = Some(key);
        }
        let upper = plane
            .normal()
            .iter()
            .enumerate()
            .filter(|(_, component)| **component > 0.0)
            .fold(0_u32, |mask, (axis, _)| mask | 1 << axis);
        let queue = self.device.raw_queue();
        let params = [
            normal[0].to_bits(),
            normal[1].to_bits(),
            normal[2].to_bits(),
            positive.to_bits(),
            negative.to_bits(),
            upper,
            u32::from(cull),
            magnitude.to_bits(),
        ];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU plane slice"),
                });
        encoder.clear_buffer(&self.negative_count, 0, None);
        let topology_passes = match (&self.topology, topology) {
            (Some(state), true) => {
                encoder.clear_buffer(&state.atomics, 0, None);
                Some(state)
            }
            _ => None,
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU plane slice"),
                timestamp_writes: None,
            });
            let topology_steps = topology_passes.iter().flat_map(|state| &state.passes);
            let bounds_steps = self.bounds_passes.iter().filter(|_| rebuild_bounds);
            for step in bounds_steps.chain(&self.passes).chain(topology_steps) {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bind_group, &[]);
                pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
            }
        }
        let topology = topology_passes.is_some();
        let (prefix, bytes) = self.staged_layout(topology);
        let slot = to_slot.then(|| self.slots.acquire(self.device.raw_device(), bytes));
        self.encode_readback(&mut encoder, topology, stage_records, prefix, slot.as_ref());
        let submission = queue.submit([encoder.finish()]);
        self.submissions += 1;
        Ok(Some(Submitted {
            submission,
            topology,
            prefix,
            bytes,
            slot,
            serial: self.submissions,
        }))
    }

    /// Copies the header and, with `stage_records`, `prefix` records of each
    /// kind (or the active prefix) into `target` (default: the slicer's own
    /// readback buffer), laid out as [`Self::staged_layout`] says.
    fn encode_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        topology: bool,
        stage_records: bool,
        prefix: usize,
        target: Option<&wgpu::Buffer>,
    ) {
        let count_offset = self.block_counts.size() - 4;
        if let Some(state) = self.topology.as_ref().filter(|_| topology) {
            let prefix = prefix as u64;
            let readback = target.unwrap_or(&state.readback);
            encoder.copy_buffer_to_buffer(&self.block_counts, count_offset, readback, 0, 4);
            encoder.copy_buffer_to_buffer(&self.negative_count, 0, readback, 4, 4);
            encoder.copy_buffer_to_buffer(&state.atomics, 0, readback, 8, 8);
            if stage_records {
                encoder.copy_buffer_to_buffer(
                    &state.point_records,
                    0,
                    readback,
                    HEADER,
                    prefix * POINT_RECORD,
                );
                encoder.copy_buffer_to_buffer(
                    &state.segment_records,
                    0,
                    readback,
                    HEADER + prefix * POINT_RECORD,
                    prefix * SEGMENT_RECORD,
                );
            }
        } else {
            let readback = target.unwrap_or(&self.readback);
            encoder.copy_buffer_to_buffer(&self.block_counts, count_offset, readback, 0, 4);
            encoder.copy_buffer_to_buffer(&self.negative_count, 0, readback, 4, 4);
            if stage_records {
                encoder.copy_buffer_to_buffer(
                    &self.active,
                    0,
                    readback,
                    HEADER,
                    self.prefix as u64 * 4,
                );
            }
        }
    }

    /// The exact result when the coordinates cannot be certified: every
    /// triangle classified on the CPU.
    fn slice_on_cpu(
        &self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
        out: &mut SliceResult,
    ) -> Result<(), GpuSliceError> {
        let active: Vec<u32> = (0..self.triangle_count as u32).collect();
        *out = crate::slice::slice_plane_active_subset(
            asset.positions(),
            asset.triangles(),
            plane,
            options,
            &active,
            0,
            0,
        )?;
        Ok(())
    }

    /// The exact CPU classification of the ascending `active` triangles
    /// into `out` (certain crossings numbered on the host like the GPU
    /// topology, anything else by the general classification).
    fn classify_active(
        &mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
        active: &[u32],
        counts: GpuPlaneSliceCounts,
        out: &mut SliceResult,
    ) -> Result<(), GpuSliceError> {
        // The classification indexes triangles by these and relies on their
        // ascending order (the CPU's processing order).
        let ascending = active.windows(2).all(|pair| pair[0] < pair[1]);
        if !ascending
            || active
                .last()
                .is_some_and(|&last| last as usize >= asset.triangle_count())
        {
            return Err(GpuMeshAssetError::Execution(
                "plane slice active triangles are not ascending triangle indices".into(),
            )
            .into());
        }
        let runner = self.take_runner();
        crate::slice::slice_plane_active_into::<false>(
            asset.positions(),
            asset.triangles(),
            plane,
            options,
            active,
            counts.negative_triangles as usize,
            counts.positive_triangles as usize,
            out,
            &mut self.active_scratch,
            runner,
        )?;
        Ok(())
    }

    /// The result from complete GPU topology records, read in place.
    fn emit_topology(
        &mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        point_words: &[u32],
        segment_words: &[u32],
        counts: GpuPlaneSliceCounts,
        out: &mut SliceResult,
    ) -> Result<(), GpuSliceError> {
        let runner = self.take_runner();
        let emitted = crate::slice::slice_plane_from_topology_into(
            asset.positions(),
            self.vertex_count,
            self.triangle_count,
            plane,
            point_words,
            segment_words,
            counts.negative_triangles as usize,
            counts.positive_triangles as usize,
            out,
            &mut self.link_scratch,
            runner,
        )?;
        if emitted {
            Ok(())
        } else {
            Err(GpuMeshAssetError::Execution(
                "plane slice topology records are out of range".into(),
            )
            .into())
        }
    }

    /// Decodes a staged readback (`words`: the header, then `prefix`
    /// entries laid out by [`Self::encode_readback`]) into `out`, straight
    /// from the mapped range: no record copies, validation fused into the
    /// emit. Also adapts the slicer's expectations for the next slices.
    /// Anything but [`Emit::Done`] leaves the result to be completed.
    #[allow(clippy::too_many_arguments)]
    fn emit_staged(
        &mut self,
        asset: &GpuMeshAsset,
        plane: SlicePlane,
        options: SliceOptions,
        topology: bool,
        prefix: usize,
        words: &[u32],
        out: &mut SliceResult,
    ) -> Result<Emit, GpuSliceError> {
        let total = self.triangle_count as u32;
        let (active, negative) = (words[0], words[1]);
        if active > total || negative > total - active {
            return Err(GpuMeshAssetError::Execution(
                "plane slice counts exceed the triangle count".into(),
            )
            .into());
        }
        let counts = GpuPlaneSliceCounts {
            active_triangles: active,
            negative_triangles: negative,
            positive_triangles: total - active - negative,
        };
        let active = active as usize;
        self.expected_active = active;
        if !topology {
            let wanted = next_prefix(self.prefix, active, self.triangle_count);
            if wanted != self.prefix {
                self.prefix = wanted;
                self.readback = readback_buffer(self.device.raw_device(), wanted);
            }
            self.stats.classified += 1;
            if active > prefix {
                self.stats.incomplete_readbacks += 1;
                return Ok(Emit::Active(counts));
            }
            self.classify_active(asset, plane, options, &words[4..4 + active], counts, out)?;
            return Ok(Emit::Done);
        }
        let (flags, point_count) = (words[2], words[3] as usize);
        if flags != 0 || point_count > 2 * active {
            // Not all certain crossings (or over capacity): classify the
            // active triangles on the CPU; retry the topology later.
            if flags & !2 != 0 {
                self.topology_cooldown = TOPOLOGY_COOLDOWN;
            }
            self.stats.topology_fallbacks += 1;
            self.stats.fallback_flags |= flags;
            return Ok(Emit::Active(counts));
        }
        self.stats.topology += 1;
        if let Some(state) = self.topology.as_mut() {
            let wanted = topology_prefix(point_count.max(active)).min(state.capacity / 2);
            if wanted > state.prefix || wanted * 2 < state.prefix {
                state.prefix = wanted;
                state.readback = topology_readback(self.device.raw_device(), wanted);
            }
        }
        if point_count > prefix || active > prefix {
            self.stats.incomplete_readbacks += 1;
            return Ok(Emit::Records {
                counts,
                points: point_count,
            });
        }
        let point_words = &words[4..4 + 2 * point_count];
        let segment_words = &words[4 + 2 * prefix..4 + 2 * prefix + 3 * active];
        self.emit_topology(asset, plane, point_words, segment_words, counts, out)?;
        Ok(Emit::Done)
    }
}

/// Completes a slice whose staged readback did not hold all of it from the
/// resident buffers (which must still hold this slice: no later submission).
async fn complete_from_resident(
    slicer: &mut GpuPreparedPlaneSlicer,
    asset: &GpuMeshAsset,
    plane: SlicePlane,
    options: SliceOptions,
    emit: Emit,
    out: &mut SliceResult,
) -> Result<(), GpuSliceError> {
    match emit {
        Emit::Done => Ok(()),
        Emit::Active(counts) => {
            let active = match counts.active_triangles {
                0 => Vec::new(),
                count => {
                    read_range(&slicer.device, &slicer.active, 0, u64::from(count) * 4).await?
                }
            };
            slicer.classify_active(asset, plane, options, &active, counts, out)?;
            Ok(())
        }
        Emit::Records { counts, points } => {
            let state = slicer
                .topology
                .as_ref()
                .expect("a topology slice keeps its topology buffers");
            let point_words = read_range(
                &slicer.device,
                &state.point_records,
                0,
                points as u64 * POINT_RECORD,
            )
            .await?;
            let segment_words = read_range(
                &slicer.device,
                &state.segment_records,
                0,
                u64::from(counts.active_triangles) * SEGMENT_RECORD,
            )
            .await?;
            slicer.emit_topology(asset, plane, &point_words, &segment_words, counts, out)
        }
    }
}

/// Contour topology read back from the GPU.
struct TopologyRecords {
    /// Per point: (a, b | forward << 31).
    points: Vec<[u32; 2]>,
    /// Per segment in `slice_plane` order: (first point, second point,
    /// source triangle).
    segments: Vec<[u32; 3]>,
}

enum Readback {
    /// The coordinates are too large to certify; the CPU slices everything.
    CpuOnly,
    Pending {
        topology: bool,
    },
    /// Counts and the active prefix that fit in the readback.
    Ready {
        counts: GpuPlaneSliceCounts,
        prefix: Vec<u32>,
    },
    /// Counts and the GPU-built contour topology.
    Topology {
        counts: GpuPlaneSliceCounts,
        records: TopologyRecords,
    },
}

/// A resident plane slice: ascending active triangle indices in
/// [`Self::active_triangle_buffer`] once complete, and the exact
/// [`SliceResult`] on [`Self::download`].
pub struct GpuResidentPlaneSlice<'a> {
    slicer: &'a mut GpuPreparedPlaneSlicer,
    asset: &'a GpuMeshAsset,
    plane: SlicePlane,
    options: SliceOptions,
    submission: Option<wgpu::SubmissionIndex>,
    state: Readback,
    records_staged: bool,
    /// Entries staged after the readback header and the staged bytes.
    staged: (usize, u64),
    resident_counts: Option<GpuPlaneSliceCounts>,
}

/// Next readback prefix for about `wanted` entries: grown to twice the
/// count when it does not fit, shrunk when it is 8 times too large.
fn next_prefix(current: usize, wanted: usize, limit: usize) -> usize {
    let target = wanted
        .saturating_mul(2)
        .next_power_of_two()
        .max(MIN_PREFIX)
        .min(limit.max(1));
    if target > current || target.saturating_mul(8) < current {
        target
    } else {
        current
    }
}

impl<'a> GpuResidentPlaneSlice<'a> {
    /// Ascending `u32` indices of the active triangles (the first
    /// [`GpuPlaneSliceCounts::active_triangles`] entries).
    ///
    /// Check [`Self::is_cpu_only`] first: a CPU-only fallback submits no
    /// slice and has no valid resident active list. This buffer may still
    /// contain a previous slice's indices in that case. The active list
    /// identifies candidate triangles; it is not a drawable contour mesh.
    pub fn active_triangle_buffer(&self) -> &wgpu::Buffer {
        &self.slicer.active
    }

    /// True when the asset's coordinates are too large for the certified
    /// f32 filter, so [`Self::download`] slices every triangle on the CPU.
    pub fn is_cpu_only(&self) -> bool {
        matches!(self.state, Readback::CpuOnly)
    }

    /// Waits for GPU completion and reads only the 16-byte count header.
    /// Active indices and contour records remain resident. This validates
    /// counts, not contour records: uncertain or overflowing topology may
    /// still require the exact CPU fallback on [`Self::download`]. Download
    /// validates the records and returns the exact full host result.
    ///
    /// Check [`Self::is_cpu_only`] before consuming resident buffers. In
    /// that case no GPU slice exists, and the returned all-active count
    /// describes the CPU fallback only. Even for GPU slices this method
    /// does not construct f64 contour positions or host polylines.
    pub async fn wait_resident(&mut self) -> GpuMeshAssetResult<GpuPlaneSliceCounts> {
        let topology = match &self.state {
            Readback::Ready { counts, .. } | Readback::Topology { counts, .. } => return Ok(*counts),
            Readback::CpuOnly => return Ok(GpuPlaneSliceCounts {
                active_triangles: self.slicer.triangle_count as u32,
                ..Default::default()
            }),
            Readback::Pending { topology } => *topology,
        };
        if let Some(counts) = self.resident_counts {
            return Ok(counts);
        }
        let buffer = if topology {
            &self.slicer.topology.as_ref().expect("topology buffers retained").readback
        } else {
            &self.slicer.readback
        };
        let header = read_with(&self.slicer.device, buffer, 0, HEADER, self.submission.clone(), |words| {
            [words[0], words[1], words[2], words[3]]
        }).await?;
        let total = self.slicer.triangle_count as u32;
        let (active, negative) = (header[0], header[1]);
        if active > total || negative > total - active {
            return Err(GpuMeshAssetError::Execution(
                "plane slice counts exceed the triangle count".into(),
            ));
        }
        let counts = GpuPlaneSliceCounts {
            active_triangles: active,
            negative_triangles: negative,
            positive_triangles: total - active - negative,
        };
        self.slicer.expected_active = active as usize;
        if topology && header[2] & !2 != 0 {
            self.slicer.topology_cooldown = TOPOLOGY_COOLDOWN;
        }
        self.resident_counts = Some(counts);
        Ok(counts)
    }

    /// Waits for the slice and reads its counts (and, in the same readback,
    /// a short prefix of the active list or the GPU contour topology).
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<GpuPlaneSliceCounts> {
        let topology = match &self.state {
            Readback::Ready { counts, .. } | Readback::Topology { counts, .. } => {
                return Ok(*counts);
            }
            Readback::CpuOnly => {
                return Ok(GpuPlaneSliceCounts {
                    active_triangles: self.slicer.triangle_count as u32,
                    ..Default::default()
                });
            }
            Readback::Pending { topology } => *topology,
        };
        if !self.records_staged {
            let mut encoder = self.slicer.device.raw_device().create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute deferred plane slice readback"),
                },
            );
            self.slicer
                .encode_readback(&mut encoder, topology, true, self.staged.0, None);
            self.submission = Some(self.slicer.device.raw_queue().submit([encoder.finish()]));
            self.records_staged = true;
        }
        let slicer = &mut *self.slicer;
        let total = slicer.triangle_count as u32;
        let counts_of = |words: &[u32]| {
            let (active, negative) = (words[0], words[1]);
            if active > total || negative > total - active {
                return Err(GpuMeshAssetError::Execution(
                    "plane slice counts exceed the triangle count".into(),
                ));
            }
            Ok(GpuPlaneSliceCounts {
                active_triangles: active,
                negative_triangles: negative,
                positive_triangles: total - active - negative,
            })
        };
        if !topology {
            let size = HEADER + slicer.prefix as u64 * 4;
            let words =
                read_words(&slicer.device, &slicer.readback, 0, size, self.submission.take()).await?;
            let counts = counts_of(&words)?;
            let kept = (counts.active_triangles as usize).min(slicer.prefix);
            let prefix = words[4..4 + kept].to_vec();
            slicer.stats.classified += 1;
            if kept < counts.active_triangles as usize {
                slicer.stats.incomplete_readbacks += 1;
            }
            slicer.expected_active = counts.active_triangles as usize;
            let wanted = next_prefix(slicer.prefix, slicer.expected_active, slicer.triangle_count);
            if wanted != slicer.prefix {
                slicer.prefix = wanted;
                slicer.readback = readback_buffer(slicer.device.raw_device(), wanted);
            }
            self.state = Readback::Ready { counts, prefix };
            return Ok(counts);
        }
        let state = slicer
            .topology
            .as_mut()
            .expect("a topology slice keeps its topology buffers");
        let (prefix, size) = self.staged;
        let triangle_count = slicer.triangle_count;
        // The header, then the records that fit the prefix, copied straight
        // from the mapped readback (only when the topology is complete).
        let (header, mut points, mut segments) =
            read_with(&slicer.device, &state.readback, 0, size, self.submission.take(), |words| {
                let header = [words[0], words[1], words[2], words[3]];
                let (active, point_count) = (words[0] as usize, words[3] as usize);
                if header[2] != 0 || point_count > 2 * active || active > triangle_count {
                    return (header, Vec::new(), Vec::new());
                }
                let point_words = &words[4..4 + 2 * prefix];
                let segment_words = &words[4 + 2 * prefix..4 + 5 * prefix];
                let points: Vec<[u32; 2]> =
                    bytemuck::cast_slice(point_words)[..point_count.min(prefix)].to_vec();
                let segments: Vec<[u32; 3]> =
                    bytemuck::cast_slice(segment_words)[..active.min(prefix)].to_vec();
                (header, points, segments)
            })
            .await?;
        let counts = counts_of(&header)?;
        let (flags, point_count) = (header[2], header[3] as usize);
        let active = counts.active_triangles as usize;
        slicer.expected_active = active;
        if flags != 0 || point_count > 2 * active {
            // Not all certain crossings (or over capacity): classify the
            // active triangles on the CPU; retry the topology later.
            if flags & !2 != 0 {
                slicer.topology_cooldown = TOPOLOGY_COOLDOWN;
            }
            slicer.stats.topology_fallbacks += 1;
            slicer.stats.fallback_flags |= flags;
            let prefix = Vec::new();
            self.state = Readback::Ready { counts, prefix };
            return Ok(counts);
        }
        slicer.stats.topology += 1;
        if point_count > prefix || active > prefix {
            slicer.stats.incomplete_readbacks += 1;
            let device = &slicer.device;
            if point_count > prefix {
                let rest = read_range(
                    device,
                    &state.point_records,
                    prefix as u64 * POINT_RECORD,
                    (point_count - prefix) as u64 * POINT_RECORD,
                )
                .await?;
                points.extend_from_slice(bytemuck::cast_slice(&rest));
            }
            if active > prefix {
                let rest = read_range(
                    device,
                    &state.segment_records,
                    prefix as u64 * SEGMENT_RECORD,
                    (active - prefix) as u64 * SEGMENT_RECORD,
                )
                .await?;
                segments.extend_from_slice(bytemuck::cast_slice(&rest));
            }
        }
        let vertex_count = slicer.vertex_count as u32;
        let valid_points = points.iter().all(|&[a, packed]| {
            let b = packed & 0x7fff_ffff;
            a < b && b < vertex_count
        });
        let valid_segments = segments.iter().all(|&[first, second, triangle]| {
            first < second && (second as usize) < point_count && triangle < total
        });
        if !valid_points || !valid_segments {
            return Err(GpuMeshAssetError::Execution(
                "plane slice topology records are out of range".into(),
            ));
        }
        let wanted = topology_prefix(point_count.max(active)).min(state.capacity / 2);
        if wanted > state.prefix || wanted * 2 < state.prefix {
            state.prefix = wanted;
            state.readback = topology_readback(slicer.device.raw_device(), wanted);
        }
        self.state = Readback::Topology {
            counts,
            records: TopologyRecords { points, segments },
        };
        Ok(counts)
    }

    /// Whether the completed slice ([`Self::wait_retain`]) carries the
    /// GPU-built contour topology (not the CPU classification fallback).
    #[doc(hidden)]
    pub fn used_gpu_topology(&self) -> bool {
        matches!(self.state, Readback::Topology { .. })
    }

    /// Reads back the ascending active triangle indices.
    pub async fn download_active_triangles(mut self) -> GpuMeshAssetResult<Vec<u32>> {
        if self.is_cpu_only() {
            return Ok((0..self.slicer.triangle_count as u32).collect());
        }
        let counts = self.wait_retain().await?;
        let mut active = match std::mem::replace(&mut self.state, Readback::Pending { topology: false }) {
            Readback::Ready { prefix, .. } => prefix,
            _ => Vec::new(),
        };
        let count = counts.active_triangles as usize;
        if active.len() < count {
            let start = active.len() as u64 * 4;
            let size = (count - active.len()) as u64 * 4;
            let rest = read_range(&self.slicer.device, &self.slicer.active, start, size).await?;
            active.extend_from_slice(&rest);
        }
        Ok(active)
    }

    /// The exact [`crate::slice_plane`] result: built from the GPU contour
    /// topology, or from the active triangles classified in f64 on the CPU.
    pub async fn download(self) -> Result<SliceResult, GpuSliceError> {
        let mut out = crate::slice::empty_slice_result();
        self.download_into(&mut out).await?;
        Ok(out)
    }

    /// [`Self::download`] into a caller-owned result whose allocations are
    /// reused (for example the result of an earlier slice that is no longer
    /// needed): its point storage, every segment's `source_triangles` and
    /// the polyline indices. The value is identical to [`Self::download`];
    /// after an error `out` holds no meaningful slice.
    pub async fn download_into(mut self, out: &mut SliceResult) -> Result<(), GpuSliceError> {
        let topology = match self.state {
            Readback::CpuOnly => {
                return self
                    .slicer
                    .slice_on_cpu(self.asset, self.plane, self.options, out);
            }
            Readback::Pending { topology } if self.records_staged => topology,
            // Already waited (the records were copied) or deferred staging.
            _ => return self.into_finalization().await?.finish_into(out),
        };
        let slicer = &mut *self.slicer;
        let (asset, plane, options) = (self.asset, self.plane, self.options);
        let (prefix, bytes) = self.staged;
        let readback = match slicer.topology.as_ref().filter(|_| topology) {
            Some(state) => state.readback.clone(),
            None => slicer.readback.clone(),
        };
        // While the GPU runs: the output's allocations for about the
        // previous slice's active count.
        let expected = slicer.expected_active.min(MAX_TOPOLOGY_CAPACITY / 2);
        slicer.arm_helper(expected);
        crate::slice::reserve_topology_slice(out, expected);
        let device = slicer.device.clone();
        // The emit reads the records straight from the mapped readback.
        let emit = read_with(&device, &readback, 0, bytes, self.submission.take(), |words| {
            slicer.emit_staged(asset, plane, options, topology, prefix, words, out)
        })
        .await;
        slicer.helper_armed = false;
        complete_from_resident(slicer, asset, plane, options, emit??, out).await
    }

    /// Downloads several resident slices (for example one per asset of a
    /// group). Each readback is waited in order, then the exact CPU
    /// finalizations run in parallel.
    pub async fn download_all(
        slices: Vec<GpuResidentPlaneSlice<'_>>,
    ) -> Result<Vec<SliceResult>, GpuSliceError> {
        use rayon::prelude::*;
        if slices.len() == 1 {
            // No hop into the thread pool for a single slice.
            let slice = slices.into_iter().next().expect("one slice");
            return Ok(vec![slice.download().await?]);
        }
        let mut finalizations = Vec::with_capacity(slices.len());
        for slice in slices {
            finalizations.push(slice.into_finalization().await?);
        }
        finalizations
            .into_par_iter()
            .map(Finalization::finish)
            .collect()
    }

    /// [`Self::download_all`] into caller-owned results, one per slice in
    /// order, whose allocations are reused (see [`Self::download_into`]).
    pub async fn download_all_into(
        slices: Vec<GpuResidentPlaneSlice<'_>>,
        outputs: &mut [SliceResult],
    ) -> Result<(), GpuSliceError> {
        use rayon::prelude::*;
        if slices.len() != outputs.len() {
            return Err(GpuMeshAssetError::Execution(
                "plane slice outputs do not match the slices".into(),
            )
            .into());
        }
        if slices.len() == 1 {
            let slice = slices.into_iter().next().expect("one slice");
            return slice.download_into(&mut outputs[0]).await;
        }
        let mut finalizations = Vec::with_capacity(slices.len());
        for slice in slices {
            finalizations.push(slice.into_finalization().await?);
        }
        finalizations
            .into_par_iter()
            .zip(outputs.par_iter_mut())
            .try_for_each(|(finalization, out)| finalization.finish_into(out))
    }

    async fn into_finalization(mut self) -> Result<Finalization<'a>, GpuSliceError> {
        let counts = self.wait_retain().await?;
        let (asset, plane, options) = (self.asset, self.plane, self.options);
        let (vertex_count, triangle_count) = (self.slicer.vertex_count, self.slicer.triangle_count);
        let work = if self.is_cpu_only() {
            Work::Active {
                active: (0..self.slicer.triangle_count as u32).collect(),
                counts: GpuPlaneSliceCounts::default(),
            }
        } else if matches!(self.state, Readback::Topology { .. }) {
            let Readback::Topology { records, .. } =
                std::mem::replace(&mut self.state, Readback::CpuOnly)
            else {
                unreachable!("checked above");
            };
            Work::Topology { records, counts }
        } else {
            let active = self.download_active_triangles().await?;
            // The finish indexes triangles by these and relies on their
            // ascending order (the CPU's processing order).
            let ascending = active.windows(2).all(|pair| pair[0] < pair[1]);
            if !ascending || active.last().is_some_and(|&last| last as usize >= asset.triangle_count()) {
                return Err(GpuMeshAssetError::Execution(
                    "plane slice active triangles are not ascending triangle indices".into(),
                )
                .into());
            }
            Work::Active { active, counts }
        };
        Ok(Finalization {
            positions: asset.positions(),
            triangles: asset.triangles(),
            vertex_count,
            triangle_count,
            plane,
            options,
            work,
        })
    }
}

enum Work {
    Active {
        active: Vec<u32>,
        counts: GpuPlaneSliceCounts,
    },
    Topology {
        records: TopologyRecords,
        counts: GpuPlaneSliceCounts,
    },
}

/// The CPU part of a downloaded slice (plain slices, so it can run on any
/// thread).
struct Finalization<'a> {
    positions: &'a [[f32; 3]],
    triangles: &'a [[u32; 3]],
    vertex_count: usize,
    triangle_count: usize,
    plane: SlicePlane,
    options: SliceOptions,
    work: Work,
}

impl Finalization<'_> {
    fn finish(self) -> Result<SliceResult, GpuSliceError> {
        let mut out = crate::slice::empty_slice_result();
        self.finish_into(&mut out)?;
        Ok(out)
    }

    /// [`Self::finish`] into `out`, reusing its allocations.
    fn finish_into(self, out: &mut SliceResult) -> Result<(), GpuSliceError> {
        match self.work {
            Work::Active { active, counts } => {
                *out = crate::slice::slice_plane_active_subset(
                    self.positions,
                    self.triangles,
                    self.plane,
                    self.options,
                    &active,
                    counts.negative_triangles as usize,
                    counts.positive_triangles as usize,
                )?;
            }
            Work::Topology { records, counts } => {
                let emitted = crate::slice::slice_plane_from_topology_into(
                    self.positions,
                    self.vertex_count,
                    self.triangle_count,
                    self.plane,
                    bytemuck::cast_slice(&records.points),
                    bytemuck::cast_slice(&records.segments),
                    counts.negative_triangles as usize,
                    counts.positive_triangles as usize,
                    out,
                    &mut LinkScratch::default(),
                    None,
                )?;
                if !emitted {
                    return Err(GpuMeshAssetError::Execution(
                        "plane slice topology records are out of range".into(),
                    )
                    .into());
                }
            }
        }
        Ok(())
    }
}

/// Maps `buffer[..size]` after `submission` and returns its words.
async fn read_words(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuMeshAssetResult<Vec<u32>> {
    read_with(device, buffer, offset, size, submission, <[u32]>::to_vec).await
}

/// Maps `buffer[offset..offset + size]` after `submission` and passes its
/// words to `read` (no intermediate copy).
async fn read_with<T>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
    read: impl FnOnce(&[u32]) -> T,
) -> GpuMeshAssetResult<T> {
    /// Unmaps on every exit, also when the future is dropped while the
    /// mapping is pending (a later slice copies into the same buffer).
    /// wgpu reports unmapping an unmapped buffer as an error, so a failed
    /// mapping (left unmapped by wgpu) disarms it.
    struct Unmap<'a>(&'a wgpu::Buffer, bool);
    impl Drop for Unmap<'_> {
        fn drop(&mut self) {
            if self.1 {
                self.0.unmap();
            }
        }
    }
    let slice = buffer.slice(offset..offset + size);
    let (sender, receiver) = oneshot::channel();
    let ready = Arc::new(AtomicBool::new(false));
    let signal = ready.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        signal.store(true, Ordering::Release);
        let _ = sender.send(result);
    });
    let mut unmap = Unmap(buffer, true);
    // The spin also ends once this mapping is ready while later
    // submissions (other slices) keep the queue busy.
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled_until(submission, || ready.load(Ordering::Acquire)).await?,
        // A repeated wait: poll until the new mapping is served.
        None => device.finish_all().await?,
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (submission, &ready);
    let mapped = receiver.await.map_err(|_| {
        unmap.1 = false;
        GpuMeshAssetError::Execution("plane slice map callback dropped".into())
    })?;
    if let Err(error) = mapped {
        unmap.1 = false;
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let value = {
        let view = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        read(bytemuck::cast_slice::<u8, u32>(&view))
    };
    drop(unmap);
    device.check_device()?;
    Ok(value)
}

/// Copies `size` bytes at `offset` of a resident buffer into a new readback
/// buffer and returns them as words.
async fn read_range(
    device: &GpuMeshDevice,
    source: &wgpu::Buffer,
    offset: u64,
    size: u64,
) -> GpuMeshAssetResult<Vec<u32>> {
    let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute plane slice range readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, offset, &readback, 0, size);
    let submission = device.raw_queue().submit([encoder.finish()]);
    read_words(device, &readback, 0, size, Some(submission)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The thresholds of axis-aligned planes classify every f32 estimate
    /// exactly as the CPU classifies the vertex, and an estimate flushed
    /// to zero never certifies a side the CPU does not.
    #[test]
    fn axis_thresholds_classify_like_the_cpu() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let offsets = [
            0.0,
            -0.0,
            0.125,
            -0.25,
            1.0,
            -1.0e-30,
            3.0e20,
            -7.0e36,
            1.0e-45,
            -1.0e-39,
            f64::MIN_POSITIVE,
            0.1,
            -0.333_333_333_333_333_3,
            1.0 + f64::EPSILON,
            123_456.789,
            -2.5e-7,
        ];
        let tolerances = [0.0, 1e-3, 1e-12, 0.5, 1e30, 1e-300, 1e-41];
        let (mut exact, mut general) = (0, 0);
        for axis in 0..3 {
            for sign in [1.0_f64, -1.0] {
                for &offset in &offsets {
                    for &tolerance in &tolerances {
                        let mut normal = [0.0; 3];
                        normal[axis] = sign;
                        let plane = SlicePlane::from_equation(normal, offset).unwrap();
                        let Some((a, positive, negative)) = axis_thresholds(plane, tolerance) else {
                            general += 1;
                            continue;
                        };
                        exact += 1;
                        assert_eq!(a[axis], sign as f32);
                        let mut estimates = vec![0.0_f32, -0.0, f32::MAX, -f32::MAX];
                        for center in [positive, negative, f32::MIN_POSITIVE, -f32::MIN_POSITIVE] {
                            let (mut up, mut down) = (center, center);
                            for _ in 0..48 {
                                estimates.extend([up, down]);
                                (up, down) = (up.next_up(), down.next_down());
                            }
                        }
                        for _ in 0..512 {
                            estimates.push(f32::from_bits(random() as u32));
                        }
                        for estimate in estimates.into_iter().filter(|value| value.is_finite()) {
                            // The vertex whose estimate this is; the other
                            // coordinates do not matter.
                            let mut point = [
                                f64::from(f32::from_bits(random() as u32 & 0x7f7f_ffff)),
                                f64::from(f32::from_bits(random() as u32 & 0x7f7f_ffff)),
                                -f64::from(f32::from_bits(random() as u32 & 0x7f7f_ffff)),
                            ];
                            point[axis] = sign * f64::from(estimate);
                            let distance = plane.signed_distance(point);
                            let context = (axis, sign, offset, tolerance, estimate);
                            assert_eq!(estimate > positive, distance > tolerance, "{context:?}");
                            assert_eq!(estimate < negative, distance < -tolerance, "{context:?}");
                            if estimate.abs() < f32::MIN_POSITIVE {
                                // Read as zero by a device that flushes
                                // subnormals (the thresholds may flush too).
                                for flushed in [0.0_f32, -0.0] {
                                    assert!(!(flushed > positive) || distance > tolerance, "{context:?}");
                                    assert!(!(flushed < negative) || distance < -tolerance, "{context:?}");
                                }
                                assert!(positive == 0.0 || positive.abs() >= f32::MIN_POSITIVE);
                                assert!(negative == 0.0 || negative.abs() >= f32::MIN_POSITIVE);
                            }
                        }
                    }
                }
            }
        }
        assert!(exact > 300, "{exact} exact, {general} general");
        // Planes that are not axis-aligned keep the general bounds.
        let oblique = SlicePlane::from_equation([0.0, 1.0e-9, 1.0], 0.5).unwrap();
        assert!(axis_thresholds(oblique, 0.0).is_none());
    }
}
