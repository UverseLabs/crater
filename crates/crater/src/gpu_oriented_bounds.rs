//! GPU screening for [`BoundsMethod::HullFacetFrames`]: every hull
//! facet-edge frame gets certified lower and upper bounds of the CPU's
//! binary64 box volume from f32 projections over the hull vertices on the
//! GPU (`gpu_oriented_bounds.wgsl`). An f32 projection errs by at most
//! about 5 * 2^-24 * |offset| (the rounded offset and axis, three products
//! and two sums), an absolute error that dominates thin boxes far from the
//! anchor, so each extent is widened by `slack` (12 * 2^-24 times the
//! largest hull offset, plus 2^-118 for flushed subnormals) and by 2^-20
//! relative for the subtraction and products. The CPU evaluates exactly,
//! over every point, each frame whose lower bound does not exceed the
//! smallest upper bound (nor the AABB/PCA volume), which includes every
//! frame of the smallest CPU volume, then applies its total order (volume,
//! surface area, axes, provenance): the result is the CPU's box. Other
//! methods and non-solid sets run on the CPU.
//!
//! Frames whose lower bound over a hull-vertex subset already exceeds the
//! AABB/PCA volume can never be selected; the pruned path scores only the
//! others over every hull vertex and returns just the selected frames. Its
//! GPU buffers stay with the prepared set (native targets), so repeated
//! calls upload nothing.
use futures_channel::oneshot;
use wgpu::util::DeviceExt;

use crate::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crate::oriented_bounds::{
    BoundsMethod, GpuFacetFrames, GpuFrameSlot, OrientedBoundsError, OrientedBox,
    PreparedOrientedBounds, oriented_bounds,
};

/// 1 - 2^-20 and 1 + 2^-20 (f32 bits): the relative widening of extents
/// and volumes, 16x the f32 rounding of the subtraction and each product.
const SHRINK_BITS: u32 = 0x3f7f_fff0;
const GROW_BITS: u32 = 0x3f80_0008;

/// Frame-times-point projections (the CPU's cost) below which the CPU scores
/// frames faster than a GPU submission and readback (small meshes).
const GPU_MINIMUM_WORK: usize = 1 << 24;

/// Hull vertices from which the subset bound prunes frames.
const PRUNE_MINIMUM_HULL: usize = 2048;

/// Hull vertices in the pruning subset (strided over the hull).
const PRUNE_SUBSET: usize = 1024;

/// Hull offsets up to this magnitude keep every f32 volume finite
/// (extents below 3.5e12, volumes below 4.3e37), so pruning never drops a
/// non-finite screen, which the unpruned rule keeps.
const PRUNE_MAX_OFFSET: f64 = 1.0e12;

/// Selected frames returned by the first readback; more take a second one.
const SELECTED_CAPACITY: usize = 4096;

/// Entry points of `gpu_oriented_bounds.wgsl`, in pipeline order.
const ENTRY_POINTS: [&str; 5] = [
    "frame_volumes",
    "subset_bounds",
    "write_dispatch",
    "survivor_volumes",
    "select_frames",
];

/// Errors of GPU oriented bounds.
#[derive(Debug)]
pub enum GpuOrientedBoundsError {
    Gpu(GpuMeshAssetError),
    Bounds(OrientedBoundsError),
}

impl std::fmt::Display for GpuOrientedBoundsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Bounds(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GpuOrientedBoundsError {}

impl From<GpuMeshAssetError> for GpuOrientedBoundsError {
    fn from(error: GpuMeshAssetError) -> Self {
        Self::Gpu(error)
    }
}

impl From<OrientedBoundsError> for GpuOrientedBoundsError {
    fn from(error: OrientedBoundsError) -> Self {
        Self::Bounds(error)
    }
}

/// Takes the cached pruned screen of `device` out of `slot`.
fn take_screen(slot: &GpuFrameSlot, device: &GpuMeshDevice) -> Option<PrunedScreen> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut cached = slot.cached.lock().unwrap_or_else(|e| e.into_inner());
        cached
            .take()
            .and_then(|screen| screen.downcast::<PrunedScreen>().ok())
            .filter(|screen| screen.device == *device.raw_device())
            .map(|screen| *screen)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (slot, device);
        None
    }
}

/// Returns `screen` to `slot` for the next call.
fn put_screen(slot: &GpuFrameSlot, screen: PrunedScreen) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut cached = slot.cached.lock().unwrap_or_else(|e| e.into_inner());
        *cached = Some(Box::new(screen));
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (slot, screen);
}

/// Buffers and bind groups of the pruned screen for one device.
struct PrunedScreen {
    /// The device whose cache entry this is (wasm does not cache).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    device: wgpu::Device,
    counters: wgpu::Buffer,
    selected: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// (pipeline index, bind group) in dispatch order after `subset_bounds`.
    bind_groups: Vec<wgpu::BindGroup>,
    indirect: wgpu::Buffer,
    candidate_dispatch: (u32, u32),
}

impl PreparedOrientedBounds {
    /// [`Self::bounds`] with the hull facet-frame screening on the GPU; the
    /// same box (or error).
    pub async fn bounds_gpu(
        &self,
        method: BoundsMethod,
        device: &GpuMeshDevice,
    ) -> Result<OrientedBox, GpuOrientedBoundsError> {
        let BoundsMethod::HullFacetFrames(options) = method else {
            return Ok(self.bounds(method)?);
        };
        // wasm rejects Parallel execution explicitly; keep that error.
        #[cfg(target_arch = "wasm32")]
        if options.execution == crate::oriented_bounds::FacetFrameExecution::Parallel {
            return Ok(self.bounds(method)?);
        }
        let frames = match self.gpu_facet_frames(options)? {
            Ok(frames) => frames,
            Err(finished) => return Ok(finished),
        };
        device.check_device()?;
        let count = frames.candidate_count();
        if count == 0 {
            return Ok(self.gpu_finish_facet_frames(frames, &[], options.execution));
        }
        if count.saturating_mul(self.point_count()) < GPU_MINIMUM_WORK {
            return Ok(self.cpu_finish_facet_frames(frames, options.execution)?);
        }
        let selected = if prunable(&frames) {
            pruned_screen(&frames, device).await?
        } else {
            full_screen(&frames, device).await?
        };
        device.check_device()?;
        Ok(self.gpu_finish_facet_frames(frames, &selected, options.execution))
    }
}

impl PreparedOrientedBounds {
    /// (candidate frames, frames the GPU screen selects for the exact
    /// evaluation) of [`Self::bounds_gpu`]; `None` when the CPU path runs.
    /// For screens reporting the recheck rate.
    #[doc(hidden)]
    pub async fn gpu_screen_selection(
        &self,
        options: crate::oriented_bounds::FacetFrameOptions,
        device: &GpuMeshDevice,
    ) -> Result<Option<(usize, usize)>, GpuOrientedBoundsError> {
        let Ok(frames) = self.gpu_facet_frames(options)? else {
            return Ok(None);
        };
        let count = frames.candidate_count();
        if count == 0 || count.saturating_mul(self.point_count()) < GPU_MINIMUM_WORK {
            return Ok(None);
        }
        let selected = if prunable(&frames) {
            pruned_screen(&frames, device).await?
        } else {
            full_screen(&frames, device).await?
        };
        Ok(Some((count, selected.len())))
    }
}

/// Grid of 256-thread workgroups covering `count` threads.
fn dispatch_grid(device: &GpuMeshDevice, count: usize) -> Result<(u32, u32), GpuMeshAssetError> {
    let groups = count.div_ceil(256);
    let max = device.raw_limits().max_compute_workgroups_per_dimension as usize;
    let x = groups.min(max);
    let y = groups.div_ceil(x);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "oriented-bounds dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

fn bind_group(
    raw: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    raw.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("BoolCompute GPU oriented-bounds bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// Submits `encoder`, waits for `readback[..size]` to map and returns a
/// copy of its contents.
async fn submit_and_read(
    device: &GpuMeshDevice,
    encoder: wgpu::CommandEncoder,
    readback: &wgpu::Buffer,
    size: u64,
) -> Result<Vec<u8>, GpuMeshAssetError> {
    let submission = device.raw_queue().submit([encoder.finish()]);
    let slice = readback.slice(..size);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let pending = crate::gpu_pending_map::PendingMap::new(&readback);
    #[cfg(not(target_arch = "wasm32"))]
    if let Err(error) = device.finish_polled(submission).await {
        return Err(error);
    }
    #[cfg(target_arch = "wasm32")]
    let _ = submission;
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("oriented-bounds map callback dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    pending.settled();
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?
        .to_vec();
    readback.unmap();
    Ok(bytes)
}

/// The frames to evaluate exactly: every frame whose lower volume bound is
/// at most the smallest upper bound `upper` and the AABB/PCA volume, and
/// every non-finite bound; ascending. A frame of the smallest CPU volume V
/// has a lower bound at most V, and V is at most every frame's upper bound.
fn select(lower: impl Iterator<Item = (usize, f32)>, upper: f32, best: f64) -> Vec<usize> {
    let limit = f64::from(upper).min(best);
    let mut selected: Vec<_> = lower
        .filter(|(_, v)| !v.is_finite() || f64::from(*v) <= limit)
        .map(|(index, _)| index)
        .collect();
    selected.sort_unstable();
    selected
}

/// Absolute widening of every f32 extent: twice the projection error bound
/// (5.01 * 2^-24 * |offset|, see the module docs) plus the CPU's binary64
/// projection error, with margin, and 2^-118 for flushed subnormals.
fn screen_slack(frames: &GpuFacetFrames<'_>) -> f32 {
    let projection = 12.0 * 2.0_f64.powi(-24) * max_offset(frames);
    f32_up(projection * (1.0 + 2.0_f64.powi(-20)) + 2.0_f64.powi(-118))
}

/// Scores every frame over every hull vertex and reads back all volumes.
async fn full_screen(
    frames: &GpuFacetFrames<'_>,
    device: &GpuMeshDevice,
) -> Result<Vec<usize>, GpuMeshAssetError> {
    let count = frames.candidate_count();
    let raw = device.raw_device();
    let init = |label, contents: &[u8], usage| {
        raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let mut params = [0u32; 12];
    params[0] = frames.hull_offsets().len() as u32;
    params[1] = count as u32;
    params[5] = screen_slack(frames).to_bits();
    params[6] = SHRINK_BITS;
    params[7] = GROW_BITS;
    let params = init(
        "BoolCompute oriented-bounds parameters",
        bytemuck::cast_slice(&params),
        wgpu::BufferUsages::UNIFORM,
    );
    let points = init(
        "BoolCompute oriented-bounds hull vertices",
        bytemuck::cast_slice(frames.hull_offsets()),
        storage,
    );
    let rows = init(
        "BoolCompute oriented-bounds frames",
        bytemuck::cast_slice(frames.rows()),
        storage,
    );
    let size = count as u64 * 8;
    let volumes = raw.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute oriented-bounds volumes"),
        size,
        usage: storage | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = raw.create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute oriented-bounds readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let pipeline = &device.oriented_bounds_pipelines(build_pipelines)[0];
    let bind_group = bind_group(
        raw,
        pipeline,
        &[(0, &params), (1, &points), (2, &rows), (3, &volumes)],
    );
    let (x, y) = dispatch_grid(device, count)?;
    let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("BoolCompute GPU oriented bounds"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("BoolCompute GPU oriented bounds"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    encoder.copy_buffer_to_buffer(&volumes, 0, &readback, 0, size);
    let bytes = submit_and_read(device, encoder, &readback, size).await?;
    let bounds: &[[f32; 2]] = bytemuck::cast_slice(&bytes);
    let upper = bounds
        .iter()
        .map(|&[_, high]| high)
        .filter(|high| high.is_finite())
        .fold(f32::INFINITY, f32::min);
    Ok(select(
        bounds.iter().map(|&[low, _]| low).enumerate(),
        upper,
        frames.best_volume(),
    ))
}

/// Largest hull-offset length, the scale of the f32 projection error.
fn max_offset(frames: &GpuFacetFrames<'_>) -> f64 {
    frames
        .hull_offsets()
        .iter()
        .map(|p| {
            let [x, y, z] = [p[0], p[1], p[2]].map(f64::from);
            (x * x + y * y + z * z).sqrt()
        })
        .fold(0.0, f64::max)
}

fn prunable(frames: &GpuFacetFrames<'_>) -> bool {
    frames.hull_offsets().len() >= PRUNE_MINIMUM_HULL
        && frames.best_volume().is_finite()
        && max_offset(frames) <= PRUNE_MAX_OFFSET
}

/// The smallest f32 not below the positive `value`.
fn f32_up(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) < value {
        f32::from_bits(rounded.to_bits() + 1)
    } else {
        rounded
    }
}

/// Builds the pruned screen's buffers, which depend only on the frames.
fn build_pruned(
    frames: &GpuFacetFrames<'_>,
    device: &GpuMeshDevice,
) -> Result<PrunedScreen, GpuMeshAssetError> {
    let count = frames.candidate_count();
    let hull = frames.hull_offsets();
    let raw = device.raw_device();
    let init = |label, contents: &[u8], usage| {
        raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    // The subset follows the hull vertices in the same buffer.
    let subset_count = PRUNE_SUBSET.min(hull.len());
    let mut points = Vec::with_capacity(hull.len() + subset_count);
    points.extend_from_slice(hull);
    points.extend((0..subset_count).map(|k| hull[k * hull.len() / subset_count]));
    // An upper bound of the AABB/PCA volume: a frame whose lower bound
    // exceeds it is never selected.
    let threshold = f32_up(frames.best_volume() * (1.0 + 1.0e-6));
    let params: [u32; 12] = [
        hull.len() as u32,
        count as u32,
        hull.len() as u32,
        subset_count as u32,
        threshold.to_bits(),
        screen_slack(frames).to_bits(),
        SHRINK_BITS,
        GROW_BITS,
        // The selection buffer holds every frame.
        count as u32,
        0,
        0,
        0,
    ];
    let params = init(
        "BoolCompute oriented-bounds parameters",
        bytemuck::cast_slice(&params),
        wgpu::BufferUsages::UNIFORM,
    );
    let points = init(
        "BoolCompute oriented-bounds hull vertices",
        bytemuck::cast_slice(&points),
        storage,
    );
    let rows = init(
        "BoolCompute oriented-bounds frames",
        bytemuck::cast_slice(frames.rows()),
        storage,
    );
    let buffer = |label, size: u64, usage| {
        raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let counters = buffer("BoolCompute oriented-bounds counters", 16, storage | copy);
    let entries = count as u64 * 8;
    let survivors = buffer("BoolCompute oriented-bounds survivors", entries, storage);
    let selected = buffer("BoolCompute oriented-bounds selection", entries, storage | copy);
    let indirect = buffer(
        "BoolCompute oriented-bounds dispatch",
        24,
        storage | wgpu::BufferUsages::INDIRECT,
    );
    let readback = buffer(
        "BoolCompute oriented-bounds readback",
        16 + SELECTED_CAPACITY as u64 * 8,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let pipelines = device.oriented_bounds_pipelines(build_pipelines);
    let bind_groups = vec![
        bind_group(
            raw,
            &pipelines[1],
            &[
                (0, &params),
                (1, &points),
                (2, &rows),
                (4, &counters),
                (5, &survivors),
            ],
        ),
        bind_group(raw, &pipelines[2], &[(4, &counters), (7, &indirect)]),
        bind_group(
            raw,
            &pipelines[3],
            &[
                (0, &params),
                (1, &points),
                (2, &rows),
                (4, &counters),
                (5, &survivors),
            ],
        ),
        bind_group(
            raw,
            &pipelines[4],
            &[
                (0, &params),
                (4, &counters),
                (5, &survivors),
                (6, &selected),
            ],
        ),
    ];
    Ok(PrunedScreen {
        device: raw.clone(),
        counters,
        selected,
        readback,
        bind_groups,
        indirect,
        candidate_dispatch: dispatch_grid(device, count)?,
    })
}

/// Prunes by the subset bound, scores the survivors over every hull vertex
/// and reads back only the selected frames.
async fn pruned_screen(
    frames: &GpuFacetFrames<'_>,
    device: &GpuMeshDevice,
) -> Result<Vec<usize>, GpuMeshAssetError> {
    let screen = match take_screen(frames.gpu_slot(), device) {
        Some(screen) => screen,
        None => build_pruned(frames, device)?,
    };
    let selected = run_pruned(&screen, frames, device).await;
    // Only a screen whose wait succeeded goes back to the cache.
    if selected.is_ok() {
        put_screen(frames.gpu_slot(), screen);
    }
    selected
}

async fn run_pruned(
    screen: &PrunedScreen,
    frames: &GpuFacetFrames<'_>,
    device: &GpuMeshDevice,
) -> Result<Vec<usize>, GpuMeshAssetError> {
    let raw = device.raw_device();
    let queue = device.raw_queue();
    queue.write_buffer(
        &screen.counters,
        0,
        bytemuck::cast_slice(&[0u32, 0, f32::INFINITY.to_bits(), 0]),
    );
    let pipelines = device.oriented_bounds_pipelines(build_pipelines);
    let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("BoolCompute GPU oriented bounds (pruned)"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("BoolCompute GPU oriented bounds (pruned)"),
            timestamp_writes: None,
        });
        let (x, y) = screen.candidate_dispatch;
        pass.set_pipeline(&pipelines[1]);
        pass.set_bind_group(0, &screen.bind_groups[0], &[]);
        pass.dispatch_workgroups(x, y, 1);
        pass.set_pipeline(&pipelines[2]);
        pass.set_bind_group(0, &screen.bind_groups[1], &[]);
        pass.dispatch_workgroups(1, 1, 1);
        for (stage, offset) in [(3, 0), (4, 12)] {
            pass.set_pipeline(&pipelines[stage]);
            pass.set_bind_group(0, &screen.bind_groups[stage - 1], &[]);
            pass.dispatch_workgroups_indirect(&screen.indirect, offset);
        }
    }
    // The selection buffer holds 8 bytes per candidate frame.
    let capacity = SELECTED_CAPACITY.min(frames.candidate_count()) as u64 * 8;
    encoder.copy_buffer_to_buffer(&screen.counters, 0, &screen.readback, 0, 16);
    encoder.copy_buffer_to_buffer(&screen.selected, 0, &screen.readback, 16, capacity);
    let bytes = submit_and_read(device, encoder, &screen.readback, 16 + capacity).await?;
    let words: &[u32] = bytemuck::cast_slice(&bytes);
    let [survivors, selected, minimum, _] = [words[0], words[1], words[2], words[3]];
    let selected = selected as usize;
    let mut entries: Vec<[u32; 2]> = bytemuck::cast_slice::<u32, [u32; 2]>(&words[4..])
        [..selected.min(SELECTED_CAPACITY)]
        .to_vec();
    if selected > SELECTED_CAPACITY {
        // Many near-ties (symmetric sets): read the whole selection.
        let size = selected as u64 * 8;
        let readback = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute oriented-bounds selection readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("BoolCompute GPU oriented-bounds selection"),
        });
        encoder.copy_buffer_to_buffer(&screen.selected, 0, &readback, 0, size);
        let bytes = submit_and_read(device, encoder, &readback, size).await?;
        entries = bytemuck::cast_slice::<u8, [u32; 2]>(&bytes).to_vec();
    }
    // The smallest survivor upper bound decides like the smallest of every
    // frame: a pruned frame's bounds exceed the AABB/PCA volume, which
    // also limits the selection; every selectable frame survived.
    let upper = if survivors == 0 {
        f32::INFINITY
    } else {
        f32::from_bits(minimum)
    };
    let lower = entries
        .iter()
        .map(|&[index, low]| (index as usize, f32::from_bits(low)));
    Ok(select(lower, upper, frames.best_volume()))
}

/// The `gpu_oriented_bounds.wgsl` pipelines, in [`ENTRY_POINTS`] order.
fn build_pipelines(raw: &wgpu::Device) -> Vec<wgpu::ComputePipeline> {
    let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("BoolCompute GPU oriented-bounds shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_oriented_bounds.wgsl").into()),
    });
    ENTRY_POINTS
        .into_iter()
        .map(|entry_point| {
            raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU oriented-bounds pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .collect()
}

/// One-shot [`crate::oriented_bounds::oriented_bounds`] with GPU screening.
pub async fn oriented_bounds_gpu(
    points: &[[f32; 3]],
    method: BoundsMethod,
    device: &GpuMeshDevice,
) -> Result<OrientedBox, GpuOrientedBoundsError> {
    if !matches!(method, BoundsMethod::HullFacetFrames(_)) {
        return Ok(oriented_bounds(points, method)?);
    }
    let prepared = PreparedOrientedBounds::from_points(points)?;
    prepared.bounds_gpu(method, device).await
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::oriented_bounds::FacetFrameOptions;

    fn sphere(count: usize, stretch: [f64; 3]) -> Vec<[f32; 3]> {
        let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        (0..count)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
                let radius = (1.0 - y * y).sqrt();
                let angle = golden * i as f64;
                [
                    (angle.cos() * radius * stretch[0] + 3.0) as f32,
                    (y * stretch[1] - 1.0) as f32,
                    (angle.sin() * radius * stretch[2]) as f32,
                ]
            })
            .collect()
    }

    /// The pruned screen selects exactly the full screen's frames, also for
    /// sets with fewer frames than the first selection readback holds (its
    /// copy must stay within the selection buffer), and again when cached.
    #[test]
    fn pruned_screen_selects_the_full_screen_frames() {
        let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
            return;
        };
        let n = 2048;
        let prism: Vec<[f32; 3]> = (0..2 * n)
            .map(|i| {
                let angle = (i % n) as f64 * std::f64::consts::TAU / n as f64;
                [angle.cos() as f32, angle.sin() as f32, if i < n { 0.0 } else { 0.75 }]
            })
            .collect();
        for points in [
            sphere(150, [1.0, 1.0, 1.0]),
            sphere(300, [2.5, 0.8, 1.0]),
            sphere(2100, [1.5, 1.0, 0.7]),
            prism,
        ] {
            let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
            let frames = prepared
                .gpu_facet_frames(FacetFrameOptions::default())
                .unwrap()
                .unwrap_or_else(|_| panic!("solid set"));
            let full = pollster::block_on(full_screen(&frames, &device)).unwrap();
            for _ in 0..2 {
                let pruned = pollster::block_on(pruned_screen(&frames, &device)).unwrap();
                assert_eq!(pruned, full, "{} points", points.len());
            }
        }
        device.check_device().unwrap();
    }
}

#[path = "gpu_oriented_box_resident.rs"]
mod resident;
pub use resident::{GpuPreparedSolidBounds, GpuResidentSolidBounds};
