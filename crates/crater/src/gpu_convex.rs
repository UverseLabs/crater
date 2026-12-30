//! GPU-accelerated exact 3D convex hulls, equal to
//! [`crate::convex::convex_hull_3d`] (and its geometry) bit for bit.
//!
//! The GPU (`gpu_convex_hull.wgsl`) picks extreme input points for
//! [`COARSE_DIRECTIONS`] directions, finds exact coordinate duplicates, and
//! keeps as candidates the points not certified strictly inside the exact
//! hull of those extreme points (a coarse inner polytope; certified f32
//! tests). It then picks extreme candidates for [`DIRECTIONS`] directions and
//! tests every candidate against the faces of their exact hull (the fine
//! inner polytope). Points strictly inside an inner polytope cannot be on the
//! hull and are dropped; every other point receives the direction cells
//! whose hull facets it may support. The CPU then builds one exact hull per
//! direction cell in parallel and keeps the facets whose exact normals lie in
//! that cell, which are exactly the input hull's facets, and runs the CPU's
//! canonical solid assembly (see `convex/gpu_support.rs`).
//!
//! Inputs below [`GPU_MINIMUM_POINTS`], with non-finite coordinates or
//! coordinate magnitudes above 2^60, with fewer than three affine dimensions,
//! or beyond the device's buffer limits run the CPU path, so every call
//! that completes on the device returns the CPU's result (or error). GPU
//! failures themselves (a lost device, a failed readback) are returned as
//! [`GpuConvexHullError::Gpu`], not hidden by a CPU rerun; the call's
//! buffers are then dropped, so a later call starts from fresh ones.
//! Overlapping calls on one `GpuConvexHull` are allowed: each holds its own
//! scratch buffers while it runs.
mod resident;
pub(crate) use resident::{checked_gpu_batch, download_checked as download_resident_words, upload_words};
pub use resident::{GpuCompleteResidentHullBuilder, GpuOwnedCompleteResidentHullBuilder, GpuHullOutput, GpuResidentConvexHull, GpuResidentHullBuilder};

use std::num::NonZeroU64;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

use futures_channel::oneshot;
use rayon::prelude::*;

use crate::convex::gpu_support::{self, GpuHullFace};
use crate::convex::{
    ConvexHull3d, ConvexHull3dGeometry, ConvexHullError, ConvexHullOptions, DuplicatePointPolicy,
    InputPointDisposition, convex_hull_3d,
};
use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice};

/// Classification kernels a screen can select
/// ([`GpuConvexHull::set_classify_variant`], 1-based).
#[doc(hidden)]
pub const CLASSIFY_VARIANTS: [&str; 1] = ["classify_tiled"];

/// Default fine extreme-point directions (a multiple of 256); the fine inner
/// polytope has at most `2 * directions - 4` faces, padded to tiles of 256.
pub const DIRECTIONS: usize = 2048;
/// Directions of the coarse inner polytope (at most 508 faces, two tiles).
pub const COARSE_DIRECTIONS: usize = 256;
/// Points per `extremes_partial` workgroup (the shader's `CHUNK`).
const CHUNK: usize = 4096;
/// Bits of the host construction switches (`set_construction_switches`):
/// the cell hulls track farthest points while assigning, and faces without
/// a coplanar neighbour become facets directly.
const SWITCH_FUSED_CELL_HULLS: u8 = 1;
const SWITCH_WHOLE_FACE_CELL_FACETS: u8 = 2;
const DEFAULT_SWITCHES: u8 = (gpu_support::CellHull::DEFAULT.fused as u8)
    * SWITCH_FUSED_CELL_HULLS
    | (gpu_support::CellHull::DEFAULT.whole_face_facets as u8) * SWITCH_WHOLE_FACE_CELL_FACETS;
/// Below this many points the CPU hull is faster than the GPU round trips.
pub const GPU_MINIMUM_POINTS: usize = 65_536;
/// Largest coordinate magnitude served on the GPU: f32 tests stay finite.
const MAX_GPU_COORDINATE_BITS: u32 = 0x5d80_0000; // 2^60
/// Counter slots (u32): survivors, duplicates, table failures, candidates.
const COUNTERS_BYTES: u64 = 16;

/// Errors of GPU convex hulls: GPU failures or the CPU hull's own errors.
#[derive(Debug)]
pub enum GpuConvexHullError {
    Gpu(GpuMeshAssetError),
    Hull(ConvexHullError),
}

impl std::fmt::Display for GpuConvexHullError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Hull(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GpuConvexHullError {}

impl From<GpuMeshAssetError> for GpuConvexHullError {
    fn from(error: GpuMeshAssetError) -> Self {
        Self::Gpu(error)
    }
}

impl From<ConvexHullError> for GpuConvexHullError {
    fn from(error: ConvexHullError) -> Self {
        Self::Hull(error)
    }
}

/// Reusable GPU hull kernels and buffers for one device.
pub struct GpuConvexHull {
    device: GpuMeshDevice,
    extremes_partial: wgpu::ComputePipeline,
    extremes_partial_fine: wgpu::ComputePipeline,
    extremes_reduce: wgpu::ComputePipeline,
    dedupe_insert: wgpu::ComputePipeline,
    dedupe_list: wgpu::ComputePipeline,
    classify_coarse: wgpu::ComputePipeline,
    classify_fine: wgpu::ComputePipeline,
    /// Every classification kernel (coarse, fine) in
    /// [`CLASSIFY_VARIANTS`] order, compiled only for screens that compare
    /// them; empty otherwise.
    classify_variants: Vec<(wgpu::ComputePipeline, wgpu::ComputePipeline)>,
    classify_variant: AtomicUsize,
    direction_count: usize,
    coarse_directions: wgpu::Buffer,
    fine_directions: wgpu::Buffer,
    scratch: Mutex<Option<Scratch>>,
    survivor_hint: AtomicUsize,
    duplicate_hint: AtomicUsize,
    last_used_gpu: AtomicBool,
    construction_switches: AtomicU8,
}

/// Buffers for up to `capacity` points.
struct Scratch {
    capacity: usize,
    table_slots: usize,
    upload: wgpu::Buffer,
    params: wgpu::Buffer,
    partials: wgpu::Buffer,
    extremes: wgpu::Buffer,
    table: wgpu::Buffer,
    first: wgpu::Buffer,
    slots: wgpu::Buffer,
    counters: wgpu::Buffer,
    duplicates: wgpu::Buffer,
    faces: wgpu::Buffer,
    survivors: wgpu::Buffer,
    candidates: wgpu::Buffer,
    small_readback: wgpu::Buffer,
    survivor_readback: wgpu::Buffer,
    duplicate_readback: wgpu::Buffer,
}

/// Where the kernels read coordinates.
enum PointSource<'a> {
    /// Uploaded as packed `[f32; 3]` into the scratch buffer.
    Upload,
    /// A resident `[f32; 4]` position buffer.
    Resident(&'a wgpu::Buffer),
}

/// GPU stage results for the CPU finish.
struct GpuStages {
    inner: gpu_support::InnerPolytope,
    survivors: Vec<[u32; 2]>,
    duplicates: Option<Vec<[u32; 2]>>,
    /// All `NotHullVertex`, allocated while the GPU works.
    disposition: Option<Vec<InputPointDisposition>>,
}

impl GpuConvexHull {
    /// Compiles the hull kernels on `device`.
    pub fn new(device: &GpuMeshDevice) -> Result<Self, GpuMeshAssetError> {
        Self::with_directions(device, DIRECTIONS)
    }

    /// [`Self::new`] with another fine direction count (rounded up to a
    /// multiple of 256), for tuning screens. Results do not depend on it.
    #[doc(hidden)]
    pub fn with_directions(
        device: &GpuMeshDevice,
        direction_count: usize,
    ) -> Result<Self, GpuMeshAssetError> {
        Self::with_options(device, direction_count, false)
    }

    /// [`Self::with_directions`] that also compiles the classification
    /// kernels of [`CLASSIFY_VARIANTS`] (the tiled `classify_tiled`, about
    /// 27 s per pipeline under FXC), selected by
    /// [`Self::set_classify_variant`], for screens that compare them.
    /// Results do not depend on the choice.
    #[doc(hidden)]
    pub fn with_tile_classify(
        device: &GpuMeshDevice,
        direction_count: usize,
    ) -> Result<Self, GpuMeshAssetError> {
        Self::with_options(device, direction_count, true)
    }

    /// Runs `CLASSIFY_VARIANTS[variant - 1]` when it was compiled
    /// ([`Self::with_tile_classify`]); 0 runs the default kernel.
    #[doc(hidden)]
    pub fn set_classify_variant(&self, variant: usize) {
        self.classify_variant.store(variant, Ordering::Relaxed);
    }

    fn with_options(
        device: &GpuMeshDevice,
        direction_count: usize,
        tile_classify: bool,
    ) -> Result<Self, GpuMeshAssetError> {
        let direction_count = direction_count.clamp(256, 8192).next_multiple_of(256);
        device.check_device()?;
        let raw = device.raw_device();
        let shader = raw.kept_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU convex hull shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_convex_hull.wgsl").into()),
        });
        let pipeline = |entry_point, constants: &[(&str, f64)]| {
            raw.kept_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU convex hull pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let directions = |label, count| {
            crate::gpu_kept::KeptDevice::create_buffer_init(
                raw,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(&fibonacci_directions(count)),
                    usage: wgpu::BufferUsages::STORAGE,
                },
            )
        };
        let coarse_tiles = (2 * COARSE_DIRECTIONS / 256) as f64;
        let fine_tiles = (2 * direction_count / 256) as f64;
        let hull = Self {
            device: device.clone(),
            extremes_partial: pipeline("extremes_partial", &[]),
            extremes_partial_fine: pipeline("extremes_partial", &[("FINE", 1.0)]),
            extremes_reduce: pipeline("extremes_reduce", &[]),
            dedupe_insert: pipeline("dedupe_insert", &[]),
            dedupe_list: pipeline("dedupe_list", &[]),
            classify_coarse: pipeline("classify", &[]),
            classify_fine: pipeline("classify", &[("FINE", 1.0)]),
            classify_variants: if tile_classify {
                CLASSIFY_VARIANTS
                    .iter()
                    .map(|&entry| {
                        if entry == "classify_tiled" {
                            (
                                pipeline(entry, &[("FACE_TILES", coarse_tiles)]),
                                pipeline(entry, &[("FACE_TILES", fine_tiles), ("FINE", 1.0)]),
                            )
                        } else {
                            (pipeline(entry, &[]), pipeline(entry, &[("FINE", 1.0)]))
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            },
            classify_variant: AtomicUsize::new(0),
            direction_count,
            coarse_directions: directions(
                "BoolCompute convex hull coarse directions",
                COARSE_DIRECTIONS,
            ),
            fine_directions: directions("BoolCompute convex hull directions", direction_count),
            scratch: Mutex::new(None),
            survivor_hint: AtomicUsize::new(0),
            duplicate_hint: AtomicUsize::new(4096),
            last_used_gpu: AtomicBool::new(false),
            construction_switches: AtomicU8::new(DEFAULT_SWITCHES),
        };
        device.check_device()?;
        Ok(hull)
    }

    /// [`convex_hull_3d`] with the reduction on the GPU; the same result or
    /// error.
    pub async fn hull_3d(
        &self,
        points: &[[f32; 3]],
        options: ConvexHullOptions,
    ) -> Result<ConvexHull3d, GpuConvexHullError> {
        self.hull_3d_from(points, PointSource::Upload, options)
            .await
    }

    /// `convex_hull_3d(points, options)?.geometry` with the reduction on the
    /// GPU, skipping input dispositions (and the GPU duplicate search unless
    /// duplicates are rejected). Volumetric output is the CPU's canonical
    /// facet triangulation, which can order and triangulate faces differently
    /// from [`crate::convex::convex_hull_geometry_3d`] on the same hull.
    pub async fn hull_geometry_3d(
        &self,
        points: &[[f32; 3]],
        options: ConvexHullOptions,
    ) -> Result<ConvexHull3dGeometry, GpuConvexHullError> {
        self.hull_geometry_3d_from(points, PointSource::Upload, options)
            .await
    }

    /// [`Self::hull_3d`] of a resident asset's vertex positions (no upload).
    pub async fn asset_hull_3d(
        &self,
        asset: &GpuMeshAsset,
        options: ConvexHullOptions,
    ) -> Result<ConvexHull3d, GpuConvexHullError> {
        self.check_asset(asset)?;
        self.hull_3d_from(
            asset.positions(),
            PointSource::Resident(asset.position_buffer()),
            options,
        )
        .await
    }

    /// [`Self::hull_geometry_3d`] of a resident asset's vertex positions.
    pub async fn asset_hull_geometry_3d(
        &self,
        asset: &GpuMeshAsset,
        options: ConvexHullOptions,
    ) -> Result<ConvexHull3dGeometry, GpuConvexHullError> {
        self.check_asset(asset)?;
        self.hull_geometry_3d_from(
            asset.positions(),
            PointSource::Resident(asset.position_buffer()),
            options,
        )
        .await
    }

    /// Host construction switches, for A/B screens: bit 0, the cell hulls
    /// track each face's farthest point while assigning; bit 1, hull faces
    /// without a coplanar neighbour become facets directly. Results do not
    /// depend on them.
    #[doc(hidden)]
    pub fn set_construction_switches(&self, bits: u8) {
        self.construction_switches.store(bits, Ordering::Relaxed);
    }

    /// The current host construction switches.
    #[doc(hidden)]
    pub fn construction_switches(&self) -> u8 {
        self.construction_switches.load(Ordering::Relaxed)
    }

    fn cell_hull(&self) -> gpu_support::CellHull {
        let bits = self.construction_switches();
        gpu_support::CellHull {
            fused: bits & SWITCH_FUSED_CELL_HULLS != 0,
            whole_face_facets: bits & SWITCH_WHOLE_FACE_CELL_FACETS != 0,
        }
    }

    /// Whether the most recent call returned a GPU-reduced result rather
    /// than running the CPU path (small, degenerate, out-of-range input).
    pub fn last_call_used_gpu(&self) -> bool {
        self.last_used_gpu.load(Ordering::Relaxed)
    }

    fn check_asset(&self, asset: &GpuMeshAsset) -> Result<(), GpuMeshAssetError> {
        if !self.device.owns_asset(asset) {
            return Err(GpuMeshAssetError::Execution(
                "the asset belongs to a different GPU device".into(),
            ));
        }
        Ok(())
    }

    async fn hull_3d_from(
        &self,
        points: &[[f32; 3]],
        source: PointSource<'_>,
        options: ConvexHullOptions,
    ) -> Result<ConvexHull3d, GpuConvexHullError> {
        self.last_used_gpu.store(false, Ordering::Relaxed);
        if let Some(stages) = self.stages(points, source, true, true).await? {
            let duplicates = stages.duplicates.as_deref().unwrap_or_default();
            if let Some(hull) = gpu_support::hull_3d_from_survivors_with(
                points,
                options,
                &stages.survivors,
                duplicates,
                &stages.inner,
                stages.disposition,
                self.cell_hull(),
            )? {
                self.last_used_gpu.store(true, Ordering::Relaxed);
                return Ok(hull);
            }
        }
        Ok(convex_hull_3d(points, options)?)
    }

    async fn hull_geometry_3d_from(
        &self,
        points: &[[f32; 3]],
        source: PointSource<'_>,
        options: ConvexHullOptions,
    ) -> Result<ConvexHull3dGeometry, GpuConvexHullError> {
        self.last_used_gpu.store(false, Ordering::Relaxed);
        let need_duplicates = options.duplicates == DuplicatePointPolicy::Reject;
        if let Some(stages) = self.stages(points, source, need_duplicates, false).await? {
            if let Some(geometry) = gpu_support::hull_geometry_from_survivors(
                points,
                options,
                &stages.survivors,
                stages.duplicates.as_deref(),
                &stages.inner,
                self.cell_hull(),
            )? {
                self.last_used_gpu.store(true, Ordering::Relaxed);
                return Ok(geometry);
            }
        }
        Ok(convex_hull_3d(points, options)?.geometry)
    }

    /// Runs the GPU stages; `None` selects the CPU path.
    async fn stages(
        &self,
        points: &[[f32; 3]],
        source: PointSource<'_>,
        need_duplicates: bool,
        need_disposition: bool,
    ) -> Result<Option<GpuStages>, GpuMeshAssetError> {
        let count = points.len();
        if count < GPU_MINIMUM_POINTS || u32::try_from(count).is_err() {
            return Ok(None);
        }
        let (stride, coords_bytes) = match source {
            PointSource::Upload => (3_u32, count as u64 * 12),
            PointSource::Resident(buffer) => (4_u32, buffer.size()),
        };
        let directions = self.direction_count;
        let face_slots = 2 * directions;
        let table_slots = (2 * count).next_power_of_two();
        let limits = self.device.raw_limits();
        let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let chunk_count = count.div_ceil(CHUNK);
        let largest = [
            coords_bytes,
            table_slots as u64 * 4,
            count as u64 * 8,
            (chunk_count * directions * 8) as u64,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let max_groups = limits.max_compute_workgroups_per_dimension as usize;
        let grid = |groups: usize| {
            let row = groups.clamp(1, max_groups);
            (row, groups.div_ceil(row))
        };
        let groups = grid(count.div_ceil(256));
        let coarse_groups = grid(count.div_ceil(1024));
        if largest > binding || chunk_count > max_groups || groups.1 > max_groups {
            return Ok(None);
        }
        self.device.check_device()?;
        // The all-`NotHullVertex` dispositions fill on another thread while
        // the GPU stages run (the hull assembly then marks a few entries).
        #[cfg(not(target_arch = "wasm32"))]
        let disposition = need_disposition.then(|| {
            std::thread::spawn(move || {
                let mut disposition = Vec::new();
                disposition.try_reserve_exact(count).ok()?;
                disposition.resize(count, InputPointDisposition::NotHullVertex);
                Some(disposition)
            })
        });
        let raw = self.device.raw_device();
        let queue = self.device.raw_queue();
        // The scratch leaves its slot for the whole call, so no lock is held
        // across an await: an overlapping call allocates its own buffers.
        // It returns only after a successful call; after a GPU error some of
        // its readback buffers may still be mapped, so it is dropped.
        let taken = self
            .scratch
            .lock()
            .map_err(|_| GpuMeshAssetError::Execution("convex hull scratch poisoned".into()))?
            .take();
        let scratch = match taken {
            Some(scratch) if scratch.capacity >= count && scratch.table_slots >= table_slots => {
                scratch
            }
            _ => Scratch::new(raw, count, table_slots, directions),
        };
        let s = &scratch;
        let result: Result<Option<GpuStages>, GpuMeshAssetError> = async {
            if let PointSource::Upload = source {
                let bytes: &[u8] = bytemuck::cast_slice(points);
                let size = NonZeroU64::new(bytes.len() as u64).expect("at least one point");
                let mut view = queue
                    .write_buffer_with(&s.upload, 0, size)
                    .ok_or_else(|| GpuMeshAssetError::Execution("point upload failed".into()))?;
                parallel_copy(view.slice(..), bytes);
            }
            let coords = match source {
                PointSource::Upload => &s.upload,
                PointSource::Resident(buffer) => buffer,
            };
            let write_params = |directions: usize,
                                classify_row: usize,
                                face_count: usize,
                                scale: [f64; 3]| {
                let params = [
                    count as u32,
                    stride,
                    directions as u32,
                    chunk_count as u32,
                    (table_slots - 1) as u32,
                    groups.0 as u32,
                    classify_row as u32,
                    face_count as u32,
                    (scale[0] as f32).to_bits(),
                    (scale[1] as f32).to_bits(),
                    (scale[2] as f32).to_bits(),
                    0,
                ];
                queue.write_buffer(&s.params, 0, bytemuck::cast_slice(&params));
            };
            let bind = |pipeline: &wgpu::ComputePipeline, buffers: &[(u32, &wgpu::Buffer)]| {
                let entries = buffers
                    .iter()
                    .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect::<Vec<_>>();
                raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU convex hull bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            };
            let extremes_group = |pipeline, directions| {
                bind(
                    pipeline,
                    &[
                        (0, &s.params),
                        (1, coords),
                        (2, directions),
                        (3, &s.partials),
                        (8, &s.counters),
                        (12, &s.candidates),
                    ],
                )
            };
            let variant = self.classify_variant.load(Ordering::Relaxed);
            let (classify_coarse, classify_fine) = match variant
                .checked_sub(1)
                .and_then(|at| self.classify_variants.get(at))
            {
                Some((coarse, fine)) => (coarse, fine),
                None => (&self.classify_coarse, &self.classify_fine),
            };
            let coarse_group = extremes_group(&self.extremes_partial, &self.coarse_directions);
            let fine_group = extremes_group(&self.extremes_partial_fine, &self.fine_directions);
            let reduce_group = bind(
                &self.extremes_reduce,
                &[(0, &s.params), (3, &s.partials), (4, &s.extremes)],
            );
            let insert_group = bind(
                &self.dedupe_insert,
                &[
                    (0, &s.params),
                    (1, coords),
                    (5, &s.table),
                    (6, &s.first),
                    (7, &s.slots),
                    (8, &s.counters),
                ],
            );
            let list_group = bind(
                &self.dedupe_list,
                &[
                    (0, &s.params),
                    (6, &s.first),
                    (7, &s.slots),
                    (8, &s.counters),
                    (9, &s.duplicates),
                ],
            );
            let classify_group = |pipeline| {
                bind(
                    pipeline,
                    &[
                        (0, &s.params),
                        (1, coords),
                        (8, &s.counters),
                        (10, &s.faces),
                        (11, &s.survivors),
                        (12, &s.candidates),
                    ],
                )
            };
            let classify_coarse_group = classify_group(classify_coarse);
            let classify_fine_group = classify_group(classify_fine);
            let dispatch = |pass: &mut wgpu::ComputePass, pipeline, group, size: (usize, usize)| {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(size.0 as u32, size.1 as u32, 1);
            };

            // Round trip 1: coarse extreme points (and the duplicate table).
            write_params(COARSE_DIRECTIONS, coarse_groups.0, 0, [1.0; 3]);
            let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU convex hull coarse extremes"),
            });
            encoder.clear_buffer(&s.counters, 0, None);
            if need_duplicates {
                encoder.clear_buffer(&s.table, 0, Some(table_slots as u64 * 4));
                encoder.clear_buffer(&s.first, 0, Some(table_slots as u64 * 4));
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let extremes = (chunk_count, COARSE_DIRECTIONS / 256);
                dispatch(&mut pass, &self.extremes_partial, &coarse_group, extremes);
                let reduce = (COARSE_DIRECTIONS / 256, 1);
                dispatch(&mut pass, &self.extremes_reduce, &reduce_group, reduce);
                if need_duplicates {
                    dispatch(&mut pass, &self.dedupe_insert, &insert_group, groups);
                    dispatch(&mut pass, &self.dedupe_list, &list_group, groups);
                }
            }
            let coarse_bytes = (COARSE_DIRECTIONS * 4) as u64;
            encoder.copy_buffer_to_buffer(&s.extremes, 0, &s.small_readback, 0, coarse_bytes);
            let submission = queue.submit([encoder.finish()]);
            let small = s.small_readback.slice(..coarse_bytes);
            let receiver = map_read(&small);
            // Overlaps the GPU: only finite coordinates within 2^60 are
            // served; the bounding box detects anisotropic inputs.
            let (in_range, low, high) = range_and_bounds(points);
            self.finish(submission, [receiver]).await?;
            let mut coarse_extremes = read_words(&small)?;
            s.small_readback.unmap();
            if !in_range {
                return Ok(None);
            }
            // Thin or stretched inputs: every kernel scales the axes by exact
            // powers of two that even out the box (raw scores would pick only
            // points along the long axes, and f32 margins, which grow with
            // the long axes, would certify almost nothing). The scaling is a
            // linear bijection and exact in f32, so it keeps every test exact.
            let scale = axis_scales(low, high);
            if scale != [1.0; 3] {
                write_params(COARSE_DIRECTIONS, coarse_groups.0, 0, scale);
                let mut encoder = raw.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    let extremes = (chunk_count, COARSE_DIRECTIONS / 256);
                    dispatch(&mut pass, &self.extremes_partial, &coarse_group, extremes);
                    let reduce = (COARSE_DIRECTIONS / 256, 1);
                    dispatch(&mut pass, &self.extremes_reduce, &reduce_group, reduce);
                }
                encoder.copy_buffer_to_buffer(&s.extremes, 0, &s.small_readback, 0, coarse_bytes);
                let submission = queue.submit([encoder.finish()]);
                let receiver = map_read(&small);
                self.finish(submission, [receiver]).await?;
                coarse_extremes = read_words(&small)?;
                s.small_readback.unmap();
            }
            let Some(coarse) = gpu_support::inner_polytope(
                points,
                coarse_extremes.iter().map(|&index| index as usize),
                false,
                scale,
            ) else {
                return Ok(None);
            };
            if coarse.faces.len() > 2 * COARSE_DIRECTIONS {
                return Ok(None);
            }
            let mut faces = coarse.faces.clone();
            faces.resize(2 * COARSE_DIRECTIONS, GpuHullFace::PADDING);
            queue.write_buffer(&s.faces, 0, bytemuck::cast_slice(&faces));

            // Round trip 2: coarse candidates and their fine extreme points.
            write_params(directions, coarse_groups.0, coarse.faces.len(), scale);
            let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU convex hull candidates"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                dispatch(&mut pass, classify_coarse, &classify_coarse_group, coarse_groups);
                let extremes = (chunk_count, directions / 256);
                dispatch(&mut pass, &self.extremes_partial_fine, &fine_group, extremes);
                dispatch(&mut pass, &self.extremes_reduce, &reduce_group, (directions / 256, 1));
            }
            let fine_bytes = (directions * 4) as u64;
            encoder.copy_buffer_to_buffer(&s.extremes, 0, &s.small_readback, 0, fine_bytes);
            encoder.copy_buffer_to_buffer(
                &s.counters,
                0,
                &s.small_readback,
                fine_bytes,
                COUNTERS_BYTES,
            );
            let submission = queue.submit([encoder.finish()]);
            let small = s.small_readback.slice(..fine_bytes + COUNTERS_BYTES);
            let receiver = map_read(&small);
            self.finish(submission, [receiver]).await?;
            let words = read_words(&small)?;
            s.small_readback.unmap();
            let candidate_count = words[directions + 3] as usize;
            if candidate_count > count || words[directions + 2] != 0 {
                return Ok(None);
            }
            let Some(inner) = gpu_support::inner_polytope(
                points,
                words[..directions].iter().map(|&index| index as usize),
                true,
                scale,
            ) else {
                return Ok(None);
            };
            if inner.faces.len() > face_slots {
                return Ok(None);
            }
            let mut faces = inner.faces.clone();
            faces.resize(face_slots, GpuHullFace::PADDING);
            queue.write_buffer(&s.faces, 0, bytemuck::cast_slice(&faces));

            // Round trip 3: fine classification, counts, and speculative list
            // prefixes.
            let fine_groups = grid(candidate_count.div_ceil(1024));
            write_params(directions, fine_groups.0, inner.faces.len(), scale);
            let survivor_hint = self
                .survivor_hint
                .load(Ordering::Relaxed)
                .max(candidate_count / 2)
                .clamp(1, candidate_count.max(1));
            let duplicate_hint = self.duplicate_hint.load(Ordering::Relaxed).clamp(1, count);
            let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU convex hull classification"),
            });
            if candidate_count > 0 {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                dispatch(&mut pass, classify_fine, &classify_fine_group, fine_groups);
            }
            encoder.copy_buffer_to_buffer(&s.counters, 0, &s.small_readback, 0, COUNTERS_BYTES);
            encoder.copy_buffer_to_buffer(
                &s.survivors,
                0,
                &s.survivor_readback,
                0,
                survivor_hint as u64 * 8,
            );
            if need_duplicates {
                encoder.copy_buffer_to_buffer(
                    &s.duplicates,
                    0,
                    &s.duplicate_readback,
                    0,
                    duplicate_hint as u64 * 8,
                );
            }
            let submission = queue.submit([encoder.finish()]);
            let counters_slice = s.small_readback.slice(..COUNTERS_BYTES);
            let survivor_slice = s.survivor_readback.slice(..survivor_hint as u64 * 8);
            let duplicate_slice = s.duplicate_readback.slice(..duplicate_hint as u64 * 8);
            let mut receivers = vec![map_read(&counters_slice), map_read(&survivor_slice)];
            if need_duplicates {
                receivers.push(map_read(&duplicate_slice));
            }
            self.finish(submission, receivers).await?;
            let counters = read_words(&counters_slice)?;
            s.small_readback.unmap();
            let (survivor_count, duplicate_count) = (counters[0] as usize, counters[1] as usize);
            let mut survivors = read_pairs(&survivor_slice, survivor_count.min(survivor_hint))?;
            s.survivor_readback.unmap();
            let mut duplicates = if need_duplicates {
                let list = read_pairs(&duplicate_slice, duplicate_count.min(duplicate_hint))?;
                s.duplicate_readback.unmap();
                Some(list)
            } else {
                None
            };
            self.survivor_hint
                .store(survivor_count + survivor_count / 4 + 1024, Ordering::Relaxed);
            if need_duplicates {
                self.duplicate_hint
                    .store(duplicate_count + duplicate_count / 4 + 1024, Ordering::Relaxed);
            }
            if counters[2] != 0 || survivor_count > candidate_count || duplicate_count > count {
                return Ok(None);
            }

            // Round trip 4, only when a list outgrew its speculative prefix.
            let survivor_rest = survivor_count.saturating_sub(survivor_hint);
            let duplicate_rest = if need_duplicates {
                duplicate_count.saturating_sub(duplicate_hint)
            } else {
                0
            };
            if survivor_rest > 0 || duplicate_rest > 0 {
                let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU convex hull list tails"),
                });
                if survivor_rest > 0 {
                    encoder.copy_buffer_to_buffer(
                        &s.survivors,
                        survivor_hint as u64 * 8,
                        &s.survivor_readback,
                        0,
                        survivor_rest as u64 * 8,
                    );
                }
                if duplicate_rest > 0 {
                    encoder.copy_buffer_to_buffer(
                        &s.duplicates,
                        duplicate_hint as u64 * 8,
                        &s.duplicate_readback,
                        0,
                        duplicate_rest as u64 * 8,
                    );
                }
                let submission = queue.submit([encoder.finish()]);
                let survivor_tail = s.survivor_readback.slice(..survivor_rest.max(1) as u64 * 8);
                let duplicate_tail = s.duplicate_readback.slice(..duplicate_rest.max(1) as u64 * 8);
                let mut receivers = Vec::new();
                if survivor_rest > 0 {
                    receivers.push(map_read(&survivor_tail));
                }
                if duplicate_rest > 0 {
                    receivers.push(map_read(&duplicate_tail));
                }
                self.finish(submission, receivers).await?;
                if survivor_rest > 0 {
                    survivors.extend(read_pairs(&survivor_tail, survivor_rest)?);
                    s.survivor_readback.unmap();
                }
                if duplicate_rest > 0 {
                    if let Some(list) = &mut duplicates {
                        list.extend(read_pairs(&duplicate_tail, duplicate_rest)?);
                    }
                    s.duplicate_readback.unmap();
                }
            }
            self.device.check_device()?;
            #[cfg(not(target_arch = "wasm32"))]
            let disposition = disposition.and_then(|thread| thread.join().ok().flatten());
            #[cfg(target_arch = "wasm32")]
            let disposition = {
                let _ = need_disposition;
                None
            };
            Ok(Some(GpuStages {
                inner,
                survivors,
                duplicates,
                disposition,
            }))
        }
        .await;
        if result.is_ok()
            && let Ok(mut slot) = self.scratch.lock()
            && slot.is_none()
        {
            *slot = Some(scratch);
        }
        result
    }

    async fn finish(
        &self,
        submission: wgpu::SubmissionIndex,
        receivers: impl IntoIterator<Item = MapReceiver>,
    ) -> Result<(), GpuMeshAssetError> {
        #[cfg(not(target_arch = "wasm32"))]
        self.device.finish_polled(submission).await?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        for receiver in receivers {
            receiver
                .await
                .map_err(|_| GpuMeshAssetError::Execution("convex hull map callback dropped".into()))?
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        }
        Ok(())
    }
}

type MapReceiver = oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>;

fn map_read(slice: &wgpu::BufferSlice) -> MapReceiver {
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    receiver
}

fn read_words(slice: &wgpu::BufferSlice) -> Result<Vec<u32>, GpuMeshAssetError> {
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    Ok(bytemuck::cast_slice::<u8, u32>(&bytes).to_vec())
}

fn read_pairs(slice: &wgpu::BufferSlice, len: usize) -> Result<Vec<[u32; 2]>, GpuMeshAssetError> {
    let bytes = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    Ok(bytemuck::cast_slice::<u8, [u32; 2]>(&bytes)[..len].to_vec())
}

/// Copies into a write-only staging view on several threads.
fn parallel_copy(mut target: wgpu::WriteOnly<'_, [u8]>, source: &[u8]) {
    const PIECE: usize = 1 << 20;
    assert_eq!(target.len(), source.len());
    if source.len() <= PIECE {
        target.copy_from_slice(source);
        return;
    }
    // `WriteOnly` slices are not `Send`; share the base address instead.
    let base = target.as_raw_element_ptr().as_ptr() as usize;
    source
        .par_chunks(PIECE)
        .enumerate()
        .for_each(|(piece, bytes)| {
            // SAFETY: `target` is borrowed exclusively for this call and spans
            // `source.len()` writable bytes; the pieces are disjoint and in
            // bounds, and only written, never read.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (base as *mut u8).add(piece * PIECE),
                    bytes.len(),
                );
            }
        });
}

impl Scratch {
    fn new(raw: &wgpu::Device, capacity: usize, table_slots: usize, directions: usize) -> Self {
        let buffer = |label, size: u64, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let copy_dst = wgpu::BufferUsages::COPY_DST;
        let copy_src = wgpu::BufferUsages::COPY_SRC;
        let readback = wgpu::BufferUsages::MAP_READ | copy_dst;
        let lists = capacity as u64 * 8;
        let chunks = capacity.div_ceil(CHUNK).max(1);
        Self {
            capacity,
            table_slots,
            upload: buffer(
                "BoolCompute convex hull points",
                (capacity as u64 * 12).next_multiple_of(16),
                storage | copy_dst,
            ),
            params: buffer(
                "BoolCompute convex hull parameters",
                48,
                wgpu::BufferUsages::UNIFORM | copy_dst,
            ),
            partials: buffer(
                "BoolCompute convex hull extreme partials",
                (chunks * directions.max(COARSE_DIRECTIONS) * 8) as u64,
                storage,
            ),
            extremes: buffer(
                "BoolCompute convex hull extremes",
                (directions * 4) as u64,
                storage | copy_src,
            ),
            table: buffer(
                "BoolCompute convex hull duplicate table",
                table_slots as u64 * 4,
                storage | copy_dst,
            ),
            first: buffer(
                "BoolCompute convex hull first indices",
                table_slots as u64 * 4,
                storage | copy_dst,
            ),
            slots: buffer(
                "BoolCompute convex hull point slots",
                capacity as u64 * 4,
                storage,
            ),
            counters: buffer(
                "BoolCompute convex hull counters",
                COUNTERS_BYTES,
                storage | copy_src | copy_dst,
            ),
            duplicates: buffer("BoolCompute convex hull duplicates", lists, storage | copy_src),
            faces: buffer(
                "BoolCompute convex hull faces",
                (2 * directions.max(COARSE_DIRECTIONS) * std::mem::size_of::<GpuHullFace>())
                    as u64,
                storage | copy_dst,
            ),
            survivors: buffer("BoolCompute convex hull survivors", lists, storage | copy_src),
            candidates: buffer(
                "BoolCompute convex hull candidates",
                capacity as u64 * 4,
                storage,
            ),
            small_readback: buffer(
                "BoolCompute convex hull small readback",
                (directions * 4) as u64 + COUNTERS_BYTES,
                readback,
            ),
            survivor_readback: buffer("BoolCompute convex hull survivor readback", lists, readback),
            duplicate_readback: buffer(
                "BoolCompute convex hull duplicate readback",
                lists,
                readback,
            ),
        }
    }
}

/// Whether every coordinate is finite and within 2^60, and the bounding box.
fn range_and_bounds(points: &[[f32; 3]]) -> (bool, [f32; 3], [f32; 3]) {
    let empty = || (true, [f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    points
        .par_iter()
        .fold(empty, |(in_range, mut low, mut high), point| {
            for axis in 0..3 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
            let served = point
                .iter()
                .all(|value| value.to_bits() & 0x7fff_ffff <= MAX_GPU_COORDINATE_BITS);
            (in_range && served, low, high)
        })
        .reduce(empty, |left, right| {
            (
                left.0 && right.0,
                [0, 1, 2].map(|axis| left.1[axis].min(right.1[axis])),
                [0, 1, 2].map(|axis| left.2[axis].max(right.2[axis])),
            )
        })
}

/// Per-axis scales, exact powers of two at least 1, that bring every box
/// extent within a factor of [`ANISOTROPY`] of the largest; all ones for
/// roughly isotropic boxes. Scaled coordinates stay within 2^60 (the range
/// the f32 tests are certified for) and never underflow.
fn axis_scales(low: [f32; 3], high: [f32; 3]) -> [f64; 3] {
    let extents = [0, 1, 2].map(|axis| f64::from(high[axis]) - f64::from(low[axis]));
    let largest = extents.into_iter().fold(0.0, f64::max);
    if !(largest > 0.0 && largest.is_finite()) {
        return [1.0; 3];
    }
    [0, 1, 2].map(|axis| {
        let extent = extents[axis];
        if !(extent > 0.0) || extent * ANISOTROPY >= largest {
            return 1.0;
        }
        let magnitude = f64::from(low[axis].abs().max(high[axis].abs()));
        let mut exponent = (largest / extent).log2().floor() as i32;
        let limit = 2.0_f64.powi(60);
        while exponent > 0 && magnitude * 2.0_f64.powi(exponent) > limit {
            exponent -= 1;
        }
        2.0_f64.powi(exponent.clamp(0, 100))
    })
}

/// Box extent ratio above which the axes are scaled.
const ANISOTROPY: f64 = 4.0;

/// Unit directions on a Fibonacci sphere.
fn fibonacci_directions(count: usize) -> Vec<[f32; 4]> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|index| {
            let z = 1.0 - 2.0 * (index as f64 + 0.5) / count as f64;
            let radius = (1.0 - z * z).sqrt();
            let angle = golden * index as f64;
            [
                (radius * angle.cos()) as f32,
                (radius * angle.sin()) as f32,
                z as f32,
                0.0,
            ]
        })
        .collect()
}

/// One-shot [`GpuConvexHull::hull_3d`] (compiles the kernels per call).
pub async fn convex_hull_3d_gpu(
    points: &[[f32; 3]],
    options: ConvexHullOptions,
    device: &GpuMeshDevice,
) -> Result<ConvexHull3d, GpuConvexHullError> {
    if points.len() < GPU_MINIMUM_POINTS {
        return Ok(convex_hull_3d(points, options)?);
    }
    GpuConvexHull::new(device)?.hull_3d(points, options).await
}
