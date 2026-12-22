//! GPU-resident face segmentation of a [`GpuMeshAsset`] with the exact
//! partition of [`crate::segmentation::segment_mesh`] and
//! [`crate::segmentation::segment_mesh_from_seeds`]: every source triangle's
//! region (IDs in order of each region's lowest triangle, `None` for
//! unassigned seeded faces), its seed label, the region count and every
//! edge's `traversable` flag (asset edge order equals the CPU edge order).
//!
//! The rich CPU report (f64 angles, boundaries, junctions, diagnostics) stays
//! a CPU materialization; this path produces the partition that report is
//! built on. Topology rules are decided exactly on the GPU. Geometric
//! criteria (dihedral and shading angles, degenerate faces, curvature
//! differences) are evaluated in f32 with rigorous error bounds; an edge the
//! bounds cannot certify is resolved by the CPU's own f64 code
//! ([`crate::segmentation`]) while the partition is waited on, and the
//! GPU passes rerun with those decisions. Results are therefore identical to
//! the CPU for every input the CPU accepts.
//!
//! Seeded growth is a level-synchronous multi-source BFS (one `expand`
//! dispatch per level, ping-pong queues) recorded in batches; the level count of the previous call is
//! reused, so steady-state calls take one submission.
//!
//! Host emit: [`GpuPreparedSegmentation::segment_download_group`] records a
//! bit-packing pass (1 to 32 bits per face, the width predicted from the
//! previous call and checked against the region count) and its readback
//! copy in the same submission, so a steady-state call costs one round trip
//! and a few bits per face of PCIe traffic;
//! [`GpuResidentSegmentation::download`] packs with the exact width after
//! the wait. Both decode exactly on the host.
//!
//! Reject policies (boundary, non-manifold, orientation conflict, duplicate,
//! degenerate, disconnected) need the CPU diagnostics and are refused with
//! [`GpuSegmentationError::UnsupportedPolicy`]; the preserving defaults are
//! supported.
use futures_channel::oneshot;
use thiserror::Error;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use crate::gpu_asset::{GpuMeshAsset, GpuMeshAssetError, GpuMeshDevice};
use crate::segmentation::{
    self, DisconnectedInputPolicy, FaceSegmentationSignals, MeshSegmentation,
    PreparedMeshSegmentation, SegmentationError, SegmentationInputPolicy, SegmentationOptions,
    SegmentationPartition, SegmentationSeed, UnseededFacePolicy,
};

/// Up to this many triangles, [`GpuPreparedSegmentation::segment_download_group`]
/// and [`GpuPreparedSegmentation::segment_download_group_into`] (the GPU->CPU
/// emit) compute the partition on the CPU
/// ([`PreparedMeshSegmentation::partition`], the same value the GPU
/// reproduces), where one GPU submit-and-map round trip costs more than the
/// whole CPU partition. `CRATER_HOST_EMIT_CPU_MAX_TRIANGLES` overrides it at
/// preparation (`0` turns the route off);
/// [`GpuPreparedSegmentation::set_host_emit_route`] turns it off per set. The
/// resident calls always run on the GPU. Measured crossover (RTX 4090,
/// `benchmarks/reports/GPU_SEGMENTATION_SCREEN.md`, wave 16): the CPU route leads at
/// 3,968 triangles (unseeded 0.075 against 0.124 ms, seeded 0.25 against
/// 0.29 ms) and the GPU route at 9,024.
pub const SEGMENTATION_HOST_ROUTE_MAX_TRIANGLES: usize = 4096;

/// The CPU preparation of the host route, and the asset generations its mesh
/// was built from.
struct HostRoute {
    prepared: PreparedMeshSegmentation,
    generations: crate::gpu_asset::GpuMeshGenerations,
}

/// Triangles per root-counting block (`BLOCK` in the shader).
const BLOCK: usize = 1024;
/// Largest block count `scan_blocks` handles in one workgroup.
const MAX_BLOCKS: usize = 1 << 22;
/// Upper bound of the grid-stride BFS dispatch.
const MAX_EXPAND_GROUPS: usize = 256;
/// BFS levels recorded on the first seeded call of a prepared asset.
const INITIAL_LEVELS: u32 = 64;
/// Levels per single-workgroup `expand_local` dispatch (`LOCAL_LEVELS` in
/// the shader); recorded level counts are rounded up to a multiple of it.
const LOCAL_LEVELS: u32 = 64;
/// Largest triangle count whose BFS runs in single-workgroup
/// `expand_local` dispatches on a workgroup copy of the growth state
/// (`LOCAL_FACES` in the shader) instead of one dispatch per level.
const LOCAL_MAX_TRIANGLES: usize = 2048;
const NONE: u32 = u32::MAX;
const FLAG_DIHEDRAL: u32 = 1;
const FLAG_SHADING: u32 = 2;
const FLAG_CURVATURE: u32 = 4;
const FLAG_MATERIAL: u32 = 8;
const FLAG_FEATURE: u32 = 16;
const FLAG_AUTOMATIC: u32 = 32;
const FLAG_SEEDED: u32 = 64;
/// Readback words: uncertain count, region count, then BFS control
/// (frontier counts by level % 3, nonempty levels).
const READBACK_WORDS: u64 = 8;

#[derive(Debug, Error)]
pub enum GpuSegmentationError {
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
    #[error(transparent)]
    Segmentation(#[from] SegmentationError),
    #[error("GPU segmentation does not implement the {policy} reject policy; use the CPU path")]
    UnsupportedPolicy { policy: &'static str },
    #[error("the asset's topology changed after prepare_segmentation")]
    StaleTopology,
}

pub type GpuSegmentationResult<T> = Result<T, GpuSegmentationError>;

/// Downloaded partition; equals the CPU's `faces[i].region`,
/// `faces[i].seed_label` and `diagnostics.region_count` (see
/// [`Self::region`] and [`Self::seed_label`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuSegmentationPartition {
    /// Region per source triangle (`u32::MAX` when unassigned; region IDs
    /// are below the triangle count).
    pub face_regions: Vec<u32>,
    /// Seeded calls: index into [`Self::seed_label_values`] per source
    /// triangle (`u32::MAX` when unassigned; every `u32` is a valid caller
    /// label, so labels are not stored inline). Empty for unseeded calls,
    /// whose labels are all `None`.
    pub seed_label_indices: Vec<u32>,
    /// The distinct seed labels in ascending order.
    pub seed_label_values: Vec<u32>,
    pub region_count: usize,
}

impl GpuSegmentationPartition {
    /// The CPU partition in this form (`seeded` keeps the seed labels).
    pub fn from_segmentation(segmentation: &MeshSegmentation, seeded: bool) -> Self {
        let mut seed_label_values = Vec::new();
        let mut seed_label_indices = Vec::new();
        if seeded {
            seed_label_values = segmentation
                .faces
                .iter()
                .filter_map(|face| face.seed_label)
                .collect();
            seed_label_values.sort_unstable();
            seed_label_values.dedup();
            seed_label_indices = segmentation
                .faces
                .iter()
                .map(|face| match face.seed_label {
                    Some(label) => seed_label_values.binary_search(&label).expect("label") as u32,
                    None => NONE,
                })
                .collect();
        }
        Self {
            face_regions: segmentation
                .faces
                .iter()
                .map(|face| face.region.unwrap_or(NONE))
                .collect(),
            seed_label_indices,
            seed_label_values,
            region_count: segmentation.diagnostics.region_count,
        }
    }

    /// The CPU's prepared partition in this form.
    pub fn from_partition(partition: SegmentationPartition) -> Self {
        Self {
            face_regions: partition.face_regions,
            seed_label_indices: partition.seed_label_indices,
            seed_label_values: partition.seed_label_values,
            region_count: partition.region_count,
        }
    }

    pub fn region(&self, triangle: usize) -> Option<u32> {
        let region = self.face_regions[triangle];
        (region != NONE).then_some(region)
    }

    pub fn seed_label(&self, triangle: usize) -> Option<u32> {
        let index = *self.seed_label_indices.get(triangle)?;
        (index != NONE).then(|| self.seed_label_values[index as usize])
    }

    pub fn assigned_triangles(&self) -> usize {
        self.face_regions.iter().filter(|&&r| r != NONE).count()
    }
}

/// Bits per packed value: the narrowest power-of-two width whose all-ones
/// code (unassigned) lies above every value below `bound`.
fn pack_width(bound: usize) -> u32 {
    [1, 2, 4, 8, 16]
        .into_iter()
        .find(|&width| bound < (1usize << width))
        .unwrap_or(32)
}

/// Packed download: regions, then (seeded) seed ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackLayout {
    region_width: u32,
    /// 0 when unseeded.
    rank_width: u32,
    region_words: u64,
    rank_words: u64,
}

impl PackLayout {
    fn new(triangles: usize, region_width: u32, rank_width: u32) -> Self {
        let words = |width: u32| {
            if width == 0 {
                0
            } else {
                triangles.div_ceil((32 / width) as usize) as u64
            }
        };
        Self {
            region_width,
            rank_width,
            region_words: words(region_width),
            rank_words: words(rank_width),
        }
    }

    fn bytes(&self) -> u64 {
        (self.region_words + self.rank_words) * 4
    }
}

/// Decoded values per parallel chunk (a multiple of every values-per-word).
const DECODE_CHUNK: usize = 1 << 16;

/// Which ranks below `count` occur in `ranks`.
fn used_ranks(ranks: &[u32], count: usize) -> Vec<bool> {
    let mark = |chunk: &[u32]| {
        let mut used = vec![false; count];
        for &rank in chunk {
            if rank != NONE {
                used[rank as usize] = true;
            }
        }
        used
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if ranks.len() > DECODE_CHUNK {
        return ranks.par_chunks(DECODE_CHUNK).map(mark).reduce(
            || vec![false; count],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a |= b);
                a
            },
        );
    }
    mark(ranks)
}

/// Unpacks `count` values of `width` bits; the all-ones code becomes
/// `u32::MAX` and other values pass through `map`.
/// Reuses `out`'s allocation (a stream of calls decodes without page
/// faults).
fn unpack_into(
    words: &[u32],
    width: u32,
    count: usize,
    out: &mut Vec<u32>,
    map: impl Fn(u32) -> u32 + Sync,
) {
    let per = (32 / width) as usize;
    let mask = if width == 32 { NONE } else { (1u32 << width) - 1 };
    out.resize(count, 0);
    let fill = |(index, chunk): (usize, &mut [u32])| {
        let words = &words[index * (DECODE_CHUNK / per)..];
        for (slots, &word) in chunk.chunks_mut(per).zip(words) {
            let mut word = word;
            for slot in slots {
                let value = word & mask;
                word = word.checked_shr(width).unwrap_or(0);
                *slot = if value == mask { NONE } else { map(value) };
            }
        }
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if count > DECODE_CHUNK {
        out.par_chunks_mut(DECODE_CHUNK).enumerate().for_each(fill);
        return;
    }
    out.chunks_mut(DECODE_CHUNK).enumerate().for_each(fill);
}

struct Pipelines {
    face_frames: wgpu::ComputePipeline,
    shading_frames: wgpu::ComputePipeline,
    init_parent: wgpu::ComputePipeline,
    classify_union: wgpu::ComputePipeline,
    classify_neighbors: wgpu::ComputePipeline,
    union_states: wgpu::ComputePipeline,
    fixup_states: wgpu::ComputePipeline,
    fixup_neighbors: wgpu::ComputePipeline,
    init_bfs: wgpu::ComputePipeline,
    seed_init: wgpu::ComputePipeline,
    expand: wgpu::ComputePipeline,
    expand_local: wgpu::ComputePipeline,
    union_seeded: wgpu::ComputePipeline,
    flatten: wgpu::ComputePipeline,
    flatten_seeded: wgpu::ComputePipeline,
    count_roots: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    rank_roots: wgpu::ComputePipeline,
    relabel: wgpu::ComputePipeline,
    pack: wgpu::ComputePipeline,
}

struct BindGroups {
    face_frames: wgpu::BindGroup,
    shading_frames: Option<wgpu::BindGroup>,
    init_parent: wgpu::BindGroup,
    classify_union: wgpu::BindGroup,
    classify_neighbors: wgpu::BindGroup,
    union_states: wgpu::BindGroup,
    init_bfs: wgpu::BindGroup,
    /// One per level phase (level % 6): queue parity and counter slots.
    expand: Vec<wgpu::BindGroup>,
    /// `expand_local` by starting level % 6 (both queues bound fixed).
    expand_local: Vec<wgpu::BindGroup>,
    flatten: wgpu::BindGroup,
    flatten_seeded: wgpu::BindGroup,
    count_roots: wgpu::BindGroup,
    scan_blocks: wgpu::BindGroup,
    rank_roots: wgpu::BindGroup,
    relabel: wgpu::BindGroup,
}

/// One recorded dispatch.
#[derive(Clone)]
struct Step {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// Per-call seed upload (ranked by `(label, triangle)`).
struct SeedState {
    seeds: wgpu::Buffer,
    seed_labels: wgpu::Buffer,
    count: u32,
    labels_by_rank: Vec<u32>,
    seed_init: wgpu::BindGroup,
    union_seeded: wgpu::BindGroup,
}

/// Reusable segmentation buffers and passes for one asset's topology.
pub struct GpuPreparedSegmentation {
    device: GpuMeshDevice,
    topology_generation: u64,
    triangle_count: usize,
    edge_count: usize,
    has_vertex_normals: bool,
    params: wgpu::Buffer,
    signals: wgpu::Buffer,
    edge_out: wgpu::Buffer,
    labels: wgpu::Buffer,
    block_roots: wgpu::Buffer,
    bfs: wgpu::Buffer,
    control: wgpu::Buffer,
    readback: wgpu::Buffer,
    // Kept for per-call bind groups.
    parent: wgpu::Buffer,
    neighbors: wgpu::Buffer,
    queue: wgpu::Buffer,
    edges: wgpu::Buffer,
    edge_incidents: wgpu::Buffer,
    pipelines: Pipelines,
    groups: BindGroups,
    triangles_dispatch: (u32, u32),
    edges_dispatch: (u32, u32),
    blocks_dispatch: (u32, u32),
    expand_dispatch: (u32, u32),
    /// BFS depth of the last seeded call (the next call's level guess).
    last_depth: u32,
    /// The BFS runs in single-workgroup `expand_local` chunks.
    local_bfs: bool,
    seed_state: Option<SeedState>,
    /// Two 256-byte `PackParams` slots (regions, seed ranks).
    pack_params: wgpu::Buffer,
    /// Packed download staging (grown on demand) and its readback.
    packed: Option<(wgpu::Buffer, wgpu::Buffer)>,
    /// Bytes the next submission copies from `packed` to its readback.
    pack_copy_bytes: u64,
    /// Region width of the last emit (the next emit's prediction).
    last_region_width: u32,
    /// Whether emits take the host route (small sets, on by default).
    host_route: bool,
    /// The host route's CPU preparation, built on its first use.
    host: Option<HostRoute>,
}

fn dispatch(limits: &wgpu::Limits, groups: usize) -> GpuSegmentationResult<(u32, u32)> {
    let max = limits.max_compute_workgroups_per_dimension as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "segmentation dispatch dimensions",
            required: y as u64,
            limit: max as u64,
        }
        .into());
    }
    Ok((x as u32, y as u32))
}

fn check_binding(limits: &wgpu::Limits, bytes: u64, resource: &'static str) -> GpuSegmentationResult<()> {
    let limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    if bytes > limit {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required: bytes,
            limit,
        }
        .into());
    }
    Ok(())
}

impl GpuMeshDevice {
    /// Prepares segmentation of `asset`'s fixed topology. Positions,
    /// normals, criteria, signals and seeds may change between calls.
    pub fn prepare_segmentation(
        &self,
        asset: &GpuMeshAsset,
    ) -> GpuSegmentationResult<GpuPreparedSegmentation> {
        self.check_device()?;
        let triangle_count = asset.triangle_count();
        let edge_count = asset.incidence().edges().len();
        if triangle_count == 0 || edge_count == 0 {
            return Err(GpuMeshAssetError::EmptyTopology.into());
        }
        let blocks = triangle_count.div_ceil(BLOCK);
        if blocks > MAX_BLOCKS
            || u32::try_from(triangle_count * 3).is_err()
            || u32::try_from(edge_count * 2 + 1).is_err()
        {
            return Err(GpuMeshAssetError::IndexCapacity.into());
        }
        let limits = self.raw_limits();
        let t = triangle_count as u64;
        let e = edge_count as u64;
        check_binding(limits, t * 16, "segmentation face frames")?;
        check_binding(limits, t * 12, "segmentation signals and neighbors")?;
        check_binding(limits, (2 * e + 1) * 4, "segmentation edge states")?;
        check_binding(limits, t * 8, "segmentation growth state")?;
        let device = self.raw_device();
        let storage = |label, size: u64, extra| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let none = wgpu::BufferUsages::empty();
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let faces = storage("BoolCompute segmentation face frames", t * 16, none);
        let has_vertex_normals = asset.normal_attribute_buffer().is_some();
        let shading = storage(
            "BoolCompute segmentation shading frames",
            if has_vertex_normals { t * 16 } else { 16 },
            none,
        );
        let signals = storage("BoolCompute segmentation signals", t * 12, copy);
        if let Some(materials) = asset.triangle_materials() {
            self.raw_queue()
                .write_buffer(&signals, t * 8, bytemuck::cast_slice(materials));
        }
        let edge_out = storage("BoolCompute segmentation edge states", (2 * e + 1) * 4, copy);
        let parent = storage("BoolCompute segmentation parents", t * 4, none);
        let labels = storage("BoolCompute segmentation regions", t * 4, copy);
        // Exact size: `arrayLength(&block_roots)` is the block count + 1.
        let block_roots = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute segmentation block roots"),
            size: (blocks as u64 + 1) * 4,
            usage: wgpu::BufferUsages::STORAGE | copy,
            mapped_at_creation: false,
        });
        let neighbors = storage("BoolCompute segmentation neighbors", t * 12, none);
        let bfs = storage("BoolCompute segmentation growth", t * 8, copy);
        let queue = storage("BoolCompute segmentation queue", t * 4, none);
        let next_queue = storage("BoolCompute segmentation next queue", t * 4, none);
        let control = storage("BoolCompute segmentation BFS control", 32, copy);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute segmentation parameters"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute segmentation readback"),
            size: READBACK_WORDS * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU segmentation shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_segmentation.wgsl").into()),
        });
        let pipeline = |entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU segmentation pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = Pipelines {
            face_frames: pipeline("face_frames"),
            shading_frames: pipeline("shading_frames"),
            init_parent: pipeline("init_parent"),
            classify_union: pipeline("classify_union"),
            classify_neighbors: pipeline("classify_neighbors"),
            union_states: pipeline("union_states"),
            fixup_states: pipeline("fixup_states"),
            fixup_neighbors: pipeline("fixup_neighbors"),
            init_bfs: pipeline("init_bfs"),
            seed_init: pipeline("seed_init"),
            expand: pipeline("expand"),
            expand_local: pipeline("expand_local"),
            union_seeded: pipeline("union_seeded"),
            flatten: pipeline("flatten"),
            flatten_seeded: pipeline("flatten_seeded"),
            count_roots: pipeline("count_roots"),
            scan_blocks: pipeline("scan_blocks"),
            rank_roots: pipeline("rank_roots"),
            relabel: pipeline("relabel"),
            pack: pipeline("pack"),
        };
        let pack_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute segmentation pack parameters"),
            size: 512,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = |pipeline: &wgpu::ComputePipeline, buffers: &[(u32, &wgpu::Buffer)]| {
            bind_group(device, pipeline, buffers)
        };
        let positions = asset.position_buffer();
        let triangles = asset.triangle_buffer();
        let edges = asset.edge_buffer();
        let incidents = asset.edge_incident_buffer();
        let classify_common = [
            (1, triangles),
            (2, edges),
            (3, incidents),
            (4, &params),
            (5, &faces),
            (6, &shading),
            (8, &signals),
            (9, &edge_out),
        ];
        let with = |extra: (u32, &wgpu::Buffer)| -> Vec<(u32, wgpu::Buffer)> {
            classify_common
                .iter()
                .map(|&(binding, buffer)| (binding, buffer.clone()))
                .chain([(extra.0, extra.1.clone())])
                .collect()
        };
        // Level phases (level % 6) for `expand` / `expand_local`.
        let phases: Vec<wgpu::Buffer> = (0..6u32)
            .map(|phase| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute segmentation BFS phase"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.raw_queue().write_buffer(&buffer, 0, &phase.to_le_bytes());
                buffer
            })
            .collect();
        let groups = BindGroups {
            face_frames: bind(
                &pipelines.face_frames,
                &[(0, positions), (1, triangles), (4, &params), (5, &faces)],
            ),
            shading_frames: asset.normal_attribute_buffer().map(|normals| {
                bind(
                    &pipelines.shading_frames,
                    &[(1, triangles), (4, &params), (6, &shading), (7, normals)],
                )
            }),
            init_parent: bind(
                &pipelines.init_parent,
                &[(4, &params), (9, &edge_out), (10, &parent)],
            ),
            classify_union: bind(
                &pipelines.classify_union,
                &owned_refs(&with((10, &parent))),
            ),
            classify_neighbors: bind(
                &pipelines.classify_neighbors,
                &owned_refs(&with((13, &neighbors))),
            ),
            union_states: bind(
                &pipelines.union_states,
                &[
                    (2, edges),
                    (3, incidents),
                    (4, &params),
                    (9, &edge_out),
                    (10, &parent),
                ],
            ),
            init_bfs: bind(&pipelines.init_bfs, &[(4, &params), (14, &bfs)]),
            expand: (0..6u32)
                .zip(&phases)
                .map(|(phase, phase_buffer)| {
                    let (input, output) = if phase % 2 == 0 {
                        (&queue, &next_queue)
                    } else {
                        (&next_queue, &queue)
                    };
                    bind(
                        &pipelines.expand,
                        &[
                            (4, &params),
                            (13, &neighbors),
                            (14, &bfs),
                            (15, input),
                            (16, &control),
                            (20, phase_buffer),
                            (21, output),
                        ],
                    )
                })
                .collect(),
            expand_local: phases
                .iter()
                .map(|phase_buffer| {
                    bind(
                        &pipelines.expand_local,
                        &[
                            (4, &params),
                            (13, &neighbors),
                            (14, &bfs),
                            (15, &queue),
                            (16, &control),
                            (20, phase_buffer),
                            (21, &next_queue),
                        ],
                    )
                })
                .collect(),
            flatten: bind(
                &pipelines.flatten,
                &[(4, &params), (10, &parent), (11, &labels)],
            ),
            flatten_seeded: bind(
                &pipelines.flatten_seeded,
                &[(4, &params), (10, &parent), (11, &labels), (14, &bfs)],
            ),
            count_roots: bind(
                &pipelines.count_roots,
                &[(4, &params), (11, &labels), (12, &block_roots)],
            ),
            scan_blocks: bind(&pipelines.scan_blocks, &[(12, &block_roots)]),
            rank_roots: bind(
                &pipelines.rank_roots,
                &[(4, &params), (10, &parent), (11, &labels), (12, &block_roots)],
            ),
            relabel: bind(
                &pipelines.relabel,
                &[(4, &params), (10, &parent), (11, &labels)],
            ),
        };
        Ok(GpuPreparedSegmentation {
            device: self.clone(),
            topology_generation: asset.generations().topology,
            triangle_count,
            edge_count,
            has_vertex_normals,
            params,
            signals,
            edge_out,
            labels,
            block_roots,
            bfs,
            control,
            readback,
            parent,
            neighbors,
            queue,
            edges: edges.clone(),
            edge_incidents: incidents.clone(),
            pipelines,
            groups,
            triangles_dispatch: dispatch(limits, triangle_count.div_ceil(256))?,
            edges_dispatch: dispatch(limits, edge_count.div_ceil(256))?,
            blocks_dispatch: dispatch(limits, blocks)?,
            expand_dispatch: (
                triangle_count.div_ceil(256).clamp(1, MAX_EXPAND_GROUPS) as u32,
                1,
            ),
            last_depth: INITIAL_LEVELS,
            local_bfs: triangle_count <= LOCAL_MAX_TRIANGLES,
            seed_state: None,
            pack_params,
            packed: None,
            pack_copy_bytes: 0,
            last_region_width: 32,
            host_route: crate::gpu_host_emit::sealed::host_route_fits(
                triangle_count,
                SEGMENTATION_HOST_ROUTE_MAX_TRIANGLES,
            ),
            host: None,
        })
    }
}

fn bind_group(
    device: &wgpu::Device,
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
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("BoolCompute GPU segmentation bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn owned_refs(entries: &[(u32, wgpu::Buffer)]) -> Vec<(u32, &wgpu::Buffer)> {
    entries.iter().map(|(binding, buffer)| (*binding, buffer)).collect()
}

fn sized_binding(buffer: &wgpu::Buffer, bytes: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset: 0,
        size: wgpu::BufferSize::new(bytes),
    })
}

/// Validated, GPU-encodable form of one request.
struct Request<'s> {
    signals: FaceSegmentationSignals<'s>,
    options: SegmentationOptions,
    flags: u32,
    params: [u32; 8],
    /// Distinct seeds as (triangle, rank), and labels by rank.
    ranked: Option<(Vec<[u32; 2]>, Vec<u32>)>,
}

fn unsupported(options: &SegmentationOptions) -> Option<&'static str> {
    let reject = SegmentationInputPolicy::Reject;
    if options.boundary_policy == reject {
        Some("boundary")
    } else if options.non_manifold_policy == reject {
        Some("non-manifold")
    } else if options.orientation_conflict_policy == reject {
        Some("orientation-conflict")
    } else if options.duplicate_policy == reject {
        Some("duplicate")
    } else if options.degenerate_policy == reject {
        Some("degenerate")
    } else if options.disconnected_policy == DisconnectedInputPolicy::Reject {
        Some("disconnected")
    } else {
        None
    }
}

/// f32 storage of an f64 curvature, or NaN bits where f32 cannot hold it
/// within its relative rounding (the shader then defers to the CPU).
fn curvature_bits(value: f64) -> u32 {
    let magnitude = value.abs();
    if magnitude > 1.0e37 || (value != 0.0 && magnitude < 1.0e-30) {
        0x7fc0_0000
    } else {
        (value as f32).to_bits()
    }
}

impl GpuPreparedSegmentation {
    fn request<'s>(
        &self,
        asset: &GpuMeshAsset,
        signals: FaceSegmentationSignals<'s>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> GpuSegmentationResult<Request<'s>> {
        self.device.check_device()?;
        if asset.generations().topology != self.topology_generation
            || asset.triangle_count() != self.triangle_count
            || asset.incidence().edges().len() != self.edge_count
        {
            return Err(GpuSegmentationError::StaleTopology);
        }
        segmentation::validate_request(
            asset.vertex_count(),
            asset.triangle_count(),
            asset.attributes().normals.is_some(),
            signals,
            seeds,
            options,
        )?;
        if let Some(policy) = unsupported(&options) {
            return Err(GpuSegmentationError::UnsupportedPolicy { policy });
        }
        let criteria = options.criteria;
        let mut flags = 0;
        let mut angles = [0.0_f32; 4];
        if let Some(limit) = criteria.max_dihedral_angle_radians {
            flags |= FLAG_DIHEDRAL;
            angles[0] = limit.cos() as f32;
            angles[1] = limit.sin() as f32;
        }
        if let Some(limit) = criteria.max_shading_normal_angle_radians {
            if !self.has_vertex_normals {
                return Err(SegmentationError::MissingVertexNormals.into());
            }
            flags |= FLAG_SHADING;
            angles[2] = limit.cos() as f32;
            angles[3] = limit.sin() as f32;
        }
        let mut curvature_limit = 0.0_f32;
        if let (Some(limit), Some(_)) = (criteria.max_curvature_difference, signals.curvature) {
            flags |= FLAG_CURVATURE;
            curvature_limit = limit.min(1.0e38) as f32;
        }
        if criteria.preserve_material_boundaries && asset.triangle_materials().is_some() {
            flags |= FLAG_MATERIAL;
        }
        if criteria.preserve_feature_boundaries && signals.feature_labels.is_some() {
            flags |= FLAG_FEATURE;
        }
        if options.unseeded_face_policy == UnseededFacePolicy::AutomaticRegions {
            flags |= FLAG_AUTOMATIC;
        }
        let ranked = if seeds.is_empty() {
            None
        } else {
            flags |= FLAG_SEEDED;
            let mut ordered: Vec<(u32, u32)> = seeds
                .iter()
                .map(|seed| (seed.label, seed.source_triangle))
                .collect();
            ordered.sort_unstable();
            ordered.dedup();
            let ranked: Vec<[u32; 2]> = ordered
                .iter()
                .enumerate()
                .map(|(rank, &(_, triangle))| [triangle, rank as u32])
                .collect();
            let labels = ordered.iter().map(|&(label, _)| label).collect();
            Some((ranked, labels))
        };
        let params = [
            angles[0].to_bits(),
            angles[1].to_bits(),
            angles[2].to_bits(),
            angles[3].to_bits(),
            curvature_limit.to_bits(),
            flags,
            self.triangle_count as u32,
            self.edge_count as u32,
        ];
        Ok(Request {
            signals,
            options,
            flags,
            params,
            ranked,
        })
    }

    /// Uploads parameters, signals and seeds of `request`.
    fn upload(&mut self, request: &Request<'_>) {
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&request.params));
        let t = self.triangle_count as u64;
        if request.flags & FLAG_FEATURE != 0
            && let Some(values) = request.signals.feature_labels
        {
            queue.write_buffer(&self.signals, 0, bytemuck::cast_slice(values));
        }
        if request.flags & FLAG_CURVATURE != 0
            && let Some(values) = request.signals.curvature
        {
            let bits: Vec<u32> = values.iter().map(|&value| curvature_bits(value)).collect();
            queue.write_buffer(&self.signals, t * 4, bytemuck::cast_slice(&bits));
        }
        if let Some((ranked, labels_by_rank)) = &request.ranked {
            let count = ranked.len() as u64;
            let fits = self
                .seed_state
                .as_ref()
                .is_some_and(|state| state.seeds.size() >= count * 8);
            if !fits {
                let device = self.device.raw_device();
                let capacity = count.next_power_of_two().max(4);
                let make = |label, size| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                };
                let seeds = make("BoolCompute segmentation seeds", capacity * 8);
                let seed_labels = make("BoolCompute segmentation seed labels", capacity * 4);
                let union_seeded = bind_group(
                    device,
                    &self.pipelines.union_seeded,
                    &[
                        (4, &self.params),
                        (10, &self.parent),
                        (13, &self.neighbors),
                        (14, &self.bfs),
                        (18, &seed_labels),
                    ],
                );
                // Placeholder; rebuilt below with the exact seed count.
                let seed_init = union_seeded.clone();
                self.seed_state = Some(SeedState {
                    seeds,
                    seed_labels,
                    count: 0,
                    labels_by_rank: Vec::new(),
                    seed_init,
                    union_seeded,
                });
            }
            let state = self.seed_state.as_mut().expect("seed buffers");
            queue.write_buffer(&state.seeds, 0, bytemuck::cast_slice(ranked));
            queue.write_buffer(&state.seed_labels, 0, bytemuck::cast_slice(labels_by_rank));
            if state.count != ranked.len() as u32 || !fits {
                // `arrayLength(&seeds)` is the distinct seed count.
                let device = self.device.raw_device();
                state.seed_init = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU segmentation seed bind group"),
                    layout: &self.pipelines.seed_init.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 14,
                            resource: self.bfs.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 15,
                            resource: self.queue.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 16,
                            resource: self.control.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 17,
                            resource: sized_binding(&state.seeds, count * 8),
                        },
                    ],
                });
                state.count = ranked.len() as u32;
            }
            state.labels_by_rank.clone_from(labels_by_rank);
        }
    }

    fn step(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        dispatch: (u32, u32),
    ) -> Step {
        Step {
            pipeline: pipeline.clone(),
            bind_group: bind_group.clone(),
            dispatch,
        }
    }

    /// Levels `first..first + levels`. Small meshes record whole
    /// `LOCAL_LEVELS` chunks of single-workgroup levels (`levels` is then a
    /// multiple of it, see [`Self::level_count`]).
    fn bfs_levels(&self, first: u32, levels: u32, steps: &mut Vec<Step>) {
        let p = &self.pipelines;
        let g = &self.groups;
        if self.local_bfs {
            debug_assert_eq!(levels % LOCAL_LEVELS, 0);
            for level in (first..first + levels).step_by(LOCAL_LEVELS as usize) {
                let group = &g.expand_local[(level % 6) as usize];
                steps.push(self.step(&p.expand_local, group, (1, 1)));
            }
            return;
        }
        for level in first..first + levels {
            let group = &g.expand[(level % 6) as usize];
            steps.push(self.step(&p.expand, group, self.expand_dispatch));
        }
    }

    /// The level count to record for at least `levels` levels.
    fn level_count(&self, levels: u32) -> u32 {
        if self.local_bfs {
            levels.div_ceil(LOCAL_LEVELS).max(1) * LOCAL_LEVELS
        } else {
            levels
        }
    }

    fn region_steps(&self, seeded: bool, steps: &mut Vec<Step>) {
        let p = &self.pipelines;
        let g = &self.groups;
        if seeded {
            let state = self.seed_state.as_ref().expect("seed buffers");
            steps.push(self.step(&p.union_seeded, &state.union_seeded, self.triangles_dispatch));
            steps.push(self.step(&p.flatten_seeded, &g.flatten_seeded, self.triangles_dispatch));
        } else {
            steps.push(self.step(&p.flatten, &g.flatten, self.triangles_dispatch));
        }
        steps.push(self.step(&p.count_roots, &g.count_roots, self.blocks_dispatch));
        steps.push(self.step(&p.scan_blocks, &g.scan_blocks, (1, 1)));
        steps.push(self.step(&p.rank_roots, &g.rank_roots, self.blocks_dispatch));
        steps.push(self.step(&p.relabel, &g.relabel, self.triangles_dispatch));
    }

    fn seed_steps(&self, levels: u32, steps: &mut Vec<Step>) {
        let p = &self.pipelines;
        let g = &self.groups;
        let state = self.seed_state.as_ref().expect("seed buffers");
        steps.push(self.step(&p.init_bfs, &g.init_bfs, self.triangles_dispatch));
        steps.push(self.step(
            &p.seed_init,
            &state.seed_init,
            (state.count.div_ceil(256).max(1), 1),
        ));
        self.bfs_levels(0, levels, steps);
    }

    /// Every pass of a fresh call.
    fn full_steps(&self, flags: u32) -> Vec<Step> {
        let p = &self.pipelines;
        let g = &self.groups;
        let seeded = flags & FLAG_SEEDED != 0;
        let mut steps = vec![
            self.step(&p.init_parent, &g.init_parent, self.triangles_dispatch),
            self.step(&p.face_frames, &g.face_frames, self.triangles_dispatch),
        ];
        if flags & FLAG_SHADING != 0 {
            let group = g.shading_frames.as_ref().expect("vertex normals");
            steps.push(self.step(&p.shading_frames, group, self.triangles_dispatch));
        }
        if seeded {
            steps.push(self.step(&p.classify_neighbors, &g.classify_neighbors, self.edges_dispatch));
            self.seed_steps(self.last_depth, &mut steps);
        } else {
            steps.push(self.step(&p.classify_union, &g.classify_union, self.edges_dispatch));
        }
        self.region_steps(seeded, &mut steps);
        steps
    }

    /// Pack passes for `layout`; the next submission also copies the packed
    /// words to the packed readback.
    fn pack_steps(&mut self, layout: PackLayout) -> GpuSegmentationResult<Vec<Step>> {
        let bytes = layout.bytes().max(16);
        let device = self.device.raw_device();
        if self.packed.as_ref().is_none_or(|(packed, _)| packed.size() < bytes) {
            let create = |label, usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes,
                    usage,
                    mapped_at_creation: false,
                })
            };
            self.packed = Some((
                create(
                    "BoolCompute segmentation packed download",
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                ),
                create(
                    "BoolCompute segmentation packed readback",
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                ),
            ));
        }
        let (packed, _) = self.packed.as_ref().expect("packed buffers");
        let n = self.triangle_count as u32;
        let limits = self.device.raw_limits();
        let slots = [
            (layout.region_width, &self.labels, 0, 0, layout.region_words),
            (layout.rank_width, &self.bfs, n, layout.region_words as u32, layout.rank_words),
        ];
        let mut steps = Vec::with_capacity(2);
        for (slot, (width, source, source_offset, target_offset, words)) in
            slots.into_iter().enumerate()
        {
            if width == 0 {
                continue;
            }
            let offset = slot as u64 * 256;
            self.device.raw_queue().write_buffer(
                &self.pack_params,
                offset,
                bytemuck::cast_slice(&[n, width, source_offset, target_offset]),
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute segmentation pack"),
                layout: &self.pipelines.pack.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 22,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.pack_params,
                            offset,
                            size: wgpu::BufferSize::new(16),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 23,
                        resource: source.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: packed.as_entire_binding(),
                    },
                ],
            });
            steps.push(Step {
                pipeline: self.pipelines.pack.clone(),
                bind_group,
                dispatch: dispatch(limits, (words as usize).div_ceil(256))?,
            });
        }
        self.pack_copy_bytes = layout.bytes();
        Ok(steps)
    }

    /// Maps the packed readback (its copy already submitted) and decodes it.
    async fn decode_packed(
        &self,
        layout: PackLayout,
        labels_by_rank: &[u32],
        region_count: usize,
        submission: Option<wgpu::SubmissionIndex>,
        partition: &mut GpuSegmentationPartition,
    ) -> GpuSegmentationResult<()> {
        let (_, readback) = self.packed.as_ref().expect("packed buffers");
        let words = read_words(&self.device, readback, layout.bytes(), submission).await?;
        let n = self.triangle_count;
        let (regions, ranks) = words.split_at(layout.region_words as usize);
        let GpuSegmentationPartition {
            face_regions,
            seed_label_indices,
            seed_label_values,
            region_count: partition_regions,
        } = partition;
        *partition_regions = region_count;
        unpack_into(regions, layout.region_width, n, face_regions, |region| region);
        // Ranks are ordered by (label, triangle): labels_by_rank ascends.
        // Only labels some triangle carries are kept (as on the CPU).
        seed_label_values.clear();
        if layout.rank_width == 0 {
            seed_label_indices.clear();
        } else {
            unpack_into(ranks, layout.rank_width, n, seed_label_indices, |rank| rank);
            let used = used_ranks(seed_label_indices, labels_by_rank.len());
            let mut index_by_rank = vec![NONE; labels_by_rank.len()];
            for (rank, &label) in labels_by_rank.iter().enumerate() {
                if !used[rank] {
                    continue;
                }
                if seed_label_values.last() != Some(&label) {
                    seed_label_values.push(label);
                }
                index_by_rank[rank] = seed_label_values.len() as u32 - 1;
            }
            let remap = |slot: &mut u32| {
                if *slot != NONE {
                    *slot = index_by_rank[*slot as usize];
                }
            };
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            if n > DECODE_CHUNK {
                seed_label_indices.par_iter_mut().for_each(remap);
            } else {
                seed_label_indices.iter_mut().for_each(remap);
            }
            #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
            seed_label_indices.iter_mut().for_each(remap);
        }
        Ok(())
    }

    fn copy_readback(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.edge_out, 0, &self.readback, 0, 4);
        encoder.copy_buffer_to_buffer(
            &self.block_roots,
            self.block_roots.size() - 4,
            &self.readback,
            4,
            4,
        );
        encoder.copy_buffer_to_buffer(&self.control, 0, &self.readback, 8, 16);
        if self.pack_copy_bytes != 0 {
            let (packed, readback) = self.packed.as_ref().expect("packed buffers");
            encoder.copy_buffer_to_buffer(packed, 0, readback, 0, self.pack_copy_bytes);
        }
    }

    /// Records the members' step lists stage by stage in one compute pass
    /// (members' buffers are disjoint), then their readback copies, and
    /// submits once.
    fn submit(
        device: &GpuMeshDevice,
        members: &[(&GpuPreparedSegmentation, Vec<Step>)],
    ) -> wgpu::SubmissionIndex {
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU segmentation"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU segmentation"),
                timestamp_writes: None,
            });
            let stages = members.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
            for stage in 0..stages {
                for step in members.iter().filter_map(|(_, s)| s.get(stage)) {
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, &step.bind_group, &[]);
                    pass.dispatch_workgroups(step.dispatch.0, step.dispatch.1, 1);
                }
            }
        }
        for (member, _) in members {
            member.copy_readback(&mut encoder);
        }
        device.raw_queue().submit([encoder.finish()])
    }

    /// Unseeded segmentation ([`segmentation::segment_mesh`]) into the
    /// resident region buffer, in one submission. Undecidable edges, if
    /// any, are resolved while waiting.
    pub fn segment_resident<'a>(
        &'a mut self,
        asset: &'a GpuMeshAsset,
        signals: FaceSegmentationSignals<'a>,
        options: SegmentationOptions,
    ) -> GpuSegmentationResult<GpuResidentSegmentation<'a>> {
        let mut outputs = Self::segment_resident_group([(self, asset)], signals, &[], options)?;
        Ok(outputs.pop().expect("one member"))
    }

    /// Seeded segmentation ([`segmentation::segment_mesh_from_seeds`]).
    pub fn segment_from_seeds_resident<'a>(
        &'a mut self,
        asset: &'a GpuMeshAsset,
        signals: FaceSegmentationSignals<'a>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> GpuSegmentationResult<GpuResidentSegmentation<'a>> {
        let mut outputs = Self::segment_resident_group([(self, asset)], signals, seeds, options)?;
        Ok(outputs.pop().expect("one member"))
    }

    /// The same request for several prepared assets in ONE submission
    /// (empty `seeds` is unseeded segmentation).
    pub fn segment_resident_group<'a>(
        members: impl IntoIterator<Item = (&'a mut GpuPreparedSegmentation, &'a GpuMeshAsset)>,
        signals: FaceSegmentationSignals<'a>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> GpuSegmentationResult<Vec<GpuResidentSegmentation<'a>>> {
        Self::record_group(members, signals, seeds, options, false)
    }

    /// Segmentation emitted to host memory (empty `seeds` is unseeded):
    /// [`Self::segment_resident_group`] plus a packed download recorded in
    /// the same submission, then [`GpuResidentSegmentation::download_group`].
    /// Steady-state calls take one round trip.
    ///
    /// When every member is at most [`SEGMENTATION_HOST_ROUTE_MAX_TRIANGLES`]
    /// triangles (and its route is on), the partitions are computed on the
    /// CPU instead, with the same validation, errors and values.
    pub async fn segment_download_group<'a>(
        members: impl IntoIterator<Item = (&'a mut GpuPreparedSegmentation, &'a GpuMeshAsset)>,
        signals: FaceSegmentationSignals<'a>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> GpuSegmentationResult<Vec<GpuSegmentationPartition>> {
        let mut members: Vec<_> = members.into_iter().collect();
        if let Some(partitions) = Self::host_group(&mut members, signals, seeds, options) {
            return partitions;
        }
        let outputs = Self::segment_emit_group(members, signals, seeds, options)?;
        GpuResidentSegmentation::download_group(outputs).await
    }

    /// Whether emits of this set compute small partitions on the CPU (see
    /// [`SEGMENTATION_HOST_ROUTE_MAX_TRIANGLES`]; on by default when the set
    /// is small enough) or always run on the GPU.
    pub fn set_host_emit_route(&mut self, enabled: bool) {
        self.host_route = enabled
            && crate::gpu_host_emit::sealed::host_route_fits(
                self.triangle_count,
                SEGMENTATION_HOST_ROUTE_MAX_TRIANGLES,
            );
    }

    /// Whether emits of this set take the CPU route (see
    /// [`Self::set_host_emit_route`]).
    pub fn host_emit_route(&self) -> bool {
        self.host_route
    }

    /// The host route of a group: `None` when some member takes the GPU
    /// (its route is off, or its CPU preparation cannot be built).
    fn host_group(
        members: &mut [(&mut GpuPreparedSegmentation, &GpuMeshAsset)],
        signals: FaceSegmentationSignals<'_>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> Option<GpuSegmentationResult<Vec<GpuSegmentationPartition>>> {
        if members.is_empty() || !members.iter().all(|(member, _)| member.host_route) {
            return None;
        }
        // The GPU path's checks and errors, in its order: device, group
        // members, then every member's request.
        let device = members[0].0.device.clone();
        if let Err(error) = device.check_device() {
            return Some(Err(error.into()));
        }
        if let Some(index) = members
            .iter()
            .position(|(member, _)| !member.device.same_device(&device))
        {
            return Some(Err(GpuMeshAssetError::ForeignGroupMember { index }.into()));
        }
        for (member, asset) in members.iter() {
            if let Err(error) = member.request(asset, signals, seeds, options) {
                return Some(Err(error));
            }
        }
        for (member, asset) in members.iter_mut() {
            if !member.ensure_host(asset) {
                return None;
            }
        }
        Some(
            members
                .iter()
                .map(|(member, _)| {
                    let prepared = &member.host.as_ref().expect("host preparation").prepared;
                    let partition = if seeds.is_empty() {
                        prepared.partition(signals, options)
                    } else {
                        prepared.partition_from_seeds(signals, seeds, options)
                    }?;
                    Ok(GpuSegmentationPartition::from_partition(partition))
                })
                .collect(),
        )
    }

    /// Builds or refreshes the host route's CPU preparation for `asset`'s
    /// current positions and attributes; false when it cannot be built.
    fn ensure_host(&mut self, asset: &GpuMeshAsset) -> bool {
        let generations = asset.generations();
        if self.host.as_ref().is_some_and(|host| host.generations == generations) {
            return true;
        }
        let Ok(mesh) = crate::Mesh::new_with_attributes_deferred(
            asset.positions().to_vec(),
            asset.triangles().to_vec(),
            asset.attributes().clone(),
            asset.triangle_materials().map(<[u32]>::to_vec),
        ) else {
            self.host = None;
            return false;
        };
        match &mut self.host {
            Some(host) if host.generations.topology == generations.topology => {
                host.prepared.replace_mesh(mesh);
                host.generations = generations;
            }
            _ => match PreparedMeshSegmentation::new(&mesh, Default::default()) {
                Ok(prepared) => self.host = Some(HostRoute { prepared, generations }),
                Err(_) => {
                    self.host = None;
                    return false;
                }
            },
        }
        true
    }

    /// The submitting half of [`Self::segment_download_group`]: resident
    /// outputs whose packed download is already recorded. Finish them with
    /// [`GpuResidentSegmentation::download_group`]; a stream of calls can
    /// alternate two prepared sets so call N + 1 computes while call N is
    /// decoded.
    pub fn segment_emit_group<'a>(
        members: impl IntoIterator<Item = (&'a mut GpuPreparedSegmentation, &'a GpuMeshAsset)>,
        signals: FaceSegmentationSignals<'a>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> GpuSegmentationResult<Vec<GpuResidentSegmentation<'a>>> {
        Self::record_group(members, signals, seeds, options, true)
    }

    /// [`Self::segment_download_group`] into caller partitions (one per
    /// member), reusing their host allocations.
    pub async fn segment_download_group_into<'a>(
        members: impl IntoIterator<Item = (&'a mut GpuPreparedSegmentation, &'a GpuMeshAsset)>,
        signals: FaceSegmentationSignals<'a>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
        partitions: &mut [GpuSegmentationPartition],
    ) -> GpuSegmentationResult<()> {
        let mut members: Vec<_> = members.into_iter().collect();
        if members.len() == partitions.len()
            && let Some(computed) = Self::host_group(&mut members, signals, seeds, options)
        {
            for (partition, computed) in partitions.iter_mut().zip(computed?) {
                *partition = computed;
            }
            return Ok(());
        }
        let outputs = Self::segment_emit_group(members, signals, seeds, options)?;
        GpuResidentSegmentation::download_group_into(outputs, partitions).await
    }

    /// One asset's [`Self::segment_download_group`].
    pub async fn segment_download(
        &mut self,
        asset: &GpuMeshAsset,
        signals: FaceSegmentationSignals<'_>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
    ) -> GpuSegmentationResult<GpuSegmentationPartition> {
        let mut partitions =
            Self::segment_download_group([(self, asset)], signals, seeds, options).await?;
        Ok(partitions.pop().expect("one member"))
    }

    fn record_group<'a>(
        members: impl IntoIterator<Item = (&'a mut GpuPreparedSegmentation, &'a GpuMeshAsset)>,
        signals: FaceSegmentationSignals<'a>,
        seeds: &[SegmentationSeed],
        options: SegmentationOptions,
        emit: bool,
    ) -> GpuSegmentationResult<Vec<GpuResidentSegmentation<'a>>> {
        let mut members: Vec<_> = members.into_iter().collect();
        let Some((first, _)) = members.first() else {
            return Ok(Vec::new());
        };
        let device = first.device.clone();
        device.check_device()?;
        if let Some(index) = members
            .iter()
            .position(|(member, _)| !member.device.same_device(&device))
        {
            return Err(GpuMeshAssetError::ForeignGroupMember { index }.into());
        }
        let mut requests = Vec::with_capacity(members.len());
        for (member, asset) in &members {
            requests.push(member.request(asset, signals, seeds, options)?);
        }
        for ((member, _), request) in members.iter_mut().zip(&requests) {
            member.upload(request);
        }
        // Emits pack with the previous call's region width (checked after
        // the wait) and the exact seed-rank width.
        let mut layouts = Vec::with_capacity(members.len());
        let mut pack_steps = Vec::with_capacity(members.len());
        for ((member, _), request) in members.iter_mut().zip(&requests) {
            if !emit {
                layouts.push(None);
                pack_steps.push(Vec::new());
                continue;
            }
            let rank_width = match &request.ranked {
                Some((_, labels_by_rank)) => pack_width(labels_by_rank.len()),
                None => 0,
            };
            let layout =
                PackLayout::new(member.triangle_count, member.last_region_width, rank_width);
            pack_steps.push(member.pack_steps(layout)?);
            layouts.push(Some(layout));
        }
        let recorded: Vec<_> = members
            .iter()
            .zip(&requests)
            .zip(pack_steps)
            .map(|(((member, _), request), pack)| {
                let mut steps = member.full_steps(request.flags);
                steps.extend(pack);
                (&**member, steps)
            })
            .collect();
        let submission = Self::submit(&device, &recorded);
        drop(recorded);
        for (member, _) in &mut members {
            member.pack_copy_bytes = 0;
        }
        Ok(members
            .into_iter()
            .zip(requests)
            .zip(layouts)
            .map(|(((batch, asset), request), speculative)| {
                let levels = if request.flags & FLAG_SEEDED != 0 {
                    batch.last_depth
                } else {
                    0
                };
                GpuResidentSegmentation {
                    batch,
                    asset,
                    signals: request.signals,
                    options: request.options,
                    seeded: request.flags & FLAG_SEEDED != 0,
                    submission: Some(submission.clone()),
                    packed_submission: Some(submission.clone()),
                    resolved: false,
                    levels,
                    region_count: None,
                    speculative,
                }
            })
            .collect())
    }

    /// Writes CPU region labels (`u32::MAX` for unassigned) and the region
    /// count into the same resident buffers and waits for them, for a
    /// same-destination A/B.
    pub async fn upload_cpu_regions(
        &mut self,
        face_regions: &[u32],
        region_count: u32,
    ) -> GpuSegmentationResult<u32> {
        self.device.check_device()?;
        if face_regions.len() != self.triangle_count {
            return Err(GpuMeshAssetError::Execution(
                "region upload does not match the triangle count".into(),
            )
            .into());
        }
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.labels, 0, bytemuck::cast_slice(face_regions));
        let count_offset = self.block_roots.size() - 4;
        queue.write_buffer(&self.block_roots, count_offset, &region_count.to_le_bytes());
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.block_roots, count_offset, &self.readback, 4, 4);
        let submission = queue.submit([encoder.finish()]);
        let words = read_words(&self.device, &self.readback, 8, Some(submission)).await?;
        Ok(words[1])
    }
}

/// Resident regions ([`Self::regions_buffer`]) once complete.
pub struct GpuResidentSegmentation<'a> {
    batch: &'a mut GpuPreparedSegmentation,
    asset: &'a GpuMeshAsset,
    signals: FaceSegmentationSignals<'a>,
    options: SegmentationOptions,
    seeded: bool,
    submission: Option<wgpu::SubmissionIndex>,
    resolved: bool,
    /// BFS levels recorded so far.
    levels: u32,
    region_count: Option<u32>,
    /// Packed download recorded with the call, while still current.
    speculative: Option<PackLayout>,
    /// Submission whose completion makes the packed readback mappable.
    packed_submission: Option<wgpu::SubmissionIndex>,
}

impl GpuResidentSegmentation<'_> {
    /// u32 region per source triangle (`u32::MAX` when unassigned).
    pub fn regions_buffer(&self) -> &wgpu::Buffer {
        &self.batch.labels
    }

    /// Seeded calls: u32 seed rank per triangle at offset
    /// `4 * triangle_count` (`u32::MAX` when unassigned); ranks index
    /// [`Self::seed_labels_by_rank`].
    pub fn seed_rank_buffer(&self) -> &wgpu::Buffer {
        &self.batch.bfs
    }

    pub fn seed_labels_by_rank(&self) -> &[u32] {
        self.batch
            .seed_state
            .as_ref()
            .filter(|_| self.seeded)
            .map_or(&[], |state| &state.labels_by_rank)
    }

    /// u32 per asset edge at offset 4: 1 traversable, 0 closed.
    pub fn edge_state_buffer(&self) -> &wgpu::Buffer {
        &self.batch.edge_out
    }

    /// Waits for the regions and returns their count (a small fence read).
    /// Undecidable edges and an unfinished BFS are completed here first.
    pub async fn wait_retain(&mut self) -> GpuSegmentationResult<u32> {
        if let Some(count) = self.region_count {
            return Ok(count);
        }
        let batch = &mut *self.batch;
        loop {
            let words = read_words(
                &batch.device,
                &batch.readback,
                READBACK_WORDS * 4,
                self.submission.take(),
            )
            .await?;
            let [uncertain, regions, c0, c1, c2, nonempty, _, _] =
                words[..8].try_into().expect("eight words");
            // The frontier of the first unrecorded level.
            let pending = [c0, c1, c2][(self.levels % 3) as usize];
            let mut steps = Vec::new();
            if !self.resolved && uncertain > 0 {
                self.resolved = true;
                let fixups = resolve(batch, self.asset, self.signals, self.options, uncertain).await?;
                let device = batch.device.raw_device();
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute segmentation fixups"),
                    size: fixups.len() as u64 * 8,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                batch
                    .device
                    .raw_queue()
                    .write_buffer(&buffer, 0, bytemuck::cast_slice(&fixups));
                let groups = (fixups.len().div_ceil(256) as u32, 1);
                let p = &batch.pipelines;
                let states = bind_group(
                    device,
                    &p.fixup_states,
                    &[(4, &batch.params), (9, &batch.edge_out), (19, &buffer)],
                );
                steps.push(batch.step(&p.fixup_states, &states, groups));
                if self.seeded {
                    let neighbors = bind_group(
                        device,
                        &p.fixup_neighbors,
                        &[
                            (2, &batch.edges),
                            (3, &batch.edge_incidents),
                            (4, &batch.params),
                            (13, &batch.neighbors),
                            (19, &buffer),
                        ],
                    );
                    steps.push(batch.step(&p.fixup_neighbors, &neighbors, groups));
                    steps.push(batch.step(
                        &p.init_parent,
                        &batch.groups.init_parent,
                        batch.triangles_dispatch,
                    ));
                    batch.seed_steps(self.levels, &mut steps);
                } else {
                    steps.push(batch.step(
                        &p.init_parent,
                        &batch.groups.init_parent,
                        batch.triangles_dispatch,
                    ));
                    steps.push(batch.step(
                        &p.union_states,
                        &batch.groups.union_states,
                        batch.edges_dispatch,
                    ));
                }
                batch.region_steps(self.seeded, &mut steps);
            } else if self.seeded && pending != 0 {
                // The BFS outran the recorded levels: continue it.
                let more = batch.level_count(self.levels.max(INITIAL_LEVELS));
                batch.bfs_levels(self.levels, more, &mut steps);
                self.levels += more;
                steps.push(batch.step(
                    &batch.pipelines.init_parent,
                    &batch.groups.init_parent,
                    batch.triangles_dispatch,
                ));
                batch.region_steps(true, &mut steps);
            } else {
                if self.seeded {
                    batch.last_depth = batch.level_count(nonempty.max(1));
                }
                let limit = self.options.limits.max_regions;
                if regions as usize > limit {
                    return Err(SegmentationError::ResourceLimitExceeded {
                        resource: "segmentation regions",
                        count: limit.saturating_add(1),
                        maximum: limit,
                    }
                    .into());
                }
                self.region_count = Some(regions);
                return Ok(regions);
            }
            self.resolved = true;
            // The rerun invalidates a packed download recorded with the call.
            self.speculative = None;
            let device = batch.device.clone();
            self.submission = Some(GpuPreparedSegmentation::submit(
                &device,
                &[(&*batch, steps)],
            ));
        }
    }

    /// Downloads the partition (regions, plus seed labels when seeded),
    /// bit-packed to the region count's width and decoded on the host.
    pub async fn download(self) -> GpuSegmentationResult<GpuSegmentationPartition> {
        let mut partitions = Self::download_group(vec![self]).await?;
        Ok(partitions.pop().expect("one member"))
    }

    /// Downloads several outputs' partitions: a packed download recorded
    /// with the call is used when it is current and wide enough, the others
    /// are packed exactly in one shared submission.
    pub async fn download_group(
        outputs: Vec<Self>,
    ) -> GpuSegmentationResult<Vec<GpuSegmentationPartition>> {
        let mut partitions = vec![GpuSegmentationPartition::default(); outputs.len()];
        Self::download_group_into(outputs, &mut partitions).await?;
        Ok(partitions)
    }

    /// [`Self::download_group`] into caller partitions (one per output),
    /// reusing their allocations: a stream of calls decodes into the same
    /// host buffers.
    pub async fn download_group_into(
        mut outputs: Vec<Self>,
        partitions: &mut [GpuSegmentationPartition],
    ) -> GpuSegmentationResult<()> {
        assert_eq!(outputs.len(), partitions.len(), "one partition per output");
        let mut counts = Vec::with_capacity(outputs.len());
        for output in &mut outputs {
            counts.push(output.wait_retain().await? as usize);
        }
        let mut layouts = Vec::with_capacity(outputs.len());
        let mut repack = Vec::new();
        for (index, (output, &count)) in outputs.iter_mut().zip(&counts).enumerate() {
            let region_width = pack_width(count);
            let rank_width = if output.seeded {
                pack_width(output.seed_labels_by_rank().len())
            } else {
                0
            };
            let batch = &mut *output.batch;
            batch.last_region_width = region_width;
            match output.speculative {
                Some(layout) if layout.region_width >= region_width => layouts.push(layout),
                _ => {
                    let layout = PackLayout::new(batch.triangle_count, region_width, rank_width);
                    repack.push((index, batch.pack_steps(layout)?));
                    output.speculative = None;
                    layouts.push(layout);
                }
            }
        }
        if let Some(first) = outputs.first() {
            if !repack.is_empty() {
                let device = first.batch.device.clone();
                let recorded: Vec<_> = repack
                    .into_iter()
                    .map(|(index, steps)| (&*outputs[index].batch, steps))
                    .collect();
                // Members were submitted earlier: the wait above is done.
                let submission = GpuPreparedSegmentation::submit(&device, &recorded);
                drop(recorded);
                for output in &mut outputs {
                    if output.speculative.is_none() {
                        output.packed_submission = Some(submission.clone());
                    }
                }
            }
        }
        for (((output, layout), count), partition) in
            outputs.iter_mut().zip(layouts).zip(counts).zip(partitions)
        {
            output.batch.pack_copy_bytes = 0;
            let submission = output.packed_submission.take();
            output
                .batch
                .decode_packed(
                    layout,
                    output.seed_labels_by_rank(),
                    count,
                    submission,
                    partition,
                )
                .await?;
        }
        Ok(())
    }

    /// Downloads every asset edge's `traversable` flag (CPU edge order).
    pub async fn download_traversable_edges(&mut self) -> GpuSegmentationResult<Vec<bool>> {
        self.wait_retain().await?;
        let batch = &*self.batch;
        let bytes = batch.edge_count as u64 * 4;
        let device = &batch.device;
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute segmentation edge readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&batch.edge_out, 4, &readback, 0, bytes);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let words = read_words(device, &readback, bytes, Some(submission)).await?;
        Ok(words.into_iter().map(|state| state == 1).collect())
    }
}

/// Downloads the uncertain edge list and decides each edge with the CPU's
/// f64 code: (edge, 1 traversable | 0 closed).
async fn resolve(
    batch: &GpuPreparedSegmentation,
    asset: &GpuMeshAsset,
    signals: FaceSegmentationSignals<'_>,
    options: SegmentationOptions,
    count: u32,
) -> GpuSegmentationResult<Vec<[u32; 2]>> {
    let device = &batch.device;
    let bytes = u64::from(count) * 4;
    let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute segmentation uncertain edges"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    let offset = (1 + batch.edge_count as u64) * 4;
    encoder.copy_buffer_to_buffer(&batch.edge_out, offset, &readback, 0, bytes);
    let submission = device.raw_queue().submit([encoder.finish()]);
    let edges = read_words(device, &readback, bytes, Some(submission)).await?;
    let incidence = asset.incidence();
    let decide = |&edge: &u32| {
        let record = incidence.edges()[edge as usize];
        let incidents = &incidence.edge_incidents()[record.incident_offset as usize..];
        let open = segmentation::exact_pair_traversable(
            asset.positions(),
            asset.attributes().normals.as_deref(),
            asset.triangles(),
            asset.triangle_materials(),
            signals,
            options.criteria,
            incidents[0].triangle as usize,
            incidents[1].triangle as usize,
        );
        [edge, u32::from(open)]
    };
    // Native only: on wasm32 the asset's WebGPU handles are not `Sync`.
    #[cfg(not(target_arch = "wasm32"))]
    if edges.len() >= 4096 {
        return Ok(edges.par_iter().map(decide).collect());
    }
    Ok(edges.iter().map(decide).collect())
}

async fn read_words(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuSegmentationResult<Vec<u32>> {
    let slice = buffer.slice(..size);
    let (sender, receiver) = oneshot::channel();
    let mapped_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = mapped_flag.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
        flag.store(true, std::sync::atomic::Ordering::Release);
    });
    // Done as soon as this mapping fires, even while later submissions
    // (a pipelined next call) keep the queue busy. Without a submission (a
    // retry after a failed wait) still poll, so the new callback fires.
    #[cfg(not(target_arch = "wasm32"))]
    match submission {
        Some(submission) => device.finish_polled_until(submission, || {
            mapped_flag.load(std::sync::atomic::Ordering::Acquire)
        })?,
        None => {
            device
                .raw_device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (submission, mapped_flag);
    let mapped = receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("segmentation map callback dropped".into()))?;
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()).into());
    }
    let words = {
        let view = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        bytemuck::cast_slice::<u8, u32>(&view).to_vec()
    };
    buffer.unmap();
    device.check_device()?;
    Ok(words)
}
