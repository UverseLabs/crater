//! GPU-resident multi-source distances on a prepared [`SurfaceGeodesic`]
//! graph with the exact result of [`SurfaceGeodesic::distances`]: the same
//! `f64` distance bits, nearest source and shortest-path predecessor of every
//! graph node (both [`crate::geodesic::GeodesicMode`]s and every policy).
//!
//! Prepare once with [`GpuMeshDevice::prepare_geodesic`]; every
//! [`GpuPreparedGeodesic::distances_resident`] call leaves the field in GPU
//! buffers ([`GpuResidentGeodesicField::distances_buffer`],
//! [`GpuResidentGeodesicField::labels_buffer`]) until it is downloaded.
//!
//! **Algorithm** (`gpu_geodesic.wgsl`). Distances are added with an integer
//! emulation of binary64 round-to-nearest-even, so sums are bit-identical to
//! the CPU. Graph nodes are permuted into blocks of 256 grown breadth-first
//! from Morton-ordered seeds; a node with more than 32 neighbors gets a block
//! of its own whose workgroup reduces its offers together. An active block
//! recomputes its (distance, nearest source) labels in workgroup memory until
//! locally stable (at most `INNER_ROUNDS` local rounds), publishes them and
//! activates the blocks of changed nodes' outside neighbors; rounds repeat
//! until no block is active. Delta stepping lets only nodes within a rising
//! threshold THETA offer labels. Large graphs dispatch only the listed active
//! blocks (indirect dispatch). Every value is the left-to-right rounded
//! length of a real walk, so the stable labels are the minimum the CPU's
//! Dijkstra settles, with the lowest tight source. The predecessor is the
//! tight same-source neighbor with the smallest (distance, original index),
//! which is the CPU's first relaxation unless an equal-distance tight edge
//! (zero-length or absorbed) exists. That case, a distance overflow or the
//! iteration cap is detected on the GPU and finished exactly by the CPU,
//! then uploaded, so the resident output always equals the CPU field.
use futures_channel::oneshot;
use thiserror::Error;

use crate::geodesic::{GeodesicError, GeodesicField, SurfaceGeodesic};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};

/// Nodes per block (`BLOCK` in the shader).
const BLOCK: usize = 256;
/// Iterations of one encoded chunk at most; even, so every chunk starts on
/// the even half of the activity flags.
const MAX_CHUNK: usize = 512;
const NONE: u32 = u32::MAX;
/// Local rounds of one block relaxation at most (`inner_rounds`).
const INNER_ROUNDS: u32 = 48;
/// Nodes with more neighbors get a block (and workgroup) of their own.
const HEAVY_DEGREE: usize = 32;
/// Heavy nodes at least allowed (more for graphs of more blocks).
const HEAVY_CAP: usize = 64;
/// Graphs of at least this many blocks relax only the listed active blocks
/// (indirect dispatches) instead of launching every block per iteration.
const LISTED_BLOCKS: usize = 2048;
/// THETA step of the delta stepping, in mean edge lengths.
const DELTA_EDGES: usize = 64;
/// `Params` in the shader.
const PARAMS_BYTES: u64 = 64;
/// Status words read back.
const STATUS_BYTES: u64 = 16;
/// Pipelined host emits ([`GpuPreparedGeodesic::submit_to_host_members`]) of
/// objects of `COMPACT_EMIT_MIN_NODES..=COMPACT_EMIT_MAX_NODES` nodes read
/// only the predecessor tree (4 bytes per node) and rebuild distances and
/// nearest sources on the host, hidden behind the next call's rounds; the
/// others read the whole field (16 bytes per node). Measured (wave 12):
/// Medium x1 (15k nodes) -10% per call; Small x1 (482) +6% (the pack
/// dispatch costs more than the copy saves); Medium x10 (152k) 2x slower
/// (the single-threaded rebuild, ~16 ns per node, exceeds the GPU call).
const COMPACT_EMIT_MIN_NODES: usize = 4096;
const COMPACT_EMIT_MAX_NODES: usize = 65_536;

/// Development knobs of a prepared geodesic object (defaults: the tuned
/// constants, overridable in native `screen` builds through `CRATER_GEODESIC_*`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct GpuGeodesicTuning {
    /// Local rounds of one block relaxation at most.
    pub inner_rounds: u32,
    /// THETA step in mean edge lengths (0: the smallest waiting distance).
    pub delta_edges: f64,
    /// Rounds of the first submission (else derived from the block count).
    pub first_chunk: Option<usize>,
    /// Block count from which only listed active blocks are dispatched.
    pub listed_blocks: usize,
    /// Neighbor count above which a node gets a block of its own.
    pub heavy_degree: usize,
    /// Node counts from / up to which pipelined host emits read only the
    /// predecessor tree.
    pub compact_emit_min_nodes: usize,
    pub compact_emit_max_nodes: usize,
}

impl Default for GpuGeodesicTuning {
    fn default() -> Self {
        let chunk = tuning("CRATER_GEODESIC_CHUNK", 0);
        Self {
            inner_rounds: tuning("CRATER_GEODESIC_INNER", INNER_ROUNDS as usize) as u32,
            delta_edges: tuning("CRATER_GEODESIC_DELTA", DELTA_EDGES) as f64,
            first_chunk: (chunk != 0).then_some(chunk),
            listed_blocks: tuning("CRATER_GEODESIC_LISTED", LISTED_BLOCKS),
            heavy_degree: tuning("CRATER_GEODESIC_HEAVY", HEAVY_DEGREE),
            compact_emit_min_nodes: tuning(
                "CRATER_GEODESIC_COMPACT_MIN_NODES",
                COMPACT_EMIT_MIN_NODES,
            ),
            compact_emit_max_nodes: tuning(
                "CRATER_GEODESIC_COMPACT_MAX_NODES",
                COMPACT_EMIT_MAX_NODES,
            ),
        }
    }
}

/// GPU geodesic failure: the CPU contract's own error, or a GPU failure.
#[derive(Debug, Error)]
pub enum GpuGeodesicError {
    #[error(transparent)]
    Geodesic(#[from] GeodesicError),
    #[error(transparent)]
    Gpu(#[from] GpuMeshAssetError),
}

pub type GpuGeodesicResult<T> = std::result::Result<T, GpuGeodesicError>;

/// How a resident field was completed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuGeodesicStats {
    /// Worklist rounds until no block was active.
    pub iterations: usize,
    /// Submissions (one, unless the first chunk was too short).
    pub submissions: usize,
    /// Block relaxations, summed over rounds.
    pub relaxed_blocks: u32,
    /// The GPU detected an equal-distance tight edge, an overflow or the
    /// iteration cap; the exact CPU field was uploaded instead.
    pub cpu_finish: bool,
}

struct Pipelines {
    init: wgpu::ComputePipeline,
    seed: wgpu::ComputePipeline,
    relax: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
    prime: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    pack: wgpu::ComputePipeline,
}

/// Reusable buffers and passes for one [`SurfaceGeodesic`], or several
/// (members) relaxed together as one disjoint graph.
pub struct GpuPreparedGeodesic {
    device: GpuMeshDevice,
    graphs: Vec<SurfaceGeodesic>,
    /// First output node of every member, then the total.
    node_offsets: Vec<usize>,
    node_count: usize,
    block_count: usize,
    /// Node slots of the blocks (gaps included).
    slot_count: usize,
    /// Sources seeded by the last call (all members).
    source_count: usize,
    /// Permuted index of every graph node.
    rank: Vec<u32>,
    params: wgpu::Buffer,
    params_stride: u64,
    status: wgpu::Buffer,
    status_readback: wgpu::Buffer,
    /// Host emits submitted and not yet received, oldest first
    /// ([`Self::submit_to_host_members`]).
    host_calls: std::collections::VecDeque<HostCall>,
    /// Field readback buffers (16 bytes per node plus the status) not in
    /// flight, then those of compact emits (4 bytes per node).
    free_readbacks: [Vec<wgpu::Buffer>; 2],
    /// Pipelined host emits read only the packed predecessor tree
    /// (`pending`).
    compact_emit: bool,
    /// Compact emits whose tree did not rebuild (never expected; the CPU
    /// field was emitted instead).
    rebuild_fallbacks: usize,
    /// Host adjacency of every member for the compact rebuild (CSR in
    /// original node order: offsets, member-local targets, lengths; empty
    /// unless `compact_emit`).
    host_adjacency: Vec<HostAdjacency>,
    sources: wgpu::Buffer,
    pending: wgpu::Buffer,
    out_distances: wgpu::Buffer,
    out_labels: wgpu::Buffer,
    pipelines: Pipelines,
    init_group: wgpu::BindGroup,
    seed_group: wgpu::BindGroup,
    relax_group: wgpu::BindGroup,
    publish_groups: [wgpu::BindGroup; 2],
    prime_group: wgpu::BindGroup,
    finish_group: wgpu::BindGroup,
    pack_group: wgpu::BindGroup,
    /// `relax` / `publish` run over the active-block lists (indirect).
    listed: bool,
    /// Indirect dispatch sizes of the even / odd lists.
    dispatch_args: [wgpu::Buffer; 2],
    block_dispatch: (u32, u32),
    thread_x: u32,
    /// Rounds the last call needed, plus a margin (even).
    expected_iterations: usize,
}

fn dims(max: u32, groups: usize, resource: &'static str) -> GpuMeshAssetResult<(u32, u32)> {
    let max = max as usize;
    let x = groups.clamp(1, max);
    let y = groups.div_ceil(x).max(1);
    if y > max {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required: y as u64,
            limit: max as u64,
        });
    }
    Ok((x as u32, y as u32))
}

fn spread_bits(value: u64) -> u64 {
    let mut x = value & 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// Morton order of the graph nodes (ties by original index).
fn morton_order(graph: &SurfaceGeodesic) -> Vec<u32> {
    let positions: Vec<_> = graph.node_positions().collect();
    let mut low = positions[0];
    let mut high = positions[0];
    for &position in &positions {
        low = low.min(position);
        high = high.max(position);
    }
    let extent = (high - low).max_element();
    let scale = if extent > 0.0 && extent.is_finite() {
        2_097_151.0 / extent
    } else {
        0.0
    };
    let mut keys: Vec<(u64, u32)> = positions
        .iter()
        .enumerate()
        .map(|(index, &position)| {
            let q = ((position - low) * scale).clamp(glam::DVec3::ZERO, glam::DVec3::splat(2_097_151.0));
            let code = spread_bits(q.x as u64)
                | (spread_bits(q.y as u64) << 1)
                | (spread_bits(q.z as u64) << 2);
            (code, index as u32)
        })
        .collect();
    keys.sort_unstable();
    keys.into_iter().map(|(_, index)| index).collect()
}

/// Node order of one graph's nodes that are not `heavy`, appended to `order`
/// (which may hold earlier members): blocks of BLOCK nodes grown
/// breadth-first from seeds taken in Morton order, so blocks are connected,
/// compact patches (a block may end with the start of the next patch).
fn block_order(graph: &SurfaceGeodesic, heavy: &[bool], offset: u32, order: &mut Vec<u32>) {
    let morton = morton_order(graph);
    if tuning("BOOLCOMPUTE_GEODESIC_MORTON", 0) != 0 {
        order.extend(
            morton
                .into_iter()
                .filter(|&node| !heavy[node as usize])
                .map(|node| node + offset),
        );
        return;
    }
    let n = morton.len();
    let mut taken = heavy.to_vec();
    let mut queue = std::collections::VecDeque::new();
    for &seed in &morton {
        if taken[seed as usize] {
            continue;
        }
        // Fill up the current block from this seed.
        let room = BLOCK - order.len() % BLOCK;
        let start = order.len();
        taken[seed as usize] = true;
        queue.clear();
        queue.push_back(seed);
        while let Some(node) = queue.pop_front() {
            order.push(node + offset);
            if order.len() - start == room {
                break;
            }
            for (neighbor, _) in graph.node_neighbors(node as usize) {
                if !taken[neighbor as usize] && order.len() - start + queue.len() < room {
                    taken[neighbor as usize] = true;
                    queue.push_back(neighbor);
                }
            }
        }
        // Nodes queued beyond the block's room were not taken.
        for &node in &queue {
            taken[node as usize] = false;
        }
    }
    debug_assert!(taken.iter().all(|&taken| taken) && n == taken.len());
}

/// Nodes (concatenated indices) with more than `degree` neighbors, at most
/// `cap` of them (the highest degrees): each gets a block of its own whose
/// workgroup reduces its edges together, instead of one invocation walking
/// them serially in every local round.
fn heavy_nodes(graphs: &[&SurfaceGeodesic], node_offsets: &[usize], degree: usize, cap: usize) -> Vec<u32> {
    let mut heavy: Vec<(usize, u32)> = Vec::new();
    for (graph, &offset) in graphs.iter().zip(node_offsets) {
        for node in 0..graph.node_count() {
            let count = graph.node_neighbors(node).len();
            if count > degree {
                heavy.push((count, (offset + node) as u32));
            }
        }
    }
    if heavy.len() > cap {
        heavy.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        heavy.truncate(cap);
    }
    let mut nodes: Vec<u32> = heavy.into_iter().map(|(_, node)| node).collect();
    nodes.sort_unstable();
    nodes
}


impl GpuMeshDevice {
    /// Uploads `graph` (its own node permutation and adjacency) once for
    /// repeated [`GpuPreparedGeodesic::distances_resident`] calls.
    pub fn prepare_geodesic(
        &self,
        graph: &SurfaceGeodesic,
    ) -> GpuMeshAssetResult<GpuPreparedGeodesic> {
        self.prepare_geodesic_group(&[graph])
    }

    /// Uploads several graphs as members of one prepared object: every call
    /// relaxes all of them in the same passes (one disjoint graph), so many
    /// small or medium fields fill the GPU together. Outputs are concatenated
    /// in member order ([`GpuPreparedGeodesic::member_nodes`]).
    pub fn prepare_geodesic_group(
        &self,
        graphs: &[&SurfaceGeodesic],
    ) -> GpuMeshAssetResult<GpuPreparedGeodesic> {
        self.prepare_geodesic_group_tuned(graphs, GpuGeodesicTuning::default())
    }

    /// [`Self::prepare_geodesic_group`] with explicit development knobs (for
    /// tests of the continuation, round-exhaustion and cap paths).
    #[doc(hidden)]
    pub fn prepare_geodesic_group_tuned(
        &self,
        graphs: &[&SurfaceGeodesic],
        knobs: GpuGeodesicTuning,
    ) -> GpuMeshAssetResult<GpuPreparedGeodesic> {
        if graphs
            .iter()
            .any(|graph| graph.options().mode == crate::geodesic::GeodesicMode::Exact)
        {
            return Err(GpuMeshAssetError::UnsupportedExactGeodesic);
        }
        self.check_device()?;
        let mut node_offsets = vec![0usize];
        for graph in graphs {
            node_offsets.push(node_offsets.last().unwrap() + graph.node_count());
        }
        let node_count = *node_offsets.last().unwrap();
        if node_count == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        if u32::try_from(node_count + BLOCK).is_err() {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        let vertex_count: usize = graphs.iter().map(|graph| graph.mesh().vertex_count()).sum();
        let heavy = heavy_nodes(
            graphs,
            &node_offsets,
            knobs.heavy_degree,
            HEAVY_CAP.max(node_count / BLOCK),
        );
        // Original (concatenated) node of every slot: the other nodes in
        // blocks, then one block per heavy node (NONE marks gaps).
        let mut order = Vec::with_capacity(node_count);
        let mut heavy_mask = Vec::new();
        for (graph, &offset) in graphs.iter().zip(&node_offsets) {
            heavy_mask.clear();
            heavy_mask.resize(graph.node_count(), false);
            let first = heavy.partition_point(|&node| (node as usize) < offset);
            for &node in heavy[first..]
                .iter()
                .take_while(|&&node| (node as usize) < offset + graph.node_count())
            {
                heavy_mask[node as usize - offset] = true;
            }
            block_order(graph, &heavy_mask, offset as u32, &mut order);
        }
        let normal_count = order.len();
        let heavy_block = normal_count.div_ceil(BLOCK);
        let block_count = heavy_block + heavy.len();
        let slot_count = block_count * BLOCK;
        if u32::try_from(slot_count + BLOCK).is_err() {
            return Err(GpuMeshAssetError::IndexCapacity);
        }
        order.resize(slot_count, NONE);
        for (index, &node) in heavy.iter().enumerate() {
            order[(heavy_block + index) * BLOCK] = node;
        }
        let mut rank = vec![0u32; node_count];
        for (slot, &original) in order.iter().enumerate() {
            if original != NONE {
                rank[original as usize] = slot as u32;
            }
        }
        let mut offsets = Vec::with_capacity(slot_count + 1);
        let mut targets = Vec::new();
        let mut weights: Vec<u32> = Vec::new();
        let mut length_sum = 0.0f64;
        offsets.push(0u32);
        let mut edges: Vec<(bool, u32, f64)> = Vec::new();
        for (slot, &original) in order.iter().enumerate() {
            if original == NONE {
                offsets.push(targets.len() as u32);
                continue;
            }
            let member = node_offsets.partition_point(|&offset| offset <= original as usize) - 1;
            let offset = node_offsets[member];
            let local = original as usize - offset;
            // Edges into the node's own block first (`relax` walks only
            // those in its local rounds); a stable sort keeps the rest.
            edges.clear();
            edges.extend(graphs[member].node_neighbors(local).map(|(target, length)| {
                let target = rank[offset + target as usize];
                (target as usize / BLOCK != slot / BLOCK, target, length)
            }));
            edges.sort_by_key(|&(outside, _, _)| outside);
            for &(_, target, length) in &edges {
                let bits = length.to_bits();
                length_sum += length;
                targets.push(target);
                weights.extend([(bits >> 32) as u32, bits as u32]);
            }
            offsets.push(
                u32::try_from(targets.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?,
            );
        }
        let limits = self.raw_limits();
        let binding_limit = u64::from(limits.max_storage_buffer_binding_size)
            .min(limits.max_buffer_size);
        for (resource, bytes) in [
            ("geodesic edge lengths", weights.len() as u64 * 4),
            ("geodesic node labels", slot_count as u64 * 16),
        ] {
            if bytes > binding_limit {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource,
                    required: bytes,
                    limit: binding_limit,
                });
            }
        }
        let max_groups = limits.max_compute_workgroups_per_dimension;
        let block_dispatch = dims(max_groups, block_count, "geodesic block dispatch")?;
        let thread_groups = slot_count.max(2 * block_count).div_ceil(256);
        let thread_x = dims(max_groups, thread_groups, "geodesic node dispatch")?.0;
        let device = self.raw_device();
        let queue = self.raw_queue();
        let storage = |label, size: u64, extra| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let copy_dst = wgpu::BufferUsages::COPY_DST;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let offsets_buffer = storage(
            "BoolCompute geodesic offsets",
            offsets.len() as u64 * 4,
            copy_dst,
        );
        queue.write_buffer(&offsets_buffer, 0, bytemuck::cast_slice(&offsets));
        let targets_buffer = storage(
            "BoolCompute geodesic targets",
            targets.len() as u64 * 4,
            copy_dst,
        );
        if !targets.is_empty() {
            queue.write_buffer(&targets_buffer, 0, bytemuck::cast_slice(&targets));
        }
        let weights_buffer = storage(
            "BoolCompute geodesic lengths",
            weights.len() as u64 * 4,
            copy_dst,
        );
        if !weights.is_empty() {
            queue.write_buffer(&weights_buffer, 0, bytemuck::cast_slice(&weights));
        }
        let order_buffer = storage(
            "BoolCompute geodesic order",
            slot_count as u64 * 4,
            copy_dst,
        );
        queue.write_buffer(&order_buffer, 0, bytemuck::cast_slice(&order));
        let labels = storage(
            "BoolCompute geodesic labels",
            slot_count as u64 * 16,
            wgpu::BufferUsages::empty(),
        );
        // Also the packed predecessors of the compact host emit.
        let pending = storage(
            "BoolCompute geodesic pending labels",
            slot_count as u64 * 16,
            wgpu::BufferUsages::COPY_SRC,
        );
        let active = storage(
            "BoolCompute geodesic active blocks",
            block_count as u64 * 16,
            wgpu::BufferUsages::empty(),
        );
        let status = storage("BoolCompute geodesic status", 64, copy);
        let dispatch_args = [0, 1].map(|_| {
            storage(
                "BoolCompute geodesic list dispatch",
                16,
                wgpu::BufferUsages::INDIRECT,
            )
        });
        let listed = block_count >= knobs.listed_blocks;
        let block_state = storage(
            "BoolCompute geodesic block state",
            block_count as u64 * 16,
            wgpu::BufferUsages::empty(),
        );
        let sources = storage(
            "BoolCompute geodesic sources",
            vertex_count as u64 * 8,
            copy_dst,
        );
        let out_distances = storage(
            "BoolCompute geodesic distances",
            node_count as u64 * 8,
            copy,
        );
        let out_labels = storage(
            "BoolCompute geodesic sources and predecessors",
            node_count as u64 * 8,
            copy,
        );
        let status_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute geodesic status readback"),
            size: STATUS_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let params_stride = u64::from(limits.min_uniform_buffer_offset_alignment).max(PARAMS_BYTES);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute geodesic round parameters"),
            size: params_stride * MAX_CHUNK as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Delta stepping: THETA rises by DELTA_EDGES mean edge lengths.
        let mean_length = length_sum / targets.len().max(1) as f64;
        let delta = (mean_length * knobs.delta_edges.max(0.0))
            .min(f64::MAX)
            .to_bits();
        let inner_rounds = knobs.inner_rounds.clamp(1, 1 << 16);
        let mut param_bytes = vec![0u8; (params_stride * MAX_CHUNK as u64) as usize];
        for iteration in 0..MAX_CHUNK {
            let words = [
                iteration as u32,
                (iteration & 1) as u32,
                normal_count as u32,
                block_count as u32,
                block_dispatch.0,
                0,
                thread_x,
                inner_rounds,
                (delta >> 32) as u32,
                delta as u32,
                heavy_block as u32,
                slot_count as u32,
                listed as u32,
                node_count as u32,
                0,
                0,
            ];
            let start = iteration * params_stride as usize;
            param_bytes[start..start + PARAMS_BYTES as usize]
                .copy_from_slice(bytemuck::cast_slice(&words));
        }
        queue.write_buffer(&params, 0, &param_bytes);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU geodesic shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gpu_geodesic.wgsl").into()),
        });
        let auto = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU geodesic pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let layout_entry = |binding, ty, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: dynamic,
                min_binding_size: if dynamic {
                    wgpu::BufferSize::new(PARAMS_BYTES)
                } else {
                    None
                },
            },
            count: None,
        };
        let read_only = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let relax_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("BoolCompute GPU geodesic relax layout"),
            entries: &[
                layout_entry(0, read_only(true), false),
                layout_entry(1, read_only(true), false),
                layout_entry(2, read_only(true), false),
                layout_entry(3, read_only(false), false),
                layout_entry(4, read_only(false), false),
                layout_entry(5, read_only(false), false),
                layout_entry(6, wgpu::BufferBindingType::Uniform, true),
                layout_entry(7, read_only(false), false),
                layout_entry(12, read_only(false), false),
            ],
        });
        let relax_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("BoolCompute GPU geodesic relax pipeline layout"),
            bind_group_layouts: &[Some(&relax_layout)],
            immediate_size: 0,
        });
        let relax = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU geodesic relax pipeline"),
            layout: Some(&relax_pipeline_layout),
            module: &shader,
            entry_point: Some("relax"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("INNER_ROUNDS", inner_rounds as f64)],
                ..Default::default()
            },
            cache: None,
        });
        let pipelines = Pipelines {
            init: auto("init_labels"),
            seed: auto("seed_sources"),
            relax,
            publish: auto("publish"),
            prime: auto("prime"),
            finish: auto("finish"),
            pack: auto("pack_predecessors"),
        };
        let params_at = |index: u64| {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params,
                offset: index * params_stride,
                size: wgpu::BufferSize::new(PARAMS_BYTES),
            })
        };
        let group = |layout: &wgpu::BindGroupLayout, entries: Vec<(u32, wgpu::BindingResource<'_>)>| {
            let entries: Vec<_> = entries
                .into_iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute GPU geodesic bind group"),
                layout,
                entries: &entries,
            })
        };
        fn whole(buffer: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
            buffer.as_entire_binding()
        }
        let init_group = group(
            &pipelines.init.get_bind_group_layout(0),
            vec![
                (3, whole(&labels)),
                (5, whole(&active)),
                (6, params_at(0)),
                (7, whole(&status)),
                (12, whole(&block_state)),
            ],
        );
        let seed_group = group(
            &pipelines.seed.get_bind_group_layout(0),
            vec![
                (3, whole(&labels)),
                (5, whole(&active)),
                (6, params_at(0)),
                (7, whole(&status)),
                (8, whole(&sources)),
            ],
        );
        let relax_group = group(
            &relax_layout,
            vec![
                (0, whole(&offsets_buffer)),
                (1, whole(&targets_buffer)),
                (2, whole(&weights_buffer)),
                (3, whole(&labels)),
                (4, whole(&pending)),
                (5, whole(&active)),
                (6, params_at(0)),
                (7, whole(&status)),
                (12, whole(&block_state)),
            ],
        );
        let publish_groups = [0, 1].map(|parity| {
            group(
                &pipelines.publish.get_bind_group_layout(0),
                vec![
                    (3, whole(&labels)),
                    (4, whole(&pending)),
                    (5, whole(&active)),
                    (6, params_at(parity)),
                    (7, whole(&status)),
                    (12, whole(&block_state)),
                    (13, whole(&dispatch_args[1 - parity as usize])),
                ],
            )
        });
        let prime_group = group(
            &pipelines.prime.get_bind_group_layout(0),
            vec![
                (6, params_at(0)),
                (7, whole(&status)),
                (13, whole(&dispatch_args[0])),
            ],
        );
        let finish_group = group(
            &pipelines.finish.get_bind_group_layout(0),
            vec![
                (0, whole(&offsets_buffer)),
                (1, whole(&targets_buffer)),
                (2, whole(&weights_buffer)),
                (3, whole(&labels)),
                (6, params_at(0)),
                (7, whole(&status)),
                (9, whole(&order_buffer)),
                (10, whole(&out_distances)),
                (11, whole(&out_labels)),
            ],
        );
        let pack_group = group(
            &pipelines.pack.get_bind_group_layout(0),
            vec![
                (4, whole(&pending)),
                (6, params_at(0)),
                (11, whole(&out_labels)),
            ],
        );
        let side = (block_count as f64).sqrt().ceil() as usize;
        let compact_emit =
            (knobs.compact_emit_min_nodes..=knobs.compact_emit_max_nodes).contains(&node_count);
        let host_adjacency = if compact_emit {
            graphs.iter().map(|graph| HostAdjacency::new(graph)).collect()
        } else {
            Vec::new()
        };
        Ok(GpuPreparedGeodesic {
            device: self.clone(),
            graphs: graphs.iter().map(|graph| (*graph).clone()).collect(),
            node_offsets,
            node_count,
            block_count,
            slot_count,
            source_count: 0,
            rank,
            params,
            params_stride,
            status,
            status_readback,
            host_calls: std::collections::VecDeque::new(),
            free_readbacks: [Vec::new(), Vec::new()],
            compact_emit,
            rebuild_fallbacks: 0,
            host_adjacency,
            sources,
            pending,
            out_distances,
            out_labels,
            pipelines,
            init_group,
            seed_group,
            relax_group,
            publish_groups,
            prime_group,
            finish_group,
            pack_group,
            listed,
            dispatch_args,
            block_dispatch,
            thread_x,
            expected_iterations: even(
                knobs.first_chunk.unwrap_or(4 * side + 8).clamp(2, MAX_CHUNK),
            ),
        })
    }
}

fn even(value: usize) -> usize {
    value.div_ceil(2) * 2
}

/// Rounds to encode next after a call that needed `iterations` (busy
/// rounds): those plus an eighth plus two, even (one empty round shows the
/// end).
fn next_chunk(iterations: usize) -> usize {
    even((iterations + iterations / 8 + 2).min(MAX_CHUNK))
}

impl GpuPreparedGeodesic {
    /// The graph of member `member` (0 for a single graph).
    pub fn graph(&self, member: usize) -> &SurfaceGeodesic {
        &self.graphs[member]
    }

    pub fn member_count(&self) -> usize {
        self.graphs.len()
    }

    /// Output node range of a member in the resident buffers.
    pub fn member_nodes(&self, member: usize) -> std::ops::Range<usize> {
        self.node_offsets[member]..self.node_offsets[member + 1]
    }

    /// Graph nodes of all members.
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// Seeds one source set per member (validated like
    /// [`SurfaceGeodesic::distances`]); returns them sorted and deduplicated.
    fn stage_sources(&self, sources: &[&[u32]]) -> GpuGeodesicResult<Vec<Vec<u32>>> {
        if sources.len() != self.graphs.len() {
            return Err(GpuMeshAssetError::Execution(format!(
                "{} geodesic source sets for {} members",
                sources.len(),
                self.graphs.len()
            ))
            .into());
        }
        let mut staged = Vec::new();
        let mut validated = Vec::with_capacity(sources.len());
        for (member, sources) in sources.iter().enumerate() {
            let sources = self.graphs[member].validated_sources(sources)?;
            let offset = self.node_offsets[member];
            staged.extend(
                sources
                    .iter()
                    .flat_map(|&source| [self.rank[offset + source as usize], source]),
            );
            validated.push(sources);
        }
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.sources, 0, bytemuck::cast_slice(&staged));
        // `source_count` of parameter set 0, read by `seed_sources`.
        queue.write_buffer(&self.params, 20, &((staged.len() / 2) as u32).to_le_bytes());
        Ok(validated)
    }

    /// One workgroup per listed active block, or per block.
    fn dispatch_blocks(&self, pass: &mut wgpu::ComputePass<'_>, iteration: usize) {
        if self.listed {
            pass.dispatch_workgroups_indirect(&self.dispatch_args[iteration & 1], 0);
        } else {
            pass.dispatch_workgroups(self.block_dispatch.0, self.block_dispatch.1, 1);
        }
    }

    fn encode_rounds(
        members: &[&GpuPreparedGeodesic],
        seed: bool,
        iterations: usize,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU geodesic"),
                timestamp_writes: None,
            });
            if seed {
                for member in members {
                    let threads = member.slot_count.max(2 * member.block_count).div_ceil(256);
                    pass.set_pipeline(&member.pipelines.init);
                    pass.set_bind_group(0, &member.init_group, &[]);
                    pass.dispatch_workgroups(
                        member.thread_x,
                        threads.div_ceil(member.thread_x as usize) as u32,
                        1,
                    );
                    let groups = member.source_count.div_ceil(256);
                    let (x, y) = if groups <= member.thread_x as usize {
                        (groups.max(1) as u32, 1)
                    } else {
                        (
                            member.thread_x,
                            groups.div_ceil(member.thread_x as usize) as u32,
                        )
                    };
                    pass.set_pipeline(&member.pipelines.seed);
                    pass.set_bind_group(0, &member.seed_group, &[]);
                    pass.dispatch_workgroups(x, y, 1);
                    pass.set_pipeline(&member.pipelines.prime);
                    pass.set_bind_group(0, &member.prime_group, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            for iteration in 0..iterations {
                for member in members {
                    pass.set_pipeline(&member.pipelines.relax);
                    pass.set_bind_group(
                        0,
                        &member.relax_group,
                        &[(iteration as u64 * member.params_stride) as u32],
                    );
                    member.dispatch_blocks(&mut pass, iteration);
                }
                for member in members {
                    pass.set_pipeline(&member.pipelines.publish);
                    pass.set_bind_group(0, &member.publish_groups[iteration & 1], &[]);
                    member.dispatch_blocks(&mut pass, iteration);
                }
            }
            for member in members {
                let groups = member.slot_count.div_ceil(256);
                pass.set_pipeline(&member.pipelines.finish);
                pass.set_bind_group(0, &member.finish_group, &[]);
                pass.dispatch_workgroups(
                    member.thread_x,
                    groups.div_ceil(member.thread_x as usize) as u32,
                    1,
                );
            }
        }
        for member in members {
            encoder.copy_buffer_to_buffer(
                &member.status,
                0,
                &member.status_readback,
                0,
                STATUS_BYTES,
            );
        }
    }

    /// Computes the field of `sources` (in every member) into the resident
    /// buffers, in one submission (more only if the rounds of the last call
    /// did not suffice).
    pub fn distances_resident(
        &mut self,
        sources: &[u32],
    ) -> GpuGeodesicResult<GpuResidentGeodesicField<'_>> {
        let sets = vec![sources; self.graphs.len()];
        self.distances_resident_members(&sets)
    }

    /// Like [`Self::distances_resident`], with one source set per member.
    pub fn distances_resident_members(
        &mut self,
        sources: &[&[u32]],
    ) -> GpuGeodesicResult<GpuResidentGeodesicField<'_>> {
        let mut fields = Self::distances_resident_group([(self, sources)])?;
        Ok(fields.pop().expect("one prepared object"))
    }

    /// Several prepared objects (one source set per member each) in ONE
    /// submission.
    pub fn distances_resident_group<'a, 's>(
        prepared: impl IntoIterator<Item = (&'a mut GpuPreparedGeodesic, &'s [&'s [u32]])>,
    ) -> GpuGeodesicResult<Vec<GpuResidentGeodesicField<'a>>> {
        let mut prepared: Vec<_> = prepared.into_iter().collect();
        let Some((first, _)) = prepared.first() else {
            return Ok(Vec::new());
        };
        let device = first.device.clone();
        device.check_device()?;
        let mut staged = Vec::with_capacity(prepared.len());
        for (object, sources) in prepared.iter_mut() {
            if !object.device.same_device(&device) {
                return Err(GpuMeshAssetError::Execution(
                    "geodesic group members use different devices".into(),
                )
                .into());
            }
            let sets = object.stage_sources(sources)?;
            object.source_count = sets.iter().map(Vec::len).sum();
            staged.push(sets);
        }
        let iterations = prepared
            .iter()
            .map(|(object, _)| object.expected_iterations)
            .max()
            .unwrap_or(2);
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU geodesic"),
            });
        let refs: Vec<&GpuPreparedGeodesic> = prepared.iter().map(|(object, _)| &**object).collect();
        Self::encode_rounds(&refs, true, iterations, &mut encoder);
        let submission = device.raw_queue().submit([encoder.finish()]);
        Ok(prepared
            .into_iter()
            .zip(staged)
            .map(|((prepared, _), sources)| GpuResidentGeodesicField {
                prepared,
                sources,
                submission: Some(submission.clone()),
                chunk: iterations,
                completed_iterations: 0,
                submissions: 1,
                stats: None,
            })
            .collect())
    }

    /// Uploads CPU fields (one per member) into the same resident buffers,
    /// for a same-destination A/B.
    pub fn upload_cpu_fields_resident(
        &mut self,
        fields: &[GeodesicField],
    ) -> GpuGeodesicResult<GpuResidentGeodesicField<'_>> {
        self.device.check_device()?;
        let fits = fields.len() == self.graphs.len()
            && fields
                .iter()
                .enumerate()
                .all(|(member, field)| field.node_distances().len() == self.member_nodes(member).len());
        if !fits {
            return Err(GpuMeshAssetError::Execution(
                "geodesic upload does not match the member graphs".into(),
            )
            .into());
        }
        let submission = self.write_fields(fields);
        let sources = fields
            .iter()
            .map(|field| field.source_vertices().to_vec())
            .collect();
        Ok(GpuResidentGeodesicField {
            prepared: self,
            sources,
            submission: Some(submission),
            chunk: 0,
            completed_iterations: 0,
            submissions: 1,
            stats: Some(GpuGeodesicStats {
                cpu_finish: true,
                ..Default::default()
            }),
        })
    }

    fn write_fields(&self, fields: &[GeodesicField]) -> wgpu::SubmissionIndex {
        let queue = self.device.raw_queue();
        for (member, field) in fields.iter().enumerate() {
            let offset = self.node_offsets[member];
            queue.write_buffer(
                &self.out_distances,
                offset as u64 * 8,
                bytemuck::cast_slice(field.node_distances()),
            );
            let labels: Vec<u32> = field
                .node_sources()
                .iter()
                .zip(field.node_predecessors())
                .flat_map(|(source, predecessor)| {
                    [
                        source.unwrap_or(NONE),
                        predecessor.map_or(NONE, |node| node + offset as u32),
                    ]
                })
                .collect();
            queue.write_buffer(&self.out_labels, offset as u64 * 8, bytemuck::cast_slice(&labels));
        }
        // Copy the status into its readback so the fence covers the writes.
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.status_readback, 0, STATUS_BYTES);
        queue.submit([encoder.finish()])
    }

    /// Every member's field from `bytes`: all distances, then all labels.
    fn decode_fields(&self, sources: Vec<Vec<u32>>, bytes: &[u8]) -> Vec<GeodesicField> {
        let (distance_bytes, label_bytes) = bytes.split_at(self.node_count * 8);
        let mut fields = Vec::with_capacity(self.graphs.len());
        for (member, sources) in sources.into_iter().enumerate() {
            let nodes = self.member_nodes(member);
            let offset = nodes.start as u32;
            let node_distances = distance_bytes[nodes.start * 8..nodes.end * 8]
                .chunks_exact(8)
                .map(|word| f64::from_le_bytes(word.try_into().expect("eight bytes")))
                .collect();
            let word = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("four bytes"));
            let (node_sources, predecessors) = label_bytes[nodes.start * 8..nodes.end * 8]
                .chunks_exact(8)
                .map(|pair| {
                    let (source, predecessor) = (word(&pair[..4]), word(&pair[4..]));
                    (
                        (source != NONE).then_some(source),
                        (predecessor != NONE).then(|| predecessor - offset),
                    )
                })
                .unzip();
            fields.push(self.graphs[member].field_from_parts(
                sources,
                node_distances,
                node_sources,
                predecessors,
            ));
        }
        fields
    }

    /// Field bytes of one host emit (before the status words).
    fn emit_bytes(&self, compact: bool) -> usize {
        self.node_count * if compact { 4 } else { 16 }
    }

    /// Every member's field rebuilt on the host from the packed
    /// concatenated predecessor words `bytes` ([`HostAdjacency::rebuild`]);
    /// a member whose tree is inconsistent (never expected) gets the CPU
    /// field.
    fn rebuild_fields(
        &mut self,
        sources: Vec<Vec<u32>>,
        bytes: &[u8],
    ) -> GpuGeodesicResult<Vec<GeodesicField>> {
        let mut fields = Vec::with_capacity(sources.len());
        let mut fallbacks = 0;
        for (member, sources) in sources.into_iter().enumerate() {
            let nodes = self.member_nodes(member);
            let graph = &self.graphs[member];
            let rebuilt = self.host_adjacency[member].rebuild(
                &sources,
                &bytes[nodes.start * 4..nodes.end * 4],
                nodes.start as u32,
            );
            fields.push(match rebuilt {
                Some((distances, node_sources, predecessors)) => {
                    graph.field_from_parts(sources, distances, node_sources, predecessors)
                }
                None => {
                    fallbacks += 1;
                    graph.distances(&sources)?
                }
            });
        }
        self.rebuild_fallbacks += fallbacks;
        Ok(fields)
    }

    /// Computes the field of `sources` and emits it into host memory (single
    /// graph); see [`Self::distances_to_host_members`].
    pub async fn distances_to_host(&mut self, sources: &[u32]) -> GpuGeodesicResult<GeodesicField> {
        if self.graphs.len() != 1 {
            return Err(GpuMeshAssetError::Execution(
                "distances_to_host of a multi-member geodesic object needs \
                 distances_to_host_members"
                    .into(),
            )
            .into());
        }
        let mut fields = self.distances_to_host_members(&[sources]).await?;
        Ok(fields.pop().expect("one member"))
    }

    /// Computes every member's field of its `sources` and emits it into host
    /// memory (GPU->CPU, 16 bytes per node): [`Self::submit_to_host_members`]
    /// then [`Self::receive_to_host`]. The whole field and the 16-byte status
    /// are copied into a reusable readback buffer in the same submission as
    /// the rounds and read in one mapping, so a call that finishes within
    /// them costs one round trip; otherwise it continues like
    /// [`GpuResidentGeodesicField::download_members`]. The resident buffers
    /// hold the same field afterwards. Fails while pipelined emits are in
    /// flight (receive them first).
    pub async fn distances_to_host_members(
        &mut self,
        sources: &[&[u32]],
    ) -> GpuGeodesicResult<Vec<GeodesicField>> {
        if !self.host_calls.is_empty() {
            return Err(GpuMeshAssetError::Execution(
                "geodesic host emits in flight: receive them first".into(),
            )
            .into());
        }
        // Not pipelined: a host rebuild would not be hidden, so the whole
        // field is read.
        self.submit_host_call(sources, false)?;
        Ok(self.receive_to_host().await?.expect("one emit in flight"))
    }

    /// Whether pipelined host emits read only the predecessor tree (4 bytes
    /// per node) and rebuild distances and nearest sources on the host.
    pub fn compact_host_emit(&self) -> bool {
        self.compact_emit
    }

    /// Compact host emits whose predecessor tree did not rebuild into a field
    /// (the CPU field was emitted instead); 0 unless the GPU output is
    /// inconsistent.
    #[doc(hidden)]
    pub fn host_rebuild_fallbacks(&self) -> usize {
        self.rebuild_fallbacks
    }

    /// Host emits submitted with [`Self::submit_to_host_members`] and not
    /// yet received.
    pub fn host_calls_in_flight(&self) -> usize {
        self.host_calls.len()
    }

    /// Submits one field computation of `sources` (one set per member) whose
    /// result [`Self::receive_to_host`] emits into host memory later, oldest
    /// first. Several calls may be in flight (a readback ring, one buffer per
    /// call): call N's readback and host decode overlap call N + 1's rounds,
    /// as in a stream of frames. Each call seeds its own sources, so calls
    /// are independent; while calls are in flight the resident buffers hold
    /// the working state of the latest computation (use
    /// [`Self::distances_resident`] for a resident field).
    pub fn submit_to_host_members(&mut self, sources: &[&[u32]]) -> GpuGeodesicResult<()> {
        self.submit_host_call(sources, self.compact_emit)
    }

    fn submit_host_call(&mut self, sources: &[&[u32]], compact: bool) -> GpuGeodesicResult<()> {
        self.device.check_device()?;
        let sets = self.stage_sources(sources)?;
        self.source_count = sets.iter().map(Vec::len).sum();
        let bytes = self.emit_bytes(compact) as u64;
        let size = bytes + STATUS_BYTES;
        if size > self.device.raw_limits().max_buffer_size {
            // No single readback fits: the receive computes and downloads it.
            self.host_calls.push_back(HostCall {
                sources: sets,
                pending: None,
            });
            return Ok(());
        }
        let device = self.device.clone();
        let readback = self.free_readbacks[compact as usize].pop().unwrap_or_else(|| {
            device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute geodesic field readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let chunk = self.expected_iterations;
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU geodesic to host"),
            });
        Self::encode_rounds(&[&*self], true, chunk, &mut encoder);
        if compact {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BoolCompute GPU geodesic predecessor pack"),
                    timestamp_writes: None,
                });
                let groups = self.node_count.div_ceil(4).div_ceil(256);
                pass.set_pipeline(&self.pipelines.pack);
                pass.set_bind_group(0, &self.pack_group, &[]);
                pass.dispatch_workgroups(
                    self.thread_x,
                    groups.div_ceil(self.thread_x as usize) as u32,
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(&self.pending, 0, &readback, 0, bytes);
        } else {
            encoder.copy_buffer_to_buffer(&self.out_distances, 0, &readback, 0, bytes / 2);
            encoder.copy_buffer_to_buffer(&self.out_labels, 0, &readback, bytes / 2, bytes / 2);
        }
        encoder.copy_buffer_to_buffer(&self.status, 0, &readback, bytes, STATUS_BYTES);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let mapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let signal = mapped.clone();
        let (sender, receiver) = oneshot::channel();
        readback
            .slice(..size)
            .map_async(wgpu::MapMode::Read, move |result| {
                signal.store(true, std::sync::atomic::Ordering::Release);
                let _ = sender.send(result);
            });
        self.host_calls.push_back(HostCall {
            sources: sets,
            pending: Some(PendingEmit {
                readback,
                compact,
                chunk,
                submission,
                mapped,
                receiver,
            }),
        });
        Ok(())
    }

    /// The oldest submitted call's fields in host memory (one per member,
    /// bit-identical to [`SurfaceGeodesic::distances`]), waiting for it;
    /// `None` when no call is in flight. A call whose rounds did not reach
    /// the fixpoint is recomputed with continuation submissions; one the GPU
    /// flagged for the CPU finish is computed by the CPU.
    pub async fn receive_to_host(&mut self) -> GpuGeodesicResult<Option<Vec<GeodesicField>>> {
        let Some(HostCall { sources, pending }) = self.host_calls.pop_front() else {
            return Ok(None);
        };
        let Some(PendingEmit {
            readback,
            compact,
            chunk,
            submission,
            mapped,
            receiver,
        }) = pending
        else {
            return Ok(Some(self.rerun_to_host(&sources).await?));
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Err(error) = self.device.finish_polled_until(submission, move || {
            mapped.load(std::sync::atomic::Ordering::Acquire)
        }).await {
            readback.unmap();
            return Err(error.into());
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (submission, mapped);
        let result = receiver
            .await
            .map_err(|_| GpuMeshAssetError::Execution("geodesic map callback dropped".into()))?;
        if let Err(error) = result {
            readback.unmap();
            return Err(GpuMeshAssetError::Execution(error.to_string()).into());
        }
        let bytes = self.emit_bytes(compact);
        let mut sources = Some(sources);
        let (status, fields) = {
            let view = match readback.slice(..bytes as u64 + STATUS_BYTES).get_mapped_range() {
                Ok(view) => view,
                Err(error) => {
                    readback.unmap();
                    return Err(GpuMeshAssetError::Execution(error.to_string()).into());
                }
            };
            let status: Vec<u32> = view[bytes..]
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
                .collect();
            let finished = (status[3] as usize) < chunk && status[1] == 0;
            let fields = finished.then(|| {
                let sources = sources.take().expect("sources");
                if compact {
                    self.rebuild_fields(sources, &view[..bytes])
                } else {
                    Ok(self.decode_fields(sources, &view[..bytes]))
                }
            });
            (status, fields)
        };
        readback.unmap();
        self.free_readbacks[compact as usize].push(readback);
        self.device.check_device()?;
        let busy = status[3] as usize;
        let done = busy < chunk;
        if done {
            self.expected_iterations = next_chunk(busy);
        }
        if let Some(fields) = fields {
            return Ok(Some(fields?));
        }
        let sources = sources.expect("sources");
        if done {
            // Flagged by the GPU (equal-distance tight edge or overflow):
            // the exact CPU field, also into the resident buffers.
            let mut fields = Vec::with_capacity(sources.len());
            for (graph, sources) in self.graphs.iter().zip(&sources) {
                fields.push(graph.distances(sources)?);
            }
            self.write_fields(&fields);
            return Ok(Some(fields));
        }
        // Too few rounds: recompute with continuation submissions.
        Ok(Some(self.rerun_to_host(&sources).await?))
    }

    /// The fields of `sources` through the resident path (more submissions
    /// or the CPU finish as needed), then downloaded.
    async fn rerun_to_host(&mut self, sources: &[Vec<u32>]) -> GpuGeodesicResult<Vec<GeodesicField>> {
        let sets: Vec<&[u32]> = sources.iter().map(Vec::as_slice).collect();
        self.distances_resident_members(&sets)?.download_members().await
    }

    /// Rounds after which a call gives up on the GPU fixpoint.
    fn iteration_cap(&self) -> usize {
        (8 * self.block_count).max(4096)
    }
}

/// One member's adjacency in original node order, for the host rebuild of a
/// compact emit: the same sorted, deduplicated `(target, length)` lists as
/// [`SurfaceGeodesic`], contiguous.
struct HostAdjacency {
    offsets: Vec<u32>,
    targets: Vec<u32>,
    lengths: Vec<f64>,
}

impl HostAdjacency {
    fn new(graph: &SurfaceGeodesic) -> Self {
        let count = graph.node_count();
        let mut offsets = Vec::with_capacity(count + 1);
        let mut targets = Vec::new();
        let mut lengths = Vec::new();
        offsets.push(0);
        for node in 0..count {
            for (target, length) in graph.node_neighbors(node) {
                targets.push(target);
                lengths.push(length);
            }
            // Fits: the GPU edge offsets of the same edges are u32.
            offsets.push(targets.len() as u32);
        }
        Self {
            offsets,
            targets,
            lengths,
        }
    }

    /// Distances, nearest sources and predecessors of a member from its
    /// predecessor words (little-endian; concatenated node indices starting at `offset`,
    /// `NONE` for none). Sources get `0.0` and themselves; every other node
    /// with a predecessor `p` gets `d(p) + length(node -> p)` and `p`'s
    /// source; the rest stay unreached. These are exactly the identities the
    /// GPU `finish` pass verified bit for bit before it accepted `p` (same
    /// source, `d(p) + length == d(node)` in binary64), so the result is the
    /// GPU field, i.e. the CPU field. `None` if the words are not such a tree
    /// (out of range, not a neighbor, a source with a predecessor, a chain
    /// that does not end at a source).
    #[allow(clippy::type_complexity)]
    fn rebuild(
        &self,
        sources: &[u32],
        bytes: &[u8],
        offset: u32,
    ) -> Option<(Vec<f64>, Vec<Option<u32>>, Vec<Option<u32>>)> {
        let count = self.offsets.len() - 1;
        if bytes.len() != count * 4 {
            return None;
        }
        let mut parent = Vec::with_capacity(count);
        for word in bytes.chunks_exact(4) {
            let word = u32::from_le_bytes(word.try_into().expect("four bytes"));
            parent.push(if word == NONE {
                NONE
            } else {
                let node = word.wrapping_sub(offset);
                if node as usize >= count {
                    return None;
                }
                node
            });
        }
        let mut distance = vec![f64::INFINITY; count];
        let mut source = vec![NONE; count];
        for &vertex in sources {
            let node = vertex as usize;
            if parent[node] != NONE {
                return None;
            }
            distance[node] = 0.0;
            source[node] = vertex;
        }
        let mut chain: Vec<u32> = Vec::new();
        for start in 0..count {
            if source[start] != NONE || parent[start] == NONE {
                continue;
            }
            // Walk up to the first node whose label is known, then set the
            // chain top-down.
            let mut node = start;
            while source[node] == NONE {
                let up = parent[node];
                if up == NONE || chain.len() >= count {
                    return None;
                }
                chain.push(node as u32);
                node = up as usize;
            }
            while let Some(child) = chain.pop() {
                let child = child as usize;
                let up = parent[child];
                let edges = self.offsets[child] as usize..self.offsets[child + 1] as usize;
                let slot = edges.clone().find(|&edge| self.targets[edge] == up)?;
                distance[child] = distance[up as usize] + self.lengths[slot];
                source[child] = source[up as usize];
            }
        }
        let some = |word: u32| (word != NONE).then_some(word);
        Some((
            distance,
            source.into_iter().map(some).collect(),
            parent.into_iter().map(some).collect(),
        ))
    }
}

/// One host emit in flight: its validated sources and, unless its field
/// readback would exceed the device's buffer size, its submission.
struct HostCall {
    sources: Vec<Vec<u32>>,
    pending: Option<PendingEmit>,
}

/// A submitted host emit: the readback (field or predecessor tree, then
/// status), the rounds it encoded and its mapping signal.
struct PendingEmit {
    readback: wgpu::Buffer,
    /// The readback holds the packed predecessor tree.
    compact: bool,
    chunk: usize,
    submission: wgpu::SubmissionIndex,
    mapped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// Fields computing (or computed) into a prepared object's buffers.
pub struct GpuResidentGeodesicField<'a> {
    prepared: &'a mut GpuPreparedGeodesic,
    /// Sorted, deduplicated sources of every member.
    sources: Vec<Vec<u32>>,
    submission: Option<wgpu::SubmissionIndex>,
    chunk: usize,
    completed_iterations: usize,
    submissions: usize,
    stats: Option<GpuGeodesicStats>,
}

impl GpuResidentGeodesicField<'_> {
    /// `f64` distance of every graph node (members concatenated, each in its
    /// original node order; positive infinity when unreached). Exact once
    /// [`Self::wait`] returned.
    pub fn distances_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.out_distances
    }

    /// `[nearest source, predecessor]` u32 pairs per graph node, `u32::MAX`
    /// for none. The source is a member vertex; the predecessor a
    /// concatenated node index (member start + node). Exact once
    /// [`Self::wait`] returned.
    pub fn labels_buffer(&self) -> &wgpu::Buffer {
        &self.prepared.out_labels
    }

    /// Output node range of a member in the resident buffers.
    pub fn member_nodes(&self, member: usize) -> std::ops::Range<usize> {
        self.prepared.member_nodes(member)
    }

    /// Sorted, deduplicated sources of a member's field.
    pub fn source_vertices(&self, member: usize) -> &[u32] {
        &self.sources[member]
    }

    /// Waits until the resident buffers hold the exact fields (reads a
    /// 16-byte status; runs more rounds or the CPU finish when needed).
    pub async fn wait(&mut self) -> GpuGeodesicResult<GpuGeodesicStats> {
        if let Some(stats) = self.stats {
            if let Some(submission) = self.submission.clone() {
                read(
                    &self.prepared.device,
                    &self.prepared.status_readback,
                    16,
                    Some(submission),
                )
                .await?;
                self.submission = None;
            }
            return Ok(stats);
        }
        loop {
            let bytes = read(
                &self.prepared.device,
                &self.prepared.status_readback,
                STATUS_BYTES,
                self.submission.take(),
            )
            .await?;
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
                .collect();
            let busy = words[3] as usize;
            if busy < self.chunk {
                let iterations = self.completed_iterations + busy;
                let prepared = &mut *self.prepared;
                prepared.expected_iterations = next_chunk(iterations);
                let mut stats = GpuGeodesicStats {
                    iterations,
                    submissions: self.submissions,
                    relaxed_blocks: words[2],
                    cpu_finish: false,
                };
                if words[1] != 0 {
                    self.finish_on_cpu().await?;
                    stats.cpu_finish = true;
                }
                self.stats = Some(stats);
                return Ok(stats);
            }
            self.completed_iterations += self.chunk;
            if self.completed_iterations >= self.prepared.iteration_cap() {
                self.finish_on_cpu().await?;
                let stats = GpuGeodesicStats {
                    iterations: self.completed_iterations,
                    submissions: self.submissions,
                    relaxed_blocks: words[2],
                    cpu_finish: true,
                };
                self.stats = Some(stats);
                return Ok(stats);
            }
            self.chunk = (self.chunk * 2).clamp(2, MAX_CHUNK);
            let prepared = &*self.prepared;
            let queue = prepared.device.raw_queue();
            // Clear the flag and the busy round; keep the rest of the state.
            queue.write_buffer(&prepared.status, 4, &0u32.to_le_bytes());
            queue.write_buffer(&prepared.status, 12, &0u32.to_le_bytes());
            let mut encoder =
                prepared
                    .device
                    .raw_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute GPU geodesic continuation"),
                    });
            GpuPreparedGeodesic::encode_rounds(&[prepared], false, self.chunk, &mut encoder);
            self.submission = Some(queue.submit([encoder.finish()]));
            self.submissions += 1;
        }
    }

    async fn finish_on_cpu(&mut self) -> GpuGeodesicResult<()> {
        let mut fields = Vec::with_capacity(self.sources.len());
        for (graph, sources) in self.prepared.graphs.iter().zip(&self.sources) {
            fields.push(graph.distances(sources)?);
        }
        let submission = self.prepared.write_fields(&fields);
        read(
            &self.prepared.device,
            &self.prepared.status_readback,
            16,
            Some(submission),
        )
        .await?;
        Ok(())
    }

    /// Downloads the whole field of a single-graph object (16 bytes per
    /// node).
    pub async fn download(self) -> GpuGeodesicResult<GeodesicField> {
        if self.prepared.graphs.len() != 1 {
            return Err(GpuMeshAssetError::Execution(
                "download of a multi-member geodesic object needs download_members".into(),
            )
            .into());
        }
        Ok(self.download_members().await?.pop().expect("one member"))
    }

    /// Downloads every member's whole field (16 bytes per node).
    pub async fn download_members(mut self) -> GpuGeodesicResult<Vec<GeodesicField>> {
        self.wait().await?;
        let prepared = &*self.prepared;
        let n = prepared.node_count as u64;
        let bytes = download(
            &prepared.device,
            &[(&prepared.out_distances, n * 8), (&prepared.out_labels, n * 8)],
        )
        .await?;
        Ok(prepared.decode_fields(self.sources, &bytes))
    }

    /// Downloads only the source vertices' distances of every member (8
    /// bytes per vertex).
    pub async fn download_vertex_distances(mut self) -> GpuGeodesicResult<Vec<Vec<f64>>> {
        self.wait().await?;
        let prepared = &*self.prepared;
        let parts: Vec<(&wgpu::Buffer, u64, u64)> = prepared
            .graphs
            .iter()
            .enumerate()
            .map(|(member, graph)| {
                (
                    &prepared.out_distances,
                    prepared.node_offsets[member] as u64 * 8,
                    graph.mesh().vertex_count() as u64 * 8,
                )
            })
            .collect();
        let bytes = download_ranges(&prepared.device, &parts).await?;
        let mut values = bytes
            .chunks_exact(8)
            .map(|word| f64::from_le_bytes(word.try_into().expect("eight bytes")));
        Ok(prepared
            .graphs
            .iter()
            .map(|graph| values.by_ref().take(graph.mesh().vertex_count()).collect())
            .collect())
    }
}

async fn download(
    device: &GpuMeshDevice,
    parts: &[(&wgpu::Buffer, u64)],
) -> GpuMeshAssetResult<Vec<u8>> {
    let ranges: Vec<_> = parts.iter().map(|&(buffer, size)| (buffer, 0, size)).collect();
    download_ranges(device, &ranges).await
}

/// Copies `(buffer, offset, size)` ranges back to back and reads them.
async fn download_ranges(
    device: &GpuMeshDevice,
    parts: &[(&wgpu::Buffer, u64, u64)],
) -> GpuMeshAssetResult<Vec<u8>> {
    let total: u64 = parts.iter().map(|(_, _, size)| size).sum();
    let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("BoolCompute geodesic readback"),
        size: total.max(4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&Default::default());
    let mut at = 0;
    for &(buffer, offset, size) in parts {
        encoder.copy_buffer_to_buffer(buffer, offset, &readback, at, size);
        at += size;
    }
    let submission = device.raw_queue().submit([encoder.finish()]);
    let mut bytes = read(device, &readback, total.max(4), Some(submission)).await?;
    bytes.truncate(total as usize);
    Ok(bytes)
}

async fn read(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> GpuMeshAssetResult<Vec<u8>> {
    map_read(device, buffer, size, submission, <[u8]>::to_vec).await
}

/// Maps `buffer` after `submission` and applies `f` to its first `size`
/// bytes.
async fn map_read<R>(
    device: &GpuMeshDevice,
    buffer: &wgpu::Buffer,
    size: u64,
    submission: Option<wgpu::SubmissionIndex>,
    f: impl FnOnce(&[u8]) -> R,
) -> GpuMeshAssetResult<R> {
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
        .map_err(|_| GpuMeshAssetError::Execution("geodesic map callback dropped".into()))?;
    pending.settled();
    if let Err(error) = mapped {
        buffer.unmap();
        return Err(GpuMeshAssetError::Execution(error.to_string()));
    }
    let value = {
        let view = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        f(&view)
    };
    buffer.unmap();
    device.check_device()?;
    Ok(value)
}

/// Development tuning override for native screens.
fn tuning(name: &str, default: usize) -> usize {
    crate::screen_env::var(name)
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}
