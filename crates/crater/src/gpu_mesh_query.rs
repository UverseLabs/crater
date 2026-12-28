//! Prepared GPU-resident spatial queries over one immutable triangle mesh.
//!
//! Mesh geometry, a query-optimized BVH, query points, and output remain on
//! one WebGPU device. Dispatch never performs an implicit output download;
//! CPU materialization is an explicit operation on the returned resident
//! handle.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use futures_channel::oneshot;
use glam::Vec3;
use wgpu::util::DeviceExt;

#[path = "gpu_statistical_classification.rs"]
mod statistical_classification;
pub use statistical_classification::{GpuClassifiedStatisticalOutliers, GpuPreparedStatisticalClassifier};

#[cfg(test)]
#[path = "gpu_minimal_upload_tests.rs"]
mod minimal_upload_tests;

#[path = "gpu_mapping_progress.rs"]
mod mapping_progress;
#[cfg(test)]
#[path = "gpu_mapping_progress_tests.rs"]
mod mapping_progress_tests;
#[cfg(test)]
#[path = "gpu_radius_layout_tests.rs"]
mod radius_layout_tests;
#[cfg(test)]
#[path = "gpu_projection_dispatch_tests.rs"]
mod projection_dispatch_tests;

use crate::bvh::{Bvh, PackedBvhNode};
use crate::gpu_asset::{GpuMeshAssetError, GpuMeshAssetResult, GpuMeshDevice};
use crate::pointcloud::{PointCloud, PointProjection};
use crate::{ClosestProjection, FillRule, Mesh, Ray, RayHit, RayProjection};

#[cfg(target_arch = "wasm32")]
use std::rc::Rc as QueryShared;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc as QueryShared;

const QUERY_WORKGROUP_SIZE: u32 = 128;
const GPU_POINT_QUERY_WORKGROUP_SIZE: u32 = 64;
/// Threads per closest-point query and their workgroup size
/// (`closest_projections` in `gpu_mesh_query.wgsl`).
const GPU_CLOSEST_QUERY_LANES: usize = 8;
const GPU_CLOSEST_QUERY_WORKGROUP_SIZE: u32 = 64;
/// Threads of one cooperative closest-point query (`closest_projections_coop`).
const GPU_CLOSEST_COOP_SIZE: usize = 32;
/// Groups use the cooperative pass from this many source triangles.
const GPU_CLOSEST_GROUP_COOP_TRIANGLES: usize = 1 << 17;
/// From this many queries, single batches on meshes below
/// GPU_CLOSEST_GROUP_COOP_TRIANGLES use the eight-lane kernel.
const GPU_CLOSEST_SPLIT_QUERIES: usize = 1 << 17;
/// Near-surface batches (ICP) on meshes from the cooperative threshold take
/// the eight-lane kernel from this many queries: Huge ICP 32k samples 35 vs
/// 56 ms, 261k samples 90 vs 305 ms; at 8k the cooperative pass is ahead
/// (14.0 vs 15.4 ms).
const GPU_CLOSEST_NEAR_SURFACE_SPLIT_QUERIES: usize = 1 << 14;
/// Threads cooperating on one point-cloud query (`gpu_pointcloud_query.wgsl`).
const GPU_POINT_QUERY_LANES: usize = 8;
/// Lanes per query for clouds of at least `GPU_POINT_QUERY_WIDE_POINTS`:
/// deeper trees make each search longer, and splitting it further pays off.
const GPU_POINT_QUERY_WIDE_LANES: usize = 32;
const GPU_POINT_QUERY_WIDE_POINTS: usize = 1 << 20;
/// Single batches use the cooperative pass from this many cloud points
/// (Medium, 15k points, 4,096 queries: 0.114-0.130 vs 0.150-0.160 ms; was
/// 2^16).
const GPU_POINT_QUERY_COOP_POINTS: usize = 1 << 12;
/// Threads of one cooperative point-cloud query (`nearest_points_coop`):
/// point searches are narrower than closest-point ones (16 beat 32 and 64).
const GPU_POINT_QUERY_COOP_SIZE: usize = 16;
const QUERY_STACK_CAPACITY: u32 = 64;
/// Uncertain-containment records (`gpu_mesh_parity.wgsl`): five words each
/// (query index, unsigned `w`, point), after a one-word count.
const UNCERTAIN_RECORD_WORDS: usize = 5;
/// Records copied back with every exact-sign batch; more take a second copy.
const UNCERTAIN_PREFIX_RECORDS: usize = 1024;
/// Fixes up to this many are queued writes; more use one scatter dispatch.
const SIGN_FIX_QUEUED_WRITES: usize = 16;
/// Coordinates below this magnitude (nonzero) may be flushed by the GPU, so
/// their queries are decided on the host (`w = 1` in the query point).
const EXACT_SCREEN_TINY: f32 = 9.860_761e-32; // 2^-103
const GPU_POINT_QUERY_STACK_CAPACITY: u32 = 32;
pub(crate) const MAX_GPU_QUERY_COORDINATE: f32 = 1.0e18;
// A single-sample leaf avoids divergent per-leaf scans in repeated GPU
// batches. Preparation pays the larger immutable node buffer once, and the
// exact device-limit preflight below bounds that residency explicitly.
const GPU_POINT_LEAF_SIZE: usize = 1;
const GPU_POINT_LEAF_BIT: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedPosition([f32; 4]);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedTriangle([u32; 4]);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedProjection([f32; 4]);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedPointProjection([u32; 2]);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedPointNode {
    minimum: [f32; 3],
    left_or_first: u32,
    maximum: [f32; 3],
    right_or_count: u32,
}

impl PackedPointNode {
    fn placeholder() -> Self {
        Self {
            minimum: [0.0; 3],
            left_or_first: 0,
            maximum: [0.0; 3],
            right_or_count: GPU_POINT_LEAF_BIT | 1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedRay {
    origin_max: [f32; 4],
    direction: [f32; 4],
}

/// Minimal first-hit result intended for GPU-resident visibility, picking,
/// and rendering pipelines. Full triangle, barycentric, and normal data stay
/// available from the CPU [`RayHit`] API.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuRayHitProjection {
    pub position: Vec3,
    pub distance: f32,
}

struct PreparedMeshQueryInner {
    device: GpuMeshDevice,
    /// Source triangle of every BVH-ordered triangle.
    triangle_order: Vec<u32>,
    /// The CPU mesh (shared, not copied): its topology, for kernels that
    /// need triangle adjacency.
    mesh: Mesh,
    positions: wgpu::Buffer,
    ordered_triangles: wgpu::Buffer,
    nodes: wgpu::Buffer,
    /// Host copy of the GPU geometry for the exact containment pass of
    /// uncertain queries, downloaded on first use and dropped on refit.
    host_geometry: std::sync::Mutex<Option<std::sync::Arc<HostQueryGeometry>>>,
    /// The bits of the CPU's `point_to_plane_length_unit` of the current
    /// positions (GPU point-to-plane ICP): of the mesh at preparation, of the
    /// positions of each [`GpuRefittableMeshQuery::update_positions`], and 1
    /// after [`GpuRefittableMeshQuery::update_positions_from_buffer`], whose
    /// positions the host never sees.
    length_unit: std::sync::atomic::AtomicU64,
    /// Whether every vertex is a corner of some triangle (the length unit
    /// then follows from all positions); computed on the first refit.
    all_vertices_referenced: std::sync::OnceLock<bool>,
    vertex_count: usize,
    triangle_count: usize,
    node_count: usize,
    max_depth: u32,
    resident_bytes: u64,
}

/// The prepared query geometry as the GPU holds it (positions, BVH-ordered
/// triangles, nodes), for exact host decisions.
struct HostQueryGeometry {
    positions: Vec<Vec3>,
    ordered_triangles: Vec<[u32; 4]>,
    nodes: Vec<PackedBvhNode>,
}

impl HostQueryGeometry {
    fn triangle(&self, ordered: usize) -> [Vec3; 3] {
        let [a, b, c, _] = self.ordered_triangles[ordered];
        [a, b, c].map(|vertex| self.positions[vertex as usize])
    }

    /// The exact CPU containment of `point` under `rule` (EvenOdd: inside
    /// the closed root box with odd `+X` parity; NonZero: nonzero winding).
    fn inside(&self, point: Vec3, rule: SignRule) -> bool {
        if rule == SignRule::NonZero {
            crate::bvh::exact_crossings_in(&self.nodes, point, |ordered| self.triangle(ordered))
                .winding
                != 0
        } else {
            crate::bvh::exact_even_odd_in(&self.nodes, point, |ordered| self.triangle(ordered))
        }
    }
}

/// How a closest-point batch signs its squared distances.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SignRule {
    Unsigned,
    /// Winding normal of the nearest triangle (`OrientedSheet`).
    Oriented,
    /// Exact ray parity (`EvenOdd`), a pass after the unsigned closest point.
    EvenOdd,
    /// Exact winding number (`NonZero` distance maps), the same pass.
    NonZero,
}

/// Header words of [`GpuPreparedMeshQuery::ordered_vertex_adjacency`].
pub(crate) const ADJACENCY_HEADER_WORDS: usize = 8;

/// Immutable mesh geometry and a query-optimized BVH uploaded once for
/// repeated GPU-resident spatial-query batches.
#[derive(Clone)]
pub struct GpuPreparedMeshQuery {
    inner: QueryShared<PreparedMeshQueryInner>,
}

struct PreparedPointCloudQueryInner {
    device: GpuMeshDevice,
    ordered_points: wgpu::Buffer,
    nodes: wgpu::Buffer,
    point_count: usize,
    node_count: usize,
    max_depth: u32,
    resident_bytes: u64,
}

/// Immutable point cloud and a balanced point BVH uploaded once for repeated
/// GPU-resident nearest-sample batches. Source-order IDs are retained exactly,
/// including duplicate positions and unstructured samples.
#[derive(Clone)]
pub struct GpuPreparedPointCloudQuery {
    inner: QueryShared<PreparedPointCloudQueryInner>,
}

impl GpuMeshDevice {
    /// Builds a trace-optimized BVH and uploads its exact indexed triangle
    /// soup. Open, non-manifold, duplicated, conflicting, and degenerate
    /// triangles are retained.
    pub fn prepare_mesh_query(&self, mesh: &Mesh) -> GpuMeshAssetResult<GpuPreparedMeshQuery> {
        Ok(self.prepare_mesh_query_with_bvh(mesh)?.0)
    }

    /// A mesh query whose positions may change: see
    /// [`GpuRefittableMeshQuery`].
    pub fn prepare_refittable_mesh_query(
        &self,
        mesh: &Mesh,
    ) -> GpuMeshAssetResult<GpuRefittableMeshQuery> {
        self.prepare_refittable_mesh_query_and_bvh(mesh)
            .map(|(query, _)| query)
    }

    /// [`Self::prepare_refittable_mesh_query`] and the host BVH it uploaded
    /// (its node order and triangle order are the GPU's).
    pub(crate) fn prepare_refittable_mesh_query_and_bvh(
        &self,
        mesh: &Mesh,
    ) -> GpuMeshAssetResult<(GpuRefittableMeshQuery, Bvh)> {
        let (query, bvh) = self.prepare_mesh_query_with_bvh(mesh)?;
        // Node indices grouped by depth, deepest first.
        let mut depths = vec![0u32; bvh.nodes.len()];
        let mut by_depth: Vec<Vec<u32>> = Vec::new();
        for (index, node) in bvh.nodes.iter().enumerate() {
            // Parents precede children, so a node's depth is known here.
            let depth = depths[index] as usize;
            if by_depth.len() <= depth {
                by_depth.resize_with(depth + 1, Vec::new);
            }
            by_depth[depth].push(index as u32);
            if node.right_or_count & 0x8000_0000 == 0 {
                depths[node.left_or_first as usize] = depth as u32 + 1;
                depths[node.right_or_count as usize] = depth as u32 + 1;
            }
        }
        let mut level_nodes = Vec::with_capacity(bvh.nodes.len());
        let mut levels = Vec::with_capacity(by_depth.len());
        for nodes in by_depth.iter().rev() {
            levels.push((level_nodes.len() as u32, nodes.len() as u32));
            level_nodes.extend_from_slice(nodes);
        }
        // Consecutive levels of at most REFIT_RUN_NODES nodes run in one
        // workgroup (`refit_level_run`); their (first, count) pairs follow
        // the node indices. Larger levels keep one dispatch each.
        let limits = self.raw_limits();
        let mut steps = Vec::with_capacity(levels.len());
        let mut params_records = Vec::with_capacity(levels.len());
        let mut level = 0;
        while level < levels.len() {
            let mut end = level;
            while end < levels.len()
                && end - level < REFIT_MAX_RUN_LEVELS
                && levels[end].1 as usize <= REFIT_RUN_NODES
            {
                end += 1;
            }
            if end - level >= 2 {
                params_records.push((level_nodes.len() as u32, (end - level) as u32));
                for &(first, count) in &levels[level..end] {
                    level_nodes.extend_from_slice(&[first, count]);
                }
                steps.push(None);
                level = end;
            } else {
                let (first, count) = levels[level];
                params_records.push((first, count));
                steps.push(Some(dispatch_dimensions_for_workgroup(
                    limits,
                    count as usize,
                    64,
                )?));
                level += 1;
            }
        }
        let params_stride = limits.min_uniform_buffer_offset_alignment.max(8);
        let mut params = vec![0u32; params_records.len() * (params_stride / 4) as usize];
        for (step, &(first, count)) in params_records.iter().enumerate() {
            let at = step * (params_stride / 4) as usize;
            params[at] = first;
            params[at + 1] = count;
        }
        let device = self.raw_device();
        let level_nodes = create_init_buffer(
            device,
            "BoolCompute refit level nodes",
            bytemuck::cast_slice(&level_nodes),
            wgpu::BufferUsages::STORAGE,
        );
        let params = create_init_buffer(
            device,
            "BoolCompute refit level ranges",
            bytemuck::cast_slice(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let (layout, _, _) = self.refit_pipeline();
        let inner = &query.inner;
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute refit bind group"),
            layout,
            entries: &[
                entry(0, &inner.positions),
                entry(1, &inner.ordered_triangles),
                entry(2, &inner.nodes),
                entry(3, &level_nodes),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params,
                        offset: 0,
                        size: wgpu::BufferSize::new(8),
                    }),
                },
            ],
        });
        let packed_size = (inner.vertex_count as u64)
            .checked_mul(12)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        let packed = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute refit xyz upload"),
            size: packed_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let expand = self.expand_pipeline();
        let expand_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute refit position expansion"),
            layout: &expand.get_bind_group_layout(0),
            entries: &[entry(0, &packed), entry(1, &inner.positions)],
        });
        let expand_dispatch = dispatch_dimensions_for_workgroup(limits, inner.vertex_count, 64)?;
        Ok((
            GpuRefittableMeshQuery {
                query,
                _level_nodes: level_nodes,
                _params: params,
                params_stride,
                steps,
                bind_group,
                packed,
                expand_bind_group,
                expand_dispatch,
            },
            bvh,
        ))
    }

    fn prepare_mesh_query_with_bvh(
        &self,
        mesh: &Mesh,
    ) -> GpuMeshAssetResult<(GpuPreparedMeshQuery, Bvh)> {
        self.check_device()?;
        if mesh.triangle_count() == 0 {
            return Err(GpuMeshAssetError::EmptyTopology);
        }
        if mesh.vertices().iter().any(|position| {
            let position = Vec3::from(*position);
            !position.is_finite() || position.abs().max_element() > MAX_GPU_QUERY_COORDINATE
        }) {
            return Err(GpuMeshAssetError::UnsupportedNumericRange {
                operation: "GPU-resident closest queries",
                observed: mesh
                    .vertices()
                    .iter()
                    .flat_map(|position| position.iter())
                    .map(|value| value.abs())
                    .fold(0.0_f32, f32::max),
                limit: MAX_GPU_QUERY_COORDINATE,
            });
        }

        let bvh = Bvh::build_for_queries(mesh);
        let required_stack = bvh.max_depth.saturating_add(2);
        if required_stack > QUERY_STACK_CAPACITY {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "closest-query traversal stack depth",
                required: u64::from(required_stack),
                limit: u64::from(QUERY_STACK_CAPACITY),
            });
        }

        let limits = self.raw_limits();
        validate_gpu_mesh_query_resource_limits(
            limits,
            mesh.vertex_count(),
            mesh.triangle_count(),
            bvh.nodes.len(),
            0,
        )?;

        let packed_positions = try_map(mesh.vertices(), "query position packing", |position| {
            PackedPosition([position[0], position[1], position[2], 0.0])
        })?;

        let packed_triangles = try_map(
            &bvh.triangle_order,
            "ordered query triangle packing",
            |triangle_id| {
                let triangle = mesh.triangles()[*triangle_id as usize];
                PackedTriangle([triangle[0], triangle[1], triangle[2], *triangle_id])
            },
        )?;

        let positions = create_init_buffer(
            self.raw_device(),
            "BoolCompute prepared query positions",
            bytemuck::cast_slice(&packed_positions),
            // Refittable queries write new positions here and read them back
            // (`GpuRefittableMeshQuery::download_positions`).
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let ordered_triangles = create_init_buffer(
            self.raw_device(),
            "BoolCompute prepared ordered query triangles",
            bytemuck::cast_slice(&packed_triangles),
            // Read back for exact host decisions of uncertain queries.
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let nodes = create_init_buffer(
            self.raw_device(),
            "BoolCompute prepared query BVH nodes",
            bytemuck::cast_slice(&bvh.nodes),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let resident_bytes = bytes::<PackedPosition>(mesh.vertex_count())?
            .checked_add(bytes::<PackedTriangle>(mesh.triangle_count())?)
            .ok_or(GpuMeshAssetError::IndexCapacity)?
            .checked_add(bytes::<PackedBvhNode>(bvh.nodes.len())?)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;

        let query = GpuPreparedMeshQuery {
            inner: QueryShared::new(PreparedMeshQueryInner {
                device: self.clone(),
                triangle_order: bvh.triangle_order.clone(),
                mesh: mesh.clone(),
                positions,
                ordered_triangles,
                nodes,
                host_geometry: std::sync::Mutex::new(None),
                length_unit: std::sync::atomic::AtomicU64::new(
                    crate::registration::point_to_plane_length_unit(mesh).to_bits(),
                ),
                all_vertices_referenced: std::sync::OnceLock::new(),
                vertex_count: mesh.vertex_count(),
                triangle_count: mesh.triangle_count(),
                node_count: bvh.nodes.len(),
                max_depth: bvh.max_depth,
                resident_bytes,
            }),
        };
        Ok((query, bvh))
    }

    /// Builds and uploads an immutable nearest-sample tree. Point clouds have
    /// no manifold requirement; every retained source sample participates.
    pub fn prepare_point_cloud_query(
        &self,
        cloud: &PointCloud,
    ) -> GpuMeshAssetResult<GpuPreparedPointCloudQuery> {
        self.check_device()?;
        if let Some(index) = cloud.points().iter().position(|point| {
            !point.is_finite() || point.abs().max_element() > MAX_GPU_QUERY_COORDINATE
        }) {
            return Err(GpuMeshAssetError::InvalidQueryPoint { index });
        }
        let point_count = cloud.len();
        let _ = u32::try_from(point_count).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        let mut indices = (0..point_count as u32).collect::<Vec<_>>();
        let mut nodes = Vec::new();
        let mut ordered_points = Vec::new();
        nodes
            .try_reserve(point_count.div_ceil(GPU_POINT_LEAF_SIZE).saturating_mul(2))
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "GPU point-cloud BVH nodes",
            })?;
        ordered_points.try_reserve_exact(point_count).map_err(|_| {
            GpuMeshAssetError::Allocation {
                resource: "GPU ordered point positions",
            }
        })?;
        let max_depth = build_gpu_point_tree(
            cloud.points(),
            &mut indices,
            &mut nodes,
            &mut ordered_points,
            0,
        )?;
        let required_stack = max_depth.saturating_add(2);
        if required_stack > GPU_POINT_QUERY_STACK_CAPACITY {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "point-cloud query traversal stack depth",
                required: u64::from(required_stack),
                limit: u64::from(GPU_POINT_QUERY_STACK_CAPACITY),
            });
        }
        let limits = self.raw_limits();
        validate_gpu_pointcloud_query_resource_limits(limits, point_count, nodes.len(), 0)?;
        let point_buffer = create_init_buffer(
            self.raw_device(),
            "BoolCompute prepared ordered point cloud",
            bytemuck::cast_slice(&ordered_points),
            wgpu::BufferUsages::STORAGE,
        );
        let node_buffer = create_init_buffer(
            self.raw_device(),
            "BoolCompute prepared point-cloud BVH nodes",
            bytemuck::cast_slice(&nodes),
            wgpu::BufferUsages::STORAGE,
        );
        let node_bytes = bytes::<PackedPointNode>(nodes.len())?;
        let resident_bytes = bytes::<PackedPosition>(point_count)?
            .checked_add(node_bytes)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        Ok(GpuPreparedPointCloudQuery {
            inner: QueryShared::new(PreparedPointCloudQueryInner {
                device: self.clone(),
                ordered_points: point_buffer,
                nodes: node_buffer,
                point_count,
                node_count: nodes.len(),
                max_depth,
                resident_bytes,
            }),
        })
    }
}

impl GpuPreparedMeshQuery {
    pub fn vertex_count(&self) -> usize {
        self.inner.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.inner.triangle_count
    }

    pub fn node_count(&self) -> usize {
        self.inner.node_count
    }

    pub fn max_depth(&self) -> u32 {
        self.inner.max_depth
    }

    pub fn resident_bytes(&self) -> u64 {
        self.inner.resident_bytes
    }

    pub(crate) fn device(&self) -> &GpuMeshDevice {
        &self.inner.device
    }

    /// The CPU's `point_to_plane_length_unit` of the positions the query
    /// currently holds (see `PreparedMeshQueryInner::length_unit`).
    pub(crate) fn point_to_plane_length_unit(&self) -> f64 {
        f64::from_bits(
            self.inner
                .length_unit
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Vertex-to-triangle adjacency in BVH order: word 0 is the offset of
    /// the triangle list, words 1..[`ADJACENCY_HEADER_WORDS`] are left zero
    /// for the caller, the next V + 1 words are the per-vertex list offsets,
    /// then the BVH-ordered indices of every vertex's incident triangles;
    /// `extra` words of capacity are reserved for the caller to append.
    pub(crate) fn ordered_vertex_adjacency(&self, extra: usize) -> GpuMeshAssetResult<Vec<u32>> {
        let vertex_count = self.inner.vertex_count;
        let triangles = self.inner.mesh.triangles();
        let mut counts = vec![0u32; vertex_count + 1];
        for triangle in triangles {
            for &vertex in triangle {
                counts[vertex as usize + 1] += 1;
            }
        }
        for vertex in 0..vertex_count {
            counts[vertex + 1] += counts[vertex];
        }
        let header = ADJACENCY_HEADER_WORDS;
        let base = u32::try_from(header + vertex_count + 1)
            .map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        let total = 3 * triangles.len();
        let mut words = Vec::new();
        words
            .try_reserve_exact(base as usize + total + extra)
            .map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        words.push(base);
        words.resize(header, 0);
        words.extend_from_slice(&counts);
        words.resize(base as usize + total, 0);
        let mut cursor = counts;
        for (ordered, &source) in self.inner.triangle_order.iter().enumerate() {
            for &vertex in &triangles[source as usize] {
                let slot = &mut cursor[vertex as usize];
                words[base as usize + *slot as usize] = ordered as u32;
                *slot += 1;
            }
        }
        Ok(words)
    }

    /// Positions (vec4), BVH-ordered triangles (vec4, `w` source index) and
    /// nodes of the prepared query.
    pub(crate) fn buffers(&self) -> [&wgpu::Buffer; 3] {
        [
            &self.inner.positions,
            &self.inner.ordered_triangles,
            &self.inner.nodes,
        ]
    }

    /// Uploads one immutable ordered point batch and allocates a reusable
    /// resident projection destination. The returned batch retains the mesh
    /// query resources, so it remains valid if this lightweight handle drops.
    pub fn prepare_closest_points(
        &self,
        points: &[Vec3],
    ) -> GpuMeshAssetResult<GpuPreparedClosestPointBatch> {
        self.prepare_closest_batch(points, SignRule::Unsigned, false)
    }

    /// Like [`Self::prepare_closest_points`], for signed distances with the
    /// CPU `MeshQuery::signed_distance` rule. `EvenOdd`: inside when the
    /// point lies in the closed root box and the `+X` ray from the
    /// symbolically perturbed point crosses an odd number of triangles,
    /// decided exactly: the GPU certifies each orientation sign in f32 with a
    /// rigorous error bound, and the few queries it cannot certify (on or
    /// within rounding of a face, edge or vertex as seen along the ray) are
    /// decided by the host's exact predicates when the batch is waited for or
    /// downloaded ([`GpuPreparedClosestPointBatch::uncertain_count`]), so the
    /// sign equals `MeshQuery::contains` bit for bit. Other rules: the sign
    /// of the first nearest triangle in the CPU traversal order, negative
    /// behind its winding normal. The resident output keeps the closest position and stores the
    /// squared distance negated for inside points
    /// ([`GpuResidentClosestProjections::download_signed_distances`]), which
    /// also answers `contains` and `classify`.
    pub fn prepare_signed_distances(
        &self,
        points: &[Vec3],
        fill_rule: FillRule,
    ) -> GpuMeshAssetResult<GpuPreparedClosestPointBatch> {
        let rule = if fill_rule == FillRule::EvenOdd {
            SignRule::EvenOdd
        } else {
            SignRule::Oriented
        };
        self.prepare_closest_batch(points, rule, false)
    }

    /// A dense distance map over `grid`, in its `linear_index` order (X
    /// fastest): f32 closest distances, negated inside for `EvenOdd` and
    /// `OrientedSheet` with the rules of [`Self::prepare_signed_distances`].
    /// Grid points are rounded to f32 once here; the CPU
    /// `PreparedDistanceMesh` map is the f64-exact reference. The EvenOdd and
    /// NonZero signs are exact for the f32 grid points
    /// (`MeshQuery::contains`, `MeshQuery::winding_number`), decided as in
    /// [`Self::prepare_signed_distances`]. Read the values with
    /// [`GpuResidentClosestProjections::download_signed_distances`].
    pub fn prepare_distance_map(
        &self,
        grid: crate::distance_map::DistanceGrid,
        sign: crate::distance_map::DistanceMapSign,
    ) -> GpuMeshAssetResult<GpuPreparedClosestPointBatch> {
        self.prepare_distance_map_batch(grid, sign, false)
    }

    /// [`Self::prepare_distance_map`] that also records every sample's
    /// closest source triangle (the `DistanceMapProvenance::ClosestTriangle`
    /// channel), chosen by f32 distance: where two triangles are within f32
    /// rounding of the minimum the GPU may pick another one than the CPU's
    /// f64 lowest-index rule. Read with
    /// [`GpuResidentClosestProjections::download_signed_distances_with_triangles`].
    pub fn prepare_distance_map_with_triangles(
        &self,
        grid: crate::distance_map::DistanceGrid,
        sign: crate::distance_map::DistanceMapSign,
    ) -> GpuMeshAssetResult<GpuPreparedClosestPointBatch> {
        self.prepare_distance_map_batch(grid, sign, true)
    }

    /// [`Self::prepare_closest_points`] that also records every query's
    /// closest source triangle
    /// ([`GpuResidentClosestProjections::download_with_triangles`]).
    pub fn prepare_closest_points_with_triangles(
        &self,
        points: &[Vec3],
    ) -> GpuMeshAssetResult<GpuPreparedClosestPointBatch> {
        self.prepare_closest_batch(points, SignRule::Unsigned, true)
    }

    fn prepare_distance_map_batch(
        &self,
        grid: crate::distance_map::DistanceGrid,
        sign: crate::distance_map::DistanceMapSign,
        triangles: bool,
    ) -> GpuMeshAssetResult<GpuPreparedClosestPointBatch> {
        use crate::distance_map::DistanceMapSign;
        let rule = match sign {
            DistanceMapSign::Unsigned => SignRule::Unsigned,
            DistanceMapSign::EvenOdd => SignRule::EvenOdd,
            DistanceMapSign::OrientedSheet => SignRule::Oriented,
            DistanceMapSign::NonZero => SignRule::NonZero,
        };
        let [nx, ny, nz] = grid.dimensions;
        let count = grid.sample_count() as usize;
        let mut points = Vec::new();
        points
            .try_reserve_exact(count)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "distance-map grid points",
            })?;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let [px, py, pz] = grid
                        .point(x, y, z)
                        .ok_or(GpuMeshAssetError::IndexCapacity)?;
                    points.push(Vec3::new(px as f32, py as f32, pz as f32));
                }
            }
        }
        self.prepare_closest_batch(&points, rule, triangles)
    }

    fn prepare_closest_batch(
        &self,
        points: &[Vec3],
        sign: SignRule,
        with_triangles: bool,
    ) -> GpuMeshAssetResult<GpuPreparedClosestPointBatch> {
        self.inner.device.check_device()?;
        if points.is_empty() {
            return Err(GpuMeshAssetError::EmptyQueryBatch);
        }
        let _ = u32::try_from(points.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        if let Some(index) = points.iter().position(|point| {
            !point.is_finite() || point.abs().max_element() > MAX_GPU_QUERY_COORDINATE
        }) {
            return Err(GpuMeshAssetError::InvalidQueryPoint { index });
        }
        let limits = self.inner.device.raw_limits();
        validate_gpu_mesh_query_resource_limits(limits, 0, 0, 0, points.len())?;
        let (dispatch_x, dispatch_y) = dispatch_dimensions_for_workgroup(
            limits,
            points
                .len()
                .checked_mul(GPU_CLOSEST_QUERY_LANES)
                .ok_or(GpuMeshAssetError::IndexCapacity)?,
            GPU_CLOSEST_QUERY_WORKGROUP_SIZE,
        )?;
        let exact_sign = matches!(sign, SignRule::EvenOdd | SignRule::NonZero);
        let packed_points = try_map(points, "closest query point packing", |point| {
            // Nonzero coordinates below 2^-103 could be flushed by the GPU:
            // the host decides those queries' signs (`w = 1`).
            let tiny = exact_sign
                && point
                    .to_array()
                    .iter()
                    .any(|&value| value != 0.0 && value.abs() < EXACT_SCREEN_TINY);
            PackedPosition([point.x, point.y, point.z, if tiny { 1.0 } else { 0.0 }])
        })?;
        let point_buffer = create_init_buffer(
            self.inner.device.raw_device(),
            "BoolCompute prepared closest-query points",
            bytemuck::cast_slice(&packed_points),
            // Read back only if uncertain records overflow (exact signs).
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let uncertain = if exact_sign {
            Some(UncertainRecords::new(&self.inner.device, points.len())?)
        } else {
            None
        };
        let output_size = bytes::<PackedProjection>(points.len())?;
        let output = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident closest-query output"),
                size: output_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        let readback = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute explicit closest-query readback"),
                size: output_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let completion = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute closest-query completion readback"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        // Closest triangle per query, or a one-entry dummy.
        let triangle_bytes = if with_triangles {
            bytes::<u32>(points.len())?
        } else {
            4
        };
        let triangles = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident closest-query triangles"),
                size: triangle_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
        let triangle_readback = with_triangles.then(|| {
            self.inner
                .device
                .raw_device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute explicit closest-triangle readback"),
                    size: triangle_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
        });
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        // Binding 6 (the uncertain-sign records) only for EvenOdd cooperative
        // pipelines; other batches bind the triangles there, unused.
        let records = uncertain.as_ref().map_or(&triangles, |records| &records.buffer);
        let closest_entries = [
            entry(0, &self.inner.positions),
            entry(1, &self.inner.ordered_triangles),
            entry(2, &self.inner.nodes),
            entry(3, &point_buffer),
            entry(4, &output),
            entry(5, &triangles),
            entry(6, records),
        ];
        let closest_bind_group = |pipeline: &wgpu::ComputePipeline, entries| {
            self.inner
                .device
                .raw_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute prepared closest-query bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries,
                })
        };
        let [split, coop] = self
            .inner
            .device
            .closest_pipelines_for(sign == SignRule::Oriented, with_triangles);
        let bind_group = closest_bind_group(split, &closest_entries[..6]);
        // EvenOdd batches apply the sign in the cooperative dispatch itself.
        let coop_bind_group = if sign == SignRule::EvenOdd {
            let pipeline = self
                .inner
                .device
                .closest_even_odd_coop_pipeline(with_triangles);
            closest_bind_group(pipeline, &closest_entries)
        } else {
            closest_bind_group(coop, &closest_entries[..6])
        };
        let parity_bind_group = exact_sign.then(|| {
            let pipeline = if sign == SignRule::EvenOdd {
                self.inner.device.parity_pipeline()
            } else {
                self.inner.device.winding_pipeline()
            };
            let buffers = [
                &self.inner.positions,
                &self.inner.ordered_triangles,
                &self.inner.nodes,
                &point_buffer,
                &output,
                records,
            ];
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            self.inner
                .device
                .raw_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute prepared exact containment bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
        });
        let (coop_dispatch_x, coop_dispatch_y) = dispatch_dimensions_for_workgroup(
            limits,
            points
                .len()
                .checked_mul(GPU_CLOSEST_COOP_SIZE)
                .ok_or(GpuMeshAssetError::IndexCapacity)?,
            GPU_CLOSEST_COOP_SIZE as u32,
        )?;
        let resident_bytes = self
            .inner
            .resident_bytes
            .checked_add(bytes::<PackedPosition>(points.len())?)
            .and_then(|value| value.checked_add(output_size))
            .and_then(|value| value.checked_add(output_size))
            .and_then(|value| value.checked_add(4))
            .and_then(|value| value.checked_add(triangle_bytes * (1 + u64::from(with_triangles))))
            .and_then(|value| {
                value.checked_add(uncertain.as_ref().map_or(0, UncertainRecords::resident_bytes))
            })
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        Ok(GpuPreparedClosestPointBatch {
            query: self.inner.clone(),
            point_buffer,
            output,
            triangles,
            triangle_readback,
            distance_pack: None,
            readback,
            completion,
            bind_group,
            coop_bind_group,
            coop_dispatch_x,
            coop_dispatch_y,
            query_count: points.len(),
            dispatch_x,
            dispatch_y,
            resident_bytes,
            upload_scratch: Vec::new(),
            sign,
            parity_bind_group,
            uncertain,
            uncertain_pending: false,
            uncertain_count: 0,
        })
    }

    /// Uploads an immutable ordered ray batch and allocates a reusable
    /// resident first-hit destination. Negative and NaN distance limits keep
    /// the CPU API's miss semantics. Full ray-hit materialization remains a
    /// CPU fallback; this resident path intentionally stores only hit
    /// position and distance.
    pub fn prepare_first_hit_rays(
        &self,
        rays: &[(Ray, f32)],
    ) -> GpuMeshAssetResult<GpuPreparedFirstHitRayBatch> {
        self.inner.device.check_device()?;
        if rays.is_empty() {
            return Err(GpuMeshAssetError::EmptyRayBatch);
        }
        let _ = u32::try_from(rays.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        if let Some(index) = rays.iter().position(|(ray, _)| {
            let origin = ray.origin();
            !origin.is_finite() || origin.abs().max_element() > MAX_GPU_QUERY_COORDINATE
        }) {
            return Err(GpuMeshAssetError::InvalidRayOrigin { index });
        }
        let limits = self.inner.device.raw_limits();
        validate_gpu_mesh_raycast_resource_limits(limits, rays.len())?;
        let (dispatch_x, dispatch_y) = dispatch_dimensions(limits, rays.len())?;
        // Single-batch dispatch: eight threads per ray in 64-thread workgroups.
        let (split_dispatch_x, split_dispatch_y) = dispatch_dimensions_for_workgroup(
            limits,
            rays.len()
                .checked_mul(GPU_POINT_QUERY_LANES)
                .ok_or(GpuMeshAssetError::IndexCapacity)?,
            64,
        )?;
        let packed_rays = try_map(rays, "first-hit ray packing", |(ray, maximum)| {
            let origin = ray.origin();
            let direction = ray.direction();
            PackedRay {
                origin_max: [origin.x, origin.y, origin.z, *maximum],
                direction: [direction.x, direction.y, direction.z, 0.0],
            }
        })?;
        let ray_buffer = create_init_buffer(
            self.inner.device.raw_device(),
            "BoolCompute prepared first-hit rays",
            bytemuck::cast_slice(&packed_rays),
            wgpu::BufferUsages::STORAGE,
        );
        let output_size = bytes::<PackedProjection>(rays.len())?;
        let output = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident first-hit ray projections"),
                size: output_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        let readback = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute explicit first-hit ray readback"),
                size: output_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let completion = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute first-hit ray completion readback"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        // Auto-derived layouts differ per pipeline, so each gets a bind group.
        let ray_bind_group = |pipeline: &wgpu::ComputePipeline, output: &wgpu::Buffer| {
            self.inner
                .device
                .raw_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute prepared first-hit ray bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.inner.positions.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.inner.ordered_triangles.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.inner.nodes.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: ray_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: output.as_entire_binding(),
                        },
                    ],
                })
        };
        let bind_group = ray_bind_group(self.inner.device.first_hit_raycast_pipeline(), &output);
        let split_bind_group =
            ray_bind_group(self.inner.device.first_hit_raycast_split_pipeline(), &output);
        // Owned emits write the rows straight into host-visible memory when
        // the device allows mappable storage buffers (native). The same
        // kernel and bindings otherwise; `CRATER_RAY_HOST_OUTPUT=0`
        // keeps the copy path for screens.
        let host_output = (self
            .inner
            .device
            .raw_device()
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            && crate::screen_env::var("CRATER_RAY_HOST_OUTPUT").as_deref() != Some("0"))
        .then(|| {
            let buffer = self
                .inner
                .device
                .raw_device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute host-visible first-hit ray rows"),
                    size: output_size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
            let bind_group =
                ray_bind_group(self.inner.device.first_hit_raycast_split_pipeline(), &buffer);
            HostRayRows { buffer, bind_group }
        });
        let resident_bytes = self
            .inner
            .resident_bytes
            .checked_add(bytes::<PackedRay>(rays.len())?)
            .and_then(|value| value.checked_add(output_size))
            .and_then(|value| value.checked_add(output_size))
            .and_then(|value| value.checked_add(4))
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        Ok(GpuPreparedFirstHitRayBatch {
            query: self.inner.clone(),
            ray_buffer,
            output,
            readback,
            completion,
            bind_group,
            ray_count: rays.len(),
            dispatch_x,
            dispatch_y,
            split_bind_group,
            split_dispatch_x,
            split_dispatch_y,
            host_output,
            resident_bytes,
            upload_scratch: Vec::new(),
        })
    }
}

impl GpuPreparedPointCloudQuery {
    pub fn point_count(&self) -> usize {
        self.inner.point_count
    }

    pub fn node_count(&self) -> usize {
        self.inner.node_count
    }

    pub fn max_depth(&self) -> u32 {
        self.inner.max_depth
    }

    pub fn resident_bytes(&self) -> u64 {
        self.inner.resident_bytes
    }

    /// Uploads one immutable ordered query batch and allocates a reusable
    /// resident `(source ID, squared distance)` destination.
    pub fn prepare_nearest_points(
        &self,
        points: &[Vec3],
    ) -> GpuMeshAssetResult<GpuPreparedPointCloudClosestBatch> {
        self.inner.device.check_device()?;
        if points.is_empty() {
            return Err(GpuMeshAssetError::EmptyQueryBatch);
        }
        let _ = u32::try_from(points.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        if let Some(index) = points.iter().position(|point| {
            !point.is_finite() || point.abs().max_element() > MAX_GPU_QUERY_COORDINATE
        }) {
            return Err(GpuMeshAssetError::InvalidQueryPoint { index });
        }
        let limits = self.inner.device.raw_limits();
        validate_gpu_pointcloud_query_resource_limits(limits, 0, 0, points.len())?;
        let wide = self.inner.point_count >= GPU_POINT_QUERY_WIDE_POINTS;
        let lanes = if wide {
            GPU_POINT_QUERY_WIDE_LANES
        } else {
            GPU_POINT_QUERY_LANES
        };
        let (dispatch_x, dispatch_y) = dispatch_dimensions_for_workgroup(
            limits,
            points
                .len()
                .checked_mul(lanes)
                .ok_or(GpuMeshAssetError::IndexCapacity)?,
            GPU_POINT_QUERY_WORKGROUP_SIZE,
        )?;
        let packed_points = morton_ordered_queries(points, "point-cloud query point packing")?;
        let point_buffer = create_init_buffer(
            self.inner.device.raw_device(),
            "BoolCompute prepared point-cloud query points",
            bytemuck::cast_slice(&packed_points),
            wgpu::BufferUsages::STORAGE,
        );
        let output_size = bytes::<PackedPointProjection>(points.len())?;
        let output = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute resident point-cloud projections"),
                size: output_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        let readback = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute explicit point-cloud projection readback"),
                size: output_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let completion = self
            .inner
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute point-cloud query completion readback"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let cloud_bind_group = |pipeline: &wgpu::ComputePipeline| {
            self.inner
                .device
                .raw_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute prepared point-cloud query bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.inner.ordered_points.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.inner.nodes.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: point_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: output.as_entire_binding(),
                        },
                    ],
                })
        };
        let bind_group = cloud_bind_group(self.inner.device.pointcloud_query_pipeline(wide));
        let coop_bind_group = cloud_bind_group(self.inner.device.pointcloud_coop_pipeline(wide));
        let fallback_bind_group =
            cloud_bind_group(self.inner.device.pointcloud_fallback_pipeline());
        let (coop_dispatch_x, coop_dispatch_y) = dispatch_dimensions_for_workgroup(
            limits,
            points
                .len()
                .checked_mul(GPU_POINT_QUERY_COOP_SIZE)
                .ok_or(GpuMeshAssetError::IndexCapacity)?,
            GPU_POINT_QUERY_COOP_SIZE as u32,
        )?;
        let (fallback_dispatch_x, fallback_dispatch_y) = dispatch_dimensions_for_workgroup(
            limits,
            points
                .len()
                .checked_mul(GPU_POINT_QUERY_LANES)
                .ok_or(GpuMeshAssetError::IndexCapacity)?,
            GPU_POINT_QUERY_WORKGROUP_SIZE,
        )?;
        // Large clouds: the cooperative pass shortens the longest searches,
        // which set a single batch's latency. Small clouds' searches are
        // short, and its extra dispatch would cost more.
        // `CRATER_POINT_COOP` (0/1, `screen` feature) overrides the
        // choice for screens.
        let cooperative = match crate::screen_env::var("CRATER_POINT_COOP").as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => self.inner.point_count >= GPU_POINT_QUERY_COOP_POINTS,
        };
        let resident_bytes = self
            .inner
            .resident_bytes
            .checked_add(bytes::<PackedPosition>(points.len())?)
            .and_then(|value| value.checked_add(output_size))
            .and_then(|value| value.checked_add(output_size))
            .and_then(|value| value.checked_add(4))
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        Ok(GpuPreparedPointCloudClosestBatch {
            query: self.inner.clone(),
            point_buffer,
            output,
            readback,
            completion,
            bind_group,
            coop_bind_group,
            fallback_bind_group,
            coop_dispatch_x,
            coop_dispatch_y,
            fallback_dispatch_x,
            fallback_dispatch_y,
            wide,
            cooperative,
            query_count: points.len(),
            dispatch_x,
            dispatch_y,
            resident_bytes,
            upload_scratch: Vec::new(),
        })
    }
}

/// Rejects every known resident mesh-query buffer limit before the
/// corresponding CPU packing or WebGPU allocation begins. A zero count skips
/// that resource group so mesh and point-batch preparation can call this in
/// separate stages.
pub fn validate_gpu_mesh_query_resource_limits(
    limits: &wgpu::Limits,
    vertex_count: usize,
    triangle_count: usize,
    node_count: usize,
    query_count: usize,
) -> GpuMeshAssetResult<()> {
    if vertex_count != 0 {
        check_storage_bytes::<PackedPosition>(limits, vertex_count, "query positions")?;
    }
    if triangle_count != 0 {
        check_storage_bytes::<PackedTriangle>(limits, triangle_count, "ordered query triangles")?;
    }
    if node_count != 0 {
        check_storage_bytes::<PackedBvhNode>(limits, node_count, "query BVH nodes")?;
    }
    if query_count != 0 {
        check_storage_bytes::<PackedPosition>(limits, query_count, "closest query points")?;
        check_storage_bytes::<PackedProjection>(
            limits,
            query_count,
            "resident closest projections",
        )?;
        check_buffer_bytes::<PackedProjection>(limits, query_count, "closest projection readback")?;
    }
    Ok(())
}

/// Rejects every point-cloud resident buffer limit before packing or device
/// allocation. Zero counts let preparation and batch allocation preflight
/// their independent resources.
pub fn validate_gpu_pointcloud_query_resource_limits(
    limits: &wgpu::Limits,
    point_count: usize,
    node_count: usize,
    query_count: usize,
) -> GpuMeshAssetResult<()> {
    if point_count != 0 {
        check_storage_bytes::<PackedPosition>(limits, point_count, "ordered point cloud")?;
    }
    if node_count != 0 {
        check_storage_bytes::<PackedPointNode>(limits, node_count, "point-cloud BVH nodes")?;
    }
    if query_count != 0 {
        check_storage_bytes::<PackedPosition>(limits, query_count, "point-cloud query points")?;
        check_storage_bytes::<PackedPointProjection>(
            limits,
            query_count,
            "resident point-cloud projections",
        )?;
        check_buffer_bytes::<PackedPointProjection>(
            limits,
            query_count,
            "point-cloud projection readback",
        )?;
    }
    Ok(())
}

/// Rejects resident first-hit ray input, output, and readback limits before
/// CPU packing or WebGPU allocation begins.
pub fn validate_gpu_mesh_raycast_resource_limits(
    limits: &wgpu::Limits,
    ray_count: usize,
) -> GpuMeshAssetResult<()> {
    if ray_count != 0 {
        check_storage_bytes::<PackedRay>(limits, ray_count, "first-hit rays")?;
        check_storage_bytes::<PackedProjection>(
            limits,
            ray_count,
            "resident first-hit ray projections",
        )?;
        check_buffer_bytes::<PackedProjection>(limits, ray_count, "first-hit ray readback")?;
    }
    Ok(())
}

/// Reusable GPU-resident ordered ray batch and minimal first-hit destination.
pub struct GpuPreparedFirstHitRayBatch {
    query: QueryShared<PreparedMeshQueryInner>,
    ray_buffer: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    completion: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    ray_count: usize,
    dispatch_x: u32,
    dispatch_y: u32,
    /// Single-batch dispatch uses eight threads per ray (`first_hits_split`);
    /// groups keep one thread per ray, which is faster when the GPU is full.
    split_bind_group: wgpu::BindGroup,
    split_dispatch_x: u32,
    split_dispatch_y: u32,
    /// Host-visible destination of owned emits (native devices with
    /// mappable storage buffers), with its split-kernel bind group.
    host_output: Option<HostRayRows>,
    resident_bytes: u64,
    upload_scratch: Vec<PackedProjection>,
}

/// A storage buffer in host-visible memory that the split kernel writes the
/// rows into directly, and its bind group.
struct HostRayRows {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GpuPreparedFirstHitRayBatch {
    /// Group dispatch (single-thread kernel), in phase 0 only.
    fn encode_group(&self, pass: &mut wgpu::ComputePass<'_>, phase: u32) {
        if phase != 0 {
            return;
        }
        pass.set_pipeline(self.query.device.first_hit_raycast_pipeline());
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.dispatch_x, self.dispatch_y, 1);
    }

    pub fn ray_count(&self) -> usize {
        self.ray_count
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn ray_buffer(&self) -> &wgpu::Buffer {
        &self.ray_buffer
    }

    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output
    }

    /// Whether [`Self::raycast_first_download`] writes the rows straight into
    /// host-visible memory (native devices with mappable storage buffers)
    /// rather than copying them after the kernel.
    pub fn owned_rows_host_visible(&self) -> bool {
        self.host_output.is_some()
    }

    /// Executes the ordered first-hit batch into the reusable resident output.
    /// Misses use a negative distance sentinel and no full output download is
    /// performed implicitly.
    pub fn raycast_first_resident(
        &mut self,
    ) -> GpuMeshAssetResult<GpuResidentRayHitProjections<'_>> {
        self.query.device.check_device()?;
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU-resident first-hit ray dispatch"),
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU-resident first-hit rays"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.query.device.first_hit_raycast_split_pipeline());
            pass.set_bind_group(0, &self.split_bind_group, &[]);
            pass.dispatch_workgroups(self.split_dispatch_x, self.split_dispatch_y, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentRayHitProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }

    /// Executes the ordered first-hit batch and materializes every row on the
    /// CPU, bit-identical to [`Self::raycast_first_resident`] followed by
    /// [`GpuResidentRayHitProjections::download`] (the same kernel and
    /// dispatch), in one submission instead of two. On native devices with
    /// mappable storage buffers the kernel writes the rows straight into
    /// host-visible memory; otherwise the dispatch and the readback copy
    /// share the submission. The resident output buffer is not part of this
    /// call's contract.
    pub async fn raycast_first_download(
        &mut self,
    ) -> GpuMeshAssetResult<Vec<Option<GpuRayHitProjection>>> {
        let mut hits = Vec::new();
        self.raycast_first_download_into(&mut hits).await?;
        Ok(hits)
    }

    /// [`Self::raycast_first_download`] into a caller-owned vector, which is
    /// cleared and refilled (its capacity is reused). Invalid GPU output
    /// leaves the vector unchanged.
    pub async fn raycast_first_download_into(
        &mut self,
        hits: &mut Vec<Option<GpuRayHitProjection>>,
    ) -> GpuMeshAssetResult<()> {
        self.query.device.check_device()?;
        let byte_count = bytes::<PackedProjection>(self.ray_count)?;
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute first-hit ray dispatch and readback"),
            },
        );
        let (bind_group, destination) = match &self.host_output {
            Some(host) => (&host.bind_group, &host.buffer),
            None => (&self.split_bind_group, &self.readback),
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute first-hit rays (owned)"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.query.device.first_hit_raycast_split_pipeline());
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(self.split_dispatch_x, self.split_dispatch_y, 1);
        }
        if self.host_output.is_none() {
            encoder.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, byte_count);
        }
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        let _unmap = mapping_progress::MappingUnmapGuard::new(destination);
        let slice = destination.slice(..byte_count);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&self.query.device, Some(submission), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let result = self.decode_readback_into(&mapped, hits);
        drop(mapped);
        result
    }

    /// Uploads CPU-computed minimal first-hit projections into the same reusable
    /// resident output used by [`Self::raycast_first_resident`].
    ///
    /// This transport validates count, finite positions and finite nonnegative
    /// distances; it does not re-evaluate source/ray membership or distance limits.
    pub fn upload_cpu_projections_resident(
        &mut self,
        projections: &[Option<RayProjection>],
    ) -> GpuMeshAssetResult<GpuResidentRayHitProjections<'_>> {
        self.query.device.check_device()?;
        if projections.len() != self.ray_count {
            return Err(GpuMeshAssetError::InvalidRayProjectionOutputCount {
                provided: projections.len(),
                ray_count: self.ray_count,
            });
        }
        if let Some(index) = projections.iter().position(|projection| {
            projection.is_some_and(|projection| {
                !projection.position.is_finite()
                    || !projection.distance.is_finite()
                    || projection.distance < 0.0
            })
        }) {
            return Err(GpuMeshAssetError::InvalidRayProjectionOutput { index });
        }
        self.upload_scratch.clear();
        self.upload_scratch
            .try_reserve(projections.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident first-hit ray upload scratch",
            })?;
        self.upload_scratch
            .extend(projections.iter().map(|projection| match projection {
                Some(projection) => PackedProjection([
                    projection.position.x,
                    projection.position.y,
                    projection.position.z,
                    projection.distance,
                ]),
                None => PackedProjection([0.0, 0.0, 0.0, -1.0]),
            }));
        self.query.device.raw_queue().write_buffer(
            &self.output,
            0,
            bytemuck::cast_slice(&self.upload_scratch),
        );
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute CPU first-hit ray upload completion"),
            },
        );
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentRayHitProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }

    /// Uploads CPU-computed first hits to the same minimal resident destination
    /// used by [`Self::raycast_first_resident`] for an architectural A/B.
    pub fn upload_cpu_hits_resident(
        &mut self,
        hits: &[Option<RayHit>],
    ) -> GpuMeshAssetResult<GpuResidentRayHitProjections<'_>> {
        self.query.device.check_device()?;
        if hits.len() != self.ray_count {
            return Err(GpuMeshAssetError::InvalidRayProjectionOutputCount {
                provided: hits.len(),
                ray_count: self.ray_count,
            });
        }
        if let Some(index) = hits.iter().position(|hit| {
            hit.is_some_and(|hit| {
                !hit.position.is_finite() || !hit.distance.is_finite() || hit.distance < 0.0
            })
        }) {
            return Err(GpuMeshAssetError::InvalidRayProjectionOutput { index });
        }
        self.upload_scratch.clear();
        self.upload_scratch
            .try_reserve(hits.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident first-hit ray upload scratch",
            })?;
        self.upload_scratch.extend(hits.iter().map(|hit| match hit {
            Some(hit) => {
                PackedProjection([hit.position.x, hit.position.y, hit.position.z, hit.distance])
            }
            None => PackedProjection([0.0, 0.0, 0.0, -1.0]),
        }));
        self.query.device.raw_queue().write_buffer(
            &self.output,
            0,
            bytemuck::cast_slice(&self.upload_scratch),
        );
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute CPU first-hit ray upload completion"),
            },
        );
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentRayHitProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }
}

impl GpuPreparedFirstHitRayBatch {
    /// A bind group of the split kernel writing into `output` (same inputs).
    fn split_bind_group_into(&self, output: &wgpu::Buffer) -> wgpu::BindGroup {
        let pipeline = self.query.device.first_hit_raycast_split_pipeline();
        self.query.device.raw_device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute first-hit ray stream bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.query.positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.query.ordered_triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.query.nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.ray_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: output.as_entire_binding(),
                },
            ],
        })
    }

    /// A stream of owned emits of this batch with up to `depth` (at least 1)
    /// calls in flight; see [`GpuFirstHitRayStream`].
    pub fn first_hit_stream(&mut self, depth: usize) -> GpuFirstHitRayStream<'_> {
        GpuFirstHitRayStream {
            batch: self,
            depth: depth.max(1),
            free: Vec::new(),
            in_flight: std::collections::VecDeque::new(),
        }
    }
}

/// Back-to-back owned first-hit emits of one batch with up to `depth` calls
/// in flight (a readback ring, as in a stream of frames): call N's transfer
/// and host wait overlap call N + 1's kernel. Each call evaluates the batch's
/// rays as of its submission (a ray update written to
/// [`GpuPreparedFirstHitRayBatch::ray_buffer`] is ordered after it) and
/// returns rows bit-identical to
/// [`GpuPreparedFirstHitRayBatch::raycast_first_download`]. Every call in
/// flight has its own destination: host-visible storage the kernel writes
/// directly where the device allows it, otherwise a readback buffer filled
/// by a copy in the call's submission.
pub struct GpuFirstHitRayStream<'a> {
    batch: &'a mut GpuPreparedFirstHitRayBatch,
    depth: usize,
    free: Vec<RayStreamSlot>,
    in_flight: std::collections::VecDeque<RayStreamCall>,
}

/// A stream destination and, when the kernel writes it directly, its bind
/// group.
struct RayStreamSlot {
    buffer: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
}

struct RayStreamCall {
    slot: RayStreamSlot,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    submission: wgpu::SubmissionIndex,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    mapped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl GpuFirstHitRayStream<'_> {
    /// Calls submitted and not yet received.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Submits one evaluation of the batch (one submission). Fails when
    /// `depth` calls are in flight: receive the oldest first.
    pub fn submit(&mut self) -> GpuMeshAssetResult<()> {
        if self.in_flight.len() >= self.depth {
            return Err(GpuMeshAssetError::Execution(
                "first-hit ray stream full: receive the oldest call first".into(),
            ));
        }
        let batch = &*self.batch;
        batch.query.device.check_device()?;
        let byte_count = bytes::<PackedProjection>(batch.ray_count)?;
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                let direct = batch.host_output.is_some();
                let buffer =
                    batch.query.device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                        label: Some("BoolCompute first-hit ray stream rows"),
                        size: byte_count,
                        usage: if direct {
                            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ
                        } else {
                            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ
                        },
                        mapped_at_creation: false,
                    });
                let bind_group = direct.then(|| batch.split_bind_group_into(&buffer));
                RayStreamSlot { buffer, bind_group }
            }
        };
        let mut encoder = batch.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute first-hit ray stream call"),
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute first-hit rays (stream)"),
                timestamp_writes: None,
            });
            pass.set_pipeline(batch.query.device.first_hit_raycast_split_pipeline());
            pass.set_bind_group(
                0,
                slot.bind_group.as_ref().unwrap_or(&batch.split_bind_group),
                &[],
            );
            pass.dispatch_workgroups(batch.split_dispatch_x, batch.split_dispatch_y, 1);
        }
        if slot.bind_group.is_none() {
            encoder.copy_buffer_to_buffer(&batch.output, 0, &slot.buffer, 0, byte_count);
        }
        let submission = batch.query.device.raw_queue().submit([encoder.finish()]);
        let mapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let signal = mapped.clone();
        let (sender, receiver) = oneshot::channel();
        slot.buffer
            .slice(..byte_count)
            .map_async(wgpu::MapMode::Read, move |result| {
                signal.store(true, std::sync::atomic::Ordering::Release);
                let _ = sender.send(result);
            });
        self.in_flight.push_back(RayStreamCall {
            slot,
            submission,
            mapped,
            receiver,
        });
        Ok(())
    }

    /// The oldest call's rows into `hits` (cleared and refilled), waiting
    /// for it; `false` (and `hits` untouched) when no call is in flight.
    /// Invalid GPU output leaves `hits` unchanged.
    pub async fn receive_into(
        &mut self,
        hits: &mut Vec<Option<GpuRayHitProjection>>,
    ) -> GpuMeshAssetResult<bool> {
        let Some(call) = self.in_flight.pop_front() else {
            return Ok(false);
        };
        let device = self.batch.query.device.clone();
        let byte_count = bytes::<PackedProjection>(self.batch.ray_count)?;
        let result = {
            let _unmap = mapping_progress::MappingUnmapGuard::new(&call.slot.buffer);
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mapped = call.mapped.clone();
                device.finish_polled_until(call.submission.clone(), move || {
                    mapped.load(std::sync::atomic::Ordering::Acquire)
                }).await?;
            }
            call.receiver
                .await
                .map_err(|_| {
                    GpuMeshAssetError::Execution("first-hit ray stream map callback dropped".into())
                })?
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            let view = call
                .slot
                .buffer
                .slice(..byte_count)
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            let result = self.batch.decode_readback_into(&view, hits);
            drop(view);
            result
        };
        device.check_device()?;
        self.free.push(call.slot);
        result.map(|()| true)
    }

    /// [`Self::receive_into`] into a new vector; `None` when no call is in
    /// flight.
    pub async fn receive(
        &mut self,
    ) -> GpuMeshAssetResult<Option<Vec<Option<GpuRayHitProjection>>>> {
        let mut hits = Vec::new();
        Ok(self.receive_into(&mut hits).await?.then_some(hits))
    }
}

/// Completed minimal first-hit ray results that remain on the GPU until an
/// explicit download is requested.
pub struct GpuResidentRayHitProjections<'a> {
    batch: &'a mut GpuPreparedFirstHitRayBatch,
    submission: Option<wgpu::SubmissionIndex>,
    completed: bool,
}

impl GpuResidentRayHitProjections<'_> {
    pub fn ray_count(&self) -> usize {
        self.batch.ray_count
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.output
    }

    pub async fn wait(mut self) -> GpuMeshAssetResult<()> {
        self.wait_retain().await
    }

    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        mapping_progress::wait_mapped_completion(
            &self.batch.query.device,
            &self.batch.completion,
            &mut self.submission,
            &mut self.completed,
        )
        .await
    }

    /// Explicitly materializes the ordered minimal first-hit output on CPU.
    pub async fn download(mut self) -> GpuMeshAssetResult<Vec<Option<GpuRayHitProjection>>> {
        self.batch.query.device.check_device()?;
        let byte_count = bytes::<PackedProjection>(self.batch.ray_count)?;
        let mut encoder = self.batch.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute explicit first-hit ray readback"),
            },
        );
        encoder.copy_buffer_to_buffer(&self.batch.output, 0, &self.batch.readback, 0, byte_count);
        self.submission = Some(
            self.batch
                .query
                .device
                .raw_queue()
                .submit([encoder.finish()]),
        );
        let _unmap = mapping_progress::MappingUnmapGuard::new(&self.batch.readback);
        let slice = self.batch.readback.slice(..byte_count);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&self.batch.query.device, self.submission.take(), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let result = self.batch.decode_readback(&mapped);
        drop(mapped);
        result
    }
}

/// Reusable GPU-resident ordered point-cloud query batch and compact nearest
/// projection destination.
pub struct GpuPreparedPointCloudClosestBatch {
    query: QueryShared<PreparedPointCloudQueryInner>,
    point_buffer: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    completion: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Single batches: one 32-thread workgroup per query
    /// (`nearest_points_coop`), then the eight-lane exact re-run of any
    /// flagged query (`nearest_points` with FALLBACK_ONLY).
    coop_bind_group: wgpu::BindGroup,
    fallback_bind_group: wgpu::BindGroup,
    coop_dispatch_x: u32,
    coop_dispatch_y: u32,
    fallback_dispatch_x: u32,
    fallback_dispatch_y: u32,
    /// 32 instead of 8 threads per query (large clouds).
    wide: bool,
    /// Single batches take the cooperative pass (clouds of at least
    /// `GPU_POINT_QUERY_COOP_POINTS` points).
    cooperative: bool,
    query_count: usize,
    dispatch_x: u32,
    dispatch_y: u32,
    resident_bytes: u64,
    upload_scratch: Vec<PackedPointProjection>,
}

impl GpuPreparedPointCloudClosestBatch {
    fn group_pipeline(&self) -> &wgpu::ComputePipeline {
        self.query.device.pointcloud_query_pipeline(self.wide)
    }

    fn encode_group(&self, pass: &mut wgpu::ComputePass<'_>, phase: u32) {
        if phase != 0 {
            return;
        }
        pass.set_pipeline(self.group_pipeline());
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.dispatch_x, self.dispatch_y, 1);
    }

    pub fn query_count(&self) -> usize {
        self.query_count
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn point_buffer(&self) -> &wgpu::Buffer {
        &self.point_buffer
    }

    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output
    }

    /// Executes the complete ordered batch into its reusable GPU destination.
    /// Waiting copies only a four-byte completion fence.
    pub fn project_resident(&mut self) -> GpuMeshAssetResult<GpuResidentPointCloudProjections<'_>> {
        self.query.device.check_device()?;
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU-resident point-cloud query dispatch"),
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU-resident point-cloud projections"),
                timestamp_writes: None,
            });
            if self.cooperative {
                let device = &self.query.device;
                pass.set_pipeline(device.pointcloud_coop_pipeline(self.wide));
                pass.set_bind_group(0, &self.coop_bind_group, &[]);
                pass.dispatch_workgroups(self.coop_dispatch_x, self.coop_dispatch_y, 1);
                pass.set_pipeline(device.pointcloud_fallback_pipeline());
                pass.set_bind_group(0, &self.fallback_bind_group, &[]);
                pass.dispatch_workgroups(self.fallback_dispatch_x, self.fallback_dispatch_y, 1);
            } else {
                pass.set_pipeline(self.group_pipeline());
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(self.dispatch_x, self.dispatch_y, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentPointCloudProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }

    /// Uploads CPU-computed compact projections to the identical resident
    /// destination for a matching architectural A/B.
    pub fn upload_cpu_projections_resident(
        &mut self,
        projections: &[PointProjection],
    ) -> GpuMeshAssetResult<GpuResidentPointCloudProjections<'_>> {
        self.query.device.check_device()?;
        if projections.len() != self.query_count {
            return Err(GpuMeshAssetError::InvalidPointCloudProjectionOutputCount {
                provided: projections.len(),
                query_count: self.query_count,
            });
        }
        if let Some(index) = projections.iter().position(|projection| {
            projection.index as usize >= self.query.point_count
                || !projection.distance_squared.is_finite()
                || projection.distance_squared < 0.0
        }) {
            return Err(GpuMeshAssetError::InvalidPointCloudProjectionOutput { index });
        }
        self.upload_scratch.clear();
        self.upload_scratch
            .try_reserve(projections.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident point-cloud projection upload scratch",
            })?;
        self.upload_scratch
            .extend(projections.iter().map(|projection| {
                PackedPointProjection([projection.index, projection.distance_squared.to_bits()])
            }));
        self.query.device.raw_queue().write_buffer(
            &self.output,
            0,
            bytemuck::cast_slice(&self.upload_scratch),
        );
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute CPU point-cloud projection upload completion"),
            },
        );
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentPointCloudProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }
}

/// Completed ordered point-cloud nearest projections retained on the GPU.
pub struct GpuResidentPointCloudProjections<'a> {
    batch: &'a mut GpuPreparedPointCloudClosestBatch,
    submission: Option<wgpu::SubmissionIndex>,
    completed: bool,
}

impl GpuResidentPointCloudProjections<'_> {
    pub fn query_count(&self) -> usize {
        self.batch.query_count
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.output
    }

    pub async fn wait(mut self) -> GpuMeshAssetResult<()> {
        self.wait_retain().await
    }

    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        mapping_progress::wait_mapped_completion(
            &self.batch.query.device,
            &self.batch.completion,
            &mut self.submission,
            &mut self.completed,
        )
        .await
    }

    /// Explicitly materializes the ordered compact result on the CPU.
    pub async fn download(mut self) -> GpuMeshAssetResult<Vec<PointProjection>> {
        self.batch.query.device.check_device()?;
        let byte_count = bytes::<PackedPointProjection>(self.batch.query_count)?;
        let mut encoder = self.batch.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute explicit point-cloud projection readback"),
            },
        );
        encoder.copy_buffer_to_buffer(&self.batch.output, 0, &self.batch.readback, 0, byte_count);
        self.submission = Some(
            self.batch
                .query
                .device
                .raw_queue()
                .submit([encoder.finish()]),
        );
        let _unmap = mapping_progress::MappingUnmapGuard::new(&self.batch.readback);
        let slice = self.batch.readback.slice(..byte_count);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&self.batch.query.device, self.submission.take(), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let result = self.batch.decode_readback(&mapped);
        drop(mapped);
        result
    }
}

/// Reusable GPU-resident ordered point batch and projection destination.
pub struct GpuPreparedClosestPointBatch {
    query: QueryShared<PreparedMeshQueryInner>,
    point_buffer: wgpu::Buffer,
    output: wgpu::Buffer,
    /// BVH-ordered closest triangle per query (a dummy without triangles).
    triangles: wgpu::Buffer,
    /// Packed squared distances for distance downloads, created on first use.
    distance_pack: Option<DistancePack>,
    triangle_readback: Option<wgpu::Buffer>,
    readback: wgpu::Buffer,
    completion: wgpu::Buffer,
    /// Eight threads per query (`closest_projections`), used in groups.
    bind_group: wgpu::BindGroup,
    /// Single batches: one 32-thread workgroup per query
    /// (`closest_projections_coop`, or `closest_projections_coop_even_odd`
    /// for EvenOdd batches, with the inverse determinants bound).
    coop_bind_group: wgpu::BindGroup,
    coop_dispatch_x: u32,
    coop_dispatch_y: u32,
    query_count: usize,
    dispatch_x: u32,
    dispatch_y: u32,
    resident_bytes: u64,
    upload_scratch: Vec<PackedProjection>,
    /// From `prepare_signed_distances`, `w` is a signed squared distance.
    sign: SignRule,
    /// Exact-sign binding of EvenOdd and NonZero batches.
    parity_bind_group: Option<wgpu::BindGroup>,
    /// Uncertain-sign records of EvenOdd and NonZero batches.
    uncertain: Option<UncertainRecords>,
    /// A dispatch wrote records the host has not resolved yet.
    uncertain_pending: bool,
    /// Queries of the last resolved dispatch whose sign the host decided.
    uncertain_count: u32,
}

impl GpuPreparedClosestPointBatch {
    /// Group dispatch: from `GPU_CLOSEST_GROUP_COOP_TRIANGLES` the
    /// cooperative pass (all members' phase 0, then the NonZero winding
    /// passes; EvenOdd signs in the cooperative pass itself); smaller meshes,
    /// whose groups already fill the GPU with short queries, keep the
    /// eight-lane kernel's better throughput (phase 1: parity or winding).
    fn encode_group(&self, pass: &mut wgpu::ComputePass<'_>, phase: u32) {
        if self.query.triangle_count >= GPU_CLOSEST_GROUP_COOP_TRIANGLES {
            return self.encode_cooperative(pass, phase);
        }
        if phase != 0 {
            return self.encode_parity(pass);
        }
        pass.set_pipeline(self.pipelines()[0]);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.dispatch_x, self.dispatch_y, 1);
    }

    fn signed(&self) -> bool {
        self.sign == SignRule::Oriented
    }

    /// The closest-point pipelines of this batch's sign and tie rule.
    fn pipelines(&self) -> [&wgpu::ComputePipeline; 2] {
        self.query
            .device
            .closest_pipelines_for(self.signed(), self.triangle_readback.is_some())
    }

    /// EvenOdd batches: negate the squared distance of inside points, after
    /// every closest-point dispatch of the batch. Each query gets one
    /// 32-thread workgroup, as in the cooperative closest-point pass.
    fn encode_parity(&self, pass: &mut wgpu::ComputePass<'_>) {
        if let Some(bind_group) = &self.parity_bind_group {
            pass.set_pipeline(if self.sign == SignRule::NonZero {
                self.query.device.winding_pipeline()
            } else {
                self.query.device.parity_pipeline()
            });
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(self.coop_dispatch_x, self.coop_dispatch_y, 1);
        }
    }

    /// Single-batch dispatch: a few long queries set its latency, so each
    /// query gets 32 cooperating threads, which also re-run a query exactly
    /// when its cooperative search overflows (no second dispatch).
    fn encode_cooperative(&self, pass: &mut wgpu::ComputePass<'_>, phase: u32) {
        if phase == 0 {
            pass.set_pipeline(self.coop_pipeline());
            pass.set_bind_group(0, &self.coop_bind_group, &[]);
            pass.dispatch_workgroups(self.coop_dispatch_x, self.coop_dispatch_y, 1);
        } else if self.sign != SignRule::EvenOdd {
            self.encode_parity(pass);
        }
    }

    /// The cooperative pipeline of this batch's sign and tie rule.
    fn coop_pipeline(&self) -> &wgpu::ComputePipeline {
        if self.sign == SignRule::EvenOdd {
            self.query
                .device
                .closest_even_odd_coop_pipeline(self.triangle_readback.is_some())
        } else {
            self.pipelines()[1]
        }
    }

    pub fn query_count(&self) -> usize {
        self.query_count
    }

    /// Whether `w` of the output holds signed squared distances.
    pub fn is_signed(&self) -> bool {
        self.sign != SignRule::Unsigned
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn point_buffer(&self) -> &wgpu::Buffer {
        &self.point_buffer
    }

    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output
    }

    /// BVH-ordered closest triangle per query (a one-entry dummy for batches
    /// prepared without triangles).
    pub(crate) fn triangle_buffer(&self) -> &wgpu::Buffer {
        &self.triangles
    }

    /// Uploads CPU (signed) distances into the resident layout (position
    /// zero, `w` the signed squared distance) for a same-destination A/B
    /// against [`Self::project_resident`]. Unsigned batches need
    /// non-negative distances.
    pub fn upload_cpu_signed_distances_resident(
        &mut self,
        distances: &[f32],
    ) -> GpuMeshAssetResult<GpuResidentClosestProjections<'_>> {
        self.query.device.check_device()?;
        if distances.len() != self.query_count {
            return Err(GpuMeshAssetError::InvalidClosestProjectionOutputCount {
                provided: distances.len(),
                query_count: self.query_count,
            });
        }
        if let Some(index) = distances
            .iter()
            .position(|d| !d.is_finite() || (!self.is_signed() && *d < 0.0))
        {
            return Err(GpuMeshAssetError::InvalidClosestProjectionOutput { index });
        }
        self.upload_scratch.clear();
        self.upload_scratch
            .try_reserve(distances.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident signed-distance upload scratch",
            })?;
        self.upload_scratch.extend(
            distances
                .iter()
                .map(|&d| PackedProjection([0.0, 0.0, 0.0, d * d.abs()])),
        );
        self.query.device.raw_queue().write_buffer(
            &self.output,
            0,
            bytemuck::cast_slice(&self.upload_scratch),
        );
        self.uncertain_pending = false;
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute CPU signed-distance upload completion"),
            },
        );
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentClosestProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }

    /// The dispatches of [`Self::project_resident`] (pipeline, bind group,
    /// workgroups), in order, for callers that encode the projection inside
    /// their own pass. Signed batches get their sign pass too (parity or
    /// winding after the split kernel, winding after the cooperative one;
    /// the cooperative EvenOdd pipeline signs in place), so every sign rule
    /// yields the rows of `project_resident`. `near_surface` queries (ICP
    /// samples, a short traversal each) take the eight-lane kernel on every
    /// mesh below the cooperative threshold, whatever the batch size
    /// (4096-sample Medium ICP 6.5 vs 7.5 ms, 15k samples 14.5 vs 22 ms),
    /// and on larger meshes from `GPU_CLOSEST_NEAR_SURFACE_SPLIT_QUERIES`.
    /// Exact-sign batches (EvenOdd, NonZero) must also `reset_uncertain`
    /// before and `encode_uncertain_prefix` after these dispatches, so their
    /// waits and downloads resolve the uncertain queries.
    pub(crate) fn projection_dispatches(
        &self,
        near_surface: bool,
    ) -> Vec<(&wgpu::ComputePipeline, &wgpu::BindGroup, (u32, u32))> {
        let [split, _] = self.pipelines();
        let split_queries = self.query_count >= GPU_CLOSEST_SPLIT_QUERIES;
        let use_split = (self.query.triangle_count < GPU_CLOSEST_GROUP_COOP_TRIANGLES
            && (near_surface || split_queries))
            || (near_surface && self.query_count >= GPU_CLOSEST_NEAR_SURFACE_SPLIT_QUERIES);
        let mut dispatches = if use_split {
            vec![(split, &self.bind_group, (self.dispatch_x, self.dispatch_y))]
        } else {
            vec![(
                self.coop_pipeline(),
                &self.coop_bind_group,
                (self.coop_dispatch_x, self.coop_dispatch_y),
            )]
        };
        // As `encode_parity` after `encode_group` / `encode_cooperative`.
        let sign_pass = match self.sign {
            SignRule::NonZero => true,
            SignRule::EvenOdd => use_split,
            _ => false,
        };
        if let (true, Some(bind_group)) = (sign_pass, &self.parity_bind_group) {
            let pipeline = if self.sign == SignRule::NonZero {
                self.query.device.winding_pipeline()
            } else {
                self.query.device.parity_pipeline()
            };
            dispatches.push((pipeline, bind_group, (self.coop_dispatch_x, self.coop_dispatch_y)));
        }
        dispatches
    }

    /// [`Self::projection_dispatches`] of near-surface queries with the ICP
    /// warm-start pipelines (`GpuMeshDevice::warm_closest_pipelines`) and
    /// bind groups of their own: queries with `w = 2` seed their search with
    /// the distance to the row's previous projection. Unsigned batches only;
    /// signed ones keep their dispatches.
    pub(crate) fn warm_projection_dispatches(
        &self,
    ) -> Vec<(wgpu::ComputePipeline, wgpu::BindGroup, (u32, u32))> {
        let cold = self.projection_dispatches(true);
        if self.sign != SignRule::Unsigned || cold.len() != 1 {
            return cold
                .into_iter()
                .map(|(pipeline, group, dims)| (pipeline.clone(), group.clone(), dims))
                .collect();
        }
        let (pipeline, _, dims) = cold[0];
        let [split, coop] = self
            .query
            .device
            .warm_closest_pipelines(self.triangle_readback.is_some());
        let warm = if std::ptr::eq(pipeline, self.pipelines()[0]) {
            split
        } else {
            coop
        };
        let buffers = [
            &self.query.positions,
            &self.query.ordered_triangles,
            &self.query.nodes,
            &self.point_buffer,
            &self.output,
            &self.triangles,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = self
            .query
            .device
            .raw_device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute warm closest-query bind group"),
                layout: &warm.get_bind_group_layout(0),
                entries: &entries,
            });
        vec![(warm.clone(), group, dims)]
    }

    /// Executes the complete ordered batch into the reusable resident output.
    /// Only a four-byte map fence is copied for fallible completion waiting.
    pub fn project_resident(&mut self) -> GpuMeshAssetResult<GpuResidentClosestProjections<'_>> {
        self.query.device.check_device()?;
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU-resident closest-query dispatch"),
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU-resident closest projections"),
                timestamp_writes: None,
            });
            // Many queries on a mesh below 2^17 triangles already fill the
            // GPU, where the eight-lane kernel's throughput wins (262k-query
            // Medium distance map 3.46 vs 5.53 ms); fewer queries, or larger
            // meshes, are latency bound and cooperative (32k Medium 0.80 vs
            // 0.92 ms, Huge 1.40 vs 2.76 ms).
            if self.query.triangle_count < GPU_CLOSEST_GROUP_COOP_TRIANGLES
                && self.query_count >= GPU_CLOSEST_SPLIT_QUERIES
            {
                self.encode_group(&mut pass, 0);
                self.encode_group(&mut pass, 1);
            } else {
                self.encode_cooperative(&mut pass, 0);
                self.encode_cooperative(&mut pass, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        self.reset_uncertain();
        self.encode_uncertain_prefix(&mut encoder);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentClosestProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }

    /// Uploads CPU-computed projections to the same resident destination used
    /// by [`Self::project_resident`] for a same-contract architectural A/B.
    pub fn upload_cpu_projections_resident(
        &mut self,
        projections: &[ClosestProjection],
    ) -> GpuMeshAssetResult<GpuResidentClosestProjections<'_>> {
        self.query.device.check_device()?;
        if projections.len() != self.query_count {
            return Err(GpuMeshAssetError::InvalidClosestProjectionOutputCount {
                provided: projections.len(),
                query_count: self.query_count,
            });
        }
        if let Some(index) = projections.iter().position(|projection| {
            !projection.position.is_finite()
                || !projection.distance_squared.is_finite()
                || projection.distance_squared < 0.0
        }) {
            return Err(GpuMeshAssetError::InvalidClosestProjectionOutput { index });
        }
        self.upload_scratch.clear();
        self.upload_scratch
            .try_reserve(projections.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "resident closest-projection upload scratch",
            })?;
        self.upload_scratch
            .extend(projections.iter().map(|projection| {
                PackedProjection([
                    projection.position.x,
                    projection.position.y,
                    projection.position.z,
                    projection.distance_squared,
                ])
            }));
        self.query.device.raw_queue().write_buffer(
            &self.output,
            0,
            bytemuck::cast_slice(&self.upload_scratch),
        );
        self.uncertain_pending = false;
        let mut encoder = self.query.device.raw_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute CPU closest-projection upload completion"),
            },
        );
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentClosestProjections {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }
}

/// Completed ordered closest projections that remain on the GPU until an
/// explicit download is requested.
pub struct GpuResidentClosestProjections<'a> {
    batch: &'a mut GpuPreparedClosestPointBatch,
    submission: Option<wgpu::SubmissionIndex>,
    completed: bool,
}

impl GpuResidentClosestProjections<'_> {
    pub fn query_count(&self) -> usize {
        self.batch.query_count
    }

    /// Distances, computed from the stored (signed) squared distance exactly
    /// as the CPU does (`sqrt`, then negation); non-negative for unsigned
    /// batches. Only the squared distances are read back (packed on the GPU,
    /// a quarter of the projection bytes).
    pub async fn download_signed_distances(self) -> GpuMeshAssetResult<Vec<f32>> {
        let batch = self.batch;
        batch.query.device.check_device()?;
        batch.ensure_distance_pack()?;
        let device = batch.query.device.clone();
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute packed closest-distance readback"),
                });
        batch.encode_distance_pack(&mut encoder)?;
        let submission = device.raw_queue().submit([encoder.finish()]);
        let byte_count = bytes::<f32>(batch.query_count)?;
        let (mut distances, prefix) = {
            let pack = batch.distance_pack.as_ref().expect("ensured above");
            let _unmap = mapping_progress::MappingUnmapGuard::new(&pack.readback);
            let pending = batch.map_pending_prefix();
            let _unmap_records = pending
                .as_ref()
                .map(|(records, _)| mapping_progress::MappingUnmapGuard::new(&records.prefix));
            let receiver = map_read(&pack.readback, byte_count);
            finish_submission(&device, Some(submission), receiver).await?;
            let prefix = read_pending_prefix(pending).await?;
            (batch.decode_distance_pack()?, prefix)
        };
        if let Some(prefix) = prefix {
            for (index, _) in batch.finish_uncertain(prefix).await? {
                distances[index] = -distances[index];
            }
        }
        Ok(distances)
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.output
    }

    pub async fn wait(mut self) -> GpuMeshAssetResult<()> {
        self.wait_retain().await
    }

    /// Waits for the dispatch; exact-sign batches then decide their
    /// uncertain queries on the host and fix those rows in place.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        if self.batch.uncertain_pending && !self.completed {
            // The record prefix is copied after the dispatch: its map is the
            // completion fence.
            let device = self.batch.query.device.clone();
            device.check_device()?;
            let records = self
                .batch
                .uncertain
                .as_ref()
                .ok_or_else(|| GpuMeshAssetError::Execution("no uncertain-sign records".into()))?;
            let size = records.prefix_bytes();
            let prefix = {
                let _unmap = mapping_progress::MappingUnmapGuard::new(&records.prefix);
                let receiver = map_read(&records.prefix, size);
                finish_submission(&device, self.submission.clone(), receiver).await?;
                mapped_words(&records.prefix, size)?
            };
            self.submission = None;
            self.completed = true;
            self.batch.finish_uncertain(prefix).await?;
            return Ok(());
        }
        mapping_progress::wait_mapped_completion(
            &self.batch.query.device,
            &self.batch.completion,
            &mut self.submission,
            &mut self.completed,
        )
        .await
    }

    /// Explicitly materializes the complete ordered output on the CPU.
    pub async fn download(self) -> GpuMeshAssetResult<Vec<ClosestProjection>> {
        let batch = self.batch;
        batch.query.device.check_device()?;
        let device = batch.query.device.clone();
        let byte_count = bytes::<PackedProjection>(batch.query_count)?;
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute explicit closest-projection readback"),
                });
        encoder.copy_buffer_to_buffer(&batch.output, 0, &batch.readback, 0, byte_count);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let (mut projections, prefix) = {
            let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.readback);
            let pending = batch.map_pending_prefix();
            let _unmap_records = pending
                .as_ref()
                .map(|(records, _)| mapping_progress::MappingUnmapGuard::new(&records.prefix));
            let receiver = map_read(&batch.readback, byte_count);
            finish_submission(&device, Some(submission), receiver).await?;
            let prefix = read_pending_prefix(pending).await?;
            let mapped = batch
                .readback
                .slice(..byte_count)
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            (batch.decode_readback(&mapped)?, prefix)
        };
        if let Some(prefix) = prefix {
            for (index, w) in batch.finish_uncertain(prefix).await? {
                projections[index].distance_squared = w;
            }
        }
        Ok(projections)
    }

    /// [`Self::download`] plus every query's closest source triangle, for
    /// batches prepared with triangles.
    pub async fn download_with_triangles(
        mut self,
    ) -> GpuMeshAssetResult<(Vec<ClosestProjection>, Vec<u32>)> {
        let batch = self.batch;
        if batch.triangle_readback.is_none() {
            return Err(GpuMeshAssetError::Execution(
                "this closest-point batch was prepared without triangles".into(),
            ));
        }
        if batch.uncertain_pending {
            let mut pending = GpuResidentClosestProjections {
                batch: &mut *batch,
                submission: self.submission.take(),
                completed: false,
            };
            pending.wait_retain().await?;
        }
        let batch = &*batch;
        let triangle_readback = batch.triangle_readback.as_ref().expect("checked above");
        batch.query.device.check_device()?;
        let byte_count = bytes::<PackedProjection>(batch.query_count)?;
        let triangle_bytes = bytes::<u32>(batch.query_count)?;
        let mut encoder =
            batch
                .query
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute explicit closest-projection readback"),
                });
        encoder.copy_buffer_to_buffer(&batch.output, 0, &batch.readback, 0, byte_count);
        encoder.copy_buffer_to_buffer(&batch.triangles, 0, triangle_readback, 0, triangle_bytes);
        let submission = batch.query.device.raw_queue().submit([encoder.finish()]);
        let _ = self.submission.take();
        let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.readback);
        let _unmap_triangles = mapping_progress::MappingUnmapGuard::new(triangle_readback);
        let slice = batch.readback.slice(..byte_count);
        let triangle_slice = triangle_readback.slice(..triangle_bytes);
        // Both maps are requested before the poll, which completes both.
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let (triangle_sender, triangle_receiver) = oneshot::channel();
        triangle_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = triangle_sender.send(result);
        });
        finish_submission(&batch.query.device, Some(submission), receiver).await?;
        finish_submission(&batch.query.device, None, triangle_receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let projections = batch.decode_readback(&mapped)?;
        drop(mapped);
        let mapped = triangle_slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let ordered: &[u32] = bytemuck::cast_slice(&mapped);
        let order = &batch.query.triangle_order;
        let triangles = ordered
            .iter()
            .enumerate()
            .map(|(index, &ordered)| {
                order
                    .get(ordered as usize)
                    .copied()
                    .ok_or(GpuMeshAssetError::InvalidClosestProjectionOutput { index })
            })
            .collect::<GpuMeshAssetResult<Vec<u32>>>()?;
        drop(mapped);
        Ok((projections, triangles))
    }

    /// [`Self::download_signed_distances`] plus every sample's closest
    /// source triangle, for batches prepared with triangles.
    pub async fn download_signed_distances_with_triangles(
        self,
    ) -> GpuMeshAssetResult<(Vec<f32>, Vec<u32>)> {
        let (projections, triangles) = self.download_with_triangles().await?;
        Ok((signed_distances(&projections), triangles))
    }
}

fn build_gpu_point_tree(
    points: &[Vec3],
    indices: &mut [u32],
    nodes: &mut Vec<PackedPointNode>,
    ordered_points: &mut Vec<PackedPosition>,
    depth: u32,
) -> GpuMeshAssetResult<u32> {
    let (axis, minimum, maximum) = gpu_point_bounds_and_axis(points, indices);
    let node_index = u32::try_from(nodes.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    nodes.push(PackedPointNode::placeholder());

    if indices.len() <= GPU_POINT_LEAF_SIZE {
        let first =
            u32::try_from(ordered_points.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        let count = u32::try_from(indices.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
        for &index in indices.iter() {
            let point = points[index as usize];
            ordered_points.push(PackedPosition([
                point.x,
                point.y,
                point.z,
                f32::from_bits(index),
            ]));
        }
        nodes[node_index as usize] = PackedPointNode {
            minimum: minimum.to_array(),
            left_or_first: first,
            maximum: maximum.to_array(),
            right_or_count: GPU_POINT_LEAF_BIT | count,
        };
        return Ok(depth);
    }

    let middle = indices.len() / 2;
    indices.select_nth_unstable_by(middle, |&a, &b| {
        point_component(points[a as usize], axis)
            .total_cmp(&point_component(points[b as usize], axis))
            .then_with(|| a.cmp(&b))
    });
    let (left_indices, right_indices) = indices.split_at_mut(middle);
    let left = u32::try_from(nodes.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    let left_depth = build_gpu_point_tree(points, left_indices, nodes, ordered_points, depth + 1)?;
    let right = u32::try_from(nodes.len()).map_err(|_| GpuMeshAssetError::IndexCapacity)?;
    let right_depth =
        build_gpu_point_tree(points, right_indices, nodes, ordered_points, depth + 1)?;
    nodes[node_index as usize] = PackedPointNode {
        minimum: minimum.to_array(),
        left_or_first: left,
        maximum: maximum.to_array(),
        right_or_count: right,
    };
    Ok(left_depth.max(right_depth))
}

fn gpu_point_bounds_and_axis(points: &[Vec3], indices: &[u32]) -> (usize, Vec3, Vec3) {
    let first = points[indices[0] as usize];
    let mut minimum = first;
    let mut maximum = first;
    for &index in &indices[1..] {
        let point = points[index as usize];
        minimum = minimum.min(point);
        maximum = maximum.max(point);
    }
    let extent = maximum - minimum;
    let axis = if extent.y > extent.x && extent.y >= extent.z {
        1
    } else if extent.z > extent.x && extent.z > extent.y {
        2
    } else {
        0
    };
    (axis, minimum, maximum)
}

fn point_component(point: Vec3, axis: usize) -> f32 {
    match axis {
        0 => point.x,
        1 => point.y,
        _ => point.z,
    }
}

async fn finish_submission(
    device: &GpuMeshDevice,
    submission: Option<wgpu::SubmissionIndex>,
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> GpuMeshAssetResult<()> {
    // Short queries finish in tens of microseconds: spinning first avoids
    // the blocking wait's wake-up latency. The spin also ends when this
    // mapping is ready, though later submissions may keep the queue busy.
    #[cfg(not(target_arch = "wasm32"))]
    let mut receiver = receiver;
    #[cfg(not(target_arch = "wasm32"))]
    let mut early = None;
    #[cfg(not(target_arch = "wasm32"))]
    let poll = if let Some(submission) = submission {
        device.finish_polled_until(submission, || {
            if let Ok(Some(result)) = receiver.try_recv() {
                early = Some(result);
            }
            early.is_some()
        }).await
    } else {
        // A repeated wait: poll until the new mapping is served.
        device.finish_all().await
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(result) = early {
        poll?;
        device.check_device()?;
        return result.map_err(|error| GpuMeshAssetError::Execution(error.to_string()));
    }
    #[cfg(target_arch = "wasm32")]
    let poll: GpuMeshAssetResult<()> = {
        let _ = submission;
        Ok(())
    };
    let mapped = mapping_progress::receive_mapping_after_poll(poll, receiver)
        .await?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()));
    device.check_device()?;
    mapped
}

fn dispatch_dimensions(limits: &wgpu::Limits, count: usize) -> GpuMeshAssetResult<(u32, u32)> {
    dispatch_dimensions_for_workgroup(limits, count, QUERY_WORKGROUP_SIZE)
}

fn dispatch_dimensions_for_workgroup(
    limits: &wgpu::Limits,
    count: usize,
    workgroup_size: u32,
) -> GpuMeshAssetResult<(u32, u32)> {
    let max_groups = limits.max_compute_workgroups_per_dimension;
    let groups = (count as u64).div_ceil(u64::from(workgroup_size));
    let x = groups.min(u64::from(max_groups)).max(1);
    let y = groups.div_ceil(x);
    if y > u64::from(max_groups) {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource: "closest-query dispatch dimensions",
            required: y,
            limit: u64::from(max_groups),
        });
    }
    Ok((x as u32, y as u32))
}

fn bytes<T>(count: usize) -> GpuMeshAssetResult<u64> {
    count
        .checked_mul(size_of::<T>())
        .and_then(|value| u64::try_from(value).ok())
        .ok_or(GpuMeshAssetError::IndexCapacity)
}

fn check_buffer_bytes<T>(
    limits: &wgpu::Limits,
    count: usize,
    resource: &'static str,
) -> GpuMeshAssetResult<()> {
    let required = bytes::<T>(count)?;
    if required > limits.max_buffer_size {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required,
            limit: limits.max_buffer_size,
        });
    }
    Ok(())
}

fn check_storage_bytes<T>(
    limits: &wgpu::Limits,
    count: usize,
    resource: &'static str,
) -> GpuMeshAssetResult<()> {
    check_buffer_bytes::<T>(limits, count, resource)?;
    let required = bytes::<T>(count)?;
    if required > limits.max_storage_buffer_binding_size {
        return Err(GpuMeshAssetError::DeviceLimit {
            resource,
            required,
            limit: limits.max_storage_buffer_binding_size,
        });
    }
    Ok(())
}

/// Packs queries in Morton order of their own bounds, with each caller index
/// in `w`, so neighboring invocations traverse neighboring tree regions.
/// Results are written back to caller order; the order only affects speed.
fn morton_ordered_queries(
    points: &[Vec3],
    resource: &'static str,
) -> GpuMeshAssetResult<Vec<PackedPosition>> {
    let (low, high) = points.iter().fold(
        (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
        |(low, high), &point| (low.min(point), high.max(point)),
    );
    let scale = Vec3::splat(1023.0) / (high - low).max(Vec3::splat(f32::MIN_POSITIVE));
    let spread = |value: f32| {
        let mut bits = (value as u32).min(1023);
        bits = (bits | (bits << 16)) & 0x0300_00ff;
        bits = (bits | (bits << 8)) & 0x0300_f00f;
        bits = (bits | (bits << 4)) & 0x030c_30c3;
        (bits | (bits << 2)) & 0x0924_9249
    };
    let mut keys = try_map(points, resource, |&point| {
        let cell = (point - low) * scale;
        spread(cell.x) | (spread(cell.y) << 1) | (spread(cell.z) << 2)
    })?
    .into_iter()
    .zip(0u32..)
    .collect::<Vec<_>>();
    keys.sort_unstable();
    try_map(&keys, resource, |&(_, index)| {
        let point = points[index as usize];
        PackedPosition([point.x, point.y, point.z, f32::from_bits(index)])
    })
}

fn try_map<T, U, F>(source: &[T], resource: &'static str, mut map: F) -> GpuMeshAssetResult<Vec<U>>
where
    F: FnMut(&T) -> U,
{
    let mut output = Vec::new();
    output
        .try_reserve_exact(source.len())
        .map_err(|_| GpuMeshAssetError::Allocation { resource })?;
    output.extend(source.iter().map(&mut map));
    Ok(output)
}

fn create_init_buffer(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage,
    })
}

/// One-submission groups of prepared single-dispatch query batches. Members
/// are independently prepared batches on the same device; all of them are
/// dispatched in ONE command buffer, compute pass and submission, and one
/// four-byte fence (copied after the last dispatch, so queue order covers
/// every member) completes the group. Outputs stay in each member's resident
/// destination.
macro_rules! resident_query_group {
    (
        $batch:ident, $encode:ident, $method:ident, $group:ident,
        $resident:ident, $output:ty, $what:literal
    ) => {
        impl $batch {
            #[doc = concat!("Executes every ", $what, " batch in one GPU submission.")]
            pub fn $method<'a>(
                batches: impl IntoIterator<Item = &'a mut $batch>,
            ) -> GpuMeshAssetResult<$group<'a>> {
                let mut batches: Vec<_> = batches.into_iter().collect();
                let device = batches
                    .first()
                    .ok_or(GpuMeshAssetError::EmptyAssetGroup)?
                    .query
                    .device
                    .clone();
                let device = &device;
                device.check_device()?;
                if let Some(index) = batches
                    .iter()
                    .position(|batch| !batch.query.device.same_device(device))
                {
                    return Err(GpuMeshAssetError::ForeignGroupMember { index });
                }
                // Exact-sign record counts restart (queued before the pass).
                for batch in batches.iter_mut() {
                    batch.reset_uncertain();
                }
                let mut encoder =
                    device
                        .raw_device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some(concat!("BoolCompute resident ", $what, " group")),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(concat!("BoolCompute resident ", $what, " group")),
                        timestamp_writes: None,
                    });
                    // Every member's first phase before any second phase, so
                    // independent members' dispatches can overlap.
                    for phase in 0..2 {
                        for batch in &batches {
                            batch.$encode(&mut pass, phase);
                        }
                    }
                }
                for batch in &batches {
                    batch.encode_uncertain_prefix(&mut encoder);
                }
                let first = &batches[0];
                encoder.copy_buffer_to_buffer(&first.output, 0, &first.completion, 0, 4);
                let submission = device.raw_queue().submit([encoder.finish()]);
                Ok($group {
                    batches,
                    submission: Some(submission),
                    completed: false,
                })
            }
        }

        #[doc = concat!("Completed ", $what, " group outputs retained on the GPU.")]
        pub struct $group<'a> {
            batches: Vec<&'a mut $batch>,
            submission: Option<wgpu::SubmissionIndex>,
            completed: bool,
        }

        impl $group<'_> {
            pub fn len(&self) -> usize {
                self.batches.len()
            }

            pub fn is_empty(&self) -> bool {
                self.batches.is_empty()
            }

            /// One member's resident output buffer, in member order.
            pub fn buffer(&self, member: usize) -> Option<&wgpu::Buffer> {
                self.batches.get(member).map(|batch| &batch.output)
            }

            /// Waits once for the whole group submission.
            /// Exact-sign members then decide their uncertain queries.
            pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
                if self.completed {
                    return $batch::resolve_group_uncertain(&mut self.batches).await;
                }
                // Pending record prefixes were copied in the group
                // submission: they map in its completion poll.
                let prefixes = {
                    let pending: Vec<_> =
                        self.batches.iter().map(|batch| batch.map_pending_prefix()).collect();
                    let _unmap: Vec<_> = pending
                        .iter()
                        .flatten()
                        .map(|(records, _)| mapping_progress::MappingUnmapGuard::new(&records.prefix))
                        .collect();
                    let first = &self.batches[0];
                    mapping_progress::wait_mapped_completion(
                        &first.query.device,
                        &first.completion,
                        &mut self.submission,
                        &mut self.completed,
                    )
                    .await?;
                    let mut prefixes = Vec::with_capacity(pending.len());
                    for prefix in pending {
                        prefixes.push(read_pending_prefix(prefix).await?);
                    }
                    prefixes
                };
                for (batch, prefix) in self.batches.iter_mut().zip(prefixes) {
                    if let Some(prefix) = prefix {
                        batch.finish_uncertain(prefix).await?;
                    }
                }
                Ok(())
            }

            /// Explicitly materializes every member's ordered output.
            /// Copies every member's output in one submission and maps all
            /// readbacks together: one GPU round trip for the whole group
            /// (in browsers each round trip costs milliseconds).
            pub async fn download_all(self) -> GpuMeshAssetResult<Vec<$output>> {
                self.download_all_mapped(|batch, mapped| batch.decode_readback(mapped))
                    .await
            }

            /// `download_all` with a caller decode of each mapped readback.
            #[allow(dead_code)]
            async fn download_all_mapped<T>(
                mut self,
                decode: impl Fn(&$batch, &[u8]) -> GpuMeshAssetResult<T>,
            ) -> GpuMeshAssetResult<Vec<T>> {
                let device = self.batches[0].query.device.clone();
                device.check_device()?;
                $batch::resolve_group_uncertain(&mut self.batches).await?;
                let mut encoder =
                    device
                        .raw_device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some(concat!("BoolCompute ", $what, " group readback")),
                        });
                let mut sizes = Vec::with_capacity(self.batches.len());
                for batch in &self.batches {
                    let size = batch.readback_bytes()?;
                    encoder.copy_buffer_to_buffer(&batch.output, 0, &batch.readback, 0, size);
                    sizes.push(size);
                }
                // Queue order puts the copies after the group's dispatches.
                let submission = device.raw_queue().submit([encoder.finish()]);
                self.submission = None;
                let _unmap: Vec<_> = self
                    .batches
                    .iter()
                    .map(|batch| mapping_progress::MappingUnmapGuard::new(&batch.readback))
                    .collect();
                let mut receivers = Vec::with_capacity(self.batches.len());
                for (batch, &size) in self.batches.iter().zip(&sizes) {
                    let (sender, receiver) = oneshot::channel();
                    batch
                        .readback
                        .slice(..size)
                        .map_async(wgpu::MapMode::Read, move |result| {
                            let _ = sender.send(result);
                        });
                    receivers.push(receiver);
                }
                let mut receivers = receivers.into_iter();
                let first = receivers.next().expect("groups are nonempty");
                finish_submission(&device, Some(submission), first).await?;
                for receiver in receivers {
                    receiver
                        .await
                        .map_err(|_| {
                            GpuMeshAssetError::Execution("mapping callback was dropped".into())
                        })?
                        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                }
                self.completed = true;
                let mut outputs = Vec::with_capacity(self.batches.len());
                for (batch, &size) in self.batches.iter().zip(&sizes) {
                    let mapped = batch
                        .readback
                        .slice(..size)
                        .get_mapped_range()
                        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                    outputs.push(decode(batch, &mapped)?);
                }
                Ok(outputs)
            }
        }
    };
}

resident_query_group!(
    GpuPreparedFirstHitRayBatch,
    encode_group,
    raycast_first_resident_group,
    GpuResidentRayHitGroup,
    GpuResidentRayHitProjections,
    Vec<Option<GpuRayHitProjection>>,
    "first-hit ray"
);
resident_query_group!(
    GpuPreparedPointCloudClosestBatch,
    encode_group,
    project_resident_group,
    GpuResidentPointCloudProjectionGroup,
    GpuResidentPointCloudProjections,
    Vec<PointProjection>,
    "point-cloud projection"
);
resident_query_group!(
    GpuPreparedClosestPointBatch,
    encode_group,
    project_resident_group,
    GpuResidentClosestProjectionGroup,
    GpuResidentClosestProjections,
    Vec<ClosestProjection>,
    "closest-point projection"
);

impl GpuPreparedFirstHitRayBatch {
    /// Group hook: no exact-sign records.
    fn reset_uncertain(&mut self) {}

    /// Group hook: no exact-sign records.
    fn encode_uncertain_prefix(&self, _encoder: &mut wgpu::CommandEncoder) {}

    /// Group hook: no exact-sign records.
    fn map_pending_prefix(&self) -> Option<PendingPrefix<'_>> {
        None
    }

    /// Group hook: no exact-sign records.
    async fn finish_uncertain(&mut self, _prefix: Vec<u32>) -> GpuMeshAssetResult<Vec<(usize, f32)>> {
        Ok(Vec::new())
    }

    /// Group hook: no exact-sign records.
    async fn resolve_group_uncertain(_batches: &mut [&mut Self]) -> GpuMeshAssetResult<()> {
        Ok(())
    }

    fn readback_bytes(&self) -> GpuMeshAssetResult<u64> {
        bytes::<PackedProjection>(self.ray_count)
    }

    /// Validates and converts this batch's mapped readback.
    fn decode_readback(
        &self,
        mapped: &[u8],
    ) -> GpuMeshAssetResult<Vec<Option<GpuRayHitProjection>>> {
        let packed: &[PackedProjection] = bytemuck::cast_slice(mapped);
        if let Some(index) = packed.iter().position(|hit| {
            hit.0[3].is_nan()
                || (hit.0[3] >= 0.0
                    && (!hit.0[0].is_finite()
                        || !hit.0[1].is_finite()
                        || !hit.0[2].is_finite()
                        || !hit.0[3].is_finite()))
        }) {
            return Err(GpuMeshAssetError::InvalidRayProjectionOutput { index });
        }
        let mut hits = Vec::new();
        hits.try_reserve_exact(packed.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "CPU-visible first-hit ray readback",
            })?;
        hits.extend(packed.iter().map(|hit| {
            (hit.0[3] >= 0.0).then(|| GpuRayHitProjection {
                position: Vec3::new(hit.0[0], hit.0[1], hit.0[2]),
                distance: hit.0[3],
            })
        }));
        Ok(hits)
    }

    /// [`Self::decode_readback`] into a reused vector: the same validation
    /// and rows; `hits` is only touched once the whole readback is valid.
    fn decode_readback_into(
        &self,
        mapped: &[u8],
        hits: &mut Vec<Option<GpuRayHitProjection>>,
    ) -> GpuMeshAssetResult<()> {
        let packed: &[PackedProjection] = bytemuck::cast_slice(mapped);
        if let Some(index) = packed.iter().position(|hit| {
            hit.0[3].is_nan()
                || (hit.0[3] >= 0.0
                    && (!hit.0[0].is_finite()
                        || !hit.0[1].is_finite()
                        || !hit.0[2].is_finite()
                        || !hit.0[3].is_finite()))
        }) {
            return Err(GpuMeshAssetError::InvalidRayProjectionOutput { index });
        }
        hits.clear();
        hits.try_reserve_exact(packed.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "CPU-visible first-hit ray readback",
            })?;
        hits.extend(packed.iter().map(|hit| {
            (hit.0[3] >= 0.0).then(|| GpuRayHitProjection {
                position: Vec3::new(hit.0[0], hit.0[1], hit.0[2]),
                distance: hit.0[3],
            })
        }));
        Ok(())
    }
}

/// First hits that stay on the GPU, with the triangle of each.
pub struct GpuFirstHits {
    query: QueryShared<PreparedMeshQueryInner>,
    rows: wgpu::Buffer,
    triangles: wgpu::Buffer,
    ray_count: usize,
}

impl GpuPreparedMeshQuery {
    /// Casts one batch of rays. The kernel is that of
    /// [`GpuPreparedFirstHitRayBatch::raycast_first_resident`].
    pub fn first_hits(&self, rays: &[(Ray, f32)]) -> GpuMeshAssetResult<GpuFirstHits> {
        let batch = self.prepare_first_hit_rays(rays)?;
        let device = &self.inner.device;
        let raw = device.raw_device();
        let triangles = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Crater first-hit triangles"),
            size: bytes::<u32>(rays.len())?,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pipeline = device.first_hit_triangle_pipeline();
        let buffers = [
            &self.inner.positions,
            &self.inner.ordered_triangles,
            &self.inner.nodes,
            &batch.ray_buffer,
            &batch.output,
            &triangles,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Crater first-hit rays with triangles"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = raw.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(batch.split_dispatch_x, batch.split_dispatch_y, 1);
        }
        device.raw_queue().submit([encoder.finish()]);
        Ok(GpuFirstHits {
            query: self.inner.clone(),
            rows: batch.output.clone(),
            triangles,
            ray_count: rays.len(),
        })
    }
}

impl GpuFirstHits {
    /// Four `f32` per ray: the hit position, then the distance, which is
    /// negative for a miss.
    pub fn row_buffer(&self) -> &wgpu::Buffer {
        &self.rows
    }

    /// The source triangle per ray, `u32::MAX` for a miss.
    pub fn triangle_buffer(&self) -> &wgpu::Buffer {
        &self.triangles
    }

    /// Copies the hits and their triangles to the CPU.
    pub async fn download(&self) -> GpuMeshAssetResult<Vec<Option<(GpuRayHitProjection, u32)>>> {
        let device = &self.query.device;
        device.check_device()?;
        let (row_bytes, triangle_bytes) =
            (bytes::<PackedProjection>(self.ray_count)?, bytes::<u32>(self.ray_count)?);
        let copy = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("Crater first-hit readback"),
            size: row_bytes + triangle_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.raw_device().create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.rows, 0, &copy, 0, row_bytes);
        encoder.copy_buffer_to_buffer(&self.triangles, 0, &copy, row_bytes, triangle_bytes);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let receiver = map_read(&copy, row_bytes + triangle_bytes);
        finish_submission(device, Some(submission), receiver).await?;
        let words = mapped_words(&copy, row_bytes + triangle_bytes)?;
        let (rows, triangles) = words.split_at(self.ray_count * 4);
        rows.as_chunks::<4>()
            .0
            .iter()
            .zip(triangles)
            .enumerate()
            .map(|(index, (row, &triangle))| {
                let [x, y, z, distance] = row.map(f32::from_bits);
                if triangle == u32::MAX {
                    return Ok(None);
                }
                let position = Vec3::new(x, y, z);
                if !position.is_finite()
                    || !distance.is_finite()
                    || triangle as usize >= self.query.triangle_count
                {
                    return Err(GpuMeshAssetError::InvalidRayProjectionOutput { index });
                }
                Ok(Some((GpuRayHitProjection { position, distance }, triangle)))
            })
            .collect()
    }
}

impl GpuPreparedPointCloudClosestBatch {
    /// Group hook: no exact-sign records.
    fn reset_uncertain(&mut self) {}

    /// Group hook: no exact-sign records.
    fn encode_uncertain_prefix(&self, _encoder: &mut wgpu::CommandEncoder) {}

    /// Group hook: no exact-sign records.
    fn map_pending_prefix(&self) -> Option<PendingPrefix<'_>> {
        None
    }

    /// Group hook: no exact-sign records.
    async fn finish_uncertain(&mut self, _prefix: Vec<u32>) -> GpuMeshAssetResult<Vec<(usize, f32)>> {
        Ok(Vec::new())
    }

    /// Group hook: no exact-sign records.
    async fn resolve_group_uncertain(_batches: &mut [&mut Self]) -> GpuMeshAssetResult<()> {
        Ok(())
    }

    fn readback_bytes(&self) -> GpuMeshAssetResult<u64> {
        bytes::<PackedPointProjection>(self.query_count)
    }

    /// Validates and converts this batch's mapped readback.
    fn decode_readback(&self, mapped: &[u8]) -> GpuMeshAssetResult<Vec<PointProjection>> {
        let packed: &[PackedPointProjection] = bytemuck::cast_slice(mapped);
        if let Some(index) = packed.iter().position(|projection| {
            projection.0[0] as usize >= self.query.point_count
                || !f32::from_bits(projection.0[1]).is_finite()
                || f32::from_bits(projection.0[1]) < 0.0
        }) {
            return Err(GpuMeshAssetError::InvalidPointCloudProjectionOutput { index });
        }
        let mut projections = Vec::new();
        projections
            .try_reserve_exact(packed.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "CPU-visible point-cloud projection readback",
            })?;
        projections.extend(packed.iter().map(|projection| PointProjection {
            index: projection.0[0],
            distance_squared: f32::from_bits(projection.0[1]),
        }));
        Ok(projections)
    }
}

impl GpuPreparedClosestPointBatch {
    /// Group hook: every pending member resolves its uncertain queries,
    /// with one record copy and map for the whole group.
    async fn resolve_group_uncertain(batches: &mut [&mut Self]) -> GpuMeshAssetResult<()> {
        if !batches.iter().any(|batch| batch.uncertain_pending) {
            return Ok(());
        }
        let device = batches[0].query.device.clone();
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute uncertain-sign record readback"),
                });
        for batch in batches.iter() {
            batch.encode_uncertain_prefix(&mut encoder);
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        let prefixes = {
            let pending: Vec<_> = batches.iter().map(|batch| batch.map_pending_prefix()).collect();
            let _unmap: Vec<_> = pending
                .iter()
                .flatten()
                .map(|(records, _)| mapping_progress::MappingUnmapGuard::new(&records.prefix))
                .collect();
            #[cfg(not(target_arch = "wasm32"))]
            device.finish_polled(submission).await?;
            #[cfg(target_arch = "wasm32")]
            let _ = submission;
            let mut prefixes = Vec::with_capacity(pending.len());
            for prefix in pending {
                prefixes.push(read_pending_prefix(prefix).await?);
            }
            prefixes
        };
        for (batch, prefix) in batches.iter_mut().zip(prefixes) {
            if let Some(prefix) = prefix {
                batch.finish_uncertain(prefix).await?;
            }
        }
        Ok(())
    }

    fn readback_bytes(&self) -> GpuMeshAssetResult<u64> {
        bytes::<PackedProjection>(self.query_count)
    }

    /// Validates and converts this batch's mapped readback.
    fn decode_readback(&self, mapped: &[u8]) -> GpuMeshAssetResult<Vec<ClosestProjection>> {
        let packed: &[PackedProjection] = bytemuck::cast_slice(mapped);
        let mut projections = Vec::new();
        projections
            .try_reserve_exact(packed.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "CPU-visible closest-projection readback",
            })?;
        projections.extend(packed.iter().map(|projection| ClosestProjection {
            position: Vec3::new(projection.0[0], projection.0[1], projection.0[2]),
            distance_squared: projection.0[3],
        }));
        Ok(projections)
    }
}

impl GpuPreparedClosestPointBatch {
    /// Creates the squared-distance pack buffers on first use.
    fn ensure_distance_pack(&mut self) -> GpuMeshAssetResult<()> {
        if self.distance_pack.is_some() {
            return Ok(());
        }
        let device = &self.query.device;
        let raw = device.raw_device();
        let byte_count = bytes::<f32>(self.query_count)?;
        let pipeline = device.distance_pack_pipeline();
        let packed = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute packed closest distances"),
            size: byte_count,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute packed closest-distance readback"),
            size: byte_count,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute closest-distance pack bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: packed.as_entire_binding(),
                },
            ],
        });
        let dispatch = dispatch_dimensions_for_workgroup(device.raw_limits(), self.query_count, 256)?;
        self.distance_pack = Some(DistancePack {
            packed,
            readback,
            bind_group,
            dispatch,
        });
        Ok(())
    }

    /// Packs the squared distances and copies them to the pack readback.
    fn encode_distance_pack(&self, encoder: &mut wgpu::CommandEncoder) -> GpuMeshAssetResult<()> {
        let pack = self
            .distance_pack
            .as_ref()
            .ok_or_else(|| GpuMeshAssetError::Execution("distance pack not prepared".into()))?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute closest-distance pack"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.query.device.distance_pack_pipeline());
            pass.set_bind_group(0, &pack.bind_group, &[]);
            pass.dispatch_workgroups(pack.dispatch.0, pack.dispatch.1, 1);
        }
        let byte_count = bytes::<f32>(self.query_count)?;
        encoder.copy_buffer_to_buffer(&pack.packed, 0, &pack.readback, 0, byte_count);
        Ok(())
    }

    /// Signed distances from the mapped pack readback, as `signed_distances`.
    fn decode_distance_pack(&self) -> GpuMeshAssetResult<Vec<f32>> {
        let pack = self.distance_pack.as_ref().expect("decoded after packing");
        let byte_count = bytes::<f32>(self.query_count)?;
        let mapped = pack
            .readback
            .slice(..byte_count)
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let squared: &[f32] = bytemuck::cast_slice(&mapped);
        let mut distances = Vec::new();
        distances
            .try_reserve_exact(self.query_count)
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "CPU-visible closest-distance readback",
            })?;
        distances.extend(squared.iter().map(|&w| {
            let distance = w.abs().sqrt();
            if w.is_sign_negative() { -distance } else { distance }
        }));
        Ok(distances)
    }
}

impl GpuResidentClosestProjectionGroup<'_> {
    /// Every member's signed distances ([`GpuResidentClosestProjections::download_signed_distances`])
    /// with one packing submission for the whole group.
    pub async fn download_all_signed_distances(mut self) -> GpuMeshAssetResult<Vec<Vec<f32>>> {
        let device = self.batches[0].query.device.clone();
        device.check_device()?;
        if self.completed {
            // A wait already mapped the group's record prefixes.
            GpuPreparedClosestPointBatch::resolve_group_uncertain(&mut self.batches).await?;
        }
        for batch in self.batches.iter_mut() {
            batch.ensure_distance_pack()?;
        }
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute closest-distance group readback"),
                });
        for batch in &self.batches {
            batch.encode_distance_pack(&mut encoder)?;
        }
        let submission = device.raw_queue().submit([encoder.finish()]);
        self.submission = None;
        let (mut distances, prefixes) = {
            // Pending record prefixes (copied in the group submission) map
            // with the packed distances.
            let pending: Vec<_> = self
                .batches
                .iter()
                .map(|batch| batch.map_pending_prefix())
                .collect();
            let mut guards = Vec::with_capacity(2 * self.batches.len());
            for (records, _) in pending.iter().flatten() {
                guards.push(mapping_progress::MappingUnmapGuard::new(&records.prefix));
            }
            let mut receivers = Vec::with_capacity(self.batches.len());
            for batch in &self.batches {
                let pack = batch.distance_pack.as_ref().expect("ensured above");
                guards.push(mapping_progress::MappingUnmapGuard::new(&pack.readback));
                receivers.push(map_read(&pack.readback, bytes::<f32>(batch.query_count)?));
            }
            let mut receivers = receivers.into_iter();
            let first = receivers.next().expect("groups are nonempty");
            finish_submission(&device, Some(submission), first).await?;
            for receiver in receivers {
                received(receiver).await?;
            }
            let mut prefixes = Vec::with_capacity(pending.len());
            for prefix in pending {
                prefixes.push(read_pending_prefix(prefix).await?);
            }
            self.completed = true;
            let distances = self
                .batches
                .iter()
                .map(|batch| batch.decode_distance_pack())
                .collect::<GpuMeshAssetResult<Vec<_>>>()?;
            drop(guards);
            (distances, prefixes)
        };
        for ((batch, prefix), member) in self.batches.iter_mut().zip(prefixes).zip(&mut distances) {
            if let Some(prefix) = prefix {
                for (index, _) in batch.finish_uncertain(prefix).await? {
                    member[index] = -member[index];
                }
            }
        }
        Ok(distances)
    }
}

/// Uncertain-sign records of an exact-sign batch (`gpu_mesh_parity.wgsl`):
/// one count word, then [`UNCERTAIN_RECORD_WORDS`] words per query whose
/// containment f32 could not certify.
struct UncertainRecords {
    buffer: wgpu::Buffer,
    /// Readback of the count and the first [`UNCERTAIN_PREFIX_RECORDS`].
    prefix: wgpu::Buffer,
    /// Records the buffer holds; a larger count makes the host decide every
    /// query of the batch.
    capacity: usize,
}

impl UncertainRecords {
    const RECORD_BYTES: u64 = (UNCERTAIN_RECORD_WORDS * size_of::<u32>()) as u64;

    fn new(device: &GpuMeshDevice, query_count: usize) -> GpuMeshAssetResult<Self> {
        let limits = device.raw_limits();
        let largest = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let capacity =
            (query_count as u64).min(largest.saturating_sub(4) / Self::RECORD_BYTES) as usize;
        let raw = device.raw_device();
        let buffer = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute uncertain-sign records"),
            size: 4 + capacity as u64 * Self::RECORD_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prefix = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute uncertain-sign record readback"),
            size: Self::prefix_bytes_for(capacity),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Self {
            buffer,
            prefix,
            capacity,
        })
    }

    fn prefix_bytes_for(capacity: usize) -> u64 {
        4 + capacity.min(UNCERTAIN_PREFIX_RECORDS) as u64 * Self::RECORD_BYTES
    }

    fn prefix_bytes(&self) -> u64 {
        Self::prefix_bytes_for(self.capacity)
    }

    fn resident_bytes(&self) -> u64 {
        self.buffer.size() + self.prefix.size()
    }
}

/// Maps `buffer[..size]` for reading; the receiver completes with the next
/// poll after the copies into it.
fn map_read(
    buffer: &wgpu::Buffer,
    size: u64,
) -> oneshot::Receiver<Result<(), wgpu::BufferAsyncError>> {
    let (sender, receiver) = oneshot::channel();
    buffer
        .slice(..size)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    receiver
}

/// Copies of a mapped range's words.
fn mapped_words(buffer: &wgpu::Buffer, size: u64) -> GpuMeshAssetResult<Vec<u32>> {
    let mapped = buffer
        .slice(..size)
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    Ok(bytemuck::cast_slice(&mapped).to_vec())
}

/// A mapped record prefix and its mapping receiver.
type PendingPrefix<'a> = (
    &'a UncertainRecords,
    oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
);

/// The words of a pending prefix whose mapping an earlier poll completed.
async fn read_pending_prefix(
    pending: Option<PendingPrefix<'_>>,
) -> GpuMeshAssetResult<Option<Vec<u32>>> {
    let Some((records, receiver)) = pending else {
        return Ok(None);
    };
    received(receiver).await?;
    Ok(Some(mapped_words(&records.prefix, records.prefix_bytes())?))
}

/// Awaits a mapping whose submission an earlier poll already covered.
async fn received(
    receiver: oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> GpuMeshAssetResult<()> {
    receiver
        .await
        .map_err(|_| GpuMeshAssetError::Execution("mapping callback was dropped".into()))?
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))
}

impl PreparedMeshQueryInner {
    /// The GPU geometry on the host, downloaded once (until a refit).
    async fn host_geometry(&self) -> GpuMeshAssetResult<std::sync::Arc<HostQueryGeometry>> {
        if let Some(geometry) = self
            .host_geometry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
        {
            return Ok(geometry);
        }
        let position_bytes = bytes::<PackedPosition>(self.vertex_count)?;
        let triangle_bytes = bytes::<PackedTriangle>(self.triangle_count)?;
        let node_bytes = bytes::<PackedBvhNode>(self.node_count)?;
        let device = &self.device;
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute exact-sign host geometry readback"),
            size: position_bytes + triangle_bytes + node_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute exact-sign host geometry readback"),
                });
        encoder.copy_buffer_to_buffer(&self.positions, 0, &readback, 0, position_bytes);
        encoder.copy_buffer_to_buffer(
            &self.ordered_triangles,
            0,
            &readback,
            position_bytes,
            triangle_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.nodes,
            0,
            &readback,
            position_bytes + triangle_bytes,
            node_bytes,
        );
        let submission = device.raw_queue().submit([encoder.finish()]);
        let _unmap = mapping_progress::MappingUnmapGuard::new(&readback);
        let receiver = map_read(&readback, readback.size());
        finish_submission(device, Some(submission), receiver).await?;
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let (positions, rest) = mapped.split_at(position_bytes as usize);
        let (triangles, nodes) = rest.split_at(triangle_bytes as usize);
        let geometry = std::sync::Arc::new(HostQueryGeometry {
            positions: bytemuck::cast_slice::<u8, PackedPosition>(positions)
                .iter()
                .map(|position| Vec3::new(position.0[0], position.0[1], position.0[2]))
                .collect(),
            ordered_triangles: bytemuck::cast_slice::<u8, PackedTriangle>(triangles)
                .iter()
                .map(|triangle| triangle.0)
                .collect(),
            nodes: bytemuck::cast_slice::<u8, PackedBvhNode>(nodes).to_vec(),
        });
        drop(mapped);
        *self
            .host_geometry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(geometry.clone());
        Ok(geometry)
    }
}

impl GpuPreparedClosestPointBatch {
    /// Queries of the last resolved dispatch whose containment the f32
    /// screen could not certify, decided by the host's exact pass instead
    /// (always 0 for unsigned and `OrientedSheet` batches).
    pub fn uncertain_count(&self) -> u32 {
        self.uncertain_count
    }

    /// Clears the record count before a dispatch (queued ahead of it).
    fn reset_uncertain(&mut self) {
        if let Some(records) = &self.uncertain {
            self.query
                .device
                .raw_queue()
                .write_buffer(&records.buffer, 0, &0_u32.to_le_bytes());
            self.uncertain_pending = true;
        }
    }

    /// Copies the record count and prefix to their readback.
    fn encode_uncertain_prefix(&self, encoder: &mut wgpu::CommandEncoder) {
        if let (true, Some(records)) = (self.uncertain_pending, &self.uncertain) {
            encoder.copy_buffer_to_buffer(
                &records.buffer,
                0,
                &records.prefix,
                0,
                records.prefix_bytes(),
            );
        }
    }

    /// Maps the record prefix of a pending dispatch (copied with it), to
    /// complete in the poll of a readback that follows the dispatch; the
    /// caller unmaps it.
    fn map_pending_prefix(&self) -> Option<PendingPrefix<'_>> {
        let records = self.uncertain.as_ref().filter(|_| self.uncertain_pending)?;
        Some((records, map_read(&records.prefix, records.prefix_bytes())))
    }

    /// Decides the uncertain queries of `prefix` (the mapped count and
    /// first records) exactly on the host, writes the signed `w` of inside
    /// ones into the resident output, and returns them as (query, signed
    /// `w`) for readbacks copied before that write.
    async fn finish_uncertain(&mut self, prefix: Vec<u32>) -> GpuMeshAssetResult<Vec<(usize, f32)>> {
        self.uncertain_pending = false;
        let records = self
            .uncertain
            .as_ref()
            .ok_or_else(|| GpuMeshAssetError::Execution("no uncertain-sign records".into()))?;
        let count = prefix.first().copied().unwrap_or(0) as usize;
        self.uncertain_count = count as u32;
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > records.capacity {
            return self.decide_every_sign().await;
        }
        let words = if count <= UNCERTAIN_PREFIX_RECORDS {
            prefix
        } else {
            // A second copy for the records past the prefix.
            let size = 4 + count as u64 * UncertainRecords::RECORD_BYTES;
            let device = &self.query.device;
            let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute uncertain-sign record readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder =
                device
                    .raw_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute uncertain-sign record readback"),
                    });
            encoder.copy_buffer_to_buffer(&records.buffer, 0, &readback, 0, size);
            let submission = device.raw_queue().submit([encoder.finish()]);
            let _unmap = mapping_progress::MappingUnmapGuard::new(&readback);
            let receiver = map_read(&readback, size);
            finish_submission(device, Some(submission), receiver).await?;
            mapped_words(&readback, size)?
        };
        let geometry = self.query.host_geometry().await?;
        let rule = self.sign;
        let decide = |record: &[u32]| {
            let point = Vec3::new(
                f32::from_bits(record[2]),
                f32::from_bits(record[3]),
                f32::from_bits(record[4]),
            );
            let w = f32::from_bits(record[1]);
            // NonZero keeps a zero distance +0, as the CPU map does.
            (geometry.inside(point, rule) && (rule != SignRule::NonZero || w > 0.0))
                .then_some((record[0] as usize, -w))
        };
        let records = &words[1..1 + count * UNCERTAIN_RECORD_WORDS];
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let fixes: Vec<(usize, f32)> = {
            use rayon::prelude::*;
            records
                .par_chunks_exact(UNCERTAIN_RECORD_WORDS)
                .with_min_len(64)
                .filter_map(decide)
                .collect()
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let fixes: Vec<(usize, f32)> = records
            .chunks_exact(UNCERTAIN_RECORD_WORDS)
            .filter_map(decide)
            .collect();
        self.write_signed_w(&fixes)?;
        Ok(fixes)
    }

    /// Record overflow: decides every query's sign on the host from the
    /// downloaded points and rows.
    async fn decide_every_sign(&mut self) -> GpuMeshAssetResult<Vec<(usize, f32)>> {
        let device = self.query.device.clone();
        let point_bytes = bytes::<PackedPosition>(self.query_count)?;
        let row_bytes = bytes::<PackedProjection>(self.query_count)?;
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute exact-sign overflow readback"),
            size: point_bytes + row_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute exact-sign overflow readback"),
                });
        encoder.copy_buffer_to_buffer(&self.point_buffer, 0, &readback, 0, point_bytes);
        encoder.copy_buffer_to_buffer(&self.output, 0, &readback, point_bytes, row_bytes);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let _unmap = mapping_progress::MappingUnmapGuard::new(&readback);
        let receiver = map_read(&readback, readback.size());
        finish_submission(&device, Some(submission), receiver).await?;
        let geometry = self.query.host_geometry().await?;
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let (points, rows) = mapped.split_at(point_bytes as usize);
        let points: &[PackedPosition] = bytemuck::cast_slice(points);
        let rows: &[PackedProjection] = bytemuck::cast_slice(rows);
        let rule = self.sign;
        let decide = |(index, (point, row)): (usize, (&PackedPosition, &PackedProjection))| {
            let w = row.0[3];
            let inside = geometry.inside(Vec3::new(point.0[0], point.0[1], point.0[2]), rule)
                && (rule != SignRule::NonZero || w != 0.0);
            let signed = if inside { -w.abs() } else { w.abs() };
            (signed.to_bits() != w.to_bits()).then_some((index, signed))
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let fixes: Vec<(usize, f32)> = {
            use rayon::prelude::*;
            points
                .par_iter()
                .zip(rows.par_iter())
                .enumerate()
                .filter_map(decide)
                .collect()
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let fixes: Vec<(usize, f32)> = points
            .iter()
            .zip(rows.iter())
            .enumerate()
            .filter_map(decide)
            .collect();
        drop(mapped);
        self.write_signed_w(&fixes)?;
        Ok(fixes)
    }

    /// Writes each fixed row's signed `w` into the resident rows, ordered
    /// before every later submission. A few fixes are queued writes; more
    /// go up in one buffer and one scatter dispatch, since every queued
    /// write stages its own buffer.
    fn write_signed_w(&self, fixes: &[(usize, f32)]) -> GpuMeshAssetResult<()> {
        let device = &self.query.device;
        let queue = device.raw_queue();
        if fixes.len() <= SIGN_FIX_QUEUED_WRITES {
            for &(index, w) in fixes {
                let offset = bytes::<PackedProjection>(index)?
                    .checked_add(12)
                    .ok_or(GpuMeshAssetError::IndexCapacity)?;
                queue.write_buffer(&self.output, offset, &w.to_le_bytes());
            }
            return Ok(());
        }
        let words: Vec<u32> = fixes
            .iter()
            .flat_map(|&(index, w)| [index as u32, w.to_bits()])
            .collect();
        let fix_buffer = device
            .raw_device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BoolCompute exact sign fixes"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let pipeline = device.sign_fix_pipeline();
        let bind_group = device
            .raw_device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute exact sign fixes"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: fix_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.output.as_entire_binding(),
                    },
                ],
            });
        let mut encoder =
            device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute exact sign fixes"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute exact sign fixes"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((fixes.len() as u32).div_ceil(64), 1, 1);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }
}

/// Squared-distance packing state of a closest-point batch.
struct DistancePack {
    packed: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
}

/// Signed distances from signed-batch projections (`distance_squared`
/// negated for inside points).
pub fn signed_distances(projections: &[ClosestProjection]) -> Vec<f32> {
    projections
        .iter()
        .map(|p| {
            let distance = p.distance_squared.abs().sqrt();
            if p.distance_squared.is_sign_negative() {
                -distance
            } else {
                distance
            }
        })
        .collect()
}

/// A GPU mesh query over changing positions with fixed topology, for
/// deforming meshes. Each update writes new positions and refits the query
/// BVH on the GPU, one dispatch per tree depth, deepest first; it never
/// rebuilds the hierarchy, so a strongly deformed mesh keeps exact results
/// with looser bounds. Batches prepared from [`Self::query`] see every
/// update submitted before them (queue order); none is waited for here.
pub struct GpuRefittableMeshQuery {
    query: GpuPreparedMeshQuery,
    _level_nodes: wgpu::Buffer,
    _params: wgpu::Buffer,
    params_stride: u32,
    /// Refit steps, deepest first: the workgroups of a single level, or
    /// `None` for a run of small levels in one workgroup.
    steps: Vec<Option<(u32, u32)>>,
    bind_group: wgpu::BindGroup,
    /// Tightly packed xyz upload target, expanded on the GPU.
    packed: wgpu::Buffer,
    expand_bind_group: wgpu::BindGroup,
    expand_dispatch: (u32, u32),
}

/// Positions per parallel validation and packing task of a refit upload.
const REFIT_CHUNK: usize = 16_384;


/// Levels of at most this many nodes are refitted by one workgroup in a run.
const REFIT_RUN_NODES: usize = 512;

/// `MAX_RUN_LEVELS` of `gpu_mesh_refit.wgsl`.
const REFIT_MAX_RUN_LEVELS: usize = 64;

impl GpuRefittableMeshQuery {
    /// The query to prepare closest-point, signed-distance and ray batches on.
    pub fn query(&self) -> &GpuPreparedMeshQuery {
        &self.query
    }

    /// Source-order vec4<f32> positions (w unused) the query reads.
    pub fn positions_buffer(&self) -> &wgpu::Buffer {
        &self.query.inner.positions
    }

    /// The GPU-to-CPU emit of [`Self::positions_buffer`]: the source-order
    /// positions the query currently refits against (for example after
    /// [`Self::update_positions_from_buffer`]), after every submitted update.
    pub async fn download_positions(&self) -> GpuMeshAssetResult<Vec<[f32; 3]>> {
        let inner = &self.query.inner;
        let device = &inner.device;
        device.check_device()?;
        let size = bytes::<PackedPosition>(inner.vertex_count)?;
        let readback = device.raw_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute refit position readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .raw_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute refit position readback"),
            });
        encoder.copy_buffer_to_buffer(&inner.positions, 0, &readback, 0, size);
        let submission = device.raw_queue().submit([encoder.finish()]);
        let _unmap = mapping_progress::MappingUnmapGuard::new(&readback);
        let slice = readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(device, Some(submission), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let packed: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        Ok(packed.iter().map(|p| [p[0], p[1], p[2]]).collect())
    }

    /// Uploads every position and refits; validated like the preparation.
    /// Validation runs in parallel; the GPU expands xyz to its vec4 layout.
    pub fn update_positions(&mut self, positions: &[[f32; 3]]) -> GpuMeshAssetResult<()> {
        let inner = &self.query.inner;
        inner.device.check_device()?;
        if positions.len() != inner.vertex_count {
            return Err(GpuMeshAssetError::Execution(format!(
                "refit needs {} positions, got {}",
                inner.vertex_count,
                positions.len()
            )));
        }
        let invalid = |chunk: &[[f32; 3]]| {
            chunk.iter().flatten().fold(false, |bad, v| {
                bad | !(v.is_finite() && v.abs() <= MAX_GPU_QUERY_COORDINATE)
            })
        };
        // The same pass also finds the largest |coordinate| (for the length
        // unit); NaN never wins `f32::max`, and invalid input is rejected.
        let scan = |chunk: &[[f32; 3]]| {
            chunk
                .iter()
                .flatten()
                .fold((false, 0.0_f32), |(bad, largest), v| {
                    (
                        bad | !(v.is_finite() && v.abs() <= MAX_GPU_QUERY_COORDINATE),
                        largest.max(v.abs()),
                    )
                })
        };
        let merge = |a: (bool, f32), b: (bool, f32)| (a.0 | b.0, a.1.max(b.1));
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let (any_invalid, largest) = if positions.len() <= REFIT_CHUNK {
            // One chunk: handing it to the thread pool costs more than it.
            scan(positions)
        } else {
            use rayon::prelude::*;
            positions
                .par_chunks(REFIT_CHUNK)
                .map(scan)
                .reduce(|| (false, 0.0), merge)
        };
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let (any_invalid, largest) = positions
            .chunks(REFIT_CHUNK)
            .map(scan)
            .fold((false, 0.0), merge);
        if any_invalid {
            let index = positions
                .iter()
                .position(|p| invalid(std::slice::from_ref(p)))
                .unwrap_or(0);
            return Err(GpuMeshAssetError::InvalidQueryPoint { index });
        }
        // The CPU's length unit of these positions: from all of them when
        // every vertex is a triangle corner, else from the corners only.
        let mesh = &inner.mesh;
        let all_referenced = *inner.all_vertices_referenced.get_or_init(|| {
            let mut referenced = vec![false; mesh.vertex_count()];
            for &vertex in mesh.triangles().iter().flatten() {
                referenced[vertex as usize] = true;
            }
            referenced.into_iter().all(|corner| corner)
        });
        let largest = if all_referenced {
            largest
        } else {
            mesh.triangles()
                .iter()
                .flatten()
                .flat_map(|&vertex| positions[vertex as usize])
                .fold(0.0_f32, |largest, value| largest.max(value.abs()))
        };
        inner.length_unit.store(
            crate::registration::length_unit_for(f64::from(largest)).to_bits(),
            std::sync::atomic::Ordering::Relaxed,
        );
        // The caller's xyz go up unchanged (12 bytes per vertex): the upload
        // heap's write bandwidth, not CPU work, bounds large updates.
        inner
            .device
            .raw_queue()
            .write_buffer(&self.packed, 0, bytemuck::cast_slice(positions));
        let encoder =
            inner
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU query refit"),
                });
        self.submit_refit(encoder, true);
        Ok(())
    }

    /// Copies source-order vec4<f32> positions from a GPU buffer (for
    /// example a GPU smoothing output) and refits, without a CPU round trip.
    /// The values are not validated; they must be finite and within the
    /// preparation's coordinate bound.
    pub fn update_positions_from_buffer(
        &mut self,
        source: &wgpu::Buffer,
    ) -> GpuMeshAssetResult<()> {
        let inner = &self.query.inner;
        inner.device.check_device()?;
        let size = bytes::<PackedPosition>(inner.vertex_count)?;
        if source.size() < size {
            return Err(GpuMeshAssetError::Execution(
                "refit source buffer is smaller than the positions".into(),
            ));
        }
        let mut encoder =
            inner
                .device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU query refit"),
                });
        encoder.copy_buffer_to_buffer(source, 0, &inner.positions, 0, size);
        // The positions stay on the GPU: point-to-plane ICP falls back to
        // the unit length unit (its solve before the scale audit).
        inner
            .length_unit
            .store(1.0_f64.to_bits(), std::sync::atomic::Ordering::Relaxed);
        self.submit_refit(encoder, false);
        Ok(())
    }

    /// The tightly packed xyz upload target (`12 * vertex_count` bytes,
    /// `COPY_DST`) that [`Self::submit_packed_refit`] expands.
    #[allow(dead_code)]
    pub(crate) fn packed_upload_buffer(&self) -> &wgpu::Buffer {
        &self.packed
    }

    /// Submits `encoder`, which must write every position into
    /// [`Self::packed_upload_buffer`] (validated like
    /// [`Self::update_positions`]: finite and within the coordinate bound),
    /// then the expansion and the refit, as one submission.
    #[allow(dead_code)]
    pub(crate) fn submit_packed_refit(
        &self,
        encoder: wgpu::CommandEncoder,
    ) -> wgpu::SubmissionIndex {
        self.submit_refit(encoder, true)
    }

    /// `expand`: first expand the xyz upload into the vec4 positions.
    fn submit_refit(
        &self,
        mut encoder: wgpu::CommandEncoder,
        expand: bool,
    ) -> wgpu::SubmissionIndex {
        let inner = &self.query.inner;
        *inner
            .host_geometry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU query refit levels"),
                timestamp_writes: None,
            });
            if expand {
                pass.set_pipeline(inner.device.expand_pipeline());
                pass.set_bind_group(0, &self.expand_bind_group, &[]);
                let (x, y) = self.expand_dispatch;
                pass.dispatch_workgroups(x, y, 1);
            }
            let (_, level_pipeline, run_pipeline) = inner.device.refit_pipeline();
            for (step, dispatch) in self.steps.iter().enumerate() {
                pass.set_bind_group(0, &self.bind_group, &[step as u32 * self.params_stride]);
                match *dispatch {
                    Some((x, y)) => {
                        pass.set_pipeline(level_pipeline);
                        pass.dispatch_workgroups(x, y, 1);
                    }
                    None => {
                        pass.set_pipeline(run_pipeline);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
            }
        }
        inner.device.raw_queue().submit([encoder.finish()])
    }
}

/// Largest `k` of [`GpuPreparedPointCloudQuery::prepare_knn`] (32 lanes'
/// lists of `k` entries fill 8 KiB of workgroup memory).
pub const GPU_KNN_MAX_K: usize = 32;

/// From this many queries a kNN batch uses one thread per query.
const GPU_KNN_THROUGHPUT_QUERIES: usize = 1 << 13;
/// Smaller kNN batches (k < 8) on clouds of at least this many points use
/// the cooperative pass (Medium, 15k points, k = 1: 0.116 vs 0.150 ms; k =
/// 4: 0.146 vs 0.171 ms); Small (482 points) keeps the lane kernel (10
/// batches, k = 1: 0.43 vs 0.52 ms).
const GPU_KNN_COOP_POINTS: usize = 1 << 12;
/// Throughput batches with k >= 16 below this many queries use `knn_select`.
const GPU_KNN_SELECT_THROUGHPUT_QUERIES: usize = 1 << 16;

impl GpuPreparedPointCloudQuery {
    /// Uploads a query batch for the `k` (1..=32) nearest samples per query,
    /// sorted by (squared distance, index) as `PointCloud::knn`; distances
    /// are f32 here and f64 on the CPU, so neighbors within f32 rounding of
    /// each other may swap. The resident output holds `k` (index, distance
    /// bits) pairs per query in caller order, padded with `u32::MAX` when the
    /// cloud has fewer than `k` samples.
    pub fn prepare_knn(
        &self,
        points: &[Vec3],
        k: usize,
    ) -> GpuMeshAssetResult<GpuPreparedPointCloudKnnBatch> {
        let device = &self.inner.device;
        device.check_device()?;
        if points.is_empty() {
            return Err(GpuMeshAssetError::EmptyQueryBatch);
        }
        if k == 0 || k > GPU_KNN_MAX_K {
            return Err(GpuMeshAssetError::Execution(format!(
                "GPU kNN supports k in 1..={GPU_KNN_MAX_K}, got {k}"
            )));
        }
        if let Some(index) = points.iter().position(|point| {
            !point.is_finite() || point.abs().max_element() > MAX_GPU_QUERY_COORDINATE
        }) {
            return Err(GpuMeshAssetError::InvalidQueryPoint { index });
        }
        let limits = device.raw_limits();
        let rows = points
            .len()
            .checked_mul(k)
            .ok_or(GpuMeshAssetError::IndexCapacity)?;
        validate_gpu_pointcloud_query_resource_limits(limits, 0, 0, rows)?;
        // Batches of at least GPU_KNN_THROUGHPUT_QUERIES queries (whole-cloud
        // searches such as normal estimation) already fill the GPU: one
        // thread per query is the most efficient (Huge self-kNN k=8: 2.6 ms
        // vs 3.6 ms with 8 lanes and 6.5 ms cooperative; Medium, 15k queries:
        // 0.28 vs 0.45 ms). Smaller batches are
        // latency bound and split a query over 8 lanes or the cooperative
        // kernel. `CRATER_KNN_LANE_BITS` (0..=5) and
        // `CRATER_KNN_COOP` (0/1) override the choice for screens
        // (`screen` feature).
        let throughput = points.len() >= GPU_KNN_THROUGHPUT_QUERIES;
        let lane_bits = crate::screen_env::var("CRATER_KNN_LANE_BITS")
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&b| b <= 5)
            .unwrap_or(if throughput { 0 } else { 3 });
        let lanes = 1usize << lane_bits;
        let dispatch = dispatch_dimensions_for_workgroup(
            limits,
            points
                .len()
                .checked_mul(lanes)
                .ok_or(GpuMeshAssetError::IndexCapacity)?,
            32,
        )?;
        let packed_points = morton_ordered_queries(points, "kNN query point packing")?;
        let raw = device.raw_device();
        let point_buffer = create_init_buffer(
            raw,
            "BoolCompute prepared kNN query points",
            bytemuck::cast_slice(&packed_points),
            wgpu::BufferUsages::STORAGE,
        );
        let output_size = bytes::<PackedPointProjection>(rows)?;
        let buffer = |label, size, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = buffer(
            "BoolCompute resident kNN neighbors",
            output_size,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let readback = buffer(
            "BoolCompute kNN readback",
            output_size,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let completion = buffer(
            "BoolCompute kNN completion readback",
            4,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU kNN shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_pointcloud_knn.wgsl")
                    .replace("KNN_K", &format!("{k}u"))
                    .into(),
            ),
        });
        let pipeline = |entry_point, fallback: bool| {
            let constants = [
                ("LANE_BITS", f64::from(lane_bits)),
                ("FALLBACK_ONLY", if fallback { 1.0 } else { 0.0 }),
            ];
            raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU kNN pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    // The cooperative entry point declares no lane constants.
                    constants: if entry_point == "knn" {
                        &constants
                    } else {
                        &[]
                    },
                    ..Default::default()
                },
                cache: None,
            })
        };
        let bind = |pipeline: &wgpu::ComputePipeline| {
            raw.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("BoolCompute kNN bind group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.inner.ordered_points.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.inner.nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: point_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output.as_entire_binding(),
                    },
                ],
            })
        };
        // Large clouds: the cooperative pass (16 threads share one query's
        // frontier) shortens the longest searches, which set a batch's
        // latency; flagged queries re-run in the lane kernel. Small clouds
        // keep the lane kernel alone.
        // From 8 neighbors the per-thread lists of `knn_coop` and the lane
        // kernel dominate: `knn_select` keeps one candidate buffer per query
        // instead (Giant k=32: 0.72 vs 3.77 ms; Medium k=8: 0.18 vs 0.24 ms).
        // `CRATER_KNN_SELECT` (0/1, `screen` feature) overrides the
        // choice for screens.
        let mut passes = Vec::new();
        let select = match crate::screen_env::var("CRATER_KNN_SELECT").as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => k >= 8,
        };
        // Throughput batches of medium size with many neighbors (normal
        // estimation) also gain from `knn_select`: Medium normals k = 16
        // (17 neighbors, 15k queries) 0.48 vs 0.69 ms; with 9 neighbors (0.43
        // vs 0.27 ms) or 261k queries (Huge, 6.5 vs 5.0 ms) one thread per
        // query stays ahead.
        let select_throughput =
            throughput && k >= 16 && points.len() < GPU_KNN_SELECT_THROUGHPUT_QUERIES;
        let coop_override = crate::screen_env::var("CRATER_KNN_COOP");
        let cooperative = match coop_override.as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => {
                (select && select_throughput)
                    || (!throughput
                        && (self.inner.point_count >= GPU_KNN_COOP_POINTS || k > 8 || select))
            }
        };
        if cooperative {
            let coop = pipeline(if select { "knn_select" } else { "knn_coop" }, false);
            let coop_bind = bind(&coop);
            passes.push((
                coop,
                coop_bind,
                dispatch_dimensions_for_workgroup(limits, points.len(), 1)?,
            ));
            let fallback = pipeline("knn", true);
            let fallback_bind = bind(&fallback);
            passes.push((fallback, fallback_bind, dispatch));
        } else {
            let lane = pipeline("knn", false);
            let lane_bind = bind(&lane);
            passes.push((lane, lane_bind, dispatch));
        }
        Ok(GpuPreparedPointCloudKnnBatch {
            query: self.inner.clone(),
            output,
            readback,
            completion,
            passes,
            query_count: points.len(),
            k,
            _points: point_buffer,
            upload_scratch: Vec::new(),
        })
    }
}

/// Reusable kNN query batch and resident neighbor rows.
pub struct GpuPreparedPointCloudKnnBatch {
    query: QueryShared<PreparedPointCloudQueryInner>,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    completion: wgpu::Buffer,
    /// (pipeline, bindings, workgroups) in dispatch order.
    passes: Vec<(wgpu::ComputePipeline, wgpu::BindGroup, (u32, u32))>,
    query_count: usize,
    k: usize,
    _points: wgpu::Buffer,
    upload_scratch: Vec<PackedPointProjection>,
}

impl GpuPreparedPointCloudKnnBatch {
    /// Group hook: no exact-sign records.
    fn reset_uncertain(&mut self) {}

    /// Group hook: no exact-sign records.
    fn encode_uncertain_prefix(&self, _encoder: &mut wgpu::CommandEncoder) {}

    /// Group hook: no exact-sign records.
    fn map_pending_prefix(&self) -> Option<PendingPrefix<'_>> {
        None
    }

    /// Group hook: no exact-sign records.
    async fn finish_uncertain(&mut self, _prefix: Vec<u32>) -> GpuMeshAssetResult<Vec<(usize, f32)>> {
        Ok(Vec::new())
    }

    /// Group hook: no exact-sign records.
    async fn resolve_group_uncertain(_batches: &mut [&mut Self]) -> GpuMeshAssetResult<()> {
        Ok(())
    }

    pub fn k(&self) -> usize {
        self.k
    }

    fn encode_group(&self, pass: &mut wgpu::ComputePass<'_>, phase: u32) {
        if let Some((pipeline, bind_group, (x, y))) = self.passes.get(phase as usize) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(*x, *y, 1);
        }
    }

    fn readback_bytes(&self) -> GpuMeshAssetResult<u64> {
        Ok(self.output.size())
    }

    /// Every query's `k` entries in one flat array (padding kept).
    fn decode_rows(&self, mapped: &[u8]) -> GpuMeshAssetResult<GpuKnnRows> {
        let packed: &[PackedPointProjection] = bytemuck::cast_slice(mapped);
        let mut rows = Vec::new();
        rows.try_reserve_exact(packed.len())
            .map_err(|_| GpuMeshAssetError::Allocation {
                resource: "CPU-visible kNN rows",
            })?;
        rows.extend(packed.iter().map(|p| PointProjection {
            index: p.0[0],
            distance_squared: f32::from_bits(p.0[1]),
        }));
        Ok(GpuKnnRows { k: self.k, rows })
    }

    /// Neighbor rows per query (padding dropped).
    fn decode_readback(&self, mapped: &[u8]) -> GpuMeshAssetResult<Vec<Vec<PointProjection>>> {
        let packed: &[PackedPointProjection] = bytemuck::cast_slice(mapped);
        Ok(packed
            .chunks_exact(self.k)
            .map(|row| {
                row.iter()
                    .filter(|p| p.0[0] != u32::MAX)
                    .map(|p| PointProjection {
                        index: p.0[0],
                        distance_squared: f32::from_bits(p.0[1]),
                    })
                    .collect()
            })
            .collect())
    }

    /// Runs every query into the resident rows; a 4-byte fence is copied.
    pub fn knn_resident(&mut self) -> GpuMeshAssetResult<GpuResidentPointCloudKnn<'_>> {
        self.query.device.check_device()?;
        let mut encoder = self
            .query
            .device
            .raw_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BoolCompute GPU kNN"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU kNN"),
                timestamp_writes: None,
            });
            for (pipeline, bind_group, (x, y)) in &self.passes {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(*x, *y, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentPointCloudKnn {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }

    /// Uploads CPU neighbor lists (each at most `k`, padded) into the same
    /// resident rows, for a same-destination A/B.
    pub fn upload_cpu_knn_resident(
        &mut self,
        neighbors: &[Vec<PointProjection>],
    ) -> GpuMeshAssetResult<GpuResidentPointCloudKnn<'_>> {
        self.query.device.check_device()?;
        if neighbors.len() != self.query_count || neighbors.iter().any(|row| row.len() > self.k) {
            return Err(GpuMeshAssetError::Execution(
                "kNN upload does not match the batch".into(),
            ));
        }
        self.upload_scratch.clear();
        for row in neighbors {
            self.upload_scratch.extend(
                row.iter()
                    .map(|n| PackedPointProjection([n.index, n.distance_squared.to_bits()])),
            );
            self.upload_scratch.extend(std::iter::repeat_n(
                PackedPointProjection([u32::MAX, f32::INFINITY.to_bits()]),
                self.k - row.len(),
            ));
        }
        self.query.device.raw_queue().write_buffer(
            &self.output,
            0,
            bytemuck::cast_slice(&self.upload_scratch),
        );
        let mut encoder = self
            .query
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.completion, 0, 4);
        let submission = self.query.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentPointCloudKnn {
            batch: self,
            submission: Some(submission),
            completed: false,
        })
    }
}

/// Resident kNN rows ([`Self::buffer`]) once complete.
pub struct GpuResidentPointCloudKnn<'a> {
    batch: &'a mut GpuPreparedPointCloudKnnBatch,
    submission: Option<wgpu::SubmissionIndex>,
    completed: bool,
}

impl GpuResidentPointCloudKnn<'_> {
    /// `k` (index, f32 distance bits) pairs per query, caller order.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.output
    }

    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        mapping_progress::wait_mapped_completion(
            &self.batch.query.device,
            &self.batch.completion,
            &mut self.submission,
            &mut self.completed,
        )
        .await
    }

    /// Neighbor rows per query (padding dropped).
    pub async fn download(self) -> GpuMeshAssetResult<Vec<Vec<PointProjection>>> {
        self.download_mapped(|batch, mapped| batch.decode_readback(mapped)).await
    }

    /// The flat GPU-to-CPU emit: every query's `k` rows in one allocation
    /// (cheaper to materialize than one vector per query).
    pub async fn download_rows(self) -> GpuMeshAssetResult<GpuKnnRows> {
        self.download_mapped(|batch, mapped| batch.decode_rows(mapped)).await
    }

    async fn download_mapped<T>(
        self,
        decode: impl Fn(&GpuPreparedPointCloudKnnBatch, &[u8]) -> GpuMeshAssetResult<T>,
    ) -> GpuMeshAssetResult<T> {
        let batch = self.batch;
        batch.query.device.check_device()?;
        let size = batch.output.size();
        let mut encoder = batch
            .query
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&batch.output, 0, &batch.readback, 0, size);
        let submission = batch.query.device.raw_queue().submit([encoder.finish()]);
        let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.readback);
        let slice = batch.readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&batch.query.device, Some(submission), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        decode(batch, &mapped)
    }
}

impl GpuResidentPointCloudKnnGroup<'_> {
    /// Every member's rows as [`GpuKnnRows`] (one readback round trip, one
    /// allocation per member).
    pub async fn download_all_rows(self) -> GpuMeshAssetResult<Vec<GpuKnnRows>> {
        self.download_all_mapped(|batch, mapped| batch.decode_rows(mapped))
            .await
    }
}

/// Host kNN rows of one batch: `k` (index, squared distance) entries per
/// query in caller order, sorted as `PointCloud::knn`. A cloud with fewer
/// than `k` samples pads each row with `index == u32::MAX` (dropped by
/// [`Self::row`]).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuKnnRows {
    k: usize,
    rows: Vec<PointProjection>,
}

impl GpuKnnRows {
    pub fn k(&self) -> usize {
        self.k
    }

    /// Number of queries.
    pub fn len(&self) -> usize {
        self.rows.len() / self.k
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The neighbors of query `query` (padding dropped).
    pub fn row(&self, query: usize) -> &[PointProjection] {
        let row = &self.rows[query * self.k..(query + 1) * self.k];
        let valid = row.iter().take_while(|p| p.index != u32::MAX).count();
        &row[..valid]
    }

    /// Every query's `k` entries, padding included.
    pub fn as_slice(&self) -> &[PointProjection] {
        &self.rows
    }
}

resident_query_group!(
    GpuPreparedPointCloudKnnBatch,
    encode_group,
    knn_resident_group,
    GpuResidentPointCloudKnnGroup,
    GpuResidentPointCloudKnn,
    Vec<Vec<PointProjection>>,
    "kNN"
);

impl GpuPreparedPointCloudQuery {
    /// Prepares radius-outlier neighbor counts of the cloud's own samples:
    /// per source index, the samples within the radius other than itself
    /// (`PreparedPointCloudFilters::classify_radius_outliers`). The cloud's
    /// resident tree is the query set, so a call uploads only the radius.
    pub fn prepare_radius_counts(&self) -> GpuMeshAssetResult<GpuPreparedRadiusCounts> {
        let device = &self.inner.device;
        device.check_device()?;
        let count = self.inner.point_count;
        let limits = device.raw_limits();
        let dispatch = dispatch_dimensions_for_workgroup(limits, count, 64)?;
        let raw = device.raw_device();
        let size = bytes::<u32>(count)?;
        let buffer = |label, size, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let counts = buffer(
            "BoolCompute resident radius neighbor counts",
            size,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let readback = buffer(
            "BoolCompute radius count readback",
            size,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let completion = buffer(
            "BoolCompute radius count completion",
            4,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let params = buffer(
            "BoolCompute radius parameters",
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let stats = buffer(
            "BoolCompute radius recheck counters",
            8,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let stats_readback = buffer(
            "BoolCompute radius recheck counter readback",
            8,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU radius count shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_softf64.wgsl"),
                    include_str!("shaders/gpu_pointcloud_radius.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU radius count pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("radius_counts"),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries = [
            &self.inner.ordered_points,
            &self.inner.nodes,
            &counts,
            &params,
            &stats,
        ];
        let entries: Vec<_> = entries
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute radius count bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(GpuPreparedRadiusCounts {
            device: device.clone(),
            counts,
            readback,
            completion,
            params,
            stats,
            stats_readback,
            pipeline,
            bind_group,
            dispatch,
            point_count: count,
        })
    }
}

/// Largest f32 at most `value` (`-inf` below the f32 range).
pub(crate) fn f32_at_most(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) <= value {
        rounded
    } else {
        rounded.next_down()
    }
}

/// Smallest f32 at least `value` (`inf` above the f32 range).
pub(crate) fn f32_at_least(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) >= value {
        rounded
    } else {
        rounded.next_up()
    }
}

/// Radius-count uniform: the f32 screen thresholds `t_in` / `t_out` around
/// the CPU's binary64 `radius * radius`, the radius-0 bit-compare flag and
/// the binary64 bits. The shader's f32 squared distance (point or box) is
/// within 2^-20 relative plus 2^-120 absolute of the exact one, and the
/// CPU's binary64 one within 2^-50 relative, so the 2^-19 relative widening
/// and the 2^-120 absolute term certify both sides.
fn radius_count_params(radius: f64) -> [u32; 8] {
    let radius_squared = radius * radius;
    let relative = 2.0_f64.powi(-19);
    let absolute = 2.0_f64.powi(-120);
    let t_in = f32_at_most(radius_squared * (1.0 - relative) - absolute);
    let t_out = f32_at_least(radius_squared * (1.0 + relative) + absolute);
    let bits = radius_squared.to_bits();
    [
        t_in.to_bits(),
        t_out.to_bits(),
        u32::from(radius == 0.0),
        0,
        (bits >> 32) as u32,
        bits as u32,
        0,
        0,
    ]
}

/// Reusable radius-count output for one prepared cloud.
pub struct GpuPreparedRadiusCounts {
    device: GpuMeshDevice,
    counts: wgpu::Buffer,
    readback: wgpu::Buffer,
    completion: wgpu::Buffer,
    params: wgpu::Buffer,
    stats: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
    point_count: usize,
}

impl GpuPreparedRadiusCounts {
    /// Counts every sample's other samples within `radius` (finite, >= 0)
    /// into the resident buffer, in one submission. The counts equal the
    /// CPU's `classify_radius_outliers` counts bit for bit (see
    /// `gpu_pointcloud_radius.wgsl`).
    pub fn count_resident(
        &mut self,
        radius: f64,
    ) -> GpuMeshAssetResult<GpuResidentRadiusCounts<'_>> {
        self.count(radius, false)
    }

    /// [`Self::count_resident`] for an emit with
    /// [`GpuResidentRadiusCounts::download`]: the same submission also
    /// copies the counts into the readback, so the emit is one map with no
    /// further GPU round trip.
    pub fn count_emit(&mut self, radius: f64) -> GpuMeshAssetResult<GpuResidentRadiusCounts<'_>> {
        self.count(radius, true)
    }

    fn count(
        &mut self,
        radius: f64,
        emit: bool,
    ) -> GpuMeshAssetResult<GpuResidentRadiusCounts<'_>> {
        self.device.check_device()?;
        if !radius.is_finite() || radius < 0.0 {
            return Err(GpuMeshAssetError::Execution(
                "radius must be finite and non-negative".into(),
            ));
        }
        self.device.raw_queue().write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&radius_count_params(radius)),
        );
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU radius counts"),
                });
        encoder.clear_buffer(&self.stats, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU radius counts"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.completion, 0, 4);
        if emit {
            let size = self.counts.size();
            encoder.copy_buffer_to_buffer(&self.counts, 0, &self.readback, 0, size);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentRadiusCounts {
            batch: self,
            emitted: emit.then(|| submission.clone()),
            submission: Some(submission),
            completed: false,
        })
    }

    /// Uploads CPU counts into the same resident buffer, for an A/B.
    pub fn upload_cpu_counts_resident(
        &mut self,
        counts: &[u32],
    ) -> GpuMeshAssetResult<GpuResidentRadiusCounts<'_>> {
        self.device.check_device()?;
        if counts.len() != self.point_count {
            return Err(GpuMeshAssetError::Execution(
                "radius count upload does not match the cloud".into(),
            ));
        }
        self.device
            .raw_queue()
            .write_buffer(&self.counts, 0, bytemuck::cast_slice(counts));
        let mut encoder = self
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.completion, 0, 4);
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentRadiusCounts {
            batch: self,
            submission: Some(submission),
            completed: false,
            emitted: None,
        })
    }
}

/// Resident counts ([`Self::buffer`], u32 per source index) once complete.
pub struct GpuResidentRadiusCounts<'a> {
    batch: &'a mut GpuPreparedRadiusCounts,
    submission: Option<wgpu::SubmissionIndex>,
    completed: bool,
    /// The run's own submission (`count_emit`), which also copied the
    /// counts into the readback.
    emitted: Option<wgpu::SubmissionIndex>,
}

impl GpuResidentRadiusCounts<'_> {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.counts
    }

    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        mapping_progress::wait_mapped_completion(
            &self.batch.device,
            &self.batch.completion,
            &mut self.submission,
            &mut self.completed,
        )
        .await
    }

    /// Pairs recomputed in binary64 and samples with at least one, for
    /// this call (a separate readback; screens report the recheck rate).
    pub async fn recheck_stats(&mut self) -> GpuMeshAssetResult<[u32; 2]> {
        let batch = &mut *self.batch;
        batch.device.check_device()?;
        let mut encoder = batch
            .device
            .raw_device()
            .create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&batch.stats, 0, &batch.stats_readback, 0, 8);
        let submission = batch.device.raw_queue().submit([encoder.finish()]);
        let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.stats_readback);
        let slice = batch.stats_readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&batch.device, Some(submission), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        Ok([words[0], words[1]])
    }

    /// The counts in host memory: one map of the readback after a
    /// `count_emit` run, otherwise a copy and a map.
    pub async fn download(self) -> GpuMeshAssetResult<Vec<u32>> {
        let batch = self.batch;
        batch.device.check_device()?;
        let submission = match self.emitted {
            Some(submission) => submission,
            None => {
                let size = batch.counts.size();
                let mut encoder = batch
                    .device
                    .raw_device()
                    .create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&batch.counts, 0, &batch.readback, 0, size);
                batch.device.raw_queue().submit([encoder.finish()])
            }
        };
        let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.readback);
        let slice = batch.readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&batch.device, Some(submission), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

impl GpuPreparedPointCloudQuery {
    /// Prepares conservative radius candidate rows of the cloud's own samples
    /// ([`GpuPreparedRadiusNeighbors::candidates`]).
    pub fn prepare_radius_neighbors(&self) -> GpuMeshAssetResult<GpuPreparedRadiusNeighbors> {
        let device = &self.inner.device;
        device.check_device()?;
        let count = self.inner.point_count;
        let limits = device.raw_limits();
        let dispatch = dispatch_dimensions_for_workgroup(limits, count, 64)?;
        let raw = device.raw_device();
        let storage = wgpu::BufferUsages::STORAGE;
        let buffer = |label, size: u64, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage,
                mapped_at_creation: false,
            })
        };
        let counts = buffer(
            "BoolCompute radius candidate counts",
            bytes::<u32>(count)?,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let counts_readback = buffer(
            "BoolCompute radius candidate count readback",
            bytes::<u32>(count)?,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let offsets = buffer(
            "BoolCompute radius candidate offsets",
            bytes::<u32>(count + 1)?,
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let pack_offsets = buffer(
            "BoolCompute radius packed-row offsets",
            bytes::<u32>(count + 1)?,
            storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let pack_offsets_readback = buffer(
            "BoolCompute radius packed-row offset readback",
            bytes::<u32>(count + 1)?,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let params = buffer(
            "BoolCompute radius candidate parameters",
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let pair_bytes = RADIUS_PAIR_CAPACITY as u64 * 8;
        let pairs = buffer(
            "BoolCompute radius uncertain pairs",
            pair_bytes,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let pair_count = buffer(
            "BoolCompute radius uncertain pair count",
            4,
            storage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        // The pair count at 0, the pairs from byte 8.
        let pairs_readback = buffer(
            "BoolCompute radius uncertain pair readback",
            8 + pair_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let rejects = buffer(
            "BoolCompute radius rejected pairs",
            pair_bytes,
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let long_rows = buffer(
            "BoolCompute radius long-row list",
            bytes::<u32>(count + 2)?,
            storage | wgpu::BufferUsages::COPY_DST,
        );
        // The largest power of two of keys (with radius_list_long's scan
        // storage) that fits the device's workgroup storage.
        let mut long_capacity = RADIUS_SORT_CAPACITY;
        while long_capacity < RADIUS_LONG_CAPACITY_MAX
            && 8 * long_capacity + RADIUS_LONG_SCAN_BYTES
                <= limits.max_compute_workgroup_storage_size as usize
        {
            long_capacity *= 2;
        }
        let blocks = count.div_ceil(RADIUS_SCAN_BLOCK);
        let block_sums = buffer(
            "BoolCompute radius row-offset block sums",
            bytes::<[u32; 2]>(blocks)?,
            storage,
        );
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU radius candidate shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_pointcloud_radius_lists.wgsl").into(),
            ),
        });
        // The block-total scan runs in one workgroup, SCAN_BLOCK totals per
        // chunk.
        let scan_chunks = blocks.div_ceil(RADIUS_SCAN_BLOCK).max(1) as f64;
        let pipeline = |entry, constants: &[(&str, f64)]| {
            raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("BoolCompute GPU radius candidate pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let count_pipeline = pipeline("radius_list_counts", &[]);
        let fill_pipeline = pipeline("radius_list_fill", &[]);
        let short_fill_pipeline =
            pipeline("radius_list_fill", &[("FILL_LONG_LIMIT", long_capacity as f64)]);
        let fill_long_pipeline = pipeline("radius_list_fill_long", &[]);
        let sort_pipeline = pipeline("radius_list_sort", &[]);
        let measure_pipeline = pipeline("radius_list_sort", &[("MEASURE", 1.0)]);
        let long = ("LONG_CAPACITY", long_capacity as f64);
        let compact_pipeline = pipeline("radius_list_compact", &[long]);
        let long_pipeline = pipeline("radius_list_long", &[long, ("LONG_CLASS", 1.0)]);
        let short_long_capacity = long_capacity.min(RADIUS_LONG_SHORT_CAPACITY);
        let short_long_pipeline = pipeline(
            "radius_list_long",
            &[("LONG_CAPACITY", short_long_capacity as f64), ("LONG_CLASS", 0.0)],
        );
        let scan_local_pipeline = pipeline("radius_scan_local", &[]);
        let scan_blocks_pipeline = pipeline("radius_scan_blocks", &[("SCAN_CHUNKS", scan_chunks)]);
        let scan_add_pipeline = pipeline("radius_scan_add", &[]);
        let words = ("SCAN_WORDS", 1.0);
        let word_scan_pipelines = [
            pipeline("radius_scan_local", &[words]),
            pipeline("radius_scan_blocks", &[("SCAN_CHUNKS", scan_chunks), words]),
            pipeline("radius_scan_add", &[words]),
        ];
        let scan_groups = |pipelines: [&wgpu::ComputePipeline; 3]| {
            [
                bind_numbered(
                    raw,
                    pipelines[0],
                    &[
                        (2, &params),
                        (3, &offsets),
                        (7, &rejects),
                        (9, &pack_offsets),
                        (10, &counts),
                        (11, &block_sums),
                    ],
                ),
                bind_numbered(
                    raw,
                    pipelines[1],
                    &[(3, &offsets), (9, &pack_offsets), (10, &counts), (11, &block_sums)],
                ),
                bind_numbered(
                    raw,
                    pipelines[2],
                    &[(3, &offsets), (9, &pack_offsets), (10, &counts), (11, &block_sums)],
                ),
            ]
        };
        let word_scan_bind_groups = scan_groups([
            &word_scan_pipelines[0],
            &word_scan_pipelines[1],
            &word_scan_pipelines[2],
        ]);
        let scan_bind_groups = scan_groups([
            &scan_local_pipeline,
            &scan_blocks_pipeline,
            &scan_add_pipeline,
        ]);
        let scan_dispatch = (
            dispatch_dimensions_for_workgroup(limits, blocks * 256, 256)?,
            dispatch,
        );
        let count_bind_group = bind_numbered(
            raw,
            &count_pipeline,
            &[
                (0, &self.inner.ordered_points),
                (1, &self.inner.nodes),
                (2, &params),
                (3, &counts),
                (5, &pairs),
                (6, &pair_count),
            ],
        );
        // At most this many row entries are filled and read back at once.
        let capacity = (limits.max_storage_buffer_binding_size as u64)
            .min(limits.max_buffer_size)
            / 4;
        Ok(GpuPreparedRadiusNeighbors {
            device: device.clone(),
            ordered_points: self.inner.ordered_points.clone(),
            nodes: self.inner.nodes.clone(),
            counts,
            counts_readback,
            offsets,
            pack_offsets,
            pack_offsets_readback,
            params,
            pairs,
            pair_count,
            pairs_readback,
            pair_piece: RADIUS_PAIR_PIECE_MIN,
            rejects,
            count_pipeline,
            fill_pipeline,
            short_fill_pipeline,
            fill_long_pipeline,
            sort_pipeline,
            measure_pipeline,
            compact_pipeline,
            long_pipeline,
            short_long_pipeline,
            long_rows,
            long_capacity,
            short_long_capacity,
            count_bind_group,
            scan_pipelines: [scan_local_pipeline, scan_blocks_pipeline, scan_add_pipeline],
            scan_bind_groups,
            word_scan_pipelines,
            word_scan_bind_groups,
            scan_dispatch,
            _block_sums: block_sums,
            rows: None,
            readbacks: Vec::new(),
            readback_words: 0,
            first_readback: None,
            dispatch,
            point_count: count,
            capacity: capacity.max(1),
        })
    }
}

fn bind_numbered(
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
        label: Some("BoolCompute GPU radius candidate bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// Uncertain (source, candidate) pairs one count pass records for exact
/// CPU resolution; more fall back to row-level rechecks.
const RADIUS_PAIR_CAPACITY: usize = 16_384;
/// Fewest uncertain pairs copied back with the counts. The piece is twice
/// the previous call's recorded pairs (a power of two, at least this, at
/// most the capacity); more pairs take one more copy.
const RADIUS_PAIR_PIECE_MIN: usize = 1024;

/// Rows of at most this many candidates are sorted on the GPU
/// (`radius_list_sort`'s workgroup capacity).
const RADIUS_SORT_CAPACITY: usize = 256;

/// Largest `radius_list_long` capacity, and its workgroup storage besides
/// the keys (`scan_shared`).
const RADIUS_LONG_CAPACITY_MAX: usize = 8192;
const RADIUS_LONG_SCAN_BYTES: usize = 256 * 8;
/// Long rows of at most this many entries are sorted by a pipeline whose
/// workgroup storage holds only this many keys, so more of its workgroups
/// run per SM than of the full-capacity pipeline.
const RADIUS_LONG_SHORT_CAPACITY: usize = 2048;

/// Rows per block of the GPU row-offset scan (`SCAN_BLOCK`).
const RADIUS_SCAN_BLOCK: usize = 1024;

/// Set in a row's count when the row is packed one entry per word
/// (`radius_list_sort`'s FAR_BIT).
const RADIUS_FAR_BIT: u32 = 0x4000_0000;

/// Rows below this many entries in total decode serially.
const RADIUS_PARALLEL_DECODE_MIN: usize = 1 << 16;

/// Larger downloads go in about RADIUS_PIECES row-aligned pieces of
/// RADIUS_PIECE_WORDS words (clamped) through RADIUS_PIECES buffers, each
/// decoded while the next transfers, so only the last piece's decode trails
/// the transfer; every piece costs some submission and mapping latency.
const RADIUS_PIECES: usize = 12;
const RADIUS_PIECE_WORDS: std::ops::RangeInclusive<usize> = (1 << 20)..=(1 << 23);

/// Words of the first piece of a laid-out download, copied before the row
/// sizes are known (any words past the rows are ignored).
const RADIUS_FIRST_PIECE_WORDS: usize = 1 << 20;

/// Row-aligned download pieces of `rows`: about RADIUS_PIECES of them, of
/// RADIUS_PIECE_WORDS words (clamped), each of at least one row.
fn radius_pieces(
    rows: std::ops::Range<usize>,
    pack_offsets: &[usize],
) -> Vec<std::ops::Range<usize>> {
    let target = ((pack_offsets[rows.end] - pack_offsets[rows.start]) / RADIUS_PIECES)
        .clamp(*RADIUS_PIECE_WORDS.start(), *RADIUS_PIECE_WORDS.end());
    let mut pieces = Vec::new();
    let mut start = rows.start;
    while start < rows.end {
        let mut end = start + 1;
        while end < rows.end && pack_offsets[end + 1] - pack_offsets[start] <= target {
            end += 1;
        }
        pieces.push(start..end);
        start = end;
    }
    pieces
}

/// `total` zero rows, their pages faulted in on another thread (natively,
/// for at least RADIUS_FAULT_THREAD_MIN entries).
enum FaultIn {
    Done(Vec<u32>),
    #[cfg(not(target_arch = "wasm32"))]
    Thread(std::thread::JoinHandle<Vec<u32>>),
}

const RADIUS_FAULT_THREAD_MIN: usize = 1 << 20;

fn spawn_fault_in(total: usize, mut rows: Vec<u32>) -> GpuMeshAssetResult<FaultIn> {
    // Reused storage is already resident: its old entries stand in for the
    // zeros (the download overwrites every entry), only a longer tail is
    // written.
    if rows.capacity() >= total {
        if rows.len() >= total {
            rows.truncate(total);
        } else {
            rows.resize(total, 0);
        }
        return Ok(FaultIn::Done(rows));
    }
    rows.clear();
    rows.try_reserve_exact(total)
        .map_err(|_| GpuMeshAssetError::Allocation {
            resource: "radius candidate rows",
        })?;
    #[cfg(not(target_arch = "wasm32"))]
    if total >= RADIUS_FAULT_THREAD_MIN {
        return Ok(FaultIn::Thread(std::thread::spawn(move || {
            fault_in_rows(&mut rows, total);
            rows
        })));
    }
    fault_in_rows(&mut rows, total);
    Ok(FaultIn::Done(rows))
}

fn join_fault_in(faulting: FaultIn) -> Vec<u32> {
    match faulting {
        FaultIn::Done(rows) => rows,
        #[cfg(not(target_arch = "wasm32"))]
        FaultIn::Thread(thread) => thread.join().expect("the fault-in thread does not panic"),
    }
}

/// Grows `neighbors` to `total` zeros, faulting in its pages (in parallel
/// for large outputs) while the GPU works.
fn fault_in_rows(neighbors: &mut Vec<u32>, total: usize) {
    if total < RADIUS_PARALLEL_DECODE_MIN {
        neighbors.resize(total, 0);
    } else {
        use rayon::prelude::*;
        neighbors.par_extend((0..total).into_par_iter().map(|_| 0u32));
    }
}

/// Words of a packed row of `count` entries: two 16-bit source differences
/// per word unless the row is far or has one entry. A laid-out download may
/// store a row as fewer words, one per run of consecutive ids.
fn radius_row_words(count: u32) -> usize {
    let entries = (count & 0x3fff_ffff) as usize;
    if count & RADIUS_FAR_BIT != 0 || entries == 1 {
        entries
    } else {
        entries.div_ceil(2)
    }
}

/// Unpacks the rows of sources `rows` from `words` (starting at the first
/// row's packed word) into `output`.
fn unpack_radius_rows(
    rows: std::ops::Range<usize>,
    words: &[u32],
    pack_offsets: &[usize],
    offsets: &[usize],
    sorted_capacity: usize,
    output: &mut [u32],
) {
    let (word_base, entry_base) = (pack_offsets[rows.start], offsets[rows.start]);
    for row in rows {
        let source = row as u32;
        let word = pack_offsets[row] - word_base;
        let start = offsets[row] - entry_base;
        let length = offsets[row + 1] - offsets[row];
        let target = &mut output[start..start + length];
        let row_words = pack_offsets[row + 1] - pack_offsets[row];
        if row_words == length {
            target.copy_from_slice(&words[word..word + length]);
        } else if row_words == length.div_ceil(2) {
            for (index, entry) in target.iter_mut().enumerate() {
                let half = (words[word + index / 2] >> (16 * (index & 1))) as u16;
                *entry = source.wrapping_add(half as i16 as i32 as u32);
            }
        } else {
            // Runs: the first id's 16-bit source difference, the length above.
            let mut cursor = 0;
            for &token in &words[word..word + row_words] {
                let first = source.wrapping_add(token as u16 as i16 as i32 as u32);
                let run = (token >> 16) as usize;
                for (step, entry) in target[cursor..cursor + run].iter_mut().enumerate() {
                    *entry = first + step as u32;
                }
                cursor += run;
            }
            debug_assert_eq!(cursor, length);
        }
        // The GPU sorts rows up to its workgroup capacity only.
        if length > sorted_capacity {
            target.sort_unstable();
        }
    }
}

/// [`unpack_radius_rows`], in parallel over groups of rows for large outputs.
fn unpack_radius_rows_parallel(
    rows: std::ops::Range<usize>,
    words: &[u32],
    pack_offsets: &[usize],
    offsets: &[usize],
    sorted_capacity: usize,
    output: &mut [u32],
) {
    if output.len() < RADIUS_PARALLEL_DECODE_MIN {
        unpack_radius_rows(rows, words, pack_offsets, offsets, sorted_capacity, output);
        return;
    }
    use rayon::prelude::*;
    // Groups of whole rows of at least 2^16 entries each.
    let word_base = pack_offsets[rows.start];
    let mut groups = Vec::new();
    let mut rest = output;
    let mut start = rows.start;
    while start < rows.end {
        let mut end = start + 1;
        while end < rows.end && offsets[end] - offsets[start] < RADIUS_PARALLEL_DECODE_MIN {
            end += 1;
        }
        let (group, tail) = rest.split_at_mut(offsets[end] - offsets[start]);
        groups.push((start..end, group));
        rest = tail;
        start = end;
    }
    groups.into_par_iter().for_each(|(group_rows, group)| {
        let words = &words[pack_offsets[group_rows.start] - word_base..];
        unpack_radius_rows(group_rows, words, pack_offsets, offsets, sorted_capacity, group);
    });
}

/// Row storage of [`GpuPreparedRadiusNeighbors`], grown on demand.
struct RadiusRows {
    // Filled and sorted on the GPU only; the download reads `packed`.
    _rows: wgpu::Buffer,
    packed: wgpu::Buffer,
    fill_bind_group: wgpu::BindGroup,
    // The laid-out path's fill (long rows left out) and cooperative fill.
    short_fill_bind_group: wgpu::BindGroup,
    fill_long_bind_group: wgpu::BindGroup,
    sort_bind_group: wgpu::BindGroup,
    measure_bind_group: wgpu::BindGroup,
    compact_bind_group: wgpu::BindGroup,
    long_bind_group: wgpu::BindGroup,
    short_long_bind_group: wgpu::BindGroup,
    entries: u64,
}

/// Radius candidate rows per source sample, in source order, each sorted by
/// source index, and including the sample itself: every sample
/// whose f32
/// squared distance lies within the squared radius times (1 + 1e-5). This
/// is a superset of every exact (f64) radius rule, so callers apply their
/// exact test to the candidates only.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuRadiusCandidates {
    /// `point_count + 1` offsets into [`Self::neighbors`].
    pub offsets: Vec<usize>,
    pub neighbors: Vec<u32>,
    /// Rows of at most this many entries are sorted (every row:
    /// `usize::MAX`).
    pub sorted_row_capacity: usize,
    /// Sources (ascending) with a candidate whose f32 squared distance lies
    /// within f32 error of the squared radius; every candidate of the other
    /// rows is within the radius under any exact rule.
    pub uncertain_rows: Vec<u32>,
}

/// Rows laid out on the GPU, before their download.
struct RadiusLayout {
    offsets: Vec<usize>,
    uncertain_rows: Vec<u32>,
    layout_submission: wgpu::SubmissionIndex,
    /// The first piece's copy, unless the rows stay resident.
    first_submission: Option<wgpu::SubmissionIndex>,
    first_words: usize,
    total_entries: usize,
}

enum RadiusOutcome {
    Rows(GpuRadiusCandidates),
    Laid(RadiusLayout),
}

impl RadiusOutcome {
    fn into_rows(self) -> GpuMeshAssetResult<GpuRadiusCandidates> {
        match self {
            Self::Rows(rows) => Ok(rows),
            Self::Laid(_) => Err(GpuMeshAssetError::Execution(
                "radius rows were left resident".into(),
            )),
        }
    }
}

/// Exact radius rows resident on the GPU after
/// [`GpuPreparedRadiusNeighbors::candidates_exact_resident`]: u32 row
/// offsets (`point_count + 1`), u32 packed-word offsets and the packed rows
/// (per row: u32 ids, 16-bit differences to the source, or runs; rows over
/// the long-row capacity unsorted), the download format. Exclusively borrows
/// the prepared buffers until downloaded or dropped.
pub(crate) struct GpuResidentRadiusRows<'a> {
    radius: &'a mut GpuPreparedRadiusNeighbors,
    /// The GPU layout, or the (empty) rows when there are no entries.
    layout: Result<RadiusLayout, GpuRadiusCandidates>,
}

impl GpuResidentRadiusRows<'_> {
    /// (row offsets, packed-word offsets, packed rows); `None` without
    /// entries.
    pub(crate) fn buffers(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer)> {
        self.layout.as_ref().ok()?;
        let rows = self.radius.rows.as_ref()?;
        Some((&self.radius.offsets, &self.radius.pack_offsets, &rows.packed))
    }

    pub(crate) fn offsets(&self) -> &[usize] {
        match &self.layout {
            Ok(layout) => &layout.offsets,
            Err(rows) => &rows.offsets,
        }
    }

    /// The rows of `candidates_exact`, unpacked into host memory.
    pub(crate) async fn download(self) -> GpuMeshAssetResult<GpuRadiusCandidates> {
        match self.layout {
            Ok(layout) => self.radius.download_prefilled(layout, None).await,
            Err(rows) => Ok(rows),
        }
    }
}

/// Waits for `submission` without mapping anything.
async fn wait_submission(
    device: &GpuMeshDevice,
    submission: wgpu::SubmissionIndex,
) -> GpuMeshAssetResult<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        device.finish_polled(submission).await
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = submission;
        let (sender, receiver) = oneshot::channel();
        device.raw_queue().on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        receiver
            .await
            .map_err(|_| GpuMeshAssetError::Execution("work-done callback dropped".into()))?;
        device.check_device()
    }
}

/// Reusable radius candidate passes for one prepared cloud.
pub struct GpuPreparedRadiusNeighbors {
    device: GpuMeshDevice,
    ordered_points: wgpu::Buffer,
    nodes: wgpu::Buffer,
    counts: wgpu::Buffer,
    counts_readback: wgpu::Buffer,
    offsets: wgpu::Buffer,
    pack_offsets: wgpu::Buffer,
    pack_offsets_readback: wgpu::Buffer,
    params: wgpu::Buffer,
    pairs: wgpu::Buffer,
    pair_count: wgpu::Buffer,
    pairs_readback: wgpu::Buffer,
    // Uncertain pairs copied back with the counts (RADIUS_PAIR_PIECE_MIN).
    pair_piece: usize,
    rejects: wgpu::Buffer,
    count_pipeline: wgpu::ComputePipeline,
    fill_pipeline: wgpu::ComputePipeline,
    // The laid-out path: radius_list_fill without the listed long rows
    // (FILL_LONG_LIMIT), then radius_list_fill_long for those.
    short_fill_pipeline: wgpu::ComputePipeline,
    fill_long_pipeline: wgpu::ComputePipeline,
    sort_pipeline: wgpu::ComputePipeline,
    // radius_list_sort in measure mode, and radius_list_compact.
    measure_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    // radius_list_long over the listed rows of more than
    // RADIUS_SORT_CAPACITY and at most `long_capacity` entries.
    long_pipeline: wgpu::ComputePipeline,
    // The same for the rows of at most `short_long_capacity` entries.
    short_long_pipeline: wgpu::ComputePipeline,
    long_rows: wgpu::Buffer,
    long_capacity: usize,
    short_long_capacity: usize,
    count_bind_group: wgpu::BindGroup,
    // Row offsets on the GPU (`radius_scan_local`, `_blocks`, `_add`) and
    // the local and add passes' dispatches.
    scan_pipelines: [wgpu::ComputePipeline; 3],
    scan_bind_groups: [wgpu::BindGroup; 3],
    // The same passes over the measured row sizes (SCAN_WORDS).
    word_scan_pipelines: [wgpu::ComputePipeline; 3],
    word_scan_bind_groups: [wgpu::BindGroup; 3],
    scan_dispatch: ((u32, u32), (u32, u32)),
    _block_sums: wgpu::Buffer,
    rows: Option<RadiusRows>,
    // Download pieces' readback buffers and their size in words.
    readbacks: Vec<wgpu::Buffer>,
    readback_words: u64,
    // The first piece of a laid-out download and its size in words.
    first_readback: Option<(wgpu::Buffer, u64)>,
    dispatch: (u32, u32),
    point_count: usize,
    capacity: u64,
}

impl GpuPreparedRadiusNeighbors {
    #[allow(clippy::too_many_arguments)]
    fn write_params(
        &self,
        limit: f32,
        first: u32,
        end: u32,
        base: u32,
        exclude_self: bool,
        inner_limit: f32,
        reject_count: u32,
        pack_base: u32,
    ) {
        let words = [
            limit.to_bits(),
            first,
            end,
            base,
            u32::from(exclude_self),
            inner_limit.to_bits(),
            reject_count,
            pack_base,
        ];
        self.device
            .raw_queue()
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&words));
    }

    fn dispatch_pass(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        sort: Option<(&wgpu::BindGroup, (u32, u32))>,
        copy: Option<(&wgpu::Buffer, u64, &wgpu::Buffer, u64)>,
    ) -> wgpu::SubmissionIndex {
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU radius candidates"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU radius candidates"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
            if let Some((sort_group, (x, y))) = sort {
                pass.set_pipeline(&self.sort_pipeline);
                pass.set_bind_group(0, sort_group, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        if let Some((source, offset, target, size)) = copy {
            encoder.copy_buffer_to_buffer(source, offset, target, 0, size);
        }
        self.device.raw_queue().submit([encoder.finish()])
    }

    /// Submits the copy of packed words `words` into `target`.
    fn submit_copy(
        &self,
        source: &wgpu::Buffer,
        words: std::ops::Range<usize>,
        target: &wgpu::Buffer,
    ) -> wgpu::SubmissionIndex {
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU radius row download"),
                });
        encoder.copy_buffer_to_buffer(
            source,
            words.start as u64 * 4,
            target,
            0,
            words.len() as u64 * 4,
        );
        self.device.raw_queue().submit([encoder.finish()])
    }

    fn ensure_readbacks(&mut self, count: usize, words: u64) {
        if self.readbacks.len() >= count && self.readback_words >= words {
            return;
        }
        let words = words.max(self.readback_words);
        let raw = self.device.raw_device();
        self.readbacks = (0..count.max(self.readbacks.len()))
            .map(|_| {
                raw.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("BoolCompute radius packed row readback"),
                    size: words.max(1) * 4,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .collect();
        self.readback_words = words;
    }

    async fn read_u32(
        &self,
        buffer: &wgpu::Buffer,
        submission: wgpu::SubmissionIndex,
        count: usize,
        output: &mut Vec<u32>,
    ) -> GpuMeshAssetResult<()> {
        let _unmap = mapping_progress::MappingUnmapGuard::new(buffer);
        let slice = buffer.slice(..bytes::<u32>(count)?.max(4));
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&self.device, Some(submission), receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let values: &[u32] = bytemuck::cast_slice(&mapped);
        output.extend_from_slice(&values[..count]);
        Ok(())
    }

    /// Candidate rows for `radius` (finite, >= 0): a count pass, a CPU scan,
    /// then fill passes of at most the device's storage-binding size each.
    pub async fn candidates(&mut self, radius: f64) -> GpuMeshAssetResult<GpuRadiusCandidates> {
        self.candidates_with(radius, true).await
    }

    /// [`Self::candidates`]; without `include_self` a sample is not its own
    /// candidate (other samples at the same position still are).
    pub async fn candidates_with(
        &mut self,
        radius: f64,
        include_self: bool,
    ) -> GpuMeshAssetResult<GpuRadiusCandidates> {
        self.candidates_impl(radius, include_self, None, false, Default::default())
            .await?
            .into_rows()
    }

    /// [`Self::candidates_with`] whose rows are exact under `keep(source,
    /// candidate)`: the count pass records every candidate within f32 error
    /// of the radius, `keep` decides those on the CPU, and the fill skips the
    /// rejected ones. If more than the pair capacity are uncertain, the rows
    /// stay conservative and `uncertain_rows` lists them, as without `keep`.
    pub(crate) async fn candidates_exact(
        &mut self,
        radius: f64,
        include_self: bool,
        keep: &(dyn Fn(u32, u32) -> bool + Sync),
        reuse: (Vec<usize>, Vec<u32>),
    ) -> GpuMeshAssetResult<GpuRadiusCandidates> {
        self.candidates_impl(radius, include_self, Some(keep), false, reuse)
            .await?
            .into_rows()
    }

    /// [`Self::candidates_exact`] up to the GPU layout of the final rows: the
    /// count pass, the CPU decisions of the uncertain pairs and the GPU row
    /// layout run as there, then the rows stay resident (packed as the
    /// download format) until [`GpuResidentRadiusRows::download`]. Fails when
    /// the rows exceed one fill or the uncertain pairs exceed the pair
    /// capacity; those cases keep the host path of `candidates_exact`.
    pub(crate) async fn candidates_exact_resident(
        &mut self,
        radius: f64,
        include_self: bool,
        keep: &(dyn Fn(u32, u32) -> bool + Sync),
    ) -> GpuMeshAssetResult<GpuResidentRadiusRows<'_>> {
        match self
            .candidates_impl(radius, include_self, Some(keep), true, Default::default())
            .await?
        {
            RadiusOutcome::Laid(layout) => {
                wait_submission(&self.device, layout.layout_submission.clone()).await?;
                Ok(GpuResidentRadiusRows {
                    radius: self,
                    layout: Ok(layout),
                })
            }
            // No entries: nothing to keep on the GPU.
            RadiusOutcome::Rows(rows) if rows.neighbors.is_empty() => Ok(GpuResidentRadiusRows {
                radius: self,
                layout: Err(rows),
            }),
            RadiusOutcome::Rows(_) => Err(GpuMeshAssetError::Execution(
                "radius rows do not fit one resident layout".into(),
            )),
        }
    }

    async fn candidates_impl(
        &mut self,
        radius: f64,
        include_self: bool,
        keep: Option<&(dyn Fn(u32, u32) -> bool + Sync)>,
        resident: bool,
        // Host storage of an earlier result (row offsets, neighbors) whose
        // capacity, and so its resident pages, the rows reuse.
        reuse: (Vec<usize>, Vec<u32>),
    ) -> GpuMeshAssetResult<RadiusOutcome> {
        let (mut reuse_offsets, mut reuse_neighbors) = reuse;
        self.device.check_device()?;
        if !radius.is_finite() || radius < 0.0 {
            return Err(GpuMeshAssetError::Execution(
                "radius must be finite and non-negative".into(),
            ));
        }
        let n = self.point_count;
        if n == 0 {
            return Ok(RadiusOutcome::Rows(GpuRadiusCandidates {
                offsets: vec![0],
                neighbors: Vec::new(),
                sorted_row_capacity: usize::MAX,
                uncertain_rows: Vec::new(),
            }));
        }
        // Rounded up past the f32 distance error; never below the exact rule.
        let limit = ((radius * radius * (1.0 + 1.0e-5)) as f32).next_up();
        // Below this every f32 candidate is also within the exact radius.
        let inner_limit = ((radius * radius * (1.0 - 1.0e-5)) as f32).next_down();
        self.write_params(limit, 0, n as u32, 0, !include_self, inner_limit, 0, 0);
        self.device
            .raw_queue()
            .write_buffer(&self.pair_count, 0, &[0; 4]);
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU radius candidate counts"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU radius candidate counts"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.count_pipeline);
            pass.set_bind_group(0, &self.count_bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.counts_readback, 0, bytes::<u32>(n)?);
        // The count and the first `pair_piece` pairs; the rest (rarely any)
        // after the count is known.
        let pair_piece = self.pair_piece;
        if keep.is_some() {
            encoder.copy_buffer_to_buffer(&self.pair_count, 0, &self.pairs_readback, 0, 4);
            encoder.copy_buffer_to_buffer(
                &self.pairs,
                0,
                &self.pairs_readback,
                8,
                pair_piece as u64 * 8,
            );
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        let unmap_pairs = keep
            .is_some()
            .then(|| mapping_progress::MappingUnmapGuard::new(&self.pairs_readback));
        let pair_receiver = keep.is_some().then(|| {
            let (sender, receiver) = oneshot::channel();
            self.pairs_readback
                .slice(..8 + pair_piece as u64 * 8)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
            receiver
        });
        let mut counts = Vec::with_capacity(n);
        self.read_u32(&self.counts_readback, submission, n, &mut counts)
            .await?;
        // Exact decisions of the uncertain pairs.
        let mut rejects: Vec<[u32; 2]> = Vec::new();
        let mut resolved = false;
        if let (Some(keep), Some(receiver)) = (keep, pair_receiver) {
            finish_submission(&self.device, None, receiver).await?;
            let (recorded, mut pairs) = {
                let mapped = self
                    .pairs_readback
                    .slice(..8 + pair_piece as u64 * 8)
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                let words: &[u32] = bytemuck::cast_slice(&mapped);
                let recorded = words[0] as usize;
                let present = recorded.min(pair_piece);
                let pairs: Vec<[u32; 2]> =
                    bytemuck::cast_slice(&words[2..2 + 2 * present]).to_vec();
                (recorded, pairs)
            };
            drop(unmap_pairs);
            self.pair_piece = if recorded > RADIUS_PAIR_CAPACITY {
                RADIUS_PAIR_PIECE_MIN
            } else {
                (2 * recorded)
                    .next_power_of_two()
                    .clamp(RADIUS_PAIR_PIECE_MIN, RADIUS_PAIR_CAPACITY)
            };
            if recorded > pair_piece && recorded <= RADIUS_PAIR_CAPACITY {
                // More pairs than the piece copied with the counts: one more
                // copy of the rest (the piece adapts to the recent counts).
                let rest = pair_piece as u64 * 8..recorded as u64 * 8;
                let mut encoder = self.device.raw_device().create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute GPU radius uncertain pair rest"),
                    },
                );
                encoder.copy_buffer_to_buffer(
                    &self.pairs,
                    rest.start,
                    &self.pairs_readback,
                    8 + rest.start,
                    rest.end - rest.start,
                );
                let submission = self.device.raw_queue().submit([encoder.finish()]);
                let _unmap = mapping_progress::MappingUnmapGuard::new(&self.pairs_readback);
                let slice = self.pairs_readback.slice(8 + rest.start..8 + rest.end);
                let (sender, receiver) = oneshot::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
                finish_submission(&self.device, Some(submission), receiver).await?;
                let mapped = slice
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                pairs.extend_from_slice(bytemuck::cast_slice(&mapped));
            }
            if recorded <= RADIUS_PAIR_CAPACITY {
                debug_assert_eq!(pairs.len(), recorded);
                pairs.retain(|&[source, candidate]| !keep(source, candidate));
                rejects = pairs;
                rejects.sort_unstable();
                for &[source, _] in &rejects {
                    counts[source as usize] -= 1;
                }
                resolved = true;
            }
        } else {
            drop(unmap_pairs);
        }
        // The long row list: the counts of the short and the full class,
        // then the short rows, then the full ones.
        let mut long_rows = vec![0u32, 0];
        let mut full_long_rows = Vec::new();
        let (mut total_entries, mut static_words) = (0u64, 0usize);
        for (source, &count) in counts.iter().enumerate() {
            let length = (count & 0x3fff_ffff) as usize;
            total_entries += length as u64;
            static_words += radius_row_words(count);
            if length > RADIUS_SORT_CAPACITY && length <= self.short_long_capacity {
                long_rows.push(source as u32);
            } else if length > self.short_long_capacity && length <= self.long_capacity {
                full_long_rows.push(source as u32);
            }
        }
        long_rows[0] = long_rows.len() as u32 - 2;
        long_rows[1] = full_long_rows.len() as u32;
        long_rows.extend_from_slice(&full_long_rows);
        // Rows that fit one fill are laid out on the GPU, submitted right
        // after the reject resolution while the CPU derives the row offsets:
        // a scan of the counts gives the row offsets, the fill writes the
        // rows (the listed long rows by one workgroup each), the sort picks
        // each row's smallest download format (measure mode), a scan of those
        // sizes gives the word offsets, and the compact pass packs the rows.
        // The word offsets come back with a first piece of the rows.
        let prefilled = total_entries > 0
            && total_entries <= self.capacity
            && total_entries <= u64::from(u32::MAX)
            && (!resident || resolved);
        if resident && !prefilled && total_entries > 0 {
            return Err(GpuMeshAssetError::Execution(
                "radius rows do not fit one resident layout".into(),
            ));
        }
        let mut layout = None;
        if prefilled {
            let queue = self.device.raw_queue();
            if !rejects.is_empty() {
                queue.write_buffer(&self.rejects, 0, bytemuck::cast_slice(&rejects));
            }
            queue.write_buffer(&self.long_rows, 0, bytemuck::cast_slice(&long_rows));
            self.write_params(
                limit,
                0,
                n as u32,
                0,
                !include_self,
                inner_limit,
                rejects.len() as u32,
                0,
            );
            self.ensure_rows(total_entries);
            let first_words = static_words.min(RADIUS_FIRST_PIECE_WORDS);
            self.ensure_first_readback(first_words as u64);
            let rows = self.rows.as_ref().expect("rows were allocated");
            let row_dispatch =
                dispatch_dimensions_for_workgroup(self.device.raw_limits(), n * 64, 64)?;
            let long_dispatch = dispatch_dimensions_for_workgroup(
                self.device.raw_limits(),
                (long_rows[1] as usize).max(1) * 256,
                256,
            )?;
            let short_long_dispatch = dispatch_dimensions_for_workgroup(
                self.device.raw_limits(),
                (long_rows[0] as usize).max(1) * 256,
                256,
            )?;
            // One cooperative fill workgroup per listed long row.
            let fill_long_dispatch = dispatch_dimensions_for_workgroup(
                self.device.raw_limits(),
                (long_rows[0] as usize + long_rows[1] as usize).max(1) * 64,
                64,
            )?;
            let mut encoder =
                self.device
                    .raw_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute GPU radius rows"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BoolCompute GPU radius rows"),
                    timestamp_writes: None,
                });
                let (local, add) = self.scan_dispatch;
                let passes = [
                    (&self.scan_pipelines[0], &self.scan_bind_groups[0], local),
                    (&self.scan_pipelines[1], &self.scan_bind_groups[1], (1, 1)),
                    (&self.scan_pipelines[2], &self.scan_bind_groups[2], add),
                    (&self.short_fill_pipeline, &rows.short_fill_bind_group, self.dispatch),
                    (&self.fill_long_pipeline, &rows.fill_long_bind_group, fill_long_dispatch),
                    (&self.measure_pipeline, &rows.measure_bind_group, row_dispatch),
                    (&self.short_long_pipeline, &rows.short_long_bind_group, short_long_dispatch),
                    (&self.long_pipeline, &rows.long_bind_group, long_dispatch),
                    (&self.word_scan_pipelines[0], &self.word_scan_bind_groups[0], local),
                    (&self.word_scan_pipelines[1], &self.word_scan_bind_groups[1], (1, 1)),
                    (&self.word_scan_pipelines[2], &self.word_scan_bind_groups[2], add),
                    (&self.compact_pipeline, &rows.compact_bind_group, row_dispatch),
                ];
                for (pipeline, bind_group, (x, y)) in passes {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(x, y, 1);
                }
            }
            // A resident layout copies the word offsets only on download.
            if !resident {
                encoder.copy_buffer_to_buffer(
                    &self.pack_offsets,
                    0,
                    &self.pack_offsets_readback,
                    0,
                    bytes::<u32>(n + 1)?,
                );
            }
            let layout_submission = self.device.raw_queue().submit([encoder.finish()]);
            // Separate, so the word offsets map while the first piece moves.
            let first_submission = (!resident).then(|| {
                self.submit_copy(
                    &rows.packed,
                    0..first_words,
                    &self.first_readback.as_ref().expect("first readback").0,
                )
            });
            layout = Some((layout_submission, first_submission, first_words));
        }
        // The output pages fault in on another thread while the CPU derives
        // the row offsets and the GPU lays out the rows.
        let mut faulting = match layout {
            Some(_) if !resident => Some(spawn_fault_in(
                total_entries as usize,
                std::mem::take(&mut reuse_neighbors),
            )?),
            _ => None,
        };
        let mut offsets = std::mem::take(&mut reuse_offsets);
        offsets.clear();
        offsets.reserve(n + 1);
        let mut pack_offsets = Vec::with_capacity(n + 1);
        let (mut total, mut total_words) = (0usize, 0usize);
        let mut uncertain_rows = Vec::new();
        offsets.push(0);
        pack_offsets.push(0);
        for (source, &count) in counts.iter().enumerate() {
            if count & 0x8000_0000 != 0 && !resolved {
                uncertain_rows.push(source as u32);
            }
            total += (count & 0x3fff_ffff) as usize;
            offsets.push(total);
            if layout.is_none() {
                // Never more words than entries, so chunks by entries fit.
                total_words += radius_row_words(count);
                pack_offsets.push(total_words);
            }
        }
        if u32::try_from(total).is_err() {
            return Err(GpuMeshAssetError::DeviceLimit {
                resource: "radius candidate entries",
                required: total as u64,
                limit: u64::from(u32::MAX),
            });
        }
        let mut neighbors = std::mem::take(&mut reuse_neighbors);
        neighbors.clear();
        if faulting.is_none() {
            neighbors
                .try_reserve_exact(total)
                .map_err(|_| GpuMeshAssetError::Allocation {
                    resource: "radius candidate rows",
                })?;
        }
        if let Some((layout_submission, first_submission, first_words)) = layout {
            let layout = RadiusLayout {
                offsets,
                uncertain_rows,
                layout_submission,
                first_submission,
                first_words,
                total_entries: total_entries as usize,
            };
            if resident {
                return Ok(RadiusOutcome::Laid(layout));
            }
            return self
                .download_prefilled(layout, faulting.take())
                .await
                .map(RadiusOutcome::Rows);
        }
        let narrow = |values: &[usize]| -> Vec<u32> { values.iter().map(|&v| v as u32).collect() };
        let queue = self.device.raw_queue();
        queue.write_buffer(&self.offsets, 0, bytemuck::cast_slice(&narrow(&offsets)));
        queue.write_buffer(
            &self.pack_offsets,
            0,
            bytemuck::cast_slice(&narrow(&pack_offsets)),
        );
        if !rejects.is_empty() {
            queue.write_buffer(&self.rejects, 0, bytemuck::cast_slice(&rejects));
        }
        let reject_count = rejects.len() as u32;
        let mut first = 0usize;
        while first < n {
            // The longest source range whose rows fit in one fill.
            let base = offsets[first];
            let mut end = first;
            while end < n && (offsets[end + 1] - base) as u64 <= self.capacity {
                end += 1;
            }
            if end == first {
                return Err(GpuMeshAssetError::DeviceLimit {
                    resource: "radius candidate row",
                    required: (offsets[first + 1] - base) as u64 * 4,
                    limit: self.capacity * 4,
                });
            }
            let entries = (offsets[end] - base) as u64;
            if entries > 0 {
                self.ensure_rows(entries);
                let word_base = pack_offsets[first];
                self.write_params(
                    limit,
                    first as u32,
                    end as u32,
                    base as u32,
                    !include_self,
                    inner_limit,
                    reject_count,
                    word_base as u32,
                );
                // One sorting workgroup per row of the chunk.
                let sort_dispatch = dispatch_dimensions_for_workgroup(
                    self.device.raw_limits(),
                    (end - first) * 64,
                    64,
                )?;
                let pieces = radius_pieces(first..end, &pack_offsets);
                let piece_words = pieces
                    .iter()
                    .map(|piece| pack_offsets[piece.end] - pack_offsets[piece.start])
                    .max()
                    .unwrap_or(0) as u64;
                let ring = pieces.len().min(RADIUS_PIECES);
                self.ensure_readbacks(ring, piece_words);
                let rows = self.rows.as_ref().expect("rows were allocated");
                let words_of = |piece: &std::ops::Range<usize>| {
                    pack_offsets[piece.start] - word_base..pack_offsets[piece.end] - word_base
                };
                let mut submissions = std::collections::VecDeque::new();
                let first_words = words_of(&pieces[0]);
                submissions.push_back(self.dispatch_pass(
                    &self.fill_pipeline,
                    &rows.fill_bind_group,
                    Some((&rows.sort_bind_group, sort_dispatch)),
                    Some((
                        &rows.packed,
                        first_words.start as u64 * 4,
                        &self.readbacks[0],
                        first_words.len() as u64 * 4,
                    )),
                ));
                for (index, piece) in pieces.iter().enumerate().take(ring).skip(1) {
                    submissions.push_back(self.submit_copy(
                        &rows.packed,
                        words_of(piece),
                        &self.readbacks[index],
                    ));
                }
                if neighbors.is_empty() {
                    fault_in_rows(&mut neighbors, total);
                }
                self.download_pieces(
                    &rows.packed,
                    &pieces,
                    &pack_offsets,
                    word_base,
                    &offsets,
                    RADIUS_SORT_CAPACITY,
                    &mut neighbors,
                    submissions,
                )
                .await?;
            }
            first = end;
        }
        self.device.check_device()?;
        Ok(RadiusOutcome::Rows(GpuRadiusCandidates {
            offsets,
            neighbors,
            sorted_row_capacity: usize::MAX,
            uncertain_rows,
        }))
    }

    /// Downloads and unpacks rows laid out on the GPU (the prefilled path of
    /// `candidates_impl`): word offsets, a first piece, then the piece ring.
    async fn download_prefilled(
        &mut self,
        layout: RadiusLayout,
        faulting: Option<FaultIn>,
    ) -> GpuMeshAssetResult<GpuRadiusCandidates> {
        let n = self.point_count;
        let RadiusLayout {
            offsets,
            uncertain_rows,
            layout_submission,
            first_submission,
            first_words,
            total_entries,
        } = layout;
        let mut faulting = match faulting {
            Some(faulting) => Some(faulting),
            None => Some(spawn_fault_in(total_entries, Vec::new())?),
        };
        // A resident layout copies the word offsets and first piece now.
        let (layout_submission, first_submission) = match first_submission {
            Some(first) => (layout_submission, first),
            None => {
                let mut encoder = self.device.raw_device().create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("BoolCompute GPU radius row offsets"),
                    },
                );
                encoder.copy_buffer_to_buffer(
                    &self.pack_offsets,
                    0,
                    &self.pack_offsets_readback,
                    0,
                    bytes::<u32>(n + 1)?,
                );
                let offsets_submission = self.device.raw_queue().submit([encoder.finish()]);
                let rows = self.rows.as_ref().expect("rows were allocated");
                let first = self.submit_copy(
                    &rows.packed,
                    0..first_words,
                    &self.first_readback.as_ref().expect("first readback").0,
                );
                (offsets_submission, first)
            }
        };
        let mut words = Vec::with_capacity(n + 1);
        self.read_u32(&self.pack_offsets_readback, layout_submission, n + 1, &mut words)
            .await?;
        let pack_offsets: Vec<usize> = words.into_iter().map(|word| word as usize).collect();
        let first_words = first_words.min(pack_offsets[n]);
        // Rows wholly inside the first piece; the pieces resume at the
        // next row.
        let first_rows = pack_offsets[1..].partition_point(|&end| end <= first_words);
        let pieces = radius_pieces(first_rows..n, &pack_offsets);
        let ring = pieces.len().min(RADIUS_PIECES);
        if ring > 0 {
            let piece_words = pieces
                .iter()
                .map(|piece| pack_offsets[piece.end] - pack_offsets[piece.start])
                .max()
                .unwrap_or(0) as u64;
            self.ensure_readbacks(ring, piece_words);
        }
        let rows = self.rows.as_ref().expect("rows were allocated");
        let mut submissions = std::collections::VecDeque::new();
        for (index, piece) in pieces.iter().enumerate().take(ring) {
            submissions.push_back(self.submit_copy(
                &rows.packed,
                pack_offsets[piece.start]..pack_offsets[piece.end],
                &self.readbacks[index],
            ));
        }
        let mut neighbors = join_fault_in(faulting.take().expect("rows fault in"));
        {
            let readback = &self.first_readback.as_ref().expect("first readback").0;
            let _unmap = mapping_progress::MappingUnmapGuard::new(readback);
            let slice = readback.slice(..(first_words as u64 * 4).max(4));
            let (sender, receiver) = oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            finish_submission(&self.device, Some(first_submission), receiver).await?;
            let mapped = slice
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            unpack_radius_rows_parallel(
                0..first_rows,
                bytemuck::cast_slice(&mapped),
                &pack_offsets,
                &offsets,
                self.long_capacity,
                &mut neighbors[..offsets[first_rows]],
            );
        }
        self.download_pieces(
            &rows.packed,
            &pieces,
            &pack_offsets,
            0,
            &offsets,
            self.long_capacity,
            &mut neighbors,
            submissions,
        )
        .await?;
        self.device.check_device()?;
        return Ok(GpuRadiusCandidates {
            offsets,
            neighbors,
            sorted_row_capacity: usize::MAX,
            uncertain_rows,
        });
    }

    /// Downloads and unpacks `pieces` (row ranges whose packed words start
    /// at `word_base` in `packed`) into `neighbors`. The first
    /// `submissions.len()` pieces are already copied into the readback ring;
    /// each later piece goes into the buffer its predecessor freed.
    #[allow(clippy::too_many_arguments)]
    async fn download_pieces(
        &self,
        packed: &wgpu::Buffer,
        pieces: &[std::ops::Range<usize>],
        pack_offsets: &[usize],
        word_base: usize,
        offsets: &[usize],
        sorted_capacity: usize,
        neighbors: &mut [u32],
        mut submissions: std::collections::VecDeque<wgpu::SubmissionIndex>,
    ) -> GpuMeshAssetResult<()> {
        let ring = pieces.len().min(RADIUS_PIECES);
        let words_of = |piece: &std::ops::Range<usize>| {
            pack_offsets[piece.start] - word_base..pack_offsets[piece.end] - word_base
        };
        for (index, piece) in pieces.iter().enumerate() {
            let readback = &self.readbacks[index % ring];
            let size = words_of(piece).len() as u64 * 4;
            {
                let _unmap = mapping_progress::MappingUnmapGuard::new(readback);
                let slice = readback.slice(..size.max(4));
                let (sender, receiver) = oneshot::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
                let submission = submissions.pop_front().expect("piece was submitted");
                finish_submission(&self.device, Some(submission), receiver).await?;
                let mapped = slice
                    .get_mapped_range()
                    .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
                unpack_radius_rows_parallel(
                    piece.clone(),
                    bytemuck::cast_slice(&mapped),
                    pack_offsets,
                    offsets,
                    sorted_capacity,
                    &mut neighbors[offsets[piece.start]..offsets[piece.end]],
                );
            }
            // The buffer is unmapped: reuse it for a later piece.
            if let Some(next) = pieces.get(index + ring) {
                submissions.push_back(self.submit_copy(packed, words_of(next), readback));
            }
        }
        Ok(())
    }

    fn ensure_first_readback(&mut self, words: u64) {
        if self
            .first_readback
            .as_ref()
            .is_some_and(|(_, capacity)| *capacity >= words)
        {
            return;
        }
        let buffer = self
            .device
            .raw_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("BoolCompute radius first-piece readback"),
                size: words.max(1) * 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        self.first_readback = Some((buffer, words));
    }

    fn ensure_rows(&mut self, entries: u64) {
        if self.rows.as_ref().is_some_and(|rows| rows.entries >= entries) {
            return;
        }
        // Grow geometrically within the binding capacity.
        let entries = entries
            .max(self.rows.as_ref().map_or(0, |rows| rows.entries * 2))
            .min(self.capacity)
            .max(entries);
        let raw = self.device.raw_device();
        let rows = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute radius candidate rows"),
            size: entries * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let packed = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute radius packed rows"),
            size: entries * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let fill_buffers = [
            (0, &self.ordered_points),
            (1, &self.nodes),
            (2, &self.params),
            (3, &self.offsets),
            (4, &rows),
            (7, &self.rejects),
        ];
        let fill_bind_group = bind_numbered(raw, &self.fill_pipeline, &fill_buffers);
        let short_fill_bind_group = bind_numbered(raw, &self.short_fill_pipeline, &fill_buffers);
        let fill_long_bind_group = bind_numbered(
            raw,
            &self.fill_long_pipeline,
            &[
                (0, &self.ordered_points),
                (1, &self.nodes),
                (2, &self.params),
                (3, &self.offsets),
                (4, &rows),
                (7, &self.rejects),
                (12, &self.long_rows),
            ],
        );
        let sort_buffers = [
            (2, &self.params),
            (3, &self.offsets),
            (4, &rows),
            (7, &self.rejects),
            (8, &packed),
            (9, &self.pack_offsets),
            (10, &self.counts),
        ];
        let sort_bind_group = bind_numbered(raw, &self.sort_pipeline, &sort_buffers);
        let measure_bind_group = bind_numbered(raw, &self.measure_pipeline, &sort_buffers);
        let long_buffers = [
            (2, &self.params),
            (3, &self.offsets),
            (4, &rows),
            (7, &self.rejects),
            (9, &self.pack_offsets),
            (10, &self.counts),
            (12, &self.long_rows),
        ];
        let long_bind_group = bind_numbered(raw, &self.long_pipeline, &long_buffers);
        let short_long_bind_group =
            bind_numbered(raw, &self.short_long_pipeline, &long_buffers);
        let compact_bind_group = bind_numbered(
            raw,
            &self.compact_pipeline,
            &[
                (2, &self.params),
                (3, &self.offsets),
                (4, &rows),
                (8, &packed),
                (9, &self.pack_offsets),
            ],
        );
        self.rows = Some(RadiusRows {
            _rows: rows,
            packed,
            fill_bind_group,
            short_fill_bind_group,
            fill_long_bind_group,
            sort_bind_group,
            measure_bind_group,
            compact_bind_group,
            long_bind_group,
            short_long_bind_group,
            entries,
        });
    }
}

/// Downloaded statistical-outlier classification (the CPU
/// `StatisticalOutlierClassification` fields). The scores are the CPU's
/// binary64 means rounded to f32 and the inlier/outlier split is the CPU's
/// exactly; the mean, deviation and threshold are the GPU's binary64 sums
/// (within 2^-40 relative of the CPU's) unless `exact_threshold`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuStatisticalOutliers {
    pub mean_neighbor_distances: Vec<f32>,
    pub global_mean: f64,
    pub population_standard_deviation: f64,
    pub threshold: f64,
    pub effective_neighbors: usize,
    pub inlier_indices: Vec<u32>,
    pub outlier_indices: Vec<u32>,
    /// Samples whose neighbors were searched again in binary64 (ties or
    /// near-ties at the K-th neighbor).
    pub rechecked_samples: u32,
    /// Samples whose f32 score was within rounding of the certified
    /// threshold interval (their binary64 means were fetched).
    pub threshold_rechecks: usize,
    /// The CPU's sequential threshold was evaluated over every mean (a
    /// binary64 mean inside the certified interval).
    pub exact_threshold: bool,
}

impl GpuPreparedPointCloudQuery {
    /// Prepares statistical-outlier scores of `cloud` (the cloud this query
    /// was prepared from): per sample the mean distance to its
    /// `neighbor_count` (1..=30, at most the other samples) nearest other
    /// samples, then the population mean and standard deviation of the
    /// scores, as `PreparedPointCloudFilters::classify_statistical_outliers`.
    /// The means equal the CPU's bit for bit and the classification is the
    /// CPU's exactly (see `gpu_statistical.wgsl` and
    /// [`GpuResidentStatisticalOutliers::download`]). The neighbor batch over
    /// the cloud's own samples is uploaded once here.
    pub fn prepare_statistical_outliers(
        &self,
        cloud: &PointCloud,
        neighbor_count: usize,
    ) -> GpuMeshAssetResult<GpuPreparedStatisticalOutliers> {
        let device = &self.inner.device;
        device.check_device()?;
        let count = cloud.len();
        if count != self.inner.point_count || count < 2 {
            return Err(GpuMeshAssetError::Execution(
                "statistical outliers need this query's cloud with at least two samples".into(),
            ));
        }
        // Two rows beyond the neighbors: the sample itself and the one that
        // certifies the K-th distance.
        if neighbor_count == 0 || neighbor_count + 2 > GPU_KNN_MAX_K {
            return Err(GpuMeshAssetError::Execution(format!(
                "statistical outliers support 1..={} neighbors",
                GPU_KNN_MAX_K - 2
            )));
        }
        // D3D12 WARP (the software adapter) crashes the process executing
        // the exact-score kernel (heap corruption in its shader runtime);
        // hardware D3D12, Vulkan and Metal run it.
        if device.adapter_name() == "Microsoft Basic Render Driver" {
            return Err(GpuMeshAssetError::Execution(
                "GPU statistical outliers do not run on the D3D12 WARP software adapter".into(),
            ));
        }
        let effective = neighbor_count.min(count - 1);
        let row = effective + 2;
        let knn = self.prepare_knn(cloud.points(), row)?;
        let limits = device.raw_limits();
        let score_dispatch = dispatch_dimensions_for_workgroup(limits, count, 64)?;
        let sum_dispatch = dispatch_dimensions_for_workgroup(limits, count, 256)?;
        let groups = count.div_ceil(256);
        let raw = device.raw_device();
        let buffer = |label, size: u64, usage| {
            raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let packed = try_map(cloud.points(), "statistical outlier positions", |p| {
            PackedPosition([p.x, p.y, p.z, 0.0])
        })?;
        let positions = create_init_buffer(
            raw,
            "BoolCompute statistical outlier positions",
            bytemuck::cast_slice(&packed),
            wgpu::BufferUsages::STORAGE,
        );
        let means = buffer(
            "BoolCompute resident binary64 outlier means",
            bytes::<[u32; 2]>(count)?,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let scores = buffer(
            "BoolCompute resident outlier scores",
            bytes::<f32>(count)?,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let partials = buffer(
            "BoolCompute outlier partial sums",
            bytes::<[u32; 2]>(groups)?,
            wgpu::BufferUsages::STORAGE,
        );
        let totals = buffer(
            "BoolCompute outlier mean and deviation sums",
            STATISTICAL_TOTALS_BYTES,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let stats = buffer(
            "BoolCompute outlier recheck counter",
            4,
            wgpu::BufferUsages::STORAGE | copy,
        );
        let readback = buffer(
            "BoolCompute outlier readback",
            bytes::<f32>(count)? + STATISTICAL_TOTALS_BYTES + 4,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let fetch = buffer(
            "BoolCompute near-threshold mean readback",
            STATISTICAL_FETCH_CAPACITY as u64 * 8,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let params = create_init_buffer(
            raw,
            "BoolCompute outlier parameters",
            bytemuck::cast_slice(&[effective as u32, row as u32, count as u32, 0]),
            wgpu::BufferUsages::UNIFORM,
        );
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU statistical outlier shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/gpu_softf64.wgsl"),
                    include_str!("shaders/gpu_statistical.wgsl")
                )
                .into(),
            ),
        });
        type Spec<'a> = (&'a str, Vec<(u32, &'a wgpu::Buffer)>, (u32, u32));
        let specs: [Spec<'_>; 5] = [
            (
                "exact_scores",
                vec![
                    (0, &knn.output),
                    (1, &positions),
                    (2, &self.inner.ordered_points),
                    (3, &self.inner.nodes),
                    (4, &means),
                    (5, &scores),
                    (8, &params),
                    (9, &stats),
                ],
                score_dispatch,
            ),
            (
                "sum_pass",
                vec![(4, &means), (6, &partials), (8, &params)],
                sum_dispatch,
            ),
            (
                "mean_pass",
                vec![(6, &partials), (7, &totals), (8, &params)],
                (1, 1),
            ),
            (
                "deviation_pass",
                vec![(4, &means), (6, &partials), (7, &totals), (8, &params)],
                sum_dispatch,
            ),
            ("variance_pass", vec![(6, &partials), (7, &totals)], (1, 1)),
        ];
        let passes = specs
            .into_iter()
            .map(|(entry_point, buffers, dispatch)| {
                let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("BoolCompute GPU statistical outlier pipeline"),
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
                let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BoolCompute GPU statistical outlier bind group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                (pipeline, bind_group, dispatch)
            })
            .collect();
        Ok(GpuPreparedStatisticalOutliers {
            device: device.clone(),
            knn,
            _positions: positions,
            means,
            scores,
            totals,
            stats,
            readback,
            fetch,
            passes,
            count,
            groups,
            effective,
        })
    }
}

/// (sum of means, their mean, sum of squared deviations, unused) as binary64.
const STATISTICAL_TOTALS_BYTES: u64 = 32;

/// Near-threshold binary64 means one fetch reads; more read every mean.
const STATISTICAL_FETCH_CAPACITY: usize = 256;

/// Reusable statistical-outlier buffers for one prepared cloud.
pub struct GpuPreparedStatisticalOutliers {
    device: GpuMeshDevice,
    knn: GpuPreparedPointCloudKnnBatch,
    _positions: wgpu::Buffer,
    means: wgpu::Buffer,
    scores: wgpu::Buffer,
    totals: wgpu::Buffer,
    stats: wgpu::Buffer,
    readback: wgpu::Buffer,
    fetch: wgpu::Buffer,
    passes: Vec<(wgpu::ComputePipeline, wgpu::BindGroup, (u32, u32))>,
    count: usize,
    groups: usize,
    effective: usize,
}

impl GpuPreparedStatisticalOutliers {
    /// Neighbor search, exact means, their sums: two queue-ordered
    /// submissions, results resident (`means_buffer`, `scores_buffer`,
    /// `totals_buffer`).
    pub fn score_resident(&mut self) -> GpuMeshAssetResult<GpuResidentStatisticalOutliers<'_>> {
        self.device.check_device()?;
        // Queue order puts the score passes after the neighbor search.
        let _ = self.knn.knn_resident()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU statistical outliers"),
                });
        self.encode_scores(&mut encoder);
        self.encode_score_readback(&mut encoder)?;
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentStatisticalOutliers {
            batch: self,
            submission: Some(submission),
        })
    }

    fn encode_scores(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.stats, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU statistical outliers"),
                timestamp_writes: None,
            });
            for (pipeline, bind_group, (x, y)) in &self.passes {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(*x, *y, 1);
            }
        }
    }

    fn encode_score_readback(&self, encoder: &mut wgpu::CommandEncoder) -> GpuMeshAssetResult<()> {
        let size = bytes::<f32>(self.count)?;
        encoder.copy_buffer_to_buffer(&self.scores, 0, &self.readback, 0, size);
        encoder.copy_buffer_to_buffer(
            &self.totals,
            0,
            &self.readback,
            size,
            STATISTICAL_TOTALS_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.stats,
            0,
            &self.readback,
            size + STATISTICAL_TOTALS_BYTES,
            4,
        );
        Ok(())
    }
}

/// Resident scores and totals; the readback copy is part of the submission.
pub struct GpuResidentStatisticalOutliers<'a> {
    batch: &'a mut GpuPreparedStatisticalOutliers,
    submission: Option<wgpu::SubmissionIndex>,
}

/// Bounds of the CPU's threshold `mean + multiplier * deviation` from the
/// GPU's binary64 sums: `sum` of the means and `squares` of their
/// deviations from `sum / count`, both trees of non-negative terms through
/// at most `16 + ceil(groups / 256)` roundings each. The CPU's sequential
/// compensated sums err by at most 2^-51 relative (n u^2 is negligible for
/// u32 counts), and moving the center by d adds count * d^2 to the squares,
/// so every bound below is widened by `relative`, at least 4x the
/// accumulated rounding, and the deviation by the center's uncertainty.
/// `None` when the bounds leave the safe range (the caller then evaluates
/// the CPU's arithmetic itself).
fn statistical_threshold_bounds(
    count: usize,
    groups: usize,
    sum: f64,
    squares: f64,
    multiplier: f64,
) -> Option<(f64, f64)> {
    let n = count as f64;
    let roundings = 16.0 + groups.div_ceil(256) as f64 + 8.0;
    let relative = 4.0 * roundings * 2.0_f64.powi(-52) + 2.0_f64.powi(-46);
    let down = |value: f64| value * (1.0 - relative);
    let up = |value: f64| value * (1.0 + relative);
    let center = sum / n;
    let (mean_low, mean_high) = (down(center), up(center));
    let spread = mean_high - mean_low;
    let shift = n * spread * spread;
    let squares_low = down((down(squares) - shift).max(0.0));
    let squares_high = up(up(squares) + shift);
    let deviation_low = down(down(squares_low / n).sqrt());
    let deviation_high = up(up(squares_high / n).sqrt());
    let low = down(mean_low + down(multiplier * deviation_low));
    let high = up(mean_high + up(multiplier * deviation_high));
    // Tiny or huge magnitudes could lose the bounds to underflow or overflow.
    let safe = |value: f64| value == 0.0 || (1.0e-140..=1.0e140).contains(&value.abs());
    (center.is_finite()
        && squares.is_finite()
        && high.is_finite()
        && safe(center)
        && safe(squares)
        && safe(high))
    .then_some((low, high))
}

impl GpuResidentStatisticalOutliers<'_> {
    /// Binary64 mean per source index (the CPU's bits, as (high, low) words).
    pub fn means_buffer(&self) -> &wgpu::Buffer {
        &self.batch.means
    }

    /// f32 score per source index (the binary64 mean rounded to f32).
    pub fn scores_buffer(&self) -> &wgpu::Buffer {
        &self.batch.scores
    }

    /// (sum of means, their mean, sum of squared deviations, unused) as
    /// binary64 (high, low) words.
    pub fn totals_buffer(&self) -> &wgpu::Buffer {
        &self.batch.totals
    }

    /// Waits until the resident scores and totals are complete (the GPU-only
    /// fence); a later [`Self::download`] then only maps them.
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        // The marker stays: a later download polls it again (a completed
        // submission returns at once) so its mapping callback fires.
        let Some(submission) = self.submission.clone() else {
            return Ok(());
        };
        let batch = &*self.batch;
        let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.readback);
        let (sender, receiver) = oneshot::channel();
        batch
            .readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        finish_submission(&batch.device, Some(submission), receiver).await
    }

    /// Classifies with `standard_deviation_multiplier` (finite, >= 0): a
    /// sample is an outlier when its mean exceeds mean + multiplier * std,
    /// exactly as the CPU decides. The f32 scores and the binary64 sums
    /// decide every sample outside the certified threshold interval; the
    /// binary64 means of samples within f32 rounding of it are fetched, and
    /// if one of those still lies inside, every mean is read and the CPU's
    /// sequential threshold evaluated. The reported mean, deviation and
    /// threshold come from the GPU sums (within 2^-40 relative of the
    /// CPU's), or are the CPU's when it was evaluated.
    pub async fn download(
        self,
        standard_deviation_multiplier: f64,
    ) -> GpuMeshAssetResult<GpuStatisticalOutliers> {
        if !standard_deviation_multiplier.is_finite() || standard_deviation_multiplier < 0.0 {
            return Err(GpuMeshAssetError::Execution(
                "the deviation multiplier must be finite and non-negative".into(),
            ));
        }
        let batch = self.batch;
        let count = batch.count;
        let (scores, sum, global_mean, squares, rechecked_samples) = {
            let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.readback);
            let slice = batch.readback.slice(..);
            let (sender, receiver) = oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            finish_submission(&batch.device, self.submission, receiver).await?;
            let mapped = slice
                .get_mapped_range()
                .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            let scores: Vec<f32> = bytemuck::cast_slice(&words[..count]).to_vec();
            let total = |index: usize| {
                let word = count + 2 * index;
                f64::from_bits((u64::from(words[word]) << 32) | u64::from(words[word + 1]))
            };
            (scores, total(0), total(1), total(2), words[count + 8])
        };
        let multiplier = standard_deviation_multiplier;
        let mut exact = false;
        let mut threshold_rechecks = 0;
        let mut inlier_indices = Vec::with_capacity(count);
        let mut outlier_indices = Vec::new();
        if let Some((low, high)) =
            statistical_threshold_bounds(count, batch.groups, sum, squares, multiplier)
        {
            // An f32 score is within 2^-24 relative or 2^-150 of the mean.
            const RELATIVE: f64 = 1.0 / 8_388_608.0; // 2^-23
            let absolute = 2.0_f64.powi(-149);
            let mut near = Vec::new();
            for (index, &score) in scores.iter().enumerate() {
                let score = f64::from(score);
                let slack = score.abs() * RELATIVE + absolute;
                if score - slack > high {
                    outlier_indices.push(index as u32);
                } else if score + slack > low {
                    near.push(index);
                } else {
                    inlier_indices.push(index as u32);
                }
            }
            threshold_rechecks = near.len();
            if near.len() <= STATISTICAL_FETCH_CAPACITY {
                if !near.is_empty() {
                    let means = fetch_means(batch, &near).await?;
                    let (mut near_inliers, mut near_outliers) = (Vec::new(), Vec::new());
                    for (&index, &mean) in near.iter().zip(&means) {
                        if mean > high {
                            near_outliers.push(index as u32);
                        } else if mean > low {
                            exact = true;
                        } else {
                            near_inliers.push(index as u32);
                        }
                    }
                    merge_ascending(&mut inlier_indices, &near_inliers);
                    merge_ascending(&mut outlier_indices, &near_outliers);
                }
            } else {
                exact = true;
            }
        } else {
            exact = true;
        }
        let (global_mean, population_standard_deviation, threshold) = if exact {
            let means = read_all_means(batch).await?;
            let (mean, deviation, threshold) =
                crate::pointcloud_filters::statistical_threshold(&means, multiplier).map_err(
                    |error| GpuMeshAssetError::Execution(format!("statistical outliers: {error}")),
                )?;
            inlier_indices.clear();
            outlier_indices.clear();
            for (index, &value) in means.iter().enumerate() {
                if value > threshold {
                    outlier_indices.push(index as u32);
                } else {
                    inlier_indices.push(index as u32);
                }
            }
            (mean, deviation, threshold)
        } else {
            let deviation = (squares / count as f64).sqrt();
            (global_mean, deviation, global_mean + multiplier * deviation)
        };
        Ok(GpuStatisticalOutliers {
            mean_neighbor_distances: scores,
            global_mean,
            population_standard_deviation,
            threshold,
            effective_neighbors: batch.effective,
            inlier_indices,
            outlier_indices,
            rechecked_samples,
            threshold_rechecks,
            exact_threshold: exact,
        })
    }
}

/// The binary64 means of `indices` (at most the fetch capacity).
/// Merges the ascending `extra` into the ascending `list` in place, from the
/// back: only the entries above the smallest extra index move.
fn merge_ascending(list: &mut Vec<u32>, extra: &[u32]) {
    if extra.is_empty() {
        return;
    }
    let mut i = list.len();
    let mut j = extra.len();
    list.resize(i + j, 0);
    let mut k = list.len();
    while j > 0 {
        k -= 1;
        if i > 0 && list[i - 1] > extra[j - 1] {
            i -= 1;
            list[k] = list[i];
        } else {
            j -= 1;
            list[k] = extra[j];
        }
    }
}

async fn fetch_means(
    batch: &GpuPreparedStatisticalOutliers,
    indices: &[usize],
) -> GpuMeshAssetResult<Vec<f64>> {
    let mut encoder = batch
        .device
        .raw_device()
        .create_command_encoder(&Default::default());
    for (slot, &index) in indices.iter().enumerate() {
        let (source, target) = (index as u64 * 8, slot as u64 * 8);
        encoder.copy_buffer_to_buffer(&batch.means, source, &batch.fetch, target, 8);
    }
    let submission = batch.device.raw_queue().submit([encoder.finish()]);
    map_means(&batch.device, &batch.fetch, submission, indices.len()).await
}

/// Every binary64 mean, through a one-off readback.
async fn read_all_means(batch: &GpuPreparedStatisticalOutliers) -> GpuMeshAssetResult<Vec<f64>> {
    let size = bytes::<[u32; 2]>(batch.count)?;
    let readback = batch
        .device
        .raw_device()
        .create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute outlier mean readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
    let mut encoder = batch
        .device
        .raw_device()
        .create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&batch.means, 0, &readback, 0, size);
    let submission = batch.device.raw_queue().submit([encoder.finish()]);
    map_means(&batch.device, &readback, submission, batch.count).await
}

async fn map_means(
    device: &GpuMeshDevice,
    readback: &wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    count: usize,
) -> GpuMeshAssetResult<Vec<f64>> {
    let _unmap = mapping_progress::MappingUnmapGuard::new(readback);
    let slice = readback.slice(..count as u64 * 8);
    let (sender, receiver) = oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    finish_submission(device, Some(submission), receiver).await?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
    let words: &[u32] = bytemuck::cast_slice(&mapped);
    Ok(words
        .chunks_exact(2)
        .map(|pair| f64::from_bits((u64::from(pair[0]) << 32) | u64::from(pair[1])))
        .collect())
}

/// One GPU-estimated point normal: zero unless `quality` is `Valid`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuEstimatedNormal {
    pub normal: Vec3,
    pub quality: crate::pointcloud::NormalQuality,
}

impl GpuPreparedPointCloudQuery {
    /// Prepares PCA normal estimation of `cloud` (the cloud this query was
    /// prepared from) over its `neighbor_count` (2..=31, at most the other
    /// samples) nearest other samples, as `PointCloud::estimate_normals`
    /// (see `gpu_pointcloud_normals.wgsl` for the f32 tolerances). The
    /// neighbor batch and the source-order positions are uploaded once.
    pub fn prepare_normal_estimation(
        &self,
        cloud: &PointCloud,
        neighbor_count: usize,
    ) -> GpuMeshAssetResult<GpuPreparedNormalEstimation> {
        let device = &self.inner.device;
        device.check_device()?;
        let count = cloud.len();
        if count != self.inner.point_count {
            return Err(GpuMeshAssetError::Execution(
                "normal estimation needs the cloud this query was prepared from".into(),
            ));
        }
        let effective = neighbor_count.min(count.saturating_sub(1));
        if effective < 2 || neighbor_count >= GPU_KNN_MAX_K {
            return Err(GpuMeshAssetError::Execution(format!(
                "GPU normal estimation needs 2..{GPU_KNN_MAX_K} available neighbors"
            )));
        }
        let knn = self.prepare_knn(cloud.points(), effective + 1)?;
        let limits = device.raw_limits();
        let dispatch = dispatch_dimensions_for_workgroup(limits, count, 64)?;
        let raw = device.raw_device();
        let packed = try_map(cloud.points(), "normal estimation positions", |p| {
            PackedPosition([p.x, p.y, p.z, 0.0])
        })?;
        let positions = create_init_buffer(
            raw,
            "BoolCompute normal estimation positions",
            bytemuck::cast_slice(&packed),
            wgpu::BufferUsages::STORAGE,
        );
        let size = bytes::<PackedPosition>(count)?;
        let normals = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute resident estimated normals"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute estimated normal readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let completion = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute estimated normal completion"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let params = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BoolCompute normal estimation parameters"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BoolCompute GPU normal estimation shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gpu_pointcloud_normals.wgsl").into(),
            ),
        });
        let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BoolCompute GPU normal estimation pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("estimate_normals"),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries = [&knn.output, &positions, &normals, &params];
        let entries: Vec<_> = entries
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BoolCompute normal estimation bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(GpuPreparedNormalEstimation {
            device: device.clone(),
            knn,
            _positions: positions,
            normals,
            readback,
            completion,
            params,
            pipeline,
            bind_group,
            dispatch,
            effective,
        })
    }
}

/// Reusable normal-estimation buffers for one prepared cloud.
pub struct GpuPreparedNormalEstimation {
    device: GpuMeshDevice,
    knn: GpuPreparedPointCloudKnnBatch,
    _positions: wgpu::Buffer,
    normals: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Four-byte fence of `estimate_on_gpu`.
    completion: wgpu::Buffer,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dispatch: (u32, u32),
    effective: usize,
}

impl GpuPreparedNormalEstimation {
    pub fn effective_neighbors(&self) -> usize {
        self.effective
    }

    /// Neighbor search and PCA into the resident normals (vec4: xyz, quality
    /// code in w); two queue-ordered submissions, the second of which also
    /// stages the normals for [`GpuResidentEstimatedNormals::download`] (the
    /// GPU-to-CPU emit). `Unoriented` is not supported: its arbitrary CPU
    /// eigenvector sign has no GPU equivalent.
    pub fn estimate_resident(
        &mut self,
        orientation: crate::pointcloud::NormalOrientation,
    ) -> GpuMeshAssetResult<GpuResidentEstimatedNormals<'_>> {
        self.encode(orientation, true)
    }

    /// [`Self::estimate_resident`] for consumers on the GPU: the normals stay
    /// in [`GpuResidentEstimatedNormals::buffer`] and only a four-byte fence
    /// is copied ([`GpuResidentEstimatedNormals::wait_retain`]); a later
    /// `download` copies them to the host.
    pub fn estimate_on_gpu(
        &mut self,
        orientation: crate::pointcloud::NormalOrientation,
    ) -> GpuMeshAssetResult<GpuResidentEstimatedNormals<'_>> {
        self.encode(orientation, false)
    }

    fn encode(
        &mut self,
        orientation: crate::pointcloud::NormalOrientation,
        staged: bool,
    ) -> GpuMeshAssetResult<GpuResidentEstimatedNormals<'_>> {
        use crate::pointcloud::NormalOrientation;
        self.device.check_device()?;
        let (mode, point) = match orientation {
            NormalOrientation::Canonical => (0u32, Vec3::ZERO),
            NormalOrientation::TowardPoint(point) => (1, point),
            NormalOrientation::AwayFromPoint(point) => (2, point),
            NormalOrientation::Unoriented => {
                return Err(GpuMeshAssetError::Execution(
                    "GPU normal estimation does not support Unoriented".into(),
                ));
            }
        };
        let params: [u32; 8] = [
            self.effective as u32,
            (self.effective + 1) as u32,
            mode,
            0,
            point.x.to_bits(),
            point.y.to_bits(),
            point.z.to_bits(),
            0,
        ];
        self.device
            .raw_queue()
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        // Queue order puts the PCA pass after the neighbor search.
        let _ = self.knn.knn_resident()?;
        let mut encoder =
            self.device
                .raw_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BoolCompute GPU normal estimation"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BoolCompute GPU normal estimation"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
        if staged {
            let size = self.normals.size();
            encoder.copy_buffer_to_buffer(&self.normals, 0, &self.readback, 0, size);
        } else {
            encoder.copy_buffer_to_buffer(&self.normals, 0, &self.completion, 0, 4);
        }
        let submission = self.device.raw_queue().submit([encoder.finish()]);
        Ok(GpuResidentEstimatedNormals {
            batch: self,
            submission: Some(submission),
            staged,
            completed: false,
        })
    }
}

/// Resident estimated normals; from `estimate_resident` the readback copy is
/// part of the submission, from `estimate_on_gpu` only a four-byte fence.
pub struct GpuResidentEstimatedNormals<'a> {
    batch: &'a mut GpuPreparedNormalEstimation,
    submission: Option<wgpu::SubmissionIndex>,
    staged: bool,
    completed: bool,
}

impl GpuResidentEstimatedNormals<'_> {
    /// vec4 per source sample: xyz normal, w the quality code.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.batch.normals
    }

    /// Waits for the estimation without reading the normals back (the
    /// fence of `estimate_on_gpu`, or the staged copy of `estimate_resident`).
    pub async fn wait_retain(&mut self) -> GpuMeshAssetResult<()> {
        let fence = if self.staged {
            &self.batch.readback
        } else {
            &self.batch.completion
        };
        mapping_progress::wait_mapped_completion(
            &self.batch.device,
            fence,
            &mut self.submission,
            &mut self.completed,
        )
        .await
    }

    /// The GPU-to-CPU emit: every sample's normal and quality in host memory.
    pub async fn download(self) -> GpuMeshAssetResult<Vec<GpuEstimatedNormal>> {
        use crate::pointcloud::NormalQuality;
        let batch = self.batch;
        let mut submission = self.submission;
        if !self.staged {
            batch.device.check_device()?;
            let mut encoder = batch
                .device
                .raw_device()
                .create_command_encoder(&Default::default());
            let size = batch.normals.size();
            encoder.copy_buffer_to_buffer(&batch.normals, 0, &batch.readback, 0, size);
            submission = Some(batch.device.raw_queue().submit([encoder.finish()]));
        }
        let _unmap = mapping_progress::MappingUnmapGuard::new(&batch.readback);
        let slice = batch.readback.slice(..);
        let (sender, receiver) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        finish_submission(&batch.device, submission, receiver).await?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| GpuMeshAssetError::Execution(error.to_string()))?;
        let values: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        Ok(values
            .iter()
            .map(|v| GpuEstimatedNormal {
                normal: Vec3::new(v[0], v[1], v[2]),
                quality: match v[3] as u32 {
                    0 => NormalQuality::Valid,
                    2 => NormalQuality::CoincidentNeighborhood,
                    3 => NormalQuality::CollinearNeighborhood,
                    _ => NormalQuality::AmbiguousNeighborhood,
                },
            })
            .collect())
    }
}

#[cfg(test)]
mod merge_tests {
    use super::merge_ascending;

    #[test]
    fn merge_ascending_equals_sorted_union() {
        let mut state = 0x2545_f491_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for size in [0usize, 1, 2, 7, 100, 1000] {
            for extra_size in [0usize, 1, 3, 50] {
                let mut all: Vec<u32> = (0..(size + extra_size) as u32 * 3).collect();
                all.retain(|_| next() % 3 == 0);
                let mut list = Vec::new();
                let mut extra = Vec::new();
                for &value in &all {
                    if extra.len() < extra_size && next() % 4 == 0 {
                        extra.push(value);
                    } else {
                        list.push(value);
                    }
                }
                merge_ascending(&mut list, &extra);
                assert_eq!(list, all);
            }
        }
    }
}
