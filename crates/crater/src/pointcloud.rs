//! Deterministic, topology-neutral point-cloud queries and analysis.
//!
//! [`PointCloud`] retains every input sample, including exact duplicates, and
//! builds one immutable k-d tree. Queries use `(distance, source_index)` as
//! their total ordering, so parallel batches and differently shaped trees
//! produce byte-for-byte identical neighbor lists. No connectivity or
//! manifold assumption is made: point clouds can be sampled from closed,
//! open, non-manifold, or completely unstructured sources.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use std::mem::MaybeUninit;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use glam::{DVec3, Mat4, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::{Bounds, ClosestPoint, Mesh, MeshQuery, MeshQueryInstance};

const NO_NODE: u32 = u32::MAX;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_BATCH_THRESHOLD: usize = 256;
const POINT_BOUNDS_LEAF_SIZE: usize = 16;
const POINT_BOUNDS_LEAF_FLAG: u32 = 1 << 31;
const PACKED_RADIUS_LEAF_MIN_POINTS: usize = 1024;
const COMPACT_PROJECTION_POOL_MAX_POINTS: usize = 4_096;
// Small projection batches need enough traversal parallelism without waking
// the full application pool for sub-millisecond work.
const COMPACT_PROJECTION_POOL_THREADS: usize = 5;
const NORMAL_RANK_TOLERANCE: f64 = 1.0e-10;
const NORMAL_EIGENGAP_TOLERANCE: f64 = 1.0e-6;
// `Mat4::from_scale_rotation_translation` forms its three columns through
// independent f32 quaternion products.  Their lengths and mutual dot products
// therefore accumulate different rounding errors and need separate bounds.
// The scale-spread bound is deliberately tighter than the orthogonality bound:
// it accepts the <= 5 ulp spread observed across the exhaustive standard-Quat
// regression while still rejecting deliberate non-uniform scale by a wide
// margin.  The 8 ulp dot bound covers the <= 5.36 ulp observed there.
const SIMILARITY_SCALE_SPREAD_TOLERANCE: f64 = f32::EPSILON as f64 * 6.0;
const SIMILARITY_ORTHOGONALITY_TOLERANCE: f64 = f32::EPSILON as f64 * 8.0;
const MESH_PROJECTION_LEAF_SIZE: usize = 8;

/// Point-cloud construction or query failure.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum PointCloudError {
    #[error("point cloud contains no samples")]
    EmptyPoints,
    #[error("point-cloud sample {index} contains a non-finite coordinate")]
    NonFinitePoint { index: usize },
    #[error("point cloud contains {count} samples, exceeding the u32 index limit")]
    TooManyPoints { count: usize },
    #[error("query position contains a non-finite coordinate")]
    NonFiniteQuery,
    #[error("batch query {index} contains a non-finite coordinate")]
    NonFiniteBatchQuery { index: usize },
    #[error("radius must be finite and non-negative")]
    InvalidRadius,
    #[error("normal-orientation reference point must be finite")]
    InvalidOrientationPoint,
    #[error(
        "point-cloud instance transform must be finite, invertible, affine, and uniformly scaled"
    )]
    UnsupportedTransform,
}

pub type PointCloudResult<T> = std::result::Result<T, PointCloudError>;

/// Immutable construction statistics. Exact duplicate positions remain
/// separately indexed and queryable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCloudStatistics {
    pub point_count: usize,
    pub unique_position_count: usize,
    /// Samples beyond the first sample at each exact geometric position.
    pub duplicate_sample_count: usize,
    pub duplicate_group_count: usize,
    pub bounds: Bounds,
    /// Bytes used by the k-d tree, excluding the retained source positions.
    pub acceleration_bytes: usize,
}

/// One source sample returned by a spatial query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointNeighbor {
    pub index: u32,
    /// Source position in the query coordinate system. Instances retain this
    /// in f64 so a common f32 translation does not erase local detail.
    pub position: DVec3,
    /// Squared Euclidean distance in the query coordinate system.
    pub distance_squared: f64,
}

impl PointNeighbor {
    pub fn distance(self) -> f64 {
        self.distance_squared.sqrt()
    }
}

/// Compact nearest-sample projection. The source position is available from
/// [`PointCloud::points`] at `index`; retaining only the source ID and f32
/// squared distance matches point-cloud projector APIs and avoids repeatedly
/// materializing a wider position for high-throughput query batches.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointProjection {
    pub index: u32,
    pub distance_squared: f32,
}

impl PointProjection {
    pub fn distance(self) -> f32 {
        self.distance_squared.sqrt()
    }
}

/// Normal sign convention. PCA determines an axis, not a direction; callers
/// therefore choose the direction semantics explicitly.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum NormalOrientation {
    /// Deterministically place the largest-magnitude component in the positive
    /// hemisphere. This is stable but does not infer global surface winding.
    #[default]
    Canonical,
    /// Preserve the arbitrary but deterministic PCA eigenvector sign.
    Unoriented,
    TowardPoint(Vec3),
    AwayFromPoint(Vec3),
}

/// Local support status for one estimated normal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalQuality {
    Valid,
    /// Fewer than two other indexed samples were requested or available.
    InsufficientNeighbors,
    /// All points in the local support have the same position.
    CoincidentNeighborhood,
    /// Local support has only one independent geometric direction.
    CollinearNeighborhood,
    /// The two smallest covariance eigenvalues are equal or too nearly equal
    /// to determine a stable PCA normal axis.
    AmbiguousNeighborhood,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalEstimationOptions {
    /// Number of other indexed samples. The anchor itself is always included;
    /// exact duplicates with different indices count as distinct neighbors.
    pub neighbor_count: usize,
    pub orientation: NormalOrientation,
}

impl Default for NormalEstimationOptions {
    fn default() -> Self {
        Self {
            neighbor_count: 16,
            orientation: NormalOrientation::Canonical,
        }
    }
}

/// PCA result for one source sample. Eigenvalues are ascending covariance
/// eigenvalues. Invalid neighborhoods return a zero normal while retaining the
/// eigenvalues that led to the status.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EstimatedNormal {
    pub normal: Vec3,
    pub eigenvalues: [f64; 3],
    pub rms_plane_distance: f64,
    pub quality: NormalQuality,
}

/// Auditable aggregate for local normal estimation.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalEstimationReport {
    pub samples: Vec<EstimatedNormal>,
    pub requested_neighbors: usize,
    pub effective_neighbors: usize,
    pub valid_count: usize,
    pub insufficient_count: usize,
    pub coincident_count: usize,
    pub collinear_count: usize,
    pub ambiguous_count: usize,
}

/// Closest surface sample for one point-cloud position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointMeshDistance {
    pub point_index: u32,
    /// Source point evaluated in f64. This preserves local detail for a point
    /// instance even when a large common f32 translation would round it away.
    pub point: DVec3,
    /// Compatibility closest-point payload used by the mesh-query API.
    pub closest: ClosestPoint,
    /// The same closest position before conversion to the compatibility f32
    /// payload above.
    pub closest_position: DVec3,
    /// Squared Euclidean distance evaluated in f64 from the source point to
    /// the selected triangle. This remains finite when the compatibility
    /// `ClosestPoint::distance_squared` f32 field overflows.
    pub distance_squared: f64,
}

impl PointMeshDistance {
    pub fn distance(self) -> f64 {
        self.distance_squared.sqrt()
    }
}

/// Auditable one-sided point-cloud-to-mesh distance distribution. Mesh
/// topology is deliberately not interpreted; the public triangle-soup query
/// contract supplies the nearest retained facet for each point. An empty mesh
/// has no closest facet: every sample then uses triangle `u32::MAX`, zero
/// position/barycentric/normal fields, and infinite distance statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct PointMeshDistanceReport {
    pub samples: Vec<PointMeshDistance>,
    pub minimum: f64,
    pub maximum: f64,
    pub mean: f64,
    pub root_mean_square: f64,
    pub on_surface_count: usize,
}

/// Reusable point positions and a deterministic balanced k-d tree.
#[derive(Clone, Debug)]
pub struct PointCloud {
    data: Arc<PointCloudData>,
}

#[derive(Debug)]
struct PointCloudData {
    points: Box<[Vec3]>,
    bound_nodes: Box<[BoundKdNode]>,
    bound_indices: Box<[u32]>,
    // Large radius-count queries walk leaves in this order. Use exactly one
    // packed layout: structure-of-arrays on AVX2, array-of-structs otherwise.
    bound_points: Option<Box<[Vec3]>>,
    #[cfg_attr(
        not(any(target_arch = "x86", target_arch = "x86_64")),
        allow(dead_code)
    )]
    bound_axes: Option<PackedRadiusAxes>,
    statistics: PointCloudStatistics,
}

#[derive(Debug)]
struct PackedRadiusAxes {
    x: Box<[f32]>,
    y: Box<[f32]>,
    z: Box<[f32]>,
}

#[derive(Clone, Copy, Debug)]
struct BoundKdNode {
    bounds: PointBounds,
    left_or_start: u32,
    right_or_count: u32,
}

impl BoundKdNode {
    fn internal(bounds: PointBounds, left: u32, right: u32) -> Self {
        Self {
            bounds,
            left_or_start: left,
            right_or_count: right,
        }
    }

    fn leaf(bounds: PointBounds, start: u32, count: u32) -> Self {
        debug_assert!(count > 0 && count < POINT_BOUNDS_LEAF_FLAG);
        Self {
            bounds,
            left_or_start: start,
            right_or_count: POINT_BOUNDS_LEAF_FLAG | count,
        }
    }

    fn leaf_range(self) -> Option<(usize, usize)> {
        (self.right_or_count & POINT_BOUNDS_LEAF_FLAG != 0).then_some({
            (
                self.left_or_start as usize,
                (self.right_or_count & !POINT_BOUNDS_LEAF_FLAG) as usize,
            )
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct PointBounds {
    minimum: Vec3,
    maximum: Vec3,
}

/// Cheap rigid or uniformly scaled view of one point cloud. The source points
/// and k-d tree stay local and are not copied or rebuilt.
#[derive(Clone, Copy, Debug)]
pub struct PointCloudInstance<'a> {
    cloud: &'a PointCloud,
    /// Effective projected similarity, exposed as an f32 compatibility matrix.
    transform: Mat4,
    basis: [DVec3; 3],
    translation: DVec3,
    uniform_scale: f64,
}

impl PointCloud {
    /// Validates finite positions, retains duplicates, and builds a balanced
    /// acceleration tree. Empty clouds are rejected so nearest-neighbor
    /// queries always have a well-defined result.
    pub fn new(points: Vec<Vec3>) -> PointCloudResult<Self> {
        if points.is_empty() {
            return Err(PointCloudError::EmptyPoints);
        }
        let point_count = checked_point_count(points.len())?;
        if let Some((index, _)) = points
            .iter()
            .enumerate()
            .find(|(_, point)| !point.is_finite())
        {
            return Err(PointCloudError::NonFinitePoint { index });
        }

        let mut bounds = Bounds::new(points[0], points[0]);
        let mut frequencies = BTreeMap::<[u32; 3], usize>::new();
        for &point in &points {
            bounds.include_point(point);
            *frequencies.entry(position_key(point)).or_default() += 1;
        }
        let duplicate_group_count = frequencies.values().filter(|&&count| count > 1).count();
        let duplicate_sample_count = frequencies.values().map(|&count| count - 1).sum();

        let mut indices = (0..point_count).collect::<Vec<_>>();
        let mut bound_nodes = Vec::new();
        let mut bound_indices = Vec::new();
        bound_nodes.reserve(points.len().div_ceil(POINT_BOUNDS_LEAF_SIZE));
        bound_indices.reserve(points.len());
        build_bound_tree(&points, &mut indices, &mut bound_nodes, &mut bound_indices);
        debug_assert_eq!(bound_indices.len(), points.len());
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let bound_axes = (points.len() >= PACKED_RADIUS_LEAF_MIN_POINTS
            && std::arch::is_x86_feature_detected!("avx2"))
        .then(|| {
            let mut x = Vec::with_capacity(points.len());
            let mut y = Vec::with_capacity(points.len());
            let mut z = Vec::with_capacity(points.len());
            for &index in &bound_indices {
                let point = points[index as usize];
                x.push(point.x);
                y.push(point.y);
                z.push(point.z);
            }
            PackedRadiusAxes {
                x: x.into_boxed_slice(),
                y: y.into_boxed_slice(),
                z: z.into_boxed_slice(),
            }
        });
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let bound_axes: Option<PackedRadiusAxes> = None;
        let bound_points = (points.len() >= PACKED_RADIUS_LEAF_MIN_POINTS && bound_axes.is_none())
            .then(|| {
                bound_indices
                    .iter()
                    .map(|&index| points[index as usize])
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
        #[cfg(not(target_arch = "wasm32"))]
        if points.len() <= COMPACT_PROJECTION_POOL_MAX_POINTS {
            // Pool construction belongs to immutable point-cloud preparation,
            // not to the first query. The bounded pool avoids waking a large
            // global worker set for the short compact-query lane.
            let _ = compact_projection_pool();
        }

        let statistics = PointCloudStatistics {
            point_count: points.len(),
            unique_position_count: frequencies.len(),
            duplicate_sample_count,
            duplicate_group_count,
            bounds,
            acceleration_bytes: bound_nodes.len() * std::mem::size_of::<BoundKdNode>()
                + bound_indices.len() * std::mem::size_of::<u32>()
                + bound_points
                    .as_ref()
                    .map_or(0, |points| points.len() * std::mem::size_of::<Vec3>())
                + bound_axes.as_ref().map_or(0, |axes| {
                    (axes.x.len() + axes.y.len() + axes.z.len()) * std::mem::size_of::<f32>()
                }),
        };
        Ok(Self {
            data: Arc::new(PointCloudData {
                points: points.into_boxed_slice(),
                bound_nodes: bound_nodes.into_boxed_slice(),
                bound_indices: bound_indices.into_boxed_slice(),
                bound_points,
                bound_axes,
                statistics,
            }),
        })
    }

    /// Copies mesh vertex positions exactly. Indexed duplicates and
    /// unreferenced vertices remain independent point samples.
    pub fn from_mesh_vertices(mesh: &Mesh) -> PointCloudResult<Self> {
        Self::new(mesh.vertices().iter().copied().map(Vec3::from).collect())
    }

    pub fn points(&self) -> &[Vec3] {
        &self.data.points
    }

    pub fn len(&self) -> usize {
        self.data.points.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn statistics(&self) -> PointCloudStatistics {
        self.data.statistics
    }

    pub fn acceleration_byte_size(&self) -> usize {
        self.data.statistics.acceleration_bytes
    }

    pub fn instance(&self, transform: Mat4) -> PointCloudResult<PointCloudInstance<'_>> {
        PointCloudInstance::new(self, transform)
    }

    /// Returns the nearest source sample. Exact ties select the smaller source
    /// index, including ties created by duplicate positions.
    pub fn nearest(&self, query: Vec3) -> PointCloudResult<PointNeighbor> {
        validate_query(query)?;
        Ok(self.nearest_unchecked(query.as_dvec3()))
    }

    /// Returns the compact nearest-source projection. Ties in its f32
    /// squared-distance contract select the smaller source index. Use
    /// [`PointCloud::points`] to resolve its source position without storing
    /// that derivable value in every result. Queries whose compact distances
    /// overflow use the f64 tree to retain the correct source ID.
    pub fn nearest_projection(&self, query: Vec3) -> PointCloudResult<PointProjection> {
        validate_query(query)?;
        Ok(self.nearest_projection_unchecked(query))
    }

    /// Returns one compact nearest-source projection for every query in input
    /// order. Native and threaded-Wasm builds execute sufficiently large
    /// batches in parallel.
    pub fn nearest_projection_batch(
        &self,
        queries: &[Vec3],
    ) -> PointCloudResult<Vec<PointProjection>> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if queries.len() >= PARALLEL_BATCH_THRESHOLD {
            let mut storage = Vec::with_capacity(queries.len());
            storage.resize_with(queries.len(), MaybeUninit::uninit);
            let output = ProjectionOutput(storage.as_mut_ptr());
            let first_invalid = AtomicUsize::new(usize::MAX);
            let next_block = AtomicUsize::new(0);
            let project = |context: rayon::BroadcastContext<'_>| {
                let workers = context.num_threads();
                let blocks_per_worker = 8;
                let target_blocks = workers * blocks_per_worker;
                let raw_block_size = queries.len().div_ceil(target_blocks);
                let block_size = raw_block_size.max(1).next_multiple_of(8);
                let block_count = queries.len().div_ceil(block_size);
                loop {
                    let block = next_block.fetch_add(1, AtomicOrdering::Relaxed);
                    if block >= block_count {
                        break;
                    }
                    let start = block * block_size;
                    let end = (start + block_size).min(queries.len());
                    for (index, &query) in queries[start..end].iter().enumerate() {
                        let output_index = start + index;
                        let projection = if query.is_finite() {
                            self.nearest_projection_unchecked(query)
                        } else {
                            first_invalid.fetch_min(output_index, AtomicOrdering::Relaxed);
                            PointProjection {
                                index: u32::MAX,
                                distance_squared: f32::INFINITY,
                            }
                        };
                        // SAFETY: block IDs are assigned to exactly one worker;
                        // aligned blocks cover `0..queries.len()` without overlap.
                        unsafe {
                            output.write(output_index, projection);
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                if self.len() <= COMPACT_PROJECTION_POOL_MAX_POINTS
                    && let Some(pool) = compact_projection_pool()
                {
                    drop(pool.broadcast(project));
                } else {
                    drop(rayon::broadcast(project));
                }
            }
            #[cfg(all(target_arch = "wasm32", feature = "wasm-threads"))]
            drop(rayon::broadcast(project));
            let invalid = first_invalid.load(AtomicOrdering::Relaxed);
            if invalid != usize::MAX {
                return Err(PointCloudError::NonFiniteBatchQuery { index: invalid });
            }
            let length = storage.len();
            let capacity = storage.capacity();
            let pointer = storage.as_mut_ptr().cast::<PointProjection>();
            std::mem::forget(storage);
            // SAFETY: the joined broadcast initialized every element exactly
            // once, and `MaybeUninit<T>` has the same layout as `T`.
            return Ok(unsafe { Vec::from_raw_parts(pointer, length, capacity) });
        }
        validate_batch(queries)?;
        Ok(queries
            .iter()
            .map(|&query| self.nearest_projection_unchecked(query))
            .collect())
    }

    /// Returns one nearest source sample for every query in source order.
    /// Unlike `knn_batch(queries, 1)`, this specialized path has one flat
    /// output allocation and does not construct a one-element heap or vector
    /// for each query.
    pub fn nearest_batch(&self, queries: &[Vec3]) -> PointCloudResult<Vec<PointNeighbor>> {
        validate_batch(queries)?;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if queries.len() >= PARALLEL_BATCH_THRESHOLD {
            return Ok(queries
                .par_iter()
                .map(|&query| self.nearest_unchecked(query.as_dvec3()))
                .collect());
        }
        Ok(queries
            .iter()
            .map(|&query| self.nearest_unchecked(query.as_dvec3()))
            .collect())
    }

    /// Returns at most `k` neighbors sorted by increasing `(distance, index)`.
    /// `k == 0` returns an empty vector without traversing the tree.
    pub fn knn(&self, query: Vec3, k: usize) -> PointCloudResult<Vec<PointNeighbor>> {
        validate_query(query)?;
        Ok(self.knn_unchecked::<false>(query.as_dvec3(), k, None, 1.0))
    }

    /// Returns every sample at or inside `radius`, sorted by increasing
    /// `(distance, index)`. A zero radius therefore returns every exact
    /// duplicate at the query position.
    pub fn within_radius(&self, query: Vec3, radius: f64) -> PointCloudResult<Vec<PointNeighbor>> {
        validate_query(query)?;
        validate_radius(radius)?;
        Ok(self.radius_unchecked::<false>(query.as_dvec3(), radius, 1.0))
    }

    /// Count other source samples in a positive radius without allocating or
    /// sorting a neighbor vector. The caller validates the radius and index.
    pub(crate) fn count_other_samples_within_radius(&self, index: usize, radius: f64) -> u32 {
        debug_assert!(index < self.len() && radius.is_finite() && radius > 0.0);
        let query = self.data.points[index].as_dvec3();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.data.bound_axes.is_some() {
            // SAFETY: the axis layout is built only after AVX2 detection and
            // retained by this immutable point cloud.
            return unsafe {
                search_radius_count_bounds_avx2(&self.data, 0, query, radius * radius) - 1
            };
        }
        if self.data.bound_points.is_some() {
            search_radius_count_bounds::<true>(&self.data, 0, query, radius * radius) - 1
        } else {
            search_radius_count_bounds::<false>(&self.data, 0, query, radius * radius) - 1
        }
    }

    /// Deterministic native/threaded-Wasm parallel kNN batch. Validation is
    /// performed in source order before dispatch so an error index is stable.
    pub fn knn_batch(
        &self,
        queries: &[Vec3],
        k: usize,
    ) -> PointCloudResult<Vec<Vec<PointNeighbor>>> {
        validate_batch(queries)?;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if queries.len() >= PARALLEL_BATCH_THRESHOLD {
            return Ok(queries
                .par_iter()
                .map(|&query| self.knn_unchecked::<false>(query.as_dvec3(), k, None, 1.0))
                .collect());
        }
        Ok(queries
            .iter()
            .map(|&query| self.knn_unchecked::<false>(query.as_dvec3(), k, None, 1.0))
            .collect())
    }

    /// Deterministic native/threaded-Wasm parallel radius batch.
    pub fn within_radius_batch(
        &self,
        queries: &[Vec3],
        radius: f64,
    ) -> PointCloudResult<Vec<Vec<PointNeighbor>>> {
        validate_batch(queries)?;
        validate_radius(radius)?;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if queries.len() >= PARALLEL_BATCH_THRESHOLD {
            return Ok(queries
                .par_iter()
                .map(|&query| self.radius_unchecked::<false>(query.as_dvec3(), radius, 1.0))
                .collect());
        }
        Ok(queries
            .iter()
            .map(|&query| self.radius_unchecked::<false>(query.as_dvec3(), radius, 1.0))
            .collect())
    }

    /// Estimates one PCA normal per indexed point. No graph propagation or
    /// manifold orientation is inferred; sign semantics come only from
    /// [`NormalOrientation`].
    pub fn estimate_normals(
        &self,
        options: NormalEstimationOptions,
    ) -> PointCloudResult<NormalEstimationReport> {
        validate_orientation(options.orientation)?;
        let effective_neighbors = options.neighbor_count.min(self.len().saturating_sub(1));

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let samples = if self.len() >= PARALLEL_BATCH_THRESHOLD {
            (0..self.len())
                .into_par_iter()
                .map(|index| self.estimate_normal(index, options, effective_neighbors))
                .collect::<Vec<_>>()
        } else {
            (0..self.len())
                .map(|index| self.estimate_normal(index, options, effective_neighbors))
                .collect::<Vec<_>>()
        };
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let samples = (0..self.len())
            .map(|index| self.estimate_normal(index, options, effective_neighbors))
            .collect::<Vec<_>>();

        let mut report = NormalEstimationReport {
            samples,
            requested_neighbors: options.neighbor_count,
            effective_neighbors,
            valid_count: 0,
            insufficient_count: 0,
            coincident_count: 0,
            collinear_count: 0,
            ambiguous_count: 0,
        };
        for sample in &report.samples {
            match sample.quality {
                NormalQuality::Valid => report.valid_count += 1,
                NormalQuality::InsufficientNeighbors => report.insufficient_count += 1,
                NormalQuality::CoincidentNeighborhood => report.coincident_count += 1,
                NormalQuality::CollinearNeighborhood => report.collinear_count += 1,
                NormalQuality::AmbiguousNeighborhood => report.ambiguous_count += 1,
            }
        }
        Ok(report)
    }

    /// Computes one-sided distances from every cloud sample to a triangle
    /// mesh. The mesh query handles open, non-manifold, and degenerate triangle
    /// soups without changing them. Ordinary queries use the cached mesh
    /// acceleration for an initial candidate, then a deterministic f64 BVH
    /// certifies the globally closest triangle. This prevents an f32 coarse
    /// tie from hiding a better triangle after f64 refinement.
    pub fn distances_to_mesh(&self, query: &MeshQuery) -> PointMeshDistanceReport {
        if query.mesh().triangle_count() == 0 {
            return empty_mesh_distance_report(self.points().iter().map(|point| point.as_dvec3()));
        }
        let refinement = MeshProjectionTreeF64::new(query.mesh(), Mat4::IDENTITY);
        let closest = query.closest_points(self.points());
        distance_report(
            self.points()
                .iter()
                .copied()
                .zip(closest)
                .enumerate()
                .map(|(point_index, (point, closest))| PointMeshDistance {
                    point_index: point_index as u32,
                    point: point.as_dvec3(),
                    ..refine_mesh_projection(point.as_dvec3(), closest, &refinement)
                })
                .collect(),
        )
    }

    /// Point-cloud-to-mesh distance against a transformed cached mesh query.
    pub fn distances_to_mesh_instance(
        &self,
        query: MeshQueryInstance<'_>,
    ) -> PointMeshDistanceReport {
        if query.query().mesh().triangle_count() == 0 {
            return empty_mesh_distance_report(self.points().iter().map(|point| point.as_dvec3()));
        }
        let refinement = MeshProjectionTreeF64::new(query.query().mesh(), query.transform());
        let samples = map_points_to_mesh(self.points(), |point| {
            refine_mesh_projection(point.as_dvec3(), query.closest_point(point), &refinement)
        });
        distance_report(samples)
    }

    fn knn_unchecked<const SCALE_DISTANCE: bool>(
        &self,
        query: DVec3,
        k: usize,
        excluded_index: Option<u32>,
        distance_scale_squared: f64,
    ) -> Vec<PointNeighbor> {
        let requested = k.min(self.len() - usize::from(excluded_index.is_some()));
        if requested == 0 {
            return Vec::new();
        }
        let mut heap = BinaryHeap::with_capacity(requested);
        search_knn_bounds::<SCALE_DISTANCE>(
            &self.data,
            0,
            query,
            requested,
            excluded_index,
            distance_scale_squared,
            &mut heap,
        );
        let mut result = heap
            .into_vec()
            .into_iter()
            .map(|candidate| PointNeighbor {
                index: candidate.index,
                position: self.data.points[candidate.index as usize].as_dvec3(),
                distance_squared: candidate.distance_squared,
            })
            .collect::<Vec<_>>();
        sort_neighbors(&mut result);
        result
    }

    fn nearest_unchecked(&self, query: DVec3) -> PointNeighbor {
        let mut best = Candidate {
            distance_squared: f64::INFINITY,
            index: u32::MAX,
        };
        search_nearest_bounds(&self.data, 0, query, &mut best);
        PointNeighbor {
            index: best.index,
            position: self.data.points[best.index as usize].as_dvec3(),
            distance_squared: best.distance_squared,
        }
    }

    fn nearest_projection_unchecked(&self, query: Vec3) -> PointProjection {
        let mut best = ProjectionCandidate {
            distance_squared: f32::INFINITY,
            index: u32::MAX,
        };
        search_nearest_projection_bounds(&self.data, 0, query, &mut best);
        if !best.distance_squared.is_finite() {
            let mut wide = Candidate {
                distance_squared: f64::INFINITY,
                index: u32::MAX,
            };
            search_nearest_bounds(&self.data, 0, query.as_dvec3(), &mut wide);
            return PointProjection {
                index: wide.index,
                distance_squared: wide.distance_squared as f32,
            };
        }
        PointProjection {
            index: best.index,
            distance_squared: best.distance_squared,
        }
    }

    fn radius_unchecked<const SCALE_DISTANCE: bool>(
        &self,
        query: DVec3,
        radius: f64,
        distance_scale_squared: f64,
    ) -> Vec<PointNeighbor> {
        let radius_squared = radius * radius;
        let mut result = Vec::new();
        search_radius_bounds::<SCALE_DISTANCE>(
            &self.data,
            0,
            query,
            radius_squared,
            distance_scale_squared,
            &mut result,
        );
        sort_neighbors(&mut result);
        result
    }

    fn estimate_normal(
        &self,
        index: usize,
        options: NormalEstimationOptions,
        effective_neighbors: usize,
    ) -> EstimatedNormal {
        if effective_neighbors < 2 {
            return invalid_normal(NormalQuality::InsufficientNeighbors, [0.0; 3]);
        }
        let anchor = self.data.points[index];
        let neighbors = self.knn_unchecked::<false>(
            anchor.as_dvec3(),
            effective_neighbors,
            Some(index as u32),
            1.0,
        );

        let count = neighbors.len() + 1;
        let mut mean = anchor.as_dvec3();
        for neighbor in &neighbors {
            mean += neighbor.position;
        }
        mean /= count as f64;

        let mut covariance = [[0.0_f64; 3]; 3];
        add_covariance(&mut covariance, anchor.as_dvec3() - mean);
        for neighbor in &neighbors {
            add_covariance(&mut covariance, neighbor.position - mean);
        }
        let inverse_count = 1.0 / count as f64;
        for row in &mut covariance {
            for value in row {
                *value *= inverse_count;
            }
        }

        let (eigenvalues, eigenvectors) = symmetric_eigen(covariance);
        let largest = eigenvalues[2].max(0.0);
        if largest == 0.0 {
            return invalid_normal(NormalQuality::CoincidentNeighborhood, eigenvalues);
        }
        if eigenvalues[1].max(0.0) <= largest * NORMAL_RANK_TOLERANCE {
            return invalid_normal(NormalQuality::CollinearNeighborhood, eigenvalues);
        }
        let smallest = eigenvalues[0].max(0.0);
        let middle = eigenvalues[1].max(0.0);
        if middle - smallest <= largest * NORMAL_EIGENGAP_TOLERANCE {
            return invalid_normal(NormalQuality::AmbiguousNeighborhood, eigenvalues);
        }

        let mut normal = Vec3::new(
            eigenvectors[0][0] as f32,
            eigenvectors[1][0] as f32,
            eigenvectors[2][0] as f32,
        )
        .normalize_or_zero();
        if normal == Vec3::ZERO {
            return invalid_normal(NormalQuality::CollinearNeighborhood, eigenvalues);
        }
        normal = orient_normal(normal, anchor, options.orientation);
        EstimatedNormal {
            normal,
            eigenvalues,
            rms_plane_distance: eigenvalues[0].max(0.0).sqrt(),
            quality: NormalQuality::Valid,
        }
    }
}

impl<'a> PointCloudInstance<'a> {
    fn new(cloud: &'a PointCloud, transform: Mat4) -> PointCloudResult<Self> {
        if !transform.is_finite()
            || transform.x_axis.w != 0.0
            || transform.y_axis.w != 0.0
            || transform.z_axis.w != 0.0
            || transform.w_axis.w != 1.0
        {
            return Err(PointCloudError::UnsupportedTransform);
        }
        let x = transform.x_axis.truncate().as_dvec3();
        let y = transform.y_axis.truncate().as_dvec3();
        let z = transform.z_axis.truncate().as_dvec3();
        let lengths = [x.length(), y.length(), z.length()];
        let minimum_length = lengths.into_iter().fold(f64::INFINITY, f64::min);
        let maximum_length = lengths.into_iter().fold(0.0_f64, f64::max);
        let uniform_scale = lengths.into_iter().sum::<f64>() / 3.0;
        let relative_condition = maximum_length / minimum_length;
        let normalized_xy = x.dot(y).abs() / (lengths[0] * lengths[1]);
        let normalized_xz = x.dot(z).abs() / (lengths[0] * lengths[2]);
        let normalized_yz = y.dot(z).abs() / (lengths[1] * lengths[2]);
        if !minimum_length.is_finite()
            || minimum_length <= 0.0
            || !maximum_length.is_finite()
            || !uniform_scale.is_finite()
            || uniform_scale <= 0.0
            || !relative_condition.is_finite()
            || relative_condition > 1.0 + SIMILARITY_SCALE_SPREAD_TOLERANCE
            || normalized_xy > SIMILARITY_ORTHOGONALITY_TOLERANCE
            || normalized_xz > SIMILARITY_ORTHOGONALITY_TOLERANCE
            || normalized_yz > SIMILARITY_ORTHOGONALITY_TOLERANCE
        {
            return Err(PointCloudError::UnsupportedTransform);
        }
        let determinant = x.dot(y.cross(z));
        if !determinant.is_finite() || determinant == 0.0 {
            return Err(PointCloudError::UnsupportedTransform);
        }

        // Project the tiny f32 matrix-construction error of an accepted
        // similarity onto one exact f64 orthonormal basis. Queries, positions,
        // and distances all use this same effective transform. Deliberate
        // non-uniform scale or shear is rejected by the tight relative test
        // above instead of silently changing the world-space metric.
        let unit_x = x / lengths[0];
        let y_rejected = y - unit_x * unit_x.dot(y);
        let y_length = y_rejected.length();
        if !y_length.is_finite() || y_length == 0.0 {
            return Err(PointCloudError::UnsupportedTransform);
        }
        let handedness = determinant.signum();
        let mut unit_y = y_rejected / y_length;
        let mut unit_z = unit_x.cross(unit_y) * handedness;
        unit_z = unit_z.normalize_or_zero();
        unit_y = (unit_z.cross(unit_x) * handedness).normalize_or_zero();
        if unit_y == DVec3::ZERO || unit_z == DVec3::ZERO {
            return Err(PointCloudError::UnsupportedTransform);
        }
        let basis = [unit_x, unit_y, unit_z];
        let translation = transform.w_axis.truncate().as_dvec3();
        let effective_transform = Mat4::from_cols(
            (basis[0] * uniform_scale).as_vec3().extend(0.0),
            (basis[1] * uniform_scale).as_vec3().extend(0.0),
            (basis[2] * uniform_scale).as_vec3().extend(0.0),
            translation.as_vec3().extend(1.0),
        );
        if !effective_transform.is_finite() {
            return Err(PointCloudError::UnsupportedTransform);
        }
        let world_bounds = cloud.statistics().bounds.transformed(effective_transform);
        if !world_bounds.min.is_finite() || !world_bounds.max.is_finite() {
            return Err(PointCloudError::UnsupportedTransform);
        }
        Ok(Self {
            cloud,
            transform: effective_transform,
            basis,
            translation,
            uniform_scale,
        })
    }

    pub const fn cloud(self) -> &'a PointCloud {
        self.cloud
    }

    pub const fn transform(self) -> Mat4 {
        self.transform
    }

    pub const fn uniform_scale(self) -> f64 {
        self.uniform_scale
    }

    /// Applies the effective projected similarity without rounding the result
    /// back to f32. This is the same path used for returned neighbor positions.
    pub fn transform_point(self, local_point: Vec3) -> DVec3 {
        self.transform_point_dvec(local_point.as_dvec3())
    }

    pub fn nearest(self, world_query: Vec3) -> PointCloudResult<PointNeighbor> {
        Ok(self.knn(world_query, 1)?.pop().expect("non-empty cloud"))
    }

    pub fn knn(self, world_query: Vec3, k: usize) -> PointCloudResult<Vec<PointNeighbor>> {
        validate_query(world_query)?;
        Ok(self.knn_world_unchecked(world_query, k))
    }

    pub fn within_radius(
        self,
        world_query: Vec3,
        world_radius: f64,
    ) -> PointCloudResult<Vec<PointNeighbor>> {
        validate_query(world_query)?;
        validate_radius(world_radius)?;
        Ok(self.radius_world_unchecked(world_query, world_radius))
    }

    /// Batched world-space kNN without rebuilding or transforming the source
    /// cloud. Results retain input query order and source-index tie ordering.
    pub fn knn_batch(
        self,
        world_queries: &[Vec3],
        k: usize,
    ) -> PointCloudResult<Vec<Vec<PointNeighbor>>> {
        validate_batch(world_queries)?;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if world_queries.len() >= PARALLEL_BATCH_THRESHOLD {
            return Ok(world_queries
                .par_iter()
                .map(|&query| self.knn_world_unchecked(query, k))
                .collect());
        }
        Ok(world_queries
            .iter()
            .map(|&query| self.knn_world_unchecked(query, k))
            .collect())
    }

    /// Batched world-space inclusive radius search over the cached local tree.
    pub fn within_radius_batch(
        self,
        world_queries: &[Vec3],
        world_radius: f64,
    ) -> PointCloudResult<Vec<Vec<PointNeighbor>>> {
        validate_batch(world_queries)?;
        validate_radius(world_radius)?;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if world_queries.len() >= PARALLEL_BATCH_THRESHOLD {
            return Ok(world_queries
                .par_iter()
                .map(|&query| self.radius_world_unchecked(query, world_radius))
                .collect());
        }
        Ok(world_queries
            .iter()
            .map(|&query| self.radius_world_unchecked(query, world_radius))
            .collect())
    }

    pub fn distances_to_mesh(self, query: &MeshQuery) -> PointMeshDistanceReport {
        let precise_points = self
            .cloud
            .points()
            .iter()
            .map(|&point| self.transform_point(point))
            .collect::<Vec<_>>();
        if query.mesh().triangle_count() == 0 {
            return empty_mesh_distance_report(precise_points.iter().copied());
        }
        let coarse_points = precise_points
            .iter()
            .map(|point| point.as_vec3())
            .collect::<Vec<_>>();
        let refinement = MeshProjectionTreeF64::new(query.mesh(), Mat4::IDENTITY);
        let closest = query.closest_points(&coarse_points);
        distance_report(
            precise_points
                .into_iter()
                .zip(closest)
                .enumerate()
                .map(|(point_index, (point, closest))| PointMeshDistance {
                    point_index: point_index as u32,
                    point,
                    ..refine_mesh_projection(point, closest, &refinement)
                })
                .collect(),
        )
    }

    fn knn_world_unchecked(self, world_query: Vec3, k: usize) -> Vec<PointNeighbor> {
        let local_query = self.local_query_dvec(world_query.as_dvec3());
        let distance_scale_squared = self.uniform_scale * self.uniform_scale;
        let mut neighbors = self
            .cloud
            .knn_unchecked::<true>(local_query, k, None, distance_scale_squared)
            .into_iter()
            .map(|neighbor| self.world_neighbor(neighbor))
            .collect::<Vec<_>>();
        sort_neighbors(&mut neighbors);
        neighbors
    }

    fn radius_world_unchecked(self, world_query: Vec3, world_radius: f64) -> Vec<PointNeighbor> {
        let world_query = world_query.as_dvec3();
        let local_query = self.local_query_dvec(world_query);
        let distance_scale_squared = self.uniform_scale * self.uniform_scale;
        let mut neighbors = self
            .cloud
            .radius_unchecked::<true>(local_query, world_radius, distance_scale_squared)
            .into_iter()
            .map(|neighbor| self.world_neighbor(neighbor))
            .collect::<Vec<_>>();
        sort_neighbors(&mut neighbors);
        neighbors
    }

    fn local_query_dvec(self, world_query: DVec3) -> DVec3 {
        let delta = world_query - self.translation;
        DVec3::new(
            delta.dot(self.basis[0]),
            delta.dot(self.basis[1]),
            delta.dot(self.basis[2]),
        ) / self.uniform_scale
    }

    fn transform_point_dvec(self, local_point: DVec3) -> DVec3 {
        self.translation
            + self.basis[0] * (local_point.x * self.uniform_scale)
            + self.basis[1] * (local_point.y * self.uniform_scale)
            + self.basis[2] * (local_point.z * self.uniform_scale)
    }

    fn world_neighbor(self, mut neighbor: PointNeighbor) -> PointNeighbor {
        neighbor.position = self.transform_point_dvec(neighbor.position);
        neighbor
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    distance_squared: f64,
    index: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance_squared.to_bits() == other.distance_squared.to_bits()
            && self.index == other.index
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance_squared
            .total_cmp(&other.distance_squared)
            .then_with(|| self.index.cmp(&other.index))
    }
}

#[derive(Clone, Copy, Debug)]
struct ProjectionCandidate {
    distance_squared: f32,
    index: u32,
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
#[derive(Clone, Copy)]
struct ProjectionOutput(*mut MaybeUninit<PointProjection>);

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
// SAFETY: the batch broadcast partitions the output into disjoint ranges and
// joins every worker before the allocation is inspected or moved.
unsafe impl Send for ProjectionOutput {}
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
// SAFETY: every output index has exactly one writer during the joined batch.
unsafe impl Sync for ProjectionOutput {}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
impl ProjectionOutput {
    unsafe fn write(self, index: usize, value: PointProjection) {
        // SAFETY: callers assign each in-bounds index to exactly one worker.
        unsafe {
            self.0.add(index).write(MaybeUninit::new(value));
        }
    }
}

impl ProjectionCandidate {
    #[inline]
    fn precedes(self, other: Self) -> bool {
        self.distance_squared < other.distance_squared
            || (self.distance_squared == other.distance_squared && self.index < other.index)
    }
}

fn build_bound_tree(
    points: &[Vec3],
    indices: &mut [u32],
    nodes: &mut Vec<BoundKdNode>,
    leaf_indices: &mut Vec<u32>,
) -> u32 {
    debug_assert!(!indices.is_empty());
    let (axis, bounds) = point_bounds_and_axis(points, indices);
    let node_index = nodes.len() as u32;
    nodes.push(BoundKdNode::leaf(bounds, 0, 1));

    if indices.len() <= POINT_BOUNDS_LEAF_SIZE {
        let start = leaf_indices.len() as u32;
        leaf_indices.extend_from_slice(indices);
        nodes[node_index as usize] = BoundKdNode::leaf(bounds, start, indices.len() as u32);
        return node_index;
    }

    let middle = indices.len() / 2;
    indices.select_nth_unstable_by(middle, |&a, &b| {
        component(points[a as usize], axis)
            .total_cmp(&component(points[b as usize], axis))
            .then_with(|| a.cmp(&b))
    });
    let (left, right) = indices.split_at_mut(middle);
    let left_node = build_bound_tree(points, left, nodes, leaf_indices);
    let right_node = build_bound_tree(points, right, nodes, leaf_indices);
    nodes[node_index as usize] = BoundKdNode::internal(bounds, left_node, right_node);
    node_index
}

fn point_bounds_and_axis(points: &[Vec3], indices: &[u32]) -> (usize, PointBounds) {
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    for &index in indices {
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
    (axis, PointBounds { minimum, maximum })
}

fn search_knn_bounds<const SCALE_DISTANCE: bool>(
    data: &PointCloudData,
    node_index: u32,
    query: DVec3,
    k: usize,
    excluded_index: Option<u32>,
    distance_scale_squared: f64,
    heap: &mut BinaryHeap<Candidate>,
) {
    let node = data.bound_nodes[node_index as usize];
    if let Some((start, count)) = node.leaf_range() {
        for &point_index in &data.bound_indices[start..start + count] {
            if excluded_index != Some(point_index) {
                let candidate = Candidate {
                    distance_squared: scale_query_distance::<SCALE_DISTANCE>(
                        distance_squared_f64(query, data.points[point_index as usize]),
                        distance_scale_squared,
                    ),
                    index: point_index,
                };
                if heap.len() < k {
                    heap.push(candidate);
                } else if heap.peek().is_some_and(|worst| candidate < *worst) {
                    heap.pop();
                    heap.push(candidate);
                }
            }
        }
        return;
    }

    let [(near, near_distance), (far, far_distance)] = ordered_point_children(data, node, query);
    let mut worst = heap_worst_distance(heap, k);
    if near != NO_NODE
        && scale_query_distance::<SCALE_DISTANCE>(near_distance, distance_scale_squared) <= worst
    {
        search_knn_bounds::<SCALE_DISTANCE>(
            data,
            near,
            query,
            k,
            excluded_index,
            distance_scale_squared,
            heap,
        );
        worst = heap_worst_distance(heap, k);
    }
    if far != NO_NODE
        && scale_query_distance::<SCALE_DISTANCE>(far_distance, distance_scale_squared) <= worst
    {
        search_knn_bounds::<SCALE_DISTANCE>(
            data,
            far,
            query,
            k,
            excluded_index,
            distance_scale_squared,
            heap,
        );
    }
}

fn search_nearest_bounds(
    data: &PointCloudData,
    node_index: u32,
    query: DVec3,
    best: &mut Candidate,
) {
    let node = data.bound_nodes[node_index as usize];
    if let Some((start, count)) = node.leaf_range() {
        for &point_index in &data.bound_indices[start..start + count] {
            let candidate = Candidate {
                distance_squared: distance_squared_f64(query, data.points[point_index as usize]),
                index: point_index,
            };
            if candidate < *best {
                *best = candidate;
            }
        }
        return;
    }

    let [(near, near_distance), (far, far_distance)] = ordered_point_children(data, node, query);
    if near != NO_NODE && near_distance <= best.distance_squared {
        search_nearest_bounds(data, near, query, best);
    }
    if far != NO_NODE && far_distance <= best.distance_squared {
        search_nearest_bounds(data, far, query, best);
    }
}

fn search_nearest_projection_bounds(
    data: &PointCloudData,
    node_index: u32,
    query: Vec3,
    best: &mut ProjectionCandidate,
) {
    // The tree is balanced by median splits, so even the u32 point-count
    // limit fits comfortably in this stack. Iteration removes recursive call
    // overhead from the compact high-throughput path and lets a better result
    // prune deferred siblings before they are visited.
    let mut stack = [(0_u32, 0.0_f32); 32];
    stack[0] = (node_index, 0.0);
    let mut stack_len = 1;

    while stack_len != 0 {
        stack_len -= 1;
        let (current, lower_bound) = stack[stack_len];
        if !projection_bound_can_improve(lower_bound, best.distance_squared) {
            continue;
        }

        let node = data.bound_nodes[current as usize];
        if let Some((start, count)) = node.leaf_range() {
            for &point_index in &data.bound_indices[start..start + count] {
                let delta = query - data.points[point_index as usize];
                let candidate = ProjectionCandidate {
                    distance_squared: delta.length_squared(),
                    index: point_index,
                };
                if candidate.precedes(*best) {
                    *best = candidate;
                }
            }
            continue;
        }

        let [(near, near_distance), (far, far_distance)] =
            ordered_projection_children(data, node, query);
        debug_assert!(stack_len + 2 <= stack.len());
        stack[stack_len] = (far, far_distance);
        stack[stack_len + 1] = (near, near_distance);
        stack_len += 2;
    }
}

fn search_radius_bounds<const SCALE_DISTANCE: bool>(
    data: &PointCloudData,
    node_index: u32,
    query: DVec3,
    radius_squared: f64,
    distance_scale_squared: f64,
    result: &mut Vec<PointNeighbor>,
) {
    let node = data.bound_nodes[node_index as usize];
    if let Some((start, count)) = node.leaf_range() {
        for &point_index in &data.bound_indices[start..start + count] {
            let point = data.points[point_index as usize];
            let distance_squared = scale_query_distance::<SCALE_DISTANCE>(
                distance_squared_f64(query, point),
                distance_scale_squared,
            );
            if distance_squared <= radius_squared {
                result.push(PointNeighbor {
                    index: point_index,
                    position: point.as_dvec3(),
                    distance_squared,
                });
            }
        }
        return;
    }

    let [(near, near_distance), (far, far_distance)] = ordered_point_children(data, node, query);
    if near != NO_NODE
        && scale_query_distance::<SCALE_DISTANCE>(near_distance, distance_scale_squared)
            <= radius_squared
    {
        search_radius_bounds::<SCALE_DISTANCE>(
            data,
            near,
            query,
            radius_squared,
            distance_scale_squared,
            result,
        );
    }
    if far != NO_NODE
        && scale_query_distance::<SCALE_DISTANCE>(far_distance, distance_scale_squared)
            <= radius_squared
    {
        search_radius_bounds::<SCALE_DISTANCE>(
            data,
            far,
            query,
            radius_squared,
            distance_scale_squared,
            result,
        );
    }
}

fn search_radius_count_bounds<const PACKED: bool>(
    data: &PointCloudData,
    node_index: u32,
    query: DVec3,
    radius_squared: f64,
) -> u32 {
    let node = data.bound_nodes[node_index as usize];
    if let Some((start, count)) = node.leaf_range() {
        if PACKED {
            return data
                .bound_points
                .as_ref()
                .expect("packed points were prepared")[start..start + count]
                .iter()
                .filter(|&&point| distance_squared_f64(query, point) <= radius_squared)
                .count() as u32;
        }
        return data.bound_indices[start..start + count]
            .iter()
            .filter(|&&point_index| {
                distance_squared_f64(query, data.points[point_index as usize]) <= radius_squared
            })
            .count() as u32;
    }
    // Counting needs every admitted child, so distance ordering is wasted
    // work; visit each subtree directly and preserve the same AABB gate.
    let left = node.left_or_start;
    let right = node.right_or_count;
    let mut count = 0;
    if left != NO_NODE && point_subtree_distance_squared(data, left, query) <= radius_squared {
        count += search_radius_count_bounds::<PACKED>(data, left, query, radius_squared);
    }
    if right != NO_NODE && point_subtree_distance_squared(data, right, query) <= radius_squared {
        count += search_radius_count_bounds::<PACKED>(data, right, query, radius_squared);
    }
    count
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn search_radius_count_bounds_avx2(
    data: &PointCloudData,
    node_index: u32,
    query: DVec3,
    radius_squared: f64,
) -> u32 {
    let node = data.bound_nodes[node_index as usize];
    if let Some((start, count)) = node.leaf_range() {
        let axes = data.bound_axes.as_ref().expect("AVX2 axes were prepared");
        // SAFETY: this function is entered only after runtime AVX2 detection.
        return unsafe {
            count_radius_leaf_avx2(
                &axes.x[start..start + count],
                &axes.y[start..start + count],
                &axes.z[start..start + count],
                query,
                radius_squared,
            )
        };
    }
    let left = node.left_or_start;
    let right = node.right_or_count;
    let mut count = 0;
    if left != NO_NODE && point_subtree_distance_squared(data, left, query) <= radius_squared {
        // SAFETY: recursive calls retain the same detected CPU feature.
        count += unsafe { search_radius_count_bounds_avx2(data, left, query, radius_squared) };
    }
    if right != NO_NODE && point_subtree_distance_squared(data, right, query) <= radius_squared {
        // SAFETY: recursive calls retain the same detected CPU feature.
        count += unsafe { search_radius_count_bounds_avx2(data, right, query, radius_squared) };
    }
    count
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn count_radius_leaf_avx2(
    x: &[f32],
    y: &[f32],
    z: &[f32],
    query: DVec3,
    radius_squared: f64,
) -> u32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert_eq!(x.len(), y.len());
    debug_assert_eq!(x.len(), z.len());
    let qx = _mm256_set1_pd(query.x);
    let qy = _mm256_set1_pd(query.y);
    let qz = _mm256_set1_pd(query.z);
    let radius = _mm256_set1_pd(radius_squared);
    let mut count = 0;
    for offset in (0..x.len() / 4 * 4).step_by(4) {
        // SAFETY: offset is within each equally sized packed axis slice.
        let px = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(x.as_ptr().add(offset))) };
        let py = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(y.as_ptr().add(offset))) };
        let pz = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(z.as_ptr().add(offset))) };
        let dx = _mm256_sub_pd(qx, px);
        let dy = _mm256_sub_pd(qy, py);
        let dz = _mm256_sub_pd(qz, pz);
        let squared = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
            _mm256_mul_pd(dz, dz),
        );
        count +=
            (_mm256_movemask_pd(_mm256_cmp_pd(squared, radius, _CMP_LE_OQ)) as u32).count_ones();
    }
    for index in (x.len() / 4 * 4)..x.len() {
        let dx = query.x - f64::from(x[index]);
        let dy = query.y - f64::from(y[index]);
        let dz = query.z - f64::from(z[index]);
        count += u32::from(dx * dx + dy * dy + dz * dz <= radius_squared);
    }
    count
}

#[inline]
fn heap_worst_distance(heap: &BinaryHeap<Candidate>, k: usize) -> f64 {
    if heap.len() < k {
        f64::INFINITY
    } else {
        heap.peek()
            .map_or(f64::INFINITY, |candidate| candidate.distance_squared)
    }
}

#[inline]
fn ordered_point_children(
    data: &PointCloudData,
    node: BoundKdNode,
    query: DVec3,
) -> [(u32, f64); 2] {
    debug_assert!(node.leaf_range().is_none());
    let left_distance = point_subtree_distance_squared(data, node.left_or_start, query);
    let right_distance = point_subtree_distance_squared(data, node.right_or_count, query);
    if left_distance <= right_distance {
        [
            (node.left_or_start, left_distance),
            (node.right_or_count, right_distance),
        ]
    } else {
        [
            (node.right_or_count, right_distance),
            (node.left_or_start, left_distance),
        ]
    }
}

#[inline]
fn ordered_projection_children(
    data: &PointCloudData,
    node: BoundKdNode,
    query: Vec3,
) -> [(u32, f32); 2] {
    debug_assert!(node.leaf_range().is_none());
    let left_distance = point_subtree_distance_squared_f32(data, node.left_or_start, query);
    let right_distance = point_subtree_distance_squared_f32(data, node.right_or_count, query);
    if left_distance <= right_distance {
        [
            (node.left_or_start, left_distance),
            (node.right_or_count, right_distance),
        ]
    } else {
        [
            (node.right_or_count, right_distance),
            (node.left_or_start, left_distance),
        ]
    }
}

#[inline]
fn point_subtree_distance_squared_f32(data: &PointCloudData, node: u32, query: Vec3) -> f32 {
    let bounds = data.bound_nodes[node as usize].bounds;
    let closest = query.clamp(bounds.minimum, bounds.maximum);
    (query - closest).length_squared()
}

#[inline]
fn projection_bound_can_improve(bound: f32, best: f32) -> bool {
    if !best.is_finite() {
        return true;
    }
    let rounding_margin = best.abs() * (16.0 * f32::EPSILON) + f32::MIN_POSITIVE;
    bound <= best + rounding_margin
}

#[inline]
fn point_subtree_distance_squared(data: &PointCloudData, node: u32, query: DVec3) -> f64 {
    if node == NO_NODE {
        return f64::INFINITY;
    }
    let bounds = data.bound_nodes[node as usize].bounds;
    let minimum = bounds.minimum.as_dvec3();
    let maximum = bounds.maximum.as_dvec3();
    let delta = DVec3::new(
        if query.x < minimum.x {
            minimum.x - query.x
        } else if query.x > maximum.x {
            query.x - maximum.x
        } else {
            0.0
        },
        if query.y < minimum.y {
            minimum.y - query.y
        } else if query.y > maximum.y {
            query.y - maximum.y
        } else {
            0.0
        },
        if query.z < minimum.z {
            minimum.z - query.z
        } else if query.z > maximum.z {
            query.z - maximum.z
        } else {
            0.0
        },
    );
    delta.length_squared()
}

#[inline]
fn scale_query_distance<const SCALE_DISTANCE: bool>(
    distance_squared: f64,
    distance_scale_squared: f64,
) -> f64 {
    if SCALE_DISTANCE {
        distance_squared * distance_scale_squared
    } else {
        distance_squared
    }
}

#[derive(Clone, Copy)]
struct MeshProjectionF64 {
    closest: ClosestPoint,
    position: DVec3,
    distance_squared: f64,
}

#[derive(Clone, Copy)]
struct MeshTriangleF64 {
    index: u32,
    a: DVec3,
    b: DVec3,
    c: DVec3,
    centroid: DVec3,
}

#[derive(Clone, Copy)]
struct MeshProjectionNodeF64 {
    start: u32,
    count: u32,
    left: u32,
    right: u32,
    minimum: DVec3,
    maximum: DVec3,
}

struct MeshProjectionTreeF64 {
    triangles: Box<[MeshTriangleF64]>,
    source_to_storage: Box<[u32]>,
    nodes: Box<[MeshProjectionNodeF64]>,
    root: u32,
}

impl MeshProjectionTreeF64 {
    fn new(mesh: &Mesh, transform: Mat4) -> Self {
        debug_assert!(mesh.triangle_count() > 0);
        let mut triangles = (0..mesh.triangle_count())
            .map(|triangle| {
                let [a, b, c] = mesh.triangle_vertices(triangle as u32);
                let a = transform_point_f64(transform, a);
                let b = transform_point_f64(transform, b);
                let c = transform_point_f64(transform, c);
                MeshTriangleF64 {
                    index: triangle as u32,
                    a,
                    b,
                    c,
                    centroid: (a + b + c) / 3.0,
                }
            })
            .collect::<Vec<_>>();
        let node_capacity = triangles
            .len()
            .div_ceil(MESH_PROJECTION_LEAF_SIZE)
            .saturating_mul(2)
            .saturating_sub(1);
        let mut nodes = Vec::with_capacity(node_capacity);
        let root = build_mesh_projection_tree(&mut triangles, 0, &mut nodes);
        let mut source_to_storage = vec![0_u32; triangles.len()];
        for (storage, triangle) in triangles.iter().enumerate() {
            source_to_storage[triangle.index as usize] = storage as u32;
        }
        Self {
            triangles: triangles.into_boxed_slice(),
            source_to_storage: source_to_storage.into_boxed_slice(),
            nodes: nodes.into_boxed_slice(),
            root,
        }
    }

    fn closest(&self, point: DVec3, coarse: ClosestPoint) -> MeshProjectionF64 {
        let initial_storage = if (coarse.triangle as usize) < self.source_to_storage.len() {
            self.source_to_storage[coarse.triangle as usize] as usize
        } else {
            0
        };
        let mut best = self.project_triangle(point, initial_storage);
        self.search(self.root, point, &mut best);
        best
    }

    fn search(&self, node_index: u32, point: DVec3, best: &mut MeshProjectionF64) {
        let node = self.nodes[node_index as usize];
        if point_aabb_distance_squared(point, node.minimum, node.maximum) > best.distance_squared {
            return;
        }

        if node.count != 0 {
            let start = node.start as usize;
            let end = start + node.count as usize;
            for storage in start..end {
                let candidate = self.project_triangle(point, storage);
                if projection_precedes(candidate, *best) {
                    *best = candidate;
                }
            }
            return;
        }

        let child_distance = |child: u32| {
            let child = self.nodes[child as usize];
            point_aabb_distance_squared(point, child.minimum, child.maximum)
        };
        match (node.left, node.right) {
            (NO_NODE, NO_NODE) => {}
            (left, NO_NODE) => self.search(left, point, best),
            (NO_NODE, right) => self.search(right, point, best),
            (left, right) => {
                let left_distance = child_distance(left);
                let right_distance = child_distance(right);
                if left_distance <= right_distance {
                    if left_distance <= best.distance_squared {
                        self.search(left, point, best);
                    }
                    if right_distance <= best.distance_squared {
                        self.search(right, point, best);
                    }
                } else {
                    if right_distance <= best.distance_squared {
                        self.search(right, point, best);
                    }
                    if left_distance <= best.distance_squared {
                        self.search(left, point, best);
                    }
                }
            }
        }
    }

    fn project_triangle(&self, point: DVec3, storage: usize) -> MeshProjectionF64 {
        let geometry = self.triangles[storage];
        let projection = closest_triangle_projection_f64(point, geometry.a, geometry.b, geometry.c);
        let barycentric = projection.barycentric;
        let position = projection.position;
        let distance_squared = (point - position).length_squared();
        let normal = (geometry.b - geometry.a)
            .cross(geometry.c - geometry.a)
            .normalize_or_zero()
            .as_vec3();
        MeshProjectionF64 {
            closest: ClosestPoint {
                triangle: geometry.index,
                position: position.as_vec3(),
                barycentric: Vec3::new(
                    barycentric[0] as f32,
                    barycentric[1] as f32,
                    barycentric[2] as f32,
                ),
                geometric_normal: normal,
                distance_squared: distance_squared as f32,
            },
            position,
            distance_squared,
        }
    }
}

fn refine_mesh_projection(
    point: DVec3,
    coarse: ClosestPoint,
    refinement: &MeshProjectionTreeF64,
) -> PointMeshDistance {
    let projection = refinement.closest(point, coarse);
    PointMeshDistance {
        point_index: 0,
        point,
        closest: projection.closest,
        closest_position: projection.position,
        distance_squared: projection.distance_squared,
    }
}

fn build_mesh_projection_tree(
    triangles: &mut [MeshTriangleF64],
    start: u32,
    nodes: &mut Vec<MeshProjectionNodeF64>,
) -> u32 {
    debug_assert!(!triangles.is_empty());
    let mut minimum = DVec3::splat(f64::INFINITY);
    let mut maximum = DVec3::splat(f64::NEG_INFINITY);
    let mut centroid_minimum = DVec3::splat(f64::INFINITY);
    let mut centroid_maximum = DVec3::splat(f64::NEG_INFINITY);
    for triangle in triangles.iter() {
        minimum = minimum.min(triangle.a).min(triangle.b).min(triangle.c);
        maximum = maximum.max(triangle.a).max(triangle.b).max(triangle.c);
        centroid_minimum = centroid_minimum.min(triangle.centroid);
        centroid_maximum = centroid_maximum.max(triangle.centroid);
    }
    let node_index = nodes.len() as u32;
    nodes.push(MeshProjectionNodeF64 {
        start,
        count: triangles.len() as u32,
        left: NO_NODE,
        right: NO_NODE,
        minimum: dvec_next_down(minimum),
        maximum: dvec_next_up(maximum),
    });
    if triangles.len() <= MESH_PROJECTION_LEAF_SIZE {
        return node_index;
    }

    let axis = widest_dvec_axis(centroid_maximum - centroid_minimum);
    let middle = triangles.len() / 2;
    triangles.select_nth_unstable_by(middle, |a, b| {
        component_dvec(a.centroid, axis)
            .total_cmp(&component_dvec(b.centroid, axis))
            .then_with(|| a.index.cmp(&b.index))
    });
    let (left, right) = triangles.split_at_mut(middle);
    let left_node = build_mesh_projection_tree(left, start, nodes);
    let right_node = build_mesh_projection_tree(right, start + middle as u32, nodes);
    let node = &mut nodes[node_index as usize];
    node.count = 0;
    node.left = left_node;
    node.right = right_node;
    node_index
}

fn projection_precedes(candidate: MeshProjectionF64, current: MeshProjectionF64) -> bool {
    candidate.distance_squared < current.distance_squared
        || (candidate.distance_squared == current.distance_squared
            && candidate.closest.triangle < current.closest.triangle)
}

fn point_aabb_distance_squared(point: DVec3, minimum: DVec3, maximum: DVec3) -> f64 {
    let delta = DVec3::new(
        if point.x < minimum.x {
            positive_difference_lower(minimum.x, point.x)
        } else if point.x > maximum.x {
            positive_difference_lower(point.x, maximum.x)
        } else {
            0.0
        },
        if point.y < minimum.y {
            positive_difference_lower(minimum.y, point.y)
        } else if point.y > maximum.y {
            positive_difference_lower(point.y, maximum.y)
        } else {
            0.0
        },
        if point.z < minimum.z {
            positive_difference_lower(minimum.z, point.z)
        } else if point.z > maximum.z {
            positive_difference_lower(point.z, maximum.z)
        } else {
            0.0
        },
    );
    let x = nonnegative_next_down(delta.x * delta.x);
    let y = nonnegative_next_down(delta.y * delta.y);
    let z = nonnegative_next_down(delta.z * delta.z);
    nonnegative_next_down(nonnegative_next_down(x + y) + z)
}

fn positive_difference_lower(larger: f64, smaller: f64) -> f64 {
    nonnegative_next_down(larger - smaller)
}

fn nonnegative_next_down(value: f64) -> f64 {
    if value > 0.0 {
        value.next_down().max(0.0)
    } else {
        0.0
    }
}

fn dvec_next_down(value: DVec3) -> DVec3 {
    DVec3::new(
        value.x.next_down(),
        value.y.next_down(),
        value.z.next_down(),
    )
}

fn dvec_next_up(value: DVec3) -> DVec3 {
    DVec3::new(value.x.next_up(), value.y.next_up(), value.z.next_up())
}

fn widest_dvec_axis(extent: DVec3) -> usize {
    if extent.y > extent.x && extent.y >= extent.z {
        1
    } else if extent.z > extent.x && extent.z > extent.y {
        2
    } else {
        0
    }
}

fn transform_point_f64(transform: Mat4, point: Vec3) -> DVec3 {
    let point = point.as_dvec3();
    transform.x_axis.truncate().as_dvec3() * point.x
        + transform.y_axis.truncate().as_dvec3() * point.y
        + transform.z_axis.truncate().as_dvec3() * point.z
        + transform.w_axis.truncate().as_dvec3()
}

#[derive(Clone, Copy)]
struct TriangleProjectionF64 {
    barycentric: [f64; 3],
    position: DVec3,
}

fn closest_triangle_projection_f64(
    point: DVec3,
    a: DVec3,
    b: DVec3,
    c: DVec3,
) -> TriangleProjectionF64 {
    let ab = b - a;
    let ac = c - a;
    let normal = ab.cross(ac);

    // f32 vertex differences have at most 25 significant bits and their
    // products at most 50, so this f64 cross retains the exact non-zero area
    // of every finite, representable source triangle.  A relative-area cutoff
    // would incorrectly erase valid skinny facets; only an exactly zero cross
    // is a segment/point triangle.
    if normal == DVec3::ZERO {
        return closest_triangle_edge_projection_f64(point, a, b, c);
    }

    // Normalize by the dominant component before projecting.  Squaring the
    // raw normal can overflow for large transformed f32 geometry or underflow
    // for subnormal-scale facets even though the cross itself is representable.
    let dominant_axis = dominant_dvec_axis_abs(normal);
    let normal_scale = component_dvec(normal.abs(), dominant_axis);
    let conditioned_normal = normal / normal_scale;
    let offset = (point - a).dot(conditioned_normal) / conditioned_normal.length_squared();
    let projected = point - conditioned_normal * offset;
    let projected_from_a = projected - a;

    // Solve barycentrics on the dominant coordinate plane.  Its signed area
    // is the selected non-zero normal component, avoiding the subtractive
    // Gram-determinant test which classifies very skinny triangles as lines.
    let (ab_u, ab_v) = dominant_plane_components(ab, dominant_axis);
    let (ac_u, ac_v) = dominant_plane_components(ac, dominant_axis);
    let (point_u, point_v) = dominant_plane_components(projected_from_a, dominant_axis);
    let area = component_dvec(normal, dominant_axis);
    let weight_b_numerator = point_u * ac_v - point_v * ac_u;
    let weight_c_numerator = ab_u * point_v - ab_v * point_u;
    let weight_a_numerator = area - weight_b_numerator - weight_c_numerator;
    let inside = if area > 0.0 {
        weight_a_numerator >= 0.0 && weight_b_numerator >= 0.0 && weight_c_numerator >= 0.0
    } else {
        weight_a_numerator <= 0.0 && weight_b_numerator <= 0.0 && weight_c_numerator <= 0.0
    };
    if inside {
        let inverse_area = area.recip();
        return TriangleProjectionF64 {
            barycentric: [
                weight_a_numerator * inverse_area,
                weight_b_numerator * inverse_area,
                weight_c_numerator * inverse_area,
            ],
            // Using the orthogonal projection directly preserves an exact zero
            // distance for an on-plane query; reconstructing it from divided
            // barycentrics can add an avoidable final rounding error.
            position: projected,
        };
    }

    closest_triangle_edge_projection_f64(point, a, b, c)
}

fn closest_triangle_edge_projection_f64(
    point: DVec3,
    a: DVec3,
    b: DVec3,
    c: DVec3,
) -> TriangleProjectionF64 {
    let candidates = [
        closest_segment_barycentric_f64(point, a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        closest_segment_barycentric_f64(point, b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        closest_segment_barycentric_f64(point, c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ];
    candidates
        .into_iter()
        .map(|barycentric| {
            let position = a * barycentric[0] + b * barycentric[1] + c * barycentric[2];
            TriangleProjectionF64 {
                barycentric,
                position,
            }
        })
        .min_by(|left, right| {
            (point - left.position)
                .length_squared()
                .total_cmp(&(point - right.position).length_squared())
        })
        .unwrap_or(TriangleProjectionF64 {
            barycentric: [1.0, 0.0, 0.0],
            position: a,
        })
}

fn dominant_dvec_axis_abs(vector: DVec3) -> usize {
    let absolute = vector.abs();
    if absolute.y > absolute.x && absolute.y >= absolute.z {
        1
    } else if absolute.z > absolute.x && absolute.z > absolute.y {
        2
    } else {
        0
    }
}

fn dominant_plane_components(vector: DVec3, dropped_axis: usize) -> (f64, f64) {
    match dropped_axis {
        0 => (vector.y, vector.z),
        1 => (vector.z, vector.x),
        _ => (vector.x, vector.y),
    }
}

fn closest_segment_barycentric_f64(
    point: DVec3,
    a: DVec3,
    b: DVec3,
    barycentric_a: [f64; 3],
    barycentric_b: [f64; 3],
) -> [f64; 3] {
    let edge = b - a;
    let denominator = edge.length_squared();
    if denominator == 0.0 {
        return barycentric_a;
    }
    let interpolation = ((point - a).dot(edge) / denominator).clamp(0.0, 1.0);
    std::array::from_fn(|index| {
        barycentric_a[index] + (barycentric_b[index] - barycentric_a[index]) * interpolation
    })
}

fn empty_mesh_distance_report(points: impl IntoIterator<Item = DVec3>) -> PointMeshDistanceReport {
    distance_report(
        points
            .into_iter()
            .enumerate()
            .map(|(point_index, point)| PointMeshDistance {
                point_index: point_index as u32,
                point,
                closest: ClosestPoint {
                    triangle: u32::MAX,
                    position: Vec3::ZERO,
                    barycentric: Vec3::ZERO,
                    geometric_normal: Vec3::ZERO,
                    distance_squared: f32::INFINITY,
                },
                closest_position: DVec3::ZERO,
                distance_squared: f64::INFINITY,
            })
            .collect(),
    )
}

fn map_points_to_mesh(
    points: &[Vec3],
    project: impl Fn(Vec3) -> PointMeshDistance + Sync,
) -> Vec<PointMeshDistance> {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if points.len() >= PARALLEL_BATCH_THRESHOLD {
        return points
            .par_iter()
            .enumerate()
            .map(|(point_index, &point)| PointMeshDistance {
                point_index: point_index as u32,
                point: point.as_dvec3(),
                ..project(point)
            })
            .collect();
    }
    points
        .iter()
        .enumerate()
        .map(|(point_index, &point)| PointMeshDistance {
            point_index: point_index as u32,
            point: point.as_dvec3(),
            ..project(point)
        })
        .collect()
}

fn distance_report(samples: Vec<PointMeshDistance>) -> PointMeshDistanceReport {
    let mut minimum = f64::INFINITY;
    let mut maximum = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut squared_sum = 0.0_f64;
    let mut on_surface_count = 0;
    for sample in &samples {
        let squared = sample.distance_squared;
        let distance = squared.sqrt();
        minimum = minimum.min(distance);
        maximum = maximum.max(distance);
        sum += distance;
        squared_sum += squared;
        on_surface_count += usize::from(squared == 0.0);
    }
    let inverse_count = 1.0 / samples.len() as f64;
    PointMeshDistanceReport {
        samples,
        minimum,
        maximum,
        mean: sum * inverse_count,
        root_mean_square: (squared_sum * inverse_count).sqrt(),
        on_surface_count,
    }
}

fn sort_neighbors(neighbors: &mut [PointNeighbor]) {
    neighbors.sort_unstable_by(|a, b| {
        a.distance_squared
            .total_cmp(&b.distance_squared)
            .then_with(|| a.index.cmp(&b.index))
    });
}

fn validate_query(query: Vec3) -> PointCloudResult<()> {
    if query.is_finite() {
        Ok(())
    } else {
        Err(PointCloudError::NonFiniteQuery)
    }
}

fn checked_point_count(count: usize) -> PointCloudResult<u32> {
    u32::try_from(count).map_err(|_| PointCloudError::TooManyPoints { count })
}

fn validate_batch(queries: &[Vec3]) -> PointCloudResult<()> {
    if let Some((index, _)) = queries
        .iter()
        .enumerate()
        .find(|(_, query)| !query.is_finite())
    {
        Err(PointCloudError::NonFiniteBatchQuery { index })
    } else {
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn compact_projection_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let global_threads = rayon::current_num_threads();
        let threads = global_threads.min(COMPACT_PROJECTION_POOL_THREADS);
        if threads == global_threads {
            None
        } else {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("boolcompute-point-{index}"))
                .build()
                .ok()
        }
    })
    .as_ref()
}

fn validate_radius(radius: f64) -> PointCloudResult<()> {
    if radius.is_finite() && radius >= 0.0 {
        Ok(())
    } else {
        Err(PointCloudError::InvalidRadius)
    }
}

fn validate_orientation(orientation: NormalOrientation) -> PointCloudResult<()> {
    match orientation {
        NormalOrientation::TowardPoint(point) | NormalOrientation::AwayFromPoint(point)
            if !point.is_finite() =>
        {
            Err(PointCloudError::InvalidOrientationPoint)
        }
        _ => Ok(()),
    }
}

fn orient_normal(normal: Vec3, anchor: Vec3, orientation: NormalOrientation) -> Vec3 {
    match orientation {
        NormalOrientation::Unoriented => normal,
        NormalOrientation::Canonical => canonical_normal(normal),
        NormalOrientation::TowardPoint(point) => {
            let alignment = normal.as_dvec3().dot(point.as_dvec3() - anchor.as_dvec3());
            if alignment > 0.0 {
                normal
            } else if alignment < 0.0 {
                -normal
            } else {
                canonical_normal(normal)
            }
        }
        NormalOrientation::AwayFromPoint(point) => {
            orient_normal(normal, anchor, NormalOrientation::TowardPoint(point)) * -1.0
        }
    }
}

fn canonical_normal(normal: Vec3) -> Vec3 {
    let absolute = normal.abs();
    let component = if absolute.x >= absolute.y && absolute.x >= absolute.z {
        normal.x
    } else if absolute.y >= absolute.z {
        normal.y
    } else {
        normal.z
    };
    if component < 0.0 { -normal } else { normal }
}

fn invalid_normal(quality: NormalQuality, eigenvalues: [f64; 3]) -> EstimatedNormal {
    EstimatedNormal {
        normal: Vec3::ZERO,
        eigenvalues,
        rms_plane_distance: eigenvalues[0].max(0.0).sqrt(),
        quality,
    }
}

fn add_covariance(covariance: &mut [[f64; 3]; 3], delta: glam::DVec3) {
    let value = delta.to_array();
    for row in 0..3 {
        for column in row..3 {
            let product = value[row] * value[column];
            covariance[row][column] += product;
            if row != column {
                covariance[column][row] += product;
            }
        }
    }
}

/// Fixed-size Jacobi eigensolver for a real symmetric 3x3 matrix. It is
/// deterministic and avoids introducing a heavyweight linear-algebra runtime.
fn symmetric_eigen(mut matrix: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut pair = (0, 1);
        let mut magnitude = matrix[0][1].abs();
        for candidate in [(0, 2), (1, 2)] {
            let candidate_magnitude = matrix[candidate.0][candidate.1].abs();
            if candidate_magnitude > magnitude {
                pair = candidate;
                magnitude = candidate_magnitude;
            }
        }
        let diagonal_scale = matrix[0][0]
            .abs()
            .max(matrix[1][1].abs())
            .max(matrix[2][2].abs());
        if magnitude <= diagonal_scale * f64::EPSILON * 8.0 {
            break;
        }

        let (p, q) = pair;
        let app = matrix[p][p];
        let aqq = matrix[q][q];
        let apq = matrix[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let tangent = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
        let sine = tangent * cosine;

        for r in [0_usize, 1, 2] {
            if r == p || r == q {
                continue;
            }
            let arp = matrix[r][p];
            let arq = matrix[r][q];
            matrix[r][p] = cosine * arp - sine * arq;
            matrix[p][r] = matrix[r][p];
            matrix[r][q] = sine * arp + cosine * arq;
            matrix[q][r] = matrix[r][q];
        }
        matrix[p][p] = app - tangent * apq;
        matrix[q][q] = aqq + tangent * apq;
        matrix[p][q] = 0.0;
        matrix[q][p] = 0.0;

        for row in &mut vectors {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = cosine * vrp - sine * vrq;
            row[q] = sine * vrp + cosine * vrq;
        }
    }

    let mut order = [0_usize, 1, 2];
    order.sort_unstable_by(|&a, &b| {
        matrix[a][a]
            .total_cmp(&matrix[b][b])
            .then_with(|| a.cmp(&b))
    });
    let mut values = [0.0; 3];
    let mut sorted_vectors = [[0.0; 3]; 3];
    for (column, &source) in order.iter().enumerate() {
        values[column] = matrix[source][source];
        for row in 0..3 {
            sorted_vectors[row][column] = vectors[row][source];
        }
    }
    (values, sorted_vectors)
}

fn component(point: Vec3, axis: usize) -> f32 {
    point.to_array()[axis]
}

fn component_dvec(point: DVec3, axis: usize) -> f64 {
    point.to_array()[axis]
}

fn distance_squared_f64(a: DVec3, b: Vec3) -> f64 {
    let delta = a - b.as_dvec3();
    delta.length_squared()
}

fn position_key(point: Vec3) -> [u32; 3] {
    point.to_array().map(|component| {
        if component == 0.0 {
            0.0_f32.to_bits()
        } else {
            component.to_bits()
        }
    })
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use super::{
        BoundKdNode, POINT_BOUNDS_LEAF_SIZE, PointCloud, PointCloudError, PointProjection, Vec3,
        checked_point_count,
    };

    #[test]
    fn point_count_conversion_rejects_values_beyond_u32_indices() {
        assert_eq!(checked_point_count(u32::MAX as usize), Ok(u32::MAX));
        if let Some(count) = (u32::MAX as usize).checked_add(1) {
            assert_eq!(
                checked_point_count(count),
                Err(PointCloudError::TooManyPoints { count })
            );
        }
    }

    #[test]
    fn packed_tree_bounds_every_leaf_and_stores_each_source_once() {
        let point_count = POINT_BOUNDS_LEAF_SIZE * 2 + 1;
        let cloud = PointCloud::new(
            (0..point_count)
                .map(|index| Vec3::new(index as f32, (index % 5) as f32, (index % 7) as f32))
                .collect(),
        )
        .unwrap();

        let mut sources = cloud.data.bound_indices.to_vec();
        sources.sort_unstable();
        assert_eq!(sources, (0..point_count as u32).collect::<Vec<_>>());
        for &node in &cloud.data.bound_nodes {
            if let Some((start, count)) = node.leaf_range() {
                assert!(count <= POINT_BOUNDS_LEAF_SIZE);
                assert!(start + count <= cloud.data.bound_indices.len());
            }
        }
        assert_eq!(
            cloud.acceleration_byte_size(),
            cloud.data.bound_nodes.len() * size_of::<BoundKdNode>()
                + point_count * size_of::<u32>()
        );
    }

    #[test]
    fn packed_radius_leaf_points_preserve_source_bits_and_account_for_memory() {
        for point_count in [1023, 1024, 4096] {
            let cloud = PointCloud::new(
                (0..point_count)
                    .map(|index| {
                        Vec3::new(
                            (index % 17) as f32 - 8.0,
                            (index / 17 % 19) as f32,
                            (index / 323) as f32,
                        )
                    })
                    .collect(),
            )
            .unwrap();
            let packed = cloud.data.bound_points.as_deref();
            let axes = cloud.data.bound_axes.as_ref();
            assert_eq!(packed.is_some() || axes.is_some(), point_count >= 1024);
            assert!(!(packed.is_some() && axes.is_some()));
            if let Some(packed) = packed {
                assert_eq!(packed.len(), point_count);
                for (slot, &source) in cloud.data.bound_indices.iter().enumerate() {
                    assert_eq!(
                        packed[slot].to_array().map(f32::to_bits),
                        cloud.points()[source as usize].to_array().map(f32::to_bits)
                    );
                }
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            assert_eq!(
                axes.is_some(),
                point_count >= 1024 && std::arch::is_x86_feature_detected!("avx2")
            );
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            assert!(axes.is_none());
            if let Some(axes) = axes {
                assert_eq!(axes.x.len(), point_count);
                for (slot, &source) in cloud.data.bound_indices.iter().enumerate() {
                    let point = cloud.points()[source as usize];
                    assert_eq!(axes.x[slot].to_bits(), point.x.to_bits());
                    assert_eq!(axes.y[slot].to_bits(), point.y.to_bits());
                    assert_eq!(axes.z[slot].to_bits(), point.z.to_bits());
                }
            }
            assert_eq!(
                cloud.acceleration_byte_size(),
                cloud.data.bound_nodes.len() * size_of::<BoundKdNode>()
                    + point_count * size_of::<u32>()
                    + packed.map_or(0, std::mem::size_of_val)
                    + axes.map_or(0, |axes| {
                        (axes.x.len() + axes.y.len() + axes.z.len()) * size_of::<f32>()
                    })
            );
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_radius_counts_match_scalar_tree_at_exact_boundaries() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let cloud = PointCloud::new(
            (0..1027)
                .map(|index| {
                    Vec3::new(
                        (index % 11) as f32,
                        ((index / 11) % 11) as f32,
                        (index / 121) as f32,
                    )
                })
                .collect(),
        )
        .unwrap();
        for index in (0..cloud.len()).step_by(19) {
            let query = cloud.points()[index].as_dvec3();
            for radius in [f64::MIN_POSITIVE, 1.0, 2.0_f64.sqrt(), 1.25, 100.0] {
                let radius_squared = radius * radius;
                let scalar = super::search_radius_count_bounds::<false>(
                    &cloud.data,
                    0,
                    query,
                    radius_squared,
                );
                // SAFETY: AVX2 support was checked above.
                let vectorized = unsafe {
                    super::search_radius_count_bounds_avx2(&cloud.data, 0, query, radius_squared)
                };
                assert_eq!(vectorized, scalar, "index={index} radius={radius}");
            }
        }
    }

    #[test]
    fn compact_projection_batch_matches_full_neighbors() {
        assert_eq!(size_of::<PointProjection>(), 8);
        let cloud = PointCloud::new(vec![
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        ])
        .unwrap();
        let queries = [Vec3::ZERO, Vec3::new(1.25, 0.0, 0.0)];
        let full = cloud.nearest_batch(&queries).unwrap();
        let compact = cloud.nearest_projection_batch(&queries).unwrap();

        assert_eq!(compact.len(), full.len());
        for (projection, neighbor) in compact.into_iter().zip(full) {
            assert_eq!(projection.index, neighbor.index);
            assert_eq!(
                projection.distance_squared,
                neighbor.distance_squared as f32
            );
            assert_eq!(
                cloud.points()[projection.index as usize],
                neighbor.position.as_vec3()
            );
        }
        assert_eq!(cloud.nearest_projection(queries[0]).unwrap().index, 0);
    }

    #[test]
    fn compact_projection_uses_wide_fallback_when_f32_distance_overflows() {
        let cloud = PointCloud::new(vec![Vec3::splat(f32::MAX), Vec3::ZERO]).unwrap();
        let projection = cloud.nearest_projection(Vec3::splat(-f32::MAX)).unwrap();

        assert_eq!(projection.index, 1);
        assert!(projection.distance_squared.is_infinite());
    }
}
