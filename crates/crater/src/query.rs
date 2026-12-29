use std::cmp::Ordering;
use std::mem::{MaybeUninit, size_of};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use glam::{Mat3, Mat4, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::bvh::{Bvh, PackedBvhNode, closest_triangle_is_degenerate};
use crate::similarity::decompose_uniform_similarity;
use crate::{Error, FillRule, Mesh, MeshAttributes, Result};

#[cfg(test)]
#[path = "query_four_stream_trial.rs"]
mod four_stream_trial;

#[cfg(test)]
#[path = "query_sah_admission.rs"]
mod sah_admission;

#[cfg(test)]
#[path = "query_quantized_admission.rs"]
mod quantized_admission;

#[cfg(test)]
#[path = "query_leaf_tag_admission.rs"]
mod leaf_tag_admission;

#[cfg(test)]
#[path = "query_four_stream_finite_slabs.rs"]
mod four_stream_finite_slabs;
#[cfg(test)]
#[path = "query_four_stream_projection_runtime.rs"]
mod four_stream_projection_runtime;

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_RAY_BATCH_THRESHOLD: usize = 512;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const SMALL_MESH_RAY_CHUNK: usize = 16;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const SMALL_MESH_RAY_PROJECTION_CHUNK: usize = 32;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const REFIT_SMALL_MESH_RAY_CHUNK: usize = 32;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const MEDIUM_MESH_RAY_CHUNK: usize = 16;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const LARGE_MESH_RAY_CHUNK: usize = 8;
const CLOSEST_POINT_STACK_CAPACITY: usize = 128;
// The duplicated root proof is amortized by vectorized descendant slabs on the
// measured shallow through Huge trees. Giant retains the scalar path because
// its deeper traversal had better tails in the serialized AB/BA screen.
const FINITE_ROOT_SLAB_MIN_TRIANGLES: usize = 1;
const FINITE_ROOT_SLAB_MAX_TRIANGLES: usize = 1_048_576;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const SMALL_MESH_PROJECTION_CHUNK: usize = 24;

/// A normalized world- or mesh-space ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    origin: Vec3,
    direction: Vec3,
}

impl Ray {
    /// Validates the origin and normalizes the direction so hit distances use
    /// the same units as the mesh.
    pub fn new(origin: Vec3, direction: Vec3) -> Result<Self> {
        if !origin.is_finite() || !direction.is_finite() {
            return Err(Error::InvalidRay);
        }
        let direction = stable_normalize(direction).ok_or(Error::InvalidRay)?;
        Ok(Self { origin, direction })
    }

    /// Validates and preserves an already-normalized direction exactly.
    ///
    /// This is useful when deserializing a ray whose direction bits are part
    /// of an external contract. Use [`Self::new`] for arbitrary directions.
    pub fn from_normalized(origin: Vec3, direction: Vec3) -> Result<Self> {
        if !origin.is_finite() || !direction.is_finite() {
            return Err(Error::InvalidRay);
        }
        let length_squared = direction.length_squared();
        if !length_squared.is_finite() || (length_squared - 1.0).abs() > 8.0 * f32::EPSILON {
            return Err(Error::InvalidRay);
        }
        Ok(Self { origin, direction })
    }

    pub const fn origin(self) -> Vec3 {
        self.origin
    }

    pub const fn direction(self) -> Vec3 {
        self.direction
    }
}

/// The closest point on a triangle mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestPoint {
    pub triangle: u32,
    pub position: Vec3,
    /// Weights for the triangle's three indexed vertices. They sum to one.
    pub barycentric: Vec3,
    pub geometric_normal: Vec3,
    /// Squared distance in mesh/world units. Like any `f32` squared metric,
    /// this can overflow to infinity even when two positions and their linear
    /// separation are finite (roughly above `sqrt(f32::MAX)`).
    pub distance_squared: f32,
}

impl ClosestPoint {
    pub fn distance(self) -> f32 {
        self.distance_squared.sqrt()
    }
}

/// The minimal materialized result of projecting a point onto a triangle
/// mesh. Use this instead of [`ClosestPoint`] for throughput-oriented batches
/// that do not need barycentric coordinates or a geometric normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestProjection {
    pub position: Vec3,
    pub distance_squared: f32,
}

impl ClosestProjection {
    pub fn distance(self) -> f32 {
        self.distance_squared.sqrt()
    }
}

/// One ray/triangle intersection. Coincident triangles intentionally produce
/// distinct hits in [`MeshQuery::raycast_all`], preserving triangle-soup and
/// non-manifold semantics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub triangle: u32,
    pub position: Vec3,
    pub barycentric: Vec3,
    pub geometric_normal: Vec3,
    pub distance: f32,
    pub front_face: bool,
}

/// Minimal first-hit result for visibility, picking, and rendering batches
/// that do not need the source triangle, barycentrics, or geometric normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayProjection {
    pub position: Vec3,
    pub distance: f32,
}

/// Reusable traversal setup for an ordered batch of bounded rays.
///
/// This stores only values derived from the input rays (inverse directions,
/// parallel-axis masks, and dominant-axis intersection setup). It does not
/// cache any mesh-dependent traversal or hit result, so every invocation still
/// performs the complete BVH query.
#[derive(Clone)]
pub struct PreparedRayBatch {
    rays: Vec<PreparedBoundedRay>,
}

#[derive(Clone, Copy)]
struct PreparedBoundedRay {
    traversal: RayTraversal,
    max_distance: f32,
}

impl PreparedRayBatch {
    pub fn new(rays: &[(Ray, f32)]) -> Self {
        Self {
            rays: rays
                .iter()
                .map(|&(ray, max_distance)| PreparedBoundedRay {
                    traversal: RayTraversal::new(ray),
                    max_distance,
                })
                .collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.rays.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rays.is_empty()
    }
}

/// Point classification relative to a mesh surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointLocation {
    Inside,
    Outside,
    OnSurface,
}

/// Resource failure from a bounded ray batch. Successful batches are exactly
/// equal to their unbounded counterparts; failures never return a partial
/// result.
#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq, Eq)]
pub enum MeshQueryBatchError {
    #[error("mesh-query ray batch exceeded its {limit} traversal-work limit")]
    WorkLimitExceeded { limit: u64 },
    #[error("mesh-query ray batch exceeded its {limit} actual-hit limit")]
    HitLimitExceeded { limit: usize },
    #[error("mesh-query ray batch could not reserve output memory")]
    AllocationFailed,
}

struct RaycastBatchBudget {
    work: AtomicU64,
    hits: AtomicUsize,
    reason: AtomicU8,
    max_work: u64,
    max_hits: usize,
    work_claim_chunk: u64,
    hit_claim_chunk: usize,
}

// Successful batches count every visit/hit exactly. Claims grow proportionally
// with the caller's budget (ceil(limit / 1024)) up to these ceilings. Failed
// parallel batches may have already executed/stored at most
// `active chunks * (effective claim threshold - 1)` unclaimed visits/hits and
// return no partial output. This is below roughly 0.1% per active chunk for
// budgets under the ceiling plateau, and remains bounded at the plateau.
const MAX_RAYCAST_WORK_CLAIM_CHUNK: u64 = 16_384;
const MAX_RAYCAST_HIT_CLAIM_CHUNK: usize = 64;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_RAY_BUDGET_CHUNK: usize = 64;

struct RaycastWork<'a> {
    budget: &'a RaycastBatchBudget,
    pending: u64,
    pending_hits: usize,
}

impl<'a> RaycastWork<'a> {
    fn new(budget: &'a RaycastBatchBudget) -> Self {
        Self {
            budget,
            pending: 0,
            pending_hits: 0,
        }
    }

    #[inline(always)]
    fn record(&mut self) -> std::result::Result<(), MeshQueryBatchError> {
        self.record_many(1)
    }

    #[inline(always)]
    fn record_many(&mut self, amount: u64) -> std::result::Result<(), MeshQueryBatchError> {
        self.pending = self.pending.checked_add(amount).ok_or_else(|| {
            self.budget.set_reason(1);
            self.budget.error()
        })?;
        if self.pending >= self.budget.work_claim_chunk {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> std::result::Result<(), MeshQueryBatchError> {
        if self.pending != 0 {
            self.budget.claim_work(self.pending)?;
            self.pending = 0;
        }
        if self.pending_hits != 0 {
            self.budget.claim_hits(self.pending_hits)?;
            self.pending_hits = 0;
        }
        Ok(())
    }

    #[inline(always)]
    fn record_hit(&mut self) -> std::result::Result<(), MeshQueryBatchError> {
        self.pending_hits += 1;
        if self.pending_hits >= self.budget.hit_claim_chunk {
            self.budget.claim_hits(self.pending_hits)?;
            self.pending_hits = 0;
        }
        Ok(())
    }
}

impl RaycastBatchBudget {
    fn new(max_work: u64, max_hits: usize) -> Self {
        Self {
            work: AtomicU64::new(0),
            hits: AtomicUsize::new(0),
            reason: AtomicU8::new(0),
            max_work,
            max_hits,
            work_claim_chunk: max_work
                .div_ceil(1_024)
                .clamp(1, MAX_RAYCAST_WORK_CLAIM_CHUNK),
            hit_claim_chunk: max_hits
                .div_ceil(1_024)
                .clamp(1, MAX_RAYCAST_HIT_CLAIM_CHUNK),
        }
    }

    fn claim_work(&self, amount: u64) -> std::result::Result<(), MeshQueryBatchError> {
        if self.reason.load(AtomicOrdering::Relaxed) != 0 {
            return Err(self.error());
        }
        self.work
            .fetch_update(
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
                |current| {
                    current
                        .checked_add(amount)
                        .filter(|&next| next <= self.max_work)
                },
            )
            .map_err(|_| {
                self.set_reason(1);
                self.error()
            })?;
        Ok(())
    }

    fn claim_hits(&self, amount: usize) -> std::result::Result<(), MeshQueryBatchError> {
        if self.reason.load(AtomicOrdering::Relaxed) != 0 {
            return Err(self.error());
        }
        if self
            .hits
            .fetch_update(
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
                |current| {
                    current
                        .checked_add(amount)
                        .filter(|&next| next <= self.max_hits)
                },
            )
            .is_err()
        {
            self.set_reason(2);
            return Err(self.error());
        }
        Ok(())
    }

    fn allocation_failed(&self) -> MeshQueryBatchError {
        self.set_reason(3);
        self.error()
    }

    fn set_reason(&self, reason: u8) {
        let _ = self.reason.compare_exchange(
            0,
            reason,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        );
    }

    fn error(&self) -> MeshQueryBatchError {
        match self.reason.load(AtomicOrdering::Relaxed) {
            2 => MeshQueryBatchError::HitLimitExceeded {
                limit: self.max_hits,
            },
            3 => MeshQueryBatchError::AllocationFailed,
            _ => MeshQueryBatchError::WorkLimitExceeded {
                limit: self.max_work,
            },
        }
    }
}

/// Construction policy for a standalone [`MeshQuery`]. Both strategies retain
/// exactly the same triangles and query semantics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeshQueryBuildStrategy {
    /// Spend more CPU time constructing a spatial-median hierarchy to reduce
    /// repeated closest-point, distance, and ray traversal work.
    #[default]
    TraceOptimized,
    /// Use the latency-oriented builder shared with Boolean preparation. It is
    /// linear for native meshes and omits the eager ray-triangle cache, instead
    /// reconstructing visited leaf triangles on demand. Use it when build
    /// latency and residency matter more than repeated query throughput.
    FastBuild,
}

/// Reusable CPU spatial acceleration over an immutable mesh.
///
/// Queries never require manifold topology. Closest-point and ray operations
/// retain every input triangle. `EvenOdd` point classification applies ray
/// parity to closed or non-manifold triangle soups; `OrientedSheet` uses the
/// closest oriented facet and is also defined for open, consistently oriented
/// sheets. Callers choose the semantics rather than having the library silently
/// repair or reinterpret the input.
#[derive(Clone, Debug)]
pub struct MeshQuery {
    mesh: Mesh,
    bvh: Arc<Bvh>,
    build_strategy: MeshQueryBuildStrategy,
}

/// Construction and automatic-rebuild policy for [`RefittableMeshQuery`].
///
/// Refit is normally preferable for sparse animation. Rebuilding is selected
/// when either the dirty-triangle fraction is large, or repeated deformation
/// has made the fixed hierarchy materially worse than the hierarchy at its
/// last build. Both thresholds are deterministic and are evaluated only after
/// the existing hierarchy has first been brought fully up to date.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshQueryRefitOptions {
    pub build_strategy: MeshQueryBuildStrategy,
    /// Rebuild when at least this fraction of all triangles is dirty. Must be
    /// finite and in `(0, 1]`.
    pub rebuild_dirty_triangle_fraction: f32,
    /// Rebuild when the refitted hierarchy cost divided by the cost at the
    /// last build reaches this value. Must be finite and at least `1`.
    pub rebuild_quality_ratio: f64,
    /// Avoid quality-triggered rebuilds for tiny edits where rebuilding would
    /// normally cost more than a temporarily degraded tree.
    pub minimum_quality_rebuild_triangles: usize,
}

impl Default for MeshQueryRefitOptions {
    fn default() -> Self {
        Self {
            build_strategy: MeshQueryBuildStrategy::TraceOptimized,
            rebuild_dirty_triangle_fraction: 0.35,
            rebuild_quality_ratio: 2.0,
            minimum_quality_rebuild_triangles: 32,
        }
    }
}

/// Why an automatic [`RefittableMeshQuery`] update rebuilt its hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshQueryRebuildReason {
    DirtyTriangleFraction,
    HierarchyQuality,
    Explicit,
}

/// Acceleration work performed by a position update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshQueryUpdateKind {
    /// Every supplied value was already present.
    Unchanged,
    /// Only isolated vertices changed, so no triangle bound was affected.
    PositionsOnly,
    /// Dirty leaves and their ancestor paths were updated in place.
    Refit,
    /// A fresh hierarchy was built after applying the update.
    Rebuild,
}

/// Owned memory used by the mutable acceleration, excluding the immutable
/// source topology/attributes shared through [`Mesh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshQueryRefitMemory {
    pub position_bytes: usize,
    pub acceleration_bytes: usize,
    pub topology_metadata_bytes: usize,
    pub scratch_bytes: usize,
    pub total_bytes: usize,
}

/// Diagnostics for one atomic [`RefittableMeshQuery`] position update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshQueryUpdateReport {
    pub kind: MeshQueryUpdateKind,
    pub rebuild_reason: Option<MeshQueryRebuildReason>,
    /// The policy requested a rebuild but its temporary materialization could
    /// not be allocated. The already-completed refit remains fully correct.
    pub rebuild_deferred: bool,
    pub requested_vertex_updates: usize,
    pub dirty_vertices: usize,
    pub dirty_triangles: usize,
    pub dirty_leaf_nodes: usize,
    /// Dirty leaves plus all unique ancestors whose bounds were recomputed.
    pub dirty_nodes: usize,
    pub refitted_leaf_nodes: usize,
    pub refitted_internal_nodes: usize,
    pub rebuilt_nodes: usize,
    pub quality_before: f64,
    pub quality_after_refit: f64,
    pub quality_after: f64,
    pub cumulative_refits: u64,
    pub cumulative_rebuilds: u64,
    pub memory: MeshQueryRefitMemory,
}

/// Validation or resource failure while building or updating a refittable
/// query. Updates validate every supplied ID and position before modifying any
/// state, so all errors are atomic.
#[derive(Debug, thiserror::Error)]
pub enum MeshQueryRefitError {
    #[error("refittable mesh-query allocation failed")]
    AllocationFailed,
    #[error("dirty vertex {vertex} is out of range for {vertex_count} vertices")]
    InvalidVertex { vertex: u32, vertex_count: usize },
    #[error("updated vertex {vertex} contains a non-finite coordinate")]
    NonFinitePosition { vertex: u32 },
    #[error("updated vertex range overflows its integer representation")]
    RangeOverflow,
    #[error("invalid refittable mesh-query rebuild policy")]
    InvalidPolicy,
    #[error("could not materialize the updated mesh: {0}")]
    InvalidMesh(#[source] Error),
}

#[derive(Debug)]
struct RefitHierarchy {
    parents: Vec<u32>,
    triangle_to_leaf: Vec<u32>,
    contiguous_preorder: bool,
}

#[derive(Clone, Debug)]
struct RefitTopology {
    parents: Vec<u32>,
    triangle_to_leaf: Vec<u32>,
    vertex_triangle_offsets: Vec<usize>,
    vertex_triangles: Vec<u32>,
    #[cfg_attr(
        all(target_arch = "wasm32", not(feature = "wasm-threads")),
        allow(dead_code)
    )]
    contiguous_preorder: bool,
}

/// Mutable CPU mesh-query acceleration for meshes whose indexed topology and
/// attributes stay fixed while positions deform.
///
/// The hierarchy retains every triangle exactly as supplied, including
/// duplicate, degenerate, open, and non-manifold triangle soups. Sparse
/// updates refresh the affected per-triangle query cache, recompute complete
/// leaf bounds, and then update every unique ancestor, so repeated updates
/// cannot retain stale geometry or bounds. Query tie-breaking matches
/// [`MeshQuery`] and is independent of traversal order.
#[derive(Clone, Debug)]
pub struct RefittableMeshQuery {
    source_mesh: Mesh,
    positions: Vec<[f32; 3]>,
    triangle_vertices: Vec<[Vec3; 3]>,
    nodes: Vec<PackedBvhNode>,
    triangle_order: Vec<u32>,
    max_depth: u32,
    topology: RefitTopology,
    options: MeshQueryRefitOptions,
    baseline_quality: f64,
    current_quality: f64,
    node_weighted_areas: Vec<f64>,
    generations: u32,
    triangle_marks: Vec<u32>,
    node_marks: Vec<u32>,
    vertex_marks: Vec<u32>,
    dirty_vertices: Vec<u32>,
    dirty_triangles: Vec<u32>,
    dirty_nodes: Vec<u32>,
    cumulative_refits: u64,
    cumulative_rebuilds: u64,
}

/// Read-only view of a [`RefittableMeshQuery`]. Holding this view prevents an
/// update, making it suitable for passing one stable deformation state through
/// a frame's query systems without copying the mesh or hierarchy.
#[derive(Clone, Copy, Debug)]
pub struct RefittableMeshQuerySnapshot<'a> {
    query: &'a RefittableMeshQuery,
}

/// A cheap rigid or uniformly scaled instance of one reusable [`MeshQuery`].
/// Geometry and acceleration stay in mesh-local space; only query inputs and
/// results are transformed. This is the intended game-engine path for moving
/// objects and does not rebuild, refit, or copy the source mesh.
#[derive(Clone, Copy, Debug)]
pub struct MeshQueryInstance<'a> {
    query: &'a MeshQuery,
    transform: Mat4,
    local_from_world: Mat4,
    normal_from_local: Mat3,
    uniform_scale: f32,
    orientation_sign: f32,
}

impl MeshQuery {
    /// Builds a new acceleration structure. Use [`crate::Engine::mesh_query`]
    /// to share the BVH cache with Boolean and other engine operations.
    pub fn new(mesh: &Mesh) -> Self {
        Self::new_with_strategy(mesh, MeshQueryBuildStrategy::TraceOptimized)
    }

    /// Builds a standalone query using an explicit construction/trace-time
    /// tradeoff. Result geometry and tie-breaking are strategy-independent.
    pub fn new_with_strategy(mesh: &Mesh, strategy: MeshQueryBuildStrategy) -> Self {
        Self {
            mesh: mesh.clone(),
            bvh: Arc::new(match strategy {
                MeshQueryBuildStrategy::TraceOptimized => Bvh::build_for_ray_queries(mesh),
                MeshQueryBuildStrategy::FastBuild => Bvh::build_for_fast_queries(mesh),
            }),
            build_strategy: strategy,
        }
    }

    pub(crate) fn from_cached(mesh: &Mesh, bvh: Arc<Bvh>) -> Self {
        Self {
            mesh: mesh.clone(),
            bvh,
            build_strategy: MeshQueryBuildStrategy::FastBuild,
        }
    }

    pub(crate) fn new_for_non_ray_queries(mesh: &Mesh) -> Self {
        Self {
            mesh: mesh.clone(),
            bvh: Arc::new(Bvh::build_for_queries(mesh)),
            build_strategy: MeshQueryBuildStrategy::TraceOptimized,
        }
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub const fn build_strategy(&self) -> MeshQueryBuildStrategy {
        self.build_strategy
    }

    pub fn instance(&self, transform: Mat4) -> Result<MeshQueryInstance<'_>> {
        MeshQueryInstance::new(self, transform)
    }

    /// Bytes owned by the reusable acceleration data, excluding the shared
    /// immutable source mesh.
    pub fn acceleration_byte_size(&self) -> usize {
        self.bvh.byte_size()
    }

    pub fn closest_point(&self, point: Vec3) -> ClosestPoint {
        let mut best = ClosestPoint {
            triangle: u32::MAX,
            position: Vec3::ZERO,
            barycentric: Vec3::ZERO,
            geometric_normal: Vec3::ZERO,
            distance_squared: f32::INFINITY,
        };
        // Query trees are either median-balanced (at most 32 levels for the
        // public u32 triangle domain) or split by a 64-bit Morton prefix and
        // then median-balanced for equal keys. Keep their complete traversal
        // stack inline without paying SmallVec's spill-state branch per node.
        debug_assert!(self.bvh.max_depth as usize + 2 <= CLOSEST_POINT_STACK_CAPACITY);
        let mut stack = [(0_u32, 0.0_f32); CLOSEST_POINT_STACK_CAPACITY];
        let mut stack_len = 1_usize;

        while stack_len != 0 {
            stack_len -= 1;
            let (index, lower_bound) = stack[stack_len];
            if lower_bound > best.distance_squared {
                continue;
            }
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for ordered_triangle in first..end {
                    let triangle = self.bvh.triangle_order[ordered_triangle];
                    let [a, b, c] = if let Some(vertices) =
                        self.bvh.closest_triangle_vertices(ordered_triangle)
                    {
                        vertices
                    } else if let Some([a, b, c]) =
                        self.bvh.closest_triangle_vertex_indices(ordered_triangle)
                    {
                        [
                            Vec3::from(self.mesh.vertices()[a as usize]),
                            Vec3::from(self.mesh.vertices()[b as usize]),
                            Vec3::from(self.mesh.vertices()[c as usize]),
                        ]
                    } else {
                        self.mesh.triangle_vertices(triangle)
                    };
                    let barycentric =
                        if self.bvh.closest_triangle_degenerate(ordered_triangle) == Some(false) {
                            closest_barycentric_nondegenerate(point, a, b, c)
                        } else {
                            closest_barycentric(point, a, b, c)
                        };
                    let position = a * barycentric.x + b * barycentric.y + c * barycentric.z;
                    let distance_squared = point.distance_squared(position);
                    if distance_squared < best.distance_squared
                        || (distance_squared == best.distance_squared && triangle < best.triangle)
                    {
                        best = ClosestPoint {
                            triangle,
                            position,
                            barycentric,
                            // The normal depends only on the winning triangle.
                            // Deferring it avoids repeatedly normalizing every
                            // temporary incumbent as traversal tightens the
                            // nearest-distance bound.
                            geometric_normal: Vec3::ZERO,
                            distance_squared,
                        };
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_distance =
                    distance_squared_to_bounds(point, self.bvh.nodes[left as usize].bounds());
                let right_distance =
                    distance_squared_to_bounds(point, self.bvh.nodes[right as usize].bounds());
                // Push the farther child first so the nearer child is visited
                // immediately and tightens pruning for the remaining traversal.
                if left_distance <= right_distance {
                    if right_distance <= best.distance_squared {
                        stack[stack_len] = (right, right_distance);
                        stack_len += 1;
                    }
                    if left_distance <= best.distance_squared {
                        stack[stack_len] = (left, left_distance);
                        stack_len += 1;
                    }
                } else {
                    if left_distance <= best.distance_squared {
                        stack[stack_len] = (left, left_distance);
                        stack_len += 1;
                    }
                    if right_distance <= best.distance_squared {
                        stack[stack_len] = (right, right_distance);
                        stack_len += 1;
                    }
                }
            }
        }
        if best.triangle != u32::MAX {
            let [a, b, c] = self.mesh.triangle_vertices(best.triangle);
            best.geometric_normal = (b - a).cross(c - a).normalize_or_zero();
        }
        best
    }

    /// Projects one point while materializing only the nearest position and
    /// squared distance.
    pub fn closest_projection(&self, point: Vec3) -> ClosestProjection {
        if let Some(triangles) = self.bvh.closest_packed_nondegenerate_vertices() {
            return self.closest_projection_packed_nondegenerate(point, triangles);
        }
        let mut best = ClosestProjection {
            position: Vec3::ZERO,
            distance_squared: f32::INFINITY,
        };
        debug_assert!(self.bvh.max_depth as usize + 2 <= CLOSEST_POINT_STACK_CAPACITY);
        let mut stack = [(0_u32, 0.0_f32); CLOSEST_POINT_STACK_CAPACITY];
        let mut stack_len = 1_usize;

        while stack_len != 0 {
            stack_len -= 1;
            let (index, lower_bound) = stack[stack_len];
            if lower_bound > best.distance_squared {
                continue;
            }
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for ordered_triangle in first..end {
                    let triangle = self.bvh.triangle_order[ordered_triangle];
                    let [a, b, c] = if let Some(vertices) =
                        self.bvh.closest_triangle_vertices(ordered_triangle)
                    {
                        vertices
                    } else if let Some([a, b, c]) =
                        self.bvh.closest_triangle_vertex_indices(ordered_triangle)
                    {
                        [
                            Vec3::from(self.mesh.vertices()[a as usize]),
                            Vec3::from(self.mesh.vertices()[b as usize]),
                            Vec3::from(self.mesh.vertices()[c as usize]),
                        ]
                    } else {
                        self.mesh.triangle_vertices(triangle)
                    };
                    let barycentric =
                        if self.bvh.closest_triangle_degenerate(ordered_triangle) == Some(false) {
                            closest_barycentric_nondegenerate(point, a, b, c)
                        } else {
                            closest_barycentric(point, a, b, c)
                        };
                    let position = a * barycentric.x + b * barycentric.y + c * barycentric.z;
                    let distance_squared = point.distance_squared(position);
                    if distance_squared < best.distance_squared {
                        best = ClosestProjection {
                            position,
                            distance_squared,
                        };
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_distance =
                    distance_squared_to_bounds(point, self.bvh.nodes[left as usize].bounds());
                let right_distance =
                    distance_squared_to_bounds(point, self.bvh.nodes[right as usize].bounds());
                if left_distance <= right_distance {
                    if right_distance <= best.distance_squared {
                        stack[stack_len] = (right, right_distance);
                        stack_len += 1;
                    }
                    if left_distance <= best.distance_squared {
                        stack[stack_len] = (left, left_distance);
                        stack_len += 1;
                    }
                } else {
                    if left_distance <= best.distance_squared {
                        stack[stack_len] = (left, left_distance);
                        stack_len += 1;
                    }
                    if right_distance <= best.distance_squared {
                        stack[stack_len] = (right, right_distance);
                        stack_len += 1;
                    }
                }
            }
        }
        best
    }

    fn closest_projection_packed_nondegenerate(
        &self,
        point: Vec3,
        triangles: &[[Vec3; 3]],
    ) -> ClosestProjection {
        let mut best = ClosestProjection {
            position: Vec3::ZERO,
            distance_squared: f32::INFINITY,
        };
        let mut stack = [(0_u32, 0.0_f32); CLOSEST_POINT_STACK_CAPACITY];
        let mut stack_len = 1_usize;
        let single_triangle_leaves = self.mesh.triangle_count() <= 4_096;

        while stack_len != 0 {
            stack_len -= 1;
            let (index, lower_bound) = stack[stack_len];
            if lower_bound > best.distance_squared {
                continue;
            }
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                if single_triangle_leaves {
                    debug_assert_eq!(end, first + 1);
                    Self::consider_packed_projection(point, triangles[first], &mut best);
                } else {
                    for &triangle in &triangles[first..end] {
                        Self::consider_packed_projection(point, triangle, &mut best);
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_distance =
                    distance_squared_to_bounds(point, self.bvh.nodes[left as usize].bounds());
                let right_distance =
                    distance_squared_to_bounds(point, self.bvh.nodes[right as usize].bounds());
                if left_distance <= right_distance {
                    if right_distance <= best.distance_squared {
                        stack[stack_len] = (right, right_distance);
                        stack_len += 1;
                    }
                    if left_distance <= best.distance_squared {
                        stack[stack_len] = (left, left_distance);
                        stack_len += 1;
                    }
                } else {
                    if left_distance <= best.distance_squared {
                        stack[stack_len] = (left, left_distance);
                        stack_len += 1;
                    }
                    if right_distance <= best.distance_squared {
                        stack[stack_len] = (right, right_distance);
                        stack_len += 1;
                    }
                }
            }
        }
        best
    }

    #[inline(always)]
    fn consider_packed_projection(point: Vec3, [a, b, c]: [Vec3; 3], best: &mut ClosestProjection) {
        let position = refit_closest_point_on_triangle(point, a, b, c);
        let distance_squared = point.distance_squared(position);
        if distance_squared < best.distance_squared {
            *best = ClosestProjection {
                position,
                distance_squared,
            };
        }
    }

    /// Deterministic throughput-oriented batch projection. This preserves the
    /// nearest-surface contract while avoiding fields the caller did not
    /// request; an alternate source facet can win at a shared feature because
    /// the compact path computes positions directly instead of barycentrics.
    pub fn closest_projections(&self, points: &[Vec3]) -> Vec<ClosestProjection> {
        let mut results = Vec::with_capacity(points.len());
        self.closest_projections_into(points, &mut results);
        results
    }

    /// Writes a deterministic compact projection batch into reusable storage.
    ///
    /// Existing capacity is retained, but every query is executed again. This
    /// removes result allocation from repeated spatial-query pipelines without
    /// introducing an exact-result cache.
    #[inline]
    pub fn closest_projections_into(&self, points: &[Vec3], results: &mut Vec<ClosestProjection>) {
        results.clear();
        results.reserve(points.len());
        let output = &mut results.spare_capacity_mut()[..points.len()];
        self.write_closest_projections(points, output);
        // SAFETY: `write_closest_projections` initializes every slot and returns
        // only after all parallel workers have completed. A panic leaves the
        // vector length at zero.
        unsafe { results.set_len(points.len()) };
    }

    #[inline]
    fn write_closest_projections(
        &self,
        points: &[Vec3],
        output: &mut [MaybeUninit<ClosestProjection>],
    ) {
        debug_assert_eq!(points.len(), output.len());
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= 512 {
            if self.mesh.triangle_count() <= 4_096 {
                output
                    .par_chunks_mut(SMALL_MESH_PROJECTION_CHUNK)
                    .zip(points.par_chunks(SMALL_MESH_PROJECTION_CHUNK))
                    .for_each(|(output, points)| {
                        for (result, &point) in output.iter_mut().zip(points) {
                            result.write(self.closest_projection(point));
                        }
                    });
                return;
            }
            output
                .par_iter_mut()
                .zip(points.par_iter())
                .for_each(|(result, &point)| {
                    result.write(self.closest_projection(point));
                });
            return;
        }
        for (result, &point) in output.iter_mut().zip(points) {
            result.write(self.closest_projection(point));
        }
    }

    /// Fallible-allocation counterpart of [`Self::closest_projections`].
    pub fn try_closest_projections(
        &self,
        points: &[Vec3],
    ) -> std::result::Result<Vec<ClosestProjection>, MeshQueryBatchError> {
        let mut results = Vec::new();
        results
            .try_reserve_exact(points.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        let output = &mut results.spare_capacity_mut()[..points.len()];
        self.write_closest_projections(points, output);
        // SAFETY: the helper initializes the entire spare slice and leaves the
        // vector empty if any query panics.
        unsafe { results.set_len(points.len()) };
        Ok(results)
    }

    /// Deterministic batched closest points. Native and threaded-Wasm builds
    /// parallelize sufficiently large batches; small batches remain sequential
    /// to avoid scheduler overhead.
    pub fn closest_points(&self, points: &[Vec3]) -> Vec<ClosestPoint> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= 512 {
            return points
                .par_iter()
                .map(|&point| self.closest_point(point))
                .collect();
        }
        points
            .iter()
            .map(|&point| self.closest_point(point))
            .collect()
    }

    /// Fallible-allocation counterpart of [`Self::closest_points`]. It keeps
    /// the same adaptive parallelism and exact input order, but reserves the
    /// complete result buffer before traversal so browser-facing callers can
    /// report allocation failure instead of trapping during `collect`.
    pub fn try_closest_points(
        &self,
        points: &[Vec3],
    ) -> std::result::Result<Vec<ClosestPoint>, MeshQueryBatchError> {
        let mut results = Vec::new();
        results
            .try_reserve_exact(points.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        let Some(&first_point) = points.first() else {
            return Ok(results);
        };
        results.resize(points.len(), self.closest_point(first_point));
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_iter_mut()
                .zip(points.par_iter())
                .for_each(|(result, &point)| *result = self.closest_point(point));
            return Ok(results);
        }
        for (result, &point) in results.iter_mut().zip(points) {
            *result = self.closest_point(point);
        }
        Ok(results)
    }

    pub fn signed_distance(&self, point: Vec3, fill_rule: FillRule) -> f32 {
        self.bvh
            .signed_distance(&self.mesh, point, fill_rule == FillRule::EvenOdd)
    }

    /// Deterministic batched signed distances with the same adaptive CPU
    /// parallelism as [`Self::closest_points`].
    pub fn signed_distances(&self, points: &[Vec3], fill_rule: FillRule) -> Vec<f32> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= 512 {
            return points
                .par_iter()
                .map(|&point| self.signed_distance(point, fill_rule))
                .collect();
        }
        points
            .iter()
            .map(|&point| self.signed_distance(point, fill_rule))
            .collect()
    }

    /// Fallible-allocation counterpart of [`Self::signed_distances`] with the
    /// same deterministic order and adaptive parallelism.
    pub fn try_signed_distances(
        &self,
        points: &[Vec3],
        fill_rule: FillRule,
    ) -> std::result::Result<Vec<f32>, MeshQueryBatchError> {
        let mut results = Vec::new();
        results
            .try_reserve_exact(points.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize(points.len(), 0.0);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_iter_mut()
                .zip(points.par_iter())
                .for_each(|(result, &point)| {
                    *result = self.signed_distance(point, fill_rule);
                });
            return Ok(results);
        }
        for (result, &point) in results.iter_mut().zip(points) {
            *result = self.signed_distance(point, fill_rule);
        }
        Ok(results)
    }

    pub fn contains(&self, point: Vec3, fill_rule: FillRule) -> bool {
        self.bvh
            .contains(&self.mesh, point, fill_rule == FillRule::EvenOdd)
    }

    /// Exact winding number of `point`: the crossings of the `+X` ray from
    /// the symbolically perturbed point `point + (e, e^2, e^3)`, each +1
    /// where the ray leaves through a triangle's front (counterclockwise)
    /// side and -1 where it enters. Every decision is an exact orientation
    /// sign, so there are no epsilons: a point on the surface counts as
    /// displaced by an infinitesimal `(+x, +y, +z)` step. Nonzero is inside
    /// by the non-zero fill rule; the parity of the crossing count is the
    /// even-odd rule of [`Self::contains`].
    pub fn winding_number(&self, point: Vec3) -> i64 {
        self.bvh.exact_crossings(&self.mesh, point).winding
    }

    /// Classifies a point, treating distances within `surface_tolerance` as
    /// exactly on the surface. A negative or non-finite tolerance is clamped to
    /// zero so classification remains total and allocation-free.
    pub fn classify(
        &self,
        point: Vec3,
        fill_rule: FillRule,
        surface_tolerance: f32,
    ) -> PointLocation {
        let tolerance = if surface_tolerance.is_finite() {
            surface_tolerance.max(0.0)
        } else {
            0.0
        };
        let distance = self.signed_distance(point, fill_rule);
        if distance.abs() <= tolerance {
            PointLocation::OnSurface
        } else if distance < 0.0 {
            PointLocation::Inside
        } else {
            PointLocation::Outside
        }
    }

    pub fn raycast(&self, ray: Ray) -> Option<RayHit> {
        self.raycast_max(ray, f32::INFINITY)
    }

    pub fn raycast_max(&self, ray: Ray, max_distance: f32) -> Option<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return None;
        }
        let traversal = RayTraversal::new(ray);
        if traversal.has_parallel_axis() {
            self.raycast_max_with_traversal::<true, true, true, 3, false>(
                ray,
                max_distance,
                traversal,
            )
        } else {
            self.raycast_max_with_traversal::<false, true, true, 3, false>(
                ray,
                max_distance,
                traversal,
            )
        }
    }

    fn raycast_max_deferred_normal(&self, ray: Ray, max_distance: f32) -> Option<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return None;
        }
        let traversal = RayTraversal::new(ray);
        if traversal.has_parallel_axis() {
            self.raycast_max_with_traversal::<true, false, true, 3, false>(
                ray,
                max_distance,
                traversal,
            )
        } else {
            self.raycast_max_with_traversal::<false, false, true, 3, false>(
                ray,
                max_distance,
                traversal,
            )
        }
    }

    /// Returns only the position and distance of the nearest hit.
    pub fn raycast_projection(&self, ray: Ray) -> Option<RayProjection> {
        self.raycast_projection_max(ray, f32::INFINITY)
    }

    /// Bounded compact nearest-hit query that omits source-triangle details.
    pub fn raycast_projection_max(&self, ray: Ray, max_distance: f32) -> Option<RayProjection> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return None;
        }
        let traversal = RayTraversal::new(ray);
        self.raycast_projection_with_traversal(traversal, max_distance)
    }

    #[inline]
    fn raycast_projection_with_traversal(
        &self,
        traversal: RayTraversal,
        max_distance: f32,
    ) -> Option<RayProjection> {
        match traversal.prepared_ray.dominant_axis() {
            0 => self.raycast_projection_with_traversal_axis::<0>(traversal, max_distance),
            1 => self.raycast_projection_with_traversal_axis::<1>(traversal, max_distance),
            _ => self.raycast_projection_with_traversal_axis::<2>(traversal, max_distance),
        }
    }

    #[inline]
    fn raycast_projection_with_traversal_axis<const RAY_AXIS: usize>(
        &self,
        traversal: RayTraversal,
        max_distance: f32,
    ) -> Option<RayProjection> {
        if self.bvh.has_ray_triangle_vertices_f64() {
            self.raycast_projection_with_traversal_axis_cache::<RAY_AXIS, true>(
                traversal,
                max_distance,
            )
        } else {
            self.raycast_projection_with_traversal_axis_cache::<RAY_AXIS, false>(
                traversal,
                max_distance,
            )
        }
    }

    #[inline]
    fn raycast_projection_with_traversal_axis_cache<
        const RAY_AXIS: usize,
        const CACHE_F64_VERTICES: bool,
    >(
        &self,
        traversal: RayTraversal,
        max_distance: f32,
    ) -> Option<RayProjection> {
        let ray = traversal.ray;
        let hit = if traversal.has_parallel_axis() {
            self.raycast_max_with_traversal::<true, false, false, RAY_AXIS, CACHE_F64_VERTICES>(
                ray,
                max_distance,
                traversal,
            )
        } else {
            self.raycast_max_with_traversal::<false, false, false, RAY_AXIS, CACHE_F64_VERTICES>(
                ray,
                max_distance,
                traversal,
            )
        }?;
        Some(RayProjection {
            position: hit.position,
            distance: hit.distance,
        })
    }

    #[inline]
    fn raycast_projection_prepared(&self, ray: PreparedBoundedRay) -> Option<RayProjection> {
        if ray.max_distance.is_nan() || ray.max_distance < 0.0 {
            return None;
        }
        self.raycast_projection_with_traversal(ray.traversal, ray.max_distance)
    }

    #[inline]
    fn raycast_max_with_traversal<
        const CHECK_PARALLEL: bool,
        const COMPUTE_NORMAL: bool,
        const FINALIZE_NORMAL: bool,
        const RAY_AXIS: usize,
        const CACHE_F64_VERTICES: bool,
    >(
        &self,
        ray: Ray,
        max_distance: f32,
        traversal: RayTraversal,
    ) -> Option<RayHit> {
        let root = self.bvh.nodes[0];
        let triangle_count = self.mesh.triangle_count();
        if !CHECK_PARALLEL
            && (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
                .contains(&triangle_count)
            && traversal.finite_slab_products(root)
        {
            // Every child bound lies componentwise inside the root. Finite
            // transformed root endpoints therefore prove that descendant
            // endpoint products cannot overflow; avoid repeating that mask at
            // every visited child.
            let (root_near, _) = traversal.bounds_interval_finite(root, max_distance)?;
            return self
                .raycast_max_from_root::<
                    CHECK_PARALLEL,
                    COMPUTE_NORMAL,
                    FINALIZE_NORMAL,
                    true,
                    RAY_AXIS,
                    CACHE_F64_VERTICES,
                >(
                    ray,
                    max_distance,
                    traversal,
                    root_near,
                );
        }
        let (root_near, _) =
            traversal.bounds_interval_mode::<CHECK_PARALLEL>(root, max_distance)?;
        self.raycast_max_from_root::<
            CHECK_PARALLEL,
            COMPUTE_NORMAL,
            FINALIZE_NORMAL,
            false,
            RAY_AXIS,
            CACHE_F64_VERTICES,
        >(
            ray,
            max_distance,
            traversal,
            root_near,
        )
    }

    #[inline]
    fn raycast_max_from_root<
        const CHECK_PARALLEL: bool,
        const COMPUTE_NORMAL: bool,
        const FINALIZE_NORMAL: bool,
        const FINITE_SLABS: bool,
        const RAY_AXIS: usize,
        const CACHE_F64_VERTICES: bool,
    >(
        &self,
        ray: Ray,
        max_distance: f32,
        traversal: RayTraversal,
        root_near: f32,
    ) -> Option<RayHit> {
        if self.bvh.max_depth as usize + 2 <= 12 {
            self.raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                12,
            >(ray, max_distance, traversal, root_near)
        } else if self.bvh.max_depth as usize + 2 <= 16 {
            self.raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                16,
            >(ray, max_distance, traversal, root_near)
        } else if self.bvh.max_depth as usize + 2 <= 32 {
            self.raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                32,
            >(ray, max_distance, traversal, root_near)
        } else {
            self.raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                CLOSEST_POINT_STACK_CAPACITY,
            >(ray, max_distance, traversal, root_near)
        }
    }

    fn raycast_max_from_root_with_stack<
        const CHECK_PARALLEL: bool,
        const COMPUTE_NORMAL: bool,
        const FINALIZE_NORMAL: bool,
        const FINITE_SLABS: bool,
        const RAY_AXIS: usize,
        const CACHE_F64_VERTICES: bool,
        const STACK_CAPACITY: usize,
    >(
        &self,
        ray: Ray,
        max_distance: f32,
        traversal: RayTraversal,
        root_near: f32,
    ) -> Option<RayHit> {
        let mut closest: Option<RayHit> = None;
        let mut deferred_closest: Option<(u32, Vec3, bool)> = None;
        let mut projection_hit = false;
        let mut closest_distance = max_distance;
        debug_assert!(self.bvh.max_depth as usize + 2 <= STACK_CAPACITY);
        let mut stack = [(0_u32, 0.0_f32); STACK_CAPACITY];
        stack[0] = (0, root_near);
        let mut stack_len = 1_usize;
        while stack_len != 0 {
            stack_len -= 1;
            let (index, near) = stack[stack_len];
            if near > closest_distance {
                continue;
            }
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for ordered_triangle in first..end {
                    if !COMPUTE_NORMAL && !FINALIZE_NORMAL {
                        let distance = if CACHE_F64_VERTICES {
                            self.bvh
                                .intersect_ray_triangle_distance_prepared_axis_f64::<RAY_AXIS>(
                                    ordered_triangle,
                                    traversal.prepared_ray,
                                )
                        } else {
                            self.bvh
                                .intersect_ray_triangle_distance_prepared_axis::<RAY_AXIS>(
                                    &self.mesh,
                                    ordered_triangle,
                                    traversal.prepared_ray,
                                )
                        };
                        let Some(distance) = distance else {
                            continue;
                        };
                        if distance > closest_distance {
                            continue;
                        }
                        if distance <= closest_distance {
                            closest_distance = distance;
                            projection_hit = true;
                        }
                        continue;
                    }
                    let triangle = self.bvh.triangle_order[ordered_triangle];
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        self.bvh.intersect_ray_triangle::<COMPUTE_NORMAL>(
                            &self.mesh,
                            ordered_triangle,
                            ray.origin,
                            ray.direction,
                        )
                    else {
                        continue;
                    };
                    if distance > closest_distance {
                        continue;
                    }
                    let replace = distance < closest_distance
                        || if COMPUTE_NORMAL {
                            closest.as_ref().is_none_or(|hit| {
                                distance == hit.distance && triangle < hit.triangle
                            })
                        } else {
                            deferred_closest.is_none_or(|(closest_triangle, _, _)| {
                                distance == closest_distance && triangle < closest_triangle
                            })
                        };
                    if replace {
                        closest_distance = distance;
                        if COMPUTE_NORMAL {
                            closest = Some(RayHit {
                                triangle,
                                position: ray.origin + ray.direction * distance,
                                barycentric,
                                geometric_normal,
                                distance,
                                front_face,
                            });
                        } else {
                            deferred_closest = Some((triangle, barycentric, front_face));
                        }
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let child_near = |child| {
                    let child = self.bvh.nodes[child as usize];
                    if FINITE_SLABS {
                        traversal.bounds_interval_finite(child, closest_distance)
                    } else {
                        traversal.bounds_interval_mode::<CHECK_PARALLEL>(child, closest_distance)
                    }
                    .map(|interval| interval.0)
                };
                let left_near = child_near(left);
                let right_near = child_near(right);
                match (left_near, right_near) {
                    (Some(left_near), Some(right_near)) if left_near <= right_near => {
                        stack[stack_len] = (right, right_near);
                        stack_len += 1;
                        stack[stack_len] = (left, left_near);
                        stack_len += 1;
                    }
                    (Some(left_near), Some(right_near)) => {
                        stack[stack_len] = (left, left_near);
                        stack_len += 1;
                        stack[stack_len] = (right, right_near);
                        stack_len += 1;
                    }
                    (Some(left_near), None) => {
                        stack[stack_len] = (left, left_near);
                        stack_len += 1;
                    }
                    (None, Some(right_near)) => {
                        stack[stack_len] = (right, right_near);
                        stack_len += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        if !COMPUTE_NORMAL && !FINALIZE_NORMAL {
            return projection_hit.then_some(RayHit {
                triangle: u32::MAX,
                position: ray.origin + ray.direction * closest_distance,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                distance: closest_distance,
                front_face: false,
            });
        }
        if !COMPUTE_NORMAL {
            return deferred_closest.map(|(triangle, barycentric, front_face)| {
                let geometric_normal = if FINALIZE_NORMAL {
                    let [a, b, c] = self.mesh.triangle_vertices(triangle).map(Vec3::as_dvec3);
                    (b - a).cross(c - a).normalize_or_zero().as_vec3()
                } else {
                    Vec3::ZERO
                };
                RayHit {
                    triangle,
                    position: ray.origin + ray.direction * closest_distance,
                    barycentric,
                    geometric_normal,
                    distance: closest_distance,
                    front_face,
                }
            });
        }
        closest
    }

    pub fn raycast_all(&self, ray: Ray, max_distance: f32) -> Vec<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return Vec::new();
        }
        let mut hits = Vec::new();
        let traversal = RayTraversal::new(ray);
        if traversal
            .bounds_interval(self.bvh.nodes[0], max_distance)
            .is_none()
        {
            return hits;
        }
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(0);
        while let Some(index) = stack.pop() {
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for ordered_triangle in first..end {
                    let triangle = self.bvh.triangle_order[ordered_triangle];
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        self.bvh.intersect_ray_triangle::<true>(
                            &self.mesh,
                            ordered_triangle,
                            ray.origin,
                            ray.direction,
                        )
                    else {
                        continue;
                    };
                    if distance <= max_distance {
                        hits.push(RayHit {
                            triangle,
                            position: ray.origin + ray.direction * distance,
                            barycentric,
                            geometric_normal,
                            distance,
                            front_face,
                        });
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                if traversal
                    .bounds_interval(self.bvh.nodes[left as usize], max_distance)
                    .is_some()
                {
                    stack.push(left);
                }
                if traversal
                    .bounds_interval(self.bvh.nodes[right as usize], max_distance)
                    .is_some()
                {
                    stack.push(right);
                }
            }
        }
        hits.sort_unstable_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.triangle.cmp(&b.triangle))
        });
        hits
    }

    /// Deterministic bounded nearest-hit batch. Each tuple supplies its own
    /// validated [`Ray`] and distance limit; invalid limits retain the scalar
    /// method's `None` semantics. Native and threaded-Wasm builds parallelize
    /// sufficiently large batches while preserving input order.
    pub fn raycast_max_batch(&self, rays: &[(Ray, f32)]) -> Vec<Option<RayHit>> {
        let mut hits = Vec::new();
        self.raycast_max_batch_into(rays, &mut hits);
        hits
    }

    /// Writes a deterministic nearest-hit batch into reusable caller-owned
    /// storage. The vector is resized to the ray count and every entry is
    /// overwritten, so repeated interactive queries retain their allocation.
    pub fn raycast_max_batch_into(&self, rays: &[(Ray, f32)], hits: &mut Vec<Option<RayHit>>) {
        hits.resize(rays.len(), None);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            if self.mesh.triangle_count() <= 4_096 {
                hits.par_chunks_mut(SMALL_MESH_RAY_CHUNK)
                    .zip(rays.par_chunks(SMALL_MESH_RAY_CHUNK))
                    .for_each(|(hit_chunk, ray_chunk)| {
                        for (hit, &(ray, max_distance)) in hit_chunk.iter_mut().zip(ray_chunk) {
                            *hit = self.raycast_max_deferred_normal(ray, max_distance);
                        }
                    });
                return;
            }
            // Medium trees have relatively even per-ray work and benefit from
            // fewer Rayon jobs. Larger trees retain finer chunks so divergent
            // hit/miss traversals remain balanced across workers.
            let chunk_size = if self.mesh.triangle_count() <= 65_536 {
                MEDIUM_MESH_RAY_CHUNK
            } else {
                LARGE_MESH_RAY_CHUNK
            };
            hits.par_chunks_mut(chunk_size)
                .zip(rays.par_chunks(chunk_size))
                .for_each(|(hit_chunk, ray_chunk)| {
                    for (hit, &(ray, max_distance)) in hit_chunk.iter_mut().zip(ray_chunk) {
                        *hit = self.raycast_max(ray, max_distance);
                    }
                });
            return;
        }
        for (hit, &(ray, max_distance)) in hits.iter_mut().zip(rays) {
            *hit = self.raycast_max(ray, max_distance);
        }
    }

    /// Returns compact nearest-hit projections in input order.
    pub fn raycast_projections(&self, rays: &[(Ray, f32)]) -> Vec<Option<RayProjection>> {
        let mut projections = Vec::new();
        self.raycast_projections_into(rays, &mut projections);
        projections
    }

    /// Writes compact nearest-hit projections into reusable caller storage.
    pub fn raycast_projections_into(
        &self,
        rays: &[(Ray, f32)],
        projections: &mut Vec<Option<RayProjection>>,
    ) {
        projections.resize(rays.len(), None);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            let chunk_size = if self.mesh.triangle_count() <= 4_096 {
                SMALL_MESH_RAY_PROJECTION_CHUNK
            } else if self.mesh.triangle_count() <= 65_536 {
                MEDIUM_MESH_RAY_CHUNK
            } else {
                LARGE_MESH_RAY_CHUNK
            };
            projections
                .par_chunks_mut(chunk_size)
                .zip(rays.par_chunks(chunk_size))
                .for_each(|(projection_chunk, ray_chunk)| {
                    for (projection, &(ray, max_distance)) in
                        projection_chunk.iter_mut().zip(ray_chunk)
                    {
                        *projection = self.raycast_projection_max(ray, max_distance);
                    }
                });
            return;
        }
        for (projection, &(ray, max_distance)) in projections.iter_mut().zip(rays) {
            *projection = self.raycast_projection_max(ray, max_distance);
        }
    }

    /// Traces a reusable prepared ray batch while retaining caller-owned
    /// output storage. Ray preparation is intentionally distinct from result
    /// caching: all BVH and triangle work is repeated on every call.
    pub fn raycast_prepared_projections_into(
        &self,
        rays: &PreparedRayBatch,
        projections: &mut Vec<Option<RayProjection>>,
    ) {
        projections.resize(rays.len(), None);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            let chunk_size = if self.mesh.triangle_count() <= 4_096 {
                SMALL_MESH_RAY_PROJECTION_CHUNK
            } else if self.mesh.triangle_count() <= 65_536 {
                MEDIUM_MESH_RAY_CHUNK
            } else {
                LARGE_MESH_RAY_CHUNK
            };
            projections
                .par_chunks_mut(chunk_size)
                .zip(rays.rays.par_chunks(chunk_size))
                .for_each(|(projection_chunk, ray_chunk)| {
                    for (projection, &ray) in projection_chunk.iter_mut().zip(ray_chunk) {
                        *projection = self.raycast_projection_prepared(ray);
                    }
                });
            return;
        }
        for (projection, &ray) in projections.iter_mut().zip(&rays.rays) {
            *projection = self.raycast_projection_prepared(ray);
        }
    }

    /// Bounded counterpart of [`Self::raycast_max_batch`] with a shared actual
    /// node/triangle-visit budget and no partial result on failure.
    pub fn raycast_max_batch_bounded(
        &self,
        rays: &[(Ray, f32)],
        max_work: u64,
    ) -> std::result::Result<Vec<Option<RayHit>>, MeshQueryBatchError> {
        let budget = RaycastBatchBudget::new(max_work, usize::MAX);
        let mut results = Vec::new();
        results
            .try_reserve_exact(rays.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize(rays.len(), None);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_chunks_mut(PARALLEL_RAY_BUDGET_CHUNK)
                .zip(rays.par_chunks(PARALLEL_RAY_BUDGET_CHUNK))
                .try_for_each(|(result_chunk, ray_chunk)| {
                    let mut work = RaycastWork::new(&budget);
                    for (result, &(ray, max_distance)) in result_chunk.iter_mut().zip(ray_chunk) {
                        *result = self.raycast_max_with_work(ray, max_distance, &mut work)?;
                    }
                    work.flush()
                })?;
            return Ok(results);
        }
        let mut work = RaycastWork::new(&budget);
        for (result, &(ray, max_distance)) in results.iter_mut().zip(rays) {
            *result = self.raycast_max_with_work(ray, max_distance, &mut work)?;
        }
        work.flush()?;
        Ok(results)
    }

    fn raycast_max_with_work(
        &self,
        ray: Ray,
        max_distance: f32,
        work: &mut RaycastWork<'_>,
    ) -> std::result::Result<Option<RayHit>, MeshQueryBatchError> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return Ok(None);
        }
        let mut closest: Option<RayHit> = None;
        let mut closest_distance = max_distance;
        let traversal = RayTraversal::new(ray);
        work.record()?;
        let Some((root_near, _)) = traversal.bounds_interval(self.bvh.nodes[0], closest_distance)
        else {
            return Ok(None);
        };
        let mut stack = SmallVec::<[(u32, f32); 64]>::new();
        stack.push((0, root_near));
        while let Some((index, near)) = stack.pop() {
            if near > closest_distance {
                work.record()?;
                continue;
            }
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                work.record_many(1 + node.count() as u64)?;
                for ordered_triangle in first..end {
                    let triangle = self.bvh.triangle_order[ordered_triangle];
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        self.bvh.intersect_ray_triangle::<true>(
                            &self.mesh,
                            ordered_triangle,
                            ray.origin,
                            ray.direction,
                        )
                    else {
                        continue;
                    };
                    if distance > closest_distance {
                        continue;
                    }
                    let replace = distance < closest_distance
                        || closest
                            .as_ref()
                            .is_none_or(|hit| distance == hit.distance && triangle < hit.triangle);
                    if replace {
                        closest_distance = distance;
                        closest = Some(RayHit {
                            triangle,
                            position: ray.origin + ray.direction * distance,
                            barycentric,
                            geometric_normal,
                            distance,
                            front_face,
                        });
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                work.record_many(3)?;
                let left_near = traversal
                    .bounds_interval(self.bvh.nodes[left as usize], closest_distance)
                    .map(|interval| interval.0);
                let right_near = traversal
                    .bounds_interval(self.bvh.nodes[right as usize], closest_distance)
                    .map(|interval| interval.0);
                match (left_near, right_near) {
                    (Some(left_near), Some(right_near)) if left_near <= right_near => {
                        stack.push((right, right_near));
                        stack.push((left, left_near));
                    }
                    (Some(left_near), Some(right_near)) => {
                        stack.push((left, left_near));
                        stack.push((right, right_near));
                    }
                    (Some(left_near), None) => stack.push((left, left_near)),
                    (None, Some(right_near)) => stack.push((right, right_near)),
                    (None, None) => {}
                }
            }
        }
        Ok(closest)
    }

    /// Deterministic sorted all-hit batch with the same adaptive parallelism as
    /// [`Self::raycast_max_batch`]. Coincident and reversed facets remain
    /// distinct inside every per-ray result.
    pub fn raycast_all_batch(&self, rays: &[(Ray, f32)]) -> Vec<Vec<RayHit>> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            return rays
                .par_iter()
                .map(|&(ray, max_distance)| self.raycast_all(ray, max_distance))
                .collect();
        }
        rays.iter()
            .map(|&(ray, max_distance)| self.raycast_all(ray, max_distance))
            .collect()
    }

    /// Deterministic all-hit batch with shared actual traversal-work and hit
    /// budgets. This is intended for untrusted browser-sized batches where a
    /// conservative ray-count times triangle-count rejection would discard
    /// useful sparse queries. Native and threaded-Wasm builds retain adaptive
    /// parallelism; a failure returns no partial groups.
    pub fn raycast_all_batch_bounded(
        &self,
        rays: &[(Ray, f32)],
        max_work: u64,
        max_hits: usize,
    ) -> std::result::Result<Vec<Vec<RayHit>>, MeshQueryBatchError> {
        let budget = RaycastBatchBudget::new(max_work, max_hits);
        let mut results = Vec::new();
        results
            .try_reserve_exact(rays.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize_with(rays.len(), Vec::new);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_chunks_mut(PARALLEL_RAY_BUDGET_CHUNK)
                .zip(rays.par_chunks(PARALLEL_RAY_BUDGET_CHUNK))
                .try_for_each(|(result_chunk, ray_chunk)| {
                    let mut work = RaycastWork::new(&budget);
                    for (result, &(ray, max_distance)) in result_chunk.iter_mut().zip(ray_chunk) {
                        *result =
                            self.raycast_all_with_work(ray, max_distance, &budget, &mut work)?;
                    }
                    work.flush()
                })?;
            return Ok(results);
        }
        let mut work = RaycastWork::new(&budget);
        for (result, &(ray, max_distance)) in results.iter_mut().zip(rays) {
            *result = self.raycast_all_with_work(ray, max_distance, &budget, &mut work)?;
        }
        work.flush()?;
        Ok(results)
    }

    fn raycast_all_with_work(
        &self,
        ray: Ray,
        max_distance: f32,
        budget: &RaycastBatchBudget,
        work: &mut RaycastWork<'_>,
    ) -> std::result::Result<Vec<RayHit>, MeshQueryBatchError> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return Ok(Vec::new());
        }
        let mut hits = Vec::new();
        let traversal = RayTraversal::new(ray);
        work.record()?;
        if traversal
            .bounds_interval(self.bvh.nodes[0], max_distance)
            .is_none()
        {
            return Ok(hits);
        }
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(0);
        while let Some(index) = stack.pop() {
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                work.record_many(1 + node.count() as u64)?;
                for ordered_triangle in first..end {
                    let triangle = self.bvh.triangle_order[ordered_triangle];
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        self.bvh.intersect_ray_triangle::<true>(
                            &self.mesh,
                            ordered_triangle,
                            ray.origin,
                            ray.direction,
                        )
                    else {
                        continue;
                    };
                    if distance <= max_distance {
                        work.record_hit()?;
                        hits.try_reserve(1)
                            .map_err(|_| budget.allocation_failed())?;
                        hits.push(RayHit {
                            triangle,
                            position: ray.origin + ray.direction * distance,
                            barycentric,
                            geometric_normal,
                            distance,
                            front_face,
                        });
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                work.record_many(3)?;
                if traversal
                    .bounds_interval(self.bvh.nodes[left as usize], max_distance)
                    .is_some()
                {
                    stack.push(left);
                }
                if traversal
                    .bounds_interval(self.bvh.nodes[right as usize], max_distance)
                    .is_some()
                {
                    stack.push(right);
                }
            }
        }
        hits.sort_unstable_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.triangle.cmp(&b.triangle))
        });
        Ok(hits)
    }
}

impl RefittableMeshQuery {
    /// Builds a refittable query with the default sparse-refit policy.
    pub fn new(mesh: &Mesh) -> std::result::Result<Self, MeshQueryRefitError> {
        Self::new_with_options(mesh, MeshQueryRefitOptions::default())
    }

    /// Builds a refittable query with explicit construction and rebuild
    /// thresholds. The source mesh is shared for immutable topology and
    /// attributes; only positions and acceleration metadata are copied.
    pub fn new_with_options(
        mesh: &Mesh,
        options: MeshQueryRefitOptions,
    ) -> std::result::Result<Self, MeshQueryRefitError> {
        validate_refit_options(options)?;
        let positions = try_copy_slice(mesh.vertices())?;
        let mut triangle_vertices = Vec::new();
        triangle_vertices
            .try_reserve_exact(mesh.triangle_count())
            .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
        triangle_vertices.extend(mesh.triangles().iter().map(|&[a, b, c]| {
            [
                Vec3::from(positions[a as usize]),
                Vec3::from(positions[b as usize]),
                Vec3::from(positions[c as usize]),
            ]
        }));
        let (nodes, triangle_order, max_depth, topology) =
            build_refit_layout(mesh, options.build_strategy, build_refit_topology)?;
        let baseline_quality = direct_refit_hierarchy_quality(&nodes);
        let mut triangle_marks = Vec::new();
        try_resize(&mut triangle_marks, mesh.triangle_count(), 0_u32)?;
        let mut node_marks = Vec::new();
        try_resize(&mut node_marks, nodes.len(), 0_u32)?;
        let mut vertex_marks = Vec::new();
        try_resize(&mut vertex_marks, mesh.vertex_count(), 0_u32)?;
        let mut dirty_vertices = Vec::new();
        dirty_vertices
            .try_reserve_exact(mesh.vertex_count())
            .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
        let mut dirty_triangles = Vec::new();
        dirty_triangles
            .try_reserve_exact(mesh.triangle_count())
            .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
        let mut dirty_nodes = Vec::new();
        dirty_nodes
            .try_reserve_exact(nodes.len())
            .map_err(|_| MeshQueryRefitError::AllocationFailed)?;

        Ok(Self {
            source_mesh: mesh.clone(),
            positions,
            triangle_vertices,
            nodes,
            triangle_order,
            max_depth,
            topology,
            options,
            baseline_quality,
            current_quality: baseline_quality,
            node_weighted_areas: Vec::new(),
            generations: 0,
            triangle_marks,
            node_marks,
            vertex_marks,
            dirty_vertices,
            dirty_triangles,
            dirty_nodes,
            cumulative_refits: 0,
            cumulative_rebuilds: 0,
        })
    }

    /// Original immutable mesh whose topology, attributes, and materials are
    /// retained. Its original positions do not change; use [`Self::positions`]
    /// or [`Self::try_materialize_mesh`] for the current deformation state.
    pub fn source_mesh(&self) -> &Mesh {
        &self.source_mesh
    }

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    pub fn triangles(&self) -> &[[u32; 3]] {
        self.source_mesh.triangles()
    }

    pub const fn options(&self) -> MeshQueryRefitOptions {
        self.options
    }

    pub const fn max_depth(&self) -> u32 {
        self.max_depth
    }

    pub fn snapshot(&self) -> RefittableMeshQuerySnapshot<'_> {
        RefittableMeshQuerySnapshot { query: self }
    }

    /// Materializes current positions with the original topology, attributes,
    /// and materials. All owned arrays are reserved before being filled.
    pub fn try_materialize_mesh(&self) -> std::result::Result<Mesh, MeshQueryRefitError> {
        let positions = try_copy_slice(&self.positions)?;
        let triangles = try_copy_slice(self.source_mesh.triangles())?;
        let attributes = try_clone_attributes(self.source_mesh.attributes())?;
        let materials = self
            .source_mesh
            .triangle_materials()
            .map(try_copy_slice)
            .transpose()?;
        Mesh::new_with_attributes(positions, triangles, attributes, materials)
            .map_err(MeshQueryRefitError::InvalidMesh)
    }

    /// Produces an owned immutable query for retaining one deformation state
    /// beyond the next mutable update.
    pub fn try_mesh_query_snapshot(&self) -> std::result::Result<MeshQuery, MeshQueryRefitError> {
        let mesh = self.try_materialize_mesh()?;
        Ok(MeshQuery::new_with_strategy(
            &mesh,
            self.options.build_strategy,
        ))
    }

    /// Updates arbitrary vertex IDs atomically. Duplicate IDs are allowed and
    /// use the last supplied value, matching sequential write semantics while
    /// refitting each affected triangle only once.
    pub fn update_vertices(
        &mut self,
        updates: &[(u32, [f32; 3])],
    ) -> std::result::Result<MeshQueryUpdateReport, MeshQueryRefitError> {
        for &(vertex, position) in updates {
            self.validate_position(vertex, position)?;
        }
        let quality_before = self.current_quality;
        let generation = self.next_generation();
        self.dirty_vertices.clear();
        for &(vertex, position) in updates.iter().rev() {
            let index = vertex as usize;
            if self.vertex_marks[index] == generation {
                continue;
            }
            self.vertex_marks[index] = generation;
            if self.positions[index] != position {
                self.positions[index] = position;
                self.dirty_vertices.push(vertex);
            }
        }
        self.finish_position_update(updates.len(), quality_before, generation)
    }

    /// Updates one contiguous explicit dirty range atomically.
    pub fn update_positions(
        &mut self,
        first_vertex: u32,
        positions: &[[f32; 3]],
    ) -> std::result::Result<MeshQueryUpdateReport, MeshQueryRefitError> {
        let start = first_vertex as usize;
        let end = start
            .checked_add(positions.len())
            .ok_or(MeshQueryRefitError::RangeOverflow)?;
        if end > self.positions.len() {
            let vertex = u32::try_from(end.saturating_sub(1)).unwrap_or(u32::MAX);
            return Err(MeshQueryRefitError::InvalidVertex {
                vertex,
                vertex_count: self.positions.len(),
            });
        }
        for (offset, &position) in positions.iter().enumerate() {
            let vertex = u32::try_from(start + offset).unwrap_or(u32::MAX);
            self.validate_position(vertex, position)?;
        }
        let quality_before = self.current_quality;
        let generation = self.next_generation();
        self.dirty_vertices.clear();
        for (offset, &position) in positions.iter().enumerate() {
            let index = start + offset;
            if self.positions[index] != position {
                self.positions[index] = position;
                self.vertex_marks[index] = generation;
                self.dirty_vertices.push(index as u32);
            }
        }
        self.finish_position_update(positions.len(), quality_before, generation)
    }

    /// Atomically updates several contiguous dirty ranges. Ranges may overlap;
    /// later ranges win, while each affected vertex, triangle, and node is
    /// still reported and refitted only once.
    pub fn update_position_ranges(
        &mut self,
        ranges: &[(u32, &[[f32; 3]])],
    ) -> std::result::Result<MeshQueryUpdateReport, MeshQueryRefitError> {
        let mut requested = 0_usize;
        for &(first_vertex, positions) in ranges {
            let start = first_vertex as usize;
            let end = start
                .checked_add(positions.len())
                .ok_or(MeshQueryRefitError::RangeOverflow)?;
            requested = requested
                .checked_add(positions.len())
                .ok_or(MeshQueryRefitError::RangeOverflow)?;
            if end > self.positions.len() {
                let vertex = u32::try_from(end.saturating_sub(1)).unwrap_or(u32::MAX);
                return Err(MeshQueryRefitError::InvalidVertex {
                    vertex,
                    vertex_count: self.positions.len(),
                });
            }
            for (offset, &position) in positions.iter().enumerate() {
                let vertex = u32::try_from(start + offset).unwrap_or(u32::MAX);
                self.validate_position(vertex, position)?;
            }
        }

        let quality_before = self.current_quality;
        let generation = self.next_generation();
        self.dirty_vertices.clear();
        for &(first_vertex, positions) in ranges {
            let start = first_vertex as usize;
            for (offset, &position) in positions.iter().enumerate() {
                let index = start + offset;
                if self.positions[index] == position {
                    continue;
                }
                self.positions[index] = position;
                if self.vertex_marks[index] != generation {
                    self.vertex_marks[index] = generation;
                    self.dirty_vertices.push(index as u32);
                }
            }
        }
        self.finish_position_update(requested, quality_before, generation)
    }

    /// Replaces every position while proving that vertex and triangle counts,
    /// indices, attributes, and material assignments remain unchanged.
    pub fn update_all_positions(
        &mut self,
        positions: &[[f32; 3]],
    ) -> std::result::Result<MeshQueryUpdateReport, MeshQueryRefitError> {
        if positions.len() != self.positions.len() {
            let vertex =
                u32::try_from(positions.len().min(self.positions.len())).unwrap_or(u32::MAX);
            return Err(MeshQueryRefitError::InvalidVertex {
                vertex,
                vertex_count: self.positions.len(),
            });
        }
        self.update_positions(0, positions)
    }

    /// Explicitly rebuilds the hierarchy from current positions. This is
    /// useful after a caller-defined animation phase boundary; normal updates
    /// invoke the same path automatically when policy thresholds are crossed.
    pub fn rebuild(&mut self) -> std::result::Result<MeshQueryUpdateReport, MeshQueryRefitError> {
        let quality_before = self.current_quality;
        let rebuilt_nodes = self.rebuild_layout()?;
        self.cumulative_rebuilds = self.cumulative_rebuilds.saturating_add(1);
        Ok(self.make_report(
            MeshQueryUpdateKind::Rebuild,
            Some(MeshQueryRebuildReason::Explicit),
            false,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            rebuilt_nodes,
            quality_before,
            quality_before,
        ))
    }

    pub fn memory(&self) -> MeshQueryRefitMemory {
        let position_bytes = self.positions.capacity() * size_of::<[f32; 3]>();
        let acceleration_bytes = self.nodes.capacity() * size_of::<PackedBvhNode>()
            + self.triangle_order.capacity() * size_of::<u32>()
            + self.node_weighted_areas.capacity() * size_of::<f64>();
        let topology_metadata_bytes = self.topology.parents.capacity() * size_of::<u32>()
            + self.topology.triangle_to_leaf.capacity() * size_of::<u32>()
            + self.topology.vertex_triangle_offsets.capacity() * size_of::<usize>()
            + self.topology.vertex_triangles.capacity() * size_of::<u32>();
        let scratch_bytes = self.triangle_marks.capacity() * size_of::<u32>()
            + self.node_marks.capacity() * size_of::<u32>()
            + self.vertex_marks.capacity() * size_of::<u32>()
            + self.dirty_vertices.capacity() * size_of::<u32>()
            + self.dirty_triangles.capacity() * size_of::<u32>()
            + self.dirty_nodes.capacity() * size_of::<u32>();
        MeshQueryRefitMemory {
            position_bytes,
            acceleration_bytes,
            topology_metadata_bytes,
            scratch_bytes,
            total_bytes: position_bytes
                .saturating_add(acceleration_bytes)
                .saturating_add(topology_metadata_bytes)
                .saturating_add(scratch_bytes),
        }
    }

    pub fn closest_point(&self, point: Vec3) -> ClosestPoint {
        self.snapshot().closest_point(point)
    }

    pub fn closest_points(&self, points: &[Vec3]) -> Vec<ClosestPoint> {
        self.snapshot().closest_points(points)
    }

    pub fn try_closest_points(
        &self,
        points: &[Vec3],
    ) -> std::result::Result<Vec<ClosestPoint>, MeshQueryBatchError> {
        self.snapshot().try_closest_points(points)
    }

    pub fn signed_distance(&self, point: Vec3, fill_rule: FillRule) -> f32 {
        self.snapshot().signed_distance(point, fill_rule)
    }

    pub fn signed_distances(&self, points: &[Vec3], fill_rule: FillRule) -> Vec<f32> {
        self.snapshot().signed_distances(points, fill_rule)
    }

    pub fn try_signed_distances(
        &self,
        points: &[Vec3],
        fill_rule: FillRule,
    ) -> std::result::Result<Vec<f32>, MeshQueryBatchError> {
        self.snapshot().try_signed_distances(points, fill_rule)
    }

    pub fn contains(&self, point: Vec3, fill_rule: FillRule) -> bool {
        self.snapshot().contains(point, fill_rule)
    }

    pub fn classify(
        &self,
        point: Vec3,
        fill_rule: FillRule,
        surface_tolerance: f32,
    ) -> PointLocation {
        self.snapshot()
            .classify(point, fill_rule, surface_tolerance)
    }

    pub fn raycast(&self, ray: Ray) -> Option<RayHit> {
        self.snapshot().raycast(ray)
    }

    pub fn raycast_max(&self, ray: Ray, max_distance: f32) -> Option<RayHit> {
        self.snapshot().raycast_max(ray, max_distance)
    }

    pub fn raycast_all(&self, ray: Ray, max_distance: f32) -> Vec<RayHit> {
        self.snapshot().raycast_all(ray, max_distance)
    }

    pub fn raycast_max_batch(&self, rays: &[(Ray, f32)]) -> Vec<Option<RayHit>> {
        self.snapshot().raycast_max_batch(rays)
    }

    pub fn raycast_max_batch_into(&self, rays: &[(Ray, f32)], hits: &mut Vec<Option<RayHit>>) {
        self.snapshot().raycast_max_batch_into(rays, hits);
    }

    /// Traces a reusable prepared ray batch against the current deformation.
    /// Ray preparation is mesh-independent and never caches traversal results.
    pub fn raycast_prepared_max_batch_into(
        &self,
        rays: &PreparedRayBatch,
        hits: &mut Vec<Option<RayHit>>,
    ) {
        self.snapshot().raycast_prepared_max_batch_into(rays, hits);
    }

    /// Traces prepared rays into compact hit positions and distances. This
    /// omits triangle metadata and normals when the caller does not need them.
    pub fn raycast_prepared_projections_into(
        &self,
        rays: &PreparedRayBatch,
        projections: &mut Vec<Option<RayProjection>>,
    ) {
        self.snapshot()
            .raycast_prepared_projections_into(rays, projections);
    }

    pub fn raycast_all_batch(&self, rays: &[(Ray, f32)]) -> Vec<Vec<RayHit>> {
        self.snapshot().raycast_all_batch(rays)
    }

    pub fn raycast_max_batch_bounded(
        &self,
        rays: &[(Ray, f32)],
        max_work: u64,
    ) -> std::result::Result<Vec<Option<RayHit>>, MeshQueryBatchError> {
        self.snapshot().raycast_max_batch_bounded(rays, max_work)
    }

    pub fn raycast_all_batch_bounded(
        &self,
        rays: &[(Ray, f32)],
        max_work: u64,
        max_hits: usize,
    ) -> std::result::Result<Vec<Vec<RayHit>>, MeshQueryBatchError> {
        self.snapshot()
            .raycast_all_batch_bounded(rays, max_work, max_hits)
    }

    fn validate_position(
        &self,
        vertex: u32,
        position: [f32; 3],
    ) -> std::result::Result<(), MeshQueryRefitError> {
        if vertex as usize >= self.positions.len() {
            return Err(MeshQueryRefitError::InvalidVertex {
                vertex,
                vertex_count: self.positions.len(),
            });
        }
        if !Vec3::from(position).is_finite() {
            return Err(MeshQueryRefitError::NonFinitePosition { vertex });
        }
        Ok(())
    }

    fn next_generation(&mut self) -> u32 {
        if self.generations == u32::MAX {
            self.triangle_marks.fill(0);
            self.node_marks.fill(0);
            self.vertex_marks.fill(0);
            self.generations = 1;
        } else {
            self.generations += 1;
        }
        self.generations
    }

    #[allow(clippy::too_many_arguments)]
    fn make_report(
        &self,
        kind: MeshQueryUpdateKind,
        rebuild_reason: Option<MeshQueryRebuildReason>,
        rebuild_deferred: bool,
        requested_vertex_updates: usize,
        dirty_vertices: usize,
        dirty_triangles: usize,
        dirty_leaf_nodes: usize,
        dirty_nodes: usize,
        refitted_leaf_nodes: usize,
        refitted_internal_nodes: usize,
        rebuilt_nodes: usize,
        quality_before: f64,
        quality_after_refit: f64,
    ) -> MeshQueryUpdateReport {
        MeshQueryUpdateReport {
            kind,
            rebuild_reason,
            rebuild_deferred,
            requested_vertex_updates,
            dirty_vertices,
            dirty_triangles,
            dirty_leaf_nodes,
            dirty_nodes,
            refitted_leaf_nodes,
            refitted_internal_nodes,
            rebuilt_nodes,
            quality_before,
            quality_after_refit,
            quality_after: self.current_quality,
            cumulative_refits: self.cumulative_refits,
            cumulative_rebuilds: self.cumulative_rebuilds,
            memory: self.memory(),
        }
    }
}

impl RefittableMeshQuery {
    fn finish_position_update(
        &mut self,
        requested_vertex_updates: usize,
        quality_before: f64,
        generation: u32,
    ) -> std::result::Result<MeshQueryUpdateReport, MeshQueryRefitError> {
        let dirty_vertex_count = self.dirty_vertices.len();
        if dirty_vertex_count == 0 {
            return Ok(self.make_report(
                MeshQueryUpdateKind::Unchanged,
                None,
                false,
                requested_vertex_updates,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                quality_before,
                quality_before,
            ));
        }

        self.dirty_triangles.clear();
        for &vertex in &self.dirty_vertices {
            let vertex = vertex as usize;
            let first = self.topology.vertex_triangle_offsets[vertex];
            let end = self.topology.vertex_triangle_offsets[vertex + 1];
            for &triangle in &self.topology.vertex_triangles[first..end] {
                let triangle_index = triangle as usize;
                if self.triangle_marks[triangle_index] != generation {
                    self.triangle_marks[triangle_index] = generation;
                    self.dirty_triangles.push(triangle);
                }
            }
        }
        let dirty_triangle_count = self.dirty_triangles.len();
        if dirty_triangle_count == 0 {
            return Ok(self.make_report(
                MeshQueryUpdateKind::PositionsOnly,
                None,
                false,
                requested_vertex_updates,
                dirty_vertex_count,
                0,
                0,
                0,
                0,
                0,
                0,
                quality_before,
                quality_before,
            ));
        }

        for &triangle in &self.dirty_triangles {
            let triangle_index = triangle as usize;
            let [a, b, c] = self.source_mesh.triangles()[triangle_index];
            self.triangle_vertices[triangle_index] = [
                Vec3::from(self.positions[a as usize]),
                Vec3::from(self.positions[b as usize]),
                Vec3::from(self.positions[c as usize]),
            ];
        }

        self.dirty_nodes.clear();
        for &triangle in &self.dirty_triangles {
            let leaf = self.topology.triangle_to_leaf[triangle as usize];
            if self.node_marks[leaf as usize] != generation {
                self.node_marks[leaf as usize] = generation;
                self.dirty_nodes.push(leaf);
            }
        }
        let dirty_leaf_nodes = self.dirty_nodes.len();
        // Smaller layouts keep cheap sparse ancestor walks. Larger layouts
        // benefit from sequential marker access at lower dirty-leaf density.
        let scan_mark_threshold = if self.node_marks.len() < 524_288 {
            self.node_marks.len() / 8
        } else {
            self.node_marks.len() / 64
        };
        if self.node_marks.len() >= 16_384 && dirty_leaf_nodes >= scan_mark_threshold {
            // Parents precede children. A reverse scan propagates every dirty
            // mark to its parent before visiting that parent, avoiding scattered
            // ancestor walks for broadly distributed edits. Existing leaf IDs
            // remain at the start of dirty_nodes for the leaf refit pass.
            for index in (0..self.node_marks.len()).rev() {
                if self.node_marks[index] != generation {
                    continue;
                }
                let parent = self.topology.parents[index];
                if parent != u32::MAX && self.node_marks[parent as usize] != generation {
                    self.node_marks[parent as usize] = generation;
                    self.dirty_nodes.push(parent);
                }
            }
        } else {
            for leaf_index in 0..dirty_leaf_nodes {
                let mut parent = self.topology.parents[self.dirty_nodes[leaf_index] as usize];
                while parent != u32::MAX {
                    if self.node_marks[parent as usize] == generation {
                        // A previous leaf already marked this entire ancestor path.
                        break;
                    }
                    self.node_marks[parent as usize] = generation;
                    self.dirty_nodes.push(parent);
                    parent = self.topology.parents[parent as usize];
                }
            }
        }
        let dirty_node_count = self.dirty_nodes.len();
        let dirty_fraction = dirty_triangle_count as f64 / self.triangle_order.len() as f64;
        let large_rebuild_requested =
            dirty_fraction >= f64::from(self.options.rebuild_dirty_triangle_fraction);
        let large_rebuild_deferred = if large_rebuild_requested {
            match self.rebuild_layout() {
                Ok(rebuilt_nodes) => {
                    self.cumulative_rebuilds = self.cumulative_rebuilds.saturating_add(1);
                    return Ok(self.make_report(
                        MeshQueryUpdateKind::Rebuild,
                        Some(MeshQueryRebuildReason::DirtyTriangleFraction),
                        false,
                        requested_vertex_updates,
                        dirty_vertex_count,
                        dirty_triangle_count,
                        dirty_leaf_nodes,
                        dirty_node_count,
                        0,
                        0,
                        rebuilt_nodes,
                        quality_before,
                        quality_before,
                    ));
                }
                Err(_) => true,
            }
        } else {
            false
        };

        // Recompute whole leaves, not just dirty triangle bounds. This is what
        // lets bounds shrink as well as grow after arbitrary repeated edits.
        let positions = &self.positions;
        let triangles = self.source_mesh.triangles();
        let order = &self.triangle_order;
        let refit_leaf = |node: &mut PackedBvhNode| {
            debug_assert!(node.is_leaf());
            let first = node.left_or_first as usize;
            let end = first + node.count() as usize;
            let mut bounds = crate::Bounds::empty();
            for &triangle in &order[first..end] {
                for &vertex in &triangles[triangle as usize] {
                    bounds.include_point(Vec3::from(positions[vertex as usize]));
                }
            }
            node.min = bounds.min.to_array();
            node.max = bounds.max.to_array();
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let parallel_leaves = dirty_leaf_nodes >= 16_384 && rayon::current_num_threads() > 1;
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let parallel_leaves = false;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        // Complete subtrees avoid the global leaf/internal barrier and can
        // amortize dispatch earlier. Keep legacy leaf and quality-cache
        // eligibility separate so the scheduling change preserves that policy.
        let subtree_internal_count = if self.topology.contiguous_preorder
            && dirty_leaf_nodes >= 8_192
            && rayon::current_num_threads() > 1
        {
            Some(refit_marked_subtree(
                &mut self.nodes,
                &self.node_marks,
                generation,
                0,
                &refit_leaf,
            ))
        } else {
            None
        };
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        let subtree_internal_count: Option<usize> = None;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if parallel_leaves && subtree_internal_count.is_none() {
            let marks = &self.node_marks;
            // Each node is exclusively borrowed by one worker. This dense
            // scan avoids random mutable indexing or extra per-update buffers.
            self.nodes
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, node)| {
                    if node.is_leaf() && marks[index] == generation {
                        refit_leaf(node);
                    }
                });
        }
        if !parallel_leaves && subtree_internal_count.is_none() {
            for leaf_index in 0..dirty_leaf_nodes {
                refit_leaf(&mut self.nodes[self.dirty_nodes[leaf_index] as usize]);
            }
        }
        // Every packed layout stores parents before children (checked when
        // building refit topology). Descending IDs therefore visit children
        // first, without random depth-array reads in a comparison sort.
        let mut refit_internal = |index: u32| {
            let node = self.nodes[index as usize];
            if node.is_leaf() {
                return 0;
            }
            let bounds = self.nodes[node.left_or_first as usize]
                .bounds()
                .union(self.nodes[node.right_or_count as usize].bounds());
            self.nodes[index as usize].min = bounds.min.to_array();
            self.nodes[index as usize].max = bounds.max.to_array();
            1
        };
        let refitted_internal_nodes = if let Some(count) = subtree_internal_count {
            count
        } else if self.node_marks.len() >= 16_384 && dirty_node_count >= self.node_marks.len() / 8 {
            // Dense updates already mark much of the hierarchy. Scanning its
            // compact marks in reverse gives exactly the same bottom-up order
            // without sorting a large list or changing the quality sum.
            self.node_marks
                .iter()
                .enumerate()
                .rev()
                .filter(|&(_, &mark)| mark == generation)
                .map(|(index, _)| refit_internal(index as u32))
                .sum()
        } else {
            self.dirty_nodes.sort_unstable();
            self.dirty_nodes
                .iter()
                .rev()
                .map(|&index| refit_internal(index))
                .sum()
        };

        self.cumulative_refits = self.cumulative_refits.saturating_add(1);
        self.current_quality = if self.nodes.len() >= 16_384
            && dirty_node_count < self.nodes.len() / 8
            && !parallel_leaves
        {
            self.sparse_refit_quality()
        } else {
            // Empty length invalidates the optional cache. Retain capacity for
            // a later sparse update without touching the dense bound loops.
            self.node_weighted_areas.clear();
            direct_refit_hierarchy_quality(&self.nodes)
        };
        let quality_after_refit = self.current_quality;
        let rebuild_reason = if large_rebuild_deferred {
            Some(MeshQueryRebuildReason::DirtyTriangleFraction)
        } else if dirty_triangle_count >= self.options.minimum_quality_rebuild_triangles
            && quality_after_refit >= self.baseline_quality * self.options.rebuild_quality_ratio
        {
            Some(MeshQueryRebuildReason::HierarchyQuality)
        } else {
            None
        };

        if let Some(reason) = rebuild_reason {
            if large_rebuild_deferred {
                return Ok(self.make_report(
                    MeshQueryUpdateKind::Refit,
                    Some(reason),
                    true,
                    requested_vertex_updates,
                    dirty_vertex_count,
                    dirty_triangle_count,
                    dirty_leaf_nodes,
                    dirty_node_count,
                    dirty_leaf_nodes,
                    refitted_internal_nodes,
                    0,
                    quality_before,
                    quality_after_refit,
                ));
            }
            match self.rebuild_layout() {
                Ok(rebuilt_nodes) => {
                    self.cumulative_rebuilds = self.cumulative_rebuilds.saturating_add(1);
                    return Ok(self.make_report(
                        MeshQueryUpdateKind::Rebuild,
                        Some(reason),
                        false,
                        requested_vertex_updates,
                        dirty_vertex_count,
                        dirty_triangle_count,
                        dirty_leaf_nodes,
                        dirty_node_count,
                        dirty_leaf_nodes,
                        refitted_internal_nodes,
                        rebuilt_nodes,
                        quality_before,
                        quality_after_refit,
                    ));
                }
                Err(MeshQueryRefitError::AllocationFailed) => {
                    return Ok(self.make_report(
                        MeshQueryUpdateKind::Refit,
                        Some(reason),
                        true,
                        requested_vertex_updates,
                        dirty_vertex_count,
                        dirty_triangle_count,
                        dirty_leaf_nodes,
                        dirty_node_count,
                        dirty_leaf_nodes,
                        refitted_internal_nodes,
                        0,
                        quality_before,
                        quality_after_refit,
                    ));
                }
                Err(error) => return Err(error),
            }
        }

        Ok(self.make_report(
            MeshQueryUpdateKind::Refit,
            None,
            false,
            requested_vertex_updates,
            dirty_vertex_count,
            dirty_triangle_count,
            dirty_leaf_nodes,
            dirty_node_count,
            dirty_leaf_nodes,
            refitted_internal_nodes,
            0,
            quality_before,
            quality_after_refit,
        ))
    }

    // Keep optional allocation/cache maintenance out of the dense update's
    // compiled body as well as its leaf/internal bound loops.
    #[inline(never)]
    fn sparse_refit_quality(&mut self) -> f64 {
        // Cache contributions, never a delta-updated/reassociated sum: retain
        // exactly the original index-order rounding and rebuild decisions.
        if self.node_weighted_areas.len() == self.nodes.len() {
            for &index in &self.dirty_nodes {
                self.node_weighted_areas[index as usize] =
                    refit_node_weighted_area(self.nodes[index as usize]);
            }
        } else {
            self.node_weighted_areas.clear();
            // Allocation failure must not fail a successful geometry update.
            if self
                .node_weighted_areas
                .try_reserve_exact(self.nodes.len())
                .is_err()
            {
                return direct_refit_hierarchy_quality(&self.nodes);
            }
            self.node_weighted_areas.extend(
                self.nodes
                    .iter()
                    .map(|&node| refit_node_weighted_area(node)),
            );
        }
        refit_hierarchy_quality(self.nodes[0], &self.node_weighted_areas)
    }

    fn rebuild_layout(&mut self) -> std::result::Result<usize, MeshQueryRefitError> {
        #[cfg(test)]
        query_full_dirty_rebuild_tests::rebuild_attempt()?;
        let bvh = match self.options.build_strategy {
            MeshQueryBuildStrategy::TraceOptimized => {
                Bvh::build_for_refit_queries_from_positions(&self.source_mesh, &self.positions)
            }
            MeshQueryBuildStrategy::FastBuild => {
                Bvh::build_for_fast_queries_from_positions(&self.source_mesh, &self.positions)
            }
        };
        let (nodes, triangle_order, max_depth, hierarchy) =
            finish_refit_layout(&self.source_mesh, bvh, build_refit_hierarchy)?;
        let quality = direct_refit_hierarchy_quality(&nodes);

        // The topology lengths are invariant, but a new hierarchy can have a
        // different node count. Resize marks and scratch before committing the
        // layout so allocation failure leaves the already-refitted tree intact.
        let mut node_marks = Vec::new();
        try_resize(&mut node_marks, nodes.len(), 0_u32)?;
        let mut dirty_nodes = Vec::new();
        dirty_nodes
            .try_reserve_exact(nodes.len())
            .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
        let rebuilt_nodes = nodes.len();
        self.nodes = nodes;
        self.node_weighted_areas.clear();
        self.triangle_order = triangle_order;
        self.max_depth = max_depth;
        // Incidence uses immutable source triangle IDs, not BVH order. Keep
        // its buffers across rebuilds. Only commit hierarchy-dependent fields
        // after every fallible allocation above has succeeded; a failed rebuild
        // must leave the old incidence and hierarchy available for refitting.
        self.topology.parents = hierarchy.parents;
        self.topology.triangle_to_leaf = hierarchy.triangle_to_leaf;
        self.topology.contiguous_preorder = hierarchy.contiguous_preorder;
        self.node_marks = node_marks;
        self.dirty_nodes = dirty_nodes;
        self.baseline_quality = quality;
        self.current_quality = quality;
        Ok(rebuilt_nodes)
    }

    fn triangle_vertices(&self, triangle: u32) -> [Vec3; 3] {
        self.triangle_vertices[triangle as usize]
    }
}

impl<'a> RefittableMeshQuerySnapshot<'a> {
    pub const fn query(self) -> &'a RefittableMeshQuery {
        self.query
    }

    pub fn closest_point(self, point: Vec3) -> ClosestPoint {
        let mut best = ClosestPoint {
            triangle: u32::MAX,
            position: Vec3::ZERO,
            barycentric: Vec3::ZERO,
            geometric_normal: Vec3::ZERO,
            distance_squared: f32::INFINITY,
        };
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(0);
        while let Some(index) = stack.pop() {
            let node = self.query.nodes[index as usize];
            if distance_squared_to_bounds(point, node.bounds()) > best.distance_squared {
                continue;
            }
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.query.triangle_order[first..end] {
                    let [a, b, c] = self.query.triangle_vertices(triangle);
                    let barycentric = closest_barycentric(point, a, b, c);
                    let position = a * barycentric.x + b * barycentric.y + c * barycentric.z;
                    let distance_squared = point.distance_squared(position);
                    if distance_squared < best.distance_squared
                        || (distance_squared == best.distance_squared && triangle < best.triangle)
                    {
                        best = ClosestPoint {
                            triangle,
                            position,
                            barycentric,
                            geometric_normal: (b - a).cross(c - a).normalize_or_zero(),
                            distance_squared,
                        };
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_distance =
                    distance_squared_to_bounds(point, self.query.nodes[left as usize].bounds());
                let right_distance =
                    distance_squared_to_bounds(point, self.query.nodes[right as usize].bounds());
                if left_distance <= right_distance {
                    if right_distance <= best.distance_squared {
                        stack.push(right);
                    }
                    if left_distance <= best.distance_squared {
                        stack.push(left);
                    }
                } else {
                    if left_distance <= best.distance_squared {
                        stack.push(left);
                    }
                    if right_distance <= best.distance_squared {
                        stack.push(right);
                    }
                }
            }
        }
        best
    }

    pub fn closest_points(self, points: &[Vec3]) -> Vec<ClosestPoint> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            return points
                .par_iter()
                .map(|&point| self.closest_point(point))
                .collect();
        }
        points
            .iter()
            .map(|&point| self.closest_point(point))
            .collect()
    }

    pub fn try_closest_points(
        self,
        points: &[Vec3],
    ) -> std::result::Result<Vec<ClosestPoint>, MeshQueryBatchError> {
        let mut results = Vec::new();
        results
            .try_reserve_exact(points.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        let Some(&first) = points.first() else {
            return Ok(results);
        };
        results.resize(points.len(), self.closest_point(first));
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_iter_mut()
                .zip(points.par_iter())
                .for_each(|(result, &point)| *result = self.closest_point(point));
            return Ok(results);
        }
        for (result, &point) in results.iter_mut().zip(points) {
            *result = self.closest_point(point);
        }
        Ok(results)
    }

    pub fn signed_distance(self, point: Vec3, fill_rule: FillRule) -> f32 {
        let (distance, oriented_sign) = self.nearest_distance(point);
        let inside = if fill_rule == FillRule::EvenOdd {
            self.contains_even_odd(point)
        } else {
            oriented_sign < 0.0
        };
        if inside { -distance } else { distance }
    }

    pub fn signed_distances(self, points: &[Vec3], fill_rule: FillRule) -> Vec<f32> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            return points
                .par_iter()
                .map(|&point| self.signed_distance(point, fill_rule))
                .collect();
        }
        points
            .iter()
            .map(|&point| self.signed_distance(point, fill_rule))
            .collect()
    }

    pub fn try_signed_distances(
        self,
        points: &[Vec3],
        fill_rule: FillRule,
    ) -> std::result::Result<Vec<f32>, MeshQueryBatchError> {
        let mut results = Vec::new();
        results
            .try_reserve_exact(points.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize(points.len(), 0.0);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_iter_mut()
                .zip(points.par_iter())
                .for_each(|(result, &point)| {
                    *result = self.signed_distance(point, fill_rule);
                });
            return Ok(results);
        }
        for (result, &point) in results.iter_mut().zip(points) {
            *result = self.signed_distance(point, fill_rule);
        }
        Ok(results)
    }

    pub fn contains(self, point: Vec3, fill_rule: FillRule) -> bool {
        if fill_rule == FillRule::EvenOdd {
            self.contains_even_odd(point)
        } else {
            self.nearest_distance(point).1 < 0.0
        }
    }

    pub fn classify(
        self,
        point: Vec3,
        fill_rule: FillRule,
        surface_tolerance: f32,
    ) -> PointLocation {
        let tolerance = if surface_tolerance.is_finite() {
            surface_tolerance.max(0.0)
        } else {
            0.0
        };
        let distance = self.signed_distance(point, fill_rule);
        if distance.abs() <= tolerance {
            PointLocation::OnSurface
        } else if distance < 0.0 {
            PointLocation::Inside
        } else {
            PointLocation::Outside
        }
    }

    pub fn raycast(self, ray: Ray) -> Option<RayHit> {
        self.raycast_max(ray, f32::INFINITY)
    }

    pub fn raycast_max(self, ray: Ray, max_distance: f32) -> Option<RayHit> {
        self.raycast_max_impl::<true>(ray, max_distance)
    }

    fn raycast_max_deferred_normal(self, ray: Ray, max_distance: f32) -> Option<RayHit> {
        self.raycast_max_deferred_normal_with_traversal(RayTraversal::new(ray), max_distance)
    }

    fn raycast_max_deferred_normal_with_traversal(
        self,
        traversal: RayTraversal,
        max_distance: f32,
    ) -> Option<RayHit> {
        let mut hit = self.raycast_max_with_traversal::<false>(traversal, max_distance)?;
        let [a, b, c] = self.query.triangle_vertices(hit.triangle);
        hit.geometric_normal = (b.as_dvec3() - a.as_dvec3())
            .cross(c.as_dvec3() - a.as_dvec3())
            .normalize_or_zero()
            .as_vec3();
        Some(hit)
    }

    fn raycast_max_impl<const COMPUTE_NORMAL: bool>(
        self,
        ray: Ray,
        max_distance: f32,
    ) -> Option<RayHit> {
        self.raycast_max_with_traversal::<COMPUTE_NORMAL>(RayTraversal::new(ray), max_distance)
    }

    fn raycast_max_with_traversal<const COMPUTE_NORMAL: bool>(
        self,
        traversal: RayTraversal,
        max_distance: f32,
    ) -> Option<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return None;
        }
        let ray = traversal.ray;
        let root = self.query.nodes[0];
        let finite_slabs = !traversal.has_parallel_axis()
            && (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
                .contains(&self.query.source_mesh.triangle_count())
            && traversal.finite_slab_products(root);
        let (root_near, _) = if finite_slabs {
            traversal.bounds_interval_finite(root, max_distance)?
        } else {
            traversal.bounds_interval(root, max_distance)?
        };
        if self.query.max_depth as usize + 2 <= 12 {
            self.raycast_max_from_root::<COMPUTE_NORMAL, 12>(
                ray,
                max_distance,
                traversal,
                root_near,
                finite_slabs,
            )
        } else if self.query.max_depth as usize + 2 <= 16 {
            self.raycast_max_from_root::<COMPUTE_NORMAL, 16>(
                ray,
                max_distance,
                traversal,
                root_near,
                finite_slabs,
            )
        } else if self.query.max_depth as usize + 2 <= 32 {
            self.raycast_max_from_root::<COMPUTE_NORMAL, 32>(
                ray,
                max_distance,
                traversal,
                root_near,
                finite_slabs,
            )
        } else {
            self.raycast_max_from_root::<COMPUTE_NORMAL, CLOSEST_POINT_STACK_CAPACITY>(
                ray,
                max_distance,
                traversal,
                root_near,
                finite_slabs,
            )
        }
    }

    fn raycast_max_from_root<const COMPUTE_NORMAL: bool, const STACK_CAPACITY: usize>(
        self,
        ray: Ray,
        max_distance: f32,
        traversal: RayTraversal,
        root_near: f32,
        finite_slabs: bool,
    ) -> Option<RayHit> {
        let mut best = None;
        let mut closest_distance = max_distance;
        debug_assert!(self.query.max_depth as usize + 2 <= STACK_CAPACITY);
        let mut stack = [(0_u32, 0.0_f32); STACK_CAPACITY];
        stack[0] = (0, root_near);
        let mut stack_len = 1_usize;
        while stack_len != 0 {
            stack_len -= 1;
            let (index, near) = stack[stack_len];
            if near > closest_distance {
                continue;
            }
            let node = self.query.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.query.triangle_order[first..end] {
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        intersect_refit_triangle::<COMPUTE_NORMAL>(
                            self.query.triangle_vertices(triangle),
                            traversal.prepared_ray,
                        )
                    else {
                        continue;
                    };
                    if distance > closest_distance {
                        continue;
                    }
                    let replace = distance < closest_distance
                        || best.as_ref().is_none_or(|hit: &RayHit| {
                            distance == hit.distance && triangle < hit.triangle
                        });
                    if replace {
                        closest_distance = distance;
                        best = Some(RayHit {
                            triangle,
                            position: ray.origin + ray.direction * distance,
                            barycentric,
                            geometric_normal,
                            distance,
                            front_face,
                        });
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let child_near = |child| {
                    let child = self.query.nodes[child as usize];
                    if finite_slabs {
                        traversal.bounds_interval_finite(child, closest_distance)
                    } else {
                        traversal.bounds_interval(child, closest_distance)
                    }
                    .map(|value| value.0)
                };
                let left_near = child_near(left);
                let right_near = child_near(right);
                match (left_near, right_near) {
                    (Some(left_near), Some(right_near)) if left_near <= right_near => {
                        stack[stack_len] = (right, right_near);
                        stack[stack_len + 1] = (left, left_near);
                        stack_len += 2;
                    }
                    (Some(left_near), Some(right_near)) => {
                        stack[stack_len] = (left, left_near);
                        stack[stack_len + 1] = (right, right_near);
                        stack_len += 2;
                    }
                    (Some(left_near), None) => {
                        stack[stack_len] = (left, left_near);
                        stack_len += 1;
                    }
                    (None, Some(right_near)) => {
                        stack[stack_len] = (right, right_near);
                        stack_len += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }

    pub fn raycast_all(self, ray: Ray, max_distance: f32) -> Vec<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return Vec::new();
        }
        let traversal = RayTraversal::new(ray);
        if traversal
            .bounds_interval(self.query.nodes[0], max_distance)
            .is_none()
        {
            return Vec::new();
        }
        let mut hits = Vec::new();
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(0);
        while let Some(index) = stack.pop() {
            let node = self.query.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.query.triangle_order[first..end] {
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        intersect_refit_triangle::<true>(
                            self.query.triangle_vertices(triangle),
                            traversal.prepared_ray,
                        )
                    else {
                        continue;
                    };
                    if distance <= max_distance {
                        hits.push(RayHit {
                            triangle,
                            position: ray.origin + ray.direction * distance,
                            barycentric,
                            geometric_normal,
                            distance,
                            front_face,
                        });
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                if traversal
                    .bounds_interval(self.query.nodes[left as usize], max_distance)
                    .is_some()
                {
                    stack.push(left);
                }
                if traversal
                    .bounds_interval(self.query.nodes[right as usize], max_distance)
                    .is_some()
                {
                    stack.push(right);
                }
            }
        }
        hits.sort_unstable_by(|left, right| {
            left.distance
                .partial_cmp(&right.distance)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.triangle.cmp(&right.triangle))
        });
        hits
    }

    pub fn raycast_max_batch(self, rays: &[(Ray, f32)]) -> Vec<Option<RayHit>> {
        let mut hits = Vec::new();
        self.raycast_max_batch_into(rays, &mut hits);
        hits
    }

    pub fn raycast_max_batch_into(self, rays: &[(Ray, f32)], hits: &mut Vec<Option<RayHit>>) {
        hits.resize(rays.len(), None);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            let chunk_size = if self.query.source_mesh.triangle_count() <= 65_536 {
                REFIT_SMALL_MESH_RAY_CHUNK
            } else {
                LARGE_MESH_RAY_CHUNK
            };
            hits.par_chunks_mut(chunk_size)
                .zip(rays.par_chunks(chunk_size))
                .for_each(|(hit_chunk, ray_chunk)| {
                    for (hit, &(ray, limit)) in hit_chunk.iter_mut().zip(ray_chunk) {
                        *hit = if self.query.source_mesh.triangle_count() <= 4_096 {
                            self.raycast_max_deferred_normal(ray, limit)
                        } else {
                            self.raycast_max(ray, limit)
                        };
                    }
                });
            return;
        }
        for (hit, &(ray, limit)) in hits.iter_mut().zip(rays) {
            *hit = self.raycast_max(ray, limit);
        }
    }

    /// Traces mesh-independent prepared rays while repeating all BVH and
    /// triangle work for the current deformation.
    pub fn raycast_prepared_max_batch_into(
        self,
        rays: &PreparedRayBatch,
        hits: &mut Vec<Option<RayHit>>,
    ) {
        hits.resize(rays.len(), None);
        let small_mesh = self.query.source_mesh.triangle_count() <= 4_096;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            let chunk_size = if self.query.source_mesh.triangle_count() <= 65_536 {
                REFIT_SMALL_MESH_RAY_CHUNK
            } else {
                LARGE_MESH_RAY_CHUNK
            };
            hits.par_chunks_mut(chunk_size)
                .zip(rays.rays.par_chunks(chunk_size))
                .for_each(|(hit_chunk, ray_chunk)| {
                    for (hit, &prepared) in hit_chunk.iter_mut().zip(ray_chunk) {
                        *hit = if small_mesh {
                            self.raycast_max_deferred_normal_with_traversal(
                                prepared.traversal,
                                prepared.max_distance,
                            )
                        } else {
                            self.raycast_max_with_traversal::<true>(
                                prepared.traversal,
                                prepared.max_distance,
                            )
                        };
                    }
                });
            return;
        }
        for (hit, &prepared) in hits.iter_mut().zip(&rays.rays) {
            *hit = if small_mesh {
                self.raycast_max_deferred_normal_with_traversal(
                    prepared.traversal,
                    prepared.max_distance,
                )
            } else {
                self.raycast_max_with_traversal::<true>(prepared.traversal, prepared.max_distance)
            };
        }
    }

    /// Ordered, reusable-storage counterpart for position/distance-only
    /// queries against the current deformation.
    pub fn raycast_prepared_projections_into(
        self,
        rays: &PreparedRayBatch,
        projections: &mut Vec<Option<RayProjection>>,
    ) {
        projections.resize(rays.len(), None);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            let chunk_size = if self.query.source_mesh.triangle_count() <= 65_536 {
                REFIT_SMALL_MESH_RAY_CHUNK
            } else {
                LARGE_MESH_RAY_CHUNK
            };
            projections
                .par_chunks_mut(chunk_size)
                .zip(rays.rays.par_chunks(chunk_size))
                .for_each(|(projection_chunk, ray_chunk)| {
                    for (projection, &prepared) in projection_chunk.iter_mut().zip(ray_chunk) {
                        *projection = self.raycast_projection_prepared(prepared);
                    }
                });
            return;
        }
        for (projection, &prepared) in projections.iter_mut().zip(&rays.rays) {
            *projection = self.raycast_projection_prepared(prepared);
        }
    }

    #[inline]
    fn raycast_projection_prepared(self, prepared: PreparedBoundedRay) -> Option<RayProjection> {
        if prepared.max_distance.is_nan() || prepared.max_distance < 0.0 {
            return None;
        }
        match prepared.traversal.prepared_ray.dominant_axis() {
            0 => self.raycast_projection_with_axis::<0>(prepared),
            1 => self.raycast_projection_with_axis::<1>(prepared),
            _ => self.raycast_projection_with_axis::<2>(prepared),
        }
    }

    #[inline]
    fn raycast_projection_with_axis<const AXIS: usize>(
        self,
        prepared: PreparedBoundedRay,
    ) -> Option<RayProjection> {
        let traversal = prepared.traversal;
        let root = self.query.nodes[0];
        let finite_slabs = !traversal.has_parallel_axis()
            && (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
                .contains(&self.query.source_mesh.triangle_count())
            && traversal.finite_slab_products(root);
        let (root_near, _) = if finite_slabs {
            traversal.bounds_interval_finite(root, prepared.max_distance)?
        } else {
            traversal.bounds_interval(root, prepared.max_distance)?
        };
        if self.query.max_depth as usize + 2 <= 12 {
            self.raycast_projection_from_root::<AXIS, 12>(
                prepared,
                root_near,
                finite_slabs,
            )
        } else if self.query.max_depth as usize + 2 <= 16 {
            self.raycast_projection_from_root::<AXIS, 16>(
                prepared,
                root_near,
                finite_slabs,
            )
        } else if self.query.max_depth as usize + 2 <= 32 {
            self.raycast_projection_from_root::<AXIS, 32>(
                prepared,
                root_near,
                finite_slabs,
            )
        } else {
            self.raycast_projection_from_root::<AXIS, CLOSEST_POINT_STACK_CAPACITY>(
                prepared,
                root_near,
                finite_slabs,
            )
        }
    }

    fn raycast_projection_from_root<const AXIS: usize, const STACK_CAPACITY: usize>(
        self,
        prepared: PreparedBoundedRay,
        root_near: f32,
        finite_slabs: bool,
    ) -> Option<RayProjection> {
        let traversal = prepared.traversal;
        let mut hit = false;
        let mut closest_distance = prepared.max_distance;
        debug_assert!(self.query.max_depth as usize + 2 <= STACK_CAPACITY);
        let mut stack = [(0_u32, 0.0_f32); STACK_CAPACITY];
        stack[0] = (0, root_near);
        let mut stack_len = 1_usize;
        while stack_len != 0 {
            stack_len -= 1;
            let (index, near) = stack[stack_len];
            if near > closest_distance {
                continue;
            }
            let node = self.query.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.query.triangle_order[first..end] {
                    let Some(distance) =
                        crate::ray_triangle::intersect_distance_prepared_axis::<AXIS>(
                            self.query.triangle_vertices(triangle),
                            traversal.prepared_ray,
                        )
                    else {
                        continue;
                    };
                    if distance <= closest_distance {
                        closest_distance = distance;
                        hit = true;
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let child_near = |child| {
                    let child = self.query.nodes[child as usize];
                    if finite_slabs {
                        traversal.bounds_interval_finite(child, closest_distance)
                    } else {
                        traversal.bounds_interval(child, closest_distance)
                    }
                    .map(|value| value.0)
                };
                let left_near = child_near(left);
                let right_near = child_near(right);
                match (left_near, right_near) {
                    (Some(left_near), Some(right_near)) if left_near <= right_near => {
                        stack[stack_len] = (right, right_near);
                        stack[stack_len + 1] = (left, left_near);
                        stack_len += 2;
                    }
                    (Some(left_near), Some(right_near)) => {
                        stack[stack_len] = (left, left_near);
                        stack[stack_len + 1] = (right, right_near);
                        stack_len += 2;
                    }
                    (Some(left_near), None) => {
                        stack[stack_len] = (left, left_near);
                        stack_len += 1;
                    }
                    (None, Some(right_near)) => {
                        stack[stack_len] = (right, right_near);
                        stack_len += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        hit.then(|| RayProjection {
            position: traversal.ray.origin + traversal.ray.direction * closest_distance,
            distance: closest_distance,
        })
    }

    pub fn raycast_all_batch(self, rays: &[(Ray, f32)]) -> Vec<Vec<RayHit>> {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            return rays
                .par_iter()
                .map(|&(ray, limit)| self.raycast_all(ray, limit))
                .collect();
        }
        rays.iter()
            .map(|&(ray, limit)| self.raycast_all(ray, limit))
            .collect()
    }

    pub fn raycast_max_batch_bounded(
        self,
        rays: &[(Ray, f32)],
        max_work: u64,
    ) -> std::result::Result<Vec<Option<RayHit>>, MeshQueryBatchError> {
        let budget = RaycastBatchBudget::new(max_work, usize::MAX);
        let mut results = Vec::new();
        results
            .try_reserve_exact(rays.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize(rays.len(), None);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_chunks_mut(PARALLEL_RAY_BUDGET_CHUNK)
                .zip(rays.par_chunks(PARALLEL_RAY_BUDGET_CHUNK))
                .try_for_each(|(result_chunk, ray_chunk)| {
                    let mut work = RaycastWork::new(&budget);
                    for (result, &(ray, max_distance)) in result_chunk.iter_mut().zip(ray_chunk) {
                        *result = self.raycast_max_with_work(ray, max_distance, &mut work)?;
                    }
                    work.flush()
                })?;
            return Ok(results);
        }
        let mut work = RaycastWork::new(&budget);
        for (result, &(ray, max_distance)) in results.iter_mut().zip(rays) {
            *result = self.raycast_max_with_work(ray, max_distance, &mut work)?;
        }
        work.flush()?;
        Ok(results)
    }

    pub fn raycast_all_batch_bounded(
        self,
        rays: &[(Ray, f32)],
        max_work: u64,
        max_hits: usize,
    ) -> std::result::Result<Vec<Vec<RayHit>>, MeshQueryBatchError> {
        let budget = RaycastBatchBudget::new(max_work, max_hits);
        let mut results = Vec::new();
        results
            .try_reserve_exact(rays.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize_with(rays.len(), Vec::new);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_chunks_mut(PARALLEL_RAY_BUDGET_CHUNK)
                .zip(rays.par_chunks(PARALLEL_RAY_BUDGET_CHUNK))
                .try_for_each(|(result_chunk, ray_chunk)| {
                    let mut work = RaycastWork::new(&budget);
                    for (result, &(ray, max_distance)) in result_chunk.iter_mut().zip(ray_chunk) {
                        *result =
                            self.raycast_all_with_work(ray, max_distance, &budget, &mut work)?;
                    }
                    work.flush()
                })?;
            return Ok(results);
        }
        let mut work = RaycastWork::new(&budget);
        for (result, &(ray, max_distance)) in results.iter_mut().zip(rays) {
            *result = self.raycast_all_with_work(ray, max_distance, &budget, &mut work)?;
        }
        work.flush()?;
        Ok(results)
    }

    fn raycast_max_with_work(
        self,
        ray: Ray,
        max_distance: f32,
        work: &mut RaycastWork<'_>,
    ) -> std::result::Result<Option<RayHit>, MeshQueryBatchError> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return Ok(None);
        }
        let traversal = RayTraversal::new(ray);
        work.record()?;
        let Some((root_near, _)) = traversal.bounds_interval(self.query.nodes[0], max_distance)
        else {
            return Ok(None);
        };
        let mut best = None;
        let mut closest_distance = max_distance;
        let mut stack = SmallVec::<[(u32, f32); 64]>::new();
        stack.push((0, root_near));
        while let Some((index, near)) = stack.pop() {
            if near > closest_distance {
                work.record()?;
                continue;
            }
            let node = self.query.nodes[index as usize];
            if node.is_leaf() {
                work.record_many(1 + u64::from(node.count()))?;
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.query.triangle_order[first..end] {
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        intersect_refit_triangle::<true>(
                            self.query.triangle_vertices(triangle),
                            traversal.prepared_ray,
                        )
                    else {
                        continue;
                    };
                    if distance > closest_distance {
                        continue;
                    }
                    let replace = distance < closest_distance
                        || best.as_ref().is_none_or(|hit: &RayHit| {
                            distance == hit.distance && triangle < hit.triangle
                        });
                    if replace {
                        closest_distance = distance;
                        best = Some(RayHit {
                            triangle,
                            position: ray.origin + ray.direction * distance,
                            barycentric,
                            geometric_normal,
                            distance,
                            front_face,
                        });
                    }
                }
            } else {
                work.record_many(3)?;
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_near = traversal
                    .bounds_interval(self.query.nodes[left as usize], closest_distance)
                    .map(|value| value.0);
                let right_near = traversal
                    .bounds_interval(self.query.nodes[right as usize], closest_distance)
                    .map(|value| value.0);
                match (left_near, right_near) {
                    (Some(left_near), Some(right_near)) if left_near <= right_near => {
                        stack.push((right, right_near));
                        stack.push((left, left_near));
                    }
                    (Some(left_near), Some(right_near)) => {
                        stack.push((left, left_near));
                        stack.push((right, right_near));
                    }
                    (Some(left_near), None) => stack.push((left, left_near)),
                    (None, Some(right_near)) => stack.push((right, right_near)),
                    (None, None) => {}
                }
            }
        }
        Ok(best)
    }

    fn raycast_all_with_work(
        self,
        ray: Ray,
        max_distance: f32,
        budget: &RaycastBatchBudget,
        work: &mut RaycastWork<'_>,
    ) -> std::result::Result<Vec<RayHit>, MeshQueryBatchError> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return Ok(Vec::new());
        }
        let traversal = RayTraversal::new(ray);
        work.record()?;
        if traversal
            .bounds_interval(self.query.nodes[0], max_distance)
            .is_none()
        {
            return Ok(Vec::new());
        }
        let mut hits = Vec::new();
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(0);
        while let Some(index) = stack.pop() {
            let node = self.query.nodes[index as usize];
            if node.is_leaf() {
                work.record_many(1 + u64::from(node.count()))?;
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.query.triangle_order[first..end] {
                    let Some((distance, barycentric, front_face, geometric_normal)) =
                        intersect_refit_triangle::<true>(
                            self.query.triangle_vertices(triangle),
                            traversal.prepared_ray,
                        )
                    else {
                        continue;
                    };
                    if distance <= max_distance {
                        work.record_hit()?;
                        hits.try_reserve(1)
                            .map_err(|_| budget.allocation_failed())?;
                        hits.push(RayHit {
                            triangle,
                            position: ray.origin + ray.direction * distance,
                            barycentric,
                            geometric_normal,
                            distance,
                            front_face,
                        });
                    }
                }
            } else {
                work.record_many(3)?;
                let left = node.left_or_first;
                let right = node.right_or_count;
                if traversal
                    .bounds_interval(self.query.nodes[left as usize], max_distance)
                    .is_some()
                {
                    stack.push(left);
                }
                if traversal
                    .bounds_interval(self.query.nodes[right as usize], max_distance)
                    .is_some()
                {
                    stack.push(right);
                }
            }
        }
        hits.sort_unstable_by(|left, right| {
            left.distance
                .partial_cmp(&right.distance)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.triangle.cmp(&right.triangle))
        });
        Ok(hits)
    }

    /// Exact even-odd containment ([`crate::exact_containment`]): inside the
    /// closed root box and an odd number of exact `+X` crossings.
    fn contains_even_odd(self, point: Vec3) -> bool {
        crate::bvh::exact_even_odd_in(&self.query.nodes, point, |ordered| {
            self.query.triangle_vertices(self.query.triangle_order[ordered])
        })
    }


    fn nearest_distance(self, point: Vec3) -> (f32, f32) {
        let mut best_distance_squared = f32::INFINITY;
        let mut best_oriented_sign = 1.0;
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(0);
        while let Some(index) = stack.pop() {
            let node = self.query.nodes[index as usize];
            if distance_squared_to_bounds(point, node.bounds()) > best_distance_squared {
                continue;
            }
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.query.triangle_order[first..end] {
                    let [a, b, c] = self.query.triangle_vertices(triangle);
                    let closest = refit_closest_point_on_triangle(point, a, b, c);
                    let delta = point - closest;
                    let distance_squared = delta.length_squared();
                    if distance_squared < best_distance_squared {
                        best_distance_squared = distance_squared;
                        let normal = (b - a).cross(c - a);
                        best_oriented_sign = if normal.dot(delta) < 0.0 { -1.0 } else { 1.0 };
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let left_distance =
                    distance_squared_to_bounds(point, self.query.nodes[left as usize].bounds());
                let right_distance =
                    distance_squared_to_bounds(point, self.query.nodes[right as usize].bounds());
                if left_distance < right_distance {
                    if right_distance <= best_distance_squared {
                        stack.push(right);
                    }
                    if left_distance <= best_distance_squared {
                        stack.push(left);
                    }
                } else {
                    if left_distance <= best_distance_squared {
                        stack.push(left);
                    }
                    if right_distance <= best_distance_squared {
                        stack.push(right);
                    }
                }
            }
        }
        (best_distance_squared.sqrt(), best_oriented_sign)
    }
}

fn validate_refit_options(
    options: MeshQueryRefitOptions,
) -> std::result::Result<(), MeshQueryRefitError> {
    if !options.rebuild_dirty_triangle_fraction.is_finite()
        || !(0.0..=1.0).contains(&options.rebuild_dirty_triangle_fraction)
        || options.rebuild_dirty_triangle_fraction == 0.0
        || !options.rebuild_quality_ratio.is_finite()
        || options.rebuild_quality_ratio < 1.0
    {
        return Err(MeshQueryRefitError::InvalidPolicy);
    }
    Ok(())
}

fn build_refit_layout<T>(
    mesh: &Mesh,
    strategy: MeshQueryBuildStrategy,
    metadata: impl FnOnce(
        &Mesh,
        &[PackedBvhNode],
        &[u32],
    ) -> std::result::Result<T, MeshQueryRefitError>,
) -> std::result::Result<(Vec<PackedBvhNode>, Vec<u32>, u32, T), MeshQueryRefitError> {
    let bvh = match strategy {
        MeshQueryBuildStrategy::TraceOptimized => Bvh::build_for_refit_queries(mesh),
        MeshQueryBuildStrategy::FastBuild => Bvh::build_for_fast_queries(mesh),
    };
    finish_refit_layout(mesh, bvh, metadata)
}

fn finish_refit_layout<T>(
    mesh: &Mesh,
    bvh: Bvh,
    metadata: impl FnOnce(
        &Mesh,
        &[PackedBvhNode],
        &[u32],
    ) -> std::result::Result<T, MeshQueryRefitError>,
) -> std::result::Result<(Vec<PackedBvhNode>, Vec<u32>, u32, T), MeshQueryRefitError> {
    // Transfer exact-capacity buffers without copying. Serial builders can
    // reserve excess space; retain the previous compact/fallible copy there
    // rather than silently increasing persistent refit memory.
    let nodes = if bvh.nodes.capacity() == bvh.nodes.len() {
        bvh.nodes
    } else {
        try_copy_slice(&bvh.nodes)?
    };
    let triangle_order = if bvh.triangle_order.capacity() == bvh.triangle_order.len() {
        bvh.triangle_order
    } else {
        try_copy_slice(&bvh.triangle_order)?
    };
    let max_depth = bvh.max_depth;
    // Complete metadata before dropping any unused BVH buffers. In particular,
    // constructor incidence retains the established preparation lifetimes.
    let metadata = metadata(mesh, &nodes, &triangle_order)?;
    Ok((nodes, triangle_order, max_depth, metadata))
}

fn build_refit_hierarchy(
    mesh: &Mesh,
    nodes: &[PackedBvhNode],
    triangle_order: &[u32],
) -> std::result::Result<RefitHierarchy, MeshQueryRefitError> {
    with_refit_hierarchy(mesh, nodes, triangle_order, Ok)
}

fn build_refit_topology(
    mesh: &Mesh,
    nodes: &[PackedBvhNode],
    triangle_order: &[u32],
) -> std::result::Result<RefitTopology, MeshQueryRefitError> {
    with_refit_hierarchy(mesh, nodes, triangle_order, |hierarchy| {
        build_refit_incidence(mesh, hierarchy)
    })
}

fn with_refit_hierarchy<T>(
    mesh: &Mesh,
    nodes: &[PackedBvhNode],
    triangle_order: &[u32],
    finish: impl FnOnce(RefitHierarchy) -> std::result::Result<T, MeshQueryRefitError>,
) -> std::result::Result<T, MeshQueryRefitError> {
    let mut parents = Vec::new();
    try_resize(&mut parents, nodes.len(), u32::MAX)?;
    let mut triangle_to_leaf = Vec::new();
    try_resize(&mut triangle_to_leaf, mesh.triangle_count(), u32::MAX)?;
    let mut stack = Vec::new();
    stack
        .try_reserve_exact(nodes.len())
        .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
    stack.push((0_u32, u32::MAX));
    let mut visited_nodes = 0;
    let mut contiguous_preorder = true;
    while let Some((index, parent)) = stack.pop() {
        contiguous_preorder &= index as usize == visited_nodes;
        visited_nodes += 1;
        parents[index as usize] = parent;
        let node = nodes[index as usize];
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            let end = first + node.count() as usize;
            for &triangle in &triangle_order[first..end] {
                triangle_to_leaf[triangle as usize] = index;
            }
        } else {
            assert!(node.left_or_first > index && node.right_or_count > index);
            stack.push((node.right_or_count, index));
            stack.push((node.left_or_first, index));
        }
    }
    contiguous_preorder &= visited_nodes == nodes.len();
    debug_assert!(triangle_to_leaf.iter().all(|&leaf| leaf != u32::MAX));

    let metadata = finish(RefitHierarchy {
        parents,
        triangle_to_leaf,
        contiguous_preorder,
    });
    // Preserve the constructor's former stack-allocation lifetime through CSR
    // construction; a hierarchy-only rebuild still releases it on return.
    drop(stack);
    metadata
}

fn build_refit_incidence(
    mesh: &Mesh,
    hierarchy: RefitHierarchy,
) -> std::result::Result<RefitTopology, MeshQueryRefitError> {
    let mut counts = Vec::new();
    try_resize(&mut counts, mesh.vertex_count(), 0_usize)?;
    for triangle in mesh.triangles() {
        for &vertex in triangle {
            counts[vertex as usize] = counts[vertex as usize]
                .checked_add(1)
                .ok_or(MeshQueryRefitError::AllocationFailed)?;
        }
    }
    let offset_count = mesh
        .vertex_count()
        .checked_add(1)
        .ok_or(MeshQueryRefitError::AllocationFailed)?;
    let mut vertex_triangle_offsets = Vec::new();
    try_resize(&mut vertex_triangle_offsets, offset_count, 0_usize)?;
    for vertex in 0..mesh.vertex_count() {
        vertex_triangle_offsets[vertex + 1] = vertex_triangle_offsets[vertex]
            .checked_add(counts[vertex])
            .ok_or(MeshQueryRefitError::AllocationFailed)?;
    }
    let incident_count = vertex_triangle_offsets[mesh.vertex_count()];
    let mut vertex_triangles = Vec::new();
    try_resize(&mut vertex_triangles, incident_count, 0_u32)?;
    let mut cursors = try_copy_slice(&vertex_triangle_offsets[..mesh.vertex_count()])?;
    for (triangle, indices) in mesh.triangles().iter().enumerate() {
        let triangle =
            u32::try_from(triangle).map_err(|_| MeshQueryRefitError::AllocationFailed)?;
        for &vertex in indices {
            let cursor = &mut cursors[vertex as usize];
            vertex_triangles[*cursor] = triangle;
            *cursor += 1;
        }
    }

    Ok(RefitTopology {
        parents: hierarchy.parents,
        triangle_to_leaf: hierarchy.triangle_to_leaf,
        vertex_triangle_offsets,
        vertex_triangles,
        contiguous_preorder: hierarchy.contiguous_preorder,
    })
}

/// Refit independent contiguous subtrees with exclusive slice ownership. Every
/// child completes before its parent; no atomic bounds, scatter writes or extra
/// per-frame allocation is needed. Call only for validated preorder layouts.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn refit_marked_subtree(
    nodes: &mut [PackedBvhNode],
    marks: &[u32],
    generation: u32,
    base: u32,
    refit_leaf: &(impl Fn(&mut PackedBvhNode) + Sync),
) -> usize {
    if marks[0] != generation {
        return 0;
    }
    if nodes.len() < 8_192 {
        let mut internal_count = 0;
        for index in (0..nodes.len()).rev() {
            if marks[index] != generation {
                continue;
            }
            let node = nodes[index];
            if node.is_leaf() {
                refit_leaf(&mut nodes[index]);
            } else {
                let bounds = nodes[(node.left_or_first - base) as usize]
                    .bounds()
                    .union(nodes[(node.right_or_count - base) as usize].bounds());
                nodes[index].min = bounds.min.to_array();
                nodes[index].max = bounds.max.to_array();
                internal_count += 1;
            }
        }
        return internal_count;
    }
    let node = nodes[0];
    debug_assert!(!node.is_leaf());
    debug_assert_eq!(node.left_or_first, base + 1);
    let right_offset = (node.right_or_count - base) as usize;
    let (root, children) = nodes.split_first_mut().expect("subtree has a root");
    let (left, right) = children.split_at_mut(right_offset - 1);
    let (left_count, right_count) = rayon::join(
        || {
            refit_marked_subtree(
                left,
                &marks[1..right_offset],
                generation,
                base + 1,
                refit_leaf,
            )
        },
        || {
            refit_marked_subtree(
                right,
                &marks[right_offset..],
                generation,
                node.right_or_count,
                refit_leaf,
            )
        },
    );
    let bounds = left[0].bounds().union(right[0].bounds());
    root.min = bounds.min.to_array();
    root.max = bounds.max.to_array();
    left_count + right_count + 1
}

fn try_resize<T: Clone>(
    values: &mut Vec<T>,
    len: usize,
    value: T,
) -> std::result::Result<(), MeshQueryRefitError> {
    values
        .try_reserve_exact(len)
        .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
    values.resize(len, value);
    Ok(())
}

fn try_copy_slice<T: Copy>(values: &[T]) -> std::result::Result<Vec<T>, MeshQueryRefitError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(values.len())
        .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
    result.extend_from_slice(values);
    Ok(result)
}

fn try_clone_attributes(
    attributes: &MeshAttributes,
) -> std::result::Result<MeshAttributes, MeshQueryRefitError> {
    Ok(MeshAttributes {
        normals: attributes
            .normals
            .as_deref()
            .map(try_copy_slice)
            .transpose()?,
        tangents: attributes
            .tangents
            .as_deref()
            .map(try_copy_slice)
            .transpose()?,
        tex_coords_0: attributes
            .tex_coords_0
            .as_deref()
            .map(try_copy_slice)
            .transpose()?,
        colors_0: attributes
            .colors_0
            .as_deref()
            .map(try_copy_slice)
            .transpose()?,
    })
}

#[inline(always)]
fn refit_node_surface_area(node: PackedBvhNode) -> f64 {
    let dx = (f64::from(node.max[0]) - f64::from(node.min[0])).max(0.0);
    let dy = (f64::from(node.max[1]) - f64::from(node.min[1])).max(0.0);
    let dz = (f64::from(node.max[2]) - f64::from(node.min[2])).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

#[inline(always)]
fn refit_node_weighted_area(node: PackedBvhNode) -> f64 {
    let weight = if node.is_leaf() {
        f64::from(node.count().max(1))
    } else {
        1.0
    };
    refit_node_surface_area(node) * weight
}

fn direct_refit_hierarchy_quality(nodes: &[PackedBvhNode]) -> f64 {
    let root_area = refit_node_surface_area(nodes[0]);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if nodes.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime detection establishes the helper's required feature.
        let sum = unsafe { refit_weighted_area_sum_avx2(nodes) };
        return refit_quality_from_area_sum(root_area, nodes.len(), sum);
    }
    let sum = nodes
        .iter()
        .fold(0.0, |sum, &node| sum + refit_node_weighted_area(node));
    refit_quality_from_area_sum(root_area, nodes.len(), sum)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn refit_weighted_area_sum_avx2(nodes: &[PackedBvhNode]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let mut sum = 0.0;
    let mut chunks = nodes.chunks_exact(4);
    for chunk in &mut chunks {
        let delta = |axis: usize| {
            let min = _mm256_setr_pd(
                f64::from(chunk[0].min[axis]),
                f64::from(chunk[1].min[axis]),
                f64::from(chunk[2].min[axis]),
                f64::from(chunk[3].min[axis]),
            );
            let max = _mm256_setr_pd(
                f64::from(chunk[0].max[axis]),
                f64::from(chunk[1].max[axis]),
                f64::from(chunk[2].max[axis]),
                f64::from(chunk[3].max[axis]),
            );
            _mm256_max_pd(_mm256_sub_pd(max, min), _mm256_setzero_pd())
        };
        let dx = delta(0);
        let dy = delta(1);
        let dz = delta(2);
        let weight = |node: PackedBvhNode| {
            if node.is_leaf() {
                f64::from(node.count().max(1))
            } else {
                1.0
            }
        };
        let weights = _mm256_setr_pd(
            weight(chunk[0]),
            weight(chunk[1]),
            weight(chunk[2]),
            weight(chunk[3]),
        );
        // No fused multiply-add or reduction: each lane retains the scalar
        // formula, followed by the original index-order sum across lanes.
        let area = _mm256_mul_pd(
            _mm256_set1_pd(2.0),
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(dx, dy), _mm256_mul_pd(dy, dz)),
                _mm256_mul_pd(dz, dx),
            ),
        );
        let weighted = _mm256_mul_pd(area, weights);
        let mut areas = [0.0_f64; 4];
        // SAFETY: areas owns four writable doubles; unaligned stores are allowed.
        unsafe { _mm256_storeu_pd(areas.as_mut_ptr(), weighted) };
        for area in areas {
            sum += area;
        }
    }
    for &node in chunks.remainder() {
        sum += refit_node_weighted_area(node);
    }
    sum
}

fn refit_hierarchy_quality(root: PackedBvhNode, areas: &[f64]) -> f64 {
    let weighted_area = areas.iter().fold(0.0, |sum, &area| sum + area);
    refit_quality_from_sum(root, areas.len(), weighted_area)
}

fn refit_quality_from_sum(root: PackedBvhNode, node_count: usize, weighted_area: f64) -> f64 {
    let root_area = refit_node_surface_area(root);
    refit_quality_from_area_sum(root_area, node_count, weighted_area)
}

fn refit_quality_from_area_sum(root_area: f64, node_count: usize, weighted_area: f64) -> f64 {
    let quality = if root_area > 0.0 {
        weighted_area / root_area
    } else {
        node_count as f64
    };
    if quality.is_finite() {
        quality.max(f64::MIN_POSITIVE)
    } else {
        f64::MAX
    }
}

fn intersect_refit_triangle<const COMPUTE_NORMAL: bool>(
    vertices: [Vec3; 3],
    ray: crate::ray_triangle::PreparedRay,
) -> Option<(f32, Vec3, bool, Vec3)> {
    crate::ray_triangle::intersect_prepared::<COMPUTE_NORMAL>(vertices, ray)
}

// Keep operation order identical to the immutable BVH's distance primitive so
// scalar signed distances remain bit-for-bit equal after either refit or
// rebuild. Degenerate triangle soups are intentionally accepted.
fn refit_closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }

    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let edge = c - b;
        return b + edge * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }

    let denominator = (va + vb + vc).recip();
    let v = vb * denominator;
    let w = vc * denominator;
    a + ab * v + ac * w
}

impl<'a> MeshQueryInstance<'a> {
    fn new(query: &'a MeshQuery, transform: Mat4) -> Result<Self> {
        let similarity = decompose_uniform_similarity(transform)?;
        let local_bounds = query.mesh.bounds();
        let world_bounds = local_bounds.transformed(transform);
        if local_bounds.min.cmple(local_bounds.max).all()
            && (!world_bounds.min.is_finite() || !world_bounds.max.is_finite())
        {
            return Err(Error::UnsupportedTransform);
        }
        Ok(Self {
            query,
            transform,
            local_from_world: similarity.local_from_world,
            normal_from_local: similarity.normal_from_local,
            uniform_scale: similarity.uniform_scale,
            orientation_sign: similarity.orientation_sign,
        })
    }

    pub const fn query(self) -> &'a MeshQuery {
        self.query
    }

    pub const fn transform(self) -> Mat4 {
        self.transform
    }

    pub const fn uniform_scale(self) -> f32 {
        self.uniform_scale
    }

    pub fn closest_point(self, world_point: Vec3) -> ClosestPoint {
        let mut result = self
            .query
            .closest_point(self.local_from_world.transform_point3(world_point));
        result.position = self.transform.transform_point3(result.position);
        result.geometric_normal = self.transform_normal(result.geometric_normal);
        result.distance_squared = world_point.distance_squared(result.position);
        result
    }

    pub fn signed_distance(self, world_point: Vec3, fill_rule: FillRule) -> f32 {
        let local_point = self.local_from_world.transform_point3(world_point);
        let mut distance = self.query.signed_distance(local_point, fill_rule) * self.uniform_scale;
        if fill_rule == FillRule::OrientedSheet {
            distance *= self.orientation_sign;
        }
        distance
    }

    pub fn contains(self, world_point: Vec3, fill_rule: FillRule) -> bool {
        if fill_rule == FillRule::EvenOdd {
            self.query.contains(
                self.local_from_world.transform_point3(world_point),
                fill_rule,
            )
        } else {
            self.signed_distance(world_point, fill_rule) < 0.0
        }
    }

    pub fn classify(
        self,
        world_point: Vec3,
        fill_rule: FillRule,
        surface_tolerance: f32,
    ) -> PointLocation {
        let tolerance = if surface_tolerance.is_finite() {
            surface_tolerance.max(0.0)
        } else {
            0.0
        };
        let distance = self.signed_distance(world_point, fill_rule);
        if distance.abs() <= tolerance {
            PointLocation::OnSurface
        } else if distance < 0.0 {
            PointLocation::Inside
        } else {
            PointLocation::Outside
        }
    }

    pub fn raycast(self, world_ray: Ray) -> Option<RayHit> {
        self.raycast_max(world_ray, f32::INFINITY)
    }

    pub fn raycast_max(self, world_ray: Ray, max_distance: f32) -> Option<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return None;
        }
        let local_ray = self.local_ray(world_ray).ok()?;
        let local_limit = max_distance / self.uniform_scale;
        self.query
            .raycast_max(local_ray, local_limit)
            .map(|hit| self.world_hit(world_ray, hit))
    }

    /// Bounded batch counterpart of [`Self::raycast_max`] which keeps the
    /// parent query and BVH in local space.
    pub fn raycast_max_batch_bounded(
        self,
        world_rays: &[(Ray, f32)],
        max_work: u64,
    ) -> std::result::Result<Vec<Option<RayHit>>, MeshQueryBatchError> {
        let budget = RaycastBatchBudget::new(max_work, usize::MAX);
        let mut results = Vec::new();
        results
            .try_reserve_exact(world_rays.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize(world_rays.len(), None);
        let trace = |world_ray: Ray, max_distance: f32, work: &mut RaycastWork<'_>| {
            if max_distance.is_nan() || max_distance < 0.0 {
                return Ok(None);
            }
            let Ok(local_ray) = self.local_ray(world_ray) else {
                return Ok(None);
            };
            Ok(self
                .query
                .raycast_max_with_work(local_ray, max_distance / self.uniform_scale, work)?
                .map(|hit| self.world_hit(world_ray, hit)))
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if world_rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_chunks_mut(PARALLEL_RAY_BUDGET_CHUNK)
                .zip(world_rays.par_chunks(PARALLEL_RAY_BUDGET_CHUNK))
                .try_for_each(|(result_chunk, ray_chunk)| {
                    let mut work = RaycastWork::new(&budget);
                    for (result, &(ray, max_distance)) in result_chunk.iter_mut().zip(ray_chunk) {
                        *result = trace(ray, max_distance, &mut work)?;
                    }
                    work.flush()
                })?;
            return Ok(results);
        }
        let mut work = RaycastWork::new(&budget);
        for (result, &(ray, max_distance)) in results.iter_mut().zip(world_rays) {
            *result = trace(ray, max_distance, &mut work)?;
        }
        work.flush()?;
        Ok(results)
    }

    pub fn raycast_all(self, world_ray: Ray, max_distance: f32) -> Vec<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            return Vec::new();
        }
        let Ok(local_ray) = self.local_ray(world_ray) else {
            return Vec::new();
        };
        self.query
            .raycast_all(local_ray, max_distance / self.uniform_scale)
            .into_iter()
            .map(|hit| self.world_hit(world_ray, hit))
            .collect()
    }

    /// Bounded batch counterpart of [`Self::raycast_all`] which keeps the
    /// parent query and BVH in local space.
    pub fn raycast_all_batch_bounded(
        self,
        world_rays: &[(Ray, f32)],
        max_work: u64,
        max_hits: usize,
    ) -> std::result::Result<Vec<Vec<RayHit>>, MeshQueryBatchError> {
        let budget = RaycastBatchBudget::new(max_work, max_hits);
        let mut results = Vec::new();
        results
            .try_reserve_exact(world_rays.len())
            .map_err(|_| MeshQueryBatchError::AllocationFailed)?;
        results.resize_with(world_rays.len(), Vec::new);
        let trace = |world_ray: Ray, max_distance: f32, work: &mut RaycastWork<'_>| {
            if max_distance.is_nan() || max_distance < 0.0 {
                return Ok(Vec::new());
            }
            let Ok(local_ray) = self.local_ray(world_ray) else {
                return Ok(Vec::new());
            };
            let mut hits = self.query.raycast_all_with_work(
                local_ray,
                max_distance / self.uniform_scale,
                &budget,
                work,
            )?;
            for hit in &mut hits {
                *hit = self.world_hit(world_ray, *hit);
            }
            Ok(hits)
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if world_rays.len() >= PARALLEL_RAY_BATCH_THRESHOLD {
            results
                .par_chunks_mut(PARALLEL_RAY_BUDGET_CHUNK)
                .zip(world_rays.par_chunks(PARALLEL_RAY_BUDGET_CHUNK))
                .try_for_each(|(result_chunk, ray_chunk)| {
                    let mut work = RaycastWork::new(&budget);
                    for (result, &(ray, max_distance)) in result_chunk.iter_mut().zip(ray_chunk) {
                        *result = trace(ray, max_distance, &mut work)?;
                    }
                    work.flush()
                })?;
            return Ok(results);
        }
        let mut work = RaycastWork::new(&budget);
        for (result, &(ray, max_distance)) in results.iter_mut().zip(world_rays) {
            *result = trace(ray, max_distance, &mut work)?;
        }
        work.flush()?;
        Ok(results)
    }

    fn local_ray(self, world_ray: Ray) -> Result<Ray> {
        let origin = self.local_from_world.transform_point3(world_ray.origin);
        let direction = self.local_from_world.transform_vector3(world_ray.direction);
        // Identity/translation transforms must not perturb a serialized unit
        // direction by normalizing it a second time, especially at vertices.
        if direction == world_ray.direction {
            Ray::from_normalized(origin, direction)
        } else {
            Ray::new(origin, direction)
        }
    }

    fn world_hit(self, world_ray: Ray, mut hit: RayHit) -> RayHit {
        if self.transform == Mat4::IDENTITY {
            return hit;
        }
        hit.position = self.transform.transform_point3(hit.position);
        hit.geometric_normal = self.transform_normal(hit.geometric_normal);
        hit.distance = stable_distance(world_ray.origin, hit.position);
        hit.front_face = world_ray.direction.dot(hit.geometric_normal) < 0.0;
        hit
    }

    fn transform_normal(self, local_normal: Vec3) -> Vec3 {
        (self.normal_from_local * local_normal * self.orientation_sign).normalize_or_zero()
    }
}

fn stable_distance(a: Vec3, b: Vec3) -> f32 {
    (a.as_dvec3() - b.as_dvec3()).length() as f32
}

fn stable_normalize(vector: Vec3) -> Option<Vec3> {
    let scale = vector.abs().max_element();
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let scaled = vector / scale;
    let length = scaled.length();
    if length == 0.0 || !length.is_finite() {
        None
    } else {
        Some(scaled / length)
    }
}

fn distance_squared_to_bounds(point: Vec3, bounds: crate::Bounds) -> f32 {
    let below = (bounds.min - point).max(Vec3::ZERO);
    let above = (point - bounds.max).max(Vec3::ZERO);
    (below + above).length_squared()
}

fn closest_barycentric(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    if closest_triangle_is_degenerate(a, b, c) {
        let candidates = [
            closest_segment_barycentric(point, a, b, Vec3::X, Vec3::Y),
            closest_segment_barycentric(point, b, c, Vec3::Y, Vec3::Z),
            closest_segment_barycentric(point, c, a, Vec3::Z, Vec3::X),
        ];
        return candidates
            .into_iter()
            .min_by(|left, right| {
                let left_point = a * left.x + b * left.y + c * left.z;
                let right_point = a * right.x + b * right.y + c * right.z;
                point
                    .distance_squared(left_point)
                    .partial_cmp(&point.distance_squared(right_point))
                    .unwrap_or(Ordering::Equal)
            })
            .unwrap_or(Vec3::X);
    }
    closest_barycentric_nondegenerate_with_edges(point, a, b, c, ab, ac)
}

fn closest_barycentric_nondegenerate(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    closest_barycentric_nondegenerate_with_edges(point, a, b, c, b - a, c - a)
}

fn closest_barycentric_nondegenerate_with_edges(
    point: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    ab: Vec3,
    ac: Vec3,
) -> Vec3 {
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return Vec3::X;
    }

    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return Vec3::Y;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return Vec3::new(1.0 - v, v, 0.0);
    }

    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return Vec3::Z;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return Vec3::new(1.0 - w, 0.0, w);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return Vec3::new(0.0, 1.0 - w, w);
    }

    let denominator = va + vb + vc;
    if denominator == 0.0 || !denominator.is_finite() {
        // Degenerate facets are valid triangle-soup input. Fall back to the
        // closest indexed vertex deterministically instead of returning NaN.
        let distances = [
            point.distance_squared(a),
            point.distance_squared(b),
            point.distance_squared(c),
        ];
        return if distances[0] <= distances[1] && distances[0] <= distances[2] {
            Vec3::X
        } else if distances[1] <= distances[2] {
            Vec3::Y
        } else {
            Vec3::Z
        };
    }
    let inverse = denominator.recip();
    let v = vb * inverse;
    let w = vc * inverse;
    Vec3::new(1.0 - v - w, v, w)
}

fn closest_segment_barycentric(
    point: Vec3,
    a: Vec3,
    b: Vec3,
    barycentric_a: Vec3,
    barycentric_b: Vec3,
) -> Vec3 {
    let edge = b - a;
    let denominator = edge.length_squared();
    if denominator == 0.0 {
        return barycentric_a;
    }
    let interpolation = ((point - a).dot(edge) / denominator).clamp(0.0, 1.0);
    barycentric_a.lerp(barycentric_b, interpolation)
}

#[derive(Clone, Copy)]
struct RayTraversal {
    ray: Ray,
    inverse_direction: Vec3,
    parallel_axes: [bool; 3],
    prepared_ray: crate::ray_triangle::PreparedRay,
}

impl RayTraversal {
    fn new(ray: Ray) -> Self {
        Self {
            ray,
            inverse_direction: ray.direction.recip(),
            parallel_axes: [
                ray.direction.x == 0.0,
                ray.direction.y == 0.0,
                ray.direction.z == 0.0,
            ],
            prepared_ray: crate::ray_triangle::PreparedRay::new(ray.origin, ray.direction),
        }
    }

    fn has_parallel_axis(self) -> bool {
        self.parallel_axes.iter().any(|&parallel| parallel)
    }

    fn bounds_interval(self, node: PackedBvhNode, max_distance: f32) -> Option<(f32, f32)> {
        self.bounds_interval_mode::<true>(node, max_distance)
    }

    fn bounds_interval_mode<const CHECK_PARALLEL: bool>(
        self,
        node: PackedBvhNode,
        max_distance: f32,
    ) -> Option<(f32, f32)> {
        let mut near = 0.0_f32;
        let mut far = max_distance;
        for axis in 0..3 {
            let origin = self.ray.origin[axis];
            if CHECK_PARALLEL && self.parallel_axes[axis] {
                if origin < node.min[axis] || origin > node.max[axis] {
                    return None;
                }
                continue;
            }
            let inverse = self.inverse_direction[axis];
            let mut a = (node.min[axis] - origin) * inverse;
            let mut b = (node.max[axis] - origin) * inverse;
            if !a.is_finite() || !b.is_finite() {
                // Nonzero subnormal directions and extreme finite coordinate
                // differences may overflow f32 even when a hit is representable.
                let inverse = f64::from(self.ray.direction[axis]).recip();
                a = ((f64::from(node.min[axis]) - f64::from(origin)) * inverse) as f32;
                b = ((f64::from(node.max[axis]) - f64::from(origin)) * inverse) as f32;
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                near = near.max(a.next_down());
                far = far.min(b.next_up());
            } else {
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                // Three rounded operations (subtract, reciprocal, multiply).
                // 4*EPSILON exceeds their combined relative error plus the
                // envelope's rounding; the absolute term covers underflow.
                // This expands only broad-phase traversal, never triangle hits
                // or the public distance bound.
                const RELATIVE_ERROR: f32 = 4.0 * f32::EPSILON;
                const ABSOLUTE_ERROR: f32 = f32::from_bits(4);
                near = near.max(a - (a.abs() * RELATIVE_ERROR + ABSOLUTE_ERROR));
                far = far.min(b + (b.abs() * RELATIVE_ERROR + ABSOLUTE_ERROR));
            }
            if far < near {
                return None;
            }
        }
        Some((near, far))
    }

    #[inline]
    fn finite_slab_products(self, node: PackedBvhNode) -> bool {
        let origin = self.ray.origin;
        let a = (Vec3::from_array(node.min) - origin) * self.inverse_direction;
        let b = (Vec3::from_array(node.max) - origin) * self.inverse_direction;
        a.is_finite() && b.is_finite()
    }

    #[inline]
    fn bounds_interval_finite(self, node: PackedBvhNode, max_distance: f32) -> Option<(f32, f32)> {
        const RELATIVE_ERROR: f32 = 4.0 * f32::EPSILON;
        const ABSOLUTE_ERROR: f32 = f32::from_bits(4);
        let origin = self.ray.origin;
        let a = (Vec3::from_array(node.min) - origin) * self.inverse_direction;
        let b = (Vec3::from_array(node.max) - origin) * self.inverse_direction;
        debug_assert!(a.is_finite() && b.is_finite());
        let lower = a.min(b);
        let upper = a.max(b);
        let lower = lower - (lower.abs() * RELATIVE_ERROR + Vec3::splat(ABSOLUTE_ERROR));
        let upper = upper + (upper.abs() * RELATIVE_ERROR + Vec3::splat(ABSOLUTE_ERROR));
        let near = lower.max_element().max(0.0);
        let far = upper.min_element().min(max_distance);
        (far >= near).then_some((near, far))
    }
}

#[cfg(test)]
#[path = "query_refit_incidence_tests.rs"]
mod refit_incidence_tests;

#[cfg(all(test, any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
#[path = "query_prepared_projection_tests.rs"]
mod prepared_projection_tests;

#[cfg(test)]
#[path = "query_direct_descent_tests.rs"]
mod direct_descent_tests;

#[cfg(test)]
#[path = "query_hierarchy_descent_tests.rs"]
mod hierarchy_descent_tests;

#[cfg(test)]
#[path = "query_full_dirty_rebuild_tests.rs"]
mod query_full_dirty_rebuild_tests;

#[cfg(test)]
mod bounded_batch_budget_tests {
    use super::*;

    #[test]
    fn finite_vector_slabs_match_scalar_intervals_bit_for_bit() {
        let mut state = 0x4d59_5df4_d0f3_3173_u64;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
            unit.mul_add(2.0, -1.0)
        };
        for case in 0..100_000 {
            let center = Vec3::new(sample(), sample(), sample()) * 1.0e5;
            let extent = Vec3::new(sample().abs(), sample().abs(), sample().abs()) * 1.0e4;
            let node = PackedBvhNode {
                min: (center - extent).to_array(),
                max: (center + extent).to_array(),
                left_or_first: 0,
                right_or_count: 0,
            };
            let origin = Vec3::new(sample(), sample(), sample()) * 2.0e5;
            let mut direction = Vec3::new(sample(), sample(), sample());
            for axis in 0..3 {
                if direction[axis].abs() < 1.0e-3 {
                    direction[axis] = if direction[axis].is_sign_negative() {
                        -1.0e-3
                    } else {
                        1.0e-3
                    };
                }
            }
            let traversal = RayTraversal::new(Ray::new(origin, direction).unwrap());
            assert!(traversal.finite_slab_products(node));
            let max_distance = if case % 7 == 0 {
                f32::INFINITY
            } else {
                sample().abs() * 5.0e5
            };
            let scalar = traversal.bounds_interval_mode::<false>(node, max_distance);
            let vector = traversal.bounds_interval_finite(node, max_distance);
            assert_eq!(
                scalar.map(|(near, far)| (near.to_bits(), far.to_bits())),
                vector.map(|(near, far)| (near.to_bits(), far.to_bits())),
                "case {case}"
            );
        }
    }

    #[test]
    fn four_node_quality_batches_match_original_scalar_bits_for_all_remainders() {
        let original = |nodes: &[PackedBvhNode]| {
            // Independent original formula: no production area, weight,
            // normalization, or quality helpers, including leaf decoding.
            let area = |node: PackedBvhNode| {
                let dx = (f64::from(node.max[0]) - f64::from(node.min[0])).max(0.0);
                let dy = (f64::from(node.max[1]) - f64::from(node.min[1])).max(0.0);
                let dz = (f64::from(node.max[2]) - f64::from(node.min[2])).max(0.0);
                2.0 * (dx * dy + dy * dz + dz * dx)
            };
            let mut sum = 0.0_f64;
            for &node in nodes {
                let weight = if node.right_or_count & (1 << 31) != 0 {
                    f64::from((node.right_or_count & 0x7fff_ffff).max(1))
                } else {
                    1.0
                };
                sum += area(node) * weight;
            }
            let root_area = area(nodes[0]);
            let quality = if root_area > 0.0 {
                sum / root_area
            } else {
                nodes.len() as f64
            };
            if quality.is_finite() {
                quality.max(f64::MIN_POSITIVE)
            } else {
                f64::MAX
            }
        };
        let bounds = [
            ([-2.0, -3.0, -5.0], [7.0, 11.0, 13.0]),
            ([0.0; 3], [0.5, 1.0, 0.0]), // Flat, but positive surface area.
            ([0.0; 3], [4.0, 0.0, 0.0]), // Line with zero surface area.
            ([1.0; 3], [1.0; 3]),        // Point with zero surface area.
            ([-f32::MAX; 3], [f32::MAX; 3]),
            ([0.0; 3], [f32::from_bits(1); 3]),
            ([-1.0e30, -1.0e-30, 0.0], [1.0e30, 1.0e-30, 1.0]),
        ];
        let encodings = [0, 1 << 31, (1 << 31) | 1, (1 << 31) | 127, u32::MAX];
        for len in 1..=257 {
            let mut nodes = (0..len)
                .map(|index| {
                    let (min, max) = bounds[index % bounds.len()];
                    PackedBvhNode {
                        min,
                        max,
                        left_or_first: 0,
                        right_or_count: encodings[index % encodings.len()],
                    }
                })
                .collect::<Vec<_>>();
            // Every root regime crosses every batch count and remainder.
            // These are quality inputs, not traversed BVH child references.
            for (case, &(min, max)) in bounds.iter().enumerate() {
                nodes[0].min = min;
                nodes[0].max = max;
                assert_eq!(
                    direct_refit_hierarchy_quality(&nodes).to_bits(),
                    original(&nodes).to_bits(),
                    "mixed bounds/weights: len={len}, root case={case}"
                );
            }

            // A 2^54 contribution followed by unit contributions must lose
            // each unit in the original scalar fold. Chunk partial sums or
            // independent SIMD accumulators can incorrectly recover them.
            nodes.fill(PackedBvhNode {
                min: [0.0; 3],
                max: [0.5, 1.0, 0.0],
                left_or_first: 0,
                right_or_count: 0,
            });
            nodes[0].max = [67_108_864.0, 134_217_728.0, 0.0];
            assert_eq!(original(&nodes).to_bits(), 1.0_f64.to_bits());
            assert_eq!(
                direct_refit_hierarchy_quality(&nodes).to_bits(),
                original(&nodes).to_bits(),
                "large-first rounding: len={len}"
            );
            if len == 9 {
                let large = 18_014_398_509_481_984.0_f64;
                assert_ne!(
                    ((large + 8.0) / large).to_bits(),
                    original(&nodes).to_bits()
                );
            }
            nodes.reverse();
            assert_eq!(
                direct_refit_hierarchy_quality(&nodes).to_bits(),
                original(&nodes).to_bits(),
                "large-last rounding: len={len}"
            );
        }

        // Transposed node-half loads must discard both metadata columns before
        // any floating-point conversion. Keep magnitudes modest so a wrong
        // coordinate lane cannot hide behind an extreme root contribution.
        let poison = [0x7f80_0001, 0x7fc1_2345, u32::MAX, 0xff80_0001];
        for len in 64..=67 {
            let nodes = (0..len)
                .map(|index| {
                    let t = index as f32 * 0.125;
                    let (min, max) = match index % 4 {
                        0 => ([-t, -1.25, 0.5], [1.0 + t, 2.5, 3.75]),
                        1 => ([0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]),
                        2 => ([2.0, 3.0, -1.0], [-1.0, 1.0, 2.0]),
                        _ => ([-3.0, t, -0.25], [2.25, t + 1.5, 0.75]),
                    };
                    PackedBvhNode {
                        min,
                        max,
                        left_or_first: poison[index % poison.len()],
                        right_or_count: encodings[index % encodings.len()],
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(
                direct_refit_hierarchy_quality(&nodes).to_bits(),
                original(&nodes).to_bits(),
                "discard metadata lanes: len={len}"
            );
        }
    }

    #[test]
    fn conservative_ray_slabs_contain_f64_plane_intervals_and_rounded_bounds() {
        let values = [
            -f32::MAX,
            -1.0e30,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0e-20,
            1.0,
            1.0e30,
            f32::MAX,
        ];
        for origin in values {
            for plane in values {
                for direction in [
                    1.0,
                    0.5,
                    2.0_f32.powi(-20),
                    2.0_f32.powi(-100),
                    f32::MIN_POSITIVE,
                    f32::from_bits(1 << 19),
                    f32::from_bits(1),
                ] {
                    for sign in [-1.0, 1.0] {
                        let direction = direction * sign;
                        let t = (f64::from(plane) - f64::from(origin)) / f64::from(direction);
                        if !(0.0..=f64::from(f32::MAX)).contains(&t) {
                            continue;
                        }
                        for axis in 0..3 {
                            let mut ray_origin = Vec3::ZERO;
                            ray_origin[axis] = origin;
                            let mut ray_direction = Vec3::ZERO;
                            ray_direction[axis] = direction;
                            ray_direction[(axis + 1) % 3] = (1.0 - direction * direction).sqrt();
                            let traversal = RayTraversal::new(
                                Ray::from_normalized(ray_origin, ray_direction).unwrap(),
                            );
                            let mut node = PackedBvhNode {
                                min: [-f32::MAX; 3],
                                max: [f32::MAX; 3],
                                left_or_first: 0,
                                right_or_count: 0,
                            };
                            node.min[axis] = plane;
                            node.max[axis] = plane;
                            let (near, far) = traversal.bounds_interval(node, f32::MAX).expect(
                                "a finite analytical plane hit must survive the broad phase",
                            );
                            assert!(
                                f64::from(near) <= t && f64::from(far) >= t,
                                "origin={origin:?} plane={plane:?} direction={direction:?} t={t:?} interval={near:?}..{far:?}"
                            );
                            assert!(
                                traversal.bounds_interval(node, t as f32).is_some(),
                                "the public rounded hit distance must also survive as an inclusive bound"
                            );
                        }
                    }
                }
            }
        }
    }

    fn assert_quality_cache_matches_original_fold(query: &RefittableMeshQuery) -> f64 {
        // Deliberately independent of production quality/contribution helpers:
        // preserve the original f64 operation and full index-order fold.
        let area = |node: PackedBvhNode| {
            let dx = (f64::from(node.max[0]) - f64::from(node.min[0])).max(0.0);
            let dy = (f64::from(node.max[1]) - f64::from(node.min[1])).max(0.0);
            let dz = (f64::from(node.max[2]) - f64::from(node.min[2])).max(0.0);
            2.0 * (dx * dy + dy * dz + dz * dx)
        };
        assert!(
            query.node_weighted_areas.is_empty()
                || query.node_weighted_areas.len() == query.nodes.len()
        );
        let mut sum = 0.0_f64;
        for (index, &node) in query.nodes.iter().enumerate() {
            let weight = if node.is_leaf() {
                f64::from(node.count().max(1))
            } else {
                1.0
            };
            let contribution = area(node) * weight;
            if !query.node_weighted_areas.is_empty() {
                assert_eq!(
                    query.node_weighted_areas[index].to_bits(),
                    contribution.to_bits(),
                    "weighted area at node {index}"
                );
            }
            sum += contribution;
        }
        let root_area = area(query.nodes[0]);
        let quality = if root_area > 0.0 {
            sum / root_area
        } else {
            query.nodes.len() as f64
        };
        let quality = if quality.is_finite() {
            quality.max(f64::MIN_POSITIVE)
        } else {
            f64::MAX
        };
        assert_eq!(query.current_quality.to_bits(), quality.to_bits());

        // Report-to-memory() equality alone cannot detect an omitted cache.
        let owned_bytes = query.positions.capacity() * size_of::<[f32; 3]>()
            + query.nodes.capacity() * size_of::<PackedBvhNode>()
            + query.triangle_order.capacity() * size_of::<u32>()
            + query.node_weighted_areas.capacity() * size_of::<f64>()
            + query.topology.parents.capacity() * size_of::<u32>()
            + query.topology.triangle_to_leaf.capacity() * size_of::<u32>()
            + query.topology.vertex_triangle_offsets.capacity() * size_of::<usize>()
            + query.topology.vertex_triangles.capacity() * size_of::<u32>()
            + query.vertex_marks.capacity() * size_of::<u32>()
            + query.triangle_marks.capacity() * size_of::<u32>()
            + query.node_marks.capacity() * size_of::<u32>()
            + query.dirty_vertices.capacity() * size_of::<u32>()
            + query.dirty_triangles.capacity() * size_of::<u32>()
            + query.dirty_nodes.capacity() * size_of::<u32>();
        assert_eq!(query.memory().total_bytes, owned_bytes);
        quality
    }

    #[test]
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn cached_quality_matches_full_formula_for_scalar_parallel_sparse_dense_and_wrap() {
        const DIRTY: usize = 16_385;
        const TRIANGLES: usize = DIRTY * 8;
        let mut positions = Vec::with_capacity(TRIANGLES * 3);
        let mut triangles = Vec::with_capacity(TRIANGLES);
        for triangle in 0..TRIANGLES as u32 {
            let x = triangle as f32 * 4.0;
            let vertex = triangle * 3;
            positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
            triangles.push([vertex, vertex + 1, vertex + 2]);
        }
        let mesh = Mesh::new(positions, triangles).unwrap();
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let mut scalar_reference = None;
            // Sequential pools compare scalar execution with the validated
            // preorder subtree path at 8,192 actual dirty leaves, retaining
            // coverage of the legacy 16,384-leaf crossover as well.
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let frames = pool.install(|| {
                    let mut query = RefittableMeshQuery::new_with_options(
                        &mesh,
                        MeshQueryRefitOptions {
                            build_strategy: strategy,
                            rebuild_quality_ratio: f64::MAX,
                            minimum_quality_rebuild_triangles: usize::MAX,
                            ..MeshQueryRefitOptions::default()
                        },
                    )
                    .unwrap();
                    let source_quality = assert_quality_cache_matches_original_fold(&query);
                    assert!(query.node_weighted_areas.is_empty());
                    assert!(query.topology.contiguous_preorder);
                    let original_links = query
                        .nodes
                        .iter()
                        .map(|node| (node.left_or_first, node.right_or_count))
                        .collect::<Vec<_>>();
                    let original_order = query.triangle_order.clone();
                    // Select one triangle from each ACTUAL leaf, keeping the
                    // dirty prefix contiguous. TraceOptimized also retains
                    // whole untouched subtrees, including below join splits.
                    let leaf_triangles = query
                        .nodes
                        .iter()
                        .filter(|node| node.is_leaf())
                        .map(|node| query.triangle_order[node.left_or_first as usize])
                        .collect::<Vec<_>>();
                    assert!(leaf_triangles.len() >= DIRTY);
                    let mut frames = Vec::new();
                    for (frame, (count, z, spread)) in [
                        (16_383, 0.5, false),
                        (16_384, 1.0, false),
                        (16_385, 1.5, false),
                        (1, 2.0, false),
                        (DIRTY, 0.0, false),
                        // Exercise marks distributed across BOTH joined
                        // halves, then restore them before final sparse work.
                        (DIRTY, 0.75, true),
                        (DIRTY, 0.0, true),
                        // Each distributed prefix selects a different set of
                        // leaves, so restore each set before changing count.
                        // These frames straddle the lower subtree dispatch;
                        // the compact Trace layout can still be quality-sparse.
                        (8_191, 0.5, false),
                        (8_191, 0.0, false),
                        (8_192, 0.5, false),
                        (8_192, 0.0, false),
                        (8_193, 0.5, false),
                        (8_193, 0.0, false),
                        (8_191, 0.75, true),
                        (8_191, 0.0, true),
                        (8_192, 0.75, true),
                        (8_192, 0.0, true),
                        (8_193, 0.75, true),
                        (8_193, 0.0, true),
                        (1, 0.25, false),
                        (1, 0.0, false),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if frame == 1 || frame >= 5 {
                            force_stale_generation_one_wrap(&mut query);
                        }
                        let before = assert_quality_cache_matches_original_fold(&query);
                        let updates = (0..count)
                            .flat_map(|index| {
                                let index = if spread {
                                    index * leaf_triangles.len() / count
                                } else {
                                    index
                                };
                                let vertex = leaf_triangles[index] * 3;
                                [vertex, vertex + 1, vertex + 2].map(|vertex| {
                                    let mut position = mesh.vertices()[vertex as usize];
                                    position[2] = z;
                                    (vertex, position)
                                })
                            })
                            .collect::<Vec<_>>();
                        let report = query.update_vertices(&updates).unwrap();
                        assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
                        assert_eq!(report.rebuild_reason, None);
                        assert_eq!(report.dirty_triangles, count);
                        assert_eq!(report.dirty_leaf_nodes, count);
                        assert_eq!(report.dirty_vertices, count * 3);
                        assert_eq!(report.requested_vertex_updates, count * 3);
                        assert_eq!(report.refitted_leaf_nodes, count);
                        assert_eq!(report.refitted_internal_nodes, report.dirty_nodes - count);
                        assert_eq!(report.rebuilt_nodes, 0);
                        assert!(!report.rebuild_deferred);
                        assert_eq!(query.triangle_order, original_order);
                        assert_eq!(report.quality_before.to_bits(), before.to_bits());
                        let after = assert_quality_cache_matches_original_fold(&query);
                        assert_eq!(report.quality_after_refit.to_bits(), after.to_bits());
                        assert_eq!(report.quality_after.to_bits(), after.to_bits());
                        assert_eq!(report.memory, query.memory());
                        // Independent complete-layout oracle: compare every
                        // leaf to its source triangles and every internal node
                        // to independently recomputed children. Equal root
                        // bounds or quality alone can miss a stale subtree.
                        let mut expected = vec![crate::Bounds::empty(); query.nodes.len()];
                        for index in (0..query.nodes.len()).rev() {
                            let node = query.nodes[index];
                            assert_eq!(
                                (node.left_or_first, node.right_or_count),
                                original_links[index],
                                "{strategy:?}, {threads} threads, frame {frame}, node {index} links"
                            );
                            expected[index] = if node.is_leaf() {
                                let mut bounds = crate::Bounds::empty();
                                let first = node.left_or_first as usize;
                                let end = first + node.count() as usize;
                                for &triangle in &query.triangle_order[first..end] {
                                    for &vertex in &mesh.triangles()[triangle as usize] {
                                        bounds.include_point(Vec3::from(
                                            query.positions[vertex as usize],
                                        ));
                                    }
                                }
                                bounds
                            } else {
                                expected[node.left_or_first as usize]
                                    .union(expected[node.right_or_count as usize])
                            };
                            assert_eq!(
                                node.min.map(f32::to_bits),
                                expected[index].min.to_array().map(f32::to_bits),
                                "{strategy:?}, {threads} threads, frame {frame}, node {index} min"
                            );
                            assert_eq!(
                                node.max.map(f32::to_bits),
                                expected[index].max.to_array().map(f32::to_bits),
                                "{strategy:?}, {threads} threads, frame {frame}, node {index} max"
                            );
                        }
                        // Bounds dispatch must not change the existing
                        // quality-cache policy. Derive sparse/dense from the
                        // actual marked-node count, not the leaf count: lower
                        // crossover frames need not touch nodes.len()/8.
                        let legacy_parallel_leaves = threads > 1 && count >= 16_384;
                        let expects_cache = query.nodes.len() >= 16_384
                            && report.dirty_nodes < query.nodes.len() / 8
                            && !legacy_parallel_leaves;
                        if expects_cache {
                            assert_eq!(query.node_weighted_areas.len(), query.nodes.len());
                        } else {
                            assert!(query.node_weighted_areas.is_empty());
                        }
                        if count == 1 {
                            assert_eq!(report.dirty_leaf_nodes, 1);
                            assert!(expects_cache);
                        }
                        if frame == 1 || frame >= 5 {
                            assert_eq!(query.generations, 1);
                        }
                        frames.push((
                            report,
                            query
                                .node_weighted_areas
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                        ));
                    }
                    assert_eq!(query.current_quality.to_bits(), source_quality.to_bits());
                    assert_eq!(query.node_weighted_areas.len(), query.nodes.len());
                    assert_eq!(query.positions(), mesh.vertices());
                    let valid_cache = query
                        .node_weighted_areas
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>();
                    assert_eq!(
                        query.update_vertices(&[]).unwrap().kind,
                        MeshQueryUpdateKind::Unchanged
                    );
                    assert_quality_cache_matches_original_fold(&query);
                    assert_eq!(
                        query
                            .node_weighted_areas
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        valid_cache
                    );
                    if threads == 1 && strategy == MeshQueryBuildStrategy::FastBuild {
                        // One extra rebuild total exercises invalidation of a
                        // previously VALID large-tree cache, not merely empty
                        // cache rebuilding on the small fixture below.
                        query.options.rebuild_dirty_triangle_fraction = 1.0e-7;
                        let report = query.update_vertices(&[(0, [0.0, 0.0, 0.25])]).unwrap();
                        assert_eq!(report.kind, MeshQueryUpdateKind::Rebuild);
                        assert_eq!(
                            report.rebuild_reason,
                            Some(MeshQueryRebuildReason::DirtyTriangleFraction)
                        );
                        assert!(query.node_weighted_areas.is_empty());
                        let rebuilt_quality = assert_quality_cache_matches_original_fold(&query);
                        assert_eq!(query.baseline_quality.to_bits(), rebuilt_quality.to_bits());
                    }
                    frames
                });
                if let Some(reference) = &scalar_reference {
                    assert_eq!(&frames, reference, "{strategy:?}, {threads} threads");
                } else {
                    scalar_reference = Some(frames);
                }
            }
        }
    }

    #[test]
    fn refit_owned_layout_preserves_legacy_compact_capacities_across_rebuilds() {
        let mut saw_exact_capacity = false;
        let mut saw_excess_capacity = false;
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            // Trace leaf-one layouts provide both exact (8 triangles) and
            // overreserved (7/17 triangles) node buffers. Native FastBuild
            // exercises transfer of its exact-capacity Morton layout.
            for count in [7_u32, 8, 17] {
                let mut positions = Vec::new();
                let mut triangles = Vec::new();
                for triangle in 0..count {
                    let x = triangle as f32 * 4.0;
                    let vertex = triangle * 3;
                    positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
                    triangles.push([vertex, vertex + 1, vertex + 2]);
                }
                let mesh = Mesh::new(positions, triangles).unwrap();
                let mut query = RefittableMeshQuery::new_with_options(
                    &mesh,
                    MeshQueryRefitOptions {
                        build_strategy: strategy,
                        rebuild_dirty_triangle_fraction: 1.0,
                        rebuild_quality_ratio: f64::MAX,
                        minimum_quality_rebuild_triangles: usize::MAX,
                    },
                )
                .unwrap();
                for phase in 0..3 {
                    if phase == 1 {
                        assert_eq!(
                            query
                                .update_vertices(&[(0, [80.0, 0.0, 2.0])])
                                .unwrap()
                                .kind,
                            MeshQueryUpdateKind::Refit
                        );
                        let report = query.rebuild().unwrap();
                        assert_eq!(report.kind, MeshQueryUpdateKind::Rebuild);
                        assert_eq!(
                            report.rebuild_reason,
                            Some(MeshQueryRebuildReason::Explicit)
                        );
                    } else if phase == 2 {
                        query.options.rebuild_dirty_triangle_fraction = 0.01;
                        let report = query.update_vertices(&[(0, [-8.0, 0.0, -1.0])]).unwrap();
                        assert_eq!(report.kind, MeshQueryUpdateKind::Rebuild);
                        assert_eq!(
                            report.rebuild_reason,
                            Some(MeshQueryRebuildReason::DirtyTriangleFraction)
                        );
                    }
                    // Reproduce the previous ownership path, including its
                    // fallible compact copies, on the SAME current geometry.
                    let current = query.try_materialize_mesh().unwrap();
                    let legacy = MeshQuery::new_with_strategy(&current, strategy);
                    saw_exact_capacity |= legacy.bvh.nodes.capacity() == legacy.bvh.nodes.len();
                    saw_excess_capacity |= legacy.bvh.nodes.capacity() > legacy.bvh.nodes.len();
                    let legacy_nodes = try_copy_slice(&legacy.bvh.nodes).unwrap();
                    let legacy_order = try_copy_slice(&legacy.bvh.triangle_order).unwrap();
                    assert_eq!(query.nodes.capacity(), legacy_nodes.capacity());
                    assert_eq!(query.triangle_order.capacity(), legacy_order.capacity());
                    assert_eq!(query.triangle_order, legacy_order);
                    assert_eq!(query.max_depth, legacy.bvh.max_depth);
                    assert_eq!(query.nodes.len(), legacy_nodes.len());
                    for (actual, expected) in query.nodes.iter().zip(&legacy_nodes) {
                        assert_eq!(actual.min.map(f32::to_bits), expected.min.map(f32::to_bits));
                        assert_eq!(actual.max.map(f32::to_bits), expected.max.map(f32::to_bits));
                        assert_eq!(actual.left_or_first, expected.left_or_first);
                        assert_eq!(actual.right_or_count, expected.right_or_count);
                    }
                    assert_eq!(query.node_weighted_areas.capacity(), 0);
                    assert_eq!(
                        query.memory().acceleration_bytes,
                        legacy_nodes.capacity() * size_of::<PackedBvhNode>()
                            + legacy_order.capacity() * size_of::<u32>()
                    );
                    assert_quality_cache_matches_original_fold(&query);
                }
            }
        }
        assert!(saw_exact_capacity);
        assert!(saw_excess_capacity);
    }

    #[test]
    fn cached_quality_reinitializes_on_rebuild_and_survives_early_returns() {
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let mesh = generation_test_mesh();
            let mut query = RefittableMeshQuery::new_with_options(
                &mesh,
                MeshQueryRefitOptions {
                    build_strategy: strategy,
                    ..MeshQueryRefitOptions::default()
                },
            )
            .unwrap();
            assert_quality_cache_matches_original_fold(&query);
            let translated = mesh.vertices()[..48]
                .iter()
                .map(|&[x, y, z]| [x, y, z + 1.0])
                .collect::<Vec<_>>();
            let report = query.update_positions(0, &translated).unwrap();
            assert_eq!(report.kind, MeshQueryUpdateKind::Rebuild);
            assert_eq!(
                report.rebuild_reason,
                Some(MeshQueryRebuildReason::DirtyTriangleFraction)
            );
            let after_rebuild = assert_quality_cache_matches_original_fold(&query);
            assert_eq!(query.baseline_quality.to_bits(), after_rebuild.to_bits());
            assert!(query.node_weighted_areas.is_empty());

            force_stale_generation_one_wrap(&mut query);
            query
                .update_positions(0, &[[0.0, 0.0, 3.0], [1.0, 0.0, 3.0], [0.0, 1.0, 3.0]])
                .unwrap();
            assert_eq!(query.generations, 1);
            assert_quality_cache_matches_original_fold(&query);
            let explicit = query.rebuild().unwrap();
            assert_eq!(
                explicit.rebuild_reason,
                Some(MeshQueryRebuildReason::Explicit)
            );
            let after_explicit = assert_quality_cache_matches_original_fold(&query);
            assert_eq!(query.baseline_quality.to_bits(), after_explicit.to_bits());
            assert!(query.node_weighted_areas.is_empty());

            let cache_before = query
                .node_weighted_areas
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(
                query.update_vertices(&[]).unwrap().kind,
                MeshQueryUpdateKind::Unchanged
            );
            assert_quality_cache_matches_original_fold(&query);
            assert_eq!(
                query
                    .update_vertices(&[(48, [103.0, 102.0, 101.0])])
                    .unwrap()
                    .kind,
                MeshQueryUpdateKind::PositionsOnly
            );
            assert_quality_cache_matches_original_fold(&query);
            assert_eq!(
                query
                    .node_weighted_areas
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                cache_before
            );
        }
    }

    #[test]
    fn cached_quality_keeps_hierarchy_rebuild_decision_and_pre_rebuild_quality_bits() {
        let mesh = crate::primitives::deformed_sphere(1.0, 96, 48).unwrap();
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let options = MeshQueryRefitOptions {
                build_strategy: strategy,
                rebuild_dirty_triangle_fraction: 0.9,
                rebuild_quality_ratio: 1.01,
                minimum_quality_rebuild_triangles: 32,
            };
            let mut query = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
            let mut retained = RefittableMeshQuery::new_with_options(
                &mesh,
                MeshQueryRefitOptions {
                    rebuild_quality_ratio: f64::MAX,
                    minimum_quality_rebuild_triangles: usize::MAX,
                    ..options
                },
            )
            .unwrap();
            let canonical_baseline = assert_quality_cache_matches_original_fold(&query);
            assert_eq!(
                query.baseline_quality.to_bits(),
                canonical_baseline.to_bits()
            );
            let updates = (0..64_u32)
                .map(|vertex| {
                    let point =
                        Vec3::from(mesh.vertices()[vertex as usize]) + Vec3::new(80.0, -40.0, 20.0);
                    (vertex, point.to_array())
                })
                .collect::<Vec<_>>();
            assert_eq!(
                retained.update_vertices(&updates).unwrap().kind,
                MeshQueryUpdateKind::Refit
            );
            let original_refit_quality = assert_quality_cache_matches_original_fold(&retained);
            let expected_rebuild =
                original_refit_quality >= query.baseline_quality * options.rebuild_quality_ratio;
            let report = query.update_vertices(&updates).unwrap();
            assert_eq!(
                report.quality_after_refit.to_bits(),
                original_refit_quality.to_bits()
            );
            assert_eq!(
                report.kind == MeshQueryUpdateKind::Rebuild,
                expected_rebuild
            );
            assert_eq!(
                report.rebuild_reason,
                expected_rebuild.then_some(MeshQueryRebuildReason::HierarchyQuality)
            );
            let actual = assert_quality_cache_matches_original_fold(&query);
            if expected_rebuild {
                assert_eq!(query.baseline_quality.to_bits(), actual.to_bits());
            }
        }
    }

    #[test]
    fn cached_quality_handles_zero_area_and_extreme_finite_bounds_without_stale_values() {
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for triangle in 0..16_u32 {
            let x = triangle as f32 * 4.0;
            let vertex = triangle * 3;
            positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x + 2.0, 0.0, 0.0]]);
            triangles.push([vertex, vertex + 1, vertex + 2]);
        }
        let zero_area = Mesh::new(positions, triangles).unwrap();
        let extreme = Mesh::new(
            vec![
                [3.0e38, 0.0, 0.0],
                [3.0e38, 1.0, 0.0],
                [3.0e38, 0.0, 1.0],
                [-3.0e38, 0.0, 0.0],
                [-3.0e38, 1.0, 0.0],
                [-3.0e38, 0.0, 1.0],
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap();
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            for (mesh, updates) in [
                (&zero_area, vec![(0, [0.0, 2.0, 3.0]), (0, [0.0, 0.0, 0.0])]),
                (
                    &extreme,
                    vec![
                        (0, [2.9e38, -3.0e38, 3.0e38]),
                        (0, extreme.vertices()[0]),
                        (3, [-2.9e38, 3.0e38, -3.0e38]),
                        (3, extreme.vertices()[3]),
                    ],
                ),
            ] {
                let mut query = RefittableMeshQuery::new_with_options(
                    mesh,
                    MeshQueryRefitOptions {
                        build_strategy: strategy,
                        rebuild_dirty_triangle_fraction: 1.0,
                        rebuild_quality_ratio: f64::MAX,
                        minimum_quality_rebuild_triangles: usize::MAX,
                    },
                )
                .unwrap();
                let original = assert_quality_cache_matches_original_fold(&query);
                // These tiny layouts deliberately exercise the uncached
                // fallback's zero/extreme bounds, not a fabricated valid cache.
                assert!(query.node_weighted_areas.is_empty());
                let original_cache = query
                    .node_weighted_areas
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>();
                if std::ptr::eq(mesh, &zero_area) {
                    assert_eq!(original.to_bits(), (query.nodes.len() as f64).to_bits());
                    assert!(query.node_weighted_areas.iter().all(|&value| value == 0.0));
                }
                for update in updates {
                    assert_eq!(
                        query.update_vertices(&[update]).unwrap().kind,
                        MeshQueryUpdateKind::Refit
                    );
                    assert_quality_cache_matches_original_fold(&query);
                    assert!(query.node_weighted_areas.is_empty());
                }
                assert_eq!(query.current_quality.to_bits(), original.to_bits());
                assert_eq!(
                    query
                        .node_weighted_areas
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    original_cache
                );
                assert_eq!(query.positions(), mesh.vertices());
            }
        }
    }

    #[test]
    fn refit_topology_distinguishes_preorder_from_parent_before_child_layouts() {
        let mesh = generation_test_mesh();
        let order = (0..16_u32).collect::<Vec<_>>();
        // Breadth-first children always follow their parents, but neither
        // child's full subtree forms the slice expected by rayon::join.
        let mut breadth_first = vec![PackedBvhNode::default(); 7];
        breadth_first[0].left_or_first = 1;
        breadth_first[0].right_or_count = 2;
        breadth_first[1].left_or_first = 3;
        breadth_first[1].right_or_count = 4;
        breadth_first[2].left_or_first = 5;
        breadth_first[2].right_or_count = 6;
        for (leaf, node) in breadth_first[3..].iter_mut().enumerate() {
            node.left_or_first = leaf as u32 * 4;
            node.right_or_count = crate::bvh::LEAF_BIT | 4;
        }
        let topology = build_refit_hierarchy(&mesh, &breadth_first, &order).unwrap();
        assert!(!topology.contiguous_preorder);
        assert_eq!(topology.parents, [u32::MAX, 0, 0, 1, 1, 2, 2]);
        for triangle in 0..16 {
            assert_eq!(topology.triangle_to_leaf[triangle], 3 + triangle as u32 / 4);
        }

        // Permute the SAME tree to contiguous left-first preorder and remap
        // child references. This must enable the optimized traversal.
        let preorder_indices = [0, 1, 3, 4, 2, 5, 6];
        let mut remap = [0_u32; 7];
        for (new, &old) in preorder_indices.iter().enumerate() {
            remap[old] = new as u32;
        }
        let preorder = preorder_indices
            .map(|old| {
                let mut node = breadth_first[old];
                if !node.is_leaf() {
                    node.left_or_first = remap[node.left_or_first as usize];
                    node.right_or_count = remap[node.right_or_count as usize];
                }
                node
            })
            .to_vec();
        let topology = build_refit_hierarchy(&mesh, &preorder, &order).unwrap();
        assert!(topology.contiguous_preorder);
        assert_eq!(topology.parents, [u32::MAX, 0, 1, 1, 0, 4, 4]);
        for triangle in 0..16 {
            assert_eq!(topology.triangle_to_leaf[triangle], remap[3 + triangle / 4]);
        }

        // A reachable preorder prefix is insufficient: an unreachable tail
        // would incorrectly become part of the rightmost subtree slice.
        let mut trailing_unreachable = preorder;
        trailing_unreachable.push(breadth_first[3]);
        let topology = build_refit_hierarchy(&mesh, &trailing_unreachable, &order).unwrap();
        assert!(!topology.contiguous_preorder);
        assert_eq!(topology.parents.last(), Some(&u32::MAX));
    }

    #[test]
    fn refit_leaf_discovery_preserves_scalar_mark_order_across_generation_wrap() {
        // Enough eight-triangle FastBuild leaves to revisit each selected
        // leaf twice at the largest crossover/remainder case, reused below.
        const TRIANGLES: usize = 131_144;
        let mut positions = Vec::with_capacity(TRIANGLES * 3);
        let mut triangles = Vec::with_capacity(TRIANGLES);
        for triangle in 0..TRIANGLES as u32 {
            let x = triangle as f32 * 4.0;
            let vertex = triangle * 3;
            positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
            triangles.push([vertex, vertex + 1, vertex + 2]);
        }
        let mesh = Mesh::new(positions, triangles).unwrap();
        let mut query = RefittableMeshQuery::new_with_options(
            &mesh,
            MeshQueryRefitOptions {
                build_strategy: MeshQueryBuildStrategy::FastBuild,
                rebuild_dirty_triangle_fraction: 1.0,
                rebuild_quality_ratio: f64::MAX,
                minimum_quality_rebuild_triangles: usize::MAX,
            },
        )
        .unwrap();
        assert!(query.nodes.len() >= 16_384 && query.nodes.len() < 524_288);
        let leaves = query
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(index, node)| node.is_leaf().then_some(index))
            .collect::<Vec<_>>();
        for (frame, count) in [32_767_usize, 32_768, 32_769, 32_783, 32_784, 32_785]
            .into_iter()
            .enumerate()
        {
            if frame == 1 || frame == 4 {
                force_stale_generation_one_wrap(&mut query);
            }
            let distinct_leaves = count.div_ceil(2);
            assert!(leaves.len() >= distinct_leaves);
            let expected_triangles = (0..count)
                .map(|slot| {
                    // Descending, distributed leaf IDs prevent a final sort from
                    // accidentally passing. Revisit each leaf in the second half,
                    // so duplicate marks span stack batches and their remainder.
                    let selection = slot % distinct_leaves;
                    let leaf =
                        leaves[(distinct_leaves - 1 - selection) * leaves.len() / distinct_leaves];
                    let node = query.nodes[leaf];
                    assert!(node.count() >= 2);
                    query.triangle_order[node.left_or_first as usize + slot / distinct_leaves]
                })
                .collect::<Vec<_>>();
            let mut expected_marks = vec![false; query.nodes.len()];
            let mut expected_nodes = Vec::new();
            // Original scalar triangle-to-leaf loop, independently retained
            // here instead of deriving expectations from production output.
            for &triangle in &expected_triangles {
                let leaf = query.topology.triangle_to_leaf[triangle as usize];
                if !expected_marks[leaf as usize] {
                    expected_marks[leaf as usize] = true;
                    expected_nodes.push(leaf);
                }
            }
            let leaf_count = expected_nodes.len();
            assert_eq!(leaf_count, distinct_leaves);
            assert!(leaf_count >= query.nodes.len() / 8); // Accepted reverse-ancestor path.
            // Extend the independent ORIGINAL leaf discovery order with the
            // existing reverse-layout ancestor algorithm, unchanged by batching.
            for index in (0..query.nodes.len()).rev() {
                if !expected_marks[index] {
                    continue;
                }
                let parent = query.topology.parents[index];
                if parent != u32::MAX && !expected_marks[parent as usize] {
                    expected_marks[parent as usize] = true;
                    expected_nodes.push(parent);
                }
            }
            // Neither the dense internal nor parallel-subtree path sorts
            // away discovery order; the assertion is valid with any pool size.
            assert!(expected_nodes.len() >= query.nodes.len() / 8);
            assert!(expected_nodes.windows(2).any(|pair| pair[0] > pair[1]));
            // update_vertices visits input in reverse for last-write wins.
            let updates = expected_triangles
                .iter()
                .rev()
                .map(|&triangle| {
                    let vertex = mesh.triangles()[triangle as usize][0];
                    let mut point = mesh.vertices()[vertex as usize];
                    point[2] = frame as f32 + 1.0;
                    (vertex, point)
                })
                .collect::<Vec<_>>();
            let report = query.update_vertices(&updates).unwrap();
            assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
            assert_eq!(report.dirty_vertices, count);
            assert_eq!(report.dirty_triangles, count);
            assert_eq!(report.dirty_leaf_nodes, leaf_count);
            assert_eq!(report.refitted_leaf_nodes, leaf_count);
            assert_eq!(report.dirty_nodes, expected_nodes.len());
            assert_eq!(
                report.refitted_internal_nodes,
                expected_nodes.len() - leaf_count
            );
            assert_eq!(query.dirty_triangles, expected_triangles);
            assert_eq!(query.dirty_nodes, expected_nodes);
            assert_eq!(
                query
                    .node_marks
                    .iter()
                    .map(|&mark| mark == query.generations)
                    .collect::<Vec<_>>(),
                expected_marks
            );
            let mut expected_triangle_marks = vec![false; TRIANGLES];
            for &triangle in &expected_triangles {
                expected_triangle_marks[triangle as usize] = true;
            }
            assert_eq!(
                query
                    .triangle_marks
                    .iter()
                    .map(|&mark| mark == query.generations)
                    .collect::<Vec<_>>(),
                expected_triangle_marks
            );
            if frame == 1 || frame == 4 {
                assert_eq!(query.generations, 1);
            }
            assert_quality_cache_matches_original_fold(&query);
        }
    }

    #[test]
    fn refit_ancestor_marks_match_leaf_walk_at_scan_crossover_and_wrap() {
        // FastBuild packs at most eight triangles per leaf. This is the
        // smallest convenient fixture above the 16,384-node scan floor.
        const TRIANGLES: usize = 65_544;
        let mut positions = Vec::with_capacity(TRIANGLES * 3 + 1);
        let mut triangles = Vec::with_capacity(TRIANGLES);
        for triangle in 0..TRIANGLES as u32 {
            let x = triangle as f32 * 4.0;
            let vertex = triangle * 3;
            positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
            triangles.push([vertex, vertex + 1, vertex + 2]);
        }
        let isolated = positions.len() as u32;
        positions.push([-4.0, 0.0, 0.0]);
        let mesh = Mesh::new(positions, triangles).unwrap();
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let mut query = RefittableMeshQuery::new_with_options(
                &mesh,
                MeshQueryRefitOptions {
                    build_strategy: strategy,
                    rebuild_dirty_triangle_fraction: 1.0,
                    rebuild_quality_ratio: f64::MAX,
                    minimum_quality_rebuild_triangles: usize::MAX,
                },
            )
            .unwrap();
            assert!(query.nodes.len() >= 16_384);
            for (child, &parent) in query.topology.parents.iter().enumerate() {
                assert!(parent == u32::MAX || (parent as usize) < child);
            }
            let leaves = query
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(index, node)| node.is_leaf().then_some(index))
                .collect::<Vec<_>>();
            let crossover = if query.nodes.len() < 524_288 {
                query.nodes.len() / 8
            } else {
                query.nodes.len() / 64
            };
            // Adjacent/spread leaves, both sides of the threshold, a dense
            // scan, then sparse again. Wrap once in each dispatch regime.
            for (frame, count) in [crossover - 1, crossover, crossover + 1, leaves.len() / 2, 1]
                .into_iter()
                .enumerate()
            {
                if frame == 1 || frame == 4 {
                    force_stale_generation_one_wrap(&mut query);
                }
                let quality_before = assert_quality_cache_matches_original_fold(&query);
                let mut expected_marks = vec![false; query.nodes.len()];
                let mut updates = Vec::with_capacity(count * 2 + 1);
                let mut selected_triangles = Vec::with_capacity(count);
                for selection in 0..count {
                    let leaf = leaves[if frame % 2 == 0 {
                        selection
                    } else {
                        selection * leaves.len() / count
                    }];
                    let triangle = query.triangle_order[query.nodes[leaf].left_or_first as usize];
                    selected_triangles.push(triangle as usize);
                    let vertex = mesh.triangles()[triangle as usize][0];
                    let mut point = query.positions[vertex as usize];
                    point[2] += 0.25;
                    updates.push((vertex, [point[0], point[1], point[2] + 1.0]));
                    updates.push((vertex, point)); // Last duplicate wins.
                    // Independent original algorithm: walk EACH complete
                    // parent path, without using the current generation marks.
                    let mut node = leaf as u32;
                    while node != u32::MAX {
                        expected_marks[node as usize] = true;
                        node = query.topology.parents[node as usize];
                    }
                }
                updates.push((isolated, [-4.0, 0.0, frame as f32 + 1.0]));
                let report = query.update_vertices(&updates).unwrap();
                let expected_count = expected_marks.iter().filter(|&&marked| marked).count();
                assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
                assert_eq!(report.rebuild_reason, None);
                assert!(!report.rebuild_deferred);
                assert_eq!(report.requested_vertex_updates, count * 2 + 1);
                assert_eq!(report.dirty_vertices, count + 1);
                assert_eq!(report.dirty_triangles, count);
                assert_eq!(report.dirty_leaf_nodes, count);
                assert_eq!(report.dirty_nodes, expected_count);
                assert_eq!(report.refitted_leaf_nodes, count);
                assert_eq!(report.refitted_internal_nodes, expected_count - count);
                assert_eq!(report.rebuilt_nodes, 0);
                assert_eq!(report.cumulative_refits, frame as u64 + 1);
                assert_eq!(report.cumulative_rebuilds, 0);
                assert_eq!(report.quality_before.to_bits(), quality_before.to_bits());
                assert_eq!(report.memory, query.memory());
                assert_eq!(
                    query
                        .node_marks
                        .iter()
                        .map(|&mark| mark == query.generations)
                        .collect::<Vec<_>>(),
                    expected_marks
                );
                let mut listed = query.dirty_nodes.clone();
                listed.sort_unstable();
                assert_eq!(
                    listed,
                    expected_marks
                        .iter()
                        .enumerate()
                        .filter_map(|(index, &marked)| marked.then_some(index as u32))
                        .collect::<Vec<_>>()
                );
                if frame == 1 || frame == 4 {
                    assert_eq!(query.generations, 1);
                }
                // Recompute EVERY node in the retained layout, independently
                // of dirty-node propagation and the production update loops.
                let mut expected_bounds = vec![crate::Bounds::empty(); query.nodes.len()];
                for index in (0..query.nodes.len()).rev() {
                    let node = query.nodes[index];
                    expected_bounds[index] = if node.is_leaf() {
                        let mut bounds = crate::Bounds::empty();
                        let first = node.left_or_first as usize;
                        for &triangle in &query.triangle_order[first..first + node.count() as usize]
                        {
                            for &vertex in &mesh.triangles()[triangle as usize] {
                                bounds.include_point(Vec3::from(query.positions[vertex as usize]));
                            }
                        }
                        bounds
                    } else {
                        expected_bounds[node.left_or_first as usize]
                            .union(expected_bounds[node.right_or_count as usize])
                    };
                    assert_eq!(
                        node.min.map(f32::to_bits),
                        expected_bounds[index].min.to_array().map(f32::to_bits)
                    );
                    assert_eq!(
                        node.max.map(f32::to_bits),
                        expected_bounds[index].max.to_array().map(f32::to_bits)
                    );
                }
                let quality_after = assert_quality_cache_matches_original_fold(&query);
                assert_eq!(
                    report.quality_after_refit.to_bits(),
                    quality_after.to_bits()
                );
                assert_eq!(report.quality_after.to_bits(), quality_after.to_bits());
                let rebuilt = query.try_mesh_query_snapshot().unwrap();
                // Hit moved faces and untouched faces on both ends of the tree.
                for triangle in [
                    selected_triangles[0],
                    selected_triangles[count - 1],
                    TRIANGLES - 1,
                ] {
                    let vertices = mesh.triangles()[triangle];
                    let center =
                        vertices.map(|vertex| Vec3::from(query.positions[vertex as usize]));
                    let center = (center[0] + center[1] + center[2]) / 3.0;
                    let ray = Ray::new(center + Vec3::Z * 4.0, -Vec3::Z).unwrap();
                    assert!(query.raycast_max(ray, 8.0).is_some());
                    assert_eq!(query.raycast_max(ray, 8.0), rebuilt.raycast_max(ray, 8.0));
                    assert_eq!(query.raycast_all(ray, 8.0), rebuilt.raycast_all(ray, 8.0));
                }
            }
        }
    }

    fn generation_test_mesh() -> Mesh {
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for triangle in 0..16_u32 {
            let x = triangle as f32 * 4.0;
            let vertex = positions.len() as u32;
            positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
            triangles.push([vertex, vertex + 1, vertex + 2]);
        }
        positions.push([100.0, 100.0, 100.0]); // Isolated source vertex.
        Mesh::new(positions, triangles).unwrap()
    }

    fn generation_test_pair(
        strategy: MeshQueryBuildStrategy,
    ) -> (RefittableMeshQuery, RefittableMeshQuery) {
        let mesh = generation_test_mesh();
        let options = MeshQueryRefitOptions {
            build_strategy: strategy,
            ..MeshQueryRefitOptions::default()
        };
        let mut wrapped = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
        let mut twin = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
        // Public counters must remain u64 even when private marks narrow.
        let count = u64::from(u32::MAX) + 17;
        wrapped.cumulative_refits = count;
        wrapped.cumulative_rebuilds = count;
        twin.cumulative_refits = count;
        twin.cumulative_rebuilds = count;
        twin.generations = 41;
        (wrapped, twin)
    }

    fn force_stale_generation_one_wrap(query: &mut RefittableMeshQuery) {
        // Direct u32 assignment also prevents accidentally testing a still-u64
        // generation counter at a value which would not actually wrap.
        query.generations = u32::MAX;
        query.vertex_marks.fill(1);
        query.triangle_marks.fill(1);
        query.node_marks.fill(1);
    }

    fn assert_generation_twin(wrapped: &RefittableMeshQuery, twin: &RefittableMeshQuery) {
        assert_eq!(wrapped.positions(), twin.positions());
        assert_eq!(wrapped.source_mesh(), twin.source_mesh());
        assert_eq!(wrapped.triangles(), twin.triangles());
        assert_eq!(wrapped.triangle_order, twin.triangle_order);
        assert_eq!(wrapped.max_depth, twin.max_depth);
        assert_eq!(
            wrapped.baseline_quality.to_bits(),
            twin.baseline_quality.to_bits()
        );
        assert_eq!(
            wrapped.current_quality.to_bits(),
            twin.current_quality.to_bits()
        );
        assert_eq!(wrapped.cumulative_refits, twin.cumulative_refits);
        assert_eq!(wrapped.cumulative_rebuilds, twin.cumulative_rebuilds);
        assert_eq!(wrapped.memory(), twin.memory());
        assert_eq!(
            wrapped.memory().scratch_bytes,
            (wrapped.vertex_marks.capacity()
                + wrapped.triangle_marks.capacity()
                + wrapped.node_marks.capacity()
                + wrapped.dirty_vertices.capacity()
                + wrapped.dirty_triangles.capacity()
                + wrapped.dirty_nodes.capacity())
                * size_of::<u32>()
        );
        assert_eq!(wrapped.nodes.len(), twin.nodes.len());
        for (left, right) in wrapped.nodes.iter().zip(&twin.nodes) {
            assert_eq!(left.min.map(f32::to_bits), right.min.map(f32::to_bits));
            assert_eq!(left.max.map(f32::to_bits), right.max.map(f32::to_bits));
            assert_eq!(left.left_or_first, right.left_or_first);
            assert_eq!(left.right_or_count, right.right_or_count);
        }
        // Old non-current marks may legitimately differ, but membership in
        // the active generation must agree for every vertex, triangle and node.
        for (left, right) in [
            (&wrapped.vertex_marks, &twin.vertex_marks),
            (&wrapped.triangle_marks, &twin.triangle_marks),
            (&wrapped.node_marks, &twin.node_marks),
        ] {
            assert_eq!(
                left.iter()
                    .map(|&mark| mark == wrapped.generations)
                    .collect::<Vec<_>>(),
                right
                    .iter()
                    .map(|&mark| mark == twin.generations)
                    .collect::<Vec<_>>()
            );
        }
        let rebuilt = wrapped.try_mesh_query_snapshot().unwrap();
        for triangle in 0..16 {
            let [x, y, z] = wrapped.positions[triangle * 3];
            let ray = Ray::new(Vec3::new(x + 0.25, y + 0.25, z + 0.5), -Vec3::Z).unwrap();
            let hit = wrapped.raycast_max(ray, 1.0);
            assert!(hit.is_some());
            assert_eq!(hit, twin.raycast_max(ray, 1.0));
            assert_eq!(hit, rebuilt.raycast_max(ray, 1.0));
            assert_eq!(wrapped.raycast_all(ray, 1.0), rebuilt.raycast_all(ray, 1.0));
        }
        assert_eq!(
            wrapped.try_materialize_mesh().unwrap(),
            twin.try_materialize_mesh().unwrap()
        );
    }

    #[test]
    fn refit_u32_generation_wrap_preserves_duplicate_last_write_and_u64_counters() {
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let (mut wrapped, mut twin) = generation_test_pair(strategy);
            let source = wrapped.source_mesh().clone();
            force_stale_generation_one_wrap(&mut wrapped);
            let updates = [
                (0, [0.0, 0.0, 7.0]),
                (0, [0.0, 0.0, 2.0]),
                (1, [1.0, 0.0, 2.0]),
                (2, [0.0, 1.0, 2.0]),
                (9, [12.0, 0.0, 11.0]),
                (9, source.vertices()[9]), // Last write cancels this edit.
            ];
            let report = wrapped.update_vertices(&updates).unwrap();
            assert_eq!(report, twin.update_vertices(&updates).unwrap());
            assert_eq!(wrapped.generations, 1);
            assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
            assert_eq!(report.requested_vertex_updates, 6);
            assert_eq!(report.dirty_vertices, 3);
            assert_eq!(report.dirty_triangles, 1);
            assert_eq!(report.cumulative_refits, u64::from(u32::MAX) + 18);
            assert_eq!(report.cumulative_rebuilds, u64::from(u32::MAX) + 17);
            assert_eq!(wrapped.positions()[9], source.vertices()[9]);
            assert_generation_twin(&wrapped, &twin);

            // A second wrap also clears marks left by the first wrapped edit.
            force_stale_generation_one_wrap(&mut wrapped);
            let restored = wrapped
                .update_positions(0, &source.vertices()[..3])
                .unwrap();
            assert_eq!(
                restored,
                twin.update_positions(0, &source.vertices()[..3]).unwrap()
            );
            assert_eq!(wrapped.generations, 1);
            assert_eq!(restored.kind, MeshQueryUpdateKind::Refit);
            assert_generation_twin(&wrapped, &twin);
            assert_eq!(wrapped.try_materialize_mesh().unwrap(), source);
        }
    }

    #[test]
    fn refit_u32_wrap_clears_all_marks_even_for_unchanged_and_isolated_updates() {
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let (mut wrapped, mut twin) = generation_test_pair(strategy);
            for updates in [
                Vec::new(),
                vec![(0, [0.0, 0.0, 0.0])],
                vec![(48, [101.0, 102.0, 103.0])],
            ] {
                force_stale_generation_one_wrap(&mut wrapped);
                let report = wrapped.update_vertices(&updates).unwrap();
                assert_eq!(report, twin.update_vertices(&updates).unwrap());
                assert_eq!(wrapped.generations, 1);
                assert_eq!(
                    report.kind,
                    if updates.first().is_some_and(|&(vertex, _)| vertex == 48) {
                        MeshQueryUpdateKind::PositionsOnly
                    } else {
                        MeshQueryUpdateKind::Unchanged
                    }
                );
                assert_eq!(report.dirty_triangles, 0);
                assert_eq!(report.dirty_nodes, 0);
                assert!(wrapped.triangle_marks.iter().all(|&mark| mark == 0));
                assert!(wrapped.node_marks.iter().all(|&mark| mark == 0));
                assert_eq!(report.cumulative_refits, u64::from(u32::MAX) + 17);
                assert_eq!(report.cumulative_rebuilds, u64::from(u32::MAX) + 17);
                assert_generation_twin(&wrapped, &twin);
            }

            // Ordinary generation 2 must work after the positions-only wrap.
            let updates = [
                (0, [0.0, 0.0, -2.0]),
                (1, [1.0, 0.0, -2.0]),
                (2, [0.0, 1.0, -2.0]),
            ];
            let report = wrapped.update_vertices(&updates).unwrap();
            assert_eq!(report, twin.update_vertices(&updates).unwrap());
            assert_eq!(wrapped.generations, 2);
            assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
            assert_generation_twin(&wrapped, &twin);
        }
    }

    #[test]
    fn refit_u32_generation_wrap_after_automatic_rebuild_preserves_new_layout() {
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let (mut wrapped, mut twin) = generation_test_pair(strategy);
            let translated = wrapped.positions()[..48]
                .iter()
                .map(|&[x, y, z]| [x, y, z + 1.0])
                .collect::<Vec<_>>();
            let rebuild = wrapped.update_positions(0, &translated).unwrap();
            assert_eq!(rebuild, twin.update_positions(0, &translated).unwrap());
            assert_eq!(rebuild.kind, MeshQueryUpdateKind::Rebuild);
            assert_eq!(
                rebuild.rebuild_reason,
                Some(MeshQueryRebuildReason::DirtyTriangleFraction)
            );
            assert_eq!(rebuild.cumulative_rebuilds, u64::from(u32::MAX) + 18);
            assert_generation_twin(&wrapped, &twin);

            // Includes the newly allocated node mark array as well as vertex
            // and triangle arrays retained across rebuild_layout.
            force_stale_generation_one_wrap(&mut wrapped);
            let updates = [
                (0, [0.0, 0.0, 3.0]),
                (1, [1.0, 0.0, 3.0]),
                (2, [0.0, 1.0, 3.0]),
            ];
            let report = wrapped.update_vertices(&updates).unwrap();
            assert_eq!(report, twin.update_vertices(&updates).unwrap());
            assert_eq!(wrapped.generations, 1);
            assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
            assert_eq!(report.cumulative_refits, u64::from(u32::MAX) + 18);
            assert_eq!(report.cumulative_rebuilds, rebuild.cumulative_rebuilds);
            assert_generation_twin(&wrapped, &twin);
        }
    }

    #[test]
    fn low_work_and_hit_budgets_claim_before_grouped_execution() {
        let budget = RaycastBatchBudget::new(1, 0);
        assert_eq!(budget.work_claim_chunk, 1);
        assert_eq!(budget.hit_claim_chunk, 1);

        let mut work = RaycastWork::new(&budget);
        work.record_many(1).unwrap();
        assert_eq!(budget.work.load(AtomicOrdering::Relaxed), 1);
        assert!(matches!(
            work.record_many(4),
            Err(MeshQueryBatchError::WorkLimitExceeded { limit: 1 })
        ));
        assert_eq!(budget.work.load(AtomicOrdering::Relaxed), 1);

        let hit_budget = RaycastBatchBudget::new(u64::MAX, 0);
        let mut hit_work = RaycastWork::new(&hit_budget);
        assert!(matches!(
            hit_work.record_hit(),
            Err(MeshQueryBatchError::HitLimitExceeded { limit: 0 })
        ));
        assert_eq!(hit_budget.hits.load(AtomicOrdering::Relaxed), 0);

        assert_eq!(RaycastBatchBudget::new(16_383, 0).work_claim_chunk, 16);
        assert_eq!(RaycastBatchBudget::new(16_384, 0).work_claim_chunk, 16);
        assert_eq!(
            RaycastBatchBudget::new(268_435_456, 0).work_claim_chunk,
            MAX_RAYCAST_WORK_CLAIM_CHUNK
        );
    }
}
