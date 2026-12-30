//! Deterministic triangle-mesh collision and contact enumeration.
//!
//! Collision is intentionally independent of manifold topology. Open sheets,
//! non-manifold edges, duplicate facets, inconsistent winding, and degenerate
//! triangles remain visible to the query. Callers select explicit coplanar and
//! self-collision semantics instead of receiving an implicit repair.

use std::cell::Cell;
use std::collections::HashSet;
use std::mem::size_of;
use std::sync::Arc;

use glam::{DVec2, DVec3, Mat4, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use smallvec::SmallVec;
use xxhash_rust::xxh3::Xxh3;

use crate::bvh::{Bvh, LEAF_SIZE, PackedBvhNode};
use crate::{Bounds, Error, Mesh, MeshInstance, Result};

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_CONTACT_THRESHOLD: usize = 2_048;
/// GPU candidates are nearly all true contacts, so their exact test runs in
/// parallel from far fewer pairs (the filtered list is the same either way).
#[cfg(all(feature = "gpu-core", any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
const PARALLEL_CANDIDATE_THRESHOLD: usize = 512;
const SIMILARITY_RELATIVE_TOLERANCE: f64 = 1.0e-5;

/// Whether a collision query stops at its first traversal contact or
/// enumerates every contact. `All` is canonical across builders. `Any` is
/// deterministic for a fixed BVH builder/configuration, but its selected hit
/// may differ between threaded LBVH and unthreaded median-tree builds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CollisionSearch {
    /// Stop narrow-phase work as soon as one traversal contact is certified.
    Any,
    /// Return all contacts in source-triangle order.
    #[default]
    All,
}

/// Broad-phase implementation. `BruteForce` is primarily an auditable quality
/// oracle and benchmark baseline; production queries should use `Bvh`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CollisionBroadPhase {
    #[default]
    Bvh,
    BruteForce,
}

/// How pairs whose supporting planes are coplanar are interpreted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoplanarContactPolicy {
    /// Coplanar triangles never create contacts.
    Ignore,
    /// Report only overlap with positive surface area. A shared vertex or edge
    /// is not a collision under this policy.
    #[default]
    OverlappingArea,
    /// Report positive-area overlap and boundary-only point/edge contact.
    AnyIntersection,
}

/// Optional filtering for a mesh tested against the same world-space instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SelfCollisionFilter {
    /// Do not reinterpret the operands as one mesh. This preserves raw
    /// triangle-soup behavior, including coincident same-triangle pairs.
    #[default]
    Disabled,
    /// Emit each pair once (`triangle_a < triangle_b`) and remove only a
    /// triangle paired with itself.
    DistinctTriangles,
    /// As `DistinctTriangles`, additionally suppress pairs sharing a complete
    /// indexed edge. Vertex-only neighbors remain observable.
    ExcludeSharedEdge,
    /// As `DistinctTriangles`, suppress every pair sharing an indexed vertex.
    ExcludeSharedVertex,
}

/// Collision/contact query controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionOptions {
    pub search: CollisionSearch,
    pub broad_phase: CollisionBroadPhase,
    pub coplanar: CoplanarContactPolicy,
    pub self_collision: SelfCollisionFilter,
    /// World-space absolute tolerance. Negative and non-finite values are
    /// treated as zero.
    pub absolute_tolerance: f64,
    /// Scale-relative tolerance applied to the pair's combined extent.
    /// Negative and non-finite values are treated as zero.
    pub relative_tolerance: f64,
}

impl Default for CollisionOptions {
    fn default() -> Self {
        Self {
            search: CollisionSearch::All,
            broad_phase: CollisionBroadPhase::Bvh,
            coplanar: CoplanarContactPolicy::OverlappingArea,
            self_collision: SelfCollisionFilter::Disabled,
            absolute_tolerance: 0.0,
            relative_tolerance: 1.0e-9,
        }
    }
}

impl CollisionOptions {
    fn absolute_tolerance(self) -> f64 {
        finite_non_negative(self.absolute_tolerance)
    }

    fn relative_tolerance(self) -> f64 {
        finite_non_negative(self.relative_tolerance)
    }

    fn in_local_space(mut self, world_scale: f64) -> Self {
        self.absolute_tolerance = self.absolute_tolerance() / world_scale;
        self.relative_tolerance = self.relative_tolerance();
        self
    }
}

/// Source provenance for one broad-phase triangle pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TrianglePair {
    pub triangle_a: u32,
    pub triangle_b: u32,
}

/// One world-space contact point with provenance on both source triangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPoint {
    /// Symmetric representative halfway between the two surface witnesses.
    pub position: Vec3,
    /// Closest point on operand A's source triangle to the certified raw
    /// contact representative.
    pub position_a: Vec3,
    /// Closest point on operand B's source triangle to the certified raw
    /// contact representative.
    pub position_b: Vec3,
    /// Convex f32 weights for operand A's three indexed triangle vertices.
    /// `position_a` is authoritative when extreme triangle/contact scale
    /// ratios make the low-order bits of these exported weights unrepresentable.
    pub barycentric_a: Vec3,
    /// Convex f32 weights for operand B's three indexed triangle vertices.
    /// `position_b` is authoritative at extreme scale ratios.
    pub barycentric_b: Vec3,
}

/// The geometric support of a triangle/triangle contact.
#[derive(Clone, Debug, PartialEq)]
pub enum ContactGeometry {
    Point(ContactPoint),
    Segment([ContactPoint; 2]),
    /// Ordered convex overlap polygon. Two triangles produce at most six
    /// vertices. The order follows operand A's orientation.
    Polygon(Vec<ContactPoint>),
}

/// Contact classification. Coplanar boundary contact remains distinct from a
/// transverse point/segment so callers can apply physical semantics explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TriangleContactKind {
    Point,
    Segment,
    CoplanarTouch,
    CoplanarOverlap,
}

/// One deterministic source-triangle contact.
#[derive(Clone, Debug, PartialEq)]
pub struct TriangleContact {
    pub pair: TrianglePair,
    pub kind: TriangleContactKind,
    pub geometry: ContactGeometry,
    pub normal_a: Vec3,
    pub normal_b: Vec3,
}

/// Complete query output. `candidate_pairs` is retained as deterministic,
/// auditable broad-phase provenance. In `Any` mode it contains only pairs
/// visited before the early exit and `exhaustive` is false when a hit stopped
/// traversal.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionResult {
    pub candidate_pairs: Vec<TrianglePair>,
    pub contacts: Vec<TriangleContact>,
    pub narrow_phase_tests: usize,
    pub exhaustive: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactPointEvidence {
    pub position: DVec3,
    pub position_a: DVec3,
    pub position_b: DVec3,
    pub barycentric_a: DVec3,
    pub barycentric_b: DVec3,
    pub feature_a: ContactFeatureEvidence,
    pub feature_b: ContactFeatureEvidence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ContactFeatureEvidence {
    Vertex(u32),
    Edge([u32; 2]),
    Triangle(u32),
}

#[derive(Clone, Debug)]
pub(crate) enum ContactGeometryEvidence {
    Point(ContactPointEvidence),
    Segment([ContactPointEvidence; 2]),
    Polygon(Vec<ContactPointEvidence>),
}

#[derive(Clone, Debug)]
pub(crate) struct TriangleContactEvidence {
    pub pair: TrianglePair,
    pub kind: TriangleContactKind,
    pub geometry: ContactGeometryEvidence,
    pub normal_a: DVec3,
    pub normal_b: DVec3,
}

#[derive(Clone, Debug)]
pub(crate) struct CollisionEvidenceResult {
    /// Unordered self query: both triangles of each pair come from the same
    /// mesh instance, so a contact point's two features are interchangeable.
    pub symmetric: bool,
    pub candidate_pairs: Vec<TrianglePair>,
    pub contacts: Vec<TriangleContactEvidence>,
    pub broad_phase_work: u64,
    pub narrow_phase_tests: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CollisionEvidenceError {
    WorkLimit,
    CandidatePairLimit,
    ContactLimit,
    WorkspaceLimit { required: usize },
    AllocationFailed,
}

impl CollisionResult {
    pub fn has_contact(&self) -> bool {
        !self.contacts.is_empty()
    }
}

/// Reusable acceleration over one immutable triangle mesh.
#[derive(Clone, Debug)]
pub struct MeshCollider {
    mesh: Mesh,
    bvh: Arc<Bvh>,
    referenced_bounds: Bounds,
    geometry_fingerprint: u128,
}

/// A validated rigid, reflected-rigid, or uniformly scaled collider instance.
#[derive(Clone, Copy, Debug)]
pub struct MeshColliderInstance<'a> {
    collider: &'a MeshCollider,
    transform: Mat4,
    local_from_world: Affine64,
    uniform_scale: f64,
}

impl MeshCollider {
    pub fn new(mesh: &Mesh) -> Self {
        let bvh = Arc::new(Bvh::build(mesh));
        Self {
            mesh: mesh.clone(),
            referenced_bounds: bvh.nodes[0].bounds(),
            bvh,
            geometry_fingerprint: geometry_fingerprint(mesh),
        }
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Bytes owned by acceleration data, excluding the shared immutable mesh.
    pub fn acceleration_byte_size(&self) -> usize {
        self.bvh.byte_size()
    }

    pub fn identity(&self) -> MeshColliderInstance<'_> {
        MeshColliderInstance {
            collider: self,
            transform: Mat4::IDENTITY,
            local_from_world: Affine64::IDENTITY,
            uniform_scale: 1.0,
        }
    }

    /// Creates an instance from the supplied f32 matrix values. Validation and
    /// collision use that quantized matrix exactly; they cannot recover the
    /// pre-quantization quaternion/scale intent used to construct it.
    pub fn instance(&self, transform: Mat4) -> Result<MeshColliderInstance<'_>> {
        let (local_from_world, uniform_scale) =
            validate_uniform_transform(self.referenced_bounds, transform)?;
        Ok(MeshColliderInstance {
            collider: self,
            transform,
            local_from_world,
            uniform_scale,
        })
    }

    /// Self-contact convenience path. A disabled self filter is promoted to
    /// `DistinctTriangles`; callers may request either adjacency exclusion.
    pub fn self_contacts(
        &self,
        transform: Mat4,
        mut options: CollisionOptions,
    ) -> Result<CollisionResult> {
        if options.self_collision == SelfCollisionFilter::Disabled {
            options.self_collision = SelfCollisionFilter::DistinctTriangles;
        }
        let instance = self.instance(transform)?;
        Ok(instance.collide(instance, options))
    }
}

impl<'a> MeshColliderInstance<'a> {
    pub const fn collider(self) -> &'a MeshCollider {
        self.collider
    }

    pub const fn transform(self) -> Mat4 {
        self.transform
    }

    pub const fn uniform_scale(self) -> f64 {
        self.uniform_scale
    }

    pub fn collide(
        self,
        other: MeshColliderInstance<'_>,
        options: CollisionOptions,
    ) -> CollisionResult {
        collide_instances(self, other, options)
    }

    /// Return the complete sorted source-triangle pair set without constructing
    /// contact witnesses, barycentric coordinates, or normals. This is useful
    /// when only collision provenance is needed. `search` is treated as `All`;
    /// use [`Self::intersects`] for an early-exit Boolean query.
    pub fn colliding_pairs(
        self,
        other: MeshColliderInstance<'_>,
        mut options: CollisionOptions,
    ) -> Vec<TrianglePair> {
        options.search = CollisionSearch::All;
        colliding_pairs_instances(self, other, options)
    }

    pub fn intersects(
        self,
        other: MeshColliderInstance<'_>,
        mut options: CollisionOptions,
    ) -> bool {
        options.search = CollisionSearch::Any;
        self.collide(other, options).has_contact()
    }
}

/// One-shot collision query. Repeated or moving queries should construct
/// [`MeshCollider`] values once and reuse cheap instances.
pub fn collide_meshes(
    a: MeshInstance<'_>,
    b: MeshInstance<'_>,
    options: CollisionOptions,
) -> Result<CollisionResult> {
    let collider_a = MeshCollider::new(a.mesh);
    let collider_b = MeshCollider::new(b.mesh);
    Ok(collider_a
        .instance(a.transform)?
        .collide(collider_b.instance(b.transform)?, options))
}

fn collide_instances(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: CollisionOptions,
) -> CollisionResult {
    let local_options = options.in_local_space(a.uniform_scale);
    let b_from_a = if a.transform == b.transform {
        CandidateTransform::Identity
    } else {
        CandidateTransform::new(a.local_from_world.compose(Affine64::from_mat4(b.transform)))
    };
    let same_world_instance = same_world_instance(a, b);
    if options.search == CollisionSearch::Any {
        return first_contact(a, b, b_from_a, local_options, same_world_instance);
    }

    let mut candidate_pairs = match options.broad_phase {
        CollisionBroadPhase::Bvh => {
            collect_bvh_candidates(a, b, b_from_a, local_options, same_world_instance)
        }
        CollisionBroadPhase::BruteForce => {
            collect_brute_force_candidates(a, b, local_options, same_world_instance)
        }
    };
    candidate_pairs.sort_unstable();
    candidate_pairs.dedup();

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let contacts = if candidate_pairs.len() >= PARALLEL_CONTACT_THRESHOLD {
        candidate_pairs
            .par_iter()
            .filter_map(|&pair| evaluate_pair(a, b, b_from_a, pair, local_options))
            .collect()
    } else {
        candidate_pairs
            .iter()
            .filter_map(|&pair| evaluate_pair(a, b, b_from_a, pair, local_options))
            .collect()
    };
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let contacts = candidate_pairs
        .iter()
        .filter_map(|&pair| evaluate_pair(a, b, b_from_a, pair, local_options))
        .collect();

    CollisionResult {
        narrow_phase_tests: candidate_pairs.len(),
        candidate_pairs,
        contacts,
        exhaustive: true,
    }
}

fn colliding_pairs_instances(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: CollisionOptions,
) -> Vec<TrianglePair> {
    let local_options = options.in_local_space(a.uniform_scale);
    let b_from_a = if a.transform == b.transform {
        CandidateTransform::Identity
    } else {
        CandidateTransform::new(a.local_from_world.compose(Affine64::from_mat4(b.transform)))
    };
    let same_world_instance = same_world_instance(a, b);
    #[cfg(not(target_arch = "wasm32"))]
    if options.broad_phase == CollisionBroadPhase::Bvh
        && a.collider.mesh().triangle_count().min(b.collider.mesh().triangle_count()) >= 131_072
    {
        let workers = rayon::current_num_threads();
        if workers > 1 {
            let query = PairSubtreeQuery { a, b, b_from_a, options: local_options, same_world_instance };
            if let Some(pairs) = query.collect(workers) {
                return pairs;
            }
        }
    }
    let mut pairs = match options.broad_phase {
        CollisionBroadPhase::Bvh => {
            collect_bvh_candidates(a, b, b_from_a, local_options, same_world_instance)
        }
        CollisionBroadPhase::BruteForce => {
            collect_brute_force_candidates(a, b, local_options, same_world_instance)
        }
    };
    pairs.sort_unstable();
    pairs.dedup();
    pairs.retain(|&pair| has_raw_contact(a, b, b_from_a, pair, local_options));
    pairs
}

/// Parallel traversal is specific to the sorted, complete pair API. Contact
/// witnesses, early exits and bounded evidence retain their ordered visitors.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct PairSubtreeQuery<'a> {
    a: MeshColliderInstance<'a>,
    b: MeshColliderInstance<'a>,
    b_from_a: CandidateTransform,
    options: CollisionOptions,
    same_world_instance: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl PairSubtreeQuery<'_> {
    fn collect(self, workers: usize) -> Option<Vec<TrianglePair>> {
        let depth = workers.ilog2().min(8) + 8;
        let (mut pairs, candidates) = self.subtree((0, 0), depth)?;
        // The serial API pushes every broad candidate before retaining hits.
        // Keep the same returned vector capacity, including zero-contact lists.
        if candidates > 0 {
            let capacity = candidates.checked_next_power_of_two()?.max(4);
            pairs.try_reserve_exact(capacity - pairs.len()).ok()?;
        }
        pairs.sort_unstable();
        pairs.dedup();
        Some(pairs)
    }

    fn subtree(self, root: (u32, u32), depth: u32) -> Option<(Vec<TrianglePair>, usize)> {
        if depth > 0 {
            let a = self.a.collider.bvh.nodes[root.0 as usize];
            let b = self.b.collider.bvh.nodes[root.1 as usize];
            let bounds_a = a.bounds();
            let bounds_b = self.b_from_a.pair_query_bounds(b.bounds());
            let tolerance = bounds_pair_tolerance(bounds_a, bounds_b, self.options);
            if bounds_a.expanded(tolerance).intersection(bounds_b).is_none() {
                return Some((Vec::new(), 0));
            }
            if !a.is_leaf() || !b.is_leaf() {
                let (left, right) = bvh_child_pairs(root, a, b, bounds_a, bounds_b);
                let (left, right) = rayon::join(
                    || self.subtree(left, depth - 1),
                    || self.subtree(right, depth - 1),
                );
                let (mut left, left_count) = left?;
                let (mut right, right_count) = right?;
                if left.len() < right.len() {
                    std::mem::swap(&mut left, &mut right);
                }
                left.try_reserve(right.len()).ok()?;
                left.append(&mut right);
                return Some((left, left_count.checked_add(right_count)?));
            }
        }

        let mut hits = Vec::new();
        let mut candidates = 0;
        let stopped = visit_bvh_candidates_controlled::<true>(
            self.a, self.b, self.b_from_a, self.options, self.same_world_instance,
            root, &mut || false, &mut || {}, &mut |pair| {
                candidates += 1;
                if has_raw_contact(self.a, self.b, self.b_from_a, pair, self.options) {
                    if hits.try_reserve(1).is_err() {
                        return true;
                    }
                    hits.push(pair);
                }
                false
            },
        );
        // On unavailable query scratch rerun the original single traversal.
        (!stopped).then_some((hits, candidates))
    }
}

/// Exact colliding pairs from a conservative candidate set (for example the
/// GPU broad phase): the same sort, dedup and exact raw-contact test as
/// [`MeshColliderInstance::colliding_pairs`], so the result is identical
/// whenever the candidates contain every contacting pair.
#[cfg(feature = "gpu-core")]
pub(crate) fn exact_pairs_from_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: CollisionOptions,
    mut pairs: Vec<TrianglePair>,
) -> Vec<TrianglePair> {
    let local_options = options.in_local_space(a.uniform_scale);
    let b_from_a = if a.transform == b.transform {
        CandidateTransform::Identity
    } else {
        CandidateTransform::new(a.local_from_world.compose(Affine64::from_mat4(b.transform)))
    };
    pairs.sort_unstable();
    pairs.dedup();
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if pairs.len() >= PARALLEL_CANDIDATE_THRESHOLD {
        return pairs
            .into_par_iter()
            .with_min_len(32)
            .filter(|&pair| has_raw_contact(a, b, b_from_a, pair, local_options))
            .collect();
    }
    pairs.retain(|&pair| has_raw_contact(a, b, b_from_a, pair, local_options));
    pairs
}

/// [`exact_pairs_from_candidates`] for GPU candidates carrying a one-sided
/// contact certificate: each key is `(a << 33) | (b << 1) | undecided`.
/// Certified pairs are contacts the exact test is proven to accept
/// (`gpu_collision.wgsl`, `certify_contact`), so only undecided pairs run it;
/// the result is the same sorted, deduplicated pair list.
///
/// The certified and the undecided keys are handled concurrently: one side
/// sorts the certified pairs while the other runs the exact test on the
/// undecided ones (in parallel) and sorts the accepted ones; a merge of the
/// two sorted lists then drops pairs present twice. The result is the
/// sorted set of pairs that are certified in some emitted copy or accepted
/// by the exact test, which is what sorting all keys, keeping each pair's
/// certified copy first and testing the rest gave before.
#[cfg(feature = "gpu-core")]
pub(crate) fn exact_pairs_from_certified_keys(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: CollisionOptions,
    keys: Vec<u64>,
) -> Vec<TrianglePair> {
    let local_options = options.in_local_space(a.uniform_scale);
    let b_from_a = if a.transform == b.transform {
        CandidateTransform::Identity
    } else {
        CandidateTransform::new(a.local_from_world.compose(Affine64::from_mat4(b.transform)))
    };
    // Pair keys (a << 32) | b, which sort like (a, b).
    let undecided_count = keys.iter().filter(|&&key| key & 1 != 0).count();
    let mut certified = Vec::with_capacity(keys.len() - undecided_count);
    let mut undecided = Vec::with_capacity(undecided_count);
    for key in keys {
        if key & 1 == 0 {
            certified.push(key >> 1);
        } else {
            undecided.push(key >> 1);
        }
    }
    let pair = |key: u64| TrianglePair {
        triangle_a: (key >> 32) as u32,
        triangle_b: key as u32,
    };
    let test = |&key: &u64| has_raw_contact(a, b, b_from_a, pair(key), local_options);
    let sort = |mut keys: Vec<u64>| {
        radix_sort_u64(&mut keys);
        keys.dedup();
        keys
    };
    // Few undecided pairs: one thread (waking the pool costs more).
    let serial = undecided.len() < GPU_PARALLEL_UNDECIDED_THRESHOLD;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let (certified, accepted) = if serial {
        (sort(certified), sort(undecided.into_iter().filter(test).collect()))
    } else {
        rayon::join(
            || sort(certified),
            || sort(undecided.into_par_iter().with_min_len(16).filter(test).collect()),
        )
    };
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let (certified, accepted) = {
        let _ = serial;
        (sort(certified), sort(undecided.into_iter().filter(test).collect()))
    };
    // Merge, dropping a pair found in both lists.
    let mut pairs = Vec::with_capacity(certified.len() + accepted.len());
    let (mut i, mut j) = (0, 0);
    while i < certified.len() && j < accepted.len() {
        let (x, y) = (certified[i], accepted[j]);
        pairs.push(pair(x.min(y)));
        i += usize::from(x <= y);
        j += usize::from(y <= x);
    }
    pairs.extend(certified[i..].iter().map(|&key| pair(key)));
    pairs.extend(accepted[j..].iter().map(|&key| pair(key)));
    pairs
}

/// Undecided GPU candidates from which the exact test runs in parallel
/// (each test is about 0.5 us; the GPU path's latency matters).
#[cfg(feature = "gpu-core")]
const GPU_PARALLEL_UNDECIDED_THRESHOLD: usize = 64;

/// Sorts `keys` ascending: an LSD radix sort on 8-bit digits that skips
/// every digit equal in all keys (a stable pass over it would not move
/// anything). For u64 keys the result equals `sort_unstable`'s.
#[cfg_attr(not(feature = "gpu-core"), allow(dead_code))]
pub(crate) fn radix_sort_u64(keys: &mut Vec<u64>) {
    if keys.len() < 512 {
        keys.sort_unstable();
        return;
    }
    let (mut any, mut all) = (0u64, u64::MAX);
    for &key in keys.iter() {
        any |= key;
        all &= key;
    }
    let varying = any ^ all;
    let mut scratch = vec![0u64; keys.len()];
    let mut in_keys = true;
    for shift in (0..64).step_by(8) {
        if (varying >> shift) & 0xff == 0 {
            continue;
        }
        let (source, target): (&[u64], &mut [u64]) = if in_keys {
            (keys.as_slice(), scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), keys.as_mut_slice())
        };
        let mut offsets = [0usize; 256];
        for &key in source {
            offsets[((key >> shift) & 0xff) as usize] += 1;
        }
        let mut sum = 0;
        for offset in &mut offsets {
            let count = *offset;
            *offset = sum;
            sum += count;
        }
        for &key in source {
            let digit = ((key >> shift) & 0xff) as usize;
            target[offsets[digit]] = key;
            offsets[digit] += 1;
        }
        in_keys = !in_keys;
    }
    if !in_keys {
        std::mem::swap(keys, &mut scratch);
    }
}

#[cfg(test)]
mod radix_sort_tests {
    #[test]
    fn radix_sort_equals_sort_unstable() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (length, mask) in [
            (0usize, u64::MAX),
            (7, u64::MAX),
            (600, u64::MAX),
            (5000, 0x003f_ffff_8000_0fffu64),
            (13_000, (0x3f_ffffu64 << 33) | (0x3f_ffff << 1) | 1),
            (4096, 0xff00),
            (2048, 0),
        ] {
            let mut keys: Vec<u64> = (0..length).map(|_| next() & mask).collect();
            // Duplicates too.
            let copies: Vec<u64> = keys.iter().step_by(5).copied().collect();
            keys.extend(copies);
            let mut expected = keys.clone();
            expected.sort_unstable();
            super::radix_sort_u64(&mut keys);
            assert_eq!(keys, expected, "length {length} mask {mask:x}");
        }
    }
}

#[cfg(feature = "gpu-core")]
impl<'a> MeshColliderInstance<'a> {
    /// Coefficients of the same B-to-A transform and local tolerances that
    /// exact_pairs_from_candidates passes to the CPU narrow phase.
    pub(crate) fn gpu_pair_narrow_params(self, b: Self, options: CollisionOptions) -> [[f64; 4]; 4] {
        let m = if self.transform == b.transform { Affine64::IDENTITY } else {
            self.local_from_world.compose(Affine64::from_mat4(b.transform))
        };
        let local = options.in_local_space(self.uniform_scale);
        [m.x.extend(local.absolute_tolerance()).to_array(), m.y.extend(local.relative_tolerance()).to_array(),
         m.z.extend(0.0).to_array(), m.translation.extend(0.0).to_array()]
    }

    /// The source mesh, world transform and uniform scale (GPU broad phase).
    pub(crate) fn gpu_parts(&self) -> (&'a Mesh, Mat4, f64) {
        (&self.collider.mesh, self.transform, self.uniform_scale)
    }
}

/// The f32 matrix the GPU broad phase maps A's local vertices into B's frame
/// with, and rigorous bounds (max-norm, B's local units) relating that GPU
/// configuration to the configuration the CPU's exact test actually decides.
#[cfg(feature = "gpu-core")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuCollisionFrame {
    pub(crate) b_from_a: Mat4,
    /// Bound on |G a - Y a| for every A vertex, where G is `b_from_a` (exact
    /// real arithmetic on its f32 entries) and Y the exact inverse of the
    /// CPU's f64 `b_from_a` map `M` (A local from B local).
    pub(crate) a_error: f64,
    /// Bound on |b - Y fl(M b)| for every B vertex: the CPU's f64 rounding
    /// of B's transformed vertices, seen in B's frame.
    pub(crate) b_error: f64,
}

/// [`GpuCollisionFrame`] for an A/B instance pair. The CPU decides a pair on
/// A's local vertices and `fl(M b)` (`CandidateTransform`); mapping that
/// whole configuration by the exact affine Y = M^-1 preserves every
/// orientation sign (all flipped when det M < 0), so a GPU certificate in
/// B's frame is valid when each GPU point is within its bound of the mapped
/// CPU point. The bounds come from the residual Z = M G - I of the two
/// matrices actually used, not from the world transforms, so a large world
/// translation (which cancels in M and G) cannot hide transform error.
///
/// Recentring: the GPU may hold A's and B's vertices shifted by exact
/// (f32-valued) `a_shift` / `b_shift`, so that it sees small magnitudes for
/// data far from its local origin. The returned matrix then maps shifted A
/// (a' = a - a_shift) to shifted B (b' = b - b_shift), and `a_error` bounds
/// |G a' - (Y (a' + a_shift) - b_shift)| for every exact a' with
/// |a'|_inf <= `a_max` (the shifted A bound). The vertex rounding of A's
/// shift (|GPU a' - exact a'|_inf <= `a_residual`) is included; B's is the
/// caller's to add (it does not pass through Y). `b_max` bounds |b|_inf over B's
/// *unshifted* vertices (the CPU rounds fl(M b) at those magnitudes); B's
/// shift is exact in this bound since b' + b_shift = b. `None` when the
/// bound cannot be established (non-finite, or |Z| >= 1/2).
#[cfg(feature = "gpu-core")]
pub(crate) fn gpu_collision_frame(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    a_max: f64,
    b_max: f64,
    (a_shift, b_shift): (DVec3, DVec3),
    a_residual: f64,
) -> Option<GpuCollisionFrame> {
    if a.transform == b.transform {
        // The CPU uses the exact identity (`CandidateTransform::Identity`);
        // the GPU's identity matrix and f32 evaluation are exact too. With
        // shifts, the GPU adds the f32 translation t = fl(a_shift - b_shift):
        // d + e is the exact difference (two-sum), so |t - (a_shift -
        // b_shift)| <= |d - t| + |e| (`d - t` is exact: t is d rounded).
        let d = a_shift - b_shift;
        let z = d - a_shift;
        let e = (a_shift - (d - z)) + (-b_shift - z);
        let t = d.as_vec3();
        let a_error = (((d - t.as_dvec3()).abs() + e.abs()).max_element() + a_residual)
            * (1.0 + 1.0e-12);
        return a_error.is_finite().then_some(GpuCollisionFrame {
            b_from_a: Mat4::from_translation(t),
            a_error,
            b_error: 0.0,
        });
    }
    // The CPU's map, bit for bit (`collide_instances`).
    let m = a.local_from_world.compose(Affine64::from_mat4(b.transform));
    let determinant = m.x.dot(m.y.cross(m.z));
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let rows = [
        m.y.cross(m.z) / determinant,
        m.z.cross(m.x) / determinant,
        m.x.cross(m.y) / determinant,
    ];
    let gx = DVec3::new(rows[0].x, rows[1].x, rows[2].x);
    let gy = DVec3::new(rows[0].y, rows[1].y, rows[2].y);
    let gz = DVec3::new(rows[0].z, rows[1].z, rows[2].z);
    // Shifted frames: b' = Y (a' + a_shift) - b_shift, so the translation
    // is (approximately) Y a_shift + y_t - b_shift. Its accuracy does not
    // matter for exactness: `zt` below measures the matrix actually used.
    let gt = gx * a_shift.x + gy * a_shift.y + gz * a_shift.z
        - (gx * m.translation.x + gy * m.translation.y + gz * m.translation.z)
        - b_shift;
    let b_from_a = Mat4::from_cols(
        gx.as_vec3().extend(0.0),
        gy.as_vec3().extend(0.0),
        gz.as_vec3().extend(0.0),
        gt.as_vec3().extend(1.0),
    );
    // The f32 matrix as used, exactly, in f64.
    let g = Affine64::from_mat4(b_from_a);
    let abs = |v: DVec3| v.abs();
    let m_abs = Affine64 {
        x: abs(m.x),
        y: abs(m.y),
        z: abs(m.z),
        translation: abs(m.translation),
    };
    // Each entry of M G is a 3-term dot product (plus the translation for
    // the last column): f64 error <= 4 u64 (|M| |G| + |m_t|); 8e-16 > 4 u64
    // also covers the rounding of these bound terms and of subtracting I.
    const GAMMA: f64 = 8.0e-16;
    let z_bound = |computed: DVec3, identity: DVec3, magnitude: DVec3| {
        (computed - identity).abs() + (magnitude + identity) * GAMMA
    };
    let zx = z_bound(m.transform_vector(g.x), DVec3::X, m_abs.transform_vector(abs(g.x)));
    let zy = z_bound(m.transform_vector(g.y), DVec3::Y, m_abs.transform_vector(abs(g.y)));
    let zz = z_bound(m.transform_vector(g.z), DVec3::Z, m_abs.transform_vector(abs(g.z)));
    // Translation residual of the shifted map: with H(a') = G a' + b_shift
    // (B unshifted), M H(a') - (a' + a_shift) = Z_L a' + z_t where
    // z_t = M (g_t + b_shift) - a_shift. Without shifts this is the plain
    // M g_t. Computed: v = g_t + b_shift (one rounding, u |v|), then three
    // products and four sums: gamma_5 (|M_L| |v| + |m_t| + |a_shift|) plus
    // |M_L| u |v|, below 1e-15 of those magnitudes.
    let zt = if a_shift == DVec3::ZERO && b_shift == DVec3::ZERO {
        z_bound(
            m.transform_point(g.translation),
            DVec3::ZERO,
            m_abs.transform_point(abs(g.translation)),
        )
    } else {
        let v = g.translation + b_shift;
        (m.transform_point(v) - a_shift).abs()
            + (m_abs.transform_point(abs(v)) + abs(a_shift)) * 1.0e-15
    };
    // Infinity norms (max row sums; columns are stored).
    let slack = 1.0 + 1.0e-9;
    let theta = (zx + zy + zz).max_element() * slack;
    if !(theta < 0.5) {
        return None;
    }
    // |Y_L| = |G_L (I + Z_L)^-1| <= |G_L| / (1 - |Z_L|).
    let y_norm = (abs(g.x) + abs(g.y) + abs(g.z)).max_element() / (1.0 - theta) * slack;
    let m_norm = (m_abs.x + m_abs.y + m_abs.z).max_element();
    // A shift's vertex rounding r (GPU a' = exact a' + r) adds |Y_L r|.
    let a_error = y_norm * (theta * a_max + zt.max_element() + a_residual) * slack;
    // The CPU's `transform_point` of a B vertex: 3 products, 3 sums.
    let b_error = y_norm * GAMMA * (m_norm * b_max + m_abs.translation.max_element()) * slack;
    (a_error.is_finite() && b_error.is_finite()).then_some(GpuCollisionFrame {
        b_from_a,
        a_error,
        b_error,
    })
}

pub(crate) fn collect_contact_evidence(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    mut options: CollisionOptions,
    max_work: u64,
    max_candidate_pairs: usize,
    max_contacts: usize,
    max_workspace_bytes: usize,
    skip_shared_topology: bool,
) -> std::result::Result<CollisionEvidenceResult, CollisionEvidenceError> {
    options.search = CollisionSearch::All;
    let local_options = options.in_local_space(a.uniform_scale);
    let b_from_a = if a.transform == b.transform {
        CandidateTransform::Identity
    } else {
        CandidateTransform::new(a.local_from_world.compose(Affine64::from_mat4(b.transform)))
    };
    let same_world_instance = same_world_instance(a, b);
    let (candidate_pairs, broad_phase_work) = if options.broad_phase == CollisionBroadPhase::Bvh
        && !(same_world_instance && options.self_collision == SelfCollisionFilter::Disabled)
    {
        let within = same_world_instance;
        let (mut pairs, work) = scan_candidates(CandidateScan {
            a,
            b,
            b_from_a,
            options: local_options,
            within,
            skip_shared_topology: skip_shared_topology && within,
            max_bounds_tolerance: match b_from_a {
                CandidateTransform::Identity => bounds_pair_tolerance(
                    a.collider.referenced_bounds, b.collider.referenced_bounds, local_options,
                ),
                _ => f32::INFINITY,
            },
            max_work,
            max_pairs: max_candidate_pairs,
            max_workspace_bytes,
        })?;
        let required = evidence_candidate_workspace(pairs.len(), 0)?;
        if required > max_workspace_bytes {
            return Err(CollisionEvidenceError::WorkspaceLimit { required });
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if pairs.len() >= PARALLEL_CONTACT_THRESHOLD {
            pairs.par_sort_unstable();
        } else {
            pairs.sort_unstable();
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        pairs.sort_unstable();
        pairs.dedup();
        (pairs, work)
    } else {
        serial_candidates(
            a,
            b,
            b_from_a,
            local_options,
            same_world_instance,
            options.broad_phase,
            max_work,
            max_candidate_pairs,
            max_workspace_bytes,
        )?
    };
    narrow_phase_evidence(
        a,
        b,
        b_from_a,
        local_options,
        candidate_pairs,
        broad_phase_work,
        same_world_instance && options.self_collision != SelfCollisionFilter::Disabled,
        max_contacts,
        max_workspace_bytes,
    )
}

/// [`collect_contact_evidence`] from a caller-supplied conservative candidate
/// set (the GPU broad phase): every pair that has a contact must be present;
/// extra pairs are rejected by the narrow phase, so the contacts are the
/// CPU path's. Binary (non-self) queries only.
#[cfg(feature = "gpu-core")]
pub(crate) fn contact_evidence_from_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    mut options: CollisionOptions,
    mut candidate_pairs: Vec<TrianglePair>,
    max_candidate_pairs: usize,
    max_contacts: usize,
    max_workspace_bytes: usize,
) -> std::result::Result<CollisionEvidenceResult, CollisionEvidenceError> {
    options.search = CollisionSearch::All;
    let local_options = options.in_local_space(a.uniform_scale);
    let b_from_a = if a.transform == b.transform {
        CandidateTransform::Identity
    } else {
        CandidateTransform::new(a.local_from_world.compose(Affine64::from_mat4(b.transform)))
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if candidate_pairs.len() >= PARALLEL_CONTACT_THRESHOLD {
        candidate_pairs.par_sort_unstable();
    } else {
        candidate_pairs.sort_unstable();
    }
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    candidate_pairs.sort_unstable();
    candidate_pairs.dedup();
    if candidate_pairs.len() > max_candidate_pairs {
        return Err(CollisionEvidenceError::CandidatePairLimit);
    }
    let required = evidence_candidate_workspace(candidate_pairs.len(), 0)?;
    if required > max_workspace_bytes {
        return Err(CollisionEvidenceError::WorkspaceLimit { required });
    }
    narrow_phase_evidence(
        a,
        b,
        b_from_a,
        local_options,
        candidate_pairs,
        0,
        false,
        max_contacts,
        max_workspace_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn narrow_phase_evidence(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    local_options: CollisionOptions,
    candidate_pairs: Vec<TrianglePair>,
    broad_phase_work: u64,
    symmetric: bool,
    max_contacts: usize,
    max_workspace_bytes: usize,
) -> std::result::Result<CollisionEvidenceResult, CollisionEvidenceError> {
    let candidate_workspace = evidence_candidate_workspace(candidate_pairs.len(), 0)?;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let parallel_limits_safe = candidate_pairs.len() <= max_contacts
        && candidate_pairs
            .len()
            .checked_mul(maximum_evidence_contact_bytes())
            .and_then(|contact_bytes| candidate_workspace.checked_add(contact_bytes))
            .is_some_and(|required| required <= max_workspace_bytes);

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let evidence_threshold = if local_options.broad_phase == CollisionBroadPhase::Bvh
        && local_options.absolute_tolerance() == 0.0
        && local_options.relative_tolerance() == 0.0
    {
        // Exact position and barycentric constructions can dominate the BVH
        // query even for a small candidate set.
        1_024
    } else {
        PARALLEL_CONTACT_THRESHOLD
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let mut contacts = if candidate_pairs.len() >= evidence_threshold
        && parallel_limits_safe
    {
        // Very few of the candidate pairs can account for most of the exact
        // contact work. Finer splitting lets idle workers take those pairs.
        let grain = if candidate_pairs.len() < PARALLEL_CONTACT_THRESHOLD { 16 } else { 64 };
        candidate_pairs
            .par_iter()
            .with_min_len(grain)
            .try_fold(Vec::new, |mut local, &pair| {
                if let Some(contact) = evaluate_pair_evidence(a, b, b_from_a, pair, local_options) {
                    local
                        .try_reserve(1)
                        .map_err(|_| CollisionEvidenceError::AllocationFailed)?;
                    local.push(contact);
                }
                Ok(local)
            })
            .try_reduce(Vec::new, |mut left, mut right| {
                left.try_reserve(right.len())
                    .map_err(|_| CollisionEvidenceError::AllocationFailed)?;
                left.append(&mut right);
                Ok(left)
            })?
    } else {
        collect_contact_evidence_serial(
            a,
            b,
            b_from_a,
            local_options,
            &candidate_pairs,
            max_contacts,
            max_workspace_bytes,
            candidate_workspace,
        )?
    };
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let mut contacts = collect_contact_evidence_serial(
        a,
        b,
        b_from_a,
        local_options,
        &candidate_pairs,
        max_contacts,
        max_workspace_bytes,
        candidate_workspace,
    )?;
    contacts.sort_unstable_by_key(|contact| contact.pair);
    Ok(CollisionEvidenceResult {
        symmetric,
        narrow_phase_tests: candidate_pairs.len(),
        broad_phase_work,
        candidate_pairs,
        contacts,
    })
}

/// The original serial candidate collection (brute force, and raw
/// same-instance soups without a self filter).
#[allow(clippy::too_many_arguments)]
fn serial_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    local_options: CollisionOptions,
    same_world_instance: bool,
    broad_phase: CollisionBroadPhase,
    max_work: u64,
    max_candidate_pairs: usize,
    max_workspace_bytes: usize,
) -> std::result::Result<(Vec<TrianglePair>, u64), CollisionEvidenceError> {
    let mut candidate_pairs = Vec::new();
    let mut seen_self_pairs = same_world_instance.then(HashSet::<TrianglePair>::new);
    let mut broad_phase_work = 0_u64;
    let work_limit_exceeded = Cell::new(false);
    let mut charge_work = || {
        if broad_phase_work == max_work {
            work_limit_exceeded.set(true);
            true
        } else {
            broad_phase_work += 1;
            false
        }
    };
    let collection_error = Cell::new(None);
    let mut visitor = |pair| {
        if let Some(seen) = &mut seen_self_pairs
            && seen.contains(&pair)
        {
            return false;
        }
        if candidate_pairs.len() == max_candidate_pairs {
            collection_error.set(Some(CollisionEvidenceError::CandidatePairLimit));
            return true;
        }
        let required = match evidence_candidate_workspace(
            candidate_pairs.len().saturating_add(1),
            seen_self_pairs
                .as_ref()
                .map_or(0, |seen| seen.len().saturating_add(1)),
        ) {
            Ok(required) => required,
            Err(error) => {
                collection_error.set(Some(error));
                return true;
            }
        };
        if required > max_workspace_bytes {
            collection_error.set(Some(CollisionEvidenceError::WorkspaceLimit { required }));
            return true;
        }
        if let Some(seen) = &mut seen_self_pairs {
            if seen.try_reserve(1).is_err() {
                collection_error.set(Some(CollisionEvidenceError::AllocationFailed));
                return true;
            }
            seen.insert(pair);
        }
        if candidate_pairs.try_reserve(1).is_err() {
            collection_error.set(Some(CollisionEvidenceError::AllocationFailed));
            return true;
        }
        candidate_pairs.push(pair);
        false
    };
    let mut allocation_failed = || {
        collection_error.set(Some(CollisionEvidenceError::AllocationFailed));
    };
    match broad_phase {
        CollisionBroadPhase::Bvh => {
            visit_bvh_candidates_controlled::<false>(
                a,
                b,
                b_from_a,
                local_options,
                same_world_instance,
                (0, 0),
                &mut charge_work,
                &mut allocation_failed,
                &mut visitor,
            );
        }
        CollisionBroadPhase::BruteForce => {
            visit_brute_force_candidates_controlled(
                a,
                b,
                local_options,
                same_world_instance,
                &mut charge_work,
                &mut visitor,
            );
        }
    }
    if work_limit_exceeded.get() {
        return Err(CollisionEvidenceError::WorkLimit);
    }
    if let Some(error) = collection_error.get() {
        return Err(error);
    }
    candidate_pairs.sort_unstable();
    candidate_pairs.dedup();
    drop(seen_self_pairs);
    Ok((candidate_pairs, broad_phase_work))
}

#[allow(clippy::too_many_arguments)]
fn collect_contact_evidence_serial(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    options: CollisionOptions,
    candidate_pairs: &[TrianglePair],
    max_contacts: usize,
    max_workspace_bytes: usize,
    mut workspace: usize,
) -> std::result::Result<Vec<TriangleContactEvidence>, CollisionEvidenceError> {
    let mut contacts = Vec::new();
    for &pair in candidate_pairs {
        if let Some(contact) = evaluate_pair_evidence(a, b, b_from_a, pair, options) {
            if contacts.len() == max_contacts {
                return Err(CollisionEvidenceError::ContactLimit);
            }
            workspace = workspace
                .checked_add(evidence_contact_bytes(&contact)?)
                .ok_or(CollisionEvidenceError::AllocationFailed)?;
            if workspace > max_workspace_bytes {
                return Err(CollisionEvidenceError::WorkspaceLimit {
                    required: workspace,
                });
            }
            contacts
                .try_reserve(1)
                .map_err(|_| CollisionEvidenceError::AllocationFailed)?;
            contacts.push(contact);
        }
    }
    Ok(contacts)
}

fn evidence_candidate_workspace(
    candidate_count: usize,
    self_pair_count: usize,
) -> std::result::Result<usize, CollisionEvidenceError> {
    let candidate_bytes = candidate_count
        .checked_mul(size_of::<TrianglePair>())
        .ok_or(CollisionEvidenceError::AllocationFailed)?;
    // Account conservatively for each hash bucket's key, hash/control word,
    // and table slack while same-instance traversal suppresses duplicates.
    let self_pair_bytes = self_pair_count
        .checked_mul(size_of::<TrianglePair>() + 2 * size_of::<usize>())
        .ok_or(CollisionEvidenceError::AllocationFailed)?;
    candidate_bytes
        .checked_add(self_pair_bytes)
        .ok_or(CollisionEvidenceError::AllocationFailed)
}

fn evidence_contact_bytes(
    contact: &TriangleContactEvidence,
) -> std::result::Result<usize, CollisionEvidenceError> {
    let polygon_points = match &contact.geometry {
        ContactGeometryEvidence::Polygon(points) => points.len(),
        ContactGeometryEvidence::Point(_) | ContactGeometryEvidence::Segment(_) => 0,
    };
    polygon_points
        .checked_mul(size_of::<ContactPointEvidence>())
        .and_then(|bytes| bytes.checked_add(size_of::<TriangleContactEvidence>()))
        .ok_or(CollisionEvidenceError::AllocationFailed)
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn maximum_evidence_contact_bytes() -> usize {
    size_of::<TriangleContactEvidence>() + 6 * size_of::<ContactPointEvidence>()
}

fn first_contact(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    options: CollisionOptions,
    same_world_instance: bool,
) -> CollisionResult {
    let mut candidates = Vec::new();
    let mut contact = None;
    let mut seen_self_pairs =
        same_world_instance.then(|| HashSet::<TrianglePair>::with_capacity(64));
    let mut visitor = |pair: TrianglePair| {
        if let Some(seen) = &mut seen_self_pairs
            && !seen.insert(pair)
        {
            return false;
        }
        candidates.push(pair);
        contact = evaluate_pair(a, b, b_from_a, pair, options);
        contact.is_some()
    };
    let stopped = match options.broad_phase {
        CollisionBroadPhase::Bvh => {
            visit_bvh_candidates(a, b, b_from_a, options, same_world_instance, &mut visitor)
        }
        CollisionBroadPhase::BruteForce => {
            visit_brute_force_candidates(a, b, options, same_world_instance, &mut visitor)
        }
    };
    CollisionResult {
        narrow_phase_tests: candidates.len(),
        candidate_pairs: candidates,
        contacts: contact.into_iter().collect(),
        exhaustive: !stopped,
    }
}

fn collect_bvh_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    options: CollisionOptions,
    same_world_instance: bool,
) -> Vec<TrianglePair> {
    let mut pairs = Vec::new();
    visit_bvh_candidates(a, b, b_from_a, options, same_world_instance, &mut |pair| {
        pairs.push(pair);
        false
    });
    pairs
}

fn visit_bvh_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    options: CollisionOptions,
    same_world_instance: bool,
    visitor: &mut impl FnMut(TrianglePair) -> bool,
) -> bool {
    visit_bvh_candidates_controlled::<false>(
        a,
        b,
        b_from_a,
        options,
        same_world_instance,
        (0, 0),
        &mut || false,
        &mut || {},
        visitor,
    )
}

#[allow(clippy::too_many_arguments)]
fn visit_bvh_candidates_controlled<const PROJECT_AXES: bool>(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    options: CollisionOptions,
    same_world_instance: bool,
    root: (u32, u32),
    charge_work: &mut impl FnMut() -> bool,
    allocation_failed: &mut impl FnMut(),
    visitor: &mut impl FnMut(TrianglePair) -> bool,
) -> bool {
    let mut stack = SmallVec::<[(u32, u32); 64]>::new();
    stack.push(root);
    while let Some((index_a, index_b)) = stack.pop() {
        if charge_work() {
            return true;
        }
        let node_a = a.collider.bvh.nodes[index_a as usize];
        let node_b = b.collider.bvh.nodes[index_b as usize];
        let bounds_a = node_a.bounds();
        let bounds_b = if PROJECT_AXES {
            b_from_a.pair_query_bounds(node_b.bounds())
        } else {
            b_from_a.bounds(node_b.bounds())
        };
        let tolerance = bounds_pair_tolerance(bounds_a, bounds_b, options);
        if bounds_a
            .expanded(tolerance)
            .intersection(bounds_b)
            .is_none()
        {
            continue;
        }
        match (node_a.is_leaf(), node_b.is_leaf()) {
            (true, true) => {
                if visit_leaf_pairs(
                    a,
                    b,
                    b_from_a,
                    node_a,
                    node_b,
                    options.self_collision,
                    same_world_instance,
                    options,
                    tolerance,
                    charge_work,
                    visitor,
                ) {
                    return true;
                }
            }
            _ => {
                let (left, right) = bvh_child_pairs((index_a, index_b), node_a, node_b, bounds_a, bounds_b);
                if push_bvh_children(&mut stack, right, left, allocation_failed) {
                    return true;
                }
            }
        }
    }
    false
}

/// Original left-before-right traversal for an overlapping, non-leaf pair.
fn bvh_child_pairs(
    (index_a, index_b): (u32, u32),
    a: PackedBvhNode,
    b: PackedBvhNode,
    bounds_a: Bounds,
    bounds_b: Bounds,
) -> ((u32, u32), (u32, u32)) {
    if !a.is_leaf() && (b.is_leaf() || bounds_volume(bounds_a) >= bounds_volume(bounds_b)) {
        ((a.left_or_first, index_b), (a.right_or_count, index_b))
    } else {
        ((index_a, b.left_or_first), (index_a, b.right_or_count))
    }
}

/// One node pair of the candidate scan. `Within(x)` is the self pair
/// `(x, x)` of a same-instance self query, which is expanded into its two
/// children's self pairs and their cross pair, so every unordered triangle
/// pair is reached exactly once.
#[derive(Clone, Copy)]
enum ScanTask {
    Cross(u32, u32),
    Within(u32),
}

/// Shared progress of a (parallel) candidate scan.
#[derive(Default)]
struct ScanTotals {
    work: std::sync::atomic::AtomicU64,
    pairs: std::sync::atomic::AtomicUsize,
    abort: std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy)]
struct CandidateScan<'a> {
    a: MeshColliderInstance<'a>,
    b: MeshColliderInstance<'a>,
    b_from_a: CandidateTransform,
    options: CollisionOptions,
    /// Unordered same-instance self scan (a filter other than `Disabled`).
    within: bool,
    /// Also drop vertex-sharing self pairs whose contact is proven, by exact
    /// `orient3d`, to lie in their shared vertex or edge.
    skip_shared_topology: bool,
    // Pair extents in an identity candidate frame cannot exceed the union
    // of the two root bounds. Other frames take the ordinary pair check.
    max_bounds_tolerance: f32,
    max_work: u64,
    max_pairs: usize,
    max_workspace_bytes: usize,
}

/// Work units flushed to the shared totals at once.
const SCAN_FLUSH: u64 = 4_096;

impl CandidateScan<'_> {
    fn emit(self, pair: TrianglePair, out: &mut impl Extend<TrianglePair>) {
        let pair = if self.within && pair.triangle_a > pair.triangle_b {
            TrianglePair {
                triangle_a: pair.triangle_b,
                triangle_b: pair.triangle_a,
            }
        } else {
            pair
        };
        let Some(pair) = filter_self_pair(
            pair,
            self.a.collider.mesh(),
            self.options.self_collision,
            self.within,
        ) else {
            return;
        };
        if self.skip_shared_topology
            && contact_confined_to_shared_topology(self.a.collider.mesh(), pair)
        {
            return;
        }
        out.extend(std::iter::once(pair));
    }

    /// Processes one node pair: leaf pairs emit candidates, inner pairs push
    /// their children. Returns the work units charged (node and triangle
    /// pair visits).
    fn step(self, task: ScanTask, out: &mut impl Extend<TrianglePair>, stack: &mut Vec<ScanTask>) -> u64 {
        let nodes_a = &self.a.collider.bvh.nodes;
        let nodes_b = &self.b.collider.bvh.nodes;
        match task {
            ScanTask::Within(index) => {
                let node = nodes_a[index as usize];
                if !node.is_leaf() {
                    stack.push(ScanTask::Cross(node.left_or_first, node.right_or_count));
                    stack.push(ScanTask::Within(node.right_or_count));
                    stack.push(ScanTask::Within(node.left_or_first));
                    return 1;
                }
                let first = node.left_or_first as usize;
                let triangles =
                    &self.a.collider.bvh.triangle_order[first..first + node.count() as usize];
                let mesh = self.a.collider.mesh();
                let mut bounds = [Bounds::new(Vec3::ZERO, Vec3::ZERO); LEAF_SIZE];
                for (slot, &triangle) in bounds.iter_mut().zip(triangles) {
                    *slot = triangle_bounds(mesh.triangle_vertices(triangle));
                }
                let mut work = 1;
                for i in 0..triangles.len() {
                    let unchanged = bounds[i].expanded(self.max_bounds_tolerance) == bounds[i];
                    for j in i + 1..triangles.len() {
                        work += 1;
                        if !self.leaf_bounds_overlap(bounds[i], bounds[j], unchanged) {
                            continue;
                        }
                        self.emit(
                            TrianglePair {
                                triangle_a: triangles[i],
                                triangle_b: triangles[j],
                            },
                            out,
                        );
                    }
                }
                work
            }
            ScanTask::Cross(index_a, index_b) => {
                let node_a = nodes_a[index_a as usize];
                let node_b = nodes_b[index_b as usize];
                let bounds_a = node_a.bounds();
                let bounds_b = self.b_from_a.bounds(node_b.bounds());
                let tolerance = bounds_pair_tolerance(bounds_a, bounds_b, self.options);
                if bounds_a.expanded(tolerance).intersection(bounds_b).is_none() {
                    return 1;
                }
                match (node_a.is_leaf(), node_b.is_leaf()) {
                    (true, true) => 1 + self.leaf_pairs(node_a, node_b, out),
                    (true, false) => {
                        stack.push(ScanTask::Cross(index_a, node_b.right_or_count));
                        stack.push(ScanTask::Cross(index_a, node_b.left_or_first));
                        1
                    }
                    (false, true) => {
                        stack.push(ScanTask::Cross(node_a.right_or_count, index_b));
                        stack.push(ScanTask::Cross(node_a.left_or_first, index_b));
                        1
                    }
                    (false, false) => {
                        if bounds_volume(bounds_a) >= bounds_volume(bounds_b) {
                            stack.push(ScanTask::Cross(node_a.right_or_count, index_b));
                            stack.push(ScanTask::Cross(node_a.left_or_first, index_b));
                        } else {
                            stack.push(ScanTask::Cross(index_a, node_b.right_or_count));
                            stack.push(ScanTask::Cross(index_a, node_b.left_or_first));
                        }
                        1
                    }
                }
            }
        }
    }

    #[inline]
    fn leaf_bounds_overlap(self, a: Bounds, b: Bounds, unchanged: bool) -> bool {
        // If padding by the largest possible tolerance rounds all six f32
        // endpoints back to themselves, every individual pair does too.
        if unchanged {
            a.min.cmple(b.max).all() && b.min.cmple(a.max).all()
        } else {
            a.expanded(bounds_pair_tolerance(a, b, self.options)).intersection(b).is_some()
        }
    }

    fn leaf_pairs(
        self,
        node_a: PackedBvhNode,
        node_b: PackedBvhNode,
        out: &mut impl Extend<TrianglePair>,
    ) -> u64 {
        let first_a = node_a.left_or_first as usize;
        let first_b = node_b.left_or_first as usize;
        let triangles_a =
            &self.a.collider.bvh.triangle_order[first_a..first_a + node_a.count() as usize];
        let triangles_b =
            &self.b.collider.bvh.triangle_order[first_b..first_b + node_b.count() as usize];
        let mut bounds_b = [Bounds::new(Vec3::ZERO, Vec3::ZERO); LEAF_SIZE];
        for (slot, &triangle_b) in bounds_b.iter_mut().zip(triangles_b) {
            *slot = match self.b_from_a {
                CandidateTransform::Identity => {
                    triangle_bounds(self.b.collider.mesh().triangle_vertices(triangle_b))
                }
                transform => {
                    triangle_bounds_f64(transform.triangle(self.b.collider.mesh(), triangle_b))
                }
            };
        }
        for &triangle_a in triangles_a {
            let bounds_a = triangle_bounds(self.a.collider.mesh().triangle_vertices(triangle_a));
            let outer = bounds_a.expanded(self.max_bounds_tolerance);
            // The identity-frame leaf encloses every triangle B. With the
            // maximum possible padding, a disjoint row emits no candidate.
            if matches!(self.b_from_a, CandidateTransform::Identity)
                && (!outer.min.cmple(node_b.bounds().max).all()
                    || !node_b.bounds().min.cmple(outer.max).all())
            {
                continue;
            }
            let unchanged = outer == bounds_a;
            for (&triangle_b, &bounds_b) in triangles_b.iter().zip(&bounds_b) {
                if !self.leaf_bounds_overlap(bounds_a, bounds_b, unchanged) {
                    continue;
                }
                self.emit(
                    TrianglePair {
                        triangle_a,
                        triangle_b,
                    },
                    out,
                );
            }
        }
        // A row ruled out by its enclosing bounds accounts for the same
        // candidate work as visiting every enclosed B triangle individually.
        (triangles_a.len() * triangles_b.len()) as u64
    }

    /// Runs a stack of tasks to completion (or until the shared totals
    /// exceed a limit), appending candidates to `out`.
    fn run(self, task: ScanTask, out: &mut Vec<TrianglePair>, totals: &ScanTotals) {
        use std::sync::atomic::Ordering::Relaxed;
        if totals.abort.load(Relaxed) {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        stack.push(task);
        let mut work = 0_u64;
        let mut flushed_pairs = out.len();
        while let Some(task) = stack.pop() {
            work += self.step(task, out, &mut stack);
            if work >= SCAN_FLUSH {
                if self.flush(&mut work, &mut flushed_pairs, out.len(), totals) {
                    return;
                }
                if totals.abort.load(Relaxed) {
                    return;
                }
            }
        }
        self.flush(&mut work, &mut flushed_pairs, out.len(), totals);
    }

    /// Adds local progress to the totals; true (and the abort flag set) when
    /// a limit is exceeded.
    fn flush(
        self,
        work: &mut u64,
        flushed_pairs: &mut usize,
        pairs: usize,
        totals: &ScanTotals,
    ) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let total_work = totals.work.fetch_add(*work, Relaxed) + *work;
        let total_pairs = totals.pairs.fetch_add(pairs - *flushed_pairs, Relaxed) + pairs
            - *flushed_pairs;
        *work = 0;
        *flushed_pairs = pairs;
        if total_work > self.max_work || total_pairs > self.max_pairs {
            totals.abort.store(true, Relaxed);
            return true;
        }
        false
    }
}

/// All BVH candidate pairs of a query, unsorted, with the total work. Node
/// pairs are expanded breadth-first into a frontier that worker threads then
/// traverse independently; the set of visited node and triangle pairs (and
/// hence the work total and the candidate set) does not depend on the
/// schedule.
fn scan_candidates(
    scan: CandidateScan<'_>,
) -> std::result::Result<(Vec<TrianglePair>, u64), CollisionEvidenceError> {
    use std::sync::atomic::Ordering::Relaxed;
    let totals = ScanTotals::default();
    let root = if scan.within { ScanTask::Within(0) } else { ScanTask::Cross(0, 0) };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    let threads = rayon::current_num_threads().max(1);
    #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    let threads = 1usize;
    // Each worker can emit at most one uncharged batch before seeing an
    // abort. The breadth-first stage flushes at every level of <16T tasks,
    // each emitting at most LEAF_SIZE² pairs. Account for both the retained
    // parts and the destination array during their merge.
    let leaf_pairs = LEAF_SIZE * LEAF_SIZE;
    let uncharged = (SCAN_FLUSH as usize + leaf_pairs).max(16 * leaf_pairs);
    let pair_upper = scan.a.collider.mesh().triangle_count()
        .saturating_mul(scan.b.collider.mesh().triangle_count())
        .min(scan.max_pairs.saturating_add(threads.saturating_mul(uncharged)));
    if pair_upper > scan.max_workspace_bytes / size_of::<TrianglePair>() / 2 {
        return scan_candidates_bounded(scan, root);
    }
    let mut frontier = vec![root];
    let mut candidates = Vec::new();
    let target = threads * 16;
    let mut work = 0_u64;
    let mut flushed = 0;
    while frontier.len() < target && !frontier.is_empty() {
        let mut next = Vec::with_capacity(frontier.len() * 3);
        for task in frontier {
            work += scan.step(task, &mut candidates, &mut next);
        }
        frontier = next;
        if scan.flush(&mut work, &mut flushed, candidates.len(), &totals) {
            break;
        }
    }
    if !totals.abort.load(Relaxed) {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            let parts: Vec<Vec<TrianglePair>> = frontier
                .into_par_iter()
                .with_max_len(1)
                .map(|task| {
                    let mut out = Vec::new();
                    scan.run(task, &mut out, &totals);
                    out
                })
                .collect();
            let total: usize = parts.iter().map(Vec::len).sum();
            if !totals.abort.load(Relaxed) {
                candidates
                    .try_reserve_exact(total)
                    .map_err(|_| CollisionEvidenceError::AllocationFailed)?;
                for part in parts {
                    candidates.extend_from_slice(&part);
                }
            }
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        for task in frontier {
            scan.run(task, &mut candidates, &totals);
            if totals.abort.load(Relaxed) {
                break;
            }
        }
    }
    let work = totals.work.load(Relaxed);
    if work > scan.max_work {
        return Err(CollisionEvidenceError::WorkLimit);
    }
    if totals.pairs.load(Relaxed) > scan.max_pairs {
        return Err(CollisionEvidenceError::CandidatePairLimit);
    }
    Ok((candidates, work))
}

/// With a tight workspace, collect into one vector without retaining worker
/// parts. A node's prospective leaf pairs fit in a fixed-size stack buffer;
/// charge their full logical size before growing the result.
fn scan_candidates_bounded(
    scan: CandidateScan<'_>,
    root: ScanTask,
) -> std::result::Result<(Vec<TrianglePair>, u64), CollisionEvidenceError> {
    let mut stack = vec![root];
    let mut work = 0u64;
    let mut candidates = Vec::new();
    while let Some(task) = stack.pop() {
        let mut batch = SmallVec::<[TrianglePair; LEAF_SIZE * LEAF_SIZE]>::new();
        work = work.saturating_add(scan.step(task, &mut batch, &mut stack));
        if work > scan.max_work {
            return Err(CollisionEvidenceError::WorkLimit);
        }
        let count = candidates.len().checked_add(batch.len())
            .ok_or(CollisionEvidenceError::AllocationFailed)?;
        if count > scan.max_pairs {
            return Err(CollisionEvidenceError::CandidatePairLimit);
        }
        let required = evidence_candidate_workspace(count, 0)?;
        if required > scan.max_workspace_bytes {
            return Err(CollisionEvidenceError::WorkspaceLimit { required });
        }
        candidates.try_reserve(batch.len()).map_err(|_| CollisionEvidenceError::AllocationFailed)?;
        candidates.extend(batch);
    }
    Ok((candidates, work))
}

/// Whether the contact of two triangles sharing indexed vertices is proven,
/// by exact `orient3d` on their (common-frame) vertices, to lie inside the
/// shared vertex or edge. One shared vertex `v`: when the other two vertices
/// of one triangle lie strictly on one side of the other's plane, that
/// triangle meets the plane only at `v`. A shared edge `uv`: when the third
/// vertex of one triangle is off the other's plane, the triangle meets that
/// plane exactly in `uv`. Any other configuration returns false (the pair
/// is then decided by the narrow phase).
fn contact_confined_to_shared_topology(mesh: &Mesh, pair: TrianglePair) -> bool {
    use crate::exact::predicates::orient3d;
    let a = mesh.triangles()[pair.triangle_a as usize];
    let b = mesh.triangles()[pair.triangle_b as usize];
    let shared = shared_vertex_count(a, b);
    if shared == 0 || shared == 3 {
        return false;
    }
    let point = |vertex: u32| mesh.vertices()[vertex as usize].map(f64::from);
    let pa = a.map(point);
    let pb = b.map(point);
    let others = |own: [u32; 3], other: [u32; 3]| {
        let mut list = SmallVec::<[usize; 2]>::new();
        for (local, vertex) in own.iter().enumerate() {
            if !other.contains(vertex) {
                list.push(local);
            }
        }
        list
    };
    let off_a = others(a, b);
    let off_b = others(b, a);
    if shared == 1 {
        if off_a.len() != 2 || off_b.len() != 2 {
            return false;
        }
        let one_side = |plane: [[f64; 3]; 3], points: [[f64; 3]; 2]| {
            let first = orient3d(plane[0], plane[1], plane[2], points[0]);
            first != 0 && first == orient3d(plane[0], plane[1], plane[2], points[1])
        };
        one_side(pb, [pa[off_a[0]], pa[off_a[1]]]) || one_side(pa, [pb[off_b[0]], pb[off_b[1]]])
    } else {
        if off_a.len() != 1 || off_b.len() != 1 {
            return false;
        }
        orient3d(pb[0], pb[1], pb[2], pa[off_a[0]]) != 0
    }
}

fn push_bvh_children(
    stack: &mut SmallVec<[(u32, u32); 64]>,
    first: (u32, u32),
    second: (u32, u32),
    allocation_failed: &mut impl FnMut(),
) -> bool {
    if stack.try_reserve(2).is_err() {
        allocation_failed();
        true
    } else {
        stack.push(first);
        stack.push(second);
        false
    }
}

// Every four-lane load is complete and every leaf fits in its u32 mask.
const _: () = assert!(LEAF_SIZE % 4 == 0 && LEAF_SIZE <= u32::BITS as usize);

#[derive(Default)]
struct LeafIntervals {
    min: [[f32; LEAF_SIZE]; 3],
    max: [[f32; LEAF_SIZE]; 3],
}

impl LeafIntervals {
    fn set(&mut self, i: usize, bounds: Bounds) {
        for axis in 0..3 {
            self.min[axis][i] = bounds.min[axis];
            self.max[axis][i] = bounds.max[axis];
        }
    }

    fn bounds(&self, i: usize) -> Bounds {
        Bounds::new(
            Vec3::new(self.min[0][i], self.min[1][i], self.min[2][i]),
            Vec3::new(self.max[0][i], self.max[1][i], self.max[2][i]),
        )
    }

    // Four B triangles per mask. Unused lanes in the last group are ignored.
    fn overlaps(&self, bounds: Bounds, count: usize) -> u32 {
        use glam::Vec4;
        let mut mask = 0;
        for offset in (0..count).step_by(4) {
            let axis = |i: usize| {
                let lo = Vec4::from_slice(&self.min[i][offset..]);
                let hi = Vec4::from_slice(&self.max[i][offset..]);
                lo.cmple(Vec4::splat(bounds.max[i])) & hi.cmpge(Vec4::splat(bounds.min[i]))
            };
            mask |= (axis(0) & axis(1) & axis(2)).bitmask() << offset;
        }
        mask
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_leaf_pairs(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    node_a: PackedBvhNode,
    node_b: PackedBvhNode,
    self_filter: SelfCollisionFilter,
    same_world_instance: bool,
    options: CollisionOptions,
    node_tolerance: f32,
    charge_work: &mut impl FnMut() -> bool,
    visitor: &mut impl FnMut(TrianglePair) -> bool,
) -> bool {
    let first_a = node_a.left_or_first as usize;
    let first_b = node_b.left_or_first as usize;
    let triangles_a = &a.collider.bvh.triangle_order[first_a..first_a + node_a.count() as usize];
    let triangles_b = &b.collider.bvh.triangle_order[first_b..first_b + node_b.count() as usize];
    let mut intervals = LeafIntervals::default();
    for (i, &triangle_b) in triangles_b.iter().enumerate() {
        intervals.set(i, triangle_bounds_f64(b_from_a.triangle(b.collider.mesh(), triangle_b)));
    }
    for &triangle_a in triangles_a {
        let bounds_a = triangle_bounds(a.collider.mesh().triangle_vertices(triangle_a));
        // Triangle extents are contained in their node extents in this frame.
        // Thus the node-pair tolerance bounds the pair-specific expansion.
        let widest = bounds_a.expanded(node_tolerance);
        let possible = intervals.overlaps(widest, triangles_b.len());
        let definite = if possible == 0 || widest == bounds_a {
            possible
        } else {
            intervals.overlaps(bounds_a, triangles_b.len())
        };
        for (slot, &triangle_b) in triangles_b.iter().enumerate() {
            if charge_work() {
                return true;
            }
            if possible & (1 << slot) == 0 {
                continue;
            }
            if definite & (1 << slot) == 0 {
                let bounds_b = intervals.bounds(slot);
                let tolerance = bounds_pair_tolerance(bounds_a, bounds_b, options);
                if bounds_a.expanded(tolerance).intersection(bounds_b).is_none() {
                    continue;
                }
            }
            let pair = TrianglePair {
                triangle_a,
                triangle_b,
            };
            let Some(pair) =
                filter_self_pair(pair, a.collider.mesh(), self_filter, same_world_instance)
            else {
                continue;
            };
            if visitor(pair) {
                return true;
            }
        }
    }
    false
}

fn collect_brute_force_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: CollisionOptions,
    same_world_instance: bool,
) -> Vec<TrianglePair> {
    let mut pairs = Vec::new();
    visit_brute_force_candidates(a, b, options, same_world_instance, &mut |pair| {
        pairs.push(pair);
        false
    });
    pairs
}

fn visit_brute_force_candidates(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: CollisionOptions,
    same_world_instance: bool,
    visitor: &mut impl FnMut(TrianglePair) -> bool,
) -> bool {
    visit_brute_force_candidates_controlled(
        a,
        b,
        options,
        same_world_instance,
        &mut || false,
        visitor,
    )
}

fn visit_brute_force_candidates_controlled(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    options: CollisionOptions,
    same_world_instance: bool,
    charge_work: &mut impl FnMut() -> bool,
    visitor: &mut impl FnMut(TrianglePair) -> bool,
) -> bool {
    for triangle_a in 0..a.collider.mesh().triangle_count() as u32 {
        for triangle_b in 0..b.collider.mesh().triangle_count() as u32 {
            if charge_work() {
                return true;
            }
            let pair = TrianglePair {
                triangle_a,
                triangle_b,
            };
            let Some(pair) = filter_self_pair(
                pair,
                a.collider.mesh(),
                options.self_collision,
                same_world_instance,
            ) else {
                continue;
            };
            if visitor(pair) {
                return true;
            }
        }
    }
    false
}

fn filter_self_pair(
    pair: TrianglePair,
    mesh: &Mesh,
    filter: SelfCollisionFilter,
    same_world_instance: bool,
) -> Option<TrianglePair> {
    if !same_world_instance || filter == SelfCollisionFilter::Disabled {
        return Some(pair);
    }
    if pair.triangle_a >= pair.triangle_b {
        return None;
    }
    if filter == SelfCollisionFilter::DistinctTriangles {
        return Some(pair);
    }
    let a = mesh.triangles()[pair.triangle_a as usize];
    let b = mesh.triangles()[pair.triangle_b as usize];
    let adjacent = match filter {
        SelfCollisionFilter::ExcludeSharedVertex => a.iter().any(|v| b.contains(v)),
        SelfCollisionFilter::ExcludeSharedEdge => shared_vertex_count(a, b) >= 2,
        _ => false,
    };
    (!adjacent).then_some(pair)
}

fn shared_vertex_count(a: [u32; 3], b: [u32; 3]) -> usize {
    let mut unique = [u32::MAX; 3];
    let mut count = 0;
    for vertex in a {
        if b.contains(&vertex) && !unique[..count].contains(&vertex) {
            unique[count] = vertex;
            count += 1;
        }
    }
    count
}

fn has_raw_contact(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    pair: TrianglePair,
    options: CollisionOptions,
) -> bool {
    let a64 = a.collider.mesh().triangle_vertices(pair.triangle_a).map(dvec3);
    let b64 = b_from_a.triangle(b.collider.mesh(), pair.triangle_b);
    raw_triangle_contact(a64, b64, options).is_some()
}

fn evaluate_pair(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    pair: TrianglePair,
    options: CollisionOptions,
) -> Option<TriangleContact> {
    let a64 = a
        .collider
        .mesh()
        .triangle_vertices(pair.triangle_a)
        .map(dvec3);
    let b64 = b_from_a.triangle(b.collider.mesh(), pair.triangle_b);
    let raw = raw_triangle_contact(a64, b64, options)?;
    let point = |position: DVec3| {
        let (witness_a, barycentric_a) = closest_point_on_triangle(position, a64);
        let (witness_b, barycentric_b) = closest_point_on_triangle(position, b64);
        ContactPoint {
            position: local_point_to_world(a, (witness_a + witness_b) * 0.5),
            position_a: local_point_to_world(a, witness_a),
            position_b: local_point_to_world(a, witness_b),
            barycentric_a: barycentric_a.as_vec3(),
            barycentric_b: barycentric_b.as_vec3(),
        }
    };
    let geometry = match raw.geometry {
        RawGeometry::Point(value) => ContactGeometry::Point(point(value)),
        RawGeometry::Segment(values) => ContactGeometry::Segment(values.map(point)),
        RawGeometry::Polygon(values) => {
            ContactGeometry::Polygon(values.into_iter().map(point).collect())
        }
    };
    Some(TriangleContact {
        pair,
        kind: raw.kind,
        geometry,
        normal_a: local_normal_to_world(a, triangle_normal_f64(a64)),
        normal_b: local_normal_to_world(a, triangle_normal_f64(b64)),
    })
}

/// Exact, symbolic contact of a pair with zero proximity tolerances: the
/// transverse case is decided by `exact::tritri` (exact `orient3d` on the
/// pair's f64 vertices), so each contact point's source features are the
/// simplices that exactly contain it and every pair that sees one geometric
/// point names it identically. `None` defers to the tolerance path: a
/// geometrically degenerate triangle or an exactly coplanar pair (whose
/// positive-area polygons that path reports).
#[allow(clippy::option_option)]
fn exact_pair_evidence(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    pair: TrianglePair,
) -> Option<Option<TriangleContactEvidence>> {
    use crate::exact::tritri::{Tri, intersect};
    let a64 = a
        .collider
        .mesh()
        .triangle_vertices(pair.triangle_a)
        .map(dvec3);
    let b64 = b_from_a.triangle(b.collider.mesh(), pair.triangle_b);
    let tri = |points: [DVec3; 3], mesh: &Mesh, face: u32| {
        let p = points.map(|point| point.to_array());
        let (axis, sign) = crate::exact::predicates::dominant_axis(p)?;
        Some(Tri {
            p,
            v: mesh.triangles()[face as usize],
            face,
            axis: axis as u8,
            axis_sign: sign as i8,
        })
    };
    let tri_a = tri(a64, a.collider.mesh(), pair.triangle_a)?;
    let tri_b = tri(b64, b.collider.mesh(), pair.triangle_b)?;
    let Some(contact) = intersect(&tri_a, &tri_b) else {
        return Some(None);
    };
    if contact.coplanar {
        return None;
    }
    let point = |exact: &crate::exact::tritri::ContactPoint| {
        let position = DVec3::from_array(exact.point.world_f64(a.transform));
        let feature_a = located_feature(exact.located[0], &tri_a);
        let feature_b = located_feature(exact.located[1], &tri_b);
        let weights = |tri: &Tri, code: u8| {
            if code < 3 {
                return DVec3::from_array(std::array::from_fn(|i| f64::from(i == code as usize)));
            }
            #[cfg(target_arch = "wasm32")]
            let weights = crate::exact::implicit::TriangleWeights::new;
            #[cfg(not(target_arch = "wasm32"))]
            let weights = crate::exact::implicit::TriangleWeights::for_contact;
            DVec3::from_array(weights(&exact.point, tri.p, tri.axis as usize).to_f64())
        };
        ContactPointEvidence {
            position,
            position_a: position,
            position_b: position,
            barycentric_a: weights(&tri_a, exact.located[0]),
            barycentric_b: weights(&tri_b, exact.located[1]),
            feature_a,
            feature_b,
        }
    };
    let (kind, geometry) = match contact.points.as_slice() {
        [single] => (
            TriangleContactKind::Point,
            ContactGeometryEvidence::Point(point(single)),
        ),
        [first, second] => {
            // Graph point IDs follow encounter order. Use the same operand-local
            // frame as the narrow phase so a common instance transform leaves
            // both segment endpoints and their feature IDs in the same order.
            let order = (0..3)
                .map(|axis| crate::exact::implicit::compare_axis(axis, &second.point, &first.point))
                .find(|order| !order.is_eq());
            let ends = if order.is_some_and(|order| order.is_lt()) {
                [point(second), point(first)]
            } else {
                [point(first), point(second)]
            };
            (
                TriangleContactKind::Segment,
                ContactGeometryEvidence::Segment(ends),
            )
        }
        _ => return None,
    };
    Some(Some(TriangleContactEvidence {
        pair,
        kind,
        geometry,
        normal_a: local_normal_to_world_f64(a, triangle_normal_f64(a64)),
        normal_b: local_normal_to_world_f64(a, triangle_normal_f64(b64)),
    }))
}

/// Source feature of an exactly located contact point
/// (`exact::tritri::ContactPoint::located`).
fn located_feature(code: u8, tri: &crate::exact::tritri::Tri) -> ContactFeatureEvidence {
    match code {
        0..=2 => ContactFeatureEvidence::Vertex(tri.v[code as usize]),
        3..=5 => {
            let opposite = (code - 3) as usize;
            let mut vertices = [tri.v[(opposite + 1) % 3], tri.v[(opposite + 2) % 3]];
            vertices.sort_unstable();
            ContactFeatureEvidence::Edge(vertices)
        }
        _ => ContactFeatureEvidence::Triangle(tri.face),
    }
}

fn evaluate_pair_evidence(
    a: MeshColliderInstance<'_>,
    b: MeshColliderInstance<'_>,
    b_from_a: CandidateTransform,
    pair: TrianglePair,
    options: CollisionOptions,
) -> Option<TriangleContactEvidence> {
    if options.absolute_tolerance() == 0.0
        && options.relative_tolerance() == 0.0
        && let Some(exact) = exact_pair_evidence(a, b, b_from_a, pair)
    {
        return exact;
    }
    let a64 = a
        .collider
        .mesh()
        .triangle_vertices(pair.triangle_a)
        .map(dvec3);
    let b64 = b_from_a.triangle(b.collider.mesh(), pair.triangle_b);
    let raw = raw_triangle_contact(a64, b64, options)?;
    let support_tolerance = feature_tolerance(a64, b64);
    let contact_tolerance = pair_tolerance(a64, b64, options);
    let prefer_a_support = triangle_edge_scale(a64) <= triangle_edge_scale(b64);
    let point = |position: DVec3| {
        let initial_a = closest_point_on_triangle(position, a64);
        let initial_b = closest_point_on_triangle(position, b64);
        let shared_support = if prefer_a_support {
            initial_a.0
        } else {
            initial_b.0
        };
        let feature_a = contact_feature(
            a.collider.mesh(),
            pair.triangle_a,
            a64,
            shared_support,
            initial_a.0,
            support_tolerance,
        );
        let feature_b = contact_feature(
            b.collider.mesh(),
            pair.triangle_b,
            b64,
            shared_support,
            initial_b.0,
            support_tolerance,
        );
        let (witness_a, barycentric_a) = witness_for_feature(
            a.collider.mesh(),
            pair.triangle_a,
            a64,
            feature_a,
            shared_support,
            initial_a,
        );
        let (witness_b, barycentric_b) = witness_for_feature(
            b.collider.mesh(),
            pair.triangle_b,
            b64,
            feature_b,
            shared_support,
            initial_b,
        );
        let representative = if witness_a.distance(witness_b) > contact_tolerance {
            // A projection has become ill-conditioned relative to the actual
            // contact tolerance. Keep the witness from the better-conditioned
            // (smaller edge-scale) operand instead of averaging in a collapsed
            // endpoint from the extremely larger operand.
            shared_support
        } else {
            (witness_a + witness_b) * 0.5
        };
        ContactPointEvidence {
            position: local_point_to_world_f64(a, representative),
            position_a: local_point_to_world_f64(a, witness_a),
            position_b: local_point_to_world_f64(a, witness_b),
            barycentric_a,
            barycentric_b,
            feature_a,
            feature_b,
        }
    };
    let geometry = match raw.geometry {
        RawGeometry::Point(value) => ContactGeometryEvidence::Point(point(value)),
        RawGeometry::Segment(values) => ContactGeometryEvidence::Segment(values.map(point)),
        RawGeometry::Polygon(values) => {
            ContactGeometryEvidence::Polygon(values.into_iter().map(point).collect())
        }
    };
    Some(TriangleContactEvidence {
        pair,
        kind: raw.kind,
        geometry,
        normal_a: local_normal_to_world_f64(a, triangle_normal_f64(a64)),
        normal_b: local_normal_to_world_f64(a, triangle_normal_f64(b64)),
    })
}

#[derive(Debug)]
struct RawContact {
    kind: TriangleContactKind,
    geometry: RawGeometry,
}

#[derive(Debug)]
enum RawGeometry {
    Point(DVec3),
    Segment([DVec3; 2]),
    Polygon(Vec<DVec3>),
}

fn raw_triangle_contact(
    a: [DVec3; 3],
    b: [DVec3; 3],
    options: CollisionOptions,
) -> Option<RawContact> {
    let feature_tolerance = feature_tolerance(a, b);
    if let Some(contact) =
        raw_triangle_contact_with_tolerances(a, b, feature_tolerance, feature_tolerance, options)
    {
        return Some(contact);
    }
    let plane_tolerance = pair_tolerance(a, b, options);
    if plane_tolerance <= feature_tolerance {
        return None;
    }
    raw_triangle_contact_with_tolerances(a, b, plane_tolerance, feature_tolerance, options)
}

fn raw_triangle_contact_with_tolerances(
    a: [DVec3; 3],
    b: [DVec3; 3],
    plane_tolerance: f64,
    feature_tolerance: f64,
    options: CollisionOptions,
) -> Option<RawContact> {
    let normal_a = robust_triangle_normal_f64(a);
    let normal_b = robust_triangle_normal_f64(b);

    match (normal_a, normal_b) {
        (Some(normal_a), Some(normal_b)) => non_degenerate_contact(
            a,
            b,
            normal_a,
            normal_b,
            plane_tolerance,
            feature_tolerance,
            options,
        ),
        (Some(normal_a), None) => degenerate_triangle_contact(
            b,
            a,
            normal_a,
            plane_tolerance,
            feature_tolerance,
            options,
            false,
        ),
        (None, Some(normal_b)) => degenerate_triangle_contact(
            a,
            b,
            normal_b,
            plane_tolerance,
            feature_tolerance,
            options,
            true,
        ),
        (None, None) => degenerate_pair_contact(a, b, plane_tolerance, feature_tolerance),
    }
}

fn non_degenerate_contact(
    a: [DVec3; 3],
    b: [DVec3; 3],
    normal_a: DVec3,
    normal_b: DVec3,
    plane_tolerance: f64,
    feature_tolerance: f64,
    options: CollisionOptions,
) -> Option<RawContact> {
    let length_a = normal_a.length();
    let length_b = normal_b.length();
    let distances_b = b.map(|point| normal_a.dot(point - a[0]));
    let distances_a = a.map(|point| normal_b.dot(point - b[0]));
    if same_strict_side(distances_b, plane_tolerance * length_a)
        || same_strict_side(distances_a, plane_tolerance * length_b)
    {
        return None;
    }

    let cross_length = normal_a.cross(normal_b).length();
    let scale = triangle_edge_scale(a).max(triangle_edge_scale(b));
    let angular_tolerance =
        (plane_tolerance / scale.max(f64::MIN_POSITIVE)).max(f64::EPSILON * 64.0);
    let parallel = cross_length <= angular_tolerance * length_a * length_b;
    if parallel {
        let coplanar = distances_b
            .iter()
            .all(|distance| distance.abs() <= plane_tolerance * length_a)
            && distances_a
                .iter()
                .all(|distance| distance.abs() <= plane_tolerance * length_b);
        if !coplanar || options.coplanar == CoplanarContactPolicy::Ignore {
            return None;
        }
        return coplanar_contact(
            a,
            b,
            normal_a,
            plane_tolerance,
            feature_tolerance,
            options.coplanar,
        );
    }

    let mut points = Vec::with_capacity(6);
    for edge in 0..3 {
        append_segment_triangle_contacts(
            &mut points,
            a[edge],
            a[(edge + 1) % 3],
            b,
            normal_b,
            plane_tolerance,
            feature_tolerance,
        );
        append_segment_triangle_contacts(
            &mut points,
            b[edge],
            b[(edge + 1) % 3],
            a,
            normal_a,
            plane_tolerance,
            feature_tolerance,
        );
    }
    raw_from_points(
        points,
        feature_tolerance,
        TriangleContactKind::Point,
        TriangleContactKind::Segment,
    )
}

fn coplanar_contact(
    a: [DVec3; 3],
    b: [DVec3; 3],
    normal: DVec3,
    plane_tolerance: f64,
    feature_tolerance: f64,
    policy: CoplanarContactPolicy,
) -> Option<RawContact> {
    let axis = dominant_axis(normal);
    let predicate_scale = triangle_edge_scale(a).min(triangle_edge_scale(b));
    let predicate_tolerance = f64::EPSILON * predicate_scale * 64.0;
    let mut polygon = clip_coplanar_triangle(a, b, axis, predicate_tolerance);
    deduplicate_polygon(&mut polygon, predicate_tolerance);
    if polygon.is_empty() {
        if policy != CoplanarContactPolicy::AnyIntersection {
            return None;
        }
        polygon = clip_coplanar_triangle(a, b, axis, plane_tolerance);
        deduplicate_polygon(&mut polygon, feature_tolerance);
        return raw_from_points(
            polygon,
            feature_tolerance,
            TriangleContactKind::CoplanarTouch,
            TriangleContactKind::CoplanarTouch,
        );
    }
    let projected = polygon
        .iter()
        .copied()
        .map(|point| drop_axis(point, axis))
        .collect::<Vec<_>>();
    let (signed_area, accumulated_area) = polygon_area_with_error_scale(&projected);
    let area = signed_area.abs();
    let area_tolerance = f64::EPSILON * accumulated_area * 128.0;
    if area > area_tolerance && polygon.len() >= 3 {
        rotate_polygon_to_smallest(&mut polygon);
        return Some(RawContact {
            kind: TriangleContactKind::CoplanarOverlap,
            geometry: RawGeometry::Polygon(polygon),
        });
    }
    if policy != CoplanarContactPolicy::AnyIntersection {
        return None;
    }
    raw_from_points(
        polygon,
        feature_tolerance,
        TriangleContactKind::CoplanarTouch,
        TriangleContactKind::CoplanarTouch,
    )
}

/// Intersects a degenerate point/segment triangle against a proper triangle.
/// `degenerate_is_a` only preserves operand ordering; geometry is symmetric.
fn degenerate_triangle_contact(
    degenerate: [DVec3; 3],
    proper: [DVec3; 3],
    proper_normal: DVec3,
    plane_tolerance: f64,
    feature_tolerance: f64,
    options: CollisionOptions,
    _degenerate_is_a: bool,
) -> Option<RawContact> {
    let normal_length = proper_normal.length();
    let coplanar = degenerate.iter().all(|point| {
        proper_normal.dot(*point - proper[0]).abs() <= plane_tolerance * normal_length
    });
    if coplanar && options.coplanar != CoplanarContactPolicy::AnyIntersection {
        return None;
    }
    let mut points = Vec::new();
    for edge in 0..3 {
        append_segment_triangle_contacts(
            &mut points,
            degenerate[edge],
            degenerate[(edge + 1) % 3],
            proper,
            proper_normal,
            plane_tolerance,
            feature_tolerance,
        );
    }
    let (point_kind, segment_kind) = if coplanar {
        (
            TriangleContactKind::CoplanarTouch,
            TriangleContactKind::CoplanarTouch,
        )
    } else {
        (TriangleContactKind::Point, TriangleContactKind::Segment)
    };
    raw_from_points(points, feature_tolerance, point_kind, segment_kind)
}

fn degenerate_pair_contact(
    a: [DVec3; 3],
    b: [DVec3; 3],
    proximity_tolerance: f64,
    feature_tolerance: f64,
) -> Option<RawContact> {
    let mut points = Vec::new();
    for edge_a in 0..3 {
        for edge_b in 0..3 {
            append_segment_segment_contacts(
                &mut points,
                a[edge_a],
                a[(edge_a + 1) % 3],
                b[edge_b],
                b[(edge_b + 1) % 3],
                proximity_tolerance,
                feature_tolerance,
            );
        }
    }
    raw_from_points(
        points,
        feature_tolerance,
        TriangleContactKind::Point,
        TriangleContactKind::Segment,
    )
}

fn raw_from_points(
    mut points: Vec<DVec3>,
    tolerance: f64,
    point_kind: TriangleContactKind,
    segment_kind: TriangleContactKind,
) -> Option<RawContact> {
    deduplicate_points(&mut points, tolerance);
    let first = *points.first()?;
    if points.len() == 1 {
        return Some(RawContact {
            kind: point_kind,
            geometry: RawGeometry::Point(first),
        });
    }
    let mut furthest = [first, points[1]];
    let mut furthest_distance = furthest[0].distance_squared(furthest[1]);
    for (index, &left) in points.iter().enumerate() {
        for &right in &points[index + 1..] {
            let distance = left.distance_squared(right);
            if distance > furthest_distance {
                furthest = [left, right];
                furthest_distance = distance;
            }
        }
    }
    if furthest_distance <= tolerance * tolerance {
        Some(RawContact {
            kind: point_kind,
            geometry: RawGeometry::Point((furthest[0] + furthest[1]) * 0.5),
        })
    } else {
        order_segment(&mut furthest);
        Some(RawContact {
            kind: segment_kind,
            geometry: RawGeometry::Segment(furthest),
        })
    }
}

fn append_segment_triangle_contacts(
    points: &mut Vec<DVec3>,
    start: DVec3,
    end: DVec3,
    triangle: [DVec3; 3],
    normal: DVec3,
    plane_tolerance: f64,
    feature_tolerance: f64,
) {
    let direction = end - start;
    if direction.length() <= feature_tolerance {
        if point_on_triangle(start, triangle, normal, plane_tolerance, feature_tolerance) {
            append_unique(points, start, feature_tolerance);
        }
        return;
    }
    let normal_length = normal.length();
    let start_distance = normal.dot(start - triangle[0]);
    let end_distance = normal.dot(end - triangle[0]);
    let scaled_plane_tolerance = plane_tolerance * normal_length;
    if start_distance.abs() <= scaled_plane_tolerance
        && end_distance.abs() <= scaled_plane_tolerance
    {
        let clipped = clip_coplanar_segment(start, end, triangle, normal, feature_tolerance);
        for point in &clipped {
            append_unique(points, *point, feature_tolerance);
        }
        if clipped.is_empty() {
            append_segment_triangle_proximity(
                points,
                start,
                end,
                triangle,
                plane_tolerance,
                feature_tolerance,
            );
        }
        return;
    }
    if (start_distance > scaled_plane_tolerance && end_distance > scaled_plane_tolerance)
        || (start_distance < -scaled_plane_tolerance && end_distance < -scaled_plane_tolerance)
    {
        return;
    }
    if start_distance == end_distance {
        return;
    }
    let point = interpolate_signed_crossing(start, end, start_distance, end_distance);
    if point_in_triangle(point, triangle, normal, feature_tolerance) {
        append_unique(points, point, feature_tolerance);
    } else {
        let (closest, _) = closest_point_on_triangle(point, triangle);
        if point.distance(closest) <= plane_tolerance {
            append_unique(points, point, feature_tolerance);
        }
    }
}

fn append_segment_triangle_proximity(
    points: &mut Vec<DVec3>,
    start: DVec3,
    end: DVec3,
    triangle: [DVec3; 3],
    proximity_tolerance: f64,
    feature_tolerance: f64,
) {
    for endpoint in [start, end] {
        let (closest, _) = closest_point_on_triangle(endpoint, triangle);
        if endpoint.distance(closest) <= proximity_tolerance {
            append_unique(points, (endpoint + closest) * 0.5, feature_tolerance);
        }
    }
    for vertex in triangle {
        let closest = closest_on_segment(vertex, start, end);
        if vertex.distance(closest) <= proximity_tolerance {
            append_unique(points, (vertex + closest) * 0.5, feature_tolerance);
        }
    }
    for edge in 0..3 {
        append_segment_segment_contacts(
            points,
            start,
            end,
            triangle[edge],
            triangle[(edge + 1) % 3],
            proximity_tolerance,
            feature_tolerance,
        );
    }
}

fn clip_coplanar_segment(
    start: DVec3,
    end: DVec3,
    triangle: [DVec3; 3],
    normal: DVec3,
    tolerance: f64,
) -> Vec<DVec3> {
    let axis = dominant_axis(normal);
    let triangle_2d = triangle.map(|point| drop_axis(point, axis));
    let orientation = orient_2d(triangle_2d[0], triangle_2d[1], triangle_2d[2]).signum();
    if orientation == 0.0 {
        return Vec::new();
    }
    let start_2d = drop_axis(start, axis);
    let end_2d = drop_axis(end, axis);
    let mut lower = 0.0_f64;
    let mut upper = 1.0_f64;
    for edge in 0..3 {
        let edge_start = triangle_2d[edge];
        let edge_end = triangle_2d[(edge + 1) % 3];
        let edge_tolerance = tolerance * edge_start.distance(edge_end).max(tolerance);
        let start_side = orientation * orient_2d(edge_start, edge_end, start_2d);
        let end_side = orientation * orient_2d(edge_start, edge_end, end_2d);
        if start_side < -edge_tolerance && end_side < -edge_tolerance {
            return Vec::new();
        }
        if (start_side < -edge_tolerance) != (end_side < -edge_tolerance) {
            let crossing = start_side / (start_side - end_side);
            if start_side < -edge_tolerance {
                lower = lower.max(crossing);
            } else {
                upper = upper.min(crossing);
            }
        }
    }
    if lower > upper {
        Vec::new()
    } else if (upper - lower) * start.distance(end) <= tolerance {
        vec![start.lerp(end, (lower + upper) * 0.5)]
    } else {
        vec![start.lerp(end, lower), start.lerp(end, upper)]
    }
}

fn append_segment_segment_contacts(
    points: &mut Vec<DVec3>,
    p0: DVec3,
    p1: DVec3,
    q0: DVec3,
    q1: DVec3,
    proximity_tolerance: f64,
    feature_tolerance: f64,
) {
    let p = p1 - p0;
    let q = q1 - q0;
    let p_length = p.length();
    let q_length = q.length();
    if p_length <= feature_tolerance && q_length <= feature_tolerance {
        if p0.distance(q0) <= proximity_tolerance {
            append_unique(points, (p0 + q0) * 0.5, feature_tolerance);
        }
        return;
    }
    if p_length <= feature_tolerance {
        let closest = closest_on_segment(p0, q0, q1);
        if p0.distance(closest) <= proximity_tolerance {
            append_unique(points, (p0 + closest) * 0.5, feature_tolerance);
        }
        return;
    }
    if q_length <= feature_tolerance {
        let closest = closest_on_segment(q0, p0, p1);
        if q0.distance(closest) <= proximity_tolerance {
            append_unique(points, (q0 + closest) * 0.5, feature_tolerance);
        }
        return;
    }

    let parallel = p.cross(q).length() <= feature_tolerance * p_length.max(q_length);
    if parallel {
        // Endpoint projections recover both exact collinear overlap and the
        // complete support of parallel segments admitted by semantic
        // proximity. Feature dedup remains independent of that acceptance.
        for candidate in [p0, p1] {
            let closest = closest_on_segment(candidate, q0, q1);
            if candidate.distance(closest) <= proximity_tolerance {
                append_unique(points, (candidate + closest) * 0.5, feature_tolerance);
            }
        }
        for candidate in [q0, q1] {
            let closest = closest_on_segment(candidate, p0, p1);
            if candidate.distance(closest) <= proximity_tolerance {
                append_unique(points, (candidate + closest) * 0.5, feature_tolerance);
            }
        }
        return;
    }

    // Cross-product line parameters remain well-conditioned when the usual
    // Gram determinant rounds to zero for an exact, very shallow crossing.
    let normal = p.cross(q);
    let normal_squared = normal.length_squared();
    let offset = q0 - p0;
    let s = offset.cross(q).dot(normal) / normal_squared;
    let t = offset.cross(p).dot(normal) / normal_squared;
    let parameter_tolerance_p = proximity_tolerance / p_length;
    let parameter_tolerance_q = proximity_tolerance / q_length;
    if (-parameter_tolerance_p..=1.0 + parameter_tolerance_p).contains(&s)
        && (-parameter_tolerance_q..=1.0 + parameter_tolerance_q).contains(&t)
    {
        let on_p = p0 + p * s.clamp(0.0, 1.0);
        let on_q = q0 + q * t.clamp(0.0, 1.0);
        if on_p.distance(on_q) <= proximity_tolerance {
            append_unique(points, (on_p + on_q) * 0.5, feature_tolerance);
        }
        return;
    }
    for (candidate, start, end) in [(p0, q0, q1), (p1, q0, q1), (q0, p0, p1), (q1, p0, p1)] {
        let closest = closest_on_segment(candidate, start, end);
        if candidate.distance(closest) <= proximity_tolerance {
            append_unique(points, (candidate + closest) * 0.5, feature_tolerance);
        }
    }
}

fn clip_coplanar_triangle(
    subject: [DVec3; 3],
    clip: [DVec3; 3],
    axis: usize,
    tolerance: f64,
) -> Vec<DVec3> {
    let clip_2d = clip.map(|point| drop_axis(point, axis));
    let orientation = orient_2d(clip_2d[0], clip_2d[1], clip_2d[2]).signum();
    if orientation == 0.0 {
        return Vec::new();
    }
    let mut polygon = subject.to_vec();
    for edge in 0..3 {
        if polygon.is_empty() {
            break;
        }
        let edge_start = clip_2d[edge];
        let edge_end = clip_2d[(edge + 1) % 3];
        let edge_tolerance = tolerance * edge_start.distance(edge_end).max(tolerance);
        let input = std::mem::take(&mut polygon);
        let mut previous = *input.last().expect("non-empty clipping polygon");
        let mut previous_side =
            orientation * orient_2d(edge_start, edge_end, drop_axis(previous, axis));
        let mut previous_inside = previous_side >= -edge_tolerance;
        for current in input {
            let current_side =
                orientation * orient_2d(edge_start, edge_end, drop_axis(current, axis));
            let current_inside = current_side >= -edge_tolerance;
            if current_inside != previous_inside {
                let denominator = previous_side - current_side;
                if denominator != 0.0 {
                    polygon.push(interpolate_signed_crossing(
                        previous,
                        current,
                        previous_side,
                        current_side,
                    ));
                }
            }
            if current_inside {
                polygon.push(current);
            }
            previous = current;
            previous_side = current_side;
            previous_inside = current_inside;
        }
        deduplicate_polygon(&mut polygon, tolerance);
    }
    polygon
}

fn point_on_triangle(
    point: DVec3,
    triangle: [DVec3; 3],
    normal: DVec3,
    plane_tolerance: f64,
    feature_tolerance: f64,
) -> bool {
    let length = normal.length();
    if normal.dot(point - triangle[0]).abs() > plane_tolerance * length {
        return false;
    }
    if point_in_triangle(point, triangle, normal, feature_tolerance) {
        return true;
    }
    let (closest, _) = closest_point_on_triangle(point, triangle);
    point.distance(closest) <= plane_tolerance
}

fn point_in_triangle(point: DVec3, triangle: [DVec3; 3], normal: DVec3, tolerance: f64) -> bool {
    let axis = dominant_axis(normal);
    let projected = triangle.map(|vertex| drop_axis(vertex, axis));
    let point = drop_axis(point, axis);
    let orientation = orient_2d(projected[0], projected[1], projected[2]).signum();
    if orientation == 0.0 {
        return false;
    }
    (0..3).all(|edge| {
        let start = projected[edge];
        let end = projected[(edge + 1) % 3];
        orientation * orient_2d(start, end, point)
            >= -tolerance * start.distance(end).max(tolerance)
    })
}

fn barycentric(point: DVec3, triangle: [DVec3; 3]) -> DVec3 {
    let ab = triangle[1] - triangle[0];
    let ac = triangle[2] - triangle[0];
    let ap = point - triangle[0];
    let d00 = ab.dot(ab);
    let d01 = ab.dot(ac);
    let d11 = ac.dot(ac);
    let d20 = ap.dot(ab);
    let d21 = ap.dot(ac);
    let denominator = d00 * d11 - d01 * d01;
    if denominator.abs() > f64::EPSILON * d00.max(d11).powi(2) {
        let v = (d11 * d20 - d01 * d21) / denominator;
        let w = (d00 * d21 - d01 * d20) / denominator;
        return refine_barycentric(point, triangle, DVec3::new(1.0 - v - w, v, w));
    }
    let candidates = [
        segment_barycentric(point, triangle[0], triangle[1], DVec3::X, DVec3::Y),
        segment_barycentric(point, triangle[1], triangle[2], DVec3::Y, DVec3::Z),
        segment_barycentric(point, triangle[2], triangle[0], DVec3::Z, DVec3::X),
    ];
    candidates
        .into_iter()
        .min_by(|left, right| {
            let left_point = triangle[0] * left.x + triangle[1] * left.y + triangle[2] * left.z;
            let right_point = triangle[0] * right.x + triangle[1] * right.y + triangle[2] * right.z;
            point
                .distance_squared(left_point)
                .total_cmp(&point.distance_squared(right_point))
        })
        .unwrap_or(DVec3::X)
}

/// Iterative residual correction recovers low-order barycentric bits that a
/// direct Gram solve loses when a small contact lies inside a very large
/// triangle. Corrections are solved in the triangle's dominant 2D projection,
/// so the representation remains affine and operand-order independent.
fn refine_barycentric(point: DVec3, triangle: [DVec3; 3], mut weights: DVec3) -> DVec3 {
    let axis = dominant_axis((triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]));
    let edge_ab = drop_axis(triangle[1] - triangle[0], axis);
    let edge_ac = drop_axis(triangle[2] - triangle[0], axis);
    let determinant = edge_ab.perp_dot(edge_ac);
    if determinant == 0.0 || !determinant.is_finite() {
        return weights;
    }
    let mut error_squared = point.distance_squared(reconstruct(triangle, weights));
    for _ in 0..3 {
        let residual = drop_axis(point - reconstruct(triangle, weights), axis);
        let delta_b = residual.perp_dot(edge_ac) / determinant;
        let delta_c = edge_ab.perp_dot(residual) / determinant;
        let candidate = weights + DVec3::new(-delta_b - delta_c, delta_b, delta_c);
        if !candidate.is_finite() {
            break;
        }
        let candidate_error = point.distance_squared(reconstruct(triangle, candidate));
        if candidate_error >= error_squared {
            break;
        }
        weights = candidate;
        error_squared = candidate_error;
        if error_squared == 0.0 {
            break;
        }
    }
    weights
}

fn closest_point_on_triangle(point: DVec3, triangle: [DVec3; 3]) -> (DVec3, DVec3) {
    let projected_weights = barycentric(point, triangle);
    if projected_weights.min_element() >= 0.0 {
        return (reconstruct(triangle, projected_weights), projected_weights);
    }

    let candidates = [
        segment_barycentric(point, triangle[0], triangle[1], DVec3::X, DVec3::Y),
        segment_barycentric(point, triangle[1], triangle[2], DVec3::Y, DVec3::Z),
        segment_barycentric(point, triangle[2], triangle[0], DVec3::Z, DVec3::X),
    ];
    let weights = candidates
        .into_iter()
        .min_by(|left, right| {
            point
                .distance_squared(reconstruct(triangle, *left))
                .total_cmp(&point.distance_squared(reconstruct(triangle, *right)))
        })
        .unwrap_or(DVec3::X);
    (reconstruct(triangle, weights), weights)
}

fn contact_feature(
    mesh: &Mesh,
    triangle_index: u32,
    triangle: [DVec3; 3],
    shared_support: DVec3,
    witness: DVec3,
    tolerance: f64,
) -> ContactFeatureEvidence {
    let source = mesh.triangles()[triangle_index as usize];
    let shared_feature =
        contact_feature_at(source, triangle_index, triangle, shared_support, tolerance);
    if shared_feature != ContactFeatureEvidence::Triangle(triangle_index) {
        return shared_feature;
    }
    contact_feature_at(source, triangle_index, triangle, witness, tolerance)
}

fn witness_for_feature(
    mesh: &Mesh,
    triangle_index: u32,
    triangle: [DVec3; 3],
    feature: ContactFeatureEvidence,
    point: DVec3,
    fallback: (DVec3, DVec3),
) -> (DVec3, DVec3) {
    let source = mesh.triangles()[triangle_index as usize];
    match feature {
        ContactFeatureEvidence::Vertex(vertex) => source
            .iter()
            .position(|candidate| *candidate == vertex)
            .map_or(fallback, |local| {
                let mut weights = DVec3::ZERO;
                weights[local] = 1.0;
                (triangle[local], weights)
            }),
        ContactFeatureEvidence::Edge(vertices) => {
            let start = source.iter().position(|vertex| *vertex == vertices[0]);
            let end = source.iter().position(|vertex| *vertex == vertices[1]);
            match (start, end) {
                (Some(start), Some(end)) if start != end => {
                    let mut start_weights = DVec3::ZERO;
                    start_weights[start] = 1.0;
                    let mut end_weights = DVec3::ZERO;
                    end_weights[end] = 1.0;
                    stable_segment_witness(
                        point,
                        triangle[start],
                        triangle[end],
                        start_weights,
                        end_weights,
                    )
                }
                _ => fallback,
            }
        }
        ContactFeatureEvidence::Triangle(_) => fallback,
    }
}

fn stable_segment_witness(
    point: DVec3,
    start: DVec3,
    end: DVec3,
    start_weights: DVec3,
    end_weights: DVec3,
) -> (DVec3, DVec3) {
    let edge = end - start;
    let denominator = edge.length_squared();
    if denominator == 0.0 {
        return (start, start_weights);
    }
    if point.distance_squared(start) <= point.distance_squared(end) {
        let t = ((point - start).dot(edge) / denominator).clamp(0.0, 1.0);
        (
            start + edge * t,
            start_weights + (end_weights - start_weights) * t,
        )
    } else {
        let reverse = -edge;
        let t = ((point - end).dot(reverse) / denominator).clamp(0.0, 1.0);
        (
            end + reverse * t,
            end_weights + (start_weights - end_weights) * t,
        )
    }
}

fn contact_feature_at(
    source: [u32; 3],
    triangle_index: u32,
    triangle: [DVec3; 3],
    point: DVec3,
    tolerance: f64,
) -> ContactFeatureEvidence {
    let tolerance_squared = tolerance * tolerance;

    let mut best_vertex = None::<u32>;
    for local in 0..3 {
        if point.distance_squared(triangle[local]) <= tolerance_squared
            && best_vertex.is_none_or(|current| source[local] < current)
        {
            best_vertex = Some(source[local]);
        }
    }
    if let Some(vertex) = best_vertex {
        return ContactFeatureEvidence::Vertex(vertex);
    }

    let edge_specs = [(0_usize, 1_usize), (1_usize, 2_usize), (2_usize, 0_usize)];
    let mut best_edge = None::<[u32; 2]>;
    for (start, end) in edge_specs {
        let closest =
            closest_on_segment_preserving_near_endpoint(point, triangle[start], triangle[end]);
        let distance = point.distance_squared(closest);
        if distance > tolerance_squared {
            continue;
        }
        let mut vertices = [source[start], source[end]];
        vertices.sort_unstable();
        if vertices[0] != vertices[1] && best_edge.is_none_or(|current| vertices < current) {
            best_edge = Some(vertices);
        }
    }
    best_edge.map_or(
        ContactFeatureEvidence::Triangle(triangle_index),
        ContactFeatureEvidence::Edge,
    )
}

fn closest_on_segment_preserving_near_endpoint(point: DVec3, start: DVec3, end: DVec3) -> DVec3 {
    let edge = end - start;
    let denominator = edge.length_squared();
    if denominator == 0.0 {
        return start;
    }
    if point.distance_squared(start) <= point.distance_squared(end) {
        start + edge * (((point - start).dot(edge) / denominator).clamp(0.0, 1.0))
    } else {
        let reverse = -edge;
        end + reverse * (((point - end).dot(reverse) / denominator).clamp(0.0, 1.0))
    }
}

fn segment_barycentric(
    point: DVec3,
    start: DVec3,
    end: DVec3,
    start_weights: DVec3,
    end_weights: DVec3,
) -> DVec3 {
    let edge = end - start;
    let denominator = edge.length_squared();
    if denominator == 0.0 {
        start_weights
    } else {
        start_weights.lerp(
            end_weights,
            ((point - start).dot(edge) / denominator).clamp(0.0, 1.0),
        )
    }
}

fn same_strict_side(distances: [f64; 3], tolerance: f64) -> bool {
    distances.iter().all(|distance| *distance > tolerance)
        || distances.iter().all(|distance| *distance < -tolerance)
}

fn bounds_pair_tolerance(a: Bounds, b: Bounds, options: CollisionOptions) -> f32 {
    let scale = f64::from(a.union(b).extent().abs().max_element());
    tolerance_for_scale(scale, options) as f32
}

fn pair_tolerance(a: [DVec3; 3], b: [DVec3; 3], options: CollisionOptions) -> f64 {
    let mut minimum = a[0].min(b[0]);
    let mut maximum = a[0].max(b[0]);
    for point in a.into_iter().chain(b) {
        minimum = minimum.min(point);
        maximum = maximum.max(point);
    }
    let scale = (maximum - minimum).max_element();
    let requested = options.absolute_tolerance() + options.relative_tolerance() * scale;
    requested.max(feature_tolerance(a, b))
}

/// IEEE arithmetic floor for resolving the contact's local features. This is
/// deliberately independent of user proximity tolerances: accepting a nearby
/// pair must not turn an exact positive-area polygon or segment into a point.
fn feature_tolerance(a: [DVec3; 3], b: [DVec3; 3]) -> f64 {
    let scale = triangle_edge_scale(a).min(triangle_edge_scale(b));
    f64::EPSILON * scale * 64.0
}

fn tolerance_for_scale(scale: f64, options: CollisionOptions) -> f64 {
    let requested = options.absolute_tolerance() + options.relative_tolerance() * scale;
    requested.max(f64::EPSILON * scale * 64.0)
}

fn finite_non_negative(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn validate_uniform_transform(
    referenced_bounds: Bounds,
    transform: Mat4,
) -> Result<(Affine64, f64)> {
    if !transform.is_finite()
        || transform.x_axis.w != 0.0
        || transform.y_axis.w != 0.0
        || transform.z_axis.w != 0.0
        || transform.w_axis.w != 1.0
    {
        return Err(Error::UnsupportedTransform);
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
        || relative_condition > 1.0 + SIMILARITY_RELATIVE_TOLERANCE
        || normalized_xy > SIMILARITY_RELATIVE_TOLERANCE
        || normalized_xz > SIMILARITY_RELATIVE_TOLERANCE
        || normalized_yz > SIMILARITY_RELATIVE_TOLERANCE
    {
        return Err(Error::UnsupportedTransform);
    }
    let determinant = x.dot(y.cross(z));
    let Some(local_from_world) = affine_inverse_f64(transform, x, y, z, determinant) else {
        return Err(Error::UnsupportedTransform);
    };
    if referenced_bounds.min.cmple(referenced_bounds.max).all() {
        let world_bounds = referenced_bounds.transformed(transform);
        if !world_bounds.min.is_finite() || !world_bounds.max.is_finite() {
            return Err(Error::UnsupportedTransform);
        }
    }
    Ok((local_from_world, uniform_scale))
}

fn same_world_instance(a: MeshColliderInstance<'_>, b: MeshColliderInstance<'_>) -> bool {
    if a.transform != b.transform {
        return false;
    }
    if std::ptr::eq(a.collider, b.collider) {
        return true;
    }
    a.collider.geometry_fingerprint == b.collider.geometry_fingerprint
        && a.collider.mesh.vertex_count() == b.collider.mesh.vertex_count()
        && a.collider.mesh.triangle_count() == b.collider.mesh.triangle_count()
        && a.collider.mesh.vertices() == b.collider.mesh.vertices()
        && a.collider.mesh.triangles() == b.collider.mesh.triangles()
}

fn affine_inverse_f64(
    transform: Mat4,
    x: DVec3,
    y: DVec3,
    z: DVec3,
    determinant: f64,
) -> Option<Affine64> {
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let row_x = y.cross(z) / determinant;
    let row_y = z.cross(x) / determinant;
    let row_z = x.cross(y) / determinant;
    let inverse_x = DVec3::new(row_x.x, row_y.x, row_z.x);
    let inverse_y = DVec3::new(row_x.y, row_y.y, row_z.y);
    let inverse_z = DVec3::new(row_x.z, row_y.z, row_z.z);
    let translation = transform.w_axis.truncate().as_dvec3();
    let inverse_translation =
        -(inverse_x * translation.x + inverse_y * translation.y + inverse_z * translation.z);
    let inverse = Affine64 {
        x: inverse_x,
        y: inverse_y,
        z: inverse_z,
        translation: inverse_translation,
    };
    inverse.is_finite().then_some(inverse)
}

fn geometry_fingerprint(mesh: &Mesh) -> u128 {
    let mut hash = Xxh3::new();
    hash.update(&(mesh.vertex_count() as u64).to_le_bytes());
    hash.update(&(mesh.triangle_count() as u64).to_le_bytes());
    for vertex in mesh.vertices() {
        for component in vertex {
            hash.update(&component.to_bits().to_le_bytes());
        }
    }
    for triangle in mesh.triangles() {
        for index in triangle {
            hash.update(&index.to_le_bytes());
        }
    }
    hash.digest128()
}

#[derive(Clone, Copy, Debug)]
struct Affine64 {
    x: DVec3,
    y: DVec3,
    z: DVec3,
    translation: DVec3,
}

impl Affine64 {
    const IDENTITY: Self = Self {
        x: DVec3::X,
        y: DVec3::Y,
        z: DVec3::Z,
        translation: DVec3::ZERO,
    };

    fn from_mat4(transform: Mat4) -> Self {
        Self {
            x: transform.x_axis.truncate().as_dvec3(),
            y: transform.y_axis.truncate().as_dvec3(),
            z: transform.z_axis.truncate().as_dvec3(),
            translation: transform.w_axis.truncate().as_dvec3(),
        }
    }

    fn transform_vector(self, vector: DVec3) -> DVec3 {
        self.x * vector.x + self.y * vector.y + self.z * vector.z
    }

    fn transform_point(self, point: DVec3) -> DVec3 {
        self.transform_vector(point) + self.translation
    }

    /// Matrix composition with `other` applied first.
    fn compose(self, other: Self) -> Self {
        Self {
            x: self.transform_vector(other.x),
            y: self.transform_vector(other.y),
            z: self.transform_vector(other.z),
            translation: self.transform_point(other.translation),
        }
    }

    fn is_finite(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.z.is_finite()
            && self.translation.is_finite()
    }
}

#[derive(Clone, Copy)]
enum CandidateTransform {
    Identity,
    Translation(DVec3),
    General(Affine64),
}

impl CandidateTransform {
    fn new(transform: Affine64) -> Self {
        if transform.x == DVec3::X && transform.y == DVec3::Y && transform.z == DVec3::Z {
            if transform.translation == DVec3::ZERO {
                Self::Identity
            } else {
                Self::Translation(transform.translation)
            }
        } else {
            Self::General(transform)
        }
    }

    fn bounds(self, bounds: Bounds) -> Bounds {
        match self {
            Self::Identity => bounds,
            Self::Translation(translation) => {
                transformed_bounds(bounds, |point| point.as_dvec3() + translation)
            }
            Self::General(transform) => {
                transformed_bounds(bounds, |point| transform.transform_point(point.as_dvec3()))
            }
        }
    }

    /// Attaining corner of each output coordinate under this relative pose.
    /// Keep the same product/addition order and outward f32 rounding as the
    /// eight-corner projection used by the ordered visitor.
    fn pair_query_bounds(self, bounds: Bounds) -> Bounds {
        match self {
            Self::Identity => bounds,
            Self::Translation(translation) => conservative_bounds(
                bounds.min.as_dvec3() + translation,
                bounds.max.as_dvec3() + translation,
            ),
            Self::General(transform) => {
                let lo = bounds.min.as_dvec3();
                let hi = bounds.max.as_dvec3();
                let (x0, x1) = (transform.x * lo.x, transform.x * hi.x);
                let (y0, y1) = (transform.y * lo.y, transform.y * hi.y);
                let (z0, z1) = (transform.z * lo.z, transform.z * hi.z);
                conservative_bounds(
                    x0.min(x1) + y0.min(y1) + z0.min(z1) + transform.translation,
                    x0.max(x1) + y0.max(y1) + z0.max(z1) + transform.translation,
                )
            }
        }
    }

    fn triangle(self, mesh: &Mesh, triangle: u32) -> [DVec3; 3] {
        match self {
            Self::Identity => mesh.triangle_vertices(triangle).map(dvec3),
            Self::Translation(translation) => mesh
                .triangle_vertices(triangle)
                .map(|point| point.as_dvec3() + translation),
            Self::General(transform) => mesh
                .triangle_vertices(triangle)
                .map(|point| transform.transform_point(point.as_dvec3())),
        }
    }
}

fn reconstruct(triangle: [DVec3; 3], weights: DVec3) -> DVec3 {
    triangle[0] * weights.x + triangle[1] * weights.y + triangle[2] * weights.z
}

fn local_point_to_world_f64(instance: MeshColliderInstance<'_>, point: DVec3) -> DVec3 {
    let x = instance.transform.x_axis.truncate().as_dvec3();
    let y = instance.transform.y_axis.truncate().as_dvec3();
    let z = instance.transform.z_axis.truncate().as_dvec3();
    let translation = instance.transform.w_axis.truncate().as_dvec3();
    x * point.x + y * point.y + z * point.z + translation
}

fn local_point_to_world(instance: MeshColliderInstance<'_>, point: DVec3) -> Vec3 {
    local_point_to_world_f64(instance, point).as_vec3()
}

fn triangle_normal_f64(triangle: [DVec3; 3]) -> DVec3 {
    robust_triangle_normal_f64(triangle).unwrap_or(DVec3::ZERO)
}

fn robust_triangle_normal_f64(triangle: [DVec3; 3]) -> Option<DVec3> {
    let edge_a = triangle[1] - triangle[0];
    let edge_b = triangle[2] - triangle[0];
    let scale = edge_a.abs().max(edge_b.abs()).max_element();
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let edge_a = edge_a / scale;
    let edge_b = edge_b / scale;
    let edge_c = edge_b - edge_a;
    let edge_scale = edge_a.length().max(edge_b.length()).max(edge_c.length());
    let normal = edge_a.cross(edge_b);
    let length = normal.length();
    (length > f64::EPSILON * edge_scale.powi(2) * 64.0).then(|| normal / length)
}

fn local_normal_to_world_f64(instance: MeshColliderInstance<'_>, normal: DVec3) -> DVec3 {
    if normal == DVec3::ZERO {
        return DVec3::ZERO;
    }
    let x = instance.transform.x_axis.truncate().as_dvec3();
    let y = instance.transform.y_axis.truncate().as_dvec3();
    let z = instance.transform.z_axis.truncate().as_dvec3();
    let orientation = x.dot(y.cross(z)).signum();
    ((x * normal.x + y * normal.y + z * normal.z) * orientation).normalize_or_zero()
}

fn local_normal_to_world(instance: MeshColliderInstance<'_>, normal: DVec3) -> Vec3 {
    local_normal_to_world_f64(instance, normal).as_vec3()
}

fn triangle_bounds(triangle: [Vec3; 3]) -> Bounds {
    let mut bounds = Bounds::empty();
    for point in triangle {
        bounds.include_point(point);
    }
    bounds
}

fn triangle_bounds_f64(triangle: [DVec3; 3]) -> Bounds {
    let mut minimum = triangle[0];
    let mut maximum = triangle[0];
    for point in &triangle[1..] {
        minimum = minimum.min(*point);
        maximum = maximum.max(*point);
    }
    conservative_bounds(minimum, maximum)
}

fn transformed_bounds(bounds: Bounds, transform: impl Fn(Vec3) -> DVec3) -> Bounds {
    let mut minimum = DVec3::splat(f64::INFINITY);
    let mut maximum = DVec3::splat(f64::NEG_INFINITY);
    for x in [bounds.min.x, bounds.max.x] {
        for y in [bounds.min.y, bounds.max.y] {
            for z in [bounds.min.z, bounds.max.z] {
                let point = transform(Vec3::new(x, y, z));
                minimum = minimum.min(point);
                maximum = maximum.max(point);
            }
        }
    }
    conservative_bounds(minimum, maximum)
}

fn conservative_bounds(minimum: DVec3, maximum: DVec3) -> Bounds {
    Bounds::new(
        Vec3::new(
            f32_lower_bound(minimum.x),
            f32_lower_bound(minimum.y),
            f32_lower_bound(minimum.z),
        ),
        Vec3::new(
            f32_upper_bound(maximum.x),
            f32_upper_bound(maximum.y),
            f32_upper_bound(maximum.z),
        ),
    )
}

fn f32_lower_bound(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) > value {
        rounded.next_down()
    } else {
        rounded
    }
}

fn f32_upper_bound(value: f64) -> f32 {
    let rounded = value as f32;
    if f64::from(rounded) < value {
        rounded.next_up()
    } else {
        rounded
    }
}

fn bounds_volume(bounds: Bounds) -> f32 {
    let extent = bounds.extent().max(Vec3::ZERO);
    extent.x * extent.y * extent.z
}

fn triangle_edge_scale(triangle: [DVec3; 3]) -> f64 {
    triangle[0]
        .distance(triangle[1])
        .max(triangle[1].distance(triangle[2]))
        .max(triangle[2].distance(triangle[0]))
}

fn dvec3(value: Vec3) -> DVec3 {
    DVec3::new(f64::from(value.x), f64::from(value.y), f64::from(value.z))
}

fn dominant_axis(normal: DVec3) -> usize {
    let absolute = normal.abs();
    if absolute.x >= absolute.y && absolute.x >= absolute.z {
        0
    } else if absolute.y >= absolute.z {
        1
    } else {
        2
    }
}

fn drop_axis(point: DVec3, axis: usize) -> DVec2 {
    match axis {
        0 => DVec2::new(point.y, point.z),
        1 => DVec2::new(point.x, point.z),
        _ => DVec2::new(point.x, point.y),
    }
}

/// Interpolates a signed-side crossing from the endpoint nearest the plane.
/// This avoids forming `1 - epsilon` when the two sides differ by many orders
/// of magnitude, which would otherwise round to one and lose the small
/// triangle's endpoint in disparate-scale clipping.
fn interpolate_signed_crossing(start: DVec3, end: DVec3, start_side: f64, end_side: f64) -> DVec3 {
    if start_side.abs() <= end_side.abs() {
        let denominator = start_side - end_side;
        start.lerp(end, (start_side / denominator).clamp(0.0, 1.0))
    } else {
        let denominator = end_side - start_side;
        end.lerp(start, (end_side / denominator).clamp(0.0, 1.0))
    }
}

fn orient_2d(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn polygon_area_with_error_scale(polygon: &[DVec2]) -> (f64, f64) {
    if polygon.len() < 3 {
        return (0.0, 0.0);
    }
    let origin = polygon[0];
    let mut signed_double_area = 0.0;
    let mut accumulated_double_area = 0.0;
    for edge in 1..polygon.len() - 1 {
        let contribution = orient_2d(origin, polygon[edge], polygon[edge + 1]);
        signed_double_area += contribution;
        accumulated_double_area += contribution.abs();
    }
    (signed_double_area * 0.5, accumulated_double_area * 0.5)
}

fn append_unique(points: &mut Vec<DVec3>, point: DVec3, tolerance: f64) {
    if points
        .iter()
        .all(|existing| existing.distance_squared(point) > tolerance * tolerance)
    {
        points.push(point);
    }
}

fn deduplicate_points(points: &mut Vec<DVec3>, tolerance: f64) {
    let mut unique = Vec::with_capacity(points.len());
    for point in std::mem::take(points) {
        append_unique(&mut unique, point, tolerance);
    }
    *points = unique;
}

fn deduplicate_polygon(polygon: &mut Vec<DVec3>, tolerance: f64) {
    if polygon.len() < 2 {
        return;
    }
    let mut unique = Vec::with_capacity(polygon.len());
    for point in std::mem::take(polygon) {
        if unique
            .last()
            .is_none_or(|previous: &DVec3| previous.distance(point) > tolerance)
        {
            unique.push(point);
        }
    }
    if unique.len() > 1 && unique[0].distance(*unique.last().unwrap()) <= tolerance {
        unique.pop();
    }
    *polygon = unique;
}

fn rotate_polygon_to_smallest(polygon: &mut [DVec3]) {
    let Some((smallest, _)) = polygon
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| lexicographic(**a, **b))
    else {
        return;
    };
    polygon.rotate_left(smallest);
}

fn order_segment(segment: &mut [DVec3; 2]) {
    if lexicographic(segment[0], segment[1]).is_gt() {
        segment.swap(0, 1);
    }
}

fn lexicographic(a: DVec3, b: DVec3) -> std::cmp::Ordering {
    a.x.total_cmp(&b.x)
        .then_with(|| a.y.total_cmp(&b.y))
        .then_with(|| a.z.total_cmp(&b.z))
}

fn closest_on_segment(point: DVec3, start: DVec3, end: DVec3) -> DVec3 {
    let edge = end - start;
    let denominator = edge.length_squared();
    if denominator == 0.0 {
        start
    } else {
        start + edge * (((point - start).dot(edge) / denominator).clamp(0.0, 1.0))
    }
}
