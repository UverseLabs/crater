//! Compact hierarchy for exact closest-triangle searches in `f64`.
//!
//! Distance maps and registration select, for a query point, the triangle
//! whose `f64` projection comes first in a total order (smallest computed
//! distance, then lowest triangle index). This hierarchy only decides which
//! triangles are projected: the projection itself and the order belong to
//! the caller, so the selected triangle is the one a scan over every
//! triangle would select, whatever the seed and the visiting order.
//!
//! Layout. The corners are stored once per triangle as the source `f32`
//! values (widening to `f64` is exact), in hierarchy order, so a leaf's
//! triangles are contiguous: 36 bytes per triangle instead of the 96-144
//! bytes of an `f64` record with centroid and bounds. Nodes are 64 bytes;
//! the two children of a node are adjacent. Each leaf also keeps its
//! triangles' boxes, lane by lane (192 bytes).
//!
//! Pruning. Every node is a box in its own frame: the first row is the
//! node's mean facet normal and the other two span its tangent plane (the
//! coordinate axes for nodes above [`FRAME_TRIANGLES`] triangles or without
//! a normal, which makes the box the axis-aligned one). On a curved surface
//! a small node's facets are nearly tangent, so its box is thin along the
//! normal and the distance to it is close to the distance to the facets:
//! points that see many facets at nearly the same distance (deep inside a
//! closed surface) visit and project far fewer of them than with
//! axis-aligned boxes. A leaf's triangles get their own boxes in the leaf's
//! frame before any of them is projected.
//!
//! Bounds. The first two rows are `f32` (exact in `f64`) of length about 1
//! with entries at most 1; the third is their `f64` cross product. A box's
//! offsets are the corners' `f64` offsets along each row, widened by 2^-22
//! of the corner's |x|₁ and rounded outward to `f32`; the widening is far
//! more than the rounding of those dot products and of a computed
//! projection (the axis-aligned boxes are widened by at least one `f32`
//! step instead). A query's offsets are reduced by 2^-50 |p|₁ (their
//! rounding is below 3·2^-53 |p|₁). The gaps g along the three rows give
//! |d|² ≥ Σ g² / σ² for the offset `d` from the point to any point of the
//! box, where σ² is the largest eigenvalue of the rows' Gram matrix; each
//! node keeps a `scale` of at most 1 / σ² (Gershgorin bound, rounded down).
//! Each squared bound is further scaled down by 2^-49 (relative error of
//! its few non-negative roundings is below 6·2^-53) and is 0 below 1e-280.
//! A subtree or triangle is skipped only when its bound exceeds the upper
//! bound of the current best projection, so no skipped triangle could come
//! first.

use crate::registration::median_split_node_capacity;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

/// Triangles per leaf.
const LEAF_SIZE: usize = 8;

/// Nodes with more triangles than this keep the axis-aligned frame (a
/// normal frame would be loose on curved surfaces, and it costs a pass over
/// the node's corners to build).
const FRAME_TRIANGLES: u32 = 1 << 16;

/// Deepest stack a search needs: the tree halves its triangle range at every
/// level, so a `u32` triangle count gives fewer than 33 levels.
const STACK_DEPTH: usize = 64;

/// 1 - 2^-49.
const LOWER_BOUND_FACTOR: f64 = 1.0 - 1.0 / 562_949_953_421_312.0;

/// 2^-50.
const DOT_ERROR: f64 = 1.0 / 1_125_899_906_842_624.0;

/// 2^-22.
const FRAME_MARGIN: f64 = 1.0 / 4_194_304.0;

const IDENTITY_NORMAL: [f32; 3] = [1.0, 0.0, 0.0];
const IDENTITY_TANGENT: [f32; 3] = [0.0, 1.0, 0.0];

#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
struct Node {
    /// First frame row.
    normal: [f32; 3],
    /// Leaf: first slot. Inner node: the left child (the right is `first + 1`).
    first: u32,
    /// Second frame row (the third is `normal × tangent` in `f64`).
    tangent: [f32; 3],
    /// Leaf: triangle count (at least 1). Inner node: 0.
    count: u32,
    /// The box: `low[k] <= row_k · x <= high[k]` for every corner `x`.
    low: [f32; 3],
    /// Leaf: its index in `leaf_boxes`.
    leaf: u32,
    high: [f32; 3],
    /// At most 1 / σ² of the frame (see the module documentation).
    scale: f32,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            normal: IDENTITY_NORMAL,
            first: 0,
            tangent: IDENTITY_TANGENT,
            count: 0,
            low: [f32::NEG_INFINITY; 3],
            leaf: 0,
            high: [f32::INFINITY; 3],
            scale: 0.0,
        }
    }
}

/// A projection candidate of an exact closest-triangle search.
pub(crate) trait ClosestCandidate: Copy {
    /// An upper bound of the true squared distance from the query point to
    /// this candidate's projected point.
    fn distance_squared_upper(&self) -> f64;
    /// Whether this candidate comes strictly before `other` in the caller's
    /// total order.
    fn precedes(&self, other: &Self) -> bool;
}

/// The triangles' boxes of one leaf in the leaf node's frame, coordinate by
/// coordinate across the leaf's slots (unused slots hold an empty box,
/// which is infinitely far).
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
struct LeafBoxes {
    min: [[f32; LEAF_SIZE]; 3],
    max: [[f32; LEAF_SIZE]; 3],
}

impl Default for LeafBoxes {
    fn default() -> Self {
        Self {
            min: [[f32::INFINITY; LEAF_SIZE]; 3],
            max: [[f32::NEG_INFINITY; LEAF_SIZE]; 3],
        }
    }
}

#[inline(always)]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The three rows of a node's frame in `f64`.
#[inline(always)]
fn frame_rows(normal: [f32; 3], tangent: [f32; 3]) -> [[f64; 3]; 3] {
    let normal = normal.map(f64::from);
    let tangent = tangent.map(f64::from);
    [normal, tangent, cross(normal, tangent)]
}

/// The first two frame rows for a normal sum: the unit normal and a unit
/// tangent, rounded to `f32`; `None` when the sum has no finite non-zero
/// length.
fn normal_frame(normal: [f64; 3]) -> Option<([f32; 3], [f32; 3])> {
    let length = dot(normal, normal).sqrt();
    if !(length.is_finite() && length > 0.0) {
        return None;
    }
    let n = normal.map(|value| value / length);
    // The coordinate axis least aligned with the normal.
    let pick = if n[0].abs() <= n[1].abs() && n[0].abs() <= n[2].abs() {
        [1.0, 0.0, 0.0]
    } else if n[1].abs() <= n[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = cross(n, pick);
    let u_length = dot(u, u).sqrt();
    if !(u_length.is_finite() && u_length > 0.0) {
        return None;
    }
    let normal = n.map(|value| value as f32);
    let tangent = u.map(|value| (value / u_length) as f32);
    normal
        .iter()
        .chain(&tangent)
        .all(|value| value.is_finite() && value.abs() <= 1.0)
        .then_some((normal, tangent))
}

/// At most 1 / σ² for the largest eigenvalue σ² of the rows' Gram matrix
/// (Gershgorin: σ² is at most the largest absolute row sum; the sums round
/// by far less than the 2^-20 reduction).
fn frame_scale(rows: &[[f64; 3]; 3]) -> f32 {
    let mut largest = 0.0_f64;
    for first in rows {
        let mut sum = 0.0;
        for second in rows {
            sum += dot(*first, *second).abs();
        }
        largest = largest.max(sum);
    }
    let inverse = (1.0 - 1.0 / 1_048_576.0) / largest;
    let scale = inverse as f32;
    let scale = if f64::from(scale) > inverse { scale.next_down() } else { scale };
    if scale.is_finite() && scale > 0.0 { scale } else { 0.0 }
}

/// The box of `corners` along `rows`: offsets widened by 2^-22 of the
/// largest |corner|₁ and rounded outward to `f32`.
fn frame_box<'a>(
    rows: &[[f64; 3]; 3],
    corners: impl Iterator<Item = &'a [[f32; 3]; 3]>,
) -> ([f32; 3], [f32; 3]) {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    let mut magnitude = 0.0_f64;
    for triangle in corners {
        for corner in triangle {
            let x = corner.map(f64::from);
            for axis in 0..3 {
                let offset = dot(rows[axis], x);
                low[axis] = low[axis].min(offset);
                high[axis] = high[axis].max(offset);
            }
            magnitude = magnitude.max(x[0].abs() + x[1].abs() + x[2].abs());
        }
    }
    let margin = magnitude * FRAME_MARGIN;
    let down = |value: f64| {
        let rounded = value as f32;
        if f64::from(rounded) > value { rounded.next_down() } else { rounded }
    };
    let up = |value: f64| {
        let rounded = value as f32;
        if f64::from(rounded) < value { rounded.next_up() } else { rounded }
    };
    (low.map(|value| down(value - margin)), high.map(|value| up(value + margin)))
}

/// Exact closest-triangle hierarchy (see the module documentation).
#[derive(Clone, Debug, Default)]
pub(crate) struct ExactTriangleTree {
    nodes: Vec<Node>,
    /// Per leaf: its triangles' boxes.
    leaf_boxes: Vec<LeafBoxes>,
    /// Per slot (hierarchy order): the triangle's corners.
    corners: Vec<[[f32; 3]; 3]>,
    /// Per slot: the source triangle index.
    ids: Vec<u32>,
}

/// An allocation of the hierarchy failed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TreeAllocationError {
    pub(crate) buffer: &'static str,
    pub(crate) bytes: u64,
}

fn try_vec<T>(len: usize, buffer: &'static str) -> Result<Vec<T>, TreeAllocationError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| TreeAllocationError {
        buffer,
        bytes: (len as u64).saturating_mul(std::mem::size_of::<T>() as u64),
    })?;
    Ok(values)
}

impl ExactTriangleTree {
    /// Upper bound of the bytes [`Self::new`] keeps for `triangles` triangles.
    pub(crate) fn byte_size_upper_bound(triangles: u64) -> Option<u64> {
        let nodes =
            median_split_node_capacity(usize::try_from(triangles).ok()?, LEAF_SIZE)? as u64;
        let per_triangle =
            (std::mem::size_of::<[[f32; 3]; 3]>() + std::mem::size_of::<u32>()) as u64;
        // Fewer leaves than nodes.
        let per_node = (std::mem::size_of::<Node>() + std::mem::size_of::<LeafBoxes>()) as u64;
        triangles
            .checked_mul(per_triangle)?
            .checked_add(nodes.checked_mul(per_node)?)
    }

    /// Builds the hierarchy over every triangle (indices must be valid and
    /// the count must fit `u32`). Triangles are split at the median centroid
    /// along the widest centroid axis, ties by index, so the build is
    /// deterministic.
    pub(crate) fn new(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
    ) -> Result<Self, TreeAllocationError> {
        let count = triangles.len();
        let mut ids: Vec<u32> = try_vec(count, "exact tree triangle order")?;
        ids.extend(0..count as u32);
        let mut centroids: Vec<[f64; 3]> = try_vec(count, "exact tree centroids")?;
        centroids.extend(triangles.iter().map(|triangle| {
            let [a, b, c] = triangle.map(|vertex| vertices[vertex as usize].map(f64::from));
            std::array::from_fn(|axis| (a[axis] + b[axis] + c[axis]) / 3.0)
        }));
        let node_capacity =
            median_split_node_capacity(count, LEAF_SIZE).ok_or(TreeAllocationError {
                buffer: "exact tree nodes",
                bytes: u64::MAX,
            })?;
        let mut nodes: Vec<Node> = try_vec(node_capacity, "exact tree nodes")?;
        let mut spans: Vec<(u32, u32)> = try_vec(node_capacity, "exact tree node spans")?;
        let mut leaves = 0_u32;
        if count != 0 {
            nodes.push(Node::default());
            spans.push((0, count as u32));
            build(&mut ids, &centroids, 0, 0, &mut nodes, &mut spans, &mut leaves, vertices, triangles);
        }
        debug_assert_eq!(nodes.len(), node_capacity);
        drop(centroids);
        let mut corners: Vec<[[f32; 3]; 3]> = try_vec(count, "exact tree corners")?;
        corners.extend(
            ids.iter()
                .map(|&id| triangles[id as usize].map(|vertex| vertices[vertex as usize])),
        );
        // Area-weighted normal sums, children before parents (children
        // always have larger indices than their parent).
        let mut normals: Vec<[f64; 3]> = try_vec(nodes.len(), "exact tree node normals")?;
        normals.resize(nodes.len(), [0.0; 3]);
        for index in (0..nodes.len()).rev() {
            let node = nodes[index];
            normals[index] = if node.count != 0 {
                let (first, len) = spans[index];
                let mut sum = [0.0_f64; 3];
                for corners in &corners[first as usize..(first + len) as usize] {
                    let [a, b, c] = corners.map(|corner| corner.map(f64::from));
                    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let n = cross(u, v);
                    for axis in 0..3 {
                        sum[axis] += n[axis];
                    }
                }
                sum
            } else {
                let left = normals[node.first as usize];
                let right = normals[node.first as usize + 1];
                std::array::from_fn(|axis| left[axis] + right[axis])
            };
        }
        // Frames: the normal frame for nodes up to FRAME_TRIANGLES, else
        // (and without a normal) the axis-aligned box from the build.
        let frame = |node: &mut Node, &(first, len): &(u32, u32), normal: &[f64; 3]| {
            if len <= FRAME_TRIANGLES
                && let Some((normal, tangent)) = normal_frame(*normal)
            {
                let rows = frame_rows(normal, tangent);
                let (low, high) =
                    frame_box(&rows, corners[first as usize..(first + len) as usize].iter());
                node.normal = normal;
                node.tangent = tangent;
                node.low = low;
                node.high = high;
            }
            node.scale = frame_scale(&frame_rows(node.normal, node.tangent));
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        nodes
            .par_iter_mut()
            .zip(spans.par_iter())
            .zip(normals.par_iter())
            .with_min_len(64)
            .for_each(|((node, span), normal)| frame(node, span, normal));
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        for ((node, span), normal) in nodes.iter_mut().zip(&spans).zip(&normals) {
            frame(node, span, normal);
        }
        drop(normals);
        drop(spans);
        let mut leaf_boxes: Vec<LeafBoxes> = try_vec(leaves as usize, "exact tree leaf boxes")?;
        leaf_boxes.resize(leaves as usize, LeafBoxes::default());
        for node in nodes.iter().filter(|node| node.count != 0) {
            let boxes = &mut leaf_boxes[node.leaf as usize];
            let rows = frame_rows(node.normal, node.tangent);
            let first = node.first as usize;
            for (lane, triangle) in corners[first..first + node.count as usize].iter().enumerate() {
                let (low, high) = frame_box(&rows, std::iter::once(triangle));
                for axis in 0..3 {
                    boxes.min[axis][lane] = low[axis];
                    boxes.max[axis][lane] = high[axis];
                }
            }
        }
        Ok(Self { nodes, leaf_boxes, corners, ids })
    }

    /// Heap bytes held by the hierarchy.
    pub(crate) fn byte_size(&self) -> u64 {
        (self.nodes.capacity() * std::mem::size_of::<Node>()
            + self.leaf_boxes.capacity() * std::mem::size_of::<LeafBoxes>()
            + self.corners.capacity() * std::mem::size_of::<[[f32; 3]; 3]>()
            + self.ids.capacity() * std::mem::size_of::<u32>()) as u64
    }

    /// Number of triangles.
    pub(crate) fn triangle_count(&self) -> usize {
        self.ids.len()
    }

    /// The corners of the triangle at `slot` (a slot a search returned).
    pub(crate) fn slot_corners(&self, slot: u32) -> [[f64; 3]; 3] {
        self.corners[slot as usize].map(|corner| corner.map(f64::from))
    }

    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        self.ids.len()
    }

    /// The candidate that comes first among every triangle's projection,
    /// and its slot (a seed for a nearby query). `seed` (a slot from an
    /// earlier search, or `u32::MAX`) only seeds the search and never
    /// changes its result. `project(id, corners)` projects `point` onto
    /// triangle `id`; with `triangle_bounds`, a triangle whose own box is
    /// certainly farther than the best upper bound is not projected.
    /// Returns `None` only for an empty hierarchy.
    ///
    /// On x86 with AVX2 the same search is compiled for AVX2 (wider
    /// registers for the bounds; Rust never fuses or reorders floating-point
    /// operations, so every value is the same).
    #[inline]
    pub(crate) fn closest<C: ClosestCandidate>(
        &self,
        point: [f64; 3],
        seed: u32,
        triangle_bounds: bool,
        project: impl FnMut(u32, [[f64; 3]; 3]) -> C,
    ) -> Option<(C, u32)> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked.
            return unsafe { self.closest_avx2(point, seed, triangle_bounds, project) };
        }
        self.closest_search(point, seed, triangle_bounds, project)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn closest_avx2<C: ClosestCandidate>(
        &self,
        point: [f64; 3],
        seed: u32,
        triangle_bounds: bool,
        project: impl FnMut(u32, [[f64; 3]; 3]) -> C,
    ) -> Option<(C, u32)> {
        self.closest_search(point, seed, triangle_bounds, project)
    }

    #[inline(always)]
    fn closest_search<C: ClosestCandidate>(
        &self,
        point: [f64; 3],
        seed: u32,
        triangle_bounds: bool,
        mut project: impl FnMut(u32, [[f64; 3]; 3]) -> C,
    ) -> Option<(C, u32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let widen = |slot: usize| self.corners[slot].map(|corner| corner.map(f64::from));
        let mut best: Option<(C, u32)> = None;
        let mut best_upper = f64::INFINITY;
        if (seed as usize) < self.ids.len() {
            let candidate = project(self.ids[seed as usize], widen(seed as usize));
            best_upper = candidate.distance_squared_upper();
            best = Some((candidate, seed));
        }
        let point_error = (point[0].abs() + point[1].abs() + point[2].abs()) * DOT_ERROR;
        let mut stack = [(0_u32, 0.0_f64); STACK_DEPTH];
        let mut depth = 1;
        stack[0] = (0, node_lower_bound(point, point_error, &self.nodes[0]));
        while depth != 0 {
            depth -= 1;
            let (index, lower) = stack[depth];
            if lower > best_upper {
                continue;
            }
            let node = &self.nodes[index as usize];
            if node.count != 0 {
                let first = node.first as usize;
                let lowers = if triangle_bounds {
                    leaf_lower_bounds(
                        point,
                        point_error,
                        node,
                        &self.leaf_boxes[node.leaf as usize],
                    )
                } else {
                    [0.0; LEAF_SIZE]
                };
                for (lane, &lower) in lowers.iter().enumerate().take(node.count as usize) {
                    let slot = first + lane;
                    if slot as u32 == seed {
                        continue;
                    }
                    if lower > best_upper {
                        continue;
                    }
                    let candidate = project(self.ids[slot], widen(slot));
                    if best.as_ref().is_none_or(|(current, _)| candidate.precedes(current)) {
                        best_upper = candidate.distance_squared_upper();
                        best = Some((candidate, slot as u32));
                    }
                }
                continue;
            }
            let left = node.first;
            let right = left + 1;
            let left_lower = node_lower_bound(point, point_error, &self.nodes[left as usize]);
            let right_lower = node_lower_bound(point, point_error, &self.nodes[right as usize]);
            // The nearer child is popped first.
            let (near, near_lower, far, far_lower) = if left_lower <= right_lower {
                (left, left_lower, right, right_lower)
            } else {
                (right, right_lower, left, left_lower)
            };
            if far_lower <= best_upper {
                stack[depth] = (far, far_lower);
                depth += 1;
            }
            if near_lower <= best_upper {
                stack[depth] = (near, near_lower);
                depth += 1;
            }
        }
        best
    }
}

#[allow(clippy::too_many_arguments)]
fn build(
    ids: &mut [u32],
    centroids: &[[f64; 3]],
    first_slot: u32,
    node_index: usize,
    nodes: &mut Vec<Node>,
    spans: &mut Vec<(u32, u32)>,
    leaves: &mut u32,
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
) {
    if ids.len() <= LEAF_SIZE {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for &id in ids.iter() {
            for &vertex in &triangles[id as usize] {
                let position = vertices[vertex as usize];
                for axis in 0..3 {
                    min[axis] = min[axis].min(position[axis]);
                    max[axis] = max[axis].max(position[axis]);
                }
            }
        }
        nodes[node_index] = Node {
            first: first_slot,
            count: ids.len() as u32,
            low: min.map(f32::next_down),
            leaf: *leaves,
            high: max.map(f32::next_up),
            ..Node::default()
        };
        *leaves += 1;
        return;
    }
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for &id in ids.iter() {
        let centroid = centroids[id as usize];
        for axis in 0..3 {
            low[axis] = low[axis].min(centroid[axis]);
            high[axis] = high[axis].max(centroid[axis]);
        }
    }
    let extent: [f64; 3] = std::array::from_fn(|axis| high[axis] - low[axis]);
    let axis = if extent[1] > extent[0] && extent[1] >= extent[2] {
        1
    } else if extent[2] > extent[0] && extent[2] > extent[1] {
        2
    } else {
        0
    };
    let middle = ids.len() / 2;
    ids.select_nth_unstable_by(middle, |&left, &right| {
        centroids[left as usize][axis]
            .total_cmp(&centroids[right as usize][axis])
            .then_with(|| left.cmp(&right))
    });
    let left = nodes.len();
    let right_slot = first_slot + middle as u32;
    nodes.push(Node::default());
    nodes.push(Node::default());
    spans.push((first_slot, middle as u32));
    spans.push((right_slot, (ids.len() - middle) as u32));
    let (left_ids, right_ids) = ids.split_at_mut(middle);
    build(left_ids, centroids, first_slot, left, nodes, spans, leaves, vertices, triangles);
    build(right_ids, centroids, right_slot, left + 1, nodes, spans, leaves, vertices, triangles);
    // The children's axis-aligned boxes (their frames are set later).
    let (a, b) = (nodes[left], nodes[left + 1]);
    nodes[node_index] = Node {
        first: left as u32,
        count: 0,
        low: std::array::from_fn(|axis| a.low[axis].min(b.low[axis])),
        high: std::array::from_fn(|axis| a.high[axis].max(b.high[axis])),
        ..Node::default()
    };
}

/// The point's offsets along a node's frame rows.
#[inline(always)]
fn frame_offsets(point: [f64; 3], node: &Node) -> [f64; 3] {
    frame_rows(node.normal, node.tangent).map(|row| dot(row, point))
}

/// A lower bound of the squared distance from `point` to the node's box
/// (see the module documentation).
#[inline(always)]
fn node_lower_bound(point: [f64; 3], point_error: f64, node: &Node) -> f64 {
    let offsets = frame_offsets(point, node);
    let mut sum = 0.0_f64;
    for axis in 0..3 {
        let below = f64::from(node.low[axis]) - offsets[axis];
        let above = offsets[axis] - f64::from(node.high[axis]);
        let delta = (below.max(above) - point_error).max(0.0);
        sum += delta * delta;
    }
    if sum < 1.0e-280 { 0.0 } else { sum * (f64::from(node.scale) * LOWER_BOUND_FACTOR) }
}

/// Per slot of a leaf: a lower bound of the squared distance from `point`
/// to the triangle (its box in the leaf's frame; infinite for an unused
/// slot).
#[inline(always)]
fn leaf_lower_bounds(
    point: [f64; 3],
    point_error: f64,
    node: &Node,
    boxes: &LeafBoxes,
) -> [f64; LEAF_SIZE] {
    let offsets = frame_offsets(point, node);
    let mut sum = [0.0_f64; LEAF_SIZE];
    for axis in 0..3 {
        for lane in 0..LEAF_SIZE {
            let below = f64::from(boxes.min[axis][lane]) - offsets[axis];
            let above = offsets[axis] - f64::from(boxes.max[axis][lane]);
            let delta = (below.max(above) - point_error).max(0.0);
            sum[lane] += delta * delta;
        }
    }
    let scale = f64::from(node.scale) * LOWER_BOUND_FACTOR;
    sum.map(|sum| if sum < 1.0e-280 { 0.0 } else { sum * scale })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Candidate {
        id: u32,
        distance_squared: f64,
        upper: f64,
    }

    impl ClosestCandidate for Candidate {
        fn distance_squared_upper(&self) -> f64 {
            self.upper
        }
        fn precedes(&self, other: &Self) -> bool {
            self.distance_squared < other.distance_squared
                || (self.distance_squared == other.distance_squared && self.id < other.id)
        }
    }

    fn project(point: [f64; 3], id: u32, corners: [[f64; 3]; 3]) -> Candidate {
        // Nearest corner: an exact, simple projection for the search tests.
        let distance_squared = corners
            .iter()
            .map(|corner| (0..3).map(|axis| (corner[axis] - point[axis]).powi(2)).sum::<f64>())
            .fold(f64::INFINITY, f64::min);
        Candidate { id, distance_squared, upper: distance_squared * (1.0 + 1.0e-12) }
    }

    fn scan(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        point: [f64; 3],
    ) -> Candidate {
        triangles
            .iter()
            .enumerate()
            .map(|(id, triangle)| {
                project(point, id as u32, triangle.map(|v| vertices[v as usize].map(f64::from)))
            })
            .reduce(|best, candidate| if candidate.precedes(&best) { candidate } else { best })
            .unwrap()
    }

    fn random() -> impl FnMut() -> f64 {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn search_matches_a_scan_for_every_seed() {
        let mut next = random();
        let vertices: Vec<[f32; 3]> =
            (0..300).map(|_| [next() as f32, next() as f32, (next() * 0.1) as f32]).collect();
        let mut triangles: Vec<[u32; 3]> = (0..250)
            .map(|index| [index, (index * 7 + 3) % 300, (index * 13 + 5) % 300])
            .collect();
        // Exact duplicates exercise the index tie break.
        triangles.extend_from_slice(&triangles[..20].to_vec());
        let tree = ExactTriangleTree::new(&vertices, &triangles).unwrap();
        for _ in 0..200 {
            let point = [next() * 1.4 - 0.2, next() * 1.4 - 0.2, next() - 0.5];
            let expected = scan(&vertices, &triangles, point);
            for seed in [u32::MAX, 0, 17, (tree.slot_count() - 1) as u32] {
                for bounds in [false, true] {
                    let (found, slot) = tree
                        .closest(point, seed, bounds, |id, corners| project(point, id, corners))
                        .unwrap();
                    assert_eq!(found, expected);
                    assert_eq!(tree.ids[slot as usize], expected.id);
                }
            }
        }
    }

    #[test]
    fn frames_hold_on_a_fine_sphere_from_inside_and_outside() {
        // A finely tessellated sphere: small nodes get thin boxes, and the
        // points inside see every facet at nearly the same distance.
        let (segments, rings) = (48_u32, 24_u32);
        let mut vertices = Vec::new();
        for ring in 0..=rings {
            let theta = std::f64::consts::PI * f64::from(ring) / f64::from(rings);
            for segment in 0..segments {
                let phi = std::f64::consts::TAU * f64::from(segment) / f64::from(segments);
                vertices.push([
                    (theta.sin() * phi.cos()) as f32,
                    (theta.sin() * phi.sin()) as f32,
                    theta.cos() as f32,
                ]);
            }
        }
        let mut triangles = Vec::new();
        for ring in 0..rings {
            for segment in 0..segments {
                let a = ring * segments + segment;
                let b = ring * segments + (segment + 1) % segments;
                let (c, d) = (a + segments, b + segments);
                triangles.push([a, c, b]);
                triangles.push([b, c, d]);
            }
        }
        let tree = ExactTriangleTree::new(&vertices, &triangles).unwrap();
        assert!(tree.nodes.iter().any(|node| node.normal != IDENTITY_NORMAL));
        let mut next = random();
        let mut seed = u32::MAX;
        for index in 0..400 {
            let radius = if index % 2 == 0 { next() * 0.95 } else { 1.0 + next() };
            let direction = [next() - 0.5, next() - 0.5, next() - 0.5];
            let length = direction.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-9);
            let point = direction.map(|v| v / length * radius);
            let expected = scan(&vertices, &triangles, point);
            let (found, slot) = tree
                .closest(point, seed, true, |id, corners| project(point, id, corners))
                .unwrap();
            assert_eq!(found, expected);
            seed = slot;
        }
    }
}
