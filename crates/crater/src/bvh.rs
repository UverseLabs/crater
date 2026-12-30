#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use std::cell::RefCell;
use std::cmp::Ordering;

use glam::{DVec3, Vec3};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

use crate::{Bounds, Mesh};

#[cfg(test)]
#[path = "bvh_borrowed_tests.rs"]
mod borrowed_tests;

#[cfg(all(test, any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
#[path = "bvh_linear_emitter_tests.rs"]
mod linear_emitter_tests;

// Construction needs indexed positions, not owned channels or a mesh identity.
// Static dispatch keeps immutable Mesh builders and mutable rebuilds on the
// same algorithms without introducing a per-triangle trait-object call.
trait BuildGeometry: Sync {
    fn vertices(&self) -> &[[f32; 3]];
    fn triangles(&self) -> &[[u32; 3]];

    fn triangle_count(&self) -> usize {
        self.triangles().len()
    }

    fn triangle_vertices(&self, index: u32) -> [Vec3; 3] {
        let [a, b, c] = self.triangles()[index as usize];
        let vertices = self.vertices();
        [
            Vec3::from(vertices[a as usize]),
            Vec3::from(vertices[b as usize]),
            Vec3::from(vertices[c as usize]),
        ]
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn bounds(&self) -> Bounds;
}

impl BuildGeometry for Mesh {
    fn vertices(&self) -> &[[f32; 3]] {
        Mesh::vertices(self)
    }

    fn triangles(&self) -> &[[u32; 3]] {
        Mesh::triangles(self)
    }

    fn triangle_count(&self) -> usize {
        Mesh::triangle_count(self)
    }

    fn triangle_vertices(&self, index: u32) -> [Vec3; 3] {
        Mesh::triangle_vertices(self, index)
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn bounds(&self) -> Bounds {
        Mesh::bounds(self)
    }
}

struct DeformedGeometry<'a> {
    source: &'a Mesh,
    positions: &'a [[f32; 3]],
}

impl BuildGeometry for DeformedGeometry<'_> {
    fn vertices(&self) -> &[[f32; 3]] {
        self.positions
    }

    fn triangles(&self) -> &[[u32; 3]] {
        self.source.triangles()
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn bounds(&self) -> Bounds {
        // Match Mesh::bounds, including isolated vertices and source-order
        // folding. The original source's cached bounds can now be stale.
        if self.positions.is_empty() {
            return Bounds::new(Vec3::ZERO, Vec3::ZERO);
        }
        let mut bounds = Bounds::empty();
        for vertex in self.positions {
            bounds.include_point(Vec3::from(*vertex));
        }
        bounds
    }
}

pub(crate) const LEAF_BIT: u32 = 1 << 31;
pub(crate) const LEAF_SIZE: usize = 8;
const SMALL_QUERY_LEAF_SIZE: usize = 1;
const SERIAL_QUERY_LEAF_SIZE: usize = 3;
const SMALL_QUERY_LEAF_THRESHOLD: usize = 4_096;
const SMALL_RAY_DVEC_CACHE_THRESHOLD: usize = 4_096;
const QUERY_LEAF_SIZE: usize = 4;
const GIANT_QUERY_LEAF_SIZE: usize = 6;
const GIANT_QUERY_LEAF_THRESHOLD: usize = 1_000_000;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_QUERY_BUILD_THRESHOLD: usize = 131_072;
// Keep the hot closest-point triangle soup contiguous while bounding the
// duplicate prepared geometry. This includes the 2.65M-triangle Giant fixture
// (about 91 MiB) without allowing unbounded growth on larger scenes.
const CLOSEST_PACKED_TRIANGLE_BYTES_BUDGET: usize = 96 * 1024 * 1024;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
// Avoid tiny tasks while allowing one useful subtree per available worker.
const PARALLEL_QUERY_RECURSION_THRESHOLD: usize = 32_768;
const CLOSEST_ORDERED_INDEX_THRESHOLD: usize = 1_000_000;
const MORTON_PREFIX_SPLIT_THRESHOLD: usize = 1_000_000;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const MORTON_EXPANDED: [u32; 1 << 10] = morton_expanded_table();

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
thread_local! {
    // These retain capacity only. Every serial build repopulates and sorts all
    // triangle records; the buffers are bounded by the parallel crossover.
    static MORTON_RADIX_SCRATCH: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static MORTON_ORDER_SCRATCH: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static MORTON_LEAF_BOUNDS_SCRATCH: RefCell<Vec<Bounds>> = const { RefCell::new(Vec::new()) };
}

fn closest_packed_triangle_budget_allows(triangle_count: usize) -> bool {
    triangle_count.saturating_mul(size_of::<[Vec3; 3]>()) <= CLOSEST_PACKED_TRIANGLE_BYTES_BUDGET
}

/// The exact 32-byte representation consumed by both Rust and WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-core", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub(crate) struct PackedBvhNode {
    pub min: [f32; 3],
    pub left_or_first: u32,
    pub max: [f32; 3],
    pub right_or_count: u32,
}

impl PackedBvhNode {
    fn leaf(bounds: Bounds, first: u32, count: u32) -> Self {
        Self {
            min: bounds.min.to_array(),
            left_or_first: first,
            max: bounds.max.to_array(),
            right_or_count: LEAF_BIT | count,
        }
    }

    fn internal(bounds: Bounds, left: u32, right: u32) -> Self {
        Self {
            min: bounds.min.to_array(),
            left_or_first: left,
            max: bounds.max.to_array(),
            right_or_count: right,
        }
    }

    pub fn is_leaf(self) -> bool {
        self.right_or_count & LEAF_BIT != 0
    }

    pub fn count(self) -> u32 {
        self.right_or_count & !LEAF_BIT
    }

    pub(crate) fn bounds(self) -> Bounds {
        Bounds::new(Vec3::from(self.min), Vec3::from(self.max))
    }
}

#[derive(Clone, Copy)]
struct Primitive {
    triangle: u32,
    bounds: Bounds,
    centroid: Vec3,
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
#[derive(Clone, Copy)]
struct QueryPrimitive {
    triangle: u32,
    centroid: Vec3,
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn median_node_count<const LEAF_TRIANGLES: usize>(triangle_count: usize) -> usize {
    if triangle_count <= LEAF_TRIANGLES {
        return 1;
    }

    // At the last complete split depth, balanced subranges differ in length
    // by at most one. Only ranges larger than the leaf capacity split once
    // more, so the exact leaf and node counts follow directly without an
    // O(triangle_count) lookup table.
    let required_leaves = triangle_count.saturating_add(LEAF_TRIANGLES - 1) / LEAF_TRIANGLES;
    let base_leaves = 1_usize << (usize::BITS - 1 - required_leaves.leading_zeros());
    let base_size = triangle_count / base_leaves;
    let remainder = triangle_count % base_leaves;
    let extra_leaves = if base_size > LEAF_TRIANGLES {
        base_leaves
    } else if base_size == LEAF_TRIANGLES {
        remainder
    } else {
        0
    };
    base_leaves
        .saturating_add(extra_leaves)
        .saturating_mul(2)
        .saturating_sub(1)
}

const fn query_leaf_size(triangle_count: usize) -> usize {
    if triangle_count >= GIANT_QUERY_LEAF_THRESHOLD {
        GIANT_QUERY_LEAF_SIZE
    } else {
        QUERY_LEAF_SIZE
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn query_parallel_grain(triangle_count: usize, workers: usize) -> usize {
    if workers <= 1 {
        // Preserve the established single-worker task graph. Disabling joins
        // did not produce a repeatable benefit in the one-worker tail screen.
        return 262_144;
    }
    // The split is median-balanced. Round above the target subtree size so a
    // power-of-two-sized subtree does not fork again merely on equality. This
    // retains coarse tasks on Giant instead of applying Huge's grain globally.
    (triangle_count / workers)
        .saturating_add(1)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
        .max(PARALLEL_QUERY_RECURSION_THRESHOLD)
}

#[derive(Debug)]
pub(crate) struct Bvh {
    pub nodes: Vec<PackedBvhNode>,
    pub triangle_order: Vec<u32>,
    pub max_depth: u32,
    closest_degenerate_words: Vec<u64>,
    closest_has_degenerate: bool,
    closest_triangle_vertices: Vec<[Vec3; 3]>,
    ray_triangle_vertices_f64: Vec<[DVec3; 3]>,
    closest_vertex_indices: Vec<[u32; 3]>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DistanceSample {
    pub distance: f32,
    pub oriented_sign: f32,
}

impl Bvh {
    pub fn build(mesh: &Mesh) -> Self {
        Self::build_with_median_partition(mesh, true)
    }

    pub(crate) fn build_with_median_partition(mesh: &Mesh, enabled: bool) -> Self {
        Self::build_with_options(mesh, enabled)
    }

    pub(crate) fn build_for_fast_queries(mesh: &Mesh) -> Self {
        Self::build_fast_query_layout(mesh)
    }

    fn build_fast_query_layout(mesh: &impl BuildGeometry) -> Self {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if mesh.triangle_count() > 0 {
            return Self::build_linear(mesh);
        }
        Self::build_with_options(mesh, true)
    }

    fn build_with_options(
        mesh: &impl BuildGeometry,
        median_partition: bool,
    ) -> Self {
        if median_partition {
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            if mesh.triangle_count() >= 4_096 {
                return Self::build_linear(mesh);
            }
            Self::build_impl_with_options::<true, LEAF_SIZE>(mesh)
        } else {
            Self::build_impl_with_options::<false, LEAF_SIZE>(mesh)
        }
    }

    pub(crate) fn build_for_queries(mesh: &Mesh) -> Self {
        Self::build_query_layout(mesh, true, false)
    }

    pub(crate) fn build_for_ray_queries(mesh: &Mesh) -> Self {
        Self::build_query_layout(mesh, true, true)
    }

    /// The same trace-optimized layout without immutable triangle-query caches.
    pub(crate) fn build_for_refit_queries(mesh: &Mesh) -> Self {
        Self::build_query_layout(mesh, false, false)
    }

    /// Internal rebuild inputs have already passed update validation. Topology
    /// and channels remain those of the validated immutable source mesh.
    pub(crate) fn build_for_refit_queries_from_positions(
        source: &Mesh,
        positions: &[[f32; 3]],
    ) -> Self {
        debug_assert_eq!(source.vertex_count(), positions.len());
        Self::build_query_geometry(&DeformedGeometry { source, positions })
    }

    pub(crate) fn build_for_fast_queries_from_positions(
        source: &Mesh,
        positions: &[[f32; 3]],
    ) -> Self {
        debug_assert_eq!(source.vertex_count(), positions.len());
        Self::build_fast_query_layout(&DeformedGeometry { source, positions })
    }

    fn build_query_layout(
        mesh: &Mesh,
        cache_query_data: bool,
        cache_ray_vertices_f64: bool,
    ) -> Self {
        let mut bvh = Self::build_query_geometry(mesh);
        if cache_query_data {
            bvh.cache_closest_degeneracy(mesh);
        }
        if cache_ray_vertices_f64 && mesh.triangle_count() <= SMALL_RAY_DVEC_CACHE_THRESHOLD {
            bvh.ray_triangle_vertices_f64 = bvh
                .triangle_order
                .iter()
                .map(|&triangle| mesh.triangle_vertices(triangle).map(Vec3::as_dvec3))
                .collect();
        }
        bvh
    }

    fn build_query_geometry(mesh: &impl BuildGeometry) -> Self {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if mesh.triangle_count() >= PARALLEL_QUERY_BUILD_THRESHOLD {
            return Self::build_queries_parallel(mesh);
        }
        if mesh.triangle_count() <= SMALL_QUERY_LEAF_THRESHOLD {
            Self::build_impl_with_options::<true, SMALL_QUERY_LEAF_SIZE>(mesh)
        } else {
            Self::build_impl_with_options::<true, SERIAL_QUERY_LEAF_SIZE>(mesh)
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn build_queries_parallel(mesh: &impl BuildGeometry) -> Self {
        if query_leaf_size(mesh.triangle_count()) == GIANT_QUERY_LEAF_SIZE {
            Self::build_queries_parallel_with_leaf::<GIANT_QUERY_LEAF_SIZE>(mesh)
        } else {
            Self::build_queries_parallel_with_leaf::<QUERY_LEAF_SIZE>(mesh)
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn build_queries_parallel_with_leaf<const LEAF_TRIANGLES: usize>(
        mesh: &impl BuildGeometry,
    ) -> Self {
        if mesh.triangle_count() == 0 {
            return Self::build_impl_with_options::<true, LEAF_TRIANGLES>(mesh);
        }
        let (mut primitives, triangle_bounds): (Vec<QueryPrimitive>, Vec<Bounds>) =
            (0..mesh.triangle_count() as u32)
                .into_par_iter()
                .map(|triangle| {
                    let [a, b, c] = mesh.triangle_vertices(triangle);
                    let mut bounds = Bounds::empty();
                    bounds.include_point(a);
                    bounds.include_point(b);
                    bounds.include_point(c);
                    (
                        QueryPrimitive {
                            triangle,
                            centroid: (a + b + c) / 3.0,
                        },
                        bounds,
                    )
                })
                .unzip();
        let mut nodes = vec![
            PackedBvhNode::default();
            median_node_count::<LEAF_TRIANGLES>(mesh.triangle_count())
        ];
        let mut triangle_order = vec![0_u32; mesh.triangle_count()];
        let parallel_grain =
            query_parallel_grain(mesh.triangle_count(), rayon::current_num_threads());
        let max_depth = Self::build_query_ranges::<LEAF_TRIANGLES>(
            &mut primitives,
            &mut nodes,
            &mut triangle_order,
            &triangle_bounds,
            parallel_grain,
            0,
            0,
            0,
        );
        Self {
            nodes,
            triangle_order,
            max_depth,
            closest_degenerate_words: Vec::new(),
            closest_has_degenerate: false,
            closest_triangle_vertices: Vec::new(),
            ray_triangle_vertices_f64: Vec::new(),
            closest_vertex_indices: Vec::new(),
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[allow(clippy::too_many_arguments)]
    fn build_query_ranges<const LEAF_TRIANGLES: usize>(
        primitives: &mut [QueryPrimitive],
        nodes: &mut [PackedBvhNode],
        triangle_order: &mut [u32],
        triangle_bounds: &[Bounds],
        parallel_grain: usize,
        node_base: u32,
        triangle_base: u32,
        depth: u32,
    ) -> u32 {
        debug_assert_eq!(
            nodes.len(),
            median_node_count::<LEAF_TRIANGLES>(primitives.len())
        );
        debug_assert_eq!(triangle_order.len(), primitives.len());
        let parallel = primitives.len() >= parallel_grain;
        if primitives.len() <= LEAF_TRIANGLES {
            let bounds = primitives
                .iter()
                .fold(Bounds::empty(), |bounds, primitive| {
                    bounds.union(triangle_bounds[primitive.triangle as usize])
                });
            triangle_order
                .iter_mut()
                .zip(primitives.iter())
                .for_each(|(output, primitive)| *output = primitive.triangle);
            nodes[0] = PackedBvhNode::leaf(
                bounds,
                triangle_base,
                u32::try_from(primitives.len()).unwrap_or(u32::MAX),
            );
            return depth;
        }

        let centroid_bounds = primitives
            .iter()
            .fold(Bounds::empty(), |mut bounds, primitive| {
                bounds.include_point(primitive.centroid);
                bounds
            });
        let extent = centroid_bounds.extent();
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let split = primitives.len() / 2;
        primitives.select_nth_unstable_by(split, |left, right| {
            left.centroid[axis]
                .partial_cmp(&right.centroid[axis])
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.triangle.cmp(&right.triangle))
        });
        let left_node_count = median_node_count::<LEAF_TRIANGLES>(split);
        let right_node_base = node_base
            .saturating_add(1)
            .saturating_add(left_node_count as u32);
        let (left_primitives, right_primitives) = primitives.split_at_mut(split);
        let (root, child_nodes) = nodes.split_first_mut().expect("internal node exists");
        let (left_nodes, right_nodes) = child_nodes.split_at_mut(left_node_count);
        let (left_order, right_order) = triangle_order.split_at_mut(split);
        let mut build_left = || {
            Self::build_query_ranges::<LEAF_TRIANGLES>(
                left_primitives,
                left_nodes,
                left_order,
                triangle_bounds,
                parallel_grain,
                node_base + 1,
                triangle_base,
                depth + 1,
            )
        };
        let mut build_right = || {
            Self::build_query_ranges::<LEAF_TRIANGLES>(
                right_primitives,
                right_nodes,
                right_order,
                triangle_bounds,
                parallel_grain,
                right_node_base,
                triangle_base.saturating_add(split as u32),
                depth + 1,
            )
        };
        let (left_depth, right_depth) = if parallel {
            rayon::join(build_left, build_right)
        } else {
            (build_left(), build_right())
        };
        let bounds = left_nodes[0].bounds().union(right_nodes[0].bounds());
        *root = PackedBvhNode::internal(bounds, node_base + 1, right_node_base);
        left_depth.max(right_depth)
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn build_linear(mesh: &impl BuildGeometry) -> Self {
        if mesh.triangle_count() == 0 {
            return Self {
                nodes: vec![PackedBvhNode::leaf(Bounds::empty(), 0, 0)],
                triangle_order: Vec::new(),
                max_depth: 0,
                closest_degenerate_words: Vec::new(),
                closest_has_degenerate: false,
                closest_triangle_vertices: Vec::new(),
                ray_triangle_vertices_f64: Vec::new(),
                closest_vertex_indices: Vec::new(),
            };
        }

        // Sorting compact Morton/triangle pairs avoids recursively partitioning
        // large Primitive records. Fixed-size leaves remain spatially coherent
        // in Z order. Giant inputs use Morton-prefix upper splits to avoid
        // joining distant Z-order runs; smaller inputs retain the shallower
        // balanced hierarchy, whose lower traversal overhead wins there.
        let mesh_bounds = mesh.bounds();
        let morton_inverse_extent = mesh_bounds
            .extent()
            .max(Vec3::splat(f32::MIN_POSITIVE))
            .recip();
        let vertices = mesh.vertices();
        let triangles = mesh.triangles();
        let triangle_vertices = |triangle: u32| {
            let [a, b, c] = triangles[triangle as usize];
            [
                Vec3::from(vertices[a as usize]),
                Vec3::from(vertices[b as usize]),
                Vec3::from(vertices[c as usize]),
            ]
        };
        let parallel = mesh.triangle_count() >= PARALLEL_QUERY_BUILD_THRESHOLD;
        let packed_triangle = |triangle| {
            let [a, b, c] = triangle_vertices(triangle);
            let centroid = (a + b + c) / 3.0;
            (u64::from(morton_code(
                centroid,
                mesh_bounds.min,
                morton_inverse_extent,
            )) << u32::BITS)
                | u64::from(triangle)
        };
        let mut morton_order = if parallel {
            (0..mesh.triangle_count() as u32)
                .into_par_iter()
                .map(packed_triangle)
                .collect::<Vec<_>>()
        } else {
            MORTON_ORDER_SCRATCH.with(|scratch| {
                let mut morton_order = std::mem::take(&mut *scratch.borrow_mut());
                morton_order.clear();
                morton_order.extend((0..mesh.triangle_count() as u32).map(packed_triangle));
                morton_order
            })
        };
        if parallel {
            morton_order.par_sort_unstable();
        } else if morton_order.len() >= 4_096 {
            radix_sort_morton_pairs(&mut morton_order);
        } else {
            morton_order.sort_unstable();
        }
        let leaf_bounds_for = |triangles: &[u32]| {
            triangles
                .iter()
                .fold(Bounds::empty(), |mut bounds, &triangle| {
                    let [a, b, c] = triangle_vertices(triangle);
                    bounds.include_point(a);
                    bounds.include_point(b);
                    bounds.include_point(c);
                    bounds
                })
        };
        let (leaf_keys, triangle_order, mut leaf_bounds) = if parallel {
            let leaf_keys = morton_order
                .chunks(LEAF_SIZE)
                .map(|triangles| triangles[0])
                .collect::<Vec<_>>();
            let triangle_order = morton_order
                .iter()
                .map(|&packed| packed as u32)
                .collect::<Vec<_>>();
            let leaf_bounds = triangle_order
                .par_chunks(LEAF_SIZE)
                .map(leaf_bounds_for)
                .collect::<Vec<_>>();
            (leaf_keys, triangle_order, leaf_bounds)
        } else {
            let leaf_count = morton_order.len().div_ceil(LEAF_SIZE);
            let mut triangle_order = Vec::with_capacity(morton_order.len());
            let mut leaf_bounds = MORTON_LEAF_BOUNDS_SCRATCH.with(|scratch| {
                let mut leaf_bounds = std::mem::take(&mut *scratch.borrow_mut());
                leaf_bounds.clear();
                leaf_bounds.reserve(leaf_count);
                leaf_bounds
            });
            for packed_leaf in morton_order.chunks(LEAF_SIZE) {
                let mut bounds = Bounds::empty();
                for &packed in packed_leaf {
                    let triangle = packed as u32;
                    triangle_order.push(triangle);
                    let [a, b, c] = triangle_vertices(triangle);
                    bounds.include_point(a);
                    bounds.include_point(b);
                    bounds.include_point(c);
                }
                leaf_bounds.push(bounds);
            }
            (Vec::new(), triangle_order, leaf_bounds)
        };

        let node_capacity = leaf_bounds.len().saturating_mul(2).saturating_sub(1);
        let mut nodes = Vec::with_capacity(node_capacity);
        let mut max_depth = 0;
        Self::build_linear_node(
            &mut nodes,
            &leaf_bounds,
            &leaf_keys,
            triangle_order.len(),
            0..leaf_bounds.len(),
            0,
            &mut max_depth,
        );
        if !parallel {
            morton_order.clear();
            MORTON_ORDER_SCRATCH.with(|scratch| *scratch.borrow_mut() = morton_order);
            leaf_bounds.clear();
            MORTON_LEAF_BOUNDS_SCRATCH.with(|scratch| *scratch.borrow_mut() = leaf_bounds);
        }
        Self {
            nodes,
            triangle_order,
            max_depth,
            closest_degenerate_words: Vec::new(),
            closest_has_degenerate: false,
            closest_triangle_vertices: Vec::new(),
            ray_triangle_vertices_f64: Vec::new(),
            closest_vertex_indices: Vec::new(),
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    fn build_linear_node(
        nodes: &mut Vec<PackedBvhNode>,
        leaf_bounds: &[Bounds],
        leaf_keys: &[u64],
        triangle_count: usize,
        leaves: std::ops::Range<usize>,
        depth: u32,
        max_depth: &mut u32,
    ) -> u32 {
        let leaf_start = leaves.start;
        let leaf_end = leaves.end;
        *max_depth = (*max_depth).max(depth);
        let index = nodes.len() as u32;
        nodes.push(PackedBvhNode::default());
        if leaf_end - leaf_start == 1 {
            let first = leaf_start * LEAF_SIZE;
            let count = triangle_count.saturating_sub(first).min(LEAF_SIZE);
            nodes[index as usize] =
                PackedBvhNode::leaf(leaf_bounds[leaf_start], first as u32, count as u32);
            return index;
        }

        // Split where the highest differing Morton-prefix bit changes. This
        // retains the fast one-sort LBVH construction while avoiding balanced
        // count splits that can combine two distant Z-order runs in one node.
        // The original triangle ID in the low 32 bits is a deterministic
        // tie-breaker for triangles quantized to the same Morton cell.
        let middle = if triangle_count < MORTON_PREFIX_SPLIT_THRESHOLD {
            leaf_start + (leaf_end - leaf_start) / 2
        } else {
            let first_key = leaf_keys[leaf_start];
            let last_key = leaf_keys[leaf_end - 1];
            if first_key == last_key {
                leaf_start + (leaf_end - leaf_start) / 2
            } else {
                let common_prefix = (first_key ^ last_key).leading_zeros();
                let mut lower = leaf_start + 1;
                let mut upper = leaf_end;
                while lower < upper {
                    let candidate = lower + (upper - lower) / 2;
                    if (first_key ^ leaf_keys[candidate]).leading_zeros() > common_prefix {
                        lower = candidate + 1;
                    } else {
                        upper = candidate;
                    }
                }
                lower.clamp(leaf_start + 1, leaf_end - 1)
            }
        };
        let left = Self::build_linear_node(
            nodes,
            leaf_bounds,
            leaf_keys,
            triangle_count,
            leaf_start..middle,
            depth + 1,
            max_depth,
        );
        let right = Self::build_linear_node(
            nodes,
            leaf_bounds,
            leaf_keys,
            triangle_count,
            middle..leaf_end,
            depth + 1,
            max_depth,
        );
        let bounds = nodes[left as usize]
            .bounds()
            .union(nodes[right as usize].bounds());
        nodes[index as usize] = PackedBvhNode::internal(bounds, left, right);
        index
    }

    // Rejected runtime prototype: retain only for exact-layout and diagnostic
    // tests. End-to-end A/B regressed sparse Huge despite correct node output.
    #[cfg(all(test, any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
    #[allow(clippy::too_many_arguments)]
    fn build_linear_nodes_into(
        nodes: &mut [PackedBvhNode],
        leaf_bounds: &[Bounds],
        leaf_keys: &[u64],
        triangle_count: usize,
        leaves: std::ops::Range<usize>,
        node_base: u32,
        depth: u32,
        parallel_grain: usize,
    ) -> u32 {
        debug_assert!(!leaves.is_empty());
        debug_assert_eq!(nodes.len(), leaves.len() * 2 - 1);
        let leaf_start = leaves.start;
        let leaf_end = leaves.end;
        if leaves.len() == 1 {
            let first = leaf_start * LEAF_SIZE;
            let count = triangle_count.saturating_sub(first).min(LEAF_SIZE);
            nodes[0] = PackedBvhNode::leaf(leaf_bounds[leaf_start], first as u32, count as u32);
            return depth;
        }

        // Match the serial emitter's exact balanced/Morton-prefix split. Keep
        // that emitter available as an independent layout oracle in tests.
        let middle = if triangle_count < MORTON_PREFIX_SPLIT_THRESHOLD {
            leaf_start + leaves.len() / 2
        } else {
            let first_key = leaf_keys[leaf_start];
            let last_key = leaf_keys[leaf_end - 1];
            if first_key == last_key {
                leaf_start + leaves.len() / 2
            } else {
                let common_prefix = (first_key ^ last_key).leading_zeros();
                let mut lower = leaf_start + 1;
                let mut upper = leaf_end;
                while lower < upper {
                    let candidate = lower + (upper - lower) / 2;
                    if (first_key ^ leaf_keys[candidate]).leading_zeros() > common_prefix {
                        lower = candidate + 1;
                    } else {
                        upper = candidate;
                    }
                }
                lower.clamp(leaf_start + 1, leaf_end - 1)
            }
        };
        let left_node_count = (middle - leaf_start) * 2 - 1;
        let right_node_base = node_base + 1 + left_node_count as u32;
        let (root, children) = nodes.split_first_mut().expect("nonempty leaf range");
        let (left_nodes, right_nodes) = children.split_at_mut(left_node_count);
        let mut build_left = || {
            Self::build_linear_nodes_into(
                left_nodes,
                leaf_bounds,
                leaf_keys,
                triangle_count,
                leaf_start..middle,
                node_base + 1,
                depth + 1,
                parallel_grain,
            )
        };
        let mut build_right = || {
            Self::build_linear_nodes_into(
                right_nodes,
                leaf_bounds,
                leaf_keys,
                triangle_count,
                middle..leaf_end,
                right_node_base,
                depth + 1,
                parallel_grain,
            )
        };
        let (left_depth, right_depth) = if leaves.len() >= parallel_grain {
            rayon::join(build_left, build_right)
        } else {
            (build_left(), build_right())
        };
        *root = PackedBvhNode::internal(
            left_nodes[0].bounds().union(right_nodes[0].bounds()),
            node_base + 1,
            right_node_base,
        );
        left_depth.max(right_depth)
    }

    #[cfg(test)]
    fn build_impl<const MEDIAN_PARTITION: bool, const LEAF_TRIANGLES: usize>(mesh: &Mesh) -> Self {
        Self::build_impl_with_options::<MEDIAN_PARTITION, LEAF_TRIANGLES>(mesh)
    }

    fn build_impl_with_options<const MEDIAN_PARTITION: bool, const LEAF_TRIANGLES: usize>(
        mesh: &impl BuildGeometry,
    ) -> Self {
        let mut primitives: Vec<_> = (0..mesh.triangle_count() as u32)
            .map(|triangle| {
                let [a, b, c] = mesh.triangle_vertices(triangle);
                let mut bounds = Bounds::empty();
                bounds.include_point(a);
                bounds.include_point(b);
                bounds.include_point(c);
                Primitive {
                    triangle,
                    bounds,
                    centroid: (a + b + c) / 3.0,
                }
            })
            .collect();
        let leaf_count = mesh.triangle_count().div_ceil(LEAF_TRIANGLES);
        // Median recursion can create more leaves than `ceil(T / L)` (for
        // example, 10 triangles with L=4 split into four leaves). The next
        // power of two is the safe complete-tree bound for repeated halving.
        let median_leaf_capacity = leaf_count.checked_next_power_of_two().unwrap_or(leaf_count);
        let node_capacity = median_leaf_capacity.saturating_mul(2).saturating_sub(1);
        let mut bvh = Self {
            nodes: Vec::with_capacity(node_capacity),
            triangle_order: Vec::with_capacity(mesh.triangle_count()),
            max_depth: 0,
            closest_degenerate_words: Vec::new(),
            closest_has_degenerate: false,
            closest_triangle_vertices: Vec::new(),
            ray_triangle_vertices_f64: Vec::new(),
            closest_vertex_indices: Vec::new(),
        };
        bvh.build_node::<MEDIAN_PARTITION, LEAF_TRIANGLES>(&mut primitives, 0);
        bvh
    }

    fn build_node<const MEDIAN_PARTITION: bool, const LEAF_TRIANGLES: usize>(
        &mut self,
        primitives: &mut [Primitive],
        depth: u32,
    ) -> u32 {
        self.max_depth = self.max_depth.max(depth);
        let index = self.nodes.len() as u32;
        self.nodes.push(PackedBvhNode::default());

        let bounds = primitives
            .iter()
            .fold(Bounds::empty(), |bounds, primitive| {
                bounds.union(primitive.bounds)
            });
        if primitives.len() <= LEAF_TRIANGLES {
            let first = self.triangle_order.len() as u32;
            self.triangle_order
                .extend(primitives.iter().map(|primitive| primitive.triangle));
            self.nodes[index as usize] =
                PackedBvhNode::leaf(bounds, first, primitives.len() as u32);
            return index;
        }

        let centroid_bounds = primitives
            .iter()
            .fold(Bounds::empty(), |mut bounds, primitive| {
                bounds.include_point(primitive.centroid);
                bounds
            });
        let extent = centroid_bounds.extent();
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let split = primitives.len() / 2;
        let compare = |a: &Primitive, b: &Primitive| {
            a.centroid[axis]
                .partial_cmp(&b.centroid[axis])
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.triangle.cmp(&b.triangle))
        };
        if MEDIAN_PARTITION {
            primitives.select_nth_unstable_by(split, compare);
        } else {
            primitives.sort_unstable_by(compare);
        }
        let (left_primitives, right_primitives) = primitives.split_at_mut(split);
        let left = self.build_node::<MEDIAN_PARTITION, LEAF_TRIANGLES>(left_primitives, depth + 1);
        let right =
            self.build_node::<MEDIAN_PARTITION, LEAF_TRIANGLES>(right_primitives, depth + 1);
        self.nodes[index as usize] = PackedBvhNode::internal(bounds, left, right);
        index
    }

    pub fn signed_distance(&self, mesh: &Mesh, point: Vec3, even_odd: bool) -> f32 {
        let nearest = self.nearest(mesh, point);
        let inside = if even_odd {
            self.contains_even_odd(mesh, point)
        } else {
            nearest.oriented_sign < 0.0
        };
        if inside {
            -nearest.distance
        } else {
            nearest.distance
        }
    }

    pub(crate) fn contains(&self, mesh: &Mesh, point: Vec3, even_odd: bool) -> bool {
        if even_odd {
            self.contains_even_odd(mesh, point)
        } else {
            self.nearest(mesh, point).oriented_sign < 0.0
        }
    }

    pub(crate) fn intersect_ray_triangle<const COMPUTE_NORMAL: bool>(
        &self,
        mesh: &Mesh,
        ordered_triangle: usize,
        origin: Vec3,
        direction: Vec3,
    ) -> Option<(f32, Vec3, bool, Vec3)> {
        let vertices = self
            .closest_triangle_vertices(ordered_triangle)
            .unwrap_or_else(|| mesh.triangle_vertices(self.triangle_order[ordered_triangle]));
        crate::ray_triangle::intersect::<COMPUTE_NORMAL>(vertices, origin, direction)
    }

    #[inline]
    pub(crate) fn intersect_ray_triangle_distance_prepared_axis<const AXIS: usize>(
        &self,
        mesh: &Mesh,
        ordered_triangle: usize,
        ray: crate::ray_triangle::PreparedRay,
    ) -> Option<f32> {
        let vertices = self
            .closest_triangle_vertices(ordered_triangle)
            .unwrap_or_else(|| mesh.triangle_vertices(self.triangle_order[ordered_triangle]));
        crate::ray_triangle::intersect_distance_prepared_axis::<AXIS>(vertices, ray)
    }

    #[inline]
    pub(crate) fn intersect_ray_triangle_distance_prepared_axis_f64<const AXIS: usize>(
        &self,
        ordered_triangle: usize,
        ray: crate::ray_triangle::PreparedRay,
    ) -> Option<f32> {
        // SAFETY: this method is dispatched only when the immutable prepared
        // query owns one cached entry for every ordered triangle.
        let vertices = unsafe {
            *self
                .ray_triangle_vertices_f64
                .get_unchecked(ordered_triangle)
        };
        crate::ray_triangle::intersect_distance_prepared_axis_f64::<AXIS>(vertices, ray)
    }

    pub(crate) fn has_ray_triangle_vertices_f64(&self) -> bool {
        self.ray_triangle_vertices_f64.len() == self.triangle_order.len()
            && !self.ray_triangle_vertices_f64.is_empty()
    }

    fn nearest(&self, mesh: &Mesh, point: Vec3) -> DistanceSample {
        let mut best_distance_squared = f32::INFINITY;
        let mut best_oriented_sign = 1.0;
        let mut stack = Vec::with_capacity(self.max_depth as usize + 2);
        stack.push(0_u32);

        while let Some(index) = stack.pop() {
            let node = self.nodes[index as usize];
            if distance_squared_to_bounds(point, node.bounds()) > best_distance_squared {
                continue;
            }
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for &triangle in &self.triangle_order[first..end] {
                    let [a, b, c] = mesh.triangle_vertices(triangle);
                    let closest = closest_point_on_triangle(point, a, b, c);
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
                    distance_squared_to_bounds(point, self.nodes[left as usize].bounds());
                let right_distance =
                    distance_squared_to_bounds(point, self.nodes[right as usize].bounds());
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

        DistanceSample {
            distance: best_distance_squared.sqrt(),
            oriented_sign: best_oriented_sign,
        }
    }

    /// Exact even-odd containment: inside the closed root box and an odd
    /// number of exact `+X` crossings ([`crate::exact_containment`]).
    pub(crate) fn contains_even_odd(&self, mesh: &Mesh, point: Vec3) -> bool {
        exact_even_odd_in(&self.nodes, point, |ordered_triangle| {
            self.closest_triangle_vertices(ordered_triangle)
                .unwrap_or_else(|| mesh.triangle_vertices(self.triangle_order[ordered_triangle]))
        })
    }

    /// Exact crossing count and winding number of the `+X` ray from the
    /// symbolically perturbed `point` ([`crate::exact_containment`]).
    pub(crate) fn exact_crossings(
        &self,
        mesh: &Mesh,
        point: Vec3,
    ) -> crate::exact_containment::ExactCrossings {
        exact_crossings_in(&self.nodes, point, |ordered_triangle| {
            self.closest_triangle_vertices(ordered_triangle)
                .unwrap_or_else(|| mesh.triangle_vertices(self.triangle_order[ordered_triangle]))
        })
    }

    fn cache_closest_degeneracy(&mut self, mesh: &Mesh) {
        if closest_packed_triangle_budget_allows(self.triangle_order.len()) {
            self.closest_triangle_vertices = self
                .triangle_order
                .iter()
                .map(|&triangle| mesh.triangle_vertices(triangle))
                .collect();
        }
        let classify_word = |triangles: &[u32]| {
            triangles
                .iter()
                .enumerate()
                .fold(0_u64, |word, (bit, &triangle)| {
                    let [a, b, c] = mesh.triangle_vertices(triangle);
                    word | (u64::from(closest_triangle_is_degenerate(a, b, c)) << bit)
                })
        };
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if self.triangle_order.len() >= PARALLEL_QUERY_BUILD_THRESHOLD {
            if self.triangle_order.len() >= CLOSEST_ORDERED_INDEX_THRESHOLD {
                self.closest_vertex_indices = self
                    .triangle_order
                    .par_iter()
                    .map(|&triangle| mesh.triangles()[triangle as usize])
                    .collect();
            }
            self.closest_degenerate_words = self
                .triangle_order
                .par_chunks(64)
                .map(classify_word)
                .collect();
            self.closest_has_degenerate =
                self.closest_degenerate_words.iter().any(|&word| word != 0);
            return;
        }
        self.closest_degenerate_words = self.triangle_order.chunks(64).map(classify_word).collect();
        self.closest_has_degenerate = self.closest_degenerate_words.iter().any(|&word| word != 0);
    }

    pub(crate) fn closest_triangle_degenerate(&self, ordered_triangle: usize) -> Option<bool> {
        if self.closest_degenerate_words.is_empty() {
            return None;
        }
        let word = self.closest_degenerate_words[ordered_triangle / 64];
        Some(word & (1_u64 << (ordered_triangle % 64)) != 0)
    }

    pub(crate) fn closest_triangle_vertex_indices(
        &self,
        ordered_triangle: usize,
    ) -> Option<[u32; 3]> {
        self.closest_vertex_indices.get(ordered_triangle).copied()
    }

    pub(crate) fn closest_triangle_vertices(&self, ordered_triangle: usize) -> Option<[Vec3; 3]> {
        self.closest_triangle_vertices
            .get(ordered_triangle)
            .copied()
    }

    pub(crate) fn closest_packed_nondegenerate_vertices(&self) -> Option<&[[Vec3; 3]]> {
        (!self.closest_triangle_vertices.is_empty() && !self.closest_has_degenerate)
            .then_some(&self.closest_triangle_vertices)
    }

    pub fn byte_size(&self) -> usize {
        self.nodes.capacity() * size_of::<PackedBvhNode>()
            + self.triangle_order.capacity() * size_of::<u32>()
            + self.closest_degenerate_words.capacity() * size_of::<u64>()
            + self.closest_triangle_vertices.capacity() * size_of::<[Vec3; 3]>()
            + self.ray_triangle_vertices_f64.capacity() * size_of::<[DVec3; 3]>()
            + self.closest_vertex_indices.capacity() * size_of::<[u32; 3]>()
    }
}

pub(crate) fn closest_triangle_is_degenerate(a: Vec3, b: Vec3, c: Vec3) -> bool {
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;
    let edge_scale = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    ab.cross(ac).length_squared() <= f32::EPSILON * f32::EPSILON * edge_scale * edge_scale
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn radix_sort_morton_pairs(values: &mut Vec<u64>) {
    MORTON_RADIX_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        scratch.clear();
        scratch.resize(values.len(), 0);
        radix_sort_morton_pass(values, &mut scratch, 32);
        radix_sort_morton_pass(&scratch, values, 42);
        radix_sort_morton_pass(values, &mut scratch, 52);
        std::mem::swap(values, &mut scratch);
    });
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn radix_sort_morton_pass(source: &[u64], destination: &mut [u64], shift: u32) {
    const RADIX_SIZE: usize = 1 << 10;
    const RADIX_MASK: u64 = RADIX_SIZE as u64 - 1;

    let mut offsets = [0_usize; RADIX_SIZE];
    for &value in source {
        offsets[((value >> shift) & RADIX_MASK) as usize] += 1;
    }
    let mut offset = 0_usize;
    for count in &mut offsets {
        let next = offset + *count;
        *count = offset;
        offset = next;
    }
    for &value in source {
        let bucket = ((value >> shift) & RADIX_MASK) as usize;
        destination[offsets[bucket]] = value;
        offsets[bucket] += 1;
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn morton_code(point: Vec3, minimum: Vec3, inverse_extent: Vec3) -> u32 {
    let normalized = (point - minimum) * inverse_extent;
    let quantized = (normalized.clamp(Vec3::ZERO, Vec3::splat(1.0)) * 1023.0).as_uvec3();
    MORTON_EXPANDED[quantized.x as usize]
        | (MORTON_EXPANDED[quantized.y as usize] << 1)
        | (MORTON_EXPANDED[quantized.z as usize] << 2)
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads", feature = "gpu-core"))]
pub(crate) const fn morton_expand_10(mut value: u32) -> u32 {
    value &= 0x0000_03ff;
    value = (value | (value << 16)) & 0x0300_00ff;
    value = (value | (value << 8)) & 0x0300_f00f;
    value = (value | (value << 4)) & 0x030c_30c3;
    value = (value | (value << 2)) & 0x0924_9249;
    value
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const fn morton_expanded_table() -> [u32; 1 << 10] {
    let mut expanded = [0_u32; 1 << 10];
    let mut value = 0;
    while value < expanded.len() {
        expanded[value] = morton_expand_10(value as u32);
        value += 1;
    }
    expanded
}

/// Exact crossing count and winding number of the `+X` ray from the
/// symbolically perturbed `point` ([`crate::exact_containment`]) over a
/// packed BVH whose leaves list BVH-ordered triangles; `triangle` returns
/// the vertices of an ordered triangle. Box tests are exact and closed.
pub(crate) fn exact_crossings_in(
    nodes: &[PackedBvhNode],
    point: Vec3,
    mut triangle: impl FnMut(usize) -> [Vec3; 3],
) -> crate::exact_containment::ExactCrossings {
    use crate::exact_containment::{box_meets_plus_x, plus_x_crossing, widen};
    let q = widen(point);
    let mut crossings = crate::exact_containment::ExactCrossings::default();
    let mut stack = smallvec::SmallVec::<[u32; 64]>::new();
    stack.push(0_u32);
    while let Some(index) = stack.pop() {
        let node = nodes[index as usize];
        if !box_meets_plus_x(point, Vec3::from(node.min), Vec3::from(node.max)) {
            continue;
        }
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            for ordered_triangle in first..first + node.count() as usize {
                let [a, b, c] = triangle(ordered_triangle);
                crossings.add(plus_x_crossing(q, widen(a), widen(b), widen(c)));
            }
        } else {
            stack.push(node.left_or_first);
            stack.push(node.right_or_count);
        }
    }
    crossings
}

/// Exact even-odd containment over a packed BVH: inside the closed root box
/// and an odd number of exact `+X` crossings.
pub(crate) fn exact_even_odd_in(
    nodes: &[PackedBvhNode],
    point: Vec3,
    triangle: impl FnMut(usize) -> [Vec3; 3],
) -> bool {
    let root = nodes[0];
    crate::exact_containment::in_closed_box(point, Vec3::from(root.min), Vec3::from(root.max))
        && exact_crossings_in(nodes, point, triangle).odd()
}

fn distance_squared_to_bounds(point: Vec3, bounds: Bounds) -> f32 {
    let below = (bounds.min - point).max(Vec3::ZERO);
    let above = (point - bounds.max).max(Vec3::ZERO);
    (below + above).length_squared()
}

fn closest_point_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, deformed_sphere};

    fn refit_cache_test_mesh(count: usize) -> Mesh {
        // Reuse eight vertices while crossing real triangle-count routing
        // thresholds. Repeated centroids also stress triangle-ID tie breaking.
        let source = cube(2.0).unwrap();
        let triangles = (0..count)
            .map(|index| {
                let face = source.triangles()[index % source.triangle_count()];
                if index % 11 == 0 {
                    [face[0], face[0], face[2]]
                } else {
                    face
                }
            })
            .collect();
        Mesh::new(source.vertices().to_vec(), triangles).unwrap()
    }

    fn assert_refit_matches_cached_query_layout(mesh: &Mesh, cached: &Bvh, refit: &Bvh) {
        assert_eq!(refit.triangle_order, cached.triangle_order);
        assert_eq!(refit.max_depth, cached.max_depth);
        assert_eq!(refit.nodes.len(), cached.nodes.len());
        for (index, (actual, expected)) in refit.nodes.iter().zip(&cached.nodes).enumerate() {
            assert_eq!(
                actual.min.map(f32::to_bits),
                expected.min.map(f32::to_bits),
                "node {index} min"
            );
            assert_eq!(
                actual.max.map(f32::to_bits),
                expected.max.map(f32::to_bits),
                "node {index} max"
            );
            assert_eq!(
                actual.left_or_first, expected.left_or_first,
                "node {index} left/first"
            );
            assert_eq!(
                actual.right_or_count, expected.right_or_count,
                "node {index} right/count"
            );
        }
        // Empty capacity, not merely length: catch cleared-but-retained
        // immutable auxiliary allocations in the layout-only result.
        assert_eq!(refit.closest_degenerate_words.capacity(), 0);
        assert_eq!(refit.closest_triangle_vertices.capacity(), 0);
        assert_eq!(refit.ray_triangle_vertices_f64.capacity(), 0);
        assert_eq!(refit.closest_vertex_indices.capacity(), 0);
        assert!(!refit.closest_has_degenerate);
        assert_eq!(
            refit.byte_size(),
            refit.nodes.capacity() * size_of::<PackedBvhNode>()
                + refit.triangle_order.capacity() * size_of::<u32>()
        );
        // Existing immutable preparation must remain cache-enabled.
        assert_eq!(
            cached.closest_degenerate_words.len(),
            mesh.triangle_count().div_ceil(64)
        );
        if closest_packed_triangle_budget_allows(mesh.triangle_count()) {
            assert_eq!(
                cached.closest_triangle_vertices.len(),
                mesh.triangle_count()
            );
        }
        assert_eq!(
            cached.ray_triangle_vertices_f64.len(),
            if mesh.triangle_count() <= SMALL_RAY_DVEC_CACHE_THRESHOLD {
                mesh.triangle_count()
            } else {
                0
            }
        );
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        assert_eq!(
            cached.closest_vertex_indices.len(),
            if mesh.triangle_count() >= CLOSEST_ORDERED_INDEX_THRESHOLD {
                mesh.triangle_count()
            } else {
                0
            }
        );
    }

    #[test]
    fn refit_query_builder_preserves_small_and_parallel_threshold_layouts_without_caches() {
        for count in [
            1, 2, 3, 4, 7, 8, 9, 4_095, 4_096, 4_097, 131_071, 131_072, 131_073,
        ] {
            let mesh = refit_cache_test_mesh(count);
            let cached = Bvh::build_for_ray_queries(&mesh);
            let refit = Bvh::build_for_refit_queries(&mesh);
            assert_refit_matches_cached_query_layout(&mesh, &cached, &refit);
            assert!(cached.closest_has_degenerate);
        }
    }

    #[test]
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[ignore = "manual million-triangle no-cache layout parity across 1-/4-thread pools"]
    fn refit_query_builder_preserves_giant_leaf_threshold_and_thread_determinism() {
        let scalar = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let parallel = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for count in [999_999, 1_000_000, 1_000_001] {
            let mesh = refit_cache_test_mesh(count);
            let cached = scalar.install(|| Bvh::build_for_ray_queries(&mesh));
            // Reuse one immutable control, with no overlapping pool execution
            // or additional full cached build for each worker count.
            for pool in [&scalar, &parallel] {
                let refit = pool.install(|| Bvh::build_for_refit_queries(&mesh));
                assert_refit_matches_cached_query_layout(&mesh, &cached, &refit);
            }
        }
    }

    #[test]
    fn packed_closest_geometry_includes_giant_but_stays_budget_bounded() {
        let maximum_triangles = CLOSEST_PACKED_TRIANGLE_BYTES_BUDGET / size_of::<[Vec3; 3]>();
        assert!(closest_packed_triangle_budget_allows(2_651_904));
        assert!(closest_packed_triangle_budget_allows(maximum_triangles));
        assert!(!closest_packed_triangle_budget_allows(
            maximum_triangles + 1
        ));
        assert!(!closest_packed_triangle_budget_allows(usize::MAX));
    }

    #[test]
    fn even_odd_distance_is_positive_outside_root_bounds() {
        let mesh = cube(2.0).unwrap();
        let bvh = Bvh::build(&mesh);
        for point in [
            Vec3::new(-1.001, 0.0, 0.0),
            Vec3::new(1.001, 0.3, -0.4),
            Vec3::new(0.2, -1.001, 0.1),
            Vec3::new(-0.2, 0.4, 1.001),
        ] {
            assert!(bvh.signed_distance(&mesh, point, true) > 0.0);
        }
    }

    #[test]
    fn small_f64_ray_vertex_cache_preserves_distance_bits() {
        let mesh = deformed_sphere(1.0, 24, 14).unwrap();
        let bvh = Bvh::build_for_ray_queries(&mesh);
        assert_eq!(bvh.ray_triangle_vertices_f64.len(), mesh.triangle_count());
        for ordered_triangle in 0..mesh.triangle_count() {
            for (origin, direction) in [
                (Vec3::new(-1.3, -0.2, 0.1), Vec3::X),
                (Vec3::new(0.17, -0.31, 0.23), Vec3::new(0.2, 1.0, -0.4)),
                (Vec3::new(1.4, 0.8, -0.9), Vec3::new(-0.7, 0.3, 1.0)),
                (Vec3::ZERO, Vec3::Z),
            ] {
                let ray = crate::ray_triangle::PreparedRay::new(origin, direction);
                let (expected, actual) = match ray.dominant_axis() {
                    0 => (
                        bvh.intersect_ray_triangle_distance_prepared_axis::<0>(
                            &mesh,
                            ordered_triangle,
                            ray,
                        ),
                        bvh.intersect_ray_triangle_distance_prepared_axis_f64::<0>(
                            ordered_triangle,
                            ray,
                        ),
                    ),
                    1 => (
                        bvh.intersect_ray_triangle_distance_prepared_axis::<1>(
                            &mesh,
                            ordered_triangle,
                            ray,
                        ),
                        bvh.intersect_ray_triangle_distance_prepared_axis_f64::<1>(
                            ordered_triangle,
                            ray,
                        ),
                    ),
                    _ => (
                        bvh.intersect_ray_triangle_distance_prepared_axis::<2>(
                            &mesh,
                            ordered_triangle,
                            ray,
                        ),
                        bvh.intersect_ray_triangle_distance_prepared_axis_f64::<2>(
                            ordered_triangle,
                            ray,
                        ),
                    ),
                };
                assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn trace_query_degeneracy_cache_preserves_ordered_triangle_classes() {
        let triangles = (0..130)
            .map(|triangle| match triangle % 3 {
                0 => [0, 1, 2],
                1 => [0, 1, 3],
                _ => [0, 0, 0],
            })
            .collect();
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
            triangles,
        )
        .unwrap();
        let trace = Bvh::build_for_queries(&mesh);
        for (ordered_triangle, &triangle) in trace.triangle_order.iter().enumerate() {
            assert!(trace
                .closest_triangle_vertex_indices(ordered_triangle)
                .is_none());
            assert_eq!(
                trace.closest_triangle_degenerate(ordered_triangle),
                Some(triangle % 3 != 0),
            );
        }

        let fast = Bvh::build_for_fast_queries(&mesh);
        assert!((0..fast.triangle_order.len())
            .all(|ordered_triangle| fast.closest_triangle_degenerate(ordered_triangle).is_none()));
        assert!((0..fast.triangle_order.len()).all(|ordered_triangle| {
            fast.closest_triangle_vertex_indices(ordered_triangle)
                .is_none()
        }));
    }

    #[test]
    fn fast_builder_is_deterministic_and_keeps_every_triangle() {
        let mesh = deformed_sphere(1.0, 96, 32).unwrap();
        let first = Bvh::build(&mesh);
        let second = Bvh::build(&mesh);

        assert_eq!(first.triangle_order, second.triangle_order);
        assert_eq!(first.max_depth, second.max_depth);
        let mut triangles = first.triangle_order.clone();
        triangles.sort_unstable();
        assert_eq!(
            triangles,
            (0..mesh.triangle_count() as u32).collect::<Vec<_>>()
        );
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn serial_morton_radix_sort_matches_full_packed_order() {
        let mut candidate = (0..30_400_u32)
            .map(|triangle| {
                let morton = triangle
                    .wrapping_mul(0x9e37_79b9)
                    .rotate_left(triangle % 29)
                    & 0x3fff_ffff;
                (u64::from(morton) << u32::BITS) | u64::from(triangle)
            })
            .collect::<Vec<_>>();
        let mut expected = candidate.clone();
        expected.sort_unstable();
        radix_sort_morton_pairs(&mut candidate);
        assert_eq!(candidate, expected);
    }

    #[test]
    fn fast_builder_preserves_full_sort_distance_queries() {
        let mesh = deformed_sphere(1.0, 96, 32).unwrap();
        let control = Bvh::build_with_median_partition(&mesh, false);
        let candidate = Bvh::build_with_median_partition(&mesh, true);

        for z in -4..=4 {
            for y in -4..=4 {
                for x in -4..=4 {
                    let point = Vec3::new(x as f32, y as f32, z as f32) * 0.31;
                    assert_eq!(
                        control.signed_distance(&mesh, point, true),
                        candidate.signed_distance(&mesh, point, true),
                    );
                }
            }
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn closed_form_median_node_count_matches_the_recurrence() {
        for leaf_size in [QUERY_LEAF_SIZE, GIANT_QUERY_LEAF_SIZE] {
            let mut reference = vec![1_usize; 1_000_001];
            for triangle_count in leaf_size + 1..reference.len() {
                let left = triangle_count / 2;
                reference[triangle_count] = 1 + reference[left] + reference[triangle_count - left];
            }

            for (triangle_count, &expected) in reference.iter().enumerate() {
                let actual = if leaf_size == QUERY_LEAF_SIZE {
                    median_node_count::<QUERY_LEAF_SIZE>(triangle_count)
                } else {
                    median_node_count::<GIANT_QUERY_LEAF_SIZE>(triangle_count)
                };
                assert_eq!(
                    actual, expected,
                    "leaf_size={leaf_size}, triangle_count={triangle_count}"
                );
            }
        }
    }

    #[test]
    fn query_leaf_width_changes_only_at_the_giant_threshold() {
        assert_eq!(query_leaf_size(0), QUERY_LEAF_SIZE);
        assert_eq!(
            query_leaf_size(GIANT_QUERY_LEAF_THRESHOLD - 1),
            QUERY_LEAF_SIZE
        );
        assert_eq!(
            query_leaf_size(GIANT_QUERY_LEAF_THRESHOLD),
            GIANT_QUERY_LEAF_SIZE
        );
        assert_eq!(query_leaf_size(usize::MAX), GIANT_QUERY_LEAF_SIZE);
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn query_build_grain_scales_with_workers_and_preserves_coarse_giant_tasks() {
        assert_eq!(query_parallel_grain(523_264, 16), 32_768);
        assert_eq!(query_parallel_grain(523_264, 4), 131_072);
        assert_eq!(query_parallel_grain(2_651_904, 16), 262_144);
        assert_eq!(query_parallel_grain(2_651_904, 4), 1_048_576);
        assert_eq!(query_parallel_grain(1_048_576, 16), 131_072);
        for triangles in [0, 1, 32_767, 32_768, 523_264, 2_651_904, usize::MAX] {
            assert_eq!(query_parallel_grain(triangles, 0), 262_144);
            assert_eq!(query_parallel_grain(triangles, 1), 262_144);
            for workers in [2, 3, 4, 16, usize::MAX] {
                let grain = query_parallel_grain(triangles, workers);
                assert!(grain >= PARALLEL_QUERY_RECURSION_THRESHOLD);
                assert!(grain == usize::MAX || grain.is_power_of_two());
                assert!(grain > triangles / workers);
            }
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn query_recursion_threshold_preserves_independent_serial_layout() {
        fn check<const LEAF: usize>(mesh: &Mesh, pools: &[rayon::ThreadPool]) {
            let control = Bvh::build_impl_with_options::<true, LEAF>(mesh);
            for pool in pools {
                let candidate =
                    pool.install(|| Bvh::build_queries_parallel_with_leaf::<LEAF>(mesh));
                assert_eq!(candidate.triangle_order, control.triangle_order);
                assert_eq!(candidate.max_depth, control.max_depth);
                assert_eq!(candidate.nodes.len(), control.nodes.len());
                for (actual, expected) in candidate.nodes.iter().zip(&control.nodes) {
                    assert_eq!(actual.min.map(f32::to_bits), expected.min.map(f32::to_bits));
                    assert_eq!(actual.max.map(f32::to_bits), expected.max.map(f32::to_bits));
                    assert_eq!(actual.left_or_first, expected.left_or_first);
                    assert_eq!(actual.right_or_count, expected.right_or_count);
                }
                assert_eq!(candidate.nodes.len(), candidate.nodes.capacity());
                assert_eq!(
                    candidate.triangle_order.len(),
                    candidate.triangle_order.capacity()
                );
                assert_eq!(candidate.closest_triangle_vertices.capacity(), 0);
                assert_eq!(candidate.ray_triangle_vertices_f64.capacity(), 0);
                assert_eq!(candidate.closest_degenerate_words.capacity(), 0);
                assert_eq!(candidate.closest_vertex_indices.capacity(), 0);
            }
        }
        let pools = [1, 3, 4].map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        });
        // Public dispatch is still 131,072, so exercise the private recursion
        // gate directly; use both production leaf widths and degenerate/tied
        // centroids rather than comparing two callers of the changed builder.
        for count in [32_767, 32_768, 32_769] {
            let mesh = refit_cache_test_mesh(count);
            check::<QUERY_LEAF_SIZE>(&mesh, &pools);
            check::<GIANT_QUERY_LEAF_SIZE>(&mesh, &pools);
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    #[test]
    fn parallel_query_builder_matches_the_serial_tree_exactly() {
        let mesh = deformed_sphere(1.0, 512, 512).unwrap();
        assert!(mesh.triangle_count() >= PARALLEL_QUERY_BUILD_THRESHOLD);
        assert!(mesh.triangle_count() >= PARALLEL_QUERY_RECURSION_THRESHOLD);
        let control = Bvh::build_impl::<true, QUERY_LEAF_SIZE>(&mesh);
        for threads in [1, 4, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let candidate = pool.install(|| Bvh::build_for_queries(&mesh));
            // Reuse this existing large, spatially varied sphere fixture to
            // validate no-cache construction beyond the parallel recursion gate.
            let refit = pool.install(|| Bvh::build_for_refit_queries(&mesh));
            assert_refit_matches_cached_query_layout(&mesh, &candidate, &refit);

            assert_eq!(candidate.triangle_order, control.triangle_order);
            assert_eq!(candidate.max_depth, control.max_depth);
            assert_eq!(candidate.nodes.len(), control.nodes.len());
            for (candidate, control) in candidate.nodes.iter().zip(&control.nodes) {
                assert_eq!(
                    candidate.min.map(f32::to_bits),
                    control.min.map(f32::to_bits)
                );
                assert_eq!(
                    candidate.max.map(f32::to_bits),
                    control.max.map(f32::to_bits)
                );
                assert_eq!(candidate.left_or_first, control.left_or_first);
                assert_eq!(candidate.right_or_count, control.right_or_count);
            }
            assert!((0..candidate.triangle_order.len()).all(|ordered_triangle| {
                candidate
                    .closest_triangle_vertex_indices(ordered_triangle)
                    .is_none()
            }));
        }
    }
}
