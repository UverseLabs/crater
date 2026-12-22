// Private immutable BVH4 feasibility experiment; not production dispatch.
// Child of query_four_stream_trial::tests. No timing or performance admission.
use super::*;

const LEAF: u32 = 1 << 31;
const UNUSED: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct WideNode {
    min: [[f32; 4]; 3],
    max: [[f32; 4]; 3],
    first: [u32; 4],
    tags: [u32; 4],
}

impl Default for WideNode {
    fn default() -> Self {
        Self {
            min: [[0.0; 4]; 3],
            max: [[0.0; 4]; 3],
            first: [0; 4],
            tags: [UNUSED; 4],
        }
    }
}

impl WideNode {
    fn bound(self, lane: usize) -> PackedBvhNode {
        PackedBvhNode {
            min: std::array::from_fn(|axis| self.min[axis][lane]),
            max: std::array::from_fn(|axis| self.max[axis][lane]),
            left_or_first: self.first[lane],
            right_or_count: self.tags[lane],
        }
    }
}

#[derive(Debug)]
pub(super) struct WideTree {
    nodes: Vec<WideNode>,
    stack_capacity: usize,
}

impl WideTree {
    pub(super) fn new(q: &MeshQuery) -> Option<Self> {
        // Bound recursive construction independently of the original stack.
        if q.bvh.nodes.is_empty() || q.bvh.max_depth > 64 {
            return None;
        }
        let mut tree = Self {
            nodes: Vec::new(),
            stack_capacity: 1,
        };
        let (count, planned_depth) = Self::count(q, 0, 0)?;
        tree.nodes.try_reserve_exact(count).ok()?;
        let depth = tree.append(q, 0, 0)?;
        assert_eq!(tree.nodes.len(), count);
        assert_eq!(depth, planned_depth);
        tree.stack_capacity = 1_usize.checked_add(3_usize.checked_mul(depth)?)?;
        #[cfg(test)]
        tree.validate(q);
        Some(tree)
    }

    fn children(q: &MeshQuery, source: u32) -> Option<([u32; 4], usize)> {
        let source_node = *q.bvh.nodes.get(source as usize)?;
        let mut children = [0_u32; 4];
        let mut count = 0;
        if source_node.is_leaf() {
            children[0] = source;
            count = 1;
        } else {
            for child in [source_node.left_or_first, source_node.right_or_count] {
                let node = *q.bvh.nodes.get(child as usize)?;
                if node.is_leaf() {
                    children[count] = child;
                    count += 1;
                } else {
                    children[count] = node.left_or_first;
                    children[count + 1] = node.right_or_count;
                    count += 2;
                }
            }
        }
        Some((children, count))
    }

    fn count(q: &MeshQuery, source: u32, level: usize) -> Option<(usize, usize)> {
        if level > 64 {
            return None;
        }
        let (children, child_count) = Self::children(q, source)?;
        let mut count = 1_usize;
        let mut depth = 1;
        for &child in &children[..child_count] {
            let node = *q.bvh.nodes.get(child as usize)?;
            if !node.is_leaf() {
                let (child_count, child_depth) = Self::count(q, child, level + 1)?;
                count = count.checked_add(child_count)?;
                depth = depth.max(1 + child_depth);
            }
        }
        Some((count, depth))
    }

    // Returns maximum wide internal depth. Internal targets are reserved before
    // recursion, so each child reference belongs to exactly one immutable entry.
    fn append(&mut self, q: &MeshQuery, source: u32, level: usize) -> Option<usize> {
        if level > 64 {
            return None;
        }
        let (children, child_count) = Self::children(q, source)?;
        let entry = self.nodes.len();
        u32::try_from(entry).ok()?;
        self.nodes.push(WideNode::default());
        let mut depth = 1;
        for (lane, &source_child) in children[..child_count].iter().enumerate() {
            let child = *q.bvh.nodes.get(source_child as usize)?;
            for axis in 0..3 {
                self.nodes[entry].min[axis][lane] = child.min[axis];
                self.nodes[entry].max[axis][lane] = child.max[axis];
            }
            if child.is_leaf() {
                if child.right_or_count == UNUSED {
                    return None;
                }
                self.nodes[entry].first[lane] = child.left_or_first;
                self.nodes[entry].tags[lane] = child.right_or_count;
            } else {
                let target = u32::try_from(self.nodes.len()).ok()?;
                let child_depth = self.append(q, source_child, level + 1)?;
                self.nodes[entry].first[lane] = target;
                self.nodes[entry].tags[lane] = 0;
                depth = depth.max(1 + child_depth);
            }
        }
        Some(depth)
    }

    #[cfg(test)]
    fn validate(&self, q: &MeshQuery) {
        assert!(!self.nodes.is_empty());
        assert_eq!(std::mem::size_of::<WideNode>(), 128);
        let mut seen = vec![false; self.nodes.len()];
        let mut leaves = Vec::new();
        let mut pending = vec![(0_usize, 0_u32, 1_usize)];
        let mut maximum_depth = 0;
        while let Some((index, source, depth)) = pending.pop() {
            assert!(!seen[index], "wide hierarchy has an alias/cycle");
            seen[index] = true;
            maximum_depth = maximum_depth.max(depth);
            let node = self.nodes[index];
            // Independent breadth expansion, not the constructor's helper.
            let mut expected = vec![source];
            for _ in 0..2 {
                expected = expected
                    .into_iter()
                    .flat_map(|index| {
                        let source_node = q.bvh.nodes[index as usize];
                        if source_node.is_leaf() {
                            vec![index]
                        } else {
                            vec![source_node.left_or_first, source_node.right_or_count]
                        }
                    })
                    .collect();
            }
            for lane in 0..4 {
                if lane >= expected.len() {
                    assert_eq!(node.tags[lane], UNUSED);
                    continue;
                }
                let bound = node.bound(lane);
                let original_child = q.bvh.nodes[expected[lane] as usize];
                assert_eq!(
                    bound.min.map(f32::to_bits),
                    original_child.min.map(f32::to_bits)
                );
                assert_eq!(
                    bound.max.map(f32::to_bits),
                    original_child.max.map(f32::to_bits)
                );
                assert_eq!(bound.is_leaf(), original_child.is_leaf());
                if bound.is_leaf() {
                    assert_eq!(bound.left_or_first, original_child.left_or_first);
                    assert_eq!(bound.right_or_count, original_child.right_or_count);
                    leaves.push((bound.left_or_first, bound.count()));
                } else {
                    assert_eq!(bound.right_or_count, 0);
                    pending.push((bound.left_or_first as usize, expected[lane], depth + 1));
                }
            }
        }
        assert_eq!(self.stack_capacity, 1 + 3 * maximum_depth);
        assert!(seen.into_iter().all(|visited| visited));
        let mut original: Vec<_> = q
            .bvh
            .nodes
            .iter()
            .filter(|node| node.is_leaf())
            .map(|node| (node.left_or_first, node.count()))
            .collect();
        leaves.sort_unstable();
        original.sort_unstable();
        assert_eq!(
            leaves, original,
            "every original leaf range occurs exactly once"
        );
    }

    #[cfg(test)]
    fn run<const FULL: bool>(
        &self,
        q: &MeshQuery,
        input: PreparedBoundedRay,
    ) -> (Option<RayHit>, Work) {
        self.run_mode::<FULL, Work>(q, input)
    }

    pub(super) fn projection(
        &self,
        q: &MeshQuery,
        input: PreparedBoundedRay,
    ) -> Option<RayProjection> {
        self.run_mode::<false, NoWork>(q, input)
            .0
            .map(|hit| RayProjection {
                position: hit.position,
                distance: hit.distance,
            })
    }

    fn run_mode<const FULL: bool, O: Observe>(
        &self,
        q: &MeshQuery,
        input: PreparedBoundedRay,
    ) -> (Option<RayHit>, O) {
        if self.stack_capacity <= 16 {
            self.run_stack::<FULL, O, 16>(q, input)
        } else if self.stack_capacity <= 32 {
            self.run_stack::<FULL, O, 32>(q, input)
        } else if self.stack_capacity <= 64 {
            self.run_stack::<FULL, O, 64>(q, input)
        } else if self.stack_capacity <= 128 {
            self.run_stack::<FULL, O, 128>(q, input)
        } else {
            self.run_stack::<FULL, O, 256>(q, input)
        }
    }

    fn run_stack<const FULL: bool, O: Observe, const K: usize>(
        &self,
        q: &MeshQuery,
        input: PreparedBoundedRay,
    ) -> (Option<RayHit>, O) {
        assert!(self.stack_capacity <= K);
        let mut work = O::default();
        if input.max_distance.is_nan() || input.max_distance < 0.0 {
            return (None, work);
        }
        let traversal = input.traversal;
        let root = q.bvh.nodes[0];
        let parallel = traversal.has_parallel_axis();
        let finite = !parallel
            && (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
                .contains(&q.mesh.triangle_count())
            && traversal.finite_slab_products(root);
        let interval = |bound, limit| {
            if finite {
                traversal.bounds_interval_finite(bound, limit)
            } else if parallel {
                traversal.bounds_interval_mode::<true>(bound, limit)
            } else {
                traversal.bounds_interval_mode::<false>(bound, limit)
            }
        };
        let Some((root_near, _)) = interval(root, input.max_distance) else {
            return (None, work);
        };
        let mut stack = [(0_u32, 0_u32, 0.0_f32); K];
        stack[0] = (0, 0, root_near);
        let mut stack_len = 1;
        let mut distance = input.max_distance;
        let mut closest: Option<(u32, Vec3, bool)> = None;
        let mut projection_hit = false;
        while stack_len != 0 {
            work.event(WorkEvent::Stack(stack_len));
            stack_len -= 1;
            let (first, tag, near) = stack[stack_len];
            if near > distance {
                work.event(WorkEvent::Pruned);
                continue;
            }
            if tag & LEAF != 0 {
                work.event(WorkEvent::Leaf);
                for ordered in first as usize..first as usize + (tag & !LEAF) as usize {
                    work.event(WorkEvent::Triangle);
                    if FULL {
                        let source = q.bvh.triangle_order[ordered];
                        let Some((candidate, barycentric, front_face, _)) =
                            q.bvh.intersect_ray_triangle::<false>(
                                &q.mesh,
                                ordered,
                                traversal.ray.origin,
                                traversal.ray.direction,
                            )
                        else {
                            continue;
                        };
                        if candidate > distance {
                            continue;
                        }
                        let replace = candidate < distance
                            || closest.is_none_or(|(previous, _, _)| {
                                candidate == distance && source < previous
                            });
                        if replace {
                            distance = candidate;
                            closest = Some((source, barycentric, front_face));
                        }
                    } else {
                        let candidate = projection_distance(q, ordered, traversal);
                        let Some(candidate) = candidate else {
                            continue;
                        };
                        if candidate <= distance {
                            distance = candidate;
                            projection_hit = true;
                        }
                    }
                }
            } else {
                work.event(WorkEvent::Internal);
                let node = self.nodes[first as usize];
                let mut children = [(0_u32, 0_u32, 0.0_f32, 0_usize); 4];
                let mut child_count = 0;
                for lane in 0..4 {
                    if node.tags[lane] == UNUSED {
                        continue;
                    }
                    work.event(WorkEvent::Slab);
                    if let Some((near, _)) = interval(node.bound(lane), distance) {
                        children[child_count] = (node.first[lane], node.tags[lane], near, lane);
                        child_count += 1;
                    }
                }
                // Fixed descending near order; reverse original lane order on
                // ties so LIFO visits the earliest flattened lane first.
                children[..child_count]
                    .sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap().then_with(|| b.3.cmp(&a.3)));
                debug_assert!(stack_len + child_count <= self.stack_capacity);
                for &(first, tag, near, _) in &children[..child_count] {
                    stack[stack_len] = (first, tag, near);
                    stack_len += 1;
                }
            }
        }
        let ray = traversal.ray;
        let hit = if FULL {
            closest.map(|(triangle, barycentric, front_face)| {
                let [a, b, c] = q.mesh.triangle_vertices(triangle).map(Vec3::as_dvec3);
                RayHit {
                    triangle,
                    distance,
                    position: ray.origin + ray.direction * distance,
                    barycentric,
                    geometric_normal: (b - a).cross(c - a).normalize_or_zero().as_vec3(),
                    front_face,
                }
            })
        } else if projection_hit && distance == 0.0 {
            // Original <= replacement order can choose different signed zeros.
            // Preserve original bits by rerunning, never canonicalizing zero.
            work.event(WorkEvent::ZeroFallback);
            q.raycast_projection_prepared(input).map(|hit| RayHit {
                triangle: u32::MAX,
                distance: hit.distance,
                position: hit.position,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                front_face: false,
            })
        } else {
            projection_hit.then_some(RayHit {
                triangle: u32::MAX,
                distance,
                position: ray.origin + ray.direction * distance,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                front_face: false,
            })
        };
        (hit, work)
    }
}

fn projection_distance(q: &MeshQuery, ordered: usize, traversal: RayTraversal) -> Option<f32> {
    fn axis<const A: usize>(q: &MeshQuery, ordered: usize, traversal: RayTraversal) -> Option<f32> {
        if q.bvh.has_ray_triangle_vertices_f64() {
            q.bvh
                .intersect_ray_triangle_distance_prepared_axis_f64::<A>(
                    ordered,
                    traversal.prepared_ray,
                )
        } else {
            q.bvh.intersect_ray_triangle_distance_prepared_axis::<A>(
                &q.mesh,
                ordered,
                traversal.prepared_ray,
            )
        }
    }
    match traversal.prepared_ray.dominant_axis() {
        0 => axis::<0>(q, ordered, traversal),
        1 => axis::<1>(q, ordered, traversal),
        _ => axis::<2>(q, ordered, traversal),
    }
}

#[cfg(test)]
#[derive(Default, Debug)]
struct Work {
    child_slabs: usize,
    triangle_tests: usize,
    internal_pops: usize,
    leaf_pops: usize,
    pruned: usize,
    max_stack: usize,
    zero_fallbacks: usize,
}

enum WorkEvent {
    #[cfg_attr(not(test), allow(dead_code))] // Payload is observed only by the cfg(test) counting implementation.
    Stack(usize),
    Pruned,
    Leaf,
    Triangle,
    Internal,
    Slab,
    ZeroFallback,
}

trait Observe: Default {
    fn event(&mut self, event: WorkEvent);
}

#[cfg(test)]
impl Observe for Work {
    fn event(&mut self, event: WorkEvent) {
        match event {
            WorkEvent::Stack(depth) => self.max_stack = self.max_stack.max(depth),
            WorkEvent::Pruned => self.pruned += 1,
            WorkEvent::Leaf => self.leaf_pops += 1,
            WorkEvent::Triangle => self.triangle_tests += 1,
            WorkEvent::Internal => self.internal_pops += 1,
            WorkEvent::Slab => self.child_slabs += 1,
            WorkEvent::ZeroFallback => self.zero_fallbacks += 1,
        }
    }
}

#[derive(Default)]
struct NoWork;

impl Observe for NoWork {
    #[inline(always)]
    fn event(&mut self, _: WorkEvent) {}
}
