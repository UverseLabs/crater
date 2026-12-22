//! Test-only shared-node packet proof. Runtime trial rejected; no public wiring.
//! Only node/root/child descriptors are shared. Ray slab/triangle arithmetic,
//! ordered stacks and closest updates remain independently scalar and exact.
use super::*;

#[path = "query_coherent_head_groups.rs"]
mod head_groups;
use head_groups::HeadGroups;

use super::coherent_morton_key as morton_key;

pub(super) trait Trace {
    #[cfg(test)]
    fn event<F: FnOnce() -> Event>(&mut self, slot: usize, make: F);
}

pub(super) struct NoTrace;
impl Trace for NoTrace {
    #[cfg(test)]
    #[inline(always)]
    fn event<F: FnOnce() -> Event>(&mut self, _slot: usize, _make: F) {}
}

#[cfg(test)]
pub(super) struct Traces {
    pub(super) events: Vec<Vec<Event>>,
}
#[cfg(test)]
impl Trace for Traces {
    fn event<F: FnOnce() -> Event>(&mut self, slot: usize, make: F) {
        self.events[slot].push(make());
    }
}

macro_rules! packet_event {
    ($observer:ident, $slot:expr, $make:expr) => {{
        #[cfg(test)]
        {
            $observer.event($slot, $make);
        }
        #[cfg(not(test))]
        {
            let _ = (&mut *$observer, $slot);
        }
    }};
}

struct ProjectionState<const K: usize> {
    traversal: RayTraversal,
    parallel: bool,
    finite: bool,
    axis: usize,
    limit: f32,
    hit: bool,
    stack: [(u32, f32); K],
    len: usize,
}

impl<const K: usize> ProjectionState<K> {
    fn start<const CACHE: bool, O: Trace>(
        q: &MeshQuery,
        root: PackedBvhNode,
        input: PreparedBoundedRay,
        slot: usize,
        observer: &mut O,
    ) -> Option<Self> {
        if input.max_distance.is_nan() || input.max_distance < 0.0 {
            packet_event!(observer, slot, || Event::InvalidLimit {
                bits: input.max_distance.to_bits(),
            });
            packet_event!(observer, slot, || Event::Finish { hit: None });
            return None;
        }
        let traversal = input.traversal;
        let parallel = traversal.has_parallel_axis();
        let finite = !parallel
            && (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
                .contains(&q.mesh.triangle_count())
            && traversal.finite_slab_products(root);
        let interval = if finite {
            traversal.bounds_interval_finite(root, input.max_distance)
        } else if parallel {
            traversal.bounds_interval_mode::<true>(root, input.max_distance)
        } else {
            traversal.bounds_interval_mode::<false>(root, input.max_distance)
        };
        let axis = traversal.prepared_ray.dominant_axis();
        packet_event!(observer, slot, || Event::Dispatch {
            parallel,
            finite,
            axis,
            cache: CACHE,
            stack_capacity: K,
            root: interval_bits(interval),
        });
        let Some((near, _)) = interval else {
            packet_event!(observer, slot, || Event::Finish { hit: None });
            return None;
        };
        debug_assert!(q.bvh.max_depth as usize + 2 <= K);
        let mut stack = [(0_u32, 0.0_f32); K];
        stack[0] = (0, near);
        Some(Self {
            traversal,
            parallel,
            finite,
            axis,
            limit: input.max_distance,
            hit: false,
            stack,
            len: 1,
        })
    }

    fn interval(&self, node: PackedBvhNode) -> Option<(f32, f32)> {
        if self.finite {
            self.traversal.bounds_interval_finite(node, self.limit)
        } else if self.parallel {
            self.traversal
                .bounds_interval_mode::<true>(node, self.limit)
        } else {
            self.traversal
                .bounds_interval_mode::<false>(node, self.limit)
        }
    }

    fn pop<O: Trace>(&mut self, slot: usize, observer: &mut O) -> (u32, f32) {
        debug_assert!(self.len > 0);
        self.len -= 1;
        let (node, near) = self.stack[self.len];
        packet_event!(observer, slot, || Event::Pop {
            node,
            near: near.to_bits(),
            limit: self.limit.to_bits(),
            pending: stack_bits(&self.stack, self.len),
            closest: None,
            deferred: None,
            projection_hit: self.hit,
        });
        (node, near)
    }

    fn leaf<const AXIS: usize, const CACHE: bool, O: Trace>(
        &mut self,
        q: &MeshQuery,
        first: usize,
        end: usize,
        slot: usize,
        observer: &mut O,
    ) {
        for ordered in first..end {
            #[cfg(test)]
            let before = self.limit.to_bits();
            let distance = if CACHE {
                q.bvh
                    .intersect_ray_triangle_distance_prepared_axis_f64::<AXIS>(
                        ordered,
                        self.traversal.prepared_ray,
                    )
            } else {
                q.bvh.intersect_ray_triangle_distance_prepared_axis::<AXIS>(
                    &q.mesh,
                    ordered,
                    self.traversal.prepared_ray,
                )
            };
            #[cfg(test)]
            let mut replacement = false;
            if let Some(distance) = distance {
                let rejected = distance > self.limit;
                if !rejected && distance <= self.limit {
                    self.limit = distance;
                    self.hit = true;
                    #[cfg(test)]
                    {
                        replacement = true;
                    }
                }
            }
            packet_event!(observer, slot, || Event::Triangle {
                ordered,
                limit_before: before,
                distance: distance.map(f32::to_bits),
                replacement,
                limit_after: self.limit.to_bits(),
                candidate: None,
            });
        }
    }

    fn children<O: Trace>(
        &mut self,
        left: u32,
        right: u32,
        li: Option<(f32, f32)>,
        ri: Option<(f32, f32)>,
        slot: usize,
        observer: &mut O,
    ) {
        let mut push = |node, near| {
            debug_assert!(self.len < K);
            self.stack[self.len] = (node, near);
            self.len += 1;
        };
        match (li.map(|v| v.0), ri.map(|v| v.0)) {
            (Some(a), Some(b)) if a <= b => {
                push(right, b);
                push(left, a);
            }
            (Some(a), Some(b)) => {
                push(left, a);
                push(right, b);
            }
            (Some(a), None) => push(left, a),
            (None, Some(b)) => push(right, b),
            (None, None) => {}
        }
        packet_event!(observer, slot, || Event::Children {
            left,
            right,
            left_interval: interval_bits(li),
            right_interval: interval_bits(ri),
            pending_after: stack_bits(&self.stack, self.len),
        });
    }

    fn finish<O: Trace>(&self, slot: usize, observer: &mut O) -> Option<RayProjection> {
        debug_assert_eq!(self.len, 0);
        let hit = self.hit.then_some(RayProjection {
            position: self.traversal.ray.origin + self.traversal.ray.direction * self.limit,
            distance: self.limit,
        });
        packet_event!(observer, slot, || Event::Finish {
            hit: hit_bits(hit.map(|p| RayHit {
                triangle: u32::MAX,
                position: p.position,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                distance: p.distance,
                front_face: false,
            })),
        });
        hit
    }
}

fn queue_next<const K: usize, O: Trace>(
    state: &mut ProjectionState<K>,
    slot: usize,
    groups: &mut HeadGroups,
    output: &mut [Option<RayProjection>],
    observer: &mut O,
) {
    // Match the census: prune BEFORE sharing/fetching an actual node. These
    // skipped pops remain in exact per-ray event order, and are never fabricated
    // as shared descriptor accesses. No other ray can mutate this ray's limit.
    while state.len > 0 {
        let (node, near) = state.stack[state.len - 1];
        if near > state.limit {
            let actual = state.pop(slot, observer);
            debug_assert_eq!(actual.0, node);
            packet_event!(observer, slot, || Event::Pruned);
        } else {
            groups.insert(slot, node);
            return;
        }
    }
    output[slot] = state.finish(slot, observer);
}

pub(super) fn chunk<const K: usize, const CACHE: bool, O: Trace>(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
    output: &mut [Option<RayProjection>],
    observer: &mut O,
) {
    assert_eq!(input.len(), output.len());
    assert!(input.len() <= 32);
    output.fill(None);
    let root = q.bvh.nodes[0];
    let mut states: [Option<ProjectionState<K>>; 32] = std::array::from_fn(|_| None);
    let mut groups = HeadGroups::default();
    for (slot, &ray) in input.iter().enumerate() {
        states[slot] = ProjectionState::start::<CACHE, O>(q, root, ray, slot, observer);
        if let Some(state) = states[slot].as_mut() {
            queue_next(state, slot, &mut groups, output, observer);
        }
    }
    while let Some((index, mut mask)) = groups.take() {
        // THE materially different work: one actual common descriptor fetch,
        // and one child-descriptor pair, rather than independently gathered nodes.
        let node = q.bvh.nodes[index as usize];
        let children = if node.is_leaf() {
            None
        } else {
            Some((
                q.bvh.nodes[node.left_or_first as usize],
                q.bvh.nodes[node.right_or_count as usize],
            ))
        };
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let state = states[slot].as_mut().expect("group slot owns a live state");
            let (actual_index, near) = state.pop(slot, observer);
            debug_assert_eq!(actual_index, index);
            let pruned = near > state.limit;
            debug_assert!(!pruned);
            if let Some((left_node, right_node)) = children {
                // Explicit left-before-right slab evaluation, original own limit.
                let li = state.interval(left_node);
                let ri = state.interval(right_node);
                state.children(
                    node.left_or_first,
                    node.right_or_count,
                    li,
                    ri,
                    slot,
                    observer,
                );
            } else {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                match state.axis {
                    0 => state.leaf::<0, CACHE, O>(q, first, end, slot, observer),
                    1 => state.leaf::<1, CACHE, O>(q, first, end, slot, observer),
                    _ => state.leaf::<2, CACHE, O>(q, first, end, slot, observer),
                }
            }
            queue_next(state, slot, &mut groups, output, observer);
        }
    }
    debug_assert!(states.iter().flatten().all(|state| state.len == 0));
}

// Fixed policy identical to the accepted structural feasibility source. Keep
// preparation, sorting, reordered input, temporary output AND scatter inside
// every fresh prepared-call clock; do not put them in PreparedRayBatch::new.
fn ordered_float_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn ray_key(input: PreparedBoundedRay) -> u128 {
    let ray = input.traversal.ray;
    let coordinates = [
        ray.origin.x,
        ray.origin.y,
        ray.origin.z,
        ray.direction.x,
        ray.direction.y,
        ray.direction.z,
    ]
    .map(|value| (ordered_float_bits(value) >> 16) as u16);
    morton_key::interleave(coordinates)
}

fn parallel<const K: usize, const CACHE: bool>(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
    output: &mut [Option<RayProjection>],
) {
    output
        .par_chunks_mut(32)
        .zip(input.par_chunks(32))
        .for_each(|(out, rays)| chunk::<K, CACHE, NoTrace>(q, rays, out, &mut NoTrace));
}

pub(super) fn fresh_prepared_parallel(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
    output: &mut Vec<Option<RayProjection>>,
) {
    let mut keys: Vec<_> = input
        .iter()
        .copied()
        .enumerate()
        .map(|(ordinal, input)| (ray_key(input), ordinal))
        .collect();
    keys.sort_unstable();
    let reordered: Vec<_> = keys.iter().map(|&(_, ordinal)| input[ordinal]).collect();
    let mut temporary = vec![None; input.len()];
    let depth = q.bvh.max_depth as usize + 2;
    macro_rules! dispatch {
        ($cache:literal) => {
            if depth <= 12 {
                parallel::<12, $cache>(q, &reordered, &mut temporary);
            } else if depth <= 16 {
                parallel::<16, $cache>(q, &reordered, &mut temporary);
            } else if depth <= 32 {
                parallel::<32, $cache>(q, &reordered, &mut temporary);
            } else {
                parallel::<CLOSEST_POINT_STACK_CAPACITY, $cache>(q, &reordered, &mut temporary);
            }
        };
    }
    if q.bvh.has_ray_triangle_vertices_f64() {
        dispatch!(true);
    } else {
        dispatch!(false);
    }
    output.resize(input.len(), None);
    for ((_, ordinal), projection) in keys.into_iter().zip(temporary) {
        output[ordinal] = projection;
    }
}
