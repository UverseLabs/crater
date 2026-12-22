//! Production-shaped projection candidate; currently test-only, not wired publicly.
use super::four_stream_finite_slabs::finite_slab_batch;
use super::*;

struct ProjectionState<const K: usize> {
    ordinal: usize,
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
    fn start(q: &MeshQuery, input: PreparedBoundedRay, ordinal: usize) -> Option<Self> {
        if input.max_distance.is_nan() || input.max_distance < 0.0 {
            return None;
        }
        let traversal = input.traversal;
        let parallel = traversal.has_parallel_axis();
        let root = q.bvh.nodes[0];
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
        let (root_near, _) = interval?;
        debug_assert!(q.bvh.max_depth as usize + 2 <= K);
        let mut stack = [(0_u32, 0.0_f32); K];
        stack[0] = (0, root_near);
        Some(Self {
            ordinal,
            traversal,
            parallel,
            finite,
            axis: traversal.prepared_ray.dominant_axis(),
            limit: input.max_distance,
            hit: false,
            stack,
            len: 1,
        })
    }

    fn interval(&self, q: &MeshQuery, child: u32) -> Option<(f32, f32)> {
        let node = q.bvh.nodes[child as usize];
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

    // Entire original ordered leaf loop, with one dominant-axis dispatch per
    // leaf and cache dispatch constant for the WHOLE prepared parallel batch.
    fn leaf<const AXIS: usize, const CACHE: bool>(
        &mut self,
        q: &MeshQuery,
        first: usize,
        end: usize,
    ) {
        for ordered in first..end {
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
            let Some(distance) = distance else {
                continue;
            };
            if distance > self.limit {
                continue;
            }
            if distance <= self.limit {
                self.limit = distance;
                self.hit = true;
            }
        }
    }

    fn begin_step<const CACHE: bool>(&mut self, q: &MeshQuery) -> Option<(u32, u32)> {
        debug_assert!(self.len > 0);
        self.len -= 1;
        let (index, near) = self.stack[self.len];
        if near > self.limit {
            return None;
        }
        let node = q.bvh.nodes[index as usize];
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            let end = first + node.count() as usize;
            match self.axis {
                0 => self.leaf::<0, CACHE>(q, first, end),
                1 => self.leaf::<1, CACHE>(q, first, end),
                _ => self.leaf::<2, CACHE>(q, first, end),
            }
            None
        } else {
            Some((node.left_or_first, node.right_or_count))
        }
    }

    fn complete_internal(
        &mut self,
        left: u32,
        right: u32,
        left_interval: Option<(f32, f32)>,
        right_interval: Option<(f32, f32)>,
    ) {
        let mut push = |node, near| {
            debug_assert!(self.len < K);
            self.stack[self.len] = (node, near);
            self.len += 1;
        };
        match (left_interval.map(|v| v.0), right_interval.map(|v| v.0)) {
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
    }

    fn finish(&self) -> Option<RayProjection> {
        debug_assert_eq!(self.len, 0);
        self.hit.then_some(RayProjection {
            position: self.traversal.ray.origin + self.traversal.ray.direction * self.limit,
            distance: self.limit,
        })
    }
}

pub(super) fn chunk<const K: usize, const CACHE: bool>(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
    output: &mut [Option<RayProjection>],
) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert!(input.len() <= 32);
    let mut lanes: [Option<ProjectionState<K>>; 4] = std::array::from_fn(|_| None);
    let mut next = 0;
    loop {
        // Rejected starts consume source ordinals, not waves or live slots.
        for lane in &mut lanes {
            while lane.is_none() && next < input.len() {
                let ordinal = next;
                next += 1;
                *lane = ProjectionState::start(q, input[ordinal], ordinal);
                if lane.is_none() {
                    output[ordinal] = None;
                }
            }
        }
        if lanes.iter().all(Option::is_none) {
            break;
        }
        let mut children = [None; 4];
        let mut active = [false; 4];
        for i in 0..4 {
            if let Some(state) = &mut lanes[i] {
                children[i] = state.begin_step::<CACHE>(q);
                active[i] = children[i].is_some() && state.finite;
            }
        }
        // Fixed admission before timings; never vectorize one eligible job.
        let use_batch = active.iter().filter(|&&v| v).count() >= 2;
        let mut left_batch = [None; 4];
        let mut right_batch = [None; 4];
        if use_batch {
            // Seed only Copy metadata; helper sanitizes all inactive operands.
            let seed = lanes.iter().flatten().next().unwrap().traversal;
            let mut traversals = [seed; 4];
            let mut left_nodes = [PackedBvhNode::default(); 4];
            let mut right_nodes = [PackedBvhNode::default(); 4];
            let mut limits = [0.0; 4];
            for i in 0..4 {
                if active[i] {
                    let state = lanes[i].as_ref().unwrap();
                    let (left, right) = children[i].unwrap();
                    traversals[i] = state.traversal;
                    limits[i] = state.limit;
                    left_nodes[i] = q.bvh.nodes[left as usize];
                    right_nodes[i] = q.bvh.nodes[right as usize];
                }
            }
            left_batch = finite_slab_batch(traversals, left_nodes, limits, active);
            right_batch = finite_slab_batch(traversals, right_nodes, limits, active);
        }
        for i in 0..4 {
            if let Some((left, right)) = children[i] {
                let state = lanes[i].as_mut().unwrap();
                let (li, ri) = if use_batch && active[i] {
                    (left_batch[i], right_batch[i])
                } else {
                    // Mixed parallel/unproven lanes retain original arithmetic.
                    (state.interval(q, left), state.interval(q, right))
                };
                state.complete_internal(left, right, li, ri);
            }
        }
        // Do not refill between begin/complete: completed lanes release only
        // after all pending jobs in this wave have received their own results.
        for lane in &mut lanes {
            if let Some(state) = lane.as_ref()
                && state.len == 0
            {
                output[state.ordinal] = state.finish();
                *lane = None;
            }
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn parallel<const K: usize, const CACHE: bool>(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
    output: &mut [Option<RayProjection>],
    chunk_size: usize,
) {
    output
        .par_chunks_mut(chunk_size)
        .zip(input.par_chunks(chunk_size))
        .for_each(|(out, rays)| chunk::<K, CACHE>(q, rays, out));
}

// Called ONLY inside the existing >=512-ray parallel branch AND after caller
// has excluded all meshes outside the unchanged finite-root triangle range.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
pub(super) fn prepared_parallel(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
    output: &mut [Option<RayProjection>],
    chunk_size: usize,
) {
    debug_assert!(
        (FINITE_ROOT_SLAB_MIN_TRIANGLES..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
            .contains(&q.mesh.triangle_count())
    );
    let depth = q.bvh.max_depth as usize + 2;
    macro_rules! dispatch {
        ($cache:literal) => {
            if depth <= 12 {
                parallel::<12, $cache>(q, input, output, chunk_size);
            } else if depth <= 16 {
                parallel::<16, $cache>(q, input, output, chunk_size);
            } else if depth <= 32 {
                parallel::<32, $cache>(q, input, output, chunk_size);
            } else {
                parallel::<CLOSEST_POINT_STACK_CAPACITY, $cache>(q, input, output, chunk_size);
            }
        };
    }
    if q.bvh.has_ray_triangle_vertices_f64() {
        dispatch!(true);
    } else {
        dispatch!(false);
    }
}
