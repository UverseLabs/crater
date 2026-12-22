//! Test-only independent scalar ray streams; no production SIMD/runtime change.
//! Original traversal source is frozen at 52b7f924 (unchanged from 4e98a807).
//! Per-ray trace parity and occupancy diagnostics are not performance results.
use super::*;

#[cfg(not(target_arch = "wasm32"))]
#[path = "query_coherent_morton_key.rs"]
mod coherent_morton_key;
#[cfg(not(target_arch = "wasm32"))]
#[path = "query_coherent_packet.rs"]
mod coherent_packet;

#[path = "query_four_stream_reference.rs"]
mod frozen_reference;

#[path = "query_four_stream_tests.rs"]
mod tests;

#[path = "query_four_stream_simd_slabs.rs"]
mod simd_slabs;

#[derive(Clone, Debug, PartialEq, Eq)]
struct HitBits {
    triangle: u32,
    distance: u32,
    position: [u32; 3],
    barycentric: [u32; 3],
    normal: [u32; 3],
    front_face: bool,
}

fn hit_bits(hit: Option<RayHit>) -> Option<HitBits> {
    hit.map(|h| HitBits {
        triangle: h.triangle,
        distance: h.distance.to_bits(),
        position: h.position.to_array().map(f32::to_bits),
        barycentric: h.barycentric.to_array().map(f32::to_bits),
        normal: h.geometric_normal.to_array().map(f32::to_bits),
        front_face: h.front_face,
    })
}

type IntervalBits = Option<(u32, u32)>;
fn interval_bits(value: Option<(f32, f32)>) -> IntervalBits {
    value.map(|(near, far)| (near.to_bits(), far.to_bits()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    InvalidLimit {
        bits: u32,
    },
    Dispatch {
        parallel: bool,
        finite: bool,
        axis: usize,
        cache: bool,
        stack_capacity: usize,
        root: IntervalBits,
    },
    Pop {
        node: u32,
        near: u32,
        limit: u32,
        pending: Vec<(u32, u32)>,
        closest: Option<HitBits>,
        deferred: Option<(u32, [u32; 3], bool)>,
        projection_hit: bool,
    },
    Pruned,
    Triangle {
        ordered: usize,
        limit_before: u32,
        distance: Option<u32>,
        replacement: bool,
        limit_after: u32,
        candidate: Option<HitBits>,
    },
    Children {
        left: u32,
        right: u32,
        left_interval: IntervalBits,
        right_interval: IntervalBits,
        pending_after: Vec<(u32, u32)>,
    },
    Finish {
        hit: Option<HitBits>,
    },
}

#[derive(Default, Debug)]
struct Occupancy {
    // One bucket for each 0..=4 actual internal nodes serviced in one wave.
    internal_nodes_per_wave: [usize; 5],
    finite_internal_nodes_per_wave: [usize; 5],
    live_streams_per_wave: [usize; 5],
    refills: usize,
    completed_rays: usize,
    node_steps: usize,
    maximum_stack_depth: usize,
    batched_child_requests: usize,
    batched_active_children: usize,
}

struct State<const K: usize> {
    ordinal: usize,
    ray: Ray,
    traversal: RayTraversal,
    parallel: bool,
    finite: bool,
    axis: usize,
    cache: bool,
    closest: Option<RayHit>,
    deferred: Option<(u32, Vec3, bool)>,
    projection_hit: bool,
    limit: f32,
    stack: [(u32, f32); K],
    len: usize,
}

fn stack_bits<const K: usize>(stack: &[(u32, f32); K], len: usize) -> Vec<(u32, u32)> {
    stack[..len]
        .iter()
        .map(|&(node, near)| (node, near.to_bits()))
        .collect()
}

impl<const K: usize> State<K> {
    fn start<const COMPUTE_NORMAL: bool, const FINALIZE_NORMAL: bool>(
        q: &MeshQuery,
        input: PreparedBoundedRay,
        ordinal: usize,
        trace: &mut Vec<Event>,
    ) -> Option<Self> {
        if input.max_distance.is_nan() || input.max_distance < 0.0 {
            trace.push(Event::InvalidLimit {
                bits: input.max_distance.to_bits(),
            });
            trace.push(Event::Finish { hit: None });
            return None;
        }
        let traversal = input.traversal;
        let parallel = traversal.has_parallel_axis();
        let projection_mode = !COMPUTE_NORMAL && !FINALIZE_NORMAL;
        let axis = if projection_mode {
            traversal.prepared_ray.dominant_axis()
        } else {
            3
        };
        let cache = projection_mode && q.bvh.has_ray_triangle_vertices_f64();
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
        trace.push(Event::Dispatch {
            parallel,
            finite,
            axis,
            cache,
            stack_capacity: K,
            root: interval_bits(interval),
        });
        let Some((root_near, _)) = interval else {
            trace.push(Event::Finish { hit: None });
            return None;
        };
        assert!(q.bvh.max_depth as usize + 2 <= K);
        let mut stack = [(0_u32, 0.0_f32); K];
        stack[0] = (0, root_near);
        Some(Self {
            ordinal,
            ray: traversal.ray,
            traversal,
            parallel,
            finite,
            axis,
            cache,
            closest: None,
            deferred: None,
            projection_hit: false,
            limit: input.max_distance,
            stack,
            len: 1,
        })
    }

    fn child_interval(&self, q: &MeshQuery, child: u32) -> Option<(f32, f32)> {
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

    fn projection_distance(&self, q: &MeshQuery, ordered: usize) -> Option<f32> {
        macro_rules! call {
            ($axis:literal) => {
                if self.cache {
                    q.bvh
                        .intersect_ray_triangle_distance_prepared_axis_f64::<$axis>(
                            ordered,
                            self.traversal.prepared_ray,
                        )
                } else {
                    q.bvh
                        .intersect_ray_triangle_distance_prepared_axis::<$axis>(
                            &q.mesh,
                            ordered,
                            self.traversal.prepared_ray,
                        )
                }
            };
        }
        match self.axis {
            0 => call!(0),
            1 => call!(1),
            _ => call!(2),
        }
    }

    // Exactly one original stack pop; a leaf's entire ordered loop is atomic.
    // Return internal children for deferred wave-wide evaluation. Per-ray
    // state remains unchanged until complete_internal pushes those children.
    fn begin_step<const COMPUTE_NORMAL: bool, const FINALIZE_NORMAL: bool>(
        &mut self,
        q: &MeshQuery,
        trace: &mut Vec<Event>,
    ) -> Option<(u32, u32)> {
        assert!(self.len > 0);
        self.len -= 1;
        let (index, near) = self.stack[self.len];
        trace.push(Event::Pop {
            node: index,
            near: near.to_bits(),
            limit: self.limit.to_bits(),
            pending: stack_bits(&self.stack, self.len),
            closest: hit_bits(self.closest),
            deferred: self.deferred.map(|(id, barycentric, front)| {
                (id, barycentric.to_array().map(f32::to_bits), front)
            }),
            projection_hit: self.projection_hit,
        });
        if near > self.limit {
            trace.push(Event::Pruned);
            return None;
        }
        let node = q.bvh.nodes[index as usize];
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            let end = first + node.count() as usize;
            for ordered in first..end {
                let before = self.limit.to_bits();
                if !COMPUTE_NORMAL && !FINALIZE_NORMAL {
                    let distance = self.projection_distance(q, ordered);
                    let mut replacement = false;
                    if let Some(distance) = distance {
                        // Preserve both original comparisons, including NaN routing.
                        let rejected = distance > self.limit;
                        if !rejected && distance <= self.limit {
                            self.limit = distance;
                            self.projection_hit = true;
                            replacement = true;
                        }
                    }
                    trace.push(Event::Triangle {
                        ordered,
                        limit_before: before,
                        distance: distance.map(f32::to_bits),
                        replacement,
                        limit_after: self.limit.to_bits(),
                        candidate: None,
                    });
                    continue;
                }
                let triangle = q.bvh.triangle_order[ordered];
                let result = q.bvh.intersect_ray_triangle::<COMPUTE_NORMAL>(
                    &q.mesh,
                    ordered,
                    self.ray.origin,
                    self.ray.direction,
                );
                let mut replacement = false;
                let mut candidate = None;
                if let Some((distance, barycentric, front_face, geometric_normal)) = result {
                    let hit = RayHit {
                        triangle,
                        position: self.ray.origin + self.ray.direction * distance,
                        barycentric,
                        geometric_normal,
                        distance,
                        front_face,
                    };
                    candidate = hit_bits(Some(hit));
                    let rejected = distance > self.limit;
                    if !rejected {
                        replacement = distance < self.limit
                            || if COMPUTE_NORMAL {
                                self.closest.as_ref().is_none_or(|hit| {
                                    distance == hit.distance && triangle < hit.triangle
                                })
                            } else {
                                self.deferred.is_none_or(|(closest_triangle, _, _)| {
                                    distance == self.limit && triangle < closest_triangle
                                })
                            };
                        if replacement {
                            self.limit = distance;
                            if COMPUTE_NORMAL {
                                self.closest = Some(hit);
                            } else {
                                self.deferred = Some((triangle, barycentric, front_face));
                            }
                        }
                    }
                }
                trace.push(Event::Triangle {
                    ordered,
                    limit_before: before,
                    distance: result.map(|r| r.0.to_bits()),
                    replacement,
                    limit_after: self.limit.to_bits(),
                    candidate,
                });
            }
            return None;
        }
        Some((node.left_or_first, node.right_or_count))
    }

    fn complete_internal(
        &mut self,
        left: u32,
        right: u32,
        left_interval: Option<(f32, f32)>,
        right_interval: Option<(f32, f32)>,
        trace: &mut Vec<Event>,
    ) {
        let left_near = left_interval.map(|v| v.0);
        let right_near = right_interval.map(|v| v.0);
        let mut push = |node, near| {
            assert!(self.len < K);
            self.stack[self.len] = (node, near);
            self.len += 1;
        };
        match (left_near, right_near) {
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
        trace.push(Event::Children {
            left,
            right,
            left_interval: interval_bits(left_interval),
            right_interval: interval_bits(right_interval),
            pending_after: stack_bits(&self.stack, self.len),
        });
    }

    fn step<const COMPUTE_NORMAL: bool, const FINALIZE_NORMAL: bool>(
        &mut self,
        q: &MeshQuery,
        trace: &mut Vec<Event>,
    ) -> bool {
        let Some((left, right)) = self.begin_step::<COMPUTE_NORMAL, FINALIZE_NORMAL>(q, trace)
        else {
            return false;
        };
        let left_interval = self.child_interval(q, left);
        let right_interval = self.child_interval(q, right);
        self.complete_internal(left, right, left_interval, right_interval, trace);
        true
    }

    fn finish<const COMPUTE_NORMAL: bool, const FINALIZE_NORMAL: bool>(
        &self,
        q: &MeshQuery,
        trace: &mut Vec<Event>,
    ) -> Option<RayHit> {
        assert_eq!(self.len, 0);
        let hit = if !COMPUTE_NORMAL && !FINALIZE_NORMAL {
            self.projection_hit.then_some(RayHit {
                triangle: u32::MAX,
                position: self.ray.origin + self.ray.direction * self.limit,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                distance: self.limit,
                front_face: false,
            })
        } else if !COMPUTE_NORMAL {
            self.deferred.map(|(triangle, barycentric, front_face)| {
                let geometric_normal = if FINALIZE_NORMAL {
                    let [a, b, c] = q.mesh.triangle_vertices(triangle).map(Vec3::as_dvec3);
                    (b - a).cross(c - a).normalize_or_zero().as_vec3()
                } else {
                    Vec3::ZERO
                };
                RayHit {
                    triangle,
                    position: self.ray.origin + self.ray.direction * self.limit,
                    barycentric,
                    geometric_normal,
                    distance: self.limit,
                    front_face,
                }
            })
        } else {
            self.closest
        };
        trace.push(Event::Finish { hit: hit_bits(hit) });
        hit
    }
}

// Diagnostic only: run one <=32-ray source chunk, with no Rayon or clocks.
// Root calls this per existing chunk; this does not alter production scheduling.
fn chunk<const K: usize, const CN: bool, const FN: bool>(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
) -> (Vec<Option<RayHit>>, Vec<Vec<Event>>, Occupancy) {
    chunk_mode::<K, CN, FN, false>(q, input)
}

fn chunk_mode<const K: usize, const CN: bool, const FN: bool, const VECTOR: bool>(
    q: &MeshQuery,
    input: &[PreparedBoundedRay],
) -> (Vec<Option<RayHit>>, Vec<Vec<Event>>, Occupancy) {
    assert!(input.len() <= 32);
    let depth = q.bvh.max_depth as usize + 2;
    let selected_capacity = if depth <= 12 {
        12
    } else if depth <= 16 {
        16
    } else if depth <= 32 {
        32
    } else {
        CLOSEST_POINT_STACK_CAPACITY
    };
    assert_eq!(
        K, selected_capacity,
        "use the original public depth-selected stack capacity"
    );
    let mut output = vec![None; input.len()];
    let mut traces = vec![Vec::new(); input.len()];
    let mut occupancy = Occupancy::default();
    let mut lanes: [Option<State<K>>; 4] = std::array::from_fn(|_| None);
    let mut next = 0;
    loop {
        for lane in &mut lanes {
            while lane.is_none() && next < input.len() {
                let ordinal = next;
                next += 1;
                *lane = State::start::<CN, FN>(q, input[ordinal], ordinal, &mut traces[ordinal]);
                occupancy.refills += 1;
                if lane.is_none() {
                    occupancy.completed_rays += 1;
                }
            }
        }
        let live = lanes.iter().filter(|lane| lane.is_some()).count();
        if live == 0 {
            break;
        }
        occupancy.live_streams_per_wave[live] += 1;
        let mut internal = 0;
        let mut finite_internal = 0;
        if VECTOR {
            let mut children = [None; 4];
            let mut active = [false; 4];
            for (i, lane) in lanes.iter_mut().enumerate() {
                let Some(state) = lane.as_mut() else {
                    continue;
                };
                occupancy.node_steps += 1;
                occupancy.maximum_stack_depth = occupancy.maximum_stack_depth.max(state.len);
                children[i] = state.begin_step::<CN, FN>(q, &mut traces[state.ordinal]);
                internal += usize::from(children[i].is_some());
                active[i] = children[i].is_some() && state.finite;
                finite_internal += usize::from(active[i]);
            }
            // Fixed before timing: fewer than two eligible jobs use the
            // existing scalar helpers instead of an underfilled SIMD batch.
            let use_batch = active.iter().filter(|&&a| a).count() >= 2;
            let mut left_intervals = [None; 4];
            let mut right_intervals = [None; 4];
            if use_batch {
                let seed = lanes
                    .iter()
                    .flatten()
                    .next()
                    .expect("nonempty wave")
                    .traversal;
                let mut traversals = [seed; 4];
                let mut left_nodes = [PackedBvhNode::default(); 4];
                let mut right_nodes = [PackedBvhNode::default(); 4];
                let mut limits = [0.0; 4];
                for (i, state) in lanes.iter().enumerate() {
                    if active[i] {
                        let state = state.as_ref().expect("active state");
                        let (left, right) = children[i].expect("active internal node");
                        traversals[i] = state.traversal;
                        left_nodes[i] = q.bvh.nodes[left as usize];
                        right_nodes[i] = q.bvh.nodes[right as usize];
                        limits[i] = state.limit;
                    }
                }
                left_intervals =
                    simd_slabs::finite_slab_batch(traversals, left_nodes, limits, active);
                right_intervals =
                    simd_slabs::finite_slab_batch(traversals, right_nodes, limits, active);
                occupancy.batched_child_requests += 2;
                occupancy.batched_active_children += 2 * finite_internal;
            }
            for (i, state) in lanes.iter_mut().enumerate() {
                let Some((left, right)) = children[i] else {
                    continue;
                };
                let state = state.as_mut().expect("pending internal state");
                let (left_interval, right_interval) = if use_batch && active[i] {
                    (left_intervals[i], right_intervals[i])
                } else {
                    (
                        state.child_interval(q, left),
                        state.child_interval(q, right),
                    )
                };
                state.complete_internal(
                    left,
                    right,
                    left_interval,
                    right_interval,
                    &mut traces[state.ordinal],
                );
            }
        } else {
            for lane in &mut lanes {
                let Some(state) = lane.as_mut() else {
                    continue;
                };
                occupancy.node_steps += 1;
                occupancy.maximum_stack_depth = occupancy.maximum_stack_depth.max(state.len);
                let did_internal = state.step::<CN, FN>(q, &mut traces[state.ordinal]);
                occupancy.maximum_stack_depth = occupancy.maximum_stack_depth.max(state.len);
                internal += usize::from(did_internal);
                finite_internal += usize::from(did_internal && state.finite);
            }
        }
        // Finalization is local to each ray. Its position within the global
        // interleaving is not observable by another immutable query state.
        for lane in &mut lanes {
            let Some(state) = lane.as_mut() else {
                continue;
            };
            occupancy.maximum_stack_depth = occupancy.maximum_stack_depth.max(state.len);
            if state.len == 0 {
                output[state.ordinal] = state.finish::<CN, FN>(q, &mut traces[state.ordinal]);
                occupancy.completed_rays += 1;
                *lane = None;
            }
        }
        occupancy.internal_nodes_per_wave[internal] += 1;
        occupancy.finite_internal_nodes_per_wave[finite_internal] += 1;
    }
    assert_eq!(next, input.len());
    assert_eq!(occupancy.completed_rays, input.len());
    (output, traces, occupancy)
}
