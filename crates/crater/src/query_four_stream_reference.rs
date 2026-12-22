// Source-only frozen reference against query.rs at parent 52b7f924938cc1beb37eeacc5704d66eb622532e.
// Test-only independent monolithic reference, child of query_four_stream_trial.rs.
// Shares Event, HitBits and raw-bit serialization helpers via super, never State.
// See .local/ray-four-stream-frozen-oracle-binding.md for exact source hashes.
use super::*;

#[derive(Clone, Copy)]
struct FourStreamFrozenRayTraversal {
    ray: Ray,
    inverse_direction: Vec3,
    parallel_axes: [bool; 3],
    prepared_ray: crate::ray_triangle::PreparedRay,
}

impl FourStreamFrozenRayTraversal {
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

    #[allow(dead_code)] // Copied original convenience wrapper; dispatch uses explicit modes.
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

impl FourStreamFrozenRayTraversal {
    // Projection preparation is copied field-for-field, never reclassified or recomputed.
    fn from_prepared(t: RayTraversal) -> Self {
        Self {
            ray: t.ray,
            inverse_direction: t.inverse_direction,
            parallel_axes: t.parallel_axes,
            prepared_ray: t.prepared_ray,
        }
    }
}

fn four_stream_frozen_selected_capacity(q: &MeshQuery) -> usize {
    if q.bvh.max_depth as usize + 2 <= 12 {
        12
    } else if q.bvh.max_depth as usize + 2 <= 16 {
        16
    } else if q.bvh.max_depth as usize + 2 <= 32 {
        32
    } else {
        CLOSEST_POINT_STACK_CAPACITY
    }
}

/// Independent full traversal; K validates the same original dispatch used by the trial.
/// Shares only trace types/bit serializers and source triangle kernels with its parent.
pub(super) fn run<const K: usize, const CN: bool, const FN: bool>(
    q: &MeshQuery,
    input: PreparedBoundedRay,
) -> (Option<RayHit>, Vec<Event>) {
    assert_eq!(
        K,
        four_stream_frozen_selected_capacity(q),
        "oracle must use original depth-selected capacity"
    );
    let mut trace = Vec::new();
    let hit = if CN {
        // The actual public full-hit source dispatch is true,true,axis3,cachefalse.
        // FN is immaterial when CN=true; don't invent a projection-axis full-hit lane.
        q.four_stream_frozen_raycast_max(input.traversal.ray, input.max_distance, &mut trace)
    } else if FN {
        q.four_stream_frozen_raycast_max_deferred_normal(
            input.traversal.ray,
            input.max_distance,
            &mut trace,
        )
    } else {
        // Preserve the copied public compact dispatch and its mapping, then restore
        // the exact same sentinel fields emitted by its original private kernel.
        q.four_stream_frozen_raycast_projection_prepared(input, &mut trace)
            .map(|p| RayHit {
                triangle: u32::MAX,
                position: p.position,
                distance: p.distance,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                front_face: false,
            })
    };
    trace.push(Event::Finish { hit: hit_bits(hit) });
    (hit, trace)
}

#[allow(dead_code)]
impl MeshQuery {
    fn four_stream_frozen_raycast_max(
        &self,
        ray: Ray,
        max_distance: f32,
        trace: &mut Vec<Event>,
    ) -> Option<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            trace.push(Event::InvalidLimit {
                bits: max_distance.to_bits(),
            });
            return None;
        }
        let traversal = FourStreamFrozenRayTraversal::new(ray);
        if traversal.has_parallel_axis() {
            self.four_stream_frozen_raycast_max_with_traversal::<true, true, true, 3, false>(
                ray,
                max_distance,
                traversal,
                trace,
            )
        } else {
            self.four_stream_frozen_raycast_max_with_traversal::<false, true, true, 3, false>(
                ray,
                max_distance,
                traversal,
                trace,
            )
        }
    }

    fn four_stream_frozen_raycast_max_deferred_normal(
        &self,
        ray: Ray,
        max_distance: f32,
        trace: &mut Vec<Event>,
    ) -> Option<RayHit> {
        if max_distance.is_nan() || max_distance < 0.0 {
            trace.push(Event::InvalidLimit {
                bits: max_distance.to_bits(),
            });
            return None;
        }
        let traversal = FourStreamFrozenRayTraversal::new(ray);
        if traversal.has_parallel_axis() {
            self.four_stream_frozen_raycast_max_with_traversal::<true, false, true, 3, false>(
                ray,
                max_distance,
                traversal,
                trace,
            )
        } else {
            self.four_stream_frozen_raycast_max_with_traversal::<false, false, true, 3, false>(
                ray,
                max_distance,
                traversal,
                trace,
            )
        }
    }

    fn four_stream_frozen_raycast_projection_max(
        &self,
        ray: Ray,
        max_distance: f32,
        trace: &mut Vec<Event>,
    ) -> Option<RayProjection> {
        if max_distance.is_nan() || max_distance < 0.0 {
            trace.push(Event::InvalidLimit {
                bits: max_distance.to_bits(),
            });
            return None;
        }
        let traversal = FourStreamFrozenRayTraversal::new(ray);
        self.four_stream_frozen_raycast_projection_with_traversal(traversal, max_distance, trace)
    }

    fn four_stream_frozen_raycast_projection_with_traversal(
        &self,
        traversal: FourStreamFrozenRayTraversal,
        max_distance: f32,
        trace: &mut Vec<Event>,
    ) -> Option<RayProjection> {
        match traversal.prepared_ray.dominant_axis() {
            0 => self.four_stream_frozen_raycast_projection_with_traversal_axis::<0>(
                traversal,
                max_distance,
                trace,
            ),
            1 => self.four_stream_frozen_raycast_projection_with_traversal_axis::<1>(
                traversal,
                max_distance,
                trace,
            ),
            _ => self.four_stream_frozen_raycast_projection_with_traversal_axis::<2>(
                traversal,
                max_distance,
                trace,
            ),
        }
    }

    fn four_stream_frozen_raycast_projection_with_traversal_axis<const RAY_AXIS: usize>(
        &self,
        traversal: FourStreamFrozenRayTraversal,
        max_distance: f32,
        trace: &mut Vec<Event>,
    ) -> Option<RayProjection> {
        if self.bvh.has_ray_triangle_vertices_f64() {
            self.four_stream_frozen_raycast_projection_with_traversal_axis_cache::<RAY_AXIS, true>(
                traversal,
                max_distance,
                trace,
            )
        } else {
            self.four_stream_frozen_raycast_projection_with_traversal_axis_cache::<RAY_AXIS, false>(
                traversal,
                max_distance,
                trace,
            )
        }
    }

    fn four_stream_frozen_raycast_projection_with_traversal_axis_cache<
        const RAY_AXIS: usize,
        const CACHE_F64_VERTICES: bool,
    >(
        &self,
        traversal: FourStreamFrozenRayTraversal,
        max_distance: f32,
        trace: &mut Vec<Event>,
    ) -> Option<RayProjection> {
        let ray = traversal.ray;
        let hit = if traversal.has_parallel_axis() {
            self.four_stream_frozen_raycast_max_with_traversal::<true, false, false, RAY_AXIS, CACHE_F64_VERTICES>(
                ray,
                max_distance,
                traversal,
             trace)
        } else {
            self.four_stream_frozen_raycast_max_with_traversal::<false, false, false, RAY_AXIS, CACHE_F64_VERTICES>(
                ray,
                max_distance,
                traversal,
             trace)
        }?;
        Some(RayProjection {
            position: hit.position,
            distance: hit.distance,
        })
    }

    fn four_stream_frozen_raycast_projection_prepared(
        &self,
        ray: PreparedBoundedRay,
        trace: &mut Vec<Event>,
    ) -> Option<RayProjection> {
        if ray.max_distance.is_nan() || ray.max_distance < 0.0 {
            trace.push(Event::InvalidLimit {
                bits: ray.max_distance.to_bits(),
            });
            return None;
        }
        self.four_stream_frozen_raycast_projection_with_traversal(
            FourStreamFrozenRayTraversal::from_prepared(ray.traversal),
            ray.max_distance,
            trace,
        )
    }

    fn four_stream_frozen_raycast_max_with_traversal<
        const CHECK_PARALLEL: bool,
        const COMPUTE_NORMAL: bool,
        const FINALIZE_NORMAL: bool,
        const RAY_AXIS: usize,
        const CACHE_F64_VERTICES: bool,
    >(
        &self,
        ray: Ray,
        max_distance: f32,
        traversal: FourStreamFrozenRayTraversal,
        trace: &mut Vec<Event>,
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
            let interval = traversal.bounds_interval_finite(root, max_distance);
            trace.push(Event::Dispatch {
                parallel: CHECK_PARALLEL,
                finite: true,
                axis: RAY_AXIS,
                cache: CACHE_F64_VERTICES,
                stack_capacity: four_stream_frozen_selected_capacity(self),
                root: interval_bits(interval),
            });
            let (root_near, _) = interval?;
            return self
                .four_stream_frozen_raycast_max_from_root::<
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
                 trace);
        }
        let interval = traversal.bounds_interval_mode::<CHECK_PARALLEL>(root, max_distance);
        trace.push(Event::Dispatch {
            parallel: CHECK_PARALLEL,
            finite: false,
            axis: RAY_AXIS,
            cache: CACHE_F64_VERTICES,
            stack_capacity: four_stream_frozen_selected_capacity(self),
            root: interval_bits(interval),
        });
        let (root_near, _) = interval?;
        self.four_stream_frozen_raycast_max_from_root::<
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
         trace)
    }

    fn four_stream_frozen_raycast_max_from_root<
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
        traversal: FourStreamFrozenRayTraversal,
        root_near: f32,
        trace: &mut Vec<Event>,
    ) -> Option<RayHit> {
        if self.bvh.max_depth as usize + 2 <= 12 {
            self.four_stream_frozen_raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                12,
            >(ray, max_distance, traversal, root_near, trace)
        } else if self.bvh.max_depth as usize + 2 <= 16 {
            self.four_stream_frozen_raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                16,
            >(ray, max_distance, traversal, root_near, trace)
        } else if self.bvh.max_depth as usize + 2 <= 32 {
            self.four_stream_frozen_raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                32,
            >(ray, max_distance, traversal, root_near, trace)
        } else {
            self.four_stream_frozen_raycast_max_from_root_with_stack::<
                CHECK_PARALLEL,
                COMPUTE_NORMAL,
                FINALIZE_NORMAL,
                FINITE_SLABS,
                RAY_AXIS,
                CACHE_F64_VERTICES,
                CLOSEST_POINT_STACK_CAPACITY,
            >(ray, max_distance, traversal, root_near, trace)
        }
    }

    fn four_stream_frozen_raycast_max_from_root_with_stack<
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
        traversal: FourStreamFrozenRayTraversal,
        root_near: f32,
        trace: &mut Vec<Event>,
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
            trace.push(Event::Pop {
                node: index,
                near: near.to_bits(),
                limit: closest_distance.to_bits(),
                pending: stack_bits(&stack, stack_len),
                closest: hit_bits(closest),
                deferred: deferred_closest.map(|(id, barycentric, front)| {
                    (id, barycentric.to_array().map(f32::to_bits), front)
                }),
                projection_hit,
            });
            if near > closest_distance {
                trace.push(Event::Pruned);
                continue;
            }
            let node = self.bvh.nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                let end = first + node.count() as usize;
                for ordered_triangle in first..end {
                    let trace_limit_before = closest_distance.to_bits();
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
                            trace.push(Event::Triangle {
                                ordered: ordered_triangle,
                                limit_before: trace_limit_before,
                                distance: None,
                                replacement: false,
                                limit_after: closest_distance.to_bits(),
                                candidate: None,
                            });
                            continue;
                        };
                        if distance > closest_distance {
                            trace.push(Event::Triangle {
                                ordered: ordered_triangle,
                                limit_before: trace_limit_before,
                                distance: Some(distance.to_bits()),
                                replacement: false,
                                limit_after: closest_distance.to_bits(),
                                candidate: None,
                            });
                            continue;
                        }
                        let mut trace_replacement = false;
                        if distance <= closest_distance {
                            closest_distance = distance;
                            projection_hit = true;
                            trace_replacement = true;
                        }
                        trace.push(Event::Triangle {
                            ordered: ordered_triangle,
                            limit_before: trace_limit_before,
                            distance: Some(distance.to_bits()),
                            replacement: trace_replacement,
                            limit_after: closest_distance.to_bits(),
                            candidate: None,
                        });
                        continue;
                    }
                    let triangle = self.bvh.triangle_order[ordered_triangle];
                    let trace_result = self.bvh.intersect_ray_triangle::<COMPUTE_NORMAL>(
                        &self.mesh,
                        ordered_triangle,
                        ray.origin,
                        ray.direction,
                    );
                    let Some((distance, barycentric, front_face, geometric_normal)) = trace_result
                    else {
                        trace.push(Event::Triangle {
                            ordered: ordered_triangle,
                            limit_before: trace_limit_before,
                            distance: None,
                            replacement: false,
                            limit_after: closest_distance.to_bits(),
                            candidate: None,
                        });
                        continue;
                    };
                    let trace_candidate = hit_bits(Some(RayHit {
                        triangle,
                        position: ray.origin + ray.direction * distance,
                        barycentric,
                        geometric_normal,
                        distance,
                        front_face,
                    }));
                    if distance > closest_distance {
                        trace.push(Event::Triangle {
                            ordered: ordered_triangle,
                            limit_before: trace_limit_before,
                            distance: Some(distance.to_bits()),
                            replacement: false,
                            limit_after: closest_distance.to_bits(),
                            candidate: trace_candidate,
                        });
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
                    trace.push(Event::Triangle {
                        ordered: ordered_triangle,
                        limit_before: trace_limit_before,
                        distance: Some(distance.to_bits()),
                        replacement: replace,
                        limit_after: closest_distance.to_bits(),
                        candidate: trace_candidate,
                    });
                }
            } else {
                let left = node.left_or_first;
                let right = node.right_or_count;
                let child_interval = |child| {
                    let child = self.bvh.nodes[child as usize];
                    if FINITE_SLABS {
                        traversal.bounds_interval_finite(child, closest_distance)
                    } else {
                        traversal.bounds_interval_mode::<CHECK_PARALLEL>(child, closest_distance)
                    }
                };
                let left_interval = child_interval(left);
                let right_interval = child_interval(right);
                let left_near = left_interval.map(|interval| interval.0);
                let right_near = right_interval.map(|interval| interval.0);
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
                trace.push(Event::Children {
                    left,
                    right,
                    left_interval: interval_bits(left_interval),
                    right_interval: interval_bits(right_interval),
                    pending_after: stack_bits(&stack, stack_len),
                });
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
}
