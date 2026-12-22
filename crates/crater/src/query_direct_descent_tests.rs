// Reference below is the f411084d production helper copied verbatim except name.
// The direct-descent runtime trial was rejected. These contract regressions
// remain against the restored production traversal; no speedup is implied.
use super::*;

impl MeshQuery {
    fn raycast_max_from_root_with_stack_f411084d_reference<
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
}

type HitBits = (u32, [u32; 3], [u32; 3], [u32; 3], u32, bool);

fn hit_bits(hit: Option<RayHit>) -> Option<HitBits> {
    hit.map(|h| {
        (
            h.triangle,
            h.position.to_array().map(f32::to_bits),
            h.barycentric.to_array().map(f32::to_bits),
            h.geometric_normal.to_array().map(f32::to_bits),
            h.distance.to_bits(),
            h.front_face,
        )
    })
}

fn compare_mode<
    const P: bool,
    const N: bool,
    const F: bool,
    const S: bool,
    const A: usize,
    const C: bool,
    const K: usize,
>(
    q: &MeshQuery,
    ray: Ray,
    limit: f32,
    t: RayTraversal,
) {
    // Private from-root methods assume public validation has already happened.
    if limit.is_nan() || limit < 0.0 {
        return;
    }
    if !P && t.has_parallel_axis() {
        return;
    }
    if S && (t.has_parallel_axis() || !t.finite_slab_products(q.bvh.nodes[0])) {
        return;
    }
    if C && !q.bvh.has_ray_triangle_vertices_f64() {
        return;
    }
    if A < 3 && A != t.prepared_ray.dominant_axis() {
        return;
    }
    let root = if S {
        t.bounds_interval_finite(q.bvh.nodes[0], limit)
    } else {
        t.bounds_interval_mode::<P>(q.bvh.nodes[0], limit)
    };
    if let Some((near, _)) = root {
        let old = q.raycast_max_from_root_with_stack_f411084d_reference::<P, N, F, S, A, C, K>(
            ray, limit, t, near,
        );
        let new = q.raycast_max_from_root_with_stack::<P, N, F, S, A, C, K>(ray, limit, t, near);
        assert_eq!(
            hit_bits(new),
            hit_bits(old),
            "P={P} N={N} F={F} S={S} A={A} C={C} K={K} ray={ray:?} limit={limit:?}"
        );
    }
}

fn compare_kernel<const K: usize>(q: &MeshQuery, ray: Ray, limit: f32) {
    let t = RayTraversal::new(ray);
    macro_rules! flags {
        ($p:literal,$s:literal,$a:literal,$c:literal) => {{
            compare_mode::<$p, false, false, $s, $a, $c, K>(q, ray, limit, t);
            compare_mode::<$p, false, true, $s, $a, $c, K>(q, ray, limit, t);
            compare_mode::<$p, true, false, $s, $a, $c, K>(q, ray, limit, t);
            compare_mode::<$p, true, true, $s, $a, $c, K>(q, ray, limit, t);
        }};
    }
    macro_rules! axes {
        ($p:literal,$s:literal) => {{
            flags!($p, $s, 0, false);
            flags!($p, $s, 1, false);
            flags!($p, $s, 2, false);
            flags!($p, $s, 3, false);
            flags!($p, $s, 0, true);
            flags!($p, $s, 1, true);
            flags!($p, $s, 2, true);
            flags!($p, $s, 3, true);
        }};
    }
    axes!(false, false);
    axes!(true, false);
    axes!(false, true);
    axes!(true, true);
}

fn compare(q: &MeshQuery, ray: Ray, limit: f32) {
    let needed = q.bvh.max_depth as usize + 2;
    if needed <= 12 {
        compare_kernel::<12>(q, ray, limit);
    } else if needed <= 16 {
        compare_kernel::<16>(q, ray, limit);
    } else if needed <= 32 {
        compare_kernel::<32>(q, ray, limit);
    } else {
        compare_kernel::<CLOSEST_POINT_STACK_CAPACITY>(q, ray, limit);
    }
}

fn soup() -> Mesh {
    Mesh::new(
        vec![
            [-1., -1., 0.],
            [1., -1., 0.],
            [0., 1., 0.],
            [-1., -1., 1.],
            [1., -1., 1.],
            [0., 1., 1.],
        ],
        vec![
            [0, 1, 2],
            [0, 2, 1],
            [0, 1, 2],
            [0, 0, 0],
            [3, 4, 5],
            [3, 5, 4],
        ],
    )
    .unwrap()
}

#[test]
fn nearest_traversal_differential_all_modes_soup_and_finite_probes() {
    let tiny = f32::from_bits(1);
    let directions = [
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
        Vec3::new(1., 1., 1.),
        Vec3::new(-1., 1., 1.),
        Vec3::new(1., -0., tiny),
        Vec3::new(-0., tiny, -1.),
        Vec3::new(0.1, 0.2, -1.),
    ];
    let limits = [
        f32::NAN,
        f32::NEG_INFINITY,
        -1.,
        -0.,
        0.,
        1.,
        1.0_f32.next_down(),
        1.0_f32.next_up(),
        2.,
        f32::INFINITY,
    ];
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for mesh in [soup(), crate::primitives::cube(1.).unwrap()] {
            let q = MeshQuery::new_with_strategy(&mesh, strategy);
            for d in directions {
                for origin in [
                    Vec3::ZERO,
                    Vec3::new(-1., -1., 0.),
                    Vec3::new(0., 0., 2.),
                    Vec3::new(10., 10., 10.),
                    -d * f32::MAX,
                ] {
                    let ray = Ray::new(origin, d).unwrap();
                    for limit in limits {
                        compare(&q, ray, limit);
                        if limit.is_nan() || limit < 0. {
                            assert!(q.raycast_max(ray, limit).is_none());
                            assert!(q.raycast_projection_max(ray, limit).is_none());
                            let batch = PreparedRayBatch::new(&[(ray, limit)]);
                            let mut output = Vec::new();
                            q.raycast_prepared_projections_into(&batch, &mut output);
                            assert_eq!(output, vec![None]);
                        }
                    }
                }
            }
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut sample = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / ((1_u32 << 24) - 1) as f32) * 8. - 4.
            };
            for _ in 0..256 {
                let origin = Vec3::new(sample(), sample(), sample());
                let d = Vec3::new(sample(), sample(), sample());
                if let Ok(ray) = Ray::new(origin, d) {
                    for limit in [0., 2., f32::INFINITY] {
                        compare(&q, ray, limit);
                    }
                }
            }
        }
    }
}

#[test]
fn nearest_traversal_equal_near_deferred_source_id_and_depth_boundaries() {
    // Equal AABBs force left-first order and preserve a deferred lower-ID tie.
    // A comb also reaches every fixed-capacity dispatch boundary with small data.
    let mesh = Mesh::new(
        vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
        vec![[0, 1, 2], [0, 2, 1]],
    )
    .unwrap();
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for depth in [0_u32, 10, 11, 14, 15, 30, 31, 40] {
            let mut q = MeshQuery::new_with_strategy(&mesh, strategy);
            let order_low = q.bvh.triangle_order.iter().position(|&id| id == 0).unwrap() as u32;
            let order_high = q.bvh.triangle_order.iter().position(|&id| id == 1).unwrap() as u32;
            let leaf = |first| PackedBvhNode {
                min: [-1., -1., 0.],
                max: [1., 1., 0.],
                left_or_first: first,
                right_or_count: crate::bvh::LEAF_BIT | 1,
            };
            let bvh = Arc::get_mut(&mut q.bvh).expect("new query owns its BVH");
            bvh.nodes.clear();
            if depth == 0 {
                bvh.nodes.push(leaf(order_low));
            } else {
                // Internal IDs [0,depth); deepest leaf at depth; one sibling per level.
                for level in 0..depth {
                    bvh.nodes.push(PackedBvhNode {
                        min: [-1., -1., 0.],
                        max: [1., 1., 0.],
                        left_or_first: level + 1,
                        right_or_count: depth + 1 + level,
                    });
                }
                bvh.nodes.push(leaf(order_high));
                for _ in 0..depth {
                    bvh.nodes.push(leaf(order_low));
                }
            }
            bvh.max_depth = depth;
            for d in [Vec3::new(0.1, 0.2, -1.), -Vec3::Z] {
                let ray = Ray::new(Vec3::new(0., 0., 2.), d).unwrap();
                for limit in [
                    0.,
                    2.,
                    2.0_f32.next_down(),
                    2.0_f32.next_up(),
                    f32::INFINITY,
                ] {
                    compare(&q, ray, limit);
                }
                assert_eq!(q.raycast(ray).unwrap().triangle, 0);
            }
        }
    }
}

// Existing independent analytical tests in ray_precision.rs must run as well.
// Existing prepared-projection/refit tests cover batch order, reuse across meshes
// and independent mutable snapshots. This draft modifies only immutable traversal;
// it intentionally does not copy mutable traversal into the frozen oracle.
