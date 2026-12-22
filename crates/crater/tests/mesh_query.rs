use approx::assert_relative_eq;
use crater::{
    primitives, Engine, FillRule, Mat4, Mesh, MeshQuery, MeshQueryBatchError,
    MeshQueryBuildStrategy, PointLocation, PreparedRayBatch, Quat, Ray, Vec3,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[test]
fn closest_point_reports_position_barycentrics_and_distance() {
    let cube = primitives::cube(2.0).unwrap();
    let query = MeshQuery::new(&cube);
    let closest = query.closest_point(Vec3::new(1.4, 0.23, -0.17));

    assert_relative_eq!(closest.position.x, 1.0, epsilon = 1.0e-6);
    assert_relative_eq!(closest.position.y, 0.23, epsilon = 1.0e-6);
    assert_relative_eq!(closest.position.z, -0.17, epsilon = 1.0e-6);
    assert_relative_eq!(closest.distance(), 0.4, epsilon = 1.0e-6);
    assert_relative_eq!(closest.barycentric.element_sum(), 1.0, epsilon = 1.0e-6);
    assert!(closest.barycentric.cmpge(Vec3::ZERO).all());
}

#[test]
fn raycast_returns_nearest_and_sorted_all_hits() {
    let cube = primitives::cube(2.0).unwrap();
    let query = MeshQuery::new(&cube);
    let ray = Ray::new(Vec3::new(-3.0, 0.23, -0.17), Vec3::X).unwrap();

    let nearest = query.raycast(ray).unwrap();
    assert_relative_eq!(nearest.distance, 2.0, epsilon = 1.0e-6);
    assert_relative_eq!(nearest.position.x, -1.0, epsilon = 1.0e-6);
    assert!(nearest.front_face);

    let hits = query.raycast_all(ray, f32::INFINITY);
    assert_eq!(hits.len(), 2);
    assert_relative_eq!(hits[0].distance, 2.0, epsilon = 1.0e-6);
    assert_relative_eq!(hits[1].distance, 4.0, epsilon = 1.0e-6);
}

#[test]
fn raycast_preserves_representable_tiny_triangle_hits() {
    let edge = 1.0e-4_f32;
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [edge, 0.0, 0.0], [0.0, edge, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let query = MeshQuery::new(&mesh);
    let ray = Ray::new(Vec3::new(edge * 0.25, edge * 0.25, edge), -Vec3::Z).unwrap();

    let hit = query
        .raycast_max(ray, edge * 2.0)
        .expect("scale-relative determinant tolerance must retain a tiny hit");
    assert_relative_eq!(hit.distance, edge, epsilon = edge * f32::EPSILON * 4.0);
    assert_relative_eq!(hit.position.z, 0.0, epsilon = edge * f32::EPSILON * 4.0);
    assert_eq!(query.raycast_all(ray, edge * 2.0), vec![hit]);
}

#[test]
fn fast_build_and_trace_optimized_queries_are_exactly_equivalent() {
    let mesh = primitives::deformed_sphere(1.0, 96, 48).unwrap();
    let trace = MeshQuery::new_with_strategy(&mesh, MeshQueryBuildStrategy::TraceOptimized);
    let build = MeshQuery::new_with_strategy(&mesh, MeshQueryBuildStrategy::FastBuild);
    assert_eq!(
        trace.build_strategy(),
        MeshQueryBuildStrategy::TraceOptimized
    );
    assert_eq!(build.build_strategy(), MeshQueryBuildStrategy::FastBuild);
    assert!(build.acceleration_byte_size() < trace.acceleration_byte_size());

    for index in 0..128 {
        let phase = index as f32 * 0.618_034;
        let direction = Vec3::new(phase.cos(), (phase * 1.7).sin(), 0.3 + phase.sin()).normalize();
        let tangent = direction.cross(Vec3::new(0.31, -0.47, 0.83)).normalize();
        let origin = tangent * (index as f32 * 0.037).sin() * 1.3 - direction * 3.0;
        let ray = Ray::new(origin, direction).unwrap();
        assert_eq!(trace.raycast_max(ray, 6.0), build.raycast_max(ray, 6.0));
        assert_eq!(trace.raycast_all(ray, 6.0), build.raycast_all(ray, 6.0));

        let point = origin * 0.23 + tangent * 0.17;
        assert_eq!(trace.closest_point(point), build.closest_point(point));
        assert_eq!(
            trace.signed_distance(point, FillRule::EvenOdd),
            build.signed_distance(point, FillRule::EvenOdd)
        );
        assert_eq!(
            trace.contains(point, FillRule::EvenOdd),
            build.contains(point, FillRule::EvenOdd)
        );
    }
}

#[test]
fn signed_distance_and_classification_expose_fill_semantics() {
    let cube = primitives::cube(2.0).unwrap();
    let query = MeshQuery::new(&cube);

    assert!(query.signed_distance(Vec3::ZERO, FillRule::EvenOdd) < 0.0);
    assert!(query.signed_distance(Vec3::splat(2.0), FillRule::EvenOdd) > 0.0);
    assert_eq!(
        query.classify(Vec3::ZERO, FillRule::EvenOdd, 1.0e-6),
        PointLocation::Inside
    );
    assert_eq!(
        query.classify(Vec3::new(1.0, 0.2, 0.3), FillRule::EvenOdd, 1.0e-6),
        PointLocation::OnSurface
    );
}

#[test]
fn oriented_sheet_classifies_both_sides_of_an_open_mesh() {
    let sheet = primitives::sheet(2.0).unwrap();
    let query = MeshQuery::new(&sheet);
    let normal = query.mesh().triangle_vertices(0);
    let normal = (normal[1] - normal[0])
        .cross(normal[2] - normal[0])
        .normalize();
    let center = Vec3::ZERO;

    assert_ne!(
        query.contains(center + normal * 0.2, FillRule::OrientedSheet),
        query.contains(center - normal * 0.2, FillRule::OrientedSheet)
    );
}

#[test]
fn non_manifold_triangle_soup_preserves_coincident_facets() {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 1, 2], [0, 1, 2]],
    )
    .unwrap();
    assert_eq!(mesh.topology_report().non_manifold_edges, 3);
    let query = MeshQuery::new(&mesh);
    let ray = Ray::new(Vec3::new(0.2, 0.2, 1.0), -Vec3::Z).unwrap();

    let hits = query.raycast_all(ray, 2.0);
    assert_eq!(hits.len(), 3);
    assert_eq!(
        hits.iter().map(|hit| hit.triangle).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(query.closest_point(Vec3::new(0.2, 0.2, 1.0)).triangle, 0);
}

#[test]
fn degenerate_triangle_uses_its_closest_segment_without_nan() {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let closest = MeshQuery::new(&mesh).closest_point(Vec3::new(0.75, 0.5, 0.0));

    assert_relative_eq!(closest.position.x, 0.75, epsilon = 1.0e-6);
    assert_relative_eq!(closest.position.y, 0.0, epsilon = 1.0e-6);
    assert_relative_eq!(closest.distance(), 0.5, epsilon = 1.0e-6);
    assert!(closest.barycentric.is_finite());
    let projection = MeshQuery::new(&mesh).closest_projection(Vec3::new(0.75, 0.5, 0.0));
    assert_eq!(projection.position, closest.position);
    assert_eq!(projection.distance_squared, closest.distance_squared);
}

#[test]
fn large_mesh_nearest_batch_preserves_every_scalar_hit_field() {
    let source = primitives::deformed_sphere(1.0, 96, 48).unwrap();
    let mut triangles = source.triangles().to_vec();
    // Coincident reversed facets exercise nearest-hit ties and source normals.
    triangles.extend(source.triangles().iter().map(|&[a, b, c]| [a, c, b]));
    let mesh = Mesh::new(source.vertices().to_vec(), triangles).unwrap();
    assert!(mesh.triangle_count() > 4_096);
    let query = MeshQuery::new(&mesh);
    let rays = (0..4_096)
        .map(|index| {
            let phase = index as f32 * 0.371;
            let direction = match index % 4 {
                0 => Vec3::new(1.0, -0.0, 0.0),
                1 => -Vec3::Y,
                _ => Vec3::new(phase.cos(), phase.sin(), 0.37).normalize(),
            };
            let origin = if index % 7 == 0 {
                Vec3::from_array(source.vertices()[index % source.vertices().len()])
            } else {
                -direction * 3.0 + Vec3::Z * phase.sin() * 1.4
            };
            let limit = match index % 11 {
                0 => f32::NAN,
                1 => -1.0,
                2 => 0.0,
                3 => 2.0,
                _ => f32::INFINITY,
            };
            (Ray::new(origin, direction).unwrap(), limit)
        })
        .collect::<Vec<_>>();
    let expected = rays
        .iter()
        .map(|&(ray, limit)| query.raycast_max(ray, limit))
        .collect::<Vec<_>>();
    let actual = query.raycast_max_batch(&rays);
    assert!(expected.iter().any(Option::is_some));
    assert!(expected.iter().any(Option::is_none));
    assert_eq!(actual, expected);
    for (actual, expected) in actual.iter().zip(&expected) {
        if let (Some(actual), Some(expected)) = (actual, expected) {
            assert_eq!(actual.distance.to_bits(), expected.distance.to_bits());
            for (actual, expected) in [actual.position, actual.barycentric, actual.geometric_normal]
                .into_iter()
                .zip([
                    expected.position,
                    expected.barycentric,
                    expected.geometric_normal,
                ])
            {
                assert_eq!(
                    actual.to_array().map(f32::to_bits),
                    expected.to_array().map(f32::to_bits)
                );
            }
        }
    }
}

#[test]
fn compact_raycast_projections_match_full_hits_and_reuse_storage() {
    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let query = MeshQuery::new(&mesh);
    let rays = (0..1_024)
        .map(|index| {
            let phase = index as f32 * 0.371;
            let direction = if index % 5 == 0 {
                Vec3::X
            } else {
                Vec3::new(phase.cos(), phase.sin(), 0.37).normalize()
            };
            let limit = match index % 17 {
                0 => f32::NAN,
                1 => -1.0,
                2 => 0.0,
                _ => 8.0,
            };
            (Ray::new(-direction * 3.0, direction).unwrap(), limit)
        })
        .collect::<Vec<_>>();
    let full = query.raycast_max_batch(&rays);
    let expected = full
        .iter()
        .map(|hit| {
            hit.map(|hit| {
                (
                    hit.position.to_array().map(f32::to_bits),
                    hit.distance.to_bits(),
                )
            })
        })
        .collect::<Vec<_>>();
    let compact = query.raycast_projections(&rays);
    assert_eq!(compact.len(), rays.len());
    assert_eq!(
        compact
            .iter()
            .map(|hit| {
                hit.map(|hit| {
                    (
                        hit.position.to_array().map(f32::to_bits),
                        hit.distance.to_bits(),
                    )
                })
            })
            .collect::<Vec<_>>(),
        expected
    );

    let mut reused = Vec::with_capacity(rays.len());
    query.raycast_projections_into(&rays, &mut reused);
    assert_eq!(reused, compact);
    query.raycast_projections_into(&[], &mut reused);
    assert!(reused.is_empty());

    let prepared = PreparedRayBatch::new(&rays);
    assert_eq!(prepared.len(), rays.len());
    assert!(!prepared.is_empty());
    query.raycast_prepared_projections_into(&prepared, &mut reused);
    assert_eq!(reused, compact);
    let empty = PreparedRayBatch::new(&[]);
    assert!(empty.is_empty());
    query.raycast_prepared_projections_into(&empty, &mut reused);
    assert!(reused.is_empty());
}

#[test]
fn batched_queries_are_identical_to_scalar_queries() {
    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let query = MeshQuery::new(&mesh);
    let points = (0..1_024)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.173).sin() * 1.4,
                (value * 0.317).cos() * 1.4,
                (value * 0.113).sin() * 1.4,
            )
        })
        .collect::<Vec<_>>();

    assert_eq!(
        query.closest_points(&points),
        points
            .iter()
            .map(|&point| query.closest_point(point))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        query.try_closest_points(&points).unwrap(),
        query.closest_points(&points)
    );
    assert!(query.try_closest_points(&[]).unwrap().is_empty());
    let projections = query.closest_projections(&points);
    assert_eq!(projections.len(), points.len());
    for (projection, closest) in projections.iter().zip(query.closest_points(&points)) {
        assert_relative_eq!(
            projection.distance_squared,
            closest.distance_squared,
            epsilon = 2.0e-6
        );
        assert_relative_eq!(
            projection.position.distance(closest.position),
            0.0,
            epsilon = 2.0e-6
        );
    }
    assert_eq!(query.try_closest_projections(&points).unwrap(), projections);
    assert!(query.try_closest_projections(&[]).unwrap().is_empty());
    let mut reused_projections = Vec::with_capacity(points.len() + 7);
    let reused_capacity = reused_projections.capacity();
    query.closest_projections_into(&points, &mut reused_projections);
    assert_eq!(reused_projections, projections);
    assert_eq!(reused_projections.capacity(), reused_capacity);
    query.closest_projections_into(&[], &mut reused_projections);
    assert!(reused_projections.is_empty());
    assert_eq!(reused_projections.capacity(), reused_capacity);
    assert_eq!(
        query.signed_distances(&points, FillRule::EvenOdd),
        points
            .iter()
            .map(|&point| query.signed_distance(point, FillRule::EvenOdd))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        query
            .try_signed_distances(&points, FillRule::EvenOdd)
            .unwrap(),
        query.signed_distances(&points, FillRule::EvenOdd)
    );
    assert!(query
        .try_signed_distances(&[], FillRule::EvenOdd)
        .unwrap()
        .is_empty());

    let rays = (0..1_024)
        .map(|index| {
            let phase = index as f32 * 0.371;
            let direction =
                Vec3::new(phase.cos(), phase.sin(), 0.2 + (phase * 0.7).cos()).normalize();
            let tangent = direction.cross(Vec3::new(0.19, -0.43, 0.88)).normalize();
            let ray = Ray::new(tangent * phase.sin() * 1.3 - direction * 3.0, direction).unwrap();
            (ray, if index == 0 { f32::NAN } else { 6.0 })
        })
        .collect::<Vec<_>>();
    let scalar_hits = rays
        .iter()
        .map(|&(ray, limit)| query.raycast_max(ray, limit))
        .collect::<Vec<_>>();
    assert_eq!(query.raycast_max_batch(&rays), scalar_hits);
    let mut reused_hits = Vec::with_capacity(rays.len());
    query.raycast_max_batch_into(&rays, &mut reused_hits);
    assert_eq!(reused_hits, scalar_hits);
    let retained_capacity = reused_hits.capacity();
    query.raycast_max_batch_into(&rays, &mut reused_hits);
    assert_eq!(reused_hits, scalar_hits);
    assert_eq!(reused_hits.capacity(), retained_capacity);
    query.raycast_max_batch_into(&[], &mut reused_hits);
    assert!(reused_hits.is_empty());
    assert_eq!(
        query.raycast_all_batch(&rays),
        rays.iter()
            .map(|&(ray, limit)| query.raycast_all(ray, limit))
            .collect::<Vec<_>>()
    );
}

#[test]
fn bounded_ray_batches_are_exact_and_enforce_actual_work_and_hit_limits() {
    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let query = MeshQuery::new(&mesh);
    let rays = (0..1_024)
        .map(|index| {
            let phase = index as f32 * 0.371;
            let direction =
                Vec3::new(phase.cos(), phase.sin(), 0.2 + (phase * 0.7).cos()).normalize();
            let tangent = direction.cross(Vec3::new(0.19, -0.43, 0.88)).normalize();
            (
                Ray::new(tangent * phase.sin() * 1.3 - direction * 3.0, direction).unwrap(),
                6.0,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        query.raycast_max_batch_bounded(&rays, u64::MAX).unwrap(),
        query.raycast_max_batch(&rays)
    );
    assert_eq!(
        query
            .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
            .unwrap(),
        query.raycast_all_batch(&rays)
    );
    assert!(matches!(
        query.raycast_max_batch_bounded(&rays, 1),
        Err(MeshQueryBatchError::WorkLimitExceeded { limit: 1 })
    ));
    assert!(matches!(
        query.raycast_all_batch_bounded(&rays, 1, usize::MAX),
        Err(MeshQueryBatchError::WorkLimitExceeded { limit: 1 })
    ));

    let triangle = Mesh::new(
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let triangle_query = MeshQuery::new(&triangle);
    let ray = Ray::new(Vec3::Z, -Vec3::Z).unwrap();
    assert_eq!(
        triangle_query
            .raycast_all_batch_bounded(&[(ray, 2.0)], 3, 1)
            .unwrap(),
        triangle_query.raycast_all_batch(&[(ray, 2.0)])
    );
    assert!(matches!(
        triangle_query.raycast_all_batch_bounded(&[(ray, 2.0)], 2, 1),
        Err(MeshQueryBatchError::WorkLimitExceeded { limit: 2 })
    ));
    assert!(matches!(
        triangle_query.raycast_all_batch_bounded(&[(ray, 2.0)], 3, 0),
        Err(MeshQueryBatchError::HitLimitExceeded { limit: 0 })
    ));

    #[cfg(not(target_arch = "wasm32"))]
    {
        let miss = Ray::new(Vec3::new(10.0, 10.0, 10.0), Vec3::X).unwrap();
        let misses = vec![(miss, 2.0); 512];
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let groups = pool
                .install(|| triangle_query.raycast_all_batch_bounded(&misses, 512, 0))
                .unwrap();
            assert_eq!(groups, vec![Vec::new(); 512]);
        }
    }

    let tiny_scale = Mat4::from_scale(Vec3::splat(1.1e-4));
    let instance = triangle_query.instance(tiny_scale).unwrap();
    let overflow_ray = Ray::new(Vec3::splat(1.0e35), Vec3::X).unwrap();
    assert_eq!(instance.raycast_max(overflow_ray, 2.0), None);
    assert!(instance.raycast_all(overflow_ray, 2.0).is_empty());
    assert_eq!(
        instance
            .raycast_max_batch_bounded(&[(overflow_ray, 2.0)], 1)
            .unwrap(),
        vec![None]
    );
    assert_eq!(
        instance
            .raycast_all_batch_bounded(&[(overflow_ray, 2.0)], 1, 0)
            .unwrap(),
        vec![Vec::new()]
    );
}

#[test]
fn engine_mesh_query_reuses_the_shared_preparation_cache() {
    let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let engine = Engine::default();

    let query = engine.mesh_query(&mesh);
    assert!(query.acceleration_byte_size() > 0);
    assert_eq!(query.build_strategy(), MeshQueryBuildStrategy::FastBuild);
    let stats = engine.prepare_mesh(&mesh);
    assert_eq!(stats.cache_hits, 1);
    assert_eq!(stats.cache_misses, 0);
}

#[test]
fn invalid_rays_are_rejected() {
    assert!(Ray::new(Vec3::ZERO, Vec3::ZERO).is_err());
    assert!(Ray::new(Vec3::splat(f32::NAN), Vec3::X).is_err());
    for direction in [Vec3::splat(1.0e30), Vec3::new(1.0e-40, 0.0, 0.0)] {
        let ray = Ray::new(Vec3::ZERO, direction).unwrap();
        assert!(ray.direction().is_finite());
        assert_relative_eq!(ray.direction().length(), 1.0, epsilon = 1.0e-6);
    }
}

#[test]
fn transformed_instance_matches_a_baked_rigid_uniform_mesh() {
    let mesh = primitives::cube(2.0).unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.7),
        Quat::from_rotation_y(0.43) * Quat::from_rotation_x(-0.21),
        Vec3::new(3.0, -2.0, 0.7),
    );
    let source_query = MeshQuery::new(&mesh);
    let instance = source_query.instance(transform).unwrap();
    let baked = mesh.transformed(transform).unwrap();
    let baked_query = MeshQuery::new(&baked);

    for point in [
        transform.transform_point3(Vec3::new(0.1, 0.2, 0.3)),
        Vec3::new(5.4, -1.7, 0.2),
        Vec3::new(1.2, -3.1, 2.4),
    ] {
        let actual = instance.closest_point(point);
        let expected = baked_query.closest_point(point);
        assert!(
            actual.position.distance(expected.position) <= 2.0e-6,
            "point={point:?} actual={actual:?} expected={expected:?} delta={}",
            actual.position.distance(expected.position)
        );
        assert_relative_eq!(actual.distance(), expected.distance(), epsilon = 2.0e-6);
        assert_relative_eq!(
            instance.signed_distance(point, FillRule::EvenOdd),
            baked_query.signed_distance(point, FillRule::EvenOdd),
            epsilon = 2.0e-6
        );
    }

    let ray = Ray::new(Vec3::new(-2.0, -2.1, 0.9), Vec3::X).unwrap();
    let actual = instance.raycast(ray).unwrap();
    let expected = baked_query.raycast(ray).unwrap();
    assert!(actual.position.distance(expected.position) <= 2.0e-6);
    assert_relative_eq!(actual.distance, expected.distance, epsilon = 2.0e-6);
    assert_eq!(actual.front_face, expected.front_face);
}

#[test]
fn reflected_instance_preserves_baked_oriented_sheet_semantics() {
    let mesh = primitives::sheet(2.0).unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::new(-1.0, 1.0, 1.0),
        Quat::from_rotation_y(0.27),
        Vec3::new(0.4, -0.2, 1.3),
    );
    let query = MeshQuery::new(&mesh);
    let instance = query.instance(transform).unwrap();
    let baked_query = MeshQuery::new(&mesh.transformed(transform).unwrap());
    let [a, b, c] = baked_query.mesh().triangle_vertices(0);
    let normal = (b - a).cross(c - a).normalize();
    let center = transform.transform_point3(Vec3::ZERO);

    for point in [center + normal * 0.2, center - normal * 0.2] {
        assert_relative_eq!(
            instance.signed_distance(point, FillRule::OrientedSheet),
            baked_query.signed_distance(point, FillRule::OrientedSheet),
            epsilon = 1.0e-6
        );
        assert_eq!(
            instance.contains(point, FillRule::OrientedSheet),
            baked_query.contains(point, FillRule::OrientedSheet)
        );
    }
}

#[test]
fn query_instance_rejects_non_uniform_or_projective_transforms() {
    let query = MeshQuery::new(&primitives::cube(2.0).unwrap());
    assert!(query
        .instance(Mat4::from_scale(Vec3::new(1.0, 2.0, 1.0)))
        .is_err());
    assert!(query
        .instance(Mat4::from_scale(Vec3::new(1.0e-4, 2.0e-4, 1.0e-4)))
        .is_err());
    let mut tiny_shear = Mat4::from_scale(Vec3::splat(1.1e-4));
    tiny_shear.y_axis.x = 5.5e-5;
    assert!(query.instance(tiny_shear).is_err());
    assert!(query
        .instance(Mat4::from_scale(Vec3::splat(1.1e-4)))
        .is_ok());
    for scale in [1.0e-5, 1.0e13, 1.0e20] {
        let instance = query
            .instance(Mat4::from_scale(Vec3::splat(scale)))
            .unwrap();
        let ray = Ray::new(Vec3::new(0.23, -0.17, 2.0) * scale, -Vec3::Z).unwrap();
        let limit = 3.0 * scale;
        let scalar_nearest = instance.raycast_max(ray, limit);
        assert_eq!(
            instance
                .raycast_max_batch_bounded(&[(ray, limit)], u64::MAX)
                .unwrap(),
            vec![scalar_nearest]
        );
        assert!(scalar_nearest.unwrap().distance.is_finite());
        let scalar_all = instance.raycast_all(ray, limit);
        assert_eq!(
            instance
                .raycast_all_batch_bounded(&[(ray, limit)], u64::MAX, usize::MAX)
                .unwrap(),
            vec![scalar_all.clone()]
        );
        assert!(scalar_all.iter().all(|hit| hit.distance.is_finite()));
    }
    assert!(query
        .instance(Mat4::from_scale(Vec3::splat(1.0e-39)))
        .is_err());
    let extreme_mesh = Mesh::new(
        vec![[2.0e38, 0.0, 0.0], [0.0, 2.0e38, 0.0], [0.0, 0.0, 2.0e38]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    assert!(MeshQuery::new(&extreme_mesh)
        .instance(Mat4::from_scale(Vec3::splat(2.0)))
        .is_err());
    let mut projective = Mat4::IDENTITY;
    projective.x_axis.w = 0.1;
    assert!(query.instance(projective).is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode query-build/trace A/B benchmark"]
fn benchmark_trace_optimized_against_fast_build_distribution() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mesh = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    let rays = (0..4_096)
        .map(|index| {
            let phase = index as f32 * 0.618_034;
            let direction =
                Vec3::new(phase.cos(), (phase * 1.7).sin(), 0.3 + phase.sin()).normalize();
            let tangent = direction.cross(Vec3::new(0.31, -0.47, 0.83)).normalize();
            Ray::new(
                tangent * (index as f32 * 0.037).sin() * 1.3 - direction * 3.0,
                direction,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();

    let mut fast_build_times = Vec::with_capacity(11);
    let mut trace_build_times = Vec::with_capacity(11);
    for iteration in 0..11 {
        let build = |strategy| {
            let started = Instant::now();
            black_box(MeshQuery::new_with_strategy(&mesh, strategy));
            started.elapsed()
        };
        if iteration & 1 == 0 {
            fast_build_times.push(build(MeshQueryBuildStrategy::FastBuild));
            trace_build_times.push(build(MeshQueryBuildStrategy::TraceOptimized));
        } else {
            trace_build_times.push(build(MeshQueryBuildStrategy::TraceOptimized));
            fast_build_times.push(build(MeshQueryBuildStrategy::FastBuild));
        }
    }

    let fast = MeshQuery::new_with_strategy(&mesh, MeshQueryBuildStrategy::FastBuild);
    let trace = MeshQuery::new_with_strategy(&mesh, MeshQueryBuildStrategy::TraceOptimized);
    let run = |query: &MeshQuery| {
        rays.iter()
            .map(|&ray| query.raycast_max(ray, 6.0))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(&fast), run(&trace));

    let mut fast_trace_times = Vec::with_capacity(11);
    let mut optimized_trace_times = Vec::with_capacity(11);
    for iteration in 0..11 {
        let time = |query: &MeshQuery| {
            let started = Instant::now();
            black_box(run(query));
            started.elapsed()
        };
        if iteration & 1 == 0 {
            fast_trace_times.push(time(&fast));
            optimized_trace_times.push(time(&trace));
        } else {
            optimized_trace_times.push(time(&trace));
            fast_trace_times.push(time(&fast));
        }
    }

    let fast_build = distribution(&fast_build_times);
    let trace_build = distribution(&trace_build_times);
    let fast_queries = distribution(&fast_trace_times);
    let optimized_queries = distribution(&optimized_trace_times);
    eprintln!(
        "ray build/trace A/B (median/p95/p99/MAD ms): fast-build={fast_build:?} trace-build={trace_build:?} fast-hierarchy={fast_queries:?} trace-optimized={optimized_queries:?} trace-speedup={:.2}x",
        fast_queries.0 / optimized_queries.0,
    );
    assert!(trace_build.0 > fast_build.0);
    assert!(optimized_queries.0 < fast_queries.0);

    fn distribution(samples: &[Duration]) -> (f64, f64, f64, f64) {
        let mut values = samples
            .iter()
            .map(|sample| sample.as_secs_f64() * 1_000.0)
            .collect::<Vec<_>>();
        values.sort_by(f64::total_cmp);
        let median = values[values.len() / 2];
        let p95 = values[(values.len() * 95).div_ceil(100).saturating_sub(1)];
        let p99 = values[(values.len() * 99).div_ceil(100).saturating_sub(1)];
        let mut deviations = values
            .iter()
            .map(|value| (value - median).abs())
            .collect::<Vec<_>>();
        deviations.sort_by(f64::total_cmp);
        (median, p95, p99, deviations[deviations.len() / 2])
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode scalar/batched raycast A/B benchmark"]
fn benchmark_parallel_raycast_batch_against_scalar_distribution() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mesh = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    let query = MeshQuery::new(&mesh);
    let rays = (0..4_096)
        .map(|index| {
            let phase = index as f32 * 0.371;
            let direction =
                Vec3::new(phase.cos(), phase.sin(), 0.2 + (phase * 0.7).cos()).normalize();
            let tangent = direction.cross(Vec3::new(0.19, -0.43, 0.88)).normalize();
            (
                Ray::new(tangent * phase.sin() * 1.3 - direction * 3.0, direction).unwrap(),
                6.0,
            )
        })
        .collect::<Vec<_>>();
    let scalar_nearest = || {
        rays.iter()
            .map(|&(ray, limit)| query.raycast_max(ray, limit))
            .collect::<Vec<_>>()
    };
    let scalar_all = || {
        rays.iter()
            .map(|&(ray, limit)| query.raycast_all(ray, limit))
            .collect::<Vec<_>>()
    };
    assert_eq!(scalar_nearest(), query.raycast_max_batch(&rays));
    assert_eq!(scalar_all(), query.raycast_all_batch(&rays));
    assert_eq!(
        query.raycast_max_batch_bounded(&rays, u64::MAX).unwrap(),
        query.raycast_max_batch(&rays)
    );
    assert_eq!(
        query
            .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
            .unwrap(),
        query.raycast_all_batch(&rays)
    );

    let benchmark = |scalar: &dyn Fn(), batch: &dyn Fn()| {
        let mut scalar_times = Vec::with_capacity(11);
        let mut batch_times = Vec::with_capacity(11);
        for iteration in 0..11 {
            let time = |operation: &dyn Fn()| {
                let started = Instant::now();
                operation();
                started.elapsed()
            };
            if iteration & 1 == 0 {
                scalar_times.push(time(scalar));
                batch_times.push(time(batch));
            } else {
                batch_times.push(time(batch));
                scalar_times.push(time(scalar));
            }
        }
        (distribution(&scalar_times), distribution(&batch_times))
    };
    let (nearest_scalar, nearest_batch) = benchmark(
        &|| {
            black_box(scalar_nearest());
        },
        &|| {
            black_box(query.raycast_max_batch(&rays));
        },
    );
    let (all_scalar, all_batch) = benchmark(
        &|| {
            black_box(scalar_all());
        },
        &|| {
            black_box(query.raycast_all_batch(&rays));
        },
    );
    let (all_unbounded, all_bounded) = benchmark(
        &|| {
            black_box(query.raycast_all_batch(&rays));
        },
        &|| {
            black_box(
                query
                    .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
                    .unwrap(),
            );
        },
    );
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.3),
        Quat::from_rotation_y(0.31),
        Vec3::new(0.4, -0.2, 0.7),
    );
    let instance = query.instance(transform).unwrap();
    let transformed_scalar = || {
        rays.iter()
            .map(|&(ray, limit)| instance.raycast_all(ray, limit))
            .collect::<Vec<_>>()
    };
    let transformed_bounded = || {
        instance
            .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
            .unwrap()
    };
    assert_eq!(transformed_scalar(), transformed_bounded());
    let (transformed_scalar_times, transformed_batch_times) = benchmark(
        &|| {
            black_box(transformed_scalar());
        },
        &|| {
            black_box(transformed_bounded());
        },
    );
    eprintln!(
        "nearest ray batch A/B (median/p95/p99/MAD ms): scalar={nearest_scalar:?} batch={nearest_batch:?} speedup={:.2}x",
        nearest_scalar.0 / nearest_batch.0,
    );
    eprintln!(
        "all-hit ray batch A/B (median/p95/p99/MAD ms): scalar={all_scalar:?} batch={all_batch:?} speedup={:.2}x",
        all_scalar.0 / all_batch.0,
    );
    eprintln!(
        "all-hit bounded overhead A/B (median/p95/p99/MAD ms): unbounded={all_unbounded:?} bounded={all_bounded:?} ratio={:.3}x",
        all_bounded.0 / all_unbounded.0,
    );
    eprintln!(
        "transformed all-hit scalar/bounded A/B (median/p95/p99/MAD ms): scalar={transformed_scalar_times:?} bounded={transformed_batch_times:?} speedup={:.2}x",
        transformed_scalar_times.0 / transformed_batch_times.0,
    );
    assert!(nearest_batch.0 < nearest_scalar.0);
    assert!(all_batch.0 < all_scalar.0);
    assert!(
        all_bounded.0 <= all_unbounded.0 + all_unbounded.3 + all_bounded.3,
        "bounded traversal regressed beyond combined MAD: unbounded={all_unbounded:?} bounded={all_bounded:?}"
    );
    assert!(transformed_batch_times.0 < transformed_scalar_times.0);

    fn distribution(samples: &[Duration]) -> (f64, f64, f64, f64) {
        let mut values = samples
            .iter()
            .map(|sample| sample.as_secs_f64() * 1_000.0)
            .collect::<Vec<_>>();
        values.sort_by(f64::total_cmp);
        let median = values[values.len() / 2];
        let p95 = values[(values.len() * 95).div_ceil(100).saturating_sub(1)];
        let p99 = values[(values.len() * 99).div_ceil(100).saturating_sub(1)];
        let mut deviations = values
            .iter()
            .map(|value| (value - median).abs())
            .collect::<Vec<_>>();
        deviations.sort_by(f64::total_cmp);
        (median, p95, p99, deviations[deviations.len() / 2])
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode moving query-instance A/B benchmark"]
fn benchmark_query_instancing_against_baked_rebuilds() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mesh = primitives::deformed_sphere(1.0, 256, 128).unwrap();
    let query = MeshQuery::new(&mesh);
    let transforms = (0..11)
        .map(|index| {
            Mat4::from_scale_rotation_translation(
                Vec3::splat(1.0 + index as f32 * 0.01),
                Quat::from_rotation_y(index as f32 * 0.07),
                Vec3::new(index as f32 * 0.03, -0.2, 0.4),
            )
        })
        .collect::<Vec<_>>();
    let point = Vec3::new(1.7, 0.3, -0.2);

    for &transform in &transforms {
        let expected = MeshQuery::new(&mesh.transformed(transform).unwrap()).closest_point(point);
        let actual = query.instance(transform).unwrap().closest_point(point);
        assert!(actual.position.distance(expected.position) <= 2.0e-5);
        assert_relative_eq!(actual.distance(), expected.distance(), epsilon = 2.0e-5);
    }

    let mut control = Vec::with_capacity(11);
    let mut candidate = Vec::with_capacity(11);
    for (iteration, &transform) in transforms.iter().enumerate() {
        if iteration & 1 == 0 {
            control.push(measure(|| {
                let baked = mesh.transformed(transform).unwrap();
                black_box(MeshQuery::new(&baked).closest_point(point));
            }));
            candidate.push(measure(|| {
                black_box(query.instance(transform).unwrap().closest_point(point));
            }));
        } else {
            candidate.push(measure(|| {
                black_box(query.instance(transform).unwrap().closest_point(point));
            }));
            control.push(measure(|| {
                let baked = mesh.transformed(transform).unwrap();
                black_box(MeshQuery::new(&baked).closest_point(point));
            }));
        }
    }
    let control_median = median(&mut control);
    let candidate_median = median(&mut candidate);
    eprintln!(
        "moving query A/B: triangles={} baked-rebuild={:.3} ms cached-instance={:.6} ms speedup={:.1}x",
        mesh.triangle_count(),
        control_median.as_secs_f64() * 1_000.0,
        candidate_median.as_secs_f64() * 1_000.0,
        control_median.as_secs_f64() / candidate_median.as_secs_f64(),
    );
    assert!(candidate_median < control_median);

    fn measure(mut operation: impl FnMut()) -> Duration {
        let started = Instant::now();
        operation();
        started.elapsed()
    }

    fn median(samples: &mut [Duration]) -> Duration {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode BVH query A/B benchmark"]
fn benchmark_bvh_closest_points_against_parallel_brute_force() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mesh = primitives::deformed_sphere(1.0, 64, 32).unwrap();
    let query = MeshQuery::new(&mesh);
    let points = (0..4_096)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.173).sin() * 1.5,
                (value * 0.317).cos() * 1.5,
                (value * 0.113).sin() * 1.5,
            )
        })
        .collect::<Vec<_>>();

    let expected = brute_force_closest_distances(&mesh, &points);
    let actual = query
        .closest_points(&points)
        .into_iter()
        .map(|sample| sample.distance_squared)
        .collect::<Vec<_>>();
    for (expected, actual) in expected.iter().zip(&actual) {
        assert_relative_eq!(actual, expected, epsilon = 2.0e-6);
    }

    let mut control = Vec::with_capacity(11);
    let mut candidate = Vec::with_capacity(11);
    for iteration in 0..11 {
        if iteration & 1 == 0 {
            control.push(measure(|| {
                black_box(brute_force_closest_distances(&mesh, &points));
            }));
            candidate.push(measure(|| {
                black_box(query.closest_points(&points));
            }));
        } else {
            candidate.push(measure(|| {
                black_box(query.closest_points(&points));
            }));
            control.push(measure(|| {
                black_box(brute_force_closest_distances(&mesh, &points));
            }));
        }
    }
    let control_median = median(&mut control);
    let candidate_median = median(&mut candidate);
    eprintln!(
        "closest-point A/B: triangles={} points={} brute={:.3} ms BVH={:.3} ms speedup={:.2}x",
        mesh.triangle_count(),
        points.len(),
        control_median.as_secs_f64() * 1_000.0,
        candidate_median.as_secs_f64() * 1_000.0,
        control_median.as_secs_f64() / candidate_median.as_secs_f64(),
    );
    assert!(
        candidate_median < control_median,
        "the accepted BVH query path must beat the parallel brute-force control"
    );

    fn measure(mut operation: impl FnMut()) -> Duration {
        let started = Instant::now();
        operation();
        started.elapsed()
    }

    fn median(samples: &mut [Duration]) -> Duration {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn brute_force_closest_distances(mesh: &Mesh, points: &[Vec3]) -> Vec<f32> {
    points
        .par_iter()
        .map(|&point| {
            mesh.triangles()
                .iter()
                .map(|&[a, b, c]| {
                    let closest = reference_closest_point(
                        point,
                        mesh.vertex(a),
                        mesh.vertex(b),
                        mesh.vertex(c),
                    );
                    point.distance_squared(closest)
                })
                .fold(f32::INFINITY, f32::min)
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn reference_closest_point(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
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
        let interpolation = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * interpolation;
    }
    let inverse = (va + vb + vc).recip();
    a + ab * (vb * inverse) + ac * (vc * inverse)
}
