use super::*;

fn test_rays(count: usize) -> Vec<(Ray, f32)> {
    let tiny = f32::from_bits(1);
    let directions = [
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
        Vec3::new(1.0, 1.0, 0.25),
        Vec3::new(0.25, -1.0, -1.0),
        Vec3::new(-1.0, 0.25, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(1.0, -0.0, tiny),
        Vec3::new(tiny, -1.0, -0.0),
        Vec3::new(-0.0, tiny, 1.0),
    ];
    (0..count)
        .map(|index| {
            let direction = directions[index % directions.len()].normalize();
            let origin = match index % 7 {
                0 => -direction * 3.0,
                1 => direction * 3.0,
                2 => Vec3::ZERO,
                3 => Vec3::splat(0.5),
                4 => -direction * f32::MAX,
                _ => -direction * 2.0 + Vec3::splat(0.125),
            };
            let limit = match index % 13 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 => -1.0,
                3 => -0.0,
                4 => 0.0,
                5 => 1.5,
                6 => 1.5_f32.next_up(),
                7 => 1.5_f32.next_down(),
                _ => f32::INFINITY,
            };
            (Ray::new(origin, direction).unwrap(), limit)
        })
        .collect()
}

fn bits(hit: Option<RayProjection>) -> Option<([u32; 3], u32)> {
    hit.map(|hit| {
        (
            hit.position.to_array().map(f32::to_bits),
            hit.distance.to_bits(),
        )
    })
}

#[test]
fn prepared_batch_retains_order_ray_bits_bounds_and_dominant_axis_ties() {
    for count in [0, 1, 31, 32, 33, 511, 512, 513, 1_023, 1_025] {
        let rays = test_rays(count);
        let batch = PreparedRayBatch::new(&rays);
        assert_eq!(batch.len(), count);
        assert_eq!(batch.is_empty(), count == 0);
        for (prepared, &(ray, limit)) in batch.rays.iter().zip(&rays) {
            assert_eq!(prepared.max_distance.to_bits(), limit.to_bits());
            assert_eq!(
                prepared.traversal.ray.origin.to_array().map(f32::to_bits),
                ray.origin().to_array().map(f32::to_bits)
            );
            assert_eq!(
                prepared
                    .traversal
                    .ray
                    .direction
                    .to_array()
                    .map(f32::to_bits),
                ray.direction().to_array().map(f32::to_bits)
            );
        }
    }
    let batch = PreparedRayBatch::new(&test_rays(512));
    assert_eq!(batch.rays[6].traversal.prepared_ray.dominant_axis(), 1);
    for index in [7, 8, 9] {
        assert_eq!(batch.rays[index].traversal.prepared_ray.dominant_axis(), 2);
    }
}

#[test]
fn prepared_projections_preserve_scalar_bits_at_mesh_and_batch_dispatch_boundaries() {
    let cube = crate::primitives::cube(1.0).unwrap();
    let pools = [1, 4].map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    });
    for triangle_count in [1, 4_095, 4_096, 4_097] {
        let triangles = (0..triangle_count)
            .map(|index| {
                if index % 17 == 16 {
                    [0, 0, 0]
                } else {
                    let [a, b, c] = cube.triangles()[index % cube.triangle_count()];
                    if index % 5 == 0 { [a, c, b] } else { [a, b, c] }
                }
            })
            .collect();
        let mesh = Mesh::new(cube.vertices().to_vec(), triangles).unwrap();
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let query = MeshQuery::new_with_strategy(&mesh, strategy);
            let mut output = Vec::with_capacity(1_025);
            for count in [512, 513, 1_025, 511, 0, 33] {
                let rays = test_rays(count);
                let batch = PreparedRayBatch::new(&rays);
                let expected: Vec<_> = rays
                    .iter()
                    .map(|&(ray, limit)| bits(query.raycast_projection_max(ray, limit)))
                    .collect();
                for pool in &pools {
                    output.resize(
                        count,
                        Some(RayProjection {
                            position: Vec3::splat(123.0),
                            distance: 123.0,
                        }),
                    );
                    output.fill(Some(RayProjection {
                        position: Vec3::splat(123.0),
                        distance: 123.0,
                    }));
                    pool.install(|| query.raycast_prepared_projections_into(&batch, &mut output));
                    assert_eq!(
                        output.iter().copied().map(bits).collect::<Vec<_>>(),
                        expected
                    );
                    assert_eq!(output.capacity(), 1_025);
                }
            }
        }
    }
}

#[test]
fn prepared_projections_reuse_and_clone_ray_inputs_without_caching_mesh_results() {
    let first = crate::primitives::cube(1.0).unwrap();
    let second = first
        .transformed(Mat4::from_translation(Vec3::splat(100.0)))
        .unwrap();
    let rays: Vec<_> = (0..513)
        .map(|index| {
            let direction = [Vec3::X, Vec3::Y, Vec3::Z][index % 3];
            (Ray::new(-direction * 3.0, direction).unwrap(), 10.0)
        })
        .collect();
    let prepared = PreparedRayBatch::new(&rays);
    let clone = prepared.clone();
    let mut output = Vec::new();
    for (mesh, expected_hit) in [(&first, true), (&second, false), (&first, true)] {
        let query = MeshQuery::new(mesh);
        for batch in [&prepared, &clone] {
            query.raycast_prepared_projections_into(batch, &mut output);
            assert_eq!(output.len(), rays.len());
            assert!(output.iter().all(|hit| hit.is_some() == expected_hit));
            for (hit, &(ray, limit)) in output.iter().zip(&rays) {
                assert_eq!(bits(*hit), bits(query.raycast_projection_max(ray, limit)));
            }
        }
    }
}
