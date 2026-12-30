#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::pointcloud::{PointCloud, PointProjection};
use crater::{
    ClosestProjection, GpuRayHitProjection, Mesh, MeshQuery, Ray, Vec3, primitives,
    validate_gpu_mesh_query_resource_limits, validate_gpu_mesh_raycast_resource_limits,
    validate_gpu_pointcloud_query_resource_limits,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn non_manifold_degenerate_soup() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 1, 2], [5, 5, 6]],
    )
    .unwrap()
}

fn assert_projection_fields_close(expected: &[ClosestProjection], actual: &[ClosestProjection]) {
    assert_eq!(expected.len(), actual.len());
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        let position_error = (expected.position - actual.position).abs().max_element();
        let distance_error = (expected.distance_squared - actual.distance_squared).abs();
        assert!(
            position_error <= 2.0e-5,
            "projection {index} position differs: CPU={:?}, GPU={:?}, error={position_error:e}",
            expected.position,
            actual.position
        );
        assert!(
            distance_error <= 2.0e-5,
            "projection {index} distance squared differs: CPU={}, GPU={}, error={distance_error:e}",
            expected.distance_squared,
            actual.distance_squared
        );
    }
}

fn assert_ray_projection_fields_close(
    expected: &[Option<crater::RayHit>],
    actual: &[Option<GpuRayHitProjection>],
) {
    assert_eq!(expected.len(), actual.len());
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        match (expected, actual) {
            (Some(expected), Some(actual)) => {
                let position_error = (expected.position - actual.position).abs().max_element();
                let distance_error = (expected.distance - actual.distance).abs();
                assert!(
                    position_error <= 2.0e-5,
                    "ray {index} position differs: CPU={:?}, GPU={:?}, error={position_error:e}",
                    expected.position,
                    actual.position
                );
                assert!(
                    distance_error <= 2.0e-5,
                    "ray {index} distance differs: CPU={}, GPU={}, error={distance_error:e}",
                    expected.distance,
                    actual.distance
                );
            }
            (None, None) => {}
            _ => panic!("ray {index} hit/miss differs: CPU={expected:?}, GPU={actual:?}"),
        }
    }
}

fn assert_point_projections_close(expected: &[PointProjection], actual: &[PointProjection]) {
    assert_eq!(expected.len(), actual.len());
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            expected.index, actual.index,
            "point-cloud query {index} selected a different source"
        );
        let error = (expected.distance_squared - actual.distance_squared).abs();
        assert!(
            error <= 2.0e-5,
            "point-cloud query {index} distance differs: CPU={}, GPU={}, error={error:e}",
            expected.distance_squared,
            actual.distance_squared
        );
    }
}

#[test]
fn resident_closest_projections_match_cpu_on_arbitrary_triangle_soup() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = non_manifold_degenerate_soup();
    let points = [
        Vec3::new(0.2, 0.2, 0.4),
        Vec3::new(0.4, -0.3, 0.2),
        Vec3::new(-0.2, 0.1, 0.1),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(2.4, 0.3, 0.0),
        Vec3::new(4.0, 1.0, -0.5),
    ];
    let expected = MeshQuery::new(&mesh).closest_projections(&points);
    let query = device.prepare_mesh_query(&mesh).unwrap();
    assert_eq!(query.vertex_count(), mesh.vertex_count());
    assert_eq!(query.triangle_count(), mesh.triangle_count());
    assert!(query.node_count() > 0);
    assert!(query.max_depth() + 2 <= 32);
    assert!(query.resident_bytes() > 0);
    let mut batch = query.prepare_closest_points(&points).unwrap();
    assert_eq!(batch.query_count(), points.len());
    assert_eq!(batch.point_buffer().size(), points.len() as u64 * 16);
    assert_eq!(batch.output_buffer().size(), points.len() as u64 * 16);
    assert!(batch.resident_bytes() > query.resident_bytes());

    let mut resident = batch.project_resident().unwrap();
    assert_eq!(resident.query_count(), points.len());
    assert_eq!(resident.buffer().size(), points.len() as u64 * 16);
    pollster::block_on(resident.wait_retain()).unwrap();
    let actual = pollster::block_on(resident.download()).unwrap();
    assert_projection_fields_close(&expected, &actual);

    let uploaded = batch.upload_cpu_projections_resident(&expected).unwrap();
    let uploaded = pollster::block_on(uploaded.download()).unwrap();
    assert_eq!(uploaded, expected);
}

#[test]
fn prepared_batch_retains_mesh_query_resources_and_reuses_output() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::cube(2.0).unwrap();
    let points = [Vec3::new(0.1, 0.2, 3.0), Vec3::new(-2.0, 0.4, 0.5)];
    let expected = MeshQuery::new(&mesh).closest_projections(&points);
    let mut batch = {
        let query = device.prepare_mesh_query(&mesh).unwrap();
        query.prepare_closest_points(&points).unwrap()
    };
    for _ in 0..3 {
        let actual = pollster::block_on(batch.project_resident().unwrap().download()).unwrap();
        assert_projection_fields_close(&expected, &actual);
    }
}

#[test]
fn resident_pointcloud_projections_match_cpu_and_retain_duplicates() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mut source = vec![
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 0.0, -3.0),
    ];
    source.extend((0..64).map(|index| {
        Vec3::new(
            10.0 + index as f32 * 0.25,
            (index % 7) as f32,
            (index % 11) as f32,
        )
    }));
    let cloud = PointCloud::new(source).unwrap();
    let points = [
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.1, 1.7, 0.2),
        Vec3::new(-0.4, -0.2, -2.5),
    ];
    let expected = cloud.nearest_projection_batch(&points).unwrap();
    assert_eq!(expected[1].index, 1);
    let query = device.prepare_point_cloud_query(&cloud).unwrap();
    assert_eq!(query.point_count(), cloud.len());
    assert!(query.node_count() > 0);
    assert!(query.max_depth() + 2 <= 64);
    let mut batch = query.prepare_nearest_points(&points).unwrap();
    assert_eq!(batch.point_buffer().size(), points.len() as u64 * 16);
    assert_eq!(batch.output_buffer().size(), points.len() as u64 * 8);
    assert!(batch.resident_bytes() > query.resident_bytes());

    for _ in 0..3 {
        let mut resident = batch.project_resident().unwrap();
        assert_eq!(resident.query_count(), points.len());
        assert_eq!(resident.buffer().size(), points.len() as u64 * 8);
        pollster::block_on(resident.wait_retain()).unwrap();
        let actual = pollster::block_on(resident.download()).unwrap();
        assert_point_projections_close(&expected, &actual);
    }

    let uploaded = batch.upload_cpu_projections_resident(&expected).unwrap();
    let uploaded = pollster::block_on(uploaded.download()).unwrap();
    assert_eq!(uploaded, expected);
}

/// Clouds of at least 2^20 points use 32 threads per query. Exact duplicate
/// samples check that the wide reduction keeps the smallest-source tie rule,
/// and a group mixing wide and narrow members checks per-member pipelines.
#[test]
fn wide_pointcloud_queries_match_cpu_ties_and_mixed_groups() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let side = 102u32;
    let mut source: Vec<Vec3> = (0..side * side * side)
        .map(|index| {
            let (x, y, z) = (index % side, index / side % side, index / (side * side));
            Vec3::new(x as f32, y as f32, z as f32 * 0.5)
        })
        .collect();
    // Every 97th sample is duplicated at the end, so ties have distinct sources.
    let duplicates: Vec<Vec3> = source.iter().step_by(97).copied().collect();
    source.extend(duplicates);
    assert!(source.len() >= 1 << 20);
    let mut seed = 0x2545_f491u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut points: Vec<Vec3> = (0..3000)
        .map(|_| {
            Vec3::new(
                next() * 130.0 - 15.0,
                next() * 130.0 - 15.0,
                next() * 70.0 - 10.0,
            )
        })
        .collect();
    // Queries exactly on duplicated samples must return the lower source.
    points.extend(source.iter().step_by(97 * 31).copied());
    let large = PointCloud::new(source).unwrap();
    let small =
        PointCloud::new((0..5000).map(|i| Vec3::new(i as f32, 0.0, 0.0)).collect()).unwrap();
    let expected_large = large.nearest_projection_batch(&points).unwrap();
    let expected_small = small.nearest_projection_batch(&points).unwrap();

    let large_query = device.prepare_point_cloud_query(&large).unwrap();
    let small_query = device.prepare_point_cloud_query(&small).unwrap();
    let mut wide = large_query.prepare_nearest_points(&points).unwrap();
    let mut narrow = small_query.prepare_nearest_points(&points).unwrap();
    let single = pollster::block_on(wide.project_resident().unwrap().download()).unwrap();
    assert_same_sources(&expected_large, &single);

    let mut group = crater::GpuPreparedPointCloudClosestBatch::project_resident_group([
        &mut narrow,
        &mut wide,
    ])
    .unwrap();
    pollster::block_on(group.wait_retain()).unwrap();
    let outputs = pollster::block_on(group.download_all()).unwrap();
    assert_same_sources(&expected_small, &outputs[0]);
    assert_same_sources(&expected_large, &outputs[1]);
    // 5,000 points: a single batch takes the cooperative pass (from 2^12).
    let single_small = pollster::block_on(narrow.project_resident().unwrap().download()).unwrap();
    assert_same_sources(&expected_small, &single_small);
}

/// Single batches on clouds of 2^12..2^16 points take the cooperative pass
/// (and its FALLBACK_ONLY re-run): a scattered 20k cloud with exact
/// duplicates, queries inside, outside and exactly on duplicated samples.
#[test]
fn medium_cloud_single_batches_match_cpu_ties() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mut seed = 0x51ed_270bu32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let mut source: Vec<Vec3> = (0..20_000)
        .map(|_| Vec3::new(next(), next(), next() * 0.25))
        .collect();
    let duplicates: Vec<Vec3> = source.iter().step_by(41).copied().collect();
    source.extend(duplicates);
    let mut points: Vec<Vec3> = (0..4096)
        .map(|_| Vec3::new(next(), next(), next()) * 3.0)
        .collect();
    points.extend(source.iter().step_by(41 * 7).copied());
    let cloud = PointCloud::new(source).unwrap();
    let expected = cloud.nearest_projection_batch(&points).unwrap();
    let query = device.prepare_point_cloud_query(&cloud).unwrap();
    let mut batch = query.prepare_nearest_points(&points).unwrap();
    for _ in 0..2 {
        let actual = pollster::block_on(batch.project_resident().unwrap().download()).unwrap();
        assert_same_sources(&expected, &actual);
    }
}

/// Same source; distances within a few float ulps (coordinates reach ~100).
fn assert_same_sources(expected: &[PointProjection], actual: &[PointProjection]) {
    assert_eq!(expected.len(), actual.len());
    for (index, (e, a)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            e.index, a.index,
            "query {index} selected a different source"
        );
        let error = (e.distance_squared - a.distance_squared).abs();
        assert!(
            error <= 4.0 * f32::EPSILON * e.distance_squared.max(1.0),
            "query {index}: CPU={}, GPU={}",
            e.distance_squared,
            a.distance_squared
        );
    }
}

/// Single closest-point batches use the cooperative pass at every size;
/// groups use it from 2^17 triangles and the eight-lane kernel below. A mixed
/// group must equal the single batches exactly; for the small sphere that
/// compares the two kernels on exact ties (center and lattice points).
#[test]
fn cooperative_closest_points_match_singles_cpu_and_mixed_groups() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let large = primitives::deformed_sphere(1.0, 300, 230).unwrap();
    assert!(large.triangle_count() >= 1 << 17);
    let small = primitives::uv_sphere(1.0, 32, 16).unwrap();
    let mut seed = 0x51ed_270bu32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let mut points = vec![
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::new(0.0, 0.25, 0.0),
    ];
    for index in 0..3000 {
        let point = Vec3::new(next(), next(), next()) * 3.0;
        points.push(if index % 2 == 0 {
            (point * 4.0).round() / 4.0
        } else {
            point
        });
    }
    let large_query = device.prepare_mesh_query(&large).unwrap();
    let small_query = device.prepare_mesh_query(&small).unwrap();
    let mut large_batch = large_query.prepare_closest_points(&points).unwrap();
    let mut small_batch = small_query.prepare_closest_points(&points).unwrap();
    let large_single =
        pollster::block_on(large_batch.project_resident().unwrap().download()).unwrap();
    let small_single =
        pollster::block_on(small_batch.project_resident().unwrap().download()).unwrap();
    // The CPU traverses its own BVH order, so on an exact or near tie between
    // distinct surface points (lattice queries on a symmetric sphere) it may
    // return the other, equally near point; the distance must agree.
    for (mesh, single) in [(&large, &large_single), (&small, &small_single)] {
        let cpu = MeshQuery::new(mesh).closest_projections(&points);
        for (index, (cpu, gpu)) in cpu.iter().zip(single).enumerate() {
            let error = (cpu.distance_squared - gpu.distance_squared).abs();
            assert!(error <= 2.0e-5, "query {index}: CPU={cpu:?}, GPU={gpu:?}");
        }
    }

    let mut group = crater::GpuPreparedClosestPointBatch::project_resident_group([
        &mut small_batch,
        &mut large_batch,
    ])
    .unwrap();
    pollster::block_on(group.wait_retain()).unwrap();
    let outputs = pollster::block_on(group.download_all()).unwrap();
    assert_eq!(outputs[0], small_single);
    assert_eq!(outputs[1], large_single);
}

/// Watertight first hits through a full BVH: rays from interior points aimed
/// exactly at every vertex and edge midpoint of closed meshes must hit (as
/// the CPU query does), in large batches (one thread per ray) and in single
/// 4,096-ray batches (eight lanes per ray), at the CPU distance.
#[test]
fn first_hit_rays_through_edges_and_vertices_are_watertight() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        primitives::deformed_sphere(1.0, 96, 64).unwrap(),
        primitives::uv_sphere(3.0, 40, 24).unwrap(),
        primitives::cube(2.0).unwrap(),
    ];
    for (index, mesh) in meshes.iter().enumerate() {
        let vertices = mesh.vertices();
        let mut targets: Vec<Vec3> = vertices.iter().map(|&v| Vec3::from(v)).collect();
        for t in mesh.triangles() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if a < b {
                    targets.push(
                        (Vec3::from(vertices[a as usize]) + Vec3::from(vertices[b as usize]))
                            * 0.5,
                    );
                }
            }
        }
        let mut rays = Vec::new();
        for origin in [Vec3::new(0.0131, -0.0207, 0.0071), Vec3::new(0.31, 0.12, -0.27)] {
            for &target in &targets {
                if let Ok(ray) = Ray::new(origin, target - origin) {
                    rays.push((ray, 100.0f32));
                }
            }
        }
        let cpu = MeshQuery::new(mesh);
        let expected: Vec<_> = rays.iter().map(|&(ray, max)| cpu.raycast_max(ray, max)).collect();
        assert!(expected.iter().all(Option::is_some), "mesh {index}: CPU reference misses");
        let query = device.prepare_mesh_query(mesh).unwrap();
        for range in [0..rays.len(), 0..rays.len().min(4096)] {
            let mut batch = query.prepare_first_hit_rays(&rays[range.clone()]).unwrap();
            let hits = pollster::block_on(batch.raycast_first_resident().unwrap().download()).unwrap();
            for (ray, (hit, expected)) in hits.iter().zip(&expected[range.clone()]).enumerate() {
                let expected = expected.unwrap();
                let hit = hit.unwrap_or_else(|| {
                    panic!("mesh {index}, {} rays: ray {ray} leaked (CPU {expected:?})", range.len())
                });
                assert!(
                    (hit.distance - expected.distance).abs() <= 4.0e-6 * expected.distance.max(1.0),
                    "mesh {index}, ray {ray}: GPU {hit:?}, CPU {expected:?}"
                );
            }
        }
    }
}

/// Raw bits of first-hit rows (a miss is all ones), for exact comparisons.
fn ray_row_bits(rows: &[Option<GpuRayHitProjection>]) -> Vec<[u32; 4]> {
    rows.iter()
        .map(|row| match row {
            Some(hit) => [
                hit.position.x.to_bits(),
                hit.position.y.to_bits(),
                hit.position.z.to_bits(),
                hit.distance.to_bits(),
            ],
            None => [u32::MAX; 4],
        })
        .collect()
}

/// The single-submission owned emits (`raycast_first_download` and
/// `raycast_first_download_into`) return rows bit-identical to
/// `raycast_first_resident` + `download`, on closed meshes and a degenerate
/// soup (misses, zero and NaN limits included), in single 4,096-ray batches
/// and larger ones, repeatedly and interleaved with resident calls and CPU
/// uploads into the resident output.
#[test]
fn owned_first_hit_emits_are_bit_identical_to_the_resident_download() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let soup = non_manifold_degenerate_soup();
    let soup_rays = vec![
        (Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(), 10.0),
        (Ray::new(Vec3::new(0.4, 2.0, 0.2), -Vec3::Y).unwrap(), 10.0),
        (Ray::new(Vec3::new(4.0, 1.0, 2.0), -Vec3::Z).unwrap(), 10.0),
        (Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(), 0.5),
        (Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(), -1.0),
        (Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(), f32::NAN),
    ];
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let mut sphere_rays = Vec::new();
    let mut seed = 0x2545_f491u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    for index in 0..9000 {
        let origin = Vec3::new(next(), next(), next()) * 4.0;
        // Every third ray points away from the centre (mostly misses).
        let target = if index % 3 == 0 { origin * 2.0 } else { Vec3::new(next(), next(), next()) * 0.2 };
        if let Ok(ray) = Ray::new(origin, target - origin) {
            sphere_rays.push((ray, if index % 7 == 0 { 1.5 } else { 10.0 }));
        }
    }
    let cube = primitives::cube(2.0).unwrap();
    let cube_rays: Vec<_> = (0..64)
        .map(|i| {
            let origin = Vec3::new(i as f32 * 0.05 - 1.6, 0.3, 3.0);
            (Ray::new(origin, Vec3::new(0.02, -0.01, -1.0)).unwrap(), 10.0)
        })
        .collect();
    for (name, mesh, rays) in [
        ("soup", &soup, &soup_rays[..]),
        ("sphere 4096", &sphere, &sphere_rays[..4096]),
        ("sphere all", &sphere, &sphere_rays[..]),
        ("cube", &cube, &cube_rays[..]),
    ] {
        let query = device.prepare_mesh_query(mesh).unwrap();
        let mut batch = query.prepare_first_hit_rays(rays).unwrap();
        let reference = ray_row_bits(
            &pollster::block_on(batch.raycast_first_resident().unwrap().download()).unwrap(),
        );
        assert_eq!(reference.len(), rays.len());
        let mut reused = vec![None; 3];
        for round in 0..3 {
            let owned = pollster::block_on(batch.raycast_first_download()).unwrap();
            assert_eq!(ray_row_bits(&owned), reference, "{name}: owned emit, round {round}");
            pollster::block_on(batch.raycast_first_download_into(&mut reused)).unwrap();
            assert_eq!(ray_row_bits(&reused), reference, "{name}: reused emit, round {round}");
            // A CPU upload overwrites the resident output; the owned emits
            // recompute and are unaffected, and the resident path recovers.
            let misses = vec![None; rays.len()];
            let uploaded =
                pollster::block_on(batch.upload_cpu_hits_resident(&misses).unwrap().download())
                    .unwrap();
            assert!(uploaded.iter().all(Option::is_none));
            let owned = pollster::block_on(batch.raycast_first_download()).unwrap();
            assert_eq!(ray_row_bits(&owned), reference, "{name}: owned after upload, round {round}");
            let resident = pollster::block_on(batch.raycast_first_resident().unwrap().download())
                .unwrap();
            assert_eq!(ray_row_bits(&resident), reference, "{name}: resident, round {round}");
        }
        // The stream: every call in flight emits the same rows; a full
        // stream refuses another call; an empty one receives nothing.
        let mut stream = batch.first_hit_stream(3);
        let mut rows = vec![None; 1];
        assert!(!pollster::block_on(stream.receive_into(&mut rows)).unwrap());
        assert_eq!(rows.len(), 1);
        for call in 0..7 {
            if stream.in_flight() == 3 {
                assert!(stream.submit().is_err());
                assert!(pollster::block_on(stream.receive_into(&mut rows)).unwrap());
                assert_eq!(ray_row_bits(&rows), reference, "{name}: stream call {call}");
            }
            stream.submit().unwrap();
        }
        let mut received = 0;
        while let Some(owned) = pollster::block_on(stream.receive()).unwrap() {
            assert_eq!(ray_row_bits(&owned), reference, "{name}: stream drain");
            received += 1;
        }
        assert_eq!(received, 3);
        drop(stream);
        // Calls left in flight when a stream is dropped do not disturb the
        // batch.
        let mut stream = batch.first_hit_stream(2);
        stream.submit().unwrap();
        stream.submit().unwrap();
        drop(stream);
        let owned = pollster::block_on(batch.raycast_first_download()).unwrap();
        assert_eq!(ray_row_bits(&owned), reference, "{name}: owned after a dropped stream");
    }
}

#[test]
fn resident_first_hit_rays_match_cpu_on_arbitrary_triangle_soup() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = non_manifold_degenerate_soup();
    let rays = [
        (Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(), 10.0),
        (Ray::new(Vec3::new(0.4, 2.0, 0.2), -Vec3::Y).unwrap(), 10.0),
        (Ray::new(Vec3::new(4.0, 1.0, 2.0), -Vec3::Z).unwrap(), 10.0),
        (Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(), 0.5),
        (Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(), -1.0),
        (
            Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap(),
            f32::NAN,
        ),
    ];
    let expected = MeshQuery::new(&mesh).raycast_max_batch(&rays);
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let mut batch = query.prepare_first_hit_rays(&rays).unwrap();
    assert_eq!(batch.ray_count(), rays.len());
    assert_eq!(batch.ray_buffer().size(), rays.len() as u64 * 32);
    assert_eq!(batch.output_buffer().size(), rays.len() as u64 * 16);
    assert!(batch.resident_bytes() > query.resident_bytes());

    for _ in 0..3 {
        let mut resident = batch.raycast_first_resident().unwrap();
        assert_eq!(resident.ray_count(), rays.len());
        assert_eq!(resident.buffer().size(), rays.len() as u64 * 16);
        pollster::block_on(resident.wait_retain()).unwrap();
        let actual = pollster::block_on(resident.download()).unwrap();
        assert_ray_projection_fields_close(&expected, &actual);
    }

    let uploaded = batch.upload_cpu_hits_resident(&expected).unwrap();
    let uploaded = pollster::block_on(uploaded.download()).unwrap();
    assert_ray_projection_fields_close(&expected, &uploaded);
    for (expected, uploaded) in expected.iter().zip(uploaded) {
        if let (Some(expected), Some(uploaded)) = (expected, uploaded) {
            assert_eq!(expected.position, uploaded.position);
            assert_eq!(expected.distance, uploaded.distance);
        }
    }
}

#[test]
fn closest_query_validation_fails_before_dispatch() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::cube(2.0).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    assert!(matches!(
        query.prepare_closest_points(&[]),
        Err(GpuMeshAssetError::EmptyQueryBatch)
    ));
    assert!(matches!(
        query.prepare_closest_points(&[Vec3::splat(f32::NAN)]),
        Err(GpuMeshAssetError::InvalidQueryPoint { index: 0 })
    ));
    assert!(matches!(
        query.prepare_closest_points(&[Vec3::splat(1.1e18)]),
        Err(GpuMeshAssetError::InvalidQueryPoint { index: 0 })
    ));

    let points = [Vec3::ZERO, Vec3::ONE];
    let mut batch = query.prepare_closest_points(&points).unwrap();
    assert!(matches!(
        batch.upload_cpu_projections_resident(&[ClosestProjection {
            position: Vec3::ZERO,
            distance_squared: 0.0,
        }]),
        Err(GpuMeshAssetError::InvalidClosestProjectionOutputCount {
            provided: 1,
            query_count: 2,
        })
    ));
    let invalid = [
        ClosestProjection {
            position: Vec3::ZERO,
            distance_squared: 0.0,
        },
        ClosestProjection {
            position: Vec3::ZERO,
            distance_squared: f32::NAN,
        },
    ];
    assert!(matches!(
        batch.upload_cpu_projections_resident(&invalid),
        Err(GpuMeshAssetError::InvalidClosestProjectionOutput { index: 1 })
    ));
}

#[test]
fn first_hit_ray_validation_fails_before_dispatch() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::cube(2.0).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    assert!(matches!(
        query.prepare_first_hit_rays(&[]),
        Err(GpuMeshAssetError::EmptyRayBatch)
    ));
    let extreme = Ray::new(Vec3::splat(1.1e18), Vec3::X).unwrap();
    assert!(matches!(
        query.prepare_first_hit_rays(&[(extreme, 1.0)]),
        Err(GpuMeshAssetError::InvalidRayOrigin { index: 0 })
    ));

    let ray = Ray::new(Vec3::new(0.0, 0.0, 3.0), -Vec3::Z).unwrap();
    let mut batch = query.prepare_first_hit_rays(&[(ray, 10.0)]).unwrap();
    assert!(matches!(
        batch.upload_cpu_hits_resident(&[]),
        Err(GpuMeshAssetError::InvalidRayProjectionOutputCount {
            provided: 0,
            ray_count: 1,
        })
    ));
    let mut invalid = MeshQuery::new(&mesh).raycast_max(ray, 10.0).unwrap();
    invalid.distance = f32::NAN;
    assert!(matches!(
        batch.upload_cpu_hits_resident(&[Some(invalid)]),
        Err(GpuMeshAssetError::InvalidRayProjectionOutput { index: 0 })
    ));
}

#[test]
fn pointcloud_query_validation_fails_before_dispatch() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::ONE]).unwrap();
    let query = device.prepare_point_cloud_query(&cloud).unwrap();
    assert!(matches!(
        query.prepare_nearest_points(&[]),
        Err(GpuMeshAssetError::EmptyQueryBatch)
    ));
    assert!(matches!(
        query.prepare_nearest_points(&[Vec3::splat(f32::NAN)]),
        Err(GpuMeshAssetError::InvalidQueryPoint { index: 0 })
    ));
    let mut batch = query
        .prepare_nearest_points(&[Vec3::ZERO, Vec3::ONE])
        .unwrap();
    assert!(matches!(
        batch.upload_cpu_projections_resident(&[PointProjection {
            index: 0,
            distance_squared: 0.0,
        }]),
        Err(GpuMeshAssetError::InvalidPointCloudProjectionOutputCount {
            provided: 1,
            query_count: 2,
        })
    ));
    let invalid = [
        PointProjection {
            index: 0,
            distance_squared: 0.0,
        },
        PointProjection {
            index: 2,
            distance_squared: 0.0,
        },
    ];
    assert!(matches!(
        batch.upload_cpu_projections_resident(&invalid),
        Err(GpuMeshAssetError::InvalidPointCloudProjectionOutput { index: 1 })
    ));
}

#[test]
fn closest_query_resource_limits_are_preflighted_by_exact_layout() {
    let exact = wgpu::Limits {
        max_buffer_size: 48,
        max_storage_buffer_binding_size: 48,
        ..Default::default()
    };
    validate_gpu_mesh_query_resource_limits(&exact, 3, 1, 1, 3).unwrap();

    let positions_too_small = wgpu::Limits {
        max_buffer_size: 47,
        max_storage_buffer_binding_size: 47,
        ..Default::default()
    };
    assert!(matches!(
        validate_gpu_mesh_query_resource_limits(&positions_too_small, 3, 1, 1, 0),
        Err(GpuMeshAssetError::DeviceLimit {
            resource: "query positions",
            required: 48,
            limit: 47,
        })
    ));

    let query_too_small = wgpu::Limits {
        max_buffer_size: 15,
        max_storage_buffer_binding_size: 15,
        ..Default::default()
    };
    assert!(matches!(
        validate_gpu_mesh_query_resource_limits(&query_too_small, 0, 0, 0, 1),
        Err(GpuMeshAssetError::DeviceLimit {
            resource: "closest query points",
            required: 16,
            limit: 15,
        })
    ));
}

#[test]
fn first_hit_grazing_rays_are_not_rejected_by_an_angle_cutoff() {
    let Some(device) = device() else { return };
    let mesh = Mesh::new(
        vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let angle = 2_f32.powi(-24);
    let height = angle * 0.125;
    let direction = Vec3::new(1., 0., -angle);
    let input = [
        (
            Vec3::new(0.25, 0.25, height),
            direction,
            1.,
            Some(Vec3::new(0.375, 0.25, 0.)),
        ),
        (
            Vec3::new(0.25, 0.25, height),
            direction,
            0.125,
            Some(Vec3::new(0.375, 0.25, 0.)),
        ),
        (Vec3::new(0.25, 0.25, height), direction, 0.0625, None),
        (
            Vec3::new(0.375, 0.5, height),
            direction,
            1.,
            Some(Vec3::new(0.5, 0.5, 0.)),
        ),
        (
            Vec3::new(-0.125, 0., height),
            direction,
            1.,
            Some(Vec3::ZERO),
        ),
        (Vec3::new(0.875, 0.25, height), direction, 1., None),
        (Vec3::new(0.25, 0.25, 0.), Vec3::X, 1., None),
        (Vec3::new(0.25, 0.25, height), Vec3::X, 1., None),
        (Vec3::new(0.25, 0.25, -height), direction, 1., None),
    ];
    let rays: Vec<_> = input
        .iter()
        .map(|&(origin, direction, limit, _)| (Ray::new(origin, direction).unwrap(), limit))
        .collect();
    let mut batch = device
        .prepare_mesh_query(&mesh)
        .unwrap()
        .prepare_first_hit_rays(&rays)
        .unwrap();
    let actual = pollster::block_on(batch.raycast_first_resident().unwrap().download()).unwrap();
    let cpu = MeshQuery::new(&mesh);
    let expected: Vec<_> = rays
        .iter()
        .map(|&(ray, limit)| cpu.raycast_max(ray, limit))
        .collect();
    assert_ray_projection_fields_close(&expected, &actual);
    for (value, &(_, _, _, position)) in actual.iter().zip(&input) {
        assert_eq!(value.is_some(), position.is_some());
        if let Some(position) = position {
            let hit = value.unwrap();
            assert!((hit.position - position).abs().max_element() <= 2e-6);
            assert!((hit.distance - 0.125).abs() <= 2e-6);
        }
    }
}

#[test]
fn first_hit_ray_resource_limits_are_preflighted_by_exact_layout() {
    let exact = wgpu::Limits {
        max_buffer_size: 64,
        max_storage_buffer_binding_size: 64,
        ..Default::default()
    };
    validate_gpu_mesh_raycast_resource_limits(&exact, 2).unwrap();

    let rays_too_small = wgpu::Limits {
        max_buffer_size: 63,
        max_storage_buffer_binding_size: 63,
        ..Default::default()
    };
    assert!(matches!(
        validate_gpu_mesh_raycast_resource_limits(&rays_too_small, 2),
        Err(GpuMeshAssetError::DeviceLimit {
            resource: "first-hit rays",
            required: 64,
            limit: 63,
        })
    ));
}

#[test]
fn pointcloud_query_resource_limits_are_preflighted_by_exact_layout() {
    let exact = wgpu::Limits {
        max_buffer_size: 64,
        max_storage_buffer_binding_size: 64,
        ..Default::default()
    };
    validate_gpu_pointcloud_query_resource_limits(&exact, 4, 2, 4).unwrap();

    let nodes_too_small = wgpu::Limits {
        max_buffer_size: 63,
        max_storage_buffer_binding_size: 63,
        ..Default::default()
    };
    assert!(matches!(
        validate_gpu_pointcloud_query_resource_limits(&nodes_too_small, 0, 2, 0),
        Err(GpuMeshAssetError::DeviceLimit {
            resource: "point-cloud BVH nodes",
            required: 64,
            limit: 63,
        })
    ));

    let output_too_small = wgpu::Limits {
        max_buffer_size: 7,
        max_storage_buffer_binding_size: 7,
        ..Default::default()
    };
    assert!(matches!(
        validate_gpu_pointcloud_query_resource_limits(&output_too_small, 0, 0, 1),
        Err(GpuMeshAssetError::DeviceLimit {
            resource: "point-cloud query points",
            required: 16,
            limit: 7,
        })
    ));
}

#[test]
fn first_hit_oblique_shared_edges_keep_the_nearest_cube_face() {
    let Some(device) = device() else { return };
    eprintln!("SHARED EDGE actual adapter={}", device.adapter_name());
    let rotate = |v: Vec3, axis: usize| match axis {
        0 => v,
        1 => Vec3::new(v.z, v.x, v.y),
        _ => Vec3::new(v.y, v.z, v.x),
    };
    let mut checked = 0;
    for exponent in [-40, 0, 50] {
        let scale = 2_f32.powi(exponent);
        for axis in 0..3 {
            let major = [2, 0, 1][axis];
            for reverse in [false, true] {
                let source = primitives::cube(2. * scale).unwrap();
                let vertices = source
                    .vertices()
                    .iter()
                    .map(|p| rotate(Vec3::from(*p), axis).to_array())
                    .collect();
                let faces = source
                    .triangles()
                    .iter()
                    .map(|face| {
                        if reverse {
                            [face[2], face[1], face[0]]
                        } else {
                            *face
                        }
                    })
                    .collect();
                let mesh = Mesh::new(vertices, faces).unwrap();
                let query = device.prepare_mesh_query(&mesh).unwrap();
                for step in [-4., -1., 0., 1., 4.] {
                    // The unperturbed unit-scale ray previously skipped z=1
                    // and reported the far z=-1 face. Neighbors straddle the
                    // shared diagonal but stay well INSIDE the complete face.
                    let origin = rotate(
                        Vec3::new(-0.234375, -0.1640625 + step * 2_f32.powi(-24), 2.125) * scale,
                        axis,
                    );
                    let direction = rotate(Vec3::new(0.015625, -0.046875, -1.), axis);
                    let ray = Ray::new(origin, direction).unwrap();
                    let limits = [
                        10. * scale,
                        0.5 * scale,
                        0.,
                        -scale,
                        f32::NAN,
                        f32::INFINITY,
                    ];
                    let input: Vec<_> = limits.into_iter().map(|limit| (ray, limit)).collect();
                    let mut batch = query.prepare_first_hit_rays(&input).unwrap();
                    let actual =
                        pollster::block_on(batch.raycast_first_resident().unwrap().download())
                            .unwrap();
                    // Independent cube-plane oracle, using the ACTUAL normalized
                    // f32 ray as exact f64 inputs, not another library traversal.
                    let distance = (f64::from(scale) - f64::from(ray.origin()[major]))
                        / f64::from(ray.direction()[major]);
                    assert!(distance > 0.);
                    let expected: [f64; 3] = std::array::from_fn(|k| {
                        f64::from(ray.origin()[k]) + f64::from(ray.direction()[k]) * distance
                    });
                    assert!(
                        expected
                            .iter()
                            .enumerate()
                            .all(|(k, p)| k == major || p.abs() < f64::from(scale) * 0.75)
                    );
                    for (value, limit) in actual.iter().zip(limits) {
                        let hit_expected = f64::from(limit) >= distance;
                        assert_eq!(
                            value.is_some(),
                            hit_expected,
                            "scale={scale} axis={axis} reverse={reverse} step={step} limit={limit}"
                        );
                        if let Some(value) = value {
                            let tolerance = f64::from(scale) * 4e-6;
                            assert!((f64::from(value.distance) - distance).abs() <= tolerance);
                            for (k, coordinate) in expected.iter().enumerate() {
                                assert!(
                                    (f64::from(value.position[k]) - coordinate).abs() <= tolerance,
                                    "axis={axis} scale={scale} nearest face={expected:?}, GPU={value:?}"
                                );
                            }
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 540);
    eprintln!(
        "SHARED EDGE independently verified {checked} scale/rotation/winding/neighbor/clipping cases"
    );
}

#[test]
fn resident_query_groups_match_singletons_in_one_submission() {
    use crater::{
        GpuPreparedClosestPointBatch, GpuPreparedFirstHitRayBatch,
        GpuPreparedPointCloudClosestBatch,
    };
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Heterogeneous members: different sources and batch sizes per member.
    let meshes = [
        non_manifold_degenerate_soup(),
        primitives::cube(2.0).unwrap(),
        primitives::uv_sphere(1.5, 24, 12).unwrap(),
    ];
    let points: Vec<Vec<Vec3>> = (0..meshes.len())
        .map(|member| {
            (0..5 + 300 * member)
                .map(|i| {
                    let t = i as f32 * 0.37 + member as f32;
                    Vec3::new(t.sin() * 2.5, (t * 1.3).cos() * 2.0, (t * 0.7).sin() * 3.0)
                })
                .collect()
        })
        .collect();
    let queries: Vec<_> = meshes
        .iter()
        .map(|mesh| device.prepare_mesh_query(mesh).unwrap())
        .collect();

    let mut closest: Vec<_> = queries
        .iter()
        .zip(&points)
        .map(|(query, points)| query.prepare_closest_points(points).unwrap())
        .collect();
    let singles: Vec<_> = closest
        .iter_mut()
        .map(|batch| pollster::block_on(batch.project_resident().unwrap().download()).unwrap())
        .collect();
    for _ in 0..2 {
        let mut group =
            GpuPreparedClosestPointBatch::project_resident_group(closest.iter_mut()).unwrap();
        assert_eq!(group.len(), meshes.len());
        assert!(group.buffer(meshes.len()).is_none());
        pollster::block_on(group.wait_retain()).unwrap();
        pollster::block_on(group.wait_retain()).unwrap();
        assert_eq!(pollster::block_on(group.download_all()).unwrap(), singles);
    }
    for ((mesh, points), single) in meshes.iter().zip(&points).zip(&singles) {
        assert_projection_fields_close(&MeshQuery::new(mesh).closest_projections(points), single);
    }

    let rays: Vec<Vec<(Ray, f32)>> = points
        .iter()
        .map(|points| {
            points
                .iter()
                .map(|&origin| {
                    (
                        Ray::new(origin, -origin.normalize_or(Vec3::Z)).unwrap(),
                        10.0,
                    )
                })
                .collect()
        })
        .collect();
    let mut first_hit: Vec<_> = queries
        .iter()
        .zip(&rays)
        .map(|(query, rays)| query.prepare_first_hit_rays(rays).unwrap())
        .collect();
    let singles: Vec<_> = first_hit
        .iter_mut()
        .map(|batch| {
            pollster::block_on(batch.raycast_first_resident().unwrap().download()).unwrap()
        })
        .collect();
    let group =
        GpuPreparedFirstHitRayBatch::raycast_first_resident_group(first_hit.iter_mut()).unwrap();
    assert_eq!(pollster::block_on(group.download_all()).unwrap(), singles);
    for ((mesh, rays), single) in meshes.iter().zip(&rays).zip(&singles) {
        assert_ray_projection_fields_close(&MeshQuery::new(mesh).raycast_max_batch(rays), single);
    }

    let clouds: Vec<_> = meshes
        .iter()
        .map(|mesh| {
            PointCloud::new(mesh.vertices().iter().map(|&p| Vec3::from(p)).collect()).unwrap()
        })
        .collect();
    let cloud_queries: Vec<_> = clouds
        .iter()
        .map(|cloud| device.prepare_point_cloud_query(cloud).unwrap())
        .collect();
    let mut nearest: Vec<_> = cloud_queries
        .iter()
        .zip(&points)
        .map(|(query, points)| query.prepare_nearest_points(points).unwrap())
        .collect();
    let singles: Vec<_> = nearest
        .iter_mut()
        .map(|batch| pollster::block_on(batch.project_resident().unwrap().download()).unwrap())
        .collect();
    let group =
        GpuPreparedPointCloudClosestBatch::project_resident_group(nearest.iter_mut()).unwrap();
    assert_eq!(pollster::block_on(group.download_all()).unwrap(), singles);
    for ((cloud, points), single) in clouds.iter().zip(&points).zip(&singles) {
        assert_point_projections_close(&cloud.nearest_projection_batch(points).unwrap(), single);
    }

    assert!(matches!(
        GpuPreparedClosestPointBatch::project_resident_group(std::iter::empty()),
        Err(GpuMeshAssetError::EmptyAssetGroup)
    ));
    let other = self::device().unwrap();
    let mut foreign = other
        .prepare_point_cloud_query(&clouds[0])
        .unwrap()
        .prepare_nearest_points(&points[0])
        .unwrap();
    assert!(matches!(
        GpuPreparedPointCloudClosestBatch::project_resident_group([&mut nearest[0], &mut foreign]),
        Err(GpuMeshAssetError::ForeignGroupMember { index: 1 })
    ));
}

#[test]
fn signed_distances_match_cpu_signed_distance() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        (
            "deformed-large",
            primitives::deformed_sphere(1.0, 300, 230).unwrap(),
        ),
        ("uv-sphere", primitives::uv_sphere(1.0, 32, 16).unwrap()),
        ("cube", primitives::cube(1.0).unwrap()),
        ("soup", non_manifold_degenerate_soup()),
    ];
    let mut seed = 0x2545_f491u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let mut points = vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 0.5), Vec3::splat(0.5)];
    for index in 0..4000 {
        let point = Vec3::new(next(), next(), next()) * 3.0;
        points.push(if index % 2 == 0 {
            (point * 4.0).round() / 4.0
        } else {
            point
        });
    }
    let rules = [
        crater::FillRule::OrientedSheet,
        crater::FillRule::EvenOdd,
    ];
    for (rule, (name, mesh)) in rules
        .into_iter()
        .flat_map(|rule| meshes.iter().map(move |mesh| (rule, mesh)))
    {
        let cpu = MeshQuery::new(mesh).signed_distances(&points, rule);
        let query = device.prepare_mesh_query(mesh).unwrap();
        let mut batch = query.prepare_signed_distances(&points, rule).unwrap();
        assert!(batch.is_signed());
        let gpu = pollster::block_on(
            batch
                .project_resident()
                .unwrap()
                .download_signed_distances(),
        )
        .unwrap();
        let mut sign_mismatches = 0;
        for (index, (&c, &g)) in cpu.iter().zip(&gpu).enumerate() {
            assert!(
                (c.abs() - g.abs()).abs() <= 1.0e-5,
                "{name} query {index}: CPU={c}, GPU={g}"
            );
            // Points on the surface (|d| ~ 1e-8, e.g. a sphere pole) have no
            // meaningful side; elsewhere the sign must agree.
            if c.is_sign_negative() != g.is_sign_negative() && c.abs().max(g.abs()) > 1.0e-6 {
                sign_mismatches += 1;
                eprintln!(
                    "{name} {rule:?} query {index} {:?}: CPU={c}, GPU={g}",
                    points[index]
                );
            }
        }
        assert_eq!(sign_mismatches, 0, "{name} {rule:?}");
        // Groups use the eight-lane kernel below 2^17 triangles; same result.
        let mut group =
            crater::GpuPreparedClosestPointBatch::project_resident_group([&mut batch])
                .unwrap();
        pollster::block_on(group.wait_retain()).unwrap();
        let outputs = pollster::block_on(group.download_all()).unwrap();
        assert_eq!(
            crater::gpu_mesh_query::signed_distances(&outputs[0]),
            gpu,
            "{name}"
        );
    }
}

#[test]
fn refittable_query_matches_cpu_after_deformation() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let source = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let mut refittable = device.prepare_refittable_mesh_query(&source).unwrap();
    let mut seed = 0x0bad_5eedu32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let points: Vec<Vec3> = (0..3000)
        .map(|_| Vec3::new(next(), next(), next()) * 3.0)
        .collect();
    let rays: Vec<(Ray, f32)> = points
        .iter()
        .map(|&p| (Ray::new(p, -p.normalize_or(Vec3::Z)).unwrap(), 10.0))
        .collect();
    for (frame, amplitude) in [0.3f32, -0.2, 0.45].into_iter().enumerate() {
        let positions: Vec<[f32; 3]> = source
            .vertices()
            .iter()
            .map(|&[x, y, z]| {
                let s = 1.0 + amplitude * (3.0 * x).sin() * (2.0 * z).cos();
                [x * s, y * (1.0 + 0.5 * amplitude), z * s]
            })
            .collect();
        let deformed = Mesh::new(positions.clone(), source.triangles().to_vec()).unwrap();
        // Keeps the frame-1 smoothing output alive until the refit is used.
        let mut smoothing = None;
        if frame == 1 {
            // GPU-resident positions: zero smoothing passes copy the source.
            let prepared = smoothing
                .insert(pollster::block_on(device.prepare_uniform_smoothing(&deformed)).unwrap());
            let mut resident = prepared.smooth_resident(0).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            refittable
                .update_positions_from_buffer(resident.buffer().unwrap())
                .unwrap();
        } else {
            refittable.update_positions(&positions).unwrap();
        }
        // The emit returns the positions the query refitted against.
        let emitted = pollster::block_on(refittable.download_positions()).unwrap();
        assert_eq!(emitted, positions, "frame {frame}");
        let cpu = MeshQuery::new(&deformed);
        let query = refittable.query();
        let mut closest = query.prepare_closest_points(&points).unwrap();
        let gpu = pollster::block_on(closest.project_resident().unwrap().download()).unwrap();
        for (index, (c, g)) in cpu
            .closest_projections(&points)
            .iter()
            .zip(&gpu)
            .enumerate()
        {
            assert!(
                (c.distance_squared - g.distance_squared).abs() <= 2.0e-5,
                "frame {frame} closest {index}: CPU={c:?}, GPU={g:?}"
            );
        }
        for rule in [
            crater::FillRule::EvenOdd,
            crater::FillRule::OrientedSheet,
        ] {
            let mut signed = query.prepare_signed_distances(&points, rule).unwrap();
            let gpu = pollster::block_on(
                signed
                    .project_resident()
                    .unwrap()
                    .download_signed_distances(),
            )
            .unwrap();
            for (index, (&c, &g)) in cpu
                .signed_distances(&points, rule)
                .iter()
                .zip(&gpu)
                .enumerate()
            {
                assert!(
                    (c.abs() - g.abs()).abs() <= 1.0e-5,
                    "frame {frame} {rule:?} {index}"
                );
                assert!(
                    c.abs().max(g.abs()) <= 1.0e-6 || c.is_sign_negative() == g.is_sign_negative(),
                    "frame {frame} {rule:?} {index}: CPU={c}, GPU={g}"
                );
            }
        }
        let mut hits = query.prepare_first_hit_rays(&rays).unwrap();
        let gpu = pollster::block_on(hits.raycast_first_resident().unwrap().download()).unwrap();
        for (index, (c, g)) in cpu.raycast_max_batch(&rays).iter().zip(&gpu).enumerate() {
            match (c, g) {
                (None, None) => {}
                (Some(c), Some(g)) => assert!(
                    (c.distance - g.distance).abs() <= 1.0e-4,
                    "frame {frame} ray {index}: CPU={c:?}, GPU={g:?}"
                ),
                _ => panic!("frame {frame} ray {index}: CPU={c:?}, GPU={g:?}"),
            }
        }
    }
}

#[test]
fn first_hits_name_the_triangle_on_the_device_of_the_boolean_engine() {
    let Ok(engine) = crater::GpuEngine::new_blocking() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let device = pollster::block_on(engine.mesh_device()).unwrap();
    let mesh = crater::primitives::uv_sphere(1.0, 48, 24).unwrap();
    let rays: Vec<_> = (0..500)
        .map(|i| {
            let angle = i as f32 * 0.7;
            let origin = Vec3::new(angle.cos() * 2.0, (i as f32 / 250.0) - 1.0, angle.sin() * 2.0);
            let toward = Vec3::new((i % 7) as f32 * 0.2 - 0.6, 0.1, (i % 5) as f32 * 0.4 - 0.8);
            (Ray::new(origin, toward - origin).unwrap(), 10.0)
        })
        .collect();
    let cpu = MeshQuery::new(&mesh).raycast_max_batch(&rays);
    let found = device.prepare_mesh_query(&mesh).unwrap().first_hits(&rays).unwrap();
    assert_eq!(found.row_buffer().size(), 500 * 16);
    assert_eq!(found.triangle_buffer().size(), 500 * 4);
    let gpu = pollster::block_on(found.download()).unwrap();
    let places: Vec<_> = gpu.iter().map(|hit| hit.map(|(place, _)| place)).collect();
    assert_ray_projection_fields_close(&cpu, &places);
    let hits = cpu.iter().flatten().zip(gpu.iter().flatten());
    let (same, all) = hits.fold((0, 0), |(same, all), (cpu, (_, triangle))| {
        (same + usize::from(cpu.triangle == *triangle), all + 1)
    });
    // On a shared edge both triangles are right.
    assert!(all > 200 && same * 50 >= all * 49, "{same} of {all} name the same triangle");
}
