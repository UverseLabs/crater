#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::pointcloud::PointCloud;
use crater::{Vec3, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

#[test]
fn gpu_knn_matches_cpu_order() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 200, 120).unwrap();
    let mut samples: Vec<Vec3> = mesh.vertices().iter().map(|&p| Vec3::from(p)).collect();
    // Exact duplicates tie on distance: the smaller index must come first.
    samples.extend(samples[..500].to_vec());
    let tiny: Vec<Vec3> = samples[..5].to_vec();
    let mut seed = 0x1357_9bdfu32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let mut queries: Vec<Vec3> = (0..3000)
        .map(|_| Vec3::new(next(), next(), next()) * 2.5)
        .collect();
    queries.extend(samples[..50].iter().copied());
    // Under GPU_KNN_COOP_POINTS (2^12), k < 8: the lane kernel alone.
    let small: Vec<Vec3> = primitives::deformed_sphere(1.0, 40, 30)
        .unwrap()
        .vertices()
        .iter()
        .map(|&p| Vec3::from(p))
        .collect();
    assert!(small.len() < 1 << 12);
    // Cooperative passes with a deep tree.
    let large: Vec<Vec3> = primitives::deformed_sphere(1.0, 300, 230)
        .unwrap()
        .vertices()
        .iter()
        .map(|&p| Vec3::from(p))
        .collect();
    assert!(large.len() >= 1 << 16);
    for (name, cloud_points) in [
        ("sphere", samples),
        ("tiny", tiny),
        ("small", small),
        ("large", large),
    ] {
        let cpu = PointCloud::new(cloud_points.clone()).unwrap();
        let gpu = device
            .prepare_point_cloud_query(&PointCloud::new(cloud_points).unwrap())
            .unwrap();
        for k in [1usize, 4, 8, 32] {
            let expected = cpu.knn_batch(&queries, k).unwrap();
            let mut batch = gpu.prepare_knn(&queries, k).unwrap();
            let actual = pollster::block_on(batch.knn_resident().unwrap().download()).unwrap();
            for (q, (e, a)) in expected.iter().zip(&actual).enumerate() {
                assert_eq!(e.len(), a.len(), "{name} k={k} query {q}");
                for (rank, (en, an)) in e.iter().zip(a).enumerate() {
                    let ed = en.distance_squared;
                    let ad = f64::from(an.distance_squared);
                    let tolerance = 1.0e-5 * ed.max(1.0e-6);
                    assert!(
                        (ed - ad).abs() <= tolerance,
                        "{name} k={k} query {q} rank {rank}: CPU {en:?}, GPU {an:?}"
                    );
                    // A different index is only allowed between neighbors
                    // within f32 rounding of each other.
                    if en.index != an.index {
                        let swapped = e.iter().any(|other| {
                            other.index == an.index
                                && (other.distance_squared - ed).abs() <= tolerance
                        });
                        let near_kth = (e.last().unwrap().distance_squared - ed).abs() <= tolerance;
                        assert!(
                            swapped || near_kth,
                            "{name} k={k} query {q} rank {rank}: CPU {en:?}, GPU {an:?}"
                        );
                    }
                }
            }
        }
    }
}

/// One-submission groups give every member exactly its own batch's rows.
#[test]
fn gpu_knn_group_matches_single_batches() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mut seed = 0x2468_ace0u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let queries: Vec<Vec3> = (0..2000)
        .map(|_| Vec3::new(next(), next(), next()) * 2.5)
        .collect();
    let clouds: Vec<_> = [(24u32, 12u32), (200, 120), (300, 230)]
        .into_iter()
        .map(|(segments, rings)| {
            let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
            let cloud =
                PointCloud::new(mesh.vertices().iter().map(|&p| Vec3::from(p)).collect())
                    .unwrap();
            device.prepare_point_cloud_query(&cloud).unwrap()
        })
        .collect();
    let mut batches: Vec<_> = clouds
        .iter()
        .zip([4usize, 8, 32])
        .map(|(cloud, k)| cloud.prepare_knn(&queries, k).unwrap())
        .collect();
    let single: Vec<_> = batches
        .iter_mut()
        .map(|batch| pollster::block_on(batch.knn_resident().unwrap().download()).unwrap())
        .collect();
    let mut group =
        crater::GpuPreparedPointCloudKnnBatch::knn_resident_group(batches.iter_mut()).unwrap();
    assert_eq!(group.len(), 3);
    pollster::block_on(group.wait_retain()).unwrap();
    let grouped = pollster::block_on(group.download_all()).unwrap();
    assert_eq!(grouped.len(), single.len());
    for (member, (g, s)) in grouped.iter().zip(&single).enumerate() {
        assert_eq!(g, s, "member {member}");
    }
    // Flat host rows (single and group emits) hold the same neighbors.
    let group =
        crater::GpuPreparedPointCloudKnnBatch::knn_resident_group(batches.iter_mut()).unwrap();
    let flat = pollster::block_on(group.download_all_rows()).unwrap();
    for (member, (rows, s)) in flat.iter().zip(&single).enumerate() {
        assert_eq!(rows.len(), queries.len());
        assert_eq!(rows.as_slice().len(), queries.len() * rows.k());
        for (query, expected) in s.iter().enumerate() {
            assert_eq!(rows.row(query), expected.as_slice(), "member {member} query {query}");
        }
    }
    let rows = pollster::block_on(batches[2].knn_resident().unwrap().download_rows()).unwrap();
    assert_eq!(rows, flat[2]);
}

#[test]
fn gpu_point_normals_match_cpu() {
    use crater::pointcloud::{NormalEstimationOptions, NormalOrientation, NormalQuality};
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // A coarse sphere's pole rings make arc-shaped (strongly curved)
    // neighborhoods; a fine one is nearly planar everywhere.
    // Clouds of at least 2^13 samples take the throughput paths (normal
    // estimation queries every sample): one thread per query, or
    // `knn_select` below 2^16 queries with 16+ neighbors (14.8k, k = 16).
    for (segments, rings) in [(32u32, 16u32), (150, 100), (300, 230), (512, 300)] {
        let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let cloud =
            PointCloud::new(mesh.vertices().iter().map(|&p| Vec3::from(p)).collect()).unwrap();
        let gpu = device.prepare_point_cloud_query(&cloud).unwrap();
        for (k, orientation) in [
            (8usize, NormalOrientation::Canonical),
            (16, NormalOrientation::AwayFromPoint(Vec3::ZERO)),
            (4, NormalOrientation::TowardPoint(Vec3::new(0.0, 5.0, 0.0))),
        ] {
            let expected = cloud
                .estimate_normals(NormalEstimationOptions {
                    neighbor_count: k,
                    orientation,
                })
                .unwrap();
            let mut prepared = gpu.prepare_normal_estimation(&cloud, k).unwrap();
            let actual =
                pollster::block_on(prepared.estimate_resident(orientation).unwrap().download())
                    .unwrap();
            // GPU-only estimation: fence, then the same rows on request.
            let mut on_gpu = prepared.estimate_on_gpu(orientation).unwrap();
            pollster::block_on(on_gpu.wait_retain()).unwrap();
            assert_eq!(on_gpu.buffer().size(), actual.len() as u64 * 16);
            assert_eq!(pollster::block_on(on_gpu.download()).unwrap(), actual);
            // Only the 150x100 cloud has f32-against-f64 ties at the k-th
            // distance (mirror-symmetric samples about the equator; 49-83 of
            // 14.8k rows differ from the CPU, identically in `knn_select` and
            // the lane kernel), which may pick another last neighbor and tilt
            // a normal slightly. Every other cloud keeps the strict direction
            // check; quality classes may differ only for near-degenerate
            // neighborhoods (at most 0.1%) on every cloud.
            let ties = (segments, rings) == (150, 100);
            let mut differing = 0;
            for (index, (e, a)) in expected.samples.iter().zip(&actual).enumerate() {
                if e.quality != a.quality {
                    differing += 1;
                    continue;
                }
                if e.quality == NormalQuality::Valid && e.normal.dot(a.normal) <= 1.0 - 1.0e-4 {
                    assert!(
                        ties,
                        "{segments}x{rings} k={k} sample {index}: CPU {:?}, GPU {:?}",
                        e.normal,
                        a.normal
                    );
                    differing += 1;
                }
            }
            assert!(
                differing * 1000 <= actual.len(),
                "{segments}x{rings} k={k}: {differing} quality or direction differences"
            );
        }
    }
}

/// Integer lattice clouds: every squared distance is exact in f32 and f64,
/// with many exact ties (broken by index), so the GPU rows must equal the
/// CPU's exactly. Covers the latency kernels (`knn_coop` below k = 8,
/// `knn_select` from 8, on clouds of at least 2^12 points) and the
/// throughput kernels (at least 2^13 queries: one thread per query,
/// `knn_select` from k = 16).
#[test]
fn gpu_knn_matches_cpu_exactly_on_lattices() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let side = 22;
    let lattice: Vec<Vec3> = (0..side * side * side)
        .map(|i| Vec3::new((i % side) as f32, (i / side % side) as f32, (i / (side * side)) as f32))
        .collect();
    // 6,000 identical samples plus a small lattice: maximal ties.
    let mut stacked = vec![Vec3::splat(3.0); 6000];
    stacked.extend(lattice[..1000].iter().copied());
    let latency: Vec<Vec3> = (0..341)
        .map(|i| {
            let i = i as f32;
            Vec3::new((i * 7.0) % 25.0 - 1.5, (i * 3.0) % 23.0 - 0.75, (i * 5.0) % 24.0 - 0.5)
        })
        .collect();
    let throughput: Vec<Vec3> = (0..9261)
        .map(|i| {
            let (x, y, z) = (i % 21, i / 21 % 21, i / 441);
            Vec3::new(x as f32 + 0.5, y as f32 + 0.25, z as f32 + 0.125)
        })
        .collect();
    assert!(throughput.len() >= 1 << 13);
    for (name, points) in [("lattice", lattice), ("stacked", stacked)] {
        let cpu = PointCloud::new(points.clone()).unwrap();
        let gpu = device
            .prepare_point_cloud_query(&PointCloud::new(points).unwrap())
            .unwrap();
        for (kind, queries, ks) in [
            ("latency", &latency, &[1usize, 4, 7, 8, 16, 32][..]),
            ("throughput", &throughput, &[1usize, 8, 16, 32][..]),
        ] {
            for &k in ks {
                let expected = cpu.knn_batch(queries, k).unwrap();
                let mut batch = gpu.prepare_knn(queries, k).unwrap();
                let actual =
                    pollster::block_on(batch.knn_resident().unwrap().download()).unwrap();
                for (q, (e, a)) in expected.iter().zip(&actual).enumerate() {
                    let e: Vec<_> = e.iter().map(|n| (n.index, n.distance_squared)).collect();
                    let a: Vec<_> = a
                        .iter()
                        .map(|n| (n.index, f64::from(n.distance_squared)))
                        .collect();
                    assert_eq!(e, a, "{name} {kind} k={k} query {q}");
                }
            }
        }
    }
}
