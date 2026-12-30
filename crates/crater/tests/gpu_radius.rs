#![cfg(feature = "gpu-core")]
//! GPU radius and statistical outliers equal the CPU bit for bit: neighbor
//! counts, binary64 means (as f32 scores) and the inlier/outlier split, on
//! adversarial clouds (samples exactly at the radius, ties, duplicates,
//! signed zeros, subnormals, large offsets). Run on the default adapter, on
//! D3D12 when present, and with `CRATER_GPU_LIMITS=webgpu-default`.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::pointcloud::PointCloud;
use crater::pointcloud_filters::{
    PreparedPointCloudFilters, RadiusOutlierOptions, StatisticalOutlierOptions,
};
use crater::{Vec3, primitives};

/// The default adapter and, on Windows, D3D12 (hardware and WARP), one at
/// a time (each dropped before the next is requested: several live devices
/// of different backends exhaust a driver heap). Tests also serialize on a
/// lock so that only one test holds devices.
/// `CRATER_TEST_BACKENDS=default,dx12,dx12-warp` narrows the list.
fn for_each_device(mut run: impl FnMut(&str, &GpuMeshDevice)) {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let wanted = std::env::var("CRATER_TEST_BACKENDS").ok();
    let mut any = false;
    for backend in ["default", "dx12", "dx12-warp"] {
        if wanted
            .as_deref()
            .is_some_and(|names| !names.split(',').any(|name| name == backend))
        {
            continue;
        }
        let device = match backend {
            "default" => match pollster::block_on(GpuMeshDevice::request()) {
                Ok(device) => device,
                Err(GpuMeshAssetError::AdapterUnavailable) => continue,
                Err(error) => panic!("unexpected GPU initialization failure: {error}"),
            },
            _ if !cfg!(windows) => continue,
            "dx12" => match pollster::block_on(GpuMeshDevice::request_with_backends(
                wgpu::Backends::DX12,
            )) {
                Ok(device) => device,
                Err(_) => continue,
            },
            _ => match pollster::block_on(GpuMeshDevice::request_fallback_with_backends(
                wgpu::Backends::DX12,
            )) {
                Ok(device) => device,
                Err(_) => continue,
            },
        };
        any = true;
        run(backend, &device);
    }
    if !any {
        eprintln!("skipped because no WebGPU adapter is available");
    }
}

fn sphere_points(segments: u32, rings: u32) -> Vec<Vec3> {
    let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    mesh.vertices().iter().map(|&p| Vec3::from(p)).collect()
}

/// Deterministic pseudo-random in [0, 1).
fn random(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

/// Samples exactly at, just inside and just outside `radius` of a center,
/// in every direction (f32 rounding puts them on both sides of r^2), plus
/// integer Pythagorean pairs at exactly the radius.
fn shell_points(center: Vec3, radius: f32, count: usize, seed: u64) -> Vec<Vec3> {
    let mut state = seed;
    let mut points = vec![center];
    for _ in 0..count {
        let direction = Vec3::new(
            random(&mut state) - 0.5,
            random(&mut state) - 0.5,
            random(&mut state) - 0.5,
        )
        .normalize_or(Vec3::X);
        for scale in [1.0, 1.0 - f32::EPSILON, 1.0 + f32::EPSILON] {
            points.push(center + direction * (radius * scale));
        }
    }
    points
}

fn assert_radius_exact(
    label: &str,
    device: &GpuMeshDevice,
    points: Vec<Vec3>,
    radii: &[f64],
) -> u64 {
    let cloud = PointCloud::new(points).unwrap();
    let cpu = PreparedPointCloudFilters::new(&cloud);
    let gpu = device.prepare_point_cloud_query(&cloud).unwrap();
    let mut prepared = gpu.prepare_radius_counts().unwrap();
    let mut rechecked = 0u64;
    for &radius in radii {
        let expected = cpu
            .classify_radius_outliers(RadiusOutlierOptions::new(radius, 4))
            .unwrap()
            .neighbor_counts;
        let mut resident = prepared.count_resident(radius).unwrap();
        pollster::block_on(resident.wait_retain()).unwrap();
        let [pairs, _] = pollster::block_on(resident.recheck_stats()).unwrap();
        rechecked += u64::from(pairs);
        let actual = pollster::block_on(resident.download()).unwrap();
        assert_eq!(actual.len(), expected.len());
        let differing: Vec<_> = (0..expected.len())
            .filter(|&i| expected[i] != actual[i])
            .take(5)
            .map(|i| (i, expected[i], actual[i]))
            .collect();
        assert!(
            differing.is_empty(),
            "{label} radius {radius}: (index, CPU, GPU) {differing:?}"
        );
        // The recorded emit: the readback copied in the run's submission,
        // with and without a wait first.
        for waited in [false, true] {
            let mut resident = prepared.count_emit(radius).unwrap();
            if waited {
                pollster::block_on(resident.wait_retain()).unwrap();
            }
            let emitted = pollster::block_on(resident.download()).unwrap();
            assert!(emitted == expected, "{label} radius {radius} emit (waited {waited})");
        }
    }
    rechecked
}

#[test]
fn gpu_radius_counts_equal_cpu() {
    for_each_device(|backend, device| {
        // A scanned-like surface with duplicates and a far sample; both CPU
        // paths (tree up to 4096 samples, grid above).
        let mut points = sphere_points(300, 230);
        points.extend(points[..200].to_vec());
        points.push(Vec3::splat(9.0));
        // Radii exactly at sample distances, and one ulp either side.
        let distance = f64::from(points[0].distance(points[1]));
        let pair = (points[5].as_dvec3() - points[7].as_dvec3()).length();
        let mut radii = vec![0.0, 0.003, 0.0171, 0.05, distance, pair];
        radii.extend([pair.next_up(), pair.next_down(), distance.next_up()]);
        let rechecked = assert_radius_exact(&format!("{backend} sphere"), device, points, &radii);
        let small = sphere_points(40, 30);
        let small_distance = (small[3].as_dvec3() - small[4].as_dvec3()).length();
        assert_radius_exact(
            &format!("{backend} small sphere"),
            device,
            small,
            &[0.0, 0.05, small_distance, small_distance.next_down()],
        );

        // Shells exactly at the radius, at the origin and far from it.
        for (offset, radius) in [
            (Vec3::ZERO, 0.25f32),
            (Vec3::new(1.0e5, -3.0e4, 7.0e3), 0.75),
            (Vec3::new(4.0e6, 1.0e6, -2.0e6), 3.0),
        ] {
            let mut points = Vec::new();
            for c in 0..20 {
                let center = offset + Vec3::new(c as f32 * 4.0 * radius, 0.0, 0.0);
                points.extend(shell_points(center, radius, 60, 17 + c));
            }
            assert_radius_exact(
                &format!("{backend} shells at {offset}"),
                device,
                points,
                &[f64::from(radius), f64::from(radius).next_up(), f64::from(radius) * 0.999_999_9],
            );
        }

        // Integer lattice: exact Pythagorean distances (3-4-5, 1-1-1 diagonals).
        let mut lattice = Vec::new();
        for x in 0..18 {
            for y in 0..18 {
                for z in 0..18 {
                    lattice.push(Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(1.0e4));
                }
            }
        }
        assert_radius_exact(
            &format!("{backend} lattice"),
            device,
            lattice,
            &[1.0, 2.0_f64.sqrt(), 3.0_f64.sqrt(), 5.0, 5.0_f64.next_down(), 0.0],
        );

        // Signed zeros, subnormals and duplicates: radius 0 compares bits.
        let tiny = f32::from_bits(1);
        let mut special = vec![
            Vec3::ZERO,
            Vec3::new(-0.0, 0.0, 0.0),
            Vec3::new(0.0, -0.0, -0.0),
            Vec3::ZERO,
            Vec3::new(tiny, 0.0, 0.0),
            Vec3::new(-tiny, 0.0, 0.0),
            Vec3::new(tiny, tiny, tiny),
            Vec3::new(f32::MIN_POSITIVE, 0.0, 0.0),
        ];
        special.extend(special.clone());
        let mut state = 5u64;
        special.extend((0..300).map(|_| {
            Vec3::new(random(&mut state), random(&mut state), random(&mut state))
                * f32::MIN_POSITIVE
                * 4.0
        }));
        assert_radius_exact(
            &format!("{backend} special"),
            device,
            special,
            &[0.0, f64::from(tiny), 1.0e-45, 1.0e-39, f64::from(f32::MIN_POSITIVE) * 2.0, 1.0],
        );
        eprintln!("{backend}: {rechecked} sphere pairs rechecked in binary64");
    });
}

fn assert_statistical_exact(
    label: &str,
    device: &GpuMeshDevice,
    cloud: &PointCloud,
    k: usize,
    multipliers: &[f64],
) -> (u32, bool) {
    eprintln!("{label} k={k}");
    let cpu = PreparedPointCloudFilters::new(cloud);
    let gpu = device.prepare_point_cloud_query(cloud).unwrap();
    let mut prepared = gpu.prepare_statistical_outliers(cloud, k).unwrap();
    let mut rechecked = 0;
    let mut exact = false;
    for (round, &multiplier) in multipliers.iter().enumerate() {
        let expected = cpu
            .classify_statistical_outliers(StatisticalOutlierOptions::new(k, multiplier))
            .unwrap();
        let mut resident = prepared.score_resident().unwrap();
        if round == 1 {
            // The GPU-only fence, twice, then the emit to the host.
            pollster::block_on(resident.wait_retain()).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
        }
        let actual = pollster::block_on(resident.download(multiplier)).unwrap();
        let context = format!("{label} k={k} multiplier={multiplier}");
        for (index, (&g, &c)) in actual
            .mean_neighbor_distances
            .iter()
            .zip(&expected.mean_neighbor_distances)
            .enumerate()
        {
            assert_eq!(
                g.to_bits(),
                (c as f32).to_bits(),
                "{context} sample {index}: CPU {c}, GPU {g}"
            );
        }
        assert_eq!(actual.outlier_indices, expected.outlier_indices, "{context}");
        assert_eq!(actual.inlier_indices, expected.inlier_indices, "{context}");
        assert_eq!(actual.effective_neighbors, expected.effective_neighbors);
        let close = |a: f64, b: f64| (a - b).abs() <= 1.0e-12 * b.abs().max(1.0e-300);
        assert!(close(actual.global_mean, expected.global_mean), "{context}");
        assert!(
            close(
                actual.population_standard_deviation,
                expected.population_standard_deviation
            ) || (actual.population_standard_deviation - expected.population_standard_deviation)
                .abs()
                <= 1.0e-9 * expected.global_mean,
            "{context}"
        );
        if actual.exact_threshold {
            assert_eq!(actual.threshold, expected.threshold, "{context}");
        }
        rechecked = rechecked.max(actual.rechecked_samples);
        exact |= actual.exact_threshold;
    }
    (rechecked, exact)
}

#[test]
fn gpu_statistical_outliers_equal_cpu() {
    for_each_device(|backend, device| {
        if backend == "dx12-warp" {
            // WARP's shader runtime crashes on the exact-score kernel; the
            // preparation refuses the adapter instead.
            let cloud = PointCloud::new(sphere_points(8, 4)).unwrap();
            let query = device.prepare_point_cloud_query(&cloud).unwrap();
            assert!(query.prepare_statistical_outliers(&cloud, 4).is_err());
            return;
        }
        let mut points = sphere_points(300, 230);
        points.extend(points[..100].to_vec());
        points.extend([
            Vec3::splat(3.0),
            Vec3::new(-2.5, 0.1, 2.0),
            Vec3::new(0.0, 4.0, 0.0),
        ]);
        let cloud = PointCloud::new(points).unwrap();
        for k in [1usize, 8, 16, 30] {
            let (rechecked, _) = assert_statistical_exact(
                &format!("{backend} sphere"),
                device,
                &cloud,
                k,
                &[1.0, 2.0, 0.5, 0.0],
            );
            eprintln!("{backend} sphere k={k}: {rechecked} samples rechecked");
        }

        // An integer lattice far from the origin: ties at every K boundary.
        let mut lattice = Vec::new();
        for x in 0..20 {
            for y in 0..20 {
                for z in 0..12 {
                    lattice.push(Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(1.0e5));
                }
            }
        }
        lattice.push(Vec3::splat(1.0e5 + 40.0));
        let cloud = PointCloud::new(lattice).unwrap();
        for k in [6usize, 8, 18] {
            let (rechecked, _) = assert_statistical_exact(
                &format!("{backend} lattice"),
                device,
                &cloud,
                k,
                &[1.0, 0.25],
            );
            assert!(rechecked > 0, "the lattice ties must be rechecked");
        }

        // Every point doubled: the nearest other is at distance 0.
        let mut doubled = sphere_points(60, 40);
        doubled.extend(doubled.clone());
        let cloud = PointCloud::new(doubled).unwrap();
        for k in [1usize, 2, 3] {
            assert_statistical_exact(&format!("{backend} doubled"), device, &cloud, k, &[1.0, 3.0]);
        }

        // Equal means: every mean equals the threshold, which only the
        // CPU's sequential sums decide.
        let pairs: Vec<Vec3> = (0..100)
            .flat_map(|i| {
                let x = i as f32 * 1000.0;
                [Vec3::new(x, 0.0, 0.0), Vec3::new(x + 1.0, 0.0, 0.0)]
            })
            .collect();
        let cloud = PointCloud::new(pairs).unwrap();
        let (_, exact) =
            assert_statistical_exact(&format!("{backend} pairs"), device, &cloud, 1, &[1.0, 0.0]);
        assert!(exact, "equal means need the CPU threshold");

        // Tiny coordinates: f32 distances underflow, binary64 ones do not.
        let mut state = 9u64;
        let tiny: Vec<Vec3> = (0..1500)
            .map(|_| {
                Vec3::new(random(&mut state), random(&mut state), random(&mut state)) * 1.0e-30
            })
            .collect();
        let cloud = PointCloud::new(tiny).unwrap();
        assert_statistical_exact(&format!("{backend} tiny"), device, &cloud, 8, &[1.0]);

        // Two samples: padded neighbor rows.
        let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::new(0.0, 3.0, 4.0)]).unwrap();
        assert_statistical_exact(&format!("{backend} two"), device, &cloud, 8, &[1.0]);
    });
}
