#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_oriented_bounds::oriented_bounds_gpu;
use crater::oriented_bounds::{
    BoundsMethod, FacetFrameOptions, PreparedOrientedBounds, oriented_bounds,
};
use crater::primitives;

/// The default adapter, or D3D12 with `CRATER_TEST_BACKENDS=dx12`.
fn device() -> Option<GpuMeshDevice> {
    let requested = if std::env::var("CRATER_TEST_BACKENDS").as_deref() == Ok("dx12") {
        pollster::block_on(GpuMeshDevice::request_with_backends(wgpu::Backends::DX12))
    } else {
        pollster::block_on(GpuMeshDevice::request())
    };
    match requested {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// A rotated, translated, anisotropic copy of `points`.
fn tilted(points: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let (s, c) = 0.7f32.sin_cos();
    points
        .iter()
        .map(|&[x, y, z]| {
            let (x, y, z) = (2.5 * x, 0.8 * y, z);
            let (x, y) = (c * x - s * y, s * x + c * y);
            let (y, z) = (c * y - s * z, s * y + c * z);
            [x + 10.0, y - 3.0, z + 0.5]
        })
        .collect()
}

#[test]
fn hull_facet_frames_match_cpu() {
    let Some(device) = device() else { return };
    let method = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
    for (segments, rings) in [(8, 4), (32, 16), (160, 96), (256, 256)] {
        let sphere = primitives::deformed_sphere(1.0, segments, rings).unwrap();
        for points in [sphere.vertices().to_vec(), tilted(sphere.vertices())] {
            let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
            let cpu = prepared.bounds(method).unwrap();
            let gpu = pollster::block_on(prepared.bounds_gpu(method, &device)).unwrap();
            assert_eq!(gpu, cpu, "{segments}x{rings}");
        }
    }
    let cube = tilted(primitives::cube(2.0).unwrap().vertices());
    let cpu = oriented_bounds(&cube, method).unwrap();
    let gpu = pollster::block_on(oriented_bounds_gpu(&cube, method, &device)).unwrap();
    assert_eq!(gpu, cpu);
}

/// Large hulls take the pruned screen; repeated calls reuse its buffers.
/// A regular 2048-gon prism makes thousands of frames tie within the
/// screening band, more than the first selection readback holds.
#[test]
fn pruned_screen_matches_cpu_with_reuse_and_many_ties() {
    let Some(device) = device() else { return };
    let method = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
    // Above 65,536 points the exact finish scans the points in parallel.
    let sphere = primitives::deformed_sphere(1.0, 400, 240).unwrap();
    assert!(sphere.vertices().len() > 1 << 16);
    let n = 2048;
    let prism: Vec<[f32; 3]> = (0..2 * n)
        .map(|i| {
            let angle = (i % n) as f64 * std::f64::consts::TAU / n as f64;
            let z = if i < n { 0.0 } else { 0.75 };
            [angle.cos() as f32, angle.sin() as f32, z]
        })
        .collect();
    for points in [tilted(sphere.vertices()), prism.clone(), tilted(&prism)] {
        let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
        let cpu = prepared.bounds(method).unwrap();
        for _ in 0..3 {
            let gpu = pollster::block_on(prepared.bounds_gpu(method, &device)).unwrap();
            assert_eq!(gpu, cpu);
        }
    }
}

#[test]
fn other_methods_and_degenerate_sets_match_cpu() {
    let Some(device) = device() else { return };
    let hull = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
    let sphere = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let planar: Vec<[f32; 3]> = sphere
        .vertices()
        .iter()
        .map(|&[x, y, _]| [x, y, 2.0])
        .collect();
    let line: Vec<[f32; 3]> = (0..20).map(|i| [i as f32, 2.0 * i as f32, 0.0]).collect();
    let cases: [(&[[f32; 3]], BoundsMethod); 6] = [
        (sphere.vertices(), BoundsMethod::AxisAligned),
        (sphere.vertices(), BoundsMethod::PrincipalAxes),
        (&planar, hull),
        (&line, hull),
        (&[[1.0, 2.0, 3.0]], hull),
        (&[], hull),
    ];
    for (points, method) in cases {
        let cpu = oriented_bounds(points, method);
        let gpu = pollster::block_on(oriented_bounds_gpu(points, method, &device));
        match (cpu, gpu) {
            (Ok(cpu), Ok(gpu)) => assert_eq!(gpu, cpu),
            (Err(_), Err(_)) => {}
            (cpu, gpu) => panic!("cpu {cpu:?} gpu {gpu:?}"),
        }
    }
    let limited = BoundsMethod::HullFacetFrames(FacetFrameOptions {
        candidate_limit: 3,
        ..FacetFrameOptions::default()
    });
    assert!(pollster::block_on(oriented_bounds_gpu(sphere.vertices(), limited, &device)).is_err());
}

/// Evenly spread sphere points: every point is a hull vertex.
fn fibonacci_sphere(count: usize) -> Vec<[f32; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..count)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
            let radius = (1.0 - y * y).sqrt();
            let angle = golden * i as f64;
            [(angle.cos() * radius) as f32, y as f32, (angle.sin() * radius) as f32]
        })
        .collect()
}

/// Hulls just below and just above the pruning gate (2048 hull vertices),
/// with every execution policy (the exact finish honours `Serial`).
#[test]
fn hulls_near_the_pruning_gate_match_cpu() {
    let Some(device) = device() else { return };
    for count in [2047, 2048, 2100] {
        let points = tilted(&fibonacci_sphere(count));
        let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
        for execution in [
            crater::oriented_bounds::FacetFrameExecution::Serial,
            crater::oriented_bounds::FacetFrameExecution::Auto,
        ] {
            let method = BoundsMethod::HullFacetFrames(FacetFrameOptions {
                execution,
                ..FacetFrameOptions::default()
            });
            let cpu = prepared.bounds(method).unwrap();
            for _ in 0..2 {
                let gpu = pollster::block_on(prepared.bounds_gpu(method, &device)).unwrap();
                assert_eq!(gpu, cpu, "{count} points, {execution:?}");
            }
        }
    }
}

/// Thin boxes far from the anchor: f32 projection errors are absolute
/// (about 2^-24 times the offset), so relative to a thin extent they reach
/// percents; the certified bounds still select the CPU's frame.
#[test]
fn thin_far_sets_match_cpu() {
    let Some(device) = device() else { return };
    let method = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
    for (stretch, offset) in [
        ([1000.0f32, 1000.0, 0.01], [5000.0f32, -2000.0, 300.0]),
        ([300.0, 2.0, 0.003], [1.0e4, 1.0e4, 0.0]),
        ([1.0, 1.0, 1.0e-4], [100.0, 0.0, 0.0]),
    ] {
        for count in [3000, 5000] {
            let points: Vec<[f32; 3]> = fibonacci_sphere(count)
                .iter()
                .map(|&p| std::array::from_fn(|axis| p[axis] * stretch[axis] + offset[axis]))
                .collect();
            for points in [points.clone(), tilted(&points)] {
                let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
                let cpu = prepared.bounds(method).unwrap();
                let gpu = pollster::block_on(prepared.bounds_gpu(method, &device)).unwrap();
                assert_eq!(gpu, cpu, "{count} points stretched {stretch:?} at {offset:?}");
            }
        }
    }
}

/// The returned buffers must be independent when later queries reuse the
/// prepared reduction scratch. Debug formatting preserves signed zero.
#[test]
fn resident_solid_box_retains_every_report_field() {
    use crater::gpu_oriented_bounds::GpuOrientedBoundsError;
    let Some(device) = device() else { return };
    let mut points = vec![
        [-0.0, 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 1., 0.],
        [1., 0., 1.],
        [0., 1., 1.],
        [1., 1., 1.],
        [0., 0., 0.],
        [1., 0., 0.],
    ];
    let hull = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
    let mut shared: Option<crater::gpu_oriented_bounds::GpuPreparedSolidBounds> = None;
    for iteration in 0..2 {
        if iteration == 1 {
            points = tilted(&points);
            points.reverse();
        }
        let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
        for method in [BoundsMethod::AxisAligned, BoundsMethod::PrincipalAxes, hull] {
            let cpu = prepared.bounds(method).unwrap();
            let plan = if let Some(shared) = &shared {
                pollster::block_on(shared.prepare_another(&prepared, method))
            } else {
                pollster::block_on(prepared.prepare_solid_bounds_gpu(method, &device))
            }
                .unwrap()
                .unwrap();
            let first = plan.submit().unwrap();
            let second = plan.submit().unwrap();
            pollster::block_on(second.wait()).unwrap();
            for value in [second, first] {
                let result = pollster::block_on(value.read()).unwrap();
                assert_eq!(format!("{result:?}"), format!("{cpu:?}"));
            }
            shared = Some(plan);
        }
    }
    let limited = BoundsMethod::HullFacetFrames(FacetFrameOptions {
        candidate_limit: 0,
        ..Default::default()
    });
    for vertices in [&points[..], &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]][..]] {
        let prepared = PreparedOrientedBounds::from_points(vertices).unwrap();
        let expected = prepared.bounds(limited).unwrap_err();
        assert!(
            matches!(pollster::block_on(prepared.prepare_solid_bounds_gpu(limited,&device)),Err(GpuOrientedBoundsError::Bounds(e)) if e==expected)
        );
    }
    let line = PreparedOrientedBounds::from_points(&[[0., 0., 0.], [1., 1., 1.]]).unwrap();
    assert!(
        pollster::block_on(line.prepare_solid_bounds_gpu(hull, &device))
            .unwrap()
            .is_none()
    );
}
