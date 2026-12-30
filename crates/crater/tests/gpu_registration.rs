#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_registration::{GpuRegistrationError, GpuRigidIcpResult};
use crater::registration::{
    PreparedRegistrationSurface, RegistrationError, RigidIcpOptions, RigidIcpResult, RobustKernel,
    register_points_to_prepared_surface,
};
use crater::{Mat4, Mesh, Quat, Vec3, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn moved(points: &[[f32; 3]], degrees: f32, offset: Vec3) -> Vec<Vec3> {
    let transform = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), degrees.to_radians()),
        offset,
    );
    points
        .iter()
        .map(|&p| transform.transform_point3(Vec3::from(p)))
        .collect()
}

fn angle_between(a: Mat4, b: Mat4) -> f32 {
    let qa = Quat::from_mat4(&a).normalize();
    let qb = Quat::from_mat4(&b).normalize();
    qa.angle_between(qb)
}

fn compare(name: &str, cpu: &RigidIcpResult, gpu: &GpuRigidIcpResult, tolerance: f32) {
    let angle = angle_between(cpu.transform, gpu.transform);
    let offset = (cpu.transform.w_axis - gpu.transform.w_axis).length();
    eprintln!(
        "{name}: cpu {} it {:?} rms {:.4e}, gpu {} it {:?} rms {:.4e}; angle {angle:.2e} offset {offset:.2e}",
        cpu.report.iterations.len(),
        cpu.report.termination,
        cpu.report.final_root_mean_square_error,
        gpu.report.iterations.len(),
        gpu.report.termination,
        gpu.report.final_root_mean_square_error,
    );
    assert!(
        angle <= tolerance && offset <= tolerance,
        "{name}: transforms differ"
    );
    let (c, g) = (&cpu.report, &gpu.report);
    assert_eq!(c.termination, g.termination, "{name}: termination");
    assert_eq!(c.iterations.len(), g.iterations.len(), "{name}: iterations");
    assert_eq!(c.sampled_point_count, g.sampled_point_count, "{name}");
    let close = |a: f64, b: f64| (a - b).abs() <= 1.0e-3 * a.abs().max(1.0e-6) + 1.0e-6;
    assert!(
        close(
            c.initial_root_mean_square_error,
            g.initial_root_mean_square_error
        ),
        "{name}: initial rms"
    );
    assert!(
        close(
            c.final_root_mean_square_error,
            g.final_root_mean_square_error
        ),
        "{name}: final rms {c:?} {g:?}",
        c = c.final_root_mean_square_error,
        g = g.final_root_mean_square_error
    );
    assert!(
        close(c.final_median_error, g.final_median_error),
        "{name}: median"
    );
    assert!(
        close(c.final_maximum_error, g.final_maximum_error),
        "{name}: maximum"
    );
    for (ci, gi) in c.iterations.iter().zip(&g.iterations).take(3) {
        assert_eq!(ci.distance_candidates, gi.distance_candidates, "{name}");
        assert_eq!(
            ci.retained_correspondences, gi.retained_correspondences,
            "{name}"
        );
        assert!(
            close(
                ci.root_mean_square_error_before,
                gi.root_mean_square_error_before
            ),
            "{name}: iteration rms {ci:?} {gi:?}"
        );
    }
}

fn run_both(
    device: &GpuMeshDevice,
    target: &Mesh,
    source: &[Vec3],
    options: RigidIcpOptions,
) -> (
    Result<RigidIcpResult, RegistrationError>,
    Result<GpuRigidIcpResult, GpuRegistrationError>,
) {
    let prepared = PreparedRegistrationSurface::new(target).unwrap();
    let cpu = register_points_to_prepared_surface(source, &prepared, options);
    let query = device.prepare_mesh_query(target).unwrap();
    let gpu = query
        .prepare_rigid_icp(source, options)
        .and_then(|mut icp| pollster::block_on(icp.run()));
    (cpu, gpu)
}

#[test]
fn gpu_rigid_icp_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let cases = [
        (
            "default",
            moved(sphere.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02)),
            RigidIcpOptions::default(),
        ),
        (
            "all-samples-no-trim",
            moved(sphere.vertices(), 3.0, Vec3::new(0.02, 0.01, -0.02)),
            RigidIcpOptions {
                maximum_samples: None,
                trim_fraction: 1.0,
                robust_kernel: RobustKernel::None,
                ..Default::default()
            },
        ),
        (
            "cauchy-gated",
            moved(sphere.vertices(), 4.0, Vec3::new(-0.03, 0.02, 0.01)),
            RigidIcpOptions {
                maximum_samples: Some(3000),
                maximum_correspondence_distance: 0.08,
                trim_fraction: 0.75,
                robust_kernel: RobustKernel::Cauchy { scale: 0.02 },
                ..Default::default()
            },
        ),
        (
            "converged-step",
            moved(sphere.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02)),
            RigidIcpOptions {
                translation_tolerance: 5.0e-4,
                rotation_tolerance_radians: 5.0e-4,
                ..Default::default()
            },
        ),
        (
            "converged-error",
            moved(sphere.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02)),
            RigidIcpOptions {
                root_mean_square_tolerance: 2.0e-3,
                ..Default::default()
            },
        ),
        (
            "chunked",
            moved(sphere.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02)),
            RigidIcpOptions {
                maximum_iterations: 140,
                ..Default::default()
            },
        ),
    ];
    for (name, source, options) in &cases {
        let (cpu, gpu) = run_both(&device, &sphere, source, *options);
        compare(name, &cpu.unwrap(), &gpu.unwrap(), 2.0e-4);
    }
}

#[test]
fn gpu_rigid_icp_reports_cpu_errors() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    // Collinear source samples: a degenerate source scatter.
    let line: Vec<Vec3> = (0..200)
        .map(|i| Vec3::new(i as f32 / 100.0 - 1.0, 0.1, 0.0))
        .collect();
    // Every sample farther than the distance gate.
    let far: Vec<Vec3> = moved(sphere.vertices(), 0.0, Vec3::new(5.0, 0.0, 0.0));
    let cases = [
        ("collinear", line, RigidIcpOptions::default()),
        (
            "gated",
            far,
            RigidIcpOptions {
                maximum_correspondence_distance: 0.5,
                ..Default::default()
            },
        ),
    ];
    for (name, source, options) in &cases {
        let (cpu, gpu) = run_both(&device, &sphere, source, *options);
        let cpu = cpu.expect_err(name);
        match gpu {
            Err(GpuRegistrationError::Registration(error)) => {
                assert_eq!(error, cpu, "{name}")
            }
            other => panic!("{name}: expected {cpu:?}, got {other:?}"),
        }
    }
}
