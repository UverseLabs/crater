#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_registration::GpuRegistrationError;
use crater::registration::PreparedRegistrationSurface;
use crater::similarity_registration::{
    ScaleBoundHandling, SimilarityError, SimilarityIcpOptions,
    register_points_similarity_to_prepared_surface,
};
use crater::{Mat4, Quat, Vec3, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

#[test]
fn gpu_similarity_icp_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let moved = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.08),
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 5f32.to_radians()),
        Vec3::new(0.03, -0.02, 0.01),
    );
    let source: Vec<Vec3> = target
        .vertices()
        .iter()
        .map(|&p| moved.transform_point3(Vec3::from(p)))
        .collect();
    let surface = PreparedRegistrationSurface::new(&target).unwrap();
    let query = device.prepare_mesh_query(&target).unwrap();
    let cases = [
        ("default", SimilarityIcpOptions::default()),
        // Translation- and scale-bound step convergence: the CPU's rotation
        // step is f32-quantized (see `gpu_registration.wgsl`), so the
        // rotation tolerance sits above that granularity.
        (
            "converged",
            SimilarityIcpOptions {
                translation_tolerance: 5.0e-4,
                rotation_tolerance_radians: 5.0e-3,
                scale_tolerance: 5.0e-4,
                ..Default::default()
            },
        ),
        (
            "converged-error",
            SimilarityIcpOptions {
                root_mean_square_tolerance: 2.0e-3,
                ..Default::default()
            },
        ),
        (
            "clamped",
            SimilarityIcpOptions {
                minimum_scale: 0.97,
                maximum_scale: 1.2,
                scale_bound_handling: ScaleBoundHandling::Clamp,
                ..Default::default()
            },
        ),
        (
            "rejected",
            SimilarityIcpOptions {
                minimum_scale: 0.99,
                maximum_scale: 1.2,
                ..Default::default()
            },
        ),
    ];
    for (name, options) in cases {
        let cpu = register_points_similarity_to_prepared_surface(&source, &surface, options);
        let gpu = query
            .prepare_similarity_icp(&source, options)
            .and_then(|mut icp| pollster::block_on(icp.run()));
        match (cpu, gpu) {
            (Ok(cpu), Ok(gpu)) => {
                let (c, g) = (&cpu.report, &gpu.report);
                let difference = (cpu.transform - gpu.transform)
                    .to_cols_array()
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()));
                eprintln!(
                    "{name}: cpu {} it {:?} scale {:.6}, gpu {} it {:?} scale {:.6}; transform {difference:.2e}",
                    c.iterations.len(),
                    c.termination,
                    c.final_scale,
                    g.iterations.len(),
                    g.termination,
                    g.final_scale
                );
                assert_eq!(g.termination, c.termination, "{name}");
                assert_eq!(g.iterations.len(), c.iterations.len(), "{name}");
                assert!(difference <= 2.0e-4, "{name}: transforms differ");
                assert!(
                    (g.final_scale - c.final_scale).abs() <= 1.0e-5,
                    "{name}: scale"
                );
                assert_eq!(g.scale_clamp_observed, c.scale_clamp_observed, "{name}");
                for (ci, gi) in c.iterations.iter().zip(&g.iterations).take(3) {
                    assert_eq!(
                        ci.retained_correspondences, gi.retained_correspondences,
                        "{name}"
                    );
                    assert_eq!(ci.scale_was_clamped, gi.scale_was_clamped, "{name}");
                    assert!(
                        (ci.applied_scale_step - gi.applied_scale_step).abs() <= 1.0e-5,
                        "{name}: scale step {} vs {}",
                        ci.applied_scale_step,
                        gi.applied_scale_step
                    );
                }
            }
            (Err(cpu), Err(GpuRegistrationError::Similarity(gpu))) => {
                eprintln!("{name}: cpu {cpu:?}, gpu {gpu:?}");
                match (&cpu, &gpu) {
                    (
                        SimilarityError::ScaleOutsideBounds { scale: a, .. },
                        SimilarityError::ScaleOutsideBounds { scale: b, .. },
                    ) => assert!((a - b).abs() <= 1.0e-5, "{name}"),
                    _ => assert_eq!(format!("{gpu:?}"), format!("{cpu:?}"), "{name}"),
                }
            }
            (cpu, gpu) => panic!("{name}: CPU {cpu:?} vs GPU {gpu:?}"),
        }
    }
}
