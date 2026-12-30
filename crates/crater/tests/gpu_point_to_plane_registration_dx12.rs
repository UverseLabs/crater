#![cfg(all(feature = "gpu-core", windows))]
//! Point-to-plane ICP executed on D3D12 (FXC, as browsers on Windows),
//! against the CPU at unit scale and at scale 1000, on the hardware adapter
//! (the RTX 4090's driver compiles FXC's `mad` as it likes) and on WARP
//! (strict IEEE). Both scales are asserted on both adapters. The scale-1000
//! first step once came out 1-2% off on the 4090 alone: its closest-point
//! traversal broke exact distance ties (samples nearest a shared vertex or
//! edge) toward other triangles than the CPU, whose face normals differ
//! completely. The plane rows now take the CPU's tie rule, smallest f64
//! distance then lowest source triangle: f32 distances with error bounds
//! decide where they can, certified shared-vertex projections tie exactly,
//! and the rest replay the CPU's f64 arithmetic in software binary64
//! (`gpu_registration_ties.wgsl`). `CRATER_DX12_TEST_BACKENDS`
//! (comma separated, default `dx12,dx12-warp`) narrows the adapters; FXC
//! compiles the registration kernels for several minutes per adapter.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::registration::{
    PointToPlaneIcpOptions, PointToPlaneNormalPolicy, PointToPlaneSolve,
    PreparedRegistrationSurface, RigidIcpOptions, register_points_point_to_plane_prepared,
};
use crater::{Mat4, Mesh, Quat, Vec3, primitives};

/// Rotation angle between two rigid transforms. `Quat::angle_between` takes
/// an f32 `acos` near 1, where one rounding already reads as 6.9e-4 rad.
fn rotation_between(a: &Mat4, b: &Mat4) -> f32 {
    let q = Quat::from_mat4(a).normalize().conjugate() * Quat::from_mat4(b).normalize();
    2.0 * q.xyz().length().atan2(q.w.abs())
}

#[test]
fn gpu_point_to_plane_icp_matches_cpu_on_d3d12() {
    // The hardware adapter (FXC, `mad` as the driver compiles it) and WARP
    // (which never fuses `mad`).
    // `CRATER_DX12_TEST_BACKENDS` (comma separated) narrows the list.
    let backends = std::env::var("CRATER_DX12_TEST_BACKENDS")
        .unwrap_or_else(|_| "dx12,dx12-warp".to_owned());
    for backend in backends.split(',') {
        let requested = if backend == "dx12-warp" {
            pollster::block_on(GpuMeshDevice::request_fallback_with_backends(
                wgpu::Backends::DX12,
            ))
        } else {
            pollster::block_on(GpuMeshDevice::request_with_backends(wgpu::Backends::DX12))
        };
        let device = match requested {
            Ok(device) => device,
            Err(GpuMeshAssetError::AdapterUnavailable) => {
                eprintln!("{backend}: skipped, no adapter");
                continue;
            }
            Err(error) => panic!("unexpected GPU initialization failure: {error}"),
        };
        let base = primitives::deformed_sphere(1.0, 64, 48).unwrap();
        // Both solve versions (`PointToPlaneSolve`).
        for (scale, solve) in [1.0f32, 1000.0].into_iter().flat_map(|scale| {
            [
                PointToPlaneSolve::V1WorldOrigin,
                PointToPlaneSolve::V2CentredRows,
            ]
            .map(|solve| (scale, solve))
        }) {
            let target = Mesh::new(
                base.vertices()
                    .iter()
                    .map(|&p| (Vec3::from(p) * scale).to_array())
                    .collect(),
                base.triangles().to_vec(),
            )
            .unwrap();
            let moved = Mat4::from_rotation_translation(
                Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 3f32.to_radians()),
                Vec3::splat(0.02 * scale),
            );
            let source: Vec<Vec3> = target
                .vertices()
                .iter()
                .map(|&p| moved.transform_point3(Vec3::from(p)))
                .collect();
            let options = PointToPlaneIcpOptions {
                rigid: RigidIcpOptions {
                    translation_tolerance: 1.0e-5 * f64::from(scale),
                    root_mean_square_tolerance: 1.0e-7 * f64::from(scale),
                    ..RigidIcpOptions::default()
                },
                normal_policy: PointToPlaneNormalPolicy::GeometricFaces,
                solve,
                ..PointToPlaneIcpOptions::default()
            };
            let surface = PreparedRegistrationSurface::new(&target).unwrap();
            let cpu = register_points_point_to_plane_prepared(&source, &surface, options).unwrap();
            let gpu = device
                .prepare_mesh_query(&target)
                .unwrap()
                .prepare_point_to_plane_icp(None, &source, options)
                .and_then(|mut icp| pollster::block_on(icp.run()))
                .unwrap();
            let (c, g) = (&cpu.iterations[0], &gpu.iterations[0]);
            eprintln!(
                "scale {scale} {solve:?}: cpu {} {:?} first (rms {:.6e}, t {:.6e}, r {:.6e}); gpu {} {:?} first (rms {:.6e}, t {:.6e}, r {:.6e})",
                cpu.iterations.len(),
                cpu.termination,
                c.root_mean_square_error_after,
                c.translation_step,
                c.rotation_step_radians,
                gpu.iterations.len(),
                gpu.termination,
                g.root_mean_square_error_after,
                g.translation_step,
                g.rotation_step_radians,
            );
            // The first step agrees to f32 pose precision (measured 3e-7 to
            // 7e-7 relative on both adapters at both scales).
            let relative = |a: f64, b: f64| (a - b).abs() / a.abs().max(1.0e-30);
            assert!(relative(c.translation_step, g.translation_step) <= 1.0e-5, "scale {scale}");
            assert!(
                relative(c.rotation_step_radians, g.rotation_step_radians) <= 1.0e-5,
                "scale {scale}"
            );
            assert_eq!(cpu.termination, gpu.termination, "scale {scale}");
            assert_eq!(cpu.iterations.len(), gpu.iterations.len(), "scale {scale}");
            let angle = rotation_between(&cpu.transform, &gpu.transform);
            let offset = (cpu.transform.w_axis - gpu.transform.w_axis).length() / scale;
            assert!(angle <= 2.0e-4 && offset <= 2.0e-4, "scale {scale}: poses differ");
        }
    }
}
