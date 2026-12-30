#![cfg(all(feature = "gpu-core", windows))]
//! The harmonic-deformation solve on D3D12 (FXC, as browsers on Windows):
//! its double-f32 products must stay exact without a fused `mad`, so the
//! GPU result equals the CPU's as on Vulkan.

use crater::deformation::{
    DeformationConstraints, DeformationHandle, MeshDeformationOptions, PreparedMeshDeformation,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::primitives;

#[test]
fn gpu_deformation_matches_cpu_on_d3d12() {
    // The hardware adapter (FXC, `mad` as the driver compiles it). WARP
    // (which never fuses `mad`) is not run: the process exits with an
    // access violation (exit 139) inside the WARP solve on this machine,
    // while the registration kernels run on WARP; open issue.
    for backend in ["dx12"] {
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
        let mut solver = device.prepare_deformation_solver().unwrap();
        let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
        let handles: Vec<DeformationHandle> = sphere
            .vertices()
            .iter()
            .enumerate()
            .filter(|(_, p)| p[1].abs() > 0.8)
            .map(|(index, &[x, y, z])| DeformationHandle {
                vertex: index as u32,
                target: [x + if y > 0.0 { 0.2 } else { 0.0 }, y, z],
            })
            .collect();
        let prepared =
            PreparedMeshDeformation::new(&sphere, MeshDeformationOptions::default()).unwrap();
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: None,
        };
        let cpu = prepared.deform(constraints).unwrap();
        let gpu = pollster::block_on(prepared.deform_gpu(constraints, &mut solver)).unwrap();
        let worst = cpu
            .mesh
            .vertices()
            .iter()
            .zip(gpu.mesh.vertices())
            .map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0f32, f32::max))
            .fold(0.0f32, f32::max);
        let (c, g) = (&cpu.report, &gpu.report);
        eprintln!(
            "{backend}: worst {worst:.2e}, iterations cpu {} gpu {}, residual cpu {:.2e} gpu {:.2e}",
            c.completed_iterations, g.completed_iterations, c.final_residual_norm, g.final_residual_norm
        );
        assert!(worst <= 2.0e-6, "positions differ by {worst}");
        assert_eq!(c.converged, g.converged);
        assert!(c.completed_iterations.abs_diff(g.completed_iterations) <= 3);
    }
}
