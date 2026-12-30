#![cfg(feature = "gpu-core")]

use crater::deformation::{
    DeformationConstraints, DeformationHandle, DeformationWeighting, MeshDeformationOptions,
    PreparedMeshDeformation,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// Top cap moved by `offset`, bottom cap held.
fn caps(mesh: &Mesh, offset: [f32; 3]) -> Vec<DeformationHandle> {
    mesh.vertices()
        .iter()
        .enumerate()
        .filter_map(|(index, &[x, y, z])| {
            if y > 0.8 {
                Some(DeformationHandle {
                    vertex: index as u32,
                    target: [x + offset[0], y + offset[1], z + offset[2]],
                })
            } else if y < -0.8 {
                Some(DeformationHandle {
                    vertex: index as u32,
                    target: [x, y, z],
                })
            } else {
                None
            }
        })
        .collect()
}

/// Two spheres in one mesh; only the first gets handles.
fn two_spheres() -> Mesh {
    let a = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let offset = a.vertex_count() as u32;
    let mut vertices = a.vertices().to_vec();
    vertices.extend(a.vertices().iter().map(|&[x, y, z]| [x + 3.0, y, z]));
    let mut triangles = a.triangles().to_vec();
    triangles.extend(a.triangles().iter().map(|t| t.map(|v| v + offset)));
    Mesh::new(vertices, triangles).unwrap()
}

/// Name, mesh, weighting, handles, explicit free vertices.
type Case<'a> = (
    &'a str,
    &'a Mesh,
    DeformationWeighting,
    Vec<DeformationHandle>,
    Option<Vec<u32>>,
);

#[test]
fn gpu_deformation_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mut solver = device.prepare_deformation_solver().unwrap();
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let pair = two_spheres();
    let cases: Vec<Case> = vec![
        (
            "uniform",
            &sphere,
            DeformationWeighting::Uniform,
            caps(&sphere, [0.2, 0.05, 0.0]),
            None,
        ),
        (
            "inverse-length",
            &sphere,
            DeformationWeighting::InverseSourceEdgeLength,
            caps(&sphere, [0.0, 0.1, 0.15]),
            None,
        ),
        (
            "still",
            &sphere,
            DeformationWeighting::Uniform,
            caps(&sphere, [0.0, 0.0, 0.0]),
            None,
        ),
        (
            "explicit-free",
            &sphere,
            DeformationWeighting::Uniform,
            caps(&sphere, [0.2, 0.0, 0.0]),
            Some(
                sphere
                    .vertices()
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p[1].abs() <= 0.8 && p[0] > -0.2)
                    .map(|(index, _)| index as u32)
                    .collect(),
            ),
        ),
        (
            "unanchored",
            &pair,
            DeformationWeighting::Uniform,
            caps(&pair, [0.1, 0.0, 0.0]),
            None,
        ),
    ];
    for (name, mesh, weighting, handles, free) in &cases {
        let options = MeshDeformationOptions {
            weighting: *weighting,
            ..Default::default()
        };
        let prepared = PreparedMeshDeformation::new(mesh, options).unwrap();
        let constraints = DeformationConstraints {
            handles,
            free_vertices: free.as_deref(),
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
            "{name}: worst {worst:.2e}, iterations cpu {} gpu {}, residual cpu {:.2e} gpu {:.2e}",
            c.completed_iterations,
            g.completed_iterations,
            c.final_residual_norm,
            g.final_residual_norm
        );
        assert!(worst <= 2.0e-6, "{name}: positions differ by {worst}");
        assert_eq!(g.converged, c.converged, "{name}");
        assert!(
            g.completed_iterations.abs_diff(c.completed_iterations) <= 3,
            "{name}: iterations"
        );
        assert_eq!(g.initial_residual_norm, c.initial_residual_norm, "{name}");
        assert_eq!(g.handle_count, c.handle_count, "{name}");
        assert_eq!(g.solved_free_vertices, c.solved_free_vertices, "{name}");
        assert_eq!(g.provenance, c.provenance, "{name}");
    }
}

#[test]
fn gpu_deformation_resident_downloads_the_same_result() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mut solver = device.prepare_deformation_solver().unwrap();
    for (segments, rings) in [(96, 64), (24, 16)] {
        let sphere = primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let handles = caps(&sphere, [0.2, 0.05, 0.0]);
        let prepared = PreparedMeshDeformation::new(&sphere, Default::default()).unwrap();
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: None,
        };
        let expected = pollster::block_on(prepared.deform_gpu(constraints, &mut solver)).unwrap();
        let resident =
            pollster::block_on(prepared.deform_resident(constraints, &mut solver)).unwrap();
        // The small sphere is solved on the CPU and has no GPU buffer.
        assert_eq!(resident.displacement_buffer().is_some(), segments == 96);
        assert_eq!(resident.converged(), expected.report.converged);
        let downloaded = pollster::block_on(resident.download()).unwrap();
        assert_eq!(downloaded.mesh.vertices(), expected.mesh.vertices());
        assert_eq!(downloaded.report, expected.report);
    }
}
