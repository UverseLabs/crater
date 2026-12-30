#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::proximity::{PreparedProximityMesh, SurfaceFidelityOptions};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn moved(mesh: &Mesh, scale: f32, shift: f32) -> Mesh {
    Mesh::new(
        mesh.vertices()
            .iter()
            .map(|&[x, y, z]| [x * scale + shift, y * scale, z * scale * 1.1])
            .collect(),
        mesh.triangles().to_vec(),
    )
    .unwrap()
}

#[test]
fn gpu_sampled_fidelity_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let cases = [
        ("sphere-to-moved", sphere.clone(), moved(&sphere, 1.05, 0.1)),
        (
            "cube-to-sphere",
            primitives::cube(1.5).unwrap(),
            primitives::uv_sphere(1.0, 32, 16).unwrap(),
        ),
    ];
    for (name, source, target) in &cases {
        let cpu_source = PreparedProximityMesh::new(source).unwrap();
        let cpu_target = PreparedProximityMesh::new(target).unwrap();
        let query = device.prepare_mesh_query(target).unwrap();
        for subdivisions in [1, 3] {
            let options = SurfaceFidelityOptions {
                subdivisions_per_edge: subdivisions,
                ..Default::default()
            };
            let cpu = cpu_source
                .identity()
                .directed_fidelity_to(cpu_target.identity(), options)
                .unwrap();
            let mut prepared = query
                .prepare_sampled_fidelity(source, subdivisions)
                .unwrap();
            for _ in 0..2 {
                let gpu =
                    pollster::block_on(prepared.evaluate_resident().unwrap().download()).unwrap();
                assert_eq!(gpu.sample_count, cpu.sample_count, "{name}");
                assert_eq!(
                    gpu.positive_area_sample_count,
                    cpu.positive_area_sample_count
                );
                let close = |what: &str, g: f64, c: f64| {
                    assert!(
                        (g - c).abs() <= 2.0e-5 * c.abs().max(1.0e-3),
                        "{name} n={subdivisions} {what}: GPU {g}, CPU {c}"
                    );
                };
                close("area", gpu.source_surface_area, cpu.source_surface_area);
                close(
                    "mean",
                    gpu.sampled_chamfer_mean_distance,
                    cpu.sampled_chamfer_mean_distance,
                );
                close(
                    "rms",
                    gpu.sampled_chamfer_root_mean_square_distance,
                    cpu.sampled_chamfer_root_mean_square_distance,
                );
                close(
                    "hausdorff",
                    gpu.sampled_hausdorff_lower_bound,
                    cpu.hausdorff.sampled_lower_bound,
                );
                close(
                    "upper",
                    gpu.covering_hausdorff_upper_bound,
                    cpu.hausdorff.covering_upper_bound,
                );
            }
        }
    }
}

#[test]
fn gpu_sampled_fidelity_group_matches_single_evaluations() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let cube = primitives::cube(1.5).unwrap();
    let targets = [
        moved(&sphere, 1.05, 0.1),
        primitives::uv_sphere(1.0, 32, 16).unwrap(),
    ];
    let queries: Vec<_> = targets
        .iter()
        .map(|target| device.prepare_mesh_query(target).unwrap())
        .collect();
    let mut members = Vec::new();
    for subdivisions in [1, 3] {
        members.push(queries[0].prepare_sampled_fidelity(&sphere, subdivisions).unwrap());
        members.push(queries[1].prepare_sampled_fidelity(&cube, subdivisions).unwrap());
    }
    let singles: Vec<_> = members
        .iter_mut()
        .map(|member| pollster::block_on(member.evaluate_resident().unwrap().download()).unwrap())
        .collect();
    for _ in 0..2 {
        let group = crater::gpu_fidelity::GpuPreparedFidelity::evaluate_resident_group(
            members.iter_mut(),
        )
        .unwrap();
        assert_eq!(group.len(), singles.len());
        let grouped = pollster::block_on(group.download_all()).unwrap();
        assert_eq!(grouped, singles);
    }
    assert!(matches!(
        crater::gpu_fidelity::GpuPreparedFidelity::evaluate_resident_group(
            std::iter::empty()
        ),
        Err(GpuMeshAssetError::EmptyAssetGroup)
    ));
}
