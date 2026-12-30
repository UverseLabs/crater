#![cfg(feature = "gpu-core")]

use crater::curvature::PreparedInteriorAngleDefects;
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

#[test]
fn gpu_angle_defects_match_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let cases = [
        (
            "deformed",
            primitives::deformed_sphere(1.0, 300, 230).unwrap(),
        ),
        ("uv-sphere", primitives::uv_sphere(2.0, 48, 24).unwrap()),
        ("cube", primitives::cube(1.5).unwrap()),
    ];
    for (name, mesh) in &cases {
        let mut asset = device.prepare_mesh(mesh).unwrap();
        let mut prepared = device.prepare_angle_defects(&asset).unwrap();
        let check = |mesh: &Mesh, gpu: &[f32]| {
            let cpu = PreparedInteriorAngleDefects::new(mesh).unwrap().sample();
            assert_eq!(cpu.len(), gpu.len());
            let mut corners = vec![0usize; mesh.vertex_count()];
            for triangle in mesh.triangles() {
                for &v in triangle {
                    corners[v as usize] += 1;
                }
            }
            let mut total = 0.0;
            for (vertex, (&c, &g)) in cpu.iter().zip(gpu).enumerate() {
                // f32 corner angles: about 5e-8 each (a valence-48 pole sums
                // 48 of them).
                let tolerance = 1.0e-6 + 5.0e-8 * corners[vertex] as f64;
                assert!(
                    (c - f64::from(g)).abs() <= tolerance,
                    "{name} vertex {vertex}: CPU {c}, GPU {g}"
                );
                total += f64::from(g);
            }
            // Gauss-Bonnet for a closed genus-0 surface, within the summed
            // per-vertex f32 error.
            let bound = 1.0e-4 + 2.0e-6 * cpu.len() as f64;
            assert!(
                (total - 4.0 * std::f64::consts::PI).abs() <= bound,
                "{name}: {total}"
            );
        };
        let gpu = pollster::block_on(prepared.compute_resident().unwrap().download()).unwrap();
        check(mesh, &gpu);
        let moved: Vec<[f32; 3]> = mesh
            .vertices()
            .iter()
            .map(|&[x, y, z]| [x * 1.3, y * (1.0 + 0.2 * x), z * 0.8])
            .collect();
        asset.update_positions(0, &moved).unwrap();
        let gpu = pollster::block_on(prepared.compute_resident().unwrap().download()).unwrap();
        check(&Mesh::new(moved, mesh.triangles().to_vec()).unwrap(), &gpu);
    }
}
