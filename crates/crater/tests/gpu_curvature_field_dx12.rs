#![cfg(all(feature = "gpu-core", target_os = "windows"))]

// GPU curvature through D3D12, which `GpuMeshDevice::request` may also pick
// on Windows. The flag and count words are integers; D3D12 shaders may flush
// f32 subnormals, so passing them through f32 lost every flag there.

use crater::curvature::{CurvatureAreaWeighting, CurvatureOptions, analyze_curvature};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, primitives};

fn half_sphere() -> Mesh {
    let sphere = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let triangles: Vec<_> = sphere
        .triangles()
        .iter()
        .copied()
        .filter(|t| t.iter().all(|&v| sphere.vertices()[v as usize][1] >= -0.05))
        .collect();
    Mesh::new(sphere.vertices().to_vec(), triangles).unwrap()
}

#[test]
fn gpu_curvature_flags_survive_dx12() {
    let device = match pollster::block_on(GpuMeshDevice::request_with_backends(
        wgpu::Backends::DX12,
    )) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => {
            eprintln!("skipped because no D3D12 adapter is available");
            return;
        }
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    let cases = [
        ("sphere", primitives::deformed_sphere(1.0, 96, 64).unwrap()),
        ("half-sphere", half_sphere()),
    ];
    for (name, mesh) in &cases {
        for weighting in [
            CurvatureAreaWeighting::MixedVoronoi,
            CurvatureAreaWeighting::Barycentric,
        ] {
            let options = CurvatureOptions {
                area_weighting: weighting,
                ..Default::default()
            };
            let cpu = analyze_curvature(mesh, options).unwrap();
            let mut prepared = device.prepare_curvature(mesh, options).unwrap();
            let gpu = pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
            assert_eq!(gpu.summary, cpu.summary, "{name} {weighting:?}");
            // The compact emit's pack kernel through FXC/DXC: the same bits
            // as the full download, NaN where it has no value.
            let scalars = pollster::block_on(
                prepared.analyze_resident().unwrap().download_mean_gaussian(),
            )
            .unwrap();
            let undefined =
                assert_scalars_match(&format!("{name} {weighting:?}"), &scalars, &gpu);
            assert_eq!(undefined[1] > 0, *name == "half-sphere", "{name} {weighting:?}");
            // Worst relative angle-sum, mean and Gaussian (or boundary
            // defect) errors: the same 1e-5 bound as on Vulkan, which needs
            // the software atan2 (FXC and WARP approximate atan2 to about
            // 1e-4) and fully opaque TwoSum terms (optimized DXC).
            let relative = |a: f64, b: f64| (a - b).abs() / b.abs().max(1.0);
            let mut worst = [0.0f64; 3];
            for (c, g) in cpu.vertices.iter().zip(&gpu.vertices) {
                worst[0] = worst[0].max(relative(g.incident_angle_sum, c.incident_angle_sum));
                if let (Some(a), Some(b)) = (g.signed_mean_curvature, c.signed_mean_curvature) {
                    worst[1] = worst[1].max(relative(a, b));
                }
                let defect = |v: &crater::curvature::VertexCurvature| {
                    v.gaussian_curvature.or(v.boundary_geodesic_defect_density)
                };
                if let (Some(a), Some(b)) = (defect(g), defect(c)) {
                    worst[2] = worst[2].max(relative(a, b));
                }
                let label = format!("{name} {weighting:?} vertex {}", c.source_vertex);
                let mut validity = g.validity;
                validity.principal_discriminant_clamped = c.validity.principal_discriminant_clamped;
                assert_eq!(validity, c.validity, "{label}");
                assert_eq!(
                    g.signed_mean_curvature.is_some(),
                    c.signed_mean_curvature.is_some(),
                    "{label}"
                );
                assert_eq!(
                    g.gaussian_curvature.is_some(),
                    c.gaussian_curvature.is_some(),
                    "{label}"
                );
                assert_eq!(
                    g.boundary_geodesic_defect_density.is_some(),
                    c.boundary_geodesic_defect_density.is_some(),
                    "{label}"
                );
            }
            eprintln!(
                "{name} {weighting:?}: angle {:.1e} mean {:.1e} defect {:.1e}",
                worst[0], worst[1], worst[2]
            );
            assert!(worst.iter().all(|&error| error <= 1e-5), "{name} {weighting:?}: {worst:?}");
        }
    }
}

/// `download_mean_gaussian` against the same fields of a full download: the
/// identical f32 bits where the analysis has a value, NaN where it has none.
fn assert_scalars_match(
    label: &str,
    scalars: &[[f32; 2]],
    full: &crater::curvature::MeshCurvature,
) -> [usize; 2] {
    assert_eq!(scalars.len(), full.vertices.len(), "{label}");
    let mut undefined = [0usize; 2];
    for (pair, vertex) in scalars.iter().zip(&full.vertices) {
        let fields = [vertex.signed_mean_curvature, vertex.gaussian_curvature];
        for (slot, (value, field)) in pair.iter().zip(fields).enumerate() {
            match field {
                Some(expected) => {
                    assert!(!expected.is_nan(), "{label}: defined NaN");
                    assert_eq!(
                        value.to_bits(),
                        (expected as f32).to_bits(),
                        "{label} vertex {} slot {slot}",
                        vertex.source_vertex
                    );
                }
                None => {
                    assert!(value.is_nan(), "{label} vertex {} slot {slot}", vertex.source_vertex);
                    undefined[slot] += 1;
                }
            }
        }
    }
    undefined
}
