#![cfg(feature = "gpu-core")]

use crater::curvature::{CurvatureAreaWeighting, CurvatureOptions, analyze_curvature};
use crater::generators::{PlaneOptions, plane};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn sheet() -> Mesh {
    let flat = plane(PlaneOptions {
        x_segments: 48,
        z_segments: 36,
        ..Default::default()
    })
    .unwrap();
    let vertices = flat
        .vertices()
        .iter()
        .map(|&[x, _, z]| [x, 0.08 * (7.0 * x).sin() * (5.0 * z).cos(), z])
        .collect();
    Mesh::new(vertices, flat.triangles().to_vec()).unwrap()
}

fn relative(a: f64, b: f64, floor: f64) -> f64 {
    (a - b).abs() / b.abs().max(floor)
}

/// Zero or a normal f32 magnitude: the range the GPU outputs are defined in
/// (a subnormal result may be flushed to zero, an overflow is infinite).
fn normal_f32(value: f64) -> bool {
    value == 0.0
        || (f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&value.abs())
}

/// `got` is the unit-scale GPU value scaled exactly (`expected`) wherever
/// that is a normal f32 value; outside that range the GPU writes zero or
/// infinity, as any f32 output.
fn assert_scaled(got: f64, expected: f64, label: &str) {
    if normal_f32(expected) {
        assert_eq!(got, expected, "{label}");
    } else {
        assert!(
            got == expected || got == 0.0 || got.is_infinite(),
            "{label}: {got:e} for {expected:e}"
        );
    }
}

#[test]
fn gpu_curvature_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let cases = [
        ("sphere", primitives::deformed_sphere(1.0, 96, 64).unwrap()),
        // Over four 65,536-vertex download pieces: the readback ring is
        // reused.
        (
            "fine-sphere",
            primitives::deformed_sphere(1.0, 640, 512).unwrap(),
        ),
        ("sheet", sheet()),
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
            // A second run through the same readback ring is identical.
            let again =
                pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
            assert!(again.vertices == gpu.vertices, "{name}: second download differs");
            assert_eq!(gpu.provenance, cpu.provenance);
            // The summary is accumulated per downloaded piece.
            assert_eq!(gpu.summary, cpu.summary);
            assert_eq!(gpu.vertices.len(), cpu.vertices.len());
            let mut worst = [0.0f64; 6];
            for (c, g) in cpu.vertices.iter().zip(&gpu.vertices) {
                let label = format!("{name} {weighting:?} vertex {}", c.source_vertex);
                let mut validity = g.validity;
                validity.principal_discriminant_clamped = c.validity.principal_discriminant_clamped;
                assert_eq!(validity, c.validity, "{label}");
                assert_eq!(
                    g.mean_curvature_magnitude.is_some(),
                    c.mean_curvature_magnitude.is_some(),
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
                assert_eq!(
                    g.principal_curvatures.is_some(),
                    c.principal_curvatures.is_some(),
                    "{label}"
                );
                worst[0] = worst[0].max(relative(g.dual_area, c.dual_area, 1e-30));
                worst[1] =
                    worst[1].max(relative(g.incident_angle_sum, c.incident_angle_sum, 1e-30));
                if let (Some(a), Some(b)) = (g.signed_mean_curvature, c.signed_mean_curvature) {
                    worst[2] = worst[2].max(relative(a, b, 1.0));
                }
                if let (Some(a), Some(b)) = (g.gaussian_curvature, c.gaussian_curvature) {
                    worst[3] = worst[3].max(relative(a, b, 1.0));
                }

                if let (Some(a), Some(b)) = (
                    g.boundary_geodesic_defect_density,
                    c.boundary_geodesic_defect_density,
                ) {
                    worst[4] = worst[4].max(relative(a, b, 1.0));
                }
                if let (Some(a), Some(b), Some(h)) = (
                    g.principal_curvatures,
                    c.principal_curvatures,
                    c.signed_mean_curvature,
                ) {
                    let scale = h.abs().max(1.0);
                    worst[5] = worst[5].max(((a[0] - b[0]).abs().max((a[1] - b[1]).abs())) / scale);
                }
            }
            eprintln!(
                "{name} {weighting:?}: area {:.1e} angle {:.1e} mean {:.1e} gaussian {:.1e} boundary {:.1e} principal {:.1e}",
                worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]
            );
            assert!(worst[0] <= 1e-5 && worst[1] <= 1e-5, "{name}: area/angle");
            assert!(worst[2] <= 1e-5, "{name}: mean curvature");
            assert!(worst[3] <= 1e-5, "{name}: Gaussian curvature");
            assert!(worst[4] <= 1e-5, "{name}: boundary defect");
            assert!(worst[5] <= 1e-3, "{name}: principal curvatures");
        }
    }
}

fn scaled(mesh: &Mesh, scale: f64) -> Mesh {
    Mesh::new(
        mesh.vertices()
            .iter()
            .map(|p| p.map(|value| (f64::from(value) * scale) as f32))
            .collect(),
        mesh.triangles().to_vec(),
    )
    .unwrap()
}

/// Scale audit (wave 15): the kernel squares areas, so before, coordinates
/// of about 1e±12 left every curvature undefined (None) where the CPU had
/// values. The positions are now divided by a power of two on upload and
/// the outputs scaled back: at a power-of-two scale (outside [2^-8, 2^8),
/// where the unit is exactly the scale) the GPU values are the unit-scale
/// GPU values scaled, bit for bit, and at every scale they agree with the
/// CPU within `gpu_curvature_matches_cpu`'s tolerances, relative to the
/// scaled magnitudes, wherever the value is a normal f32 (2^±60 put some
/// areas and densities outside that range, where the GPU writes zero or
/// infinity). (Feature labels are not compared: the CPU's default
/// `flat_curvature_threshold` is an absolute curvature.)
#[test]
fn gpu_curvature_is_scale_invariant() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let unit_mesh = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let options = CurvatureOptions::default();
    let mut prepared = device.prepare_curvature(&unit_mesh, options).unwrap();
    let unit = pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
    let power = |exponent: i32| 2.0_f64.powi(exponent);
    for scale in [
        power(-60), power(-50), power(-40), power(-12), power(12), power(40), power(50),
        power(60),
        1.0e-15, 1.0e-12, 1.0e-6, 1.0e6, 1.0e12, 1.0e15,
    ] {
        let mesh = scaled(&unit_mesh, scale);
        let cpu = analyze_curvature(&mesh, options).unwrap();
        let mut prepared = device.prepare_curvature(&mesh, options).unwrap();
        let gpu = pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
        // The compact mean/Gaussian emit carries the same scaled-back bits.
        let scalars =
            pollster::block_on(prepared.analyze_resident().unwrap().download_mean_gaussian())
                .unwrap();
        assert_scalars_match(&format!("{scale:e}"), &scalars, &gpu);
        // The same mesh through `update_positions` gives the same values.
        let mut updated = device.prepare_curvature(&unit_mesh, options).unwrap();
        updated.update_positions(mesh.vertices()).unwrap();
        let again = pollster::block_on(updated.analyze_resident().unwrap().download()).unwrap();
        assert!(again.vertices == gpu.vertices, "{scale:e}: update_positions differs");
        let exact = scale.log2().fract() == 0.0;
        let mut worst = [0.0f64; 4];
        for ((c, g), u) in cpu.vertices.iter().zip(&gpu.vertices).zip(&unit.vertices) {
            let label = format!("{scale:e} vertex {}", c.source_vertex);
            let mut validity = g.validity;
            validity.principal_discriminant_clamped = c.validity.principal_discriminant_clamped;
            assert_eq!(validity, c.validity, "{label}");
            assert_eq!(g.signed_mean_curvature.is_some(), c.signed_mean_curvature.is_some(), "{label}");
            assert_eq!(g.gaussian_curvature.is_some(), c.gaussian_curvature.is_some(), "{label}");
            assert_eq!(g.principal_curvatures.is_some(), c.principal_curvatures.is_some(), "{label}");
            if normal_f32(c.dual_area) {
                worst[0] = worst[0].max(relative(g.dual_area, c.dual_area, 1e-30 * scale * scale));
            }
            if let (Some(a), Some(b)) = (g.signed_mean_curvature, c.signed_mean_curvature)
                && normal_f32(b)
            {
                worst[1] = worst[1].max(relative(a, b, 1.0 / scale));
            }
            if let (Some(a), Some(b)) = (g.gaussian_curvature, c.gaussian_curvature)
                && normal_f32(b)
            {
                worst[2] = worst[2].max(relative(a, b, 1.0 / (scale * scale)));
            }
            if let (Some(a), Some(b), Some(h)) =
                (g.principal_curvatures, c.principal_curvatures, c.signed_mean_curvature)
                && b.iter().all(|&value| normal_f32(value))
            {
                let magnitude = h.abs().max(1.0 / scale);
                worst[3] = worst[3].max((a[0] - b[0]).abs().max((a[1] - b[1]).abs()) / magnitude);
            }
            if exact {
                assert_scaled(g.dual_area, u.dual_area * scale * scale, &label);
                assert_eq!(g.normal, u.normal, "{label}");
                assert_eq!(g.incident_angle_sum, u.incident_angle_sum, "{label}");
                for (got, unit) in g.cotangent_laplace_vector.iter().zip(u.cotangent_laplace_vector) {
                    assert_scaled(*got, unit / scale, &label);
                }
                assert_eq!(g.signed_mean_curvature.is_some(), u.signed_mean_curvature.is_some(), "{label}");
                if let (Some(got), Some(unit)) = (g.signed_mean_curvature, u.signed_mean_curvature) {
                    assert_scaled(got, unit / scale, &label);
                }
                assert_eq!(g.gaussian_curvature.is_some(), u.gaussian_curvature.is_some(), "{label}");
                if let (Some(got), Some(unit)) = (g.gaussian_curvature, u.gaussian_curvature) {
                    assert_scaled(got, unit / scale / scale, &label);
                }
                assert_eq!(g.principal_curvatures.is_some(), u.principal_curvatures.is_some(), "{label}");
                if let (Some(got), Some(unit)) = (g.principal_curvatures, u.principal_curvatures) {
                    for (got, unit) in got.iter().zip(unit) {
                        assert_scaled(*got, unit / scale, &label);
                    }
                }
            }
        }
        eprintln!(
            "{scale:e}: area {:.1e} mean {:.1e} gaussian {:.1e} principal {:.1e}",
            worst[0], worst[1], worst[2], worst[3]
        );
        assert!(worst[0] <= 1e-5, "{scale:e}: area");
        assert!(worst[1] <= 1e-5, "{scale:e}: mean curvature");
        assert!(worst[2] <= 1e-5, "{scale:e}: Gaussian curvature");
        assert!(worst[3] <= 1e-3, "{scale:e}: principal curvatures");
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

#[test]
fn gpu_curvature_mean_gaussian_emit_matches_full_download() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let cases = [
        // Below and above the parallel host copy, and a sheet whose boundary
        // vertices have no Gaussian or signed mean curvature.
        ("sphere", primitives::deformed_sphere(1.0, 96, 64).unwrap()),
        (
            "fine-sphere",
            primitives::deformed_sphere(1.0, 640, 512).unwrap(),
        ),
        ("sheet", sheet()),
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
            let label = format!("{name} {weighting:?}");
            let mut prepared = device.prepare_curvature(mesh, options).unwrap();
            let full = pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
            let scalars = pollster::block_on(
                prepared.analyze_resident().unwrap().download_mean_gaussian(),
            )
            .unwrap();
            let undefined = assert_scalars_match(&label, &scalars, &full);
            // The emit reuses its buffers: a second call and a full download
            // after it are unchanged.
            let again = pollster::block_on(
                prepared.analyze_resident().unwrap().download_mean_gaussian(),
            )
            .unwrap();
            assert!(
                again.iter().zip(&scalars).all(|(a, b)| {
                    a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits()
                }),
                "{label}: second emit differs"
            );
            let after =
                pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
            assert!(after.vertices == full.vertices, "{label}: full download changed");
            if *name == "sheet" {
                assert!(undefined[0] > 0 && undefined[1] > 0, "{label}: no boundary vertices");
            } else {
                assert_eq!(undefined, [0, 0], "{label}");
            }
        }
    }
}

/// Under the WebGPU default limits (128 MiB per storage binding) a mesh whose
/// 64-byte-per-vertex output exceeds one binding is refused before any
/// buffer or bind group exists, and the device stays usable.
#[test]
fn gpu_curvature_refuses_oversized_bindings_without_poisoning_the_device() {
    if std::env::var("CRATER_GPU_LIMITS").as_deref() != Ok("webgpu-default") {
        eprintln!("skipped: runs under CRATER_GPU_LIMITS=webgpu-default");
        return;
    }
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // 1,450 x 1,450 = 2,102,500 vertices: 134,560,000 output bytes.
    let large = plane(PlaneOptions {
        x_segments: 1_449,
        z_segments: 1_449,
        ..Default::default()
    })
    .unwrap();
    assert!(large.vertex_count() > 2_097_151);
    match device.prepare_curvature(&large, CurvatureOptions::default()) {
        Err(GpuMeshAssetError::DeviceLimit { required, limit, .. }) => {
            assert_eq!(required, large.vertex_count() as u64 * 64);
            assert_eq!(limit, 128 << 20);
        }
        Err(error) => panic!("expected DeviceLimit, got {error}"),
        Ok(_) => panic!("expected DeviceLimit, got a prepared curvature"),
    }
    let small = sheet();
    let mut prepared = device
        .prepare_curvature(&small, CurvatureOptions::default())
        .unwrap();
    let full = pollster::block_on(prepared.analyze_resident().unwrap().download()).unwrap();
    assert_eq!(full.vertices.len(), small.vertex_count());
    let scalars =
        pollster::block_on(prepared.analyze_resident().unwrap().download_mean_gaussian()).unwrap();
    assert_eq!(scalars.len(), small.vertex_count());
}
