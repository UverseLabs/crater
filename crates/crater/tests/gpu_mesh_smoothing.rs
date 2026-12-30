#![cfg(feature = "gpu-core")]

use crater::generators::{PlaneOptions, plane};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{
    Mesh, MeshSmoothingOptions, PreparedMeshSmoothing, SmoothingConstraint, SmoothingMethod,
    SmoothingWeighting, primitives,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn diagonal(mesh: &Mesh) -> f32 {
    let bounds = mesh.bounds();
    (bounds.max - bounds.min).length()
}

/// A bumpy open sheet: boundary vertices for the constraint policies.
fn sheet() -> Mesh {
    let flat = plane(PlaneOptions {
        x_segments: 40,
        z_segments: 30,
        ..Default::default()
    })
    .unwrap();
    let vertices = flat
        .vertices()
        .iter()
        .map(|&[x, _, z]| [x, 0.05 * (13.0 * x).sin() * (11.0 * z).cos(), z])
        .collect();
    Mesh::new(vertices, flat.triangles().to_vec()).unwrap()
}

/// Positions of `mesh` scrambled across signs, exponents and mantissas,
/// with whole 32-vertex blocks of special bit patterns: subnormals, -0.0,
/// signaling and payload NaNs, infinities and extremes, and raw random bits
/// (every exponent, subnormals and NaNs included).
fn scrambled_positions(mesh: &Mesh) -> Vec<[f32; 3]> {
    const SPECIAL: [u32; 12] = [
        0x0000_0001, // smallest subnormal
        0x8000_0001, // negative subnormal
        0x007f_ffff, // largest subnormal
        0x8000_0000, // -0.0
        0x7f80_0001, // signaling NaN
        0x7fbf_ffff, // signaling NaN, full payload
        0xffc1_2345, // negative quiet NaN with a payload
        0xffff_ffff, // all ones
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7f7f_ffff, // f32::MAX
        0xff7f_ffff, // f32::MIN
    ];
    let mut state = 0x9e37_79b9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    mesh.vertices()
        .iter()
        .enumerate()
        .map(|(vertex, p)| {
            let mut component = 0;
            p.map(|v| {
                component += 1;
                let random = next();
                match (vertex / 32) % 8 {
                    // Special patterns, a different one per component.
                    1 => f32::from_bits(SPECIAL[(vertex + 5 * component) % SPECIAL.len()]),
                    // Raw bits.
                    2 => f32::from_bits(random),
                    _ => match random % 4 {
                        0 => v,
                        1 => -v * 3.0,
                        2 => v * f32::from_bits(0x3f80_0000 + (random >> 9)),
                        _ => f32::from_bits((random & 0x8fff_ffff) | 0x0080_0000),
                    },
                }
            })
        })
        .collect()
}

/// Large downloads use the compressed format, small ones tight xyz; both
/// return uploaded positions of every sign, exponent and mantissa bit for
/// bit, also when nothing was smoothed on the plan before.
#[test]
fn encoded_download_returns_uploaded_positions() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    for (segments, rings) in [(301, 257), (64, 48)] {
        let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let prepared = PreparedMeshSmoothing::new(&mesh);
        let mut gpu = device.prepare_mesh_smoothing(&prepared).unwrap();
        let mut positions = scrambled_positions(&mesh);
        // Non-finite values round-trip too.
        positions[7] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let options = MeshSmoothingOptions::default();
        for _ in 0..2 {
            let downloaded = pollster::block_on(
                gpu.upload_cpu_positions_resident(&positions, options)
                    .unwrap()
                    .download(),
            )
            .unwrap()
            .positions;
            assert_eq!(downloaded.len(), positions.len());
            assert!(
                downloaded
                    .iter()
                    .flatten()
                    .zip(positions.iter().flatten())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} vertices",
                mesh.vertex_count()
            );
            // Runs in between leave the round trip intact.
            pollster::block_on(gpu.smooth_resident(options).unwrap().wait()).unwrap();
        }
    }
}

#[test]
fn gpu_mesh_smoothing_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        ("sphere", primitives::deformed_sphere(1.0, 96, 64).unwrap()),
        ("sheet", sheet()),
    ];
    let methods = [
        SmoothingMethod::Laplacian { relaxation: 0.5 },
        SmoothingMethod::Taubin {
            forward_relaxation: 0.6,
            reverse_relaxation: -0.63,
        },
    ];
    for (name, mesh) in &meshes {
        let prepared = PreparedMeshSmoothing::new(mesh);
        let mut gpu = device.prepare_mesh_smoothing(&prepared).unwrap();
        for method in methods {
            for weighting in [
                SmoothingWeighting::Uniform,
                SmoothingWeighting::InverseDistance,
            ] {
                for boundary in [
                    SmoothingConstraint::Fixed,
                    SmoothingConstraint::Free,
                    SmoothingConstraint::FeatureTangent,
                ] {
                    for (iterations, threshold) in [(0, 0.0), (1, 0.0), (20, 0.0), (200, 2.0e-4)] {
                        let options = MeshSmoothingOptions {
                            iterations,
                            method,
                            weighting,
                            boundary,
                            convergence_threshold: threshold,
                            ..Default::default()
                        };
                        // f32 rounding (fused multiply-adds) accumulates per pass.
                        let passes = iterations
                            * if matches!(method, SmoothingMethod::Taubin { .. }) {
                                2
                            } else {
                                1
                            };
                        let tolerance = 1.0e-6 * diagonal(mesh) * (2.0 + passes as f32 / 20.0);
                        let cpu = prepared.smooth_positions(options).unwrap();
                        let result =
                            pollster::block_on(gpu.smooth_resident(options).unwrap().download())
                                .unwrap();
                        let label =
                            format!("{name} {method:?} {weighting:?} {boundary:?} {iterations}");
                        let worst = cpu
                            .iter()
                            .zip(&result.positions)
                            .map(|(a, b)| (glam::Vec3::from(*a) - glam::Vec3::from(*b)).length())
                            .fold(0.0f32, f32::max);
                        assert!(worst <= tolerance, "{label}: worst {worst} > {tolerance}");
                        if threshold > 0.0 {
                            let report = prepared.smooth(options).unwrap().report;
                            assert_eq!(
                                result.completed_iterations, report.completed_iterations,
                                "{label}"
                            );
                            assert_eq!(result.converged, report.converged, "{label}");
                            let step = result.maximum_step_displacement.unwrap();
                            assert!(
                                (step - report.maximum_step_displacement).abs()
                                    <= 1.0e-4 * report.maximum_step_displacement.max(1e-9),
                                "{label}: step {step} vs {}",
                                report.maximum_step_displacement
                            );
                        }
                    }
                }
            }
        }
    }
}
