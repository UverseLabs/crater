#![cfg(feature = "gpu-core")]

use crater::Mesh;
use crater::generators::{PlaneOptions, plane};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_offset::GpuOffsetError;
use crater::offset::{
    MeshOffsetOptions, OffsetIntersectionPolicy, OffsetOperation, OffsetResourceLimits,
    PreparedMeshOffset, ShellPlacement,
};
use crater::primitives;

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// The GPU-checked offset equals `apply` exactly: mesh, report or error.
fn check(device: &GpuMeshDevice, name: &str, source: &Mesh, operations: &[OffsetOperation]) {
    let default_limits = OffsetResourceLimits::default();
    let mut variants = Vec::new();
    for intersections in [
        OffsetIntersectionPolicy::DiagnosePotential,
        OffsetIntersectionPolicy::RejectPotential,
        OffsetIntersectionPolicy::Unchecked,
        OffsetIntersectionPolicy::DiagnoseExact,
        OffsetIntersectionPolicy::RejectExact,
    ] {
        variants.push((intersections, default_limits));
    }
    // Exact-check budgets: pair tests (below and around the adjacent-pair
    // count) and retained intersections.
    for (tests, pairs) in [(3, 1_000_000), (20_000, 1_000_000), (100_000_000, 2)] {
        variants.push((
            OffsetIntersectionPolicy::DiagnoseExact,
            OffsetResourceLimits {
                maximum_candidate_pair_tests: tests,
                maximum_retained_potential_pairs: pairs,
                ..default_limits
            },
        ));
    }
    // Limits around both sweep failures: tests and retained pairs.
    for (tests, pairs) in [(5_000, 1_000_000), (200_000, 1_000_000), (100_000_000, 20), (400_000, 2_000), (1_200_000, 30_000)] {
        variants.push((
            OffsetIntersectionPolicy::DiagnosePotential,
            OffsetResourceLimits {
                maximum_candidate_pair_tests: tests,
                maximum_retained_potential_pairs: pairs,
                ..default_limits
            },
        ));
    }
    variants.push((
        OffsetIntersectionPolicy::RejectPotential,
        OffsetResourceLimits {
            maximum_candidate_pair_tests: 3,
            ..default_limits
        },
    ));
    for &operation in operations {
        let mut embedding = None;
        for &(intersections, limits) in &variants {
            let prepared = PreparedMeshOffset::new(
                source,
                MeshOffsetOptions {
                    intersections,
                    limits,
                    ..Default::default()
                },
            )
            .unwrap();
            let cpu = prepared.apply(operation);
            if embedding.is_none() {
                let shape = PreparedMeshOffset::new(
                    source,
                    MeshOffsetOptions {
                        intersections: OffsetIntersectionPolicy::Unchecked,
                        ..Default::default()
                    },
                )
                .unwrap()
                // The output topology (an overflowing distance has none).
                .apply(match operation {
                    OffsetOperation::Surface { .. } => OffsetOperation::Surface { distance: 0.0 },
                    other => other,
                })
                .unwrap();
                embedding = Some(device.prepare_offset_embedding(&shape.mesh).unwrap());
            }
            let gpu =
                pollster::block_on(prepared.apply_gpu(operation, embedding.as_mut().unwrap()));
            let label = format!("{name} {operation:?} {intersections:?} {limits:?}");
            match (cpu, gpu) {
                (Ok(cpu), Ok(gpu)) => {
                    assert_eq!(gpu.report, cpu.report, "{label}");
                    assert_eq!(gpu.mesh.vertices(), cpu.mesh.vertices(), "{label}");
                    assert_eq!(gpu.mesh, cpu.mesh, "{label}");
                    assert_eq!(gpu.mesh.fingerprint(), cpu.mesh.fingerprint(), "{label}");
                    eprintln!(
                        "{label}: tests {} pairs {} exact contacts {} status {:?}",
                        cpu.report.embedding.candidate_pair_tests,
                        cpu.report.embedding.potential_pairs.len(),
                        cpu.report.embedding.intersections.len(),
                        cpu.report.embedding.status,
                    );
                }
                (Err(cpu), Err(GpuOffsetError::Offset(gpu))) => {
                    assert_eq!(format!("{gpu:?}"), format!("{cpu:?}"), "{label}");
                }
                (cpu, gpu) => panic!("{label}: CPU {cpu:?} vs GPU {gpu:?}"),
            }
        }
    }
}

#[test]
fn gpu_offset_embedding_equals_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 64, 40).unwrap();
    check(
        &device,
        "sphere",
        &sphere,
        &[
            OffsetOperation::Surface { distance: 0.01 },
            OffsetOperation::Surface { distance: -0.3 },
            // Folds over: exact contacts of every class.
            OffsetOperation::Surface { distance: -0.6 },
            // Overflows f32: the same error (the lowest overflowing vertex).
            OffsetOperation::Surface { distance: 1.0e300 },
        ],
    );
    // Coordinates beyond 2^40: outside the certified pair screen's domain, so
    // the exact policies take the unscreened path.
    let far = primitives::deformed_sphere(2f32.powi(41), 24, 12).unwrap();
    check(
        &device,
        "far sphere",
        &far,
        &[
            OffsetOperation::Surface { distance: 2f64.powi(35) },
            OffsetOperation::Surface { distance: -0.6 * 2f64.powi(41) },
        ],
    );
    let sheet = plane(PlaneOptions {
        x_segments: 24,
        z_segments: 16,
        ..Default::default()
    })
    .unwrap();
    check(
        &device,
        "sheet",
        &sheet,
        &[OffsetOperation::ThickenOpenSheets {
            thickness: 0.05,
            placement: ShellPlacement::Centered,
        }],
    );
}

/// A surface offset large enough (over 2^15 vertices) for the parallel
/// position pass that writes the GPU upload while it computes, called
/// repeatedly on one prepared embedding: the persistent upload buffer is
/// remapped between calls, the topology is compared once per source, an
/// overflow and a foreign topology fail without disturbing later calls, and
/// every result equals `apply` (mesh, fingerprint, report, error).
#[test]
fn gpu_surface_offset_streamed_upload_equals_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 256, 160).unwrap();
    assert!(sphere.vertex_count() >= 1 << 15);
    let options = MeshOffsetOptions {
        intersections: OffsetIntersectionPolicy::DiagnoseExact,
        ..Default::default()
    };
    let prepared = PreparedMeshOffset::new(&sphere, options).unwrap();
    let mut embedding = device.prepare_offset_embedding(&sphere).unwrap();
    // The same vertices with every triangle's winding reversed: a different
    // topology of the same size.
    let flipped = Mesh::new(
        sphere.vertices().to_vec(),
        sphere.triangles().iter().map(|&[a, b, c]| [a, c, b]).collect(),
    )
    .unwrap();
    let foreign = PreparedMeshOffset::new(&flipped, options).unwrap();
    for (step, distance) in [0.01, -0.3, 1.0e300, 0.01, -0.6, 0.02].into_iter().enumerate() {
        let operation = OffsetOperation::Surface { distance };
        let cpu = prepared.apply(operation);
        let gpu = pollster::block_on(prepared.apply_gpu(operation, &mut embedding));
        match (cpu, gpu) {
            (Ok(cpu), Ok(gpu)) => {
                assert_eq!(gpu.report, cpu.report, "{distance}");
                assert_eq!(gpu.mesh, cpu.mesh, "{distance}");
                assert_eq!(gpu.mesh.fingerprint(), cpu.mesh.fingerprint(), "{distance}");
            }
            (Err(cpu), Err(GpuOffsetError::Offset(gpu))) => {
                assert_eq!(format!("{gpu:?}"), format!("{cpu:?}"), "{distance}");
            }
            (cpu, gpu) => panic!("{distance}: CPU {cpu:?} vs GPU {gpu:?}"),
        }
        if step == 3 {
            let error = pollster::block_on(foreign.apply_gpu(operation, &mut embedding));
            assert!(matches!(error, Err(GpuOffsetError::Gpu(_))), "{error:?}");
        }
    }
}

/// Regression: a 900x900 coplanar sheet thickened (3,247,200 output
/// triangles) leaves about 20M index-adjacent pairs uncertain, whose screen
/// list once grew to a 256 MiB binding under
/// `CRATER_GPU_LIMITS=webgpu-default` (128 MiB cap), poisoning the
/// device. The list now stays within the device limits and the check falls
/// back to the unscreened path with the CPU's exact result.
#[test]
fn gpu_offset_large_coplanar_sheet_stays_within_device_limits() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sheet = plane(PlaneOptions {
        x_segments: 900,
        z_segments: 900,
        ..Default::default()
    })
    .unwrap();
    let operation = OffsetOperation::ThickenOpenSheets {
        thickness: 0.05,
        placement: ShellPlacement::Centered,
    };
    let prepared = PreparedMeshOffset::new(
        &sheet,
        MeshOffsetOptions {
            intersections: OffsetIntersectionPolicy::DiagnoseExact,
            ..Default::default()
        },
    )
    .unwrap();
    let cpu = prepared.apply(operation).unwrap();
    assert_eq!(cpu.mesh.triangle_count(), 3_247_200);
    let mut embedding = device.prepare_offset_embedding(&cpu.mesh).unwrap();
    let gpu = pollster::block_on(prepared.apply_gpu(operation, &mut embedding)).unwrap();
    assert_eq!(gpu.report, cpu.report);
    assert_eq!(gpu.mesh.vertices(), cpu.mesh.vertices());
    eprintln!("large sheet: {:?}", cpu.report.embedding.status);
}
