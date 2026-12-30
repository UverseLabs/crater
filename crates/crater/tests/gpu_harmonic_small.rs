//! Complete public results for the explicitly device-resident small solver.
#![cfg(feature = "gpu-core")]

use crater::deformation::{
    DeformationConstraints, DeformationHandle, DeformationWeighting, MeshDeformationOptions,
    MeshDeformationResult, PreparedMeshDeformation,
};
use crater::gpu_asset::GpuMeshDevice;
use crater::gpu_deformation::{
    GpuDeformationError, GpuSmallHarmonicResult, GpuSmallHarmonicSolver,
};
use crater::{Mesh, MeshAttributes};
use std::sync::Arc;

fn words(a: &MeshDeformationResult, b: &MeshDeformationResult) {
    assert_eq!(a.mesh.vertices().len(), b.mesh.vertices().len());
    for (a, b) in a
        .mesh
        .vertices()
        .iter()
        .flatten()
        .zip(b.mesh.vertices().iter().flatten())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(a.mesh.triangles(), b.mesh.triangles());
    assert_eq!(a.mesh.attributes(), b.mesh.attributes());
    assert_eq!(a.mesh.triangle_materials(), b.mesh.triangle_materials());
    assert_eq!(a.report, b.report);
    for (a, b) in [
        (a.report.final_residual_norm, b.report.final_residual_norm),
        (
            a.report.initial_residual_norm,
            b.report.initial_residual_norm,
        ),
        (a.report.maximum_displacement, b.report.maximum_displacement),
        (
            a.report.topology_before.signed_volume,
            b.report.topology_before.signed_volume,
        ),
        (
            a.report.topology_after.signed_volume,
            b.report.topology_after.signed_volume,
        ),
    ] {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn check_consumer(resident: &GpuSmallHarmonicResult, source: &Mesh, reference: &Mesh) {
    let size = resident.displacement_bytes();
    if size == 0 {
        return;
    }
    let device = resident.device();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("external harmonic displacement consumer"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(resident.displacement_buffer(), 0, &staging, 0, size);
    let submission = resident.queue().submit([encoder.finish()]);
    let (send, recv) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap()
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .unwrap();
    recv.recv().unwrap().unwrap();
    let data = staging.slice(..).get_mapped_range().unwrap();
    for (&id, row) in resident
        .solved_free_vertices()
        .iter()
        .zip(data.chunks_exact(24))
    {
        for (axis, bytes) in row.chunks_exact(8).enumerate() {
            let high = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            let low = u32::from_le_bytes(bytes[4..].try_into().unwrap());
            let displacement = f64::from_bits((u64::from(high) << 32) | u64::from(low));
            let actual = (f64::from(source.vertices()[id as usize][axis]) + displacement) as f32;
            assert_eq!(
                actual.to_bits(),
                reference.vertices()[id as usize][axis].to_bits()
            );
        }
    }
    drop(data);
    staging.unmap();
}

async fn compare(
    solver: &GpuSmallHarmonicSolver,
    prepared: Arc<PreparedMeshDeformation>,
    handles: &[DeformationHandle],
    free_vertices: Option<&[u32]>,
) {
    let constraints = DeformationConstraints {
        handles,
        free_vertices,
    };
    let expected = prepared.deform(constraints);
    let answer = solver.try_deform(prepared.clone(), constraints).await;
    match (expected, answer) {
        (Ok(reference), Ok(Some(resident))) => {
            let size = reference.report.solved_free_vertices as u64 * 24;
            assert_eq!(resident.displacement_bytes(), size);
            assert_eq!(
                resident.solved_free_vertices(),
                reference.report.provenance.solved_free_vertices
            );
            assert!(resident.displacement_buffer().size() >= size);
            assert!(
                resident
                    .displacement_buffer()
                    .usage()
                    .contains(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)
            );
            assert_eq!(
                resident.completed_iterations(),
                reference.report.completed_iterations
            );
            assert_eq!(resident.converged(), reference.report.converged);
            assert_eq!(
                resident.final_residual_norm().to_bits(),
                reference.report.final_residual_norm.to_bits()
            );
            #[cfg(not(target_arch = "wasm32"))]
            check_consumer(&resident, prepared.source_mesh(), &reference.mesh);
            words(&reference, &resident.download().await.unwrap());
        }
        (Err(expected), Err(GpuDeformationError::Deformation(actual))) => {
            assert_eq!(format!("{expected:?}"), format!("{actual:?}"))
        }
        (_, Err(e)) => panic!("unexpected device error: {e}"),
        _ => panic!("small result availability differed"),
    }
}

#[test]
fn exact_small_device_results() {
    let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
        return;
    };
    pollster::block_on(async {
        let solver = device.small_harmonic_solver().await.unwrap();
        let sphere = crater::primitives::deformed_sphere(1.0, 32, 16).unwrap();
        let mesh = Mesh::new_with_attributes(
            sphere.vertices().to_vec(),
            sphere.triangles().to_vec(),
            MeshAttributes {
                tex_coords_0: Some(vec![[-0.0, 0.375]; sphere.vertex_count()]),
                ..Default::default()
            },
            Some(vec![10; sphere.triangle_count()]),
        )
        .unwrap();
        let handles: Vec<_> = mesh
            .vertices()
            .iter()
            .enumerate()
            .filter(|(_, v)| v[1].abs() > 0.8)
            .map(|(i, &[x, y, z])| DeformationHandle {
                vertex: i as u32,
                target: [if y > 0.8 { x + 0.2 } else { x }, y, z],
            })
            .collect();
        let mut moved = handles.clone();
        moved[0].target[1] += 0.125;
        moved[0].target[2] -= 0.375;
        for (mode, limit, relative, absolute) in [
            (DeformationWeighting::Uniform, 1024, 1e-10, 1e-12),
            (DeformationWeighting::Uniform, 1, -0.0, -0.0),
            (
                DeformationWeighting::InverseSourceEdgeLength,
                1024,
                1e-10,
                1e-12,
            ),
        ] {
            let options = MeshDeformationOptions {
                weighting: mode,
                maximum_iterations: limit,
                relative_tolerance: relative,
                absolute_tolerance: absolute,
                ..Default::default()
            };
            let prepared = Arc::new(PreparedMeshDeformation::new(&mesh, options).unwrap());
            compare(&solver, prepared.clone(), &handles, None).await;
            compare(&solver, prepared.clone(), &moved, None).await;
            compare(&solver, prepared.clone(), &handles, Some(&[])).await;
            compare(&solver, prepared.clone(), &[], None).await;
            compare(&solver, prepared.clone(), &[handles[0], handles[0]], None).await;
            compare(&solver, prepared, &handles, Some(&[handles[0].vertex])).await;
        }
        let large = crater::primitives::deformed_sphere(1.0, 96, 64).unwrap();
        let prepared = Arc::new(
            PreparedMeshDeformation::new(&large, MeshDeformationOptions::default()).unwrap(),
        );
        let constraints = DeformationConstraints {
            handles: &handles[..1],
            free_vertices: None,
        };
        assert!(
            solver
                .try_deform(prepared, constraints)
                .await
                .unwrap()
                .is_none()
        );
    });
}
