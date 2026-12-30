#![cfg(feature = "gpu-core")]
//! Batched GPU ICP: every registration of a batch returns exactly what its
//! own single run returns (fused batches share each iteration's dispatches
//! between registrations; above the fused limit, or in native screens with
//! `CRATER_ICP_FUSED=0`, the runs are separate).

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_registration::GpuRegistrationError;
use crater::registration::{
    PointToPlaneIcpOptions, RegistrationError, RigidIcpOptions, RobustKernel,
};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn pose(degrees: f32, offset: Vec3) -> Mat4 {
    Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), degrees.to_radians()),
        offset,
    )
}

fn moved(points: &[[f32; 3]], degrees: f32, offset: Vec3) -> Vec<Vec3> {
    let transform = pose(degrees, offset);
    points
        .iter()
        .map(|&p| transform.transform_point3(Vec3::from(p)))
        .collect()
}

fn ellipsoid(segments: u32, rings: u32) -> Mesh {
    let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) * axes).to_array())
        .collect();
    let normals = vertices
        .iter()
        .map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array())
        .collect();
    Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap()
}

/// Sources of different sizes and poses, one of them fully gated (an error)
/// for the gated options.
fn sources(target: &Mesh) -> Vec<Vec<Vec3>> {
    let vertices = target.vertices();
    let every_third: Vec<[f32; 3]> = vertices.iter().step_by(3).copied().collect();
    vec![
        moved(vertices, 6.0, Vec3::new(0.04, -0.03, 0.02)),
        moved(&every_third, -4.0, Vec3::new(-0.02, 0.03, 0.01)),
        moved(&vertices[..vertices.len() / 2], 3.0, Vec3::new(0.01, 0.02, -0.03)),
        // Far away: every sample beyond the distance gate.
        moved(vertices, 0.0, Vec3::new(5.0, 0.0, 0.0)),
        moved(vertices, 2.0, Vec3::new(0.0, 0.0, 0.0)),
    ]
}

fn error_text<T>(result: &Result<T, GpuRegistrationError>) -> Option<String> {
    result.as_ref().err().map(|error| format!("{error:?}"))
}

#[test]
fn gpu_rigid_icp_batch_matches_single_runs() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    let query = device.prepare_mesh_query(&target).unwrap();
    let sources = sources(&target);
    let slices: Vec<&[Vec3]> = sources.iter().map(Vec::as_slice).collect();
    let cases = [
        ("default", RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            ..Default::default()
        }),
        ("converging", RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            translation_tolerance: 5.0e-4,
            rotation_tolerance_radians: 5.0e-4,
            robust_kernel: RobustKernel::Cauchy { scale: 0.02 },
            trim_fraction: 0.8,
            ..Default::default()
        }),
        ("chunked", RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            maximum_iterations: 140,
            maximum_samples: Some(700),
            ..Default::default()
        }),
    ];
    for (name, options) in cases {
        let mut batch = query.prepare_rigid_icp_batch(&slices, options).unwrap();
        assert_eq!(batch.len(), slices.len());
        let results = pollster::block_on(batch.run()).unwrap();
        // Twice: a prepared batch is reusable.
        let again = pollster::block_on(batch.run()).unwrap();
        for (index, (source, result)) in slices.iter().zip(&results).enumerate() {
            let single = query
                .prepare_rigid_icp(source, options)
                .and_then(|mut icp| pollster::block_on(icp.run()));
            match (&single, result) {
                (Ok(single), Ok(result)) => {
                    assert_eq!(single, result, "{name} registration {index}");
                }
                _ => assert_eq!(
                    error_text(&single),
                    error_text(result),
                    "{name} registration {index}"
                ),
            }
            assert_eq!(
                error_text(result),
                error_text(&again[index]),
                "{name} registration {index} rerun"
            );
            if let (Ok(a), Ok(b)) = (result, &again[index]) {
                assert_eq!(a, b, "{name} registration {index} rerun");
            }
        }
        // The far source fails as on the CPU; the others converge.
        assert!(
            matches!(
                results[3],
                Err(GpuRegistrationError::Registration(
                    RegistrationError::NoUsableCorrespondences { .. }
                ))
            ),
            "{name}: {:?}",
            results[3]
        );
        assert!(results[0].is_ok() && results[4].is_ok(), "{name}");
    }
}

#[test]
fn gpu_rigid_icp_batch_initial_transforms() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let query = device.prepare_mesh_query(&target).unwrap();
    let source = moved(target.vertices(), 8.0, Vec3::new(0.05, 0.0, -0.02));
    let slices = [source.as_slice(); 3];
    let starts = [
        Mat4::IDENTITY,
        pose(-8.0, Vec3::new(-0.05, 0.0, 0.02)),
        pose(-4.0, Vec3::new(-0.02, 0.01, 0.0)),
    ];
    let options = RigidIcpOptions::default();
    let mut batch = query.prepare_rigid_icp_batch(&slices, options).unwrap();
    batch.set_initial_transforms(&starts).unwrap();
    let results = pollster::block_on(batch.run()).unwrap();
    for (index, (start, result)) in starts.iter().zip(&results).enumerate() {
        let single = query
            .prepare_rigid_icp(&source, RigidIcpOptions {
                initial_transform: *start,
                ..options
            })
            .and_then(|mut icp| pollster::block_on(icp.run()))
            .unwrap();
        assert_eq!(&single, result.as_ref().unwrap(), "start {index}");
    }
    assert!(batch.set_initial_transforms(&starts[..2]).is_err());
    let reflected = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    assert!(
        batch
            .set_initial_transforms(&[reflected, Mat4::IDENTITY, Mat4::IDENTITY])
            .is_err()
    );
}

#[test]
fn gpu_point_to_plane_icp_batch_matches_single_runs() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = ellipsoid(64, 40);
    let normals = target.attributes().normals.as_deref();
    let query = device.prepare_mesh_query(&target).unwrap();
    let sources = sources(&target);
    let slices: Vec<&[Vec3]> = sources.iter().map(Vec::as_slice).collect();
    let options = PointToPlaneIcpOptions {
        rigid: RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut batch = query
        .prepare_point_to_plane_icp_batch(normals, &slices, options)
        .unwrap();
    let results = pollster::block_on(batch.run()).unwrap();
    for (index, (source, result)) in slices.iter().zip(&results).enumerate() {
        let single = query
            .prepare_point_to_plane_icp(normals, source, options)
            .and_then(|mut icp| pollster::block_on(icp.run()));
        match (&single, result) {
            (Ok(single), Ok(result)) => assert_eq!(single, result, "registration {index}"),
            _ => assert_eq!(error_text(&single), error_text(result), "registration {index}"),
        }
    }
    assert!(results[0].is_ok() && results[3].is_err());
}

#[test]
fn gpu_icp_batch_edge_cases() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let query = device.prepare_mesh_query(&target).unwrap();
    let mut empty = query
        .prepare_rigid_icp_batch(&[], RigidIcpOptions::default())
        .unwrap();
    assert!(empty.is_empty());
    assert!(pollster::block_on(empty.run()).unwrap().is_empty());
    // A source with too few samples fails the batch as its single run does.
    let few = [Vec3::ZERO, Vec3::X];
    let source = moved(target.vertices(), 2.0, Vec3::ZERO);
    assert!(
        query
            .prepare_rigid_icp_batch(&[&source, &few], RigidIcpOptions::default())
            .is_err()
    );
}

#[test]
fn gpu_icp_resident_runs_download_the_same_results() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = ellipsoid(48, 32);
    let normals = target.attributes().normals.as_deref();
    let query = device.prepare_mesh_query(&target).unwrap();
    let source = moved(target.vertices(), 5.0, Vec3::new(0.03, -0.02, 0.01));
    let rigid = RigidIcpOptions {
        maximum_iterations: 70,
        ..Default::default()
    };
    let mut icp = query.prepare_rigid_icp(&source, rigid).unwrap();
    let expected = pollster::block_on(icp.run()).unwrap();
    let mut resident = icp.submit_resident().unwrap();
    pollster::block_on(resident.wait()).unwrap();
    assert!(resident.state_buffer().size() >= 336);
    assert_eq!(pollster::block_on(resident.download()).unwrap(), expected);

    let plane = PointToPlaneIcpOptions::default();
    let mut icp = query
        .prepare_point_to_plane_icp(normals, &source, plane)
        .unwrap();
    let expected = pollster::block_on(icp.run()).unwrap();
    let resident = icp.submit_resident().unwrap();
    assert_eq!(pollster::block_on(resident.download()).unwrap(), expected);

    let similarity = crater::similarity_registration::SimilarityIcpOptions::default();
    let mut icp = query.prepare_similarity_icp(&source, similarity).unwrap();
    let expected = pollster::block_on(icp.run()).unwrap();
    let mut resident = icp.submit_resident().unwrap();
    pollster::block_on(resident.wait()).unwrap();
    assert_eq!(pollster::block_on(resident.download()).unwrap(), expected);

    let slices = [source.as_slice(), &source[..source.len() / 2]];
    let mut batch = query.prepare_rigid_icp_batch(&slices, rigid).unwrap();
    let expected = pollster::block_on(batch.run()).unwrap();
    let mut resident = batch.submit_resident().unwrap();
    pollster::block_on(resident.wait()).unwrap();
    // One buffer for a fused batch, one per run otherwise (CRATER_ICP_FUSED=0).
    assert!(matches!(resident.state_buffers().len(), 1 | 2));
    let downloaded = pollster::block_on(resident.download_rigid()).unwrap();
    for (a, b) in expected.iter().zip(&downloaded) {
        assert_eq!(a.as_ref().unwrap(), b.as_ref().unwrap());
    }
    let mut batch = query
        .prepare_point_to_plane_icp_batch(normals, &slices, plane)
        .unwrap();
    let expected = pollster::block_on(batch.run()).unwrap();
    let resident = batch.submit_resident().unwrap();
    let downloaded = pollster::block_on(resident.download_point_to_plane()).unwrap();
    for (a, b) in expected.iter().zip(&downloaded) {
        assert_eq!(a.as_ref().unwrap(), b.as_ref().unwrap());
    }
}
