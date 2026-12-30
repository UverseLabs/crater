#![cfg(feature = "gpu-core")]
//! Pipelined GPU ICP runs (native): the leading iterations are submitted in
//! growing chunks and the rest in chunks of 8 after small done-flag
//! readbacks, which stop the encoding once the run is done. Every result
//! must be bit-identical to the single-submission run (first chunk 0, as
//! in browsers), whatever the first chunk, for runs that converge early,
//! run to the iteration limit or fail, through `finish` and through the
//! resident lane. The GPU-vs-CPU decisions themselves are checked by
//! `gpu_registration` and `gpu_point_to_plane_registration`, which run
//! pipelined by default.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_registration::GpuRegistrationError;
use crater::registration::{
    PointToPlaneIcpOptions, PreparedRegistrationSurface, RigidIcpOptions, RobustKernel,
    register_points_point_to_plane, register_points_to_prepared_surface,
};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn moved(points: &[[f32; 3]], degrees: f32, offset: Vec3) -> Vec<Vec3> {
    let transform = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), degrees.to_radians()),
        offset,
    );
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

/// First chunks: 0 is one submission; the others pipeline.
const CHUNKS: [usize; 4] = [0, 1, 2, 3];

fn rigid_cases() -> Vec<(&'static str, RigidIcpOptions)> {
    vec![
        ("iteration limit", RigidIcpOptions {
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
        ("converging early", RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            translation_tolerance: 5.0e-3,
            rotation_tolerance_radians: 5.0e-3,
            ..Default::default()
        }),
        ("converging at chunk ends", RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            translation_tolerance: 2.0e-3,
            rotation_tolerance_radians: 2.0e-3,
            ..Default::default()
        }),
        ("short", RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            maximum_iterations: 5,
            ..Default::default()
        }),
        ("one iteration", RigidIcpOptions {
            maximum_correspondence_distance: 1.0,
            maximum_iterations: 1,
            ..Default::default()
        }),
    ]
}

#[test]
fn gpu_rigid_icp_pipelined_runs_equal_one_submission() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    let query = device.prepare_mesh_query(&target).unwrap();
    let surface = PreparedRegistrationSurface::new(&target).unwrap();
    let source = moved(target.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02));
    let mut stopped_early = false;
    for (name, options) in rigid_cases() {
        let cpu = register_points_to_prepared_surface(&source, &surface, options).unwrap();
        let mut icp = query.prepare_rigid_icp(&source, options).unwrap();
        icp.set_pipeline_first_chunk(0);
        let reference = pollster::block_on(icp.run()).unwrap();
        assert_eq!(reference.report.termination, cpu.report.termination, "{name}");
        assert_eq!(reference.report.iterations.len(), cpu.report.iterations.len(), "{name}");
        eprintln!("{name}: {} iterations", reference.report.iterations.len());
        stopped_early |= reference.report.iterations.len() + 8 < options.maximum_iterations;
        for chunk in CHUNKS {
            icp.set_pipeline_first_chunk(chunk);
            let result = pollster::block_on(icp.run()).unwrap();
            assert_eq!(result, reference, "{name}, first chunk {chunk}");
            let mut resident = icp.submit_resident().unwrap();
            pollster::block_on(resident.wait()).unwrap();
            let downloaded = pollster::block_on(resident.download()).unwrap();
            assert_eq!(downloaded, reference, "{name}, first chunk {chunk}, resident");
            // A resident run returns with its last flag readbacks in
            // flight; dropped without a wait, the next run drains them.
            drop(icp.submit_resident().unwrap());
            let after_drop = pollster::block_on(icp.run()).unwrap();
            assert_eq!(after_drop, reference, "{name}, first chunk {chunk}, after a drop");
        }
    }
    assert!(stopped_early, "a case must stop encoding early");
}

#[test]
fn gpu_rigid_icp_pipelined_errors_equal_one_submission() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let query = device.prepare_mesh_query(&target).unwrap();
    // Every sample beyond the distance gate: the first iteration fails.
    let far = moved(target.vertices(), 0.0, Vec3::new(5.0, 0.0, 0.0));
    let options = RigidIcpOptions {
        maximum_correspondence_distance: 1.0,
        ..Default::default()
    };
    let surface = PreparedRegistrationSurface::new(&target).unwrap();
    let cpu = register_points_to_prepared_surface(&far, &surface, options).unwrap_err();
    let mut icp = query.prepare_rigid_icp(&far, options).unwrap();
    for chunk in CHUNKS {
        icp.set_pipeline_first_chunk(chunk);
        match pollster::block_on(icp.run()) {
            Err(GpuRegistrationError::Registration(error)) => {
                assert_eq!(error, cpu, "first chunk {chunk}")
            }
            other => panic!("first chunk {chunk}: expected {cpu:?}, got {other:?}"),
        }
        let mut resident = icp.submit_resident().unwrap();
        pollster::block_on(resident.wait()).unwrap();
        match pollster::block_on(resident.download()) {
            Err(GpuRegistrationError::Registration(error)) => {
                assert_eq!(error, cpu, "first chunk {chunk}, resident")
            }
            other => panic!("first chunk {chunk}, resident: expected {cpu:?}, got {other:?}"),
        }
    }
}

/// A host-lane run (`submit`) dropped without `finish` must not break the
/// next run on the same object, whether its final readback was still
/// mapping (dropped right after `submit`) or already mapped (dropped after
/// another run waited on the queue). Rigid, point-to-plane and batch runs,
/// in one submission and pipelined.
#[test]
fn gpu_icp_runs_dropped_before_finish_leave_the_next_run_intact() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = ellipsoid(32, 20);
    let normals = target.attributes().normals.clone();
    let query = device.prepare_mesh_query(&target).unwrap();
    let source = moved(target.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02));
    let rigid = RigidIcpOptions {
        maximum_correspondence_distance: 1.0,
        maximum_iterations: 12,
        ..Default::default()
    };
    let plane = PointToPlaneIcpOptions {
        rigid,
        ..Default::default()
    };
    let mut other = query.prepare_rigid_icp(&source, rigid).unwrap();
    let mut icp = query.prepare_rigid_icp(&source, rigid).unwrap();
    let reference = pollster::block_on(icp.run()).unwrap();
    let mut p2p = query
        .prepare_point_to_plane_icp(normals.as_deref(), &source, plane)
        .unwrap();
    let p2p_reference = pollster::block_on(p2p.run()).unwrap();
    let sources = [source.as_slice(), source.as_slice()];
    let mut batch = query.prepare_rigid_icp_batch(&sources, rigid).unwrap();
    let batch_reference = pollster::block_on(batch.run()).unwrap();
    for chunk in CHUNKS {
        icp.set_pipeline_first_chunk(chunk);
        p2p.set_pipeline_first_chunk(chunk);
        // Still mapping when dropped.
        drop(icp.submit().unwrap());
        let after = pollster::block_on(icp.run()).unwrap();
        assert_eq!(after, reference, "rigid, first chunk {chunk}, dropped while mapping");
        // Mapped when dropped: another run waits on the queue first.
        let run = icp.submit().unwrap();
        pollster::block_on(other.run()).unwrap();
        drop(run);
        let after = pollster::block_on(icp.run()).unwrap();
        assert_eq!(after, reference, "rigid, first chunk {chunk}, dropped when mapped");
        drop(p2p.submit().unwrap());
        let after = pollster::block_on(p2p.run()).unwrap();
        assert_eq!(after, p2p_reference, "point-to-plane, first chunk {chunk}");
    }
    drop(batch.submit().unwrap());
    let after = pollster::block_on(batch.run()).unwrap();
    assert_eq!(after.len(), batch_reference.len());
    for (after, reference) in after.iter().zip(&batch_reference) {
        assert_eq!(after.as_ref().unwrap(), reference.as_ref().unwrap(), "batch");
    }
}

#[test]
fn gpu_point_to_plane_icp_pipelined_runs_equal_one_submission() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = ellipsoid(64, 40);
    let normals = target.attributes().normals.clone();
    let query = device.prepare_mesh_query(&target).unwrap();
    let source = moved(target.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02));
    let mut stopped_early = false;
    for maximum_iterations in [50, 12, 3] {
        let options = PointToPlaneIcpOptions {
            rigid: RigidIcpOptions {
                maximum_iterations,
                maximum_samples: Some(1500),
                ..Default::default()
            },
            ..Default::default()
        };
        let cpu = register_points_point_to_plane(&source, &target, options).unwrap();
        let mut icp = query
            .prepare_point_to_plane_icp(normals.as_deref(), &source, options)
            .unwrap();
        icp.set_pipeline_first_chunk(0);
        let reference = pollster::block_on(icp.run()).unwrap();
        assert_eq!(reference.termination, cpu.termination, "{maximum_iterations}");
        assert_eq!(reference.iterations.len(), cpu.iterations.len(), "{maximum_iterations}");
        eprintln!("{maximum_iterations}: {} iterations", reference.iterations.len());
        stopped_early |= reference.iterations.len() + 8 < maximum_iterations;
        for chunk in CHUNKS {
            icp.set_pipeline_first_chunk(chunk);
            let result = pollster::block_on(icp.run()).unwrap();
            assert_eq!(result, reference, "{maximum_iterations}, first chunk {chunk}");
            let mut resident = icp.submit_resident().unwrap();
            pollster::block_on(resident.wait()).unwrap();
            let downloaded = pollster::block_on(resident.download()).unwrap();
            assert_eq!(downloaded, reference, "{maximum_iterations}, first chunk {chunk}, resident");
        }
    }
    assert!(stopped_early, "a case must stop encoding early");
}

/// A run dropped at any wait leaves the prepared registration usable.
#[test]
fn a_dropped_run_can_be_repeated() {
    use std::{future::Future, pin::pin, task::{Context, Poll, Waker}};
    let Some(device) = device() else { return };
    let target = ellipsoid(64, 48);
    let source = moved(target.vertices(), 6.0, Vec3::new(0.05, -0.03, 0.02));
    let options = RigidIcpOptions {
        maximum_iterations: 40,
        ..rigid_cases()[0].1
    };
    let query = device.prepare_mesh_query(&target).unwrap();
    let mut icp = query.prepare_rigid_icp(&source, options).unwrap();
    let expected = pollster::block_on(icp.run()).unwrap();
    let mut dropped = 0;
    for polls in [1, 2, 3, 5, 9, 17, 40, 100, 300, 1000] {
        {
            let mut run = pin!(icp.run());
            let mut cx = Context::from_waker(Waker::noop());
            dropped += u32::from((0..polls).all(|_| matches!(run.as_mut().poll(&mut cx), Poll::Pending)));
        }
        let again = pollster::block_on(icp.run()).unwrap();
        assert_eq!(format!("{again:?}"), format!("{expected:?}"), "after {polls} polls");
    }
    assert!(dropped > 0);
}
