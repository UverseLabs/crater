//! `projection_dispatches` must yield the rows of `project_resident` for
//! every sign rule, on both its split and cooperative branches.
use super::*;
use crate::distance_map::{DistanceGrid, DistanceMapSign};
use crate::engine::FillRule;

/// Encodes the batch's `projection_dispatches` alone and downloads the rows.
fn dispatched_rows(
    batch: &mut GpuPreparedClosestPointBatch,
    near_surface: bool,
) -> Vec<ClosestProjection> {
    let device = batch.query.device.clone();
    let mut encoder = device
        .raw_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        for (pipeline, group, (x, y)) in batch.projection_dispatches(near_surface) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }
    encoder.copy_buffer_to_buffer(&batch.output, 0, &batch.completion, 0, 4);
    // Exact-sign batches: restart and copy back their uncertain records, as
    // `project_resident` does.
    batch.reset_uncertain();
    batch.encode_uncertain_prefix(&mut encoder);
    let submission = device.raw_queue().submit([encoder.finish()]);
    let resident = GpuResidentClosestProjections {
        batch,
        submission: Some(submission),
        completed: false,
    };
    pollster::block_on(resident.download()).unwrap()
}

#[test]
fn projection_dispatches_match_project_resident_for_every_sign_rule() {
    let Ok(device) = pollster::block_on(GpuMeshDevice::request()) else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = crate::primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let points: Vec<Vec3> = (0..729)
        .map(|i| {
            let (x, y, z) = (i % 9, i / 9 % 9, i / 81);
            Vec3::new(x as f32, y as f32, z as f32) * 0.3 - Vec3::splat(1.2) + Vec3::splat(0.013)
        })
        .collect();
    let grid = DistanceGrid {
        origin: [-1.2, -1.2, -1.2],
        step: [0.3, 0.3, 0.3],
        dimensions: [9, 9, 9],
    };
    // Split branch (near-surface queries on a mesh below 2^17 triangles)
    // and cooperative branch.
    for near_surface in [true, false] {
        let batches = [
            query.prepare_closest_points(&points).unwrap(),
            query.prepare_signed_distances(&points, FillRule::EvenOdd).unwrap(),
            query.prepare_signed_distances(&points, FillRule::OrientedSheet).unwrap(),
            query.prepare_distance_map(grid, DistanceMapSign::NonZero).unwrap(),
        ];
        for (kind, mut batch) in batches.into_iter().enumerate() {
            let dispatched = dispatched_rows(&mut batch, near_surface);
            let resident =
                pollster::block_on(batch.project_resident().unwrap().download()).unwrap();
            assert_eq!(dispatched.len(), resident.len());
            for (index, (a, b)) in dispatched.iter().zip(&resident).enumerate() {
                // Both kernels find the same distance; the sign must agree.
                assert!(
                    (a.distance_squared - b.distance_squared).abs() <= 1.0e-6,
                    "kind {kind} near_surface {near_surface} query {index}: {a:?} vs {b:?}"
                );
            }
            if kind != 0 {
                assert!(
                    dispatched.iter().any(|p| p.distance_squared < 0.0),
                    "kind {kind}: no inside point was signed"
                );
            }
        }
    }
}
