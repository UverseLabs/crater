//! Single-batch mapping lifecycle regression coverage.
//! Real GPU tests are ignored by default; explicitly running requires an adapter.
use super::*;
use crate::pointcloud::PointCloud;

fn real_device() -> GpuMeshDevice {
    let device = pollster::block_on(GpuMeshDevice::request()).expect("real adapter REQUIRED");
    eprintln!("MAPPING LIFECYCLE QA adapter={}", device.adapter_name());
    device
}

fn batches(
    device: &GpuMeshDevice,
) -> (
    GpuPreparedFirstHitRayBatch,
    GpuPreparedClosestPointBatch,
    GpuPreparedPointCloudClosestBatch,
) {
    let mesh = Mesh::new(
        vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let ray = Ray::new(Vec3::new(0.125, 0.25, 2.), -Vec3::Z).unwrap();
    let miss = Ray::new(Vec3::new(2., 2., 2.), -Vec3::Z).unwrap();
    let rays = query
        .prepare_first_hit_rays(&[(ray, 10.), (miss, 10.), (ray, 1.)])
        .unwrap();
    let points = [Vec3::new(0.125, 0.25, 2.)];
    let closest = query.prepare_closest_points(&points).unwrap();
    let cloud = PointCloud::new(vec![Vec3::new(0.125, 0.25, 0.), Vec3::new(5., 5., 5.)]).unwrap();
    let nearest = device
        .prepare_point_cloud_query(&cloud)
        .unwrap()
        .prepare_nearest_points(&points)
        .unwrap();
    (rays, closest, nearest)
}

macro_rules! finish_repeated {
    ($resident:expr) => {{
        let mut resident = $resident;
        assert!(!resident.completed);
        assert!(resident.submission.is_some());
        for _ in 0..3 {
            pollster::block_on(resident.wait_retain()).unwrap();
            assert!(resident.completed);
            assert!(resident.submission.is_none());
        }
        pollster::block_on(resident.download()).unwrap()
    }};
}

fn assert_ray_geometry(hits: &[Option<GpuRayHitProjection>]) {
    assert_eq!(hits.len(), 3);
    let hit = hits[0].expect("analytical interior hit");
    assert_eq!(hit.position, Vec3::new(0.125, 0.25, 0.));
    assert_eq!(hit.distance, 2.);
    assert!(hits[1].is_none());
    assert!(hits[2].is_none());
}
fn assert_closest_geometry(hits: &[ClosestProjection]) {
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].position, Vec3::new(0.125, 0.25, 0.));
    assert_eq!(hits[0].distance_squared, 4.);
}
fn assert_cloud_geometry(hits: &[PointProjection]) {
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].index, 0);
    assert_eq!(hits[0].distance_squared, 4.);
}

#[test]
#[ignore = "manual real-GPU repeated waits for all single-batch APIs; serialize"]
fn repeated_public_waits_are_idempotent_then_download_and_reuse_keep_geometry() {
    let device = real_device();
    let (mut rays, mut closest, mut cloud) = batches(&device);
    for _ in 0..3 {
        assert_ray_geometry(&finish_repeated!(rays.raycast_first_resident().unwrap()));
        assert_closest_geometry(&finish_repeated!(closest.project_resident().unwrap()));
        assert_cloud_geometry(&finish_repeated!(cloud.project_resident().unwrap()));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual real-GPU controlled pending map cancellation/reuse; serialize"]
fn controlled_pending_public_waits_unmap_and_allow_retry_for_each_single_api() {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};
    let device = real_device();
    let (mut rays, mut closest, mut cloud) = batches(&device);
    macro_rules! cancel_then_finish {
        ($resident:expr) => {{
            let mut resident = $resident;
            pollster::block_on(resident.wait_retain()).unwrap();
            // Actual GPU work has completed. Omit polling ONLY to create a
            // controlled pending map through the real public wait/guard.
            resident.completed = false;
            resident.submission = None;
            let mut future = Box::pin(resident.wait_retain());
            let mut context = Context::from_waker(Waker::noop());
            assert!(matches!(future.as_mut().poll(&mut context), Poll::Pending));
            drop(future);
            assert!(!resident.completed);
            // Explicit fresh fence supplies native progress. This is NOT proof
            // of cancellation during ordinary blocking polling, or preservation
            // of an original Some(ticket) under actual browser cancellation.
            resident.submission = Some(device.raw_queue().submit(std::iter::empty()));
            pollster::block_on(resident.wait_retain()).unwrap();
            pollster::block_on(resident.wait_retain()).unwrap();
            pollster::block_on(resident.download()).unwrap()
        }};
    }
    assert_ray_geometry(&cancel_then_finish!(rays.raycast_first_resident().unwrap()));
    assert_closest_geometry(&cancel_then_finish!(closest.project_resident().unwrap()));
    assert_cloud_geometry(&cancel_then_finish!(cloud.project_resident().unwrap()));
    assert_ray_geometry(
        &pollster::block_on(rays.raycast_first_resident().unwrap().download()).unwrap(),
    );
    assert_closest_geometry(
        &pollster::block_on(closest.project_resident().unwrap().download()).unwrap(),
    );
    assert_cloud_geometry(
        &pollster::block_on(cloud.project_resident().unwrap().download()).unwrap(),
    );
}

#[test]
#[ignore = "manual dedicated logical-device destruction, not physical GPU loss"]
fn destroyed_dedicated_devices_return_error_without_claiming_successful_output() {
    for api in 0..3 {
        let device = real_device();
        let (mut rays, mut closest, mut cloud) = batches(&device);
        let error = match api {
            0 => {
                let resident = rays.raycast_first_resident().unwrap();
                device.raw_device().destroy();
                pollster::block_on(resident.wait()).is_err()
            }
            1 => {
                let resident = closest.project_resident().unwrap();
                device.raw_device().destroy();
                pollster::block_on(resident.wait()).is_err()
            }
            _ => {
                let resident = cloud.project_resident().unwrap();
                device.raw_device().destroy();
                pollster::block_on(resident.wait()).is_err()
            }
        };
        assert!(
            error,
            "destroyed device must not report execution success, api={api}"
        );
    }
}
