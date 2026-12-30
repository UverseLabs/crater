#![cfg(feature = "gpu-core")]
//! The copy route of the owned first-hit emit (`CRATER_RAY_HOST_OUTPUT=0`,
//! the route of devices without mappable storage buffers, e.g. WebGPU): rows
//! bit-identical to `raycast_first_resident` + `download`, and the
//! host-visible route (when the device offers it) agreeing with both. Its own
//! test binary, because it sets a process environment variable.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{GpuRayHitProjection, Ray, Vec3, primitives};

fn bits(rows: &[Option<GpuRayHitProjection>]) -> Vec<[u32; 4]> {
    rows.iter()
        .map(|row| match row {
            Some(hit) => [
                hit.position.x.to_bits(),
                hit.position.y.to_bits(),
                hit.position.z.to_bits(),
                hit.distance.to_bits(),
            ],
            None => [u32::MAX; 4],
        })
        .collect()
}

#[test]
fn owned_first_hit_copy_route_is_bit_identical() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => {
            eprintln!("skipped because no WebGPU adapter is available");
            return;
        }
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    };
    let mesh = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let rays: Vec<_> = (0..4096)
        .filter_map(|index| {
            let origin = Vec3::new(next(), next(), next()) * 4.0;
            let target = if index % 4 == 0 { origin * 2.0 } else { Vec3::ZERO };
            Ray::new(origin, target - origin).ok().map(|ray| (ray, 10.0))
        })
        .collect();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let mut host = query.prepare_first_hit_rays(&rays).unwrap();
    // SAFETY: this test binary has a single test; nothing else reads the
    // environment concurrently.
    unsafe { std::env::set_var("CRATER_RAY_HOST_OUTPUT", "0") };
    let mut copy = query.prepare_first_hit_rays(&rays).unwrap();
    unsafe { std::env::remove_var("CRATER_RAY_HOST_OUTPUT") };
    assert!(!copy.owned_rows_host_visible());
    let reference =
        bits(&pollster::block_on(copy.raycast_first_resident().unwrap().download()).unwrap());
    assert!(reference.iter().any(|row| row[3] == u32::MAX));
    assert!(reference.iter().any(|row| row[3] != u32::MAX));
    let mut reused = Vec::new();
    for round in 0..3 {
        assert_eq!(bits(&pollster::block_on(copy.raycast_first_download()).unwrap()), reference, "copy, round {round}");
        pollster::block_on(copy.raycast_first_download_into(&mut reused)).unwrap();
        assert_eq!(bits(&reused), reference, "copy into, round {round}");
        assert_eq!(bits(&pollster::block_on(host.raycast_first_download()).unwrap()), reference, "host, round {round}");
    }
    eprintln!("host-visible route active: {}", host.owned_rows_host_visible());
}
