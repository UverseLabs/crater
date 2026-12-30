#![cfg(feature = "gpu-core")]

use crater::distance_map::{
    DistanceMapDomain, DistanceMapLimits, DistanceMapRequest, DistanceMapSign, PreparedDistanceMesh,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// A sphere of radius 1 with a second, same-orientation sphere of radius
/// 0.5 inside: winding 2 inside the inner one (NonZero inside, EvenOdd
/// outside), winding 1 between them.
fn nested() -> Mesh {
    let outer = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let inner = primitives::deformed_sphere(0.5, 32, 16).unwrap();
    let offset = outer.vertex_count() as u32;
    let mut vertices = outer.vertices().to_vec();
    vertices.extend_from_slice(inner.vertices());
    let mut triangles = outer.triangles().to_vec();
    triangles.extend(inner.triangles().iter().map(|t| t.map(|v| v + offset)));
    Mesh::new(vertices, triangles).unwrap()
}

/// GPU and CPU maps: magnitudes within `tolerance`; signs equal wherever the
/// CPU magnitude exceeds it, except at most `allowed` samples.
fn compare(mesh: &Mesh, sign: DistanceMapSign, dim: u32, allowed: usize) -> Vec<f32> {
    let device = device().expect("checked by the caller");
    let request = DistanceMapRequest {
        domain: DistanceMapDomain::MeshBounds { padding: 0.2 },
        dimensions: [dim; 3],
        sign,
        limits: DistanceMapLimits {
            max_work: u64::MAX,
            ..Default::default()
        },
        ..Default::default()
    };
    let cpu = PreparedDistanceMesh::new(mesh)
        .unwrap()
        .distance_map(request)
        .unwrap();
    let mut batch = device
        .prepare_mesh_query(mesh)
        .unwrap()
        .prepare_distance_map(cpu.grid, sign)
        .unwrap();
    let gpu = pollster::block_on(
        batch
            .project_resident()
            .unwrap()
            .download_signed_distances(),
    )
    .unwrap();
    let tolerance = 1.0e-5 * 3.0;
    let mut differing = 0;
    for (&e, &a) in cpu.values.iter().zip(&gpu) {
        assert!((e.abs() - a.abs()).abs() <= tolerance, "CPU {e} GPU {a}");
        if e.abs() > tolerance && e.is_sign_negative() != a.is_sign_negative() {
            differing += 1;
        }
    }
    assert!(
        differing <= allowed,
        "{differing} sign differences ({sign:?})"
    );
    gpu
}

#[test]
fn gpu_non_zero_distance_maps_match_cpu() {
    if device().is_none() {
        return;
    }
    let sphere = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    compare(&sphere, DistanceMapSign::NonZero, 40, 2);
    let nested = nested();
    let non_zero = compare(&nested, DistanceMapSign::NonZero, 41, 2);
    let even_odd = compare(&nested, DistanceMapSign::EvenOdd, 41, 2);
    // The grid center lies inside the inner sphere: winding 2.
    let center = (41 * 41 * 41) / 2;
    assert!(
        non_zero[center] < 0.0,
        "NonZero center {}",
        non_zero[center]
    );
    assert!(
        even_odd[center] > 0.0,
        "EvenOdd center {}",
        even_odd[center]
    );
    let inside = non_zero.iter().filter(|v| **v < 0.0).count();
    let odd = even_odd.iter().filter(|v| **v < 0.0).count();
    assert!(
        inside > odd,
        "{inside} NonZero vs {odd} EvenOdd inside samples"
    );
}
