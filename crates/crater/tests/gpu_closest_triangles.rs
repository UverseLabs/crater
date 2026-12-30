#![cfg(feature = "gpu-core")]

use crater::distance_map::{
    DistanceMapDomain, DistanceMapLimits, DistanceMapProvenance, DistanceMapRequest,
    DistanceMapSign, PreparedDistanceMesh,
};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{Mesh, Vec3, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

type V = [f64; 3];
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn add_scaled(a: V, b: V, t: f64) -> V {
    [a[0] + b[0] * t, a[1] + b[1] * t, a[2] + b[2] * t]
}

/// f64 point-to-triangle distance (Ericson's region test).
fn distance(p: V, a: V, b: V, c: V) -> f64 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let closest = if d1 <= 0.0 && d2 <= 0.0 {
        a
    } else {
        let bp = sub(p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        let cp = sub(p, c);
        let (d5, d6) = (dot(ab, cp), dot(ac, cp));
        let vc = d1 * d4 - d3 * d2;
        let vb = d5 * d2 - d1 * d6;
        let va = d3 * d6 - d5 * d4;
        if d3 >= 0.0 && d4 <= d3 {
            b
        } else if d6 >= 0.0 && d5 <= d6 {
            c
        } else if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            add_scaled(a, ab, d1 / (d1 - d3))
        } else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            add_scaled(a, ac, d2 / (d2 - d6))
        } else if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            add_scaled(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)))
        } else {
            let denominator = 1.0 / (va + vb + vc);
            add_scaled(add_scaled(a, ab, vb * denominator), ac, vc * denominator)
        }
    };
    dot(sub(p, closest), sub(p, closest)).sqrt()
}

fn triangle_distance(mesh: &Mesh, triangle: u32, point: V) -> f64 {
    let [a, b, c] =
        mesh.triangles()[triangle as usize].map(|v| mesh.vertices()[v as usize].map(f64::from));
    distance(point, a, b, c)
}

#[test]
fn gpu_distance_map_closest_triangles_match_cpu() {
    let Some(device) = device() else { return };
    for (mesh, dim) in [
        (primitives::deformed_sphere(1.0, 64, 48).unwrap(), 33),
        (primitives::cube(2.0).unwrap(), 17),
    ] {
        let request = DistanceMapRequest {
            domain: DistanceMapDomain::MeshBounds { padding: 0.3 },
            dimensions: [dim; 3],
            sign: DistanceMapSign::EvenOdd,
            provenance: DistanceMapProvenance::ClosestTriangle,
            limits: DistanceMapLimits {
                max_work: u64::MAX,
                ..Default::default()
            },
            ..Default::default()
        };
        let cpu = PreparedDistanceMesh::new(&mesh)
            .unwrap()
            .distance_map(request)
            .unwrap();
        let cpu_triangles = cpu.closest_triangles.clone().unwrap();
        let query = device.prepare_mesh_query(&mesh).unwrap();
        let mut batch = query
            .prepare_distance_map_with_triangles(cpu.grid, DistanceMapSign::EvenOdd)
            .unwrap();
        let (values, triangles) = pollster::block_on(
            batch
                .project_resident()
                .unwrap()
                .download_signed_distances_with_triangles(),
        )
        .unwrap();
        assert_eq!(values.len(), cpu.values.len());
        let mut different = 0;
        for (index, (&gpu, &expected)) in triangles.iter().zip(&cpu_triangles).enumerate() {
            if gpu == expected {
                continue;
            }
            // A different triangle must be a tie at the sample.
            different += 1;
            let [x, y, z] = cpu.grid.coordinates(index as u32).unwrap();
            let point = cpu
                .grid
                .point(x, y, z)
                .unwrap()
                .map(|v| f64::from(v as f32));
            let (a, b) = (
                triangle_distance(&mesh, gpu, point),
                triangle_distance(&mesh, expected, point),
            );
            assert!(
                (a - b).abs() <= 1.0e-5,
                "sample {index}: {gpu} at {a}, CPU {expected} at {b}"
            );
        }
        eprintln!(
            "{different} of {} closest triangles are tie choices",
            triangles.len()
        );
    }

    // Plain closest-point batches report triangles too.
    let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let query = device.prepare_mesh_query(&mesh).unwrap();
    let points: Vec<Vec3> = (0..500)
        .map(|i| {
            let t = i as f32 * 0.37;
            Vec3::new(t.sin() * 1.3, (t * 0.7).cos() * 1.1, (t * 1.3).sin() * 0.9)
        })
        .collect();
    let mut batch = query
        .prepare_closest_points_with_triangles(&points)
        .unwrap();
    let (projections, triangles) =
        pollster::block_on(batch.project_resident().unwrap().download_with_triangles()).unwrap();
    for ((projection, &triangle), point) in projections.iter().zip(&triangles).zip(&points) {
        let distance = triangle_distance(&mesh, triangle, point.to_array().map(f64::from));
        assert!((distance - f64::from(projection.distance())).abs() <= 1.0e-5);
    }
    // Batches without triangles refuse the triangle download.
    let mut plain = query.prepare_closest_points(&points).unwrap();
    assert!(
        pollster::block_on(plain.project_resident().unwrap().download_with_triangles()).is_err()
    );
}
