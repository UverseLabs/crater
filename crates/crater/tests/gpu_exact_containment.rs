#![cfg(feature = "gpu-core")]
//! Exact GPU containment: the EvenOdd signs of signed distances and the
//! EvenOdd / NonZero signs of distance maps must equal the exact CPU rule
//! (`MeshQuery::contains`, `MeshQuery::winding_number`) bit for bit, on
//! points exactly on faces, edges and vertices, rays through shared edges
//! and vertices, coplanar and duplicated faces, and far offsets. Run once
//! natively and once with `CRATER_GPU_LIMITS=webgpu-default`.

use crater::distance_map::{DistanceGrid, DistanceMapSign};
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::{FillRule, GpuPreparedClosestPointBatch, Mesh, MeshQuery, primitives};
use glam::Vec3;

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn unit_cube() -> Mesh {
    let v = |x: f32, y: f32, z: f32| [x, y, z];
    let vertices = vec![
        v(0.0, 0.0, 0.0),
        v(1.0, 0.0, 0.0),
        v(1.0, 1.0, 0.0),
        v(0.0, 1.0, 0.0),
        v(0.0, 0.0, 1.0),
        v(1.0, 0.0, 1.0),
        v(1.0, 1.0, 1.0),
        v(0.0, 1.0, 1.0),
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

fn octahedron() -> Mesh {
    let vertices = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let triangles = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

/// The octahedron with tiny vertex coordinates (subnormal and below 2^-103)
/// in place of some zeros: the GPU screen must defer, not flush them.
fn tiny_octahedron() -> Mesh {
    let subnormal = f32::from_bits(0x0000_1000);
    let vertices = vec![
        [1.0, subnormal, 0.0],
        [-1.0, 0.0, -1.0e-36],
        [1.0e-33, 1.0, 0.0],
        [0.0, -1.0, subnormal],
        [-subnormal, 0.0, 1.0],
        [0.0, 1.0e-36, -1.0],
    ];
    Mesh::new(vertices, octahedron().triangles().to_vec()).unwrap()
}

/// Two unit cubes sharing the face x = 1 (coplanar, oppositely wound
/// duplicates there), plus a duplicated top face of the first cube.
fn coplanar_soup() -> Mesh {
    let cube = unit_cube();
    let mut vertices = cube.vertices().to_vec();
    let mut triangles = cube.triangles().to_vec();
    let offset = vertices.len() as u32;
    vertices.extend(cube.vertices().iter().map(|p| [p[0] + 1.0, p[1], p[2]]));
    triangles.extend(cube.triangles().iter().map(|t| t.map(|v| v + offset)));
    triangles.push(cube.triangles()[2]);
    triangles.push(cube.triangles()[3]);
    Mesh::new(vertices, triangles).unwrap()
}

fn translated(mesh: &Mesh, offset: Vec3) -> Mesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| (Vec3::from(*p) + offset).to_array())
        .collect();
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

/// Adversarial queries: a lattice through the mesh's vertices, edge
/// midpoints and face centers (exactly on faces, edges and vertices, and on
/// rays through them), every vertex, edge midpoints, centroids and random
/// points, all shifted by `offset`.
fn adversarial_points(mesh: &Mesh, offset: Vec3) -> Vec<Vec3> {
    let bounds_min = mesh
        .vertices()
        .iter()
        .fold(Vec3::splat(f32::INFINITY), |m, p| m.min(Vec3::from(*p)));
    let bounds_max = mesh
        .vertices()
        .iter()
        .fold(Vec3::splat(f32::NEG_INFINITY), |m, p| m.max(Vec3::from(*p)));
    let extent = bounds_max - bounds_min;
    let mut points = Vec::new();
    for i in -2..=10 {
        for j in -2..=10 {
            for k in -2..=10 {
                let t = Vec3::new(i as f32, j as f32, k as f32) / 8.0;
                points.push(bounds_min - offset + extent * t + offset);
            }
        }
    }
    for p in mesh.vertices() {
        points.push(Vec3::from(*p));
    }
    for t in mesh.triangles() {
        let [a, b, c] = t.map(|v| Vec3::from(mesh.vertices()[v as usize]));
        points.push((a + b) * 0.5);
        points.push((a + b + c) / 3.0);
    }
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    for _ in 0..2000 {
        let t = Vec3::new(next(), next(), next()) * 1.4 - 0.2;
        points.push(bounds_min + extent * t);
    }
    points
}

fn meshes() -> Vec<(&'static str, Mesh)> {
    let sphere = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    vec![
        ("cube", unit_cube()),
        ("octahedron", octahedron()),
        ("coplanar-soup", coplanar_soup()),
        ("sphere", sphere.clone()),
        ("cube-offset-3e6", translated(&unit_cube(), Vec3::splat(3.0e6))),
        ("sphere-offset-1e4", translated(&sphere, Vec3::new(1.0e4, -2.5e3, 7.0e3))),
        ("octahedron-tiny", tiny_octahedron()),
        // A subnormal root bound (min corner 2^-140 per axis).
        ("cube-tiny-root", translated(&unit_cube(), Vec3::splat(f32::from_bits(0x0000_0200)))),
    ]
}

fn signs(values: &[f32]) -> Vec<bool> {
    values.iter().map(|v| v.is_sign_negative()).collect()
}

#[test]
fn gpu_even_odd_signs_equal_exact_cpu_containment() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    for (name, mesh) in meshes() {
        let points = adversarial_points(&mesh, Vec3::ZERO);
        let cpu_query = MeshQuery::new(&mesh);
        let expected: Vec<bool> = points
            .iter()
            .map(|&p| cpu_query.contains(p, FillRule::EvenOdd))
            .collect();
        let query = device.prepare_mesh_query(&mesh).unwrap();
        let mut batch = query
            .prepare_signed_distances(&points, FillRule::EvenOdd)
            .unwrap();
        // Packed distances (the record prefix maps with them).
        let distances = pollster::block_on(
            batch
                .project_resident()
                .unwrap()
                .download_signed_distances(),
        )
        .unwrap();
        let uncertain = batch.uncertain_count();
        assert_eq!(signs(&distances), expected, "{name}: packed distances");
        // Full rows after an explicit wait (fixed in place on the GPU).
        let mut resident = batch.project_resident().unwrap();
        pollster::block_on(resident.wait_retain()).unwrap();
        let rows = pollster::block_on(resident.download()).unwrap();
        let row_signs: Vec<bool> = rows
            .iter()
            .map(|row| row.distance_squared.is_sign_negative())
            .collect();
        assert_eq!(row_signs, expected, "{name}: rows");
        assert_eq!(batch.uncertain_count(), uncertain, "{name}: deterministic screen");
        // Groups (eight-lane kernel plus the parity pass below 2^17
        // triangles) resolve before their readback.
        let mut group = GpuPreparedClosestPointBatch::project_resident_group([&mut batch]).unwrap();
        pollster::block_on(group.wait_retain()).unwrap();
        let outputs = pollster::block_on(group.download_all()).unwrap();
        let group_signs: Vec<bool> = outputs[0]
            .iter()
            .map(|row| row.distance_squared.is_sign_negative())
            .collect();
        assert_eq!(group_signs, expected, "{name}: group");
        eprintln!(
            "{name}: {} points, {uncertain} decided on the host ({:.2}%)",
            points.len(),
            100.0 * f64::from(uncertain) / points.len() as f64
        );
    }
}

#[test]
fn gpu_distance_map_signs_equal_exact_cpu_rules() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // A sphere with a same-orientation sphere inside (winding 2 there).
    let outer = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let inner = primitives::deformed_sphere(0.5, 32, 16).unwrap();
    let base = outer.vertex_count() as u32;
    let mut vertices = outer.vertices().to_vec();
    vertices.extend_from_slice(inner.vertices());
    let mut triangles = outer.triangles().to_vec();
    triangles.extend(inner.triangles().iter().map(|t| t.map(|v| v + base)));
    let nested = Mesh::new(vertices, triangles).unwrap();
    for (name, mesh) in [("nested", nested), ("coplanar-soup", coplanar_soup())] {
        // Grid points on the lattice of the cube faces and through vertices.
        let grid = DistanceGrid {
            origin: [-1.25; 3],
            step: [0.125; 3],
            dimensions: [29; 3],
        };
        let cpu_query = MeshQuery::new(&mesh);
        let [nx, ny, nz] = grid.dimensions;
        let mut points = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let [px, py, pz] = grid.point(x, y, z).unwrap();
                    points.push(Vec3::new(px as f32, py as f32, pz as f32));
                }
            }
        }
        let query = device.prepare_mesh_query(&mesh).unwrap();
        for sign in [DistanceMapSign::NonZero, DistanceMapSign::EvenOdd] {
            let expected: Vec<bool> = points
                .iter()
                .map(|&p| match sign {
                    DistanceMapSign::NonZero => cpu_query.winding_number(p) != 0,
                    _ => cpu_query.contains(p, FillRule::EvenOdd),
                })
                .collect();
            let mut batch = query.prepare_distance_map(grid, sign).unwrap();
            let gpu = pollster::block_on(
                batch
                    .project_resident()
                    .unwrap()
                    .download_signed_distances(),
            )
            .unwrap();
            // NonZero maps keep a zero distance +0 (the CPU map's rule).
            let expected: Vec<bool> = expected
                .iter()
                .zip(&gpu)
                .map(|(&inside, &value)| inside && (sign == DistanceMapSign::EvenOdd || value != 0.0))
                .collect();
            assert_eq!(signs(&gpu), expected, "{name} {sign:?}");
            eprintln!(
                "{name} {sign:?}: {} samples, {} decided on the host",
                points.len(),
                batch.uncertain_count()
            );
        }
    }
}

#[test]
fn gpu_containment_of_subnormal_range_queries_is_decided_on_the_host() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = octahedron();
    let tiny = f32::from_bits(1); // the smallest subnormal
    let points = [
        Vec3::new(tiny, 0.0, 0.0),
        Vec3::new(-tiny, tiny, -tiny),
        Vec3::new(1.0e-35, -1.0e-35, 0.0),
        Vec3::new(0.0, 2.0, 1.0e-38),
    ];
    let cpu_query = MeshQuery::new(&mesh);
    let expected: Vec<bool> = points
        .iter()
        .map(|&p| cpu_query.contains(p, FillRule::EvenOdd))
        .collect();
    let mut batch = device
        .prepare_mesh_query(&mesh)
        .unwrap()
        .prepare_signed_distances(&points, FillRule::EvenOdd)
        .unwrap();
    let gpu = pollster::block_on(
        batch
            .project_resident()
            .unwrap()
            .download_signed_distances(),
    )
    .unwrap();
    assert_eq!(signs(&gpu), expected);
    assert_eq!(batch.uncertain_count(), points.len() as u32);
}

#[test]
fn refitted_queries_decide_uncertain_points_on_the_new_positions() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = unit_cube();
    let mut refittable = device.prepare_refittable_mesh_query(&mesh).unwrap();
    for shift in [0.0_f32, 0.5, -0.25] {
        let moved: Vec<[f32; 3]> = mesh
            .vertices()
            .iter()
            .map(|p| [p[0] + shift, p[1], p[2]])
            .collect();
        refittable.update_positions(&moved).unwrap();
        let moved_mesh = Mesh::new(moved, mesh.triangles().to_vec()).unwrap();
        let points = adversarial_points(&moved_mesh, Vec3::ZERO);
        let cpu_query = MeshQuery::new(&moved_mesh);
        let expected: Vec<bool> = points
            .iter()
            .map(|&p| cpu_query.contains(p, FillRule::EvenOdd))
            .collect();
        let mut batch = refittable
            .query()
            .prepare_signed_distances(&points, FillRule::EvenOdd)
            .unwrap();
        let gpu = pollster::block_on(
            batch
                .project_resident()
                .unwrap()
                .download_signed_distances(),
        )
        .unwrap();
        assert_eq!(signs(&gpu), expected, "shift {shift}");
        assert!(batch.uncertain_count() > 0);
    }
}
