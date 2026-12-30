#![cfg(feature = "gpu-core")]
//! The GPU plane split must equal `split_mesh_by_plane` exactly: both side
//! meshes (vertex order, attributes, materials), provenance, the contour and
//! errors (run also with `CRATER_GPU_LIMITS=webgpu-default`).

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_split::{GpuResidentPlaneSplit, GpuSplitError};
use crater::{
    Mesh, MeshAttributes, PlaneSplit, PlaneSplitOptions, SliceError, SliceOptions, SlicePlane,
    primitives, split_mesh_by_plane,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn assert_same(
    gpu: Result<PlaneSplit, GpuSplitError>,
    cpu: Result<PlaneSplit, SliceError>,
    context: &str,
) {
    match (gpu, cpu) {
        (Ok(gpu), Ok(cpu)) => {
            assert_eq!(gpu.negative.mesh, cpu.negative.mesh, "{context}: negative mesh");
            assert_eq!(
                gpu.negative.triangle_provenance, cpu.negative.triangle_provenance,
                "{context}: negative provenance"
            );
            assert_eq!(gpu.positive.mesh, cpu.positive.mesh, "{context}: positive mesh");
            assert_eq!(
                gpu.positive.triangle_provenance, cpu.positive.triangle_provenance,
                "{context}: positive provenance"
            );
            assert_eq!(gpu.contour, cpu.contour, "{context}: contour");
            assert_eq!(gpu.capped, cpu.capped, "{context}: capped");
        }
        (Err(GpuSplitError::Slice(gpu)), Err(cpu)) => {
            assert_eq!(gpu.to_string(), cpu.to_string(), "{context}: error");
        }
        (gpu, cpu) => panic!(
            "{context}: gpu {:?} vs cpu {:?}",
            gpu.map(|_| ()),
            cpu.map(|_| ())
        ),
    }
}

/// A grid of unit cells in z = 0..=2 and a flat sheet: planes through
/// vertex layers hit coplanar facets, on-contour edges and tangents.
fn stacked_grid() -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let n = 6u32;
    for layer in 0..3 {
        let base = vertices.len() as u32;
        for y in 0..=n {
            for x in 0..=n {
                let lift = if layer == 1 { (x as f32 - 3.0).abs() * 0.25 } else { 0.0 };
                vertices.push([x as f32 * 0.5, y as f32 * 0.5, layer as f32 + lift]);
            }
        }
        for y in 0..n {
            for x in 0..n {
                let a = base + y * (n + 1) + x;
                let b = a + 1;
                let c = a + n + 1;
                let d = c + 1;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Open, non-manifold, flipped, collapsed and sliver pieces next to a closed
/// box, plus an unreferenced vertex.
fn soup() -> Mesh {
    let cube = primitives::cube(1.0).unwrap();
    let base = cube.vertex_count() as u32;
    let mut vertices = cube.vertices().to_vec();
    vertices.extend([
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [3.0, 0.0, 1.0],
        [4.0, 1.0, 0.5],
        // Collinear and nearly collinear corners.
        [5.0, 0.0, -1.0],
        [5.0, 0.0, 1.0],
        [5.0, 0.0, 3.0],
        [5.0, 1.0e-7, 2.0],
        [9.0, 9.0, 9.0],
    ]);
    let mut triangles = cube.triangles().to_vec();
    triangles.extend([
        [base, base + 1, base + 2],
        [base + 1, base, base + 3],
        [base, base + 1, base + 4],
        [base + 2, base + 1, base + 4],
        [base, base, base + 2],
        [base + 5, base + 6, base + 7],
        [base + 6, base + 7, base + 8],
        [base + 7, base + 8, base + 5],
    ]);
    Mesh::new(vertices, triangles).unwrap()
}

/// A deformed sphere with every vertex channel and per-triangle materials.
fn attributed() -> Mesh {
    let mesh = primitives::deformed_sphere(1.5, 48, 36).unwrap();
    let count = mesh.vertex_count();
    let attributes = MeshAttributes {
        normals: Some(
            mesh.vertices()
                .iter()
                .map(|p| [p[0] * 3.0, p[1] - 0.25, p[2] + 0.5])
                .collect(),
        ),
        tangents: Some(
            (0..count)
                .map(|i| [1.0, i as f32 * 0.01, -0.5, if i % 3 == 0 { -1.0 } else { 1.0 }])
                .collect(),
        ),
        tex_coords_0: Some((0..count).map(|i| [i as f32 * 0.001, 1.0 - i as f32 * 0.002]).collect()),
        colors_0: Some((0..count).map(|i| [0.1, (i % 7) as f32 / 7.0, 0.3, 1.0]).collect()),
    };
    let materials = (0..mesh.triangle_count() as u32).map(|t| t % 5).collect();
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        attributes,
        Some(materials),
    )
    .unwrap()
}

/// A flat 120 x 120 grid: a plane through it makes every triangle active,
/// far beyond the first readback's active prefix.
fn flat_grid() -> Mesh {
    let n = 120u32;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for y in 0..=n {
        for x in 0..=n {
            vertices.push([x as f32 * 0.1, y as f32 * 0.1, 0.0]);
        }
    }
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            triangles.push([a, a + 1, a + n + 2]);
            triangles.push([a, a + n + 2, a + n + 1]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn planes_for(mesh: &Mesh) -> Vec<SlicePlane> {
    let mut planes = vec![
        SlicePlane::from_point_normal([0.0, 0.0, 0.125], [0.0, 0.0, 1.0]).unwrap(),
        SlicePlane::from_point_normal([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).unwrap(),
        SlicePlane::from_point_normal([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]).unwrap(),
        SlicePlane::from_point_normal([0.1, -0.2, 0.3], [0.3, -0.7, 0.2]).unwrap(),
        SlicePlane::from_point_normal([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]).unwrap(),
        SlicePlane::from_equation([0.0, 2.0, 0.0], -1.0).unwrap(),
        SlicePlane::from_point_normal([0.0, 0.0, 1e6], [0.0, 0.0, 1.0]).unwrap(),
        SlicePlane::from_point_normal([0.0, 0.0, -1e6], [0.0, 0.0, 1.0]).unwrap(),
    ];
    // Planes through actual vertices (axis-aligned and oblique).
    for &index in &[0usize, mesh.vertex_count() / 3, mesh.vertex_count() - 1] {
        let p = mesh.vertices()[index].map(f64::from);
        planes.push(SlicePlane::from_point_normal(p, [0.0, 0.0, 1.0]).unwrap());
        planes.push(SlicePlane::from_point_normal(p, [0.0, 1.0, 0.0]).unwrap());
        planes.push(SlicePlane::from_point_normal(p, [0.2, 0.9, -0.4]).unwrap());
    }
    planes
}

fn option_sets() -> Vec<PlaneSplitOptions> {
    let coplanar = SliceOptions {
        tolerance: 0.0,
        include_coplanar_interior_edges: true,
    };
    let band = SliceOptions {
        tolerance: 1e-3,
        include_coplanar_interior_edges: false,
    };
    vec![
        PlaneSplitOptions::default(),
        PlaneSplitOptions {
            slice: coplanar,
            ..Default::default()
        },
        PlaneSplitOptions {
            slice: band,
            ..Default::default()
        },
        PlaneSplitOptions {
            cap: true,
            ..Default::default()
        },
        PlaneSplitOptions {
            cap: true,
            cap_material: Some(7),
            ..Default::default()
        },
        PlaneSplitOptions {
            slice: band,
            cap: true,
            cap_material: None,
        },
        PlaneSplitOptions {
            cap_material: Some(3),
            ..Default::default()
        },
    ]
}

fn check(device: &GpuMeshDevice, name: &str, mesh: &Mesh) {
    let asset = device.prepare_mesh(mesh).unwrap();
    let mut splitter = device.prepare_plane_splitter(&asset).unwrap();
    for (plane_index, plane) in planes_for(mesh).into_iter().enumerate() {
        for options in option_sets() {
            let cpu = split_mesh_by_plane(mesh, plane, options);
            let mut resident = splitter.split_resident(&asset, plane, options).unwrap();
            let counts = pollster::block_on(resident.wait_retain()).unwrap();
            assert_eq!(
                (counts.active_triangles + counts.negative_triangles + counts.positive_triangles)
                    as usize,
                mesh.triangle_count()
            );
            let gpu = pollster::block_on(resident.download());
            assert_same(gpu, cpu, &format!("{name} plane {plane_index} {options:?}"));
        }
    }
}

#[test]
fn gpu_plane_split_matches_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let far = primitives::deformed_sphere(1.0, 64, 48)
        .unwrap()
        .transformed(glam::Mat4::from_translation(glam::Vec3::new(
            12_345.0, -6_789.0, 4_321.0,
        )))
        .unwrap();
    let cases = [
        ("deformed", primitives::deformed_sphere(1.0, 300, 230).unwrap()),
        ("cube", primitives::cube(2.0).unwrap()),
        ("sphere", primitives::uv_sphere(1.0, 40, 30).unwrap()),
        ("grid", stacked_grid()),
        ("soup", soup()),
        ("far", far),
        ("attributed", attributed()),
        ("flat", flat_grid()),
    ];
    for (name, mesh) in &cases {
        check(&device, name, mesh);
    }
}

#[test]
fn gpu_plane_split_matches_cpu_near_vertices() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Planes through (or within a few ulps of) vertices with arbitrary
    // normals: the f32 filter must leave every such vertex to the CPU.
    let mesh = primitives::deformed_sphere(3.0, 120, 90).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut splitter = device.prepare_plane_splitter(&asset).unwrap();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let nudges = [0.0, 1e-15, -1e-15, 1e-9, -1e-9, 3e-7, -3e-7, 1e-6];
    for case in 0..160 {
        let vertex = (next() * mesh.vertex_count() as f64) as usize % mesh.vertex_count();
        let normal = [next() - 0.5, next() - 0.5, next() - 0.5];
        let point = mesh.vertices()[vertex].map(f64::from);
        let plane = SlicePlane::from_point_normal(point, normal).unwrap();
        let plane = SlicePlane::from_equation(
            plane.normal(),
            plane.offset() + nudges[case % nudges.len()],
        )
        .unwrap();
        let options = PlaneSplitOptions {
            slice: SliceOptions {
                tolerance: if case % 5 == 0 { 1e-7 } else { 0.0 },
                include_coplanar_interior_edges: false,
            },
            cap: case % 3 == 0,
            cap_material: None,
        };
        let cpu = split_mesh_by_plane(&mesh, plane, options);
        let gpu =
            pollster::block_on(splitter.split_resident(&asset, plane, options).unwrap().download());
        assert_same(gpu, cpu, &format!("case {case}"));
    }
}

#[test]
fn gpu_plane_split_reuse_updates_and_errors() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 400, 300).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let mut splitter = device.prepare_plane_splitter(&asset).unwrap();
    for z in [0.125, 0.0, -0.5, 0.9, 0.125] {
        let plane = SlicePlane::from_point_normal([0.0, 0.0, z], [0.0, 0.0, 1.0]).unwrap();
        let options = PlaneSplitOptions::default();
        let mut resident = splitter.split_resident(&asset, plane, options).unwrap();
        let counts = pollster::block_on(resident.wait_retain()).unwrap();
        // The certified filter leaves only a thin band of triangles active.
        assert!(
            counts.active_triangles as usize * 50 < mesh.triangle_count(),
            "{counts:?}"
        );
        let gpu = pollster::block_on(resident.download());
        assert_same(gpu, split_mesh_by_plane(&mesh, plane, options), &format!("z {z}"));
    }
    // A tolerance band wide enough to make most triangles active.
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).unwrap();
    let wide = PlaneSplitOptions {
        slice: SliceOptions {
            tolerance: 0.6,
            include_coplanar_interior_edges: false,
        },
        ..Default::default()
    };
    let gpu = pollster::block_on(splitter.split_resident(&asset, plane, wide).unwrap().download());
    assert_same(gpu, split_mesh_by_plane(&mesh, plane, wide), "wide band");

    // Moving positions is picked up by the prepared splitter.
    let moved: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|p| [p[0], p[1], p[2] * 0.5 + 0.1])
        .collect();
    asset.update_positions(0, &moved).unwrap();
    let moved_mesh = Mesh::new(moved, mesh.triangles().to_vec()).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.2], [0.1, 0.0, 1.0]).unwrap();
    let options = PlaneSplitOptions {
        cap: true,
        ..Default::default()
    };
    let gpu = pollster::block_on(splitter.split_resident(&asset, plane, options).unwrap().download());
    assert_same(gpu, split_mesh_by_plane(&moved_mesh, plane, options), "moved");

    // A different asset is rejected; invalid options keep the CPU error.
    let other = device.prepare_mesh(&mesh).unwrap();
    assert!(matches!(
        splitter.split_resident(&other, plane, options),
        Err(GpuSplitError::ForeignAsset)
    ));
    let invalid = PlaneSplitOptions {
        slice: SliceOptions {
            tolerance: -1.0,
            include_coplanar_interior_edges: false,
        },
        ..Default::default()
    };
    assert!(matches!(
        splitter.split_resident(&asset, plane, invalid),
        Err(GpuSplitError::Slice(_))
    ));
}

#[test]
fn gpu_plane_split_uncertifiable_inputs_fall_back_to_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::cube(2.0)
        .unwrap()
        .transformed(glam::Mat4::from_scale(glam::Vec3::splat(4.0e20)))
        .unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut splitter = device.prepare_plane_splitter(&asset).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 1.0e19], [0.0, 0.3, 1.0]).unwrap();
    for options in option_sets() {
        let resident = splitter.split_resident(&asset, plane, options).unwrap();
        assert!(resident.is_cpu_only());
        let gpu = pollster::block_on(resident.download());
        assert_same(gpu, split_mesh_by_plane(&mesh, plane, options), "large coordinates");
    }
    // A plane offset so large that vertex distances could overflow.
    let mesh = primitives::cube(2.0).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut splitter = device.prepare_plane_splitter(&asset).unwrap();
    let plane = SlicePlane::from_equation([0.0, 0.0, 1.0], 1.0e305).unwrap();
    let resident = splitter
        .split_resident(&asset, plane, PlaneSplitOptions::default())
        .unwrap();
    assert!(resident.is_cpu_only());
    let gpu = pollster::block_on(resident.download());
    assert_same(
        gpu,
        split_mesh_by_plane(&mesh, plane, PlaneSplitOptions::default()),
        "large offset",
    );
}

#[test]
fn gpu_plane_split_download_all_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        primitives::deformed_sphere(1.0, 200, 150).unwrap(),
        stacked_grid(),
        attributed(),
        flat_grid(),
    ];
    let assets: Vec<_> = meshes.iter().map(|mesh| device.prepare_mesh(mesh).unwrap()).collect();
    let mut splitters: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_plane_splitter(asset).unwrap())
        .collect();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 1.0], [0.1, 0.0, 1.0]).unwrap();
    for options in option_sets() {
        let splits: Vec<_> = splitters
            .iter_mut()
            .zip(&assets)
            .map(|(splitter, asset)| splitter.split_resident(asset, plane, options).unwrap())
            .collect();
        match pollster::block_on(GpuResidentPlaneSplit::download_all(splits)) {
            Ok(results) => {
                for (index, (mesh, result)) in meshes.iter().zip(results).enumerate() {
                    assert_same(
                        Ok(result),
                        split_mesh_by_plane(mesh, plane, options),
                        &format!("member {index} {options:?}"),
                    );
                }
            }
            Err(error) => {
                // download_all reports one of the member errors.
                let errors: Vec<String> = meshes
                    .iter()
                    .filter_map(|mesh| split_mesh_by_plane(mesh, plane, options).err())
                    .map(|error| error.to_string())
                    .collect();
                let GpuSplitError::Slice(error) = error else {
                    panic!("{options:?}: {error}");
                };
                assert!(errors.contains(&error.to_string()), "{options:?}: {error}");
            }
        }
    }
}
