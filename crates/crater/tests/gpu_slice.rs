#![cfg(feature = "gpu-core")]
//! The GPU plane slice must equal `slice_plane` exactly (run also with
//! `CRATER_GPU_LIMITS=webgpu-default`).

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_slice::{GpuResidentPlaneSlice, GpuSliceError};
use crater::{Mesh, SliceOptions, SlicePlane, SliceResult, primitives, slice_plane};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => {
            eprintln!("Slice adapter={} backend={:?} limits={:?}",
                device.adapter_name(), device.adapter_backend(),
                std::env::var("CRATER_GPU_LIMITS").ok());
            Some(device)
        }
        Err(GpuMeshAssetError::AdapterUnavailable) => {
            assert!(std::env::var_os("W13_SLICE_REQUIRE_GPU").is_none(),
                "the required GPU gate must not skip an unavailable adapter");
            None
        },
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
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

/// Open, non-manifold, flipped and collapsed pieces next to a closed box.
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
    ]);
    let mut triangles = cube.triangles().to_vec();
    triangles.extend([
        [base, base + 1, base + 2],
        [base + 1, base, base + 3],
        [base, base + 1, base + 4],
        [base + 2, base + 1, base + 4],
        [base, base, base + 2],
    ]);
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

fn check(device: &GpuMeshDevice, name: &str, mesh: &Mesh) {
    let asset = device.prepare_mesh(mesh).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    let option_sets = [
        SliceOptions::default(),
        SliceOptions {
            tolerance: 0.0,
            include_coplanar_interior_edges: true,
        },
        SliceOptions {
            tolerance: 1e-3,
            include_coplanar_interior_edges: false,
        },
    ];
    for (plane_index, plane) in planes_for(mesh).into_iter().enumerate() {
        for options in option_sets {
            let cpu = slice_plane(mesh, plane, options).unwrap();
            let mut resident = slicer.slice_resident(&asset, plane, options).unwrap();
            let counts = pollster::block_on(resident.wait_retain()).unwrap();
            assert_eq!(
                (counts.active_triangles + counts.negative_triangles + counts.positive_triangles)
                    as usize,
                mesh.triangle_count()
            );
            assert!(counts.negative_triangles as usize <= cpu.diagnostics.negative_triangles);
            assert!(counts.positive_triangles as usize <= cpu.diagnostics.positive_triangles);
            let gpu = pollster::block_on(resident.download()).unwrap();
            assert_eq!(gpu, cpu, "{name} plane {plane_index} {options:?}");
            // The GPU contour topology for any active count (a fresh slicer,
            // so an earlier fallback's cooldown does not skip it).
            let mut forced = device.prepare_plane_slicer(&asset).unwrap();
            forced.set_topology_min_active(0);
            let gpu = pollster::block_on(
                forced.slice_resident(&asset, plane, options).unwrap().download(),
            )
            .unwrap();
            assert_eq!(gpu, cpu, "{name} plane {plane_index} {options:?} topology");
        }
    }
}

#[test]
fn gpu_plane_slice_matches_cpu_exactly() {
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
        ("grid", stacked_grid()),
        ("soup", soup()),
        ("far", far),
    ];
    for (name, mesh) in &cases {
        check(&device, name, mesh);
    }
}

#[test]
fn gpu_plane_slice_active_list_and_reuse() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 400, 300).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    // Many active triangles (a plane along a near-flat band) exceed the
    // initial readback prefix; the next call reuses the grown prefix.
    for z in [0.125, 0.0, -0.5, 0.9, 0.125] {
        let plane = SlicePlane::from_point_normal([0.0, 0.0, z], [0.0, 0.0, 1.0]).unwrap();
        let cpu = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();
        let active = pollster::block_on(
            slicer
                .slice_resident(&asset, plane, SliceOptions::default())
                .unwrap()
                .download_active_triangles(),
        )
        .unwrap();
        assert!(active.windows(2).all(|pair| pair[0] < pair[1]));
        // The certified filter leaves only a thin band of triangles active.
        assert!(
            active.len() * 50 < mesh.triangle_count(),
            "{} active of {}",
            active.len(),
            mesh.triangle_count()
        );
        let gpu = pollster::block_on(
            slicer
                .slice_resident(&asset, plane, SliceOptions::default())
                .unwrap()
                .download(),
        )
        .unwrap();
        assert_eq!(gpu, cpu);
        // Every triangle that has a segment or tangent is active.
        for segment in &gpu.segments {
            for triangle in &segment.source_triangles {
                assert!(active.binary_search(triangle).is_ok());
            }
        }
    }
    // A tolerance band wide enough to make most triangles active.
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).unwrap();
    let wide = SliceOptions {
        tolerance: 0.6,
        include_coplanar_interior_edges: false,
    };
    let cpu = slice_plane(&mesh, plane, wide).unwrap();
    let gpu = pollster::block_on(slicer.slice_resident(&asset, plane, wide).unwrap().download())
        .unwrap();
    assert_eq!(gpu, cpu);

    // Moving positions is picked up by the prepared slicer.
    let moved: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|p| [p[0], p[1], p[2] * 0.5 + 0.1])
        .collect();
    asset.update_positions(0, &moved).unwrap();
    let moved_mesh = Mesh::new(moved, mesh.triangles().to_vec()).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 0.2], [0.1, 0.0, 1.0]).unwrap();
    let cpu = slice_plane(&moved_mesh, plane, SliceOptions::default()).unwrap();
    let gpu = pollster::block_on(
        slicer
            .slice_resident(&asset, plane, SliceOptions::default())
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_eq!(gpu, cpu);

    // A different asset is rejected.
    let other = device.prepare_mesh(&mesh).unwrap();
    assert!(matches!(
        slicer.slice_resident(&other, plane, SliceOptions::default()),
        Err(GpuSliceError::ForeignAsset)
    ));
    // Invalid options keep the CPU error.
    let invalid = SliceOptions {
        tolerance: -1.0,
        include_coplanar_interior_edges: false,
    };
    assert!(matches!(
        slicer.slice_resident(&asset, plane, invalid),
        Err(GpuSliceError::Slice(_))
    ));
}

#[test]
fn gpu_plane_slice_matches_cpu_near_vertices() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Planes through (or within a few f64/f32 ulps of) vertices with
    // arbitrary normals: the f32 filter must leave every such vertex to the
    // CPU's f64 classification.
    let mesh = primitives::deformed_sphere(3.0, 120, 90).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let nudges = [0.0, 1e-15, -1e-15, 1e-9, -1e-9, 3e-7, -3e-7, 1e-6];
    for case in 0..240 {
        let vertex = (next() * mesh.vertex_count() as f64) as usize % mesh.vertex_count();
        let normal = [next() - 0.5, next() - 0.5, next() - 0.5];
        let point = mesh.vertices()[vertex].map(f64::from);
        let plane = SlicePlane::from_point_normal(point, normal).unwrap();
        let plane = SlicePlane::from_equation(
            plane.normal(),
            plane.offset() + nudges[case % nudges.len()],
        )
        .unwrap();
        let options = SliceOptions {
            tolerance: if case % 5 == 0 { 1e-7 } else { 0.0 },
            include_coplanar_interior_edges: false,
        };
        let cpu = slice_plane(&mesh, plane, options).unwrap();
        let gpu = pollster::block_on(slicer.slice_resident(&asset, plane, options).unwrap().download())
            .unwrap();
        assert_eq!(gpu, cpu, "case {case}");
    }
}

#[test]
fn gpu_plane_slice_uncertifiable_coordinates_fall_back_to_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::cube(2.0)
        .unwrap()
        .transformed(glam::Mat4::from_scale(glam::Vec3::splat(4.0e37)))
        .unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 1.0e36], [0.0, 0.3, 1.0]).unwrap();
    let cpu = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();
    let resident = slicer
        .slice_resident(&asset, plane, SliceOptions::default())
        .unwrap();
    assert!(resident.is_cpu_only());
    let gpu = pollster::block_on(resident.download()).unwrap();
    assert_eq!(gpu, cpu);
}

#[test]
fn gpu_plane_slice_download_all_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        primitives::deformed_sphere(1.0, 200, 150).unwrap(),
        stacked_grid(),
        primitives::deformed_sphere(2.0, 90, 70).unwrap(),
    ];
    let assets: Vec<_> = meshes.iter().map(|mesh| device.prepare_mesh(mesh).unwrap()).collect();
    let mut slicers: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_plane_slicer(asset).unwrap())
        .collect();
    let plane = SlicePlane::from_point_normal([0.0, 0.0, 1.0], [0.1, 0.0, 1.0]).unwrap();
    let options = SliceOptions::default();
    let slices: Vec<_> = slicers
        .iter_mut()
        .zip(&assets)
        .map(|(slicer, asset)| slicer.slice_resident(asset, plane, options).unwrap())
        .collect();
    let results = pollster::block_on(GpuResidentPlaneSlice::download_all(slices)).unwrap();
    for (mesh, result) in meshes.iter().zip(results) {
        assert_eq!(result, slice_plane(mesh, plane, options).unwrap());
    }
}

/// `fins` triangles sharing the vertical edge (0, 1), each with its own
/// third vertex, plus a duplicated and a flipped copy of the first fin.
fn fins(fins: u32) -> Mesh {
    let mut vertices = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    let mut triangles = Vec::new();
    for fin in 0..fins {
        let angle = fin as f32 * std::f32::consts::TAU / fins as f32;
        vertices.push([angle.cos(), angle.sin(), 0.3 * (fin % 3) as f32 - 0.2]);
        triangles.push([0, 1, fin + 2]);
    }
    triangles.push([0, 1, 2]);
    triangles.push([1, 0, 2]);
    Mesh::new(vertices, triangles).unwrap()
}

/// A wavy height field: a plane at z = 0 crosses it along many curves.
fn waves(n: u32) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for y in 0..=n {
        for x in 0..=n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            let z = (u * 37.0).sin() * (v * 23.0).cos() * 0.5 + 0.01;
            vertices.push([u, v, z]);
        }
    }
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            let (b, c) = (a + 1, a + n + 1);
            if (x + y) % 2 == 0 {
                triangles.push([a, b, c + 1]);
                triangles.push([a, c + 1, c]);
            } else {
                triangles.push([a, b, c]);
                triangles.push([c, b, c + 1]);
            }
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn gpu_plane_slice_topology_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let options = SliceOptions::default();
    // Shared edges with 3..=66 incident fins (beyond 64 the GPU falls back),
    // duplicated and flipped triangles.
    for count in [3, 10, 40, 64, 70] {
        let mesh = fins(count);
        let asset = device.prepare_mesh(&mesh).unwrap();
        for z in [0.0, 0.05, -0.1] {
            let plane = SlicePlane::from_point_normal([0.0, 0.0, z], [0.01, 0.02, 1.0]).unwrap();
            let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
            slicer.set_topology_min_active(0);
            let gpu = pollster::block_on(slicer.slice_resident(&asset, plane, options).unwrap().download())
                .unwrap();
            assert_eq!(gpu, slice_plane(&mesh, plane, options).unwrap(), "{count} fins z {z}");
        }
    }
    // Active counts that grow past the topology capacity and readback
    // prefix and shrink again, on one slicer with the default threshold.
    let mesh = waves(400);
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    for (z, tilt) in [
        (0.45, 0.0),
        (0.0, 0.0),
        (0.2, 0.01),
        (0.49, 0.0),
        (-0.3, 0.3),
        (0.0, 0.0),
        (0.0, 0.0),
    ] {
        let plane = SlicePlane::from_point_normal([0.5, 0.5, z], [tilt, 0.0, 1.0]).unwrap();
        let cpu = slice_plane(&mesh, plane, options).unwrap();
        let gpu = pollster::block_on(slicer.slice_resident(&asset, plane, options).unwrap().download())
            .unwrap();
        assert_eq!(gpu, cpu, "waves z {z} tilt {tilt}");
    }
}

#[test]
fn gpu_plane_slice_extreme_coordinates_match_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Certified-path magnitudes just below the 1e37 cut-off, tiny and
    // f32-subnormal coordinates; planes with -0.0 components and extreme
    // tolerances. Both the CPU-classified and the GPU topology finishes.
    let base = primitives::deformed_sphere(1.0, 48, 36).unwrap();
    for scale in [7.0e36_f32, 1.0e-30, 1.0e-39] {
        let mesh = base
            .transformed(glam::Mat4::from_scale(glam::Vec3::splat(scale)))
            .unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let extent = f64::from(scale);
        let planes = [
            SlicePlane::from_point_normal([0.0, 0.0, 0.125 * extent], [0.0, 0.0, 1.0]).unwrap(),
            SlicePlane::from_point_normal([0.0, 0.0, -0.0], [-0.0, -0.0, -1.0]).unwrap(),
            SlicePlane::from_equation([-0.0, 0.0, -2.0], -0.0).unwrap(),
            SlicePlane::from_point_normal([0.1 * extent, 0.0, 0.0], [0.3, -0.7, 0.2]).unwrap(),
        ];
        for plane in planes {
            for tolerance in [0.0, -0.0, f64::MIN_POSITIVE, 1e-7 * extent, 1e300] {
                let options = SliceOptions {
                    tolerance,
                    include_coplanar_interior_edges: false,
                };
                let cpu = slice_plane(&mesh, plane, options).unwrap();
                for threshold in [usize::MAX, 0] {
                    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
                    slicer.set_topology_min_active(threshold);
                    let gpu = pollster::block_on(
                        slicer.slice_resident(&asset, plane, options).unwrap().download(),
                    )
                    .unwrap();
                    assert_eq!(gpu, cpu, "scale {scale} {plane:?} tolerance {tolerance}");
                }
            }
        }
    }
}

/// Block culling (boxes of 256-vertex and 1024-triangle blocks) must not
/// change any result: meridian-ordered sphere blocks cull for planes
/// across the strips, planes through vertices hit the box margins, far
/// unreferenced vertices are clamped away, and moved positions rebuild the
/// boxes on the second slice of a generation.
#[test]
fn gpu_plane_slice_block_cull_matches_cpu() {
    let Some(device) = device() else {
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let mut vertices = sphere.vertices().to_vec();
    // Unreferenced vertices far outside the referenced magnitude.
    vertices.push([1.0e30, -1.0e30, 3.0e29]);
    vertices.push([-2.0e30, 0.5, 1.0e30]);
    let far = Mesh::new(vertices, sphere.triangles().to_vec()).unwrap();
    for mesh in [&sphere, &far] {
        let v = mesh.vertices();
        let mut planes = vec![
            SlicePlane::from_point_normal([0.0, 0.0, 0.125], [0.0, 0.0, 1.0]).unwrap(),
            SlicePlane::from_point_normal([0.3, 0.0, 0.0], [1.0, 0.0, 0.0]).unwrap(),
            SlicePlane::from_point_normal([-0.6, 0.0, 0.0], [-1.0, 0.0, 0.0]).unwrap(),
            SlicePlane::from_point_normal([0.0, -0.7, 0.0], [0.0, -1.0, 0.0]).unwrap(),
            SlicePlane::from_point_normal([0.1, 0.2, -0.3], [-0.3, 0.8, -0.5]).unwrap(),
            SlicePlane::from_point_normal([0.0, 0.0, 0.0], [1.0, -1.0e-30, 0.0]).unwrap(),
            SlicePlane::from_point_normal([0.0, 0.0, 5.0], [0.0, 0.0, 1.0]).unwrap(),
        ];
        for &index in &[0usize, 17, 1000, 3001, 5000] {
            let p = v[index];
            let point = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
            planes.push(SlicePlane::from_point_normal(point, [1.0, 0.0, 0.0]).unwrap());
            planes.push(SlicePlane::from_point_normal(point, [0.2, -0.9, 0.4]).unwrap());
        }
        for topology in [0, usize::MAX] {
            let asset = device.prepare_mesh(mesh).unwrap();
            let mut culled = device.prepare_plane_slicer(&asset).unwrap();
            let mut full = device.prepare_plane_slicer(&asset).unwrap();
            culled.set_topology_min_active(topology);
            full.set_topology_min_active(topology);
            full.set_block_cull(false);
            for &plane in &planes {
                for tolerance in [0.0, 1.0e-6, 0.05] {
                    let options = SliceOptions {
                        tolerance,
                        include_coplanar_interior_edges: false,
                    };
                    let cpu = slice_plane(mesh, plane, options).unwrap();
                    let gpu = pollster::block_on(
                        culled.slice_resident(&asset, plane, options).unwrap().download(),
                    )
                    .unwrap();
                    assert_eq!(gpu, cpu, "culled {plane:?} {tolerance}");
                    let gpu = pollster::block_on(
                        full.slice_resident(&asset, plane, options).unwrap().download(),
                    )
                    .unwrap();
                    assert_eq!(gpu, cpu, "full {plane:?} {tolerance}");
                }
            }
        }
    }
    // Moved positions: the first slice of a generation classifies every
    // block, the second rebuilds the boxes and culls.
    let mut asset = device.prepare_mesh(&sphere).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    slicer.set_topology_min_active(0);
    let plane = SlicePlane::from_point_normal([0.25, 0.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
    for step in 1..4 {
        let moved: Vec<[f32; 3]> = sphere
            .vertices()
            .iter()
            .map(|p| [p[0] + 0.2 * step as f32, p[1], p[2] * 0.5])
            .collect();
        asset.update_positions(0, &moved).unwrap();
        let moved_mesh = Mesh::new(moved, sphere.triangles().to_vec()).unwrap();
        let cpu = slice_plane(&moved_mesh, plane, SliceOptions::default()).unwrap();
        for _ in 0..3 {
            let gpu = pollster::block_on(
                slicer
                    .slice_resident(&asset, plane, SliceOptions::default())
                    .unwrap()
                    .download(),
            )
            .unwrap();
            assert_eq!(gpu, cpu, "moved step {step}");
        }
    }
}

/// The GPU topology itself (not its CPU fallback) must produce the slice:
/// active counts that need one and two 16-way merges of the sorted
/// occurrence runs, on meandering contours with many components.
#[test]
fn gpu_plane_slice_topology_merges_match_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let options = SliceOptions::default();
    let mut largest = 0;
    for n in [60, 200, 700] {
        // Heights snapped to multiples of 2^-10, so the planes at odd
        // multiples of 2^-11 stay at least 2^-11 from every vertex.
        let wavy = waves(n);
        let snapped = wavy
            .vertices()
            .iter()
            .map(|p| [p[0], p[1], (p[2] * 1024.0).round() / 1024.0])
            .collect();
        let mesh = Mesh::new(snapped, wavy.triangles().to_vec()).unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut checked = 0;
        for (z, tilt) in [
            (1.0 / 2048.0, 0.0),
            (201.0 / 2048.0, 0.0),
            (-401.0 / 2048.0, 0.0),
            (603.0 / 2048.0, 0.0),
            (0.2, 0.01),
            (-0.3, 0.3),
        ] {
            let plane = SlicePlane::from_point_normal([0.5, 0.5, z], [tilt, 0.0, 1.0]).unwrap();
            // Only planes whose vertices are all clearly on one side: a
            // vertex within the f32 error bound is uncertain and falls back
            // to the CPU classification (exact, but not what is tested).
            let clear = mesh.vertices().iter().all(|p| {
                let point = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
                plane.signed_distance(point).abs() > 1e-5
            });
            if !clear {
                continue;
            }
            // A fresh slicer per plane; the second slice runs with the
            // topology sized for the first.
            let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
            slicer.set_topology_min_active(0);
            let cpu = slice_plane(&mesh, plane, options).unwrap();
            for round in 0..2 {
                let mut slice = slicer.slice_resident(&asset, plane, options).unwrap();
                let counts = pollster::block_on(slice.wait_retain()).unwrap();
                let used = slice.used_gpu_topology();
                let gpu = pollster::block_on(slice.download()).unwrap();
                assert_eq!(gpu, cpu, "waves {n} z {z} tilt {tilt} round {round}");
                if round == 1 {
                    assert!(used, "waves {n} z {z} tilt {tilt}: GPU topology fell back");
                    largest = largest.max(counts.active_triangles);
                }
            }
            checked += 1;
        }
        assert!(checked >= 4, "waves {n}: only {checked} planes clear of vertices");
    }
    // Two merges need more than 2^14 occurrences (8192 active slots).
    assert!(largest > 8192, "largest active count {largest}");
}

/// A resident-only completion must retain enough state for a later exact
/// download, including topology overflow and uncertain-vertex fallbacks.
#[test]
fn gpu_plane_slice_deferred_download_matches_cpu() {
    let Some(device) = device() else { return; };
    let meshes = [
        waves(90),
        soup(),
        primitives::deformed_sphere(1.0, 32, 16).unwrap(),
        primitives::cube(2.0).unwrap()
            .transformed(glam::Mat4::from_scale(glam::Vec3::splat(4.0e37))).unwrap(),
    ];
    let options = SliceOptions::default();
    for mesh in &meshes {
        let asset = device.prepare_mesh(mesh).unwrap();
        let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
        slicer.set_topology_min_active(0);
        for z in [0.45, 0.0, 0.125, -0.2, 2.0, 0.125] {
            let plane = SlicePlane::from_point_normal([0.0, 0.0, z], [0.0, 0.0, 1.0]).unwrap();
            let expected = slice_plane(mesh, plane, options).unwrap();
            let mut output = slicer.slice_resident_deferred(&asset, plane, options).unwrap();
            let counts = pollster::block_on(output.wait_resident()).unwrap();
            assert_eq!(counts, pollster::block_on(output.wait_resident()).unwrap());
            assert_eq!(counts, pollster::block_on(output.wait_retain()).unwrap());
            assert_eq!(pollster::block_on(output.download()).unwrap(), expected);
            // Immediate download must also stage the records correctly.
            let output = slicer.slice_resident_deferred(&asset, plane, options).unwrap();
            assert_eq!(pollster::block_on(output.download()).unwrap(), expected);
            // Header-only completion is valid with eager staging as well.
            let mut output = slicer.slice_resident(&asset, plane, options).unwrap();
            assert_eq!(counts, pollster::block_on(output.wait_resident()).unwrap());
            assert_eq!(pollster::block_on(output.download()).unwrap(), expected);
        }
    }
}

/// Scrambled vertex keys and face order exercise every local bitonic tile
/// without the structured primitive's mostly ordered edge keys.
#[test]
fn gpu_plane_slice_shuffled_topology_matches_cpu() {
    let Some(device) = device() else { return; };
    let original = waves(90);
    let mut permutation: Vec<usize> = (0..original.vertex_count()).collect();
    let mut seed = 0x13511ce_u64;
    let mut shuffle_index = |bound: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize % bound
    };
    for i in (1..permutation.len()).rev() {
        let other = shuffle_index(i + 1);
        permutation.swap(i, other);
    }
    let mut inverse = vec![0_u32; permutation.len()];
    let vertices = permutation.iter().enumerate().map(|(new, &old)| {
        inverse[old] = new as u32;
        let p = original.vertices()[old];
        [p[0], p[1], (p[2] * 1024.0).round() / 1024.0]
    }).collect();
    let mut triangles: Vec<_> = original.triangles().iter()
        .map(|t| t.map(|v| inverse[v as usize])).collect();
    for i in (1..triangles.len()).rev() {
        let other = shuffle_index(i + 1);
        triangles.swap(i, other);
    }
    let mesh = Mesh::new(vertices, triangles).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    slicer.set_topology_min_active(0);
    for z in [1.0 / 2048.0, 201.0 / 2048.0] {
        let plane = SlicePlane::from_point_normal([0.0, 0.0, z], [0.0, 0.0, 1.0]).unwrap();
        let expected = slice_plane(&mesh, plane, SliceOptions::default()).unwrap();
        for round in 0..2 {
            let mut output = slicer.slice_resident_deferred(&asset, plane, SliceOptions::default()).unwrap();
            pollster::block_on(output.wait_resident()).unwrap();
            pollster::block_on(output.wait_retain()).unwrap();
            if round == 1 {
                assert!(output.used_gpu_topology(), "shuffled topology fell back");
            }
            assert_eq!(pollster::block_on(output.download()).unwrap(), expected);
        }
    }
}

/// A result that holds no contour, to be filled by the `_into` emits.
fn empty_result(mesh: &Mesh) -> SliceResult {
    let far = SlicePlane::from_point_normal([0.0, 0.0, 1.0e9], [0.0, 0.0, 1.0]).unwrap();
    slice_plane(mesh, far, SliceOptions::default()).unwrap()
}

/// Planes of very different contour sizes and kinds, in an order that grows
/// and shrinks the active count: certain crossings, a far plane, planes
/// through vertices (uncertain: CPU classification) and oblique ones.
fn mixed_planes(mesh: &Mesh) -> Vec<SlicePlane> {
    let mut planes = Vec::new();
    for (z, tilt) in [
        (0.45, 0.0),
        (0.0, 0.0),
        (1.0e6, 0.0),
        (0.2, 0.01),
        (0.2, 0.01),
        (0.49, 0.0),
        (-0.3, 0.3),
        (0.0, 0.0),
        (0.125, 0.0),
        (0.125, 0.0),
    ] {
        planes.push(SlicePlane::from_point_normal([0.5, 0.5, z], [tilt, 0.0, 1.0]).unwrap());
    }
    for &index in &[0usize, mesh.vertex_count() / 2] {
        let p = mesh.vertices()[index].map(f64::from);
        planes.push(SlicePlane::from_point_normal(p, [0.0, 0.0, 1.0]).unwrap());
        planes.push(SlicePlane::from_point_normal(p, [0.2, 0.9, -0.4]).unwrap());
    }
    planes.push(SlicePlane::from_point_normal([0.5, 0.5, 0.0], [0.0, 0.0, 1.0]).unwrap());
    planes
}

/// `download_into` and `download_all_into` reuse a result's allocations
/// across slices of any size and kind and still equal `slice_plane`.
#[test]
fn gpu_plane_slice_download_into_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let options = SliceOptions::default();
    let meshes = [
        waves(400),
        waves(90),
        soup(),
        stacked_grid(),
        primitives::cube(2.0)
            .unwrap()
            .transformed(glam::Mat4::from_scale(glam::Vec3::splat(4.0e37)))
            .unwrap(),
    ];
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        let asset = device.prepare_mesh(mesh).unwrap();
        for min_active in [None, Some(0), Some(usize::MAX)] {
            let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
            if let Some(min_active) = min_active {
                slicer.set_topology_min_active(min_active);
            }
            // One output reused for every plane.
            let mut out = empty_result(mesh);
            for (plane_index, plane) in mixed_planes(mesh).into_iter().enumerate() {
                let cpu = slice_plane(mesh, plane, options).unwrap();
                let slice = slicer.slice_resident(&asset, plane, options).unwrap();
                pollster::block_on(slice.download_into(&mut out)).unwrap();
                assert_eq!(out, cpu, "mesh {mesh_index} plane {plane_index} {min_active:?}");
                // After a header-only wait and after a full wait.
                let mut slice = slicer.slice_resident_deferred(&asset, plane, options).unwrap();
                pollster::block_on(slice.wait_resident()).unwrap();
                pollster::block_on(slice.download_into(&mut out)).unwrap();
                assert_eq!(out, cpu, "mesh {mesh_index} plane {plane_index} deferred");
                let mut slice = slicer.slice_resident(&asset, plane, options).unwrap();
                pollster::block_on(slice.wait_retain()).unwrap();
                pollster::block_on(slice.download_into(&mut out)).unwrap();
                assert_eq!(out, cpu, "mesh {mesh_index} plane {plane_index} waited");
            }
        }
    }
    // A group, with outputs that held other meshes' slices before.
    let assets: Vec<_> = meshes[..4].iter().map(|mesh| device.prepare_mesh(mesh).unwrap()).collect();
    let mut slicers: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_plane_slicer(asset).unwrap())
        .collect();
    for slicer in &mut slicers {
        slicer.set_topology_min_active(0);
    }
    let mut outputs: Vec<SliceResult> = meshes[..4].iter().rev().map(empty_result).collect();
    for plane in mixed_planes(&meshes[0]) {
        let slices: Vec<_> = slicers
            .iter_mut()
            .zip(&assets)
            .map(|(slicer, asset)| slicer.slice_resident(asset, plane, options).unwrap())
            .collect();
        pollster::block_on(GpuResidentPlaneSlice::download_all_into(slices, &mut outputs)).unwrap();
        for (mesh, result) in meshes.iter().zip(&outputs) {
            assert_eq!(*result, slice_plane(mesh, plane, options).unwrap());
        }
        outputs.rotate_left(1);
    }
    let slices: Vec<_> = slicers
        .iter_mut()
        .zip(&assets)
        .map(|(slicer, asset)| slicer.slice_resident(asset, mixed_planes(&meshes[0])[0], options).unwrap())
        .collect();
    assert!(
        pollster::block_on(GpuResidentPlaneSlice::download_all_into(slices, &mut outputs[..2])).is_err(),
        "an output count that differs from the slice count is rejected"
    );
}

/// The pipelined stream returns exactly `slice_plane` for every submitted
/// plane, in order, with any number of slices in flight: contours that
/// outgrow the staged readback or need the CPU classification while later
/// slices already overwrote the resident buffers are sliced again.
#[test]
fn gpu_plane_slice_stream_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let options = SliceOptions::default();
    let wide = SliceOptions {
        tolerance: 1e-3,
        include_coplanar_interior_edges: true,
    };
    let meshes = [
        waves(400),
        waves(90),
        soup(),
        stacked_grid(),
        primitives::cube(2.0)
            .unwrap()
            .transformed(glam::Mat4::from_scale(glam::Vec3::splat(4.0e37)))
            .unwrap(),
    ];
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        let asset = device.prepare_mesh(mesh).unwrap();
        let planes = mixed_planes(mesh);
        let expected: Vec<_> = planes
            .iter()
            .enumerate()
            .map(|(index, &plane)| {
                let options = if index % 5 == 4 { wide } else { options };
                (plane, options, slice_plane(mesh, plane, options).unwrap())
            })
            .collect();
        for min_active in [None, Some(0), Some(usize::MAX)] {
            for lag in 0..4 {
                let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
                if let Some(min_active) = min_active {
                    slicer.set_topology_min_active(min_active);
                }
                let mut stream = slicer.host_stream(&asset);
                let mut out = empty_result(mesh);
                let mut received = 0;
                let context = |received: usize| {
                    format!("mesh {mesh_index} {min_active:?} lag {lag} slice {received}")
                };
                for (index, (plane, options, _)) in expected.iter().enumerate() {
                    stream.submit(*plane, *options).unwrap();
                    assert_eq!(stream.in_flight(), index + 1 - received);
                    if stream.in_flight() > lag {
                        // Alternate the fresh and the reusing receive.
                        if received % 2 == 0 {
                            pollster::block_on(stream.receive_into(&mut out)).unwrap();
                            assert_eq!(out, expected[received].2, "{}", context(received));
                        } else {
                            let result = pollster::block_on(stream.receive()).unwrap();
                            assert_eq!(result, expected[received].2, "{}", context(received));
                        }
                        received += 1;
                    }
                }
                while stream.in_flight() > 0 {
                    pollster::block_on(stream.receive_into(&mut out)).unwrap();
                    assert_eq!(out, expected[received].2, "{} (drain)", context(received));
                    received += 1;
                }
                assert_eq!(received, expected.len());
                assert!(pollster::block_on(stream.receive()).is_err(), "nothing in flight");
                // Abandon slices in flight; the slicer keeps working.
                stream.submit(expected[0].0, expected[0].1).unwrap();
                stream.submit(expected[1].0, expected[1].1).unwrap();
                drop(stream);
                let slice = slicer.slice_resident(&asset, expected[3].0, expected[3].1).unwrap();
                assert_eq!(pollster::block_on(slice.download()).unwrap(), expected[3].2);
                // A second stream reuses the slots of the first.
                let mut stream = slicer.host_stream(&asset);
                for (plane, options, _) in &expected[..3] {
                    stream.submit(*plane, *options).unwrap();
                }
                for (_, _, cpu) in &expected[..3] {
                    assert_eq!(pollster::block_on(stream.receive()).unwrap(), *cpu);
                }
            }
        }
    }
    // The GPU topology itself feeds the stream when no vertex is uncertain.
    let wavy = waves(200);
    let snapped = wavy
        .vertices()
        .iter()
        .map(|p| [p[0], p[1], (p[2] * 1024.0).round() / 1024.0])
        .collect();
    let mesh = Mesh::new(snapped, wavy.triangles().to_vec()).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
    let mut stream = slicer.host_stream(&asset);
    let levels = [1.0, 201.0, 203.0, -401.0, 603.0, 601.0, 1.0, 3.0, 5.0];
    let plane_at = |level: f64| {
        SlicePlane::from_point_normal([0.5, 0.5, level / 2048.0], [0.0, 0.0, 1.0]).unwrap()
    };
    for round in 0..levels.len() + 2 {
        if round < levels.len() {
            stream.submit(plane_at(levels[round]), options).unwrap();
        }
        if round >= 2 {
            let cpu = slice_plane(&mesh, plane_at(levels[round - 2]), options).unwrap();
            assert!(cpu.segments.len() > 1024, "the plane crosses enough triangles");
            assert_eq!(pollster::block_on(stream.receive()).unwrap(), cpu, "level {round}");
        }
    }
}

/// Axis-aligned planes are classified exactly on the GPU: a plane a
/// fraction of an f32 step from vertex coordinates still gets its contour
/// from the GPU topology, and only a plane through a vertex falls back to
/// the CPU classification. Both equal `slice_plane`.
#[test]
fn gpu_plane_slice_axis_planes_next_to_vertices_use_the_gpu_topology() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let options = SliceOptions::default();
    let (mut between, mut through) = (0, 0);
    for (axis, sign) in [(2usize, 1.0), (2, -1.0), (0, 1.0), (1, -1.0)] {
        let mut levels: Vec<f32> = mesh
            .vertices()
            .iter()
            .map(|p| p[axis])
            .filter(|c| c.abs() > 0.05 && c.abs() < 0.6)
            .collect();
        levels.sort_by(f32::total_cmp);
        levels.dedup();
        let mut normal = [0.0; 3];
        normal[axis] = sign;
        for &level in levels.iter().step_by(levels.len() / 12 + 1) {
            let step = f64::from(level.next_up()) - f64::from(level);
            // On the vertex, a quarter step beside it on either side, and
            // on the neighboring f32 values.
            for (shift, beside) in [(0.0, false), (0.25, true), (-0.25, true), (1.0, false), (-1.0, false)] {
                let coordinate = f64::from(level) + shift * step;
                let mut point = [0.0; 3];
                point[axis] = coordinate;
                let plane = SlicePlane::from_point_normal(point, normal).unwrap();
                let cpu = slice_plane(&mesh, plane, options).unwrap();
                // A fresh slicer: no cooldown from an earlier fallback.
                let mut slicer = device.prepare_plane_slicer(&asset).unwrap();
                slicer.set_topology_min_active(0);
                let gpu = pollster::block_on(
                    slicer.slice_resident(&asset, plane, options).unwrap().download(),
                )
                .unwrap();
                assert_eq!(gpu, cpu, "axis {axis} sign {sign} level {level} shift {shift}");
                let stats = slicer.stats();
                let on_vertex = levels.iter().any(|&c| f64::from(c) == coordinate);
                if beside {
                    assert!(!on_vertex);
                    assert_eq!(
                        (stats.topology, stats.topology_fallbacks),
                        (1, 0),
                        "axis {axis} sign {sign} level {level} shift {shift}: {stats:?}"
                    );
                    assert!(cpu.tangents.is_empty() && cpu.on_contour_edges.is_empty());
                    between += 1;
                    // The general certified bounds leave the neighboring
                    // vertex uncertain: same result, by the CPU fallback.
                    let mut general = device.prepare_plane_slicer(&asset).unwrap();
                    general.set_topology_min_active(0);
                    general.set_exact_axis_classification(false);
                    let gpu = pollster::block_on(
                        general.slice_resident(&asset, plane, options).unwrap().download(),
                    )
                    .unwrap();
                    assert_eq!(gpu, cpu, "general bounds, axis {axis} level {level} shift {shift}");
                    let stats = general.stats();
                    assert_eq!((stats.topology, stats.topology_fallbacks), (0, 1), "{stats:?}");
                } else if on_vertex {
                    assert_eq!(
                        (stats.topology, stats.topology_fallbacks, stats.fallback_flags),
                        (0, 1, 1),
                        "axis {axis} sign {sign} level {level} shift {shift}: {stats:?}"
                    );
                    through += 1;
                } else {
                    assert_eq!((stats.topology, stats.topology_fallbacks), (1, 0), "{stats:?}");
                }
            }
        }
    }
    assert!(between >= 60 && through >= 30, "{between} beside, {through} through");
}
