#![cfg(feature = "gpu-core")]
//! `GpuPreparedMeshCleanup` must return exactly `cleanup_mesh_geometry`'s
//! mesh (bitwise positions, triangles, channels, materials) or its error.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_cleanup::GpuMeshCleanupError;
use crater::{
    DegenerateFacePolicy, DuplicateFacePolicy, Mesh, MeshAttributes, MeshCleanupOptions,
    VertexWeld, WeldAttributePolicy, cleanup_mesh_geometry, primitives,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn exact_options() -> MeshCleanupOptions {
    MeshCleanupOptions {
        weld: VertexWeld::Exact,
        weld_attributes: WeldAttributePolicy::KeepRepresentative,
        degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
        duplicate_faces: DuplicateFacePolicy::SameWinding,
        compact_unreferenced_vertices: true,
    }
}

fn all_options() -> Vec<MeshCleanupOptions> {
    let mut options = Vec::new();
    for weld in [VertexWeld::Disabled, VertexWeld::Exact] {
        for degenerate_faces in [
            DegenerateFacePolicy::Keep,
            DegenerateFacePolicy::Remove { minimum_area: 0.0 },
            DegenerateFacePolicy::Remove { minimum_area: 1.0e-4 },
            DegenerateFacePolicy::Remove { minimum_area: 1.0e-30 },
        ] {
            for duplicate_faces in [
                DuplicateFacePolicy::Keep,
                DuplicateFacePolicy::SameWinding,
                DuplicateFacePolicy::AnyWinding,
            ] {
                for compact_unreferenced_vertices in [true, false] {
                    options.push(MeshCleanupOptions {
                        weld,
                        weld_attributes: WeldAttributePolicy::KeepRepresentative,
                        degenerate_faces,
                        duplicate_faces,
                        compact_unreferenced_vertices,
                    });
                }
            }
        }
    }
    options
}

fn assert_same(name: &str, options: MeshCleanupOptions, gpu: &Mesh, cpu: &Mesh) {
    let bits = |mesh: &Mesh| -> Vec<[u32; 3]> {
        mesh.vertices().iter().map(|v| v.map(f32::to_bits)).collect()
    };
    assert_eq!(bits(gpu), bits(cpu), "{name} {options:?}: positions");
    assert_eq!(gpu.triangles(), cpu.triangles(), "{name} {options:?}: triangles");
    assert_eq!(gpu.attributes(), cpu.attributes(), "{name} {options:?}: channels");
    assert_eq!(
        gpu.triangle_materials(),
        cpu.triangle_materials(),
        "{name} {options:?}: materials"
    );
}

fn check(device: &GpuMeshDevice, name: &str, mesh: &Mesh, options: &[MeshCleanupOptions]) {
    let mut prepared = device.prepare_mesh_cleanup(mesh).unwrap();
    for &options in options {
        let cpu = cleanup_mesh_geometry(mesh, options);
        let mut resident = prepared.cleanup_resident(options).unwrap();
        let counts = pollster::block_on(resident.wait_retain());
        let gpu = pollster::block_on(resident.download());
        match (&cpu, &gpu) {
            (Ok(cpu), Ok(gpu)) => {
                let counts = counts.unwrap();
                assert_eq!(counts.vertex_count, cpu.vertex_count(), "{name} {options:?}");
                assert_eq!(counts.triangle_count, cpu.triangle_count(), "{name} {options:?}");
                assert_same(name, options, gpu, cpu);
            }
            (Err(cpu), Err(GpuMeshCleanupError::Cleanup(gpu))) => {
                assert_eq!(cpu.to_string(), gpu.to_string(), "{name} {options:?}");
            }
            _ => panic!("{name} {options:?}: CPU {cpu:?} but GPU {gpu:?}"),
        }
    }
}

/// Every triangle with its own three vertices, plus duplicated, reversed,
/// repeated-index, collinear, tiny, signed-zero and unreferenced pieces.
fn dirty_soup(base: &Mesh) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for triangle in base.triangles() {
        let first = vertices.len() as u32;
        vertices.extend(triangle.map(|vertex| base.vertices()[vertex as usize]));
        triangles.push([first, first + 1, first + 2]);
    }
    let count = base.triangles().len();
    for source in (0..count).step_by(7) {
        let [a, b, c] = triangles[source];
        triangles.push([b, c, a]);
        if source % 3 == 0 {
            triangles.push([a, c, b]);
        }
        if source % 5 == 0 {
            triangles.push([a, a, b]);
        }
    }
    let extra = vertices.len() as u32;
    vertices.extend([
        [10.0, 0.0, 0.0],
        [11.0, 0.0, 0.0],
        [12.0, 0.0, 0.0],
        [10.0, 1.0e-3, 0.0],
        [10.0, 0.0, 1.0e-3],
        [0.0, -0.0, 5.0],
        [-0.0, 0.0, 5.0],
        [1.0, 0.0, 5.0],
        [0.0, 1.0, 5.0],
        [7.0, 7.0, 7.0],
        [10.0, 1.0e-20, 0.0],
    ]);
    triangles.extend([
        // Collinear: exactly zero area, decided by the CPU area.
        [extra, extra + 1, extra + 2],
        // Area 5e-7: removed only by the 1e-4 threshold.
        [extra, extra + 3, extra + 4],
        // Signed zeros weld; the second is then a duplicate.
        [extra + 5, extra + 7, extra + 8],
        [extra + 6, extra + 7, extra + 8],
        // Area 5e-21: removed by 1e-4, kept by 0.
        [extra, extra + 1, extra + 10],
    ]);
    Mesh::new(vertices, triangles).unwrap()
}

#[test]
fn gpu_mesh_cleanup_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let clean = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    check(&device, "clean", &clean, &all_options());
    let soup = dirty_soup(&primitives::deformed_sphere(1.0, 48, 32).unwrap());
    check(&device, "soup", &soup, &all_options());
    let cube = primitives::cube(2.0).unwrap();
    check(&device, "cube-soup", &dirty_soup(&cube), &all_options());
    // A large soup: hash tables and compaction over several blocks.
    let big = dirty_soup(&primitives::deformed_sphere(1.0, 300, 230).unwrap());
    check(&device, "big-soup", &big, &[exact_options()]);
}

#[test]
fn gpu_mesh_cleanup_keeps_representative_channels_and_materials() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let soup = dirty_soup(&primitives::deformed_sphere(1.0, 24, 12).unwrap());
    let n = soup.vertex_count();
    let attributes = MeshAttributes {
        normals: Some((0..n).map(|i| [i as f32, 0.0, 1.0]).collect()),
        tangents: Some((0..n).map(|i| [1.0, i as f32, 0.0, -1.0]).collect()),
        tex_coords_0: Some((0..n).map(|i| [i as f32 * 0.5, 1.0]).collect()),
        colors_0: Some((0..n).map(|i| [0.0, 0.5, i as f32, 1.0]).collect()),
    };
    let materials = (0..soup.triangle_count() as u32).map(|i| i % 5).collect();
    let mesh = Mesh::new_with_attributes(
        soup.vertices().to_vec(),
        soup.triangles().to_vec(),
        attributes,
        Some(materials),
    )
    .unwrap();
    check(&device, "channels", &mesh, &all_options());
    // Average without a weld: one source per vertex, but the CPU still
    // normalizes normals and tangents (tangent w becomes its sign).
    let unwelded_average: Vec<_> = all_options()
        .into_iter()
        .filter(|options| options.weld == VertexWeld::Disabled)
        .map(|options| MeshCleanupOptions {
            weld_attributes: WeldAttributePolicy::Average,
            ..options
        })
        .collect();
    check(&device, "channels-average", &mesh, &unwelded_average);
    let small = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
        MeshAttributes {
            normals: Some(vec![[0.3, 0.7, 0.2]; 6]),
            tangents: Some(vec![[0.5, 0.25, 0.0, 0.25]; 6]),
            tex_coords_0: None,
            colors_0: None,
        },
        None,
    )
    .unwrap();
    check(&device, "non-unit-average", &small, &unwelded_average);
    let mut prepared = device.prepare_mesh_cleanup(&mesh).unwrap();
    let average = MeshCleanupOptions {
        weld_attributes: WeldAttributePolicy::Average,
        ..exact_options()
    };
    assert!(matches!(
        prepared.cleanup_resident(average),
        Err(GpuMeshCleanupError::Unsupported(_))
    ));
    let epsilon = MeshCleanupOptions {
        weld: VertexWeld::Epsilon { distance: 1.0e-3 },
        ..exact_options()
    };
    assert!(matches!(
        prepared.cleanup_resident(epsilon),
        Err(GpuMeshCleanupError::Unsupported(_))
    ));
    let invalid = MeshCleanupOptions {
        degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: -1.0 },
        ..exact_options()
    };
    assert!(matches!(
        prepared.cleanup_resident(invalid),
        Err(GpuMeshCleanupError::Cleanup(_))
    ));
}

#[test]
fn gpu_mesh_cleanup_resolves_many_ambiguous_areas_and_reports_empty_output() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // More collinear (ambiguous) triangles than the compact decision list.
    let count = 70_000u32;
    let mut vertices: Vec<[f32; 3]> = (0..count + 2).map(|i| [i as f32, 2.0 * i as f32, 0.0]).collect();
    let mut triangles: Vec<[u32; 3]> = (0..count).map(|i| [i, i + 1, i + 2]).collect();
    let line = Mesh::new(vertices.clone(), triangles.clone()).unwrap();
    check(&device, "all-collinear", &line, &[exact_options()]);
    let first = vertices.len() as u32;
    vertices.extend([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]);
    triangles.push([first, first + 1, first + 2]);
    let mostly_line = Mesh::new(vertices, triangles).unwrap();
    check(&device, "mostly-collinear", &mostly_line, &all_options());
}

/// Reruns the equality tests in a child process capped at the WebGPU
/// default limits that browsers guarantee.
#[test]
fn gpu_mesh_cleanup_matches_cpu_with_webgpu_default_limits() {
    if std::env::var("CRATER_GPU_LIMITS").as_deref() == Ok("webgpu-default") {
        return;
    }
    if device().is_none() {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["gpu_mesh_cleanup_", "--skip", "webgpu_default", "--test-threads", "1"])
        .env("CRATER_GPU_LIMITS", "webgpu-default")
        .status()
        .unwrap();
    assert!(status.success());
}

/// Near-threshold triangle areas over minimum areas from 2^-90 to 2^10: the
/// f32 removal certificate must stay conservative where the squared areas
/// are subnormal or flushed to zero (all decisions there go to the CPU).
#[test]
fn gpu_mesh_cleanup_area_threshold_sweep_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for exponent in -90..=10 {
        let minimum_area = (1.37 * 2f64.powi(exponent)) as f32;
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for _ in 0..1024 {
            // Legs whose half product lies within 0.1% of the minimum.
            let relative = 1.0 + (unit() * 2.0 - 1.0) * 1.0e-3;
            let shape = 0.25 + unit() * 3.75;
            let a = (2.0 * f64::from(minimum_area) * relative * shape).sqrt();
            let b = (2.0 * f64::from(minimum_area) * relative / shape).sqrt();
            // General orientation: every cross-product component is tiny,
            // so its square can be subnormal or flushed. The triangles share
            // the origin (no weld, duplicates kept).
            let mut random = || [unit() - 0.5, unit() - 0.5, unit() - 0.5];
            let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let u = random();
            let u = u.map(|x| x / length(u));
            let w = random();
            let along = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
            let v = [0, 1, 2].map(|k| w[k] - along * u[k]);
            let v = v.map(|x| x / length(v));
            let first = vertices.len() as u32;
            vertices.extend([
                [0.0, 0.0, 0.0],
                u.map(|x| (x * a) as f32),
                v.map(|x| (x * b) as f32),
            ]);
            triangles.push([first, first + 1, first + 2]);
        }
        let mesh = Mesh::new(vertices, triangles).unwrap();
        let options = MeshCleanupOptions {
            weld: VertexWeld::Disabled,
            weld_attributes: WeldAttributePolicy::KeepRepresentative,
            degenerate_faces: DegenerateFacePolicy::Remove { minimum_area },
            duplicate_faces: DuplicateFacePolicy::Keep,
            compact_unreferenced_vertices: false,
        };
        check(&device, &format!("area-sweep-2^{exponent}"), &mesh, &[options]);
    }
}
