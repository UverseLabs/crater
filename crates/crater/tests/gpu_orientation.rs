#![cfg(feature = "gpu-core")]
//! The GPU orientation must reproduce `orient_mesh` exactly: oriented
//! faces, provenance, and (rebuilt from the GPU flips) the complete report
//! including signed-volume bits. Run also with
//! `CRATER_GPU_LIMITS=webgpu-default`.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_orientation::{
    GpuOrientationError, GpuPreparedOrientation, GpuResidentOrientation,
};
use crater::{
    Mesh, MeshAttributes, NonManifoldEdgePolicy, OrientationError, OrientationOptions,
    OrientationResult, orient_mesh, primitives, reverse_winding,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// Deterministic pseudo-random flips of about a third of the faces.
fn scramble(mesh: &Mesh, seed: u64) -> Mesh {
    let mut state = seed | 1;
    let triangles = mesh
        .triangles()
        .iter()
        .map(|&[a, b, c]| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state % 3 == 0 { [a, c, b] } else { [a, b, c] }
        })
        .collect();
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        triangles,
        mesh.attributes().clone(),
        mesh.triangle_materials().map(<[u32]>::to_vec),
    )
    .unwrap()
}

/// `parts` copies of `mesh`, interleaved triangle by triangle, every third
/// copy inward, so region minima are not in block order.
fn islands(mesh: &Mesh, parts: usize) -> Mesh {
    let n = mesh.vertex_count() as u32;
    let mut vertices = Vec::new();
    for part in 0..parts {
        let (x, y) = ((part % 64) as f32 * 3.0, (part / 64) as f32 * 3.0);
        vertices.extend(mesh.vertices().iter().map(|&[a, b, c]| [a + x, b + y, c]));
    }
    let mut triangles = Vec::new();
    for &[a, b, c] in mesh.triangles() {
        for part in 0..parts as u32 {
            let o = part * n;
            triangles.push(if part % 3 == 1 {
                [a + o, c + o, b + o]
            } else {
                [a + o, b + o, c + o]
            });
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn concatenate(parts: &[Mesh]) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for part in parts {
        let offset = vertices.len() as u32;
        vertices.extend_from_slice(part.vertices());
        triangles.extend(part.triangles().iter().map(|t| t.map(|v| v + offset)));
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn translated(mesh: &Mesh, offset: [f32; 3]) -> Mesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|&[x, y, z]| [x + offset[0], y + offset[1], z + offset[2]])
        .collect();
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

fn scaled(mesh: &Mesh, factor: f32) -> Mesh {
    let vertices = mesh.vertices().iter().map(|v| v.map(|x| x * factor)).collect();
    Mesh::new(vertices, mesh.triangles().to_vec()).unwrap()
}

fn mobius() -> Mesh {
    Mesh::new(
        vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [-0.5, 1.0, 0.0],
            [-0.5, 2.0, 0.0],
            [0.5, 2.0, 0.0],
        ],
        vec![
            [0, 1, 2],
            [1, 3, 2],
            [2, 3, 4],
            [3, 5, 4],
            [4, 5, 1],
            [5, 0, 1],
        ],
    )
    .unwrap()
}

fn non_manifold_fan() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

/// A closed cube with one collapsed (index-degenerate) extra face and a
/// cube with a zero-area face (repeated position, distinct indices).
fn degenerate_cases() -> [Mesh; 2] {
    let cube = primitives::cube(2.0).unwrap();
    let mut triangles = cube.triangles().to_vec();
    triangles.push([0, 0, 1]);
    let collapsed = Mesh::new(cube.vertices().to_vec(), triangles).unwrap();
    let mut vertices = cube.vertices().to_vec();
    vertices.push(vertices[0]);
    let n = vertices.len() as u32 - 1;
    let mut triangles = cube.triangles().to_vec();
    // Replace one corner use by its positional duplicate in a new face pair.
    triangles.push([0, n, 1]);
    triangles.push([n, 0, 1]);
    let coincident = Mesh::new(vertices, triangles).unwrap();
    [collapsed, coincident]
}

/// Two faces sharing all three edges: closed, manifold, zero volume.
fn zero_volume() -> Mesh {
    Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 2, 1]],
    )
    .unwrap()
}

/// A thin sliver face (sin of its angle near 1e-6, the CPU degeneracy
/// threshold) closing a tetrahedron-like shell.
fn near_degenerate() -> Mesh {
    let tetra = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    .unwrap();
    let mut vertices = tetra.vertices().to_vec();
    vertices[3] = [0.5, 0.5, 1.0e-6];
    Mesh::new(vertices, tetra.triangles().to_vec()).unwrap()
}

fn attributed(mesh: &Mesh) -> Mesh {
    let n = mesh.vertex_count();
    Mesh::new_with_attributes(
        mesh.vertices().to_vec(),
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; n]),
            tangents: None,
            tex_coords_0: Some((0..n).map(|i| [i as f32, -0.0]).collect()),
            colors_0: None,
        },
        Some((0..mesh.triangle_count() as u32).collect()),
    )
    .unwrap()
}

fn assert_same(name: &str, gpu: &OrientationResult, cpu: &OrientationResult) {
    assert_eq!(gpu.mesh, cpu.mesh, "{name}: mesh");
    assert_eq!(gpu.mesh.triangles(), cpu.mesh.triangles(), "{name}: triangles");
    assert_eq!(gpu.mesh.attributes(), cpu.mesh.attributes(), "{name}");
    assert_eq!(gpu.mesh.triangle_materials(), cpu.mesh.triangle_materials());
    assert_eq!(gpu.report, cpu.report, "{name}: report");
    for (g, c) in gpu.report.regions.iter().zip(&cpu.report.regions) {
        for (x, y) in [
            (g.signed_volume_before, c.signed_volume_before),
            (g.signed_volume_consistent, c.signed_volume_consistent),
            (g.signed_volume_after, c.signed_volume_after),
        ] {
            assert_eq!(x.to_bits(), y.to_bits(), "{name}: volume bits");
        }
    }
}

/// Checks every download path against the CPU and returns whether the GPU
/// fell back to the CPU.
fn check(device: &GpuMeshDevice, name: &str, mesh: &Mesh, options: OrientationOptions) -> bool {
    let asset = device.prepare_mesh(mesh).unwrap();
    let mut prepared = device.prepare_orientation(&asset, options).unwrap();
    let cpu = orient_mesh(mesh, options);
    let Ok(cpu) = cpu else {
        let gpu = pollster::block_on(prepared.orient_resident().unwrap().wait_retain());
        match (gpu, cpu) {
            (
                Err(GpuOrientationError::Orientation(OrientationError::NonManifoldEdges {
                    edges: gpu,
                })),
                Err(OrientationError::NonManifoldEdges { edges: cpu }),
            ) => assert_eq!(gpu, cpu, "{name}"),
            (gpu, cpu) => panic!("{name}: {gpu:?} vs {cpu:?}"),
        }
        return true;
    };
    let mut fallback = false;
    for _ in 0..2 {
        let output = pollster::block_on(prepared.orient_resident().unwrap().download()).unwrap();
        assert_eq!(output.triangles, cpu.mesh.triangles(), "{name}: triangles");
        assert_eq!(output.provenance, cpu.report.provenance, "{name}: provenance");
        assert_eq!(output.summary.region_count, cpu.report.region_count, "{name}");
        assert_eq!(
            output.summary.flipped_triangle_count,
            cpu.report.flipped_triangles.len(),
            "{name}"
        );
        fallback = output.summary.cpu_fallback;
        let result =
            pollster::block_on(prepared.orient_resident().unwrap().download_result(&asset))
                .unwrap();
        assert_same(name, &result, &cpu);
    }
    // Host emits: the first plans both copies, later ones the known layout;
    // two in flight at once (pipelined frames).
    for _ in 0..2 {
        let first = prepared.orient_emit().unwrap();
        let second = prepared.orient_emit().unwrap();
        for emit in [first, second] {
            let output = pollster::block_on(emit.wait()).unwrap().pop().unwrap();
            assert_eq!(output.triangles, cpu.mesh.triangles(), "{name}: emit triangles");
            assert_eq!(output.provenance, cpu.report.provenance, "{name}: emit provenance");
            assert_eq!(output.summary.cpu_fallback, fallback, "{name}: emit fallback");
        }
    }
    // The resident triangle buffer itself.
    let triangles =
        pollster::block_on(prepared.orient_resident().unwrap().download_triangles()).unwrap();
    assert_eq!(triangles, cpu.mesh.triangles(), "{name}: resident triangles");
    fallback
}

#[test]
fn gpu_orientation_matches_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 300, 230).unwrap();
    let small = primitives::uv_sphere(1.0, 32, 16).unwrap();
    let ball = primitives::uv_sphere(1.0, 16, 8).unwrap();
    let cube = primitives::cube(2.0).unwrap();
    let [collapsed, coincident] = degenerate_cases();
    let positive = OrientationOptions::default();
    let consistent = OrientationOptions {
        ensure_positive_volume: false,
        ..positive
    };
    let reject = OrientationOptions {
        non_manifold_edges: NonManifoldEdgePolicy::Reject,
        ..positive
    };
    // (name, mesh, GPU must decide without CPU fallback)
    let cases: Vec<(&str, Mesh, Option<bool>)> = vec![
        ("sphere-scrambled", scramble(&sphere, 7), Some(false)),
        ("sphere-inward", reverse_winding(&sphere).unwrap(), Some(false)),
        // Benchmark Giant size: 2.65M small faces must still certify.
        (
            "giant-scrambled",
            scramble(&primitives::deformed_sphere(1.0, 1152, 1152).unwrap(), 17),
            Some(false),
        ),
        ("sphere-far", translated(&scramble(&sphere, 3), [1.0e4, -2.0e4, 5.0e3]), Some(false)),
        ("small-scrambled", scramble(&small, 11), Some(false)),
        ("islands", scramble(&islands(&ball, 300), 5), Some(false)),
        ("islands-small", islands(&ball, 9), Some(false)),
        ("cube-attributed", attributed(&scramble(&cube, 9)), Some(false)),
        (
            "mixed",
            concatenate(&[
                scramble(&sphere, 13),
                mobius(),
                non_manifold_fan(),
                reverse_winding(&small).unwrap(),
                cube.clone(),
            ]),
            Some(true),
        ),
        ("open-hemisphere-like", open_patch(&small), Some(false)),
        ("mobius", mobius(), Some(true)),
        ("non-manifold", non_manifold_fan(), Some(false)),
        ("collapsed", collapsed, Some(false)),
        ("coincident", coincident, None),
        ("zero-volume", zero_volume(), Some(true)),
        ("near-degenerate", near_degenerate(), None),
        ("out-of-domain", scaled(&cube, 1.0e13), Some(true)),
        ("tiny", scaled(&scramble(&small, 2), 1.0e-6), Some(false)),
    ];
    for (name, mesh, expected_fallback) in &cases {
        for (label, options) in [("positive", positive), ("consistent", consistent), ("reject", reject)] {
            let fallback = check(&device, &format!("{name}/{label}"), mesh, options);
            if label == "positive"
                && let Some(expected) = expected_fallback
            {
                assert_eq!(fallback, *expected, "{name}: CPU fallback");
            }
        }
    }
}

/// A sphere with its last rings removed: open, consistently orientable.
fn open_patch(mesh: &Mesh) -> Mesh {
    let keep = mesh.triangle_count() * 3 / 4;
    Mesh::new(mesh.vertices().to_vec(), mesh.triangles()[..keep].to_vec()).unwrap()
}

/// Members of different sizes in one group submission.
#[test]
fn gpu_orientation_groups_match_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let meshes = [
        scramble(&primitives::uv_sphere(1.0, 32, 16).unwrap(), 1),
        scramble(&islands(&primitives::uv_sphere(1.0, 16, 8).unwrap(), 40), 2),
        reverse_winding(&primitives::deformed_sphere(1.0, 160, 96).unwrap()).unwrap(),
        mobius(),
    ];
    let options = OrientationOptions::default();
    let assets: Vec<_> = meshes.iter().map(|m| device.prepare_mesh(m).unwrap()).collect();
    let mut prepared: Vec<_> = assets
        .iter()
        .map(|asset| device.prepare_orientation(asset, options).unwrap())
        .collect();
    for _ in 0..2 {
        let outputs = GpuPreparedOrientation::orient_resident_group(prepared.iter_mut()).unwrap();
        for ((output, mesh), asset) in outputs.into_iter().zip(&meshes).zip(&assets) {
            let cpu = orient_mesh(mesh, options).unwrap();
            let gpu = pollster::block_on(output.download_result(asset)).unwrap();
            assert_same("group", &gpu, &cpu);
        }
    }
    // One group download for every member.
    let outputs = GpuPreparedOrientation::orient_resident_group(prepared.iter_mut()).unwrap();
    let downloaded = pollster::block_on(GpuResidentOrientation::download_group(outputs)).unwrap();
    for (output, mesh) in downloaded.iter().zip(&meshes) {
        let cpu = orient_mesh(mesh, options).unwrap();
        assert_eq!(output.triangles, cpu.mesh.triangles());
        assert_eq!(output.provenance, cpu.report.provenance);
    }
    // Pipelined group emits.
    let first = GpuPreparedOrientation::orient_emit_group(prepared.iter_mut()).unwrap();
    let second = GpuPreparedOrientation::orient_emit_group(prepared.iter_mut()).unwrap();
    for emit in [first, second] {
        let outputs = pollster::block_on(emit.wait()).unwrap();
        for (output, mesh) in outputs.iter().zip(&meshes) {
            let cpu = orient_mesh(mesh, options).unwrap();
            assert_eq!(output.triangles, cpu.mesh.triangles());
            assert_eq!(output.provenance, cpu.report.provenance);
        }
    }
    // CPU upload into the same resident layout.
    let cpu = orient_mesh(&meshes[0], options).unwrap();
    let output = pollster::block_on(
        prepared[0]
            .upload_cpu_orientation_resident(&cpu)
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_eq!(output.triangles, cpu.mesh.triangles());
    assert_eq!(output.provenance, cpu.report.provenance);
}
