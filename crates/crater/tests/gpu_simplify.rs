#![cfg(feature = "gpu-core")]
//! GPU-seeded simplification must equal `simplify_mesh` exactly: every GPU
//! initial priority bit-equals the CPU's `queue_priority`, and every result
//! (mesh and complete report) equals the CPU result. Run also with
//! `CRATER_GPU_LIMITS=webgpu-default`.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_simplify::{GpuSimplifyError, simplify_mesh_seeded};
use crater::{
    Mesh, MeshSimplifyOptions, SimplifyBoundaryPolicy, SimplifyNonManifoldPolicy,
    SimplifyOrientationConflictPolicy, SimplifyPlacement, SimplifySeamPolicy, SimplifyStrategy, primitives,
    simplify_mesh, simplify_reference_edge_costs,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn wavy_grid(w: u32, h: u32, scale: f32) -> Mesh {
    let vertices = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                let z = 0.08 * (u * 9.0).sin() * (v * 7.0).cos() + 0.04 * (u * v * 13.0).sin();
                [u * scale, v * scale, z * scale]
            })
        })
        .collect();
    let mut triangles = Vec::new();
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let a = y * w + x;
            triangles.push([a, a + 1, a + w]);
            triangles.push([a + 1, a + w + 1, a + w]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// A sphere with random jitter, snapped coordinates (many exact ties) and
/// signed zeros.
fn jittered_sphere(seed: u64) -> Mesh {
    let sphere = primitives::deformed_sphere(1.0, 24, 12).unwrap();
    let mut rng = Rng(seed);
    let vertices = sphere
        .vertices()
        .iter()
        .map(|p| {
            p.map(|c| match rng.next() % 4 {
                0 => (c * 8.0).round() / 8.0,
                1 if c == 0.0 => -0.0,
                _ => c + (rng.unit() - 0.5) * 0.01,
            })
        })
        .collect();
    Mesh::new(vertices, sphere.triangles().to_vec()).unwrap()
}

/// A soup with degenerate (collinear, repeated-index, zero-area) facets,
/// duplicate facets, a non-manifold fan, an orientation conflict, coincident
/// vertices and subnormal / very large coordinates.
fn irregular_soup() -> Mesh {
    let tiny = f32::from_bits(0x0000_1000);
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.25],
        [2.0, 0.0, 0.0],
        [0.5, 0.5, 1.0],
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [tiny, tiny * 3.0, 0.0],
        [tiny * 2.0, 0.0, tiny],
        [0.0, tiny * 5.0, tiny * 2.0],
        [1.0e30, -2.0e30, 5.0e29],
        [-1.0e30, 1.0e30, 2.0e30],
        [3.0e30, 1.0e30, -1.0e30],
        [-0.0, 2.0, -0.0],
        [0.5, -0.5, 0.125],
    ];
    let triangles = vec![
        [0, 1, 2],
        [1, 3, 2],
        [1, 4, 3],
        [0, 1, 5],
        [1, 3, 5],
        [1, 5, 4],
        [0, 1, 7],
        [1, 1, 2],
        [0, 4, 7],
        [1, 3, 2],
        [2, 3, 14],
        [6, 2, 14],
        [8, 9, 10],
        [11, 12, 13],
        [0, 15, 1],
        [15, 4, 1],
        [2, 1, 0],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

fn option_sets() -> Vec<MeshSimplifyOptions> {
    let allow_all = MeshSimplifyOptions {
        boundary: SimplifyBoundaryPolicy::Allow,
        non_manifold: SimplifyNonManifoldPolicy::Allow,
        orientation_conflicts: SimplifyOrientationConflictPolicy::Allow,
        material_seams: SimplifySeamPolicy::Allow,
        coincident_index_seams: SimplifySeamPolicy::Allow,
        ..MeshSimplifyOptions::triangle_ratio(0.3)
    };
    vec![
        MeshSimplifyOptions::default(),
        MeshSimplifyOptions::triangle_ratio(0.1),
        MeshSimplifyOptions::triangle_count(7),
        allow_all,
        MeshSimplifyOptions {
            maximum_quadric_error: Some(1.0e-6),
            ..MeshSimplifyOptions::triangle_ratio(0.2)
        },
        // Not seedable: the CPU scores (still equal).
        MeshSimplifyOptions {
            placement: SimplifyPlacement::Unconstrained,
            ..MeshSimplifyOptions::default()
        },
    ]
}

fn fixtures() -> Vec<(&'static str, Mesh)> {
    vec![
        ("cube", primitives::cube(1.0).unwrap()),
        ("sheet", primitives::sheet(2.0).unwrap()),
        ("deformed sphere", primitives::deformed_sphere(1.0, 48, 24).unwrap()),
        ("wavy grid", wavy_grid(24, 17, 1.0)),
        ("large wavy grid", wavy_grid(20, 20, 3.0e29)),
        ("jittered sphere", jittered_sphere(0x5EED)),
        ("irregular soup", irregular_soup()),
    ]
}

fn assert_costs_equal(device: &GpuMeshDevice, name: &str, mesh: &Mesh) {
    let asset = device.prepare_mesh(mesh).unwrap();
    let mut simplifier = device.prepare_simplifier(&asset, mesh).unwrap();
    let seed = pollster::block_on(simplifier.seed_resident(&asset).unwrap().download()).unwrap();
    let reference = simplify_reference_edge_costs(mesh, SimplifyPlacement::EdgeConstrained);
    let gpu: Vec<_> = seed
        .edges()
        .iter()
        .zip(seed.costs())
        .filter(|(edge, _)| edge[0] != edge[1])
        .collect();
    assert_eq!(gpu.len(), reference.len(), "{name}: edge count");
    for (([low, high], cost), ((ref_low, ref_high), expected)) in gpu.into_iter().zip(reference)
    {
        assert_eq!((*low, *high), (ref_low, ref_high), "{name}: edge order");
        let expected = expected.expect("finite inputs always have a priority");
        assert_eq!(
            cost.to_bits(),
            expected.to_bits(),
            "{name}: edge ({low}, {high}) GPU {cost:e} CPU {expected:e}"
        );
    }
    for (edge, cost) in seed.edges().iter().zip(seed.costs()) {
        if edge[0] == edge[1] {
            assert!(cost.is_nan(), "{name}: self edge must stay CPU-scored");
        }
    }
}

#[test]
fn gpu_edge_priorities_bit_equal_the_cpu() {
    let Some(device) = device() else {
        eprintln!("no GPU adapter");
        return;
    };
    for (name, mesh) in fixtures() {
        assert_costs_equal(&device, name, &mesh);
    }
    // The benchmark's Medium sphere and a randomized family.
    assert_costs_equal(
        &device,
        "medium sphere",
        &primitives::deformed_sphere(1.0, 160, 96).unwrap(),
    );
    for seed in 1..=6 {
        assert_costs_equal(&device, "jittered", &jittered_sphere(seed * 0x9E37_79B9));
    }
}

#[test]
fn gpu_seeded_simplification_equals_the_cpu_result() {
    let Some(device) = device() else {
        eprintln!("no GPU adapter");
        return;
    };
    for (name, mesh) in fixtures() {
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut simplifier = device.prepare_simplifier(&asset, &mesh).unwrap();
        for options in option_sets() {
            let expected = simplify_mesh(&mesh, options);
            let overlapped = simplifier.simplify(&asset, options);
            let seed =
                pollster::block_on(simplifier.seed_resident(&asset).unwrap().download()).unwrap();
            let seeded = simplify_mesh_seeded(&mesh, options, &seed);
            match (expected, overlapped, seeded) {
                (Ok(expected), Ok(overlapped), Ok(seeded)) => {
                    assert_eq!(overlapped.mesh, expected.mesh, "{name} {options:?}");
                    assert_eq!(overlapped.report, expected.report, "{name} {options:?}");
                    assert_eq!(seeded.mesh, expected.mesh, "{name} {options:?}");
                    assert_eq!(seeded.report, expected.report, "{name} {options:?}");
                }
                (Err(expected), Err(GpuSimplifyError::Simplify(overlapped)), Err(seeded)) => {
                    assert_eq!(overlapped.to_string(), expected.to_string());
                    assert_eq!(seeded.to_string(), expected.to_string());
                }
                (expected, overlapped, seeded) => panic!(
                    "{name} {options:?}: CPU {:?} GPU {:?} seeded {:?}",
                    expected.map(|r| r.report.achieved_triangle_count),
                    overlapped.map(|r| r.report.achieved_triangle_count),
                    seeded.map(|r| r.report.achieved_triangle_count)
                ),
            }
        }
    }
}

#[test]
fn all_seed_completion_paths_use_the_independent_set_strategy() {
    let Some(device) = device() else {
        eprintln!("no GPU adapter");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut simplifier = device.prepare_simplifier(&asset, &mesh).unwrap();
    let seed = pollster::block_on(simplifier.seed_resident(&asset).unwrap().download()).unwrap();
    let options = MeshSimplifyOptions {
        strategy: SimplifyStrategy::ParallelIndependentSet,
        ..MeshSimplifyOptions::triangle_ratio(0.5)
    };
    let reference_pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let expected = reference_pool.install(|| simplify_mesh(&mesh, options)).unwrap();
    let downloaded = simplify_mesh_seeded(&mesh, options, &seed).unwrap();
    let resident = simplifier.seed_resident(&asset).unwrap().finish_on_cpu(&mesh, options).unwrap();
    let prepared = simplifier.simplify(&asset, options).unwrap();
    for actual in [downloaded, resident, prepared] {
        assert_eq!(actual.mesh.fingerprint(), expected.mesh.fingerprint());
        assert_eq!(actual.mesh, expected.mesh);
        assert_eq!(actual.report, expected.report);
    }
    let options = MeshSimplifyOptions { boundary: SimplifyBoundaryPolicy::Allow, ..options };
    let expected = simplify_mesh(&mesh, options).unwrap_err().to_string();
    assert_eq!(simplify_mesh_seeded(&mesh, options, &seed).unwrap_err().to_string(), expected);
    let resident = simplifier.seed_resident(&asset).unwrap().finish_on_cpu(&mesh, options);
    let prepared = simplifier.simplify(&asset, options);
    for result in [resident, prepared] {
        assert!(matches!(result, Err(GpuSimplifyError::Simplify(error)) if error.to_string() == expected));
    }
}

#[test]
fn gpu_simplifier_rejects_mismatched_and_stale_assets() {
    let Some(device) = device() else {
        eprintln!("no GPU adapter");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 16, 8).unwrap();
    let other = primitives::deformed_sphere(1.0, 16, 9).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    assert!(matches!(
        device.prepare_simplifier(&asset, &other),
        Err(GpuSimplifyError::MeshMismatch)
    ));
    let mut simplifier = device.prepare_simplifier(&asset, &mesh).unwrap();
    // A seed from another mesh's asset does not align: CPU scoring, same result.
    let other_asset = device.prepare_mesh(&other).unwrap();
    let mut other_simplifier = device.prepare_simplifier(&other_asset, &other).unwrap();
    let foreign = pollster::block_on(
        other_simplifier
            .seed_resident(&other_asset)
            .unwrap()
            .download(),
    )
    .unwrap();
    let options = MeshSimplifyOptions::default();
    let expected = simplify_mesh(&mesh, options).unwrap();
    let seeded = simplify_mesh_seeded(&mesh, options, &foreign).unwrap();
    assert_eq!(seeded.mesh, expected.mesh);
    assert_eq!(seeded.report, expected.report);
    assert!(matches!(
        simplifier.seed_resident(&other_asset),
        Err(GpuSimplifyError::StaleAsset)
    ));
    asset.update_positions(0, &[[0.0, 1.5, 0.0]]).unwrap();
    assert!(matches!(
        simplifier.seed_resident(&asset),
        Err(GpuSimplifyError::StaleAsset)
    ));
    assert!(matches!(
        simplifier.simplify(&asset, options),
        Err(GpuSimplifyError::StaleAsset)
    ));
}

#[test]
fn gpu_seed_stays_resident_until_downloaded() {
    let Some(device) = device() else {
        eprintln!("no GPU adapter");
        return;
    };
    let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut simplifier = device.prepare_simplifier(&asset, &mesh).unwrap();
    let edge_count = simplifier.edge_count() as u64;
    let mut resident = simplifier.seed_resident(&asset).unwrap();
    pollster::block_on(resident.wait_retain()).unwrap();
    assert!(resident.cost_buffer().size() >= edge_count * 8);
    assert!(resident.quadric_buffer().size() >= mesh.vertex_count() as u64 * 80);
    let seed = pollster::block_on(resident.download()).unwrap();
    assert_eq!(seed.costs().len() as u64, edge_count);
    // Repeated runs reuse the buffers and stay exact.
    for _ in 0..3 {
        let again =
            pollster::block_on(simplifier.seed_resident(&asset).unwrap().download()).unwrap();
        assert_eq!(again, seed);
    }
}
