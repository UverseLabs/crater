#![cfg(feature = "gpu-core")]
//! `GpuMeshRepair` must return exactly the CPU repair results: every
//! diagnosis field (`diagnose_mesh_repair`), every repaired mesh and report
//! (`repair_mesh`), every lean repair (`lean_repair_mesh`), and the same
//! errors, at native and WebGPU-default limits.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_repair::{GpuMeshRepair, GpuMeshRepairError};
use crater::repair::{
    BoundaryStitchPolicy, DuplicateFacetPolicy, HoleFillPolicy, HoleMaterialPolicy,
    LeanRepairOptions, MeshRepairOptions, RepairResourceLimits, SelfIntersectionPolicy,
    UnfillableHolePolicy, diagnose_mesh_repair, lean_repair_mesh, repair_mesh, repair_mesh_flat,
    repair_mesh_reference,
};
use crater::{
    DegenerateFacePolicy, DuplicateFacePolicy, Mesh, MeshAttributes, VertexWeld,
    WeldAttributePolicy, primitives,
};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// The screen's defective deformed sphere (see `repair-gpu-screen`).
fn defective(segments: u32, rings: u32) -> Mesh {
    let base = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let mut vertices = base.vertices().to_vec();
    let mut triangles = base.triangles().to_vec();
    let k = rings / 2;
    let ring_first = 1 + (k - 1) * segments;
    let copy_first = vertices.len() as u32;
    for segment in 0..segments {
        vertices.push(vertices[(ring_first + segment) as usize]);
    }
    let band_first = (segments + 2 * (k - 1) * segments) as usize;
    for triangle in &mut triangles[band_first..band_first + 2 * segments as usize] {
        for vertex in triangle.iter_mut() {
            if (ring_first..ring_first + segments).contains(vertex) {
                *vertex = copy_first + (*vertex - ring_first);
            }
        }
    }
    let holes = 8usize;
    let count = triangles.len();
    let mut removed = Vec::new();
    for hole in 0..holes {
        let ring = 2 + (hole as u32 * (rings - 6)) / holes as u32;
        let ring = if ring + 1 >= k && ring <= k + 1 { ring + 3 } else { ring };
        let segment = (hole as u32 * 7 + 3) % segments;
        removed.push((segments + 2 * (ring - 1) * segments + 2 * segment) as usize);
    }
    removed.sort_unstable();
    removed.dedup();
    let mut triangles: Vec<[u32; 3]> = (0..count)
        .filter(|index| removed.binary_search(index).is_err())
        .map(|index| triangles[index])
        .collect();
    let original = triangles.len();
    for index in 0..8usize {
        let [a, b, c] = triangles[(index * 7919 + 11) % original];
        triangles.push(if index % 2 == 0 { [b, c, a] } else { [a, c, b] });
    }
    for index in 0..4usize {
        let [a, _, c] = triangles[(index * 104_729 + 5) % original];
        triangles.push([a, a, c]);
    }
    for index in 0..4usize {
        let anchor = vertices[(index * 31 + 7) % base.vertex_count()];
        let p = |scale: f32, shift: [f32; 3]| {
            [
                anchor[0] * scale + shift[0],
                anchor[1] * scale + shift[1],
                anchor[2] * scale + shift[2],
            ]
        };
        let first = vertices.len() as u32;
        vertices.push(p(0.97, [0.0, 0.0, 0.0]));
        vertices.push(p(1.03, [0.004, 0.0, 0.0]));
        vertices.push(p(1.03, [0.0, 0.004, 0.003]));
        triangles.push([first, first + 1, first + 2]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn cube_without_positive_z_face() -> Mesh {
    Mesh::new_with_attributes(
        vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 8]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 8]),
            tex_coords_0: Some(vec![[0.0, 0.0]; 8]),
            colors_0: Some(vec![[1.0, 0.5, 0.0, 1.0]; 8]),
        },
        Some(vec![7, 7, 7, 7, 2, 2, 7, 7, 3, 3]),
    )
    .unwrap()
}

/// The open cube with unwelded copies of two vertices (one at -0.0), a
/// duplicate facet, a repeated-index facet and distinct channels per vertex.
fn cube_with_seams_and_channels() -> Mesh {
    let cube = cube_without_positive_z_face();
    let mut vertices = cube.vertices().to_vec();
    vertices.push([-1.0, -1.0, -1.0]);
    vertices.push([1.0, 1.0, 1.0]);
    vertices.push([-0.0, 0.0, -1.0]);
    vertices.push([0.0, -0.0, -1.0]);
    let mut triangles = cube.triangles().to_vec();
    triangles[3] = [8, 5, 4];
    triangles[7] = [2, 7, 9];
    triangles.push([1, 6, 5]);
    triangles.push([10, 0, 1]);
    triangles.push([11, 11, 3]);
    let count = vertices.len();
    let ramp = |index: usize| index as f32 / count as f32;
    Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: Some((0..count).map(|i| [ramp(i), 0.0, 1.0]).collect()),
            tangents: Some((0..count).map(|i| [1.0, ramp(i), 0.0, 1.0]).collect()),
            tex_coords_0: Some((0..count).map(|i| [ramp(i), 1.0 - ramp(i)]).collect()),
            colors_0: Some((0..count).map(|i| [1.0, ramp(i), 0.0, 1.0]).collect()),
        },
        Some((0..13).map(|t| t as u32 % 4).collect()),
    )
    .unwrap()
}

fn open_bipyramid_with_seam(offset: f32) -> Mesh {
    Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, -1.0, offset],
            [1.0, -1.0, offset],
            [0.0, 1.0, offset],
            [0.0, 0.0, -1.0],
        ],
        vec![
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
            [4, 6, 7],
            [6, 5, 7],
            [5, 4, 7],
        ],
    )
    .unwrap()
}

fn perforated_grid(width: u32, height: u32) -> Mesh {
    let mut vertices = Vec::new();
    for y in 0..=height {
        for x in 0..=width {
            vertices.push([x as f32, y as f32, 0.0]);
        }
    }
    let index = |x: u32, y: u32| y * (width + 1) + x;
    let mut triangles = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if (x + y * 3) % 17 == 0 {
                continue;
            }
            let a = index(x, y);
            let b = index(x + 1, y);
            let c = index(x + 1, y + 1);
            let d = index(x, y + 1);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// Irregular topology: a bowtie fan (two cones sharing an apex), a three
/// facet fin, repeated-index and collinear facets, an unreferenced vertex,
/// a coincident-position duplicate with distinct indices and negative zero.
fn irregular() -> Mesh {
    let mut vertices = vec![[0.0, 0.0, 0.0]];
    let mut triangles = Vec::new();
    for (cone, height) in [(0u32, 1.0f32), (1, -1.0)] {
        let first = vertices.len() as u32;
        for step in 0..6 {
            let angle = step as f32 * std::f32::consts::TAU / 6.0;
            vertices.push([angle.cos(), angle.sin() + 3.0 * cone as f32, height]);
        }
        for step in 0..6u32 {
            triangles.push([0, first + step, first + (step + 1) % 6]);
        }
    }
    let fin = vertices.len() as u32;
    vertices.extend([
        [5.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        [5.5, 1.0, 0.0],
        [5.5, -1.0, 0.0],
        [5.5, 0.0, 1.0],
    ]);
    triangles.push([fin, fin + 1, fin + 2]);
    triangles.push([fin + 1, fin, fin + 3]);
    triangles.push([fin, fin + 1, fin + 4]);
    triangles.push([fin, fin, fin + 2]);
    let line = vertices.len() as u32;
    vertices.extend([[8.0, 0.0, 0.0], [9.0, 0.0, 0.0], [10.0, 0.0, 0.0]]);
    triangles.push([line, line + 1, line + 2]);
    vertices.push([20.0, 20.0, 20.0]);
    let twin = vertices.len() as u32;
    vertices.extend([[-0.0, 7.0, 0.0], [1.0, 7.0, 0.0], [0.0, 8.0, 0.0]]);
    vertices.extend([[0.0, 7.0, -0.0], [1.0, 7.0, 0.0], [0.0, 8.0, 0.0]]);
    triangles.push([twin, twin + 1, twin + 2]);
    triangles.push([twin + 4, twin + 5, twin + 3]);
    triangles.push([twin + 3, twin + 5, twin + 4]);
    Mesh::new(vertices, triangles).unwrap()
}

/// Triangle soup with proper crossings, coplanar overlaps in an axis plane
/// and in a tilted plane (whose coplanarity no f32 filter can certify),
/// shared-vertex and shared-edge contacts, T-junctions and slivers.
fn contacts() -> Mesh {
    let mut state = 0x2545_f491_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state % 1000) as f32 / 1000.0
    };
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    // Random triangles in a unit box.
    for _ in 0..80 {
        let first = vertices.len() as u32;
        for _ in 0..3 {
            vertices.push([next(), next(), next()]);
        }
        triangles.push([first, first + 1, first + 2]);
    }
    // Triangles sharing a vertex or an edge with earlier ones.
    for index in 0..40u32 {
        let first = vertices.len() as u32;
        vertices.push([next(), next(), next()]);
        vertices.push([next(), next(), next()]);
        let base = 3 * (index % 80);
        if index % 2 == 0 {
            triangles.push([base, first, first + 1]);
        } else {
            triangles.push([base, base + 1, first]);
        }
    }
    // Coplanar overlaps in z = 0.25 and in the tilted plane x + y + z = 1,
    // sharing some vertices.
    for plane in 0..2 {
        let first = vertices.len() as u32;
        for step in 0..12 {
            let (u, v) = (next(), next());
            let point = if plane == 0 {
                [u, v, 0.25]
            } else {
                let (u, v) = (u * 0.5, v * 0.5);
                [u, v, 1.0 - u - v]
            };
            vertices.push(point);
            let _ = step;
        }
        for index in 0..10u32 {
            triangles.push([first + index, first + index + 1, first + (index + 5) % 12]);
        }
    }
    // A T-junction: a vertex on the open edge of another triangle.
    let first = vertices.len() as u32;
    vertices.extend([
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [2.5, 1.0, 0.0],
        [2.5, 0.0, 0.0],
        [2.5, -1.0, 0.5],
        [2.7, -1.0, -0.5],
    ]);
    triangles.push([first, first + 1, first + 2]);
    triangles.push([first + 3, first + 4, first + 5]);
    Mesh::new(vertices, triangles).unwrap()
}

/// `mesh` with every coordinate multiplied by `factor` (outside the range
/// the GPU filters certify for large or tiny factors).
fn scaled(mesh: &Mesh, factor: f32) -> Mesh {
    Mesh::new(
        mesh.vertices().iter().map(|point| point.map(|value| value * factor)).collect(),
        mesh.triangles().to_vec(),
    )
    .unwrap()
}

/// `mesh` with a second copy of every `step`-th triangle appended (a
/// doubled surface for `step` 1): duplicate removal then touches a large
/// part of the mesh.
fn with_doubled_triangles(mesh: &Mesh, step: usize) -> Mesh {
    let mut triangles = mesh.triangles().to_vec();
    for (index, &[a, b, c]) in mesh.triangles().iter().enumerate().step_by(step) {
        triangles.push(if index % 2 == 0 { [b, c, a] } else { [a, c, b] });
    }
    Mesh::new(mesh.vertices().to_vec(), triangles).unwrap()
}

fn fixtures() -> Vec<(&'static str, Mesh)> {
    vec![
        ("defective 32x16", defective(32, 16)),
        ("defective 32x16, every triangle doubled", with_doubled_triangles(&defective(32, 16), 1)),
        ("defective 72x40, every tenth triangle doubled", with_doubled_triangles(&defective(72, 40), 10)),
        ("defective 72x40, every hundredth triangle doubled", with_doubled_triangles(&defective(72, 40), 100)),
        ("sphere, every triangle doubled", with_doubled_triangles(&primitives::deformed_sphere(1.0, 24, 12).unwrap(), 1)),
        ("defective 72x40", defective(72, 40)),
        ("sphere", primitives::deformed_sphere(1.0, 24, 12).unwrap()),
        ("cube without face", cube_without_positive_z_face()),
        ("cube with seams and channels", cube_with_seams_and_channels()),
        ("bipyramid seam", open_bipyramid_with_seam(0.0)),
        ("bipyramid offset seam", open_bipyramid_with_seam(0.01)),
        ("perforated grid", perforated_grid(9, 7)),
        ("irregular", irregular()),
        ("contacts", contacts()),
        ("contacts huge", scaled(&contacts(), 1.0e31)),
        ("contacts tiny", scaled(&contacts(), 1.0e-32)),
        ("contacts mixed", {
            let mut mesh = contacts();
            let mut vertices = mesh.vertices().to_vec();
            vertices[0] = [1.0e-35, 0.5, 0.5];
            mesh = Mesh::new(vertices, mesh.triangles().to_vec()).unwrap();
            mesh
        }),
    ]
}

fn repair_options() -> Vec<MeshRepairOptions> {
    let fill = HoleFillPolicy::PlanarEarClipping {
        max_edges_per_hole: 64,
        material: HoleMaterialPolicy::MajorityBoundary,
        unfillable: UnfillableHolePolicy::Preserve,
    };
    vec![
        MeshRepairOptions::default(),
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
            hole_fill: fill,
            duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
            ..MeshRepairOptions::default()
        },
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::WithinDistance { max_distance: 0.05 },
            hole_fill: fill,
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
        // No fill: the after diagnosis is the stitch's (counts-only) cached
        // one, whose host scalars are completed on that cache hit.
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
            hole_fill: HoleFillPolicy::Disabled,
            duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
        MeshRepairOptions {
            hole_fill: HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: 4,
                material: HoleMaterialPolicy::RejectMixed,
                unfillable: UnfillableHolePolicy::Reject,
            },
            ..MeshRepairOptions::default()
        },
        MeshRepairOptions {
            duplicate_facets: DuplicateFacetPolicy::Reject,
            ..MeshRepairOptions::default()
        },
        MeshRepairOptions {
            self_intersections: SelfIntersectionPolicy::Reject,
            ..MeshRepairOptions::default()
        },
    ]
}

fn limit_variants() -> Vec<RepairResourceLimits> {
    vec![
        RepairResourceLimits::default(),
        RepairResourceLimits {
            max_boundary_edges: 3,
            ..RepairResourceLimits::default()
        },
        RepairResourceLimits {
            max_candidate_pairs: 40,
            ..RepairResourceLimits::default()
        },
        RepairResourceLimits {
            max_self_intersections: 2,
            ..RepairResourceLimits::default()
        },
        RepairResourceLimits {
            max_candidate_pairs: 40,
            max_self_intersections: 2,
            ..RepairResourceLimits::default()
        },
    ]
}

fn lean_options() -> Vec<LeanRepairOptions> {
    let trueform = LeanRepairOptions::trueform_equivalent();
    let mut options = vec![trueform];
    for limits in limit_variants() {
        options.push(LeanRepairOptions { limits, ..trueform });
    }
    options.push(LeanRepairOptions {
        cleanup: crater::MeshCleanupOptions {
            duplicate_faces: DuplicateFacePolicy::SameWinding,
            ..trueform.cleanup
        },
        ..trueform
    });
    options.push(LeanRepairOptions {
        cleanup: crater::MeshCleanupOptions {
            weld: VertexWeld::Disabled,
            degenerate_faces: DegenerateFacePolicy::Keep,
            ..trueform.cleanup
        },
        ..trueform
    });
    // CPU-only cleanup modes take the host path.
    options.push(LeanRepairOptions {
        cleanup: crater::MeshCleanupOptions {
            weld: VertexWeld::Epsilon { distance: 1.0e-3 },
            weld_attributes: WeldAttributePolicy::KeepRepresentative,
            ..trueform.cleanup
        },
        ..trueform
    });
    options.push(LeanRepairOptions {
        limits: RepairResourceLimits {
            max_triangles: 2,
            ..RepairResourceLimits::default()
        },
        ..trueform
    });
    options
}

fn check_lean(repair: &mut GpuMeshRepair, name: &str, mesh: &Mesh) {
    for options in lean_options() {
        let cpu = lean_repair_mesh(mesh, options);
        let mut cleanup = repair.device().prepare_mesh_cleanup(mesh).unwrap();
        let gpu = pollster::block_on(async {
            let pending = repair.lean_repair_resident(&mut cleanup, options).await?;
            pending.wait_resident()?;
            pending.download().await
        });
        match (cpu, gpu) {
            (Ok(cpu), Ok(gpu)) => assert_eq!(gpu, cpu, "{name} lean {options:?}"),
            (Err(cpu), Err(GpuMeshRepairError::Repair(gpu))) => {
                assert_eq!(gpu, cpu, "{name} lean {options:?}")
            }
            (cpu, gpu) => panic!("{name} lean {options:?}: {cpu:?} vs {gpu:?}"),
        }
    }
}

fn check_all(repair: &mut GpuMeshRepair) {
    for (name, mesh) in fixtures() {
        check_lean(repair, name, &mesh);
        for limits in limit_variants() {
            for policy in [
                SelfIntersectionPolicy::Disabled,
                SelfIntersectionPolicy::Diagnose,
            ] {
                let cpu = diagnose_mesh_repair(&mesh, policy, limits);
                let gpu = pollster::block_on(repair.diagnose(&mesh, policy, limits));
                if policy == SelfIntersectionPolicy::Diagnose && limits == RepairResourceLimits::default() {
                    eprintln!("{name}: host pairs {}", repair.host_pair_decisions());
                }
                match (cpu, gpu) {
                    (Ok(cpu), Ok(gpu)) => assert_eq!(gpu, cpu, "{name} {policy:?} {limits:?}"),
                    (Err(cpu), Err(GpuMeshRepairError::Repair(gpu))) => {
                        assert_eq!(gpu, cpu, "{name} {policy:?} {limits:?}")
                    }
                    (cpu, gpu) => panic!("{name} {policy:?} {limits:?}: {cpu:?} vs {gpu:?}"),
                }
            }
        }
        for options in repair_options() {
            let cpu = repair_mesh(&mesh, options);
            // The CPU repair (derived stitch diagnoses) equals the literal
            // pipeline, which diagnoses the whole mesh every time.
            match (&cpu, repair_mesh_reference(&mesh, options)) {
                (Ok(cpu), Ok(reference)) => {
                    assert_eq!(cpu.mesh, reference.mesh, "{name} reference {options:?}");
                    assert_eq!(cpu.report, reference.report, "{name} reference {options:?}");
                }
                (Err(cpu), Err(reference)) => assert_eq!(cpu, &reference, "{name} reference {options:?}"),
                (cpu, reference) => panic!("{name} reference {options:?}: {cpu:?} vs {reference:?}"),
            }
            let gpu = pollster::block_on(repair.repair(&mesh, options));
            match (&cpu, gpu) {
                (Ok(cpu), Ok(gpu)) => {
                    assert_eq!(gpu.mesh, cpu.mesh, "{name} {options:?}");
                    assert_eq!(gpu.report, cpu.report, "{name} {options:?}");
                }
                (Err(cpu), Err(GpuMeshRepairError::Repair(gpu))) => {
                    assert_eq!(&gpu, cpu, "{name} {options:?}")
                }
                (cpu, gpu) => panic!("{name} {options:?}: {cpu:?} vs {gpu:?}"),
            }
            // The flat report: GPU equals CPU, and it expands to the
            // `repair_mesh` result (or fails with the same error).
            let cpu_flat = repair_mesh_flat(&mesh, options);
            let gpu_flat = pollster::block_on(repair.repair_flat(&mesh, options));
            match (cpu, cpu_flat, gpu_flat) {
                (Ok(cpu), Ok(cpu_flat), Ok(gpu_flat)) => {
                    assert_eq!(gpu_flat.mesh, cpu_flat.mesh, "{name} flat {options:?}");
                    assert_eq!(gpu_flat.report, cpu_flat.report, "{name} flat {options:?}");
                    let expanded = gpu_flat.into_result();
                    assert_eq!(expanded.mesh, cpu.mesh, "{name} expanded {options:?}");
                    assert_eq!(expanded.report, cpu.report, "{name} expanded {options:?}");
                }
                (Err(cpu), Err(cpu_flat), Err(GpuMeshRepairError::Repair(gpu_flat))) => {
                    assert_eq!(cpu_flat, cpu, "{name} flat {options:?}");
                    assert_eq!(gpu_flat, cpu, "{name} flat {options:?}");
                }
                (cpu, cpu_flat, gpu_flat) => {
                    panic!("{name} flat {options:?}: {cpu:?} vs {cpu_flat:?} vs {gpu_flat:?}")
                }
            }
        }
    }
}

#[test]
fn gpu_repair_matches_cpu_at_native_and_webgpu_default_limits() {
    for mode in [None, Some("webgpu-default")] {
        // SAFETY: the only test in this binary; no other thread reads the
        // environment while the device is requested.
        unsafe {
            match mode {
                Some(value) => std::env::set_var("CRATER_GPU_LIMITS", value),
                None => std::env::remove_var("CRATER_GPU_LIMITS"),
            }
        }
        let Some(device) = device() else {
            eprintln!("no GPU adapter");
            return;
        };
        let mut repair = device.mesh_repair().unwrap();
        // Every fixture is small: first with the small-mesh CPU path off, so
        // that every repair diagnoses on the GPU.
        let cpu_below = repair.cpu_below_triangles();
        repair.set_cpu_below_triangles(0);
        check_all(&mut repair);
        assert_eq!(repair.cpu_repair_count(), 0);
        let (gpu, cached) = repair.diagnosis_counts();
        assert!(gpu > 0 && cached > 0, "{gpu} GPU and {cached} cached diagnoses");
        assert!(repair.gpu_remap_count() > 0, "no stitch renumbered the resident triangles");
        let derived = repair.derived_diagnosis_count();
        assert!(derived > 0, "no stitch diagnosis was derived from the one before the removal");
        let derived_stitches = repair.derived_stitch_diagnosis_count();
        assert!(derived_stitches > 0, "no diagnosis of a stitched candidate was derived");
        assert!(derived > derived_stitches, "no diagnosis after duplicate removal was derived");
        // Again with the cutoff of the derivation at its relative part
        // alone (no floor), so that the duplicate-heavy fixtures are past
        // it, by their removed triangles alone (every triangle or every
        // tenth doubled) or by the triangles near those, after the scan
        // (every hundredth): their diagnosis after the removal runs on the
        // GPU.
        let (divisor, floor) = repair.derive_cutoff();
        assert!(divisor >= 2, "{divisor}");
        let declined = repair.declined_derivation_count();
        repair.set_derive_cutoff(divisor, 0);
        check_all(&mut repair);
        assert!(
            repair.declined_derivation_count() >= declined + 4,
            "the cutoff declined {} derivations",
            repair.declined_derivation_count() - declined
        );
        // Again with every pipeline hint checked against the exact
        // comparison of both meshes, and every derived diagnosis against
        // the whole-mesh GPU diagnosis of the same mesh.
        // The cutoff of the derivation is lifted here, so the duplicate-heavy
        // fixtures are derived too and checked like the others.
        repair.set_hint_verification(true);
        repair.set_derive_cutoff(0, 0);
        let (declined, derived) =
            (repair.declined_derivation_count(), repair.derived_diagnosis_count());
        let before_verified = repair.diagnosis_counts().0;
        check_all(&mut repair);
        assert_eq!(repair.hint_mismatch_count(), 0, "a pipeline hint or derived diagnosis was wrong");
        assert_eq!(repair.declined_derivation_count(), declined, "the lifted cutoff declined");
        assert!(repair.derived_diagnosis_count() > derived);
        assert!(repair.derived_stitch_diagnosis_count() > derived_stitches);
        repair.set_derive_cutoff(divisor, floor);
        assert!(
            repair.diagnosis_counts().0 - before_verified > gpu,
            "the verified pass diagnosed less on the GPU"
        );
        // Again with every triangle upload packed (two words per triangle,
        // unpacked on the GPU), which the small fixtures do not reach.
        assert_eq!(repair.packed_upload_count(), 0);
        repair.set_hint_verification(false);
        repair.set_pack_min_triangles(1);
        check_all(&mut repair);
        assert!(repair.packed_upload_count() > 0, "no upload was packed");
        // Again with every repair on the small-mesh CPU path (the diagnoses
        // and lean repairs of this pass stay on the GPU), then with the
        // default threshold.
        let diagnosed = repair.diagnosis_counts().0;
        repair.set_cpu_below_triangles(usize::MAX);
        check_all(&mut repair);
        let on_cpu = repair.cpu_repair_count();
        assert!(on_cpu > 0, "no repair ran on the CPU path");
        assert!(repair.diagnosis_counts().0 - diagnosed < gpu, "repairs still diagnosed on the GPU");
        repair.set_cpu_below_triangles(cpu_below);
        check_all(&mut repair);
        if cpu_below == 0 {
            assert_eq!(repair.cpu_repair_count(), on_cpu);
        }
    }
}

#[test]
fn complete_lean_boundary_paths() {
    use crater::gpu_repair::GpuCompleteLeanRepair;
    let Some(device) = device() else { return; };
    let mut repair = device.mesh_repair().unwrap();
    let irregular = Mesh::new(
        vec![[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.]],
        vec![[0,1,2],[0,3,4]],
    ).unwrap();
    let components = 43u32;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for i in 0..components {
        let x = (2*i) as f32;
        vertices.extend([[x,0.,0.],[x+1.,0.,0.],[x,1.,0.]]);
        triangles.push([3*i+2,3*i+1,3*i]);
    }
    let large_boundary = Mesh::new(vertices, triangles).unwrap();
    let closed = primitives::deformed_sphere(1.0, 12, 6).unwrap();
    for (name, mesh, expected_device) in [
        ("closed", closed, true),
        ("irregular", irregular, false),
        ("129 boundary edges", large_boundary, false),
        ("attributes", cube_without_positive_z_face(), false),
        ("defective", defective(32, 16), true),
    ] {
        let mut cleanup = device.prepare_mesh_cleanup(&mesh).unwrap();
        for bound in [usize::MAX, 2] {
            let options = LeanRepairOptions {
                limits: RepairResourceLimits { max_boundary_edges: bound, ..Default::default() },
                ..Default::default()
            };
            let expected = lean_repair_mesh(&mesh, options);
            let got = pollster::block_on(async {
                let result = repair.lean_repair_resident(&mut cleanup, options).await?.complete().await?;
                assert_eq!(matches!(&result, GpuCompleteLeanRepair::Resident(_)), expected_device, "{name}");
                result.download().await
            });
            match (expected, got) {
                (Ok(a), Ok(b)) => assert_eq!(a,b,"{name}"),
                (Err(a),Err(GpuMeshRepairError::Repair(b))) => assert_eq!(a,b,"{name}"),
                other => panic!("{name}: {other:?}"),
            }
        }
    }
}
