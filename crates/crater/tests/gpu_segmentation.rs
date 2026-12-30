#![cfg(feature = "gpu-core")]
//! The GPU segmentation partition must equal the CPU's exactly: every
//! triangle's region and seed label, the region count and every edge's
//! traversable flag. Run also with `CRATER_GPU_LIMITS=webgpu-default`.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_segmentation::{
    GpuPreparedSegmentation, GpuSegmentationError, GpuSegmentationPartition,
};
use crater::segmentation::{
    FaceSegmentationSignals, SegmentationCriteria, SegmentationInputPolicy, SegmentationOptions,
    SegmentationSeed, UnseededFacePolicy, segment_mesh, segment_mesh_from_seeds,
};
use crater::{Mesh, MeshAttributes, primitives};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// Runs one request on the GPU and the CPU and requires identical results.
fn check(
    device: &GpuMeshDevice,
    prepared: &mut GpuPreparedSegmentation,
    asset: &crater::gpu_asset::GpuMeshAsset,
    mesh: &Mesh,
    signals: FaceSegmentationSignals<'_>,
    seeds: &[SegmentationSeed],
    options: SegmentationOptions,
    case: &str,
) {
    let _ = device;
    let cpu = if seeds.is_empty() {
        segment_mesh(mesh, signals, options)
    } else {
        segment_mesh_from_seeds(mesh, signals, seeds, options)
    }
    .unwrap_or_else(|error| panic!("{case}: CPU failed: {error}"));
    let mut resident = if seeds.is_empty() {
        prepared.segment_resident(asset, signals, options)
    } else {
        prepared.segment_from_seeds_resident(asset, signals, seeds, options)
    }
    .unwrap_or_else(|error| panic!("{case}: GPU failed: {error}"));
    let traversable = pollster::block_on(resident.download_traversable_edges()).unwrap();
    let partition = pollster::block_on(resident.download()).unwrap();
    let expected = GpuSegmentationPartition::from_segmentation(&cpu, !seeds.is_empty());
    // Both gpu-cpu routes: the GPU emit and (small sets, the default there)
    // the CPU partition.
    for route in [false, true] {
        prepared.set_host_emit_route(route);
        // The host emit path (packed download recorded with the call), twice:
        // the second call packs with the width the first one observed.
        for round in 0..2 {
            let emitted = pollster::block_on(prepared.segment_download(asset, signals, seeds, options))
                .unwrap_or_else(|error| panic!("{case}: GPU emit (route {route}) failed: {error}"));
            assert!(emitted == expected, "{case}: emitted partition differs (route {route}, round {round})");
        }
        // Decoding into reused host buffers of other sizes and contents.
        let mut reused = [GpuSegmentationPartition {
            face_regions: vec![7; expected.face_regions.len() + 5],
            seed_label_indices: vec![3; 2],
            seed_label_values: vec![9; 4],
            region_count: 1234,
        }];
        pollster::block_on(GpuPreparedSegmentation::segment_download_group_into(
            [(&mut *prepared, asset)],
            signals,
            seeds,
            options,
            &mut reused,
        ))
        .unwrap_or_else(|error| panic!("{case}: GPU emit into failed: {error}"));
        assert!(reused[0] == expected, "{case}: partition emitted into reused buffers differs (route {route})");
    }
    let cpu_traversable: Vec<bool> = cpu.edges.iter().map(|edge| edge.traversable).collect();
    assert_eq!(traversable.len(), cpu_traversable.len(), "{case}: edge count");
    if let Some(edge) = (0..traversable.len()).find(|&e| traversable[e] != cpu_traversable[e]) {
        panic!(
            "{case}: edge {edge} {:?} traversable GPU {} CPU {} ({:?})",
            cpu.edges[edge].source_vertices,
            traversable[edge],
            cpu_traversable[edge],
            cpu.edges[edge]
        );
    }
    let regions: Vec<_> = cpu.faces.iter().map(|face| face.region).collect();
    let labels: Vec<_> = cpu.faces.iter().map(|face| face.seed_label).collect();
    if let Some(face) = (0..regions.len()).find(|&f| {
        partition.region(f) != regions[f] || partition.seed_label(f) != labels[f]
    }) {
        panic!(
            "{case}: face {face} GPU region {:?} label {:?}, CPU region {:?} label {:?}; regions GPU {} CPU {}",
            partition.region(face),
            partition.seed_label(face),
            regions[face],
            labels[face],
            partition.region_count,
            cpu.diagnostics.region_count
        );
    }
    assert_eq!(partition.region_count, cpu.diagnostics.region_count, "{case}: region count");
    assert!(partition == expected, "{case}: partition");
    assert_eq!(
        partition.assigned_triangles(),
        cpu.diagnostics.assigned_triangles,
        "{case}: assigned"
    );
}

fn options(criteria: SegmentationCriteria) -> SegmentationOptions {
    SegmentationOptions {
        criteria,
        ..SegmentationOptions::default()
    }
}

fn dihedral(angle: f64) -> SegmentationCriteria {
    SegmentationCriteria {
        max_dihedral_angle_radians: Some(angle),
        ..SegmentationCriteria::default()
    }
}

/// Soup with open, non-manifold, flipped, collapsed and duplicate pieces
/// next to a closed cube.
fn soup() -> Mesh {
    let cube = primitives::cube(1.0).unwrap();
    let mut vertices = cube.vertices().to_vec();
    let mut triangles = cube.triangles().to_vec();
    let base = vertices.len() as u32;
    vertices.extend([
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [4.0, 1.0, 0.3],
        [3.5, 0.5, 1.0],
        [3.5, 0.5, -1.0],
        [5.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
    ]);
    let b = |i: u32| base + i;
    triangles.extend([
        [b(0), b(1), b(2)],
        [b(1), b(3), b(2)],
        // Non-manifold fin on edge (0, 1).
        [b(0), b(1), b(4)],
        [b(1), b(0), b(5)],
        // Flipped neighbor on edge (1, 3).
        [b(1), b(3), b(4)],
        // Collapsed and coincident-corner triangles.
        [b(6), b(6), b(1)],
        [b(6), b(7), b(3)],
        // Duplicate of the first open triangle (reordered corners).
        [b(1), b(2), b(0)],
    ]);
    Mesh::new(vertices, triangles).unwrap()
}

fn grid(width: u32, height: u32, scale: f32, offset: f32) -> Mesh {
    let mut vertices = Vec::new();
    for y in 0..=height {
        for x in 0..=width {
            let z = ((x as f32) * 0.7).sin() * ((y as f32) * 0.5).cos() * 0.4;
            vertices.push([
                x as f32 * scale + offset,
                y as f32 * scale + offset,
                z * scale + offset,
            ]);
        }
    }
    let stride = width + 1;
    let mut triangles = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let a = y * stride + x;
            let d = (y + 1) * stride + x;
            triangles.push([a, a + 1, d + 1]);
            triangles.push([a, d + 1, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

/// `parts` copies of `mesh` side by side, triangles interleaved.
fn copies(mesh: &Mesh, parts: usize) -> Mesh {
    let n = mesh.vertex_count() as u32;
    let mut vertices = Vec::new();
    for part in 0..parts {
        let offset = part as f32 * 3.0;
        vertices.extend(mesh.vertices().iter().map(|&[x, y, z]| [x + offset, y, z]));
    }
    let mut triangles = Vec::new();
    for t in mesh.triangles() {
        for part in 0..parts as u32 {
            triangles.push(t.map(|v| v + part * n));
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn next_random(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 32) as u32
}

fn angles() -> [f64; 9] {
    [
        0.0,
        1.0e-4,
        0.5_f64.to_radians(),
        10.0_f64.to_radians(),
        35.0_f64.to_radians(),
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        179.0_f64.to_radians(),
        std::f64::consts::PI,
    ]
}

#[test]
fn gpu_unseeded_segmentation_matches_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    let meshes = [
        ("deformed sphere", sphere.clone()),
        ("cube", primitives::cube(1.0).unwrap()),
        ("soup", soup()),
        ("tiny grid", grid(30, 20, 1.0e-20, 1.0e-19)),
        ("huge grid", grid(30, 20, 1.0e30, 1.0e31)),
        ("far grid", grid(30, 20, 1.0e-3, 4096.0)),
        ("copies", copies(&primitives::uv_sphere(1.0, 16, 8).unwrap(), 37)),
    ];
    for (name, mesh) in &meshes {
        let asset = device.prepare_mesh(mesh).unwrap();
        let mut prepared = device.prepare_segmentation(&asset).unwrap();
        for angle in angles() {
            check(
                &device,
                &mut prepared,
                &asset,
                mesh,
                FaceSegmentationSignals::default(),
                &[],
                options(dihedral(angle)),
                &format!("{name} dihedral {angle}"),
            );
        }
        check(
            &device,
            &mut prepared,
            &asset,
            mesh,
            FaceSegmentationSignals::default(),
            &[],
            options(SegmentationCriteria::connected_components()),
            &format!("{name} connected"),
        );
    }
}

#[test]
fn gpu_signal_and_material_criteria_match_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let n = sphere.triangle_count();
    let mut state = 0x1234_5678_9abc_def0_u64;
    let materials: Vec<u32> = (0..n).map(|t| (t / 700) as u32 % 3).collect();
    let normals: Vec<[f32; 3]> = sphere
        .vertices()
        .iter()
        .enumerate()
        .map(|(v, &[x, y, z])| {
            if v % 97 == 0 {
                [0.0, 0.0, 0.0]
            } else {
                let length = (x * x + y * y + z * z).sqrt();
                [x / length, y / length * 1.3, z / length]
            }
        })
        .collect();
    let mesh = Mesh::new_with_attributes(
        sphere.vertices().to_vec(),
        sphere.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        Some(materials),
    )
    .unwrap();
    let labels: Vec<u32> = (0..n).map(|t| (t as u32 / 1500) % 4).collect();
    let curvature: Vec<f64> = (0..n)
        .map(|t| match t % 5 {
            0 => 0.0,
            1 => 1.0e-40,
            2 => 1.0e300,
            _ => f64::from(next_random(&mut state) % 1000) * 0.001,
        })
        .collect();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut prepared = device.prepare_segmentation(&asset).unwrap();
    let full = FaceSegmentationSignals {
        curvature: Some(&curvature),
        feature_labels: Some(&labels),
    };
    let criteria = [
        SegmentationCriteria::default(),
        SegmentationCriteria {
            max_shading_normal_angle_radians: Some(5.0_f64.to_radians()),
            ..SegmentationCriteria::default()
        },
        SegmentationCriteria {
            max_shading_normal_angle_radians: Some(0.0),
            max_dihedral_angle_radians: None,
            ..SegmentationCriteria::default()
        },
        SegmentationCriteria {
            max_curvature_difference: Some(0.25),
            ..SegmentationCriteria::default()
        },
        SegmentationCriteria {
            max_curvature_difference: Some(0.0),
            preserve_material_boundaries: false,
            ..SegmentationCriteria::default()
        },
        SegmentationCriteria {
            max_curvature_difference: Some(1.0e300),
            preserve_feature_boundaries: false,
            ..SegmentationCriteria::default()
        },
    ];
    for (index, criteria) in criteria.into_iter().enumerate() {
        for signals in [full, FaceSegmentationSignals::default()] {
            if criteria.max_curvature_difference.is_some() && signals.curvature.is_none() {
                continue;
            }
            check(
                &device,
                &mut prepared,
                &asset,
                &mesh,
                signals,
                &[],
                options(criteria),
                &format!("criteria {index} signals {}", signals.curvature.is_some()),
            );
        }
    }
}

#[test]
fn gpu_seeded_segmentation_matches_cpu_exactly() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    let islands = copies(&primitives::uv_sphere(1.0, 16, 8).unwrap(), 9);
    let meshes = [
        ("deformed sphere", sphere),
        ("islands", islands),
        ("soup", soup()),
        ("cube", primitives::cube(1.0).unwrap()),
        // A small mesh whose BFS runs hundreds of levels deep: several
        // single-workgroup chunks and continued submissions.
        ("strip", grid(400, 2, 0.1, 0.0)),
    ];
    for (name, mesh) in &meshes {
        let n = mesh.triangle_count() as u32;
        let asset = device.prepare_mesh(mesh).unwrap();
        let mut prepared = device.prepare_segmentation(&asset).unwrap();
        let seed_sets: Vec<Vec<SegmentationSeed>> = vec![
            vec![SegmentationSeed {
                source_triangle: 0,
                label: 7,
            }],
            (0..16)
                .map(|i| SegmentationSeed {
                    source_triangle: (i * n / 16).min(n - 1),
                    label: i % 3,
                })
                .collect(),
            // Duplicates, reversed order, equal labels in several places.
            (0..9)
                .rev()
                .flat_map(|i| {
                    let seed = SegmentationSeed {
                        source_triangle: (i * 7 + 3) % n,
                        label: u32::MAX - (i % 2),
                    };
                    [seed, seed]
                })
                .collect(),
            (0..n.min(500))
                .map(|i| SegmentationSeed {
                    source_triangle: (i * 13) % n,
                    label: i % 5,
                })
                .collect(),
        ];
        for (index, seeds) in seed_sets.iter().enumerate() {
            let mut seeds = seeds.clone();
            // Distinct triangles must not carry conflicting labels.
            seeds.sort_by_key(|seed| seed.source_triangle);
            seeds.dedup_by_key(|seed| seed.source_triangle);
            for policy in [
                UnseededFacePolicy::LeaveUnassigned,
                UnseededFacePolicy::AutomaticRegions,
            ] {
                for criteria in [
                    SegmentationCriteria::default(),
                    SegmentationCriteria::connected_components(),
                    dihedral(5.0_f64.to_radians()),
                ] {
                    check(
                        &device,
                        &mut prepared,
                        &asset,
                        mesh,
                        FaceSegmentationSignals::default(),
                        &seeds,
                        SegmentationOptions {
                            criteria,
                            unseeded_face_policy: policy,
                            ..SegmentationOptions::default()
                        },
                        &format!("{name} seeds {index} {policy:?} {criteria:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_segmentation_matches_cpu_on_random_soups() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mut state = 0x517c_c1b7_2722_0a95_u64;
    for case in 0..60 {
        let vertex_count = 3 + next_random(&mut state) as usize % 40;
        let triangle_count = 1 + next_random(&mut state) as usize % 120;
        let vertices = (0..vertex_count)
            .map(|_| {
                std::array::from_fn(|_| {
                    let integer = (next_random(&mut state) % 9) as i32 - 4;
                    integer as f32 * 0.25
                })
            })
            .collect::<Vec<_>>();
        let triangles = (0..triangle_count)
            .map(|_| std::array::from_fn(|_| next_random(&mut state) % vertex_count as u32))
            .collect::<Vec<_>>();
        let mesh = Mesh::new(vertices, triangles).unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut prepared = device.prepare_segmentation(&asset).unwrap();
        for angle in [0.0, std::f64::consts::FRAC_PI_4, std::f64::consts::FRAC_PI_2] {
            check(
                &device,
                &mut prepared,
                &asset,
                &mesh,
                FaceSegmentationSignals::default(),
                &[],
                options(dihedral(angle)),
                &format!("random {case} angle {angle}"),
            );
            let seeds = [
                SegmentationSeed {
                    source_triangle: 0,
                    label: 1,
                },
                SegmentationSeed {
                    source_triangle: (triangle_count / 2) as u32,
                    label: 0,
                },
            ];
            let seeds = if triangle_count == 1 { &seeds[..1] } else { &seeds[..] };
            check(
                &device,
                &mut prepared,
                &asset,
                &mesh,
                FaceSegmentationSignals::default(),
                seeds,
                options(dihedral(angle)),
                &format!("random {case} seeded angle {angle}"),
            );
        }
    }
}

#[test]
fn gpu_segmentation_rejects_like_the_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = primitives::cube(1.0).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut prepared = device.prepare_segmentation(&asset).unwrap();
    let invalid = options(dihedral(4.0));
    assert!(matches!(
        prepared.segment_resident(&asset, FaceSegmentationSignals::default(), invalid),
        Err(GpuSegmentationError::Segmentation(_))
    ));
    let seeds = [
        SegmentationSeed {
            source_triangle: 1,
            label: 1,
        },
        SegmentationSeed {
            source_triangle: 1,
            label: 2,
        },
    ];
    assert!(matches!(
        prepared.segment_from_seeds_resident(
            &asset,
            FaceSegmentationSignals::default(),
            &seeds,
            SegmentationOptions::default()
        ),
        Err(GpuSegmentationError::Segmentation(_))
    ));
    let reject = SegmentationOptions {
        boundary_policy: SegmentationInputPolicy::Reject,
        ..SegmentationOptions::default()
    };
    assert!(matches!(
        prepared.segment_resident(&asset, FaceSegmentationSignals::default(), reject),
        Err(GpuSegmentationError::UnsupportedPolicy { .. })
    ));
    let mut limited = SegmentationOptions::default();
    limited.limits.max_regions = 5;
    let mut resident = prepared
        .segment_resident(&asset, FaceSegmentationSignals::default(), limited)
        .unwrap();
    let cpu = segment_mesh(&mesh, FaceSegmentationSignals::default(), limited).unwrap_err();
    let gpu = pollster::block_on(resident.wait_retain()).unwrap_err();
    assert_eq!(
        format!("{gpu}"),
        format!("{cpu}"),
        "max_regions error must match"
    );
    // The gpu-cpu emit rejects alike on both routes.
    let none = FaceSegmentationSignals::default();
    for route in [false, true] {
        prepared.set_host_emit_route(route);
        assert!(matches!(
            pollster::block_on(prepared.segment_download(&asset, none, &[], invalid)),
            Err(GpuSegmentationError::Segmentation(_))
        ));
        assert!(matches!(
            pollster::block_on(prepared.segment_download(&asset, none, &seeds, SegmentationOptions::default())),
            Err(GpuSegmentationError::Segmentation(_))
        ));
        assert!(matches!(
            pollster::block_on(prepared.segment_download(&asset, none, &[], reject)),
            Err(GpuSegmentationError::UnsupportedPolicy { .. })
        ));
        let gpu = pollster::block_on(prepared.segment_download(&asset, none, &[], limited)).unwrap_err();
        assert_eq!(format!("{gpu}"), format!("{cpu}"), "max_regions error (route {route})");
    }
}

/// Region counts that need 16- and 32-bit packed downloads.
#[test]
fn gpu_segmentation_downloads_wide_region_ids() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = grid(200, 200, 1.0, 0.0);
    let n = mesh.triangle_count() as u32;
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut prepared = device.prepare_segmentation(&asset).unwrap();
    for (name, labels) in [
        ("distinct", (0..n).collect::<Vec<_>>()),
        ("runs of 256", (0..n).map(|i| i / 256).collect()),
        ("runs of 2", (0..n).map(|i| i / 2).collect()),
    ] {
        let signals = FaceSegmentationSignals {
            feature_labels: Some(&labels),
            ..FaceSegmentationSignals::default()
        };
        let criteria = SegmentationCriteria {
            preserve_feature_boundaries: true,
            ..SegmentationCriteria::default()
        };
        check(&device, &mut prepared, &asset, &mesh, signals, &[], options(criteria), name);
    }
}
