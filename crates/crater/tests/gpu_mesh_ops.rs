#![cfg(feature = "gpu-core")]

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crater::gpu_asset::GpuMeshDevice;
use crater::{
    GpuMeshCopyEngine, GpuMeshCopyError, GpuMeshCopyInstance, GpuMeshCopyOptions,
    GpuReflectionWinding, Mat4, Mesh, MeshAttributes, MeshInstance, MeshOpsLimits,
    MeshSubdivisionOptions, Vec3, VertexIndexingPolicy, concatenate_mesh_instances,
    extract_mesh_triangles, subdivide_mesh,
};

fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(crater::gpu_asset::GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

fn attributed_soup(offset: f32) -> Mesh {
    Mesh::new_with_attributes(
        vec![
            [offset, 0.0, 0.0],
            [offset + 1.0, 0.0, 0.0],
            [offset, 1.0, 0.0],
            [offset, 0.0, 1.0],
            [offset + 2.0, 2.0, 2.0],
        ],
        vec![[0, 1, 2], [0, 3, 1], [0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 5]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 5]),
            tex_coords_0: Some((0..5).map(|index| [index as f32 / 5.0, 0.25]).collect()),
            colors_0: Some(
                (0..5)
                    .map(|index| [1.0, index as f32 / 5.0, 0.0, 1.0])
                    .collect(),
            ),
        },
        Some(vec![7, 11, 13]),
    )
    .unwrap()
}

fn assert_mesh_close(expected: &Mesh, actual: &Mesh) {
    assert_eq!(expected.triangles(), actual.triangles());
    assert_eq!(expected.triangle_materials(), actual.triangle_materials());
    assert_eq!(expected.vertex_count(), actual.vertex_count());
    for (expected, actual) in expected.vertices().iter().zip(actual.vertices()) {
        for axis in 0..3 {
            assert!((expected[axis] - actual[axis]).abs() <= 2.0e-5);
        }
    }
    let expected_attributes = expected.attributes();
    let actual_attributes = actual.attributes();
    for (expected, actual) in expected_attributes
        .normals
        .as_ref()
        .unwrap()
        .iter()
        .zip(actual_attributes.normals.as_ref().unwrap())
    {
        for axis in 0..3 {
            assert!((expected[axis] - actual[axis]).abs() <= 2.0e-5);
        }
    }
    for (expected, actual) in expected_attributes
        .tangents
        .as_ref()
        .unwrap()
        .iter()
        .zip(actual_attributes.tangents.as_ref().unwrap())
    {
        for axis in 0..4 {
            assert!((expected[axis] - actual[axis]).abs() <= 2.0e-5);
        }
    }
    assert_eq!(
        expected_attributes.tex_coords_0,
        actual_attributes.tex_coords_0
    );
    assert_eq!(expected_attributes.colors_0, actual_attributes.colors_0);
}

#[test]
fn resident_gpu_preserve_vertex_subset_and_concatenation_match_cpu() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let first = attributed_soup(0.0);
    let second = attributed_soup(4.0);
    let first_subset = extract_mesh_triangles(
        &first,
        &[2, 0, 2],
        crater::MeshSubsetOptions {
            vertex_indexing: VertexIndexingPolicy::Preserve,
            ..Default::default()
        },
    )
    .unwrap();
    let first_transform = Mat4::from_translation(Vec3::new(2.0, -1.0, 0.5))
        * Mat4::from_scale(Vec3::new(-1.0, 2.0, 0.5));
    let second_transform = Mat4::from_rotation_z(0.37);
    let expected = concatenate_mesh_instances(
        &[
            MeshInstance::with_transform(&first_subset.mesh, first_transform),
            MeshInstance::with_transform(&second, second_transform),
        ],
        Default::default(),
    )
    .unwrap();

    let first_asset = device.prepare_mesh(&first).unwrap();
    let second_asset = device.prepare_mesh(&second).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let resident = engine
        .copy_instances_resident(
            &[
                GpuMeshCopyInstance::subset(&first_asset, first_transform, &[2, 0, 2]),
                GpuMeshCopyInstance::all(&second_asset, second_transform),
            ],
            Default::default(),
        )
        .unwrap();
    assert!(resident.resident_bytes() > 0);
    let downloaded = pollster::block_on(resident.download()).unwrap();
    assert_mesh_close(&expected.mesh, &downloaded.mesh);
    assert_eq!(downloaded.maps.vertex_offsets, vec![0, 5, 10]);
    assert_eq!(downloaded.maps.triangle_offsets, vec![0, 3, 6]);
    assert_eq!(
        downloaded
            .maps
            .output_triangle_sources
            .iter()
            .map(|source| (source.input, source.element))
            .collect::<Vec<_>>(),
        vec![(0, 2), (0, 0), (0, 2), (1, 0), (1, 1), (1, 2)]
    );
}

#[test]
fn reflected_geometric_orientation_is_explicit_and_provenance_stays_stable() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = attributed_soup(0.0);
    let asset = device.prepare_mesh(&mesh).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let transform = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let resident = engine
        .copy_instances_resident(
            &[GpuMeshCopyInstance::all(&asset, transform)],
            GpuMeshCopyOptions {
                reflection_winding: GpuReflectionWinding::PreserveGeometricOrientation,
                ..Default::default()
            },
        )
        .unwrap();
    let downloaded = pollster::block_on(resident.download()).unwrap();
    for (source, output) in mesh.triangles().iter().zip(downloaded.mesh.triangles()) {
        assert_eq!(*output, [source[0], source[2], source[1]]);
    }
    assert_eq!(
        downloaded
            .maps
            .output_triangle_sources
            .iter()
            .map(|source| source.element)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
}

#[test]
fn candidate_rejects_compaction_and_channel_mismatch_instead_of_dropping_semantics() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let attributed = attributed_soup(0.0);
    let plain = Mesh::new(
        attributed.vertices().to_vec(),
        attributed.triangles().to_vec(),
    )
    .unwrap();
    let attributed_asset = device.prepare_mesh(&attributed).unwrap();
    let plain_asset = device.prepare_mesh(&plain).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    // Compact indexing numbers the vertices of one instance (a subset).
    assert!(matches!(
        engine.copy_instances_resident(
            &[
                GpuMeshCopyInstance::all(&attributed_asset, Mat4::IDENTITY),
                GpuMeshCopyInstance::all(&attributed_asset, Mat4::IDENTITY),
            ],
            GpuMeshCopyOptions {
                vertex_indexing: VertexIndexingPolicy::Compact,
                ..Default::default()
            },
        ),
        Err(GpuMeshCopyError::UnsupportedVertexIndexing { .. })
    ));
    assert!(matches!(
        engine.copy_instances_resident(
            &[
                GpuMeshCopyInstance::all(&attributed_asset, Mat4::IDENTITY),
                GpuMeshCopyInstance::all(&plain_asset, Mat4::IDENTITY),
            ],
            Default::default(),
        ),
        Err(GpuMeshCopyError::IncompatibleChannelLayout { .. })
    ));
}

#[test]
fn resident_midpoint_subdivision_matches_rich_non_manifold_cpu_result() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = attributed_soup(0.0);
    let expected = subdivide_mesh(&mesh, MeshSubdivisionOptions::default()).unwrap();
    assert!(expected.report.topology_before.non_manifold_edges > 0);
    let asset = device.prepare_mesh(&mesh).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let mut plan = engine
        .prepare_midpoint_subdivision(&asset, Default::default())
        .unwrap();
    assert_eq!(plan.vertex_count(), expected.mesh.vertex_count());
    assert_eq!(plan.triangle_count(), expected.mesh.triangle_count());
    assert_eq!(
        plan.source_edges(),
        expected
            .report
            .edge_provenance
            .iter()
            .map(|entry| entry.source_edge)
            .collect::<Vec<_>>()
    );
    assert!(plan.resident_bytes() > 0);

    let resident = plan.subdivide_resident().unwrap();
    assert_eq!(resident.vertex_count(), expected.mesh.vertex_count());
    assert_eq!(resident.triangle_count(), expected.mesh.triangle_count());
    assert!(resident.resident_bytes() > 0);
    assert!(resident.normal_buffer().is_some());
    assert!(resident.tangent_buffer().is_some());
    assert!(resident.tex_coord_0_buffer().is_some());
    assert!(resident.color_0_buffer().is_some());
    assert!(resident.triangle_material_buffer().is_some());
    let downloaded = pollster::block_on(resident.download()).unwrap();
    assert_mesh_close(&expected.mesh, &downloaded.mesh);
    assert_eq!(
        downloaded.vertex_origins,
        expected
            .report
            .vertex_provenance
            .iter()
            .map(|entry| entry.origin)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        downloaded.triangle_provenance,
        expected.report.triangle_provenance
    );

    let uploaded = plan.upload_cpu_result_resident(&expected).unwrap();
    let uploaded = pollster::block_on(uploaded.download()).unwrap();
    assert_mesh_close(&expected.mesh, &uploaded.mesh);
    assert_eq!(
        uploaded.vertex_origins,
        expected
            .report
            .vertex_provenance
            .iter()
            .map(|entry| entry.origin)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        uploaded.triangle_provenance,
        expected.report.triangle_provenance
    );
}

#[test]
fn resident_midpoint_subdivision_copies_attributed_self_edges_exactly() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let tiny = f32::from_bits(7);
    let mesh = Mesh::new_with_attributes(
        vec![[tiny, -tiny, tiny], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 0, 1]],
        MeshAttributes {
            normals: Some(vec![[2.0, -3.0, 4.0], [0.0; 3], [0.0; 3]]),
            tangents: Some(vec![[5.0, 6.0, -7.0, 0.25], [0.0; 4], [0.0; 4]]),
            tex_coords_0: Some(vec![[tiny, -tiny], [0.0; 2], [0.0; 2]]),
            colors_0: Some(vec![[tiny, -tiny, tiny, -tiny], [0.0; 4], [0.0; 4]]),
        },
        Some(vec![23]),
    )
    .unwrap();
    let expected = subdivide_mesh(&mesh, MeshSubdivisionOptions::default()).unwrap();
    let self_edge_output = expected
        .report
        .vertex_provenance
        .iter()
        .find(|entry| entry.origin == crater::SubdivisionVertexOrigin::SourceEdge([0, 0]))
        .unwrap()
        .output_vertex as usize;
    let asset = device.prepare_mesh(&mesh).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let mut plan = engine
        .prepare_midpoint_subdivision(&asset, Default::default())
        .unwrap();
    let downloaded = pollster::block_on(plan.subdivide_resident().unwrap().download()).unwrap();

    assert_eq!(
        downloaded.mesh.vertices()[self_edge_output],
        mesh.vertices()[0]
    );
    let expected_attributes = mesh.attributes();
    let actual_attributes = downloaded.mesh.attributes();
    assert_eq!(
        actual_attributes.normals.as_ref().unwrap()[self_edge_output],
        expected_attributes.normals.as_ref().unwrap()[0]
    );
    assert_eq!(
        actual_attributes.tangents.as_ref().unwrap()[self_edge_output],
        expected_attributes.tangents.as_ref().unwrap()[0]
    );
    assert_eq!(
        actual_attributes.tex_coords_0.as_ref().unwrap()[self_edge_output],
        expected_attributes.tex_coords_0.as_ref().unwrap()[0]
    );
    assert_eq!(
        actual_attributes.colors_0.as_ref().unwrap()[self_edge_output],
        expected_attributes.colors_0.as_ref().unwrap()[0]
    );
    assert_eq!(expected.mesh.triangles(), downloaded.mesh.triangles());
    assert_eq!(
        expected.mesh.triangle_materials(),
        downloaded.mesh.triangle_materials()
    );
}

#[test]
fn resident_midpoint_subdivision_preserves_open_degenerate_index_soup() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 2.0, 2.0],
        ],
        vec![[0, 0, 1], [0, 1, 2], [0, 1, 2]],
    )
    .unwrap();
    let expected = subdivide_mesh(&mesh, MeshSubdivisionOptions::default()).unwrap();
    assert!(expected.report.topology_before.boundary_edges > 0);
    assert!(expected.report.topology_before.degenerate_triangles > 0);
    let asset = device.prepare_mesh(&mesh).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let mut plan = engine
        .prepare_midpoint_subdivision(&asset, Default::default())
        .unwrap();
    let resident = plan.subdivide_resident().unwrap();
    assert!(resident.normal_buffer().is_none());
    assert!(resident.tangent_buffer().is_none());
    assert!(resident.tex_coord_0_buffer().is_none());
    assert!(resident.color_0_buffer().is_none());
    assert!(resident.triangle_material_buffer().is_none());
    let downloaded = pollster::block_on(resident.download()).unwrap();
    assert_eq!(expected.mesh.vertices(), downloaded.mesh.vertices());
    assert_eq!(expected.mesh.triangles(), downloaded.mesh.triangles());
    assert_eq!(
        downloaded.vertex_origins,
        expected
            .report
            .vertex_provenance
            .iter()
            .map(|entry| entry.origin)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        downloaded.triangle_provenance,
        expected.report.triangle_provenance
    );
}

#[test]
fn resident_midpoint_subdivision_preflights_known_output_limits() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    assert!(matches!(
        engine.prepare_midpoint_subdivision(
            &asset,
            MeshOpsLimits {
                max_output_triangles: 3,
                ..Default::default()
            }
        ),
        Err(GpuMeshCopyError::ResourceLimit {
            resource: "output triangles",
            required: 4,
            limit: 3,
        })
    ));
    assert!(matches!(
        engine.prepare_midpoint_subdivision(
            &asset,
            MeshOpsLimits {
                max_workspace_bytes: 1,
                ..Default::default()
            }
        ),
        Err(GpuMeshCopyError::ResourceLimit {
            resource: "midpoint-subdivision conservative workspace bytes",
            limit: 1,
            ..
        })
    ));
}

fn grid_mesh(width: usize, height: usize) -> Mesh {
    let mut vertices = Vec::with_capacity((width + 1) * (height + 1));
    for y in 0..=height {
        for x in 0..=width {
            vertices.push([x as f32 * 0.001, y as f32 * 0.001, 0.0]);
        }
    }
    let stride = width + 1;
    let mut triangles = Vec::with_capacity(width * height * 2);
    for y in 0..height {
        for x in 0..width {
            let a = (y * stride + x) as u32;
            let b = a + 1;
            let c = a + stride as u32;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[derive(Clone, Copy)]
struct Distribution {
    median: Duration,
    p95: Duration,
    p99: Duration,
    mad: Duration,
}

fn distribution(samples: &[Duration]) -> Distribution {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let p95 = sorted[((sorted.len() - 1) * 95).div_ceil(100)];
    let p99 = sorted[((sorted.len() - 1) * 99).div_ceil(100)];
    let mut deviations: Vec<_> = sorted
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect();
    deviations.sort_unstable();
    Distribution {
        median,
        p95,
        p99,
        mad: deviations[deviations.len() / 2],
    }
}

#[test]
#[ignore = "manual serialized same-contract CPU/GPU resident/readback A/B"]
fn benchmark_resident_gpu_mesh_copy_requires_two_x_median_and_p95() {
    let _guard = gpu_test_lock();
    const SAMPLES: usize = 13;
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = grid_mesh(512, 512);
    let first_transform = Mat4::from_translation(Vec3::new(0.25, 0.0, 0.0));
    let second_transform = Mat4::from_scale_rotation_translation(
        Vec3::new(-1.0, 1.0, 1.0),
        crater::Quat::from_rotation_z(0.1),
        Vec3::new(-0.25, 0.0, 0.0),
    );
    let asset = device.prepare_mesh(&mesh).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device.clone())).unwrap();
    let gpu_inputs = [
        GpuMeshCopyInstance::all(&asset, first_transform),
        GpuMeshCopyInstance::all(&asset, second_transform),
    ];
    let cpu_inputs = [
        MeshInstance::with_transform(&mesh, first_transform),
        MeshInstance::with_transform(&mesh, second_transform),
    ];

    let mut warm = engine
        .copy_instances_resident(&gpu_inputs, Default::default())
        .unwrap();
    pollster::block_on(warm.wait()).unwrap();
    let mut cpu_resident = Vec::with_capacity(SAMPLES);
    let mut gpu_resident = Vec::with_capacity(SAMPLES);
    let mut cpu_visible = Vec::with_capacity(SAMPLES);
    let mut gpu_readback = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let cpu = concatenate_mesh_instances(&cpu_inputs, Default::default()).unwrap();
        let mut uploaded = engine.upload_cpu_concatenation_resident(&cpu).unwrap();
        pollster::block_on(uploaded.wait()).unwrap();
        cpu_resident.push(start.elapsed());

        let start = Instant::now();
        let mut gpu = engine
            .copy_instances_resident(&gpu_inputs, Default::default())
            .unwrap();
        pollster::block_on(gpu.wait()).unwrap();
        gpu_resident.push(start.elapsed());

        let start = Instant::now();
        let expected = concatenate_mesh_instances(&cpu_inputs, Default::default()).unwrap();
        cpu_visible.push(start.elapsed());

        let start = Instant::now();
        let gpu = engine
            .copy_instances_resident(&gpu_inputs, Default::default())
            .unwrap();
        let downloaded = pollster::block_on(gpu.download()).unwrap();
        gpu_readback.push(start.elapsed());
        assert_eq!(expected.mesh.triangles(), downloaded.mesh.triangles());
        assert_eq!(expected.mesh.vertex_count(), downloaded.mesh.vertex_count());
    }
    let cpu_resident = distribution(&cpu_resident);
    let gpu_resident = distribution(&gpu_resident);
    let cpu_visible = distribution(&cpu_visible);
    let gpu_readback = distribution(&gpu_readback);
    let resident_median_speedup =
        cpu_resident.median.as_secs_f64() / gpu_resident.median.as_secs_f64();
    let resident_p95_speedup = cpu_resident.p95.as_secs_f64() / gpu_resident.p95.as_secs_f64();
    let readback_median_speedup =
        cpu_visible.median.as_secs_f64() / gpu_readback.median.as_secs_f64();
    let readback_p95_speedup = cpu_visible.p95.as_secs_f64() / gpu_readback.p95.as_secs_f64();
    eprintln!(
        "resident mesh-copy A/B: CPU build+upload median/p95/p99/MAD={:?}/{:?}/{:?}/{:?}; GPU warm resident={:?}/{:?}/{:?}/{:?}; speedup median/p95={resident_median_speedup:.2}x/{resident_p95_speedup:.2}x",
        cpu_resident.median,
        cpu_resident.p95,
        cpu_resident.p99,
        cpu_resident.mad,
        gpu_resident.median,
        gpu_resident.p95,
        gpu_resident.p99,
        gpu_resident.mad,
    );
    eprintln!(
        "CPU-visible mesh-copy A/B: CPU median/p95/p99/MAD={:?}/{:?}/{:?}/{:?}; GPU dispatch+readback={:?}/{:?}/{:?}/{:?}; speedup median/p95={readback_median_speedup:.2}x/{readback_p95_speedup:.2}x",
        cpu_visible.median,
        cpu_visible.p95,
        cpu_visible.p99,
        cpu_visible.mad,
        gpu_readback.median,
        gpu_readback.p95,
        gpu_readback.p99,
        gpu_readback.mad,
    );
    let resident_accepted = resident_median_speedup >= 2.0 && resident_p95_speedup >= 2.0;
    let readback_accepted = readback_median_speedup >= 2.0 && readback_p95_speedup >= 2.0;
    eprintln!(
        "recommendation gates: GPU-resident={} GPU-to-CPU={} (a lane is publishable only when both median and p95 are >=2x for its matching destination)",
        if resident_accepted {
            "ACCEPT"
        } else {
            "REJECT"
        },
        if readback_accepted {
            "ACCEPT"
        } else {
            "REJECT"
        },
    );
}

#[test]
fn derived_download_matches_full_download_and_rejects_other_inputs() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let first = attributed_soup(0.0);
    let second = attributed_soup(4.0);
    let first_asset = device.prepare_mesh(&first).unwrap();
    let second_asset = device.prepare_mesh(&second).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let selection = [2_u32, 0, 2, 1];
    let reflected = Mat4::from_scale(Vec3::new(-1.0, 2.0, 0.5));
    for winding in [
        GpuReflectionWinding::PreserveSourceOrder,
        GpuReflectionWinding::PreserveGeometricOrientation,
    ] {
        let options = GpuMeshCopyOptions {
            reflection_winding: winding,
            ..Default::default()
        };
        let inputs = [
            GpuMeshCopyInstance::subset(&first_asset, reflected, &selection),
            GpuMeshCopyInstance::all(&second_asset, Mat4::from_rotation_z(0.37)),
            GpuMeshCopyInstance::all(&first_asset, reflected),
        ];
        let full = pollster::block_on(
            engine
                .copy_instances_resident(&inputs, options)
                .unwrap()
                .download(),
        )
        .unwrap();
        let derived = pollster::block_on(
            engine
                .copy_instances_resident(&inputs, options)
                .unwrap()
                .download_derived(&inputs),
        )
        .unwrap();
        assert_eq!(full.mesh.vertices(), derived.mesh.vertices());
        assert_eq!(full.mesh.triangles(), derived.mesh.triangles());
        assert_eq!(full.mesh.triangle_materials(), derived.mesh.triangle_materials());
        assert_eq!(full.mesh.attributes(), derived.mesh.attributes());
        assert_eq!(full.maps, derived.maps);

        let other = [
            GpuMeshCopyInstance::subset(&first_asset, reflected, &selection[..3]),
            inputs[1],
            inputs[2],
        ];
        let resident = engine.copy_instances_resident(&inputs, options).unwrap();
        assert!(matches!(
            pollster::block_on(resident.download_derived(&other)),
            Err(GpuMeshCopyError::DerivedInputMismatch { input: 0 })
        ));
    }
}

fn mesh_bits(mesh: &Mesh) -> Vec<u32> {
    let attributes = mesh.attributes();
    let mut bits: Vec<u32> = mesh.vertices().iter().flatten().map(|v| v.to_bits()).collect();
    bits.push(u32::MAX);
    bits.extend(mesh.triangles().iter().flatten());
    bits.push(u32::MAX);
    bits.extend(attributes.normals.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(attributes.tangents.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(attributes.tex_coords_0.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(attributes.colors_0.iter().flatten().flatten().map(|v| v.to_bits()));
    bits.push(u32::MAX);
    bits.extend(mesh.triangle_materials().into_iter().flatten());
    bits
}

#[test]
fn host_result_equals_the_cpu_functions_bit_for_bit_and_the_resident_copy() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Small attributed soups (one chunk) and a positions-only grid large
    // enough for the parallel passes; with `-0.0` coordinates in the grid.
    let first = attributed_soup(0.0);
    let second = attributed_soup(4.0);
    let grid = {
        let grid = grid_mesh(320, 300);
        let mut vertices = grid.vertices().to_vec();
        for vertex in vertices.iter_mut().step_by(7) {
            vertex[2] = -0.0;
        }
        Mesh::new(vertices, grid.triangles().to_vec()).unwrap()
    };
    assert!(grid.vertex_count() >= 65_536);
    let first_asset = device.prepare_mesh(&first).unwrap();
    let second_asset = device.prepare_mesh(&second).unwrap();
    let grid_asset = device.prepare_mesh(&grid).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let preserve = crater::MeshSubsetOptions {
        vertex_indexing: VertexIndexingPolicy::Preserve,
        ..Default::default()
    };
    let general = Mat4::from_translation(Vec3::new(2.0, -1.0, 0.5))
        * Mat4::from_rotation_y(0.61)
        * Mat4::from_scale(Vec3::new(1.37, 0.71, 2.3));
    let reflected = Mat4::from_rotation_z(0.37) * Mat4::from_scale(Vec3::new(-1.0, 2.0, 0.5));

    // Transformed instances: concatenate_mesh_instances of the preserved subsets.
    let selection = [2_u32, 0, 2, 1];
    let first_subset = extract_mesh_triangles(&first, &selection, preserve).unwrap();
    let expected = concatenate_mesh_instances(
        &[
            MeshInstance::with_transform(&first_subset.mesh, reflected),
            MeshInstance::with_transform(&second, general),
            MeshInstance::with_transform(&first, general),
        ],
        Default::default(),
    )
    .unwrap();
    let inputs = [
        GpuMeshCopyInstance::subset(&first_asset, reflected, &selection),
        GpuMeshCopyInstance::all(&second_asset, general),
        GpuMeshCopyInstance::all(&first_asset, general),
    ];
    let copy = pollster::block_on(engine.copy_instances_host(&inputs, Default::default())).unwrap();
    assert_eq!(mesh_bits(&copy.host.mesh), mesh_bits(&expected.mesh));
    assert_eq!(copy.host.maps.vertex_offsets, expected.maps.vertex_offsets);
    assert_eq!(copy.host.maps.triangle_offsets, expected.maps.triangle_offsets);
    assert_eq!(copy.host.maps.output_vertex_sources, expected.maps.output_vertex_sources);
    // The resident copy is the same operation: its full download agrees.
    let host_maps = copy.host.maps.clone();
    let downloaded = pollster::block_on(copy.resident.download()).unwrap();
    assert_mesh_close(&copy.host.mesh, &downloaded.mesh);
    assert_eq!(downloaded.mesh.triangles(), copy.host.mesh.triangles());
    assert_eq!(downloaded.maps, host_maps);

    // The winding option of reflected instances, against the derived download.
    for winding in [
        GpuReflectionWinding::PreserveSourceOrder,
        GpuReflectionWinding::PreserveGeometricOrientation,
    ] {
        let options = GpuMeshCopyOptions {
            reflection_winding: winding,
            ..Default::default()
        };
        let copy = pollster::block_on(engine.copy_instances_host(&inputs, options)).unwrap();
        let derived = pollster::block_on(
            engine
                .copy_instances_resident(&inputs, options)
                .unwrap()
                .download_derived(&inputs),
        )
        .unwrap();
        assert_eq!(copy.host.mesh.triangles(), derived.mesh.triangles(), "{winding:?}");
        assert_eq!(
            copy.host.mesh.triangle_materials(),
            derived.mesh.triangle_materials(),
            "{winding:?}"
        );
        assert_eq!(copy.host.maps, derived.maps, "{winding:?}");
        assert_mesh_close(&copy.host.mesh, &derived.mesh);
    }

    // Identity instances are block copies: extract_mesh_triangles, with the
    // sign of every zero kept (ascending, descending and repeated ids).
    let triangle_count = grid.triangle_count() as u32;
    let descending: Vec<u32> = (0..triangle_count).rev().step_by(4).collect();
    let ascending: Vec<u32> = (0..triangle_count).step_by(3).collect();
    let repeated: Vec<u32> = (0..triangle_count).map(|id| (id * 7) % triangle_count).collect();
    for ids in [&descending, &ascending, &repeated] {
        let expected = extract_mesh_triangles(&grid, ids, preserve).unwrap();
        let inputs = [GpuMeshCopyInstance::subset(&grid_asset, Mat4::IDENTITY, ids)];
        let copy =
            pollster::block_on(engine.copy_instances_host(&inputs, Default::default())).unwrap();
        assert_eq!(mesh_bits(&copy.host.mesh), mesh_bits(&expected.mesh));
        assert_eq!(
            copy.host
                .maps
                .output_triangle_sources
                .iter()
                .map(|source| source.element)
                .collect::<Vec<_>>(),
            expected.maps.triangles.output_to_source
        );
    }

    // Large transformed copy and concatenation (parallel passes).
    for transforms in [vec![general], vec![general, reflected]] {
        let instances: Vec<_> = transforms
            .iter()
            .map(|&transform| MeshInstance::with_transform(&grid, transform))
            .collect();
        let expected = concatenate_mesh_instances(&instances, Default::default()).unwrap();
        let inputs: Vec<_> = transforms
            .iter()
            .map(|&transform| GpuMeshCopyInstance::all(&grid_asset, transform))
            .collect();
        let copy =
            pollster::block_on(engine.copy_instances_host(&inputs, Default::default())).unwrap();
        assert_eq!(mesh_bits(&copy.host.mesh), mesh_bits(&expected.mesh));
        assert_eq!(
            copy.host.maps.output_triangle_sources,
            expected.maps.output_triangle_sources
        );
        assert_eq!(copy.host.maps.output_vertex_sources, expected.maps.output_vertex_sources);
    }
}

#[test]
fn compact_copies_equal_the_cpu_compact_subset() {
    let _guard = gpu_test_lock();
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let soup = attributed_soup(0.0);
    let grid = {
        let grid = grid_mesh(320, 300);
        let mut vertices = grid.vertices().to_vec();
        for vertex in vertices.iter_mut().step_by(7) {
            vertex[2] = -0.0;
        }
        Mesh::new(vertices, grid.triangles().to_vec()).unwrap()
    };
    let soup_asset = device.prepare_mesh(&soup).unwrap();
    let grid_asset = device.prepare_mesh(&grid).unwrap();
    let engine = pollster::block_on(GpuMeshCopyEngine::new(device)).unwrap();
    let compact_subset = crater::MeshSubsetOptions {
        vertex_indexing: VertexIndexingPolicy::Compact,
        ..Default::default()
    };
    let compact = |winding| GpuMeshCopyOptions {
        vertex_indexing: VertexIndexingPolicy::Compact,
        reflection_winding: winding,
        ..Default::default()
    };
    let general = Mat4::from_translation(Vec3::new(2.0, -1.0, 0.5))
        * Mat4::from_rotation_y(0.61)
        * Mat4::from_scale(Vec3::new(1.37, 0.71, 2.3));
    let reflected = Mat4::from_rotation_z(0.37) * Mat4::from_scale(Vec3::new(-1.0, 2.0, 0.5));
    let triangle_count = grid.triangle_count() as u32;
    let descending: Vec<u32> = (0..triangle_count).rev().step_by(4).collect();
    let ascending: Vec<u32> = (0..triangle_count).step_by(3).collect();
    let repeated: Vec<u32> = (0..triangle_count).map(|id| (id * 7) % triangle_count).collect();
    // A corner strip: most grid vertices unreferenced.
    let sparse: Vec<u32> = (0..triangle_count).step_by(611).collect();
    let soup_ids = [2_u32, 0, 2];
    let cases: Vec<(&Mesh, &crater::gpu_asset::GpuMeshAsset, &[u32])> = vec![
        (&soup, &soup_asset, &soup_ids),
        (&grid, &grid_asset, &descending),
        (&grid, &grid_asset, &ascending),
        (&grid, &grid_asset, &repeated),
        (&grid, &grid_asset, &sparse),
    ];
    for (mesh, asset, ids) in cases {
        let subset = extract_mesh_triangles(mesh, ids, compact_subset).unwrap();
        for transform in [Mat4::IDENTITY, general, reflected] {
            let label = format!("{} ids, transform {transform:?}", ids.len());
            let inputs = [GpuMeshCopyInstance::subset(asset, transform, ids)];
            let options = compact(GpuReflectionWinding::PreserveSourceOrder);
            let copy = pollster::block_on(engine.copy_instances_host(&inputs, options)).unwrap();
            // The host result: the CPU compact subset (identity: block
            // gathers), else its concatenation with the transform.
            let (expected_mesh, vertex_sources) = if transform == Mat4::IDENTITY {
                (subset.mesh.clone(), subset.maps.vertices.output_to_source.clone())
            } else {
                let moved = concatenate_mesh_instances(
                    &[MeshInstance::with_transform(&subset.mesh, transform)],
                    Default::default(),
                )
                .unwrap();
                (moved.mesh, subset.maps.vertices.output_to_source.clone())
            };
            assert_eq!(mesh_bits(&copy.host.mesh), mesh_bits(&expected_mesh), "{label}");
            assert_eq!(
                copy.host.maps.output_vertex_sources.iter().map(|s| (s.input, s.element)).collect::<Vec<_>>(),
                vertex_sources.iter().map(|&v| (0, v)).collect::<Vec<_>>(),
                "{label}"
            );
            assert_eq!(
                copy.host.maps.output_triangle_sources.iter().map(|s| (s.input, s.element)).collect::<Vec<_>>(),
                ids.iter().map(|&t| (0, t)).collect::<Vec<_>>(),
                "{label}"
            );
            assert_eq!(copy.host.maps.vertex_offsets, vec![0, subset.mesh.vertex_count()]);
            // The resident copy: same topology and maps, GPU arithmetic.
            let host = copy.host;
            let downloaded = pollster::block_on(copy.resident.download()).unwrap();
            assert_eq!(downloaded.mesh.triangles(), host.mesh.triangles(), "{label}");
            assert_eq!(downloaded.maps, host.maps, "{label}");
            assert_eq!(downloaded.mesh.vertex_count(), host.mesh.vertex_count(), "{label}");
            for (expected, actual) in host.mesh.vertices().iter().zip(downloaded.mesh.vertices()) {
                for axis in 0..3 {
                    assert!((expected[axis] - actual[axis]).abs() <= 2.0e-5, "{label}");
                }
            }
            if host.mesh.attributes().normals.is_some() {
                assert_mesh_close(&host.mesh, &downloaded.mesh);
            }
            // Both windings agree between the host result and the GPU
            // (the derived download reads a compact copy back whole).
            for winding in [
                GpuReflectionWinding::PreserveSourceOrder,
                GpuReflectionWinding::PreserveGeometricOrientation,
            ] {
                let options = compact(winding);
                let host = pollster::block_on(engine.copy_instances_host(&inputs, options))
                    .unwrap()
                    .host;
                let mut resident = engine.copy_instances_resident(&inputs, options).unwrap();
                pollster::block_on(resident.wait()).unwrap();
                assert_eq!(resident.vertex_count(), host.mesh.vertex_count(), "{label}");
                let derived = pollster::block_on(resident.download_derived(&inputs)).unwrap();
                assert_eq!(derived.mesh.triangles(), host.mesh.triangles(), "{label} {winding:?}");
                assert_eq!(derived.maps, host.maps, "{label} {winding:?}");
            }
        }
    }
}
