pub use crater::{
    Mesh, MeshAttributes, VertexNormalWeighting, face_normals, face_normals_of_into,
    face_normals_of_into_cached, face_normals_of_into_cached_overlapped, vertex_normals,
    vertex_normals_of_rows_into,
};

#[allow(dead_code)]
#[path = "../src/screen_env.rs"]
mod screen_env;

#[path = "../src/gpu_kept.rs"]
mod gpu_kept;
#[path = "../src/gpu_pending_map.rs"]
mod gpu_pending_map;
#[path = "../src/gpu_wait.rs"]
mod gpu_wait;

#[path = "../src/gpu_asset.rs"]
pub mod gpu_asset;

/// Stand-in for the crate-private `bvh` module that `gpu_asset.rs` reads the
/// CPU parity ray from; keep in sync with `src/bvh.rs::RAY_DIRECTION`.
pub mod bvh {
    pub const RAY_DIRECTION: glam::Vec3 =
        glam::Vec3::from_array([0.770_154_06, 0.449_256_54, 0.451_771_05]);
}

#[cfg(feature = "gpu-core")]
use gpu_asset::GpuMeshAssetError;
use gpu_asset::{
    GpuNormalBackend, GpuNormalDestination, cpu_vertex_normals, recommended_face_normal_backend,
    recommended_normal_backend,
};

fn adversarial_soup() -> Mesh {
    // Triangles 0..2 give edge 0-1 three incidents including an orientation
    // conflict. Triangle 3 is a duplicate, 4 is degenerate, triangle 5 is a
    // separate open component, and vertex 7 is unreferenced.
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4],
            [0, 1, 2],
            [0, 0, 1],
            [1, 5, 6],
        ],
    )
    .unwrap()
}

#[test]
fn cpu_reference_retains_arbitrary_soup_semantics() {
    let mesh = adversarial_soup();
    let normals = cpu_vertex_normals(&mesh).unwrap();
    assert_eq!(normals.len(), mesh.vertices().len());
    assert_eq!(normals[7], [0.0; 3]);
    assert!(normals.iter().flatten().all(|value| value.is_finite()));
    assert_eq!(
        recommended_normal_backend(GpuNormalDestination::CpuVisible, 10_000_000, true),
        GpuNormalBackend::Cpu
    );
    assert_eq!(
        recommended_normal_backend(GpuNormalDestination::GpuResident, 1_024, true),
        GpuNormalBackend::Cpu
    );
    assert_eq!(
        recommended_normal_backend(GpuNormalDestination::GpuResident, 15_201, true),
        GpuNormalBackend::Cpu
    );
    assert_eq!(
        recommended_normal_backend(GpuNormalDestination::GpuResident, 15_202, true),
        GpuNormalBackend::Gpu
    );
    assert_eq!(
        recommended_normal_backend(GpuNormalDestination::GpuResident, 1_000_000, true),
        GpuNormalBackend::Gpu
    );
    assert_eq!(
        recommended_normal_backend(GpuNormalDestination::GpuResident, 1_000_000, false),
        GpuNormalBackend::Cpu
    );
}

#[test]
fn face_normal_backend_uses_only_the_certified_resident_crossover() {
    assert_eq!(
        recommended_face_normal_backend(GpuNormalDestination::CpuVisible, usize::MAX, true),
        GpuNormalBackend::Cpu
    );
    assert_eq!(
        recommended_face_normal_backend(GpuNormalDestination::GpuResident, 30_399, true),
        GpuNormalBackend::Cpu
    );
    assert_eq!(
        recommended_face_normal_backend(GpuNormalDestination::GpuResident, 30_400, true),
        GpuNormalBackend::Gpu
    );
    assert_eq!(
        recommended_face_normal_backend(GpuNormalDestination::GpuResident, usize::MAX, false),
        GpuNormalBackend::Cpu
    );
}

#[cfg(feature = "gpu-core")]
#[test]
fn resource_limits_fail_before_gpu_allocation() {
    let exact_limits = wgpu::Limits {
        max_buffer_size: 48,
        max_storage_buffer_binding_size: 48,
        ..Default::default()
    };
    gpu_asset::validate_gpu_mesh_resource_limits(&exact_limits, 3, 1).unwrap();
    let below_limit = wgpu::Limits {
        max_buffer_size: 47,
        max_storage_buffer_binding_size: 47,
        ..Default::default()
    };
    let error = gpu_asset::validate_gpu_mesh_resource_limits(&below_limit, 3, 1).unwrap_err();
    assert!(matches!(
        error,
        GpuMeshAssetError::DeviceLimit {
            resource: "positions",
            required: 48,
            limit: 47,
        }
    ));
}

fn scale_extreme_soup() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0e-20, 0.0, 0.0],
            [0.0, 1.0e-20, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0e20, 0.0, 0.0],
            [0.0, 1.0e20, 0.0],
            [-3.0e38, 0.0, 0.0],
            [3.0e38, 0.0, 0.0],
            [-3.0e38, 3.0e38, 0.0],
            [7.0, 7.0, 7.0],
        ],
        vec![
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [0, 4, 5],
            [0, 7, 8],
            [3, 3, 4],
        ],
    )
    .unwrap()
}

#[test]
fn cpu_normals_are_conditioned_across_f32_scales() {
    let mesh = scale_extreme_soup();
    let normals = cpu_vertex_normals(&mesh).unwrap();
    for vertex in [0, 1, 2, 3, 4, 5, 6, 7, 8] {
        assert!((normals[vertex][2] - 1.0).abs() <= 1.0e-6);
        assert_eq!(normals[vertex][0], 0.0);
        assert_eq!(normals[vertex][1], 0.0);
    }
    for vertex in [9, 10, 11, 12] {
        assert_eq!(normals[vertex], [0.0; 3]);
    }
    assert!(normals.iter().flatten().all(|value| value.is_finite()));
}

fn overflowing_edge_soup() -> Mesh {
    Mesh::new(
        vec![
            [-3.0e38, 0.0, 0.0],
            [3.0e38, 0.0, 0.0],
            [-3.0e38, 3.0e38, 0.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap()
}

fn cancellation_extreme_soup(triangle_order: [usize; 3], huge_edge: f32, tiny_edge: f32) -> Mesh {
    let triangles = [
        // The two huge facets cancel exactly at vertex zero. The tiny +X
        // facet between them must remain observable despite the 2^266 area
        // range and the orientation conflict.
        [0, 1, 2],
        [0, 3, 4],
        [0, 2, 1],
    ];
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [huge_edge, 0.0, 0.0],
            [0.0, huge_edge, 0.0],
            [0.0, tiny_edge, 0.0],
            [0.0, 0.0, tiny_edge],
        ],
        triangle_order.map(|index| triangles[index]).to_vec(),
    )
    .unwrap()
}

#[test]
fn cpu_conditioning_preserves_tiny_residual_after_huge_orientation_cancellation() {
    for (huge_edge, tiny_edge) in [(1.0e20, 1.0e-20), (1.0e11, 1.0e-11)] {
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mesh = cancellation_extreme_soup(order, huge_edge, tiny_edge);
            let normals = cpu_vertex_normals(&mesh).unwrap();
            assert_eq!(
                normals[0],
                [1.0, 0.0, 0.0],
                "edge scales {huge_edge:e}/{tiny_edge:e}, triangle order {order:?}"
            );
        }
    }
}

#[test]
fn cpu_conditioning_handles_edges_whose_direct_subtraction_overflows() {
    let normals = cpu_vertex_normals(&overflowing_edge_soup()).unwrap();
    for normal in normals {
        assert_eq!(normal, [0.0, 0.0, 1.0]);
    }
}

#[cfg(feature = "gpu-core")]
fn device() -> Option<gpu_asset::GpuMeshDevice> {
    match pollster::block_on(gpu_asset::GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

#[cfg(feature = "gpu-core")]
fn assert_normals_close(left: &[[f32; 3]], right: &[[f32; 3]]) {
    assert_eq!(left.len(), right.len());
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        for axis in 0..3 {
            assert!(
                (left[axis] - right[axis]).abs() <= 2.0e-5,
                "normal {index} axis {axis}: CPU={} GPU={}",
                left[axis],
                right[axis]
            );
        }
    }
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_asset_preserves_all_edge_incidents_and_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = adversarial_soup();
    let expected = cpu_vertex_normals(&mesh).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    assert_eq!(asset.vertex_count(), 8);
    assert_eq!(asset.triangle_count(), 6);
    assert!(asset.resident_bytes() > 0);
    assert!(asset.dirty_ranges().positions.is_empty());
    assert_eq!(asset.position_buffer().size(), 8 * 16);
    assert_eq!(asset.triangle_buffer().size(), 6 * 16);
    assert_eq!(asset.render_index_buffer().size(), 6 * 12);
    assert!(
        asset
            .position_buffer()
            .usage()
            .contains(wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE)
    );
    assert!(
        asset
            .render_index_buffer()
            .usage()
            .contains(wgpu::BufferUsages::INDEX)
    );

    let edge = asset
        .incidence()
        .edges()
        .iter()
        .find(|edge| edge.vertices == [0, 1])
        .unwrap();
    // Four ordinary occurrences plus both occurrences from collapsed [0,0,1]
    // topology are retained. Nothing is reduced to a two-face manifold model.
    assert_eq!(edge.incident_count, 6);
    let begin = edge.incident_offset as usize;
    let end = begin + edge.incident_count as usize;
    let directions: Vec<_> = asset.incidence().edge_incidents()[begin..end]
        .iter()
        .map(|incident| incident.direction)
        .collect();
    assert!(directions.contains(&1));
    assert!(directions.contains(&2));

    let generations = asset.generations();
    let resident = asset.compute_vertex_normals_resident().unwrap();
    assert_eq!(resident.generations(), generations);
    assert_eq!(resident.buffer().size(), 8 * 16);
    assert!(
        resident
            .buffer()
            .usage()
            .contains(wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE)
    );
    let actual = pollster::block_on(resident.download()).unwrap();
    assert_normals_close(&expected, &actual);
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_face_normals_match_cpu_and_share_the_resident_contract() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    for mesh in [adversarial_soup(), scale_extreme_soup()] {
        let expected = face_normals(&mesh);
        let mut asset = device.prepare_mesh(&mesh).unwrap();
        let generations = asset.generations();
        let resident_bytes_before_face_normals = asset.resident_bytes();
        let resident = asset.compute_face_normals_resident().unwrap();
        assert_eq!(resident.generations(), generations);
        assert_eq!(resident.buffer().size(), mesh.triangle_count() as u64 * 16);
        assert!(
            resident
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::STORAGE)
        );
        let actual = pollster::block_on(resident.download()).unwrap();
        assert_normals_close(&expected, &actual);
        let resident_bytes_with_face_normals = asset.resident_bytes();
        assert!(resident_bytes_with_face_normals > resident_bytes_before_face_normals);

        let mut uploaded = asset.upload_face_normals_resident(&expected).unwrap();
        pollster::block_on(uploaded.wait_retain()).unwrap();
        let uploaded = pollster::block_on(uploaded.download()).unwrap();
        assert_eq!(expected, uploaded);
        assert_eq!(asset.resident_bytes(), resident_bytes_with_face_normals);

        let wrong_count = asset
            .upload_face_normals_resident(&expected[..expected.len() - 1])
            .err()
            .unwrap();
        assert!(matches!(
            wrong_count,
            GpuMeshAssetError::InvalidFaceNormalOutputCount { .. }
        ));
        let mut invalid = expected;
        invalid[1][0] = f32::NAN;
        let non_finite = asset.upload_face_normals_resident(&invalid).err().unwrap();
        assert!(matches!(
            non_finite,
            GpuMeshAssetError::NonFiniteFaceNormalOutput { index: 1 }
        ));
    }
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_face_normal_groups_match_singletons_with_one_shared_completion() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = crater::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let meshes = [
        adversarial_soup(),
        scale_extreme_soup(),
        sphere.clone(),
        sphere,
    ];
    let mut assets = meshes
        .iter()
        .map(|mesh| device.prepare_mesh(mesh).unwrap())
        .collect::<Vec<_>>();
    let singletons = assets
        .iter_mut()
        .map(|asset| {
            pollster::block_on(asset.compute_face_normals_resident().unwrap().download()).unwrap()
        })
        .collect::<Vec<_>>();
    for (mesh, actual) in meshes.iter().zip(&singletons) {
        assert_normals_close(&face_normals(mesh), actual);
    }

    // Native spin-poll completion and the portable mapped completion both
    // finish every member; downloads read the same resident fields.
    for mapped in [false, true] {
        let mut group =
            gpu_asset::GpuMeshAsset::compute_face_normals_resident_group(assets.iter_mut())
                .unwrap();
        assert_eq!(group.len(), meshes.len());
        for (member, mesh) in meshes.iter().enumerate() {
            assert_eq!(
                group.buffer(member).unwrap().size(),
                mesh.triangle_count() as u64 * 16
            );
        }
        assert!(group.buffer(meshes.len()).is_none());
        if mapped {
            pollster::block_on(group.wait_retain_mapped()).unwrap();
        } else {
            pollster::block_on(group.wait_retain()).unwrap();
        }
        pollster::block_on(group.wait_retain()).unwrap();
        assert_eq!(
            pollster::block_on(group.download_all()).unwrap(),
            singletons
        );
    }

    // Grouped CPU upload: heterogeneous fields round-trip exactly.
    let uploaded_fields = meshes.iter().map(face_normals).collect::<Vec<_>>();
    let mut uploaded = gpu_asset::GpuMeshAsset::upload_face_normals_resident_group(
        assets.iter_mut(),
        &uploaded_fields,
    )
    .unwrap();
    pollster::block_on(uploaded.wait_retain()).unwrap();
    assert_eq!(
        pollster::block_on(uploaded.download_all()).unwrap(),
        uploaded_fields
    );

    // Invalid groups are refused (validation precedes every queue write).
    let empty = gpu_asset::GpuMeshAsset::compute_face_normals_resident_group(std::iter::empty())
        .err()
        .unwrap();
    assert!(matches!(empty, GpuMeshAssetError::EmptyAssetGroup));
    let missing = gpu_asset::GpuMeshAsset::upload_face_normals_resident_group(
        assets.iter_mut(),
        &uploaded_fields[..2],
    )
    .err()
    .unwrap();
    assert!(matches!(
        missing,
        GpuMeshAssetError::InvalidFaceNormalGroupFieldCount {
            provided: 2,
            member_count: 4
        }
    ));
    let mut short = uploaded_fields.clone();
    short[2].pop();
    let short =
        gpu_asset::GpuMeshAsset::upload_face_normals_resident_group(assets.iter_mut(), &short)
            .err()
            .unwrap();
    assert!(matches!(
        short,
        GpuMeshAssetError::InvalidFaceNormalGroupOutputCount { member: 2, .. }
    ));
    let mut non_finite = singletons.clone();
    non_finite[3][7][1] = f32::INFINITY;
    let non_finite =
        gpu_asset::GpuMeshAsset::upload_face_normals_resident_group(assets.iter_mut(), &non_finite)
            .err()
            .unwrap();
    assert!(matches!(
        non_finite,
        GpuMeshAssetError::NonFiniteFaceNormalGroupOutput {
            member: 3,
            index: 7
        }
    ));
    let other_device = self::device().unwrap();
    let mut foreign = other_device.prepare_mesh(&meshes[0]).unwrap();
    let foreign = gpu_asset::GpuMeshAsset::compute_face_normals_resident_group([
        &mut assets[0],
        &mut foreign,
    ])
    .err()
    .unwrap();
    assert!(matches!(
        foreign,
        GpuMeshAssetError::ForeignGroupMember { index: 1 }
    ));
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_vertex_normal_groups_match_singletons_for_every_weighting() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let sphere = crater::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let meshes = [
        adversarial_soup(),
        scale_extreme_soup(),
        sphere.clone(),
        sphere,
    ];
    let mut assets = meshes
        .iter()
        .map(|mesh| device.prepare_mesh(mesh).unwrap())
        .collect::<Vec<_>>();
    for weighting in [
        VertexNormalWeighting::Area,
        VertexNormalWeighting::Uniform,
        VertexNormalWeighting::Angle,
    ] {
        let singletons = assets
            .iter_mut()
            .map(|asset| {
                let resident = match weighting {
                    VertexNormalWeighting::Area => asset.compute_vertex_normals_resident(),
                    VertexNormalWeighting::Uniform => {
                        asset.compute_uniform_vertex_normals_resident()
                    }
                    VertexNormalWeighting::Angle => {
                        asset.compute_angle_weighted_vertex_normals_resident()
                    }
                };
                pollster::block_on(resident.unwrap().download()).unwrap()
            })
            .collect::<Vec<_>>();
        for (mesh, actual) in meshes.iter().zip(&singletons) {
            assert_normals_close(&vertex_normals(mesh, weighting), actual);
        }
        for mapped in [false, true] {
            let mut group = gpu_asset::GpuMeshAsset::compute_vertex_normals_resident_group(
                assets.iter_mut(),
                weighting,
            )
            .unwrap();
            assert_eq!(group.len(), meshes.len());
            for (member, mesh) in meshes.iter().enumerate() {
                assert_eq!(
                    group.buffer(member).unwrap().size(),
                    mesh.vertex_count() as u64 * 16
                );
            }
            if mapped {
                pollster::block_on(group.wait_retain_mapped()).unwrap();
            } else {
                pollster::block_on(group.wait_retain()).unwrap();
            }
            assert_eq!(
                pollster::block_on(group.download_all()).unwrap(),
                singletons
            );
        }
    }

    let fields = meshes
        .iter()
        .map(|mesh| vertex_normals(mesh, VertexNormalWeighting::Uniform))
        .collect::<Vec<_>>();
    let mut uploaded =
        gpu_asset::GpuMeshAsset::upload_vertex_normals_resident_group(assets.iter_mut(), &fields)
            .unwrap();
    pollster::block_on(uploaded.wait_retain()).unwrap();
    assert_eq!(pollster::block_on(uploaded.download_all()).unwrap(), fields);

    let missing = gpu_asset::GpuMeshAsset::upload_vertex_normals_resident_group(
        assets.iter_mut(),
        &fields[..3],
    )
    .err()
    .unwrap();
    assert!(matches!(
        missing,
        GpuMeshAssetError::InvalidNormalGroupFieldCount {
            provided: 3,
            member_count: 4
        }
    ));
    let mut short = fields.clone();
    short[1].pop();
    let short =
        gpu_asset::GpuMeshAsset::upload_vertex_normals_resident_group(assets.iter_mut(), &short)
            .err()
            .unwrap();
    assert!(matches!(
        short,
        GpuMeshAssetError::InvalidNormalGroupOutputCount { member: 1, .. }
    ));
    let mut non_finite = fields;
    non_finite[2][5][0] = f32::NAN;
    let non_finite = gpu_asset::GpuMeshAsset::upload_vertex_normals_resident_group(
        assets.iter_mut(),
        &non_finite,
    )
    .err()
    .unwrap();
    assert!(matches!(
        non_finite,
        GpuMeshAssetError::NonFiniteNormalGroupOutput {
            member: 2,
            index: 5
        }
    ));
    let empty = gpu_asset::GpuMeshAsset::compute_vertex_normals_resident_group(
        std::iter::empty(),
        VertexNormalWeighting::Uniform,
    )
    .err()
    .unwrap();
    assert!(matches!(empty, GpuMeshAssetError::EmptyAssetGroup));
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_uniform_and_angle_normals_match_cpu_for_arbitrary_soup_and_extreme_scales() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let nearly_collinear = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0e-7, 0.0],
            [0.0, 1.0, 0.0],
            [8.0, 8.0, 8.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 0, 1]],
    )
    .unwrap();
    for mesh in [adversarial_soup(), scale_extreme_soup(), nearly_collinear] {
        let mut asset = device.prepare_mesh(&mesh).unwrap();
        let generations = asset.generations();
        for weighting in [VertexNormalWeighting::Uniform, VertexNormalWeighting::Angle] {
            let expected = vertex_normals(&mesh, weighting);
            let actual = match weighting {
                VertexNormalWeighting::Uniform => pollster::block_on(
                    asset
                        .compute_uniform_vertex_normals_resident()
                        .unwrap()
                        .download(),
                ),
                VertexNormalWeighting::Angle => pollster::block_on(
                    asset
                        .compute_angle_weighted_vertex_normals_resident()
                        .unwrap()
                        .download(),
                ),
                VertexNormalWeighting::Area => unreachable!(),
            }
            .unwrap();
            assert_normals_close(&expected, &actual);
            assert!(actual.iter().flatten().all(|value| value.is_finite()));

            let mut repeated = match weighting {
                VertexNormalWeighting::Uniform => {
                    asset.compute_uniform_vertex_normals_resident().unwrap()
                }
                VertexNormalWeighting::Angle => asset
                    .compute_angle_weighted_vertex_normals_resident()
                    .unwrap(),
                VertexNormalWeighting::Area => unreachable!(),
            };
            assert_eq!(repeated.generations(), generations);
            pollster::block_on(repeated.wait_retain()).unwrap();
            let repeated = pollster::block_on(repeated.download()).unwrap();
            assert_normals_close(&expected, &repeated);
        }
    }
}

#[cfg(feature = "gpu-core")]
#[test]
fn cpu_normal_upload_uses_the_same_resident_output_contract() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = adversarial_soup();
    let expected = cpu_vertex_normals(&mesh).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let mut resident = asset.upload_vertex_normals_resident(&expected).unwrap();
    assert!(
        resident
            .buffer()
            .usage()
            .contains(wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE)
    );
    pollster::block_on(resident.wait_retain()).unwrap();
    let actual = pollster::block_on(resident.download()).unwrap();
    assert_eq!(expected, actual);

    let wrong_count = asset
        .upload_vertex_normals_resident(&expected[..expected.len() - 1])
        .err()
        .unwrap();
    assert!(matches!(
        wrong_count,
        GpuMeshAssetError::InvalidNormalOutputCount { .. }
    ));
    let mut invalid = expected;
    invalid[2][1] = f32::NAN;
    let non_finite = asset
        .upload_vertex_normals_resident(&invalid)
        .err()
        .unwrap();
    assert!(matches!(
        non_finite,
        GpuMeshAssetError::NonFiniteNormalOutput { index: 2 }
    ));
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_normals_match_cpu_across_tiny_unit_huge_and_overflowing_edges() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = scale_extreme_soup();
    let expected = cpu_vertex_normals(&mesh).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let actual =
        pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download()).unwrap();
    assert_normals_close(&expected, &actual);
    assert!(actual.iter().flatten().all(|value| value.is_finite()));

    let overflow_mesh = overflowing_edge_soup();
    let mut overflow_asset = device.prepare_mesh(&overflow_mesh).unwrap();
    assert!(matches!(
        overflow_asset.compute_vertex_normals_resident(),
        Err(GpuMeshAssetError::UnsupportedNumericRange {
            operation: "resident vertex normals",
            observed,
            limit: 1.0e30,
        }) if observed == 3.0e38
    ));
    overflow_asset
        .update_positions(0, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        .unwrap();
    let expected = overflow_asset.cpu_vertex_normals().unwrap();
    let actual = pollster::block_on(
        overflow_asset
            .compute_vertex_normals_resident()
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_normals_close(&expected, &actual);
    overflow_asset
        .update_positions(1, &[[3.0e38, 0.0, 0.0]])
        .unwrap();
    assert!(matches!(
        overflow_asset.compute_vertex_normals_resident(),
        Err(GpuMeshAssetError::UnsupportedNumericRange { .. })
    ));
}

#[cfg(feature = "gpu-core")]
#[test]
fn gpu_conditioning_preserves_tiny_residual_after_huge_orientation_cancellation() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    for (huge_edge, tiny_edge) in [(1.0e20, 1.0e-20), (1.0e11, 1.0e-11)] {
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mesh = cancellation_extreme_soup(order, huge_edge, tiny_edge);
            let expected = cpu_vertex_normals(&mesh).unwrap();
            assert_eq!(
                expected[0],
                [1.0, 0.0, 0.0],
                "edge scales {huge_edge:e}/{tiny_edge:e}, triangle order {order:?}"
            );
            let mut asset = device.prepare_mesh(&mesh).unwrap();
            let actual =
                pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download())
                    .unwrap();
            assert_normals_close(&expected, &actual);
        }
    }
}

#[cfg(feature = "gpu-core")]
#[test]
fn updates_are_generation_stamped_range_tracked_and_recomputed() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 3.0, 3.0],
        ],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0]; 4]),
            colors_0: Some(vec![[1.0; 4]; 4]),
        },
        None,
    )
    .unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let initial = asset.generations();
    asset.update_positions(2, &[[0.0, 2.0, 1.0]]).unwrap();
    asset.update_positions(1, &[[2.0, 0.0, 0.0]]).unwrap();
    asset.update_normals(1, &[[0.0, 1.0, 0.0]]).unwrap();
    asset.update_tangents(1, &[[0.0, 1.0, 0.0, 1.0]]).unwrap();
    asset.update_tex_coords_0(1, &[[0.5, 0.5]]).unwrap();
    asset.update_colors_0(1, &[[1.0, 0.5, 0.0, 1.0]]).unwrap();
    assert!(asset.generations().positions > initial.positions);
    assert!(asset.generations().attributes > initial.attributes);
    assert_eq!(asset.dirty_ranges().positions.len(), 1);
    assert_eq!(asset.dirty_ranges().positions[0].start, 1);
    assert_eq!(asset.dirty_ranges().positions[0].end, 3);
    assert_eq!(asset.dirty_ranges().attributes[0].start, 1);
    assert_eq!(asset.take_dirty_ranges().positions.len(), 1);
    assert!(asset.dirty_ranges().positions.is_empty());

    let expected = asset.cpu_vertex_normals().unwrap();
    let actual =
        pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download()).unwrap();
    assert_normals_close(&expected, &actual);

    let position_error = asset.update_positions(4, &[[0.0; 3]]).unwrap_err();
    assert!(matches!(
        position_error,
        GpuMeshAssetError::InvalidPositionRange { .. }
    ));
    assert!(matches!(
        asset.update_positions(0, &[[f32::NAN, 0.0, 0.0]]),
        Err(GpuMeshAssetError::NonFinitePosition { .. })
    ));

    asset.set_generations_for_test(gpu_asset::GpuMeshGenerations {
        positions: u64::MAX,
        topology: u64::MAX,
        attributes: u64::MAX,
    });
    asset.update_positions(0, &[[0.0, 0.0, 0.0]]).unwrap();
    asset.update_normals(0, &[[0.0, 0.0, 1.0]]).unwrap();
    asset.replace_topology(vec![[0, 1, 2]]).unwrap();
    assert_eq!(
        asset.generations(),
        gpu_asset::GpuMeshGenerations {
            positions: u64::MAX,
            topology: u64::MAX,
            attributes: u64::MAX,
        }
    );
}

#[cfg(feature = "gpu-core")]
#[test]
fn topology_replacement_rebuilds_incidence_and_scene_owns_assets() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = adversarial_soup();
    let mut scene = gpu_asset::GpuPreparedScene::new(device);
    let id = scene.upload(&mesh).unwrap();
    assert_eq!(id, 0);
    assert_eq!(scene.len(), 1);
    assert!(!scene.is_empty());
    assert_eq!(scene.asset(id).unwrap().triangle_count(), 6);
    let asset = scene.asset_mut(id).unwrap();
    let before = asset.generations();
    assert!(matches!(
        asset.replace_topology(Vec::new()),
        Err(GpuMeshAssetError::EmptyTopology)
    ));
    assert_eq!(asset.generations(), before);
    asset.replace_topology(vec![[0, 1, 2], [0, 1, 4]]).unwrap();
    assert_eq!(asset.triangle_count(), 2);
    assert!(asset.generations().topology > before.topology);
    let edge = asset
        .incidence()
        .edges()
        .iter()
        .find(|edge| edge.vertices == [0, 1])
        .unwrap();
    assert_eq!(edge.incident_count, 2);
    assert_eq!(asset.dirty_ranges().topology[0].start, 0);
    let expected = asset.cpu_vertex_normals().unwrap();
    let actual =
        pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download()).unwrap();
    assert_normals_close(&expected, &actual);

    let small_bytes = asset.resident_bytes();
    asset
        .replace_topology([[0, 1, 2], [0, 1, 4]].repeat(16))
        .unwrap();
    assert_eq!(asset.triangle_count(), 32);
    assert!(asset.resident_bytes() > small_bytes);
    assert_eq!(asset.triangle_buffer().size(), 32 * 16);
    assert_eq!(asset.render_index_buffer().size(), 32 * 12);
    let expected = asset.cpu_vertex_normals().unwrap();
    let actual =
        pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download()).unwrap();
    assert_normals_close(&expected, &actual);
}

#[cfg(feature = "gpu-core")]
#[test]
fn prepared_scene_assets_are_isolated() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let first_mesh = adversarial_soup();
    let second_mesh = scale_extreme_soup();
    let mut scene = gpu_asset::GpuPreparedScene::new(device);
    let first = scene.upload(&first_mesh).unwrap();
    let second = scene.upload(&second_mesh).unwrap();
    let second_generation = scene.asset(second).unwrap().generations();
    scene
        .asset_mut(first)
        .unwrap()
        .update_positions(7, &[[10.0, 10.0, 10.0]])
        .unwrap();
    assert_eq!(
        scene.asset(second).unwrap().generations(),
        second_generation
    );

    let second_asset = scene.asset_mut(second).unwrap();
    let expected = second_asset.cpu_vertex_normals().unwrap();
    let actual = pollster::block_on(
        second_asset
            .compute_vertex_normals_resident()
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_normals_close(&expected, &actual);
    assert_eq!(
        scene.asset(second).unwrap().generations(),
        second_generation
    );
}

#[cfg(feature = "gpu-core")]
#[test]
fn recorded_device_failure_blocks_future_work() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = adversarial_soup();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    device.inject_device_error_for_test("synthetic device loss");
    assert!(matches!(
        device.prepare_mesh(&mesh),
        Err(GpuMeshAssetError::DeviceUnavailable(message))
            if message == "synthetic device loss"
    ));
    assert!(matches!(
        asset.compute_vertex_normals_resident(),
        Err(GpuMeshAssetError::DeviceUnavailable(message))
            if message == "synthetic device loss"
    ));
}

#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
fn grid_mesh(width: usize, height: usize) -> Mesh {
    let vertex_count = (width + 1) * (height + 1);
    let mut vertices = Vec::with_capacity(vertex_count);
    for y in 0..=height {
        for x in 0..=width {
            let xf = x as f32 * 0.01;
            let yf = y as f32 * 0.01;
            vertices.push([xf, yf, (xf * 0.31).sin() * (yf * 0.23).cos()]);
        }
    }
    let mut triangles = Vec::with_capacity(width * height * 2);
    for y in 0..height {
        for x in 0..width {
            let a = (y * (width + 1) + x) as u32;
            let b = a + 1;
            let c = a + (width + 1) as u32;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
fn distribution_ms(samples: &[std::time::Duration]) -> (f64, f64, f64, f64) {
    let mut values: Vec<_> = samples
        .iter()
        .map(|sample| sample.as_secs_f64() * 1_000.0)
        .collect();
    values.sort_by(f64::total_cmp);
    let percentile = |fraction: f64| {
        let index = ((values.len() - 1) as f64 * fraction).ceil() as usize;
        values[index]
    };
    let median = percentile(0.5);
    let mut deviations: Vec<_> = values.iter().map(|value| (value - median).abs()).collect();
    deviations.sort_by(f64::total_cmp);
    let mad = deviations[deviations.len() / 2];
    (median, percentile(0.95), percentile(0.99), mad)
}

#[cfg(all(feature = "gpu-core", not(target_arch = "wasm32")))]
#[test]
#[ignore = "manual same-hardware cold/resident/readback A/B distribution"]
fn benchmark_gpu_mesh_asset_normals() {
    use std::time::Instant;

    const SAMPLES: usize = 13;
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let mesh = grid_mesh(512, 512);
    let mut cold = Vec::with_capacity(SAMPLES);
    let mut warm = Vec::with_capacity(SAMPLES);
    let mut readback = Vec::with_capacity(SAMPLES);
    let mut cpu = Vec::with_capacity(SAMPLES);

    let mut asset = device.prepare_mesh(&mesh).unwrap();
    pollster::block_on(asset.compute_vertex_normals_resident().unwrap().wait()).unwrap();
    let preflight_gpu =
        pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download()).unwrap();
    let preflight_cpu = asset.cpu_vertex_normals().unwrap();
    assert_normals_close(&preflight_cpu, &preflight_gpu);
    assert!(
        preflight_gpu
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut one_shot = device.prepare_mesh(&mesh).unwrap();
        pollster::block_on(one_shot.compute_vertex_normals_resident().unwrap().wait()).unwrap();
        cold.push(start.elapsed());

        let start = Instant::now();
        pollster::block_on(asset.compute_vertex_normals_resident().unwrap().wait()).unwrap();
        warm.push(start.elapsed());

        let start = Instant::now();
        let gpu_normals =
            pollster::block_on(asset.compute_vertex_normals_resident().unwrap().download())
                .unwrap();
        readback.push(start.elapsed());

        let start = Instant::now();
        let cpu_normals = asset.cpu_vertex_normals().unwrap();
        cpu.push(start.elapsed());
        assert_normals_close(&cpu_normals, &gpu_normals);
    }
    let cold_stats = distribution_ms(&cold);
    let warm_stats = distribution_ms(&warm);
    let readback_stats = distribution_ms(&readback);
    let cpu_stats = distribution_ms(&cpu);
    eprintln!(
        "adapter={} vertices={} triangles={} samples={SAMPLES}",
        device.adapter_name(),
        mesh.vertices().len(),
        mesh.triangles().len(),
    );
    eprintln!("lane                         median       p95       p99       MAD");
    eprintln!(
        "cold upload+resident wait {:10.3} {:9.3} {:9.3} {:9.3}",
        cold_stats.0, cold_stats.1, cold_stats.2, cold_stats.3
    );
    eprintln!(
        "warm resident wait        {:10.3} {:9.3} {:9.3} {:9.3}",
        warm_stats.0, warm_stats.1, warm_stats.2, warm_stats.3
    );
    eprintln!(
        "GPU explicit CPU readback {:10.3} {:9.3} {:9.3} {:9.3}",
        readback_stats.0, readback_stats.1, readback_stats.2, readback_stats.3
    );
    eprintln!(
        "CPU reference             {:10.3} {:9.3} {:9.3} {:9.3}",
        cpu_stats.0, cpu_stats.1, cpu_stats.2, cpu_stats.3
    );
    eprintln!(
        "warm-resident/CPU speedup {:.2}x (same algorithm; internal A/B, not a vendor comparison)",
        cpu_stats.0 / warm_stats.0
    );
    assert!(
        warm_stats.0 < cpu_stats.0,
        "reject resident GPU recommendation: warm median {:.3} ms is not below CPU {:.3} ms",
        warm_stats.0,
        cpu_stats.0
    );
}
