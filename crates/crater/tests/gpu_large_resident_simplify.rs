#![cfg(feature = "gpu-core")]

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_simplify::GpuResidentSimplifyError;
use crater::{Mesh, MeshSimplifyOptions, primitives, simplify_mesh};

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => {
            println!(
                "adapter {} {:?}",
                device.adapter_name(),
                device.adapter_backend()
            );
            Some(device)
        }
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("{error}"),
    }
}

fn compare(device: &GpuMeshDevice, mesh: &Mesh, options: MeshSimplifyOptions, repeats: usize) {
    let asset = device.prepare_mesh(mesh).unwrap();
    let expected = simplify_mesh(mesh, options).unwrap();
    let mut prepared =
        pollster::block_on(device.prepare_large_resident_simplifier(&asset, mesh, options))
            .unwrap();
    for _ in 0..repeats {
        let result = pollster::block_on(prepared.run(&asset)).unwrap();
        assert_eq!(result.vertex_count(), expected.mesh.vertex_count());
        assert_eq!(result.triangle_count(), expected.mesh.triangle_count());
        assert_eq!(
            result.collapse_events().is_some(),
            expected.report.accepted_collapses > 0
        );
        let raw = result.device();
        let staging = raw.create_buffer(&wgpu::BufferDescriptor {
            label: Some("external large result consumer"),
            size: 12,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = raw.create_command_encoder(&Default::default());
        for (index, buffer) in [
            result.position_buffer(),
            result.index_buffer(),
            result.report_buffer(),
        ]
        .into_iter()
        .enumerate()
        {
            encoder.copy_buffer_to_buffer(buffer, 0, &staging, (4 * index) as u64, 4);
        }
        result.queue().submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        raw.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        {
            let data = slice.get_mapped_range().unwrap();
            let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(
                [word(0), word(1), word(2)],
                [
                    expected.mesh.vertices()[0][0].to_bits(),
                    expected.mesh.triangles()[0][0],
                    0x31525343
                ]
            );
        }
        staging.unmap();
        let result = pollster::block_on(result.download()).unwrap();
        assert_eq!(result.mesh.fingerprint(), expected.mesh.fingerprint());
        assert!(
            result
                .mesh
                .vertices()
                .iter()
                .zip(expected.mesh.vertices())
                .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits))
        );
        assert_eq!(result.mesh.triangles(), expected.mesh.triangles());
        assert_eq!(result.report, expected.report);
    }
}

#[test]
fn explicit_large_route_preserves_original_cap_and_errors() {
    assert_eq!(
        std::mem::size_of::<crater::gpu_simplify::GpuResidentSimplifiedMesh<'_>>(),
        4 * std::mem::size_of::<usize>()
    );
    let Some(device) = device() else { return };
    let mesh = primitives::deformed_sphere(1.0, 144, 128).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let options = MeshSimplifyOptions::triangle_ratio(0.5);
    assert!(matches!(
        device.prepare_resident_simplifier(&asset, &mesh, options),
        Err(GpuResidentSimplifyError::Unsupported(
            "the resident solver supports at most 32768 triangles"
        ))
    ));
    let invalid = MeshSimplifyOptions::triangle_ratio(f32::NAN);
    let expected = simplify_mesh(&mesh, invalid).unwrap_err().to_string();
    assert!(
        matches!(pollster::block_on(device.prepare_large_resident_simplifier(&asset,&mesh,invalid)),Err(GpuResidentSimplifyError::Simplify(e)) if e.to_string()==expected)
    );
    assert!(matches!(
        pollster::block_on(device.prepare_large_resident_simplifier(
            &asset,
            &mesh,
            MeshSimplifyOptions::triangle_count(mesh.triangle_count() - 1)
        )),
        Err(GpuResidentSimplifyError::Unsupported(_))
    ));
    let other = primitives::deformed_sphere(0.75, 144, 128).unwrap();
    assert!(matches!(
        pollster::block_on(device.prepare_large_resident_simplifier(&asset, &other, options)),
        Err(GpuResidentSimplifyError::MeshMismatch)
    ));
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        assert!(matches!(
            pollster::block_on(device.prepare_large_resident_simplifier(&asset, &mesh, options)),
            Err(GpuResidentSimplifyError::Unsupported(_))
        ));
        return;
    }
    let mut prepared =
        pollster::block_on(device.prepare_large_resident_simplifier(&asset, &mesh, options))
            .unwrap();
    let mut mutable_asset = device.prepare_mesh(&mesh).unwrap();
    assert!(matches!(
        pollster::block_on(prepared.run(&mutable_asset)),
        Err(GpuResidentSimplifyError::StaleAsset)
    ));
    let mut mutable_prepared = pollster::block_on(device.prepare_large_resident_simplifier(
        &mutable_asset,
        &mesh,
        options,
    ))
    .unwrap();
    mutable_asset
        .update_positions(0, &[[0., 1.25, 0.]])
        .unwrap();
    assert!(matches!(
        pollster::block_on(mutable_prepared.run(&mutable_asset)),
        Err(GpuResidentSimplifyError::StaleAsset)
    ));
}

#[test]
fn large_resident_outputs_and_repeated_run_match() {
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    let mesh = primitives::deformed_sphere(1., 144, 128).unwrap();
    compare(&device, &mesh, MeshSimplifyOptions::triangle_ratio(0.5), 2);
    let small = primitives::deformed_sphere(1., 32, 16).unwrap();
    let tiny = Mesh::new(
        small
            .vertices()
            .iter()
            .map(|p| p.map(|x| x * 1e-12))
            .collect(),
        small.triangles().to_vec(),
    )
    .unwrap();
    let tiny_asset = device.prepare_mesh(&tiny).unwrap();
    let mut ambiguous = pollster::block_on(device.prepare_large_resident_simplifier(
        &tiny_asset,
        &tiny,
        MeshSimplifyOptions::triangle_ratio(0.5),
    ))
    .unwrap();
    assert!(matches!(
        pollster::block_on(ambiguous.run(&tiny_asset)),
        Err(GpuResidentSimplifyError::Unsupported(
            "geometric predicate is outside its certified interval"
        ))
    ));
    let ordinary_asset = device.prepare_mesh(&small).unwrap();
    let mut ordinary = device
        .prepare_resident_simplifier(
            &ordinary_asset,
            &small,
            MeshSimplifyOptions::triangle_ratio(0.5),
        )
        .unwrap();
    assert_eq!(
        pollster::block_on(ordinary.run(&ordinary_asset))
            .unwrap()
            .triangle_count(),
        480
    );
    compare(
        &device,
        &small,
        MeshSimplifyOptions::triangle_count(small.triangle_count()),
        1,
    );
    let tetra = Mesh::new(
        vec![[0., -0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    .unwrap();
    compare(&device, &tetra, MeshSimplifyOptions::triangle_count(2), 1);
}

#[test]
fn large_resident_forecast_threshold_and_one_attempt_tail_match() {
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    // The forecast scratch exactly fills the face workspace. A fallback
    // must stop reading it as soon as the ordered scan touches a face.
    let mesh = primitives::deformed_sphere(1., 128, 105).unwrap();
    assert_eq!(mesh.triangle_count(), 26_624);
    // One full progress interval and one more attempt. Repeat on the same
    // prepared solver to catch any deferred tournament state left behind.
    let target = mesh.triangle_count() - 2 * (512 + 1);
    compare(&device, &mesh, MeshSimplifyOptions::triangle_count(target), 2);
}

#[test]
fn large_resident_shallow_and_deep_tournaments_match_across_the_boundary() {
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    // The first two inputs fit in 64 leaves per bucket. The third
    // crosses the cutoff and needs parent minima. Repeat after a tail.
    for (slices, stacks, edges) in [(32, 16, 1440), (340, 258, 262_140), (264, 332, 262_152)] {
        let mesh = primitives::deformed_sphere(1., slices, stacks).unwrap();
        let faces = mesh.triangle_count();
        assert_eq!(3 * faces / 2, edges);
        let target = faces - 2 * (faces / 4).min(513);
        compare(&device, &mesh, MeshSimplifyOptions::triangle_count(target), 2);
    }
}

#[test]
#[ignore = "full-size physical GPU qualification"]
fn original_huge_mesh_and_report_match_at_half_target() {
    let device = device().expect("a physical GPU is required");
    assert_eq!(device.adapter_backend(), wgpu::Backend::Vulkan);
    let mesh = primitives::deformed_sphere(1., 512, 512).unwrap();
    assert_eq!(mesh.triangle_count(), 523_264);
    compare(&device, &mesh, MeshSimplifyOptions::triangle_ratio(0.5), 1);
}

#[test]
fn refined_large_rejects_an_inversion_before_the_next_legal_edge() {
    // All plane costs are zero. The uniquely shortest edge 0--1 would
    // reverse face [1, 2, 3]. The next shortest edge 3--4 is legal.
    let mesh = Mesh::new(
        vec![
            [0., -0.015625, 0.],
            [0., 0.015625, 0.],
            [-1., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [2., -1., 0.],
        ],
        vec![
            [1, 0, 2],
            [1, 2, 3],
            [1, 3, 4],
            [1, 4, 0],
            [5, 2, 0],
            [5, 3, 2],
            [5, 4, 3],
            [5, 0, 4],
        ],
    )
    .unwrap();
    let options = MeshSimplifyOptions::triangle_count(6);
    // Power-of-two scaling preserves the orientation and length ordering
    // while forcing the secondary geometric filter on every live face.
    let scale = 2.0_f32.powi(-40);
    let tiny = Mesh::new(
        mesh.vertices()
            .iter()
            .map(|point| point.map(|x| x * scale))
            .collect(),
        mesh.triangles().to_vec(),
    )
    .unwrap();
    let expected = simplify_mesh(&tiny, options).unwrap();
    assert_eq!(expected.report.rejections.normal_deviation, 1);
    assert_eq!(expected.report.accepted_collapses, 1);
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    compare(&device, &mesh, options, 1);
    let asset = device.prepare_mesh(&tiny).unwrap();
    let mut original =
        pollster::block_on(device.prepare_large_resident_simplifier(&asset, &tiny, options))
            .unwrap();
    assert!(matches!(
        pollster::block_on(original.run(&asset)),
        Err(GpuResidentSimplifyError::Unsupported(
            "geometric predicate is outside its certified interval"
        ))
    ));
    let mut refined =
        pollster::block_on(device.prepare_refined_large_resident_simplifier(&asset, &tiny, options))
            .unwrap();
    let result = pollster::block_on(refined.run(&asset)).unwrap();
    let actual = pollster::block_on(result.download()).unwrap();
    assert_eq!(actual.mesh.fingerprint(), expected.mesh.fingerprint());
    assert_eq!(actual.mesh.triangles(), expected.mesh.triangles());
    assert_eq!(actual.report, expected.report);
}

#[test]
fn large_resident_refinement_keeps_unreferenced_source_refusal() {
    // The size check passes. The incidence check must catch the unused vertex.
    let mesh = Mesh::new(
        vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [2., 3., 4.],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    .unwrap();
    let Some(device) = device() else { return };
    let options = MeshSimplifyOptions::triangle_count(2);
    let asset = device.prepare_mesh(&mesh).unwrap();
    for result in [
        pollster::block_on(device.prepare_large_resident_simplifier(&asset, &mesh, options)),
        pollster::block_on(device.prepare_refined_large_resident_simplifier(&asset, &mesh, options)),
    ] {
        assert!(matches!(
            result,
            Err(GpuResidentSimplifyError::Unsupported(
                "a closed unconstrained source with every vertex referenced is required"
            ))
        ));
    }
}

#[test]
fn refined_large_declines_a_collinear_transition() {
    // A combinatorially closed octahedron in the z=0 plane. Every edge costs
    // exactly zero, 0--1 is uniquely shortest, and the tie selects endpoint 0.
    // Face [1, 2, 3] becomes collinear on that first attempted collapse.
    let mesh = Mesh::new(
        vec![
            [0., 0., 0.],
            [0., 0.015625, 0.],
            [-1., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [2., -1., 0.],
        ],
        vec![
            [1, 0, 2], [1, 2, 3], [1, 3, 4], [1, 4, 0],
            [5, 2, 0], [5, 3, 2], [5, 4, 3], [5, 0, 4],
        ],
    )
    .unwrap();
    let options = MeshSimplifyOptions::triangle_count(6);
    let reference = simplify_mesh(&mesh, options).unwrap();
    assert!(reference.report.rejections.triangle_area > 0);
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut refined =
        pollster::block_on(device.prepare_refined_large_resident_simplifier(&asset, &mesh, options))
            .unwrap();
    assert!(matches!(
        pollster::block_on(refined.run(&asset)),
        Err(GpuResidentSimplifyError::Unsupported(
            "geometric predicate is outside its certified interval"
        ))
    ));
}

#[test]
fn refined_large_checks_public_input_degeneracy() {
    // Face [0, 2, 1] exactly meets the public relative degeneracy threshold.
    // The independently rounded greedy predicate gives 1.0000000000575112e-12.
    let mesh = Mesh::new(
        vec![
            [0., 0., 0.],
            [499998., 500000., 0.],
            [1000000., 1000000., 0.],
            [0., 0., 1000000.],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    .unwrap();
    let options = MeshSimplifyOptions::triangle_count(4);
    let reference = simplify_mesh(&mesh, options).unwrap();
    assert_eq!(reference.report.constraints.degenerate_facet_vertices, 0);
    assert_eq!(reference.report.topology_before.degenerate_triangles, 1);
    assert_eq!(reference.report.topology_after.degenerate_triangles, 1);
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    let asset = device.prepare_mesh(&mesh).unwrap();
    assert!(matches!(
        pollster::block_on(device.prepare_refined_large_resident_simplifier(&asset, &mesh, options)),
        Err(GpuResidentSimplifyError::Unsupported(_))
    ));
}

#[test]
fn refined_large_declines_a_marginal_new_face() {
    // Same threshold witness, now reached by the first legal collapse of the
    // shortest edge, 0--1, on a source with no topology defects.
    let mesh = Mesh::new(
        vec![
            [499998., 500000., 0.],
            [499998., 500064., 0.],
            [0., 0., 0.],
            [1000000., 1000000., 0.],
            [1000000., 2000000., 0.],
            [2000000., -1000000., 0.],
        ],
        vec![
            [1, 0, 2], [1, 2, 3], [1, 3, 4], [1, 4, 0],
            [5, 2, 0], [5, 3, 2], [5, 4, 3], [5, 0, 4],
        ],
    )
    .unwrap();
    let options = MeshSimplifyOptions::triangle_count(6);
    let reference = simplify_mesh(&mesh, options).unwrap();
    assert_eq!(reference.report.topology_before.degenerate_triangles, 0);
    assert_eq!(reference.report.accepted_collapses, 1);
    assert_eq!(reference.report.topology_after.degenerate_triangles, 1);
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut refined =
        pollster::block_on(device.prepare_refined_large_resident_simplifier(&asset, &mesh, options))
            .unwrap();
    assert!(matches!(
        pollster::block_on(refined.run(&asset)),
        Err(GpuResidentSimplifyError::Unsupported(
            "geometric predicate is outside its certified interval"
        ))
    ));
}

#[test]
fn refined_large_rechecks_small_edges_in_device_arithmetic() {
    let Some(device) = device() else { return };
    if device.adapter_backend() != wgpu::Backend::Vulkan {
        return;
    }
    let sphere = primitives::deformed_sphere(1., 32, 16).unwrap();
    for scale in [1e-12, 1.0, 1e12] {
        let mesh = Mesh::new(
            sphere.vertices().iter().map(|p| p.map(|x| x * scale)).collect(),
            sphere.triangles().to_vec(),
        )
        .unwrap();
        let options = MeshSimplifyOptions::triangle_ratio(0.5);
        let expected = simplify_mesh(&mesh, options).unwrap();
        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut prepared = pollster::block_on(
            device.prepare_refined_large_resident_simplifier(&asset, &mesh, options),
        )
        .unwrap();
        for _ in 0..2 {
            let result = pollster::block_on(prepared.run(&asset)).unwrap();
            let actual = pollster::block_on(result.download()).unwrap();
            assert_eq!(actual.mesh.fingerprint(), expected.mesh.fingerprint());
            assert_eq!(actual.mesh.triangles(), expected.mesh.triangles());
            assert_eq!(actual.report, expected.report);
        }
    }
}
