#![cfg(feature = "gpu-core")]
use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_simplify::GpuResidentSimplifyError;
use crater::{Mesh, MeshSimplifyOptions, primitives, simplify_mesh};

#[test]
fn resident_small_returns_all_ordered_fields_and_validates_ownership() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(error) => panic!("{error}"),
    };
    println!(
        "adapter {} {:?}",
        device.adapter_name(),
        device.adapter_backend()
    );
    let mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let different = device.prepare_mesh(&mesh).unwrap();
    for count in [960, 956, 944, 480] {
        let options = MeshSimplifyOptions::triangle_count(count);
        let expected = simplify_mesh(&mesh, options).unwrap();
        let mut prepared = device
            .prepare_resident_simplifier(&asset, &mesh, options)
            .unwrap();
        assert!(matches!(
            pollster::block_on(prepared.run(&different)),
            Err(GpuResidentSimplifyError::StaleAsset)
        ));
        for _ in 0..2 {
            let result = pollster::block_on(prepared.run(&asset)).unwrap();
            assert_eq!(
                (result.vertex_count(), result.triangle_count()),
                (expected.mesh.vertex_count(), expected.mesh.triangle_count())
            );
            assert!(
                result
                    .position_buffer()
                    .usage()
                    .contains(wgpu::BufferUsages::VERTEX)
            );
            assert!(
                result
                    .index_buffer()
                    .usage()
                    .contains(wgpu::BufferUsages::INDEX)
            );
            let full = pollster::block_on(result.download()).unwrap();
            assert_eq!(full.report, expected.report);
            assert_eq!(format!("{full:?}"), format!("{expected:?}"));
        }
    }
    // The four faces form a closed oriented tetrahedron. Every potential
    // collapse would leave two coincident facets, exercising exhaustion of
    // the device queue and source-order rejection accounting.
    let tetra = Mesh::new(
        vec![
            [0.0, -0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    .unwrap();
    let tetra_asset = device.prepare_mesh(&tetra).unwrap();
    let options = MeshSimplifyOptions::triangle_count(2);
    let expected = simplify_mesh(&tetra, options).unwrap();
    let mut work = device
        .prepare_resident_simplifier(&tetra_asset, &tetra, options)
        .unwrap();
    let output = pollster::block_on(work.run(&tetra_asset)).unwrap();
    assert_eq!(
        pollster::block_on(output.download()).unwrap().report,
        expected.report
    );
    let signed = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        tetra.triangles().to_vec(),
    )
    .unwrap();
    assert!(matches!(
        device.prepare_resident_simplifier(&tetra_asset, &signed, options),
        Err(GpuResidentSimplifyError::MeshMismatch)
    ));
    let odd = MeshSimplifyOptions::triangle_count(959);
    assert!(matches!(
        device.prepare_resident_simplifier(&asset, &mesh, odd),
        Err(GpuResidentSimplifyError::Unsupported(_))
    ));
    let nv = mesh.vertex_count();
    let mut ordered = mesh
        .triangles()
        .iter()
        .rev()
        .map(|t| t.map(|v| (nv - 1 - v as usize) as u32))
        .collect::<Vec<_>>();
    ordered.rotate_left(11);
    let reversed = Mesh::new(mesh.vertices().iter().rev().copied().collect(), ordered).unwrap();
    let reordered_asset = device.prepare_mesh(&reversed).unwrap();
    let options = MeshSimplifyOptions::triangle_count(952);
    let expected = simplify_mesh(&reversed, options).unwrap();
    let mut work = device
        .prepare_resident_simplifier(&reordered_asset, &reversed, options)
        .unwrap();
    let got = pollster::block_on(
        pollster::block_on(work.run(&reordered_asset))
            .unwrap()
            .download(),
    )
    .unwrap();
    assert_eq!(format!("{got:?}"), format!("{expected:?}"));
    let tiny = Mesh::new(
        tetra
            .vertices()
            .iter()
            .map(|p| p.map(|x| x * 1.0e-10))
            .collect(),
        tetra.triangles().to_vec(),
    )
    .unwrap();
    let tiny_asset = device.prepare_mesh(&tiny).unwrap();
    let mut uncertain = device
        .prepare_resident_simplifier(&tiny_asset, &tiny, MeshSimplifyOptions::triangle_count(2))
        .unwrap();
    for _ in 0..2 {
        assert!(matches!(
            pollster::block_on(uncertain.run(&tiny_asset)),
            Err(GpuResidentSimplifyError::Unsupported(_))
        ));
    }
    let separate = pollster::block_on(GpuMeshDevice::request()).unwrap();
    assert!(matches!(
        separate.prepare_resident_simplifier(&asset, &mesh, options),
        Err(GpuResidentSimplifyError::Gpu(GpuMeshAssetError::Execution(
            _
        )))
    ));
    for invalid in [
        MeshSimplifyOptions::triangle_ratio(f32::NAN),
        MeshSimplifyOptions {
            maximum_quadric_error: Some(-1.0),
            ..options
        },
        MeshSimplifyOptions {
            minimum_triangle_area: -1.0,
            ..options
        },
        MeshSimplifyOptions {
            maximum_normal_deviation_radians: f64::INFINITY,
            ..options
        },
    ] {
        let expected = simplify_mesh(&mesh, invalid).unwrap_err().to_string();
        assert!(
            matches!(device.prepare_resident_simplifier(&asset,&mesh,invalid),Err(GpuResidentSimplifyError::Simplify(e))if e.to_string()==expected)
        );
    }
    let invalid = MeshSimplifyOptions::triangle_count(0);
    let expected = simplify_mesh(&mesh, invalid).unwrap_err().to_string();
    assert!(
        matches!(device.prepare_resident_simplifier(&asset,&mesh,invalid),Err(GpuResidentSimplifyError::Simplify(e))if e.to_string()==expected)
    );
    let options = MeshSimplifyOptions::triangle_ratio(0.5);
    let mut stale = device
        .prepare_resident_simplifier(&asset, &mesh, options)
        .unwrap();
    asset.update_positions(0, &[[0.0, 1.25, 0.0]]).unwrap();
    assert!(matches!(
        pollster::block_on(stale.run(&asset)),
        Err(GpuResidentSimplifyError::StaleAsset)
    ));
    assert!(matches!(
        device.prepare_resident_simplifier(&asset, &mesh, options),
        Err(GpuResidentSimplifyError::MeshMismatch)
    ));
    let open = Mesh::new(
        vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    assert!(matches!(
        device.prepare_resident_simplifier(&device.prepare_mesh(&open).unwrap(), &open, options),
        Err(GpuResidentSimplifyError::Unsupported(_))
    ));
}

#[test]
fn resident_medium_returns_the_complete_public_result() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(error) => panic!("{error}"),
    };
    println!(
        "adapter {} {:?}",
        device.adapter_name(),
        device.adapter_backend()
    );
    let mesh = primitives::deformed_sphere(1.0, 160, 96).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let options = MeshSimplifyOptions::triangle_ratio(0.5);
    let reference = simplify_mesh(&mesh, options).unwrap();
    assert_eq!(reference.report.accepted_collapses, 7_600);
    assert_eq!(reference.report.rejections.stale_candidates, 36_120);
    let mut prepared = device
        .prepare_resident_simplifier(&asset, &mesh, options)
        .unwrap();
    for _ in 0..2 {
        let result = pollster::block_on(prepared.run(&asset)).unwrap();
        assert_eq!(
            (result.vertex_count(), result.triangle_count()),
            (7_602, 15_200)
        );
        let decoded = pollster::block_on(result.download()).unwrap();
        assert_eq!(decoded.report, reference.report);
        assert_eq!(decoded.mesh.fingerprint(), reference.mesh.fingerprint());
        assert_eq!(decoded.mesh.triangles(), reference.mesh.triangles());
        assert!(
            decoded
                .mesh
                .vertices()
                .iter()
                .zip(reference.mesh.vertices())
                .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits))
        );
    }
}

/// It once waited for a signal that only browsers send by themselves.
#[test]
fn packed_simplification_ends_without_a_browser() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => device,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(error) => panic!("{error}"),
    };
    let mesh = primitives::deformed_sphere(1.0, 64, 32).unwrap();
    let asset = device.prepare_mesh(&mesh).unwrap();
    let mut simplifier = device.prepare_surface_simplifier(&asset, &mesh).unwrap();
    let target = crater::SimplifyTarget::TriangleRatio(0.5);
    let packed = simplifier.simplify_packed_async(&asset, target);
    let (_, positions, indices) = pollster::block_on(packed).unwrap();
    assert!(positions.size() > 0 && indices.size() > 0);
}
