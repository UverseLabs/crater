use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_offset::GpuOffsetError;
use crater::offset::{
    MeshOffsetOptions, OffsetError, OffsetIntersectionKind, OffsetIntersectionPolicy,
    OffsetOperation, PreparedMeshOffset,
};
use crater::{Mesh, primitives};

fn kind(value: OffsetIntersectionKind) -> u32 {
    match value {
        OffsetIntersectionKind::Crossing => 1,
        OffsetIntersectionKind::DegenerateContact => 2,
        OffsetIntersectionKind::SharedCornerOverlap => 3,
        OffsetIntersectionKind::SharedEdgeFold => 4,
        OffsetIntersectionKind::CoincidentFacets => 5,
    }
}

#[test]
fn contact_offset_orders_pairs_preserves_owned_outputs_and_errors() {
    let device = match pollster::block_on(GpuMeshDevice::request()) {
        Ok(d) => d,
        Err(GpuMeshAssetError::AdapterUnavailable) => return,
        Err(e) => panic!("failed to request device: {e}"),
    };
    println!(
        "adapter {} {:?}",
        device.adapter_name(),
        device.adapter_backend()
    );
    let cube = primitives::cube(1.).unwrap();
    let n = cube.vertex_count() as u32;
    let mut p = cube.vertices().to_vec();
    p.extend(
        cube.vertices()
            .iter()
            .map(|v| [v[0] + 0.3125, v[1] + 0.25, v[2] + 0.125]),
    );
    let mut t = cube.triangles().to_vec();
    t.extend(cube.triangles().iter().map(|f| f.map(|v| v + n)));
    let mesh = Mesh::new(p, t).unwrap();
    let opts = MeshOffsetOptions::default();
    let prep = PreparedMeshOffset::new(&mesh, opts).unwrap();
    let mut gpu = pollster::block_on(prep.try_prepare_contact_surface_gpu(&device))
        .unwrap()
        .expect("supported source");
    let mut previous = None;
    for distance in [0.0, 0.01] {
        let cpu = prep.apply(OffsetOperation::Surface { distance }).unwrap();
        let held = pollster::block_on(gpu.try_surface(distance))
            .unwrap()
            .expect("certified output");
        let words = pollster::block_on(held.read_words()).unwrap();
        let expected: Vec<_> = cpu
            .report
            .embedding
            .intersections
            .iter()
            .flat_map(|p| [p.triangle_a, p.triangle_b, kind(p.kind)])
            .collect();
        assert!(!expected.is_empty());
        let p = 26 + 4 * (mesh.vertex_count() + mesh.triangle_count());
        assert_eq!(words[4] as usize, expected.len() / 3);
        assert_eq!(words[1] as usize, cpu.report.embedding.candidate_pair_tests);
        assert_eq!(&words[p..], expected);
        if let Some((old, prior)) = previous.take() {
            let old: crater::gpu_offset::GpuContactSurfaceOffset = old;
            assert_eq!(pollster::block_on(old.read_words()).unwrap(), prior);
        }
        previous = Some((held, words));
    }
    assert!(matches!(
        pollster::block_on(gpu.try_surface(f64::NAN)),
        Err(GpuOffsetError::Offset(OffsetError::NonFiniteDistance))
    ));
    assert!(pollster::block_on(gpu.try_surface(1.0)).unwrap().is_none());
    for (policy, budget, retained) in [
        (OffsetIntersectionPolicy::DiagnoseExact, 100000, 1),
        (OffsetIntersectionPolicy::RejectExact, 100000, 1),
        (OffsetIntersectionPolicy::RejectExact, 1, 1),
    ] {
        let mut options = opts;
        options.intersections = policy;
        options.limits.maximum_candidate_pair_tests = budget;
        options.limits.maximum_retained_potential_pairs = retained;
        let p = PreparedMeshOffset::new(&mesh, options).unwrap();
        let cpu = p
            .apply(OffsetOperation::Surface { distance: 0.0 })
            .err()
            .unwrap();
        let mut g = pollster::block_on(p.try_prepare_contact_surface_gpu(&device))
            .unwrap()
            .unwrap();
        let Some(GpuOffsetError::Offset(actual)) = pollster::block_on(g.try_surface(0.0)).err()
        else {
            panic!("expected offset policy error")
        };
        assert_eq!(format!("{actual:?}"), format!("{cpu:?}"));
    }
}
