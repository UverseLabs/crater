use crater::exact_predicates::orient2d;
use crater::primitives::{deformed_sphere, uv_sphere};
use crater::{Backend, BooleanOperand, BooleanOperation, BooleanRequest, Engine, Mesh, MeshAttributes, MeshInstance, Vec3};

fn zero_area(mesh: &Mesh, t: [u32; 3]) -> bool {
    let [a, b, c] = t.map(|v| mesh.vertices()[v as usize].map(f64::from));
    [(0, 1), (1, 2), (2, 0)].into_iter().all(|(x, y)| {
        orient2d([a[x], a[y]], [b[x], b[y]], [c[x], c[y]]) == 0.0
    })
}

#[test]
fn rounded_cut_preserves_affine_uv_or_reports_the_incompatible_edge() {
    let attributed = |vertices, triangles: Vec<[u32; 3]>, uv: [f32; 4]| {
        let materials = (30..30 + triangles.len() as u32).collect();
        let attributes = MeshAttributes {
            tex_coords_0: Some(uv.into_iter().map(|u| [u, 0.]).collect()),
            ..Default::default()
        };
        Mesh::new_with_attributes(vertices, triangles, attributes, Some(materials)).unwrap()
    };
    let cutter = attributed(
        vec![[2., 1., -1.], [2., 1. + 2.0_f32.powi(-23), 7.],
             [-6., 1. - 2.0_f32.powi(-20), 7.], [10., 1. - 2.0_f32.powi(-20), 7.]],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], [0.; 4],
    );
    let run = |top_uv| {
        let body = attributed(
            vec![[0., 1., 0.], [4., 1., 0.], [2., 2., 0.], [2., 0., 0.]],
            vec![[0, 1, 2], [1, 0, 3]], [0., 0., top_uv, 0.],
        );
        Engine::default().boolean(&body, &cutter, BooleanRequest {
            backend: Backend::Cpu, operation: BooleanOperation::Intersection, ..Default::default()
        })
    };
    let result = run(0.).unwrap();
    assert_eq!(result.mesh.triangle_count(), 3);
    assert!(result.mesh.triangles().iter().all(|&t| !zero_area(&result.mesh, t)));
    assert!(result.triangle_provenance.as_deref().unwrap().iter().all(|p| {
        p.operand == BooleanOperand::A && p.source_triangle == 1 && p.material_id == Some(31)
    }));
    assert!(matches!(run(67_108_864.), Err(crater::Error::InvalidOutput(message))
        if message.contains("cannot preserve the vertex channels")));
}

#[test]
fn rounded_normal_on_a_real_cut_edge_retains_the_stored_sample() {
    // A face-deletion-minimal replay of Small Difference, pose 172. Source
    // vertex order and local radial normals are the original fixture's.
    let subset = |mesh: Mesh, faces: &[usize]| {
        let mut ids: Vec<_> = faces.iter().flat_map(|&f| mesh.triangles()[f]).collect();
        ids.sort_unstable();
        ids.dedup();
        let vertices: Vec<_> = ids.iter().map(|&v| mesh.vertices()[v as usize]).collect();
        let normals = vertices.iter().map(|&v| Vec3::from(v).normalize_or_zero().to_array()).collect();
        let triangles = faces.iter().map(|&f| mesh.triangles()[f].map(|v| ids.binary_search(&v).unwrap() as u32)).collect();
        Mesh::new_with_attributes(vertices, triangles, MeshAttributes { normals: Some(normals), ..Default::default() }, None).unwrap()
    };
    let body = subset(deformed_sphere(1.,32,16).unwrap(), &[741]);
    let cutter = subset(uv_sphere(0.82,160,96).unwrap(), &[27420,27458,27459]);
    let offset = Vec3::from_array([1058962036,1017265946,3168154629].map(f32::from_bits));
    let result = Engine::default().boolean_instances(
        MeshInstance::new(&body), MeshInstance::translated(&cutter, offset),
        BooleanRequest { operation: BooleanOperation::Difference, backend: Backend::Cpu, ..Default::default() },
    ).unwrap();
    assert!(result.mesh.triangles().iter().all(|&t| !zero_area(&result.mesh,t)));
    let mid = result.mesh.vertices().iter().position(|p| p.map(f32::to_bits) == [1057431456,3208754586,1046639300]).unwrap();
    assert_eq!(result.mesh.attributes().normals.as_ref().unwrap()[mid].map(f32::to_bits), [1057890478,3209456248,1047417540]);
}

/// Giant, fixed cutter, pose 9 from the public three-lane Boolean fixture.
/// The old cut had one face with distinct vertices and exactly zero area.
#[test]
#[ignore = "multi-million-triangle rounding regression"]
fn giant_pose_nine_retains_the_boundary_without_a_collinear_face() {
    let body = deformed_sphere(1.0, 1_152, 1_152).unwrap();
    let cutter = uv_sphere(0.82, 160, 96).unwrap();
    let translation = Vec3::from_array([1057937074, 1034120929, 1002618136].map(f32::from_bits));
    let a = MeshInstance::new(&body);
    let b = MeshInstance::translated(&cutter, translation);
    let engine = Engine::default();
    #[cfg(feature = "gpu-core")]
    let gpu = crater::GpuEngine::new_blocking().expect("rounding regression requires a GPU");
    for (operation, count, volume) in [
        (BooleanOperation::Difference, 2_248_042, 0x4004_ab4e_2f3e_1dcc),
        (BooleanOperation::Union, 2_248_874, 0x4013_9168_0554_9610),
    ] {
        let request = BooleanRequest { operation, backend: Backend::Cpu, ..Default::default() };
        let cpu = engine.boolean_instances(a, b, request).unwrap();
        let report = &cpu.diagnostics.output;
        assert_eq!((report.boundary_edges, report.non_manifold_edges, report.orientation_conflicts), (0, 0, 0));
        assert_eq!(cpu.mesh.triangle_count(), count);
        assert_eq!(report.signed_volume.to_bits(), volume);
        assert!(!cpu.mesh.triangles().iter().any(|&tri| zero_area(&cpu.mesh, tri)));
        // Both triangles covering the old neighbor inherit its source.
        let middle = [1060266571, 3208276318, 1016837421];
        let opposite = [1060226469, 3208301072, 1016802434];
        let replacements = cpu.mesh.triangles().iter().zip(cpu.triangle_provenance.as_deref().unwrap())
            .filter(|(t, p)| {
                let points = t.map(|v| cpu.mesh.vertices()[v as usize].map(f32::to_bits));
                p.operand == BooleanOperand::A && p.source_triangle == 2_007_944
                    && points.contains(&middle) && points.contains(&opposite)
            }).count();
        assert_eq!(replacements, 2, "{operation:?} replacement provenance");
        eprintln!("{operation:?}: mesh {}, volume bits {:016x}, slivers {}",
            cpu.mesh.fingerprint(), report.signed_volume.to_bits(), report.degenerate_triangles);
        #[cfg(feature = "gpu-core")]
        {
            let request = BooleanRequest { backend: Backend::Gpu, ..request };
            let host = gpu.boolean_instances_blocking(a, b, request).unwrap();
            assert_eq!(host.mesh.fingerprint(), cpu.mesh.fingerprint());
            assert_eq!(host.triangle_provenance, cpu.triangle_provenance);
            drop(host);
            let preview = gpu.prepare_surface_preview_instances_blocking(a, b, request).unwrap();
            let drawn = gpu.readback_surface_preview_blocking(preview).unwrap();
            let oriented = |mesh: &Mesh| {
                let mut faces: Vec<_> = mesh.triangles().iter().map(|t| {
                    let [p, q, r] = t.map(|v| mesh.vertices()[v as usize].map(f32::to_bits));
                    [p, q, r].min([q, r, p]).min([r, p, q])
                }).collect();
                faces.sort_unstable();
                faces
            };
            assert!(oriented(&drawn) == oriented(&cpu.mesh), "{operation:?} drawn buffers");
        }
    }
}
