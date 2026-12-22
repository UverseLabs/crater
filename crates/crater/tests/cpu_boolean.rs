use crater::primitives::{cube, deformed_sphere, sheet, uv_sphere};
use crater::{
    Backend, BooleanOperation, BooleanRequest, Engine, FillRule, Mat4, Mesh, MeshInstance, Vec3,
};

#[test]
fn cube_topology_is_closed_and_manifold() {
    let cube = cube(2.0).unwrap();
    let report = cube.topology_report();
    assert!(report.is_closed_manifold(), "{report:#?}");
    assert!((report.absolute_volume() - 8.0).abs() < 1.0e-5);
}

#[test]
fn topology_report_detects_non_manifold_edge() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    assert_eq!(mesh.topology_report().non_manifold_edges, 1);
}

#[test]
fn disjoint_intersection_is_empty_without_sampling() {
    let a = cube(1.0).unwrap();
    let b = cube(1.0).unwrap();
    let engine = Engine::default();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Intersection,
        backend: Backend::Cpu,
        resolution: 24,
        ..BooleanRequest::default()
    };
    let result = engine
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::splat(5.0)),
            request,
        )
        .unwrap();
    assert_eq!(result.mesh.triangle_count(), 0);
    assert_eq!(result.stats.field_samples, 0);
}

#[test]
fn grazing_intersection_stays_closed_inside_the_padded_grid() {
    let a = deformed_sphere(1.0, 160, 96).unwrap();
    let b = uv_sphere(0.82, 160, 96).unwrap();
    let result = Engine::builder()
        .cpu_threads(4)
        .build()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(1.15, 0.1, 0.0)),
            BooleanRequest {
                algorithm: crater::BooleanAlgorithm::Field,
                operation: BooleanOperation::Intersection,
                backend: Backend::Cpu,
                resolution: 64,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
}

#[test]
fn difference_produces_real_cut_surface_and_reuses_bvh() {
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 20, 12).unwrap();
    let engine = Engine::builder().cpu_threads(4).build();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        backend: Backend::Cpu,
        resolution: 34,
        ..BooleanRequest::default()
    };
    let first = engine
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.0, 0.0)),
            request,
        )
        .unwrap();
    assert!(first.mesh.triangle_count() > 100, "{:#?}", first.stats);
    assert!(
        first.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        first.diagnostics.output
    );
    let cube_volume = a.topology_report().absolute_volume();
    let result_volume = first.diagnostics.output.absolute_volume();
    assert!(result_volume > 0.0 && result_volume < cube_volume);
    assert_eq!(first.stats.cache.bvh_misses, 2);

    let second = engine
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.5, 0.0, 0.0)),
            request,
        )
        .unwrap();
    assert_eq!(second.stats.cache.bvh_hits, 2);
    assert_eq!(second.stats.cache.bvh_misses, 0);
}

#[test]
fn explicit_input_preparation_keeps_first_boolean_result_cold() {
    let a = cube(2.0).unwrap();
    let b = uv_sphere(0.85, 20, 12).unwrap();
    let engine = Engine::builder().cpu_threads(4).build();

    let prepared = engine.prepare_meshes(&a, &b);
    assert_eq!(prepared.cache_hits, 0);
    assert_eq!(prepared.cache_misses, 2);
    assert_eq!(prepared.entry_count, 2);
    assert!(prepared.resident_bytes > 0);

    let result = engine
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::new(0.65, 0.0, 0.0)),
            BooleanRequest {
                operation: BooleanOperation::Difference,
                backend: Backend::Cpu,
                ..BooleanRequest::default()
            },
        )
        .unwrap();
    assert_eq!(result.stats.cache.bvh_hits, 2);
    assert_eq!(result.stats.cache.bvh_misses, 0);
    assert_eq!(result.stats.cache.surface_preview_plan_hits, 0);
    assert_eq!(result.stats.cache.surface_materialized_hits, 0);
    assert!(result.diagnostics.output.is_closed_manifold());

    let repeated_preparation = engine.prepare_meshes(&a, &b);
    assert_eq!(repeated_preparation.cache_hits, 2);
    assert_eq!(repeated_preparation.cache_misses, 0);
}

#[test]
fn oriented_open_sheet_cuts_a_closed_mesh() {
    let a = cube(2.0).unwrap();
    let b = sheet(4.0).unwrap();
    let engine = Engine::builder().cpu_threads(4).build();
    let request = BooleanRequest {
        algorithm: crater::BooleanAlgorithm::Field,
        operation: BooleanOperation::Difference,
        fill_rule_b: FillRule::OrientedSheet,
        backend: Backend::Cpu,
        resolution: 30,
        ..BooleanRequest::default()
    };
    let result = engine
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::with_transform(&b, Mat4::from_rotation_x(0.0)),
            request,
        )
        .unwrap();
    let volume = result.diagnostics.output.absolute_volume();
    assert!(volume > 2.5 && volume < 5.5, "volume={volume}");
    assert!(
        result.diagnostics.output.is_closed_manifold(),
        "{:#?}",
        result.diagnostics.output
    );
}
