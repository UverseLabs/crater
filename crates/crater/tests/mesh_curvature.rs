use std::hint::black_box;
use std::time::{Duration, Instant};

use approx::assert_relative_eq;
use crater::{Mesh, Result, primitives};
use glam::DVec3;

// This integration test includes the isolated implementation directly so the
// feature can be validated before the parent task adds public crate exports.
#[allow(dead_code)]
#[path = "../src/curvature.rs"]
mod curvature;

use curvature::{
    CurvatureAreaWeighting, CurvatureError, CurvatureExecution, CurvatureFeatureKind,
    CurvatureOptions, MeshCurvature, PreparedInteriorAngleDefects, VertexCurvatureTopology,
    analyze_curvature,
    analyze_curvature_batch, curvature_face_data_element_size_for_test,
    validate_curvature_layout_for_test,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn prepared_interior_angle_defects_match_full_analysis_without_caching_results() -> TestResult {
    let tetrahedron = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )?;
    for mesh in [tetrahedron, primitives::uv_sphere(1.5, 24, 12)?] {
        let full = analyze_curvature(&mesh, CurvatureOptions::default())?;
        let prepared = PreparedInteriorAngleDefects::new(&mesh)?;
        let first = prepared.sample();
        assert_eq!(first, prepared.sample());
        assert_eq!(first.len(), mesh.vertex_count());
        for (index, &defect) in first.iter().enumerate() {
            assert_eq!(
                defect.to_bits(),
                (std::f64::consts::TAU - full.vertices[index].incident_angle_sum).to_bits()
            );
        }
    }
    Ok(())
}

#[test]
fn prepared_interior_angle_defects_reject_open_and_unreferenced_vertices() -> TestResult {
    let open = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )?;
    assert!(matches!(
        PreparedInteriorAngleDefects::new(&open),
        Err(CurvatureError::InvalidInteriorAngleDefect { .. })
    ));
    let unreferenced = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 2.0, 2.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )?;
    assert!(matches!(
        PreparedInteriorAngleDefects::new(&unreferenced),
        Err(CurvatureError::InvalidInteriorAngleDefect { vertex: 4 })
    ));
    Ok(())
}

#[test]
fn planar_interior_is_flat_and_boundary_semantics_are_explicit() -> TestResult {
    let mesh = planar_grid(7, 7, 0.5)?;
    let result = analyze_curvature(&mesh, CurvatureOptions::default())?;
    let center = result.vertex(3 * 7 + 3).expect("center vertex");

    assert_eq!(
        center.validity.topology(),
        VertexCurvatureTopology::InteriorManifold
    );
    assert_relative_eq!(
        center.signed_mean_curvature.unwrap(),
        0.0,
        epsilon = 1.0e-12
    );
    assert_relative_eq!(center.gaussian_curvature.unwrap(), 0.0, epsilon = 1.0e-12);
    assert_eq!(center.principal_curvatures, Some([0.0, 0.0]));
    assert_eq!(center.mean_curvature_magnitude, Some(0.0));
    assert_eq!(center.shape_index, None);
    assert_eq!(center.feature, CurvatureFeatureKind::Flat);

    let straight_boundary = result.vertex(3).expect("boundary vertex");
    assert_eq!(
        straight_boundary.validity.topology(),
        VertexCurvatureTopology::BoundaryManifold
    );
    assert!(straight_boundary.gaussian_curvature.is_none());
    assert!(straight_boundary.principal_curvatures.is_none());
    assert!(straight_boundary.signed_mean_curvature.is_none());
    assert!(straight_boundary.mean_curvature_magnitude.is_none());
    assert_relative_eq!(
        DVec3::from_array(straight_boundary.cotangent_laplace_vector).length(),
        2.0,
        epsilon = 1.0e-12
    );
    assert_relative_eq!(
        straight_boundary.boundary_geodesic_defect_density.unwrap(),
        0.0,
        epsilon = 1.0e-12
    );

    let corner = result.vertex(0).expect("corner vertex");
    assert!(corner.boundary_geodesic_defect_density.unwrap() > 0.0);
    assert_eq!(result.summary.interior_manifold_vertices, 25);
    assert_eq!(result.summary.boundary_manifold_vertices, 24);
    assert_eq!(result.summary.non_manifold_vertices, 0);
    assert_eq!(
        result.provenance.incident_triangle_entries(),
        mesh.triangle_count() * 3
    );
    assert!(result.provenance.neighbor_entries() > 0);
    Ok(())
}

#[test]
fn flat_single_triangle_exposes_boundary_conormal_but_not_mean_curvature() -> TestResult {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )?;
    let result = analyze_curvature(&mesh, CurvatureOptions::default())?;
    let corner = result.vertex(0).unwrap();

    assert_eq!(
        corner.validity.topology(),
        VertexCurvatureTopology::BoundaryManifold
    );
    assert_relative_eq!(corner.cotangent_laplace_vector[0], -1.0, epsilon = 1.0e-12);
    assert_relative_eq!(corner.cotangent_laplace_vector[1], -1.0, epsilon = 1.0e-12);
    assert_relative_eq!(corner.cotangent_laplace_vector[2], 0.0, epsilon = 1.0e-12);
    assert!(corner.mean_curvature_magnitude.is_none());
    assert!(corner.signed_mean_curvature.is_none());
    assert!(corner.gaussian_curvature.is_none());
    assert!(corner.boundary_geodesic_defect_density.is_some());
    Ok(())
}

#[test]
fn sphere_converges_to_analytic_mean_gaussian_and_principal_curvature() -> TestResult {
    let radius = 2.0;
    let segments = 96;
    let rings = 48;
    let mesh = primitives::uv_sphere(radius, segments, rings)?;
    let result = analyze_curvature(&mesh, CurvatureOptions::default())?;
    let analytic_mean = 1.0 / f64::from(radius);
    let analytic_gaussian = analytic_mean * analytic_mean;
    // primitives::uv_sphere stores ring 1 at index 1. Ring `rings / 2` is the
    // equator and avoids the deliberately extraordinary pole vertices.
    let equator = 1 + (rings / 2 - 1) * segments;
    let sample = result.vertex(equator).expect("equator vertex");

    assert_eq!(
        sample.validity.topology(),
        VertexCurvatureTopology::InteriorManifold
    );
    assert_relative_eq!(
        sample.signed_mean_curvature.unwrap(),
        analytic_mean,
        max_relative = 0.025
    );
    assert_relative_eq!(
        sample.mean_curvature_magnitude.unwrap(),
        analytic_mean,
        max_relative = 0.025
    );
    assert_relative_eq!(
        sample.gaussian_curvature.unwrap(),
        analytic_gaussian,
        max_relative = 0.04
    );
    let [minimum, maximum] = sample.principal_curvatures.unwrap();
    assert_relative_eq!(minimum, analytic_mean, max_relative = 0.05);
    assert_relative_eq!(maximum, analytic_mean, max_relative = 0.05);
    assert_eq!(sample.feature, CurvatureFeatureKind::ConvexElliptic);
    assert_eq!(result.summary.boundary_manifold_vertices, 0);
    assert_eq!(result.summary.non_manifold_vertices, 0);
    assert_eq!(
        result.summary.vertices_with_principal_estimates,
        mesh.vertex_count()
    );
    Ok(())
}

#[test]
fn cylinder_side_recovers_one_flat_and_one_radial_principal_direction() -> TestResult {
    let radius = 2.0;
    let radial_segments = 96;
    let axial_segments = 8;
    let mesh = open_cylinder(radius, 6.0, radial_segments, axial_segments)?;
    let result = analyze_curvature(&mesh, CurvatureOptions::default())?;
    let analytic_maximum = 1.0 / f64::from(radius);
    let middle_ring = axial_segments / 2;
    let sample_index = middle_ring * radial_segments;
    let sample = result.vertex(sample_index).expect("middle cylinder vertex");

    assert_eq!(
        sample.validity.topology(),
        VertexCurvatureTopology::InteriorManifold
    );
    assert_relative_eq!(sample.gaussian_curvature.unwrap(), 0.0, epsilon = 1.0e-10);
    assert_relative_eq!(
        sample.signed_mean_curvature.unwrap(),
        analytic_maximum * 0.5,
        max_relative = 0.025
    );
    assert_relative_eq!(
        sample.mean_curvature_magnitude.unwrap(),
        analytic_maximum * 0.5,
        max_relative = 0.025
    );
    let [minimum, maximum] = sample.principal_curvatures.unwrap();
    assert_relative_eq!(minimum, 0.0, epsilon = 2.0e-8);
    assert_relative_eq!(maximum, analytic_maximum, max_relative = 0.03);
    assert_eq!(sample.feature, CurvatureFeatureKind::Ridge);

    let boundary = result.vertex(0).expect("cylinder boundary");
    assert_eq!(
        boundary.validity.topology(),
        VertexCurvatureTopology::BoundaryManifold
    );
    assert!(boundary.gaussian_curvature.is_none());
    assert!(boundary.boundary_geodesic_defect_density.is_some());
    assert!(boundary.mean_curvature_magnitude.is_none());
    assert!(boundary.signed_mean_curvature.is_none());
    Ok(())
}

#[test]
fn reversed_winding_reverses_signed_but_not_intrinsic_curvature() -> TestResult {
    let outward = primitives::uv_sphere(1.5, 64, 32)?;
    let inward = Mesh::new(
        outward.vertices().to_vec(),
        outward
            .triangles()
            .iter()
            .map(|&[a, b, c]| [a, c, b])
            .collect(),
    )?;
    let outward_result = analyze_curvature(&outward, CurvatureOptions::default())?;
    let inward_result = analyze_curvature(&inward, CurvatureOptions::default())?;
    let vertex = 1 + (32 / 2 - 1) * 64;
    let outside = outward_result.vertex(vertex).unwrap();
    let inside = inward_result.vertex(vertex).unwrap();

    assert_relative_eq!(
        outside.signed_mean_curvature.unwrap(),
        -inside.signed_mean_curvature.unwrap(),
        epsilon = 1.0e-12
    );
    assert_relative_eq!(
        outside.gaussian_curvature.unwrap(),
        inside.gaussian_curvature.unwrap(),
        epsilon = 1.0e-12
    );
    assert_eq!(outside.feature, CurvatureFeatureKind::ConvexElliptic);
    assert_eq!(inside.feature, CurvatureFeatureKind::ConcaveElliptic);
    Ok(())
}

#[test]
fn pathological_soup_reports_each_invalidity_without_repair() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [3.0, 0.0, 1.0],
            [6.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [99.0, 99.0, 99.0],
        ],
        vec![
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4], // three uses of edge 0--1
            [5, 6, 7],
            [5, 6, 8],   // identical direction on edge 5--6
            [9, 10, 11], // collinear
        ],
    )?;
    let before = mesh.topology_report();
    let result = analyze_curvature(&mesh, CurvatureOptions::default())?;

    for vertex in [0, 1] {
        let sample = result.vertex(vertex).unwrap();
        assert!(sample.validity.non_manifold_edges > 0);
        assert_eq!(
            sample.validity.topology(),
            VertexCurvatureTopology::NonManifold
        );
        assert!(sample.principal_curvatures.is_none());
    }
    for vertex in [5, 6] {
        let sample = result.vertex(vertex).unwrap();
        assert!(sample.validity.orientation_conflict_edges > 0);
        assert!(sample.signed_mean_curvature.is_none());
        assert!(sample.principal_curvatures.is_none());
    }
    for vertex in [9, 10, 11] {
        let sample = result.vertex(vertex).unwrap();
        assert_eq!(sample.validity.degenerate_triangles, 1);
        assert!(!sample.validity.positive_dual_area);
        assert!(sample.gaussian_curvature.is_none());
    }
    let unreferenced = result.vertex(12).unwrap();
    assert_eq!(
        unreferenced.validity.topology(),
        VertexCurvatureTopology::Unreferenced
    );
    assert_eq!(unreferenced.cotangent_laplace_vector, [0.0; 3]);
    assert!(unreferenced.mean_curvature_magnitude.is_none());
    assert_eq!(result.provenance.incident_triangles(12), Some(&[][..]));
    assert_eq!(result.provenance.neighbor_vertices(12), Some(&[][..]));
    assert_eq!(result.provenance.incident_triangles(u32::MAX), None);
    assert_eq!(result.provenance.neighbor_vertices(u32::MAX), None);
    assert_eq!(result.summary.unreferenced_vertices, 1);
    assert!(result.summary.non_manifold_vertices >= 2);
    assert_eq!(mesh.topology_report(), before);
    Ok(())
}

#[test]
fn vertex_touching_sheets_are_detected_as_disconnected_fans() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )?;
    let result = analyze_curvature(&mesh, CurvatureOptions::default())?;
    let center = result.vertex(0).unwrap();

    assert_eq!(center.validity.incident_fans, 2);
    assert_eq!(center.validity.boundary_edges, 4);
    assert_eq!(
        center.validity.topology(),
        VertexCurvatureTopology::NonManifold
    );
    assert!(center.gaussian_curvature.is_none());
    assert_eq!(result.provenance.incident_triangles(0), Some(&[0, 1][..]));
    assert_eq!(
        result.provenance.neighbor_vertices(0),
        Some(&[1, 2, 3, 4][..])
    );
    Ok(())
}

#[test]
fn degeneracy_is_cyclic_order_and_scale_invariant() -> TestResult {
    let cyclic_orders = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];
    for scale in [1.0e-30_f32, 1.0, 1.0e30] {
        let height = scale * 1.0e-7;
        assert!(height > 0.0, "scale {scale} lost its skinny edge");
        let skinny_vertices = vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [scale, height, 0.0]];
        let mut cyclic_validity = Vec::new();
        for triangle in cyclic_orders {
            let mesh = Mesh::new(skinny_vertices.clone(), vec![triangle])?;
            let result = analyze_curvature(&mesh, CurvatureOptions::default())?;
            assert!(result.vertices.iter().all(|vertex| {
                vertex.validity.degenerate_triangles == 1
                    && vertex.validity.contributing_triangles == 0
                    && !vertex.validity.positive_dual_area
            }));
            cyclic_validity.push(
                result
                    .vertices
                    .iter()
                    .map(|vertex| vertex.validity)
                    .collect::<Vec<_>>(),
            );
        }
        assert!(cyclic_validity.windows(2).all(|pair| pair[0] == pair[1]));

        let regular_vertices = vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]];
        for triangle in cyclic_orders {
            let mesh = Mesh::new(regular_vertices.clone(), vec![triangle])?;
            let result = analyze_curvature(&mesh, CurvatureOptions::default())?;
            assert!(result.vertices.iter().all(|vertex| {
                vertex.validity.degenerate_triangles == 0
                    && vertex.validity.contributing_triangles == 1
                    && vertex.validity.positive_dual_area
            }));
        }
    }
    Ok(())
}

#[test]
fn cancelling_valid_face_normals_disable_signed_estimates() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
    )?;
    let result = analyze_curvature(&mesh, CurvatureOptions::default())?;

    for source in [0, 1] {
        let vertex = result.vertex(source).unwrap();
        assert_eq!(
            vertex.validity.topology(),
            VertexCurvatureTopology::BoundaryManifold
        );
        assert_eq!(vertex.validity.degenerate_triangles, 0);
        assert_eq!(vertex.validity.contributing_triangles, 2);
        assert!(vertex.validity.intrinsic_estimate_defined());
        assert!(!vertex.validity.usable_normal);
        assert!(!vertex.validity.signed_estimate_defined());
        assert_eq!(vertex.normal, [0.0; 3]);
        assert!(DVec3::from_array(vertex.cotangent_laplace_vector).length() > 0.0);
        assert!(vertex.mean_curvature_magnitude.is_none());
        assert!(vertex.signed_mean_curvature.is_none());
    }
    Ok(())
}

#[test]
fn oversized_layouts_report_the_failed_count() {
    let triangle_count = usize::MAX;
    assert_eq!(
        validate_curvature_layout_for_test(1, triangle_count),
        Err(CurvatureError::TriangleIncidenceCountOverflow { triangle_count })
    );

    let triangle_count = usize::MAX / 3;
    let edge_event_count = triangle_count * 3;
    assert_eq!(
        validate_curvature_layout_for_test(1, triangle_count),
        Err(CurvatureError::EdgeEndpointCountOverflow { edge_event_count })
    );

    let element_size = curvature_face_data_element_size_for_test();
    let triangle_count = isize::MAX as usize / element_size + 1;
    assert_eq!(
        validate_curvature_layout_for_test(1, triangle_count),
        Err(CurvatureError::AllocationByteSizeOverflow {
            collection: "face data",
            count: triangle_count,
            element_size,
            maximum_bytes: isize::MAX as usize,
        })
    );

    #[cfg(target_pointer_width = "64")]
    {
        let maximum = u32::MAX as usize + 1;
        let count = maximum + 1;
        assert_eq!(
            validate_curvature_layout_for_test(count, 0),
            Err(CurvatureError::TooManyVertices { count, maximum })
        );
    }
}

#[test]
fn sequential_parallel_and_batch_results_are_bitwise_deterministic() -> TestResult {
    let meshes = vec![
        primitives::uv_sphere(1.0, 96, 48)?,
        planar_grid(80, 64, 0.05)?,
        open_cylinder(0.75, 2.0, 128, 48)?,
    ];
    let sequential_options = CurvatureOptions {
        execution: CurvatureExecution::Sequential,
        ..CurvatureOptions::default()
    };
    let parallel_options = CurvatureOptions {
        execution: CurvatureExecution::Parallel,
        ..CurvatureOptions::default()
    };
    let sequential = meshes
        .iter()
        .map(|mesh| analyze_curvature(mesh, sequential_options))
        .collect::<curvature::CurvatureResult<Vec<_>>>()?;
    let parallel = analyze_curvature_batch(&meshes, parallel_options)?;

    assert_mesh_curvature_batch_bits_eq(&parallel, &sequential);
    let repeated = analyze_curvature_batch(&meshes, parallel_options)?;
    assert_mesh_curvature_batch_bits_eq(&repeated, &parallel);
    Ok(())
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn curvature_output_has_stable_native_bit_fingerprint() -> TestResult {
    // This golden is intentionally native/runtime-local. The implementation's
    // atan2 and sqrt calls do not promise identical final bits across wasm and
    // native math libraries; a wasm runner is required for runtime comparison.
    let mesh = planar_grid(3, 3, 0.5)?;
    let options = CurvatureOptions {
        execution: CurvatureExecution::Sequential,
        ..CurvatureOptions::default()
    };
    let result = analyze_curvature(&mesh, options)?;

    assert_eq!(curvature_bits_fingerprint(&result), 0x17b4_ae52_26ed_53ac);
    Ok(())
}

#[test]
#[ignore = "manual 11-sample full-analysis vs common-scalar scan distribution"]
fn curvature_full_analysis_vs_common_scalar_scan_distribution() -> TestResult {
    let mesh = primitives::uv_sphere(2.0, 96, 48)?;
    let options = CurvatureOptions {
        area_weighting: CurvatureAreaWeighting::Barycentric,
        execution: CurvatureExecution::Sequential,
        ..CurvatureOptions::default()
    };

    // The reference deliberately computes only the two common scalar outputs.
    // The accepted timing includes topology, validity, provenance, normals,
    // principal estimates, and summary construction, so this is not presented
    // as equivalent-work benchmarking.
    let accepted = analyze_curvature(&mesh, options)?;
    let reference = straightforward_common_scalar_reference(&mesh);
    assert_reference_agreement(&accepted, &reference);

    let mut accepted_samples = Vec::with_capacity(11);
    let mut reference_samples = Vec::with_capacity(11);
    for _ in 0..11 {
        let start = Instant::now();
        black_box(analyze_curvature(black_box(&mesh), black_box(options))?);
        accepted_samples.push(start.elapsed());

        let start = Instant::now();
        black_box(straightforward_common_scalar_reference(black_box(&mesh)));
        reference_samples.push(start.elapsed());
    }
    let accepted_distribution = distribution(&accepted_samples);
    let reference_distribution = distribution(&reference_samples);
    eprintln!(
        "curvature full analysis median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; \
         mean+Gaussian-only scan median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; \
         common-scan/full-analysis median ratio={:.2}x",
        millis(accepted_distribution.median),
        millis(accepted_distribution.p95),
        millis(accepted_distribution.p99),
        millis(accepted_distribution.mad),
        millis(reference_distribution.median),
        millis(reference_distribution.p95),
        millis(reference_distribution.p99),
        millis(reference_distribution.mad),
        reference_distribution.median.as_secs_f64() / accepted_distribution.median.as_secs_f64()
    );
    Ok(())
}

fn assert_mesh_curvature_batch_bits_eq(actual: &[MeshCurvature], expected: &[MeshCurvature]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_mesh_curvature_bits_eq(actual, expected);
    }
}

fn assert_mesh_curvature_bits_eq(actual: &MeshCurvature, expected: &MeshCurvature) {
    assert_eq!(actual.vertices.len(), expected.vertices.len());
    for (actual, expected) in actual.vertices.iter().zip(&expected.vertices) {
        assert_eq!(actual.source_vertex, expected.source_vertex);
        assert_f64_array_bits_eq(actual.normal, expected.normal);
        assert_f64_bits_eq(actual.dual_area, expected.dual_area);
        assert_f64_bits_eq(actual.incident_angle_sum, expected.incident_angle_sum);
        assert_f64_array_bits_eq(
            actual.cotangent_laplace_vector,
            expected.cotangent_laplace_vector,
        );
        assert_option_f64_bits_eq(
            actual.mean_curvature_magnitude,
            expected.mean_curvature_magnitude,
        );
        assert_option_f64_bits_eq(actual.signed_mean_curvature, expected.signed_mean_curvature);
        assert_option_f64_bits_eq(actual.gaussian_curvature, expected.gaussian_curvature);
        assert_option_f64_bits_eq(
            actual.boundary_geodesic_defect_density,
            expected.boundary_geodesic_defect_density,
        );
        match (actual.principal_curvatures, expected.principal_curvatures) {
            (Some(actual), Some(expected)) => assert_f64_pair_bits_eq(actual, expected),
            (None, None) => {}
            (actual, expected) => panic!(
                "principal-curvature option mismatch: actual={actual:?} expected={expected:?}"
            ),
        }
        assert_option_f64_bits_eq(actual.curvedness, expected.curvedness);
        assert_option_f64_bits_eq(actual.shape_index, expected.shape_index);
        assert_eq!(actual.feature, expected.feature);
        assert_eq!(actual.validity, expected.validity);
    }

    assert_eq!(actual.summary, expected.summary);
    assert_eq!(
        actual.provenance.incident_triangle_entries(),
        expected.provenance.incident_triangle_entries()
    );
    assert_eq!(
        actual.provenance.neighbor_entries(),
        expected.provenance.neighbor_entries()
    );
    for source in 0..actual.vertices.len() {
        let source = source as u32;
        assert_eq!(
            actual.provenance.incident_triangles(source),
            expected.provenance.incident_triangles(source)
        );
        assert_eq!(
            actual.provenance.neighbor_vertices(source),
            expected.provenance.neighbor_vertices(source)
        );
    }
}

fn assert_f64_array_bits_eq(actual: [f64; 3], expected: [f64; 3]) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert_f64_bits_eq(actual, expected);
    }
}

fn assert_f64_pair_bits_eq(actual: [f64; 2], expected: [f64; 2]) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert_f64_bits_eq(actual, expected);
    }
}

fn assert_option_f64_bits_eq(actual: Option<f64>, expected: Option<f64>) {
    match (actual, expected) {
        (Some(actual), Some(expected)) => assert_f64_bits_eq(actual, expected),
        (None, None) => {}
        (actual, expected) => {
            panic!("floating-point option mismatch: actual={actual:?} expected={expected:?}")
        }
    }
}

fn assert_f64_bits_eq(actual: f64, expected: f64) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "floating-point bits differ: actual={actual:?} expected={expected:?}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn curvature_bits_fingerprint(result: &MeshCurvature) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    mix_usize(&mut hash, result.vertices.len());
    for vertex in &result.vertices {
        mix_u64(&mut hash, u64::from(vertex.source_vertex));
        mix_f64_array(&mut hash, vertex.normal);
        mix_f64(&mut hash, vertex.dual_area);
        mix_f64(&mut hash, vertex.incident_angle_sum);
        mix_f64_array(&mut hash, vertex.cotangent_laplace_vector);
        mix_option_f64(&mut hash, vertex.mean_curvature_magnitude);
        mix_option_f64(&mut hash, vertex.signed_mean_curvature);
        mix_option_f64(&mut hash, vertex.gaussian_curvature);
        mix_option_f64(&mut hash, vertex.boundary_geodesic_defect_density);
        match vertex.principal_curvatures {
            Some(principal) => {
                mix_u64(&mut hash, 1);
                for value in principal {
                    mix_f64(&mut hash, value);
                }
            }
            None => mix_u64(&mut hash, 0),
        }
        mix_option_f64(&mut hash, vertex.curvedness);
        mix_option_f64(&mut hash, vertex.shape_index);
        mix_u64(&mut hash, feature_code(vertex.feature));

        let validity = vertex.validity;
        mix_bool(&mut hash, validity.referenced);
        mix_bool(&mut hash, validity.positive_dual_area);
        mix_bool(&mut hash, validity.usable_normal);
        mix_usize(&mut hash, validity.incident_triangles);
        mix_usize(&mut hash, validity.contributing_triangles);
        mix_usize(&mut hash, validity.neighbor_vertices);
        mix_usize(&mut hash, validity.boundary_edges);
        mix_usize(&mut hash, validity.non_manifold_edges);
        mix_usize(&mut hash, validity.orientation_conflict_edges);
        mix_usize(&mut hash, validity.degenerate_triangles);
        mix_usize(&mut hash, validity.incident_fans);
        mix_bool(&mut hash, validity.principal_discriminant_clamped);
    }

    let summary = result.summary;
    mix_usize(&mut hash, summary.vertex_count);
    mix_usize(&mut hash, summary.referenced_vertices);
    mix_usize(&mut hash, summary.unreferenced_vertices);
    mix_usize(&mut hash, summary.interior_manifold_vertices);
    mix_usize(&mut hash, summary.boundary_manifold_vertices);
    mix_usize(&mut hash, summary.non_manifold_vertices);
    mix_usize(&mut hash, summary.vertices_with_orientation_conflicts);
    mix_usize(&mut hash, summary.vertices_with_degenerate_triangles);
    mix_usize(&mut hash, summary.vertices_with_principal_estimates);

    mix_usize(&mut hash, result.provenance.incident_triangle_entries());
    mix_usize(&mut hash, result.provenance.neighbor_entries());
    for source in 0..result.vertices.len() {
        let source = source as u32;
        let triangles = result.provenance.incident_triangles(source).unwrap();
        mix_usize(&mut hash, triangles.len());
        for &triangle in triangles {
            mix_usize(&mut hash, triangle);
        }
        let neighbors = result.provenance.neighbor_vertices(source).unwrap();
        mix_usize(&mut hash, neighbors.len());
        for &neighbor in neighbors {
            mix_u64(&mut hash, u64::from(neighbor));
        }
    }
    hash
}

#[cfg(not(target_arch = "wasm32"))]
fn feature_code(feature: CurvatureFeatureKind) -> u64 {
    match feature {
        CurvatureFeatureKind::Unclassified => 0,
        CurvatureFeatureKind::Flat => 1,
        CurvatureFeatureKind::ConvexElliptic => 2,
        CurvatureFeatureKind::ConcaveElliptic => 3,
        CurvatureFeatureKind::Saddle => 4,
        CurvatureFeatureKind::Ridge => 5,
        CurvatureFeatureKind::Valley => 6,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn mix_option_f64(hash: &mut u64, value: Option<f64>) {
    match value {
        Some(value) => {
            mix_u64(hash, 1);
            mix_f64(hash, value);
        }
        None => mix_u64(hash, 0),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn mix_f64_array(hash: &mut u64, values: [f64; 3]) {
    for value in values {
        mix_f64(hash, value);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn mix_f64(hash: &mut u64, value: f64) {
    mix_u64(hash, value.to_bits());
}

#[cfg(not(target_arch = "wasm32"))]
fn mix_bool(hash: &mut u64, value: bool) {
    mix_u64(hash, u64::from(value));
}

#[cfg(not(target_arch = "wasm32"))]
fn mix_usize(hash: &mut u64, value: usize) {
    mix_u64(hash, value as u64);
}

#[cfg(not(target_arch = "wasm32"))]
fn mix_u64(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

fn planar_grid(width: u32, height: u32, spacing: f32) -> Result<Mesh> {
    let mut vertices = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            vertices.push([x as f32 * spacing, y as f32 * spacing, 0.0]);
        }
    }
    let mut triangles = Vec::with_capacity(((width - 1) * (height - 1) * 2) as usize);
    for y in 0..height - 1 {
        for x in 0..width - 1 {
            let a = y * width + x;
            let b = a + 1;
            let c = a + width;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    Mesh::new(vertices, triangles)
}

fn open_cylinder(
    radius: f32,
    height: f32,
    radial_segments: u32,
    axial_segments: u32,
) -> Result<Mesh> {
    let mut vertices = Vec::with_capacity(((axial_segments + 1) * radial_segments) as usize);
    for axial in 0..=axial_segments {
        let z = -height * 0.5 + height * axial as f32 / axial_segments as f32;
        for radial in 0..radial_segments {
            let angle = std::f32::consts::TAU * radial as f32 / radial_segments as f32;
            vertices.push([radius * angle.cos(), radius * angle.sin(), z]);
        }
    }
    let mut triangles = Vec::with_capacity((axial_segments * radial_segments * 2) as usize);
    for axial in 0..axial_segments {
        for radial in 0..radial_segments {
            let next = (radial + 1) % radial_segments;
            let a = axial * radial_segments + radial;
            let b = axial * radial_segments + next;
            let c = (axial + 1) * radial_segments + radial;
            let d = (axial + 1) * radial_segments + next;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    Mesh::new(vertices, triangles)
}

#[derive(Clone, Copy)]
struct ReferenceCurvature {
    mean: f64,
    gaussian: f64,
}

fn straightforward_common_scalar_reference(mesh: &Mesh) -> Vec<ReferenceCurvature> {
    (0..mesh.vertex_count())
        .map(|vertex_index| {
            let source = vertex_index as u32;
            let position = dvertex(mesh, source);
            let mut area = 0.0;
            let mut angle_sum = 0.0;
            let mut normal_sum = DVec3::ZERO;
            let mut laplace_numerator = DVec3::ZERO;
            for &[a, b, c] in mesh.triangles() {
                let indices = [a, b, c];
                let Some(corner) = indices.iter().position(|&index| index == source) else {
                    continue;
                };
                let points = [dvertex(mesh, a), dvertex(mesh, b), dvertex(mesh, c)];
                let cross = (points[1] - points[0]).cross(points[2] - points[0]);
                let twice_area = cross.length();
                if twice_area == 0.0 {
                    continue;
                }
                let angle = corner_angle(
                    points[(corner + 1) % 3] - position,
                    points[(corner + 2) % 3] - position,
                );
                area += twice_area / 6.0;
                angle_sum += angle;
                normal_sum += cross / twice_area * angle;

                let next = (corner + 1) % 3;
                let previous = (corner + 2) % 3;
                let cot_previous = corner_cotangent(
                    points[corner] - points[previous],
                    points[next] - points[previous],
                );
                let cot_next = corner_cotangent(
                    points[previous] - points[next],
                    points[corner] - points[next],
                );
                laplace_numerator += (points[next] - position) * cot_previous;
                laplace_numerator += (points[previous] - position) * cot_next;
            }
            let normal = normal_sum.normalize_or_zero();
            let mean_normal = -laplace_numerator / (4.0 * area);
            ReferenceCurvature {
                mean: mean_normal.dot(normal),
                gaussian: (std::f64::consts::TAU - angle_sum) / area,
            }
        })
        .collect()
}

fn assert_reference_agreement(
    accepted: &curvature::MeshCurvature,
    reference: &[ReferenceCurvature],
) {
    for (accepted, reference) in accepted.vertices.iter().zip(reference) {
        assert_relative_eq!(
            accepted.signed_mean_curvature.unwrap(),
            reference.mean,
            epsilon = 1.0e-12,
            max_relative = 1.0e-12
        );
        assert_relative_eq!(
            accepted.gaussian_curvature.unwrap(),
            reference.gaussian,
            epsilon = 1.0e-12,
            max_relative = 1.0e-12
        );
    }
}

fn dvertex(mesh: &Mesh, index: u32) -> DVec3 {
    DVec3::from_array(mesh.vertices()[index as usize].map(f64::from))
}

fn corner_angle(first: DVec3, second: DVec3) -> f64 {
    first.cross(second).length().atan2(first.dot(second))
}

fn corner_cotangent(first: DVec3, second: DVec3) -> f64 {
    first.dot(second) / first.cross(second).length()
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
    let mut deviations = sorted
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    Distribution {
        median,
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
        mad: deviations[deviations.len() / 2],
    }
}

fn percentile(sorted: &[Duration], percentile: f64) -> Duration {
    let rank = (percentile * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}
