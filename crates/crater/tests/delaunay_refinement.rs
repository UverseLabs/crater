#[path = "../src/triangulation.rs"]
mod triangulation;

use std::hint::black_box;
use std::time::{Duration, Instant};

use triangulation::{
    DelaunayCpuAlgorithm, DelaunayDuplicatePolicy, DelaunayPointSetError, DelaunayPointSetOptions,
    PlanarPolygon, PlanarRefinementError, PlanarRefinementOptions, PlanarSegmentProvenance,
    RefinedPlanarEdgeProvenance, RefinedPlanarVertexOrigin, refine_planar_polygon_with_options,
    triangulate_delaunay_points, triangulate_delaunay_points_with_options,
};

#[test]
fn general_point_set_is_deterministic_and_matches_incremental_reference() {
    let points = vec![
        [-2.0, -1.0],
        [1.0, -2.0],
        [3.0, 0.0],
        [2.0, 3.0],
        [-1.0, 4.0],
        [-3.0, 1.0],
        [0.0, 0.0],
        [1.2, 1.3],
        [-0.7, 2.0],
    ];
    let optimized = triangulate_delaunay_points(&points).unwrap();
    assert_eq!(optimized, triangulate_delaunay_points(&points).unwrap());
    let reference = triangulate_delaunay_points_with_options(
        &points,
        &DelaunayPointSetOptions {
            algorithm: DelaunayCpuAlgorithm::IncrementalReference,
            ..DelaunayPointSetOptions::default()
        },
    )
    .unwrap();
    assert_eq!(optimized, reference);
    assert_eq!(optimized.vertices.len(), points.len());
    assert!(optimized.diagnostics.exact_predicate_delaunay);
    assert_eq!(optimized.diagnostics.degenerate_triangles, 0);
    assert!(optimized.diagnostics.convex_hull_edges >= 3);
    assert!(optimized.triangles.windows(2).all(|pair| pair[0] < pair[1]));
    for triangle in &optimized.triangles {
        assert!(
            orientation(
                optimized.vertices[triangle[0] as usize],
                optimized.vertices[triangle[1] as usize],
                optimized.vertices[triangle[2] as usize]
            ) > 0.0
        );
    }
}

#[test]
fn duplicate_policy_is_exact_and_keeps_all_sources() {
    let points = vec![
        [0.0, 0.0],
        [2.0, 0.0],
        [0.0, 2.0],
        [-0.0, 0.0],
        [1.0e-40, 0.0],
    ];
    assert_eq!(
        triangulate_delaunay_points(&points).unwrap_err(),
        DelaunayPointSetError::DuplicatePosition {
            first: 0,
            second: 3
        }
    );
    let merged = triangulate_delaunay_points_with_options(
        &points,
        &DelaunayPointSetOptions {
            duplicate_policy: DelaunayDuplicatePolicy::Merge,
            ..DelaunayPointSetOptions::default()
        },
    )
    .unwrap();
    assert_eq!(merged.diagnostics.input_points, 5);
    assert_eq!(merged.diagnostics.unique_points, 4);
    assert_eq!(merged.diagnostics.merged_duplicate_points, 1);
    assert!(
        merged
            .vertex_provenance
            .iter()
            .any(|entry| entry.input_vertices == [0, 3])
    );
    assert!(merged.vertices.contains(&[1.0e-40, 0.0]));
}

#[test]
fn invalid_dimension_coordinates_and_resources_are_typed() {
    assert_eq!(
        triangulate_delaunay_points(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]).unwrap_err(),
        DelaunayPointSetError::InsufficientDimension
    );
    assert_eq!(
        triangulate_delaunay_points(&[[0.0, 0.0], [1.0, 0.0], [0.0, f64::NAN]]).unwrap_err(),
        DelaunayPointSetError::NonFinitePoint { point: 2 }
    );
    assert_eq!(
        triangulate_delaunay_points(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0e61]]).unwrap_err(),
        DelaunayPointSetError::CoordinateOutOfRange { point: 2 }
    );
    let points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.2, 0.2]];
    assert_eq!(
        triangulate_delaunay_points_with_options(
            &points,
            &DelaunayPointSetOptions {
                max_input_points: 3,
                ..DelaunayPointSetOptions::default()
            }
        )
        .unwrap_err(),
        DelaunayPointSetError::LimitExceeded {
            resource: "input points",
            requested: 4,
            limit: 3,
        }
    );
    assert!(matches!(
        triangulate_delaunay_points_with_options(
            &points,
            &DelaunayPointSetOptions {
                max_workspace_bytes: 1,
                ..DelaunayPointSetOptions::default()
            }
        ),
        Err(DelaunayPointSetError::LimitExceeded {
            resource: "workspace bytes",
            ..
        })
    ));
}

#[test]
fn extreme_representable_sites_keep_their_binary_coordinates() {
    let base = 1.0e50;
    let step = 1.0e35;
    let points = vec![
        [base, base],
        [base + step, base],
        [base, base + step],
        [base + step, base + step * 0.25],
    ];
    let output = triangulate_delaunay_points(&points).unwrap();
    assert_eq!(output.vertices.len(), 4);
    for point in points {
        assert!(output.vertices.contains(&point));
    }
    assert!(output.diagnostics.exact_predicate_delaunay);
}

#[test]
fn area_and_angle_refinement_is_deterministic_and_certified() {
    let polygon = square_with_center_constraint();
    let options = PlanarRefinementOptions {
        min_angle_degrees: 20.0,
        max_triangle_area: Some(0.5),
        max_additional_vertices: 10_000,
        require_quality_target: true,
        ..PlanarRefinementOptions::default()
    };
    let first = refine_planar_polygon_with_options(&polygon, &options).unwrap();
    let second = refine_planar_polygon_with_options(&polygon, &options).unwrap();
    assert_eq!(first, second);
    assert!(first.quality.target_met);
    assert!(first.quality.refinement_complete);
    assert!(first.quality.actual_min_angle_degrees + 1.0e-9 >= 20.0);
    assert!(first.quality.actual_max_triangle_area <= 0.5 * (1.0 + 1.0e-12));
    assert_eq!(first.quality.below_min_angle_triangles, 0);
    assert_eq!(first.quality.above_max_area_triangles, 0);
    assert_eq!(first.quality.original_constraint_segments, 2);
    assert_eq!(first.quality.preserved_constraint_segments, 2);
    assert!(first.quality.exact_predicate_constrained_delaunay);
    assert!(first.diagnostics.is_manifold_with_boundary());
    assert_eq!(first.diagnostics.domain_area, 16.0);
    assert_eq!(first.diagnostics.triangulated_area, 16.0);
    assert_eq!(first.diagnostics.absolute_area_error, 0.0);
    assert!(first.vertex_provenance.iter().any(|entry| matches!(
        entry.origin,
        RefinedPlanarVertexOrigin::InteriorSteiner { .. }
    )));
}

#[test]
fn holes_and_split_constraints_retain_source_provenance() {
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [12.0, 0.0],
            [12.0, 12.0],
            [0.0, 12.0],
            [4.0, 4.0],
            [8.0, 4.0],
            [8.0, 8.0],
            [4.0, 8.0],
            [2.0, 2.0],
            [10.0, 2.0],
        ],
        outer: vec![0, 1, 2, 3],
        holes: vec![vec![4, 5, 6, 7]],
        constraints: vec![[8, 9]],
    };
    let options = PlanarRefinementOptions {
        min_angle_degrees: 18.0,
        max_triangle_area: Some(1.0),
        max_additional_vertices: 20_000,
        ..PlanarRefinementOptions::default()
    };
    let result = refine_planar_polygon_with_options(&polygon, &options).unwrap();
    assert!(result.diagnostics.is_manifold_with_boundary());
    assert_eq!(result.diagnostics.euler_characteristic, 0);
    assert_eq!(result.diagnostics.domain_area, 128.0);
    assert_eq!(result.quality.original_constraint_segments, 1);
    assert_eq!(result.quality.preserved_constraint_segments, 1);
    let constraint_subedges = result
        .triangle_provenance
        .iter()
        .flat_map(|triangle| triangle.edges)
        .filter(|edge| {
            *edge
                == RefinedPlanarEdgeProvenance::SourceSegment(PlanarSegmentProvenance::Constraint(
                    0,
                ))
        })
        .count();
    assert!(constraint_subedges >= 2);
    assert!(result.quality.segment_steiner_vertices > 0);
}

#[test]
fn incomplete_quality_and_refinement_limits_are_reported_honestly() {
    let polygon = square_with_center_constraint();
    let incomplete = PlanarRefinementOptions {
        min_angle_degrees: 30.0,
        max_triangle_area: Some(0.01),
        max_additional_vertices: 0,
        require_quality_target: false,
        ..PlanarRefinementOptions::default()
    };
    let result = refine_planar_polygon_with_options(&polygon, &incomplete).unwrap();
    assert!(!result.quality.refinement_complete);
    assert!(!result.quality.target_met);
    assert!(result.quality.above_max_area_triangles > 0);

    let required = PlanarRefinementOptions {
        require_quality_target: true,
        ..incomplete.clone()
    };
    assert!(matches!(
        refine_planar_polygon_with_options(&polygon, &required),
        Err(PlanarRefinementError::QualityTargetNotMet {
            above_max_area_triangles: 1..,
            ..
        })
    ));

    let bounded = PlanarRefinementOptions {
        max_workspace_bytes: 1,
        ..PlanarRefinementOptions::default()
    };
    assert!(matches!(
        refine_planar_polygon_with_options(&polygon, &bounded),
        Err(PlanarRefinementError::LimitExceeded {
            resource: "workspace bytes",
            ..
        })
    ));

    let bounded_audit = PlanarRefinementOptions {
        max_encroachment_tests: 0,
        ..PlanarRefinementOptions::default()
    };
    assert!(matches!(
        refine_planar_polygon_with_options(&polygon, &bounded_audit),
        Err(PlanarRefinementError::LimitExceeded {
            resource: "encroachment tests",
            ..
        })
    ));
}

#[test]
fn production_incremental_and_bulk_refinement_produce_equivalent_certified_domains() {
    let polygon = square_with_center_constraint();
    assert_eq!(
        PlanarRefinementOptions::default().algorithm,
        DelaunayCpuAlgorithm::IncrementalReference
    );
    let bulk = refine_planar_polygon_with_options(
        &polygon,
        &PlanarRefinementOptions {
            algorithm: DelaunayCpuAlgorithm::StableBulk,
            min_angle_degrees: 18.0,
            max_triangle_area: Some(1.0),
            ..PlanarRefinementOptions::default()
        },
    )
    .unwrap();
    let production = refine_planar_polygon_with_options(
        &polygon,
        &PlanarRefinementOptions {
            min_angle_degrees: 18.0,
            max_triangle_area: Some(1.0),
            ..PlanarRefinementOptions::default()
        },
    )
    .unwrap();
    assert_eq!(bulk.vertices, production.vertices);
    assert_eq!(bulk.triangles, production.triangles);
    assert_eq!(bulk.diagnostics, production.diagnostics);
    assert_eq!(bulk.quality.target_met, production.quality.target_met);
}

#[test]
#[ignore = "manual 11-sample optimized/reference CPU A/B"]
fn point_set_and_refinement_cpu_ab() {
    let points = deterministic_points(8_192);
    let bulk = DelaunayPointSetOptions::default();
    let incremental = DelaunayPointSetOptions {
        algorithm: DelaunayCpuAlgorithm::IncrementalReference,
        ..DelaunayPointSetOptions::default()
    };
    assert_eq!(
        triangulate_delaunay_points_with_options(&points, &bulk).unwrap(),
        triangulate_delaunay_points_with_options(&points, &incremental).unwrap()
    );
    let (bulk_samples, incremental_samples) = paired_samples(
        11,
        || {
            black_box(triangulate_delaunay_points_with_options(
                black_box(&points),
                black_box(&bulk),
            ))
            .unwrap();
        },
        || {
            black_box(triangulate_delaunay_points_with_options(
                black_box(&points),
                black_box(&incremental),
            ))
            .unwrap();
        },
    );
    eprintln!(
        "point-set Delaunay 8192 sites, 11 samples\n  stable bulk: median={:?} p95={:?} p99={:?}\n  incremental reference: median={:?} p95={:?} p99={:?}",
        percentile(&bulk_samples, 50),
        percentile(&bulk_samples, 95),
        percentile(&bulk_samples, 99),
        percentile(&incremental_samples, 50),
        percentile(&incremental_samples, 95),
        percentile(&incremental_samples, 99),
    );
    assert!(
        percentile(&bulk_samples, 50) <= percentile(&incremental_samples, 50),
        "production bulk path must earn its selection in the median"
    );

    let polygon = wavy_disk(256);
    let bulk_refinement = PlanarRefinementOptions {
        algorithm: DelaunayCpuAlgorithm::StableBulk,
        min_angle_degrees: 18.0,
        max_triangle_area: Some(0.001),
        max_additional_vertices: 20_000,
        ..PlanarRefinementOptions::default()
    };
    let incremental_refinement = PlanarRefinementOptions {
        algorithm: DelaunayCpuAlgorithm::IncrementalReference,
        ..bulk_refinement.clone()
    };
    let bulk_result = refine_planar_polygon_with_options(&polygon, &bulk_refinement).unwrap();
    let reference_result =
        refine_planar_polygon_with_options(&polygon, &incremental_refinement).unwrap();
    eprintln!(
        "quality CDT output: stable bulk={} vertices/{} triangles, incremental={} vertices/{} triangles",
        bulk_result.vertices.len(),
        bulk_result.triangles.len(),
        reference_result.vertices.len(),
        reference_result.triangles.len(),
    );
    assert!(bulk_result.diagnostics.is_manifold_with_boundary());
    assert!(reference_result.diagnostics.is_manifold_with_boundary());
    assert!(bulk_result.quality.target_met);
    assert!(reference_result.quality.target_met);
    assert_eq!(
        bulk_result.diagnostics.domain_area,
        reference_result.diagnostics.domain_area
    );
    assert!(
        bulk_result.diagnostics.absolute_area_error
            <= bulk_result.diagnostics.domain_area.abs() * 1.0e-10
    );
    assert!(
        reference_result.diagnostics.absolute_area_error
            <= reference_result.diagnostics.domain_area.abs() * 1.0e-10
    );
    let (bulk_refinement_samples, incremental_refinement_samples) = paired_samples(
        11,
        || {
            black_box(refine_planar_polygon_with_options(
                black_box(&polygon),
                black_box(&bulk_refinement),
            ))
            .unwrap();
        },
        || {
            black_box(refine_planar_polygon_with_options(
                black_box(&polygon),
                black_box(&incremental_refinement),
            ))
            .unwrap();
        },
    );
    eprintln!(
        "quality CDT wavy disk, 256 boundary sites, 11 paired samples\n  stable bulk candidate: median={:?} p95={:?} p99={:?}\n  production incremental: median={:?} p95={:?} p99={:?}",
        percentile(&bulk_refinement_samples, 50),
        percentile(&bulk_refinement_samples, 95),
        percentile(&bulk_refinement_samples, 99),
        percentile(&incremental_refinement_samples, 50),
        percentile(&incremental_refinement_samples, 95),
        percentile(&incremental_refinement_samples, 99),
    );
    let bulk_median = percentile(&bulk_refinement_samples, 50).as_secs_f64();
    let production_median = percentile(&incremental_refinement_samples, 50).as_secs_f64();
    assert!(
        production_median <= bulk_median,
        "production incremental refinement must earn its default selection in the median"
    );
}

fn square_with_center_constraint() -> PlanarPolygon {
    PlanarPolygon {
        vertices: vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [2.0, 2.0]],
        outer: vec![0, 1, 2, 3],
        holes: Vec::new(),
        constraints: vec![[0, 4], [4, 2]],
    }
}

fn orientation(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn deterministic_points(count: usize) -> Vec<[f64; 2]> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    (0..count)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x = (state as f64) / (u64::MAX as f64);
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let y = (state as f64) / (u64::MAX as f64);
            [x + index as f64 * f64::EPSILON, y]
        })
        .collect()
}

fn wavy_disk(count: usize) -> PlanarPolygon {
    let vertices = (0..count)
        .map(|index| {
            let angle = std::f64::consts::TAU * index as f64 / count as f64;
            let radius = 1.0 + 0.08 * (angle * 5.0).sin();
            [radius * angle.cos(), radius * angle.sin()]
        })
        .collect();
    PlanarPolygon {
        vertices,
        outer: (0..u32::try_from(count).unwrap()).collect(),
        ..PlanarPolygon::default()
    }
}

fn paired_samples(
    count: usize,
    mut left: impl FnMut(),
    mut right: impl FnMut(),
) -> (Vec<Duration>, Vec<Duration>) {
    left();
    right();
    let mut left_samples = Vec::with_capacity(count);
    let mut right_samples = Vec::with_capacity(count);
    for sample in 0..count {
        if sample % 2 == 0 {
            left_samples.push(measure(&mut left));
            right_samples.push(measure(&mut right));
        } else {
            right_samples.push(measure(&mut right));
            left_samples.push(measure(&mut left));
        }
    }
    left_samples.sort_unstable();
    right_samples.sort_unstable();
    (left_samples, right_samples)
}

fn measure(operation: &mut impl FnMut()) -> Duration {
    let started = Instant::now();
    operation();
    started.elapsed()
}

fn percentile(samples: &[Duration], percentile: usize) -> Duration {
    samples[(samples.len() - 1) * percentile / 100]
}
