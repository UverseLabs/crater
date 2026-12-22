use crater::Vec3;
use std::time::{Duration, Instant};

use crater::pointcloud_reconstruction::{
    ExactDuplicatePolicy, OrientedPoint, PointCloudReconstruction, PointCloudReconstructionError,
    PointCloudReconstructionOptions, PreparedOrientedPointCloud, reconstruct_oriented_point_cloud,
};

fn compact_options() -> PointCloudReconstructionOptions {
    PointCloudReconstructionOptions {
        resolution: [18, 18, 18],
        neighbor_count: 10,
        falloff: 0.35,
        padding_cells: 2.0,
        ..PointCloudReconstructionOptions::default()
    }
}

fn sphere_cloud(longitudes: usize, latitudes: usize) -> Vec<OrientedPoint> {
    let mut points = Vec::new();
    points.push(OrientedPoint::new(Vec3::NEG_Z, Vec3::NEG_Z));
    for latitude in 1..latitudes {
        let polar = std::f32::consts::PI * latitude as f32 / latitudes as f32;
        let radius = polar.sin();
        let z = -polar.cos();
        for longitude in 0..longitudes {
            let azimuth = std::f32::consts::TAU * longitude as f32 / longitudes as f32;
            let position = Vec3::new(radius * azimuth.cos(), radius * azimuth.sin(), z);
            points.push(OrientedPoint::new(position, position));
        }
    }
    points.push(OrientedPoint::new(Vec3::Z, Vec3::Z));
    points
}

fn sheet_cloud(scale: f32, translation: Vec3) -> Vec<OrientedPoint> {
    let mut points = Vec::new();
    for y in -2..=2 {
        for x in -2..=2 {
            points.push(OrientedPoint::new(
                translation + Vec3::new(x as f32 * scale, y as f32 * scale, 0.0),
                Vec3::Z,
            ));
        }
    }
    points
}

fn assert_exact(left: &PointCloudReconstruction, right: &PointCloudReconstruction) {
    assert_eq!(left.mesh, right.mesh);
    assert_eq!(left.topology, right.topology);
    assert_eq!(left.report, right.report);
    assert_eq!(left.provenance, right.provenance);
}

#[test]
fn sphere_like_oriented_cloud_reconstructs_an_audited_surface() {
    let cloud = sphere_cloud(12, 7);
    let result = reconstruct_oriented_point_cloud(&cloud, compact_options()).unwrap();

    assert!(result.mesh.vertex_count() > 100);
    assert!(result.mesh.triangle_count() > 100);
    assert_eq!(result.topology, result.mesh.topology_report());
    assert_eq!(result.report.input_sample_count, cloud.len());
    assert_eq!(result.report.prepared_sample_count, cloud.len());
    assert!(result.report.field_minimum < 0.0);
    assert!(result.report.field_maximum > 0.0);
    assert_eq!(result.topology.boundary_edges, 0);
    assert_eq!(result.topology.non_manifold_edges, 0);
    assert_eq!(result.topology.orientation_conflicts, 0);
    assert_eq!(result.topology.degenerate_triangles, 0);
    assert_eq!(result.topology.unreferenced_vertices, 0);
    assert_eq!(result.provenance.vertices.len(), result.mesh.vertex_count());
    assert_eq!(
        result.provenance.triangles.len(),
        result.mesh.triangle_count()
    );
    assert!(
        result
            .provenance
            .vertices
            .iter()
            .all(|entry| !entry.source_weights.is_empty())
    );
    for (output_vertex, vertex) in result.provenance.vertices.iter().enumerate() {
        assert_eq!(vertex.output_vertex as usize, output_vertex);
        assert!(
            vertex
                .source_weights
                .windows(2)
                .all(|pair| pair[0].source_index < pair[1].source_index)
        );
        let weight_sum = vertex
            .source_weights
            .iter()
            .map(|entry| entry.weight)
            .sum::<f64>();
        assert!((weight_sum - 1.0).abs() <= 1.0e-12);
        assert!(vertex.source_weights.iter().all(|entry| entry.weight > 0.0));
    }
    for (output_triangle, (triangle, provenance)) in result
        .mesh
        .triangles()
        .iter()
        .zip(&result.provenance.triangles)
        .enumerate()
    {
        assert_eq!(provenance.output_triangle as usize, output_triangle);
        let mut expected = triangle
            .iter()
            .flat_map(|&vertex| {
                result.provenance.vertices[vertex as usize]
                    .source_weights
                    .iter()
                    .map(|entry| entry.source_index)
            })
            .collect::<Vec<_>>();
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(provenance.source_indices, expected);
    }
}

#[test]
fn open_sheet_stays_topology_neutral_and_reports_its_boundary() {
    let options = PointCloudReconstructionOptions {
        resolution: [15, 15, 9],
        neighbor_count: 8,
        falloff: 0.75,
        ..compact_options()
    };
    let result = reconstruct_oriented_point_cloud(&sheet_cloud(0.5, Vec3::ZERO), options).unwrap();

    assert!(result.topology.boundary_edges > 0);
    assert!(!result.topology.is_closed_manifold());
    assert_eq!(result.topology, result.mesh.topology_report());
    assert!(result.report.extraction.contains("not certified manifold"));
}

#[test]
fn exact_isovalue_grid_vertices_are_welded_without_topology_artifacts() {
    let cloud = [OrientedPoint::new(Vec3::ZERO, Vec3::Z)];
    let result = reconstruct_oriented_point_cloud(
        &cloud,
        PointCloudReconstructionOptions {
            resolution: [9; 3],
            neighbor_count: 1,
            falloff: 0.5,
            ..compact_options()
        },
    )
    .unwrap();

    assert_eq!(result.topology, result.mesh.topology_report());
    assert!(result.topology.boundary_edges > 0);
    assert_eq!(result.topology.non_manifold_edges, 0);
    assert_eq!(result.topology.orientation_conflicts, 0);
    assert_eq!(result.topology.degenerate_triangles, 0);
    assert_eq!(result.topology.unreferenced_vertices, 0);
}

#[test]
fn exact_duplicate_policy_and_source_provenance_are_exhaustive() {
    let cloud = vec![
        OrientedPoint::new(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z),
        OrientedPoint::new(Vec3::new(-1.0, -0.0, 0.0), Vec3::Z),
        OrientedPoint::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Z),
    ];
    let consolidated = reconstruct_oriented_point_cloud(
        &cloud,
        PointCloudReconstructionOptions {
            resolution: [10, 8, 8],
            neighbor_count: 2,
            falloff: 1.0,
            ..compact_options()
        },
    )
    .unwrap();
    assert_eq!(consolidated.report.prepared_sample_count, 2);
    assert_eq!(consolidated.report.duplicate_sample_count, 1);
    assert_eq!(consolidated.report.duplicate_group_count, 1);
    assert_eq!(consolidated.provenance.source_to_prepared[0], 0);
    assert_eq!(consolidated.provenance.source_to_prepared[1], 0);
    assert_eq!(
        consolidated.provenance.prepared_samples[0].source_indices,
        [0, 1]
    );
    assert!(consolidated.provenance.vertices.iter().any(|vertex| {
        let sources = vertex
            .source_weights
            .iter()
            .map(|entry| entry.source_index)
            .collect::<Vec<_>>();
        sources.windows(2).any(|pair| pair == [0, 1])
    }));

    let retained = PreparedOrientedPointCloud::new(
        &cloud,
        PointCloudReconstructionOptions {
            duplicate_policy: ExactDuplicatePolicy::Retain,
            ..compact_options()
        },
    )
    .unwrap();
    assert_eq!(retained.source_samples(), cloud);
    assert_eq!(retained.prepared_sample_provenance().len(), 3);
    assert_eq!(retained.source_to_prepared(), [0, 1, 2]);

    let error = PreparedOrientedPointCloud::new(
        &cloud,
        PointCloudReconstructionOptions {
            duplicate_policy: ExactDuplicatePolicy::Reject,
            ..compact_options()
        },
    )
    .unwrap_err();
    assert_eq!(
        error,
        PointCloudReconstructionError::DuplicatePosition {
            first: 0,
            duplicate: 1
        }
    );
}

#[test]
fn duplicate_rejection_and_equal_distance_ties_follow_source_order() {
    let rejection = [
        OrientedPoint::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Z),
        OrientedPoint::new(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z),
        OrientedPoint::new(Vec3::new(-1.0, -0.0, 0.0), Vec3::Z),
        OrientedPoint::new(Vec3::new(1.0, -0.0, 0.0), Vec3::Z),
    ];
    assert_eq!(
        PreparedOrientedPointCloud::new(
            &rejection,
            PointCloudReconstructionOptions {
                duplicate_policy: ExactDuplicatePolicy::Reject,
                ..compact_options()
            },
        )
        .unwrap_err(),
        PointCloudReconstructionError::DuplicatePosition {
            first: 1,
            duplicate: 2,
        }
    );

    let tied = [
        OrientedPoint::new(Vec3::ZERO, Vec3::Z),
        OrientedPoint::new(Vec3::ZERO, Vec3::Z),
    ];
    let result = reconstruct_oriented_point_cloud(
        &tied,
        PointCloudReconstructionOptions {
            resolution: [8; 3],
            neighbor_count: 1,
            duplicate_policy: ExactDuplicatePolicy::Retain,
            ..compact_options()
        },
    )
    .unwrap();
    assert!(result.provenance.vertices.iter().all(|vertex| {
        vertex.source_weights.len() == 1 && vertex.source_weights[0].source_index == 0
    }));
}

#[test]
fn invalid_normals_are_rejected_and_flipped_normals_are_reported_not_reoriented() {
    let nonfinite_point = [OrientedPoint::new(
        Vec3::new(f32::INFINITY, 0.0, 0.0),
        Vec3::Z,
    )];
    assert_eq!(
        PreparedOrientedPointCloud::new(&nonfinite_point, compact_options()).unwrap_err(),
        PointCloudReconstructionError::NonFinitePoint { index: 0 }
    );
    let zero = [OrientedPoint::new(Vec3::ZERO, Vec3::ZERO)];
    assert_eq!(
        PreparedOrientedPointCloud::new(&zero, compact_options()).unwrap_err(),
        PointCloudReconstructionError::ZeroNormal { index: 0 }
    );
    let nonfinite = [OrientedPoint::new(
        Vec3::ZERO,
        Vec3::new(f32::NAN, 0.0, 1.0),
    )];
    assert_eq!(
        PreparedOrientedPointCloud::new(&nonfinite, compact_options()).unwrap_err(),
        PointCloudReconstructionError::NonFiniteNormal { index: 0 }
    );

    let mut flipped = sheet_cloud(0.5, Vec3::ZERO);
    flipped[12].normal = Vec3::NEG_Z;
    let options = PointCloudReconstructionOptions {
        resolution: [13, 13, 9],
        neighbor_count: 10,
        falloff: 0.7,
        duplicate_policy: ExactDuplicatePolicy::Retain,
        ..compact_options()
    };
    let result = reconstruct_oriented_point_cloud(&flipped, options).unwrap();
    assert!(result.report.opposed_normal_relations > 0);

    let cancellation = [
        OrientedPoint::new(Vec3::ZERO, Vec3::Z),
        OrientedPoint::new(Vec3::ZERO, Vec3::NEG_Z),
    ];
    assert_eq!(
        PreparedOrientedPointCloud::new(&cancellation, compact_options()).unwrap_err(),
        PointCloudReconstructionError::DuplicateNormalCancellation { first: 0 }
    );
}

#[test]
fn subnormal_falloff_does_not_create_nan_weights() {
    let result = reconstruct_oriented_point_cloud(
        &[OrientedPoint::new(Vec3::ZERO, Vec3::Z)],
        PointCloudReconstructionOptions {
            resolution: [8; 3],
            neighbor_count: 1,
            falloff: f64::MIN_POSITIVE,
            ..compact_options()
        },
    )
    .unwrap();
    assert!(result.report.field_minimum.is_finite());
    assert!(result.report.field_maximum.is_finite());
    assert!(
        result
            .provenance
            .vertices
            .iter()
            .flat_map(|vertex| &vertex.source_weights)
            .all(|entry| entry.weight.is_finite())
    );
}

#[test]
fn coincident_bounds_and_extreme_representable_scales_remain_finite() {
    let coincident = [OrientedPoint::new(Vec3::splat(3.0), Vec3::Z)];
    let result = reconstruct_oriented_point_cloud(
        &coincident,
        PointCloudReconstructionOptions {
            resolution: [8; 3],
            neighbor_count: 1,
            falloff: 0.5,
            degenerate_scale: 0.25,
            ..compact_options()
        },
    )
    .unwrap();
    assert!(result.report.used_degenerate_scale);
    assert!(
        result
            .mesh
            .vertices()
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );

    for cloud in [
        sheet_cloud(1.0e-18, Vec3::ZERO),
        sheet_cloud(262_144.0, Vec3::splat(1.0e12)),
    ] {
        let result = reconstruct_oriented_point_cloud(
            &cloud,
            PointCloudReconstructionOptions {
                resolution: [10, 10, 7],
                neighbor_count: 6,
                falloff: if cloud[0].position.x.abs() < 1.0 {
                    1.0e-18
                } else {
                    262_144.0
                },
                ..compact_options()
            },
        )
        .unwrap();
        assert!(
            result
                .mesh
                .vertices()
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
        assert_eq!(result.topology, result.mesh.topology_report());
    }
}

#[test]
fn count_workspace_work_and_overflow_limits_fail_explicitly() {
    let cloud = sheet_cloud(0.5, Vec3::ZERO);
    let mut low_grid = compact_options();
    low_grid.limits.max_grid_samples = 10;
    assert!(matches!(
        reconstruct_oriented_point_cloud(&cloud, low_grid),
        Err(PointCloudReconstructionError::CountLimitExceeded {
            resource: "grid samples",
            ..
        })
    ));

    let mut low_workspace = compact_options();
    low_workspace.limits.max_workspace_bytes = 1;
    assert!(matches!(
        PreparedOrientedPointCloud::new(&cloud, low_workspace),
        Err(PointCloudReconstructionError::WorkspaceLimitExceeded { .. })
    ));

    let mut low_work = compact_options();
    low_work.limits.max_neighbor_visits = 0;
    assert!(matches!(
        reconstruct_oriented_point_cloud(&cloud, low_work),
        Err(PointCloudReconstructionError::WorkLimitExceeded { .. })
    ));

    let overflow = PointCloudReconstructionOptions {
        resolution: [u32::MAX; 3],
        ..compact_options()
    };
    assert_eq!(
        reconstruct_oriented_point_cloud(&cloud, overflow).unwrap_err(),
        PointCloudReconstructionError::CapacityOverflow
    );

    let mut low_input = compact_options();
    low_input.limits.max_input_points = cloud.len() - 1;
    assert_eq!(
        PreparedOrientedPointCloud::new(&cloud, low_input).unwrap_err(),
        PointCloudReconstructionError::InputLimitExceeded {
            count: cloud.len(),
            limit: cloud.len() - 1,
        }
    );

    let mut low_provenance = compact_options();
    low_provenance.limits.max_provenance_entries = cloud.len() - 1;
    assert!(matches!(
        PreparedOrientedPointCloud::new(&cloud, low_provenance),
        Err(PointCloudReconstructionError::CountLimitExceeded {
            resource: "prepared provenance entries",
            ..
        })
    ));

    for (vertices, triangles, resource) in [
        (0, usize::MAX, "output vertices"),
        (usize::MAX, 0, "output triangles"),
    ] {
        let mut options = compact_options();
        options.limits.max_output_vertices = vertices;
        options.limits.max_output_triangles = triangles;
        assert!(matches!(
            reconstruct_oriented_point_cloud(&cloud, options),
            Err(PointCloudReconstructionError::CountLimitExceeded {
                resource: actual,
                ..
            }) if actual == resource
        ));
    }

    let prepared = PreparedOrientedPointCloud::new(&cloud, compact_options()).unwrap();
    let mut tighter = compact_options();
    tighter.limits.max_input_points = cloud.len() - 1;
    assert_eq!(
        prepared.reconstruct(tighter).unwrap_err(),
        PointCloudReconstructionError::InputLimitExceeded {
            count: cloud.len(),
            limit: cloud.len() - 1,
        }
    );
}

#[test]
fn prepared_and_cold_paths_are_exactly_equivalent() {
    let cloud = sphere_cloud(9, 5);
    let options = PointCloudReconstructionOptions {
        resolution: [16; 3],
        neighbor_count: 7,
        falloff: 0.23,
        ..compact_options()
    };
    let cold = reconstruct_oriented_point_cloud(&cloud, options).unwrap();
    let prepared = PreparedOrientedPointCloud::new(&cloud, compact_options())
        .unwrap()
        .reconstruct(options)
        .unwrap();
    assert_exact(&cold, &prepared);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn output_is_exact_across_rayon_thread_widths() {
    let cloud = sphere_cloud(9, 5);
    let options = PointCloudReconstructionOptions {
        resolution: [15; 3],
        ..compact_options()
    };
    let expected = reconstruct_oriented_point_cloud(&cloud, options).unwrap();
    for threads in [1, 2, 3, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool
            .install(|| reconstruct_oriented_point_cloud(&cloud, options))
            .unwrap();
        assert_exact(&actual, &expected);
    }
}

#[test]
fn prepared_policy_mismatch_is_not_silently_ignored() {
    let cloud = sheet_cloud(0.5, Vec3::ZERO);
    let prepared = PreparedOrientedPointCloud::new(&cloud, compact_options()).unwrap();
    let requested = PointCloudReconstructionOptions {
        duplicate_policy: ExactDuplicatePolicy::Retain,
        ..compact_options()
    };
    assert_eq!(
        prepared.reconstruct(requested).unwrap_err(),
        PointCloudReconstructionError::PreparedPolicyMismatch {
            prepared: ExactDuplicatePolicy::Consolidate,
            requested: ExactDuplicatePolicy::Retain,
        }
    );
}

#[test]
#[ignore = "11-sample exact-equivalent A/B performance gate"]
fn prepared_reconstruction_median_beats_cold_reconstruction() {
    // Preparation is intended for repeated dense scans. A tiny cloud makes the
    // avoided validation/grouping/k-d build smaller than timer noise, so this
    // gate uses ~4.5k unique oriented samples and the same moderate 16^3 grid.
    let cloud = sphere_cloud(96, 48);
    let options = PointCloudReconstructionOptions {
        resolution: [16; 3],
        ..compact_options()
    };
    let prepared = PreparedOrientedPointCloud::new(&cloud, options).unwrap();
    let reference = prepared.reconstruct(options).unwrap();
    let mut cold_times = [Duration::ZERO; 11];
    let mut prepared_times = [Duration::ZERO; 11];
    for sample in 0..11 {
        if sample % 2 == 0 {
            let start = Instant::now();
            let cold = reconstruct_oriented_point_cloud(&cloud, options).unwrap();
            cold_times[sample] = start.elapsed();
            assert_exact(&cold, &reference);

            let start = Instant::now();
            let warm = prepared.reconstruct(options).unwrap();
            prepared_times[sample] = start.elapsed();
            assert_exact(&warm, &reference);
        } else {
            let start = Instant::now();
            let warm = prepared.reconstruct(options).unwrap();
            prepared_times[sample] = start.elapsed();
            assert_exact(&warm, &reference);

            let start = Instant::now();
            let cold = reconstruct_oriented_point_cloud(&cloud, options).unwrap();
            cold_times[sample] = start.elapsed();
            assert_exact(&cold, &reference);
        }
    }
    let cold = timing_stats(cold_times);
    let warm = timing_stats(prepared_times);
    eprintln!(
        "cold median {:?}, p95 {:?}, p99 {:?}, MAD {:?}; prepared median {:?}, p95 {:?}, p99 {:?}, MAD {:?}",
        cold.median,
        cold.p95,
        cold.p99,
        cold.median_absolute_deviation,
        warm.median,
        warm.p95,
        warm.p99,
        warm.median_absolute_deviation,
    );
    assert!(
        warm.median < cold.median,
        "prepared order-balanced median {:?} did not beat cold {:?}",
        warm.median,
        cold.median,
    );
}

struct TimingStats {
    median: Duration,
    p95: Duration,
    p99: Duration,
    median_absolute_deviation: Duration,
}

fn timing_stats(mut samples: [Duration; 11]) -> TimingStats {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let mut deviations = samples.map(|sample| sample.abs_diff(median));
    deviations.sort_unstable();
    TimingStats {
        median,
        p95: nearest_rank(&samples, 95),
        p99: nearest_rank(&samples, 99),
        median_absolute_deviation: deviations[deviations.len() / 2],
    }
}

fn nearest_rank(samples: &[Duration], percentile: usize) -> Duration {
    let rank = samples.len().saturating_mul(percentile).div_ceil(100);
    samples[rank.saturating_sub(1).min(samples.len() - 1)]
}

/// The extraction's polygon order and winding are combinatorial: the closed
/// output is coherently oriented and outward for every isovalue, and stays
/// coherent at scales where the rounded `f32` crossing positions collapse
/// and no geometric orientation test could decide.
#[test]
fn extraction_winding_is_combinatorially_coherent_at_every_scale() {
    let base = sphere_cloud(12, 7);
    for scale in [1.0f32, 1.0e-3, 1.0e-30, 1.0e-36] {
        let cloud: Vec<OrientedPoint> = base
            .iter()
            .map(|point| OrientedPoint::new(point.position * scale, point.normal))
            .collect();
        for iso in [-0.2, -0.05, 0.0, 0.05] {
            let options = PointCloudReconstructionOptions {
                iso_value: iso * f64::from(scale),
                ..compact_options()
            };
            let result = reconstruct_oriented_point_cloud(&cloud, options).unwrap();
            let label = format!("scale {scale:e} iso {iso}");
            assert!(result.mesh.triangle_count() > 100, "{label}");
            // Fixed absolute falloff and support make the fitted surface
            // scale-dependent (it can reach the grid bounds and open);
            // coherence and edge manifoldness must not.
            assert_eq!(result.topology.non_manifold_edges, 0, "{label}");
            assert_eq!(result.topology.orientation_conflicts, 0, "{label}");
            if scale == 1.0 {
                assert_eq!(result.topology.boundary_edges, 0, "{label}");
                assert!(result.topology.signed_volume > 0.0, "{label}");
            }
        }
    }
}
