use crater::Vec3;
use crater::pointcloud::{PointCloud, PointNeighbor};
use glam::DVec3;

use crater::pointcloud_filters::{
    DuplicateConsolidationOptions, DuplicateNormalPolicy, PointCloudFilterError,
    PointCloudFilterLimits, PreparedPointCloudFilters, PreparedRadiusOutlierQuery,
    RadiusOutlierClassification, RadiusOutlierOptions, StatisticalOutlierOptions,
    VoxelDownsampleOptions, VoxelRepresentativePolicy, classify_radius_outliers,
    classify_statistical_outliers, consolidate_exact_duplicates,
    duplicate_consolidation_workspace_upper_bound, radius_index_workspace_upper_bound,
    retain_radius_inliers, retain_statistical_inliers, statistical_filter_workspace_upper_bound,
    voxel_downsample,
};

#[test]
fn empty_voxel_and_consolidation_inputs_are_explicitly_valid() {
    let downsampled = voxel_downsample(&[], VoxelDownsampleOptions::new(1.0)).unwrap();
    assert!(downsampled.points.is_empty());
    assert!(downsampled.samples.is_empty());
    assert!(downsampled.source_to_output.is_empty());

    let consolidated =
        consolidate_exact_duplicates(&[], None, DuplicateConsolidationOptions::default()).unwrap();
    assert!(consolidated.points.is_empty());
    assert!(consolidated.samples.is_empty());
    assert!(consolidated.source_to_output.is_empty());
}

#[test]
fn voxel_centroids_have_full_stable_source_provenance() {
    let points = [
        Vec3::new(2.25, 0.0, 0.0),
        Vec3::new(-0.25, 0.0, 0.0),
        Vec3::new(2.75, 0.0, 0.0),
        Vec3::new(-0.75, 0.0, 0.0),
        Vec3::new(2.25, 0.0, 0.0),
    ];
    let result = voxel_downsample(&points, VoxelDownsampleOptions::new(1.0)).unwrap();
    assert_eq!(
        result.points,
        [Vec3::new(2.416_666_7, 0.0, 0.0), Vec3::new(-0.5, 0.0, 0.0)]
    );
    assert_eq!(result.samples[0].source_indices, [0, 2, 4]);
    assert_eq!(result.samples[0].cell, [2, 0, 0]);
    assert_eq!(result.samples[0].representative_source, None);
    assert_eq!(result.samples[1].source_indices, [1, 3]);
    assert_eq!(result.samples[1].cell, [-1, 0, 0]);
    assert_eq!(result.source_to_output, [0, 1, 0, 1, 0]);
    assert_eq!(result.input_count(), 5);
    assert_eq!(result.output_count(), 2);

    for _ in 0..32 {
        let repeated = voxel_downsample(&points, VoxelDownsampleOptions::new(1.0)).unwrap();
        assert_eq!(point_bits(&repeated.points), point_bits(&result.points));
        assert_eq!(repeated, result);
    }
}

#[test]
fn voxel_representative_ties_select_the_lower_source_index() {
    let points = [Vec3::new(0.1, 0.0, 0.0), Vec3::new(0.9, 0.0, 0.0)];
    let mut options = VoxelDownsampleOptions::new(1.0);
    options.representative = VoxelRepresentativePolicy::NearestToCentroid;
    let nearest = voxel_downsample(&points, options).unwrap();
    assert_eq!(nearest.points, [points[0]]);
    assert_eq!(nearest.samples[0].representative_source, Some(0));

    options.representative = VoxelRepresentativePolicy::FirstSource;
    let first = voxel_downsample(&points, options).unwrap();
    assert_eq!(first.points, [points[0]]);
    assert_eq!(first.samples[0].representative_source, Some(0));
}

#[test]
fn voxel_origin_and_negative_boundary_semantics_are_exact() {
    let points = [
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(-0.000_01, 0.0, 0.0),
        Vec3::ZERO,
        Vec3::new(0.999_99, 0.0, 0.0),
        Vec3::X,
    ];
    let mut options = VoxelDownsampleOptions::new(1.0);
    options.representative = VoxelRepresentativePolicy::FirstSource;
    let result = voxel_downsample(&points, options).unwrap();
    assert_eq!(
        result
            .samples
            .iter()
            .map(|sample| sample.cell[0])
            .collect::<Vec<_>>(),
        [-1, 0, 1]
    );
    assert_eq!(result.samples[0].source_indices, [0, 1]);
    assert_eq!(result.samples[1].source_indices, [2, 3]);
    assert_eq!(result.samples[2].source_indices, [4]);

    options.grid_origin = DVec3::new(-1.0, 0.0, 0.0);
    let shifted = voxel_downsample(&points, options).unwrap();
    assert_eq!(
        shifted
            .samples
            .iter()
            .map(|sample| sample.cell[0])
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn voxel_validation_reports_nonfinite_and_extreme_coordinate_failures() {
    assert_eq!(
        voxel_downsample(&[Vec3::ZERO], VoxelDownsampleOptions::new(0.0)).unwrap_err(),
        PointCloudFilterError::InvalidVoxelSize
    );
    let mut options = VoxelDownsampleOptions::new(1.0);
    options.grid_origin = DVec3::splat(f64::NAN);
    assert_eq!(
        voxel_downsample(&[Vec3::ZERO], options).unwrap_err(),
        PointCloudFilterError::InvalidGridOrigin
    );
    options = VoxelDownsampleOptions::new(1.0);
    assert_eq!(
        voxel_downsample(&[Vec3::ZERO, Vec3::splat(f32::NAN)], options).unwrap_err(),
        PointCloudFilterError::NonFinitePoint { index: 1 }
    );
    options.voxel_size = f64::MIN_POSITIVE;
    assert_eq!(
        voxel_downsample(&[Vec3::ZERO, Vec3::X], options).unwrap_err(),
        PointCloudFilterError::VoxelCoordinateOverflow { index: 1, axis: 0 }
    );
}

#[test]
fn large_translation_does_not_erase_local_voxel_or_radius_detail() {
    let large = 33_554_432.0_f32;
    let points = [
        Vec3::new(large, 0.0, 0.0),
        Vec3::new(large + 4.0, 0.0, 0.0),
        Vec3::new(large + 8.0, 0.0, 0.0),
    ];
    let mut options = VoxelDownsampleOptions::new(6.0);
    options.grid_origin = DVec3::new(f64::from(large), 0.0, 0.0);
    let result = voxel_downsample(&points, options).unwrap();
    assert_eq!(result.samples.len(), 2);
    assert_eq!(result.samples[0].source_indices, [0, 1]);
    assert_eq!(result.samples[1].source_indices, [2]);

    let cloud = PointCloud::new(points.to_vec()).unwrap();
    let radius = classify_radius_outliers(&cloud, RadiusOutlierOptions::new(4.0, 1)).unwrap();
    assert_eq!(radius.neighbor_counts, [1, 2, 1]);
    assert!(radius.outlier_indices.is_empty());
}

#[test]
fn prepared_radius_matches_brute_force_exactly_across_boundaries_and_duplicates() {
    let mut points = pseudo_random_points(513);
    points.extend([points[7], points[7], points[200]]);
    let prepared = PreparedPointCloudFilters::from_points(points.clone()).unwrap();
    assert_eq!(prepared.point_cloud().points(), points);
    for radius in [0.0, 0.125, 0.5, 2.0] {
        let query = prepared
            .prepare_radius(radius, PointCloudFilterLimits::default())
            .unwrap();
        assert_eq!(query.radius().to_bits(), radius.to_bits());
        assert!(query.candidate_relations() >= points.len() as u64);
        assert!(query.acceleration_byte_size() > 0);
        let actual = query.classify(3).unwrap();
        let expected = brute_radius_counts(&points, radius);
        assert_eq!(actual.neighbor_counts, expected, "radius={radius}");
        assert_eq!(actual.radius_bits, radius.to_bits());
        assert_eq!(
            actual.outlier_indices,
            expected
                .iter()
                .enumerate()
                .filter_map(|(index, &count)| (count < 3).then_some(index as u32))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn meshlib_weak_connectivity_probe_fixture_has_matching_radius_semantics() {
    // Keep this fixture in sync with the pinned native MeshLib capability
    // probe. It verifies the shared restricted contract, not full-library
    // equivalence or a performance claim.
    let points = [0.0, 0.0, 0.5, 2.0, 2.25, 10.0].map(|x| Vec3::new(x, 0.0, 0.0));
    let cloud = PointCloud::new(points.to_vec()).unwrap();
    let result = classify_radius_outliers(&cloud, RadiusOutlierOptions::new(0.75, 2)).unwrap();
    assert_eq!(result.neighbor_counts, [2, 2, 2, 1, 1, 0]);
    assert_eq!(result.inlier_indices, [0, 1, 2]);
    assert_eq!(result.outlier_indices, [3, 4, 5]);
}

#[test]
fn fresh_tree_radius_counts_match_prepared_grid_across_sizes() {
    for count in [17, 255, 256, 257, 513, 4_096] {
        let mut points = pseudo_random_points(count);
        points[1] = points[0];
        let cloud = PointCloud::new(points).unwrap();
        for radius in [0.0, 0.125, 0.5, 2.0] {
            let options = RadiusOutlierOptions::new(radius, 3);
            let fresh = classify_radius_outliers(&cloud, options).unwrap();
            let prepared = PreparedRadiusOutlierQuery::new(&cloud, radius, options.limits)
                .unwrap()
                .classify(options.minimum_neighbors)
                .unwrap();
            assert_eq!(fresh, prepared, "count={count}, radius={radius}");
            assert_eq!(
                fresh.neighbor_counts,
                brute_radius_counts(cloud.points(), radius)
            );
        }
    }
}

#[test]
fn zero_radius_counts_exact_bit_duplicates_not_signed_zero_aliases() {
    let points = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(-0.0, 0.0, 0.0),
    ];
    let cloud = PointCloud::new(points.to_vec()).unwrap();
    let result = classify_radius_outliers(&cloud, RadiusOutlierOptions::new(0.0, 1)).unwrap();
    assert_eq!(result.neighbor_counts, [1, 1, 0]);
    assert_eq!(result.inlier_indices, [0, 1]);
    assert_eq!(result.outlier_indices, [2]);
}

#[test]
fn radius_classification_reuse_changes_only_the_threshold_and_removal_is_source_ordered() {
    let cloud = PointCloud::new(vec![
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::ZERO,
        Vec3::new(0.1, 0.0, 0.0),
        Vec3::new(0.2, 0.0, 0.0),
    ])
    .unwrap();
    let prepared =
        PreparedRadiusOutlierQuery::new(&cloud, 0.11, PointCloudFilterLimits::default()).unwrap();
    let loose = prepared.classify(1).unwrap();
    let strict = prepared.classify(2).unwrap();
    assert_eq!(loose.neighbor_counts, strict.neighbor_counts);
    assert_eq!(loose.inlier_indices, [1, 2, 3]);
    assert_eq!(strict.inlier_indices, [2]);
    assert_eq!(loose.is_outlier(0), Some(true));
    assert_eq!(loose.is_outlier(2), Some(false));
    assert_eq!(loose.is_outlier(99), None);
    let filtered = retain_radius_inliers(&cloud, &loose).unwrap();
    assert_eq!(filtered.source_indices, [1, 2, 3]);
    assert_eq!(filtered.removed_source_indices, [0]);
    assert_eq!(filtered.points, cloud.points()[1..].to_vec());
}

#[test]
fn statistical_classification_matches_a_full_sort_reference_bit_for_bit() {
    let mut points = pseudo_random_points(1_027);
    points[600] = points[17];
    let cloud = PointCloud::new(points.clone()).unwrap();
    let options = StatisticalOutlierOptions::new(12, 1.3);
    let actual = classify_statistical_outliers(&cloud, options).unwrap();
    let expected = brute_statistical(&points, 12, 1.3);
    assert_eq!(actual.mean_neighbor_distances, expected.0);
    assert_eq!(actual.global_mean.to_bits(), expected.1.to_bits());
    assert_eq!(
        actual.population_standard_deviation.to_bits(),
        expected.2.to_bits()
    );
    assert_eq!(actual.threshold.to_bits(), expected.3.to_bits());
    assert_eq!(actual.outlier_indices, expected.4);
    assert_eq!(actual.is_outlier(points.len()), None);
    assert_eq!(
        actual.is_outlier(0),
        Some(actual.mean_neighbor_distances[0] > actual.threshold)
    );

    for _ in 0..16 {
        assert_eq!(
            PreparedPointCloudFilters::new(&cloud)
                .classify_statistical_outliers(options)
                .unwrap(),
            actual
        );
    }
}

#[test]
fn statistical_outlier_is_removed_without_reordering_survivors() {
    let cloud = PointCloud::new(vec![
        Vec3::ZERO,
        Vec3::new(0.1, 0.0, 0.0),
        Vec3::new(0.2, 0.0, 0.0),
        Vec3::new(50.0, 0.0, 0.0),
    ])
    .unwrap();
    let classification =
        classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(2, 1.0)).unwrap();
    assert_eq!(classification.outlier_indices, [3]);
    let filtered = retain_statistical_inliers(&cloud, &classification).unwrap();
    assert_eq!(filtered.source_indices, [0, 1, 2]);
    assert_eq!(filtered.points, cloud.points()[..3]);
}

#[test]
fn singleton_statistical_cloud_has_explicit_zero_support_semantics() {
    let cloud = PointCloud::new(vec![Vec3::new(f32::MAX, 0.0, 0.0)]).unwrap();
    let result =
        classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(99, 0.0)).unwrap();
    assert_eq!(result.effective_neighbors, 0);
    assert_eq!(result.mean_neighbor_distances, [0.0]);
    assert_eq!(result.global_mean, 0.0);
    assert_eq!(result.population_standard_deviation, 0.0);
    assert_eq!(result.threshold, 0.0);
    assert_eq!(result.inlier_indices, [0]);
}

#[test]
fn statistical_threshold_overflow_is_rejected_instead_of_classifying_against_infinity() {
    let cloud = PointCloud::new(vec![
        Vec3::new(-f32::MAX, 0.0, 0.0),
        Vec3::ZERO,
        Vec3::X,
        Vec3::new(f32::MAX, 0.0, 0.0),
    ])
    .unwrap();
    assert_eq!(
        classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(1, f64::MAX))
            .unwrap_err(),
        PointCloudFilterError::StatisticalThresholdOverflow
    );
}

#[test]
fn resource_guards_precede_dense_radius_and_statistical_dispatch() {
    let cloud = PointCloud::new(vec![Vec3::ZERO; 20]).unwrap();
    let limits = PointCloudFilterLimits {
        max_neighbor_relations: 399,
        ..PointCloudFilterLimits::default()
    };
    assert_eq!(
        PreparedRadiusOutlierQuery::new(&cloud, 0.0, limits).unwrap_err(),
        PointCloudFilterError::WorkLimitExceeded {
            required: 400,
            limit: 399
        }
    );
    assert_eq!(
        classify_statistical_outliers(
            &cloud,
            StatisticalOutlierOptions {
                neighbor_count: 19,
                standard_deviation_multiplier: 1.0,
                limits,
            },
        )
        .unwrap_err(),
        PointCloudFilterError::WorkLimitExceeded {
            required: 400,
            limit: 399
        }
    );

    let normals = (0..20)
        .map(|index| Vec3::new(1.0, index as f32 + 1.0, 0.0))
        .collect::<Vec<_>>();
    assert_eq!(
        consolidate_exact_duplicates(
            cloud.points(),
            Some(&normals),
            DuplicateConsolidationOptions {
                normal_policy: DuplicateNormalPolicy::ExactBits,
                limits,
            },
        )
        .unwrap_err(),
        PointCloudFilterError::WorkLimitExceeded {
            required: 400,
            limit: 399,
        }
    );

    let tiny_workspace = PointCloudFilterLimits {
        max_workspace_bytes: 1,
        ..PointCloudFilterLimits::default()
    };
    assert!(matches!(
        voxel_downsample(
            &[Vec3::ZERO],
            VoxelDownsampleOptions {
                voxel_size: 1.0,
                grid_origin: DVec3::ZERO,
                representative: VoxelRepresentativePolicy::Centroid,
                limits: tiny_workspace,
            }
        ),
        Err(PointCloudFilterError::AllocationLimitExceeded { .. })
    ));
}

#[test]
fn retained_radius_vectors_and_statistical_payload_obey_exact_workspace_boundaries() {
    let points = (0..257)
        .map(|index| Vec3::new(index as f32 * 2.0, 0.0, 0.0))
        .collect::<Vec<_>>();
    let cloud = PointCloud::new(points).unwrap();
    let index_bytes = radius_index_workspace_upper_bound(cloud.len()).unwrap();
    let limits = |max_workspace_bytes| PointCloudFilterLimits {
        max_workspace_bytes,
        ..PointCloudFilterLimits::default()
    };
    assert_eq!(
        PreparedRadiusOutlierQuery::new(&cloud, 0.5, limits(index_bytes - 1)).unwrap_err(),
        PointCloudFilterError::AllocationLimitExceeded {
            required: index_bytes,
            limit: index_bytes - 1,
        }
    );
    let index_only = PreparedRadiusOutlierQuery::new(&cloud, 0.5, limits(index_bytes)).unwrap();
    assert_eq!(index_only.acceleration_byte_size(), index_bytes);
    let radius_output_bytes = cloud.len() * std::mem::size_of::<u32>() * 3;
    let radius_peak = index_bytes + radius_output_bytes;
    let below_peak = PreparedRadiusOutlierQuery::new(&cloud, 0.5, limits(radius_peak - 1)).unwrap();
    assert_eq!(
        below_peak.classify(1).unwrap_err(),
        PointCloudFilterError::AllocationLimitExceeded {
            required: radius_peak,
            limit: radius_peak - 1,
        }
    );
    PreparedRadiusOutlierQuery::new(&cloud, 0.5, limits(radius_peak))
        .unwrap()
        .classify(1)
        .unwrap();

    let statistical_bytes = statistical_filter_workspace_upper_bound(cloud.len()).unwrap();
    assert_eq!(
        classify_statistical_outliers(
            &cloud,
            StatisticalOutlierOptions {
                neighbor_count: 8,
                standard_deviation_multiplier: 1.0,
                limits: limits(statistical_bytes - 1),
            },
        )
        .unwrap_err(),
        PointCloudFilterError::AllocationLimitExceeded {
            required: statistical_bytes,
            limit: statistical_bytes - 1,
        }
    );
    classify_statistical_outliers(
        &cloud,
        StatisticalOutlierOptions {
            neighbor_count: 8,
            standard_deviation_multiplier: 1.0,
            limits: limits(statistical_bytes),
        },
    )
    .unwrap();
}

#[test]
fn configured_point_limit_and_option_validation_are_stable() {
    let limits = PointCloudFilterLimits {
        max_points: 1,
        ..PointCloudFilterLimits::default()
    };
    let options = VoxelDownsampleOptions {
        voxel_size: 1.0,
        grid_origin: DVec3::ZERO,
        representative: VoxelRepresentativePolicy::Centroid,
        limits,
    };
    assert_eq!(
        voxel_downsample(&[Vec3::ZERO, Vec3::X], options).unwrap_err(),
        PointCloudFilterError::TooManyPoints { count: 2, limit: 1 }
    );
    let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::X]).unwrap();
    assert_eq!(
        classify_radius_outliers(&cloud, RadiusOutlierOptions::new(f64::NAN, 1)).unwrap_err(),
        PointCloudFilterError::InvalidRadius
    );
    assert_eq!(
        classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(0, 1.0)).unwrap_err(),
        PointCloudFilterError::InvalidNeighborCount
    );
    assert_eq!(
        classify_statistical_outliers(&cloud, StatisticalOutlierOptions::new(1, -1.0)).unwrap_err(),
        PointCloudFilterError::InvalidDeviationMultiplier
    );
}

#[test]
fn exact_duplicate_consolidation_is_opt_in_and_bit_exact() {
    let points = [
        Vec3::new(1.0, 2.0, 3.0),
        Vec3::new(-0.0, 0.0, 0.0),
        Vec3::new(1.0, 2.0, 3.0),
        Vec3::ZERO,
        Vec3::new(1.0, 2.0, 3.0),
    ];
    let result =
        consolidate_exact_duplicates(&points, None, DuplicateConsolidationOptions::default())
            .unwrap();
    assert_eq!(result.samples.len(), 3);
    assert_eq!(result.samples[0].source_indices, [0, 2, 4]);
    assert_eq!(result.samples[1].source_indices, [1]);
    assert_eq!(result.samples[2].source_indices, [3]);
    assert_eq!(result.source_to_output, [0, 1, 0, 2, 0]);
    assert_eq!(
        point_bits(&result.points),
        point_bits(&[points[0], points[1], points[3]])
    );
}

#[test]
fn normal_aware_duplicate_groups_preserve_discontinuities() {
    let points = vec![Vec3::ZERO; 5];
    let normals = [
        Vec3::X,
        Vec3::X,
        Vec3::Y,
        Vec3::new(1.0, 0.01, 0.0).normalize(),
        Vec3::new(1.0, 0.02, 0.0).normalize(),
    ];
    let exact = consolidate_exact_duplicates(
        &points,
        Some(&normals),
        DuplicateConsolidationOptions {
            normal_policy: DuplicateNormalPolicy::ExactBits,
            limits: PointCloudFilterLimits::default(),
        },
    )
    .unwrap();
    assert_eq!(exact.samples.len(), 4);
    assert_eq!(exact.samples[0].source_indices, [0, 1]);
    assert_eq!(exact.samples[1].source_indices, [2]);

    let angular = consolidate_exact_duplicates(
        &points,
        Some(&normals),
        DuplicateConsolidationOptions {
            normal_policy: DuplicateNormalPolicy::WithinAngle {
                maximum_radians: 0.021,
            },
            limits: PointCloudFilterLimits::default(),
        },
    )
    .unwrap();
    assert_eq!(angular.samples.len(), 2);
    assert_eq!(angular.samples[0].source_indices, [0, 1, 3, 4]);
    assert_eq!(angular.samples[1].source_indices, [2]);
    for sample in &angular.samples {
        for &left in &sample.source_indices {
            for &right in &sample.source_indices {
                let angle = normals[left as usize]
                    .dot(normals[right as usize])
                    .clamp(-1.0, 1.0)
                    .acos();
                assert!(angle <= 0.021 + 1.0e-6);
            }
        }
    }
}

#[test]
fn tiny_subnormal_and_maximum_finite_normals_use_robust_f64_normalization() {
    let points = vec![Vec3::ZERO; 4];
    let normals = [
        Vec3::new(f32::from_bits(1), 0.0, 0.0),
        Vec3::new(1.0e-30, 0.0, 0.0),
        Vec3::new(f32::MAX, 0.0, 0.0),
        Vec3::new(-f32::MAX, 0.0, 0.0),
    ];
    let result = consolidate_exact_duplicates(
        &points,
        Some(&normals),
        DuplicateConsolidationOptions {
            normal_policy: DuplicateNormalPolicy::WithinAngle {
                maximum_radians: 0.0,
            },
            limits: PointCloudFilterLimits::default(),
        },
    )
    .unwrap();
    assert_eq!(result.samples.len(), 2);
    assert_eq!(result.samples[0].source_indices, [0, 1, 2]);
    assert_eq!(result.samples[1].source_indices, [3]);
}

#[test]
fn inclusive_normal_angle_accepts_exact_zero_quarter_turn_and_pi_endpoints() {
    let options = |maximum_radians| DuplicateConsolidationOptions {
        normal_policy: DuplicateNormalPolicy::WithinAngle { maximum_radians },
        limits: PointCloudFilterLimits::default(),
    };
    let points = vec![Vec3::ZERO; 3];
    let normals = [Vec3::X, Vec3::Y, Vec3::NEG_X];

    let zero = consolidate_exact_duplicates(&points, Some(&normals), options(0.0)).unwrap();
    assert_eq!(
        zero.samples
            .iter()
            .map(|sample| sample.source_indices.clone())
            .collect::<Vec<_>>(),
        [vec![0], vec![1], vec![2]]
    );

    let orthogonal = consolidate_exact_duplicates(
        &points,
        Some(&normals),
        options(std::f64::consts::FRAC_PI_2),
    )
    .unwrap();
    assert_eq!(orthogonal.samples.len(), 2);
    assert_eq!(orthogonal.samples[0].source_indices, [0, 1]);
    assert_eq!(orthogonal.samples[1].source_indices, [2]);

    let opposite =
        consolidate_exact_duplicates(&points, Some(&normals), options(std::f64::consts::PI))
            .unwrap();
    assert_eq!(opposite.samples.len(), 1);
    assert_eq!(opposite.samples[0].source_indices, [0, 1, 2]);
}

#[test]
fn inclusive_normal_angle_distinguishes_exact_threshold_from_just_below() {
    let points = vec![Vec3::ZERO; 2];
    let diagonal = Vec3::new(1.0, 1.0, 0.0);
    let options = |maximum_radians| DuplicateConsolidationOptions {
        normal_policy: DuplicateNormalPolicy::WithinAngle { maximum_radians },
        limits: PointCloudFilterLimits::default(),
    };
    let exact = consolidate_exact_duplicates(
        &points,
        Some(&[Vec3::X, diagonal]),
        options(std::f64::consts::FRAC_PI_4),
    )
    .unwrap();
    assert_eq!(exact.samples.len(), 1);

    let below = consolidate_exact_duplicates(
        &points,
        Some(&[Vec3::X, diagonal]),
        options(next_down(std::f64::consts::FRAC_PI_4)),
    )
    .unwrap();
    assert_eq!(below.samples.len(), 2);

    let almost_parallel = Vec3::new(1.0, f32::EPSILON, 0.0);
    let zero =
        consolidate_exact_duplicates(&points, Some(&[Vec3::X, almost_parallel]), options(0.0))
            .unwrap();
    assert_eq!(zero.samples.len(), 2);
    let inclusive = consolidate_exact_duplicates(
        &points,
        Some(&[Vec3::X, almost_parallel]),
        options(f64::from(f32::EPSILON)),
    )
    .unwrap();
    assert_eq!(inclusive.samples.len(), 1);
}

#[test]
fn duplicate_workspace_preflight_rejects_limit_minus_one_and_accepts_exact_bound() {
    let points = vec![Vec3::ZERO; 17];
    let normals = (0..points.len())
        .map(|index| {
            let angle = index as f32 * 0.2;
            Vec3::new(angle.cos(), angle.sin(), 0.0)
        })
        .collect::<Vec<_>>();
    let policy = DuplicateNormalPolicy::WithinAngle {
        maximum_radians: 0.0,
    };
    let required = duplicate_consolidation_workspace_upper_bound(points.len(), policy).unwrap();
    let options = |max_workspace_bytes| DuplicateConsolidationOptions {
        normal_policy: policy,
        limits: PointCloudFilterLimits {
            max_workspace_bytes,
            ..PointCloudFilterLimits::default()
        },
    };
    assert_eq!(
        consolidate_exact_duplicates(&points, Some(&normals), options(required - 1)).unwrap_err(),
        PointCloudFilterError::AllocationLimitExceeded {
            required,
            limit: required - 1,
        }
    );
    let accepted =
        consolidate_exact_duplicates(&points, Some(&normals), options(required)).unwrap();
    assert_eq!(accepted.source_to_output.len(), points.len());
    assert_eq!(
        duplicate_consolidation_workspace_upper_bound(0, policy).unwrap(),
        0
    );
}

#[test]
fn normal_policy_validation_is_explicit() {
    let points = [Vec3::ZERO];
    let angular = |maximum_radians| DuplicateConsolidationOptions {
        normal_policy: DuplicateNormalPolicy::WithinAngle { maximum_radians },
        limits: PointCloudFilterLimits::default(),
    };
    assert_eq!(
        consolidate_exact_duplicates(&points, None, angular(0.1)).unwrap_err(),
        PointCloudFilterError::NormalCountMismatch {
            expected: 1,
            actual: 0
        }
    );
    assert_eq!(
        consolidate_exact_duplicates(&points, Some(&[]), angular(0.1)).unwrap_err(),
        PointCloudFilterError::NormalCountMismatch {
            expected: 1,
            actual: 0
        }
    );
    assert_eq!(
        consolidate_exact_duplicates(&points, Some(&[Vec3::ZERO]), angular(0.1)).unwrap_err(),
        PointCloudFilterError::ZeroNormal { index: 0 }
    );
    assert_eq!(
        consolidate_exact_duplicates(&points, Some(&[Vec3::splat(f32::NAN)]), angular(0.1))
            .unwrap_err(),
        PointCloudFilterError::NonFiniteNormal { index: 0 }
    );
    assert_eq!(
        consolidate_exact_duplicates(&points, Some(&[Vec3::X]), angular(-0.1)).unwrap_err(),
        PointCloudFilterError::InvalidNormalAngle
    );
}

#[test]
fn malformed_classification_cannot_remove_or_duplicate_sources() {
    let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::X]).unwrap();
    let malformed = RadiusOutlierClassification {
        neighbor_counts: vec![0, 0],
        inlier_indices: vec![0, 0],
        outlier_indices: vec![],
        radius_bits: 1.0_f64.to_bits(),
        minimum_neighbors: 1,
    };
    assert_eq!(
        retain_radius_inliers(&cloud, &malformed).unwrap_err(),
        PointCloudFilterError::ClassificationCountMismatch {
            expected: 2,
            actual: 2
        }
    );
}

#[test]
fn filtering_is_topology_neutral_for_arbitrary_sample_origins() {
    // Duplicate, dangling, boundary, and non-manifold source vertices are just
    // independent samples here; no adjacency is supplied or fabricated.
    let origins = [
        Vec3::ZERO,
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::new(100.0, 100.0, 100.0),
    ];
    let cloud = PointCloud::new(origins.to_vec()).unwrap();
    let radius = classify_radius_outliers(&cloud, RadiusOutlierOptions::new(1.01, 1)).unwrap();
    assert_eq!(radius.neighbor_counts, [4, 4, 2, 2, 2, 0]);
    assert_eq!(radius.outlier_indices, [5]);
    assert_eq!(cloud.points(), origins);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual correctness-profile 12-pair exact prepared-radius A/B distribution"]
fn benchmark_prepared_radius_against_brute_force() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let points = pseudo_random_points(8_192);
    let cloud = PointCloud::new(points.clone()).unwrap();
    let prepared =
        PreparedRadiusOutlierQuery::new(&cloud, 0.12, PointCloudFilterLimits::default()).unwrap();
    let expected = brute_radius_counts(&points, 0.12);
    assert_eq!(prepared.classify(4).unwrap().neighbor_counts, expected);

    let mut control = Vec::with_capacity(12);
    let mut candidate = Vec::with_capacity(12);
    for iteration in 0..12 {
        if iteration & 1 == 0 {
            control.push(measure(|| {
                black_box(brute_radius_counts(&points, 0.12));
            }));
            candidate.push(measure(|| {
                black_box(prepared.classify(4).unwrap());
            }));
        } else {
            candidate.push(measure(|| {
                black_box(prepared.classify(4).unwrap());
            }));
            control.push(measure(|| {
                black_box(brute_radius_counts(&points, 0.12));
            }));
        }
    }
    let control = distribution(control);
    let candidate = distribution(candidate);
    eprintln!(
        "prepared radius outlier exact A/B: points={} radius=0.12 order-balanced pairs=12\n  brute median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms\n  prepared grid median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms\n  median speedup={:.2}x (internal exact CPU equivalence; no vendor or GPU claim)",
        points.len(),
        ms(control.median),
        ms(control.p95),
        ms(control.p99),
        ms(control.mad),
        ms(candidate.median),
        ms(candidate.p95),
        ms(candidate.p99),
        ms(candidate.mad),
        control.median.as_secs_f64() / candidate.median.as_secs_f64(),
    );
    assert!(candidate.median < control.median);

    fn measure(mut operation: impl FnMut()) -> Duration {
        let start = Instant::now();
        operation();
        start.elapsed()
    }

    #[derive(Clone, Copy)]
    struct Distribution {
        median: Duration,
        p95: Duration,
        p99: Duration,
        mad: Duration,
    }

    fn distribution(mut samples: Vec<Duration>) -> Distribution {
        samples.sort_unstable();
        let median = percentile(&samples, 0.5);
        let mut deviations = samples
            .iter()
            .map(|sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        Distribution {
            median,
            p95: percentile(&samples, 0.95),
            p99: percentile(&samples, 0.99),
            mad: percentile(&deviations, 0.5),
        }
    }

    fn percentile(samples: &[Duration], quantile: f64) -> Duration {
        let index = ((samples.len() - 1) as f64 * quantile).ceil() as usize;
        samples[index]
    }

    fn ms(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }
}

fn pseudo_random_points(count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.173).sin() * 4.0 + (index % 11) as f32 * 0.003,
                (value * 0.097).cos() * 3.0,
                (value * 0.131).sin() * 2.0,
            )
        })
        .collect()
}

fn brute_radius_counts(points: &[Vec3], radius: f64) -> Vec<u32> {
    let radius_squared = radius * radius;
    points
        .iter()
        .enumerate()
        .map(|(source_index, &source)| {
            points
                .iter()
                .enumerate()
                .filter(|&(candidate_index, candidate)| {
                    candidate_index != source_index
                        && if radius == 0.0 {
                            point_key(source) == point_key(*candidate)
                        } else {
                            (source.as_dvec3() - candidate.as_dvec3()).length_squared()
                                <= radius_squared
                        }
                })
                .count() as u32
        })
        .collect()
}

fn brute_statistical(
    points: &[Vec3],
    requested: usize,
    multiplier: f64,
) -> (Vec<f64>, f64, f64, f64, Vec<u32>) {
    let effective = requested.min(points.len().saturating_sub(1));
    let means = points
        .iter()
        .enumerate()
        .map(|(source_index, &source)| {
            if effective == 0 {
                return 0.0;
            }
            let mut neighbors = points
                .iter()
                .enumerate()
                .filter(|&(index, _)| index != source_index)
                .map(|(index, &point)| PointNeighbor {
                    index: index as u32,
                    position: point.as_dvec3(),
                    distance_squared: (source.as_dvec3() - point.as_dvec3()).length_squared(),
                })
                .collect::<Vec<_>>();
            neighbors.sort_unstable_by(|left, right| {
                left.distance_squared
                    .total_cmp(&right.distance_squared)
                    .then_with(|| left.index.cmp(&right.index))
            });
            compensated(
                neighbors[..effective]
                    .iter()
                    .map(|neighbor| neighbor.distance()),
            ) / effective as f64
        })
        .collect::<Vec<_>>();
    let global = compensated(means.iter().copied()) / means.len() as f64;
    let variance = compensated(means.iter().map(|mean| {
        let delta = mean - global;
        delta * delta
    })) / means.len() as f64;
    let deviation = variance.sqrt();
    let threshold = global + multiplier * deviation;
    let outliers = means
        .iter()
        .enumerate()
        .filter_map(|(index, &mean)| (mean > threshold).then_some(index as u32))
        .collect();
    (means, global, deviation, threshold, outliers)
}

fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for value in values {
        let combined = sum + value;
        if sum.abs() >= value.abs() {
            compensation += (sum - combined) + value;
        } else {
            compensation += (value - combined) + sum;
        }
        sum = combined;
    }
    sum + compensation
}

fn point_key(point: Vec3) -> [u32; 3] {
    [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()]
}

fn point_bits(points: &[Vec3]) -> Vec<[u32; 3]> {
    points.iter().copied().map(point_key).collect()
}

fn next_down(value: f64) -> f64 {
    assert!(value.is_finite() && value > 0.0);
    f64::from_bits(value.to_bits() - 1)
}
