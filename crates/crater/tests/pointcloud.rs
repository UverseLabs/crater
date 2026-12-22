use approx::assert_relative_eq;
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, Bounds, ClosestPoint, Engine,
    Mat4, Mesh, MeshInstance, MeshQuery, MeshQueryInstance, Quat, Vec3, primitives,
};

// Keep the feature independently testable until the parent integration gate
// publishes its crate-root exports.
#[allow(dead_code)]
#[path = "../src/pointcloud.rs"]
mod pointcloud;

use pointcloud::{
    NormalEstimationOptions, NormalOrientation, NormalQuality, PointCloud, PointCloudError,
};

#[test]
fn construction_rejects_empty_and_non_finite_but_audits_duplicates() {
    assert_eq!(
        PointCloud::new(Vec::new()).unwrap_err(),
        PointCloudError::EmptyPoints
    );
    assert_eq!(
        PointCloud::new(vec![Vec3::ZERO, Vec3::splat(f32::NAN)]).unwrap_err(),
        PointCloudError::NonFinitePoint { index: 1 }
    );

    let cloud = PointCloud::new(vec![
        Vec3::ZERO,
        Vec3::new(-0.0, 0.0, 0.0),
        Vec3::X,
        Vec3::X,
        Vec3::Y,
    ])
    .unwrap();
    let statistics = cloud.statistics();
    assert_eq!(statistics.point_count, 5);
    assert_eq!(statistics.unique_position_count, 3);
    assert_eq!(statistics.duplicate_sample_count, 2);
    assert_eq!(statistics.duplicate_group_count, 2);
    assert_eq!(statistics.bounds.min, Vec3::ZERO);
    assert_eq!(statistics.bounds.max, Vec3::new(1.0, 1.0, 0.0));
    assert!(statistics.acceleration_bytes > 0);
    assert_eq!(cloud.points().len(), 5);
    assert!(!cloud.is_empty());
}

#[test]
fn knn_retains_duplicate_indices_and_uses_stable_tie_ordering() {
    let cloud = PointCloud::new(vec![
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        Vec3::X,
        Vec3::new(3.0, 0.0, 0.0),
    ])
    .unwrap();

    let nearest = cloud.nearest(Vec3::ZERO).unwrap();
    assert_eq!(nearest.index, 0);
    assert_eq!(nearest.position, Vec3::X.as_dvec3());
    assert_eq!(nearest.distance_squared, 1.0);

    let neighbors = cloud.knn(Vec3::ZERO, usize::MAX).unwrap();
    assert_eq!(
        neighbors
            .iter()
            .map(|sample| sample.index)
            .collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    assert_eq!(neighbors[3].distance_squared, 1.0);
    assert_eq!(neighbors[4].distance_squared, 9.0);
    assert!(cloud.knn(Vec3::ZERO, 0).unwrap().is_empty());
}

#[test]
fn inclusive_radius_returns_all_zero_distance_duplicates() {
    let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::ZERO, Vec3::X, -Vec3::X]).unwrap();

    let exact = cloud.within_radius(Vec3::ZERO, 0.0).unwrap();
    assert_eq!(
        exact.iter().map(|sample| sample.index).collect::<Vec<_>>(),
        [0, 1]
    );
    let unit = cloud.within_radius(Vec3::ZERO, 1.0).unwrap();
    assert_eq!(
        unit.iter().map(|sample| sample.index).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        cloud.within_radius(Vec3::ZERO, f64::NAN).unwrap_err(),
        PointCloudError::InvalidRadius
    );
    assert_eq!(
        cloud.within_radius(Vec3::ZERO, -1.0).unwrap_err(),
        PointCloudError::InvalidRadius
    );
}

#[test]
fn accelerated_queries_match_a_total_order_brute_force_reference() {
    let points = (0..701)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.173).sin() * 7.0,
                (value * 0.317).cos() * 3.0,
                (value * 0.113).sin() * 5.0,
            )
        })
        .chain([Vec3::ZERO, Vec3::ZERO])
        .collect::<Vec<_>>();
    let cloud = PointCloud::new(points.clone()).unwrap();

    for query_index in 0..53 {
        let value = query_index as f32;
        let query = Vec3::new(
            (value * 0.419).sin() * 9.0,
            (value * 0.227).cos() * 4.0,
            (value * 0.337).sin() * 6.0,
        );
        let expected = brute_knn(&points, query, 19);
        let actual = cloud.knn(query, 19).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.0);
            assert_eq!(actual.distance_squared, expected.1);
        }

        let radius = 2.3;
        let expected = brute_radius(&points, query, radius);
        let actual = cloud.within_radius(query, radius).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.0);
            assert_eq!(actual.distance_squared, expected.1);
        }
    }
}

#[test]
fn finite_extreme_coordinates_use_non_overflowing_f64_query_distances() {
    let magnitude = f32::MAX * 0.25;
    let cloud = PointCloud::new(vec![
        Vec3::new(-magnitude, 0.0, 0.0),
        Vec3::new(magnitude, 0.0, 0.0),
    ])
    .unwrap();
    let neighbor = cloud
        .nearest(Vec3::new(-magnitude, magnitude, 0.0))
        .unwrap();
    assert_eq!(neighbor.index, 0);
    assert!(neighbor.distance_squared.is_finite());
    assert!(neighbor.distance().is_finite());
}

#[test]
fn batched_queries_are_identical_to_scalar_and_report_first_invalid_index() {
    let points = (0..1_024)
        .map(|index| {
            let value = index as f32;
            Vec3::new(value.sin(), (value * 0.37).cos(), (value * 0.11).sin())
        })
        .collect::<Vec<_>>();
    let cloud = PointCloud::new(points).unwrap();
    let queries = (0..600)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.19).cos() * 1.4,
                (value * 0.23).sin() * 1.4,
                (value * 0.29).cos() * 1.4,
            )
        })
        .collect::<Vec<_>>();

    let expected = queries
        .iter()
        .map(|&query| cloud.knn(query, 7).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(cloud.knn_batch(&queries, 7).unwrap(), expected);
    let nearest = queries
        .iter()
        .map(|&query| cloud.nearest(query).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(cloud.nearest_batch(&queries).unwrap(), nearest);
    let projections = queries
        .iter()
        .map(|&query| cloud.nearest_projection(query).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        cloud.nearest_projection_batch(&queries).unwrap(),
        projections
    );
    let expected = queries
        .iter()
        .map(|&query| cloud.within_radius(query, 0.2).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(cloud.within_radius_batch(&queries, 0.2).unwrap(), expected);

    let mut invalid = queries;
    invalid[17].x = f32::INFINITY;
    invalid[403].z = f32::NAN;
    assert_eq!(
        cloud.knn_batch(&invalid, 4).unwrap_err(),
        PointCloudError::NonFiniteBatchQuery { index: 17 }
    );
    assert_eq!(
        cloud.nearest_batch(&invalid).unwrap_err(),
        PointCloudError::NonFiniteBatchQuery { index: 17 }
    );
    assert_eq!(
        cloud.nearest_projection_batch(&invalid).unwrap_err(),
        PointCloudError::NonFiniteBatchQuery { index: 17 }
    );
    assert_eq!(
        cloud.nearest(Vec3::splat(f32::NAN)).unwrap_err(),
        PointCloudError::NonFiniteQuery
    );
}

#[test]
fn compact_projection_parallel_partitions_cover_non_multiple_batch_lengths() {
    let points = (0..5_003)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.017).sin(),
                (value * 0.031).cos(),
                (value * 0.047).sin(),
            )
        })
        .collect::<Vec<_>>();
    let cloud = PointCloud::new(points).unwrap();
    let queries = (0..777)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.071).cos() * 1.25,
                (value * 0.053).sin() * 1.25,
                (value * 0.037).cos() * 1.25,
            )
        })
        .collect::<Vec<_>>();
    let expected = queries
        .iter()
        .map(|&query| cloud.nearest_projection(query).unwrap())
        .collect::<Vec<_>>();

    assert_eq!(cloud.nearest_projection_batch(&queries).unwrap(), expected);

    let mut invalid = queries;
    invalid[611].y = f32::NAN;
    invalid[29].x = f32::INFINITY;
    assert_eq!(
        cloud.nearest_projection_batch(&invalid).unwrap_err(),
        PointCloudError::NonFiniteBatchQuery { index: 29 }
    );
}

#[test]
fn planar_pca_normals_are_deterministic_and_explicitly_oriented() {
    let points = (-4..=4)
        .flat_map(|y| (-4..=4).map(move |x| Vec3::new(x as f32 * 0.25, y as f32 * 0.25, 2.0)))
        .collect();
    let cloud = PointCloud::new(points).unwrap();
    let canonical = cloud
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 12,
            orientation: NormalOrientation::Canonical,
        })
        .unwrap();
    assert_eq!(canonical.valid_count, cloud.len());
    assert_eq!(canonical.insufficient_count, 0);
    assert_eq!(canonical.coincident_count, 0);
    assert_eq!(canonical.collinear_count, 0);
    assert_eq!(canonical.ambiguous_count, 0);
    for sample in &canonical.samples {
        assert_eq!(sample.quality, NormalQuality::Valid);
        assert!(sample.normal.distance(Vec3::Z) <= 1.0e-6);
        assert!(sample.eigenvalues[0].abs() <= 1.0e-14);
        assert!(sample.rms_plane_distance <= 1.0e-7);
    }

    let toward_below = cloud
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 12,
            orientation: NormalOrientation::TowardPoint(Vec3::new(0.0, 0.0, -10.0)),
        })
        .unwrap();
    assert!(
        toward_below
            .samples
            .iter()
            .all(|sample| sample.normal.distance(-Vec3::Z) <= 1.0e-6)
    );
    assert_eq!(
        cloud
            .estimate_normals(NormalEstimationOptions {
                neighbor_count: 12,
                orientation: NormalOrientation::AwayFromPoint(Vec3::splat(f32::NAN)),
            })
            .unwrap_err(),
        PointCloudError::InvalidOrientationPoint
    );
}

#[test]
fn curved_surface_normals_follow_the_requested_outward_hemisphere() {
    let golden_angle = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    let points = (0..1_024)
        .map(|index| {
            let z = 1.0 - 2.0 * (index as f32 + 0.5) / 1_024.0;
            let radius = (1.0 - z * z).sqrt();
            let azimuth = index as f32 * golden_angle;
            Vec3::new(radius * azimuth.cos(), radius * azimuth.sin(), z)
        })
        .collect::<Vec<_>>();
    let cloud = PointCloud::new(points).unwrap();
    let report = cloud
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 24,
            orientation: NormalOrientation::AwayFromPoint(Vec3::ZERO),
        })
        .unwrap();

    assert_eq!(report.valid_count, cloud.len());
    let minimum_alignment = report
        .samples
        .iter()
        .zip(cloud.points())
        .map(|(sample, point)| sample.normal.dot(point.normalize()))
        .fold(1.0_f32, f32::min);
    assert!(
        minimum_alignment > 0.99,
        "minimum radial alignment was {minimum_alignment}"
    );
}

#[test]
fn normal_orientation_uses_f64_for_opposite_finite_extremes() {
    let magnitude = f32::MAX;
    let cloud = PointCloud::new(vec![
        Vec3::new(-magnitude, 0.0, -magnitude),
        Vec3::new(-magnitude, 0.0, magnitude),
        Vec3::new(magnitude, 0.0, -magnitude),
        Vec3::new(magnitude, 0.0, magnitude),
        Vec3::ZERO,
    ])
    .unwrap();
    let report = cloud
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 4,
            orientation: NormalOrientation::TowardPoint(Vec3::new(magnitude, -1.0, -magnitude)),
        })
        .unwrap();

    assert_eq!(report.valid_count, cloud.len());
    assert!(
        report
            .samples
            .iter()
            .all(|sample| sample.normal.distance(-Vec3::Y) <= 1.0e-6)
    );
}

#[test]
fn degenerate_normal_support_is_reported_without_nan() {
    let insufficient = PointCloud::new(vec![Vec3::ZERO, Vec3::X]).unwrap();
    let report = insufficient
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 32,
            ..NormalEstimationOptions::default()
        })
        .unwrap();
    assert_eq!(report.effective_neighbors, 1);
    assert_eq!(report.insufficient_count, 2);

    let coincident = PointCloud::new(vec![Vec3::ONE; 5]).unwrap();
    let report = coincident
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 4,
            ..NormalEstimationOptions::default()
        })
        .unwrap();
    assert_eq!(report.coincident_count, 5);

    let collinear =
        PointCloud::new((0..9).map(|x| Vec3::new(x as f32, 0.0, 0.0)).collect()).unwrap();
    let report = collinear
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 6,
            ..NormalEstimationOptions::default()
        })
        .unwrap();
    assert_eq!(report.collinear_count, 9);
    for sample in report.samples {
        assert_eq!(sample.normal, Vec3::ZERO);
        assert!(sample.eigenvalues.iter().all(|value| value.is_finite()));
        assert!(sample.rms_plane_distance.is_finite());
    }
}

#[test]
fn repeated_pca_eigenvalues_are_reported_as_ambiguous() {
    let cloud = PointCloud::new(vec![
        Vec3::ZERO,
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
    ])
    .unwrap();
    let report = cloud
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 6,
            ..NormalEstimationOptions::default()
        })
        .unwrap();

    assert_eq!(report.valid_count, 0);
    assert_eq!(report.ambiguous_count, cloud.len());
    for sample in report.samples {
        assert_eq!(sample.quality, NormalQuality::AmbiguousNeighborhood);
        assert_eq!(sample.normal, Vec3::ZERO);
        assert_relative_eq!(
            sample.eigenvalues[0],
            sample.eigenvalues[1],
            epsilon = 1.0e-15
        );
    }

    let almost_repeated = PointCloud::new(vec![
        Vec3::ZERO,
        Vec3::X,
        -Vec3::X,
        Vec3::Y * 1.000_000_4,
        -Vec3::Y * 1.000_000_4,
        Vec3::Z * 2.0,
        -Vec3::Z * 2.0,
    ])
    .unwrap();
    let report = almost_repeated
        .estimate_normals(NormalEstimationOptions {
            neighbor_count: 6,
            ..NormalEstimationOptions::default()
        })
        .unwrap();
    assert_eq!(report.valid_count, 0);
    assert_eq!(report.ambiguous_count, almost_repeated.len());
}

#[test]
fn point_to_mesh_distance_preserves_open_non_manifold_triangle_soup_semantics() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 2], [0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let topology = mesh.topology_report();
    assert!(topology.boundary_edges > 0);
    assert!(topology.non_manifold_edges > 0);
    let query = MeshQuery::new(&mesh);
    let cloud = PointCloud::new(vec![
        Vec3::new(0.25, 0.25, 0.0),
        Vec3::new(0.25, 0.25, 2.0),
        Vec3::new(3.0, 0.0, 0.0),
    ])
    .unwrap();

    let report = cloud.distances_to_mesh(&query);
    assert_eq!(
        report,
        cloud.distances_to_mesh_instance(query.instance(Mat4::IDENTITY).unwrap())
    );
    assert_eq!(report.samples.len(), 3);
    assert_eq!(report.on_surface_count, 1);
    assert_eq!(report.minimum, 0.0);
    assert_relative_eq!(report.samples[1].distance(), 2.0, epsilon = 1.0e-6);
    assert_relative_eq!(report.samples[2].distance(), 1.0, epsilon = 1.0e-6);
    assert_relative_eq!(report.maximum, 2.0, epsilon = 1.0e-6);
    assert_relative_eq!(report.mean, 1.0, epsilon = 1.0e-6);
    assert_relative_eq!(
        report.root_mean_square,
        (5.0_f64 / 3.0).sqrt(),
        epsilon = 1.0e-6
    );
}

#[test]
fn point_to_mesh_distance_falls_back_to_true_f64_projection_on_overflow() {
    let magnitude = f32::MAX;
    let mesh = Mesh::new(
        vec![
            [-magnitude, 0.0, 0.0],
            [-magnitude, 1.0, 0.0],
            [-magnitude, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let query = MeshQuery::new(&mesh);
    let cloud = PointCloud::new(vec![Vec3::new(magnitude, 0.25, 0.25)]).unwrap();

    let report = cloud.distances_to_mesh(&query);
    assert_eq!(
        report,
        cloud.distances_to_mesh_instance(query.instance(Mat4::IDENTITY).unwrap())
    );
    let sample = report.samples[0];
    assert_eq!(sample.closest.triangle, 1);
    assert!(sample.closest.distance_squared.is_infinite());
    assert!(sample.distance_squared.is_finite());
    assert_relative_eq!(
        sample.distance(),
        f64::from(magnitude),
        max_relative = 1.0e-15
    );
    assert!(report.minimum.is_finite());
    assert!(report.maximum.is_finite());
    assert!(report.mean.is_finite());
    assert!(report.root_mean_square.is_finite());
}

#[test]
fn f64_mesh_refinement_cannot_miss_a_better_coarse_tie() {
    let magnitude = 1.0e10_f32;
    let offset = 10_000.0_f32;
    let mesh = Mesh::new(
        vec![
            [magnitude, offset, 0.0],
            [magnitude, offset + 1_000.0, 0.0],
            [magnitude, offset, 1_000.0],
            [magnitude, 0.0, 0.0],
            [magnitude, 1_000.0, 0.0],
            [magnitude, 0.0, 1_000.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let query = MeshQuery::new(&mesh);
    assert_eq!(query.closest_point(Vec3::ZERO).triangle, 0);
    let cloud = PointCloud::new(vec![Vec3::ZERO]).unwrap();

    let direct = cloud.distances_to_mesh(&query);
    let instanced = cloud.distances_to_mesh_instance(query.instance(Mat4::IDENTITY).unwrap());
    assert_eq!(direct, instanced);
    assert_eq!(direct.samples[0].closest.triangle, 1);
    assert_eq!(
        direct.samples[0].distance_squared,
        f64::from(magnitude).powi(2)
    );
}

#[test]
fn f64_mesh_refinement_preserves_skinny_representable_triangle_interiors() {
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for scale in [2.0_f32.powi(-40), 1.0, 2.0_f32.powi(40)] {
        let height = 1.0e-20_f32 * scale;
        let vertices = [
            Vec3::ZERO,
            Vec3::new(scale, 0.0, 0.0),
            Vec3::new(scale, height, 0.0),
        ];
        let point = Vec3::new(scale * 0.75, height * 0.25, 0.0);
        for permutation in permutations {
            let mesh = Mesh::new(
                vertices.iter().map(|vertex| vertex.to_array()).collect(),
                vec![[
                    permutation[0] as u32,
                    permutation[1] as u32,
                    permutation[2] as u32,
                ]],
            )
            .unwrap();
            let report = PointCloud::new(vec![point])
                .unwrap()
                .distances_to_mesh(&MeshQuery::new(&mesh));
            let sample = report.samples[0];
            assert_eq!(
                sample.distance_squared, 0.0,
                "scale={scale:e} permutation={permutation:?}"
            );
            assert_eq!(sample.closest_position, point.as_dvec3());
            assert!(
                sample.closest.barycentric.min_element() > 0.0,
                "scale={scale:e} permutation={permutation:?} barycentric={:?}",
                sample.closest.barycentric
            );
        }
    }
}

#[test]
fn cached_uniform_instance_matches_a_baked_cloud() {
    let points = (0..257)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.13).sin(),
                (value * 0.29).cos() * 2.0,
                (value * 0.47).sin() * 0.5,
            )
        })
        .collect::<Vec<_>>();
    let cloud = PointCloud::new(points.clone()).unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::new(-1.7, 1.7, 1.7),
        Quat::from_rotation_y(0.37) * Quat::from_rotation_x(-0.21),
        Vec3::new(4.0, -2.0, 0.3),
    );
    let instance = cloud.instance(transform).unwrap();
    let effective_transform = instance.transform();
    let baked = PointCloud::new(
        points
            .iter()
            .map(|&point| effective_transform.transform_point3(point))
            .collect(),
    )
    .unwrap();

    for index in 0..31 {
        let value = index as f32;
        let query = Vec3::new(
            4.0 + (value * 0.31).sin() * 3.0,
            -2.0 + (value * 0.17).cos() * 3.0,
            (value * 0.23).sin() * 2.0,
        );
        let expected = baked.knn(query, 13).unwrap();
        let actual = instance.knn(query, 13).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert!(actual.position.distance(expected.position) <= 2.0e-6);
            assert_relative_eq!(
                actual.distance_squared,
                expected.distance_squared,
                epsilon = 3.0e-5
            );
        }

        let expected = baked.within_radius(query, 0.8).unwrap();
        let actual = instance.within_radius(query, 0.8).unwrap();
        assert_eq!(
            actual.iter().map(|sample| sample.index).collect::<Vec<_>>(),
            expected
                .iter()
                .map(|sample| sample.index)
                .collect::<Vec<_>>()
        );
    }

    let queries = (0..600)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                4.0 + (value * 0.07).sin() * 3.0,
                -2.0 + (value * 0.11).cos() * 2.0,
                (value * 0.17).sin(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        instance.knn_batch(&queries, 9).unwrap(),
        queries
            .iter()
            .map(|&query| instance.knn(query, 9).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        instance.within_radius_batch(&queries, 0.4).unwrap(),
        queries
            .iter()
            .map(|&query| instance.within_radius(query, 0.4).unwrap())
            .collect::<Vec<_>>()
    );
}

#[test]
fn point_and_mesh_instances_share_cached_geometry_without_semantic_drift() {
    let mesh = primitives::cube(2.0).unwrap();
    let mesh_query = MeshQuery::new(&mesh);
    let mesh_transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.4),
        Quat::from_rotation_z(0.2),
        Vec3::new(3.0, 0.5, -1.0),
    );
    let mesh_instance = mesh_query.instance(mesh_transform).unwrap();
    let baked_mesh_query = MeshQuery::new(&mesh.transformed(mesh_transform).unwrap());
    let cloud = PointCloud::new(vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(3.0, 0.5, 2.0),
        Vec3::new(5.0, 0.5, -1.0),
    ])
    .unwrap();

    let actual = cloud.distances_to_mesh_instance(mesh_instance);
    let expected = cloud.distances_to_mesh(&baked_mesh_query);
    assert_eq!(actual.samples.len(), expected.samples.len());
    for (actual, expected) in actual.samples.iter().zip(&expected.samples) {
        assert!(actual.closest.position.distance(expected.closest.position) <= 2.0e-6);
        assert_relative_eq!(actual.distance(), expected.distance(), epsilon = 2.0e-6);
    }

    let point_transform = Mat4::from_translation(Vec3::new(0.3, -0.2, 0.7));
    let point_instance = cloud.instance(point_transform).unwrap();
    let actual = point_instance.distances_to_mesh(&baked_mesh_query);
    let baked_cloud = PointCloud::new(
        cloud
            .points()
            .iter()
            .map(|&point| point_transform.transform_point3(point))
            .collect(),
    )
    .unwrap();
    let expected = baked_cloud.distances_to_mesh(&baked_mesh_query);
    for (actual, expected) in actual.samples.iter().zip(&expected.samples) {
        assert_relative_eq!(actual.distance(), expected.distance(), epsilon = 1.0e-6);
    }
}

#[test]
fn empty_mesh_direct_and_instance_reports_share_explicit_infinite_semantics() {
    let a = primitives::cube(1.0).unwrap();
    let b = primitives::cube(1.0).unwrap();
    let empty = Engine::default()
        .boolean_instances(
            MeshInstance::new(&a),
            MeshInstance::translated(&b, Vec3::splat(5.0)),
            BooleanRequest {
                algorithm: BooleanAlgorithm::Field,
                operation: BooleanOperation::Intersection,
                backend: Backend::Cpu,
                resolution: 24,
                ..BooleanRequest::default()
            },
        )
        .unwrap()
        .mesh;
    assert_eq!(empty.triangle_count(), 0);
    let query = MeshQuery::new(&empty);
    let query_instance = query
        .instance(Mat4::from_translation(Vec3::new(7.0, -3.0, 2.0)))
        .unwrap();
    let cloud = PointCloud::new(vec![Vec3::X, Vec3::new(2.0, 3.0, 4.0)]).unwrap();

    let direct = cloud.distances_to_mesh(&query);
    let instanced = cloud.distances_to_mesh_instance(query_instance);
    assert_eq!(direct, instanced);
    assert!(direct.minimum.is_infinite());
    assert!(direct.maximum.is_infinite());
    assert!(direct.mean.is_infinite());
    assert!(direct.root_mean_square.is_infinite());
    assert!(direct.samples.iter().all(|sample| {
        sample.closest.triangle == u32::MAX
            && sample.closest.position == Vec3::ZERO
            && sample.closest_position == Vec3::ZERO.as_dvec3()
            && sample.distance_squared.is_infinite()
    }));
}

#[test]
fn instance_rejects_nonuniform_singular_and_projective_transforms() {
    let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::X]).unwrap();
    assert_eq!(
        cloud
            .instance(Mat4::from_scale(Vec3::new(1.0, 2.0, 1.0)))
            .unwrap_err(),
        PointCloudError::UnsupportedTransform
    );
    assert_eq!(
        cloud
            .instance(Mat4::from_scale(Vec3::new(0.000_91, 0.001_09, 0.001)))
            .unwrap_err(),
        PointCloudError::UnsupportedTransform
    );
    assert_eq!(
        cloud
            .instance(Mat4::from_scale(Vec3::new(1.000_009, 1.0, 1.0)))
            .unwrap_err(),
        PointCloudError::UnsupportedTransform
    );
    let mut shear = Mat4::IDENTITY;
    shear.y_axis.x = 0.01;
    shear.y_axis.y = (1.0_f32 - shear.y_axis.x * shear.y_axis.x).sqrt();
    assert_eq!(
        cloud.instance(shear).unwrap_err(),
        PointCloudError::UnsupportedTransform
    );
    assert_eq!(
        cloud.instance(Mat4::from_scale(Vec3::ZERO)).unwrap_err(),
        PointCloudError::UnsupportedTransform
    );
    let mut projective = Mat4::IDENTITY;
    projective.x_axis.w = 0.1;
    assert_eq!(
        cloud.instance(projective).unwrap_err(),
        PointCloudError::UnsupportedTransform
    );
}

#[test]
fn standard_quaternion_uniform_power_of_two_similarity_sweep_is_accepted() {
    let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::X]).unwrap();
    let mut state = 0x9e37_79b9_u32;
    let mut maximum_length_ratio = 1.0_f64;
    let mut maximum_normalized_dot = 0.0_f64;
    for index in 0..100_000_u32 {
        let mut random_angle = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f32 * (1.0 / 16_777_216.0);
            (unit * 2.0 - 1.0) * std::f32::consts::PI
        };
        let rotation = Quat::from_rotation_z(random_angle())
            * Quat::from_rotation_y(random_angle())
            * Quat::from_rotation_x(random_angle());
        let magnitude = 2.0_f32.powi((index % 81) as i32 - 40);
        let signed_scale = if index & 1 == 0 {
            magnitude
        } else {
            -magnitude
        };
        let transform = Mat4::from_scale_rotation_translation(
            Vec3::splat(signed_scale),
            rotation,
            Vec3::new(13.0, -7.0, 0.25),
        );
        let axes = [
            transform.x_axis.truncate().as_dvec3(),
            transform.y_axis.truncate().as_dvec3(),
            transform.z_axis.truncate().as_dvec3(),
        ];
        let lengths = [axes[0].length(), axes[1].length(), axes[2].length()];
        let minimum = lengths.into_iter().fold(f64::INFINITY, f64::min);
        let maximum = lengths.into_iter().fold(0.0_f64, f64::max);
        maximum_length_ratio = maximum_length_ratio.max(maximum / minimum);
        for (left, right) in [(0, 1), (0, 2), (1, 2)] {
            maximum_normalized_dot = maximum_normalized_dot
                .max(axes[left].dot(axes[right]).abs() / (lengths[left] * lengths[right]));
        }
        cloud.instance(transform).unwrap_or_else(|error| {
            panic!(
                "standard similarity {index} rejected: {error}; ratio={:.12} dot={:.12e}",
                maximum / minimum,
                maximum_normalized_dot
            )
        });
    }
    assert!(maximum_length_ratio <= 1.000_000_596_1);
    assert!(maximum_normalized_dot <= 6.383_1e-7);
}

#[test]
fn instance_preserves_local_detail_across_a_large_common_translation() {
    let cloud = PointCloud::new(vec![Vec3::new(2.0, 0.0, 0.0), Vec3::X]).unwrap();
    let translation = Vec3::splat(33_554_432.0);
    let instance = cloud.instance(Mat4::from_translation(translation)).unwrap();

    let nearest = instance.nearest(translation).unwrap();
    assert_eq!(nearest.index, 1);
    assert_eq!(
        nearest.position,
        translation.as_dvec3() + Vec3::X.as_dvec3()
    );
    assert_eq!(nearest.distance_squared, 1.0);
    assert_eq!(instance.knn(translation, 2).unwrap()[1].index, 0);
    assert_eq!(
        instance
            .within_radius(translation, 1.0)
            .unwrap()
            .iter()
            .map(|neighbor| neighbor.index)
            .collect::<Vec<_>>(),
        [1]
    );
    assert_eq!(
        instance.knn_batch(&[translation; 300], 2).unwrap(),
        vec![instance.knn(translation, 2).unwrap(); 300]
    );

    let translated_x = cloud
        .instance(Mat4::from_translation(Vec3::new(translation.x, 0.0, 0.0)))
        .unwrap();
    let mesh = Mesh::new(
        vec![
            [translation.x, 0.0, 0.0],
            [translation.x, 8.0, 0.0],
            [translation.x, 0.0, 8.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let mesh_query = MeshQuery::new(&mesh);
    let mesh_distance = translated_x.distances_to_mesh(&mesh_query).samples[1];
    assert_eq!(
        mesh_distance.point,
        Vec3::new(translation.x, 0.0, 0.0).as_dvec3() + Vec3::X.as_dvec3()
    );
    assert_eq!(
        mesh_distance.closest_position,
        Vec3::new(translation.x, 0.0, 0.0).as_dvec3()
    );
    assert_eq!(mesh_distance.distance_squared, 1.0);
}

#[test]
fn exact_rigid_transform_at_f32_max_translation_remains_queryable() {
    let cloud = PointCloud::new(vec![Vec3::ZERO, Vec3::X]).unwrap();
    let translation = Vec3::splat(f32::MAX);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::ONE,
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_4),
        translation,
    );
    let instance = cloud.instance(transform).unwrap();

    let nearest = instance.nearest(translation).unwrap();
    assert_eq!(nearest.index, 0);
    assert_eq!(nearest.position, translation.as_dvec3());
    assert_eq!(nearest.distance_squared, 0.0);
}

#[test]
fn instance_accepts_well_conditioned_tiny_uniform_scale_and_matches_error_order() {
    let cloud = PointCloud::new(vec![Vec3::X, Vec3::Y]).unwrap();
    let scale = 1.0e-5;
    let instance = cloud
        .instance(Mat4::from_scale(Vec3::splat(scale)))
        .unwrap();
    assert_relative_eq!(
        instance.uniform_scale(),
        f64::from(scale),
        max_relative = 1.0e-12
    );
    assert_eq!(
        instance.nearest(Vec3::new(0.0, scale, 0.0)).unwrap().index,
        1
    );
    assert_eq!(
        instance
            .within_radius(Vec3::splat(f32::NAN), -1.0)
            .unwrap_err(),
        PointCloudError::NonFiniteQuery
    );
    assert_eq!(
        instance
            .within_radius(Vec3::splat(f32::MAX), -1.0)
            .unwrap_err(),
        PointCloudError::InvalidRadius
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual correctness-profile 12-pair order-balanced cached k-d tree A/B distribution"]
fn benchmark_knn_against_parallel_brute_force() {
    use rayon::prelude::*;
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let points = (0..32_768)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.0173).sin() * 11.0,
                (value * 0.0317).cos() * 7.0,
                (value * 0.0113).sin() * 5.0,
            )
        })
        .collect::<Vec<_>>();
    let queries = (0..2_048)
        .map(|index| {
            let value = index as f32;
            Vec3::new(
                (value * 0.0419).sin() * 13.0,
                (value * 0.0227).cos() * 9.0,
                (value * 0.0337).sin() * 7.0,
            )
        })
        .collect::<Vec<_>>();
    let cloud = PointCloud::new(points.clone()).unwrap();

    let expected = brute_knn_batch(&points, &queries, 8);
    let actual = cloud.knn_batch(&queries, 8).unwrap();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        let actual = actual
            .iter()
            .map(|sample| (sample.index, sample.distance_squared))
            .collect::<Vec<_>>();
        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    // An even number of pairs gives each implementation the first slot an
    // equal number of times, balancing cache, scheduler, and thermal order.
    let mut control = Vec::with_capacity(12);
    let mut candidate = Vec::with_capacity(12);
    for iteration in 0..12 {
        if iteration & 1 == 0 {
            control.push(measure(|| {
                black_box(brute_knn_batch(&points, &queries, 8));
            }));
            candidate.push(measure(|| {
                black_box(cloud.knn_batch(&queries, 8).unwrap());
            }));
        } else {
            candidate.push(measure(|| {
                black_box(cloud.knn_batch(&queries, 8).unwrap());
            }));
            control.push(measure(|| {
                black_box(brute_knn_batch(&points, &queries, 8));
            }));
        }
    }
    let control = distribution(control);
    let candidate = distribution(candidate);
    eprintln!(
        "cached point-cloud kNN A/B: points={} queries={} k=8 order-balanced pairs=12\n  parallel brute median/max/MAD={:.3}/{:.3}/{:.3} ms\n  k-d tree median/max/MAD={:.3}/{:.3}/{:.3} ms\n  median speedup={:.2}x",
        points.len(),
        queries.len(),
        milliseconds(control.median),
        milliseconds(control.maximum),
        milliseconds(control.mad),
        milliseconds(candidate.median),
        milliseconds(candidate.maximum),
        milliseconds(candidate.mad),
        control.median.as_secs_f64() / candidate.median.as_secs_f64(),
    );
    assert!(candidate.median < control.median);

    fn brute_knn_batch(points: &[Vec3], queries: &[Vec3], k: usize) -> Vec<Vec<(u32, f64)>> {
        queries
            .par_iter()
            .map(|&query| brute_knn(points, query, k))
            .collect()
    }

    fn measure(mut operation: impl FnMut()) -> Duration {
        let started = Instant::now();
        operation();
        started.elapsed()
    }

    #[derive(Clone, Copy)]
    struct Distribution {
        median: Duration,
        maximum: Duration,
        mad: Duration,
    }

    fn distribution(mut samples: Vec<Duration>) -> Distribution {
        samples.sort_unstable();
        let median = samples[samples.len() / 2];
        let mut deviations = samples
            .iter()
            .map(|sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        Distribution {
            median,
            maximum: *samples.last().expect("non-empty benchmark distribution"),
            mad: deviations[deviations.len() / 2],
        }
    }

    fn milliseconds(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }
}

#[test]
fn brute_force_reference_does_not_retain_full_candidate_capacity() {
    let points = (0..1_024)
        .map(|index| Vec3::new(index as f32, 0.0, 0.0))
        .collect::<Vec<_>>();
    let retained = brute_knn(&points, Vec3::ZERO, 8);
    assert_eq!(retained.len(), 8);
    assert!(
        retained.capacity() <= 16,
        "capacity={}",
        retained.capacity()
    );
}

fn brute_knn(points: &[Vec3], query: Vec3, k: usize) -> Vec<(u32, f64)> {
    let mut result = points
        .iter()
        .enumerate()
        .map(|(index, &point)| (index as u32, distance_squared_f64(query, point)))
        .collect::<Vec<_>>();
    result.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let retained = k.min(result.len());
    // Copying the retained prefix drops the full scratch allocation before the
    // batch result is stored; `truncate` and `IntoIter::take().collect()` both
    // preserve/reuse that allocation and kept ~1 GiB in the control.
    result[..retained].to_vec()
}

fn brute_radius(points: &[Vec3], query: Vec3, radius: f64) -> Vec<(u32, f64)> {
    let radius_squared = radius * radius;
    let mut result = points
        .iter()
        .enumerate()
        .filter_map(|(index, &point)| {
            let distance_squared = distance_squared_f64(query, point);
            (distance_squared <= radius_squared).then_some((index as u32, distance_squared))
        })
        .collect::<Vec<_>>();
    result.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    result
}

fn distance_squared_f64(a: Vec3, b: Vec3) -> f64 {
    (a.as_dvec3() - b.as_dvec3()).length_squared()
}
