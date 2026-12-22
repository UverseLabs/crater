use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::registration::{
    IcpCorrespondenceStatus, ObbCoarseAlignmentOptions, PointCloudDistanceStatus,
    PointToPlaneIcpOptions, PointToPlaneNormalPolicy, PreparedRegistrationPointCloud,
    PreparedRegistrationSurface, RegistrationError, RegistrationModeResourceLimits,
    RigidIcpOptions, RobustKernel, SoftKnnIcpOptions, TrimmedChamferOptions,
    align_point_clouds_obb_coarse, register_points_point_to_plane_prepared,
    register_points_soft_knn, register_points_soft_knn_prepared,
    register_points_to_prepared_surface, trimmed_point_cloud_chamfer,
    trimmed_point_cloud_chamfer_prepared,
};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};

fn asymmetric_points() -> Vec<Vec3> {
    vec![
        Vec3::new(-1.2, -0.4, 0.1),
        Vec3::new(0.9, -0.8, -0.2),
        Vec3::new(1.5, 0.4, 0.7),
        Vec3::new(-0.3, 1.4, -0.9),
        Vec3::new(0.1, -0.2, 1.8),
        Vec3::new(-1.0, 0.8, 1.1),
        Vec3::new(0.7, 1.2, -1.4),
        Vec3::new(1.8, -0.1, -1.0),
        Vec3::new(-1.7, 0.2, -0.5),
    ]
}

fn transformed(points: &[Vec3], transform: Mat4) -> Vec<Vec3> {
    points
        .iter()
        .map(|&point| transform.transform_point3(point))
        .collect()
}

fn asymmetric_normal_mesh(mesh: &Mesh) -> Mesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|&point| {
            let point = Vec3::from(point);
            Vec3::new(point.x * 1.4, point.y * 0.75, point.z * 1.1).to_array()
        })
        .collect::<Vec<_>>();
    let normals = vertices
        .iter()
        .map(|&point| {
            let point = Vec3::from(point);
            Vec3::new(
                point.x / (1.4 * 1.4),
                point.y / (0.75 * 0.75),
                point.z / (1.1 * 1.1),
            )
            .normalize()
            .to_array()
        })
        .collect();
    Mesh::new_with_attributes(
        vertices,
        mesh.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap()
}

fn rms_mapping(source: &[Vec3], target: &[Vec3], transform: Mat4) -> f64 {
    (source
        .iter()
        .zip(target)
        .map(|(&source, &target)| {
            f64::from(transform.transform_point3(source).distance_squared(target))
        })
        .sum::<f64>()
        / source.len() as f64)
        .sqrt()
}

#[test]
fn trimmed_chamfer_matches_a_brute_force_reference_and_audits_trimming() {
    let source = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(100.0, 0.0, 0.0),
    ];
    let target = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(2.5, 0.0, 0.0),
    ];
    let options = TrimmedChamferOptions {
        trim_fraction: 0.75,
        capture_provenance: true,
        ..TrimmedChamferOptions::default()
    };
    let first = trimmed_point_cloud_chamfer(&source, &target, options).unwrap();
    let second = trimmed_point_cloud_chamfer(&source, &target, options).unwrap();
    assert_eq!(first, second);

    // Source distances are 0, 0, 0.5, 97.5; retaining three yields 1/12.
    assert!((first.source_to_target.mean_squared_distance - 1.0 / 12.0).abs() < 1.0e-14);
    assert_eq!(first.source_to_target.rejected_by_trimming, 1);
    assert_eq!(
        first
            .source_to_target
            .correspondences
            .iter()
            .filter(|entry| entry.status == PointCloudDistanceStatus::RejectedByTrimming)
            .count(),
        1
    );
    // Target distances are 0, 0, 0.5 and the ceil(3*.75) rule retains all.
    assert!((first.target_to_source.mean_squared_distance - 1.0 / 12.0).abs() < 1.0e-14);
    assert!((first.symmetric_mean_squared_distance - 1.0 / 12.0).abs() < 1.0e-14);

    let dense_source_mesh = primitives::deformed_sphere(1.0, 40, 24).unwrap();
    let dense_target_mesh = primitives::deformed_sphere(1.02, 40, 24).unwrap();
    let dense_source = dense_source_mesh
        .vertices()
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let dense_target = dense_target_mesh
        .vertices()
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let parallel = trimmed_point_cloud_chamfer(
        &dense_source,
        &dense_target,
        TrimmedChamferOptions {
            trim_fraction: 0.9,
            ..TrimmedChamferOptions::default()
        },
    )
    .unwrap();
    let serial = trimmed_point_cloud_chamfer(
        &dense_source,
        &dense_target,
        TrimmedChamferOptions {
            trim_fraction: 0.9,
            parallel_correspondence_search: false,
            ..TrimmedChamferOptions::default()
        },
    )
    .unwrap();
    assert_eq!(parallel, serial);
}

#[test]
fn soft_gaussian_knn_recovers_a_known_rigid_pose_with_trimmed_outliers() {
    let target = asymmetric_points();
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_z(0.06) * Quat::from_rotation_y(-0.04),
        Vec3::new(0.08, -0.05, 0.04),
    );
    let inverse = expected.inverse();
    let mut source = transformed(&target, inverse);
    source.push(Vec3::new(50.0, -60.0, 70.0));
    let options = SoftKnnIcpOptions {
        rigid: RigidIcpOptions {
            maximum_iterations: 40,
            maximum_samples: None,
            trim_fraction: target.len() as f32 / source.len() as f32,
            robust_kernel: RobustKernel::Huber { delta: 0.25 },
            translation_tolerance: 1.0e-7,
            rotation_tolerance_radians: 1.0e-7,
            root_mean_square_tolerance: 1.0e-7,
            ..RigidIcpOptions::default()
        },
        neighbors: 3,
        gaussian_sigma: 0.01,
        ..SoftKnnIcpOptions::default()
    };
    let cold = register_points_soft_knn(&source, &target, options).unwrap();
    let prepared_target = PreparedRegistrationPointCloud::new(&target).unwrap();
    let warm = register_points_soft_knn_prepared(&source, &prepared_target, options).unwrap();
    assert_eq!(cold, warm);
    assert!(rms_mapping(&source[..target.len()], &target, cold.transform) < 2.0e-5);
    assert_eq!(cold.report.final_correspondences.len(), source.len());
    assert_eq!(
        cold.report.final_correspondences.last().unwrap().status,
        IcpCorrespondenceStatus::RejectedByTrimming
    );
    for correspondence in &cold.report.final_correspondences[..target.len()] {
        let sum = correspondence
            .neighbors
            .iter()
            .map(|neighbor| neighbor.normalized_gaussian_weight)
            .sum::<f64>();
        assert!((sum - 1.0).abs() < 1.0e-12);
        assert!(correspondence.neighbors.windows(2).all(|pair| {
            pair[0].distance < pair[1].distance
                || (pair[0].distance == pair[1].distance
                    && pair[0].target_index < pair[1].target_index)
        }));
    }
}

#[test]
fn point_to_plane_uses_prepared_vertex_normals_and_improves_the_pose() {
    let target = asymmetric_normal_mesh(&primitives::deformed_sphere(1.0, 40, 24).unwrap());
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_x(0.025) * Quat::from_rotation_z(-0.018),
        Vec3::new(0.025, -0.018, 0.02),
    );
    let source = target
        .vertices()
        .iter()
        .map(|&point| expected.inverse().transform_point3(Vec3::from(point)))
        .collect::<Vec<_>>();
    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    let initial_error = rms_mapping(&source, &source, expected);
    let rigid_options = RigidIcpOptions {
        maximum_iterations: 30,
        maximum_samples: None,
        trim_fraction: 1.0,
        robust_kernel: RobustKernel::None,
        translation_tolerance: 1.0e-7,
        rotation_tolerance_radians: 1.0e-7,
        root_mean_square_tolerance: 1.0e-7,
        ..RigidIcpOptions::default()
    };
    let result = register_points_point_to_plane_prepared(
        &source,
        &prepared,
        PointToPlaneIcpOptions {
            rigid: rigid_options,
            normal_policy: PointToPlaneNormalPolicy::RequireVertexNormals,
            maximum_rotation_step_radians: 0.2,
            ..PointToPlaneIcpOptions::default()
        },
    )
    .unwrap();
    let repeated = register_points_point_to_plane_prepared(
        &source,
        &prepared,
        PointToPlaneIcpOptions {
            rigid: rigid_options,
            normal_policy: PointToPlaneNormalPolicy::RequireVertexNormals,
            maximum_rotation_step_radians: 0.2,
            ..PointToPlaneIcpOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result, repeated);
    let serial = register_points_point_to_plane_prepared(
        &source,
        &prepared,
        PointToPlaneIcpOptions {
            rigid: rigid_options,
            normal_policy: PointToPlaneNormalPolicy::RequireVertexNormals,
            maximum_rotation_step_radians: 0.2,
            parallel_correspondence_search: false,
            ..PointToPlaneIcpOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result, serial);
    let point_to_point =
        register_points_to_prepared_surface(&source, &prepared, rigid_options).unwrap();
    let target_points = target
        .vertices()
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let final_error = rms_mapping(&source, &target_points, result.transform);
    let point_to_point_error = rms_mapping(&source, &target_points, point_to_point.transform);
    assert!(final_error < 2.0e-4, "final error {final_error}");
    assert!(final_error < initial_error);
    assert!(result.final_root_mean_square_plane_error < 2.0e-5);
    assert!(final_error < point_to_point_error);
    assert!(result.iterations.len() < point_to_point.report.iterations.len());
    assert_eq!(result.final_correspondences.len(), source.len());
    assert!(
        result
            .final_correspondences
            .iter()
            .all(|entry| entry.target_normal.is_normalized())
    );
    eprintln!(
        "point-to-plane iterations={} point-to-point iterations={}",
        result.iterations.len(),
        point_to_point.report.iterations.len()
    );
}

/// The point-to-plane problem of
/// `point_to_plane_uses_prepared_vertex_normals_and_improves_the_pose`, with
/// every coordinate and every length option scaled by `scale`.
fn scaled_point_to_plane(
    scale: f64,
) -> Result<crater::registration::PointToPlaneIcpResult, RegistrationError> {
    let unit = asymmetric_normal_mesh(&primitives::deformed_sphere(1.0, 40, 24).unwrap());
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_x(0.025) * Quat::from_rotation_z(-0.018),
        Vec3::new(0.025, -0.018, 0.02),
    );
    let place = |point: Vec3| (point.as_dvec3() * scale).as_vec3();
    let target = Mesh::new_with_attributes(
        unit.vertices()
            .iter()
            .map(|&point| place(Vec3::from(point)).to_array())
            .collect(),
        unit.triangles().to_vec(),
        unit.attributes().clone(),
        None,
    )
    .unwrap();
    let source = unit
        .vertices()
        .iter()
        .map(|&point| place(expected.inverse().transform_point3(Vec3::from(point))))
        .collect::<Vec<_>>();
    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    register_points_point_to_plane_prepared(
        &source,
        &prepared,
        PointToPlaneIcpOptions {
            rigid: RigidIcpOptions {
                maximum_iterations: 30,
                maximum_samples: None,
                trim_fraction: 1.0,
                robust_kernel: RobustKernel::None,
                translation_tolerance: 1.0e-7 * scale,
                rotation_tolerance_radians: 1.0e-7,
                root_mean_square_tolerance: 1.0e-7 * scale,
                ..RigidIcpOptions::default()
            },
            normal_policy: PointToPlaneNormalPolicy::RequireVertexNormals,
            maximum_rotation_step_radians: 0.2,
            ..PointToPlaneIcpOptions::default()
        },
    )
}

/// Scale audit (wave 15): the normal equations divide the rotation columns
/// (p × n, a length) by a power-of-two length unit taken from the target,
/// so the rank test and the damping see the same numbers at every scale.
/// Before, 2^-20 failed as rank deficient and 2^20 converged slowly to a
/// different pose. This target's largest |coordinate| is in [1, 2), so
/// outside [2^-8, 2^8) the unit is exactly the scale and the scaled solve is
/// the unit solve on the same numbers: bit-identical after unscaling.
#[test]
fn point_to_plane_is_exact_under_power_of_two_scaling() {
    let unit = scaled_point_to_plane(1.0).unwrap();
    for exponent in [-40, -20, -12, -9, 8, 12, 20, 40] {
        let scale = 2.0_f64.powi(exponent);
        let scaled = scaled_point_to_plane(scale)
            .unwrap_or_else(|error| panic!("2^{exponent}: {error}"));
        assert_eq!(scaled.termination, unit.termination, "2^{exponent}");
        assert_eq!(scaled.iterations.len(), unit.iterations.len(), "2^{exponent}");
        for column in 0..3 {
            assert_eq!(
                scaled.transform.col(column).to_array().map(f32::to_bits),
                unit.transform.col(column).to_array().map(f32::to_bits),
                "2^{exponent} rotation column {column}"
            );
        }
        assert_eq!(
            scaled.transform.w_axis.to_array().map(f32::to_bits),
            (unit.transform.w_axis.truncate() * scale as f32)
                .extend(1.0)
                .to_array()
                .map(f32::to_bits),
            "2^{exponent} translation"
        );
        assert_eq!(
            scaled.final_root_mean_square_plane_error.to_bits(),
            (unit.final_root_mean_square_plane_error * scale).to_bits(),
            "2^{exponent} plane rms"
        );
    }
}

/// Decimal scales round the inputs, so the result is close rather than
/// bit-identical; before the fix, 1e-6 failed as rank deficient and 1e6
/// stopped at the iteration limit away from the pose.
#[test]
fn point_to_plane_converges_at_decimal_scales() {
    let unit = scaled_point_to_plane(1.0).unwrap();
    for scale in [1.0e-6, 1.0e-3, 1.0e3, 1.0e6] {
        let scaled = scaled_point_to_plane(scale)
            .unwrap_or_else(|error| panic!("{scale:e}: {error}"));
        assert_eq!(scaled.termination, unit.termination, "{scale:e}");
        let angle = Quat::from_mat4(&scaled.transform)
            .normalize()
            .angle_between(Quat::from_mat4(&unit.transform).normalize());
        let offset = (scaled.transform.w_axis.truncate().as_dvec3() / scale
            - unit.transform.w_axis.truncate().as_dvec3())
        .length();
        assert!(angle < 1.0e-5, "{scale:e}: angle {angle:e}");
        assert!(offset < 1.0e-5, "{scale:e}: offset {offset:e}");
        assert!(
            scaled.final_root_mean_square_plane_error / scale < 2.0e-5,
            "{scale:e}: plane rms {:e}",
            scaled.final_root_mean_square_plane_error / scale
        );
    }
}

#[test]
fn obb_alignment_scores_all_proper_symmetries_and_recovers_similarity() {
    let source = asymmetric_points();
    let expected = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.7),
        Quat::from_rotation_z(-0.63) * Quat::from_rotation_y(0.37) * Quat::from_rotation_x(0.21),
        Vec3::new(2.4, -1.3, 0.8),
    );
    let target = transformed(&source, expected);
    let result = align_point_clouds_obb_coarse(
        &source,
        &target,
        ObbCoarseAlignmentOptions {
            estimate_uniform_scale: true,
            trim_fraction: 1.0,
            maximum_samples_per_direction: None,
            ..ObbCoarseAlignmentOptions::default()
        },
    )
    .unwrap();
    let repeated = align_point_clouds_obb_coarse(
        &source,
        &target,
        ObbCoarseAlignmentOptions {
            estimate_uniform_scale: true,
            trim_fraction: 1.0,
            maximum_samples_per_direction: None,
            ..ObbCoarseAlignmentOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result, repeated);
    assert_eq!(result.candidates.len(), 24);
    assert!((result.uniform_scale - 1.7).abs() < 2.0e-6);
    assert!(rms_mapping(&source, &target, result.transform) < 5.0e-5);
    for candidate in &result.candidates {
        let determinant = candidate.transform.x_axis.truncate().dot(
            candidate
                .transform
                .y_axis
                .truncate()
                .cross(candidate.transform.z_axis.truncate()),
        );
        assert!(determinant > 0.0);
        assert!(candidate.uniform_scale > 0.0);
    }
}

#[test]
fn modes_reject_nonfinite_extreme_and_resource_invalid_inputs() {
    let limits = RegistrationModeResourceLimits {
        maximum_target_points: 2,
        ..RegistrationModeResourceLimits::default()
    };
    assert!(matches!(
        PreparedRegistrationPointCloud::new_with_limits(&asymmetric_points(), limits),
        Err(RegistrationError::ResourceLimitExceeded {
            resource: "target points",
            ..
        })
    ));
    let mut nonfinite = asymmetric_points();
    nonfinite[2].x = f32::NAN;
    assert!(matches!(
        trimmed_point_cloud_chamfer(
            &asymmetric_points(),
            &nonfinite,
            TrimmedChamferOptions::default()
        ),
        Err(RegistrationError::NonFinitePoint { .. })
    ));
    assert!(matches!(
        align_point_clouds_obb_coarse(
            &asymmetric_points(),
            &asymmetric_points(),
            ObbCoarseAlignmentOptions {
                minimum_scale: 0.0,
                ..ObbCoarseAlignmentOptions::default()
            }
        ),
        Err(RegistrationError::InvalidOptions(_))
    ));
    assert!(matches!(
        register_points_soft_knn(
            &asymmetric_points(),
            &asymmetric_points(),
            SoftKnnIcpOptions {
                gaussian_sigma: f64::MIN_POSITIVE,
                ..SoftKnnIcpOptions::default()
            }
        ),
        Err(RegistrationError::InvalidOptions(_))
    ));

    let target_without_normals = primitives::deformed_sphere(1.0, 16, 10).unwrap();
    let source = target_without_normals
        .vertices()
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let prepared = PreparedRegistrationSurface::new(&target_without_normals).unwrap();
    assert!(matches!(
        register_points_point_to_plane_prepared(
            &source,
            &prepared,
            PointToPlaneIcpOptions {
                rigid: RigidIcpOptions {
                    maximum_samples: None,
                    trim_fraction: 1.0,
                    robust_kernel: RobustKernel::None,
                    ..RigidIcpOptions::default()
                },
                normal_policy: PointToPlaneNormalPolicy::RequireVertexNormals,
                ..PointToPlaneIcpOptions::default()
            }
        ),
        Err(RegistrationError::MissingTargetNormals)
    ));
    let geometric = register_points_point_to_plane_prepared(
        &source,
        &prepared,
        PointToPlaneIcpOptions {
            rigid: RigidIcpOptions {
                maximum_samples: None,
                trim_fraction: 1.0,
                robust_kernel: RobustKernel::None,
                ..RigidIcpOptions::default()
            },
            normal_policy: PointToPlaneNormalPolicy::GeometricFaces,
            ..PointToPlaneIcpOptions::default()
        },
    )
    .unwrap();
    assert_eq!(geometric.transform, Mat4::IDENTITY);
}

#[test]
fn topology_is_not_an_eligibility_requirement_for_registration_modes() {
    let open_non_manifold = Mesh::new(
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
    let prepared = PreparedRegistrationSurface::new(&open_non_manifold).unwrap();
    assert_eq!(prepared.triangle_count(), 3);
    let cloud = PreparedRegistrationPointCloud::new(
        &open_non_manifold
            .vertices()
            .iter()
            .copied()
            .map(Vec3::from)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(cloud.point_count(), 5);
}

#[test]
#[ignore = "manual order-balanced 11-pair exact prepared-target A/B distribution"]
fn prepared_chamfer_ab_is_equivalent_and_faster_for_repeated_queries() {
    let source_mesh = primitives::deformed_sphere(1.0, 96, 56).unwrap();
    let target_mesh = primitives::deformed_sphere(1.03, 96, 56).unwrap();
    let source = source_mesh
        .vertices()
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let target = target_mesh
        .vertices()
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let prepared_source = PreparedRegistrationPointCloud::new(&source).unwrap();
    let prepared_target = PreparedRegistrationPointCloud::new(&target).unwrap();
    let options = TrimmedChamferOptions {
        trim_fraction: 0.9,
        maximum_samples_per_direction: Some(4_096),
        ..TrimmedChamferOptions::default()
    };
    let reference = trimmed_point_cloud_chamfer(&source, &target, options).unwrap();
    let prepared =
        trimmed_point_cloud_chamfer_prepared(&prepared_source, &prepared_target, options).unwrap();
    assert_eq!(reference, prepared);
    let serial_options = TrimmedChamferOptions {
        parallel_correspondence_search: false,
        ..options
    };
    let serial_reference =
        trimmed_point_cloud_chamfer_prepared(&prepared_source, &prepared_target, serial_options)
            .unwrap();
    assert_eq!(prepared, serial_reference);

    let run_cold = || {
        let start = Instant::now();
        let result = trimmed_point_cloud_chamfer(&source, &target, options).unwrap();
        (start.elapsed(), black_box(result))
    };
    let run_prepared_parallel = || {
        let start = Instant::now();
        let result =
            trimmed_point_cloud_chamfer_prepared(&prepared_source, &prepared_target, options)
                .unwrap();
        (start.elapsed(), black_box(result))
    };
    let run_prepared_serial = || {
        let start = Instant::now();
        let result = trimmed_point_cloud_chamfer_prepared(
            &prepared_source,
            &prepared_target,
            serial_options,
        )
        .unwrap();
        (start.elapsed(), black_box(result))
    };

    let mut cold_samples = Vec::with_capacity(11);
    let mut prepared_parallel_samples = Vec::with_capacity(11);
    let mut prepared_serial_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        // Rotate all three lanes through first, middle, and last position. With
        // an odd sample count this is the closest balanced Latin ordering:
        // every lane occupies each position either three or four times.
        let (cold, parallel, serial) = match sample % 3 {
            0 => {
                let cold = run_cold();
                let parallel = run_prepared_parallel();
                let serial = run_prepared_serial();
                (cold, parallel, serial)
            }
            1 => {
                let parallel = run_prepared_parallel();
                let serial = run_prepared_serial();
                let cold = run_cold();
                (cold, parallel, serial)
            }
            _ => {
                let serial = run_prepared_serial();
                let cold = run_cold();
                let parallel = run_prepared_parallel();
                (cold, parallel, serial)
            }
        };
        assert_eq!(cold.1, reference);
        assert_eq!(parallel.1, reference);
        assert_eq!(serial.1, reference);
        cold_samples.push(cold.0);
        prepared_parallel_samples.push(parallel.0);
        prepared_serial_samples.push(serial.0);
    }

    let cold = timing_distribution(cold_samples);
    let parallel = timing_distribution(prepared_parallel_samples);
    let serial = timing_distribution(prepared_serial_samples);
    eprintln!(
        "Chamfer exact order-balanced A/B: samples=11 cold median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms prepared-parallel={:.3}/{:.3}/{:.3}/{:.3} ms prepared-serial={:.3}/{:.3}/{:.3}/{:.3} ms cold/prepared-parallel={:.2}x serial/parallel={:.2}x",
        milliseconds(cold.median),
        milliseconds(cold.p95),
        milliseconds(cold.p99),
        milliseconds(cold.mad),
        milliseconds(parallel.median),
        milliseconds(parallel.p95),
        milliseconds(parallel.p99),
        milliseconds(parallel.mad),
        milliseconds(serial.median),
        milliseconds(serial.p95),
        milliseconds(serial.p99),
        milliseconds(serial.mad),
        cold.median.as_secs_f64() / parallel.median.as_secs_f64(),
        serial.median.as_secs_f64() / parallel.median.as_secs_f64(),
    );
    assert!(parallel.median < cold.median);
    assert!(parallel.median < serial.median);

    #[derive(Clone, Copy)]
    struct TimingDistribution {
        median: Duration,
        p95: Duration,
        p99: Duration,
        mad: Duration,
    }

    fn timing_distribution(mut samples: Vec<Duration>) -> TimingDistribution {
        samples.sort_unstable();
        let median = samples[samples.len() / 2];
        let mut deviations = samples
            .iter()
            .map(|sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        TimingDistribution {
            median,
            p95: percentile(&samples, 0.95),
            p99: percentile(&samples, 0.99),
            mad: deviations[deviations.len() / 2],
        }
    }

    fn percentile(samples: &[Duration], quantile: f64) -> Duration {
        let index = ((samples.len() - 1) as f64 * quantile).ceil() as usize;
        samples[index]
    }

    fn milliseconds(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }
}

#[test]
#[ignore = "manual point-to-plane serial/parallel exact A/B distribution"]
fn point_to_plane_parallel_ab_only_accepts_an_exact_output_speedup() {
    let target = asymmetric_normal_mesh(&primitives::deformed_sphere(1.0, 96, 56).unwrap());
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_x(0.025) * Quat::from_rotation_z(-0.018),
        Vec3::new(0.025, -0.018, 0.02),
    );
    let source = target
        .vertices()
        .iter()
        .map(|&point| expected.inverse().transform_point3(Vec3::from(point)))
        .collect::<Vec<_>>();
    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    let rigid = RigidIcpOptions {
        maximum_iterations: 12,
        maximum_samples: None,
        trim_fraction: 1.0,
        robust_kernel: RobustKernel::None,
        translation_tolerance: 1.0e-7,
        rotation_tolerance_radians: 1.0e-7,
        root_mean_square_tolerance: 1.0e-7,
        ..RigidIcpOptions::default()
    };
    let options = |parallel_correspondence_search| PointToPlaneIcpOptions {
        rigid,
        normal_policy: PointToPlaneNormalPolicy::RequireVertexNormals,
        maximum_rotation_step_radians: 0.2,
        parallel_correspondence_search,
        ..PointToPlaneIcpOptions::default()
    };
    let serial =
        register_points_point_to_plane_prepared(&source, &prepared, options(false)).unwrap();
    let parallel =
        register_points_point_to_plane_prepared(&source, &prepared, options(true)).unwrap();
    assert_eq!(serial, parallel);

    let mut serial_samples = Vec::with_capacity(11);
    let mut parallel_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        let run = |parallel| {
            let start = Instant::now();
            black_box(
                register_points_point_to_plane_prepared(&source, &prepared, options(parallel))
                    .unwrap(),
            );
            start.elapsed()
        };
        if sample & 1 == 0 {
            serial_samples.push(run(false));
            parallel_samples.push(run(true));
        } else {
            parallel_samples.push(run(true));
            serial_samples.push(run(false));
        }
    }
    serial_samples.sort_unstable();
    parallel_samples.sort_unstable();
    let serial_median = serial_samples[5];
    let parallel_median = parallel_samples[5];
    eprintln!("point-to-plane serial median={serial_median:?} parallel median={parallel_median:?}");
    assert!(parallel_median < serial_median);
}
