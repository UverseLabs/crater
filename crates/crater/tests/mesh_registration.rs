use approx::assert_relative_eq;
use crater::{
    Backend, BooleanAlgorithm, BooleanOperation, BooleanRequest, Engine, Mat4, Mesh, MeshInstance,
    MeshQuery, Quat, Vec3, primitives,
};

// This path import exposes private f64 projector tests; sibling-only helpers
// are intentionally unused in this integration-test crate.
#[allow(dead_code)]
#[path = "../src/registration.rs"]
mod registration;
// The exact closest-triangle tree the projector searches (`crate::` in it).
#[allow(dead_code)]
#[path = "../src/exact_closest_tree.rs"]
mod exact_closest_tree;

#[cfg(not(target_arch = "wasm32"))]
use registration::register_mesh_to_prepared_surface;
use registration::{
    IcpCorrespondenceStatus, IcpTermination, PreparedRegistrationSurface, ReflectionHandling,
    RegistrationError, RigidFitOptions, RigidIcpOptions, RobustKernel, fit_rigid_correspondences,
    fit_rigid_transform_correspondences, register_mesh_to_surface, register_meshes_rigid,
    register_points_to_prepared_surface, register_points_to_surface,
};

fn asymmetric_points() -> Vec<Vec3> {
    vec![
        Vec3::new(-1.1, -0.4, 0.2),
        Vec3::new(0.8, -0.7, -0.3),
        Vec3::new(1.3, 0.6, 0.4),
        Vec3::new(-0.5, 1.2, -0.8),
        Vec3::new(0.2, -0.1, 1.4),
        Vec3::new(-0.9, 0.7, 0.9),
        Vec3::new(0.6, 1.1, -1.2),
    ]
}

#[test]
fn paired_fit_recovers_a_known_proper_rigid_transform() {
    let source = asymmetric_points();
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_z(-0.29) * Quat::from_rotation_y(0.41) * Quat::from_rotation_x(0.17),
        Vec3::new(0.63, -0.27, 1.14),
    );
    let target = source
        .iter()
        .map(|&point| expected.transform_point3(point))
        .collect::<Vec<_>>();

    let result = fit_rigid_correspondences(&source, &target, None, RigidFitOptions::default())
        .expect("full-rank proper-rigid pairs must fit");

    assert!(result.root_mean_square_error < 2.0e-6);
    assert!(result.maximum_error < 4.0e-6);
    assert!(!result.reflection_candidate);
    assert_eq!(result.correspondence_count, source.len());
    for point in source {
        assert!(
            result
                .transform
                .transform_point3(point)
                .distance(expected.transform_point3(point))
                < 5.0e-6
        );
    }
}

#[test]
fn transform_only_fit_matches_the_diagnostic_fit() {
    let source = asymmetric_points();
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_z(-0.29) * Quat::from_rotation_y(0.41) * Quat::from_rotation_x(0.17),
        Vec3::new(0.63, -0.27, 1.14),
    );
    let target = source
        .iter()
        .map(|&point| expected.transform_point3(point))
        .collect::<Vec<_>>();
    let detailed =
        fit_rigid_correspondences(&source, &target, None, RigidFitOptions::default()).unwrap();
    let transform =
        fit_rigid_transform_correspondences(&source, &target, None, RigidFitOptions::default())
            .unwrap();

    assert_eq!(
        transform.to_cols_array(),
        detailed.transform.to_cols_array()
    );
}

#[test]
fn paired_fit_solves_an_exact_anisotropic_planar_triangle() {
    let source = [-Vec3::X, Vec3::X, Vec3::Y * 0.2];
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_z(-0.29) * Quat::from_rotation_y(0.41) * Quat::from_rotation_x(0.17),
        Vec3::new(0.63, -0.27, 1.14),
    );
    let target = source.map(|point| expected.transform_point3(point));

    let result =
        fit_rigid_correspondences(&source, &target, None, RigidFitOptions::default()).unwrap();

    assert!(result.root_mean_square_error < 2.0e-6, "{result:#?}");
    assert!(result.maximum_error < 3.0e-6, "{result:#?}");
    for point in source {
        assert!(
            result
                .transform
                .transform_point3(point)
                .distance(expected.transform_point3(point))
                < 4.0e-6
        );
    }
}

#[test]
fn paired_fit_rejects_an_unrepresentable_f32_translation() {
    let source = [
        Vec3::new(-2.0e38, 0.0, 0.0),
        Vec3::new(-2.0e38, 1.0e32, 0.0),
        Vec3::new(-2.0e38, 0.0, 1.0e32),
    ];
    let target = [
        Vec3::new(2.0e38, 0.0, 0.0),
        Vec3::new(2.0e38, 1.0e32, 0.0),
        Vec3::new(2.0e38, 0.0, 1.0e32),
    ];

    assert_eq!(
        fit_rigid_correspondences(&source, &target, None, RigidFitOptions::default()).unwrap_err(),
        RegistrationError::UnrepresentableTransform
    );
}

#[test]
fn weighted_fit_can_exclude_known_outliers() {
    let mut source = asymmetric_points();
    source.push(Vec3::new(3.0, 2.0, -4.0));
    let expected =
        Mat4::from_rotation_translation(Quat::from_rotation_y(-0.37), Vec3::new(-0.2, 0.8, 0.4));
    let mut target = source
        .iter()
        .map(|&point| expected.transform_point3(point))
        .collect::<Vec<_>>();
    *target.last_mut().unwrap() = Vec3::splat(100.0);
    let mut weights = vec![1.0; source.len()];
    *weights.last_mut().unwrap() = 0.0;

    let result =
        fit_rigid_correspondences(&source, &target, Some(&weights), RigidFitOptions::default())
            .unwrap();

    assert_eq!(result.correspondence_count, source.len() - 1);
    assert!(result.root_mean_square_error < 2.0e-6);
}

#[test]
fn reflected_and_underdetermined_constraints_are_explicit() {
    let source = asymmetric_points();
    let reflected = source
        .iter()
        .map(|point| Vec3::new(-point.x, point.y, point.z))
        .collect::<Vec<_>>();
    assert_eq!(
        fit_rigid_correspondences(&source, &reflected, None, RigidFitOptions::default())
            .unwrap_err(),
        RegistrationError::ReflectedCorrespondences
    );

    let closest_proper = fit_rigid_correspondences(
        &source,
        &reflected,
        None,
        RigidFitOptions {
            reflection_handling: ReflectionHandling::ClosestProperRotation,
            ..RigidFitOptions::default()
        },
    )
    .unwrap();
    assert!(closest_proper.reflection_candidate);
    assert!(closest_proper.transform.determinant() > 0.0);

    let collinear = [Vec3::ZERO, Vec3::X, Vec3::X * 2.0];
    assert_eq!(
        fit_rigid_correspondences(&collinear, &collinear, None, RigidFitOptions::default())
            .unwrap_err(),
        RegistrationError::DegenerateSourceConstraints
    );
    assert_eq!(
        fit_rigid_correspondences(&source[..2], &source[..2], None, RigidFitOptions::default())
            .unwrap_err(),
        RegistrationError::InsufficientCorrespondences {
            required: 3,
            found: 2,
        }
    );
}

#[test]
fn weighted_rank_check_rejects_a_numerically_irrelevant_off_axis_pair() {
    let source = [-Vec3::X, Vec3::X, Vec3::Y];
    let rotation = Quat::from_rotation_y(0.37) * Quat::from_rotation_x(-0.21);
    let target = source.map(|point| rotation * point);
    let weights = [1.0, 1.0, 1.0e-20];

    assert_eq!(
        fit_rigid_correspondences(&source, &target, Some(&weights), RigidFitOptions::default())
            .unwrap_err(),
        RegistrationError::DegenerateSourceConstraints
    );
}

#[test]
fn thin_full_rank_reflection_is_reported_as_indeterminate() {
    let source = asymmetric_points()
        .into_iter()
        .map(|point| Vec3::new(point.x, point.y, point.z * 1.0e-5))
        .collect::<Vec<_>>();
    let reflected = source
        .iter()
        .map(|point| Vec3::new(-point.x, point.y, point.z))
        .collect::<Vec<_>>();

    assert_eq!(
        fit_rigid_correspondences(&source, &reflected, None, RigidFitOptions::default())
            .unwrap_err(),
        RegistrationError::IndeterminateReflectionConstraints
    );
    let closest = fit_rigid_correspondences(
        &source,
        &reflected,
        None,
        RigidFitOptions {
            reflection_handling: ReflectionHandling::ClosestProperRotation,
            ..RigidFitOptions::default()
        },
    )
    .unwrap();
    assert!(!closest.reflection_candidate);
    assert!(closest.reflection_indeterminate);
    assert!(closest.transform.determinant() > 0.0);
}

#[test]
fn icp_recovers_a_known_transform_against_a_triangle_surface() {
    let source = primitives::deformed_sphere(1.0, 40, 20).unwrap();
    let expected = Mat4::from_rotation_translation(
        Quat::from_rotation_y(0.16) * Quat::from_rotation_x(-0.09),
        Vec3::new(0.18, -0.11, 0.13),
    );
    let target = source.transformed(expected).unwrap();
    let initial = Mat4::from_rotation_translation(
        Quat::from_rotation_y(0.13) * Quat::from_rotation_x(-0.06),
        Vec3::new(0.14, -0.08, 0.1),
    );
    let result = register_mesh_to_surface(
        &source,
        &MeshQuery::new(&target),
        RigidIcpOptions {
            initial_transform: initial,
            maximum_samples: None,
            maximum_iterations: 80,
            trim_fraction: 1.0,
            robust_kernel: RobustKernel::None,
            root_mean_square_tolerance: 1.0e-9,
            ..RigidIcpOptions::default()
        },
    )
    .unwrap();

    assert!(result.report.converged(), "{:#?}", result.report);
    assert_proper_rigid(result.transform);
    assert!(result.report.final_root_mean_square_error < 2.0e-3);
    let (mean, maximum) = transform_error(&source, result.transform, expected);
    assert!(mean < 3.0e-3, "mean transform error {mean}");
    assert!(maximum < 8.0e-3, "maximum transform error {maximum}");
}

#[test]
fn robust_trimmed_icp_rejects_far_source_outliers() {
    let source = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let expected =
        Mat4::from_rotation_translation(Quat::from_rotation_y(0.09), Vec3::new(0.16, -0.07, 0.12));
    let target = source.transformed(expected).unwrap();
    let mut points = source
        .vertices()
        .iter()
        .copied()
        .map(Vec3::from)
        .collect::<Vec<_>>();
    let clean_count = points.len();
    points.extend((0..80).map(|index| {
        let value = index as f32;
        Vec3::new(8.0 + value * 0.07, -6.0 + value.sin(), 7.0 - value * 0.03)
    }));

    let result = register_points_to_surface(
        &points,
        &MeshQuery::new(&target),
        RigidIcpOptions {
            initial_transform: Mat4::from_translation(Vec3::new(0.12, -0.04, 0.08)),
            maximum_samples: None,
            maximum_iterations: 80,
            trim_fraction: clean_count as f32 / points.len() as f32,
            robust_kernel: RobustKernel::Cauchy { scale: 0.08 },
            root_mean_square_tolerance: 1.0e-9,
            ..RigidIcpOptions::default()
        },
    )
    .unwrap();

    assert!(result.report.final_rejected_by_trimming >= 79);
    assert_proper_rigid(result.transform);
    assert!(result.report.final_root_mean_square_error < 3.0e-3);
    assert_eq!(result.report.final_correspondences.len(), points.len());
    assert_eq!(
        result
            .report
            .final_correspondences
            .iter()
            .filter(|entry| entry.status == IcpCorrespondenceStatus::RejectedByTrimming)
            .count(),
        result.report.final_rejected_by_trimming
    );
    assert_eq!(
        result.report.final_positive_weight_correspondence_count
            + result.report.final_zero_weight_correspondence_count,
        result.report.final_correspondence_count
    );
    assert!(
        result
            .report
            .final_correspondences
            .windows(2)
            .all(|entries| entries[0].source_index < entries[1].source_index)
    );
    let clean_mesh = source;
    let (mean, maximum) = transform_error(&clean_mesh, result.transform, expected);
    assert!(mean < 5.0e-3, "mean transform error {mean}");
    assert!(maximum < 1.5e-2, "maximum transform error {maximum}");
}

#[test]
fn finite_large_correspondence_cutoff_does_not_overflow_to_infinity() {
    let target = Mesh::new(
        vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let source = [
        Vec3::new(2.0e20, 0.0, 0.0),
        Vec3::new(2.0e20, 1.0, 0.0),
        Vec3::new(2.0e20, 0.0, 1.0),
    ];

    assert_eq!(
        register_points_to_surface(
            &source,
            &MeshQuery::new(&target),
            RigidIcpOptions {
                maximum_samples: None,
                maximum_correspondence_distance: 1.0e20,
                trim_fraction: 1.0,
                robust_kernel: RobustKernel::None,
                ..RigidIcpOptions::default()
            }
        )
        .unwrap_err(),
        RegistrationError::NoUsableCorrespondences { iteration: 0 }
    );
}

#[test]
fn open_and_non_manifold_targets_are_registered_without_topology_rewrites() {
    let source = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.1, 0.8, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let expected =
        Mat4::from_rotation_translation(Quat::from_rotation_z(0.2), Vec3::new(0.3, -0.4, 0.5));
    let transformed = source.transformed(expected).unwrap();
    let non_manifold = Mesh::new(
        transformed.vertices().to_vec(),
        vec![[0, 1, 2], [0, 1, 2], [0, 1, 2]],
    )
    .unwrap();
    assert_eq!(source.topology_report().boundary_edges, 3);
    assert_eq!(non_manifold.topology_report().non_manifold_edges, 3);

    for target in [&transformed, &non_manifold] {
        let result = register_meshes_rigid(
            &source,
            target,
            RigidIcpOptions {
                initial_transform: expected,
                maximum_samples: None,
                trim_fraction: 1.0,
                robust_kernel: RobustKernel::None,
                ..RigidIcpOptions::default()
            },
        )
        .unwrap();
        assert!(result.report.converged());
        assert!(result.report.final_root_mean_square_error < 1.0e-6);
    }
}

#[test]
fn coplanar_open_sheet_tangential_pose_is_explicitly_unobservable() {
    let target = Mesh::new(
        vec![[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let source = [
        Vec3::new(-0.3, -0.2, 0.0),
        Vec3::new(0.4, -0.1, 0.0),
        Vec3::new(0.1, 0.5, 0.0),
    ];
    let result = register_points_to_surface(
        &source,
        &MeshQuery::new(&target),
        RigidIcpOptions {
            maximum_samples: None,
            trim_fraction: 1.0,
            robust_kernel: RobustKernel::None,
            ..RigidIcpOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.termination, IcpTermination::ConvergedStep);
    assert!(result.report.final_root_mean_square_error < 2.0e-6);
    assert!(result.transform.w_axis.truncate().length() < 2.0e-5);
    assert!(
        result
            .transform
            .transform_vector3(Vec3::X)
            .distance(Vec3::X)
            < 2.0e-5
    );
}

#[test]
fn empty_target_surface_has_one_stable_error_across_entry_points() {
    let source = primitives::cube(1.0).unwrap();
    let other = primitives::cube(1.0).unwrap();
    let empty = Engine::default()
        .boolean_instances(
            MeshInstance::new(&source),
            MeshInstance::translated(&other, Vec3::splat(5.0)),
            BooleanRequest {
                algorithm: BooleanAlgorithm::Field,
                operation: BooleanOperation::Intersection,
                backend: Backend::Cpu,
                resolution: 8,
                ..BooleanRequest::default()
            },
        )
        .unwrap()
        .mesh;
    assert_eq!(empty.triangle_count(), 0);

    assert_eq!(
        register_meshes_rigid(&source, &empty, RigidIcpOptions::default()).unwrap_err(),
        RegistrationError::EmptyTargetSurface
    );
    assert_eq!(
        register_mesh_to_surface(&source, &MeshQuery::new(&empty), RigidIcpOptions::default())
            .unwrap_err(),
        RegistrationError::EmptyTargetSurface
    );
}

#[test]
fn icp_rejects_reflected_or_non_rigid_initial_transforms() {
    let mesh = primitives::cube(2.0).unwrap();
    let query = MeshQuery::new(&mesh);
    let reflected = RigidIcpOptions {
        initial_transform: Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
        ..RigidIcpOptions::default()
    };
    assert_eq!(
        register_mesh_to_surface(&mesh, &query, reflected).unwrap_err(),
        RegistrationError::ReflectedInitialTransform
    );
    let scaled = RigidIcpOptions {
        initial_transform: Mat4::from_scale(Vec3::splat(2.0)),
        ..RigidIcpOptions::default()
    };
    assert_eq!(
        register_mesh_to_surface(&mesh, &query, scaled).unwrap_err(),
        RegistrationError::NonRigidInitialTransform
    );
    let subtly_scaled = RigidIcpOptions {
        initial_transform: Mat4::from_scale(Vec3::new(1.00004, 1.0, 1.0)),
        ..RigidIcpOptions::default()
    };
    assert_eq!(
        register_mesh_to_surface(&mesh, &query, subtly_scaled).unwrap_err(),
        RegistrationError::NonRigidInitialTransform
    );
    let excessive_iterations = RigidIcpOptions {
        maximum_iterations: usize::MAX,
        ..RigidIcpOptions::default()
    };
    assert!(matches!(
        register_mesh_to_surface(&mesh, &query, excessive_iterations),
        Err(RegistrationError::InvalidOptions(_))
    ));
}

#[test]
fn certified_f64_projection_cannot_accept_the_wrong_large_coordinate_facet() {
    let magnitude = 1.0e10_f32;
    let offset = 10_000.0_f32;
    let target = Mesh::new(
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
    let query = MeshQuery::new(&target);
    // Both squared distances round to the same f32 value, so the generic f32
    // query's stable triangle-ID tie break selects the actually farther facet.
    assert_eq!(query.closest_point(Vec3::ZERO).triangle, 0);

    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    assert_eq!(prepared.triangle_count(), 2);
    assert!(prepared.acceleration_byte_size() > 0);
    let source = [
        Vec3::ZERO,
        Vec3::new(0.0, 100.0, 0.0),
        Vec3::new(0.0, 0.0, 100.0),
        Vec3::new(0.0, 100.0, 100.0),
    ];
    let options = RigidIcpOptions {
        maximum_samples: None,
        maximum_iterations: 4,
        maximum_correspondence_distance: f64::from(magnitude),
        trim_fraction: 0.75,
        robust_kernel: RobustKernel::None,
        root_mean_square_tolerance: 0.0,
        ..RigidIcpOptions::default()
    };
    let result = register_points_to_prepared_surface(&source, &prepared, options).unwrap();
    assert_eq!(
        result,
        register_points_to_surface(&source, &query, options).unwrap()
    );

    assert_eq!(
        result.report.iterations[0].distance_candidates,
        source.len()
    );
    assert_eq!(result.report.iterations[0].rejected_by_distance, 0);
    assert_eq!(result.report.iterations[0].rejected_by_trimming, 1);
    assert_relative_eq!(
        result.report.initial_root_mean_square_error,
        f64::from(magnitude),
        max_relative = 2.0e-15
    );
    assert!(result.report.final_root_mean_square_error < 1.0e-12);
    assert_eq!(result.report.final_correspondences.len(), source.len());
    assert_eq!(result.report.final_correspondence_count, 3);
    assert_eq!(result.report.final_rejected_by_trimming, 1);
    for (source_index, (source, correspondence)) in source
        .iter()
        .zip(&result.report.final_correspondences)
        .enumerate()
    {
        assert_eq!(correspondence.target_triangle, 1);
        assert_eq!(correspondence.target_position_f64[0], f64::from(magnitude));
        assert_relative_eq!(
            correspondence.target_position_f64[1],
            f64::from(source.y),
            epsilon = 1.0e-12
        );
        assert_relative_eq!(
            correspondence.target_position_f64[2],
            f64::from(source.z),
            epsilon = 1.0e-12
        );
        assert!(correspondence.distance < 1.0e-12);
        assert_eq!(
            correspondence.status,
            if source_index == 3 {
                IcpCorrespondenceStatus::RejectedByTrimming
            } else {
                IcpCorrespondenceStatus::RetainedPositiveWeight
            }
        );
        assert_relative_eq!(
            correspondence.target_barycentric_f64.iter().sum::<f64>(),
            1.0,
            epsilon = 2.0e-15
        );
    }
}

#[test]
fn repeated_icp_is_bitwise_deterministic() {
    let source = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let target = source
        .transformed(Mat4::from_translation(Vec3::new(0.08, -0.04, 0.03)))
        .unwrap();
    let query = MeshQuery::new(&target);
    let options = RigidIcpOptions {
        maximum_samples: Some(700),
        trim_fraction: 0.87,
        robust_kernel: RobustKernel::Huber { delta: 0.04 },
        ..RigidIcpOptions::default()
    };

    let first = register_mesh_to_surface(&source, &query, options).unwrap();
    let second = register_mesh_to_surface(&source, &query, options).unwrap();
    assert_eq!(first, second);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn icp_is_bitwise_deterministic_across_rayon_thread_counts() {
    let source = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let target = source
        .transformed(Mat4::from_translation(Vec3::new(0.08, -0.04, 0.03)))
        .unwrap();
    let query = MeshQuery::new(&target);
    let options = RigidIcpOptions {
        maximum_samples: Some(700),
        trim_fraction: 0.87,
        robust_kernel: RobustKernel::Huber { delta: 0.04 },
        ..RigidIcpOptions::default()
    };
    let one_thread = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| register_mesh_to_surface(&source, &query, options).unwrap());
    let four_threads = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| register_mesh_to_surface(&source, &query, options).unwrap());
    assert_eq!(one_thread, four_threads);
}

fn transform_error(mesh: &Mesh, actual: Mat4, expected: Mat4) -> (f64, f64) {
    let mut total = 0.0_f64;
    let mut maximum = 0.0_f64;
    for &point in mesh.vertices() {
        let point = Vec3::from(point);
        let error = actual
            .transform_point3(point)
            .distance(expected.transform_point3(point)) as f64;
        total += error;
        maximum = maximum.max(error);
    }
    (total / mesh.vertex_count() as f64, maximum)
}

fn assert_proper_rigid(transform: Mat4) {
    assert!(transform.is_finite());
    let x = transform.x_axis.truncate();
    let y = transform.y_axis.truncate();
    let z = transform.z_axis.truncate();
    assert!((x.length_squared() - 1.0).abs() < 2.0e-5);
    assert!((y.length_squared() - 1.0).abs() < 2.0e-5);
    assert!((z.length_squared() - 1.0).abs() < 2.0e-5);
    assert!(x.dot(y).abs() < 2.0e-5);
    assert!(x.dot(z).abs() < 2.0e-5);
    assert!(y.dot(z).abs() < 2.0e-5);
    assert!((x.dot(y.cross(z)) - 1.0).abs() < 2.0e-5);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual correctness-profile 21-sample exact prepared-target registration A/B"]
fn benchmark_prepared_f64_target_against_one_shot_rebuild_distribution() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let source = primitives::deformed_sphere(1.0, 384, 192).unwrap();
    let target = source
        .transformed(Mat4::from_rotation_translation(
            Quat::from_rotation_y(0.08),
            Vec3::new(0.11, -0.05, 0.07),
        ))
        .unwrap();
    let prepared_target = PreparedRegistrationSurface::new(&target).unwrap();
    const SAMPLE_COUNT: usize = 21;
    let mut rebuilt_target_calls = Vec::with_capacity(SAMPLE_COUNT);
    let mut prebuilt_target_calls = Vec::with_capacity(SAMPLE_COUNT);

    // Warm both paths and their allocators before timing. The prebuilt path
    // intentionally excludes its one-time target-query construction; this is
    // an internal cache-amortization measurement, not a vendor comparison.
    for warmup in 0..2 {
        let options = options_for_pose(warmup * 10, SAMPLE_COUNT);
        let rebuilt = black_box(register_meshes_rigid(&source, &target, options).unwrap());
        let prebuilt = black_box(
            register_mesh_to_prepared_surface(&source, &prepared_target, options).unwrap(),
        );
        assert_eq!(rebuilt, prebuilt);
    }

    for sample in 0..SAMPLE_COUNT {
        // Coprime permutation avoids correlating monotonically changing poses
        // with thermal or allocator drift.
        let pose = sample * 8 % SAMPLE_COUNT;
        let options = options_for_pose(pose, SAMPLE_COUNT);
        let ((control_elapsed, control_result), (candidate_elapsed, candidate_result)) = if sample
            & 1
            == 0
        {
            let control =
                measure(|| black_box(register_meshes_rigid(&source, &target, options).unwrap()));
            let candidate = measure(|| {
                black_box(
                    register_mesh_to_prepared_surface(&source, &prepared_target, options).unwrap(),
                )
            });
            (control, candidate)
        } else {
            let candidate = measure(|| {
                black_box(
                    register_mesh_to_prepared_surface(&source, &prepared_target, options).unwrap(),
                )
            });
            let control =
                measure(|| black_box(register_meshes_rigid(&source, &target, options).unwrap()));
            (control, candidate)
        };
        assert_eq!(control_result, candidate_result);
        assert!(candidate_result.report.converged());
        assert!(candidate_result.report.final_root_mean_square_error < 4.0e-3);
        rebuilt_target_calls.push(control_elapsed);
        prebuilt_target_calls.push(candidate_elapsed);
    }

    let control_distribution = distribution(&rebuilt_target_calls);
    let candidate_distribution = distribution(&prebuilt_target_calls);
    eprintln!(
        "BoolCompute exact f64 prepared-target amortization A/B: triangles={} acceleration_bytes={} samples={} rebuilt-target-call median/p95/max/MAD={:.3}/{:.3}/{:.3}/{:.3}ms prepared-target-call median/p95/max/MAD={:.3}/{:.3}/{:.3}/{:.3}ms internal-amortized-speedup={:.2}x",
        target.triangle_count(),
        prepared_target.acceleration_byte_size(),
        SAMPLE_COUNT,
        milliseconds(control_distribution.median),
        milliseconds(control_distribution.p95),
        milliseconds(control_distribution.maximum),
        milliseconds(control_distribution.mad),
        milliseconds(candidate_distribution.median),
        milliseconds(candidate_distribution.p95),
        milliseconds(candidate_distribution.maximum),
        milliseconds(candidate_distribution.mad),
        control_distribution.median.as_secs_f64() / candidate_distribution.median.as_secs_f64(),
    );
    assert!(candidate_distribution.median < control_distribution.median);

    fn options_for_pose(pose: usize, sample_count: usize) -> RigidIcpOptions {
        let offset = pose as f32 - (sample_count / 2) as f32;
        RigidIcpOptions {
            initial_transform: Mat4::from_rotation_translation(
                Quat::from_rotation_y(0.055 + offset * 0.0005),
                Vec3::new(0.085 + offset * 0.0005, -0.035, 0.05),
            ),
            maximum_iterations: 80,
            maximum_samples: Some(1_024),
            trim_fraction: 0.9,
            robust_kernel: RobustKernel::Huber { delta: 0.03 },
            ..RigidIcpOptions::default()
        }
    }

    fn measure<T>(operation: impl FnOnce() -> T) -> (Duration, T) {
        let started = Instant::now();
        let output = operation();
        (started.elapsed(), output)
    }

    #[derive(Clone, Copy)]
    struct Distribution {
        median: Duration,
        p95: Duration,
        maximum: Duration,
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
            p95: sorted[((95 * sorted.len()).div_ceil(100) - 1).min(sorted.len() - 1)],
            maximum: *sorted.last().unwrap(),
            mad: deviations[deviations.len() / 2],
        }
    }

    fn milliseconds(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }
}

#[test]
fn exact_initial_alignment_reports_a_converged_step() {
    let mesh = primitives::cube(2.0).unwrap();
    let result = register_meshes_rigid(
        &mesh,
        &mesh,
        RigidIcpOptions {
            maximum_samples: None,
            trim_fraction: 1.0,
            robust_kernel: RobustKernel::Tukey { cutoff: 0.1 },
            ..RigidIcpOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.report.termination, IcpTermination::ConvergedStep);
    assert_relative_eq!(result.report.final_root_mean_square_error, 0.0);
}

#[test]
fn final_report_distinguishes_retained_zero_weight_correspondences() {
    let target = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(0.2, 0.2, 0.08)];
    let result = register_points_to_surface(
        &points,
        &MeshQuery::new(&target),
        RigidIcpOptions {
            maximum_samples: None,
            trim_fraction: 1.0,
            robust_kernel: RobustKernel::Tukey { cutoff: 0.05 },
            ..RigidIcpOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.final_correspondence_count, 4);
    assert_eq!(result.report.final_positive_weight_correspondence_count, 3);
    assert_eq!(result.report.final_zero_weight_correspondence_count, 1);
    assert_relative_eq!(result.report.final_root_mean_square_error, 0.0);
    assert_relative_eq!(result.report.final_maximum_error, 0.08, epsilon = 2.0e-6);
    let zero_weight = result
        .report
        .final_correspondences
        .iter()
        .find(|entry| entry.status == IcpCorrespondenceStatus::RetainedZeroWeight)
        .unwrap();
    assert_eq!(zero_weight.source_index, 3);
    assert_eq!(zero_weight.robust_weight, 0.0);
}
