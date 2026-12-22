use std::time::Instant;

use crater::registration::{
    IcpCorrespondenceStatus, IcpTermination, PreparedRegistrationSurface, ReflectionHandling,
    RegistrationError, RobustKernel,
};
use crater::similarity_registration::{
    PreparedSimilarityTarget, ScaleBoundHandling, SimilarityError, SimilarityFitOptions,
    SimilarityIcpOptions, SimilarityIcpResourceLimits, SimilarityResourceLimits,
    fit_mesh_vertex_correspondences, fit_similarity_correspondences,
    fit_similarity_transform_correspondences, register_mesh_similarity_to_prepared_surface,
    register_meshes_similarity, register_points_similarity_to_prepared_surface,
    register_points_similarity_to_surface,
};
use crater::{Mat4, Mesh, MeshQuery, Quat, Vec3, primitives};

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

fn proper_similarity(scale: f32, rotation: Quat, translation: Vec3) -> Mat4 {
    Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, translation)
}

fn weighted_objective(transform: Mat4, source: &[Vec3], target: &[Vec3], weights: &[f32]) -> f64 {
    source
        .iter()
        .zip(target)
        .zip(weights)
        .map(|((&source, &target), &weight)| {
            let residual = transform.transform_point3(source) - target;
            f64::from(weight) * f64::from(residual.length_squared())
        })
        .sum()
}

#[test]
fn weighted_fit_recovers_a_known_proper_similarity_and_provenance() {
    let mut source = asymmetric_points();
    source.push(Vec3::new(20.0, -40.0, 11.0));
    let expected = proper_similarity(
        2.35,
        Quat::from_rotation_z(-0.29) * Quat::from_rotation_y(0.41) * Quat::from_rotation_x(0.17),
        Vec3::new(0.63, -0.27, 1.14),
    );
    let mut target = source
        .iter()
        .map(|&point| expected.transform_point3(point))
        .collect::<Vec<_>>();
    *target.last_mut().unwrap() = Vec3::splat(-999.0);
    let mut weights = vec![1.0, 0.5, 2.0, 1.5, 0.75, 3.0, 1.25, 0.0];

    let fit = fit_similarity_correspondences(
        &source,
        &target,
        Some(&weights),
        SimilarityFitOptions::default(),
    )
    .unwrap();

    assert!((fit.report.unconstrained_scale - 2.35).abs() < 2.0e-6);
    assert!((fit.report.applied_scale - 2.35).abs() < 2.0e-6);
    assert!(fit.report.root_mean_square_error < 3.0e-6);
    assert!(fit.report.maximum_error < 6.0e-6);
    assert_eq!(fit.report.positive_weight_correspondence_count, 7);
    assert_eq!(fit.report.zero_weight_correspondence_count, 1);
    assert_eq!(fit.report.correspondences.len(), source.len());
    assert!(!fit.report.correspondences[7].used);
    assert_eq!(fit.report.correspondences[7].weight, 0.0);
    for &point in source.iter().take(7) {
        assert!(
            fit.transform
                .transform_point3(point)
                .distance(expected.transform_point3(point))
                < 8.0e-6
        );
    }

    weights[0] = 0.25;
    let changed = fit_similarity_correspondences(
        &source,
        &target,
        Some(&weights),
        SimilarityFitOptions::default(),
    )
    .unwrap();
    assert!(changed.report.root_mean_square_error < 3.0e-6);
}

#[test]
fn transform_only_fit_matches_the_reported_solve_exactly() {
    let source = asymmetric_points();
    let expected = proper_similarity(
        1.75,
        Quat::from_rotation_z(0.23) * Quat::from_rotation_x(-0.41),
        Vec3::new(-0.7, 0.35, 1.2),
    );
    let target = source
        .iter()
        .map(|&point| expected.transform_point3(point))
        .collect::<Vec<_>>();
    let options = SimilarityFitOptions {
        capture_correspondence_provenance: false,
        ..SimilarityFitOptions::default()
    };
    let full = fit_similarity_correspondences(&source, &target, None, options).unwrap();
    let transform =
        fit_similarity_transform_correspondences(&source, &target, None, options).unwrap();
    assert_eq!(transform, full.transform);

    let weights = [1.0, 0.5, 2.0, 0.0, 1.5, 0.75, 3.0];
    let full = fit_similarity_correspondences(&source, &target, Some(&weights), options).unwrap();
    let transform =
        fit_similarity_transform_correspondences(&source, &target, Some(&weights), options)
            .unwrap();
    assert_eq!(transform, full.transform);
}

#[test]
fn reflection_policy_is_explicit_and_output_is_always_proper() {
    let source = asymmetric_points();
    let reflected = source
        .iter()
        .map(|point| Vec3::new(-point.x, point.y, point.z) * 1.7 + Vec3::new(0.2, -0.4, 0.8))
        .collect::<Vec<_>>();

    assert_eq!(
        fit_similarity_correspondences(&source, &reflected, None, SimilarityFitOptions::default(),)
            .unwrap_err(),
        SimilarityError::Registration(RegistrationError::ReflectedCorrespondences)
    );

    let fit = fit_similarity_correspondences(
        &source,
        &reflected,
        None,
        SimilarityFitOptions {
            reflection_handling: ReflectionHandling::ClosestProperRotation,
            ..SimilarityFitOptions::default()
        },
    )
    .unwrap();
    assert!(fit.report.reflection_candidate);
    assert!(fit.transform.determinant() > 0.0);
    assert!(fit.report.applied_scale > 0.0);
}

#[test]
fn scale_bounds_reject_or_report_clamping() {
    let source = asymmetric_points();
    let target = source
        .iter()
        .map(|&point| point * 3.0 + Vec3::new(0.2, -0.7, 1.3))
        .collect::<Vec<_>>();
    let bounds = SimilarityFitOptions {
        minimum_scale: 0.5,
        maximum_scale: 2.0,
        ..SimilarityFitOptions::default()
    };
    let error = fit_similarity_correspondences(&source, &target, None, bounds).unwrap_err();
    assert!(matches!(
        error,
        SimilarityError::ScaleOutsideBounds {
            scale,
            minimum: 0.5,
            maximum: 2.0,
        } if (scale - 3.0).abs() < 2.0e-6
    ));

    let clamped = fit_similarity_correspondences(
        &source,
        &target,
        None,
        SimilarityFitOptions {
            scale_bound_handling: ScaleBoundHandling::Clamp,
            ..bounds
        },
    )
    .unwrap();
    assert!(clamped.report.scale_was_clamped);
    assert_eq!(clamped.report.applied_scale, 2.0);
    assert!((clamped.report.unconstrained_scale - 3.0).abs() < 2.0e-6);
    assert!(clamped.report.root_mean_square_error > 0.1);
}

#[test]
fn returned_f32_scale_stays_inside_the_requested_f64_interval() {
    let source = asymmetric_points();
    let target = source.iter().map(|&point| point * 0.5).collect::<Vec<_>>();
    let minimum_scale = 1.000_000_01_f64;
    let fit = fit_similarity_correspondences(
        &source,
        &target,
        None,
        SimilarityFitOptions {
            minimum_scale,
            maximum_scale: 2.0,
            scale_bound_handling: ScaleBoundHandling::Clamp,
            ..SimilarityFitOptions::default()
        },
    )
    .unwrap();
    assert!(fit.report.applied_scale >= minimum_scale);
    assert!(fit.report.applied_scale <= 2.0);
    assert_eq!(
        fit.report.applied_scale,
        f64::from(f32::from_bits(1.0_f32.to_bits() + 1))
    );

    assert_eq!(
        fit_similarity_correspondences(
            &source,
            &target,
            None,
            SimilarityFitOptions {
                minimum_scale,
                maximum_scale: 1.000_000_02,
                scale_bound_handling: ScaleBoundHandling::Clamp,
                ..SimilarityFitOptions::default()
            },
        )
        .unwrap_err(),
        SimilarityError::UnrepresentableTransform
    );
}

#[test]
fn prepared_and_one_shot_paths_are_exactly_equivalent() {
    let source = asymmetric_points();
    let expected = proper_similarity(
        0.37,
        Quat::from_rotation_y(-0.72) * Quat::from_rotation_x(0.19),
        Vec3::new(-2.0, 1.5, 0.25),
    );
    let target = source
        .iter()
        .map(|&point| expected.transform_point3(point))
        .collect::<Vec<_>>();
    let weights = [1.0, 0.5, 2.0, 0.25, 3.0, 1.5, 0.75];
    let options = SimilarityFitOptions::default();

    let cold = fit_similarity_correspondences(&source, &target, Some(&weights), options).unwrap();
    let prepared =
        PreparedSimilarityTarget::new(&target, Some(&weights), options.resource_limits).unwrap();
    let warm = prepared.fit(&source, options).unwrap();

    assert_eq!(cold, warm);
    assert_eq!(prepared.correspondence_count(), source.len());
    assert_eq!(
        prepared.positive_weight_correspondence_count(),
        source.len()
    );
    assert!(prepared.allocation_byte_size() >= source.len() * 16);
}

#[test]
fn corresponding_mesh_fit_is_topology_and_attribute_neutral() {
    let vertices = asymmetric_points();
    let triangles = vec![[0, 1, 2], [2, 1, 0], [0, 1, 3], [0, 1, 4]];
    let source = Mesh::new(
        vertices.iter().map(|point| point.to_array()).collect(),
        triangles.clone(),
    )
    .unwrap();
    let transform = proper_similarity(1.4, Quat::from_rotation_z(0.33), Vec3::new(-0.4, 0.9, -1.1));
    let target = Mesh::new(
        vertices
            .iter()
            .map(|&point| transform.transform_point3(point).to_array())
            .collect(),
        triangles,
    )
    .unwrap();

    let fit =
        fit_mesh_vertex_correspondences(&source, &target, None, SimilarityFitOptions::default())
            .unwrap();
    assert!(fit.report.root_mean_square_error < 3.0e-6);
    assert_eq!(source.triangle_count(), 4);
    assert_eq!(target.triangle_count(), 4);

    let prepared = PreparedSimilarityTarget::from_mesh_vertices(
        &target,
        None,
        SimilarityResourceLimits::default(),
    )
    .unwrap();
    assert_eq!(
        fit,
        prepared
            .fit_mesh_vertices(&source, SimilarityFitOptions::default())
            .unwrap()
    );
}

fn mesh_with_point_prefix(count: usize) -> Mesh {
    Mesh::new(
        asymmetric_points()[..count]
            .iter()
            .map(|point| point.to_array())
            .collect(),
        vec![[0, 1, 2]],
    )
    .unwrap()
}

#[test]
fn mesh_entry_points_preflight_options_limits_and_lengths_before_copying() {
    let seven = mesh_with_point_prefix(7);
    let six = mesh_with_point_prefix(6);
    let low_limits = SimilarityResourceLimits {
        maximum_correspondences: 3,
    };

    assert_eq!(
        PreparedSimilarityTarget::from_mesh_vertices(&seven, Some(&[1.0]), low_limits).unwrap_err(),
        SimilarityError::CorrespondenceLimitExceeded { count: 7, limit: 3 }
    );
    assert!(matches!(
        PreparedSimilarityTarget::from_mesh_vertices(
            &seven,
            Some(&[1.0]),
            SimilarityResourceLimits::default(),
        ),
        Err(SimilarityError::Registration(
            RegistrationError::MismatchedWeightCount {
                points: 7,
                weights: 1,
            }
        ))
    ));

    let prepared = PreparedSimilarityTarget::from_mesh_vertices(
        &seven,
        None,
        SimilarityResourceLimits::default(),
    )
    .unwrap();
    assert_eq!(
        prepared
            .fit_mesh_vertices(
                &six,
                SimilarityFitOptions {
                    resource_limits: low_limits,
                    ..SimilarityFitOptions::default()
                },
            )
            .unwrap_err(),
        SimilarityError::CorrespondenceLimitExceeded { count: 6, limit: 3 }
    );
    assert!(matches!(
        prepared.fit_mesh_vertices(
            &six,
            SimilarityFitOptions {
                minimum_scale: 0.0,
                resource_limits: low_limits,
                ..SimilarityFitOptions::default()
            },
        ),
        Err(SimilarityError::InvalidOptions(_))
    ));
    assert!(matches!(
        prepared.fit_mesh_vertices(&six, SimilarityFitOptions::default()),
        Err(SimilarityError::Registration(
            RegistrationError::MismatchedPointCount {
                source_count: 6,
                target_count: 7,
            }
        ))
    ));

    assert_eq!(
        fit_mesh_vertex_correspondences(
            &seven,
            &six,
            Some(&[1.0]),
            SimilarityFitOptions {
                resource_limits: low_limits,
                ..SimilarityFitOptions::default()
            },
        )
        .unwrap_err(),
        SimilarityError::CorrespondenceLimitExceeded { count: 7, limit: 3 }
    );
    assert!(matches!(
        fit_mesh_vertex_correspondences(&seven, &six, None, SimilarityFitOptions::default(),),
        Err(SimilarityError::Registration(
            RegistrationError::MismatchedPointCount {
                source_count: 7,
                target_count: 6,
            }
        ))
    ));
    assert!(matches!(
        fit_mesh_vertex_correspondences(
            &seven,
            &seven,
            Some(&[1.0]),
            SimilarityFitOptions::default(),
        ),
        Err(SimilarityError::Registration(
            RegistrationError::MismatchedWeightCount {
                points: 7,
                weights: 1,
            }
        ))
    ));
}

#[test]
fn invalid_extreme_and_resource_inputs_fail_before_unsafe_work() {
    let points = asymmetric_points();
    assert!(matches!(
        fit_similarity_correspondences(
            &points,
            &points[..6],
            None,
            SimilarityFitOptions::default(),
        ),
        Err(SimilarityError::Registration(
            RegistrationError::MismatchedPointCount { .. }
        ))
    ));
    assert!(matches!(
        fit_similarity_correspondences(
            &points,
            &points,
            Some(&[1.0, 2.0]),
            SimilarityFitOptions::default(),
        ),
        Err(SimilarityError::Registration(
            RegistrationError::MismatchedWeightCount { .. }
        ))
    ));

    let mut nonfinite = points.clone();
    nonfinite[6] = Vec3::new(f32::NAN, 0.0, 0.0);
    let mut zero_weight = vec![1.0; points.len()];
    zero_weight[6] = 0.0;
    assert!(matches!(
        fit_similarity_correspondences(
            &nonfinite,
            &points,
            Some(&zero_weight),
            SimilarityFitOptions::default(),
        ),
        Err(SimilarityError::Registration(
            RegistrationError::NonFinitePoint { index: 6, .. }
        ))
    ));

    let limited = SimilarityFitOptions {
        resource_limits: SimilarityResourceLimits {
            maximum_correspondences: 3,
        },
        ..SimilarityFitOptions::default()
    };
    assert_eq!(
        fit_similarity_correspondences(&points, &points, None, limited).unwrap_err(),
        SimilarityError::CorrespondenceLimitExceeded {
            count: points.len(),
            limit: 3,
        }
    );

    let invalid_scale = SimilarityFitOptions {
        minimum_scale: 0.0,
        ..SimilarityFitOptions::default()
    };
    assert!(matches!(
        fit_similarity_correspondences(&points, &points, None, invalid_scale),
        Err(SimilarityError::InvalidOptions(_))
    ));

    let target = points
        .iter()
        .map(|&point| point * 1.0e-39)
        .collect::<Vec<_>>();
    match fit_similarity_correspondences(
        &points,
        &target,
        None,
        SimilarityFitOptions {
            minimum_scale: 1.0e-45,
            ..SimilarityFitOptions::default()
        },
    ) {
        Ok(fit) => {
            assert!(fit.transform.is_finite());
            assert!(fit.report.applied_scale > 0.0);
        }
        Err(SimilarityError::UnrepresentableTransform | SimilarityError::Registration(_)) => {}
        Err(error) => panic!("unexpected extreme-input error: {error}"),
    }
}

#[test]
fn representable_similarity_does_not_build_an_overflowing_unit_scale_translation() {
    let center = Vec3::new(3.0e38, 0.0, 0.0);
    let extent = 1.0e36;
    let source = [
        center + Vec3::new(extent, extent, extent),
        center + Vec3::new(extent, -extent, -extent),
        center + Vec3::new(-extent, extent, -extent),
        center + Vec3::new(-extent, -extent, extent),
    ];
    let translation = Vec3::new(-3.2e38, 0.0, 0.0);
    let target = source
        .iter()
        .map(|&point| point * 0.5 + translation)
        .collect::<Vec<_>>();
    assert!(source.iter().chain(&target).all(|point| point.is_finite()));

    let fit =
        fit_similarity_correspondences(&source, &target, None, SimilarityFitOptions::default())
            .unwrap();
    assert!(fit.transform.is_finite());
    assert!((fit.report.applied_scale - 0.5).abs() < 2.0e-6);
    assert!(fit.report.maximum_error < 8.0e31, "{:#?}", fit.report);
}

#[test]
fn randomized_known_transforms_and_sampled_objective_oracle_agree() {
    let source = asymmetric_points();
    let weights = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0];
    let mut state = 0x6a09_e667_f3bc_c909_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32) / ((1_u32 << 24) as f32)
    };

    for _case in 0..128 {
        let axis = Vec3::new(next() * 2.0 - 1.0, next() * 2.0 - 1.0, next() * 2.0 - 1.0)
            .normalize_or_zero();
        let axis = if axis == Vec3::ZERO { Vec3::X } else { axis };
        let angle = (next() * 2.0 - 1.0) * 2.8;
        let scale = 0.1 + next() * 4.9;
        let translation = Vec3::new(next() * 8.0 - 4.0, next() * 8.0 - 4.0, next() * 8.0 - 4.0);
        let expected = proper_similarity(scale, Quat::from_axis_angle(axis, angle), translation);
        let target = source
            .iter()
            .map(|&point| expected.transform_point3(point))
            .collect::<Vec<_>>();
        let fit = fit_similarity_correspondences(
            &source,
            &target,
            Some(&weights),
            SimilarityFitOptions::default(),
        )
        .unwrap();
        assert!(fit.report.root_mean_square_error < 1.5e-5, "{fit:#?}");

        let optimum = weighted_objective(fit.transform, &source, &target, &weights);
        for signed_step in [-1.0_f32, 1.0] {
            let scale_candidate = fit.report.applied_scale as f32 * (1.0 + signed_step * 0.01);
            let (_, rotation, fit_translation) = fit.transform.to_scale_rotation_translation();
            let candidate = proper_similarity(scale_candidate, rotation, fit_translation);
            assert!(optimum <= weighted_objective(candidate, &source, &target, &weights) + 1.0e-10);
        }
    }
}

#[test]
fn deterministic_result_does_not_depend_on_rayon_pool_width() {
    let source = asymmetric_points();
    let target = source
        .iter()
        .map(|&point| {
            proper_similarity(
                1.7,
                Quat::from_rotation_x(0.4) * Quat::from_rotation_z(-0.8),
                Vec3::new(1.0, -2.0, 0.5),
            )
            .transform_point3(point)
        })
        .collect::<Vec<_>>();
    let baseline =
        fit_similarity_correspondences(&source, &target, None, SimilarityFitOptions::default())
            .unwrap();
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| {
            fit_similarity_correspondences(&source, &target, None, SimilarityFitOptions::default())
                .unwrap()
        });
        assert_eq!(result, baseline);
    }
}

#[test]
fn unweighted_similarity_is_stable_across_parallel_threshold_and_pool_widths() {
    let options = SimilarityFitOptions {
        capture_correspondence_provenance: false,
        ..SimilarityFitOptions::default()
    };
    let expected = proper_similarity(
        1.37,
        Quat::from_rotation_y(0.29) * Quat::from_rotation_x(-0.41),
        Vec3::new(0.7, -1.2, 0.35),
    );
    for count in [8_191, 8_192] {
        let source = (0..count)
            .map(|index| {
                let angle = index as f32 * 0.013_579;
                let radius = 0.4 + (index % 113) as f32 * 0.003_1;
                Vec3::new(
                    radius * angle.cos(),
                    radius * angle.sin(),
                    (index % 197) as f32 * 0.002_7 - 0.25,
                )
            })
            .collect::<Vec<_>>();
        let target = source
            .iter()
            .map(|&point| expected.transform_point3(point))
            .collect::<Vec<_>>();
        let baseline =
            fit_similarity_transform_correspondences(&source, &target, None, options).unwrap();
        let full = fit_similarity_correspondences(&source, &target, None, options).unwrap();
        let prepared = PreparedSimilarityTarget::new(&target, None, options.resource_limits)
            .unwrap()
            .fit(&source, options)
            .unwrap();
        assert_eq!(full.transform, baseline);
        assert_eq!(prepared, full);
        assert!(
            source.iter().zip(&target).all(|(&source, &target)| baseline
                .transform_point3(source)
                .distance(target)
                < 2.0e-5)
        );
        for threads in [1, 2, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let result = pool.install(|| {
                fit_similarity_transform_correspondences(&source, &target, None, options).unwrap()
            });
            assert_eq!(result, baseline);
        }
        for point in source.iter().step_by(257) {
            assert!(
                baseline
                    .transform_point3(*point)
                    .distance(expected.transform_point3(*point))
                    < 2.0e-5
            );
        }
    }
}

#[test]
#[ignore = "manual correctness-profile 11-sample exact cold/prepared similarity A/B"]
fn prepared_target_exact_equivalence_ab_distribution() {
    let count = 100_000;
    let source = (0..count)
        .map(|index| {
            let angle = index as f32 * 0.017_453_293;
            let radius = 0.5 + (index % 97) as f32 * 0.003;
            Vec3::new(
                radius * angle.cos(),
                radius * angle.sin(),
                (index % 211) as f32 * 0.002 - 0.2,
            )
        })
        .collect::<Vec<_>>();
    let expected = proper_similarity(
        1.21,
        Quat::from_rotation_y(0.31) * Quat::from_rotation_x(-0.18),
        Vec3::new(0.4, -0.2, 0.7),
    );
    let target = source
        .iter()
        .map(|&point| expected.transform_point3(point))
        .collect::<Vec<_>>();
    let options = SimilarityFitOptions {
        capture_correspondence_provenance: false,
        ..SimilarityFitOptions::default()
    };
    let prepared = PreparedSimilarityTarget::new(&target, None, options.resource_limits).unwrap();
    let mut cold_milliseconds = Vec::new();
    let mut prepared_milliseconds = Vec::new();

    for _ in 0..11 {
        let start = Instant::now();
        let cold = fit_similarity_correspondences(&source, &target, None, options).unwrap();
        cold_milliseconds.push(start.elapsed().as_secs_f64() * 1_000.0);
        let start = Instant::now();
        let warm = prepared.fit(&source, options).unwrap();
        prepared_milliseconds.push(start.elapsed().as_secs_f64() * 1_000.0);
        assert_eq!(cold, warm);
    }
    cold_milliseconds.sort_by(f64::total_cmp);
    prepared_milliseconds.sort_by(f64::total_cmp);
    eprintln!(
        "similarity 11-sample exact A/B cold median={:.3} ms prepared median={:.3} ms ratio={:.2}x",
        cold_milliseconds[5],
        prepared_milliseconds[5],
        cold_milliseconds[5] / prepared_milliseconds[5]
    );
}

fn similarity_transform_error(mesh: &Mesh, actual: Mat4, expected: Mat4) -> (f64, f64) {
    let mut total = 0.0_f64;
    let mut maximum = 0.0_f64;
    for &point in mesh.vertices() {
        let point = Vec3::from(point);
        let error = f64::from(
            actual
                .transform_point3(point)
                .distance(expected.transform_point3(point)),
        );
        total += error;
        maximum = maximum.max(error);
    }
    (total / mesh.vertex_count() as f64, maximum)
}

fn similarity_icp_options(initial_transform: Mat4) -> SimilarityIcpOptions {
    SimilarityIcpOptions {
        initial_transform,
        maximum_iterations: 100,
        maximum_samples: None,
        trim_fraction: 1.0,
        robust_kernel: RobustKernel::None,
        root_mean_square_tolerance: 1.0e-9,
        reflection_handling: ReflectionHandling::ClosestProperRotation,
        ..SimilarityIcpOptions::default()
    }
}

#[test]
fn similarity_icp_recovers_known_scale_rotation_translation_and_cold_prepared_match() {
    let source = primitives::deformed_sphere(1.0, 40, 20).unwrap();
    let expected = proper_similarity(
        1.13,
        Quat::from_rotation_y(0.14) * Quat::from_rotation_x(-0.08),
        Vec3::new(0.16, -0.1, 0.12),
    );
    let target = source.transformed(expected).unwrap();
    let initial = proper_similarity(
        1.08,
        Quat::from_rotation_y(0.11) * Quat::from_rotation_x(-0.05),
        Vec3::new(0.12, -0.07, 0.09),
    );
    let options = similarity_icp_options(initial);
    let cold = register_meshes_similarity(&source, &target, options).unwrap();
    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    let warm = register_mesh_similarity_to_prepared_surface(&source, &prepared, options).unwrap();

    assert_eq!(cold, warm);
    assert!(cold.report.converged(), "{:#?}", cold.report);
    assert!(cold.report.final_root_mean_square_error < 2.5e-3);
    assert!((cold.report.final_scale - 1.13).abs() < 4.0e-3);
    assert!(
        cold.report
            .iterations
            .iter()
            .all(|iteration| iteration.scale_step_log_magnitude.is_finite())
    );
    let (mean, maximum) = similarity_transform_error(&source, cold.transform, expected);
    assert!(mean < 4.0e-3, "mean transform error {mean}");
    assert!(maximum < 1.2e-2, "maximum transform error {maximum}");
    assert_eq!(
        cold.report.final_correspondences.len(),
        source.vertex_count()
    );
    assert!(cold.report.final_correspondences.iter().all(|item| {
        item.target_position_f64
            .iter()
            .all(|value| value.is_finite())
            && (item.target_barycentric_f64.iter().sum::<f64>() - 1.0).abs() < 2.0e-12
    }));
}

#[test]
fn similarity_icp_supports_open_and_non_manifold_triangle_soup_targets() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.3, 0.0, 0.0],
            [0.1, 0.8, 0.0],
            [0.2, 0.1, 0.7],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let expected = proper_similarity(1.4, Quat::from_rotation_z(0.2), Vec3::new(0.3, -0.4, 0.5));
    let transformed = source.transformed(expected).unwrap();
    let non_manifold = Mesh::new(
        transformed.vertices().to_vec(),
        vec![[0, 1, 2], [0, 2, 3], [0, 1, 2], [0, 1, 2]],
    )
    .unwrap();
    assert!(source.topology_report().boundary_edges > 0);
    assert!(non_manifold.topology_report().non_manifold_edges > 0);

    for target in [&transformed, &non_manifold] {
        let result =
            register_meshes_similarity(&source, target, similarity_icp_options(expected)).unwrap();
        assert_eq!(result.report.termination, IcpTermination::ConvergedStep);
        assert!(result.report.final_root_mean_square_error < 2.0e-6);
        assert!((result.report.final_scale - 1.4).abs() < 2.0e-6);
    }
}

#[test]
fn similarity_icp_trimming_and_robust_kernel_reject_outliers_with_provenance() {
    let source_mesh = primitives::deformed_sphere(1.0, 32, 16).unwrap();
    let expected = proper_similarity(
        1.08,
        Quat::from_rotation_y(0.08),
        Vec3::new(0.14, -0.06, 0.1),
    );
    let target = source_mesh.transformed(expected).unwrap();
    let mut points = source_mesh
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
    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    let options = SimilarityIcpOptions {
        initial_transform: proper_similarity(
            1.04,
            Quat::from_rotation_y(0.05),
            Vec3::new(0.1, -0.03, 0.07),
        ),
        maximum_iterations: 100,
        maximum_samples: None,
        trim_fraction: clean_count as f32 / points.len() as f32,
        robust_kernel: RobustKernel::Cauchy { scale: 0.08 },
        root_mean_square_tolerance: 1.0e-9,
        reflection_handling: ReflectionHandling::ClosestProperRotation,
        ..SimilarityIcpOptions::default()
    };
    let result =
        register_points_similarity_to_prepared_surface(&points, &prepared, options).unwrap();

    assert!(result.report.final_rejected_by_trimming >= 79);
    assert_eq!(result.report.final_correspondences.len(), points.len());
    assert_eq!(
        result
            .report
            .final_correspondences
            .iter()
            .filter(|item| item.status == IcpCorrespondenceStatus::RejectedByTrimming)
            .count(),
        result.report.final_rejected_by_trimming
    );
    assert!(
        result
            .report
            .final_correspondences
            .windows(2)
            .all(|items| items[0].source_index < items[1].source_index)
    );
    let (mean, maximum) = similarity_transform_error(&source_mesh, result.transform, expected);
    assert!(mean < 7.0e-3, "mean transform error {mean}");
    assert!(maximum < 2.0e-2, "maximum transform error {maximum}");
}

#[test]
fn similarity_icp_global_scale_bounds_reject_or_clamp_and_report_scale_convergence() {
    let source = primitives::deformed_sphere(1.0, 24, 12).unwrap();
    let expected = proper_similarity(1.3, Quat::IDENTITY, Vec3::new(0.04, -0.03, 0.02));
    let target = source.transformed(expected).unwrap();
    let bounded = SimilarityIcpOptions {
        initial_transform: proper_similarity(1.08, Quat::IDENTITY, Vec3::ZERO),
        maximum_iterations: 30,
        maximum_samples: None,
        trim_fraction: 1.0,
        robust_kernel: RobustKernel::None,
        minimum_scale: 0.8,
        maximum_scale: 1.1,
        root_mean_square_tolerance: 0.0,
        ..SimilarityIcpOptions::default()
    };
    assert!(matches!(
        register_meshes_similarity(&source, &target, bounded),
        Err(SimilarityError::ScaleOutsideBounds {
            minimum: 0.8,
            maximum: 1.1,
            ..
        })
    ));

    let clamped = register_meshes_similarity(
        &source,
        &target,
        SimilarityIcpOptions {
            scale_bound_handling: ScaleBoundHandling::Clamp,
            ..bounded
        },
    )
    .unwrap();
    assert!(clamped.report.scale_clamp_observed);
    assert!(clamped.report.final_scale >= 0.8);
    assert!(clamped.report.final_scale <= 1.1);
    assert!((clamped.report.final_scale - f64::from(1.1_f32)).abs() < 2.0e-7);
    assert!(
        clamped
            .report
            .iterations
            .iter()
            .any(|item| item.scale_was_clamped)
    );
    assert!(clamped.report.iterations.iter().all(|item| {
        (item.scale_step_log_magnitude - item.applied_scale_step.ln().abs()).abs() < 1.0e-15
    }));
}

#[test]
fn similarity_icp_validates_degeneracy_options_extremes_and_resource_limits() {
    let target = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let query = MeshQuery::new(&target);
    let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(0.2, 0.2, 0.1)];
    let limited = SimilarityIcpOptions {
        maximum_samples: None,
        resource_limits: SimilarityIcpResourceLimits {
            maximum_source_points: 3,
            maximum_sampled_points: 3,
            maximum_report_correspondences: 3,
        },
        ..SimilarityIcpOptions::default()
    };
    assert_eq!(
        register_points_similarity_to_surface(&points, &query, limited).unwrap_err(),
        SimilarityError::SourcePointLimitExceeded { count: 4, limit: 3 }
    );
    let report_limited = SimilarityIcpOptions {
        maximum_samples: None,
        resource_limits: SimilarityIcpResourceLimits {
            maximum_source_points: 4,
            maximum_sampled_points: 4,
            maximum_report_correspondences: 3,
        },
        ..SimilarityIcpOptions::default()
    };
    assert_eq!(
        register_points_similarity_to_surface(&points, &query, report_limited).unwrap_err(),
        SimilarityError::ReportLimitExceeded { count: 4, limit: 3 }
    );
    assert!(matches!(
        register_points_similarity_to_surface(
            &points,
            &query,
            SimilarityIcpOptions {
                maximum_iterations: 0,
                ..SimilarityIcpOptions::default()
            }
        ),
        Err(SimilarityError::InvalidOptions(_))
    ));
    for invalid in [f64::NAN, -1.0, f64::INFINITY] {
        assert!(matches!(
            register_points_similarity_to_surface(
                &points,
                &query,
                SimilarityIcpOptions {
                    scale_tolerance: invalid,
                    ..SimilarityIcpOptions::default()
                }
            ),
            Err(SimilarityError::InvalidOptions(_))
        ));
    }
    assert_eq!(
        register_points_similarity_to_surface(
            &points,
            &query,
            SimilarityIcpOptions {
                initial_transform: Mat4::from_scale(Vec3::new(1.0, 2.0, 1.0)),
                ..SimilarityIcpOptions::default()
            }
        )
        .unwrap_err(),
        SimilarityError::InvalidInitialTransform
    );
    let collinear = [Vec3::ZERO, Vec3::X, Vec3::X * 2.0];
    assert!(matches!(
        register_points_similarity_to_surface(
            &collinear,
            &query,
            SimilarityIcpOptions {
                maximum_samples: None,
                trim_fraction: 1.0,
                robust_kernel: RobustKernel::None,
                ..SimilarityIcpOptions::default()
            }
        ),
        Err(SimilarityError::Registration(
            RegistrationError::DegenerateSourceConstraints
        ))
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn similarity_icp_is_bitwise_deterministic_across_thread_widths() {
    let source = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let target = source
        .transformed(proper_similarity(
            1.05,
            Quat::from_rotation_y(0.06),
            Vec3::new(0.08, -0.04, 0.03),
        ))
        .unwrap();
    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    let options = SimilarityIcpOptions {
        initial_transform: proper_similarity(
            1.03,
            Quat::from_rotation_y(0.04),
            Vec3::new(0.05, -0.02, 0.02),
        ),
        maximum_samples: Some(700),
        trim_fraction: 0.87,
        robust_kernel: RobustKernel::Huber { delta: 0.04 },
        reflection_handling: ReflectionHandling::ClosestProperRotation,
        ..SimilarityIcpOptions::default()
    };
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                register_mesh_similarity_to_prepared_surface(&source, &prepared, options).unwrap()
            })
    };
    assert_eq!(run(1), run(2));
    assert_eq!(run(1), run(4));
}
