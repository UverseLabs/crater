//! `PointToPlaneSolve::V2CentredRows`: the versioned point-to-plane solve
//! about the weighted source mean. It meets the version 1 fixture's
//! tolerances, is exact under power-of-two scaling, and converges far from
//! the origin where version 1's world-origin system is rank deficient.

use crater::registration::{
    PointToPlaneIcpOptions, PointToPlaneIcpResult, PointToPlaneNormalPolicy, PointToPlaneSolve,
    PreparedRegistrationSurface, RegistrationResult, RigidIcpOptions, RobustKernel,
    register_points_point_to_plane_prepared, register_points_to_prepared_surface,
};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};

/// The ellipsoid of `registration_modes.rs` with analytic vertex normals,
/// scaled by `scale` and then translated by `offset` (each f32-rounded).
fn ellipsoid(scale: f32, offset: Vec3) -> Mesh {
    let mesh = primitives::deformed_sphere(1.0, 40, 24).unwrap();
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let local = mesh
        .vertices()
        .iter()
        .map(|&point| Vec3::from(point) * axes)
        .collect::<Vec<_>>();
    let normals = local
        .iter()
        .map(|&point| (point / (axes * axes)).normalize().to_array())
        .collect();
    let vertices = local
        .iter()
        .map(|&point| (point * scale + offset).to_array())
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

/// The fixture's pose, about the local origin.
fn local_pose() -> Mat4 {
    Mat4::from_rotation_translation(
        Quat::from_rotation_x(0.025) * Quat::from_rotation_z(-0.018),
        Vec3::new(0.025, -0.018, 0.02),
    )
}

/// The fixture's source: the unit ellipsoid's vertices under the inverse
/// pose, scaled by `scale` and translated by `offset`.
fn source(scale: f32, offset: Vec3) -> Vec<Vec3> {
    let unit = ellipsoid(1.0, Vec3::ZERO);
    let inverse = local_pose().inverse();
    unit.vertices()
        .iter()
        .map(|&point| inverse.transform_point3(Vec3::from(point)) * scale + offset)
        .collect()
}

fn rigid(scale: f64, robust_kernel: RobustKernel) -> RigidIcpOptions {
    RigidIcpOptions {
        maximum_iterations: 30,
        maximum_samples: None,
        trim_fraction: 1.0,
        robust_kernel,
        translation_tolerance: 1.0e-7 * scale,
        rotation_tolerance_radians: 1.0e-7,
        root_mean_square_tolerance: 1.0e-7 * scale,
        ..RigidIcpOptions::default()
    }
}

fn options(
    solve: PointToPlaneSolve,
    rigid: RigidIcpOptions,
    normal_policy: PointToPlaneNormalPolicy,
) -> PointToPlaneIcpOptions {
    PointToPlaneIcpOptions {
        rigid,
        normal_policy,
        solve,
        maximum_rotation_step_radians: 0.2,
        ..PointToPlaneIcpOptions::default()
    }
}

fn register(
    source: &[Vec3],
    target: &Mesh,
    options: PointToPlaneIcpOptions,
) -> RegistrationResult<PointToPlaneIcpResult> {
    let prepared = PreparedRegistrationSurface::new(target).unwrap();
    register_points_point_to_plane_prepared(source, &prepared, options)
}

fn rms_mapping(source: &[Vec3], target: &Mesh, transform: Mat4) -> f64 {
    (source
        .iter()
        .zip(target.vertices())
        .map(|(&source, &target)| {
            f64::from(
                transform
                    .transform_point3(source)
                    .distance_squared(Vec3::from(target)),
            )
        })
        .sum::<f64>()
        / source.len() as f64)
        .sqrt()
}

#[test]
fn version_one_stays_the_default() {
    assert_eq!(
        PointToPlaneIcpOptions::default().solve,
        PointToPlaneSolve::V1WorldOrigin
    );
    let target = ellipsoid(1.0, Vec3::ZERO);
    let source = source(1.0, Vec3::ZERO);
    let rigid = rigid(1.0, RobustKernel::None);
    let policy = PointToPlaneNormalPolicy::RequireVertexNormals;
    let default = register(
        &source,
        &target,
        PointToPlaneIcpOptions {
            rigid,
            normal_policy: policy,
            maximum_rotation_step_radians: 0.2,
            ..PointToPlaneIcpOptions::default()
        },
    )
    .unwrap();
    let explicit = register(
        &source,
        &target,
        options(PointToPlaneSolve::V1WorldOrigin, rigid, policy),
    )
    .unwrap();
    assert_eq!(default, explicit);
}

/// Version 2 meets every tolerance of
/// `point_to_plane_uses_prepared_vertex_normals_and_improves_the_pose`, is
/// deterministic and serial/parallel identical, and lands within the f32
/// resolution of version 1's pose.
#[test]
fn version_two_meets_the_version_one_fixture_tolerances() {
    let target = ellipsoid(1.0, Vec3::ZERO);
    let source = source(1.0, Vec3::ZERO);
    let prepared = PreparedRegistrationSurface::new(&target).unwrap();
    let rigid = rigid(1.0, RobustKernel::None);
    let policy = PointToPlaneNormalPolicy::RequireVertexNormals;
    let v2 = options(PointToPlaneSolve::V2CentredRows, rigid, policy);
    let result = register_points_point_to_plane_prepared(&source, &prepared, v2).unwrap();
    let repeated = register_points_point_to_plane_prepared(&source, &prepared, v2).unwrap();
    assert_eq!(result, repeated);
    let serial = register_points_point_to_plane_prepared(
        &source,
        &prepared,
        PointToPlaneIcpOptions {
            parallel_correspondence_search: false,
            ..v2
        },
    )
    .unwrap();
    assert_eq!(result, serial);
    let point_to_point = register_points_to_prepared_surface(&source, &prepared, rigid).unwrap();
    let initial_error = rms_mapping(&source, &target, Mat4::IDENTITY);
    let final_error = rms_mapping(&source, &target, result.transform);
    let point_to_point_error = rms_mapping(&source, &target, point_to_point.transform);
    assert!(final_error < 2.0e-4, "final error {final_error}");
    assert!(final_error < initial_error);
    assert!(result.final_root_mean_square_plane_error < 2.0e-5);
    assert!(final_error < point_to_point_error);
    assert!(result.iterations.len() < point_to_point.report.iterations.len());
    assert_eq!(result.final_correspondences.len(), source.len());

    let v1 = register_points_point_to_plane_prepared(
        &source,
        &prepared,
        options(PointToPlaneSolve::V1WorldOrigin, rigid, policy),
    )
    .unwrap();
    let v1_error = rms_mapping(&source, &target, v1.transform);
    let difference = (result.transform - v1.transform)
        .to_cols_array()
        .iter()
        .fold(0.0_f32, |largest, value| largest.max(value.abs()));
    eprintln!(
        "v2 error {final_error:e} ({} iterations), v1 error {v1_error:e} ({} iterations), \
         largest matrix difference {difference:e}",
        result.iterations.len(),
        v1.iterations.len()
    );
    assert!(difference < 1.0e-5, "difference {difference}");
    assert!(final_error <= v1_error * 1.01 + 1.0e-7);

    // A robust kernel and geometric face normals converge as well.
    for (kernel, policy) in [
        (
            RobustKernel::Huber { delta: 0.05 },
            PointToPlaneNormalPolicy::RequireVertexNormals,
        ),
        (RobustKernel::None, PointToPlaneNormalPolicy::GeometricFaces),
        (
            RobustKernel::Cauchy { scale: 0.05 },
            PointToPlaneNormalPolicy::PreferVertexNormals,
        ),
    ] {
        let result = register_points_point_to_plane_prepared(
            &source,
            &prepared,
            options(
                PointToPlaneSolve::V2CentredRows,
                self::rigid(1.0, kernel),
                policy,
            ),
        )
        .unwrap();
        let error = rms_mapping(&source, &target, result.transform);
        eprintln!("{kernel:?} {policy:?}: error {error:e}");
        assert!(error < 2.0e-3, "{kernel:?} {policy:?}: error {error}");
    }
}

/// Scaling the problem (geometry, length tolerances and the robust kernel)
/// by a power of two scales version 2's result bit for bit.
#[test]
fn version_two_is_exact_under_power_of_two_scaling() {
    let policy = PointToPlaneNormalPolicy::RequireVertexNormals;
    let solve = |exponent: i32, kernel: fn(f64) -> RobustKernel| {
        let scale = 2.0_f32.powi(exponent);
        let target = ellipsoid(scale, Vec3::ZERO);
        let source = source(scale, Vec3::ZERO);
        let rigid = rigid(f64::from(scale), kernel(f64::from(scale)));
        register(
            &source,
            &target,
            options(PointToPlaneSolve::V2CentredRows, rigid, policy),
        )
        .unwrap()
    };
    let kernels: [fn(f64) -> RobustKernel; 2] = [
        |_| RobustKernel::None,
        |scale| RobustKernel::Huber {
            delta: 0.01 * scale,
        },
    ];
    for kernel in kernels {
        let unit = solve(0, kernel);
        for exponent in [-24, -7, -1, 1, 9, 24] {
            let scale = 2.0_f32.powi(exponent);
            let scaled = solve(exponent, kernel);
            let mut expected = unit.transform;
            expected.w_axis = (unit.transform.w_axis.truncate() * scale).extend(1.0);
            assert_eq!(
                scaled.transform.to_cols_array().map(f32::to_bits),
                expected.to_cols_array().map(f32::to_bits),
                "2^{exponent}"
            );
            assert_eq!(scaled.termination, unit.termination, "2^{exponent}");
            assert_eq!(scaled.iterations.len(), unit.iterations.len());
            assert_eq!(
                scaled.final_root_mean_square_plane_error.to_bits(),
                (unit.final_root_mean_square_plane_error * f64::from(scale)).to_bits(),
                "2^{exponent}"
            );
        }
    }
}

/// The fixture translated far from the origin: version 2 recovers the pose
/// to the f32 resolution of the translated input at every offset (its error
/// stays within twice that of the exact pose on the rounded input); version
/// 1 fails (rank deficient or outside the trust region) or lands well off
/// from about 1000 extents away.
#[test]
fn version_two_converges_far_from_the_origin() {
    let policy = PointToPlaneNormalPolicy::RequireVertexNormals;
    for scale in [1.0_f32, 1.0e-3, 1.0e3] {
        for offset in [0.0_f32, 1.0e2, 1.0e3, 1.0e4, 1.0e5] {
            let offset = Vec3::new(offset, -0.75 * offset, 0.5 * offset) * scale;
            let target = ellipsoid(scale, offset);
            let source = source(scale, offset);
            let expected = Mat4::from_translation(offset)
                * Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::from_mat4(&local_pose()),
                    local_pose().w_axis.truncate() * scale,
                )
                * Mat4::from_translation(-offset);
            let floor = rms_mapping(&source, &target, expected);
            let rigid = rigid(f64::from(scale), RobustKernel::None);
            let v2 = register(
                &source,
                &target,
                options(PointToPlaneSolve::V2CentredRows, rigid, policy),
            )
            .unwrap();
            let v1 = register(
                &source,
                &target,
                options(PointToPlaneSolve::V1WorldOrigin, rigid, policy),
            );
            let error = rms_mapping(&source, &target, v2.transform);
            let v1_error = v1
                .as_ref()
                .map(|result| rms_mapping(&source, &target, result.transform));
            eprintln!(
                "scale {scale:e} offset {:e}: floor {:e}, v2 {:e} ({} iterations), v1 {:?}",
                offset.length(),
                floor / f64::from(scale),
                error / f64::from(scale),
                v2.iterations.len(),
                v1_error.map(|error| error / f64::from(scale)),
            );
            assert!(
                error <= 2.0e-4 * f64::from(scale) + 2.0 * floor,
                "scale {scale} offset {offset}: error {error}, floor {floor}"
            );
            // Version 1 (rows about the world origin, rotation about it)
            // fails or lands well off from about 1000 extents away.
            if offset.length() >= 1.0e3 * scale {
                assert!(
                    !matches!(v1_error, Ok(v1) if v1 <= 2.0 * error),
                    "scale {scale} offset {offset}: version 1 {v1_error:?}"
                );
            }
        }
    }
}
