#![cfg(feature = "gpu-core")]
//! GPU point-to-plane ICP against `register_points_point_to_plane_prepared`.
//! Run native `screen` builds with `CRATER_ICP_FUSED=0|1` for either iteration path and with
//! `CRATER_GPU_LIMITS=webgpu-default`.

use crater::gpu_asset::{GpuMeshAssetError, GpuMeshDevice};
use crater::gpu_registration::{GpuPointToPlaneIcpResult, GpuRegistrationError};
use crater::registration::{
    PointToPlaneIcpOptions, PointToPlaneIcpResult, PointToPlaneNormalPolicy, PointToPlaneSolve,
    PreparedRegistrationSurface, RegistrationError, RigidIcpOptions, RobustKernel,
    register_points_point_to_plane_prepared,
};
use crater::{Mat4, Mesh, MeshAttributes, Quat, Vec3, primitives};

/// Rotation angle between two rigid transforms. `Quat::angle_between` takes
/// an f32 `acos` near 1, where one rounding already reads as 6.9e-4 rad.
fn rotation_between(a: &Mat4, b: &Mat4) -> f32 {
    let q = Quat::from_mat4(a).normalize().conjugate() * Quat::from_mat4(b).normalize();
    2.0 * q.xyz().length().atan2(q.w.abs())
}

fn device() -> Option<GpuMeshDevice> {
    match pollster::block_on(GpuMeshDevice::request()) {
        Ok(device) => Some(device),
        Err(GpuMeshAssetError::AdapterUnavailable) => None,
        Err(error) => panic!("unexpected GPU initialization failure: {error}"),
    }
}

/// A deformed sphere stretched into an ellipsoid, with its analytic
/// ellipsoid normals as vertex normals.
fn ellipsoid(segments: u32, rings: u32) -> Mesh {
    let mesh = primitives::deformed_sphere(1.0, segments, rings).unwrap();
    let axes = Vec3::new(1.4, 0.75, 1.1);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) * axes).to_array())
        .collect();
    let normals = vertices
        .iter()
        .map(|&p| (Vec3::from(p) / (axes * axes)).normalize().to_array())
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

fn moved(points: &[[f32; 3]], degrees: f32, offset: Vec3) -> Vec<Vec3> {
    let transform = Mat4::from_rotation_translation(
        Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), degrees.to_radians()),
        offset,
    );
    points
        .iter()
        .map(|&p| transform.transform_point3(Vec3::from(p)))
        .collect()
}

fn run_both(
    device: &GpuMeshDevice,
    target: &Mesh,
    source: &[Vec3],
    options: PointToPlaneIcpOptions,
) -> (
    Result<PointToPlaneIcpResult, RegistrationError>,
    Result<GpuPointToPlaneIcpResult, GpuRegistrationError>,
) {
    let prepared = PreparedRegistrationSurface::new(target).unwrap();
    let cpu = register_points_point_to_plane_prepared(source, &prepared, options);
    let query = device.prepare_mesh_query(target).unwrap();
    let gpu = query
        .prepare_point_to_plane_icp(target.attributes().normals.as_deref(), source, options)
        .and_then(|mut icp| pollster::block_on(icp.run()));
    (cpu, gpu)
}

/// `step_tolerance`: agreement of the first iterations' steps relative to
/// the first step (pose differences carry over in absolute terms), times
/// `growth` per later iteration. Geometric normals at edges and
/// vertices depend on which of the equidistant triangles f32 or f64
/// distances choose, so faceted targets differ more per iteration (and
/// converge to the same pose).
fn compare(
    name: &str,
    cpu: &PointToPlaneIcpResult,
    gpu: &GpuPointToPlaneIcpResult,
    step_tolerance: f64,
    growth: f64,
) {
    let angle = rotation_between(&cpu.transform, &gpu.transform);
    let offset = (cpu.transform.w_axis - gpu.transform.w_axis).length();
    eprintln!(
        "{name}: cpu {} it {:?} rms {:.4e}, gpu {} it {:?} rms {:.4e}; angle {angle:.2e} offset {offset:.2e}",
        cpu.iterations.len(),
        cpu.termination,
        cpu.final_root_mean_square_plane_error,
        gpu.iterations.len(),
        gpu.termination,
        gpu.final_root_mean_square_plane_error,
    );
    assert!(
        angle <= 2.0e-4 && offset <= 2.0e-4,
        "{name}: transforms differ"
    );
    assert_eq!(cpu.termination, gpu.termination, "{name}: termination");
    assert_eq!(
        cpu.iterations.len(),
        gpu.iterations.len(),
        "{name}: iterations"
    );
    assert_eq!(cpu.sampled_point_count, gpu.sampled_point_count, "{name}");
    assert_eq!(cpu.source_point_count, gpu.source_point_count, "{name}");
    let close = |a: f64, b: f64| (a - b).abs() <= 1.0e-3 * a.abs().max(1.0e-6) + 1.0e-6;
    assert!(
        close(
            cpu.final_root_mean_square_plane_error,
            gpu.final_root_mean_square_plane_error
        ),
        "{name}: final rms"
    );
    let first = &cpu.iterations[0];
    for (index, (c, g)) in cpu.iterations.iter().zip(&gpu.iterations).take(3).enumerate() {
        let step_tolerance = step_tolerance * growth.powi(index as i32);
        let near = |a: f64, b: f64| {
            (a - b).abs() <= step_tolerance.max(1.0e-3) * a.abs().max(1.0e-6) + 1.0e-6
        };
        // Where vertex normals are missing around some vertices, which of
        // two equidistant triangles a sample takes can decide whether it has
        // a normal at all; likewise at a spike's base vertex, which the
        // zero-area spike (no geometric normal) shares with the surface.
        let slack = if name.starts_with("holes-require") || name.starts_with("spikes") {
            3
        } else {
            0
        };
        let counts = |a: usize, b: usize| a.abs_diff(b) <= slack;
        assert!(counts(c.distance_candidates, g.distance_candidates), "{name}: {c:?} {g:?}");
        assert!(
            counts(c.retained_correspondences, g.retained_correspondences),
            "{name}: {c:?} {g:?}"
        );
        assert!(counts(c.rejected_by_distance, g.rejected_by_distance), "{name}");
        assert!(counts(c.rejected_by_trimming, g.rejected_by_trimming), "{name}");
        assert_eq!(
            c.zero_weight_correspondences, g.zero_weight_correspondences,
            "{name}"
        );
        assert!(
            near(c.root_mean_square_error_before, g.root_mean_square_error_before),
            "{name}: iteration rms {c:?} {g:?}"
        );
        assert!(
            near(c.root_mean_square_error_after, g.root_mean_square_error_after),
            "{name}: iteration rms after {c:?} {g:?}"
        );
        assert!(
            (c.translation_step - g.translation_step).abs()
                <= step_tolerance * first.translation_step + 1.0e-6,
            "{name}: translation step {c:?} {g:?}"
        );
        assert!(
            (c.rotation_step_radians - g.rotation_step_radians).abs()
                <= step_tolerance * first.rotation_step_radians + 1.0e-6,
            "{name}: rotation step {c:?} {g:?}"
        );
    }
}

fn options(rigid: RigidIcpOptions, policy: PointToPlaneNormalPolicy) -> PointToPlaneIcpOptions {
    PointToPlaneIcpOptions {
        rigid,
        normal_policy: policy,
        ..PointToPlaneIcpOptions::default()
    }
}

#[test]
fn gpu_point_to_plane_icp_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let target = ellipsoid(96, 64);
    let plain = primitives::deformed_sphere(1.0, 96, 64).unwrap();
    let source = moved(target.vertices(), 5.0, Vec3::new(0.04, -0.03, 0.02));
    let plain_source = moved(plain.vertices(), 5.0, Vec3::new(0.04, -0.03, 0.02));
    let defaults = RigidIcpOptions::default();
    // Faceted targets fit the moved vertices exactly, so the residual falls
    // to the coordinates' f32 noise (about 1e-7 at unit size), where the
    // default 1e-7 RMS tolerance would decide the stopping iteration by
    // rounding; a tolerance above that noise keeps it deterministic.
    let exact_fit = RigidIcpOptions {
        root_mean_square_tolerance: 1.0e-6,
        ..defaults
    };
    let cases = [
        (
            "vertex-normals-default",
            &target,
            &source,
            options(defaults, PointToPlaneNormalPolicy::RequireVertexNormals),
        ),
        (
            "prefer-default",
            &target,
            &source,
            options(defaults, PointToPlaneNormalPolicy::PreferVertexNormals),
        ),
        (
            "geometric-default",
            &target,
            &source,
            options(exact_fit, PointToPlaneNormalPolicy::GeometricFaces),
        ),
        (
            "prefer-falls-back-to-geometric",
            &plain,
            &plain_source,
            options(exact_fit, PointToPlaneNormalPolicy::PreferVertexNormals),
        ),
        (
            "all-samples-no-trim-converged-step",
            &target,
            &source,
            options(
                RigidIcpOptions {
                    maximum_samples: None,
                    trim_fraction: 1.0,
                    robust_kernel: RobustKernel::None,
                    translation_tolerance: 1.0e-4,
                    rotation_tolerance_radians: 1.0e-4,
                    ..defaults
                },
                PointToPlaneNormalPolicy::RequireVertexNormals,
            ),
        ),
        (
            "cauchy-gated-trimmed",
            &target,
            &source,
            options(
                RigidIcpOptions {
                    maximum_samples: Some(3000),
                    maximum_correspondence_distance: 0.08,
                    trim_fraction: 0.75,
                    robust_kernel: RobustKernel::Cauchy { scale: 0.02 },
                    ..defaults
                },
                PointToPlaneNormalPolicy::PreferVertexNormals,
            ),
        ),
        (
            "converged-error",
            &target,
            &source,
            options(
                RigidIcpOptions {
                    root_mean_square_tolerance: 1.0e-3,
                    ..defaults
                },
                PointToPlaneNormalPolicy::GeometricFaces,
            ),
        ),
        (
            "damped-chunked",
            &target,
            &source,
            PointToPlaneIcpOptions {
                damping: 1.0e-3,
                ..options(
                    RigidIcpOptions {
                        maximum_iterations: 90,
                        translation_tolerance: 0.0,
                        rotation_tolerance_radians: 0.0,
                        root_mean_square_tolerance: 0.0,
                        ..defaults
                    },
                    PointToPlaneNormalPolicy::RequireVertexNormals,
                )
            },
        ),
    ];
    for (name, target, source, options) in cases {
        let (cpu, gpu) = run_both(&device, target, source, options);
        let faceted = options.normal_policy == PointToPlaneNormalPolicy::GeometricFaces
            || std::ptr::eq(target, &plain);
        let (step_tolerance, growth) = if faceted { (2.0e-3, 10.0) } else { (1.0e-3, 1.0) };
        compare(name, &cpu.unwrap(), &gpu.unwrap(), step_tolerance, growth);
    }
}

#[test]
fn gpu_point_to_plane_icp_matches_cpu_at_high_valence_poles() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Poles of 320 triangles: more visits than TIE_FLAT_VISITS, so the
    // closest-triangle ties spread the workgroup's visits over all its
    // threads (`gpu_registration_ties.wgsl`). Every vertex is a sample, the
    // poles included.
    let target = ellipsoid(320, 24);
    let source = moved(target.vertices(), 4.0, Vec3::new(0.03, -0.02, 0.02));
    let all = RigidIcpOptions {
        maximum_samples: None,
        root_mean_square_tolerance: 1.0e-6,
        ..RigidIcpOptions::default()
    };
    for (name, policy) in [
        ("poles-vertex-normals", PointToPlaneNormalPolicy::RequireVertexNormals),
        ("poles-geometric", PointToPlaneNormalPolicy::GeometricFaces),
    ] {
        let (cpu, gpu) = run_both(&device, &target, &source, options(all, policy));
        let faceted = policy == PointToPlaneNormalPolicy::GeometricFaces;
        let (step_tolerance, growth) = if faceted { (2.0e-3, 10.0) } else { (1.0e-3, 1.0) };
        compare(name, &cpu.unwrap(), &gpu.unwrap(), step_tolerance, growth);
    }
}

#[test]
fn gpu_point_to_plane_icp_off_origin_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Centered accumulation keeps the solve accurate away from the origin.
    let offset = Vec3::new(30.0, -20.0, 12.0);
    let base = ellipsoid(80, 48);
    let vertices = base
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) + offset).to_array())
        .collect::<Vec<_>>();
    let target = Mesh::new_with_attributes(
        vertices,
        base.triangles().to_vec(),
        base.attributes().clone(),
        None,
    )
    .unwrap();
    let source = moved(target.vertices(), 0.0, Vec3::ZERO)
        .into_iter()
        .map(|p| {
            let rotation = Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 0.06);
            rotation * (p - offset) + offset + Vec3::new(0.03, 0.02, -0.02)
        })
        .collect::<Vec<_>>();
    // Fixed iterations: step convergence at 1e-5 sits at the f32 noise of
    // coordinates near 40, so the stopping iteration may differ there.
    let (cpu, gpu) = run_both(
        &device,
        &target,
        &source,
        options(
            RigidIcpOptions {
                maximum_iterations: 25,
                translation_tolerance: 0.0,
                rotation_tolerance_radians: 0.0,
                root_mean_square_tolerance: 0.0,
                ..RigidIcpOptions::default()
            },
            PointToPlaneNormalPolicy::RequireVertexNormals,
        ),
    );
    let (cpu, gpu) = (cpu.unwrap(), gpu.unwrap());
    // The pose at the data: rotation and the mapped offset point (the
    // translation alone carries the rotation's lever arm of |offset|).
    let angle = rotation_between(&cpu.transform, &gpu.transform);
    let at_data = (cpu.transform.transform_point3(offset) - gpu.transform.transform_point3(offset))
        .length();
    eprintln!(
        "off-origin: angle {angle:.2e} at data {at_data:.2e} rms {:.4e} / {:.4e}",
        cpu.final_root_mean_square_plane_error, gpu.final_root_mean_square_plane_error
    );
    assert!(angle <= 2.0e-5 && at_data <= 2.0e-5, "off-origin: poses differ");
    assert_eq!(cpu.termination, gpu.termination);
    assert_eq!(cpu.iterations.len(), gpu.iterations.len());
    // f32 coordinates near 40 carry about 4e-6 of noise per distance.
    for (index, (c, g)) in cpu.iterations.iter().zip(&gpu.iterations).take(3).enumerate() {
        assert_eq!(c.retained_correspondences, g.retained_correspondences);
        let relative = (c.root_mean_square_error_before - g.root_mean_square_error_before).abs()
            / c.root_mean_square_error_before;
        let limit = if index == 0 { 1.0e-3 } else { 1.0e-2 };
        assert!(relative <= limit, "off-origin: iteration rms {c:?} {g:?}");
    }
}

#[test]
fn gpu_point_to_plane_icp_reports_cpu_errors() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let plain = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let plain_source = moved(plain.vertices(), 3.0, Vec3::new(0.02, 0.0, 0.01));
    let target = ellipsoid(48, 32);
    let source = moved(target.vertices(), 6.0, Vec3::new(0.04, -0.03, 0.02));
    // A flat grid: every normal is +z, the normal equations have rank 3.
    let mut grid = Vec::new();
    let mut triangles = Vec::new();
    for y in 0..20u32 {
        for x in 0..20u32 {
            grid.push([x as f32 * 0.1, y as f32 * 0.1, 0.0]);
            if x < 19 && y < 19 {
                let i = y * 20 + x;
                triangles.push([i, i + 1, i + 21]);
                triangles.push([i, i + 21, i + 20]);
            }
        }
    }
    let flat = Mesh::new(grid, triangles).unwrap();
    let flat_source = moved(flat.vertices(), 2.0, Vec3::new(0.01, 0.01, 0.02));
    let far = moved(target.vertices(), 0.0, Vec3::new(9.0, 0.0, 0.0));
    let defaults = RigidIcpOptions::default();
    let cases = [
        (
            "missing-vertex-normals",
            &plain,
            &plain_source,
            options(defaults, PointToPlaneNormalPolicy::RequireVertexNormals),
        ),
        (
            "trust-region",
            &target,
            &source,
            PointToPlaneIcpOptions {
                maximum_rotation_step_radians: 1.0e-3,
                ..options(defaults, PointToPlaneNormalPolicy::RequireVertexNormals)
            },
        ),
        (
            "translation-trust-region",
            &target,
            &source,
            PointToPlaneIcpOptions {
                maximum_translation_step: 1.0e-3,
                ..options(defaults, PointToPlaneNormalPolicy::GeometricFaces)
            },
        ),
        (
            "flat-degenerate",
            &flat,
            &flat_source,
            options(defaults, PointToPlaneNormalPolicy::GeometricFaces),
        ),
        (
            "gated",
            &target,
            &far,
            options(
                RigidIcpOptions {
                    maximum_correspondence_distance: 0.5,
                    ..defaults
                },
                PointToPlaneNormalPolicy::GeometricFaces,
            ),
        ),
    ];
    for (name, target, source, options) in cases {
        let (cpu, gpu) = run_both(&device, target, source, options);
        let cpu = cpu.expect_err(name);
        match gpu {
            Err(GpuRegistrationError::Registration(error)) => assert_eq!(error, cpu, "{name}"),
            other => panic!("{name}: expected {cpu:?}, got {other:?}"),
        }
    }
    // Identical points stop at once on the identity, as on the CPU.
    let exact: Vec<Vec3> = plain.vertices().iter().map(|&p| Vec3::from(p)).collect();
    let (cpu, gpu) = run_both(
        &device,
        &plain,
        &exact,
        options(
            RigidIcpOptions {
                maximum_samples: None,
                trim_fraction: 1.0,
                robust_kernel: RobustKernel::None,
                ..defaults
            },
            PointToPlaneNormalPolicy::GeometricFaces,
        ),
    );
    let (cpu, gpu) = (cpu.unwrap(), gpu.unwrap());
    assert_eq!(cpu.transform, Mat4::IDENTITY);
    assert_eq!(gpu.transform, Mat4::IDENTITY);
    assert_eq!(cpu.termination, gpu.termination);
    assert_eq!(cpu.iterations.len(), gpu.iterations.len());
    // Vertex normals of another mesh (not one per query vertex) are rejected.
    let other = primitives::deformed_sphere(1.0, 40, 24).unwrap();
    let query = device.prepare_mesh_query(&other).unwrap();
    assert!(matches!(
        query.prepare_point_to_plane_icp(
            target.attributes().normals.as_deref(),
            &source,
            PointToPlaneIcpOptions::default()
        ),
        Err(GpuRegistrationError::Registration(RegistrationError::InvalidOptions(_)))
    ));
}

/// Scaled by `scale` about the origin.
fn scaled(mesh: &Mesh, scale: f32) -> Mesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) * scale).to_array())
        .collect();
    Mesh::new_with_attributes(vertices, mesh.triangles().to_vec(), mesh.attributes().clone(), None)
        .unwrap()
}

#[test]
fn gpu_point_to_plane_icp_is_scale_invariant() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // The f32 pivot guard is relative to the equilibrated matrix, so objects
    // thousands of units across behave as the unit object does. Absolute
    // tolerances scale with the object: f32 coordinates resolve about 1e-7
    // of the extent, so a fixed 1e-5 translation tolerance is unreachable
    // on the GPU from about 100 units on (the run then ends at the
    // iteration limit).
    let base = primitives::deformed_sphere(1.0, 64, 48).unwrap();
    for scale in [1.0f32, 100.0, 1000.0, 3000.0, 10000.0] {
        let target = scaled(&base, scale);
        let source = moved(target.vertices(), 3.0, Vec3::splat(0.02 * scale));
        let (cpu, gpu) = run_both(
            &device,
            &target,
            &source,
            options(
                RigidIcpOptions {
                    translation_tolerance: 1.0e-5 * f64::from(scale),
                    root_mean_square_tolerance: 1.0e-7 * f64::from(scale),
                    ..RigidIcpOptions::default()
                },
                PointToPlaneNormalPolicy::GeometricFaces,
            ),
        );
        let (cpu, gpu) = (cpu.unwrap(), gpu.unwrap_or_else(|e| panic!("scale {scale}: {e}")));
        let angle = rotation_between(&cpu.transform, &gpu.transform);
        let offset = (cpu.transform.w_axis - gpu.transform.w_axis).length() / scale;
        eprintln!(
            "scale {scale}: cpu {} {:?}, gpu {} {:?}, angle {angle:.2e} offset/scale {offset:.2e}",
            cpu.iterations.len(),
            cpu.termination,
            gpu.iterations.len(),
            gpu.termination
        );
        assert!(angle <= 2.0e-4 && offset <= 2.0e-4, "scale {scale}: poses differ");
        assert_eq!(cpu.termination, gpu.termination, "scale {scale}");
        assert_eq!(cpu.iterations.len(), gpu.iterations.len(), "scale {scale}");
        let relative = (cpu.final_root_mean_square_plane_error
            - gpu.final_root_mean_square_plane_error)
            .abs()
            / scale as f64;
        assert!(relative <= 1.0e-5, "scale {scale}: final rms");
    }
}

#[test]
fn gpu_point_to_plane_icp_follows_a_refit() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    // Prepared on one shape, refitted to another with the same topology:
    // geometric normals come from the live positions, before and after
    // preparing the registration.
    let original = primitives::deformed_sphere(1.0, 48, 32).unwrap();
    let refitted_positions: Vec<[f32; 3]> = original
        .vertices()
        .iter()
        .map(|&p| (Vec3::from(p) * Vec3::new(1.3, 0.8, 1.1)).to_array())
        .collect();
    let refitted = Mesh::new(refitted_positions.clone(), original.triangles().to_vec()).unwrap();
    let source = moved(refitted.vertices(), 4.0, Vec3::new(0.03, -0.02, 0.01));
    let options = options(
        RigidIcpOptions::default(),
        PointToPlaneNormalPolicy::GeometricFaces,
    );
    let prepared = PreparedRegistrationSurface::new(&refitted).unwrap();
    let cpu = register_points_point_to_plane_prepared(&source, &prepared, options).unwrap();
    // Refit, then prepare.
    let mut query = device.prepare_refittable_mesh_query(&original).unwrap();
    query.update_positions(&refitted_positions).unwrap();
    let mut icp = query
        .query()
        .prepare_point_to_plane_icp(None, &source, options)
        .unwrap();
    let after = pollster::block_on(icp.run()).unwrap();
    compare("refit-then-prepare", &cpu, &after, 5.0e-3, 4.0);
    // Prepare, then refit: the run reads the refitted geometry.
    let mut query = device.prepare_refittable_mesh_query(&original).unwrap();
    let mut icp = query
        .query()
        .prepare_point_to_plane_icp(None, &source, options)
        .unwrap();
    query.update_positions(&refitted_positions).unwrap();
    let before = pollster::block_on(icp.run()).unwrap();
    compare("prepare-then-refit", &cpu, &before, 5.0e-3, 4.0);
}

/// The ellipsoid with every triangle split around a sliver: a vertex 1e-5 of
/// the opposite height off each first edge's midpoint gives two regular
/// triangles and a needle on that edge; every fourth edge also gets a
/// zero-area triangle (a, b, a).
fn needle_ellipsoid() -> Mesh {
    let base = ellipsoid(48, 32);
    let normals = base.attributes().normals.clone().unwrap();
    let mut vertices = base.vertices().to_vec();
    let mut vertex_normals = normals.clone();
    let mut triangles = Vec::new();
    for (index, &[a, b, c]) in base.triangles().iter().enumerate() {
        let (pa, pb, pc) = (
            Vec3::from(vertices[a as usize]),
            Vec3::from(vertices[b as usize]),
            Vec3::from(vertices[c as usize]),
        );
        let middle = (pa + pb) * 0.5;
        let m = vertices.len() as u32;
        vertices.push((middle + (pc - middle) * 1.0e-5).to_array());
        vertex_normals.push(
            (Vec3::from(normals[a as usize]) + Vec3::from(normals[b as usize]))
                .normalize()
                .to_array(),
        );
        triangles.push([a, m, c]);
        triangles.push([m, b, c]);
        triangles.push([a, b, m]);
        // Zero-area facets with each pair of corners repeated.
        match index % 8 {
            0 => triangles.push([a, b, a]),
            2 => triangles.push([a, b, b]),
            4 => triangles.push([a, a, c]),
            _ => {}
        }
    }
    Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: Some(vertex_normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap()
}

/// The ellipsoid with zero-area spikes at every eighth vertex v: exactly
/// collinear distinct vertices (v, v + h, v + 2h along the outward dominant
/// axis, exact in f32) and a repeated-vertex facet (v, v + 2h, v + 2h).
/// Neither has a geometric normal on the CPU, so the GPU's cross must be
/// exactly zero for them.
fn spiked_ellipsoid() -> Mesh {
    let base = ellipsoid(48, 32);
    let normals = base.attributes().normals.clone().unwrap();
    let mut vertices = base.vertices().to_vec();
    let mut vertex_normals = normals.clone();
    let mut triangles = base.triangles().to_vec();
    for v in (0..base.vertex_count()).step_by(8) {
        let normal = Vec3::from(normals[v]);
        let magnitude = normal.abs();
        let axis = if magnitude.x >= magnitude.y && magnitude.x >= magnitude.z {
            0
        } else if magnitude.y >= magnitude.z {
            1
        } else {
            2
        };
        let mut step = [0.0f32; 3];
        step[axis] = 2.0f32.powi(-9).copysign(normal[axis]);
        let p = vertices[v];
        let near = vertices.len() as u32;
        vertices.push([p[0] + step[0], p[1] + step[1], p[2] + step[2]]);
        vertices.push([
            p[0] + 2.0 * step[0],
            p[1] + 2.0 * step[1],
            p[2] + 2.0 * step[2],
        ]);
        vertex_normals.push(normals[v]);
        vertex_normals.push(normals[v]);
        triangles.push([v as u32, near, near + 1]);
        triangles.push([v as u32, near + 1, near + 1]);
    }
    Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: Some(vertex_normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap()
}

/// The ellipsoid with every fifth vertex normal zeroed: those triangles have
/// no interpolated normal (fallback or rejection per sample).
fn holed_normal_ellipsoid() -> Mesh {
    let base = ellipsoid(64, 40);
    let mut normals = base.attributes().normals.clone().unwrap();
    for normal in normals.iter_mut().step_by(5) {
        *normal = [0.0; 3];
    }
    Mesh::new_with_attributes(
        base.vertices().to_vec(),
        base.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap()
}

#[test]
fn gpu_point_to_plane_icp_vertex_normals_on_needles_and_fallbacks() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let needles = needle_ellipsoid();
    let holed = holed_normal_ellipsoid();
    let spiked = spiked_ellipsoid();
    let defaults = RigidIcpOptions::default();
    let cases = [
        (
            "needles-require",
            &needles,
            PointToPlaneNormalPolicy::RequireVertexNormals,
        ),
        (
            "needles-prefer",
            &needles,
            PointToPlaneNormalPolicy::PreferVertexNormals,
        ),
        (
            "spikes-geometric",
            &spiked,
            PointToPlaneNormalPolicy::GeometricFaces,
        ),
        (
            "spikes-prefer",
            &spiked,
            PointToPlaneNormalPolicy::PreferVertexNormals,
        ),
        (
            "holes-prefer-falls-back-per-sample",
            &holed,
            PointToPlaneNormalPolicy::PreferVertexNormals,
        ),
        (
            "holes-require-rejects-per-sample",
            &holed,
            PointToPlaneNormalPolicy::RequireVertexNormals,
        ),
    ];
    for (name, target, policy) in cases {
        // Spiked targets: the samples are the ellipsoid's own vertices (the
        // spike vertices follow them).
        let vertices = if name.starts_with("spikes") {
            &target.vertices()[..ellipsoid(48, 32).vertex_count()]
        } else {
            target.vertices()
        };
        let source = moved(vertices, 5.0, Vec3::new(0.04, -0.03, 0.02));
        let (cpu, gpu) = run_both(&device, target, &source, options(defaults, policy));
        let (cpu, gpu) = (cpu.unwrap(), gpu.unwrap());
        if name.starts_with("holes") {
            // Samples without a normal are counted with the distance
            // rejections, on both.
            assert!(cpu.iterations[0].rejected_by_distance > 0 || name.contains("prefer"));
        }
        // Around the holes, the CPU's and the GPU's choice among
        // equidistant triangles decides between a vertex and a geometric
        // normal (or a rejection), as with faceted targets.
        if name.starts_with("spikes") {
            // Spike tips are some samples' closest points: zero-area
            // facets without a geometric normal on both.
            eprintln!(
                "{name}: missing or rejected {} (cpu) {} (gpu)",
                cpu.iterations[0].rejected_by_distance, gpu.iterations[0].rejected_by_distance
            );
        }
        let faceted = name.starts_with("holes");
        // A spike shares its base vertex with the surface, so samples whose
        // closest point is that vertex choose among equidistant faces (with
        // different geometric normals) by f64 on the CPU and f32 on the GPU.
        let (step, growth) = if name.starts_with("spikes") {
            (1.0e-2, 4.0)
        } else if faceted {
            (5.0e-3, 4.0)
        } else {
            (1.0e-3, 1.0)
        };
        compare(name, &cpu, &gpu, step, growth);
    }
}

/// `PointToPlaneSolve::V2CentredRows` on the GPU against the CPU's version
/// 2: the fixture cases agree as version 1's do, the flat grid is rejected
/// as rank deficient on both, and far from the origin, where version 1
/// rejects the system on both, version 2 converges to the same pose (to
/// the f32 spacing at the data, which bounds the GPU's f32 closest points).
#[test]
fn gpu_point_to_plane_icp_centred_solve_matches_cpu() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let v2 = |options: PointToPlaneIcpOptions| PointToPlaneIcpOptions {
        solve: PointToPlaneSolve::V2CentredRows,
        ..options
    };
    let target = ellipsoid(96, 64);
    let source = moved(target.vertices(), 5.0, Vec3::new(0.04, -0.03, 0.02));
    let defaults = RigidIcpOptions::default();
    let exact_fit = RigidIcpOptions {
        root_mean_square_tolerance: 1.0e-6,
        ..defaults
    };
    let cases = [
        (
            "v2-vertex-normals-default",
            options(defaults, PointToPlaneNormalPolicy::RequireVertexNormals),
        ),
        // Faceted and untrimmed: with the default trimming, the exact fit's
        // second step keeps 3,687 of 4,096 samples on both sides, but which
        // sample sits at the 90% cut depends on f32 against f64 plane
        // distances to equidistant facets. The second step's RMS after the
        // update differed 21% (7.13e-5 CPU, 5.63e-5 GPU; the difference in
        // squares is what one sample with a 2.6e-3 residual contributes)
        // while its RMS before agreed to 3e-6 and the final poses to 1e-8;
        // version 1 is as exposed (17% at the third step, within its slack
        // there).
        // Untrimmed, both versions' steps agree to 3e-3.
        (
            "v2-geometric-untrimmed",
            options(
                RigidIcpOptions {
                    trim_fraction: 1.0,
                    ..exact_fit
                },
                PointToPlaneNormalPolicy::GeometricFaces,
            ),
        ),
        (
            "v2-cauchy-gated-trimmed",
            options(
                RigidIcpOptions {
                    maximum_samples: Some(3000),
                    maximum_correspondence_distance: 0.08,
                    trim_fraction: 0.75,
                    robust_kernel: RobustKernel::Cauchy { scale: 0.02 },
                    ..defaults
                },
                PointToPlaneNormalPolicy::PreferVertexNormals,
            ),
        ),
        (
            "v2-damped-chunked",
            PointToPlaneIcpOptions {
                damping: 1.0e-3,
                ..options(
                    RigidIcpOptions {
                        maximum_iterations: 90,
                        translation_tolerance: 0.0,
                        rotation_tolerance_radians: 0.0,
                        root_mean_square_tolerance: 0.0,
                        ..defaults
                    },
                    PointToPlaneNormalPolicy::RequireVertexNormals,
                )
            },
        ),
    ];
    for (name, options) in cases {
        let (cpu, gpu) = run_both(&device, &target, &source, v2(options));
        let faceted = options.normal_policy == PointToPlaneNormalPolicy::GeometricFaces;
        let (step_tolerance, growth) = if faceted { (2.0e-3, 10.0) } else { (1.0e-3, 1.0) };
        compare(name, &cpu.unwrap(), &gpu.unwrap(), step_tolerance, growth);
    }

    // The flat grid's normal equations have rank 3 about any centre.
    let mut grid = Vec::new();
    let mut triangles = Vec::new();
    for y in 0..20u32 {
        for x in 0..20u32 {
            grid.push([x as f32 * 0.1, y as f32 * 0.1, 0.0]);
            if x < 19 && y < 19 {
                let i = y * 20 + x;
                triangles.push([i, i + 1, i + 21]);
                triangles.push([i, i + 21, i + 20]);
            }
        }
    }
    let flat = Mesh::new(grid, triangles).unwrap();
    let flat_source = moved(flat.vertices(), 2.0, Vec3::new(0.01, 0.01, 0.02));
    let (cpu, gpu) = run_both(
        &device,
        &flat,
        &flat_source,
        v2(options(defaults, PointToPlaneNormalPolicy::GeometricFaces)),
    );
    let cpu = cpu.expect_err("flat");
    assert_eq!(cpu, RegistrationError::DegeneratePointToPlaneConstraints);
    match gpu {
        Err(GpuRegistrationError::Registration(error)) => assert_eq!(error, cpu, "flat"),
        other => panic!("flat: expected {cpu:?}, got {other:?}"),
    }

    // Far from the origin (fixed iterations, as off-origin above).
    let base = ellipsoid(80, 48);
    for distance in [1.0e3_f32, 1.0e5] {
        let offset = Vec3::new(distance, -0.75 * distance, 0.5 * distance);
        let vertices = base
            .vertices()
            .iter()
            .map(|&p| (Vec3::from(p) + offset).to_array())
            .collect::<Vec<_>>();
        let target = Mesh::new_with_attributes(
            vertices,
            base.triangles().to_vec(),
            base.attributes().clone(),
            None,
        )
        .unwrap();
        let rotation = Quat::from_axis_angle(Vec3::new(0.3, 1.0, 0.2).normalize(), 0.06);
        let source = base
            .vertices()
            .iter()
            .map(|&p| rotation * Vec3::from(p) + Vec3::new(0.03, 0.02, -0.02) + offset)
            .collect::<Vec<_>>();
        let options = options(
            RigidIcpOptions {
                maximum_iterations: 25,
                translation_tolerance: 0.0,
                rotation_tolerance_radians: 0.0,
                root_mean_square_tolerance: 0.0,
                ..defaults
            },
            PointToPlaneNormalPolicy::RequireVertexNormals,
        );
        let (cpu_v1, gpu_v1) = run_both(&device, &target, &source, options);
        let (cpu, gpu) = run_both(&device, &target, &source, v2(options));
        let (cpu, gpu) = (cpu.unwrap(), gpu.unwrap());
        let rotation = rotation_difference(&cpu.transform, &gpu.transform);
        let at_data = (cpu.transform.transform_point3(offset)
            - gpu.transform.transform_point3(offset))
        .length();
        // The f32 spacing at the data bounds what either side resolves: the
        // GPU finds closest points and plane distances in f32 there, so a
        // rotation of the body (semi-axes 0.75 to 1.4) is resolved to about
        // one spacing, and its plane RMS is measured to about one spacing.
        let spacing = f64::from(distance) * f64::from(f32::EPSILON);
        eprintln!(
            "v2 far {distance:e}: rotation {rotation:.2e} at data {at_data:.2e} (spacing {spacing:.2e}) \
             rms {:.4e} / {:.4e}; v1 cpu {:?} gpu {:?}",
            cpu.final_root_mean_square_plane_error,
            gpu.final_root_mean_square_plane_error,
            cpu_v1.as_ref().map(|result| result.final_root_mean_square_plane_error),
            gpu_v1.as_ref().map(|result| result.final_root_mean_square_plane_error),
        );
        assert!(
            rotation <= 2.0e-5 + spacing && f64::from(at_data) <= 2.0e-5 + 4.0 * spacing,
            "far {distance}: poses differ"
        );
        assert_eq!(cpu.termination, gpu.termination);
        assert_eq!(cpu.iterations.len(), gpu.iterations.len());
        assert!(
            (cpu.final_root_mean_square_plane_error - gpu.final_root_mean_square_plane_error).abs()
                <= 0.1 * cpu.final_root_mean_square_plane_error + 0.5 * spacing,
            "far {distance}: final rms"
        );
        if distance >= 1.0e5 {
            assert_eq!(
                cpu_v1.unwrap_err(),
                RegistrationError::DegeneratePointToPlaneConstraints
            );
            assert!(matches!(
                gpu_v1,
                Err(GpuRegistrationError::Registration(
                    RegistrationError::DegeneratePointToPlaneConstraints
                ))
            ));
        }
    }
}

/// The largest entry of the difference of two transforms' rotation blocks,
/// in f64 (an f32 quaternion angle resolves only about 7e-4 near zero).
fn rotation_difference(a: &Mat4, b: &Mat4) -> f64 {
    (0..3)
        .flat_map(|column| {
            let (x, y) = (a.col(column).truncate(), b.col(column).truncate());
            (0..3).map(move |row| (f64::from(x[row]) - f64::from(y[row])).abs())
        })
        .fold(0.0, f64::max)
}

/// Scale audit (wave 15): the GPU solve divides the rotation sums by the
/// CPU's power-of-two length unit, so it follows the CPU at every scale.
/// Before, 2^-20 and 1e-6 failed as rank deficient on both paths and 2^20
/// and 1e6 converged slowly to a different pose. Every length option is
/// scaled with the mesh.
#[test]
fn gpu_point_to_plane_icp_follows_the_cpu_at_every_scale() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let unit = ellipsoid(64, 40);
    let unit_source = moved(unit.vertices(), 5.0, Vec3::new(0.04, -0.03, 0.02));
    let mut unit_gpu: Option<GpuPointToPlaneIcpResult> = None;
    for scale in [1.0, 2.0_f64.powi(-20), 2.0_f64.powi(20), 1.0e-6, 1.0e-3, 1.0e3, 1.0e6] {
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
        let source: Vec<Vec3> = unit_source.iter().map(|&point| place(point)).collect();
        let options = options(
            RigidIcpOptions {
                robust_kernel: RobustKernel::Huber { delta: 0.05 * scale },
                translation_tolerance: 1.0e-5 * scale,
                root_mean_square_tolerance: 1.0e-7 * scale,
                ..RigidIcpOptions::default()
            },
            PointToPlaneNormalPolicy::RequireVertexNormals,
        );
        let (cpu, gpu) = run_both(&device, &target, &source, options);
        let cpu = cpu.unwrap_or_else(|error| panic!("cpu {scale:e}: {error}"));
        let gpu = gpu.unwrap_or_else(|error| panic!("gpu {scale:e}: {error}"));
        let angle = rotation_difference(&cpu.transform, &gpu.transform);
        let offset = f64::from((cpu.transform.w_axis - gpu.transform.w_axis).length()) / scale;
        eprintln!(
            "{scale:e}: cpu {} it {:?}, gpu {} it {:?}; angle {angle:.2e} offset/scale {offset:.2e}",
            cpu.iterations.len(),
            cpu.termination,
            gpu.iterations.len(),
            gpu.termination,
        );
        assert!(angle <= 2.0e-4 && offset <= 2.0e-4, "{scale:e}: transforms differ");
        assert_eq!(cpu.termination, gpu.termination, "{scale:e}: termination");
        assert_eq!(cpu.iterations.len(), gpu.iterations.len(), "{scale:e}: iterations");
        match &unit_gpu {
            None => unit_gpu = Some(gpu),
            Some(unit_gpu) => {
                let drift = rotation_difference(&unit_gpu.transform, &gpu.transform);
                assert!(drift <= 2.0e-4, "{scale:e}: pose differs from unit scale by {drift:e}");
                if scale.log2().fract() == 0.0 {
                    eprintln!(
                        "{scale:e}: GPU rotation bit-identical to unit scale: {}",
                        (0..3).all(|column| unit_gpu.transform.col(column) == gpu.transform.col(column))
                    );
                }
            }
        }
    }
}

/// Scale audit review: the length unit follows refits. A refittable query
/// prepared at one scale and refitted to another (before or after the run
/// is prepared) runs with the CPU's unit of the positions it reads; before,
/// it kept the prepared mesh's unit (prepared at 2^16 and refitted to unit
/// scale: 50 iterations and 4.6e-2 rad off; at 2^20: rank deficient). A
/// refit from a GPU buffer uses the unit 1.
#[test]
fn gpu_point_to_plane_icp_length_unit_follows_refits_across_scales() {
    let Some(device) = device() else {
        eprintln!("skipped because no WebGPU adapter is available");
        return;
    };
    let unit = ellipsoid(64, 40);
    let normals = unit.attributes().normals.clone();
    let unit_source = moved(unit.vertices(), 5.0, Vec3::new(0.04, -0.03, 0.02));
    let place = |scale: f64| {
        let vertices: Vec<[f32; 3]> = unit
            .vertices()
            .iter()
            .map(|&point| (Vec3::from(point).as_dvec3() * scale).as_vec3().to_array())
            .collect();
        let source: Vec<Vec3> =
            unit_source.iter().map(|&point| (point.as_dvec3() * scale).as_vec3()).collect();
        let mesh = Mesh::new_with_attributes(
            vertices.clone(),
            unit.triangles().to_vec(),
            unit.attributes().clone(),
            None,
        )
        .unwrap();
        (mesh, vertices, source)
    };
    let options = |scale: f64| {
        options(
            RigidIcpOptions {
                robust_kernel: RobustKernel::Huber { delta: 0.05 * scale },
                translation_tolerance: 1.0e-5 * scale,
                root_mean_square_tolerance: 1.0e-7 * scale,
                ..RigidIcpOptions::default()
            },
            PointToPlaneNormalPolicy::RequireVertexNormals,
        )
    };
    let check = |label: &str,
                 scale: f64,
                 cpu: &PointToPlaneIcpResult,
                 gpu: GpuPointToPlaneIcpResult| {
        let angle = rotation_difference(&cpu.transform, &gpu.transform);
        let offset = f64::from((cpu.transform.w_axis - gpu.transform.w_axis).length()) / scale;
        eprintln!(
            "{label}: cpu {} it {:?}, gpu {} it {:?}; rotation {angle:.2e} offset/scale {offset:.2e}",
            cpu.iterations.len(),
            cpu.termination,
            gpu.iterations.len(),
            gpu.termination,
        );
        assert!(angle <= 2.0e-4 && offset <= 2.0e-4, "{label}: transforms differ");
        assert_eq!(cpu.termination, gpu.termination, "{label}: termination");
        assert_eq!(cpu.iterations.len(), gpu.iterations.len(), "{label}: iterations");
    };
    let cpu_at = |scale: f64| {
        let (mesh, _, source) = place(scale);
        let prepared = PreparedRegistrationSurface::new(&mesh).unwrap();
        register_points_point_to_plane_prepared(&source, &prepared, options(scale)).unwrap()
    };
    let (_, unit_vertices, _) = place(1.0);
    let cpu_unit = cpu_at(1.0);
    for exponent in [8, 12, 16, 20, -12, -20] {
        let scale = 2.0_f64.powi(exponent);
        let (mesh, vertices, source) = place(scale);
        // Prepared at 2^exponent, refitted to unit scale, then prepared.
        let mut query = device.prepare_refittable_mesh_query(&mesh).unwrap();
        query.update_positions(&unit_vertices).unwrap();
        let gpu = query
            .query()
            .prepare_point_to_plane_icp(normals.as_deref(), &unit_source, options(1.0))
            .and_then(|mut icp| pollster::block_on(icp.run()))
            .unwrap_or_else(|error| panic!("2^{exponent} to unit: {error}"));
        check(&format!("2^{exponent} refit to unit"), 1.0, &cpu_unit, gpu);
        // Prepared at unit scale, the run prepared, then refitted to
        // 2^exponent: the run start picks up the new unit.
        let cpu = cpu_at(scale);
        let mut query = device.prepare_refittable_mesh_query(&unit).unwrap();
        let mut icp = query
            .query()
            .prepare_point_to_plane_icp(normals.as_deref(), &source, options(scale))
            .unwrap();
        query.update_positions(&vertices).unwrap();
        let gpu = pollster::block_on(icp.run())
            .unwrap_or_else(|error| panic!("unit to 2^{exponent}: {error}"));
        check(&format!("unit refit to 2^{exponent} after prepare"), scale, &cpu, gpu);
        // Back to unit scale with the same prepared run.
        query.update_positions(&unit_vertices).unwrap();
        let mut icp = query
            .query()
            .prepare_point_to_plane_icp(normals.as_deref(), &unit_source, options(1.0))
            .unwrap();
        let gpu = pollster::block_on(icp.run()).unwrap();
        check(&format!("2^{exponent} back to unit"), 1.0, &cpu_unit, gpu);
    }
    // A refit from a GPU buffer (here unit-scale positions) uses the unit 1.
    let unit_query = device.prepare_refittable_mesh_query(&unit).unwrap();
    let (big, _, _) = place(2.0_f64.powi(20));
    let mut query = device.prepare_refittable_mesh_query(&big).unwrap();
    query
        .update_positions_from_buffer(unit_query.positions_buffer())
        .unwrap();
    let gpu = query
        .query()
        .prepare_point_to_plane_icp(normals.as_deref(), &unit_source, options(1.0))
        .and_then(|mut icp| pollster::block_on(icp.run()))
        .unwrap();
    check("2^20 refit from a unit-scale buffer", 1.0, &cpu_unit, gpu);
}
