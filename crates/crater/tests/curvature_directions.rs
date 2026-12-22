use std::hint::black_box;
use std::time::{Duration, Instant};

use approx::assert_relative_eq;
use crater::{Mesh, Result};
use glam::DVec3;

// Keep this feature independently testable until the parent integration adds
// the public crate re-exports.
#[allow(dead_code)]
#[path = "../src/curvature.rs"]
mod curvature;

use curvature::{
    CurvatureExecution, PrincipalCurvatureDirectionError, PrincipalCurvatureDirectionOptions,
    PrincipalCurvatureDirectionStatus, analyze_principal_curvature_directions,
    analyze_principal_curvature_directions_reference_for_test,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn cylinder_frames_are_tangent_handed_and_paired_with_scalar_k0_k1() -> TestResult {
    let radial_segments = 96;
    let axial_segments = 8;
    let mesh = open_cylinder(2.0, 6.0, radial_segments, axial_segments)?;
    let result = analyze_principal_curvature_directions(
        &mesh,
        PrincipalCurvatureDirectionOptions::default(),
    )?;
    let source = (axial_segments / 2 * radial_segments) as u32;
    let frame = result.vertex(source).expect("middle cylinder frame");
    let scalar = result.curvature.vertex(source).expect("scalar curvature");

    assert_eq!(frame.status, PrincipalCurvatureDirectionStatus::Valid);
    let [scalar_k0, scalar_k1] = scalar.principal_curvatures.unwrap();
    assert_eq!(frame.k0.unwrap().to_bits(), scalar_k0.to_bits());
    assert_eq!(frame.k1.unwrap().to_bits(), scalar_k1.to_bits());
    assert!(frame.k0.unwrap() <= frame.k1.unwrap());
    assert_relative_eq!(frame.k0.unwrap(), 0.0, epsilon = 2.0e-8);
    assert_relative_eq!(frame.k1.unwrap(), 0.5, max_relative = 0.03);

    let normal = DVec3::from_array(frame.normal);
    let d0 = DVec3::from_array(frame.d0.unwrap());
    let d1 = DVec3::from_array(frame.d1.unwrap());
    assert_relative_eq!(normal.length(), 1.0, epsilon = 1.0e-12);
    assert_relative_eq!(d0.length(), 1.0, epsilon = 1.0e-12);
    assert_relative_eq!(d1.length(), 1.0, epsilon = 1.0e-12);
    assert_relative_eq!(normal.dot(d0), 0.0, epsilon = 1.0e-12);
    assert_relative_eq!(normal.dot(d1), 0.0, epsilon = 1.0e-12);
    assert_relative_eq!(d0.dot(d1), 0.0, epsilon = 1.0e-12);
    assert!(d0.cross(d1).dot(normal) > 1.0 - 1.0e-12);
    assert!(d0.z.abs() > 0.999, "k0 direction should be axial: {d0:?}");
    assert!(
        d1.z.abs() < 1.0e-10,
        "k1 direction should be circular: {d1:?}"
    );

    let deliberately_umbilic = analyze_principal_curvature_directions(
        &mesh,
        PrincipalCurvatureDirectionOptions {
            umbilic_relative_tolerance: 2.0,
            ..PrincipalCurvatureDirectionOptions::default()
        },
    )?;
    let deliberately_umbilic = deliberately_umbilic.vertex(source).unwrap();
    assert_eq!(
        deliberately_umbilic.status,
        PrincipalCurvatureDirectionStatus::Umbilic
    );
    assert!(deliberately_umbilic.k0.is_some() && deliberately_umbilic.k1.is_some());
    assert_eq!(deliberately_umbilic.d0, None);

    let reversed = Mesh::new(
        mesh.vertices().to_vec(),
        mesh.triangles()
            .iter()
            .map(|&[a, b, c]| [a, c, b])
            .collect(),
    )?;
    let inward = analyze_principal_curvature_directions(
        &reversed,
        PrincipalCurvatureDirectionOptions::default(),
    )?;
    let inward_frame = inward.vertex(source).unwrap();
    assert_eq!(
        inward_frame.status,
        PrincipalCurvatureDirectionStatus::Valid
    );
    assert_relative_eq!(inward_frame.k0.unwrap(), -0.5, max_relative = 0.03);
    assert_relative_eq!(inward_frame.k1.unwrap(), 0.0, epsilon = 2.0e-8);
    assert!(DVec3::from_array(inward_frame.d0.unwrap()).z.abs() < 1.0e-10);
    assert!(DVec3::from_array(inward_frame.d1.unwrap()).z.abs() > 0.999);
    Ok(())
}

#[test]
fn rotated_saddle_keeps_direction_eigenvalue_pairing() -> TestResult {
    let angle = std::f32::consts::PI / 6.0;
    let cosine = angle.cos();
    let sine = angle.sin();
    let size = 17_usize;
    let spacing = 0.05_f32;
    let mut vertices = Vec::with_capacity(size * size);
    for y_index in 0..size {
        let y = (y_index as f32 - (size / 2) as f32) * spacing;
        for x_index in 0..size {
            let x = (x_index as f32 - (size / 2) as f32) * spacing;
            let u = cosine * x + sine * y;
            let v = -sine * x + cosine * y;
            let z = 0.5 * (-0.5 * u * u + v * v);
            vertices.push([x, y, z]);
        }
    }
    let mut triangles = Vec::with_capacity((size - 1) * (size - 1) * 2);
    for y in 0..size - 1 {
        for x in 0..size - 1 {
            let a = (y * size + x) as u32;
            let b = a + 1;
            let d = ((y + 1) * size + x) as u32;
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    let mesh = Mesh::new(vertices, triangles)?;
    let result = analyze_principal_curvature_directions(
        &mesh,
        PrincipalCurvatureDirectionOptions {
            neighborhood_rings: 2,
            ..PrincipalCurvatureDirectionOptions::default()
        },
    )?;
    let center = result.vertex((size * size / 2) as u32).unwrap();
    assert_eq!(center.status, PrincipalCurvatureDirectionStatus::Valid);
    assert!(center.k0.unwrap() < 0.0);
    assert!(center.k1.unwrap() > 0.0);
    let expected_k0_direction = DVec3::new(-f64::from(sine), f64::from(cosine), 0.0);
    let expected_k1_direction = DVec3::new(f64::from(cosine), f64::from(sine), 0.0);
    assert!(
        DVec3::from_array(center.d0.unwrap())
            .dot(expected_k0_direction)
            .abs()
            > 0.98
    );
    assert!(
        DVec3::from_array(center.d1.unwrap())
            .dot(expected_k1_direction)
            .abs()
            > 0.98
    );
    Ok(())
}

#[test]
fn umbilic_boundary_and_malformed_vertices_have_explicit_statuses() -> TestResult {
    let mut plane = planar_grid(5, 5, 0.25)?;
    let mut positions = plane.vertices().to_vec();
    positions.push([99.0, 99.0, 99.0]);
    plane = Mesh::new(positions, plane.triangles().to_vec())?;
    let result = analyze_principal_curvature_directions(
        &plane,
        PrincipalCurvatureDirectionOptions::default(),
    )?;
    let center = result.vertex(12).unwrap();
    assert_eq!(center.status, PrincipalCurvatureDirectionStatus::Umbilic);
    assert_eq!(center.k0, Some(0.0));
    assert_eq!(center.k1, Some(0.0));
    assert_eq!(center.d0, None);
    assert_eq!(center.d1, None);
    assert_eq!(
        result.vertex(0).unwrap().status,
        PrincipalCurvatureDirectionStatus::Boundary
    );
    assert_eq!(
        result.vertex(25).unwrap().status,
        PrincipalCurvatureDirectionStatus::Unreferenced
    );

    let non_manifold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )?;
    let result = analyze_principal_curvature_directions(
        &non_manifold,
        PrincipalCurvatureDirectionOptions::default(),
    )?;
    assert_eq!(
        result.vertex(0).unwrap().status,
        PrincipalCurvatureDirectionStatus::NonManifold
    );

    let conflict = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 1, 2]],
    )?;
    let result = analyze_principal_curvature_directions(
        &conflict,
        PrincipalCurvatureDirectionOptions::default(),
    )?;
    assert_eq!(
        result.vertex(0).unwrap().status,
        PrincipalCurvatureDirectionStatus::OrientationConflict
    );

    let degenerate = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )?;
    let result = analyze_principal_curvature_directions(
        &degenerate,
        PrincipalCurvatureDirectionOptions::default(),
    )?;
    assert_eq!(
        result.vertex(0).unwrap().status,
        PrincipalCurvatureDirectionStatus::DegenerateIncidentTriangle
    );
    Ok(())
}

#[test]
fn configurable_k_ring_is_deterministic_and_strictly_resource_bounded() -> TestResult {
    let mesh = open_cylinder(1.25, 4.0, 32, 8)?;
    let one = analyze_principal_curvature_directions(
        &mesh,
        PrincipalCurvatureDirectionOptions {
            neighborhood_rings: 1,
            ..PrincipalCurvatureDirectionOptions::default()
        },
    )?;
    let two_options = PrincipalCurvatureDirectionOptions {
        neighborhood_rings: 2,
        ..PrincipalCurvatureDirectionOptions::default()
    };
    let two = analyze_principal_curvature_directions(&mesh, two_options)?;
    let source = 4 * 32;
    assert_eq!(one.vertex(source).unwrap().reached_rings, 1);
    assert_eq!(two.vertex(source).unwrap().reached_rings, 2);
    assert!(
        two.vertex(source).unwrap().neighborhood_vertices
            > one.vertex(source).unwrap().neighborhood_vertices
    );
    assert_eq!(
        two,
        analyze_principal_curvature_directions(&mesh, two_options)?
    );

    assert_eq!(
        analyze_principal_curvature_directions(
            &mesh,
            PrincipalCurvatureDirectionOptions {
                neighborhood_rings: 0,
                ..PrincipalCurvatureDirectionOptions::default()
            }
        ),
        Err(PrincipalCurvatureDirectionError::ZeroNeighborhoodDepth)
    );
    assert_eq!(
        analyze_principal_curvature_directions(
            &mesh,
            PrincipalCurvatureDirectionOptions {
                max_neighborhood_vertices: 0,
                ..PrincipalCurvatureDirectionOptions::default()
            }
        ),
        Err(PrincipalCurvatureDirectionError::ZeroNeighborhoodVertexLimit)
    );
    let limited = analyze_principal_curvature_directions(
        &mesh,
        PrincipalCurvatureDirectionOptions {
            neighborhood_rings: 2,
            max_neighborhood_vertices: 1,
            ..PrincipalCurvatureDirectionOptions::default()
        },
    );
    assert!(matches!(
        limited,
        Err(PrincipalCurvatureDirectionError::NeighborhoodVertexLimitExceeded { maximum: 1, .. })
    ));
    let workspace_limited = analyze_principal_curvature_directions(
        &mesh,
        PrincipalCurvatureDirectionOptions {
            max_workspace_bytes: 0,
            ..PrincipalCurvatureDirectionOptions::default()
        },
    );
    assert!(matches!(
        workspace_limited,
        Err(PrincipalCurvatureDirectionError::WorkspaceLimitExceeded {
            maximum_bytes: 0,
            ..
        })
    ));
    Ok(())
}

#[test]
fn direction_fit_is_stable_across_extreme_finite_f32_scales() -> TestResult {
    let mut reference_d0 = None;
    let mut reference_d1 = None;
    for scale in [1.0e-30_f32, 1.0, 1.0e30] {
        let mesh = open_cylinder(scale, 4.0 * scale, 48, 6)?;
        let result = analyze_principal_curvature_directions(
            &mesh,
            PrincipalCurvatureDirectionOptions {
                neighborhood_rings: 2,
                ..PrincipalCurvatureDirectionOptions::default()
            },
        )?;
        let source = 3 * 48;
        let frame = result.vertex(source).unwrap();
        assert_eq!(frame.status, PrincipalCurvatureDirectionStatus::Valid);
        let d0 = DVec3::from_array(frame.d0.unwrap());
        let d1 = DVec3::from_array(frame.d1.unwrap());
        assert!(d0.is_finite() && d1.is_finite());
        assert!(d0.z.abs() > 0.999);
        assert!(
            d1.z.abs() < 1.0e-6,
            "scale={scale:e} circular direction={d1:?}"
        );
        assert_relative_eq!(
            frame.k1.unwrap() * f64::from(scale),
            1.0,
            max_relative = 0.04
        );
        if let (Some(expected_d0), Some(expected_d1)) = (reference_d0, reference_d1) {
            assert!(d0.dot(expected_d0).abs() > 1.0 - 1.0e-10);
            assert!(d1.dot(expected_d1).abs() > 1.0 - 1.0e-10);
        } else {
            reference_d0 = Some(d0);
            reference_d1 = Some(d1);
        }
    }
    Ok(())
}

#[test]
fn sequential_and_parallel_direction_frames_are_bitwise_identical() -> TestResult {
    let mesh = open_cylinder(1.5, 6.0, 128, 40)?;
    let sequential = analyze_principal_curvature_directions(
        &mesh,
        PrincipalCurvatureDirectionOptions {
            curvature: curvature::CurvatureOptions {
                execution: CurvatureExecution::Sequential,
                ..curvature::CurvatureOptions::default()
            },
            neighborhood_rings: 2,
            ..PrincipalCurvatureDirectionOptions::default()
        },
    )?;
    for thread_count in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(thread_count)
            .build()?;
        let parallel = pool.install(|| {
            analyze_principal_curvature_directions(
                &mesh,
                PrincipalCurvatureDirectionOptions {
                    curvature: curvature::CurvatureOptions {
                        execution: CurvatureExecution::Parallel,
                        ..curvature::CurvatureOptions::default()
                    },
                    neighborhood_rings: 2,
                    ..PrincipalCurvatureDirectionOptions::default()
                },
            )
        })?;
        assert_eq!(parallel, sequential, "thread width {thread_count}");
    }
    Ok(())
}

#[test]
#[ignore = "manual 11-sample optimized scratch-reuse vs allocating reference distribution"]
fn optimized_vs_reference_cpu_direction_distribution() -> TestResult {
    let mesh = open_cylinder(2.0, 8.0, 256, 96)?;
    let options = PrincipalCurvatureDirectionOptions {
        curvature: curvature::CurvatureOptions {
            execution: CurvatureExecution::Sequential,
            ..curvature::CurvatureOptions::default()
        },
        neighborhood_rings: 3,
        ..PrincipalCurvatureDirectionOptions::default()
    };
    let optimized = analyze_principal_curvature_directions(&mesh, options)?;
    let reference = analyze_principal_curvature_directions_reference_for_test(&mesh, options)?;
    assert_eq!(optimized, reference);

    let mut optimized_samples = Vec::with_capacity(11);
    let mut reference_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample % 2 == 0 {
            optimized_samples.push(time_optimized_direction_pass(&mesh, options)?);
            reference_samples.push(time_reference_direction_pass(&mesh, options)?);
        } else {
            reference_samples.push(time_reference_direction_pass(&mesh, options)?);
            optimized_samples.push(time_optimized_direction_pass(&mesh, options)?);
        }
    }
    let optimized = distribution(&optimized_samples);
    let reference = distribution(&reference_samples);
    eprintln!(
        "principal directions optimized median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; reference median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; speedup={:.2}x",
        millis(optimized.median),
        millis(optimized.p95),
        millis(optimized.p99),
        millis(optimized.mad),
        millis(reference.median),
        millis(reference.p95),
        millis(reference.p99),
        millis(reference.mad),
        reference.median.as_secs_f64() / optimized.median.as_secs_f64(),
    );
    Ok(())
}

fn time_optimized_direction_pass(
    mesh: &Mesh,
    options: PrincipalCurvatureDirectionOptions,
) -> std::result::Result<Duration, PrincipalCurvatureDirectionError> {
    let start = Instant::now();
    black_box(analyze_principal_curvature_directions(
        black_box(mesh),
        black_box(options),
    )?);
    Ok(start.elapsed())
}

fn time_reference_direction_pass(
    mesh: &Mesh,
    options: PrincipalCurvatureDirectionOptions,
) -> std::result::Result<Duration, PrincipalCurvatureDirectionError> {
    let start = Instant::now();
    black_box(analyze_principal_curvature_directions_reference_for_test(
        black_box(mesh),
        black_box(options),
    )?);
    Ok(start.elapsed())
}

fn open_cylinder(
    radius: f32,
    height: f32,
    radial_segments: usize,
    axial_segments: usize,
) -> Result<Mesh> {
    let mut vertices = Vec::with_capacity((axial_segments + 1) * radial_segments);
    for axial in 0..=axial_segments {
        let z = -height * 0.5 + height * axial as f32 / axial_segments as f32;
        for radial in 0..radial_segments {
            let angle = std::f32::consts::TAU * radial as f32 / radial_segments as f32;
            vertices.push([radius * angle.cos(), radius * angle.sin(), z]);
        }
    }
    let mut triangles = Vec::with_capacity(axial_segments * radial_segments * 2);
    for axial in 0..axial_segments {
        for radial in 0..radial_segments {
            let next = (radial + 1) % radial_segments;
            let a = (axial * radial_segments + radial) as u32;
            let b = (axial * radial_segments + next) as u32;
            let c = ((axial + 1) * radial_segments + next) as u32;
            let d = ((axial + 1) * radial_segments + radial) as u32;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles)
}

fn planar_grid(width: usize, height: usize, spacing: f32) -> Result<Mesh> {
    let vertices = (0..height)
        .flat_map(|y| (0..width).map(move |x| [x as f32 * spacing, y as f32 * spacing, 0.0]))
        .collect();
    let mut triangles = Vec::with_capacity((width - 1) * (height - 1) * 2);
    for y in 0..height - 1 {
        for x in 0..width - 1 {
            let a = (y * width + x) as u32;
            let b = a + 1;
            let d = ((y + 1) * width + x) as u32;
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles)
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
    let median = percentile(&sorted, 0.50);
    let mut deviations = sorted
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    Distribution {
        median,
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
        mad: percentile(&deviations, 0.50),
    }
}

fn percentile(sorted: &[Duration], quantile: f64) -> Duration {
    let index = ((sorted.len() - 1) as f64 * quantile).ceil() as usize;
    sorted[index]
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}
