use std::hint::black_box;
use std::mem::size_of;
use std::time::{Duration, Instant};

use approx::assert_relative_eq;
use crater::level_set::{
    LevelSetError, LevelSetGrid, LevelSetLimits, LevelSetOptions, LevelSetSamplingPath,
    PreparedLevelSet, mesh_level_set, mesh_level_set_batched,
};
use crater::{Bounds, Vec3};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn bounds(min: [f32; 3], max: [f32; 3]) -> Bounds {
    Bounds::new(Vec3::from_array(min), Vec3::from_array(max))
}

fn sphere_value(position: [f64; 3], center: [f64; 3], radius: f64) -> f64 {
    let delta = [
        position[0] - center[0],
        position[1] - center[1],
        position[2] - center[2],
    ];
    delta.into_iter().map(|value| value * value).sum::<f64>() - radius * radius
}

#[test]
fn sphere_is_closed_outward_and_volume_consistent() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.2; 3], [1.2; 3]), [41; 3])?;
    let result = mesh_level_set(grid, LevelSetOptions::default(), |position| {
        sphere_value(position, [0.0; 3], 0.75)
    })?;

    assert!(
        result.topology.is_closed_manifold(),
        "{:#?}",
        result.topology
    );
    assert!(result.topology.signed_volume > 0.0);
    let expected = 4.0 * std::f64::consts::PI * 0.75_f64.powi(3) / 3.0;
    assert_relative_eq!(
        result.topology.absolute_volume(),
        expected,
        max_relative = 0.035
    );
    assert_eq!(result.metrics.counts.visited_cells, 40_usize.pow(3));
    assert_eq!(
        result.metrics.counts.output_vertices,
        result.mesh.vertex_count()
    );
    assert_eq!(
        result.metrics.counts.output_triangles,
        result.mesh.triangle_count()
    );
    assert_eq!(
        result.metrics.source_sampling.path,
        LevelSetSamplingPath::ScalarCallback
    );
    assert!(!result.metrics.reused_prepared_samples);
    Ok(())
}

#[test]
fn plane_extracts_an_open_sheet_with_positive_side_winding() -> TestResult {
    let grid =
        LevelSetGrid::from_dimensions(bounds([-1.0, -0.8, -0.6], [1.0, 0.8, 0.6]), [23, 19, 17])?;
    let result = mesh_level_set(grid, LevelSetOptions::default(), |position| {
        position[0] + 0.071
    })?;

    assert!(result.topology.boundary_edges > 0);
    assert_eq!(result.topology.non_manifold_edges, 0);
    assert_eq!(result.topology.orientation_conflicts, 0);
    assert_eq!(result.topology.degenerate_triangles, 0);
    for triangle in result.mesh.triangles() {
        let [a, b, c] = triangle.map(|index| result.mesh.vertex(index));
        let normal = (b - a).cross(c - a);
        assert!(normal.x >= -1.0e-8, "normal {normal:?} did not face +x");
    }
    Ok(())
}

#[test]
fn disconnected_spheres_remain_two_separate_closed_surfaces() -> TestResult {
    let grid =
        LevelSetGrid::from_dimensions(bounds([-1.5, -0.8, -0.8], [1.5, 0.8, 0.8]), [57, 33, 33])?;
    let result = mesh_level_set(grid, LevelSetOptions::default(), |position| {
        sphere_value(position, [-0.72, 0.0, 0.0], 0.42).min(sphere_value(
            position,
            [0.72, 0.0, 0.0],
            0.42,
        ))
    })?;

    assert!(
        result.topology.is_closed_manifold(),
        "{:#?}",
        result.topology
    );
    let expected = 2.0 * 4.0 * std::f64::consts::PI * 0.42_f64.powi(3) / 3.0;
    assert_relative_eq!(
        result.topology.absolute_volume(),
        expected,
        max_relative = 0.055
    );
    let mut left_faces = 0_usize;
    let mut right_faces = 0_usize;
    for triangle in result.mesh.triangles() {
        let xs = triangle.map(|index| result.mesh.vertex(index).x);
        assert!(
            xs.into_iter().all(|x| x < 0.0) || xs.into_iter().all(|x| x > 0.0),
            "a triangle unexpectedly joined disconnected components: {xs:?}"
        );
        left_faces += usize::from(xs[0] < 0.0);
        right_faces += usize::from(xs[0] > 0.0);
    }
    assert!(left_faces > 0 && right_faces > 0);
    Ok(())
}

#[test]
fn nonzero_isovalue_controls_the_extracted_surface() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [37; 3])?;
    let options = LevelSetOptions {
        iso_value: 0.58,
        ..LevelSetOptions::default()
    };
    let result = mesh_level_set(grid, options, |position| {
        position
            .into_iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt()
    })?;

    assert!(
        result.topology.is_closed_manifold(),
        "{:#?}",
        result.topology
    );
    let expected = 4.0 * std::f64::consts::PI * options.iso_value.powi(3) / 3.0;
    assert_relative_eq!(
        result.topology.absolute_volume(),
        expected,
        max_relative = 0.05
    );
    Ok(())
}

#[test]
fn prepared_and_cold_paths_are_bit_identical() -> TestResult {
    let grid =
        LevelSetGrid::from_dimensions(bounds([-1.1, -0.9, -1.0], [1.1, 0.9, 1.0]), [31, 29, 30])?;
    let options = LevelSetOptions {
        iso_value: 0.04,
        ..LevelSetOptions::default()
    };
    let field = |position: [f64; 3]| {
        let [x, y, z] = position;
        x * x + 1.25 * y * y + 0.8 * z * z + 0.03 * x * y - 0.55
    };
    let cold = mesh_level_set(grid, options, field)?;
    let prepared = PreparedLevelSet::from_scalar_callback(grid, options.limits, field)?;
    let first = prepared.extract(options)?;
    let repeated = prepared.extract(options)?;

    assert_eq!(cold.mesh, first.mesh);
    assert_eq!(first.mesh, repeated.mesh);
    assert_eq!(cold.topology, first.topology);
    assert_eq!(first.topology, repeated.topology);
    assert!(!cold.metrics.reused_prepared_samples);
    assert!(first.metrics.reused_prepared_samples);
    assert_eq!(first.metrics.sampling_time_this_call, Duration::ZERO);
    Ok(())
}

#[test]
fn scalar_batched_and_dense_paths_are_bit_identical() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [27, 26, 25])?;
    let options = LevelSetOptions {
        batch_size: 113,
        ..LevelSetOptions::default()
    };
    let field = |position: [f64; 3]| {
        let [x, y, z] = position;
        x * x + y * y + z * z - 0.47
    };
    let scalar = mesh_level_set(grid, options, field)?;
    let batched = mesh_level_set_batched(grid, options, |positions, output| {
        for (position, value) in positions.iter().zip(output) {
            *value = field(*position);
        }
    })?;
    let samples = (0..grid.sample_count())
        .map(|index| field(grid.sample_position(index).expect("valid index")))
        .collect::<Vec<_>>();
    let dense =
        PreparedLevelSet::from_dense_samples(grid, &samples, options.limits)?.extract(options)?;

    assert_eq!(scalar.mesh, batched.mesh);
    assert_eq!(scalar.mesh, dense.mesh);
    assert_eq!(scalar.topology, batched.topology);
    assert_eq!(scalar.topology, dense.topology);
    assert_eq!(
        batched.metrics.source_sampling.callback_batches,
        grid.sample_count().div_ceil(options.batch_size)
    );
    assert_eq!(
        batched.metrics.source_sampling.path,
        LevelSetSamplingPath::BatchedCallback
    );
    assert_eq!(
        dense.metrics.source_sampling.path,
        LevelSetSamplingPath::DenseSamples
    );
    Ok(())
}

#[test]
fn invalid_inputs_limits_and_nonfinite_callbacks_are_precise() -> TestResult {
    assert_eq!(
        LevelSetGrid::from_dimensions(bounds([0.0; 3], [1.0; 3]), [1, 2, 2]),
        Err(LevelSetError::InvalidDimensions {
            dimensions: [1, 2, 2]
        })
    );
    assert_eq!(
        LevelSetGrid::from_uniform_spacing(bounds([0.0; 3], [1.0; 3]), 0.0),
        Err(LevelSetError::InvalidSpacing { spacing: [0.0; 3] })
    );
    assert_eq!(
        LevelSetGrid::from_dimensions(
            Bounds::new(Vec3::ZERO, Vec3::new(f32::NAN, 1.0, 1.0)),
            [2; 3]
        ),
        Err(LevelSetError::InvalidBounds)
    );

    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [5, 4, 3])?;
    let limited = LevelSetLimits {
        max_grid_samples: grid.sample_count() - 1,
        ..LevelSetLimits::default()
    };
    assert!(matches!(
        PreparedLevelSet::from_scalar_callback(grid, limited, |_| 0.0),
        Err(LevelSetError::CountLimitExceeded {
            resource: "grid samples",
            required,
            limit,
        })
        if required == grid.sample_count() && limit == grid.sample_count() - 1
    ));

    let bad_index = 17_usize;
    let error =
        PreparedLevelSet::from_scalar_callback(grid, LevelSetLimits::default(), |position| {
            if position == grid.sample_position(bad_index).expect("valid index") {
                f64::NAN
            } else {
                1.0
            }
        })
        .expect_err("non-finite callback must fail");
    assert_eq!(
        error,
        LevelSetError::NonFiniteSample {
            index: bad_index,
            position: grid.sample_position(bad_index).expect("valid index"),
        }
    );

    let batch_error = PreparedLevelSet::from_batched_callback(
        grid,
        7,
        LevelSetLimits::default(),
        |_positions, output| {
            for value in output.iter_mut().skip(1) {
                *value = 1.0;
            }
        },
    )
    .expect_err("an unwritten batch slot must remain NaN");
    assert_eq!(
        batch_error,
        LevelSetError::NonFiniteSample {
            index: 0,
            position: grid.sample_position(0).expect("valid index"),
        }
    );

    assert!(matches!(
        PreparedLevelSet::from_dense_samples(grid, &[0.0; 4], LevelSetLimits::default()),
        Err(LevelSetError::SampleCountMismatch {
            count: 4,
            expected,
        })
        if expected == grid.sample_count()
    ));
    let workspace_limited = LevelSetLimits {
        max_workspace_bytes: 1,
        ..LevelSetLimits::default()
    };
    assert!(matches!(
        PreparedLevelSet::from_scalar_callback(grid, workspace_limited, |_| 1.0),
        Err(LevelSetError::WorkspaceLimitExceeded { .. })
    ));

    let no_surface = mesh_level_set(grid, LevelSetOptions::default(), |_| 1.0)
        .expect_err("uniform field has no surface");
    assert_eq!(no_surface, LevelSetError::NoSurface);

    let vertex_limited = LevelSetOptions {
        limits: LevelSetLimits {
            max_output_vertices: 0,
            ..LevelSetLimits::default()
        },
        ..LevelSetOptions::default()
    };
    assert!(matches!(
        mesh_level_set(grid, vertex_limited, |position| position[0]),
        Err(LevelSetError::CountLimitExceeded {
            resource: "output vertices",
            ..
        })
    ));
    Ok(())
}

#[test]
fn topology_workspace_limit_includes_retained_samples_and_mesh() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [25; 3])?;
    let field = |position| sphere_value(position, [0.0; 3], 0.63);
    let baseline = mesh_level_set(grid, LevelSetOptions::default(), field)?;
    let sample_bytes = grid.sample_count() * size_of::<f64>();
    let vertex_count = baseline.mesh.vertex_count();
    let triangle_count = baseline.mesh.triangle_count();

    let extraction_peak = sample_bytes
        + vertex_count * size_of::<[f64; 3]>()
        + triangle_count * size_of::<[u32; 3]>()
        + vertex_count * 4 * size_of::<u64>();
    let topology_without_samples = vertex_count * size_of::<[f32; 3]>()
        + triangle_count * size_of::<[u32; 3]>()
        + triangle_count * 3 * size_of::<(u64, i8)>()
        + vertex_count * size_of::<u8>();
    let combined_topology_peak = sample_bytes + topology_without_samples;
    let formerly_accepted_peak = extraction_peak.max(topology_without_samples);
    assert!(combined_topology_peak > formerly_accepted_peak);

    let prepared = PreparedLevelSet::from_scalar_callback(grid, LevelSetLimits::default(), field)?;
    let limit = combined_topology_peak - 1;
    assert!(limit >= formerly_accepted_peak);
    let error = prepared
        .extract(LevelSetOptions {
            limits: LevelSetLimits {
                max_workspace_bytes: limit,
                ..LevelSetLimits::default()
            },
            ..LevelSetOptions::default()
        })
        .expect_err("the retained samples must be charged during topology auditing");
    assert_eq!(
        error,
        LevelSetError::WorkspaceLimitExceeded {
            required: combined_topology_peak,
            limit,
        }
    );
    Ok(())
}

#[test]
fn extraction_is_deterministic_across_repeated_prepared_calls() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [32; 3])?;
    let prepared =
        PreparedLevelSet::from_scalar_callback(grid, LevelSetLimits::default(), |position| {
            let [x, y, z] = position;
            (x * x + y * y + z * z - 0.49) * (x + 0.17) + 0.04
        })?;
    let options = LevelSetOptions::default();
    let expected = prepared.extract(options)?;
    for _ in 0..4 {
        let repeated = prepared.extract(options)?;
        assert_eq!(repeated.mesh, expected.mesh);
        assert_eq!(repeated.topology, expected.topology);
        assert_eq!(repeated.metrics.counts, expected.metrics.counts);
    }
    Ok(())
}

#[test]
fn transformed_and_extreme_representable_scales_remain_closed() -> TestResult {
    let center = [48.0_f64, -63.0, 31.0];
    let radius = 0.012_f64;
    let grid = LevelSetGrid::from_dimensions(
        bounds([47.98, -63.02, 30.98], [48.02, -62.98, 31.02]),
        [31; 3],
    )?;
    let transformed = mesh_level_set(grid, LevelSetOptions::default(), |position| {
        sphere_value(position, center, radius)
    })?;
    assert!(
        transformed.topology.is_closed_manifold(),
        "{:#?}",
        transformed.topology
    );
    assert!(transformed.topology.signed_volume > 0.0);

    let scale = 1.0e-30_f64;
    let tiny_grid = LevelSetGrid::from_dimensions(bounds([-2.0e-30; 3], [2.0e-30; 3]), [29; 3])?;
    let tiny = mesh_level_set(tiny_grid, LevelSetOptions::default(), |position| {
        sphere_value(position, [0.0; 3], scale)
    })?;
    assert!(tiny.topology.is_closed_manifold(), "{:#?}", tiny.topology);
    assert!(
        tiny.mesh
            .vertices()
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    assert!(
        tiny.mesh
            .vertices()
            .iter()
            .flatten()
            .any(|value| *value != 0.0)
    );
    assert!(tiny.topology.signed_volume > 0.0);

    // The f32 subtraction of these endpoints would overflow, but callback and
    // normalized extraction arithmetic are intentionally evaluated in f64.
    let huge_grid = LevelSetGrid::from_dimensions(
        bounds([-3.0e38, -2.0e38, -1.0e38], [3.0e38, 2.0e38, 1.0e38]),
        [5, 4, 3],
    )?;
    let huge = mesh_level_set(huge_grid, LevelSetOptions::default(), |position| {
        position[0]
    })?;
    assert!(huge.topology.boundary_edges > 0);
    assert_eq!(huge.topology.degenerate_triangles, 0);
    assert!(
        huge.mesh
            .vertices()
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    Ok(())
}

#[test]
fn spacing_constructor_preserves_bounds_and_caps_actual_spacing() -> TestResult {
    let source_bounds = bounds([-1.0, -2.0, -0.5], [1.0, 2.0, 0.5]);
    let requested = [0.31, 0.52, 0.19];
    let grid = LevelSetGrid::from_spacing(source_bounds, requested)?;
    assert_eq!(grid.bounds(), source_bounds);
    for (actual, requested) in grid.spacing().into_iter().zip(requested) {
        assert!(actual <= requested);
        assert!(actual > 0.0);
    }
    assert_eq!(grid.sample_position(0), Some([-1.0, -2.0, -0.5]));
    assert_eq!(
        grid.sample_position(grid.sample_count() - 1),
        Some([1.0, 2.0, 0.5])
    );
    Ok(())
}

/// Release-only manual A/B. This separates retained sampling from extraction;
/// it makes no GPU claim because callback cost and grid residency determine
/// whether a GPU sampling path could amortize dispatch and transfer overhead.
#[test]
#[ignore = "manual release A/B for prepared repeated extraction versus cold resampling"]
fn prepared_repeated_extraction_ab_against_cold_resampling() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [48; 3])?;
    let options = LevelSetOptions::default();
    let field = |position: [f64; 3]| {
        let [x, y, z] = position;
        let ripple = (x * 8.0).sin() * (y * 7.0).cos() * (z * 6.0).sin() * 0.012;
        x * x + y * y + z * z - 0.52 + ripple
    };
    let prepared = PreparedLevelSet::from_scalar_callback(grid, options.limits, field)?;
    let expected = prepared.extract(options)?;

    for _ in 0..3 {
        black_box(prepared.extract(options)?);
        black_box(mesh_level_set(grid, options, field)?);
    }
    let mut prepared_times = Vec::new();
    let mut cold_times = Vec::new();
    for iteration in 0..15 {
        if iteration % 2 == 0 {
            prepared_times.push(elapsed(|| prepared.extract(options).expect("prepared")));
            cold_times.push(elapsed(|| {
                mesh_level_set(grid, options, field).expect("cold")
            }));
        } else {
            cold_times.push(elapsed(|| {
                mesh_level_set(grid, options, field).expect("cold")
            }));
            prepared_times.push(elapsed(|| prepared.extract(options).expect("prepared")));
        }
    }
    prepared_times.sort_unstable();
    cold_times.sort_unstable();
    let prepared_median = prepared_times[prepared_times.len() / 2];
    let cold_median = cold_times[cold_times.len() / 2];
    let repeated = prepared.extract(options)?;
    assert_eq!(repeated.mesh, expected.mesh);
    eprintln!(
        "level-set A/B: prepared median {:.3} ms, cold median {:.3} ms, speedup {:.2}x",
        prepared_median.as_secs_f64() * 1_000.0,
        cold_median.as_secs_f64() * 1_000.0,
        cold_median.as_secs_f64() / prepared_median.as_secs_f64()
    );
    Ok(())
}

fn elapsed<T>(callback: impl FnOnce() -> T) -> Duration {
    let started = Instant::now();
    black_box(callback());
    started.elapsed()
}

/// Common scalar-volume preflight, not a competitor performance certificate.
/// All field samples are exactly representable in both f32 and f64. The
/// floating radial checks below are diagnostics, not an exact embedding proof.
#[test]
fn dense_shared_f32_fields_are_closed_and_radially_consistent() -> TestResult {
    for cells in [32_u32, 64] {
        for coefficients in [[1_i64, 1, 1], [9, 16, 25]] {
            let sphere = coefficients == [1, 1, 1];
            let rhs = if sphere { 6400 } else { 36864 };
            let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [cells + 1; 3])?;
            let side = (cells + 1) as usize;
            let mut samples = Vec::with_capacity(grid.sample_count());
            for index in 0..grid.sample_count() {
                let coordinate = [index % side, (index / side) % side, index / (side * side)];
                let q: [i64; 3] = std::array::from_fn(|axis| {
                    -128 + 256 * coordinate[axis] as i64 / i64::from(cells) - [8, -4, 6][axis]
                });
                let numerator: i64 = (0..3)
                    .map(|axis| coefficients[axis] * q[axis] * q[axis])
                    .sum::<i64>()
                    - rhs;
                let value = numerator as f64 / 16384.0;
                assert_eq!(f64::from(value as f32), value);
                samples.push(value);
            }
            let options = LevelSetOptions::default();
            let prepared = PreparedLevelSet::from_dense_samples(grid, &samples, options.limits)?;
            let result = prepared.extract(options)?;
            assert!(
                result.topology.is_closed_manifold(),
                "cells={cells} sphere={sphere}: {:?}",
                result.topology
            );
            assert_eq!(result.topology.degenerate_triangles, 0);
            assert!(result.topology.signed_volume > 0.0);
            let center = glam::DVec3::new(1.0 / 16.0, -1.0 / 32.0, 3.0 / 64.0);
            let scale = if sphere {
                glam::DVec3::splat(8.0 / 5.0)
            } else {
                glam::DVec3::new(2.0, 8.0 / 3.0, 10.0 / 3.0)
            };
            for triangle in result.mesh.triangles() {
                let [a, b, c] =
                    triangle.map(|index| (result.mesh.vertex(index).as_dvec3() - center) * scale);
                let normal = (b - a).cross(c - a);
                // A plane lower bound alone can be overly conservative for
                // small clamped facets. Test the triangle's closest point.
                let projection = normal * (normal.dot(a) / normal.length_squared());
                let edges = [(a, b), (b, c), (c, a)];
                let projection_inside = edges.iter().all(|&(start, end)| {
                    (end - start).cross(projection - start).dot(normal) >= 0.0
                });
                let distance = if projection_inside {
                    projection.length()
                } else {
                    edges
                        .into_iter()
                        .map(|(start, end)| {
                            let edge = end - start;
                            let t = (-start.dot(edge) / edge.length_squared()).clamp(0.0, 1.0);
                            (start + t * edge).length()
                        })
                        .fold(f64::INFINITY, f64::min)
                };
                assert!(
                    distance >= 31.0 / 32.0,
                    "radial lower diagnostic failed: cells={cells} sphere={sphere} distance={distance}"
                );
                assert!([a, b, c].into_iter().all(|p| p.length() <= 33.0 / 32.0));
                assert!(normal.dot((a + b + c) / 3.0) > 0.0);
            }
        }
    }
    Ok(())
}

/// `extract` must equal the frozen one-thread `extract_reference` bit for
/// bit: vertices, triangles, the topology report (signed volume bits) and the
/// counts, or the same error.
fn assert_matches_reference(prepared: &PreparedLevelSet, options: LevelSetOptions, case: &str) {
    let actual = prepared.extract(options);
    let expected = prepared.extract_reference(options);
    match (actual, expected) {
        (Ok(actual), Ok(expected)) => {
            assert!(actual.mesh == expected.mesh, "mesh, {case}");
            assert_eq!(actual.mesh.fingerprint(), expected.mesh.fingerprint(), "fingerprint, {case}");
            assert_eq!(actual.topology, expected.topology, "topology, {case}");
            assert_eq!(
                actual.topology.signed_volume.to_bits(),
                expected.topology.signed_volume.to_bits(),
                "signed volume bits, {case}"
            );
            assert_eq!(actual.metrics.counts, expected.metrics.counts, "counts, {case}");
        }
        (Err(actual), Err(expected)) => assert_eq!(actual, expected, "error, {case}"),
        (actual, expected) => panic!(
            "{case}: parallel {:?} vs reference {:?}",
            actual.map(|_| ()),
            expected.map(|_| ())
        ),
    }
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn parallel_extraction_equals_the_frozen_reference() -> TestResult {
    // Spheres, an off-center blob pair, exact-isovalue samples, a plane and
    // a random field (many small pieces, every sign pattern), on grids above
    // the parallel threshold with uneven slab splits. Widths 65 and 129 put a
    // cell across a 64-sample word of the row scan.
    let cases: [(&str, [u32; 3]); 8] = [
        ("word edge", [65, 30, 14]),
        ("two words", [129, 20, 12]),
        ("cube 33", [33; 3]),
        ("tall", [20, 24, 61]),
        ("flat", [90, 70, 10]),
        ("odd", [37, 29, 43]),
        ("cube 48", [48; 3]),
        ("thin slabs", [64, 64, 17]),
    ];
    for (name, dimensions) in cases {
        let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), dimensions)?;
        let count = grid.sample_count();
        let position = |index: usize| grid.sample_position(index).unwrap();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ count as u64;
        let fields: Vec<(&str, Vec<f64>)> = vec![
            ("sphere", (0..count).map(|i| sphere_value(position(i), [0.1, -0.05, 0.2], 0.7)).collect()),
            (
                "two blobs",
                (0..count)
                    .map(|i| {
                        sphere_value(position(i), [-0.4, 0.0, 0.0], 0.35)
                            .min(sphere_value(position(i), [0.45, 0.1, -0.2], 0.3))
                    })
                    .collect(),
            ),
            (
                "exact isovalue",
                (0..count)
                    .map(|i| {
                        let value = sphere_value(position(i), [0.0; 3], 0.6);
                        // Snap to a coarse lattice so many samples equal 0.
                        (value * 8.0).round() / 8.0
                    })
                    .collect(),
            ),
            ("plane", (0..count).map(|i| position(i)[2] * 0.7 + position(i)[0] * 0.2 - 0.05).collect()),
            (
                "random",
                (0..count)
                    .map(|_| (next_random(&mut state) % 2001) as f64 / 1000.0 - 1.0)
                    .collect(),
            ),
        ];
        for (field_name, samples) in fields {
            let prepared =
                PreparedLevelSet::from_dense_samples(grid, &samples, LevelSetLimits::default())?;
            for iso_value in [0.0, 0.125, -0.3] {
                let options = LevelSetOptions {
                    iso_value,
                    ..LevelSetOptions::default()
                };
                assert_matches_reference(&prepared, options, &format!("{name} {field_name} iso {iso_value}"));
            }
        }
    }
    Ok(())
}

#[test]
fn parallel_extraction_limits_and_no_surface_equal_the_frozen_reference() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [40; 3])?;
    let samples: Vec<f64> = (0..grid.sample_count())
        .map(|index| sphere_value(grid.sample_position(index).unwrap(), [0.0; 3], 0.8))
        .collect();
    let prepared = PreparedLevelSet::from_dense_samples(grid, &samples, LevelSetLimits::default())?;
    let full = prepared.extract_reference(LevelSetOptions::default())?;
    let vertices = full.mesh.vertex_count();
    let triangles = full.mesh.triangle_count();
    for (max_output_vertices, max_output_triangles) in [
        (vertices - 1, usize::MAX),
        (vertices, usize::MAX),
        (usize::MAX, triangles - 1),
        (usize::MAX, triangles),
        (vertices / 2, triangles / 3),
        // Far below the output: the slabs stop early on the shared budget.
        (1, usize::MAX),
        (usize::MAX, 1),
        (vertices / 64, triangles / 64),
    ] {
        let options = LevelSetOptions {
            limits: LevelSetLimits {
                max_output_vertices,
                max_output_triangles,
                ..LevelSetLimits::default()
            },
            ..LevelSetOptions::default()
        };
        assert_matches_reference(
            &prepared,
            options,
            &format!("limits {max_output_vertices} {max_output_triangles}"),
        );
    }
    // Workspace limits around the extraction and topology needs.
    let base = LevelSetLimits::default();
    for shrink in [1_usize, 64, 4_096, 1 << 20, samples.len() * 8 / 2] {
        let options = LevelSetOptions {
            limits: LevelSetLimits {
                max_workspace_bytes: (samples.len() * 8 + vertices * 24 + triangles * 12 + vertices * 32)
                    .saturating_sub(shrink)
                    .min(base.max_workspace_bytes),
                ..base
            },
            ..LevelSetOptions::default()
        };
        assert_matches_reference(&prepared, options, &format!("workspace shrink {shrink}"));
    }
    for iso_value in [10.0, -10.0] {
        let options = LevelSetOptions {
            iso_value,
            ..LevelSetOptions::default()
        };
        assert_matches_reference(&prepared, options, &format!("no surface {iso_value}"));
    }
    Ok(())
}

/// Every sign pattern of one cell and of two face-adjacent cells (along each
/// axis), with generic crossings (+-1 samples, all crossings at midpoints)
/// and with random magnitudes and exact-isovalue samples. The lattice path
/// takes the orientation conflicts from the structure when every triangle
/// has its generic orientation: this checks that those orientations agree on
/// every shared segment (the reference then finds no conflict), and that
/// every output equals the reference, boundary edges included.
#[test]
fn every_sign_pattern_of_two_adjacent_cells_equals_the_reference() -> TestResult {
    let mut state = 0x51_7cc1_b727_220a_u64;
    for dimensions in [[2_u32, 2, 2], [3, 2, 2], [2, 3, 2], [2, 2, 3]] {
        let grid = LevelSetGrid::from_dimensions(bounds([-1.0, -0.5, 0.0], [1.0, 0.75, 2.5]), dimensions)?;
        let count = grid.sample_count();
        for pattern in 0..1_u32 << count {
            let inside = |sample: usize| pattern >> sample & 1 != 0;
            let generic: Vec<f64> = (0..count).map(|sample| if inside(sample) { -1.0 } else { 1.0 }).collect();
            let prepared = PreparedLevelSet::from_dense_samples(grid, &generic, LevelSetLimits::default())?;
            let reference = prepared.extract_reference(LevelSetOptions::default());
            if let Ok(reference) = &reference {
                assert_eq!(reference.topology.orientation_conflicts, 0, "{dimensions:?} {pattern:#x}");
                assert_eq!(reference.topology.non_manifold_edges, 0, "{dimensions:?} {pattern:#x}");
                assert_eq!(reference.topology.unreferenced_vertices, 0, "{dimensions:?} {pattern:#x}");
            }
            assert_matches_reference(&prepared, LevelSetOptions::default(), &format!("{dimensions:?} {pattern:#x}"));
            let random: Vec<f64> = (0..count)
                .map(|sample| {
                    let magnitude = match next_random(&mut state) % 8 {
                        0 => 0.0,
                        1 => 1.0e-300,
                        2 => 1.0e250,
                        _ => (next_random(&mut state) % 1000 + 1) as f64 / 997.0,
                    };
                    if inside(sample) { -magnitude - f64::MIN_POSITIVE } else { magnitude }
                })
                .collect();
            let prepared = PreparedLevelSet::from_dense_samples(grid, &random, LevelSetLimits::default())?;
            assert_matches_reference(&prepared, LevelSetOptions::default(), &format!("random {dimensions:?} {pattern:#x}"));
        }
    }
    Ok(())
}

/// The lattice extraction's output does not depend on the thread count.
#[test]
fn extraction_is_identical_across_thread_counts() -> TestResult {
    let grid = LevelSetGrid::from_dimensions(bounds([-1.0; 3], [1.0; 3]), [70, 41, 57])?;
    let samples: Vec<f64> = (0..grid.sample_count())
        .map(|index| {
            let p = grid.sample_position(index).unwrap();
            sphere_value(p, [0.1, -0.2, 0.05], 0.6).min(sphere_value(p, [-0.5, 0.4, 0.3], 0.3))
        })
        .collect();
    let prepared = PreparedLevelSet::from_dense_samples(grid, &samples, LevelSetLimits::default())?;
    let expected = prepared.extract_reference(LevelSetOptions::default())?;
    for threads in [1, 2, 7, 32] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        let actual = pool.install(|| prepared.extract(LevelSetOptions::default()))?;
        assert!(actual.mesh == expected.mesh, "{threads} threads");
        assert_eq!(actual.topology, expected.topology, "{threads} threads");
        assert_eq!(actual.topology.signed_volume.to_bits(), expected.topology.signed_volume.to_bits());
        assert_eq!(actual.metrics.counts, expected.metrics.counts, "{threads} threads");
    }
    Ok(())
}
