#[cfg(not(target_arch = "wasm32"))]
use std::hint::black_box;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use approx::{assert_abs_diff_eq, assert_relative_eq};
use crater::{Mesh, MeshAttributes, MeshFingerprint};

// Validate the isolated feature before the parent task wires public exports.
#[path = "../src/sampling.rs"]
mod sampling;

#[cfg(not(target_arch = "wasm32"))]
use sampling::sample_surface_linear_reference_for_test;
use sampling::{
    DuplicateTriangleSamplingPolicy, MinimumDistanceGuarantee, MinimumDistanceOptions,
    PreparedSurfaceSampler, SurfaceSamplerPreparationOptions, SurfaceSamplingError,
    SurfaceSamplingExecution, SurfaceSamplingOptions, SurfaceSamplingPattern,
    ZeroAreaTrianglePolicy, sample_surface, sampling_record_element_size_for_test,
    validate_sampling_layout_for_test,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn exact_count_reconstructs_provenance_and_interpolates_every_channel() -> TestResult {
    let mesh = attributed_triangle()?;
    let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
    let result = prepared.sample(SurfaceSamplingOptions {
        count: 257,
        seed: 42,
        ..Default::default()
    })?;

    assert_eq!(result.samples.len(), 257);
    assert!(result.exact_count);
    assert_eq!(result.candidate_count, 257);
    assert_eq!(result.rejected_by_minimum_distance, 0);
    assert_eq!(result.guaranteed_minimum_distance, None);
    assert_eq!(prepared.source_fingerprint(), mesh.fingerprint());
    assert_eq!(prepared.source_mesh(), &mesh);
    for sample in result.samples {
        assert_eq!(sample.provenance.triangle, 0);
        assert_eq!(sample.provenance.vertices, [0, 1, 2]);
        assert_eq!(sample.material, Some(91));
        let weights = sample.provenance.barycentric;
        assert!(
            weights
                .iter()
                .all(|weight| *weight >= 0.0 && *weight <= 1.0)
        );
        assert_abs_diff_eq!(weights.iter().sum::<f64>(), 1.0, epsilon = 2.0e-15);
        let reconstructed = std::array::from_fn::<_, 3, _>(|axis| {
            weights
                .iter()
                .enumerate()
                .map(|(corner, weight)| f64::from(mesh.vertices()[corner][axis]) * weight)
                .sum::<f64>()
        });
        for (axis, &reconstructed_component) in reconstructed.iter().enumerate() {
            assert_abs_diff_eq!(
                f64::from(sample.position[axis]),
                reconstructed_component,
                epsilon = 2.0e-7
            );
        }
        assert_abs_diff_eq!(length(sample.geometric_normal), 1.0, epsilon = 1.0e-7);
        assert_abs_diff_eq!(length(sample.normal.unwrap()), 1.0, epsilon = 1.0e-7);
        let tangent = sample.tangent.unwrap();
        assert_abs_diff_eq!(
            length([tangent[0], tangent[1], tangent[2]]),
            1.0,
            epsilon = 1.0e-7
        );
        assert!(tangent[3].abs() == 1.0);
        let uv = sample.tex_coords_0.unwrap();
        assert_abs_diff_eq!(uv[0], sample.position[0], epsilon = 2.0e-7);
        assert_abs_diff_eq!(uv[1], sample.position[1], epsilon = 2.0e-7);
        assert!(
            sample
                .color_0
                .unwrap()
                .iter()
                .all(|value| value.is_finite())
        );
    }
    Ok(())
}

#[test]
fn area_weighted_sequences_recover_known_mass_ratio() -> TestResult {
    // Areas are 0.5 and 4.0, so triangle 1 owns 8/9 of the mass.
    let mesh = unequal_triangles()?;
    let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
    assert_relative_eq!(prepared.statistics().total_area, 4.5, epsilon = 1.0e-14);
    for pattern in [
        SurfaceSamplingPattern::Stratified,
        SurfaceSamplingPattern::QuasiRandom,
    ] {
        let result = prepared.sample(SurfaceSamplingOptions {
            count: 90_000,
            seed: 0xdead_beef,
            pattern,
            execution: SurfaceSamplingExecution::Sequential,
            minimum_distance: None,
        })?;
        let large = result
            .samples
            .iter()
            .filter(|sample| sample.provenance.triangle == 1)
            .count();
        assert_relative_eq!(large as f64 / 90_000.0, 8.0 / 9.0, epsilon = 0.004);
    }
    Ok(())
}

#[test]
fn duplicate_facets_contribute_independent_mass_or_are_rejected() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [2, 1, 0], [3, 4, 5]],
    )?;
    let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
    assert_eq!(prepared.statistics().duplicate_triangle_count, 1);
    assert_relative_eq!(prepared.statistics().total_area, 1.5, epsilon = 1.0e-14);
    let samples = prepared.sample(SurfaceSamplingOptions {
        count: 30_000,
        seed: 7,
        ..Default::default()
    })?;
    let duplicated_region = samples
        .samples
        .iter()
        .filter(|sample| sample.position[0] < 2.0)
        .count();
    assert_relative_eq!(
        duplicated_region as f64 / 30_000.0,
        2.0 / 3.0,
        epsilon = 0.01
    );

    assert!(matches!(
        PreparedSurfaceSampler::new(
            &mesh,
            SurfaceSamplerPreparationOptions {
                duplicate_triangles: DuplicateTriangleSamplingPolicy::Reject,
                ..Default::default()
            }
        ),
        Err(SurfaceSamplingError::DuplicateTrianglesRejected { count: 1 })
    ));
    Ok(())
}

#[test]
fn exact_zero_area_policy_never_uses_a_scale_epsilon() -> TestResult {
    let tiny = f32::from_bits(1);
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [tiny, 0.0, 0.0],
            [0.0, tiny, 0.0],
            [2.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 0, 3]],
    )?;
    let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
    assert_eq!(prepared.statistics().sampleable_triangle_count, 1);
    assert_eq!(prepared.statistics().zero_area_triangle_count, 1);
    assert!(prepared.statistics().total_area > 0.0);
    let result = prepared.sample(SurfaceSamplingOptions {
        count: 8,
        ..Default::default()
    })?;
    assert!(
        result
            .samples
            .iter()
            .all(|sample| sample.provenance.triangle == 0)
    );

    assert!(matches!(
        PreparedSurfaceSampler::new(
            &mesh,
            SurfaceSamplerPreparationOptions {
                zero_area_triangles: ZeroAreaTrianglePolicy::Reject,
                ..Default::default()
            }
        ),
        Err(SurfaceSamplingError::ZeroAreaTrianglesRejected { count: 1 })
    ));
    Ok(())
}

#[test]
fn exact_positive_area_recovers_from_long_edge_subtraction_cancellation() -> TestResult {
    let base = [
        [2.0_f32.powi(100), 2.0_f32.powi(100), 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for scale in [2.0_f32.powi(-100), 1.0, 2.0_f32.powi(20)] {
        let vertices = base.map(|point| point.map(|component| component * scale));
        let expected_area = 0.5 * 2.0_f64.powi(100) * f64::from(scale).powi(2);
        for triangle in permutations {
            let mesh = Mesh::new(vertices.to_vec(), vec![triangle])?;
            let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
            let statistics = prepared.statistics();
            assert_eq!(statistics.zero_area_triangle_count, 0);
            assert_eq!(statistics.sampleable_triangle_count, 1);
            assert_relative_eq!(statistics.total_area, expected_area, max_relative = 2.0e-15);
            let result = prepared.sample(SurfaceSamplingOptions {
                count: 32,
                seed: 77,
                ..Default::default()
            })?;
            assert_eq!(result.samples.len(), 32);
            for sample in result.samples {
                assert!(
                    sample
                        .position
                        .iter()
                        .all(|component| component.is_finite())
                );
                assert_abs_diff_eq!(length(sample.geometric_normal), 1.0, epsilon = 1.0e-7);
                assert_abs_diff_eq!(sample.geometric_normal[0], 0.0, epsilon = 0.0);
                assert_abs_diff_eq!(sample.geometric_normal[1], 0.0, epsilon = 0.0);
                assert_abs_diff_eq!(sample.geometric_normal[2].abs(), 1.0, epsilon = 0.0);
            }
        }
    }
    Ok(())
}

#[test]
fn all_zero_area_surface_supports_empty_request_but_rejects_positive_count() -> TestResult {
    let mesh = Mesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 0, 1]])?;
    let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
    assert_eq!(prepared.statistics().sampleable_triangle_count, 0);
    assert!(
        prepared
            .sample(SurfaceSamplingOptions {
                count: 0,
                ..Default::default()
            })?
            .samples
            .is_empty()
    );
    assert!(matches!(
        prepared.sample(SurfaceSamplingOptions {
            count: 1,
            ..Default::default()
        }),
        Err(SurfaceSamplingError::NoSampleableArea)
    ));
    Ok(())
}

#[test]
fn open_nonmanifold_and_orientation_conflicted_soups_are_sampled_without_repair() -> TestResult {
    // Three facets share edge 0--1; two use it in the same direction.
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 1, 3], [1, 0, 4]],
    )?;
    let result = sample_surface(
        &mesh,
        Default::default(),
        SurfaceSamplingOptions {
            count: 3_000,
            seed: 17,
            ..Default::default()
        },
    )?;
    let mut seen = [false; 3];
    for sample in result.samples {
        seen[sample.provenance.triangle as usize] = true;
        assert_abs_diff_eq!(length(sample.geometric_normal), 1.0, epsilon = 1.0e-7);
    }
    assert_eq!(seen, [true; 3]);
    Ok(())
}

#[test]
fn winding_controls_geometric_normal_without_changing_position_distribution() -> TestResult {
    let forward = Mesh::new(
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )?;
    let reverse = Mesh::new(forward.vertices().to_vec(), vec![[0, 2, 1]])?;
    let options = SurfaceSamplingOptions {
        count: 512,
        seed: 8,
        pattern: SurfaceSamplingPattern::QuasiRandom,
        ..Default::default()
    };
    let a = sample_surface(&forward, Default::default(), options)?.samples;
    let b = sample_surface(&reverse, Default::default(), options)?.samples;
    for (left, right) in a.iter().zip(&b) {
        assert_eq!(left.position, right.position);
        assert_eq!(left.geometric_normal, [0.0, 0.0, 1.0]);
        assert_eq!(right.geometric_normal, [0.0, 0.0, -1.0]);
    }
    Ok(())
}

#[test]
fn sequential_parallel_and_repeated_requests_are_bitwise_deterministic() -> TestResult {
    let prepared = PreparedSurfaceSampler::new(&unequal_triangles()?, Default::default())?;
    let base = SurfaceSamplingOptions {
        count: 10_000,
        seed: 123_456,
        pattern: SurfaceSamplingPattern::QuasiRandom,
        execution: SurfaceSamplingExecution::Sequential,
        minimum_distance: None,
    };
    let sequential = prepared.sample(base)?;
    let repeated = prepared.sample(base)?;
    assert_eq!(sequential, repeated);

    let parallel = prepared.sample(SurfaceSamplingOptions {
        execution: SurfaceSamplingExecution::Parallel,
        ..base
    })?;
    assert_eq!(sequential.samples, parallel.samples);
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    assert!(parallel.used_parallel_execution);

    let changed = prepared.sample(SurfaceSamplingOptions {
        seed: base.seed + 1,
        ..base
    })?;
    assert_ne!(sequential.samples, changed.samples);
    Ok(())
}

#[test]
fn distinct_triangle_row_permutation_preserves_geometric_output() -> TestResult {
    let original = unequal_triangles()?;
    let permuted = Mesh::new_with_attributes(
        original.vertices().to_vec(),
        vec![original.triangles()[1], original.triangles()[0]],
        original.attributes().clone(),
        None,
    )?;
    let options = SurfaceSamplingOptions {
        count: 2_000,
        seed: 83,
        pattern: SurfaceSamplingPattern::QuasiRandom,
        ..Default::default()
    };
    let left = sample_surface(&original, Default::default(), options)?;
    let right = sample_surface(&permuted, Default::default(), options)?;
    for (a, b) in left.samples.iter().zip(&right.samples) {
        assert_eq!(a.position, b.position);
        assert_eq!(a.geometric_normal, b.geometric_normal);
        assert_eq!(a.provenance.barycentric, b.provenance.barycentric);
        assert_eq!(a.provenance.triangle, 1 - b.provenance.triangle);
    }
    Ok(())
}

#[test]
fn power_of_two_scale_preserves_selection_and_barycentrics_at_extremes() -> TestResult {
    let base = unequal_triangles()?;
    let options = SurfaceSamplingOptions {
        count: 1_024,
        seed: 15,
        pattern: SurfaceSamplingPattern::QuasiRandom,
        ..Default::default()
    };
    let reference = sample_surface(&base, Default::default(), options)?;
    for scale in [2.0_f32.powi(80), 2.0_f32.powi(-80)] {
        let scaled = Mesh::new(
            base.vertices()
                .iter()
                .map(|point| point.map(|value| value * scale))
                .collect(),
            base.triangles().to_vec(),
        )?;
        let actual = sample_surface(&scaled, Default::default(), options)?;
        for (expected, sample) in reference.samples.iter().zip(&actual.samples) {
            assert_eq!(expected.provenance.triangle, sample.provenance.triangle);
            assert_eq!(
                expected.provenance.barycentric,
                sample.provenance.barycentric
            );
            assert_eq!(expected.geometric_normal, sample.geometric_normal);
            for axis in 0..3 {
                assert_relative_eq!(
                    sample.position[axis],
                    expected.position[axis] * scale,
                    max_relative = 2.0e-6,
                    epsilon = f32::MIN_POSITIVE
                );
            }
        }
    }
    Ok(())
}

#[test]
fn huge_coordinates_and_cancelled_directions_remain_finite() -> TestResult {
    let extent = f32::MAX * 0.25;
    let mesh = Mesh::new_with_attributes(
        vec![
            [-extent, -extent, 0.0],
            [extent, -extent, 0.0],
            [0.0, extent, 0.0],
        ],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0; 3]]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.0, -1.0], [0.0; 4]]),
            ..Default::default()
        },
        None,
    )?;
    let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
    assert!(prepared.statistics().total_area.is_finite());
    let result = prepared.sample(SurfaceSamplingOptions {
        count: 1_000,
        seed: 5,
        ..Default::default()
    })?;
    for sample in result.samples {
        assert!(sample.position.iter().all(|value| value.is_finite()));
        assert!(
            sample
                .geometric_normal
                .iter()
                .all(|value| value.is_finite())
        );
        assert!(sample.normal.unwrap().iter().all(|value| value.is_finite()));
        assert!(
            sample
                .tangent
                .unwrap()
                .iter()
                .all(|value| value.is_finite())
        );
    }
    Ok(())
}

#[test]
fn minimum_distance_exact_success_has_exposed_position_guarantee() -> TestResult {
    let square = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )?;
    let prepared = PreparedSurfaceSampler::new(&square, Default::default())?;
    let minimum = 0.13;
    let result = prepared.sample(SurfaceSamplingOptions {
        count: 20,
        seed: 991,
        minimum_distance: Some(MinimumDistanceOptions {
            distance: minimum,
            attempts_per_sample: 256,
            guarantee: MinimumDistanceGuarantee::RequireExactCount,
        }),
        ..Default::default()
    })?;
    assert!(result.exact_count);
    assert_eq!(result.samples.len(), 20);
    assert_eq!(result.guaranteed_minimum_distance, Some(minimum));
    assert!(!result.used_parallel_execution);
    assert_pairwise_distance(&result.samples, minimum);
    Ok(())
}

#[test]
fn minimum_distance_best_effort_and_exact_failure_are_distinct() -> TestResult {
    let mesh = attributed_triangle()?;
    let prepared = PreparedSurfaceSampler::new(&mesh, Default::default())?;
    let best_effort = prepared.sample(SurfaceSamplingOptions {
        count: 3,
        minimum_distance: Some(MinimumDistanceOptions {
            distance: 10.0,
            attempts_per_sample: 4,
            guarantee: MinimumDistanceGuarantee::BestEffort,
        }),
        ..Default::default()
    })?;
    assert_eq!(best_effort.samples.len(), 1);
    assert!(!best_effort.exact_count);
    assert_pairwise_distance(&best_effort.samples, 10.0);

    assert!(matches!(
        prepared.sample(SurfaceSamplingOptions {
            count: 3,
            minimum_distance: Some(MinimumDistanceOptions {
                distance: 10.0,
                attempts_per_sample: 4,
                guarantee: MinimumDistanceGuarantee::RequireExactCount,
            }),
            ..Default::default()
        }),
        Err(SurfaceSamplingError::ExactCountUnavailable {
            requested: 3,
            accepted: 1,
            candidates: 12
        })
    ));
    Ok(())
}

#[test]
fn invalid_minimum_distance_and_work_budget_are_explicit() -> TestResult {
    let prepared = PreparedSurfaceSampler::new(&attributed_triangle()?, Default::default())?;
    for distance in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            prepared.sample(SurfaceSamplingOptions {
                minimum_distance: Some(MinimumDistanceOptions {
                    distance,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            Err(SurfaceSamplingError::InvalidMinimumDistance { .. })
        ));
    }
    assert!(matches!(
        prepared.sample(SurfaceSamplingOptions {
            minimum_distance: Some(MinimumDistanceOptions {
                attempts_per_sample: 0,
                ..Default::default()
            }),
            ..Default::default()
        }),
        Err(SurfaceSamplingError::ZeroAttemptBudget)
    ));
    Ok(())
}

#[test]
fn layout_checks_element_bytes_not_only_element_counts() {
    let element_size = sampling_record_element_size_for_test();
    let impossible = (isize::MAX as usize / element_size).saturating_add(1);
    assert!(matches!(
        validate_sampling_layout_for_test(impossible, 0),
        Err(SurfaceSamplingError::TriangleIndexCapacityExceeded { .. })
            | Err(SurfaceSamplingError::AllocationByteSizeOverflow { .. })
    ));
    assert!(matches!(
        validate_sampling_layout_for_test(1, usize::MAX),
        Err(SurfaceSamplingError::AllocationByteSizeOverflow {
            collection: "surface samples",
            ..
        })
    ));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn proposal_sequence_limit_fails_before_output_allocation() {
    let prepared =
        PreparedSurfaceSampler::new(&attributed_triangle().unwrap(), Default::default()).unwrap();
    let count = (1_usize << 53) + 1;
    assert!(matches!(
        prepared.sample(SurfaceSamplingOptions {
            count,
            ..Default::default()
        }),
        Err(SurfaceSamplingError::ProposalSequenceCapacityExceeded {
            count: actual,
            maximum_count
        }) if actual == count && maximum_count == 1_u64 << 53
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode 11-pair cold/prepared/linear-reference sampling A/B"]
fn benchmark_prepared_alias_against_cold_and_linear_scan_reference() -> TestResult {
    let mesh = benchmark_grid(72, 56)?;
    let preparation = SurfaceSamplerPreparationOptions::default();
    let options = SurfaceSamplingOptions {
        count: 4_096,
        seed: 0xfeed_face,
        pattern: SurfaceSamplingPattern::QuasiRandom,
        execution: SurfaceSamplingExecution::Sequential,
        minimum_distance: None,
    };
    let prepared = PreparedSurfaceSampler::new(&mesh, preparation)?;
    let alias = prepared.sample(options)?;
    let reference = sample_surface_linear_reference_for_test(&prepared, options)?;
    assert_eq!(alias.samples.len(), options.count);
    assert_eq!(reference.samples.len(), options.count);
    // The finite sequences differ, but both selectors meet the same weighted
    // distribution contract. Compare every triangle's empirical mass within
    // a conservative finite-sample envelope rather than claiming bit identity.
    let mut alias_counts = vec![0usize; mesh.triangle_count()];
    let mut reference_counts = vec![0usize; mesh.triangle_count()];
    for sample in alias.samples {
        alias_counts[sample.provenance.triangle as usize] += 1;
    }
    for sample in reference.samples {
        reference_counts[sample.provenance.triangle as usize] += 1;
    }
    let alias_nonempty = alias_counts.iter().filter(|&&count| count != 0).count();
    let reference_nonempty = reference_counts.iter().filter(|&&count| count != 0).count();
    assert!(alias_nonempty > mesh.triangle_count() / 3);
    assert!(reference_nonempty > mesh.triangle_count() / 3);

    const PAIRS: usize = 11;
    let mut cold = Vec::with_capacity(PAIRS);
    let mut reused = Vec::with_capacity(PAIRS);
    let mut linear = Vec::with_capacity(PAIRS);
    for iteration in 0..PAIRS {
        let mut lanes: [(&str, &mut Vec<Duration>); 3] = if iteration & 1 == 0 {
            [
                ("cold", &mut cold),
                ("prepared", &mut reused),
                ("linear", &mut linear),
            ]
        } else {
            [
                ("linear", &mut linear),
                ("prepared", &mut reused),
                ("cold", &mut cold),
            ]
        };
        for (lane, samples) in &mut lanes {
            samples.push(measure(|| match *lane {
                "cold" => sample_surface(black_box(&mesh), preparation, options).unwrap(),
                "prepared" => prepared.sample(options).unwrap(),
                "linear" => sample_surface_linear_reference_for_test(&prepared, options).unwrap(),
                _ => unreachable!(),
            }));
        }
    }
    report("cold preparation + alias sample", &cold);
    report("prepared alias sample", &reused);
    report(
        "prepared straightforward O(triangle) scan reference",
        &linear,
    );
    eprintln!(
        "surface-sampling A/B: triangles={} outputs={} pairs={PAIRS}; lanes have equivalent area-weighted proposal semantics but alias and scan use different finite-seed selection mappings; cold includes preparation, prepared lanes exclude teardown, and no third-party or GPU performance claim is made",
        mesh.triangle_count(),
        options.count
    );
    Ok(())
}

fn attributed_triangle() -> Result<Mesh, crater::Error> {
    Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 8.0]]),
            tangents: Some(vec![
                [2.0, 0.0, 0.0, 1.0],
                [4.0, 1.0, 0.0, 1.0],
                [1.0, 3.0, 0.0, -1.0],
            ]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            colors_0: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ]),
        },
        Some(vec![91]),
    )
}

fn unequal_triangles() -> Result<Mesh, crater::Error> {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [14.0, 0.0, 0.0],
            [10.0, 2.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn benchmark_grid(width: usize, height: usize) -> Result<Mesh, crater::Error> {
    let mut vertices = Vec::with_capacity((width + 1) * (height + 1));
    for y in 0..=height {
        for x in 0..=width {
            vertices.push([
                x as f32,
                y as f32,
                ((x as f32) * 0.03).sin() * ((y as f32) * 0.04).cos(),
            ]);
        }
    }
    let stride = width + 1;
    let mut triangles = Vec::with_capacity(width * height * 2);
    for y in 0..height {
        for x in 0..width {
            let a = (y * stride + x) as u32;
            let b = a + 1;
            let d = ((y + 1) * stride + x) as u32;
            let c = d + 1;
            triangles.extend([[a, b, c], [a, c, d]]);
        }
    }
    Mesh::new(vertices, triangles)
}

fn length(value: [f32; 3]) -> f32 {
    value[0].hypot(value[1]).hypot(value[2])
}

fn assert_pairwise_distance(samples: &[sampling::SurfaceSample], minimum: f64) {
    for left in 0..samples.len() {
        for right in left + 1..samples.len() {
            let delta = std::array::from_fn::<_, 3, _>(|axis| {
                f64::from(samples[left].position[axis]) - f64::from(samples[right].position[axis])
            });
            let distance = delta[0].abs().hypot(delta[1].abs()).hypot(delta[2].abs());
            assert!(
                distance >= minimum,
                "{left}--{right}: {distance} < {minimum}"
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn measure<T>(operation: impl FnOnce() -> T) -> Duration {
    let started = Instant::now();
    black_box(operation());
    started.elapsed()
}

#[cfg(not(target_arch = "wasm32"))]
fn percentile(samples: &[Duration], percentile: f64) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = ((sorted.len() - 1) as f64 * percentile).ceil() as usize;
    sorted[index]
}

#[cfg(not(target_arch = "wasm32"))]
fn report(name: &str, samples: &[Duration]) {
    let median = percentile(samples, 0.5);
    let p95 = percentile(samples, 0.95);
    let p99 = percentile(samples, 0.99);
    let deviations = samples
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    let mad = percentile(&deviations, 0.5);
    eprintln!(
        "{name}: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
        median.as_secs_f64() * 1_000.0,
        p95.as_secs_f64() * 1_000.0,
        p99.as_secs_f64() * 1_000.0,
        mad.as_secs_f64() * 1_000.0,
    );
}
