pub use crater::{Mesh, convex};

#[path = "../src/oriented_bounds.rs"]
mod oriented_bounds;

use std::hint::black_box;
use std::time::{Duration, Instant};

use approx::assert_relative_eq;
use oriented_bounds::{
    BoundsDimension, BoundsMethod, FacetFrameExecution, FacetFrameOptions, FrameProvenance,
    OrientedBoundsError, PreparedOrientedBounds, mesh_oriented_bounds, oriented_bounds,
    pca_box_geometry,
};

#[test]
fn geometry_only_pca_encloses_the_small_endpoint_after_center_rounding() {
    // The old center and half-extent both rounded to the same positive f64.
    // Their exact difference was zero, excluding the endpoint at x=-1.
    let points = [[-1.0_f32, 7.0, 3.0], [1.0e20_f32, 7.0, 3.0]];
    let bounds = pca_box_geometry(&points).unwrap();
    let axis = bounds.axes.iter().position(|v| v[0].abs() == 1.0).unwrap();
    let half = bounds.half_extents[axis];
    assert!(bounds.center[0] - half <= -1.0);
    assert!(bounds.center[0] + half >= f64::from(points[1][0]));
    assert_eq!(bounds.half_extents.iter().filter(|&&h| h == 0.0).count(), 2);
}

#[test]
fn geometry_only_pca_bounds_keep_tight_supports_without_changing_rich_api() {
    let mut cases = vec![
        vec![],
        vec![[0.0, -0.0, 1.0]],
        vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        rotated_l_prism(),
        benchmark_cloud(4_096),
    ];
    for scale in [1.0e-30_f32, 1.0e30_f32] {
        cases.push(vec![
            [0.0, 0.0, 0.0],
            [scale, 0.0, 0.0],
            [0.0, 0.5 * scale, 0.0],
            [0.0, 0.0, 0.25 * scale],
        ]);
    }
    let mut cancellation = vec![[0.0, 0.0, 0.0]];
    cancellation.extend((0..512).map(|index| {
        let epsilon = f32::EPSILON;
        [
            1.0 + (index % 3) as f32 * epsilon,
            1.0 + (index % 5) as f32 * epsilon,
            1.0 + (index % 7) as f32 * epsilon,
        ]
    }));
    cases.push(cancellation);
    for points in &cases {
        let box_only = pca_box_geometry(points).unwrap();
        let rich = oriented_bounds(points, BoundsMethod::PrincipalAxes).unwrap();
        assert!(box_only.center.iter().all(|value| value.is_finite()));
        assert!(box_only.axes.iter().flatten().all(|value| value.is_finite()));
        assert!(box_only.half_extents.iter().all(|value| value.is_finite() && *value >= 0.0));
        if points.is_empty() {
            assert_eq!(box_only.center, rich.center);
            assert_eq!(box_only.half_extents, rich.half_extents);
            continue;
        }
        let mut diagonal = 0.0_f64;
        for axis in 0..3 {
            let minimum = points.iter().map(|point| f64::from(point[axis])).fold(f64::INFINITY, f64::min);
            let maximum = points.iter().map(|point| f64::from(point[axis])).fold(f64::NEG_INFINITY, f64::max);
            diagonal = diagonal.max(maximum - minimum);
        }
        let tolerance = (diagonal * 1.0e-10).max(f64::MIN_POSITIVE);
        for axis in 0..3 {
            let squared = box_only.axes[axis].iter().map(|value| value * value).sum::<f64>();
            assert!((squared - 1.0).abs() <= 1.0e-9);
            let mut minimum = f64::INFINITY;
            let mut maximum = f64::NEG_INFINITY;
            for point in points {
                let projected = (0..3).map(|component|
                    (f64::from(point[component]) - box_only.center[component]) * box_only.axes[axis][component]
                ).sum::<f64>();
                minimum = minimum.min(projected);
                maximum = maximum.max(projected);
            }
            assert!((minimum + box_only.half_extents[axis]).abs() <= tolerance);
            assert!((maximum - box_only.half_extents[axis]).abs() <= tolerance);
        }
        // A second rich call remains bit-identical: the geometry-only option
        // has not mutated or cached the original witness-bearing path.
        assert_eq!(oriented_bounds(points, BoundsMethod::PrincipalAxes).unwrap(), rich);
    }
    assert!(matches!(pca_box_geometry(&[[f32::NAN, 0.0, 0.0]]),
        Err(OrientedBoundsError::NonFinitePoint { index: 0 })));
}

#[test]
fn empty_point_set_has_explicit_empty_semantics() {
    let prepared = PreparedOrientedBounds::from_points(&[]).unwrap();
    let bounds = prepared.bounds(BoundsMethod::PrincipalAxes).unwrap();
    assert_eq!(prepared.point_count(), 0);
    assert_eq!(prepared.dimension(), BoundsDimension::Empty);
    assert_eq!(bounds.center, [0.0; 3]);
    assert_eq!(bounds.half_extents, [0.0; 3]);
    assert_eq!(bounds.volume, 0.0);
    assert!(bounds.support_witnesses.iter().all(Option::is_none));
    assert!(!bounds.contains([0.0; 3], 0.0));
}

#[test]
fn non_finite_points_are_rejected_with_provenance() {
    let error = PreparedOrientedBounds::from_points(&[[0.0; 3], [f32::NAN, 1.0, 2.0]]).unwrap_err();
    assert_eq!(error, OrientedBoundsError::NonFinitePoint { index: 1 });
}

#[test]
fn point_and_exact_duplicates_retain_lowest_support_source() {
    let points = [[2.0, -3.0, 7.0], [2.0, -3.0, 7.0]];
    let bounds = oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap();
    assert_eq!(bounds.dimension, BoundsDimension::Point);
    assert_eq!(bounds.center, [2.0, -3.0, 7.0]);
    assert_eq!(bounds.half_extents, [0.0; 3]);
    for witness in bounds.support_witnesses.into_iter().flatten() {
        assert_eq!(witness.source_point, 0);
    }
}

#[test]
fn segment_pca_recovers_length_and_canonical_axis() {
    let points = [
        [5.0, 5.0, 5.0],
        [2.0, 2.0, 2.0],
        [-1.0, -1.0, -1.0],
        [2.0, 2.0, 2.0],
    ];
    let bounds = oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap();
    assert_eq!(bounds.dimension, BoundsDimension::Segment);
    assert_relative_eq!(bounds.length, 6.0_f64 * 3.0_f64.sqrt(), epsilon = 1.0e-12);
    assert_eq!(bounds.volume, 0.0);
    assert_eq!(bounds.surface_area, 0.0);
    assert!(bounds.axes[0].iter().all(|value| value.is_finite()));
    for point in points {
        assert!(bounds.contains(point, 1.0e-12));
    }
}

#[test]
fn planar_facet_search_reports_zero_volume_and_exact_footprint() {
    let points = rotated_rectangle_points(7.0, 2.0, 0.37, [3.0, -4.0, 9.0]);
    let bounds = oriented_bounds(
        &points,
        BoundsMethod::HullFacetFrames(FacetFrameOptions::default()),
    )
    .unwrap();
    assert_eq!(bounds.dimension, BoundsDimension::Planar);
    assert_eq!(bounds.volume, 0.0);
    assert_relative_eq!(bounds.footprint_area, 14.0, epsilon = 1.0e-5);
    assert_relative_eq!(bounds.surface_area, 28.0, epsilon = 2.0e-5);
    assert!(matches!(
        bounds.provenance,
        FrameProvenance::HullFacetEdge { .. }
            | FrameProvenance::PrincipalAxes
            | FrameProvenance::WorldAxes
    ));
    for point in points {
        assert!(bounds.contains(point, 1.0e-10));
    }
}

#[test]
fn axis_aligned_metrics_and_witnesses_are_exact() {
    let points = [
        [-2.0, 3.0, 4.0],
        [5.0, -1.0, 8.0],
        [0.0, 2.0, -6.0],
        [5.0, 7.0, 1.0],
    ];
    let bounds = oriented_bounds(&points, BoundsMethod::AxisAligned).unwrap();
    assert_eq!(bounds.full_extents(), [7.0, 8.0, 14.0]);
    assert_eq!(bounds.center, [1.5, 3.0, 1.0]);
    assert_eq!(bounds.volume, 784.0);
    assert_eq!(bounds.footprint_area, 112.0);
    assert_eq!(bounds.support_witnesses[0].unwrap().source_point, 0);
    assert_eq!(bounds.support_witnesses[1].unwrap().source_point, 1);
    assert_eq!(bounds.support_witnesses[2].unwrap().source_point, 1);
    assert_eq!(bounds.support_witnesses[3].unwrap().source_point, 3);
    assert_eq!(bounds.support_witnesses[4].unwrap().source_point, 2);
    assert_eq!(bounds.support_witnesses[5].unwrap().source_point, 1);
}

#[test]
fn pca_recovers_a_rotated_asymmetric_box() {
    let points = box_corners([9.0, 4.0, 2.0], [0.31, -0.47, 0.22], [8.0, -5.0, 2.0]);
    let bounds = oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap();
    assert_eq!(bounds.dimension, BoundsDimension::Solid);
    assert_relative_eq!(bounds.volume, 72.0, epsilon = 2.0e-4);
    assert_relative_eq!(
        bounds.surface_area,
        2.0 * (36.0 + 18.0 + 8.0),
        epsilon = 5.0e-4
    );
    for point in points {
        assert!(bounds.contains(point, 1.0e-10));
    }
}

#[test]
fn hull_facet_family_is_meaningfully_tighter_than_pca_for_l_prism() {
    let points = rotated_l_prism();
    let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
    let pca = prepared.bounds(BoundsMethod::PrincipalAxes).unwrap();
    let hull = prepared
        .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions::default()))
        .unwrap();
    assert!(hull.volume <= pca.volume);
    assert!(
        hull.volume < pca.volume * 0.90,
        "facet={} PCA={}",
        hull.volume,
        pca.volume
    );
    for point in points {
        assert!(hull.contains(point, 1.0e-9));
    }
}

#[test]
fn candidate_limit_fails_instead_of_silently_sampling() {
    let points = box_corners([3.0, 2.0, 1.0], [0.2, 0.3, 0.4], [0.0; 3]);
    let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
    let error = prepared
        .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions {
            candidate_limit: 0,
            ..FacetFrameOptions::default()
        }))
        .unwrap_err();
    assert!(matches!(
        error,
        OrientedBoundsError::CandidateLimitExceeded { count, limit: 0 } if count > 0
    ));
}

#[test]
fn mesh_triangle_topology_does_not_change_bounds() {
    let vertices = vec![
        [-2.0, -1.0, 0.0],
        [3.0, -1.0, 0.0],
        [3.0, 4.0, 0.0],
        [-2.0, 4.0, 0.0],
        [0.0, 0.0, 5.0],
    ];
    let open = Mesh::new(vertices.clone(), vec![[0, 1, 4], [1, 2, 4]]).unwrap();
    let non_manifold_duplicate_degenerate =
        Mesh::new(vertices, vec![[0, 1, 4], [1, 0, 4], [0, 1, 4], [2, 2, 2]]).unwrap();
    let left = mesh_oriented_bounds(&open, BoundsMethod::PrincipalAxes).unwrap();
    let right = mesh_oriented_bounds(
        &non_manifold_duplicate_degenerate,
        BoundsMethod::PrincipalAxes,
    )
    .unwrap();
    assert_eq!(left, right);
}

#[test]
fn unreferenced_mesh_vertices_are_included() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [100.0, 5.0, 2.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let bounds = mesh_oriented_bounds(&mesh, BoundsMethod::AxisAligned).unwrap();
    assert_eq!(bounds.full_extents(), [100.0, 5.0, 2.0]);
    assert_eq!(bounds.support_witnesses[1].unwrap().source_point, 3);
}

#[test]
fn geometry_output_is_permutation_deterministic() {
    let points = rotated_l_prism();
    let mut reversed = points.clone();
    reversed.reverse();
    let left = oriented_bounds(
        &points,
        BoundsMethod::HullFacetFrames(FacetFrameOptions::default()),
    )
    .unwrap();
    let right = oriented_bounds(
        &reversed,
        BoundsMethod::HullFacetFrames(FacetFrameOptions::default()),
    )
    .unwrap();
    assert_eq!(left.center, right.center);
    assert_eq!(left.axes, right.axes);
    assert_eq!(left.half_extents, right.half_extents);
    assert_eq!(left.volume, right.volume);
}

#[test]
fn rich_pca_geometry_is_permutation_deterministic_on_full_rank_clouds() {
    for count in [256, 4_096] {
        let points = benchmark_cloud(count);
        let mut reversed = points.clone();
        reversed.reverse();
        let original = oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap();
        let permuted = oriented_bounds(&reversed, BoundsMethod::PrincipalAxes).unwrap();
        assert_eq!(original.dimension, BoundsDimension::Solid);
        assert_eq!(original.dimension, permuted.dimension);
        assert_eq!(
            original.center.map(f64::to_bits),
            permuted.center.map(f64::to_bits)
        );
        assert_eq!(
            original.half_extents.map(f64::to_bits),
            permuted.half_extents.map(f64::to_bits)
        );
        for axis in 0..3 {
            assert_eq!(
                original.axes[axis].map(f64::to_bits),
                permuted.axes[axis].map(f64::to_bits)
            );
        }
        assert_eq!(original.volume.to_bits(), permuted.volume.to_bits());
        assert_eq!(
            original.surface_area.to_bits(),
            permuted.surface_area.to_bits()
        );
    }
}

#[test]
fn huge_translation_keeps_representable_extents() {
    let offset = [1.0e12_f32, -2.0e12_f32, 5.0e11_f32];
    let quantum = 131_072.0_f32;
    let points = [
        offset,
        [offset[0] + quantum * 4.0, offset[1], offset[2]],
        [offset[0], offset[1] + quantum * 2.0, offset[2]],
        [offset[0], offset[1], offset[2] + quantum],
    ];
    let bounds = oriented_bounds(&points, BoundsMethod::AxisAligned).unwrap();
    assert_eq!(
        bounds.full_extents(),
        [quantum as f64 * 4.0, quantum as f64 * 2.0, quantum as f64]
    );
    for point in points {
        assert!(bounds.contains(point, 0.0));
    }
}

#[test]
fn extreme_small_and_large_finite_scales_remain_finite() {
    for scale in [1.0e-30_f32, 1.0e30_f32] {
        let points = [
            [0.0, 0.0, 0.0],
            [scale, 0.0, 0.0],
            [0.0, scale * 0.5, 0.0],
            [0.0, 0.0, scale * 0.25],
        ];
        let bounds = oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap();
        assert_eq!(bounds.dimension, BoundsDimension::Solid);
        assert!(bounds.center.iter().all(|value| value.is_finite()));
        assert!(bounds.axes.iter().flatten().all(|value| value.is_finite()));
        assert!(bounds.half_extents.iter().all(|value| value.is_finite()));
        assert!(bounds.volume.is_finite());
        for point in points {
            assert!(bounds.contains(point, scale as f64 * 1.0e-12));
        }
    }
}

#[test]
fn repeated_eigenvalues_have_canonical_world_aligned_frame() {
    let points = box_corners([2.0, 2.0, 2.0], [0.0, 0.0, 0.0], [4.0, 5.0, 6.0]);
    let bounds = oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap();
    assert_eq!(
        bounds.axes,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    );
}

#[test]
fn exact_affine_predicates_keep_adversarial_f32_lattice_coplanar() {
    let base = [
        [0.0_f32, 0.0, 0.0],
        [-6_741_054.0, 2_268_908.0, -5_657_341.0],
        [2_948_385.0, -6_750_596.0, 3_765_613.0],
        [3_792_669.0, 4_481_688.0, 1_891_728.0],
    ];
    let translations = [[0.0; 3], [1024.0, -2048.0, 4096.0]];
    for scale in [0.5_f32, 1.0, 2.0] {
        for translation in translations {
            let transformed = base
                .map(|point| std::array::from_fn(|axis| point[axis] * scale + translation[axis]));
            for permutation in permutations4() {
                let points = permutation.map(|index| transformed[index]);
                let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
                assert_eq!(
                    prepared.dimension(),
                    BoundsDimension::Planar,
                    "scale={scale} translation={translation:?} permutation={permutation:?}"
                );
                let aabb = prepared.bounds(BoundsMethod::AxisAligned).unwrap();
                let pca = prepared.bounds(BoundsMethod::PrincipalAxes).unwrap();
                let facet = prepared
                    .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions::default()))
                    .unwrap();
                assert_eq!(aabb.volume, 0.0);
                assert_eq!(pca.volume, 0.0);
                assert_eq!(facet.volume, 0.0);
                for point in points {
                    assert!(facet.contains(point, 1.0e-6));
                }
            }
        }
    }
}

#[test]
fn extreme_aspect_planar_metrics_ignore_normal_roundoff_and_are_reconstructible() {
    for (length, width) in [(1.0e10_f32, 1.0e-10_f32), (1.0e30_f32, 1.0e-10_f32)] {
        for reflection in [-1.0_f32, 1.0] {
            let long = [length, reflection * (length / 3.0), 0.0];
            let thin = [0.0, 0.0, width];
            let base = [[0.0, 0.0, 0.0], long, thin, [long[0], long[1], thin[2]]];
            let expected = f64::from(long[0]).hypot(f64::from(long[1])) * f64::from(width);
            for permutation in permutations4() {
                let points = permutation.map(|index| base[index]);
                for method in [
                    BoundsMethod::AxisAligned,
                    BoundsMethod::PrincipalAxes,
                    BoundsMethod::HullFacetFrames(FacetFrameOptions::default()),
                ] {
                    let bounds = oriented_bounds(&points, method).unwrap();
                    assert_eq!(bounds.dimension, BoundsDimension::Planar);
                    let planar = bounds.planar_bounds.as_ref().unwrap();
                    assert!(bounds.center.iter().all(|value| value.is_finite()));
                    assert!(bounds.axes.iter().flatten().all(|value| value.is_finite()));
                    assert!(bounds.half_extents.iter().all(|value| value.is_finite()));
                    assert!(planar.center.iter().all(|value| value.is_finite()));
                    assert!(planar.axes.iter().flatten().all(|value| value.is_finite()));
                    assert!(planar.half_extents.iter().all(|value| value.is_finite()));
                    assert_relative_eq!(
                        planar.area,
                        expected,
                        max_relative = 2.0e-12,
                        epsilon = f64::MIN_POSITIVE
                    );
                    assert_eq!(bounds.footprint_area, planar.area);
                    assert_eq!(bounds.surface_area, planar.area * 2.0);
                    assert_relative_eq!(
                        planar.area,
                        4.0 * planar.half_extents[0] * planar.half_extents[1],
                        max_relative = 2.0e-15
                    );
                    assert_planar_output_consistency(planar, &points);
                }
            }
        }
    }
}

#[test]
fn prepared_and_one_shot_paths_are_exactly_equivalent() {
    let points = rotated_l_prism();
    let method = BoundsMethod::HullFacetFrames(FacetFrameOptions::default());
    let one_shot = oriented_bounds(&points, method).unwrap();
    let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
    let first = prepared.bounds(method).unwrap();
    let cached = prepared.bounds(method).unwrap();
    assert_eq!(one_shot, first);
    assert_eq!(first, cached);
    assert_eq!(
        prepared.base_storage_bytes(),
        points.len() * (std::mem::size_of::<[f32; 3]>() + std::mem::size_of::<usize>())
    );
}

#[test]
fn borrowed_one_shot_aabb_and_pca_match_owned_preparation() {
    let mut cases = vec![
        vec![],
        vec![[0.0, -0.0, 1.0]],
        vec![[0.0, -0.0, 1.0], [2.0, 0.0, 1.0]],
        vec![
            [-2.0, -1.0, 0.0],
            [2.0, -1.0, 0.0],
            [2.0, 1.0, 0.0],
            [-2.0, 1.0, 0.0],
        ],
        vec![[0.0, -0.0, 0.0], [-0.0, 0.0, 0.0]],
        rotated_l_prism(),
        benchmark_cloud(4_096),
    ];
    cases.push(vec![
        [f32::MIN_POSITIVE, -f32::MAX, 1.0e-30],
        [-f32::MIN_POSITIVE, f32::MAX, -1.0e-30],
        [0.0, -0.0, 0.0],
    ]);
    for (case_index, points) in cases.iter().enumerate() {
        let prepared = PreparedOrientedBounds::from_points(points).unwrap();
        for method in [BoundsMethod::AxisAligned, BoundsMethod::PrincipalAxes] {
            let expected = prepared.bounds(method).unwrap();
            let actual = oriented_bounds(points, method).unwrap();
            assert_eq!(actual, expected, "case {case_index} method {method:?}");
            assert_eq!(
                actual.center.map(f64::to_bits),
                expected.center.map(f64::to_bits)
            );
            assert_eq!(
                actual.half_extents.map(f64::to_bits),
                expected.half_extents.map(f64::to_bits)
            );
            assert_eq!(actual.volume.to_bits(), expected.volume.to_bits());
            assert_eq!(
                actual.surface_area.to_bits(),
                expected.surface_area.to_bits()
            );
            assert_eq!(
                actual.footprint_area.to_bits(),
                expected.footprint_area.to_bits()
            );
            assert_eq!(actual.length.to_bits(), expected.length.to_bits());
            for axis in 0..3 {
                assert_eq!(
                    actual.axes[axis].map(f64::to_bits),
                    expected.axes[axis].map(f64::to_bits)
                );
            }
        }
    }
}

#[test]
fn serial_and_parallel_frame_reductions_are_bit_identical() {
    let points = benchmark_cloud(512);
    let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
    let serial = prepared
        .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions {
            execution: FacetFrameExecution::Serial,
            ..FacetFrameOptions::default()
        }))
        .unwrap();
    let parallel = prepared
        .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions {
            execution: FacetFrameExecution::Parallel,
            ..FacetFrameOptions::default()
        }))
        .unwrap();
    assert_eq!(serial, parallel);
}

#[test]
#[ignore = "manual equivalent serial/parallel CPU A/B benchmark"]
fn benchmark_equivalent_serial_parallel_distribution() {
    let points = benchmark_cloud(2_000);
    let serial_method = BoundsMethod::HullFacetFrames(FacetFrameOptions {
        execution: FacetFrameExecution::Serial,
        ..FacetFrameOptions::default()
    });
    let parallel_method = BoundsMethod::HullFacetFrames(FacetFrameOptions {
        execution: FacetFrameExecution::Parallel,
        ..FacetFrameOptions::default()
    });
    let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
    let expected = prepared.bounds(serial_method).unwrap();

    let mut serial = Vec::with_capacity(11);
    let mut parallel = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample % 2 == 0 {
            serial.push(time(|| {
                let value = prepared.bounds(black_box(serial_method)).unwrap();
                assert_eq!(value, expected);
            }));
            parallel.push(time(|| {
                let value = prepared.bounds(black_box(parallel_method)).unwrap();
                assert_eq!(value, expected);
            }));
        } else {
            parallel.push(time(|| {
                let value = prepared.bounds(black_box(parallel_method)).unwrap();
                assert_eq!(value, expected);
            }));
            serial.push(time(|| {
                let value = prepared.bounds(black_box(serial_method)).unwrap();
                assert_eq!(value, expected);
            }));
        }
    }
    let serial_stats = distribution(serial);
    let parallel_stats = distribution(parallel);
    eprintln!(
        "oriented-bounds internal bit-identical CPU A/B (cached hull, no vendor or GPU claim): points={} candidates=hull-facet-edge samples=11 alternating=true\n  deterministic serial median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms\n  deterministic Rayon median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms\n  parallel median speedup={:.2}x",
        points.len(),
        milliseconds(serial_stats[0]),
        milliseconds(serial_stats[1]),
        milliseconds(serial_stats[2]),
        milliseconds(serial_stats[3]),
        milliseconds(parallel_stats[0]),
        milliseconds(parallel_stats[1]),
        milliseconds(parallel_stats[2]),
        milliseconds(parallel_stats[3]),
        serial_stats[0].as_secs_f64() / parallel_stats[0].as_secs_f64(),
    );
    assert!(parallel_stats[0] < serial_stats[0]);
}

#[test]
fn deterministic_cloud_sweep_contains_every_point_and_never_regresses_baselines() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for cloud_index in 0..40 {
        let points = (0..24)
            .map(|_| {
                std::array::from_fn(|axis| {
                    let random = next_random(&mut state);
                    let unit = (random >> 40) as f32 / (1_u32 << 24) as f32;
                    (unit * 2.0 - 1.0) * [7.0, 2.0, 0.5][axis] + [1.0e5, -2.0e5, 3.0e5][axis]
                })
            })
            .collect::<Vec<_>>();
        let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
        let aabb = prepared.bounds(BoundsMethod::AxisAligned).unwrap();
        let pca = prepared.bounds(BoundsMethod::PrincipalAxes).unwrap();
        let facet = prepared
            .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions::default()))
            .unwrap();
        assert!(facet.volume <= aabb.volume, "cloud {cloud_index}");
        assert!(facet.volume <= pca.volume, "cloud {cloud_index}");
        assert_orthonormal(facet.axes);
        for point in points {
            assert!(
                facet.contains(point, 1.0e-8),
                "cloud {cloud_index}: {point:?}"
            );
        }
    }
}

#[test]
fn prepared_cache_is_thread_safe_and_deterministic() {
    let points = benchmark_cloud(300);
    let prepared = PreparedOrientedBounds::from_points(&points).unwrap();
    let expected = prepared
        .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions::default()))
        .unwrap();
    std::thread::scope(|scope| {
        let handles = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    prepared
                        .bounds(BoundsMethod::HullFacetFrames(FacetFrameOptions::default()))
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected);
        }
    });
}

fn rotated_rectangle_points(
    width: f32,
    height: f32,
    angle: f32,
    translation: [f32; 3],
) -> Vec<[f32; 3]> {
    [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]]
        .into_iter()
        .map(|[x, y]| {
            let cosine = angle.cos();
            let sine = angle.sin();
            [
                translation[0] + cosine * x - sine * y,
                translation[1] + sine * x + cosine * y,
                translation[2],
            ]
        })
        .collect()
}

fn box_corners(extents: [f32; 3], angles: [f32; 3], translation: [f32; 3]) -> Vec<[f32; 3]> {
    let rotation = rotation_matrix(angles);
    let half = extents.map(|value| value * 0.5);
    let mut points = Vec::with_capacity(8);
    for x in [-half[0], half[0]] {
        for y in [-half[1], half[1]] {
            for z in [-half[2], half[2]] {
                let rotated = transform(rotation, [x, y, z]);
                points.push(std::array::from_fn(|axis| {
                    rotated[axis] + translation[axis]
                }));
            }
        }
    }
    points
}

fn rotated_l_prism() -> Vec<[f32; 3]> {
    let profile = [
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 1.0],
        [1.0, 1.0],
        [1.0, 4.0],
        [0.0, 4.0],
    ];
    let rotation = rotation_matrix([0.41, -0.33, 0.27]);
    let mut points = Vec::with_capacity(12);
    for z in [-0.75, 0.75] {
        for [x, y] in profile {
            let rotated = transform(rotation, [x - 2.0, y - 2.0, z]);
            points.push(std::array::from_fn(|axis| {
                rotated[axis] + [7.0, -3.0, 11.0][axis]
            }));
        }
    }
    points
}

fn benchmark_cloud(count: usize) -> Vec<[f32; 3]> {
    (0..count)
        .map(|index| {
            let u = (index as f64 * 0.618_033_988_749_894_9).fract();
            let v = (index as f64 * 0.414_213_562_373_095_03).fract();
            let azimuth = std::f64::consts::TAU * u;
            let z = 2.0 * v - 1.0;
            let radius = (1.0 - z * z).sqrt();
            [
                (5.0 * radius * azimuth.cos()) as f32,
                (2.0 * radius * azimuth.sin()) as f32,
                (0.75 * z) as f32,
            ]
        })
        .collect()
}

fn rotation_matrix([x, y, z]: [f32; 3]) -> [[f32; 3]; 3] {
    let (sx, cx) = x.sin_cos();
    let (sy, cy) = y.sin_cos();
    let (sz, cz) = z.sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

fn transform(matrix: [[f32; 3]; 3], point: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|row| {
        matrix[row][0] * point[0] + matrix[row][1] * point[1] + matrix[row][2] * point[2]
    })
}

fn time(operation: impl FnOnce()) -> Duration {
    let started = Instant::now();
    operation();
    started.elapsed()
}

fn distribution(mut samples: Vec<Duration>) -> [Duration; 4] {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let percentile = |percent: usize| samples[(samples.len() * percent).div_ceil(100) - 1];
    let mut deviations = samples
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    [
        median,
        percentile(95),
        percentile(99),
        deviations[deviations.len() / 2],
    ]
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn assert_orthonormal(axes: [[f64; 3]; 3]) {
    let dot = |left: [f64; 3], right: [f64; 3]| {
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
    };
    let cross = |left: [f64; 3], right: [f64; 3]| {
        [
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        ]
    };
    for axis in axes {
        assert_relative_eq!(dot(axis, axis), 1.0, epsilon = 1.0e-12);
    }
    assert_relative_eq!(dot(axes[0], axes[1]), 0.0, epsilon = 1.0e-12);
    assert_relative_eq!(dot(axes[0], axes[2]), 0.0, epsilon = 1.0e-12);
    assert_relative_eq!(dot(axes[1], axes[2]), 0.0, epsilon = 1.0e-12);
    assert_relative_eq!(
        dot(cross(axes[0], axes[1]), axes[2]),
        1.0,
        epsilon = 1.0e-12
    );
}

fn permutations4() -> Vec<[usize; 4]> {
    let mut result = Vec::with_capacity(24);
    for a in 0..4 {
        for b in 0..4 {
            if b == a {
                continue;
            }
            for c in 0..4 {
                if c == a || c == b {
                    continue;
                }
                for d in 0..4 {
                    if d != a && d != b && d != c {
                        result.push([a, b, c, d]);
                    }
                }
            }
        }
    }
    result
}

fn assert_planar_output_consistency(planar: &oriented_bounds::PlanarBounds, points: &[[f32; 3]]) {
    let dot = |left: [f64; 3], right: [f64; 3]| {
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
    };
    for axis in 0..2 {
        assert_relative_eq!(
            dot(planar.axes[axis], planar.axes[axis]),
            1.0,
            epsilon = 1.0e-12
        );
        let min = planar.support_witnesses[axis * 2].unwrap().projection;
        let max = planar.support_witnesses[axis * 2 + 1].unwrap().projection;
        assert_relative_eq!(
            max - min,
            planar.half_extents[axis] * 2.0,
            max_relative = 1.0e-12
        );
    }
    assert_relative_eq!(dot(planar.axes[0], planar.axes[1]), 0.0, epsilon = 1.0e-12);
    for &point in points {
        let delta = std::array::from_fn(|axis| f64::from(point[axis]) - planar.center[axis]);
        for axis in 0..2 {
            let projection = dot(delta, planar.axes[axis]).abs();
            assert!(
                projection <= planar.half_extents[axis] * (1.0 + 1.0e-12) + f64::MIN_POSITIVE,
                "projection={projection} half_extent={}",
                planar.half_extents[axis]
            );
        }
    }
}
