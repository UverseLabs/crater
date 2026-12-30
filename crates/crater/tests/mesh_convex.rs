//! Standalone contracts for exact-sign 2D/3D convex hull construction.

pub use crater::Mesh;
// The GPU survivor census in `convex/gpu_support.rs` names these by crate path.
#[cfg(feature = "gpu-core")]
pub use crater::{gpu_convex, primitives};

#[allow(dead_code)]
#[path = "../src/fast_hash.rs"]
mod fast_hash;

#[allow(dead_code)]
#[path = "../src/convex.rs"]
mod convex;

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::{Duration, Instant};

use convex::{
    ConvexHull2dDimension, ConvexHull3dDimension, ConvexHull3dGeometry, ConvexHullError,
    ConvexHullOptions, DuplicatePointPolicy, InputPointDisposition, NonFinitePointPolicy,
    convex_hull_2d, convex_hull_3d, convex_hull_3d_support_plane_cross_check,
    convex_hull_3d_unfiltered_cross_check, convex_hull_geometry_3d, orient2_f32_for_test,
    orient3_f32_for_test, validate_convex_layout_for_test,
};

#[test]
fn two_dimensional_affine_classes_are_explicit() {
    let empty = convex_hull_2d(&[], ConvexHullOptions::default()).unwrap();
    assert_eq!(empty.dimension, ConvexHull2dDimension::Empty);

    let point = convex_hull_2d(&[[2.0, -3.0]], ConvexHullOptions::default()).unwrap();
    assert_eq!(point.dimension, ConvexHull2dDimension::Point);

    let segment = convex_hull_2d(
        &[[2.0, 2.0], [-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]],
        ConvexHullOptions::default(),
    )
    .unwrap();
    assert_eq!(segment.dimension, ConvexHull2dDimension::Segment);
    assert_eq!(segment.vertices, vec![[-1.0, -1.0], [2.0, 2.0]]);
}

#[test]
fn two_dimensional_hull_is_ccw_and_retains_lowest_source() {
    let points = [
        [1.0, 1.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.5, 0.5],
        [0.0, 1.0],
        [1.0, 1.0],
        [-0.0, 0.0],
    ];
    let hull = convex_hull_2d(&points, ConvexHullOptions::default()).unwrap();
    assert_eq!(hull.dimension, ConvexHull2dDimension::Area);
    assert_eq!(
        hull.vertices,
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    );
    assert_eq!(hull.vertex_sources, vec![1, 2, 0, 4]);
    assert_eq!(
        hull.input_disposition[5],
        InputPointDisposition::DuplicateOf(0)
    );
    assert_eq!(
        hull.input_disposition[6],
        InputPointDisposition::DuplicateOf(1)
    );
    assert_eq!(
        hull.input_disposition[3],
        InputPointDisposition::NotHullVertex
    );
}

#[test]
fn sanitation_policies_are_explicit_and_auditable() {
    let duplicate = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]];
    let error = convex_hull_2d(
        &duplicate,
        ConvexHullOptions {
            duplicates: DuplicatePointPolicy::Reject,
            ..ConvexHullOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(
        error,
        ConvexHullError::DuplicatePoint {
            index: 2,
            first_index: 0
        }
    );

    let non_finite = [[0.0, 0.0], [f32::NAN, 1.0], [1.0, 0.0]];
    assert_eq!(
        convex_hull_2d(&non_finite, ConvexHullOptions::default()).unwrap_err(),
        ConvexHullError::NonFinitePoint { index: 1 }
    );
    let ignored = convex_hull_2d(
        &non_finite,
        ConvexHullOptions {
            non_finite: NonFinitePointPolicy::Ignore,
            ..ConvexHullOptions::default()
        },
    )
    .unwrap();
    assert_eq!(ignored.dimension, ConvexHull2dDimension::Segment);
    assert_eq!(
        ignored.input_disposition[1],
        InputPointDisposition::IgnoredNonFinite
    );
}

#[test]
fn three_dimensional_affine_classes_are_explicit() {
    let empty = convex_hull_3d(&[], ConvexHullOptions::default()).unwrap();
    assert_eq!(empty.dimension(), ConvexHull3dDimension::Empty);
    assert!(matches!(empty.geometry, ConvexHull3dGeometry::Empty));
    let point = convex_hull_3d(&[[1.0, 2.0, 3.0]], ConvexHullOptions::default()).unwrap();
    assert_eq!(point.dimension(), ConvexHull3dDimension::Point);
    assert!(matches!(point.geometry, ConvexHull3dGeometry::Point(_)));
    let segment = convex_hull_3d(
        &[[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]],
        ConvexHullOptions::default(),
    )
    .unwrap();
    assert_eq!(segment.dimension(), ConvexHull3dDimension::Segment);
    assert!(matches!(segment.geometry, ConvexHull3dGeometry::Segment(_)));

    let planar = convex_hull_3d(
        &[
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [2.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
            [1.0, 0.5, 2.0],
        ],
        ConvexHullOptions::default(),
    )
    .unwrap();
    let mesh = planar.mesh().unwrap();
    assert_eq!(planar.dimension(), ConvexHull3dDimension::Planar);
    assert!(matches!(planar.geometry, ConvexHull3dGeometry::Planar(_)));
    assert_eq!(mesh.vertex_count(), 4);
    assert_eq!(mesh.triangle_count(), 2);
    assert_eq!(mesh.topology_report().boundary_edges, 4);
    assert_eq!(planar.planar_normal, Some([0.0, 0.0, 1.0]));
}

#[test]
fn geometry_only_hull_preserves_affine_classes_and_sanitation_policies() {
    assert!(matches!(
        convex_hull_geometry_3d(&[], ConvexHullOptions::default()).unwrap(),
        ConvexHull3dGeometry::Empty
    ));
    assert!(matches!(
        convex_hull_geometry_3d(&[[1.0, 2.0, 3.0]], ConvexHullOptions::default()).unwrap(),
        ConvexHull3dGeometry::Point([1.0, 2.0, 3.0])
    ));
    assert!(matches!(
        convex_hull_geometry_3d(
            &[[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]],
            ConvexHullOptions::default(),
        )
        .unwrap(),
        ConvexHull3dGeometry::Segment([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    ));

    let planar = convex_hull_geometry_3d(
        &[
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [2.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
            [1.0, 0.5, 2.0],
        ],
        ConvexHullOptions::default(),
    )
    .unwrap();
    let ConvexHull3dGeometry::Planar(planar) = planar else {
        panic!("expected planar geometry");
    };
    assert_eq!(planar.vertex_count(), 4);
    assert_eq!(planar.triangle_count(), 2);

    let duplicate = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    assert_eq!(
        convex_hull_geometry_3d(
            &duplicate,
            ConvexHullOptions {
                duplicates: DuplicatePointPolicy::Reject,
                ..ConvexHullOptions::default()
            },
        )
        .unwrap_err(),
        ConvexHullError::DuplicatePoint {
            index: 2,
            first_index: 0,
        }
    );

    let mut source_order_duplicate = (0..4_097)
        .map(|index| [index as f32, 0.0, 0.0])
        .collect::<Vec<_>>();
    source_order_duplicate.push([17.0, 0.0, 0.0]);
    assert_eq!(
        convex_hull_geometry_3d(
            &source_order_duplicate,
            ConvexHullOptions {
                duplicates: DuplicatePointPolicy::Reject,
                ..ConvexHullOptions::default()
            },
        )
        .unwrap_err(),
        ConvexHullError::DuplicatePoint {
            index: 4_097,
            first_index: 17,
        }
    );

    let ignored = convex_hull_geometry_3d(
        &[[0.0, 0.0, 0.0], [f32::NAN, 1.0, 0.0], [1.0, 0.0, 0.0]],
        ConvexHullOptions {
            non_finite: NonFinitePointPolicy::Ignore,
            ..ConvexHullOptions::default()
        },
    )
    .unwrap();
    assert!(matches!(
        ignored,
        ConvexHull3dGeometry::Segment([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    ));
}

#[test]
fn geometry_only_solid_matches_full_hull_and_source_order_fast_path() {
    for points in [
        deterministic_cloud_seeded(128, 0x1357_9bdf),
        deterministic_cloud_seeded(5_000, 0x2468_ace0),
    ] {
        let full = convex_hull_3d(&points, ConvexHullOptions::default()).unwrap();
        let geometry = convex_hull_geometry_3d(&points, ConvexHullOptions::default()).unwrap();
        let ConvexHull3dGeometry::Solid(mesh) = geometry else {
            panic!("expected volumetric geometry");
        };
        let topology = mesh.topology_report();
        assert_eq!(topology.boundary_edges, 0, "{topology:?}");
        assert_eq!(topology.non_manifold_edges, 0, "{topology:?}");
        assert_eq!(topology.orientation_conflicts, 0, "{topology:?}");
        assert_eq!(topology.unreferenced_vertices, 0, "{topology:?}");
        assert!(topology.signed_volume > 0.0, "{topology:?}");
        assert_eq!(
            vertex_keys(mesh.vertices()),
            vertex_keys(full.mesh().unwrap().vertices())
        );
    }
}

#[test]
fn cube_hull_is_closed_outward_and_reports_facets() {
    let mut points = Vec::new();
    for x in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for z in [-1.0, 1.0] {
                points.push([x, y, z]);
            }
        }
    }
    points.extend([[0.0, 0.0, 0.0], [0.0, 0.5, 1.0], [-1.0, -1.0, -1.0]]);
    let hull = convex_hull_3d(&points, ConvexHullOptions::default()).unwrap();
    let mesh = hull.mesh().unwrap();
    assert!(matches!(hull.geometry, ConvexHull3dGeometry::Solid(_)));
    assert_eq!(mesh.vertex_count(), 8);
    assert_eq!(mesh.triangle_count(), 12);
    assert!(mesh.topology_report().is_closed_manifold());
    assert!((mesh.topology_report().signed_volume - 8.0).abs() < 1.0e-12);
    assert_eq!(hull.facets.len(), 6);
    assert!(hull.facets.iter().all(|facet| facet.vertices.len() == 4));
    assert!(hull.facets.iter().all(|facet| facet.triangles.len() == 2));
    assert_eq!(hull.triangle_facets.len(), 12);
    assert_eq!(
        hull.input_disposition[10],
        InputPointDisposition::DuplicateOf(0)
    );
}

#[test]
fn shuffled_input_produces_identical_geometry() {
    let points = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.2, -0.1, 0.3],
    ];
    let shuffled = [
        points[8], points[3], points[6], points[0], points[5], points[2], points[7], points[1],
        points[4],
    ];
    let first = convex_hull_3d(&points, ConvexHullOptions::default()).unwrap();
    let second = convex_hull_3d(&shuffled, ConvexHullOptions::default()).unwrap();
    assert_eq!(
        first.mesh().unwrap().vertices(),
        second.mesh().unwrap().vertices()
    );
    assert_eq!(
        first.mesh().unwrap().triangles(),
        second.mesh().unwrap().triangles()
    );
}

#[test]
fn one_ulp_off_plane_is_not_collapsed_to_planar() {
    let above = f32::from_bits(2.0_f32.to_bits() + 1);
    let points = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, above],
    ];
    let hull = convex_hull_3d(&points, ConvexHullOptions::default()).unwrap();
    assert!(matches!(hull.geometry, ConvexHull3dGeometry::Solid(_)));
    assert!(hull.mesh().unwrap().topology_report().is_closed_manifold());
}

#[test]
fn subtraction_tails_preserve_the_analytic_2d_orientation() {
    let large = mixed_scale_power_of_two();
    let a = [large, large];
    let b = [-large, -large];
    let c = [1.0, 0.0];

    // Analytically, (b-a) x (c-a) = 2M. Computing the two O(M^2)
    // products first would cancel after the unit subtraction has rounded away.
    let analytic_determinant = 2.0 * f64::from(large);
    assert!(analytic_determinant > 0.0);
    for [first, second, third] in [[a, b, c], [b, c, a], [c, a, b]] {
        assert_eq!(orient2_f32_for_test(first, second, third), 1);
        assert_eq!(orient2_f32_for_test(second, first, third), -1);
    }

    let baseline = convex_hull_2d(&[a, b, c], ConvexHullOptions::default()).unwrap();
    assert_eq!(baseline.dimension, ConvexHull2dDimension::Area);
    assert_eq!(baseline.vertices, vec![b, c, a]);
    for permutation in permutations(&[a, b, c]) {
        let hull = convex_hull_2d(&permutation, ConvexHullOptions::default()).unwrap();
        assert_eq!(hull.dimension, ConvexHull2dDimension::Area);
        assert_eq!(hull.vertices, baseline.vertices);
    }
}

#[test]
fn literal_mixed_scale_2d_counterexample_is_not_collinear() {
    let large = 1.0e30_f32;
    let next_after_one = f32::from_bits(1.0_f32.to_bits() + 1);
    let a = [large, large];
    let b = [-large, -large];
    let c = [1.0, next_after_one];

    // (b-a) x (c-a) = -2M(nextafter(1)-1), exactly. The two large
    // coordinate differences round identically in the former fallback.
    let analytic_determinant = -2.0 * f64::from(large) * (f64::from(next_after_one) - 1.0);
    assert!(analytic_determinant < 0.0);
    for [first, second, third] in [[a, b, c], [b, c, a], [c, a, b]] {
        assert_eq!(orient2_f32_for_test(first, second, third), -1);
        assert_eq!(orient2_f32_for_test(second, first, third), 1);
    }

    let baseline = convex_hull_2d(&[a, b, c], ConvexHullOptions::default()).unwrap();
    assert_eq!(baseline.dimension, ConvexHull2dDimension::Area);
    assert_eq!(baseline.vertices, vec![b, a, c]);
    for permutation in permutations(&[a, b, c]) {
        let hull = convex_hull_2d(&permutation, ConvexHullOptions::default()).unwrap();
        assert_eq!(hull.dimension, ConvexHull2dDimension::Area);
        assert_eq!(hull.vertices, baseline.vertices);
    }
}

#[test]
fn subtraction_tails_preserve_the_analytic_3d_orientation() {
    let large = mixed_scale_power_of_two();
    let a = [large, large, large];
    let b = [large, -large, large];
    let c = [2.0 * large, 0.0, 2.0 * large];
    let d = [1.0, 0.0, 0.0];

    // With rows (a-d), (b-d), and (c-d), row 3 = row 1 + row 2 + d.
    // Their determinant is 2M^2. This module's orient3 convention negates
    // that row determinant, giving the independent analytic sign below.
    let analytic_orientation = -2.0 * f64::from(large) * f64::from(large);
    assert!(analytic_orientation < 0.0);
    for [first, second, third] in [[a, b, c], [b, c, a], [c, a, b]] {
        assert_eq!(orient3_f32_for_test(first, second, third, d), -1);
        assert_eq!(orient3_f32_for_test(second, first, third, d), 1);
    }

    let baseline = convex_hull_3d(&[a, b, c, d], ConvexHullOptions::default()).unwrap();
    assert_eq!(baseline.dimension(), ConvexHull3dDimension::Volume);
    assert_closed_edge_manifold(baseline.mesh().unwrap());
    for permutation in permutations(&[a, b, c, d]) {
        let hull = convex_hull_3d(&permutation, ConvexHullOptions::default()).unwrap();
        assert_eq!(hull.dimension(), ConvexHull3dDimension::Volume);
        assert_eq!(
            hull.mesh().unwrap().vertices(),
            baseline.mesh().unwrap().vertices()
        );
        assert_eq!(
            hull.mesh().unwrap().triangles(),
            baseline.mesh().unwrap().triangles()
        );
    }
}

#[test]
fn mixed_scale_planar_and_facet_projection_are_stable() {
    let large = mixed_scale_power_of_two();
    let base = [[large, large, 0.0], [-large, -large, 0.0], [1.0, 0.0, 0.0]];
    let baseline = convex_hull_3d(&base, ConvexHullOptions::default()).unwrap();
    assert_eq!(baseline.dimension(), ConvexHull3dDimension::Planar);
    assert_eq!(baseline.planar_normal, Some([0.0, 0.0, 1.0]));
    assert_eq!(baseline.mesh().unwrap().vertex_count(), 3);
    for permutation in permutations(&base) {
        let hull = convex_hull_3d(&permutation, ConvexHullOptions::default()).unwrap();
        assert_eq!(hull.dimension(), ConvexHull3dDimension::Planar);
        assert_eq!(hull.planar_normal, baseline.planar_normal);
        assert_eq!(
            hull.mesh().unwrap().vertices(),
            baseline.mesh().unwrap().vertices()
        );
        assert_eq!(
            hull.mesh().unwrap().triangles(),
            baseline.mesh().unwrap().triangles()
        );
    }

    let tetrahedron = [base[0], base[1], base[2], [0.0, 0.0, 1.0]];
    let baseline = convex_hull_3d(&tetrahedron, ConvexHullOptions::default()).unwrap();
    assert_eq!(baseline.dimension(), ConvexHull3dDimension::Volume);
    assert_closed_edge_manifold(baseline.mesh().unwrap());
    assert_eq!(baseline.facets.len(), 4);
    for permutation in permutations(&tetrahedron) {
        let hull = convex_hull_3d(&permutation, ConvexHullOptions::default()).unwrap();
        assert_eq!(
            hull.mesh().unwrap().vertices(),
            baseline.mesh().unwrap().vertices()
        );
        assert_eq!(
            hull.mesh().unwrap().triangles(),
            baseline.mesh().unwrap().triangles()
        );
    }
}

#[test]
fn oversized_public_ids_and_triangle_capacities_are_rejected() {
    if usize::BITS > u32::BITS {
        let count = (u32::MAX as usize) + 1;
        assert_eq!(
            validate_convex_layout_for_test(count, 0, &[]),
            Err(ConvexHullError::TooManyPoints { count })
        );
        assert_eq!(
            validate_convex_layout_for_test(0, count, &[]),
            Err(ConvexHullError::TooManyFacets { count })
        );
    }

    assert_eq!(
        validate_convex_layout_for_test(1, 2, &[usize::MAX, usize::MAX]),
        Err(ConvexHullError::TriangleCountOverflow {
            facet: 1,
            vertices: usize::MAX,
            accumulated: usize::MAX - 2,
        })
    );
}

#[test]
fn exact_predicates_support_extreme_f32_scales() {
    for scale in [1.0e-30_f32, 1.0e30_f32] {
        let points = [
            [0.0, 0.0, 0.0],
            [scale, 0.0, 0.0],
            [0.0, scale, 0.0],
            [0.0, 0.0, scale],
            [scale * 0.1, scale * 0.1, scale * 0.1],
        ];
        let hull = convex_hull_3d(&points, ConvexHullOptions::default())
            .unwrap_or_else(|error| panic!("scale={scale}: {error:?}"));
        assert!(matches!(hull.geometry, ConvexHull3dGeometry::Solid(_)));
        let topology = hull.mesh().unwrap().topology_report();
        assert_eq!(topology.boundary_edges, 0);
        assert_eq!(topology.non_manifold_edges, 0);
        assert_eq!(topology.orientation_conflicts, 0);
        assert!(topology.signed_volume > 0.0);
    }
}

#[test]
fn deterministic_cloud_hull_contains_every_input_halfspace() {
    let points = deterministic_cloud(128);
    let hull = convex_hull_3d(&points, ConvexHullOptions::default()).unwrap();
    let mesh = hull.mesh().unwrap();
    assert!(mesh.topology_report().is_closed_manifold());
    assert!(mesh.topology_report().signed_volume > 0.0);
    let hull_vertices = vertex_keys(mesh.vertices());
    assert!(hull_vertices.len() >= 4);
    // A separately implemented f64 support-plane scan agrees for this
    // deliberately general-position cloud. Exact mixed-scale correctness is
    // covered by the analytic-oracle regressions above.
    assert_eq!(hull_vertices, brute_force_extreme_points(&points));
}

#[test]
fn incremental_hulls_match_exhaustive_support_plane_path_across_clouds() {
    for seed in 1..=16 {
        let points = deterministic_cloud_seeded(32, seed);
        let accepted = convex_hull_3d(&points, ConvexHullOptions::default()).unwrap();
        let cross_check =
            convex_hull_3d_support_plane_cross_check(&points, ConvexHullOptions::default())
                .unwrap();
        assert_eq!(accepted.dimension(), ConvexHull3dDimension::Volume);
        assert_eq!(accepted.mesh().unwrap().vertices(), cross_check.vertices());
        assert_eq!(
            accepted.mesh().unwrap().triangles(),
            cross_check.triangles()
        );
        assert!(
            accepted
                .mesh()
                .unwrap()
                .topology_report()
                .is_closed_manifold()
        );
    }
}

#[test]
fn coarse_prefilter_matches_unfiltered_incremental_hull_on_a_large_cloud() {
    let points = deterministic_cloud_seeded(300_000, 0x41a7_9de3_5c20_b86f);
    let single_thread = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| convex_hull_3d(&points, ConvexHullOptions::default()).unwrap());
    let parallel = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| convex_hull_3d(&points, ConvexHullOptions::default()).unwrap());
    let unfiltered =
        convex_hull_3d_unfiltered_cross_check(&points, ConvexHullOptions::default()).unwrap();

    for filtered in [&single_thread, &parallel] {
        assert_eq!(filtered.mesh().unwrap(), unfiltered.mesh().unwrap());
        assert_eq!(filtered.vertex_sources, unfiltered.vertex_sources);
        assert_eq!(filtered.input_disposition, unfiltered.input_disposition);
        assert_eq!(filtered.facets, unfiltered.facets);
        assert_eq!(filtered.triangle_facets, unfiltered.triangle_facets);
    }
}

#[test]
#[ignore = "manual 11-sample optimized-vs-support-plane distribution"]
fn convex_hull_distribution_compares_support_plane_path() {
    let points = deterministic_cloud(48);
    let expected =
        convex_hull_3d_support_plane_cross_check(&points, ConvexHullOptions::default()).unwrap();
    let mut accepted = Vec::new();
    let mut support_plane = Vec::new();
    for _ in 0..11 {
        let start = Instant::now();
        let hull = convex_hull_3d(black_box(&points), ConvexHullOptions::default()).unwrap();
        let elapsed = start.elapsed();
        assert!(hull.mesh().unwrap().topology_report().is_closed_manifold());
        assert_eq!(hull.mesh().unwrap().vertices(), expected.vertices());
        assert_eq!(hull.mesh().unwrap().triangles(), expected.triangles());
        accepted.push(elapsed);

        let start = Instant::now();
        let result = convex_hull_3d_support_plane_cross_check(
            black_box(&points),
            ConvexHullOptions::default(),
        )
        .unwrap();
        support_plane.push(start.elapsed());
        assert_eq!(result.vertices(), expected.vertices());
        assert_eq!(result.triangles(), expected.triangles());
        assert!(result.topology_report().is_closed_manifold());
    }
    let accepted_stats = distribution(&mut accepted);
    let support_plane_stats = distribution(&mut support_plane);
    eprintln!(
        "convex hull 48 points, 11 samples\n  filtered exact incremental: median={:?} p95={:?} p99={:?} MAD={:?}\n  exhaustive shared-predicate support-plane path: median={:?} p95={:?} p99={:?} MAD={:?}\n  support-plane/incremental median ratio={:.2}x",
        accepted_stats.0,
        accepted_stats.1,
        accepted_stats.2,
        accepted_stats.3,
        support_plane_stats.0,
        support_plane_stats.1,
        support_plane_stats.2,
        support_plane_stats.3,
        support_plane_stats.0.as_secs_f64() / accepted_stats.0.as_secs_f64()
    );
}

fn mixed_scale_power_of_two() -> f32 {
    f32::from_bits((127 + 100) << 23)
}

fn permutations<T: Copy>(values: &[T]) -> Vec<Vec<T>> {
    fn visit<T: Copy>(values: &mut [T], start: usize, output: &mut Vec<Vec<T>>) {
        if start == values.len() {
            output.push(values.to_vec());
            return;
        }
        for index in start..values.len() {
            values.swap(start, index);
            visit(values, start + 1, output);
            values.swap(start, index);
        }
    }

    let mut values = values.to_vec();
    let mut output = Vec::new();
    visit(&mut values, 0, &mut output);
    output
}

fn assert_closed_edge_manifold(mesh: &Mesh) {
    let topology = mesh.topology_report();
    assert_eq!(topology.boundary_edges, 0, "{topology:?}");
    assert_eq!(topology.non_manifold_edges, 0, "{topology:?}");
    assert_eq!(topology.orientation_conflicts, 0, "{topology:?}");
    assert_eq!(topology.unreferenced_vertices, 0, "{topology:?}");
}

fn deterministic_cloud(count: usize) -> Vec<[f32; 3]> {
    deterministic_cloud_seeded(count, 0x8f31_1a2b_7c45_9d0e)
}

fn deterministic_cloud_seeded(count: usize, mut state: u64) -> Vec<[f32; 3]> {
    (0..count)
        .map(|index| {
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((state >> 40) as u32) as f32 / ((1_u32 << 24) - 1) as f32) * 2.0 - 1.0
            };
            let direction = [next(), next(), next()];
            let length = (direction[0] * direction[0]
                + direction[1] * direction[1]
                + direction[2] * direction[2])
                .sqrt()
                .max(1.0e-5);
            let radius = if index % 5 == 0 {
                1.0
            } else {
                0.15 + 0.75 * next().abs()
            };
            [
                direction[0] * radius / length,
                direction[1] * radius / length,
                direction[2] * radius / length,
            ]
        })
        .collect()
}

/// Slow, independent support-plane reference used only in tests.
fn brute_force_extreme_points(points: &[[f32; 3]]) -> BTreeSet<[u32; 3]> {
    let mut extreme = BTreeSet::new();
    for a in 0..points.len().saturating_sub(2) {
        for b in (a + 1)..points.len().saturating_sub(1) {
            for c in (b + 1)..points.len() {
                let normal = cross(sub(points[b], points[a]), sub(points[c], points[a]));
                if normal == [0.0, 0.0, 0.0] {
                    continue;
                }
                let mut positive = false;
                let mut negative = false;
                let mut coplanar = Vec::new();
                for (index, &point) in points.iter().enumerate() {
                    let value = dot(normal, sub(point, points[a]));
                    positive |= value > 0.0;
                    negative |= value < 0.0;
                    if value == 0.0 {
                        coplanar.push(index);
                    }
                    if positive && negative {
                        break;
                    }
                }
                if !(positive && negative) {
                    extreme.insert(point_key(points[a]));
                    extreme.insert(point_key(points[b]));
                    extreme.insert(point_key(points[c]));
                    for index in coplanar {
                        // Including a coplanar facet-interior point makes this
                        // reference conservative; filter it against actual hull
                        // vertices below by only using random general position.
                        extreme.insert(point_key(points[index]));
                    }
                }
            }
        }
    }
    extreme
}

fn vertex_keys(points: &[[f32; 3]]) -> BTreeSet<[u32; 3]> {
    points.iter().copied().map(point_key).collect()
}

fn point_key(point: [f32; 3]) -> [u32; 3] {
    [point[0].to_bits(), point[1].to_bits(), point[2].to_bits()]
}

fn sub(left: [f32; 3], right: [f32; 3]) -> [f64; 3] {
    [
        f64::from(left[0]) - f64::from(right[0]),
        f64::from(left[1]) - f64::from(right[1]),
        f64::from(left[2]) - f64::from(right[2]),
    ]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn distribution(samples: &mut [Duration]) -> (Duration, Duration, Duration, Duration) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let percentile = |percent: usize| samples[((samples.len() - 1) * percent).div_ceil(100)];
    let mut deviations = samples
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    (
        median,
        percentile(95),
        percentile(99),
        deviations[deviations.len() / 2],
    )
}
