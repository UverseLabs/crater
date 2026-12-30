//! Independent contracts for convex-body Minkowski operations.

pub use crater::Mesh;
// The GPU survivor census in `convex/gpu_support.rs` names these by crate path.
#[cfg(feature = "gpu-core")]
pub use crater::{gpu_convex, primitives};

#[allow(dead_code)]
#[path = "../src/convex.rs"]
mod convex;

#[allow(dead_code)]
#[path = "../src/fast_hash.rs"]
mod fast_hash;
#[allow(dead_code)]
#[path = "../src/minkowski.rs"]
mod minkowski;

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::{Duration, Instant};

use convex::ConvexHull3dDimension;
use minkowski::{
    ConvexMinkowskiError, ConvexMinkowskiLimits, ConvexMinkowskiOperation, ConvexMinkowskiOptions,
    MinkowskiOperand, MinkowskiSourcePair, PreparedMinkowskiOperand,
    convex_minkowski_mesh_vertices, convex_minkowski_points, convex_minkowski_prepared,
};

fn options() -> ConvexMinkowskiOptions {
    ConvexMinkowskiOptions::default()
}

fn canonical_vertices(result: &minkowski::ConvexMinkowskiResult) -> Vec<[u32; 3]> {
    let mut vertices = result
        .candidate_hull
        .vertices()
        .iter()
        .map(|point| point.map(f32::to_bits))
        .collect::<Vec<_>>();
    vertices.sort_unstable();
    vertices
}

#[test]
fn affine_classes_and_empty_set_semantics_are_explicit() {
    let empty = convex_minkowski_points(
        &[],
        &[[1.0, 2.0, 3.0]],
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    assert_eq!(
        empty.candidate_hull.dimension(),
        ConvexHull3dDimension::Empty
    );
    assert_eq!(empty.candidate_pair_count, 0);
    assert_eq!(empty.source_pair_count, 0);
    assert!(empty.vertex_provenance.is_empty());

    let point = convex_minkowski_points(
        &[[1.0, 2.0, 3.0]],
        &[[-2.0, 4.0, 1.0]],
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    assert_eq!(
        point.candidate_hull.dimension(),
        ConvexHull3dDimension::Point
    );
    assert_eq!(point.candidate_hull.vertices(), &[[-1.0, 6.0, 4.0]]);

    let segment = convex_minkowski_points(
        &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        &[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    assert_eq!(
        segment.candidate_hull.dimension(),
        ConvexHull3dDimension::Segment
    );
    assert_eq!(
        segment.candidate_hull.vertices(),
        &[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    );

    let planar = convex_minkowski_points(
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        &[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    assert_eq!(
        planar.candidate_hull.dimension(),
        ConvexHull3dDimension::Planar
    );
    assert_eq!(planar.candidate_hull.vertices().len(), 4);
}

#[test]
fn axis_aligned_boxes_sum_and_difference_match_independent_interval_oracle() {
    let left = box_points([-1.0, -2.0, -3.0], [2.0, 4.0, 8.0]);
    let right = box_points([-5.0, -7.0, -11.0], [13.0, 17.0, 19.0]);
    let sum =
        convex_minkowski_points(&left, &right, ConvexMinkowskiOperation::Sum, options()).unwrap();
    assert_eq!(
        canonical_vertices(&sum),
        canonical_bits(&box_points([-6.0, -9.0, -14.0], [15.0, 21.0, 27.0]))
    );
    assert!(
        sum.candidate_hull
            .mesh()
            .unwrap()
            .topology_report()
            .is_closed_manifold()
    );

    let difference = convex_minkowski_points(
        &left,
        &right,
        ConvexMinkowskiOperation::Difference,
        options(),
    )
    .unwrap();
    assert_eq!(
        canonical_vertices(&difference),
        canonical_bits(&box_points([-14.0, -19.0, -22.0], [7.0, 11.0, 19.0]))
    );
}

#[test]
fn every_support_vertex_retains_all_duplicate_and_colliding_source_pairs() {
    let left = [[0.0, 0.0, 0.0], [-0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let right = [[0.0, 0.0, 0.0], [0.0, -0.0, 0.0], [1.0, 0.0, 0.0]];
    let result =
        convex_minkowski_points(&left, &right, ConvexMinkowskiOperation::Sum, options()).unwrap();
    assert_eq!(result.unique_candidate_count, 3);
    assert_eq!(result.source_pair_count, 9);
    assert_eq!(result.candidate_pair_count, 4);
    assert_eq!(
        result.candidate_hull.vertices(),
        &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    );
    assert_eq!(
        result.vertex_provenance[0].source_pairs,
        vec![
            MinkowskiSourcePair {
                left_point: 0,
                right_point: 0
            },
            MinkowskiSourcePair {
                left_point: 0,
                right_point: 1
            },
            MinkowskiSourcePair {
                left_point: 1,
                right_point: 0
            },
            MinkowskiSourcePair {
                left_point: 1,
                right_point: 1
            },
        ]
    );
    assert_eq!(
        result.vertex_provenance[1].source_pairs,
        vec![MinkowskiSourcePair {
            left_point: 2,
            right_point: 2
        }]
    );
}

#[test]
fn mesh_entry_uses_all_stored_vertices_and_ignores_soup_topology() {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [4.0, 0.0, 0.0],
    ];
    let left_a = Mesh::new(vertices.clone(), vec![[0, 1, 2], [0, 1, 2]]).unwrap();
    let left_b = Mesh::new(vertices, vec![[2, 1, 0], [0, 1, 1]]).unwrap();
    let right = Mesh::new(
        vec![[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let a =
        convex_minkowski_mesh_vertices(&left_a, &right, ConvexMinkowskiOperation::Sum, options())
            .unwrap();
    let b =
        convex_minkowski_mesh_vertices(&left_b, &right, ConvexMinkowskiOperation::Sum, options())
            .unwrap();
    assert_eq!(canonical_vertices(&a), canonical_vertices(&b));
    assert!(a.candidate_hull.vertices().contains(&[4.0, 0.0, 0.0]));
}

#[test]
fn permutations_preserve_geometry_and_coordinate_level_provenance() {
    let left = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let right = [[0.0, 0.0, -2.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]];
    let baseline =
        convex_minkowski_points(&left, &right, ConvexMinkowskiOperation::Sum, options()).unwrap();
    let left_permuted = [left[3], left[1], left[4], left[0], left[2]];
    let right_permuted = [right[2], right[1], right[0]];
    let permuted = convex_minkowski_points(
        &left_permuted,
        &right_permuted,
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    assert_eq!(canonical_vertices(&baseline), canonical_vertices(&permuted));
    assert_eq!(
        provenance_coordinates(&baseline, &left, &right),
        provenance_coordinates(&permuted, &left_permuted, &right_permuted)
    );
}

#[test]
fn translation_reflection_and_extreme_finite_scales_are_stable() {
    let tiny = f32::from_bits(1);
    let left = [[tiny, 0.0, 0.0], [tiny * 2.0, 0.0, 0.0]];
    let right = [[0.0, tiny, 0.0], [0.0, tiny * 2.0, 0.0]];
    let result =
        convex_minkowski_points(&left, &right, ConvexMinkowskiOperation::Sum, options()).unwrap();
    assert_eq!(
        result.candidate_hull.dimension(),
        ConvexHull3dDimension::Planar
    );

    let base = [[-4.0, 1.0, 2.0], [3.0, -2.0, 5.0], [0.0, 4.0, -1.0]];
    let reflected = base.map(|p| [-p[0], -p[1], -p[2]]);
    let difference = convex_minkowski_points(
        &base,
        &base,
        ConvexMinkowskiOperation::Difference,
        options(),
    )
    .unwrap();
    let sum_reflected =
        convex_minkowski_points(&base, &reflected, ConvexMinkowskiOperation::Sum, options())
            .unwrap();
    assert_eq!(
        canonical_vertices(&difference),
        canonical_vertices(&sum_reflected)
    );

    let translated_left = base.map(|p| [p[0] + 32.0, p[1] - 16.0, p[2] + 8.0]);
    let translated = convex_minkowski_points(
        &translated_left,
        &reflected,
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    let expected = difference
        .candidate_hull
        .vertices()
        .iter()
        .map(|p| [p[0] + 32.0, p[1] - 16.0, p[2] + 8.0])
        .collect::<Vec<_>>();
    assert_eq!(canonical_vertices(&translated), canonical_bits(&expected));

    let huge = f32::MAX / 4.0;
    let safe = convex_minkowski_points(
        &[[huge, 0.0, 0.0]],
        &[[huge, 0.0, 0.0]],
        ConvexMinkowskiOperation::Sum,
        options(),
    )
    .unwrap();
    assert_eq!(safe.candidate_hull.vertices()[0][0], huge + huge);
    assert!(matches!(
        convex_minkowski_points(
            &[[f32::MAX, 0.0, 0.0]],
            &[[f32::MAX, 0.0, 0.0]],
            ConvexMinkowskiOperation::Sum,
            options(),
        ),
        Err(ConvexMinkowskiError::NonFiniteCandidate { axis: 0, .. })
    ));
}

#[test]
fn arithmetic_overflow_diagnostic_uses_original_point_indices() {
    let left = [[f32::MAX, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    let right = [[f32::MAX, 0.0, 0.0]];
    assert_eq!(
        convex_minkowski_points(&left, &right, ConvexMinkowskiOperation::Sum, options(),)
            .unwrap_err(),
        ConvexMinkowskiError::NonFiniteCandidate {
            left_point: 0,
            right_point: 0,
            axis: 0,
        }
    );

    let left = [[f32::MAX, 0.0, 0.0]];
    let right = [[f32::MAX, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    assert_eq!(
        convex_minkowski_points(&left, &right, ConvexMinkowskiOperation::Sum, options(),)
            .unwrap_err(),
        ConvexMinkowskiError::NonFiniteCandidate {
            left_point: 0,
            right_point: 0,
            axis: 0,
        }
    );
}

#[test]
fn non_finite_input_and_every_resource_boundary_fail_explicitly() {
    assert_eq!(
        PreparedMinkowskiOperand::from_points(
            &[[f32::NAN, 0.0, 0.0]],
            MinkowskiOperand::Right,
            ConvexMinkowskiLimits::default(),
        )
        .unwrap_err(),
        ConvexMinkowskiError::NonFinitePoint {
            operand: MinkowskiOperand::Right,
            index: 0,
        }
    );

    let left = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let right = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let invalid = ConvexMinkowskiOptions {
        limits: ConvexMinkowskiLimits {
            maximum_candidate_pairs: 0,
            ..ConvexMinkowskiLimits::default()
        },
    };
    assert_eq!(
        convex_minkowski_points(&left, &right, ConvexMinkowskiOperation::Sum, invalid).unwrap_err(),
        ConvexMinkowskiError::InvalidLimits
    );

    for (field, expected_resource) in [
        (0, "left operand point"),
        (1, "candidate pair"),
        (2, "unique candidate"),
        (3, "output provenance pair"),
    ] {
        let mut limits = ConvexMinkowskiLimits::default();
        match field {
            0 => limits.maximum_points_per_operand = 1,
            1 => limits.maximum_candidate_pairs = 3,
            2 => limits.maximum_unique_candidates = 2,
            _ => limits.maximum_output_provenance_pairs = 1,
        }
        let error = convex_minkowski_points(
            &left,
            &right,
            ConvexMinkowskiOperation::Sum,
            ConvexMinkowskiOptions { limits },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            ConvexMinkowskiError::ResourceLimit { resource, .. } if resource == expected_resource
        ));
    }
}

#[test]
fn randomized_support_values_match_independent_cartesian_oracle() {
    let mut state = 0xfeed_beef_dead_cafe_u64;
    for case in 0..256 {
        let left_count = 1 + (next_u32(&mut state) as usize % 9);
        let right_count = 1 + (next_u32(&mut state) as usize % 9);
        let left = random_points(&mut state, left_count, case as f32 * 0.03125);
        let right = random_points(&mut state, right_count, -(case as f32) * 0.015625);
        for operation in [
            ConvexMinkowskiOperation::Sum,
            ConvexMinkowskiOperation::Difference,
        ] {
            let result = convex_minkowski_points(&left, &right, operation, options()).unwrap();
            for _ in 0..24 {
                let direction = random_point(&mut state, 0.0);
                let expected = left
                    .iter()
                    .flat_map(|a| {
                        right.iter().map(move |b| {
                            let p = match operation {
                                ConvexMinkowskiOperation::Sum => {
                                    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
                                }
                                ConvexMinkowskiOperation::Difference => {
                                    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
                                }
                            };
                            dot(p, direction)
                        })
                    })
                    .max_by(f64::total_cmp)
                    .unwrap();
                let actual = result
                    .candidate_hull
                    .vertices()
                    .iter()
                    .map(|&p| dot(p, direction))
                    .max_by(f64::total_cmp)
                    .unwrap();
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

#[test]
fn prepared_and_cold_paths_are_bit_exact() {
    let left = box_points([-2.0, -3.0, -5.0], [7.0, 11.0, 13.0]);
    let right = random_points(&mut 0x1234_5678_9abc_def0, 31, 0.25);
    let cold = convex_minkowski_points(
        &left,
        &right,
        ConvexMinkowskiOperation::Difference,
        options(),
    )
    .unwrap();
    let prepared_left = PreparedMinkowskiOperand::from_points(
        &left,
        MinkowskiOperand::Left,
        ConvexMinkowskiLimits::default(),
    )
    .unwrap();
    let prepared_right = PreparedMinkowskiOperand::from_points(
        &right,
        MinkowskiOperand::Right,
        ConvexMinkowskiLimits::default(),
    )
    .unwrap();
    let prepared = convex_minkowski_prepared(
        &prepared_left,
        &prepared_right,
        ConvexMinkowskiOperation::Difference,
        options(),
    )
    .unwrap();
    assert_eq!(cold, prepared);
}

#[test]
#[ignore = "manual exact-equivalence repeat-preparation A/B"]
fn benchmark_prepared_vs_cold_exact_equivalence() {
    let mut left = box_points([-2.0, -3.0, -5.0], [7.0, 11.0, 13.0]);
    let mut right = box_points([-17.0, -19.0, -23.0], [29.0, 31.0, 37.0]);
    left.resize(100_000, [0.0, 0.0, 0.0]);
    right.resize(100_000, [1.0, 1.0, 1.0]);
    let prepared_left = PreparedMinkowskiOperand::from_points(
        &left,
        MinkowskiOperand::Left,
        ConvexMinkowskiLimits::default(),
    )
    .unwrap();
    let prepared_right = PreparedMinkowskiOperand::from_points(
        &right,
        MinkowskiOperand::Right,
        ConvexMinkowskiLimits::default(),
    )
    .unwrap();
    let mut cold_samples = Vec::new();
    let mut prepared_samples = Vec::new();
    for _ in 0..11 {
        let start = Instant::now();
        let cold = convex_minkowski_points(
            black_box(&left),
            black_box(&right),
            ConvexMinkowskiOperation::Sum,
            options(),
        )
        .unwrap();
        cold_samples.push(start.elapsed());
        let start = Instant::now();
        let warm = convex_minkowski_prepared(
            black_box(&prepared_left),
            black_box(&prepared_right),
            ConvexMinkowskiOperation::Sum,
            options(),
        )
        .unwrap();
        prepared_samples.push(start.elapsed());
        assert_eq!(cold, warm);
    }
    eprintln!("cold    {}", distribution(&cold_samples));
    eprintln!("prepared {}", distribution(&prepared_samples));
}

fn provenance_coordinates(
    result: &minkowski::ConvexMinkowskiResult,
    left: &[[f32; 3]],
    right: &[[f32; 3]],
) -> BTreeSet<([u32; 3], [u32; 3], [u32; 3])> {
    let mut output = BTreeSet::new();
    for provenance in &result.vertex_provenance {
        let vertex =
            result.candidate_hull.vertices()[provenance.output_vertex as usize].map(f32::to_bits);
        for pair in &provenance.source_pairs {
            output.insert((
                vertex,
                left[pair.left_point]
                    .map(|x| if x == 0.0 { 0.0 } else { x })
                    .map(f32::to_bits),
                right[pair.right_point]
                    .map(|x| if x == 0.0 { 0.0 } else { x })
                    .map(f32::to_bits),
            ));
        }
    }
    output
}

fn box_points(min: [f32; 3], max: [f32; 3]) -> Vec<[f32; 3]> {
    let mut points = Vec::new();
    for x in [min[0], max[0]] {
        for y in [min[1], max[1]] {
            for z in [min[2], max[2]] {
                points.push([x, y, z]);
            }
        }
    }
    points
}

fn canonical_bits(points: &[[f32; 3]]) -> Vec<[u32; 3]> {
    let mut points = points
        .iter()
        .map(|point| point.map(f32::to_bits))
        .collect::<Vec<_>>();
    points.sort_unstable();
    points
}

fn dot(point: [f32; 3], direction: [f32; 3]) -> f64 {
    f64::from(point[0]) * f64::from(direction[0])
        + f64::from(point[1]) * f64::from(direction[1])
        + f64::from(point[2]) * f64::from(direction[2])
}

fn random_points(state: &mut u64, count: usize, translation: f32) -> Vec<[f32; 3]> {
    (0..count)
        .map(|_| random_point(state, translation))
        .collect()
}

fn random_point(state: &mut u64, translation: f32) -> [f32; 3] {
    std::array::from_fn(|_| {
        let unit = next_u32(state) as f32 / u32::MAX as f32;
        (unit * 2.0 - 1.0) * 8.0 + translation
    })
}

fn next_u32(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as u32
}

fn distribution(samples: &[Duration]) -> String {
    let mut milliseconds = samples
        .iter()
        .map(|duration| duration.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let median = percentile(&milliseconds, 0.50);
    let mut deviations = milliseconds
        .iter()
        .map(|sample| (sample - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    format!(
        "median={median:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
        percentile(&milliseconds, 0.95),
        percentile(&milliseconds, 0.99),
        percentile(&deviations, 0.50),
    )
}

fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * quantile).ceil() as usize;
    sorted[index]
}
