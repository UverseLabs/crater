//! Frozen scalar contracts for conditioned, deterministic three-edge reduction.
//!
//! The helper computes ONLY the three CLOSED-SEGMENT candidates, with edge order
//! (0,1), (1,2), (2,0), each edge's own scale, original arithmetic, and the first
//! candidate on equal total_cmp distances. Return the original candidate's raw
//! barycentric bits: do not normalize or recompute its witness via lerp.
//! closest_triangle_barycentric must retain its existing projected-face classifier.
//! Frozen face arithmetic below only determines when full-query comparison is
//! valid; it is not runtime code.

use super::*;
use glam::Vec3;

const EDGE_ORDER: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
const PERMUTATIONS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn current_edge_reduction(point: DVec3, triangle: [DVec3; 3]) -> [f64; 3] {
    super::closest_triangle_edge_barycentric(point, triangle)
}

// Freeze the exact scalar expression and operation order, including per-edge
// scale and division (not reciprocal multiplication), from the accepted source.
fn frozen_segment(point: DVec3, a: DVec3, b: DVec3, index_a: usize, index_b: usize) -> [f64; 3] {
    let edge = b - a;
    let scale = edge.abs().max_element();
    let parameter = if scale > 0.0 && scale.is_finite() {
        let edge = edge / scale;
        let denominator = edge.length_squared();
        (((point - a) / scale).dot(edge) / denominator).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut barycentric = [0.0; 3];
    barycentric[index_a] = 1.0 - parameter;
    barycentric[index_b] = parameter;
    barycentric
}

fn frozen_position(triangle: [DVec3; 3], barycentric: [f64; 3]) -> DVec3 {
    triangle[0] * barycentric[0] + triangle[1] * barycentric[1] + triangle[2] * barycentric[2]
}

fn frozen_squared_distance(a: DVec3, b: DVec3) -> f64 {
    (a - b).length_squared().max(0.0)
}

fn scalar_candidates(point: DVec3, triangle: [DVec3; 3]) -> [[f64; 3]; 3] {
    EDGE_ORDER.map(|(first, second)| {
        let frozen = frozen_segment(point, triangle[first], triangle[second], first, second);
        let current = closest_point_segment_barycentric(
            point, triangle[first], triangle[second], first, second,
        );
        assert_eq!(current.map(f64::to_bits), frozen.map(f64::to_bits),
            "existing scalar segment changed: edge=({first},{second}), point={point:?}, triangle={triangle:?}");
        frozen
    })
}

fn scalar_reduction(point: DVec3, triangle: [DVec3; 3]) -> [f64; 3] {
    scalar_candidates(point, triangle)
        .into_iter()
        .min_by(|left, right| {
            frozen_squared_distance(point, frozen_position(triangle, *left)).total_cmp(
                &frozen_squared_distance(point, frozen_position(triangle, *right)),
            )
        })
        .unwrap_or([1.0, 0.0, 0.0])
}

// Frozen original classifier through its normalized face return. Calling this
// lets broad generated cases test the edge helper without mistakenly requiring
// it to equal the full closest-triangle result for an interior projected face.
fn frozen_projected_face(point: DVec3, triangle: [DVec3; 3]) -> Option<[f64; 3]> {
    let [a, b, c] = triangle;
    let ab = b - a;
    let ac = c - a;
    let triangle_scale = ab.abs().max(ac.abs()).max_element();
    if triangle_scale > 0.0 && triangle_scale.is_finite() {
        let normalized_b = ab / triangle_scale;
        let normalized_c = ac / triangle_scale;
        let normal = normalized_b.cross(normalized_c);
        let normal_squared = normal.length_squared();
        if normal_squared > 0.0 && normal_squared.is_finite() {
            let point_scaled = (point - a) / triangle_scale;
            let projected = point_scaled - normal * (normal.dot(point_scaled) / normal_squared);
            if let Some(barycentric) =
                dominant_axis_barycentric(DVec3::ZERO, normalized_b, normalized_c, projected)
                && barycentric.into_iter().all(|weight| weight >= 0.0)
            {
                return Some(normalize_barycentric(barycentric));
            }
        }
    }
    None
}

#[derive(Default)]
struct Coverage {
    edge_contract: usize,
    full_edge_fallback: usize,
    full_face: usize,
}

fn check_input(point: DVec3, triangle: [DVec3; 3], coverage: &mut Coverage) {
    assert!(point.is_finite() && triangle.into_iter().all(|vertex| vertex.is_finite()));
    let expected = scalar_reduction(point, triangle);
    let actual = current_edge_reduction(point, triangle);
    assert_eq!(
        actual.map(f64::to_bits),
        expected.map(f64::to_bits),
        "edge reduction barycentric bits differ: point={point:?}, triangle={triangle:?}"
    );
    let expected_position = frozen_position(triangle, expected);
    let actual_position = barycentric_position(triangle, actual);
    assert_eq!(
        actual_position.to_array().map(f64::to_bits),
        expected_position.to_array().map(f64::to_bits),
        "edge witness arithmetic changed: point={point:?}, triangle={triangle:?}"
    );
    assert_eq!(
        squared_distance(point, actual_position).to_bits(),
        frozen_squared_distance(point, expected_position).to_bits()
    );
    assert!(
        actual
            .into_iter()
            .all(|weight| weight.is_finite() && (0.0..=1.0).contains(&weight))
    );
    coverage.edge_contract += 1;

    let expected_full = if let Some(face) = frozen_projected_face(point, triangle) {
        coverage.full_face += 1;
        face
    } else {
        coverage.full_edge_fallback += 1;
        expected
    };
    assert_eq!(
        closest_triangle_barycentric(point, triangle).map(f64::to_bits),
        expected_full.map(f64::to_bits),
        "full closest-triangle face/edge routing changed: point={point:?}, triangle={triangle:?}"
    );
}

fn check_permutations(point: DVec3, triangle: [DVec3; 3], coverage: &mut Coverage) {
    for permutation in PERMUTATIONS {
        // Each permutation has its own source-feature order. Compare its bits
        // against its own scalar result, not against a remapped original tie.
        check_input(point, permutation.map(|index| triangle[index]), coverage);
    }
}

#[test]
fn edge_reduction_collapsed_duplicate_collinear_and_signed_zero_contract() {
    let negative_zero = DVec3::new(-0.0, 0.0, -0.0);
    assert_eq!(negative_zero.x.to_bits(), (-0.0_f64).to_bits());
    let triangles = [
        [DVec3::ZERO; 3],
        [negative_zero; 3],
        [negative_zero, DVec3::ZERO, DVec3::new(0.0, -0.0, 0.0)],
        [DVec3::ZERO, DVec3::ZERO, DVec3::X],
        [DVec3::ZERO, DVec3::X, DVec3::ZERO],
        [DVec3::X, DVec3::ZERO, DVec3::ZERO],
        [negative_zero, DVec3::X, DVec3::X],
        [DVec3::ZERO, DVec3::X, DVec3::X * 2.0],
        [DVec3::ZERO, DVec3::X, -DVec3::X],
        [
            DVec3::new(3.0, -2.0, 1.0),
            DVec3::new(4.0, 0.0, 4.0),
            DVec3::new(5.0, 2.0, 7.0),
        ],
    ];
    let mut coverage = Coverage::default();
    for triangle in triangles {
        for point in [
            negative_zero,
            DVec3::ZERO,
            DVec3::new(0.5, 1.0, -0.0),
            DVec3::new(-0.5, -0.0, 1.0),
            DVec3::new(2.0, -3.0, 5.0),
        ] {
            assert!(
                frozen_projected_face(point, triangle).is_none(),
                "expected degenerate triangle"
            );
            check_permutations(point, triangle, &mut coverage);
        }
    }
    assert_eq!(coverage.edge_contract, 10 * 5 * 6);
    assert_eq!(coverage.full_edge_fallback, coverage.edge_contract);
    assert_eq!(coverage.full_face, 0);
}

fn check_explicit_tie(point: DVec3, triangle: [DVec3; 3], winner: usize, tied: usize) {
    let candidates = scalar_candidates(point, triangle);
    let distances = candidates
        .map(|weights| frozen_squared_distance(point, frozen_position(triangle, weights)));
    assert_eq!(
        distances[winner].to_bits(),
        distances[tied].to_bits(),
        "fixture must be an exact tie"
    );
    assert!(winner < tied);
    assert!(
        distances
            .into_iter()
            .all(|distance| distance.total_cmp(&distances[winner]) != Ordering::Less)
    );
    assert_ne!(
        candidates[winner].map(f64::to_bits),
        candidates[tied].map(f64::to_bits),
        "tie fixture must distinguish source-feature barycentrics"
    );
    assert_eq!(
        scalar_reduction(point, triangle).map(f64::to_bits),
        candidates[winner].map(f64::to_bits)
    );
    assert_eq!(
        current_edge_reduction(point, triangle).map(f64::to_bits),
        candidates[winner].map(f64::to_bits)
    );
    let mut coverage = Coverage::default();
    check_permutations(point, triangle, &mut coverage);
    assert_eq!(coverage.full_edge_fallback, 6);
}

#[test]
fn edge_reduction_equal_distance_retains_first_source_edge() {
    check_explicit_tie(DVec3::Y, [DVec3::ZERO; 3], 0, 1);
    check_explicit_tie(
        DVec3::new(0.5, 1.0, 0.0),
        [DVec3::ZERO, DVec3::X, DVec3::X * 2.0],
        0,
        2,
    );
    // When edge 0 is farther, a tie between 1 and 2 retains edge 1.
    check_explicit_tie(
        DVec3::new(-0.5, 1.0, 0.0),
        [DVec3::ZERO, DVec3::X, -DVec3::X],
        1,
        2,
    );
}

#[test]
fn edge_reduction_independent_conditioning_preserves_tiny_winning_edge() {
    let tiny_f32 = f64::from(f32::from_bits(1));
    let huge_f32 = f64::from(f32::MAX);
    let tiny = tiny_f32 * tiny_f32;
    let huge = huge_f32 * huge_f32;
    // Each extreme magnitude is a finite product of f32 values. This adversarial
    // helper-domain triangle does not claim both extrema come from one uniform
    // instance scale. It proves a shared edge scale can destroy the tiny edge's
    // squared length; the separate integration corpus uses actual similarities.
    assert!(tiny > 0.0 && huge.is_finite());
    assert_eq!((DVec3::X * tiny / huge).length_squared(), 0.0);
    assert_eq!((DVec3::X * tiny / tiny).length_squared(), 1.0);
    let cases = [
        (
            DVec3::new(tiny * 0.5, -tiny, 0.0),
            [DVec3::ZERO, DVec3::X * tiny, DVec3::Y * huge],
            [0.5, 0.5, 0.0],
        ),
        (
            DVec3::new(-tiny, tiny * 0.5, 0.0),
            [DVec3::ZERO, DVec3::X * huge, DVec3::Y * tiny],
            [0.5, 0.0, 0.5],
        ),
    ];
    let mut coverage = Coverage::default();
    for (point, triangle, expected) in cases {
        assert!(frozen_projected_face(point, triangle).is_none());
        assert_eq!(
            scalar_reduction(point, triangle).map(f64::to_bits),
            expected.map(f64::to_bits)
        );
        check_permutations(point, triangle, &mut coverage);
    }
    assert_eq!(coverage.edge_contract, 12);
    assert!(coverage.full_edge_fallback >= 2);
}

#[test]
fn edge_reduction_outside_face_and_interior_face_guard() {
    let triangle = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let mut coverage = Coverage::default();
    for point in [
        DVec3::new(-0.25, 0.25, 0.0),
        DVec3::new(0.25, -0.25, 2.0),
        DVec3::new(0.75, 0.75, -1.0),
        DVec3::new(-0.0, -1.0, 0.0),
        DVec3::new(2.0, 0.0, -0.0),
    ] {
        assert!(
            frozen_projected_face(point, triangle).is_none(),
            "expected outside projected face"
        );
        check_permutations(point, triangle, &mut coverage);
    }
    assert_eq!(coverage.full_edge_fallback, 5 * 6);
    // Interior projection is strictly closer than all edges. This is a concrete
    // guard against replacing the complete classifier with the edge helper.
    let point = DVec3::new(0.25, 0.25, 2.0);
    let face = frozen_projected_face(point, triangle).expect("interior projected face");
    let edge = scalar_reduction(point, triangle);
    assert_ne!(face.map(f64::to_bits), edge.map(f64::to_bits));
    assert!(
        frozen_squared_distance(point, frozen_position(triangle, face))
            < frozen_squared_distance(point, frozen_position(triangle, edge))
    );
    check_permutations(point, triangle, &mut coverage);
    assert_eq!(coverage.full_face, 6);
}

#[test]
fn edge_reduction_finite_f32_derived_extreme_scales_and_translations() {
    let tiny = f32::from_bits(1);
    let huge = f32::MAX;
    let source = [
        [DVec3::ZERO, DVec3::X, DVec3::Y],
        [DVec3::ZERO; 3],
        [DVec3::ZERO, DVec3::X, DVec3::X * 2.0],
        [DVec3::new(-0.0, 0.0, -0.0), DVec3::X, DVec3::Y],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(tiny),
            DVec3::Y * f64::from(tiny),
        ],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(huge),
            DVec3::Y * f64::from(huge),
        ],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(huge),
            DVec3::Y * f64::from(tiny),
        ],
    ];
    let mut coverage = Coverage::default();
    for scale in [tiny, f32::MIN_POSITIVE, 1.0, huge] {
        for reflected in [false, true] {
            // Exact axis permutation stays a valid similarity at subnormal
            // f32 scales; source x scale products remain finite in f64.
            let matrix = Mat4::from_cols(
                Vec3::Y.extend(0.0) * scale,
                Vec3::Z.extend(0.0) * scale,
                (Vec3::X * if reflected { -scale } else { scale }).extend(0.0),
                Vec3::ZERO.extend(1.0),
            );
            let (mut transform, _, _) = Affine64::validated_similarity(matrix).unwrap();
            for translation in [
                DVec3::ZERO,
                DVec3::splat(f64::from(tiny)),
                DVec3::splat(f64::from(huge)),
                DVec3::new(-f64::from(huge), 0.0, f64::from(huge)),
            ] {
                transform.translation = translation;
                for triangle_source in source {
                    let triangle = triangle_source.map(|point| transform.transform_point(point));
                    for point_source in [
                        DVec3::new(-0.25, 0.25, 2.0),
                        DVec3::new(0.75, 0.75, -1.0),
                        DVec3::new(-f64::from(huge), f64::from(tiny), 0.0),
                        DVec3::new(-0.0, 0.0, -0.0),
                    ] {
                        let point = transform.transform_point(point_source);
                        check_permutations(point, triangle, &mut coverage);
                    }
                }
            }
        }
    }
    assert_eq!(coverage.edge_contract, 4 * 2 * 4 * 7 * 4 * 6);
    assert!(
        coverage.full_edge_fallback > 1000,
        "extreme corpus must exercise actual fallback"
    );
    assert!(
        coverage.full_face > 0,
        "extreme corpus must also retain full face routing"
    );
}

fn next_bits(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn edge_reduction_deterministic_irregular_f32_inputs_and_permutations() {
    let mut state = 0x58de_0327_994f_61cb_u64;
    let mut coverage = Coverage::default();
    for index in 0..2048 {
        let mut coordinate = || {
            let word = next_bits(&mut state);
            if index % 2 == 0 {
                // Dense irregular corpus with ordinary face and edge routing.
                f64::from(((word >> 32) as i32 as f32) / 65536.0)
            } else {
                // Finite f32 exponent/sign/mantissa corpus, including subnormals.
                let bits = (word as u32 & 0x807f_ffff) | (((word >> 32) as u32 % 255) << 23);
                f64::from(f32::from_bits(bits))
            }
        };
        let mut triangle =
            std::array::from_fn(|_| DVec3::new(coordinate(), coordinate(), coordinate()));
        let point = DVec3::new(coordinate(), coordinate(), coordinate());
        if index % 7 == 0 {
            triangle[2] = triangle[1];
        }
        if index % 19 == 0 {
            triangle = [triangle[0]; 3];
        }
        check_permutations(point, triangle, &mut coverage);
    }
    assert_eq!(coverage.edge_contract, 2048 * 6);
    assert!(
        coverage.full_edge_fallback > 1000,
        "irregular corpus must exercise actual fallback"
    );
    assert!(
        coverage.full_face > 100,
        "irregular corpus must exercise face-preserving integration"
    );
}
