//! Numerical feature/witness regressions retained after a rejected proximity screen.
use super::*;
use glam::Vec3;

fn witness_bounds<const N: usize>(points: [DVec3; N]) -> Bounds64 {
    let mut bounds = Bounds64::empty();
    for point in points {
        bounds.include(point);
    }
    // Test-only absolute enclosure allowance for rounded convex combinations.
    let magnitude = bounds.minimum.abs().max(bounds.maximum.abs());
    let error = magnitude * (64.0 * f64::EPSILON) + DVec3::splat(f64::from_bits(64));
    Bounds64 {
        minimum: bounds.minimum - error,
        maximum: bounds.maximum + error,
    }
    .outward()
}

fn assert_candidate_bits(actual: PairCandidate, expected: PairCandidate) {
    assert_eq!(actual.triangle_a, expected.triangle_a);
    assert_eq!(actual.triangle_b, expected.triangle_b);
    assert_eq!(
        actual.squared_distance.to_bits(),
        expected.squared_distance.to_bits()
    );
    assert_eq!(
        actual.local_a.to_array().map(f64::to_bits),
        expected.local_a.to_array().map(f64::to_bits)
    );
    assert_eq!(
        actual.local_b.to_array().map(f64::to_bits),
        expected.local_b.to_array().map(f64::to_bits)
    );
    assert_eq!(
        actual.barycentric_a.map(f64::to_bits),
        expected.barycentric_a.map(f64::to_bits)
    );
    assert_eq!(
        actual.barycentric_b.map(f64::to_bits),
        expected.barycentric_b.map(f64::to_bits)
    );
}

fn check_pair(a: [DVec3; 3], b: [DVec3; 3]) {
    let triangle_a = Triangle64::new(13, a[0], a[1], a[2]);
    let triangle_b = Triangle64::new(29, b[0], b[1], b[2]);
    let disjoint = triangle_a.bounds.squared_distance_lower(triangle_b.bounds) > 0.0;
    let expected = triangle_pair_distance_transformed(triangle_a, triangle_b, a, b, disjoint);
    let actual = triangle_pair_distance_transformed(triangle_a, triangle_b, a, b, false);
    assert_eq!(
        actual.squared_distance.to_bits(),
        expected.squared_distance.to_bits(),
        "a={a:?}, b={b:?}"
    );
    assert_candidate_bits(actual, expected);
}

#[test]
fn underflow_in_squared_axis_length_cannot_prune_an_equal_witness() {
    // Both the mesh edge and the instance scale fit f32. Their product is
    // an ordinary common-frame coordinate, but squaring the facet normal
    // rounds down to the smallest positive subnormal f64.
    let edge = f64::from(1.6e-41_f32) * f64::from(1.0e-40_f32);
    let a = [DVec3::ZERO, DVec3::X * edge, DVec3::Y * edge];
    let b = a.map(|v| v + DVec3::Z);
    let axis = SeparatingAxis::from_triangle(a);
    assert_eq!(axis.normal.length_squared().to_bits(), 1);
    assert!(!axis.separates(b, 1.0, 1.0));
    assert!(!separated_along(axis.normal, a, b, 1.0, 1.0));
}

fn check_generated_features(a: [DVec3; 3], b: [DVec3; 3]) {
    let contains = |bounds: Bounds64, point: DVec3| {
        assert!(point.is_finite());
        assert!(point.cmpge(bounds.minimum).all());
        assert!(point.cmple(bounds.maximum).all());
    };
    for (points, triangle) in [(a, b), (b, a)] {
        for point in points {
            let weights = closest_triangle_barycentric(point, triangle);
            assert!(
                weights
                    .into_iter()
                    .all(|w| w.is_finite() && (0.0..=1.0).contains(&w))
            );
            contains(
                witness_bounds(triangle),
                barycentric_position(triangle, weights),
            );
        }
    }
    for (a0, a1) in [(0, 1), (1, 2), (2, 0)] {
        for (b0, b1) in [(0, 1), (1, 2), (2, 0)] {
            let (first, second) = closest_segment_parameters(a[a0], a[a1], b[b0], b[b1]);
            assert!(first.is_finite() && (0.0..=1.0).contains(&first));
            assert!(second.is_finite() && (0.0..=1.0).contains(&second));
            contains(witness_bounds([a[a0], a[a1]]), a[a0].lerp(a[a1], first));
            contains(witness_bounds([b[b0], b[b1]]), b[b0].lerp(b[b1], second));
        }
    }
}

#[test]
fn accepted_extreme_similarities_preserve_disjoint_routing_and_finite_convex_witnesses() {
    let tiny = f32::from_bits(1);
    let source = [
        [DVec3::ZERO, DVec3::X, DVec3::Y],
        [DVec3::ZERO; 3],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(tiny),
            DVec3::Y * f64::from(tiny),
        ],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(f32::MAX),
            DVec3::Y * f64::from(tiny),
        ],
        [
            DVec3::splat(f64::from(f32::MAX)),
            DVec3::new(-f64::from(f32::MAX), 0.0, 0.0),
            DVec3::ZERO,
        ],
    ];
    for scale in [tiny, f32::MIN_POSITIVE, 1.0, f32::MAX] {
        for reflected in [false, true] {
            // Axis permutation is exactly orthogonal even at subnormal scales.
            let matrix = Mat4::from_cols(
                Vec3::Y.extend(0.0) * scale,
                Vec3::Z.extend(0.0) * scale,
                (Vec3::X * if reflected { -scale } else { scale }).extend(0.0),
                Vec3::splat(f32::MAX).extend(1.0),
            );
            let rotated = Mat4::from_scale_rotation_translation(
                Vec3::new(scale, scale, if reflected { -scale } else { scale }),
                glam::Quat::from_rotation_z(0.731),
                Vec3::splat(f32::MAX),
            );
            // The arbitrary rotation exercises rounded products as well. At
            // the minimum subnormal scale it is no longer a similarity in f32.
            for matrix in std::iter::once(matrix).chain((scale != tiny).then_some(rotated)) {
                let (mut transform, _, _) = Affine64::validated_similarity(matrix).unwrap();
                // minimum_instance_distance removes the shared world translation.
                transform.translation = DVec3::ZERO;
                for a in source {
                    for b in source {
                        let a = a.map(|p| transform.transform_point(p));
                        for translation in [
                            DVec3::ZERO,
                            DVec3::Z,
                            DVec3::splat(f64::from(tiny)),
                            DVec3::splat(f64::from(f32::MAX)),
                        ] {
                            let b = b.map(|p| transform.transform_point(p) + translation);
                            check_generated_features(a, b);
                            check_pair(a, b);
                            check_pair(b, a);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn independently_scaled_operands_cover_shared_segment_normalization_underflow() {
    let tiny = f32::from_bits(1);
    let source = [
        [
            DVec3::ZERO,
            DVec3::X * f64::from(tiny),
            DVec3::Y * f64::from(tiny),
        ],
        [
            DVec3::ZERO,
            DVec3::X * f64::from(f32::MAX),
            DVec3::Y * f64::from(f32::MAX),
        ],
    ];
    for scale_a in [tiny, f32::MIN_POSITIVE, 1.0, f32::MAX] {
        for scale_b in [tiny, f32::MIN_POSITIVE, 1.0, f32::MAX] {
            let (transform_a, _, _) =
                Affine64::validated_similarity(Mat4::from_scale(Vec3::splat(scale_a))).unwrap();
            let matrix_b = if scale_b == tiny {
                Mat4::from_cols(
                    Vec3::Y.extend(0.0) * scale_b,
                    Vec3::Z.extend(0.0) * scale_b,
                    (-Vec3::X * scale_b).extend(0.0),
                    Vec3::ZERO.extend(1.0),
                )
            } else {
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(scale_b),
                    glam::Quat::from_rotation_x(-0.493),
                    Vec3::ZERO,
                )
            };
            let (transform_b, _, _) = Affine64::validated_similarity(matrix_b).unwrap();
            for a in source {
                for b in source {
                    let a = a.map(|point| transform_a.transform_point(point));
                    for offset in [DVec3::Z, DVec3::splat(f64::from(f32::MAX))] {
                        let b = b.map(|point| transform_b.transform_point(point) + offset);
                        check_generated_features(a, b);
                        check_pair(a, b);
                        check_pair(b, a);
                    }
                }
            }
        }
    }
    // Prove that this fixture really reaches the underflow branch, rather than
    // merely having large magnitudes in unrelated tests.
    let small = f64::from(tiny) * f64::from(tiny);
    let large = f64::from(f32::MAX) * f64::from(f32::MAX);
    assert_eq!((small / large).powi(2), 0.0);
    assert!(small > 0.0 && large.is_finite());
}

#[test]
fn degenerate_extreme_pairs_preserve_disjoint_routing_bits() {
    let tiny = f64::from(f32::from_bits(1));
    let huge = f64::from(f32::MAX);
    let triangles = [
        [DVec3::ZERO, DVec3::X, DVec3::Y],
        [DVec3::ZERO; 3],
        [DVec3::ZERO, DVec3::X, DVec3::X * 2.0],
        [DVec3::new(-0.0, 0.0, -0.0), DVec3::X, DVec3::Y],
        [DVec3::ZERO, DVec3::X * tiny, DVec3::Y * tiny],
        [DVec3::ZERO, DVec3::X * huge, DVec3::Y * huge],
        [DVec3::ZERO, DVec3::X * 1.0e30, DVec3::Y * 1.0e-30],
    ];
    for a in triangles {
        for b in triangles {
            for translation in [
                DVec3::ZERO,
                DVec3::Z,
                DVec3::splat(tiny),
                DVec3::splat(huge),
            ] {
                check_pair(a, b.map(|point| point + translation));
                check_pair(b.map(|point| point + translation), a);
            }
        }
    }
}

#[test]
fn deterministic_f32_clouds_preserve_disjoint_routing_bits() {
    let mut state = 0x5b72_2d6c_54e2_0f3b_u64;
    let mut coordinate = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bits = (state as u32 & 0x807f_ffff) | (((state >> 32) as u32 % 254 + 1) << 23);
        f64::from(f32::from_bits(bits))
    };
    for index in 0..2_048 {
        let a = std::array::from_fn(|_| DVec3::new(coordinate(), coordinate(), coordinate()));
        let mut b = std::array::from_fn(|_| DVec3::new(coordinate(), coordinate(), coordinate()));
        if index % 7 == 0 {
            b[0] = a[0];
        }
        check_pair(a, b);
    }
}
