//! Independent scalar arithmetic frozen from proximity.rs at 781d0d25.
//! No conditioned production helper is used by the oracle.
use super::*;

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

fn frozen_triangle(point: DVec3, triangle: [DVec3; 3]) -> [f64; 3] {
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
                frozen_dominant_axis(DVec3::ZERO, normalized_b, normalized_c, projected)
                && barycentric.into_iter().all(|weight| weight >= 0.0)
            {
                return frozen_normalize(barycentric);
            }
        }
    }
    frozen_edges(point, triangle)
}

fn frozen_edges(point: DVec3, triangle: [DVec3; 3]) -> [f64; 3] {
    let [a, b, c] = triangle;
    let candidates = [
        frozen_segment(point, a, b, 0, 1),
        frozen_segment(point, b, c, 1, 2),
        frozen_segment(point, c, a, 2, 0),
    ];
    let mut best = candidates[0];
    let mut best_distance = frozen_distance(point, frozen_position(triangle, best));
    for candidate in candidates.into_iter().skip(1) {
        let distance = frozen_distance(point, frozen_position(triangle, candidate));
        if distance.total_cmp(&best_distance).is_lt() {
            best = candidate;
            best_distance = distance;
        }
    }
    best
}

fn frozen_dominant_axis(a: DVec3, b: DVec3, c: DVec3, point: DVec3) -> Option<[f64; 3]> {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let normal = ab.cross(ac).abs();
    let axis = if normal.y > normal.x && normal.y >= normal.z {
        1
    } else if normal.z > normal.x && normal.z > normal.y {
        2
    } else {
        0
    };
    let project = |value: DVec3| match axis {
        0 => [value.y, value.z],
        1 => [value.x, value.z],
        _ => [value.x, value.y],
    };
    let ab = project(ab);
    let ac = project(ac);
    let ap = project(ap);
    let cross = |left: [f64; 2], right: [f64; 2]| left[0] * right[1] - left[1] * right[0];
    let denominator = cross(ab, ac);
    if denominator == 0.0 || !denominator.is_finite() {
        return None;
    }
    let second = cross(ap, ac) / denominator;
    let third = cross(ab, ap) / denominator;
    Some([1.0 - second - third, second, third])
}

fn frozen_normalize(mut barycentric: [f64; 3]) -> [f64; 3] {
    for value in &mut barycentric {
        if *value < 0.0 && *value > -64.0 * f64::EPSILON {
            *value = 0.0;
        }
        if *value > 1.0 && *value < 1.0 + 64.0 * f64::EPSILON {
            *value = 1.0;
        }
    }
    let sum = barycentric.iter().sum::<f64>();
    if sum != 0.0 && sum.is_finite() {
        barycentric.map(|value| value / sum)
    } else {
        [1.0, 0.0, 0.0]
    }
}

fn frozen_position(triangle: [DVec3; 3], barycentric: [f64; 3]) -> DVec3 {
    triangle[0] * barycentric[0] + triangle[1] * barycentric[1] + triangle[2] * barycentric[2]
}

fn frozen_distance(a: DVec3, b: DVec3) -> f64 {
    (a - b).length_squared().max(0.0)
}

fn bits(values: [f64; 3]) -> [u64; 3] {
    values.map(f64::to_bits)
}

fn conditioning_bits(cache: &Option<[SegmentConditioning; 3]>) -> Option<[[u64; 5]; 3]> {
    cache.as_ref().map(|edges| {
        std::array::from_fn(|index| {
            let edge = &edges[index];
            [
                edge.scale.to_bits(),
                edge.edge.x.to_bits(),
                edge.edge.y.to_bits(),
                edge.edge.z.to_bits(),
                edge.denominator.to_bits(),
            ]
        })
    })
}

fn check_segment(point: DVec3, a: DVec3, b: DVec3) {
    for (index_a, index_b) in [(0, 1), (1, 2), (2, 0)] {
        let conditioning = SegmentConditioning::new(a, b);
        let edge = b - a;
        let scale = edge.abs().max_element();
        assert_eq!(conditioning.scale.to_bits(), scale.to_bits());
        if scale > 0.0 && scale.is_finite() {
            let normalized = edge / scale;
            assert_eq!(
                bits(conditioning.edge.to_array()),
                bits(normalized.to_array())
            );
            assert_eq!(
                conditioning.denominator.to_bits(),
                normalized.length_squared().to_bits()
            );
        }
        assert_eq!(
            bits(closest_point_segment_barycentric_conditioned(
                point,
                a,
                conditioning,
                index_a,
                index_b,
            )),
            bits(frozen_segment(point, a, b, index_a, index_b)),
            "point={point:?}, a={a:?}, b={b:?}, indices=({index_a},{index_b})"
        );
    }
}

fn check_triangle(triangle: [DVec3; 3], points: &[DVec3]) {
    for permutation in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let triangle = permutation.map(|index| triangle[index]);
        let mut cache = None;
        // Repeated and reversed point orders exercise cold and resident records.
        for point in points.iter().chain(points.iter().rev()).copied() {
            let before = conditioning_bits(&cache);
            let expected = frozen_triangle(point, triangle);
            let actual = closest_triangle_barycentric_conditioned(point, triangle, &mut cache);
            assert_eq!(
                bits(actual),
                bits(expected),
                "triangle={triangle:?}, point={point:?}"
            );
            assert_eq!(
                bits(frozen_position(triangle, actual).to_array()),
                bits(frozen_position(triangle, expected).to_array())
            );
            assert_eq!(
                frozen_distance(point, frozen_position(triangle, actual)).to_bits(),
                frozen_distance(point, frozen_position(triangle, expected)).to_bits()
            );
            if before.is_some() {
                assert_eq!(
                    conditioning_bits(&cache),
                    before,
                    "resident conditioning changed"
                );
            }
        }
    }
}

#[test]
fn conditioned_segments_preserve_signed_zero_degenerate_and_extreme_bits() {
    let tiny = f64::from_bits(1);
    let cases = [
        (DVec3::new(-0.0, 0.0, -0.0), DVec3::ZERO, DVec3::X),
        (DVec3::new(-tiny, 0.0, 0.0), DVec3::ZERO, DVec3::ONE),
        (DVec3::ONE, DVec3::new(-0.0, 0.0, -0.0), DVec3::ZERO),
        (DVec3::ZERO, DVec3::splat(-f64::MAX), DVec3::splat(f64::MAX)),
        (DVec3::splat(f64::MAX), DVec3::splat(-f64::MAX), DVec3::ZERO),
    ];
    for (point, a, b) in cases {
        check_segment(point, a, b);
        check_segment(point, b, a);
    }
    for scale in [
        f64::from(f32::from_bits(1)),
        f64::from(f32::MIN_POSITIVE),
        1.0,
        f64::from(f32::MAX),
    ] {
        let a = DVec3::new(-scale, 0.0, -0.0);
        let b = DVec3::new(scale, scale, -scale);
        for point in [a, b, DVec3::ZERO, DVec3::splat(-scale), DVec3::splat(scale)] {
            check_segment(point, a, b);
            check_segment(point, b, a);
        }
    }
}

#[test]
fn conditioned_triangle_cache_is_lazy_and_stable() {
    let triangle = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let mut cache = None;
    for z in [0.0, -0.0, 1.0, -1.0, f64::from(f32::MAX)] {
        let point = DVec3::new(0.25, 0.25, z);
        assert_eq!(
            bits(closest_triangle_barycentric_conditioned(
                point, triangle, &mut cache
            )),
            bits(frozen_triangle(point, triangle))
        );
        assert!(
            cache.is_none(),
            "interior projected face initialized edge conditioning"
        );
    }
    let outside = DVec3::new(2.0, 2.0, 0.0);
    assert_eq!(
        bits(closest_triangle_barycentric_conditioned(
            outside, triangle, &mut cache
        )),
        bits(frozen_triangle(outside, triangle))
    );
    assert!(
        cache.is_some(),
        "edge fallback did not initialize conditioning"
    );
    let resident = conditioning_bits(&cache);
    for point in [
        DVec3::new(0.25, 0.25, 3.0),
        outside,
        DVec3::new(-2.0, -2.0, 0.0),
    ] {
        assert_eq!(
            bits(closest_triangle_barycentric_conditioned(
                point, triangle, &mut cache
            )),
            bits(frozen_triangle(point, triangle))
        );
        assert_eq!(conditioning_bits(&cache), resident);
    }
}

#[test]
fn conditioned_triangles_preserve_permutations_ties_and_scale_extremes() {
    for scale in [
        f64::from(f32::from_bits(1)),
        f64::from(f32::MIN_POSITIVE),
        1.0,
        f64::from(f32::MAX),
    ] {
        let origin = DVec3::new(-0.0, 0.0, -0.0);
        let x = DVec3::new(scale, 0.0, 0.0);
        let y = DVec3::new(0.0, scale, 0.0);
        let thin = DVec3::new(scale, f64::from(f32::from_bits(1)), 0.0);
        let points = [
            origin,
            x,
            y,
            DVec3::splat(scale),
            DVec3::splat(-scale),
            DVec3::new(scale * 0.25, scale * 0.25, scale),
        ];
        for triangle in [
            [origin, x, y],
            [origin, x, thin],
            [origin, x, x],
            [origin, origin, origin],
            [x, -x, origin],
        ] {
            check_triangle(triangle, &points);
        }
    }
}

fn random_finite_f32(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    let mut raw = *state as u32;
    if raw & 0x7f80_0000 == 0x7f80_0000 {
        raw ^= 0x0080_0000;
    }
    f64::from(f32::from_bits(raw))
}

#[test]
fn conditioned_random_finite_coordinates_match_independent_scalar() {
    let mut state = 0x49cb_1a26_8750_e3fd_u64;
    for _ in 0..256 {
        let mut vector = || {
            DVec3::new(
                random_finite_f32(&mut state),
                random_finite_f32(&mut state),
                random_finite_f32(&mut state),
            )
        };
        let triangle = [vector(), vector(), vector()];
        let points = [
            vector(),
            vector(),
            vector(),
            triangle[0],
            triangle[1],
            triangle[2],
        ];
        for point in points {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                check_segment(point, triangle[a], triangle[b]);
            }
        }
        check_triangle(triangle, &points);
    }
}

#[test]
fn conditioned_complete_pair_bits_match_scalar_with_leaf_scoped_residency() {
    fn pair_bits(pair: PairCandidate) -> [u64; 15] {
        let a = pair.local_a.to_array();
        let b = pair.local_b.to_array();
        [
            pair.squared_distance.to_bits(),
            u64::from(pair.triangle_a),
            u64::from(pair.triangle_b),
            a[0].to_bits(),
            a[1].to_bits(),
            a[2].to_bits(),
            b[0].to_bits(),
            b[1].to_bits(),
            b[2].to_bits(),
            pair.barycentric_a[0].to_bits(),
            pair.barycentric_a[1].to_bits(),
            pair.barycentric_a[2].to_bits(),
            pair.barycentric_b[0].to_bits(),
            pair.barycentric_b[1].to_bits(),
            pair.barycentric_b[2].to_bits(),
        ]
    }

    let signed_zero = DVec3::new(-0.0, 0.0, -0.0);
    let mut triangles = vec![[signed_zero; 3], [signed_zero, DVec3::ZERO, DVec3::X]];
    for scale in [
        f64::from(f32::from_bits(1)),
        f64::from(f32::MIN_POSITIVE),
        1.0,
        f64::from(f32::MAX),
    ] {
        let x = DVec3::new(scale, 0.0, -0.0);
        let y = DVec3::new(0.0, scale, 0.0);
        triangles.push([signed_zero, x, y]);
        triangles.push([x, -x, signed_zero]);
        triangles.push([DVec3::splat(scale), x, y]);
    }
    let mut state = 0x6bf0_c947_13a8_2e5d_u64;
    for _ in 0..16 {
        let triangle = std::array::from_fn(|_| {
            DVec3::new(
                random_finite_f32(&mut state),
                random_finite_f32(&mut state),
                random_finite_f32(&mut state),
            )
        });
        triangles.push(triangle);
    }

    for guaranteed_disjoint in [false, true] {
        for reverse in [false, true] {
            // Exactly the leaf lifetime: each B slot owns a fixed triangle and
            // survives across A rows. A conditioning resets whenever A changes.
            let mut b_caches = vec![None; triangles.len()];
            for (index_a, a) in triangles.iter().copied().enumerate() {
                let ta = Triangle64::new(index_a as u32, a[0], a[1], a[2]);
                let mut ca = None;
                // The second pass revisits B slots with already-resident records.
                for _ in 0..2 {
                    for (index_b, (b, cb)) in triangles
                        .iter()
                        .copied()
                        .zip(b_caches.iter_mut())
                        .enumerate()
                    {
                        let tb =
                            Triangle64::new((index_b + triangles.len()) as u32, b[0], b[1], b[2]);
                        let expected = if reverse {
                            triangle_pair_distance_transformed(tb, ta, b, a, guaranteed_disjoint)
                        } else {
                            triangle_pair_distance_transformed(ta, tb, a, b, guaranteed_disjoint)
                        };
                        // On operand reversal the caches follow their geometry,
                        // not their original A/B names.
                        let actual = if reverse {
                            triangle_pair_distance_conditioned::<true>(
                                tb,
                                ta,
                                b,
                                a,
                                guaranteed_disjoint,
                                (cb, &mut ca),
                            )
                        } else {
                            triangle_pair_distance_conditioned::<true>(
                                ta,
                                tb,
                                a,
                                b,
                                guaranteed_disjoint,
                                (&mut ca, cb),
                            )
                        };
                        assert_eq!(
                            pair_bits(actual),
                            pair_bits(expected),
                            "A={index_a}, B={index_b}, reverse={reverse}, disjoint={guaranteed_disjoint}"
                        );
                    }
                }
            }
        }
    }
}
