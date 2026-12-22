//! Test-only original pair kernel for exact relative-endpoint reuse checks.
//! Captured from source-clean 95aafd2c before the candidate runtime edit.
use super::*;

fn candidate_pair(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
) -> PairCandidate {
    let edges = [(0, 1), (1, 2), (2, 0)];
    let mut intersection: Option<PairCandidate> = None;
    if !guaranteed_disjoint {
        for &(first, second) in &edges {
            if let Some((parameter, barycentric_b)) =
                segment_triangle_intersection(a[first], a[second], b)
            {
                let mut barycentric_a = [0.0; 3];
                barycentric_a[first] = 1.0 - parameter;
                barycentric_a[second] = parameter;
                let position = a[first].lerp(a[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
            if let Some((parameter, barycentric_a)) =
                segment_triangle_intersection(b[first], b[second], a)
            {
                let mut barycentric_b = [0.0; 3];
                barycentric_b[first] = 1.0 - parameter;
                barycentric_b[second] = parameter;
                let position = b[first].lerp(b[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
        }
        if let Some(intersection) = intersection {
            return intersection;
        }
    }
    let mut best = pair_from_point_triangle(
        a[0],
        [1.0, 0.0, 0.0],
        b,
        triangle_a.index,
        triangle_b.index,
        true,
    );
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
        .skip(1)
    {
        let candidate = pair_from_point_triangle(
            a[index],
            barycentric,
            b,
            triangle_a.index,
            triangle_b.index,
            true,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        let candidate = pair_from_point_triangle(
            b[index],
            barycentric,
            a,
            triangle_a.index,
            triangle_b.index,
            false,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for &(a0, a1) in &edges {
        let first_delta = a[a1] - a[a0];
        let relative_b = b.map(|point| point - a[a0]);
        for &(b0, b1) in &edges {
            let scale = first_delta
                .abs()
                .max(relative_b[b0].abs())
                .max(relative_b[b1].abs())
                .max_element();
            let (parameter_a, parameter_b) = if scale > 0.0 && scale.is_finite() {
                closest_segment_parameters_raw(
                    DVec3::ZERO,
                    first_delta / scale,
                    relative_b[b0] / scale,
                    relative_b[b1] / scale,
                )
            } else {
                closest_segment_parameters(a[a0], a[a1], b[b0], b[b1])
            };
            let local_a = a[a0].lerp(a[a1], parameter_a);
            let local_b = b[b0].lerp(b[b1], parameter_b);
            let mut barycentric_a = [0.0; 3];
            barycentric_a[a0] = 1.0 - parameter_a;
            barycentric_a[a1] = parameter_a;
            let mut barycentric_b = [0.0; 3];
            barycentric_b[b0] = 1.0 - parameter_b;
            barycentric_b[b1] = parameter_b;
            let candidate = PairCandidate {
                squared_distance: squared_distance(local_a, local_b),
                triangle_a: triangle_a.index,
                triangle_b: triangle_b.index,
                local_a,
                local_b,
                barycentric_a,
                barycentric_b,
            };
            if candidate.precedes(best) {
                best = candidate;
            }
        }
    }
    best
}

pub(super) fn reference_pair(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
) -> PairCandidate {
    let edges = [(0, 1), (1, 2), (2, 0)];
    let mut intersection: Option<PairCandidate> = None;
    if !guaranteed_disjoint {
        for &(first, second) in &edges {
            if let Some((parameter, barycentric_b)) =
                segment_triangle_intersection(a[first], a[second], b)
            {
                let mut barycentric_a = [0.0; 3];
                barycentric_a[first] = 1.0 - parameter;
                barycentric_a[second] = parameter;
                let position = a[first].lerp(a[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
            if let Some((parameter, barycentric_a)) =
                segment_triangle_intersection(b[first], b[second], a)
            {
                let mut barycentric_b = [0.0; 3];
                barycentric_b[first] = 1.0 - parameter;
                barycentric_b[second] = parameter;
                let position = b[first].lerp(b[second], parameter);
                let candidate = PairCandidate {
                    squared_distance: 0.0,
                    triangle_a: triangle_a.index,
                    triangle_b: triangle_b.index,
                    local_a: position,
                    local_b: position,
                    barycentric_a,
                    barycentric_b,
                };
                if intersection.is_none_or(|best| candidate.precedes(best)) {
                    intersection = Some(candidate);
                }
            }
        }
        if let Some(intersection) = intersection {
            return intersection;
        }
    }
    let mut best = pair_from_point_triangle(
        a[0],
        [1.0, 0.0, 0.0],
        b,
        triangle_a.index,
        triangle_b.index,
        true,
    );
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
        .skip(1)
    {
        let candidate = pair_from_point_triangle(
            a[index],
            barycentric,
            b,
            triangle_a.index,
            triangle_b.index,
            true,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        let candidate = pair_from_point_triangle(
            b[index],
            barycentric,
            a,
            triangle_a.index,
            triangle_b.index,
            false,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for &(a0, a1) in &edges {
        for &(b0, b1) in &edges {
            let (parameter_a, parameter_b) = closest_segment_parameters(a[a0], a[a1], b[b0], b[b1]);
            let local_a = a[a0].lerp(a[a1], parameter_a);
            let local_b = b[b0].lerp(b[b1], parameter_b);
            let mut barycentric_a = [0.0; 3];
            barycentric_a[a0] = 1.0 - parameter_a;
            barycentric_a[a1] = parameter_a;
            let mut barycentric_b = [0.0; 3];
            barycentric_b[b0] = 1.0 - parameter_b;
            barycentric_b[b1] = parameter_b;
            let candidate = PairCandidate {
                squared_distance: squared_distance(local_a, local_b),
                triangle_a: triangle_a.index,
                triangle_b: triangle_b.index,
                local_a,
                local_b,
                barycentric_a,
                barycentric_b,
            };
            if candidate.precedes(best) {
                best = candidate;
            }
        }
    }
    best
}

pub(super) fn reference_transformed_pair(
    a: Triangle64,
    b: Triangle64,
    from_a: Affine64,
    from_b: Affine64,
    disjoint: bool,
) -> PairCandidate {
    reference_pair(a, b, a.transformed(from_a), b.transformed(from_b), disjoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(pair: PairCandidate) -> [u64; 15] {
        [
            u64::from(pair.triangle_a),
            u64::from(pair.triangle_b),
            pair.squared_distance.to_bits(),
            pair.local_a.x.to_bits(),
            pair.local_a.y.to_bits(),
            pair.local_a.z.to_bits(),
            pair.local_b.x.to_bits(),
            pair.local_b.y.to_bits(),
            pair.local_b.z.to_bits(),
            pair.barycentric_a[0].to_bits(),
            pair.barycentric_a[1].to_bits(),
            pair.barycentric_a[2].to_bits(),
            pair.barycentric_b[0].to_bits(),
            pair.barycentric_b[1].to_bits(),
            pair.barycentric_b[2].to_bits(),
        ]
    }

    fn compare(a: [DVec3; 3], b: [DVec3; 3]) {
        for (a, b) in [(a, b), (b, a)] {
            let ta = Triangle64::new(17, a[0], a[1], a[2]);
            let tb = Triangle64::new(3, b[0], b[1], b[2]);
            for disjoint in [false, true] {
                assert_eq!(
                    bits(candidate_pair(ta, tb, a, b, disjoint)),
                    bits(reference_pair(ta, tb, a, b, disjoint))
                );
                assert_eq!(
                    bits(triangle_pair_distance_transformed(ta, tb, a, b, disjoint)),
                    bits(reference_pair(ta, tb, a, b, disjoint))
                );
            }
        }
    }

    #[test]
    fn complete_pair_bits_preserve_extremes_degeneracy_and_ties() {
        let base = [DVec3::ZERO, DVec3::X, DVec3::Y];
        for scale in [
            f64::from(f32::from_bits(1)),
            1.0e-20,
            1.,
            1.0e20,
            f64::from(f32::MAX),
        ] {
            let a = base.map(|p| p * scale);
            for b in [
                a,
                a.map(|p| p + DVec3::Z * scale),
                [DVec3::ZERO; 3],
                [DVec3::ZERO, DVec3::X * scale, DVec3::X * (scale * 2.)],
                [DVec3::new(-0., 0., -0.); 3],
            ] {
                compare(a, b);
                compare([a[2], a[0], a[1]], [b[1], b[0], b[2]]);
            }
        }
    }

    #[test]
    fn complete_pair_bits_preserve_random_finite_f32_inputs() {
        let mut state = 0x6587_cfea_1463_2349_u64;
        for _ in 0..2048 {
            let mut point = || {
                DVec3::from_array(std::array::from_fn(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    f64::from(f32::from_bits((state >> 32) as u32 & 0xfeff_ffff))
                }))
            };
            let a = std::array::from_fn(|_| point());
            let b = std::array::from_fn(|_| point());
            compare(a, b);
        }
    }
}
