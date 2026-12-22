//! Rejected leaf-local segment-conditioning prototype, parent 781d0d25.
//! Compiled only for tests; never selected by a production query.
use super::*;

fn triangle_pair_distance_conditioned<const CONDITIONED: bool>(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
    conditioning: (
        &mut Option<[SegmentConditioning; 3]>,
        &mut Option<[SegmentConditioning; 3]>,
    ),
) -> PairCandidate {
    let (conditioning_a, conditioning_b) = conditioning;
    #[cfg(all(test, not(target_arch = "wasm32")))]
    kernel_profile_tests::trace_pair(triangle_a, triangle_b, a, b, guaranteed_disjoint);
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
    let mut best = pair_from_point_triangle_mode::<CONDITIONED>(
        a[0],
        [1.0, 0.0, 0.0],
        b,
        triangle_a.index,
        triangle_b.index,
        true,
        conditioning_b,
    );
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
        .skip(1)
    {
        let candidate = pair_from_point_triangle_mode::<CONDITIONED>(
            a[index],
            barycentric,
            b,
            triangle_a.index,
            triangle_b.index,
            true,
            conditioning_b,
        );
        if candidate.precedes(best) {
            best = candidate;
        }
    }
    for (index, barycentric) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        let candidate = pair_from_point_triangle_mode::<CONDITIONED>(
            b[index],
            barycentric,
            a,
            triangle_a.index,
            triangle_b.index,
            false,
            conditioning_a,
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

fn pair_from_point_triangle_mode<const CONDITIONED: bool>(
    point: DVec3,
    point_barycentric: [f64; 3],
    triangle: [DVec3; 3],
    triangle_a: u32,
    triangle_b: u32,
    point_is_a: bool,
    conditioning: &mut Option<[SegmentConditioning; 3]>,
) -> PairCandidate {
    let triangle_barycentric = if CONDITIONED {
        closest_triangle_barycentric_conditioned(point, triangle, conditioning)
    } else {
        closest_triangle_barycentric(point, triangle)
    };
    let triangle_point = barycentric_position(triangle, triangle_barycentric);
    let (local_a, local_b, barycentric_a, barycentric_b) = if point_is_a {
        (
            point,
            triangle_point,
            point_barycentric,
            triangle_barycentric,
        )
    } else {
        (
            triangle_point,
            point,
            triangle_barycentric,
            point_barycentric,
        )
    };
    PairCandidate {
        squared_distance: squared_distance(local_a, local_b),
        triangle_a,
        triangle_b,
        local_a,
        local_b,
        barycentric_a,
        barycentric_b,
    }
}

fn closest_triangle_barycentric_conditioned(
    point: DVec3,
    triangle: [DVec3; 3],
    conditioning: &mut Option<[SegmentConditioning; 3]>,
) -> [f64; 3] {
    closest_triangle_barycentric_mode::<true>(point, triangle, conditioning)
}

fn closest_triangle_barycentric_mode<const CONDITIONED: bool>(
    point: DVec3,
    triangle: [DVec3; 3],
    conditioning: &mut Option<[SegmentConditioning; 3]>,
) -> [f64; 3] {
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
                return normalize_barycentric(barycentric);
            }
        }
    }

    // Outside the projected face, or for an exactly degenerate facet, the
    // closest feature is one of its three closed segments. Fixed edge order is
    // the deterministic tie break for coincident/duplicate features.
    if CONDITIONED {
        let edges = conditioning.get_or_insert_with(|| {
            [
                SegmentConditioning::new(a, b),
                SegmentConditioning::new(b, c),
                SegmentConditioning::new(c, a),
            ]
        });
        let candidates = [
            closest_point_segment_barycentric_conditioned(point, a, edges[0], 0, 1),
            closest_point_segment_barycentric_conditioned(point, b, edges[1], 1, 2),
            closest_point_segment_barycentric_conditioned(point, c, edges[2], 2, 0),
        ];
        let mut best = candidates[0];
        let mut best_distance = squared_distance(point, barycentric_position(triangle, best));
        for candidate in candidates.into_iter().skip(1) {
            let distance = squared_distance(point, barycentric_position(triangle, candidate));
            if distance.total_cmp(&best_distance).is_lt() {
                best = candidate;
                best_distance = distance;
            }
        }
        best
    } else {
        closest_triangle_edge_barycentric(point, triangle)
    }
}

#[derive(Clone, Copy)]
struct SegmentConditioning {
    scale: f64,
    edge: DVec3,
    denominator: f64,
}

impl SegmentConditioning {
    fn new(a: DVec3, b: DVec3) -> Self {
        let edge = b - a;
        let scale = edge.abs().max_element();
        if scale > 0.0 && scale.is_finite() {
            let edge = edge / scale;
            Self {
                scale,
                edge,
                denominator: edge.length_squared(),
            }
        } else {
            Self {
                scale,
                edge,
                denominator: 0.0,
            }
        }
    }
}

fn closest_point_segment_barycentric_conditioned(
    point: DVec3,
    a: DVec3,
    conditioning: SegmentConditioning,
    index_a: usize,
    index_b: usize,
) -> [f64; 3] {
    let SegmentConditioning {
        scale,
        edge,
        denominator,
    } = conditioning;
    let parameter = if scale > 0.0 && scale.is_finite() {
        (((point - a) / scale).dot(edge) / denominator).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut barycentric = [0.0; 3];
    barycentric[index_a] = 1.0 - parameter;
    barycentric[index_b] = parameter;
    barycentric
}

#[path = "proximity_segment_conditioning_tests.rs"]
mod tests;

