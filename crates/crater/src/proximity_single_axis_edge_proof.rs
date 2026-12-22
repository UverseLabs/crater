//! Native cfg(test) single-axis rounded-witness edge proof/census only.
//! No production pruning selector, timing, global observer, or cache.
use super::*;

#[derive(Default, Debug)]
pub(super) struct EdgeCensus {
    pub(super) tested: usize,
    pub(super) would_skip: usize,
    pub(super) initial_would_skip: usize,
    pub(super) upper_updates: usize,
}

#[derive(Clone, Copy)]
struct Slab {
    minimum: f64,
    maximum: f64,
}

// Covers the complete finite-f32 source × finite-f32 accepted matrix domain:
// each common-frame coordinate is at most 3*MAX_f32^2 + 2*MAX_f32, < 2^260.
// Refuse arbitrary internal f64 values outside this proved domain.
const MAX_COORDINATE: f64 = f64::from_bits((1023_u64 + 260) << 52);

fn eligible(points: &[DVec3]) -> bool {
    points
        .iter()
        .all(|p| p.is_finite() && p.abs().max_element() <= MAX_COORDINATE)
}

fn rounded_lerp_slab(p: f64, q: f64) -> Slab {
    let magnitude = p.abs().max(q.abs());
    // Explicit rounding enclosure of ORIGINAL glam lerp p*(1-t)+q*t,
    // not merely the exact hull. Review derivation in companion document.
    let error = (magnitude * (64.0 * f64::EPSILON) + f64::from_bits(64)).next_up();
    Slab {
        minimum: (p.min(q) - error).next_down(),
        maximum: (p.max(q) + error).next_up(),
    }
}

fn gap(a: Slab, b: Slab) -> f64 {
    if a.maximum < b.minimum {
        positive_difference_lower(b.minimum, a.maximum)
    } else if b.maximum < a.minimum {
        positive_difference_lower(a.minimum, b.maximum)
    } else {
        0.0
    }
}

fn squared_lower(a: Slab, b: Slab) -> f64 {
    let delta = gap(a, b);
    nonnegative_next_down(delta * delta)
}

fn choose_axis(a: [DVec3; 3], b: [DVec3; 3]) -> usize {
    let a = Bounds64::from_points(a);
    let b = Bounds64::from_points(b);
    let mut best = (0, 0.0);
    for axis in 0..3 {
        let value = gap(
            Slab {
                minimum: a.minimum[axis],
                maximum: a.maximum[axis],
            },
            Slab {
                minimum: b.minimum[axis],
                maximum: b.maximum[axis],
            },
        );
        // Fixed axis-order tie break. This does not alter feature order.
        if value > best.1 {
            best = (axis, value);
        }
    }
    best.0
}

fn candidate_bits(a: PairCandidate, b: PairCandidate) {
    assert_eq!((a.triangle_a, a.triangle_b), (b.triangle_a, b.triangle_b));
    assert_eq!(a.squared_distance.to_bits(), b.squared_distance.to_bits());
    assert_eq!(
        a.local_a.to_array().map(f64::to_bits),
        b.local_a.to_array().map(f64::to_bits)
    );
    assert_eq!(
        a.local_b.to_array().map(f64::to_bits),
        b.local_b.to_array().map(f64::to_bits)
    );
    assert_eq!(
        a.barycentric_a.map(f64::to_bits),
        b.barycentric_a.map(f64::to_bits)
    );
    assert_eq!(
        a.barycentric_b.map(f64::to_bits),
        b.barycentric_b.map(f64::to_bits)
    );
}

/// Standalone source-op opportunity census. Every original edge is STILL
/// computed to audit the proposed skip; not an optimized executed kernel.
/// Only a proved-disjoint pair is admitted, so intersection precedence remains
/// in the untouched original caller. Seed/non-disjoint kernels are not covered.
pub(super) fn audit_edge_tail(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
) -> Option<EdgeCensus> {
    audit_edge_tail_mode::<false>(triangle_a, triangle_b, a, b, guaranteed_disjoint)
}

pub(super) fn audit_edge_tail_witness_axis(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
) -> Option<EdgeCensus> {
    audit_edge_tail_mode::<true>(triangle_a, triangle_b, a, b, guaranteed_disjoint)
}

fn audit_edge_tail_mode<const WITNESS_AXIS: bool>(
    triangle_a: Triangle64,
    triangle_b: Triangle64,
    a: [DVec3; 3],
    b: [DVec3; 3],
    guaranteed_disjoint: bool,
) -> Option<EdgeCensus> {
    if !guaranteed_disjoint || !eligible(&a) || !eligible(&b) {
        return None;
    }
    let expected = triangle_pair_distance_transformed(triangle_a, triangle_b, a, b, true);
    let edges = [(0, 1), (1, 2), (2, 0)];
    // Original six point candidates in original order; no point pruning.
    let bases = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut best =
        pair_from_point_triangle(a[0], bases[0], b, triangle_a.index, triangle_b.index, true);
    for i in 1..3 {
        let next =
            pair_from_point_triangle(a[i], bases[i], b, triangle_a.index, triangle_b.index, true);
        if next.precedes(best) {
            best = next;
        }
    }
    for i in 0..3 {
        let next =
            pair_from_point_triangle(b[i], bases[i], a, triangle_a.index, triangle_b.index, false);
        if next.precedes(best) {
            best = next;
        }
    }
    // Any fixed axis gives a valid scalar certificate. Reuse the post-vertex
    // winner separation instead of rebuilding two whole triangle bounds.
    let axis = if WITNESS_AXIS {
        let delta = (best.local_a - best.local_b).abs();
        if !best.squared_distance.is_finite() || !delta.is_finite() {
            return None;
        }
        if delta.y > delta.x && delta.y >= delta.z {
            1
        } else if delta.z > delta.x && delta.z > delta.y {
            2
        } else {
            0
        }
    } else {
        choose_axis(a, b)
    };
    let bounds_a = edges.map(|(i, j)| rounded_lerp_slab(a[i][axis], a[j][axis]));
    let bounds_b = edges.map(|(i, j)| rounded_lerp_slab(b[i][axis], b[j][axis]));
    let mut census = EdgeCensus::default();
    let mut upper = squared_distance_upper(best.local_a, best.local_b);
    let initial_upper = upper;
    for (edge_a, &(a0, a1)) in edges.iter().enumerate() {
        for (edge_b, &(b0, b1)) in edges.iter().enumerate() {
            let lower = squared_lower(bounds_a[edge_a], bounds_b[edge_b]);
            let proposed_skip = lower > upper; // Equality ALWAYS retained.
            let (s, t) = closest_segment_parameters(a[a0], a[a1], b[b0], b[b1]);
            assert!(s.is_finite() && (0.0..=1.0).contains(&s));
            assert!(t.is_finite() && (0.0..=1.0).contains(&t));
            let local_a = a[a0].lerp(a[a1], s);
            let local_b = b[b0].lerp(b[b1], t);
            assert!(
                local_a[axis] >= bounds_a[edge_a].minimum
                    && local_a[axis] <= bounds_a[edge_a].maximum
            );
            assert!(
                local_b[axis] >= bounds_b[edge_b].minimum
                    && local_b[axis] <= bounds_b[edge_b].maximum
            );
            let mut barycentric_a = [0.0; 3];
            barycentric_a[a0] = 1.0 - s;
            barycentric_a[a1] = s;
            let mut barycentric_b = [0.0; 3];
            barycentric_b[b0] = 1.0 - t;
            barycentric_b[b1] = t;
            let next = PairCandidate {
                squared_distance: squared_distance(local_a, local_b),
                triangle_a: triangle_a.index,
                triangle_b: triangle_b.index,
                local_a,
                local_b,
                barycentric_a,
                barycentric_b,
            };
            // Audit the numeric lower bound, not only real geometry.
            assert!(next.squared_distance.is_finite() && lower <= next.squared_distance);
            census.tested += 1;
            census.initial_would_skip += usize::from(lower > initial_upper);
            if proposed_skip {
                assert!(!next.precedes(best));
                census.would_skip += 1;
            } else if next.precedes(best) {
                best = next;
                census.upper_updates += 1;
                upper = squared_distance_upper(best.local_a, best.local_b);
            }
        }
    }
    candidate_bits(expected, best);
    Some(census)
}

#[test]
fn original_lerp_enclosure_at_signed_zero_extremes_and_cancellation() {
    let small = f64::from(f32::from_bits(1));
    let big = MAX_COORDINATE;
    for (p, q) in [
        (0.0, -0.0),
        (small, -small),
        (1.0, 1.0_f64.next_up()),
        (big, -big),
        (big, big.next_down()),
        (-big, -big.next_up()),
    ] {
        let slab = rounded_lerp_slab(p, q);
        for t in [
            0.0,
            f64::from_bits(1),
            0.25,
            0.5_f64.next_down(),
            0.5,
            0.5_f64.next_up(),
            0.75,
            1.0_f64.next_down(),
            1.0,
        ] {
            let rounded = DVec3::splat(p).lerp(DVec3::splat(q), t).x;
            assert!(rounded >= slab.minimum && rounded <= slab.maximum);
        }
    }
}

#[test]
fn edge_certificate_preserves_full_pair_bits_for_finite_f32_clouds() {
    let mut state = 0x836a_71d9_u32;
    let mut total = EdgeCensus::default();
    for _ in 0..256 {
        let mut points = [DVec3::ZERO; 6];
        for p in &mut points {
            let mut coordinates = [0.0_f32; 3];
            for coordinate in &mut coordinates {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *coordinate = ((state % 1001) as f32 - 500.0) / 31.0;
            }
            *p = point64(coordinates);
        }
        let a = [points[0], points[1], points[2]];
        let b = [points[3], points[4], points[5]].map(|p| p + DVec3::X * 64.0);
        let source_a = Triangle64::new(0, a[0], a[1], a[2]);
        let source_b = Triangle64::new(1, b[0], b[1], b[2]);
        let census = audit_edge_tail(source_a, source_b, a, b, true).unwrap();
        assert_eq!(census.tested, 9);
        total.tested += census.tested;
        total.would_skip += census.would_skip;
    }
    assert!(
        total.would_skip > 0,
        "requires a real strict certificate, not vacuous parity"
    );
}

#[test]
fn equality_overlap_and_out_of_domain_refusal_are_not_pruned_as_real_geometry() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let b = a.map(|p| p + DVec3::Z);
    let source_a = Triangle64::new(0, a[0], a[1], a[2]);
    let source_b = Triangle64::new(1, b[0], b[1], b[2]);
    assert_eq!(
        audit_edge_tail(source_a, source_b, a, b, true)
            .unwrap()
            .would_skip,
        0
    );
    assert!(audit_edge_tail(source_a, source_b, a, b, false).is_none());
    assert!(!eligible(&[DVec3::splat(f64::MAX)]));
    let same = rounded_lerp_slab(0.0, 1.0);
    assert_eq!(squared_lower(same, same), 0.0);
}

#[test]
fn rounded_original_edges_cover_underflow_extremes_and_corner_permutations() {
    let eta = f64::from_bits(1);
    let tiny = f64::from(f32::from_bits(1)).powi(2);
    let huge = f64::from(f32::MAX).powi(2);
    let patterns = [
        [DVec3::ZERO; 3],
        [DVec3::new(-0.0, 0.0, -0.0), DVec3::X * eta, DVec3::Y * eta],
        [DVec3::ZERO, DVec3::X * tiny, DVec3::Y * tiny],
        [DVec3::ZERO, DVec3::X * huge, DVec3::Y * tiny],
        [
            DVec3::new(-huge, tiny, 0.0),
            DVec3::new(huge, -tiny, 0.0),
            DVec3::new(0.0, 0.0, huge),
        ],
        [
            DVec3::ZERO,
            DVec3::X * MAX_COORDINATE,
            DVec3::Y * MAX_COORDINATE,
        ],
    ];
    for a in patterns {
        for b in patterns {
            let b = b.map(|p| p + DVec3::Z * tiny);
            for permutation in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let b = permutation.map(|i| b[i]);
                let ta = Triangle64::new(0, a[0], a[1], a[2]);
                let tb = Triangle64::new(u32::MAX, b[0], b[1], b[2]);
                // Only use the unchanged AABB proof to admit this disjoint route.
                let disjoint = ta.bounds.squared_distance_lower(tb.bounds) > 0.0;
                for (a, b, ta, tb) in [(a, b, ta, tb), (b, a, tb, ta)] {
                    if let Some(census) = audit_edge_tail(ta, tb, a, b, disjoint) {
                        assert_eq!(census.tested, 9);
                    } else {
                        assert!(!disjoint || !eligible(&a) || !eligible(&b));
                    }
                }
            }
        }
    }
    let outside = DVec3::splat(MAX_COORDINATE.next_up());
    assert!(!eligible(&[outside]));
    assert!(!eligible(&[DVec3::splat(f64::NAN)]));
}

#[test]
fn witness_axis_audits_signed_zero_degenerate_and_independent_scales() {
    let small = f64::from(f32::from_bits(1)).powi(2);
    let big = f64::from(f32::MAX).powi(2);
    let shapes = [
        [DVec3::ZERO; 3],
        [DVec3::new(-0.0, 0.0, -0.0), DVec3::X, DVec3::Y],
        [DVec3::ZERO, DVec3::X * small, DVec3::Y * small],
        [DVec3::ZERO, DVec3::X * big, DVec3::Y * small],
        [DVec3::ZERO, DVec3::X * 2.0, DVec3::X],
    ];
    let mut admitted = 0;
    for a in shapes {
        for b in shapes {
            let b = b.map(|point| point + DVec3::Z);
            for (a, b) in [(a, b), (b, a)] {
                let ta = Triangle64::new(13, a[0], a[1], a[2]);
                let tb = Triangle64::new(29, b[0], b[1], b[2]);
                let disjoint = ta.bounds.squared_distance_lower(tb.bounds) > 0.0;
                let original = triangle_pair_distance_transformed(ta, tb, a, b, disjoint);
                let result = audit_edge_tail_witness_axis(ta, tb, a, b, disjoint);
                if disjoint
                    && original.squared_distance.is_finite()
                    && original.local_a.is_finite()
                    && original.local_b.is_finite()
                {
                    assert_eq!(
                        result.expect("finite admitted post-vertex witness").tested,
                        9
                    );
                    admitted += 1;
                }
            }
        }
    }
    assert!(admitted > 0);
}
