//! Independent arithmetic tests use the SAME candidate core as the runtime draft.
use super::*;
pub(super) use crate::query::four_stream_finite_slabs::finite_slab_batch;
use crate::query::four_stream_finite_slabs::{original_max, original_min};
use glam::Vec4;

// INDEPENDENT frozen original finite arithmetic copied from 4e98a807/52b7f924.
// Never call finite_slab_batch/original_min/original_max from this reference.
fn copied_original_finite(t: RayTraversal, node: PackedBvhNode, limit: f32) -> Option<(f32, f32)> {
    const RELATIVE_ERROR: f32 = 4.0 * f32::EPSILON;
    const ABSOLUTE_ERROR: f32 = f32::from_bits(4);
    let origin = t.ray.origin;
    let a = (Vec3::from_array(node.min) - origin) * t.inverse_direction;
    let b = (Vec3::from_array(node.max) - origin) * t.inverse_direction;
    debug_assert!(a.is_finite() && b.is_finite());
    let lower = a.min(b);
    let upper = a.max(b);
    let lower = lower - (lower.abs() * RELATIVE_ERROR + Vec3::splat(ABSOLUTE_ERROR));
    let upper = upper + (upper.abs() * RELATIVE_ERROR + Vec3::splat(ABSOLUTE_ERROR));
    let near = lower.max_element().max(0.0);
    let far = upper.min_element().min(limit);
    (far >= near).then_some((near, far))
}

// Independent fallback arithmetic for EXCLUDED packet lanes only. This is not
// called by the new helper or its finite reference, and changes no admission.
fn copied_original_mode<const CHECK_PARALLEL: bool>(
    t: RayTraversal,
    node: PackedBvhNode,
    limit: f32,
) -> Option<(f32, f32)> {
    let mut near = 0.0_f32;
    let mut far = limit;
    for axis in 0..3 {
        let origin = t.ray.origin[axis];
        if CHECK_PARALLEL && t.parallel_axes[axis] {
            if origin < node.min[axis] || origin > node.max[axis] {
                return None;
            }
            continue;
        }
        let inverse = t.inverse_direction[axis];
        let mut a = (node.min[axis] - origin) * inverse;
        let mut b = (node.max[axis] - origin) * inverse;
        if !a.is_finite() || !b.is_finite() {
            let inverse = f64::from(t.ray.direction[axis]).recip();
            a = ((f64::from(node.min[axis]) - f64::from(origin)) * inverse) as f32;
            b = ((f64::from(node.max[axis]) - f64::from(origin)) * inverse) as f32;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            near = near.max(a.next_down());
            far = far.min(b.next_up());
        } else {
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            const RELATIVE_ERROR: f32 = 4.0 * f32::EPSILON;
            const ABSOLUTE_ERROR: f32 = f32::from_bits(4);
            near = near.max(a - (a.abs() * RELATIVE_ERROR + ABSOLUTE_ERROR));
            far = far.min(b + (b.abs() * RELATIVE_ERROR + ABSOLUTE_ERROR));
        }
        if far < near {
            return None;
        }
    }
    Some((near, far))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(min: [f32; 3], max: [f32; 3]) -> PackedBvhNode {
        PackedBvhNode {
            min,
            max,
            left_or_first: 0,
            right_or_count: 0,
        }
    }
    fn traversal(origin: Vec3, direction: Vec3) -> RayTraversal {
        RayTraversal::new(Ray::new(origin, direction).expect("finite nonzero test ray"))
    }
    fn check(t: [RayTraversal; 4], n: [PackedBvhNode; 4], limits: [f32; 4], active: [bool; 4]) {
        for lane in 0..4 {
            if active[lane] {
                assert!(!t[lane].has_parallel_axis());
                assert!(t[lane].finite_slab_products(n[lane]));
            }
        }
        let actual = finite_slab_batch(t, n, limits, active);
        for lane in 0..4 {
            let expected = if active[lane] {
                copied_original_finite(t[lane], n[lane], limits[lane])
            } else {
                None
            };
            assert_eq!(
                interval_bits(actual[lane]),
                interval_bits(expected),
                "lane={lane}, active={active:?}, limit={:?}",
                limits[lane]
            );
        }
    }

    #[test]
    fn compare_select_matches_original_vec3_signed_zero_and_payload_ties() {
        let values = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0042),
            f32::from_bits(0xffc0_0081),
        ];
        for a in values {
            for b in values {
                let av = Vec4::splat(a);
                let bv = Vec4::splat(b);
                let expected_min = Vec3::splat(a).min(Vec3::splat(b)).x.to_bits();
                let expected_max = Vec3::splat(a).max(Vec3::splat(b)).x.to_bits();
                assert_eq!(
                    original_min(av, bv).to_array().map(f32::to_bits),
                    [expected_min; 4]
                );
                assert_eq!(
                    original_max(av, bv).to_array().map(f32::to_bits),
                    [expected_max; 4]
                );
            }
        }
    }

    #[test]
    fn finite_slabs_all_masks_permutations_signed_zero_and_limits() {
        let t = [
            traversal(Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0)),
            traversal(Vec3::new(2.0, -3.0, 4.0), Vec3::new(-2.0, 3.0, -1.0)),
            traversal(Vec3::new(-0.0, 0.0, -0.0), Vec3::new(3.0, -1.0, 2.0)),
            traversal(Vec3::new(-7.0, 8.0, 9.0), Vec3::new(1.0, -4.0, 2.0)),
        ];
        let n = [
            node([-0.0; 3], [0.0; 3]),
            node([-4.0; 3], [5.0; 3]),
            node([0.0, -0.0, 0.0], [0.0, -0.0, 0.0]),
            node([8.0; 3], [12.0; 3]),
        ];
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let order = [a, b, c, d];
                        if order
                            .iter()
                            .enumerate()
                            .any(|(i, v)| order[..i].contains(v))
                        {
                            continue;
                        }
                        for mask in 0..16 {
                            for limit in [
                                0.0,
                                -0.0,
                                f32::from_bits(1),
                                1.0_f32.next_down(),
                                1.0,
                                1.0_f32.next_up(),
                                f32::MAX,
                                f32::INFINITY,
                            ] {
                                check(
                                    order.map(|i| t[i]),
                                    order.map(|i| n[i]),
                                    [limit, 3.0, 5.0, f32::INFINITY],
                                    std::array::from_fn(|i| mask & (1 << i) != 0),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn inactive_poison_is_sanitized_and_never_returned() {
        let good = traversal(Vec3::splat(-2.0), Vec3::new(1.0, 2.0, 3.0));
        let poisoned = RayTraversal::new(Ray {
            origin: Vec3::splat(f32::NAN),
            direction: Vec3::new(0.0, -0.0, f32::from_bits(1)),
        });
        let good_node = node([-1.0; 3], [1.0; 3]);
        let bad_node = node([f32::NAN, f32::INFINITY, f32::NEG_INFINITY], [f32::NAN; 3]);
        for selected in 0..4 {
            let t = std::array::from_fn(|i| if i == selected { good } else { poisoned });
            let n = std::array::from_fn(|i| if i == selected { good_node } else { bad_node });
            let limits = std::array::from_fn(|i| {
                if i == selected {
                    f32::INFINITY
                } else {
                    f32::NAN
                }
            });
            check(t, n, limits, std::array::from_fn(|i| i == selected));
        }
        check([poisoned; 4], [bad_node; 4], [f32::NAN; 4], [false; 4]);
    }

    #[test]
    fn finite_products_allow_conservative_envelope_overflow() {
        // Already-normalized direction has exactly representable X=1. Product
        // MAX*1 is finite; MAX + MAX*(4*EPSILON) expands to infinity legitimately.
        let small = 1.0e-20_f32;
        let ray = Ray::from_normalized(Vec3::ZERO, Vec3::new(1.0, small, small)).unwrap();
        let t = RayTraversal::new(ray);
        let n = node([f32::MAX, -small, -small], [f32::MAX, small, small]);
        assert!(t.finite_slab_products(n));
        let a = (Vec3::from_array(n.max) - ray.origin) * t.inverse_direction;
        let expanded = a + (a.abs() * (4.0 * f32::EPSILON) + Vec3::splat(f32::from_bits(4)));
        assert!(expanded.x.is_infinite());
        check(
            [t; 4],
            [n; 4],
            [f32::INFINITY, f32::MAX, 0.0, -0.0],
            [true; 4],
        );
        // Also retain a HIT despite the X upper expansion becoming infinity.
        // The prior flat, far-away packet alone would not catch a blanket
        // "expanded infinity means miss" bug.
        let extent = (f32::MAX / 2.0) * small;
        let hit_node = node([0.0, -extent, -extent], [f32::MAX, extent, extent]);
        assert!(t.finite_slab_products(hit_node));
        assert!(copied_original_finite(t, hit_node, f32::INFINITY).is_some());
        check(
            [t; 4],
            [hit_node; 4],
            [f32::INFINITY, f32::MAX, 0.0, -0.0],
            [true; 4],
        );
    }

    #[test]
    fn finite_slabs_subnormal_and_extreme_source_values() {
        let t = traversal(Vec3::ZERO, Vec3::new(1.0, -2.0, 3.0));
        for scale in [
            f32::from_bits(1),
            f32::from_bits(4),
            f32::MIN_POSITIVE,
            1.0e-30,
            1.0e20,
            f32::MAX / 16.0,
        ] {
            let n = node([-scale; 3], [scale; 3]);
            check(
                [t; 4],
                [n; 4],
                [0.0, -0.0, f32::MAX, f32::INFINITY],
                [true; 4],
            );
        }
    }

    #[test]
    fn parallel_and_product_overflow_stay_outside_packet_domain() {
        let tiny = f32::from_bits(1);
        let ordinary = traversal(Vec3::ZERO, Vec3::X);
        let signed_zero =
            RayTraversal::new(Ray::from_normalized(Vec3::ZERO, Vec3::new(1.0, -0.0, 0.0)).unwrap());
        let subnormal = RayTraversal::new(
            Ray::from_normalized(Vec3::ZERO, Vec3::new(1.0, tiny, tiny)).unwrap(),
        );
        let extreme = RayTraversal::new(
            Ray::from_normalized(Vec3::splat(-f32::MAX), Vec3::new(1.0, 1.0e-20, 1.0e-20)).unwrap(),
        );
        let t = [ordinary, signed_zero, subnormal, extreme];
        let n = [
            node([-1.0; 3], [1.0; 3]),
            node([-0.0; 3], [0.0; 3]),
            node([-tiny; 3], [tiny; 3]),
            node([f32::MAX; 3], [f32::MAX; 3]),
        ];
        for lane in 0..4 {
            assert!(t[lane].has_parallel_axis() || !t[lane].finite_slab_products(n[lane]));
            for limit in [0.0, -0.0, f32::MAX, f32::INFINITY] {
                let actual = if t[lane].has_parallel_axis() {
                    t[lane].bounds_interval_mode::<true>(n[lane], limit)
                } else {
                    t[lane].bounds_interval_mode::<false>(n[lane], limit)
                };
                let expected = if t[lane].has_parallel_axis() {
                    copied_original_mode::<true>(t[lane], n[lane], limit)
                } else {
                    copied_original_mode::<false>(t[lane], n[lane], limit)
                };
                assert_eq!(interval_bits(actual), interval_bits(expected));
            }
        }
        // Passing these as inactive sanitizes them; it does not certify them
        // for finite SIMD or ask the new helper to implement the fallback.
        check(t, n, [f32::INFINITY; 4], [false; 4]);
    }

    #[test]
    fn deterministic_irregular_finite_packets_match_frozen_bits() {
        let mut state = 0x417c_73a9_a155_c28b_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i32 as f32) / 33_554_432.0
        };
        for _ in 0..4096 {
            let t = std::array::from_fn(|_| {
                traversal(Vec3::new(next(), next(), next()), Vec3::new(1.0, -2.0, 3.0))
            });
            let n = std::array::from_fn(|_| {
                let p = [next(), next(), next()];
                node(p, p.map(|v| v + 4.0))
            });
            let limits = [next().abs(), next().abs(), f32::MAX, f32::INFINITY];
            for mask in 0..16 {
                check(t, n, limits, std::array::from_fn(|i| mask & (1 << i) != 0));
            }
        }
    }
}
