//! Frozen scalar contract for endpoint-clamped segment projections.
//! The shortcut prototype passed bit checks but failed its runtime A/B gate.
//! Production keeps direct division; this test-only prototype records the
//! signed-zero/underflow contract for future independently reviewed changes.
use super::*;

fn endpoint_parameter(numerator: f64, denominator: f64) -> f64 {
    // The caller's independently normalized nonzero edge proves 1 <= d <= 3.
    // A negative subnormal may divide to -0; retain division for that interval.
    if numerator <= -f64::MIN_POSITIVE {
        0.0
    } else if numerator == 0.0 {
        numerator
    } else if numerator >= denominator {
        1.0
    } else {
        (numerator / denominator).clamp(0.0, 1.0)
    }
}

fn prototype_segment(point: DVec3, a: DVec3, b: DVec3, ia: usize, ib: usize) -> [f64; 3] {
    let edge = b - a;
    let scale = edge.abs().max_element();
    let parameter = if scale > 0.0 && scale.is_finite() {
        let edge = edge / scale;
        let denominator = edge.length_squared();
        let numerator = ((point - a) / scale).dot(edge);
        endpoint_parameter(numerator, denominator)
    } else {
        0.0
    };
    let mut barycentric = [0.0; 3];
    barycentric[ia] = 1.0 - parameter;
    barycentric[ib] = parameter;
    barycentric
}

// Independent frozen production expression, including direct division/clamp.
fn frozen_segment(point: DVec3, a: DVec3, b: DVec3, ia: usize, ib: usize) -> [f64; 3] {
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
    barycentric[ia] = 1.0 - parameter;
    barycentric[ib] = parameter;
    barycentric
}

#[test]
fn endpoint_parameter_bitwise_scalar_contract() {
    let tiny = f64::from_bits(1);
    let denominators = [1.0, 1.0_f64.next_up(), 1.5, 2.0, 3.0_f64.next_down(), 3.0];
    let special = [
        0.0,
        -0.0,
        tiny,
        -tiny,
        tiny * 2.0,
        -tiny * 2.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MIN_POSITIVE.next_down(),
        (-f64::MIN_POSITIVE).next_up(),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0xfff8_0000_0000_0042),
        f64::MAX,
        -f64::MAX,
    ];
    for denominator in denominators {
        for numerator in special.into_iter().chain([
            denominator.next_down(),
            denominator,
            denominator.next_up(),
            -denominator,
            -denominator.next_up(),
            0.5 * denominator,
        ]) {
            assert_eq!(
                endpoint_parameter(numerator, denominator).to_bits(),
                (numerator / denominator).clamp(0.0, 1.0).to_bits(),
                "n={numerator:?}, d={denominator:?}"
            );
        }
        let mut state = 0x76e5_923b_a8f1_d40c_u64;
        for _ in 0..16384 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let numerator = f64::from_bits(state);
            assert_eq!(
                endpoint_parameter(numerator, denominator).to_bits(),
                (numerator / denominator).clamp(0.0, 1.0).to_bits()
            );
        }
    }
    // Explicitly freeze the trap that invalidates the naive n<0 shortcut.
    assert_eq!(
        (-tiny / 3.0).clamp(0.0, 1.0).to_bits(),
        (-0.0_f64).to_bits()
    );
}

#[test]
fn endpoint_segment_geometry_bitwise_contract() {
    let tiny = f64::from_bits(1);
    let vertices = [
        DVec3::ZERO,
        DVec3::new(-0.0, 0.0, -0.0),
        DVec3::splat(-0.0),
        DVec3::new(-tiny, 0.0, 0.0),
        DVec3::X,
        DVec3::ONE,
        DVec3::new(1.0, 1.0, 0.0),
        DVec3::splat(tiny),
        DVec3::splat(f64::MIN_POSITIVE),
        DVec3::splat(f32::MAX as f64),
        DVec3::splat(-(f32::MAX as f64)),
        DVec3::splat(f64::MAX),
        DVec3::splat(-f64::MAX),
    ];
    for a in vertices {
        for b in vertices {
            for point in vertices {
                for (ia, ib) in [(0, 1), (1, 2), (2, 0)] {
                    assert_eq!(
                        closest_point_segment_barycentric(point, a, b, ia, ib).map(f64::to_bits),
                        frozen_segment(point, a, b, ia, ib).map(f64::to_bits),
                        "production p={point:?}, a={a:?}, b={b:?}"
                    );
                    assert_eq!(
                        prototype_segment(point, a, b, ia, ib).map(f64::to_bits),
                        frozen_segment(point, a, b, ia, ib).map(f64::to_bits),
                        "p={point:?}, a={a:?}, b={b:?}"
                    );
                }
            }
        }
    }
}
