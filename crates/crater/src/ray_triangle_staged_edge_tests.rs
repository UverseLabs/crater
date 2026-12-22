//! Differential checks for staged strict-sign edge rejection.
//! The copied oracle below retains the original all-three-edge operation order.

use super::*;

fn original_core(vertices: [DVec3; 3], ray: PreparedRay) -> Option<IntersectionCore> {
    let [a, b, c] = vertices;
    let relative = [a - ray.origin, b - ray.origin, c - ray.origin];
    let projected = relative.map(|point| {
        [
            ray.direction_z * point[ray.x] - ray.direction[ray.x] * point[ray.z],
            ray.direction_z * point[ray.y] - ray.direction[ray.y] * point[ray.z],
        ]
    });
    let [pa, pb, pc] = projected;
    let wa = pb[0] * pc[1] - pb[1] * pc[0];
    let wb = pc[0] * pa[1] - pc[1] * pa[0];
    let wc = pa[0] * pb[1] - pa[1] * pb[0];
    if (wa < 0.0 || wb < 0.0 || wc < 0.0) && (wa > 0.0 || wb > 0.0 || wc > 0.0) {
        return None;
    }
    let determinant = wa + wb + wc;
    if determinant == 0.0 {
        return None;
    }
    let distance = (wa * relative[0][ray.z] + wb * relative[1][ray.z] + wc * relative[2][ray.z])
        / (determinant * ray.direction_z);
    if distance < 0.0 || !distance.is_finite() || distance > f64::from(f32::MAX) {
        return None;
    }
    Some(IntersectionCore {
        distance: distance as f32,
        wa,
        wb,
        wc,
        determinant,
        direction_z: ray.direction_z,
    })
}

// Independent emulation is only a logical guard witness. Comparisons below also
// invoke actual production generic and const-axis cores; emulator alone is not
// evidence of actual public dispatch or compiler-eliminated arithmetic.
fn staged_core(vertices: [DVec3; 3], ray: PreparedRay) -> (Option<IntersectionCore>, bool) {
    let [a, b, c] = vertices;
    let relative = [a - ray.origin, b - ray.origin, c - ray.origin];
    let projected = relative.map(|point| {
        [
            ray.direction_z * point[ray.x] - ray.direction[ray.x] * point[ray.z],
            ray.direction_z * point[ray.y] - ray.direction[ray.y] * point[ray.z],
        ]
    });
    let [pa, pb, pc] = projected;
    let wa = pb[0] * pc[1] - pb[1] * pc[0];
    let wb = pc[0] * pa[1] - pc[1] * pa[0];
    if (wa < 0.0 && wb > 0.0) || (wa > 0.0 && wb < 0.0) {
        return (None, true);
    }
    let wc = pa[0] * pb[1] - pa[1] * pb[0];
    if (wa < 0.0 || wb < 0.0 || wc < 0.0) && (wa > 0.0 || wb > 0.0 || wc > 0.0) {
        return (None, false);
    }
    let determinant = wa + wb + wc;
    if determinant == 0.0 {
        return (None, false);
    }
    let distance = (wa * relative[0][ray.z] + wb * relative[1][ray.z] + wc * relative[2][ray.z])
        / (determinant * ray.direction_z);
    if distance < 0.0 || !distance.is_finite() || distance > f64::from(f32::MAX) {
        return (None, false);
    }
    (
        Some(IntersectionCore {
            distance: distance as f32,
            wa,
            wb,
            wc,
            determinant,
            direction_z: ray.direction_z,
        }),
        false,
    )
}

fn assert_core_bits(actual: Option<&IntersectionCore>, expected: Option<&IntersectionCore>) {
    match (actual, expected) {
        (None, None) => {}
        (Some(actual), Some(expected)) => {
            assert_eq!(actual.distance.to_bits(), expected.distance.to_bits());
            assert_eq!(actual.wa.to_bits(), expected.wa.to_bits());
            assert_eq!(actual.wb.to_bits(), expected.wb.to_bits());
            assert_eq!(actual.wc.to_bits(), expected.wc.to_bits());
            assert_eq!(actual.determinant.to_bits(), expected.determinant.to_bits());
            assert_eq!(actual.direction_z.to_bits(), expected.direction_z.to_bits());
        }
        _ => panic!("core admission changed"),
    }
}

fn check(vertices: [DVec3; 3], ray: PreparedRay) -> (bool, bool) {
    let original = original_core(vertices, ray);
    let (staged, early) = staged_core(vertices, ray);
    assert!(
        !early || original.is_none(),
        "early guard rejected an original hit"
    );
    assert_core_bits(staged.as_ref(), original.as_ref());
    assert_core_bits(intersect_core(vertices, ray).as_ref(), original.as_ref());
    let axis = match ray.z {
        0 => intersect_core_axis::<0>(vertices, ray),
        1 => intersect_core_axis::<1>(vertices, ray),
        _ => intersect_core_axis::<2>(vertices, ray),
    };
    assert_core_bits(axis.as_ref(), original.as_ref());
    for projection_axis in [ray.z, 3] {
        let projection = match projection_axis {
            0 => intersect_distance_prepared_axis_f64::<0>(vertices, ray),
            1 => intersect_distance_prepared_axis_f64::<1>(vertices, ray),
            2 => intersect_distance_prepared_axis_f64::<2>(vertices, ray),
            _ => intersect_distance_prepared_axis_f64::<3>(vertices, ray),
        };
        assert_eq!(
            projection.map(f32::to_bits),
            original.as_ref().map(|hit| hit.distance.to_bits())
        );
    }
    (original.is_some(), early)
}

fn prepared_axis(origin: DVec3, direction: DVec3, z: usize) -> PreparedRay {
    let x = (z + 1) % 3;
    let y = (x + 1) % 3;
    PreparedRay {
        origin,
        direction,
        x,
        y,
        z,
        direction_z: direction[z],
    }
}

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn staged_edge_positive_rejection_and_admitted_boundary_witnesses() {
    let ray = prepared_axis(DVec3::ZERO, DVec3::Z, 2);
    // wa=+2, wb=-1. The original mixed-sign check rejects regardless of wc.
    let rejected = [
        DVec3::new(2.0, 3.0, 1.0),
        DVec3::new(1.0, 0.0, 1.0),
        DVec3::new(1.0, 2.0, 1.0),
    ];
    assert_eq!(check(rejected, ray), (false, true));
    let admitted = [
        DVec3::new(-1.0, -1.0, 1.0),
        DVec3::new(1.0, -1.0, 1.0),
        DVec3::new(0.0, 1.0, 1.0),
    ];
    assert_eq!(check(admitted, ray), (true, false));
    for origin in [admitted[0], (admitted[0] + admitted[1]) * 0.5, DVec3::ZERO] {
        assert_eq!(
            check(admitted, prepared_axis(origin, DVec3::Z, 2)),
            (true, false)
        );
    }
    // Products overflow outside the source-f32 public domain. This probe checks
    // the original rejection/admission without assuming edge products finite.
    let overflow = [
        DVec3::new(1.0e308, 1.0e308, 1.0),
        DVec3::new(1.0e308, 1.0e-308, 1.0),
        DVec3::new(1.0e-308, 1.0e308, 1.0),
    ];
    check(overflow, ray);
}

#[test]
fn staged_edges_match_original_on_arbitrary_f64_and_source_f32_bits() {
    let special = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1.0,
        -1.0,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0xfff8_0000_0000_0001),
        f64::from(f32::MAX),
        -f64::from(f32::MAX),
    ];
    let mut state = 0x91b5_76d3_208a_ef4b;
    let mut early_count = 0;
    let mut admitted_count = 0;
    // Mix arbitrary f64 fields with deliberate signed-zero, NaN and overflow
    // endpoints. These private-core probes do not redefine public input validity.
    for case in 0..8_192 {
        let mut sample = || {
            let bits = next(&mut state);
            if case % 3 == 0 {
                special[(bits as usize) % special.len()]
            } else {
                f64::from_bits(bits)
            }
        };
        let vertices = std::array::from_fn(|_| DVec3::new(sample(), sample(), sample()));
        let origin = DVec3::new(sample(), sample(), sample());
        let direction = DVec3::new(sample(), sample(), sample());
        for axis in 0..3 {
            let (admitted, early) = check(vertices, prepared_axis(origin, direction, axis));
            early_count += usize::from(early);
            admitted_count += usize::from(admitted);
        }
    }
    // Exact source-f32 values, including random finite exponents. Each finite
    // nonzero direction chooses its genuine original PreparedRay dominant axis.
    for case in 0..8_192 {
        let mut sample = || {
            let bits = next(&mut state) as u32;
            let value = f32::from_bits(bits);
            if value.is_finite() {
                value
            } else {
                f32::from_bits(bits & 0x807f_ffff)
            }
        };
        let vertices = std::array::from_fn(|_| Vec3::new(sample(), sample(), sample()));
        let origin = Vec3::new(sample(), sample(), sample());
        let mut direction = Vec3::new(sample(), sample(), sample());
        if case % 4 == 0 {
            direction = [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::Z][(case / 4) % 4];
        }
        if direction == Vec3::ZERO {
            direction = Vec3::Z;
        }
        let ray = PreparedRay::new(origin, direction);
        let (admitted, early) = check(vertices.map(Vec3::as_dvec3), ray);
        early_count += usize::from(early);
        admitted_count += usize::from(admitted);
        let projection = match ray.z {
            0 => intersect_distance_prepared_axis::<0>(vertices, ray),
            1 => intersect_distance_prepared_axis::<1>(vertices, ray),
            _ => intersect_distance_prepared_axis::<2>(vertices, ray),
        };
        assert_eq!(
            projection.map(f32::to_bits),
            original_core(vertices.map(Vec3::as_dvec3), ray).map(|hit| hit.distance.to_bits())
        );
    }
    assert!(
        early_count > 0,
        "generated probes never exercised the guard"
    );
    assert!(
        admitted_count > 0,
        "generated probes never exercised admitted cores"
    );
}
