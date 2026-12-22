//! SOURCE-ONLY child of existing MSD rich_tests (reuse frozen/report assertions).
use super::*;
use crate::oriented_bounds::axis_support_trial::evaluator::candidate_evaluate_frame;
use crate::oriented_bounds::axis_support_trial::{Step, SupportScan, scan_avx2};

// Independent frozen scalar projection/support transition arithmetic. NEVER
// calls candidate dot/project/select/helper; common Step struct is data only.
fn original_scan(
    points: &[[f32; 3]],
    order: &[usize],
    anchor: [f64; 3],
    axes: [[f64; 3]; 3],
) -> (Option<SupportScan>, Vec<Step>) {
    fn original_dot(l: [f64; 3], r: [f64; 3]) -> f64 {
        l[0] * r[0] + l[1] * r[1] + l[2] * r[2]
    }
    let Some(&first) = order.first() else {
        return (None, Vec::new());
    };
    let delta = std::array::from_fn(|i| f64::from(points[first][i]) - anchor[i]);
    let mut minimum = std::array::from_fn(|i| original_dot(delta, axes[i]));
    let mut maximum = minimum;
    let mut min_source = [first; 3];
    let mut max_source = [first; 3];
    let mut trace = vec![Step {
        source: first,
        projection: minimum.map(f64::to_bits),
        minimum: minimum.map(f64::to_bits),
        maximum: maximum.map(f64::to_bits),
        min_source,
        max_source,
    }];
    for &index in &order[1..] {
        let delta = std::array::from_fn(|i| f64::from(points[index][i]) - anchor[i]);
        let projection: [f64; 3] = std::array::from_fn(|i| original_dot(delta, axes[i]));
        for axis in 0..3 {
            if projection[axis] < minimum[axis]
                || (projection[axis] == minimum[axis] && index < min_source[axis])
            {
                minimum[axis] = projection[axis];
                min_source[axis] = index;
            }
            if projection[axis] > maximum[axis]
                || (projection[axis] == maximum[axis] && index < max_source[axis])
            {
                maximum[axis] = projection[axis];
                max_source[axis] = index;
            }
        }
        trace.push(Step {
            source: index,
            projection: projection.map(f64::to_bits),
            minimum: minimum.map(f64::to_bits),
            maximum: maximum.map(f64::to_bits),
            min_source,
            max_source,
        });
    }
    (
        Some(SupportScan {
            minimum,
            maximum,
            min_source,
            max_source,
        }),
        trace,
    )
}

type ScanBits = ([u64; 3], [u64; 3], [usize; 3], [usize; 3]);
fn scan_bits(scan: Option<SupportScan>) -> Option<ScanBits> {
    scan.map(|s| {
        (
            s.minimum.map(f64::to_bits),
            s.maximum.map(f64::to_bits),
            s.min_source,
            s.max_source,
        )
    })
}

fn checked_scan(points: &[[f32; 3]], order: &[usize], anchor: [f64; 3], axes: [[f64; 3]; 3]) {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    let source_bits: Vec<_> = points.iter().map(|p| p.map(f32::to_bits)).collect();
    let (reference, expected_trace) = original_scan(points, order, anchor, axes);
    let mut trace = Vec::new();
    // SAFETY: feature checked above; callers supply finite points/u32 provenance.
    let actual = unsafe { scan_avx2(points, order, anchor, axes, Some(&mut trace)) };
    assert_eq!(
        trace, expected_trace,
        "per-point projection AND winner transitions"
    );
    assert_eq!(scan_bits(actual), scan_bits(reference));
    let disabled = unsafe { scan_avx2(points, order, anchor, axes, None) };
    let expected = original_scan(points, order, anchor, axes).0;
    assert_eq!(scan_bits(disabled), scan_bits(expected));
    assert_eq!(
        points
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect::<Vec<_>>(),
        source_bits
    );
}

fn checked_report(points: &[[f32; 3]]) {
    let order = frozen::order(points);
    let anchor = frozen::anchor(points, &order);
    let expected = frozen::report(points, &order);
    let (dimension, normal) = frozen::affine(points, &order);
    checked_scan(points, &order, anchor, expected.axes);
    // Unsafe entry checks AVX2 via checked_scan; original finalization unchanged.
    let actual = unsafe {
        candidate_evaluate_frame(
            points,
            &order,
            anchor,
            expected.axes,
            dimension,
            normal,
            expected.provenance,
        )
    };
    assert_rich_bits(&actual, &expected);
    assert_rich_bits(
        &oriented_bounds(points, BoundsMethod::PrincipalAxes).unwrap(),
        &expected,
    );
}

#[test]
fn full_frozen_rich_clouds_and_boundary_affine_cases_match_every_transition() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    for (bytes, count) in [
        (
            &include_bytes!(
                "../../../benchmarks/fixtures/oriented-bounds/cloud-256.obp"
            )[..],
            256,
        ),
        (
            &include_bytes!(
                "../../../benchmarks/fixtures/oriented-bounds/cloud-4k.obp"
            )[..],
            4096,
        ),
    ] {
        for input in permutations(&read_obp(bytes, count)) {
            checked_report(&input);
        }
    }
    for count in [
        0, 1, 3, 4, 15, 16, 17, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097,
    ] {
        let planar: Vec<_> = (0..count)
            .map(|i| [(i % 19) as f32, (i % 23) as f32, 7.0])
            .collect();
        let segment: Vec<_> = (0..count)
            .map(|i| [i as f32, 2.0 * i as f32, -3.0 * i as f32])
            .collect();
        for points in [planar, segment, vec![[2.0, -3.0, 7.0]; count]] {
            for input in permutations(&points) {
                checked_report(&input);
            }
        }
    }
}

#[test]
fn zero_sign_witness_ties_and_operand_grouping_are_not_native_minmax() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let zeros: Vec<_> = (0..8)
        .map(|signs| std::array::from_fn(|a| if signs & (1 << a) == 0 { 0.0 } else { -0.0 }))
        .collect();
    let axis_cases = [
        identity_axes(),
        [[1.0, -0.0, 0.0], [0.0, -1.0, -0.0], [-0.0, 0.0, 1.0]],
        [[0.36, 0.8, -0.48], [-0.48, 0.6, 0.64], [0.8, 0.0, 0.6]],
    ];
    for axes in axis_cases {
        let order: Vec<_> = (0..zeros.len()).rev().collect();
        // Deliberately descending source IDs: equality must copy lower source
        // value bits, not always preserve first or replace with newest point.
        checked_scan(&zeros, &order, [0.0, -0.0, 0.0], axes);
        checked_scan(&zeros, &[6, 1, 7, 0, 5, 2, 4, 3], [0.0, -0.0, 0.0], axes);
    }
    let points = vec![
        [1.0e20_f32, -1.0e20_f32, 1.0],
        [1.0e20_f32, -1.0e20_f32, -1.0],
        [1.0, -1.0, 0.0],
        [1.0, -1.0, -0.0],
    ];
    // Axis0 makes left-grouped sum recover z AFTER x+y cancellation; a
    // right-grouped or contracted implementation need not keep those bits.
    let axes = [[1.0, 1.0, 1.0], [1.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    checked_scan(&points, &[3, 2, 1, 0], [0.0; 3], axes);
    let (_, trace) = original_scan(&points, &[3, 2, 1, 0], [0.0; 3], axes);
    assert_eq!(trace.last().unwrap().projection[0], 1.0_f64.to_bits());
    for input in permutations(&zeros) {
        checked_report(&input);
    }
}

#[test]
fn finite_storage_extremes_exponents_subnormal_scales_preserve_complete_fields() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    for count in [17, 129, 257, 513] {
        let mut state = 0x5942_82a3_e659_291c_u64;
        let arbitrary: Vec<_> = (0..count)
            .map(|_| {
                std::array::from_fn(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let mut bits = (state >> 32) as u32;
                    if bits & 0x7f80_0000 == 0x7f80_0000 {
                        bits ^= 0x0080_0000;
                    }
                    f32::from_bits(bits)
                })
            })
            .collect();
        for input in permutations(&arbitrary) {
            checked_report(&input);
        }
    }
    let mut points: Vec<_> = (0..255)
        .map(|e| {
            let x = f32::from_bits((e << 23) | 1);
            [x, -x, f32::from_bits(1)]
        })
        .collect();
    points.extend([[f32::MAX, -f32::MAX, 0.0], [-f32::MAX, f32::MAX, -0.0]]);
    for input in permutations(&points) {
        checked_report(&input);
    }
    for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1.0, 1.0e30] {
        let points: Vec<_> = (0..257)
            .map(|i| {
                [
                    ((i % 11) as f32 - 5.0) * scale,
                    ((i % 7) as f32 - 3.0) * scale,
                    ((i % 13) as f32 - 6.0) * scale,
                ]
            })
            .collect();
        for input in permutations(&points) {
            checked_report(&input);
        }
    }
}
