//! Private sorter/reductions/full-rich checks against source-bound independent original.
#![cfg(target_pointer_width = "64")]
use super::super::*;
use super::try_sort;
#[path = "oriented_bounds_msd_reference.rs"]
mod frozen;

#[cfg(target_arch = "x86_64")]
#[path = "oriented_bounds_axis_support_tests.rs"]
mod axis_support_tests;

fn bits(points: &[[f32; 3]], order: &[usize]) -> Vec<[u32; 3]> {
    order
        .iter()
        .map(|&index| points[index].map(f32::to_bits))
        .collect()
}

fn checked(points: &[[f32; 3]]) -> bool {
    validate_points(points).unwrap();
    let source = points
        .iter()
        .map(|p| p.map(f32::to_bits))
        .collect::<Vec<_>>();
    let original = frozen::order(points);
    let mut actual: Vec<_> = (0..points.len()).collect();
    let (accepted, stats) = try_sort(points, &mut actual);
    assert!(
        stats.maximum_depth <= 8,
        "adaptive nibble depth exceeded full key width"
    );
    if !accepted {
        assert_eq!(
            actual,
            (0..points.len()).collect::<Vec<_>>(),
            "fallback MUST restore identity"
        );
        // Candidate false means dispatch old sorter, never partially sorted input.
        sort_point_indices(points, &mut actual);
    }
    assert_eq!(
        points
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect::<Vec<_>>(),
        source
    );
    assert!(
        actual.iter().all(|&index| index < points.len()),
        "encoded index escaped"
    );
    let mut permutation = actual.clone();
    permutation.sort_unstable();
    assert_eq!(permutation, (0..points.len()).collect::<Vec<_>>());
    assert_eq!(
        bits(points, &actual),
        bits(points, &original),
        "sorted arithmetic stream changed"
    );
    for (&a, &b) in actual.iter().zip(&original) {
        if a != b {
            assert_eq!(points[a].map(f32::to_bits), points[b].map(f32::to_bits));
        }
    }
    let anchor = stable_anchor(points, &actual);
    let expected_anchor = frozen::anchor(points, &original);
    assert_eq!(anchor.map(f64::to_bits), expected_anchor.map(f64::to_bits));
    let covariance = covariance(points, &actual, anchor);
    assert_eq!(
        covariance.map(|row| row.map(f64::to_bits)),
        frozen::matrix(points, &original, expected_anchor).map(|row| row.map(f64::to_bits))
    );
    let (dimension, normal) = affine_analysis(points, &actual);
    let (expected_dimension, expected_normal) = frozen::affine(points, &original);
    assert_eq!(dimension, expected_dimension);
    assert_eq!(
        normal.map(|n| n.map(f64::to_bits)),
        expected_normal.map(|n| n.map(f64::to_bits))
    );
    // Build internal prepared state WITHOUT re-sorting, then use unchanged rich
    // output implementation. Independent report copies ALL relevant arithmetic.
    let candidate_state = PreparedOrientedBounds {
        points: points.to_vec(),
        sorted_indices: actual,
        anchor,
        dimension,
        covariance,
        planar_normal: normal,
        axis_aligned: OnceLock::new(),
        hull: OnceLock::new(),
        frame_cache: Default::default(),
    };
    let actual_report = candidate_state.bounds(BoundsMethod::PrincipalAxes).unwrap();
    let reference_report = frozen::report(points, &original);
    assert_rich_bits(&actual_report, &reference_report);
    assert_rich_bits(
        &oriented_bounds(points, BoundsMethod::PrincipalAxes).unwrap(),
        &reference_report,
    );
    accepted
}

fn next(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (*state >> 32) as u32
}

fn permutations(points: &[[f32; 3]]) -> Vec<Vec<[f32; 3]>> {
    let sorted: Vec<_> = frozen::order(points)
        .into_iter()
        .map(|i| points[i])
        .collect();
    let mut reversed = points.to_vec();
    reversed.reverse();
    let mut shuffled = points.to_vec();
    let mut state = 0x8243_5931_647a_9bc1;
    for end in (1..shuffled.len()).rev() {
        let other = next(&mut state) as usize % (end + 1);
        shuffled.swap(end, other);
    }
    vec![points.to_vec(), reversed, sorted, shuffled]
}

fn read_obp(bytes: &[u8], count: usize) -> Vec<[f32; 3]> {
    assert_eq!(&bytes[..4], b"OBP1");
    assert_eq!(
        u64::from_le_bytes(bytes[4..12].try_into().unwrap()),
        count as u64
    );
    assert_eq!(bytes.len(), 12 + count * 12);
    let points: Vec<_> = bytes[12..]
        .chunks_exact(12)
        .map(|p| {
            std::array::from_fn(|a| f32::from_le_bytes(p[a * 4..a * 4 + 4].try_into().unwrap()))
        })
        .collect();
    assert!(points.iter().flatten().all(|x| x.is_finite()));
    points
}

#[test]
fn frozen_actual_256_and_4k_clouds_keep_complete_rich_output() {
    // Paths valid when root places this file under crates/crater/src.
    let fixtures: [(&[u8], usize); 2] = [
        (
            include_bytes!(
                "../../../benchmarks/fixtures/oriented-bounds/cloud-256.obp"
            ),
            256,
        ),
        (
            include_bytes!(
                "../../../benchmarks/fixtures/oriented-bounds/cloud-4k.obp"
            ),
            4096,
        ),
    ];
    for (bytes, count) in fixtures {
        let points = read_obp(bytes, count);
        let mut order: Vec<_> = (0..points.len()).collect();
        let (accepted, stats) = try_sort(&points, &mut order);
        assert!(accepted);
        eprintln!("untimed frozen MSD structure count={count}: {stats:?}");
        for input in permutations(&points) {
            checked(&input);
        }
    }
}

#[test]
fn cutoff_count_boundaries_and_adaptive_key_prefixes_keep_original_stream() {
    for count in [
        0, 1, 2, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097,
    ] {
        let mut state = 0x274b_9531_cc62_e031;
        let points: Vec<_> = (0..count)
            .map(|i| {
                let x = f32::from_bits(0x3f80_0000 | (next(&mut state) & 0x007f_ffff));
                [x, (i % 11) as f32, -((i % 7) as f32)]
            })
            .collect();
        // Constant high x prefix with differing low key bits, no quantization.
        for input in permutations(&points) {
            checked(&input);
        }
    }
    for differing_nibble in 0..8 {
        let shift = differing_nibble * 4;
        let points: Vec<_> = (0..257)
            .map(|i| {
                let mut word = (i as u32 % 16) << shift;
                if word & 0x7f80_0000 == 0x7f80_0000 {
                    word ^= 0x0080_0000;
                }
                [f32::from_bits(word), (i % 17) as f32, -(i as f32)]
            })
            .collect();
        for input in permutations(&points) {
            checked(&input);
        }
    }
}

#[test]
fn duplicate_x_secondary_keys_affine_ranks_and_signed_zero_fallback() {
    for count in [16, 17, 256, 4096] {
        let shared_x: Vec<_> = (0..count)
            .map(|i| [2.0, (i % 13) as f32, (i % 19) as f32])
            .collect();
        let repeated: Vec<_> = (0..count).map(|i| [((i % 9) as f32), 3.0, -7.0]).collect();
        let segment: Vec<_> = (0..count)
            .map(|i| [i as f32, 2.0 * i as f32, -3.0 * i as f32])
            .collect();
        let planar: Vec<_> = (0..count)
            .map(|i| [((i % 19) as f32), (i % 23) as f32, 7.0])
            .collect();
        for points in [
            shared_x,
            repeated,
            segment,
            planar,
            vec![[2.0, -3.0, 7.0]; count],
        ] {
            for input in permutations(&points) {
                checked(&input);
            }
        }
    }
    let mut late: Vec<_> = (0..257)
        .map(|i| [i as f32 + 1.0, (i % 13) as f32, (i % 7) as f32])
        .collect();
    // A late equivalent signed-zero class, even when x is not zero.
    late.extend([[3.0, 0.0, 5.0], [3.0, -0.0, 5.0]]);
    for input in permutations(&late) {
        let mut order: Vec<_> = (0..input.len()).collect();
        let (accepted, stats) = try_sort(&input, &mut order);
        assert!(stats.mixed_zero_fallback);
        assert!(!accepted, "mixed-zero equivalent class must reject");
        assert_eq!(order, (0..input.len()).collect::<Vec<_>>());
        checked(&input);
    }
    let zeros: Vec<_> = (0..8)
        .map(|signs| std::array::from_fn(|axis| if signs & (1 << axis) == 0 { 0.0 } else { -0.0 }))
        .collect();
    for input in permutations(&zeros) {
        checked(&input);
    }
}

fn assert_witness(actual: Option<SupportWitness>, expected: Option<SupportWitness>) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert_eq!(a.source_point, b.source_point);
            assert_eq!(a.position.map(f32::to_bits), b.position.map(f32::to_bits));
            assert_eq!(a.projection.to_bits(), b.projection.to_bits());
        }
        _ => panic!("support witness presence changed"),
    }
}
fn assert_rich_bits(actual: &OrientedBox, expected: &OrientedBox) {
    assert_eq!(actual.dimension, expected.dimension);
    assert_eq!(actual.provenance, expected.provenance);
    assert_eq!(
        actual.center.map(f64::to_bits),
        expected.center.map(f64::to_bits)
    );
    assert_eq!(
        actual.axes.map(|axis| axis.map(f64::to_bits)),
        expected.axes.map(|axis| axis.map(f64::to_bits))
    );
    assert_eq!(
        actual.half_extents.map(f64::to_bits),
        expected.half_extents.map(f64::to_bits)
    );
    for (a, b) in actual
        .support_witnesses
        .into_iter()
        .zip(expected.support_witnesses)
    {
        assert_witness(a, b);
    }
    assert_eq!(
        [
            actual.volume,
            actual.surface_area,
            actual.footprint_area,
            actual.length
        ]
        .map(f64::to_bits),
        [
            expected.volume,
            expected.surface_area,
            expected.footprint_area,
            expected.length
        ]
        .map(f64::to_bits)
    );
    match (&actual.planar_bounds, &expected.planar_bounds) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert_eq!(a.center.map(f64::to_bits), b.center.map(f64::to_bits));
            assert_eq!(
                a.axes.map(|axis| axis.map(f64::to_bits)),
                b.axes.map(|axis| axis.map(f64::to_bits))
            );
            assert_eq!(
                a.half_extents.map(f64::to_bits),
                b.half_extents.map(f64::to_bits)
            );
            assert_eq!(a.area.to_bits(), b.area.to_bits());
            for (a, b) in a.support_witnesses.into_iter().zip(b.support_witnesses) {
                assert_witness(a, b);
            }
        }
        _ => panic!("intrinsic planar bounds presence changed"),
    }
}
#[test]
fn finite_bit_extremes_subnormals_and_first_invalid_error_contract() {
    for count in [17, 127, 257, 4097] {
        let mut state = 0x5942_82a3_e659_291c;
        let arbitrary: Vec<_> = (0..count)
            .map(|_| {
                std::array::from_fn(|_| {
                    let mut word = next(&mut state);
                    if word & 0x7f80_0000 == 0x7f80_0000 {
                        word ^= 0x0080_0000;
                    }
                    f32::from_bits(word)
                })
            })
            .collect();
        for input in permutations(&arbitrary) {
            checked(&input);
        }
    }
    let points: Vec<_> = (0..255)
        .map(|exponent| {
            let value = f32::from_bits((exponent << 23) | 1);
            [value, -value, f32::from_bits(1)]
        })
        .chain([
            [f32::MAX, -f32::MAX, 0.0],
            [-f32::MAX, f32::MAX, -0.0],
            [f32::MIN_POSITIVE, f32::from_bits(1), -f32::from_bits(1)],
        ])
        .collect();
    for input in permutations(&points) {
        checked(&input);
    }
    for index in [0, 15, 16, 31, 127, 255] {
        for invalid in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0123),
        ] {
            let mut points = vec![[1.0, 2.0, 3.0]; 257];
            points[index][1] = invalid;
            points[256][0] = f32::NAN;
            let expected = OrientedBoundsError::NonFinitePoint { index };
            assert_eq!(frozen::validate(&points), Err(expected.clone()));
            assert_eq!(validate_points(&points), Err(expected.clone()));
            assert_eq!(
                oriented_bounds(&points, BoundsMethod::PrincipalAxes),
                Err(expected.clone())
            );
            assert!(matches!(PreparedOrientedBounds::from_points(&points),Err(e) if e==expected));
            // Do NOT call sorter on nonfinite points: admission is caller-owned.
        }
    }
}
