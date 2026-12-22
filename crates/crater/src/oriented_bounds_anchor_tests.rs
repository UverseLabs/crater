//! Original-anchor and full rich-output regressions for finite point clouds.
//! Keep the original sorted reduction as a bit-exact reference.
//! No timers, benchmark generators, cached outputs, or approximate comparisons.
use super::*;

// Freeze the original zero-normalized lexicographic comparator. The reference
// deliberately uses the old unstable comparison sort, not the new sorter.
fn original_key(value: f32) -> u32 {
    if value == 0.0 {
        0x8000_0000
    } else {
        let bits = value.to_bits();
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    }
}

fn original_compare(left: [f32; 3], right: [f32; 3]) -> Ordering {
    left.into_iter()
        .zip(right)
        .find_map(|(a, b)| {
            let ordering = original_key(a).cmp(&original_key(b));
            (ordering != Ordering::Equal).then_some(ordering)
        })
        .unwrap_or(Ordering::Equal)
}

fn original_order(points: &[[f32; 3]]) -> Vec<usize> {
    let mut order: Vec<_> = (0..points.len()).collect();
    order.sort_unstable_by(|&a, &b| original_compare(points[a], points[b]));
    order
}

fn original_anchor(points: &[[f32; 3]], order: &[usize]) -> [f64; 3] {
    let Some(&first) = order.first() else {
        return [0.0; 3];
    };
    let mut min = points[first].map(f64::from);
    let mut max = min;
    for &index in &order[1..] {
        let point = points[index].map(f64::from);
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    // Preserve both halvings and addition order; do not replace with (min+max)/2.
    std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5)
}

fn check_anchor(points: &[[f32; 3]]) {
    let order = original_order(points);
    let expected = original_anchor(points, &order);
    assert_eq!(
        stable_anchor(points, &order).map(f64::to_bits),
        expected.map(f64::to_bits)
    );
    validate_points(points).unwrap();
    let prepared = PreparedOrientedBounds::from_points(points).unwrap();
    assert_eq!(
        prepared.anchor.map(f64::to_bits),
        expected.map(f64::to_bits),
        "prepared anchor changed original sorted reduction bits"
    );
    assert_eq!(
        stable_anchor(points, &prepared.sorted_indices).map(f64::to_bits),
        expected.map(f64::to_bits)
    );
    if points.is_empty() {
        assert_eq!(expected.map(f64::to_bits), [0; 3]);
        return;
    }
    let mut min = points[0].map(f64::from);
    let mut max = min;
    for point in points.iter().skip(1) {
        for axis in 0..3 {
            min[axis] = min[axis].min(f64::from(point[axis]));
            max[axis] = max[axis].max(f64::from(point[axis]));
        }
    }
    for axis in 0..3 {
        assert!(
            min[axis] <= max[axis],
            "finite extrema inverted on axis {axis}"
        );
        assert!(points.iter().all(
            |point| f64::from(point[axis]) >= min[axis] && f64::from(point[axis]) <= max[axis]
        ));
        assert!(expected[axis].is_finite());
        assert!(expected[axis] >= min[axis] && expected[axis] <= max[axis]);
    }
}

fn next_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (*state >> 32) as u32
}

fn finite_random(state: &mut u64) -> f32 {
    let mut bits = next_u32(state);
    if bits & 0x7f80_0000 == 0x7f80_0000 {
        bits ^= 0x0080_0000;
    }
    f32::from_bits(bits)
}

fn permutations(points: &[[f32; 3]]) -> Vec<Vec<[f32; 3]>> {
    let sorted: Vec<_> = original_order(points)
        .into_iter()
        .map(|index| points[index])
        .collect();
    let mut shuffled = points.to_vec();
    let mut state = 0x591a_790c_3b61_e03d;
    for end in (1..shuffled.len()).rev() {
        let other = next_u32(&mut state) as usize % (end + 1);
        shuffled.swap(end, other);
    }
    vec![
        points.to_vec(),
        sorted.clone(),
        sorted.into_iter().rev().collect(),
        shuffled,
    ]
}

fn difficult_clouds() -> Vec<Vec<[f32; 3]>> {
    let tiny = f32::from_bits(1);
    let mut clouds = vec![
        vec![],
        vec![[0.0, -0.0, 0.0]],
        vec![[2.0, -3.0, 7.0]; 7],
        vec![[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]],
        vec![
            [1.0, 2.0, 7.0],
            [2.0, 2.0, 7.0],
            [1.0, 4.0, 7.0],
            [2.0, 4.0, 7.0],
        ],
        vec![[-1.0, -2.0, -3.0], [0.0, -0.0, 0.0], [1.0, 2.0, 3.0]],
        vec![[0.0, 1.0, 2.0], [-0.0, 2.0, 3.0], [4.0, 3.0, 4.0]],
        vec![[-4.0, -3.0, -2.0], [0.0, -2.0, -1.0], [-0.0, -1.0, -0.5]],
        vec![
            [f32::MAX, f32::MAX, f32::MAX],
            [-f32::MAX, -f32::MAX, -f32::MAX],
        ],
        vec![
            [tiny, -tiny, tiny],
            [-tiny, tiny, -tiny],
            [tiny * 3.0, tiny * 2.0, -tiny * 4.0],
        ],
        vec![
            [f32::MIN_POSITIVE, tiny, -tiny],
            [-f32::MIN_POSITIVE, -tiny, tiny],
            [tiny, tiny, tiny],
        ],
        vec![
            [f32::MAX, tiny, 1.0],
            [-f32::MAX, -tiny, -1.0],
            [tiny, f32::MAX, -tiny],
            [-tiny, -f32::MAX, tiny],
        ],
        vec![
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, -0.0, 0.0],
            [-0.0, 0.0, -0.0],
        ],
    ];
    // All sign combinations of zero, tied coordinates, and original-index witnesses.
    clouds.push(
        (0..64)
            .map(|index| {
                std::array::from_fn(|axis| if index & (1 << axis) == 0 { 0.0 } else { -0.0 })
            })
            .collect(),
    );
    // Touch zero independently on every min/max coordinate, in both zero signs.
    for axis in 0..3 {
        for positive in [false, true] {
            for zero in [0.0, -0.0] {
                let mut a = [-3.0, 2.0, -7.0];
                let mut b = [-1.0, 5.0, -4.0];
                a[axis] = zero;
                b[axis] = if positive { 3.0 } else { -3.0 };
                clouds.push(vec![a, b, a]);
            }
        }
    }
    for scale in [
        tiny,
        f32::MIN_POSITIVE,
        1.0e-20,
        1.0,
        1.0e20,
        f32::MAX / 8.0,
    ] {
        clouds.push(vec![
            [-2.0 * scale, -scale, -3.0 * scale],
            [3.0 * scale, 2.0 * scale, scale],
            [scale, -3.0 * scale, 2.0 * scale],
            [-scale, scale, 4.0 * scale],
            [3.0 * scale, 2.0 * scale, scale],
        ]);
        clouds.push(vec![[scale, 2.0 * scale, 3.0 * scale]; 3]);
    }
    clouds
}

#[test]
fn anchor_bits_match_original_sorted_reduction_for_affine_and_extreme_inputs() {
    for points in difficult_clouds() {
        for input in permutations(&points) {
            check_anchor(&input);
        }
    }
}

#[test]
fn anchor_bits_match_original_for_random_finite_clouds_and_sort_thresholds() {
    let mut state = 0x3c91_83e1_4472_20bd;
    for count in [
        0, 1, 2, 7, 23, 24, 25, 31, 32, 33, 63, 64, 255, 256, 257, 1024, 4095, 4096, 4097,
    ] {
        for repetition in 0..4 {
            let mut cloud: Vec<[f32; 3]> = Vec::with_capacity(count);
            for index in 0..count {
                let point = if index > 0 && index % 17 == 0 {
                    cloud[index - 1]
                } else {
                    std::array::from_fn(|_| finite_random(&mut state))
                };
                cloud.push(point);
            }
            if repetition == 1 && count >= 3 {
                cloud[count / 2] = [0.0, -0.0, 0.0];
            }
            for input in permutations(&cloud) {
                check_anchor(&input);
            }
        }
    }
    // A larger number of short randomized reductions exercises varied extrema.
    for _ in 0..512 {
        let count = (next_u32(&mut state) as usize % 65) + 1;
        let cloud: Vec<_> = (0..count)
            .map(|_| std::array::from_fn(|_| finite_random(&mut state)))
            .collect();
        check_anchor(&cloud);
    }
}

#[test]
fn zero_extrema_preserve_all_signed_zero_source_orders() {
    let corners: Vec<[f32; 3]> = (0..8)
        .map(|bits| std::array::from_fn(|axis| if bits & (1 << axis) == 0 { 0.0 } else { -0.0 }))
        .collect();
    for a in &corners {
        for b in &corners {
            for input in [vec![*a, *b], vec![*b, *a], vec![*a, *b, *a]] {
                check_anchor(&input);
            }
        }
    }
    check_anchor(&[]);
    let interior_zero = [[-2.0, -3.0, -4.0], [-0.0, 0.0, -0.0], [2.0, 3.0, 4.0]];
    check_anchor(&interior_zero);
    let first_zero = [[-0.0, 0.0, -0.0], [-2.0, -3.0, -4.0], [2.0, 3.0, 4.0]];
    check_anchor(&first_zero);
}

#[test]
fn first_nonfinite_point_index_is_preserved_by_validation_and_public_entry_points() {
    for first in [0, 1, 2, 15, 31, 63] {
        for axis in 0..3 {
            for value in [
                f32::NAN,
                f32::from_bits(0x7fc0_0001),
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                let mut points = vec![[2.0, -3.0, 4.0]; 65];
                points[first][axis] = value;
                points[64][(axis + 1) % 3] = f32::INFINITY;
                let expected = OrientedBoundsError::NonFinitePoint { index: first };
                assert_eq!(validate_points(&points).unwrap_err(), expected);
                assert_eq!(
                    PreparedOrientedBounds::from_points(&points).unwrap_err(),
                    expected
                );
                for method in [BoundsMethod::PrincipalAxes, BoundsMethod::AxisAligned] {
                    assert_eq!(oriented_bounds(&points, method).unwrap_err(), expected);
                }
            }
        }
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

// Frozen rich covariance from accepted 02cd8707. Keep the original nested
// scalar operations and sorted traversal independent of the production loop.
fn original_covariance(points: &[[f32; 3]], order: &[usize], anchor: [f64; 3]) -> [[f64; 3]; 3] {
    if order.is_empty() {
        return [[0.0; 3]; 3];
    }
    let mut mean = [0.0; 3];
    let mut max_delta = 0.0_f64;
    for &index in order {
        let delta = sub(points[index].map(f64::from), anchor);
        max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
        for axis in 0..3 {
            mean[axis] += delta[axis];
        }
    }
    let reciprocal = 1.0 / order.len() as f64;
    for coordinate in &mut mean {
        *coordinate *= reciprocal;
    }
    if max_delta == 0.0 {
        return [[0.0; 3]; 3];
    }
    let inverse_scale = max_delta.recip();
    let mut result = [[0.0; 3]; 3];
    for &index in order {
        let mut delta = sub(points[index].map(f64::from), anchor);
        for axis in 0..3 {
            delta[axis] = (delta[axis] - mean[axis]) * inverse_scale;
        }
        for row in 0..3 {
            for column in row..3 {
                result[row][column] += delta[row] * delta[column];
            }
        }
    }
    result[0][0] *= reciprocal;
    result[0][1] *= reciprocal;
    result[0][2] *= reciprocal;
    result[1][1] *= reciprocal;
    result[1][2] *= reciprocal;
    result[2][2] *= reciprocal;
    result[1][0] = result[0][1];
    result[2][0] = result[0][2];
    result[2][1] = result[1][2];
    result
}

#[test]
fn rich_covariance_and_complete_outputs_keep_original_bits_at_size_boundaries() {
    let mut state = 0x1f87_a684_7bd2_904d;
    for count in [127, 128, 129, 255, 256, 257, 4095, 4096, 4097] {
        let mut points: Vec<[f32; 3]> = (0..count)
            .map(|_| std::array::from_fn(|_| finite_random(&mut state)))
            .collect();
        points[0] = [0.0, -0.0, 0.0];
        points[1] = [-0.0, 0.0, -0.0];
        points[2] = [f32::from_bits(1), -f32::from_bits(3), f32::MIN_POSITIVE];
        for index in (17..count).step_by(17) {
            points[index] = points[index - 1];
        }
        for input in permutations(&points) {
            let order = original_order(&input);
            let anchor = original_anchor(&input, &order);
            let reference = original_covariance(&input, &order, anchor);
            assert_eq!(
                covariance(&input, &order, anchor).map(|row| row.map(f64::to_bits)),
                reference.map(|row| row.map(f64::to_bits)),
                "direct covariance differs at count {count}"
            );
            check_anchor(&input);
            check_rich_outputs(&input);
        }
    }
}

fn check_rich_outputs(points: &[[f32; 3]]) {
    let order = original_order(points);
    let anchor = original_anchor(points, &order);
    let (dimension, planar_normal) = affine_analysis(points, &order);
    // Preserve the original sorted covariance accumulation order unchanged.
    let old_covariance = original_covariance(points, &order, anchor);
    let prepared = PreparedOrientedBounds::from_points(points).unwrap();
    assert_eq!(prepared.anchor.map(f64::to_bits), anchor.map(f64::to_bits));
    assert_eq!(
        prepared.covariance.map(|row| row.map(f64::to_bits)),
        old_covariance.map(|row| row.map(f64::to_bits))
    );
    assert_eq!(prepared.dimension, dimension);
    assert_eq!(
        prepared
            .planar_normal
            .map(|normal| normal.map(f64::to_bits)),
        planar_normal.map(|normal| normal.map(f64::to_bits))
    );
    for method in [BoundsMethod::PrincipalAxes, BoundsMethod::AxisAligned] {
        let (axes, provenance) = if method == BoundsMethod::AxisAligned || points.is_empty() {
            (identity_axes(), FrameProvenance::WorldAxes)
        } else {
            (
                principal_axes(old_covariance),
                FrameProvenance::PrincipalAxes,
            )
        };
        let old_box = evaluate_frame(
            points,
            &order,
            anchor,
            axes,
            dimension,
            planar_normal,
            provenance,
        );
        assert_rich_bits(&oriented_bounds(points, method).unwrap(), &old_box);
        assert_rich_bits(&prepared.bounds(method).unwrap(), &old_box);
        // Cached AABB and repeated prepared PCA still must retain all witnesses.
        assert_rich_bits(&prepared.bounds(method).unwrap(), &old_box);
    }
}

#[test]
fn small_affine_clouds_with_duplicate_basis_points_preserve_complete_rich_outputs() {
    for count in [128, 129, 255, 256, 511, 512] {
        let segment: Vec<_> = (0..count)
            .map(|i| {
                let x = (i + 1) as f32;
                [x, 2.0 * x + 5.0, 4.0 * x + 7.0]
            })
            .collect();
        let planar: Vec<_> = (0..count)
            .map(|i| {
                let x = (i + 1) as f32;
                let y = (i % 11 + 1) as f32;
                [x, y, 2.0 * x + 3.0 * y + 7.0]
            })
            .collect();
        for (mut points, dimension) in [
            (segment, BoundsDimension::Segment),
            (planar, BoundsDimension::Planar),
        ] {
            for i in (33..count).step_by(17) {
                points[i] = points[i - 1];
            }
            for _ in 0..2 {
                assert_eq!(
                    PreparedOrientedBounds::from_points(&points)
                        .unwrap()
                        .dimension(),
                    dimension
                );
                // Frozen original sorting/anchor plus all nested rich bits,
                // including intrinsic planar fields and source witness IDs.
                check_rich_outputs(&points);
                points.reverse();
            }
        }
    }
}

#[test]
fn small_clouds_with_extreme_secondary_coordinates_keep_rich_bits_and_witnesses() {
    let tiny = f32::from_bits(1);
    for count in [128, 256, 512] {
        let mut points: Vec<_> = (0..count)
            .map(|i| {
                [
                    (i + 1) as f32 / 17.0,
                    tiny * (i % 7 + 1) as f32,
                    f32::MAX / (i % 11 + 1) as f32,
                ]
            })
            .collect();
        for i in (33..count).step_by(17) {
            points[i] = points[i - 1];
        }
        for _ in 0..2 {
            assert!(points.iter().flatten().all(|v| v.is_finite() && *v != 0.0));
            check_rich_outputs(&points);
            points.reverse();
        }
    }
}

#[test]
fn rich_one_shot_and_prepared_outputs_keep_original_nested_bits_and_witness_ids() {
    for points in difficult_clouds() {
        for input in permutations(&points) {
            check_rich_outputs(&input);
        }
    }
    let mut state = 0xd51f_037a_c680_481b;
    for count in [3, 7, 24, 25, 32, 64, 256, 4096] {
        let mut cloud: Vec<[f32; 3]> = (0..count)
            .map(|_| std::array::from_fn(|_| finite_random(&mut state)))
            .collect();
        // Exact duplicate support points require lowest source ID despite sort ties.
        cloud.push(cloud[0]);
        for input in permutations(&cloud) {
            check_rich_outputs(&input);
        }
    }
}

#[test]
fn frozen_reference_comparator_still_matches_parent_on_signed_zeros_and_finite_bits() {
    let mut state = 0x7f14_8853_d049_3a62;
    for _ in 0..1024 {
        let a = std::array::from_fn(|_| finite_random(&mut state));
        let b = std::array::from_fn(|_| finite_random(&mut state));
        assert_eq!(compare_points(a, b), original_compare(a, b));
    }
    for a in [[0.0; 3], [-0.0; 3], [0.0, -0.0, 1.0]] {
        for b in [[-0.0; 3], [0.0; 3], [-0.0, 0.0, 1.0]] {
            assert_eq!(compare_points(a, b), original_compare(a, b));
        }
    }
}

#[test]
fn frozen_measured_rich_clouds_keep_original_anchor_and_complete_outputs() {
    // Exact tracked OBP1 byte streams from the original witness-rich native
    // three-library campaign. Never regenerate these clouds inside the test.
    let cases: [(&[u8], usize); 2] = [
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
    for (bytes, count) in cases {
        assert_eq!(&bytes[..4], b"OBP1");
        assert_eq!(
            u64::from_le_bytes(bytes[4..12].try_into().unwrap()),
            count as u64
        );
        assert_eq!(bytes.len(), 12 + count * 12);
        let points: Vec<[f32; 3]> = bytes[12..]
            .chunks_exact(12)
            .map(|point| {
                std::array::from_fn(|axis| {
                    f32::from_le_bytes(point[axis * 4..axis * 4 + 4].try_into().unwrap())
                })
            })
            .collect();
        assert!(points.iter().flatten().all(|value| value.is_finite()));
        assert_eq!(
            affine_analysis(&points, &original_order(&points)).0,
            BoundsDimension::Solid
        );
        check_anchor(&points);
        for input in permutations(&points) {
            check_anchor(&input);
            check_rich_outputs(&input);
        }
    }
}
