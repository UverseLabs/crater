// Child of uninit_radix_trial::tests; independent first-scatter coverage.
use super::*;

fn check_first_scatter(source: &[usize], excess: usize) {
    let original = source.to_vec();
    // Independent stable oracle: concatenate each bucket's filtered source,
    // not another scatter or candidate helper.
    let expected: Vec<_> = (0..256)
        .flat_map(|bucket| {
            source
                .iter()
                .copied()
                .filter(move |entry| (entry >> 32) & 255 == bucket)
        })
        .collect();
    let frequencies: [usize; 256] = std::array::from_fn(|bucket| {
        source
            .iter()
            .filter(|entry| (**entry >> 32) & 255 == bucket)
            .count()
    });
    let mut offsets = std::array::from_fn(|bucket| frequencies[..bucket].iter().sum());
    let mut destination = Vec::with_capacity(source.len() + excess);
    let pointer = destination.as_ptr();
    let capacity = destination.capacity();
    assert!(destination.is_empty());
    assert!(capacity >= source.len());
    assert_eq!(frequencies.iter().sum::<usize>(), source.len());
    // SAFETY: empty destination has sufficient capacity; offsets are exact
    // prefixes of independently counted first-byte buckets of this source.
    unsafe { scatter_first(source, &mut destination, &mut offsets) };
    assert_eq!(destination, expected);
    assert_eq!(source, original);
    assert_eq!(destination.as_ptr(), pointer);
    assert_eq!(destination.capacity(), capacity);
    for bucket in 0..256 {
        assert_eq!(
            offsets[bucket],
            frequencies[..=bucket].iter().sum::<usize>()
        );
    }
    // Unique low-word source IDs prove complete coverage as well as ordering.
    let mut ids: Vec<_> = destination.iter().map(|entry| entry & INDEX_MASK).collect();
    ids.sort_unstable();
    let mut original_ids: Vec<_> = source.iter().map(|entry| entry & INDEX_MASK).collect();
    original_ids.sort_unstable();
    assert_eq!(ids, original_ids);
}

#[test]
fn first_scatter_exact_stable_oracle_and_complete_coverage() {
    let mut cases = vec![Vec::new(), vec![(123_usize << 32) | 7]];
    cases.push((0..2048).map(|index| (37_usize << 32) | index).collect());
    cases.push(
        (0..256)
            .rev()
            .enumerate()
            .map(|(index, bucket)| ((bucket as usize) << 32) | index)
            .collect(),
    );
    let mut state = 0x271a_98c3_064f_5bd2_u64;
    for count in [255, 256, 257, 4095, 4096, 4097, 8193] {
        cases.push(
            (0..count)
                .map(|index| (random_bits(&mut state) as usize) << 32 | index)
                .collect(),
        );
    }
    for source in cases {
        for excess in [0, 37] {
            check_first_scatter(&source, excess);
        }
    }
}

#[test]
fn first_scatter_finite_exponent_and_normalized_key_bytes() {
    let mut source = Vec::new();
    for sign in [0_u32, 0x8000_0000] {
        for exponent in 0..255_u32 {
            for mantissa in [0, 1, 0x007f_ffff] {
                let value = f32::from_bits(sign | (exponent << 23) | mantissa);
                assert!(value.is_finite());
                let index = source.len();
                source.push((normalized_bits(value) as usize) << 32 | index);
            }
        }
    }
    source.reverse();
    check_first_scatter(&source, 19);
}

#[test]
fn reserve_only_allocator_rejects_malformed_storage_before_encoding() {
    let points = cloud(4096);
    for mode in 0..4 {
        let mut indices = identity(points.len());
        let original = indices.clone();
        assert!(!try_sort_with(&points, &mut indices, |count| {
            assert_eq!(count, points.len());
            match mode {
                0 => None,
                1 => Some(Vec::new()),
                2 => {
                    let scratch = Vec::with_capacity(1);
                    assert!(scratch.capacity() < count);
                    Some(scratch)
                }
                _ => {
                    let mut scratch = Vec::with_capacity(count + 37);
                    scratch.push(0);
                    Some(scratch)
                }
            }
        }));
        assert_eq!(indices, original);
    }
    let mut expected = identity(points.len());
    assert!(crate::oriented_bounds::radix::try_sort(
        &points,
        &mut expected
    ));
    let mut actual = identity(points.len());
    assert!(try_sort_with(&points, &mut actual, |count| {
        Some(Vec::with_capacity(count + 37))
    }));
    assert_eq!(actual, expected);
}

fn frozen_obp_points(bytes: &[u8], count: usize) -> Vec<[f32; 3]> {
    assert_eq!(&bytes[..4], b"OBP1");
    assert_eq!(
        u64::from_le_bytes(bytes[4..12].try_into().unwrap()),
        count as u64
    );
    assert_eq!(bytes.len(), 12 + count * 12);
    let points: Vec<_> = bytes[12..]
        .chunks_exact(12)
        .map(|point| {
            std::array::from_fn(|axis| {
                f32::from_le_bytes(point[axis * 4..axis * 4 + 4].try_into().unwrap())
            })
        })
        .collect();
    assert!(points.iter().flatten().all(|value| value.is_finite()));
    points
}

#[test]
fn actual_frozen_clouds_match_original_radix_and_complete_rich_bits() {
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
        let points = frozen_obp_points(bytes, count);
        for input in variants(&points) {
            let before = input
                .iter()
                .map(|point| point.map(f32::to_bits))
                .collect::<Vec<_>>();
            let mut original_order = identity(count);
            let original_used =
                crate::oriented_bounds::radix::try_sort(&input, &mut original_order);
            let mut trial_order = identity(count);
            // Direct 256-point helper coverage is not production radix dispatch.
            let trial_used = try_sort(&input, &mut trial_order);
            assert_eq!(trial_used, original_used);
            assert_eq!(
                trial_order, original_order,
                "private decoded indices changed"
            );
            if !trial_used {
                old_sort(&input, &mut original_order);
                old_sort(&input, &mut trial_order);
            }
            assert_eq!(
                coordinate_bits(&input, &trial_order),
                coordinate_bits(&input, &original_order)
            );
            let expected = prepared_with_order(&input, original_order);
            let candidate = prepared_with_order(&input, trial_order);
            assert_prepared_bits(&candidate, &expected);
            let expected_box = expected.bounds(BoundsMethod::PrincipalAxes).unwrap();
            assert_box_bits(
                &candidate.bounds(BoundsMethod::PrincipalAxes).unwrap(),
                &expected_box,
            );
            let public_prepared = PreparedOrientedBounds::from_points(&input).unwrap();
            assert_prepared_bits(&public_prepared, &expected);
            assert_box_bits(
                &public_prepared.bounds(BoundsMethod::PrincipalAxes).unwrap(),
                &expected_box,
            );
            assert_box_bits(
                &crate::oriented_bounds::oriented_bounds(&input, BoundsMethod::PrincipalAxes)
                    .unwrap(),
                &expected_box,
            );
            assert_eq!(
                input
                    .iter()
                    .map(|point| point.map(f32::to_bits))
                    .collect::<Vec<_>>(),
                before
            );
        }
    }
}
