//! Controlled preparation-sort trial; the parent owns dispatch and validation.
//!
//! The caller supplies identity indices after finite-coordinate/u32-count checks.
//! On success all indices are decoded and their coordinate BIT sequence matches
//! the original comparator. Only bit-identical duplicate points may exchange
//! private indices; public witnesses still select the lowest source index.
//! Mixed signed-zero equivalence classes return false with identity restored,
//! so the parent's fallback sees exactly the original unstable-sort input.
//!
//! Reserve-only scratch experiment, parent 78a66e7d; visibility is not acceptance.
//! Temporary storage is one Vec<usize>: 8*N bytes on 64-bit, plus
//! four 256-entry usize histograms (8 KiB stack). Reservation and initialization
//! belong inside fresh-operation timing. Nothing is pooled, cached, or retained.
//! Allocation failure returns false without introducing a public error.

#[cfg(target_pointer_width = "64")]
use super::{compare_points, normalized_bits};

/// Try radix-x sorting. The parent selects the >=4096, diverse-prefix case
/// after its already-sorted guard; this module does not duplicate that policy.
pub(super) fn try_sort(points: &[[f32; 3]], indices: &mut [usize]) -> bool {
    debug_assert_eq!(points.len(), indices.len());
    debug_assert!(points.len() <= u32::MAX as usize);
    debug_assert!(points.iter().flatten().all(|value| value.is_finite()));
    debug_assert!(
        indices
            .iter()
            .enumerate()
            .all(|(position, &index)| position == index)
    );
    #[cfg(target_pointer_width = "64")]
    {
        try_sort_with(points, indices, allocate_scratch)
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        false
    }
}

#[cfg(target_pointer_width = "64")]
const INDEX_MASK: usize = u32::MAX as usize;

#[cfg(target_pointer_width = "64")]
fn allocate_scratch(count: usize) -> Option<Vec<usize>> {
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(count).ok()?;
    Some(scratch)
}

#[cfg(target_pointer_width = "64")]
fn scatter(source: &[usize], destination: &mut [usize], offsets: &mut [usize; 256], shift: usize) {
    for &entry in source {
        let bucket = (entry >> (32 + shift)) & 255;
        destination[offsets[bucket]] = entry;
        offsets[bucket] += 1;
    }
}

#[cfg(target_pointer_width = "64")]
// SAFETY: offsets must be exact prefix sums of source's low-key-byte histogram.
// Destination must be empty with capacity at least source.len().
unsafe fn scatter_first(
    source: &[usize],
    destination: &mut Vec<usize>,
    offsets: &mut [usize; 256],
) {
    debug_assert!(destination.is_empty());
    {
        let slots = &mut destination.spare_capacity_mut()[..source.len()];
        for &entry in source {
            let bucket = (entry >> 32) & 255;
            slots[offsets[bucket]].write(entry);
            offsets[bucket] += 1;
        }
    }
    // SAFETY: the caller formed offsets from the exact histogram of source.
    // Each bucket owns a disjoint interval whose length equals its frequency;
    // incrementing that bucket offset once per matching entry fills every slot
    // in [0, source.len()) exactly once. No scratch read precedes this point.
    // A bounds panic above leaves length zero and cannot expose unwritten slots.
    unsafe { destination.set_len(source.len()) };
}

#[cfg(target_pointer_width = "64")]
fn try_sort_with(
    points: &[[f32; 3]],
    indices: &mut [usize],
    make_scratch: impl FnOnce(usize) -> Option<Vec<usize>>,
) -> bool {
    let Some(mut scratch) = make_scratch(indices.len()) else {
        return false;
    };
    // An injected allocator must supply empty reserved storage, never a partial
    // initialized prefix. Reject malformed storage before encoding any indices.
    if !scratch.is_empty() || scratch.capacity() < indices.len() {
        return false;
    }

    // Frequencies are independent of pass ordering, so collect all four once.
    let mut histograms = [[0_usize; 256]; 4];
    for index in indices.iter_mut() {
        let key = normalized_bits(points[*index][0]) as usize;
        for (pass, histogram) in histograms.iter_mut().enumerate() {
            histogram[(key >> (pass * 8)) & 255] += 1;
        }
        *index |= key << 32;
    }
    for (pass, histogram) in histograms.iter_mut().enumerate() {
        let mut prefix = 0;
        for count in histogram.iter_mut() {
            let frequency = *count;
            *count = prefix;
            prefix += frequency;
        }
        debug_assert_eq!(prefix, indices.len());
        if pass == 0 {
            // SAFETY: this histogram was formed from every encoded input above,
            // then converted to disjoint prefix offsets. Scratch was checked
            // empty with sufficient capacity before any index mutation.
            unsafe { scatter_first(indices, &mut scratch, histogram) };
        } else if pass % 2 == 0 {
            scatter(indices, &mut scratch, histogram, pass * 8);
        } else {
            scatter(&scratch, indices, histogram, pass * 8);
        }
    }

    let mut start = 0;
    while start < indices.len() {
        let key = indices[start] >> 32;
        let mut end = start + 1;
        while end < indices.len() && indices[end] >> 32 == key {
            end += 1;
        }
        if end - start > 1 {
            indices[start..end].sort_unstable_by(|&left, &right| {
                compare_points(points[left & INDEX_MASK], points[right & INDEX_MASK])
            });
            // Full-key equivalence classes are now contiguous. For finite f32s,
            // numerically equal but bit-different coordinates differ in zero
            // signs. Such a class necessarily has a differing adjacent pair.
            let mixed_zero_class = indices[start..end].windows(2).any(|pair| {
                let left = points[pair[0] & INDEX_MASK];
                let right = points[pair[1] & INDEX_MASK];
                left == right && left.map(f32::to_bits) != right.map(f32::to_bits)
            });
            if mixed_zero_class {
                drop(scratch);
                for (position, index) in indices.iter_mut().enumerate() {
                    *index = position;
                }
                return false;
            }
        }
        start = end;
    }
    for index in indices {
        *index &= INDEX_MASK;
    }
    true
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    mod extra {
        include!("oriented_bounds_uninit_radix_tests.rs");
    }

    use super::super::{
        BoundsDimension, BoundsMethod, FacetFrameExecution, FacetFrameOptions, OrientedBox,
        PreparedOrientedBounds, SupportWitness, affine_analysis, covariance, has_diverse_x_prefix,
        stable_anchor,
    };
    use super::*;
    use std::cmp::Ordering;
    use std::sync::OnceLock;

    fn identity(count: usize) -> Vec<usize> {
        (0..count).collect()
    }

    fn old_sort(points: &[[f32; 3]], indices: &mut [usize]) {
        indices.sort_unstable_by(|&left, &right| compare_points(points[left], points[right]));
    }

    fn old_order(points: &[[f32; 3]]) -> Vec<usize> {
        let mut indices = identity(points.len());
        old_sort(points, &mut indices);
        indices
    }

    fn coordinate_bits(points: &[[f32; 3]], indices: &[usize]) -> Vec<[u32; 3]> {
        indices
            .iter()
            .map(|&index| points[index].map(f32::to_bits))
            .collect()
    }

    fn assert_order(
        points: &[[f32; 3]],
        actual: &[usize],
        expected: &[usize],
        exact_indices: bool,
    ) {
        assert!(
            actual.iter().all(|&index| index < points.len()),
            "encoded index escaped"
        );
        assert_eq!(
            coordinate_bits(points, actual),
            coordinate_bits(points, expected)
        );
        let mut permutation = actual.to_vec();
        permutation.sort_unstable();
        assert_eq!(permutation, identity(points.len()));
        if exact_indices {
            assert_eq!(actual, expected);
        } else {
            // Any changed private index must name an exactly identical point,
            // not merely a normalized-key tie containing different zero signs.
            for (&left, &right) in actual.iter().zip(expected) {
                assert_eq!(
                    points[left].map(f32::to_bits),
                    points[right].map(f32::to_bits)
                );
            }
        }
    }

    fn check(points: &[[f32; 3]], expected_success: bool, exact_indices: bool) {
        let expected = old_order(points);
        let mut actual = identity(points.len());
        let pointer = actual.as_ptr();
        let capacity = actual.capacity();
        assert_eq!(try_sort(points, &mut actual), expected_success);
        if !expected_success {
            assert_eq!(actual, identity(points.len()));
            old_sort(points, &mut actual);
        }
        assert_eq!(actual.as_ptr(), pointer);
        assert_eq!(actual.capacity(), capacity);
        assert_order(
            points,
            &actual,
            &expected,
            exact_indices || !expected_success,
        );
    }

    fn random_bits(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (*state >> 32) as u32
    }

    fn finite_random(state: &mut u64) -> f32 {
        let mut bits = random_bits(state);
        if bits & 0x7f80_0000 == 0x7f80_0000 {
            bits ^= 0x0080_0000;
        }
        f32::from_bits(bits)
    }

    fn cloud(count: usize) -> Vec<[f32; 3]> {
        (0..count)
            .map(|index| {
                [
                    ((index * 2053) % count) as f32,
                    (index % 11) as f32,
                    (index % 7) as f32,
                ]
            })
            .collect()
    }

    fn variants(points: &[[f32; 3]]) -> Vec<Vec<[f32; 3]>> {
        let sorted: Vec<_> = old_order(points)
            .into_iter()
            .map(|index| points[index])
            .collect();
        let mut shuffled = points.to_vec();
        let mut state = 0x71e4_d289_531a_940b;
        for end in (1..shuffled.len()).rev() {
            let other = random_bits(&mut state) as usize % (end + 1);
            shuffled.swap(end, other);
        }
        vec![
            points.to_vec(),
            sorted.clone(),
            sorted.into_iter().rev().collect(),
            shuffled,
        ]
    }

    #[test]
    fn finite_bit_clouds_preserve_unique_indices_and_duplicate_coordinate_bits() {
        for seed in [0x917b_5c1d_340a_8e65, 0x426f_9d37_a125_b8c0, 1] {
            let mut state = seed;
            for count in [4096, 4097, 8192] {
                let points: Vec<_> = (0..count)
                    .map(|_| std::array::from_fn(|_| finite_random(&mut state)))
                    .collect();
                let order = old_order(&points);
                assert!(order.windows(2).all(|pair| {
                    compare_points(points[pair[0]], points[pair[1]]) != Ordering::Equal
                }));
                check(&points, true, true);
                let mut duplicated = points;
                for index in (17..duplicated.len()).step_by(17) {
                    duplicated[index] = duplicated[index - 1];
                }
                for input in variants(&duplicated) {
                    check(&input, true, false);
                }
            }
        }
    }

    #[test]
    fn byte_buckets_extremes_and_signed_zero_unique_keys_are_exact() {
        // Vary each radix byte, including the sign/exponent byte, without NaNs.
        let mut points = Vec::new();
        for pass in 0..4 {
            for byte in 0..256_u32 {
                let shift = pass * 8;
                let mut bits = (0x3f12_3456 & !(255 << shift)) | (byte << shift);
                if bits & 0x7f80_0000 == 0x7f80_0000 {
                    bits ^= 0x0080_0000;
                }
                for repeat in 0..4 {
                    points.push([
                        f32::from_bits(bits),
                        (pass * 1024 + byte) as f32,
                        repeat as f32,
                    ]);
                }
            }
        }
        points[64] = [-0.0, 4.0, 1.0];
        points[512] = [0.0, -3.0, 2.0];
        points[1024] = [-f32::MAX, f32::from_bits(1), -f32::MIN_POSITIVE];
        points[2048] = [f32::MAX, -f32::from_bits(1), f32::MIN_POSITIVE];
        for input in variants(&points) {
            check(&input, true, true);
        }
    }

    #[test]
    fn late_mixed_zero_classes_restore_entire_identity_before_fallback() {
        for axis in 0..3 {
            let mut points = cloud(4096);
            let mut left = [1_000_000.0, 0.0, 0.0];
            // A zero x class can still be last after all-negative earlier keys.
            if axis == 0 {
                for point in &mut points {
                    point[0] = -point[0] - 1.0;
                }
                left[0] = 0.0;
            }
            let mut right = left;
            right[axis] = -0.0;
            points[4000] = left;
            points[4095] = right;
            for input in variants(&points) {
                check(&input, false, true);
            }
        }
    }

    #[test]
    fn allocation_failure_and_wrong_scratch_length_leave_identity_untouched() {
        let points = cloud(4096);
        for mode in 0..4 {
            let mut actual = identity(points.len());
            let mut called = false;
            assert!(!try_sort_with(&points, &mut actual, |count| {
                called = true;
                assert_eq!(count, points.len());
                match mode {
                    0 => None,
                    1 => Some(Vec::with_capacity(count - 1)),
                    2 => Some(vec![0; count]),
                    _ => Some(vec![0; count + 1]),
                }
            }));
            assert!(called);
            assert_eq!(actual, identity(points.len()));
            old_sort(&points, &mut actual);
            assert_eq!(actual, old_order(&points));
        }
    }

    // Test the proposed dispatch seam without modifying production dispatch.
    fn guarded_trial(points: &[[f32; 3]], indices: &mut [usize]) -> bool {
        if indices
            .windows(2)
            .all(|pair| compare_points(points[pair[0]], points[pair[1]]) != Ordering::Greater)
        {
            return false;
        }
        if indices.len() >= 4096
            && has_diverse_x_prefix(points, indices)
            && try_sort(points, indices)
        {
            return true;
        }
        old_sort(points, indices);
        false
    }

    #[test]
    fn pathological_prefixes_and_dispatch_boundaries_do_not_restrict_geometry() {
        for count in [0, 1, 31, 32, 256, 4095, 4096, 4097] {
            let points = cloud(count);
            let mut actual = identity(count);
            let used_radix = guarded_trial(&points, &mut actual);
            assert_eq!(used_radix, count >= 4096);
            assert_order(&points, &actual, &old_order(&points), true);
        }
        for distinct in [23, 24] {
            let mut points = cloud(4096);
            for (index, point) in points[..32].iter_mut().enumerate() {
                point[0] = (index % distinct) as f32;
            }
            let mut actual = identity(points.len());
            assert_eq!(guarded_trial(&points, &mut actual), distinct == 24);
            assert_order(&points, &actual, &old_order(&points), false);
        }
        let mut tied_prefix = cloud(4096);
        for (index, point) in tied_prefix[..32].iter_mut().enumerate() {
            *point = [0.0, (32 - index) as f32, 0.0];
        }
        let mut actual = identity(tied_prefix.len());
        assert!(!guarded_trial(&tied_prefix, &mut actual));
        assert_eq!(actual, old_order(&tied_prefix));
        let mut diverse_prefix = cloud(4096);
        for point in &mut diverse_prefix[32..] {
            *point = [0.0, 0.0, 0.0];
        }
        let mut actual = identity(diverse_prefix.len());
        assert!(guarded_trial(&diverse_prefix, &mut actual));
        assert_order(&diverse_prefix, &actual, &old_order(&diverse_prefix), false);
        let zeros: Vec<_> = (0..4096)
            .map(|index| {
                std::array::from_fn(|axis| if index & (1 << axis) == 0 { -0.0 } else { 0.0 })
            })
            .collect();
        let mut actual = identity(zeros.len());
        assert!(!guarded_trial(&zeros, &mut actual));
        assert_eq!(actual, identity(zeros.len()));
        check(&zeros, false, true);
    }

    fn prepared_with_order(
        points: &[[f32; 3]],
        sorted_indices: Vec<usize>,
    ) -> PreparedOrientedBounds {
        let anchor = stable_anchor(points, &sorted_indices);
        let (dimension, planar_normal) = affine_analysis(points, &sorted_indices);
        let covariance = covariance(points, &sorted_indices, anchor);
        PreparedOrientedBounds {
            points: points.to_vec(),
            sorted_indices,
            anchor,
            dimension,
            covariance,
            planar_normal,
            axis_aligned: OnceLock::new(),
            hull: OnceLock::new(),
            frame_cache: Default::default(),
        }
    }

    fn assert_witness_bits(actual: Option<SupportWitness>, expected: Option<SupportWitness>) {
        match (actual, expected) {
            (Some(actual), Some(expected)) => {
                assert_eq!(actual.source_point, expected.source_point);
                assert_eq!(
                    actual.position.map(f32::to_bits),
                    expected.position.map(f32::to_bits)
                );
                assert_eq!(actual.projection.to_bits(), expected.projection.to_bits());
            }
            (None, None) => {}
            _ => panic!("witness presence changed"),
        }
    }

    fn assert_box_bits(actual: &OrientedBox, expected: &OrientedBox) {
        assert_eq!(actual, expected);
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
            .map(f64::to_bits),
        );
        for (&actual, &expected) in actual
            .support_witnesses
            .iter()
            .zip(&expected.support_witnesses)
        {
            assert_witness_bits(actual, expected);
        }
        match (&actual.planar_bounds, &expected.planar_bounds) {
            (Some(actual), Some(expected)) => {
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
                assert_eq!(actual.area.to_bits(), expected.area.to_bits());
                for (&actual, &expected) in actual
                    .support_witnesses
                    .iter()
                    .zip(&expected.support_witnesses)
                {
                    assert_witness_bits(actual, expected);
                }
            }
            (None, None) => {}
            _ => panic!("planar bounds presence changed"),
        }
    }

    fn assert_prepared_bits(actual: &PreparedOrientedBounds, expected: &PreparedOrientedBounds) {
        assert_eq!(
            actual.anchor.map(f64::to_bits),
            expected.anchor.map(f64::to_bits)
        );
        assert_eq!(
            actual.covariance.map(|row| row.map(f64::to_bits)),
            expected.covariance.map(|row| row.map(f64::to_bits))
        );
        assert_eq!(actual.dimension, expected.dimension);
        assert_eq!(
            actual.planar_normal.map(|normal| normal.map(f64::to_bits)),
            expected
                .planar_normal
                .map(|normal| normal.map(f64::to_bits))
        );
        assert_eq!(actual.base_storage_bytes(), expected.base_storage_bytes());
        assert_order(
            &actual.points,
            &actual.sorted_indices,
            &expected.sorted_indices,
            false,
        );
    }

    #[test]
    fn rich_pca_aabb_and_hull_outputs_match_old_preparation_at_4096() {
        // Only 64 distinct points keep hull work bounded; all 4096 retained
        // observations still contribute to covariance and source witnesses.
        for planar in [true, false] {
            let unique: Vec<_> = (0..64)
                .map(|index| {
                    let x = index as f32 - 32.0;
                    let y = ((index * index + 3 * index) % 23) as f32 - 11.0;
                    let z = if planar {
                        x + y
                    } else {
                        ((index * 7) % 13) as f32 - 6.0
                    };
                    [x, y, z]
                })
                .collect();
            let points: Vec<_> = (0..4096).map(|index| unique[(index * 37) % 64]).collect();
            assert!(has_diverse_x_prefix(&points, &identity(points.len())));
            for input in variants(&points) {
                let expected = prepared_with_order(&input, old_order(&input));
                assert_eq!(
                    expected.dimension,
                    if planar {
                        BoundsDimension::Planar
                    } else {
                        BoundsDimension::Solid
                    }
                );
                let mut trial_order = identity(input.len());
                assert!(try_sort(&input, &mut trial_order));
                let trial = prepared_with_order(&input, trial_order);
                // This also covers the real dispatch after the parent hooks it;
                // before that hook, the explicit trial above is not vacuous.
                let production = PreparedOrientedBounds::from_points(&input).unwrap();
                for actual in [&trial, &production] {
                    assert_prepared_bits(actual, &expected);
                    for method in [
                        BoundsMethod::PrincipalAxes,
                        BoundsMethod::AxisAligned,
                        BoundsMethod::HullFacetFrames(FacetFrameOptions {
                            execution: FacetFrameExecution::Serial,
                            ..FacetFrameOptions::default()
                        }),
                    ] {
                        assert_box_bits(
                            &actual.bounds(method).unwrap(),
                            &expected.bounds(method).unwrap(),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rich_mixed_zero_fallback_preserves_affine_state_and_source_witnesses() {
        for planar in [true, false] {
            let mut unique: Vec<_> = (0..62)
                .map(|index| {
                    let x = -(index as f32) - 1.0;
                    let y = (index % 7) as f32;
                    [x, y, if planar { x + y } else { (index % 11) as f32 }]
                })
                .collect();
            unique.extend([[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]]);
            let points: Vec<_> = (0..4096).map(|index| unique[(index * 37) % 64]).collect();
            for input in variants(&points) {
                let mut trial_order = identity(input.len());
                assert!(!try_sort(&input, &mut trial_order));
                assert_eq!(trial_order, identity(input.len()));
                old_sort(&input, &mut trial_order);
                let expected = prepared_with_order(&input, old_order(&input));
                let trial = prepared_with_order(&input, trial_order);
                let production = PreparedOrientedBounds::from_points(&input).unwrap();
                for actual in [&trial, &production] {
                    assert_prepared_bits(actual, &expected);
                    assert_eq!(actual.sorted_indices, expected.sorted_indices);
                    for method in [
                        BoundsMethod::PrincipalAxes,
                        BoundsMethod::AxisAligned,
                        BoundsMethod::HullFacetFrames(FacetFrameOptions {
                            execution: FacetFrameExecution::Serial,
                            ..FacetFrameOptions::default()
                        }),
                    ] {
                        assert_box_bits(
                            &actual.bounds(method).unwrap(),
                            &expected.bounds(method).unwrap(),
                        );
                    }
                }
            }
        }
    }
}
