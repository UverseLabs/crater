//! Controlled preparation-sort trial; the parent owns dispatch and validation.
//!
//! The caller supplies identity indices after finite-coordinate/u32-count checks.
//! On success all indices are decoded and their coordinate BIT sequence matches
//! the original comparator. Only bit-identical duplicate points may exchange
//! private indices; public witnesses still select the lowest source index.
//! Mixed signed-zero equivalence classes return false with identity restored,
//! so the parent's fallback sees exactly the original unstable-sort input.
//!
//! Temporary storage is one initialized Vec<usize>: 8*N bytes on 64-bit, plus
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
    scratch.resize(count, 0);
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
fn try_sort_with(
    points: &[[f32; 3]],
    indices: &mut [usize],
    make_scratch: impl FnOnce(usize) -> Option<Vec<usize>>,
) -> bool {
    let Some(mut scratch) = make_scratch(indices.len()) else {
        return false;
    };
    // Even a malformed injected allocator must fail before encoding indices.
    if scratch.len() != indices.len() {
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
        if pass % 2 == 0 {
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
