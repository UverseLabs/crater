//! Test-only scratch-free sorting candidate. Production reduction paths are unchanged.
use super::{compare_points, normalized_bits};

const INDEX_MASK: usize = u32::MAX as usize;
const LEAF_SIZE: usize = 16;

#[path = "oriented_bounds_msd_tests.rs"]
mod rich_tests;

#[derive(Default, Debug)]
pub(super) struct Stats {
    pub(super) ranges: usize,
    pub(super) scanned: usize,
    pub(super) swaps: usize,
    pub(super) comparisons: usize,
    pub(super) maximum_depth: usize,
    pub(super) mixed_zero_fallback: bool,
}

pub(super) fn try_sort(points: &[[f32; 3]], indices: &mut [usize]) -> (bool, Stats) {
    debug_assert_eq!(points.len(), indices.len());
    debug_assert!(points.len() <= u32::MAX as usize);
    debug_assert!(points.iter().flatten().all(|v| v.is_finite()));
    debug_assert!(indices.iter().enumerate().all(|(i, &v)| i == v));
    let mut stats = Stats::default();
    for index in indices.iter_mut() {
        *index |= (normalized_bits(points[*index][0]) as usize) << 32;
    }
    partition(points, indices, 0, &mut stats);
    let mixed_zero = indices.windows(2).any(|pair| {
        let a = points[pair[0] & INDEX_MASK];
        let b = points[pair[1] & INDEX_MASK];
        a == b && a.map(f32::to_bits) != b.map(f32::to_bits)
    });
    if mixed_zero {
        for (i, index) in indices.iter_mut().enumerate() {
            *index = i;
        }
        stats.mixed_zero_fallback = true;
        return (false, stats);
    }
    for index in indices {
        *index &= INDEX_MASK;
    }
    (true, stats)
}

fn leaf(points: &[[f32; 3]], entries: &mut [usize], stats: &mut Stats) {
    entries.sort_unstable_by(|&a, &b| {
        stats.comparisons += 1;
        compare_points(points[a & INDEX_MASK], points[b & INDEX_MASK])
    });
}

fn partition(points: &[[f32; 3]], entries: &mut [usize], depth: usize, stats: &mut Stats) {
    stats.ranges += 1;
    stats.maximum_depth = stats.maximum_depth.max(depth);
    debug_assert!(depth <= 8);
    if entries.len() <= LEAF_SIZE {
        leaf(points, entries, stats);
        return;
    }
    let first = (entries[0] >> 32) as u32;
    let different = entries
        .iter()
        .fold(0_u32, |bits, &entry| bits | ((entry >> 32) as u32 ^ first));
    stats.scanned += entries.len();
    if different == 0 {
        leaf(points, entries, stats);
        return;
    }
    let shift = (31 - different.leading_zeros()) & !3;
    let bucket = |entry: usize| (entry >> (32 + shift)) & 15;
    let mut counts = [0_usize; 16];
    for &entry in entries.iter() {
        counts[bucket(entry)] += 1;
    }
    stats.scanned += entries.len();
    let mut starts = [0_usize; 16];
    let mut ends = [0_usize; 16];
    let mut offset = 0;
    for i in 0..16 {
        starts[i] = offset;
        offset += counts[i];
        ends[i] = offset;
    }
    debug_assert_eq!(offset, entries.len());
    let mut next = starts;
    for i in 0..16 {
        while next[i] < ends[i] {
            let target = bucket(entries[next[i]]);
            if target == i {
                next[i] += 1;
            } else {
                debug_assert!(next[target] < ends[target]);
                entries.swap(next[i], next[target]);
                next[target] += 1;
                stats.swaps += 1;
            }
        }
    }
    for i in 0..16 {
        if counts[i] > 1 {
            partition(points, &mut entries[starts[i]..ends[i]], depth + 1, stats);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_partition_preserves_full_coordinate_order_and_permutation() {
        for count in [0, 1, 15, 16, 17, 31, 32, 255, 256, 257, 4095, 4096, 4097] {
            let points: Vec<_> = (0..count)
                .map(|i| [((i * 2053) % count) as f32, (i % 11) as f32, (i % 7) as f32])
                .collect();
            let mut expected: Vec<_> = (0..count).collect();
            expected.sort_unstable_by(|&a, &b| compare_points(points[a], points[b]));
            let mut actual: Vec<_> = (0..count).collect();
            let pointer = actual.as_ptr();
            let capacity = actual.capacity();
            let (success, stats) = try_sort(&points, &mut actual);
            assert!(success);
            assert_eq!(actual.as_ptr(), pointer);
            assert_eq!(actual.capacity(), capacity);
            assert!(stats.maximum_depth <= 8);
            assert!(!stats.mixed_zero_fallback);
            let bits = |indices: &[usize]| {
                indices
                    .iter()
                    .map(|&i| points[i].map(f32::to_bits))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&actual), bits(&expected));
            actual.sort_unstable();
            assert_eq!(actual, (0..count).collect::<Vec<_>>());
        }
    }
}
