//! Fixed 32-ray current-head scheduler draft. No dense node-index scratch,
//! allocation, quadratic largest-group search, tombstones or timing.

#[derive(Clone, Copy, Default)]
struct Entry {
    node: u32,
    rays: u32,
}

pub(super) struct HeadGroups {
    entries: [Entry; 64],
    heads: [u32; 32],
    active: u32,
    by_size: [u32; 33],
    nonempty_sizes: u64,
}

impl Default for HeadGroups {
    fn default() -> Self {
        Self {
            entries: [Entry::default(); 64],
            heads: [0; 32],
            active: 0,
            by_size: [0; 33],
            nonempty_sizes: 0,
        }
    }
}

impl HeadGroups {
    fn hash(node: u32) -> usize {
        (node.wrapping_mul(0x9e37_79b9) >> 26) as usize
    }

    fn slot(&self, node: u32) -> usize {
        let mut slot = Self::hash(node);
        for _ in 0..64 {
            let entry = self.entries[slot];
            if entry.rays == 0 || entry.node == node {
                return slot;
            }
            slot = (slot + 1) & 63;
        }
        panic!("at most 32 live head keys fit the 64-slot scheduler");
    }

    fn unmark(&mut self, mask: u32) {
        if mask == 0 {
            return;
        }
        let size = mask.count_ones() as usize;
        let anchor = 1_u32 << mask.trailing_zeros();
        debug_assert_ne!(self.by_size[size] & anchor, 0);
        self.by_size[size] &= !anchor;
        if self.by_size[size] == 0 {
            self.nonempty_sizes &= !(1_u64 << size);
        }
    }

    fn mark(&mut self, mask: u32) {
        debug_assert_ne!(mask, 0);
        let size = mask.count_ones() as usize;
        self.by_size[size] |= 1_u32 << mask.trailing_zeros();
        self.nonempty_sizes |= 1_u64 << size;
    }

    pub(super) fn insert(&mut self, ray: usize, node: u32) {
        assert!(ray < 32);
        let bit = 1_u32 << ray;
        debug_assert_eq!(self.active & bit, 0, "a ray owns exactly one pending head");
        let slot = self.slot(node);
        let old = self.entries[slot].rays;
        self.unmark(old);
        let new = old | bit;
        self.entries[slot] = Entry { node, rays: new };
        self.heads[ray] = node;
        self.active |= bit;
        self.mark(new);
    }

    fn erase_slot(&mut self, slot: usize) {
        let mut hole = slot;
        self.entries[hole] = Entry::default();
        let mut scan = (hole + 1) & 63;
        while self.entries[scan].rays != 0 {
            let home = Self::hash(self.entries[scan].node);
            if ((hole + 64 - home) & 63) < ((scan + 64 - home) & 63) {
                self.entries[hole] = self.entries[scan];
                self.entries[scan] = Entry::default();
                hole = scan;
            }
            scan = (scan + 1) & 63;
        }
    }

    pub(super) fn take(&mut self) -> Option<(u32, u32)> {
        if self.nonempty_sizes == 0 {
            return None;
        }
        let size = 63 - self.nonempty_sizes.leading_zeros() as usize;
        let anchor = self.by_size[size].trailing_zeros() as usize;
        let node = self.heads[anchor];
        let slot = self.slot(node);
        let rays = self.entries[slot].rays;
        debug_assert_eq!(rays.count_ones() as usize, size);
        debug_assert_eq!(rays.trailing_zeros() as usize, anchor);
        self.unmark(rays);
        self.active &= !rays;
        self.erase_slot(slot);
        Some((node, rays))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(groups: &HeadGroups) {
        let mut active = 0_u32;
        let mut buckets = [0_u32; 33];
        for entry in groups.entries {
            if entry.rays == 0 {
                continue;
            }
            assert_eq!(active & entry.rays, 0);
            active |= entry.rays;
            assert_eq!(groups.entries[groups.slot(entry.node)].rays, entry.rays);
            buckets[entry.rays.count_ones() as usize] |= 1 << entry.rays.trailing_zeros();
            let mut rays = entry.rays;
            while rays != 0 {
                let ordinal = rays.trailing_zeros() as usize;
                rays &= rays - 1;
                assert_eq!(groups.heads[ordinal], entry.node);
            }
        }
        assert_eq!(groups.active, active);
        assert_eq!(groups.by_size, buckets);
        let mut nonempty = 0_u64;
        for (size, bucket) in buckets.into_iter().enumerate() {
            if bucket != 0 {
                nonempty |= 1 << size;
            }
        }
        assert_eq!(groups.nonempty_sizes, nonempty);
    }

    fn replay(sequences: &[Vec<u32>]) {
        assert!(sequences.len() <= 32);
        let mut groups = HeadGroups::default();
        let mut positions = vec![0; sequences.len()];
        for (ordinal, sequence) in sequences.iter().enumerate() {
            if let Some(&node) = sequence.first() {
                groups.insert(ordinal, node);
            }
        }
        loop {
            check(&groups);
            // Independent original O(N^2) policy, only in the proof oracle.
            let mut expected: Option<(u32, u32)> = None;
            for (ordinal, sequence) in sequences.iter().enumerate() {
                let Some(&node) = sequence.get(positions[ordinal]) else {
                    continue;
                };
                let mut mask = 0_u32;
                for (other, sequence) in sequences.iter().enumerate() {
                    if sequence.get(positions[other]) == Some(&node) {
                        mask |= 1 << other;
                    }
                }
                if expected.is_none_or(|(_, best)| mask.count_ones() > best.count_ones()) {
                    expected = Some((node, mask));
                }
            }
            let actual = groups.take();
            assert_eq!(actual, expected);
            let Some((_, mut mask)) = actual else {
                break;
            };
            while mask != 0 {
                let ordinal = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                positions[ordinal] += 1;
                if let Some(&next) = sequences[ordinal].get(positions[ordinal]) {
                    groups.insert(ordinal, next);
                    check(&groups);
                }
            }
        }
        for (sequence, position) in sequences.iter().zip(positions) {
            assert_eq!(sequence.len(), position);
        }
    }

    #[test]
    fn exact_largest_group_and_earliest_ordinal_without_quadratic_selection() {
        replay(&[]);
        replay(&[vec![0, 1, 2], vec![0, 2, 1], vec![], vec![0, 1, u32::MAX]]);
        let colliding: Vec<_> = (0..20_000_u32)
            .filter(|&node| HeadGroups::hash(node) == 63)
            .take(32)
            .collect();
        assert_eq!(colliding.len(), 32);
        replay(
            &(0..32)
                .map(|ray| (0..40).map(|step| colliding[(ray + step) % 32]).collect())
                .collect::<Vec<_>>(),
        );
        let mut seed = 0xd03a_956c_u32;
        for count in 0..=32 {
            let sequences: Vec<_> = (0..count)
                .map(|ray| {
                    (0..(ray % 7 + 19))
                        .map(|_| {
                            seed ^= seed << 13;
                            seed ^= seed >> 17;
                            seed ^= seed << 5;
                            if ray % 2 == 0 { seed & 15 } else { seed }
                        })
                        .collect()
                })
                .collect();
            replay(&sequences);
        }
    }
}
