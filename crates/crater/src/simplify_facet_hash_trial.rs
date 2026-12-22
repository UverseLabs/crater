//! Indexed-facet hashing experiment. Full keys/equality are unchanged.
use crate::fast_hash::{MixedU64BuildHasher, MixedU64Hasher};
use std::hash::{BuildHasher, Hasher};

#[derive(Clone, Default)]
pub(super) struct FacetBuildHasher(MixedU64BuildHasher);

pub(super) struct FacetHasher(MixedU64Hasher);

impl BuildHasher for FacetBuildHasher {
    type Hasher = FacetHasher;
    fn build_hasher(&self) -> FacetHasher {
        FacetHasher(self.0.build_hasher())
    }
}

impl Hasher for FacetHasher {
    fn finish(&self) -> u64 {
        self.0.finish()
    }
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() == 12 {
            // Safe unaligned decoding. A hash is not an identity: HashMap keeps
            // all three u32s and resolves collisions with original key equality.
            self.0
                .write_u64(u64::from_ne_bytes(bytes[..8].try_into().unwrap()));
            self.0
                .write_u32(u32::from_ne_bytes(bytes[8..].try_into().unwrap()));
        } else {
            self.0.write(bytes);
        }
    }
    fn write_usize(&mut self, value: usize) {
        self.0.write_usize(value);
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::hash::Hash;

    #[derive(Default)]
    struct Trace {
        lengths: Vec<usize>,
        prefixes: Vec<usize>,
    }
    impl Hasher for Trace {
        fn finish(&self) -> u64 {
            0
        }
        fn write(&mut self, bytes: &[u8]) {
            self.lengths.push(bytes.len());
        }
        fn write_usize(&mut self, value: usize) {
            self.prefixes.push(value);
        }
    }

    #[test]
    fn actual_array_payload_and_specialized_updates_are_observed() {
        let key = [0_u32, 17, u32::MAX];
        let mut trace = Trace::default();
        key.hash(&mut trace);
        // This probes this standard-library implementation, not a portable
        // promise. Other payload lengths remain supported by the fallback.
        assert_eq!(trace.prefixes, [3]);
        assert_eq!(trace.lengths, [12]);
        let builder = FacetBuildHasher::default();
        let actual = builder.hash_one(key);
        let mut explicit = builder.0.build_hasher();
        explicit.write_usize(3);
        let bytes: Vec<_> = key.into_iter().flat_map(u32::to_ne_bytes).collect();
        explicit.write_u64(u64::from_ne_bytes(bytes[..8].try_into().unwrap()));
        explicit.write_u32(u32::from_ne_bytes(bytes[8..].try_into().unwrap()));
        assert_eq!(actual, explicit.finish());
        assert_eq!(builder.hash_one(key), builder.clone().hash_one(key));
        for count in [0, 1, 4, 8, 11, 13, 24, 64] {
            let bytes = vec![0xa7; count];
            let mut a = builder.build_hasher();
            let mut b = builder.0.build_hasher();
            a.write(&bytes);
            b.write(&bytes);
            assert_eq!(a.finish(), b.finish());
        }
    }

    #[derive(Clone, Default)]
    pub(crate) struct ConstantBuilder;
    pub(crate) struct ConstantHasher;
    impl BuildHasher for ConstantBuilder {
        type Hasher = ConstantHasher;
        fn build_hasher(&self) -> ConstantHasher {
            ConstantHasher
        }
    }
    impl Hasher for ConstantHasher {
        fn finish(&self) -> u64 {
            0
        }
        fn write(&mut self, _: &[u8]) {}
    }

    fn exercise<S: BuildHasher + Default>() {
        let mut original = HashMap::<[u32; 3], Vec<usize>>::new();
        let mut candidate = HashMap::<[u32; 3], Vec<usize>, S>::with_hasher(S::default());
        let mut keys = vec![
            [0, 0, 0],
            [u32::MAX; 3],
            [0, 17, u32::MAX],
            [u32::MAX, 0, 17],
            [17, u32::MAX, 0],
        ];
        for axis in 0..3 {
            for bit in 0..32 {
                let mut key = [7, 11, 13];
                key[axis] ^= 1 << bit;
                keys.push(key);
            }
        }
        for index in 0..4096_u32 {
            keys.push([index, index.wrapping_mul(65537), index.rotate_left(17)]);
        }
        for (index, &key) in keys.iter().enumerate() {
            original.entry(key).or_default().push(index);
            candidate.entry(key).or_default().push(index);
            if index % 7 == 0 {
                original.entry(key).or_default().push(index + 1);
                candidate.entry(key).or_default().push(index + 1);
            }
        }
        assert_eq!(original.len(), candidate.len());
        for &key in &keys {
            assert_eq!(original.get(&key), candidate.get(&key));
        }
        for &key in keys.iter().step_by(3) {
            assert_eq!(original.remove(&key), candidate.remove(&key));
        }
        for (index, &key) in keys.iter().rev().enumerate() {
            original.entry(key).or_default().push(index + 9000);
            candidate.entry(key).or_default().push(index + 9000);
        }
        assert_eq!(original.len(), candidate.len());
        for key in &keys {
            assert_eq!(original.get(key), candidate.get(key));
        }
    }

    #[test]
    fn complete_triplet_keys_growth_removal_reinsertion_and_collisions_keep_rows() {
        for _ in 0..4 {
            exercise::<FacetBuildHasher>();
        }
        exercise::<ConstantBuilder>();
    }
}
