use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

pub(crate) type FastMap<K, V> = HashMap<K, V, MixedU64BuildHasher>;
pub(crate) type U64Map<V> = FastMap<u64, V>;

pub(crate) fn fast_map_with_capacity<K, V>(capacity: usize) -> FastMap<K, V> {
    HashMap::with_capacity_and_hasher(capacity, MixedU64BuildHasher::default())
}

pub(crate) fn u64_map_with_capacity<V>(capacity: usize) -> U64Map<V> {
    fast_map_with_capacity(capacity)
}

pub(crate) const fn unordered_edge_key(a: u32, b: u32) -> u64 {
    let (low, high) = if a < b { (a, b) } else { (b, a) };
    ((low as u64) << 32) | high as u64
}

/// A randomized one-word hasher for packed internal integer identities. The
/// multiply-rotate integer path preserves all information from a single u64
/// while avoiding both raw-identity clustering and a two-round finalizer. The
/// byte fallback retains the stronger avalanche used for non-integer keys.
#[derive(Clone)]
pub(crate) struct MixedU64BuildHasher {
    seed: u64,
}

impl Default for MixedU64BuildHasher {
    fn default() -> Self {
        let mut seeder = RandomState::new().build_hasher();
        seeder.write_u64(0x424f_4f4c_434f_4d50);
        Self {
            seed: seeder.finish(),
        }
    }
}

impl BuildHasher for MixedU64BuildHasher {
    type Hasher = MixedU64Hasher;

    fn build_hasher(&self) -> Self::Hasher {
        MixedU64Hasher { state: self.seed }
    }
}

pub(crate) struct MixedU64Hasher {
    state: u64,
}

impl Hasher for MixedU64Hasher {
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut value = 0xcbf2_9ce4_8422_2325_u64;
        for &byte in bytes {
            value ^= u64::from(byte);
            value = value.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.state = mix(self.state ^ value ^ bytes.len() as u64);
    }

    fn write_u64(&mut self, value: u64) {
        self.state = (self.state.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_i64(&mut self, value: i64) {
        self.write_u64(value as u64);
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_i32(&mut self, value: i32) {
        self.write_u64(value as u64);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_isize(&mut self, value: isize) {
        self.write_u64(value as u64);
    }
}

const fn mix(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::{fast_map_with_capacity, u64_map_with_capacity, unordered_edge_key};

    #[test]
    fn edge_identity_is_order_independent_and_collision_free_for_endpoints() {
        assert_eq!(unordered_edge_key(7, 19), unordered_edge_key(19, 7));
        assert_ne!(unordered_edge_key(7, 19), unordered_edge_key(7, 20));
        let mut map = u64_map_with_capacity(2);
        map.insert(unordered_edge_key(7, 19), "first");
        map.insert(unordered_edge_key(7, 20), "second");
        assert_eq!(map[&unordered_edge_key(19, 7)], "first");
    }

    #[test]
    fn tuple_hashing_uses_every_integer_component() {
        let mut map = fast_map_with_capacity(3);
        map.insert((7_i64, 11_i64, 13_i64), "xyz");
        map.insert((8_i64, 11_i64, 13_i64), "Xyz");
        map.insert((7_i64, 12_i64, 13_i64), "xYz");
        assert_eq!(map[&(7, 11, 13)], "xyz");
        assert_eq!(map[&(8, 11, 13)], "Xyz");
        assert_eq!(map[&(7, 12, 13)], "xYz");
    }
}
