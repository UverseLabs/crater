//! Exact fixed-policy bit interleaving; no geometry rounding or ray mutation.

const fn byte_table() -> [u64; 256] {
    let mut table = [0_u64; 256];
    let mut value = 0;
    while value < 256 {
        let mut bit = 0;
        while bit < 8 {
            table[value] |= (((value >> bit) & 1) as u64) << (6 * bit);
            bit += 1;
        }
        value += 1;
    }
    table
}

const DILATE: [u64; 256] = byte_table();

#[inline]
pub(super) fn interleave(words: [u16; 6]) -> u128 {
    let mut key = 0_u128;
    for (coordinate, word) in words.into_iter().enumerate() {
        let spread = u128::from(DILATE[usize::from(word & 255)])
            | (u128::from(DILATE[usize::from(word >> 8)]) << 48);
        key |= spread << (5 - coordinate);
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    fn literal(words: [u16; 6]) -> u128 {
        let mut key = 0;
        for bit in (0..16).rev() {
            for word in words {
                key = (key << 1) | u128::from((word >> bit) & 1);
            }
        }
        key
    }

    #[test]
    fn all_coordinate_words_preserve_frozen_96_bit_policy() {
        for coordinate in 0..6 {
            for word in 0..=u16::MAX {
                let mut words = [0; 6];
                words[coordinate] = word;
                assert_eq!(interleave(words), literal(words));
            }
        }
        assert_eq!(interleave([u16::MAX; 6]), (1_u128 << 96) - 1);
        let mut seed = 0x8137_01d5_u32;
        for _ in 0..4_096 {
            let words = std::array::from_fn(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u16
            });
            assert_eq!(interleave(words), literal(words));
        }
    }
}
