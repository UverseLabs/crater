//! Private primitive only. No PCA/public wiring. No historical-bit equivalence claim.
//! Terms are finite binary64; count <= u32::MAX; final rounding is nearest-even.
const LIMBS: usize = 34;
const FRACTION: u64 = (1_u64 << 52) - 1;
const SIGN: u64 = 1_u64 << 63;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExactSum {
    positive: [u64; LIMBS],
    negative: [u64; LIMBS],
    count: u32,
    positive_zero: bool,
    negative_zero: bool,
    nonzero: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SumError {
    NonFinite,
    CountLimit,
}

impl Default for ExactSum {
    fn default() -> Self {
        Self {
            positive: [0; LIMBS],
            negative: [0; LIMBS],
            count: 0,
            positive_zero: false,
            negative_zero: false,
            nonzero: false,
        }
    }
}

impl ExactSum {
    pub(super) fn push(&mut self, value: f64) -> Result<(), SumError> {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        if exponent == 0x7ff {
            return Err(SumError::NonFinite);
        }
        let next_count = self.count.checked_add(1).ok_or(SumError::CountLimit)?;
        let fraction = bits & FRACTION;
        if exponent == 0 && fraction == 0 {
            self.negative_zero |= bits & SIGN != 0;
            self.positive_zero |= bits & SIGN == 0;
        } else {
            let mantissa = if exponent == 0 {
                fraction
            } else {
                fraction | (1 << 52)
            };
            let shift = exponent.saturating_sub(1);
            let bank = if bits & SIGN == 0 {
                &mut self.positive
            } else {
                &mut self.negative
            };
            let word = shift / 64;
            let offset = shift % 64;
            add_word(bank, word, mantissa << offset);
            if offset != 0 {
                add_word(bank, word + 1, mantissa >> (64 - offset));
            }
            self.nonzero = true;
        }
        self.count = next_count;
        Ok(())
    }

    pub(super) fn round(&self) -> f64 {
        let ordering = self.positive.iter().rev().cmp(self.negative.iter().rev());
        if ordering == std::cmp::Ordering::Equal {
            // Explicit permutation-invariant zero rule: exact nonzero cancellation
            // and mixed/positive zero => +0; a nonempty all-negative-zero sum => -0.
            return f64::from_bits(
                if !self.nonzero && self.negative_zero && !self.positive_zero {
                    SIGN
                } else {
                    0
                },
            );
        }
        let (large, small, sign) = if ordering == std::cmp::Ordering::Greater {
            (&self.positive, &self.negative, 0)
        } else {
            (&self.negative, &self.positive, SIGN)
        };
        let magnitude = subtract(large, small);
        let word = magnitude.iter().rposition(|&word| word != 0).unwrap();
        let mut highest = word * 64 + 63 - magnitude[word].leading_zeros() as usize;
        if highest < 52 {
            return f64::from_bits(sign | magnitude[0]);
        }
        let discard = highest - 52;
        let mut significand = window(&magnitude, discard) & ((1_u64 << 53) - 1);
        if discard != 0 {
            let guard = bit(&magnitude, discard - 1);
            let sticky = any_below(&magnitude, discard - 1);
            if guard && (sticky || significand & 1 != 0) {
                significand += 1;
            }
        }
        if significand == 1_u64 << 53 {
            significand >>= 1;
            highest += 1;
        }
        let exponent = highest - 51;
        if exponent >= 0x7ff {
            return f64::from_bits(sign | 0x7ff0_0000_0000_0000);
        }
        f64::from_bits(sign | ((exponent as u64) << 52) | (significand & FRACTION))
    }
}

fn add_word(bank: &mut [u64; LIMBS], mut word: usize, mut value: u64) {
    while value != 0 {
        // Every finite f64 in 2^-1074 units is <2^2098; N<2^32 gives
        // each nonnegative bank <2^2130, below 34*64=2176 bits. No overflow.
        let (sum, carry) = bank[word].overflowing_add(value);
        bank[word] = sum;
        word += 1;
        value = u64::from(carry);
    }
}

fn subtract(large: &[u64; LIMBS], small: &[u64; LIMBS]) -> [u64; LIMBS] {
    let mut result = [0; LIMBS];
    let mut borrow = false;
    for index in 0..LIMBS {
        let (difference, first_borrow) = large[index].overflowing_sub(small[index]);
        let (difference, second_borrow) = difference.overflowing_sub(u64::from(borrow));
        result[index] = difference;
        borrow = first_borrow || second_borrow;
    }
    debug_assert!(!borrow);
    result
}

fn window(words: &[u64; LIMBS], start: usize) -> u64 {
    let word = start / 64;
    let offset = start % 64;
    let low = words[word] >> offset;
    if offset == 0 || word + 1 == LIMBS {
        low
    } else {
        low | (words[word + 1] << (64 - offset))
    }
}
fn bit(words: &[u64; LIMBS], index: usize) -> bool {
    words[index / 64] & (1_u64 << (index % 64)) != 0
}
fn any_below(words: &[u64; LIMBS], end: usize) -> bool {
    let whole = end / 64;
    words[..whole].iter().any(|&word| word != 0)
        || (!end.is_multiple_of(64) && words[whole] & ((1_u64 << (end % 64)) - 1) != 0)
}

#[cfg(test)]
#[path = "oriented_bounds_centered_exact_sum_tests.rs"]
mod tests;
