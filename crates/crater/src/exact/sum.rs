//! Exact, order-independent summation of `f64` values.
//!
//! [`ExactSum`] is a fixed-point accumulator that covers every finite `f64`:
//! the value is an integer multiple of 2^-1074 (the smallest subnormal), held
//! as 32-bit digits in `i64` limbs (carry-save, so an addition never
//! propagates a carry). Adding a value touches at most three limbs and is
//! error free; [`ExactSum::value`] rounds the exact sum once, to nearest with
//! ties to even. The result therefore depends only on the multiset of the
//! added values: not on their order, on how they were split between
//! accumulators that are later [merged](ExactSum::merge), or on whether a
//! value was added and later [subtracted](ExactSum::sub) again.
//!
//! This is what makes a certified Boolean report's signed volume equal the
//! full audit's bit for bit (`benchmarks/reports/EXACT_BOOLEAN_DESIGN.md`, Section
//! 25): both sum the same per-triangle terms, in different orders and
//! threads.

/// Bits per limb digit.
const DIGIT_BITS: u32 = 32;
const DIGIT_MASK: i64 = (1 << DIGIT_BITS) - 1;
/// Bit 0 is 2^-1074. A finite `f64` occupies bits below 1024 + 1074 = 2098;
/// 64 more bits leave room for 2^63 additions without leaving the top limb.
const LIMBS: usize = (2098_usize + 64).div_ceil(DIGIT_BITS as usize);
/// Additions between two carry normalizations: every limb then stays below
/// `PENDING_LIMIT * 2^32 + 2^32` in magnitude, far from `i64::MAX`. Unit
/// tests normalize far more often, so they reach that path.
const PENDING_LIMIT: u32 = if cfg!(test) { 1 << 10 } else { 1 << 29 };

/// Exact sum of `f64` values (see the module documentation).
#[derive(Clone)]
pub(crate) struct ExactSum {
    limbs: [i64; LIMBS],
    /// Additions since the last normalization.
    pending: u32,
    /// Plain `f64` sum of the non-finite values (NaN, +-inf), if any.
    special: Option<f64>,
}

impl Default for ExactSum {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ExactSum {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "ExactSum({:e})", self.value())
    }
}

impl ExactSum {
    pub(crate) const fn new() -> Self {
        Self {
            limbs: [0; LIMBS],
            pending: 0,
            special: None,
        }
    }

    /// Adds `value` exactly.
    #[inline]
    pub(crate) fn add(&mut self, value: f64) {
        self.accumulate(value, false);
    }

    /// Subtracts `value` exactly.
    #[cfg(test)]
    #[inline]
    pub(crate) fn sub(&mut self, value: f64) {
        self.accumulate(value, true);
    }

    #[inline]
    fn accumulate(&mut self, value: f64, negate: bool) {
        let bits = value.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as u32;
        if biased == 0x7ff {
            let value = if negate { -value } else { value };
            self.special = Some(self.special.map_or(value, |special| special + value));
            return;
        }
        let mut mantissa = bits & ((1_u64 << 52) - 1);
        // Normal numbers: hidden bit; the value is mantissa * 2^(biased - 1075),
        // so its lowest bit is bit (biased - 1) of the accumulator. Subnormals
        // share the scale of biased exponent 1.
        let offset = if biased == 0 {
            0
        } else {
            mantissa |= 1_u64 << 52;
            biased - 1
        };
        let limb = (offset / DIGIT_BITS) as usize;
        let wide = u128::from(mantissa) << (offset % DIGIT_BITS);
        // All-ones when the contribution is negative: `x ^ s - s` negates.
        let sign = (((bits >> 63) != 0) != negate) as i64;
        let sign = -sign;
        let digit = |shift: u32| ((((wide >> shift) as u64) as i64 & DIGIT_MASK) ^ sign) - sign;
        self.limbs[limb] += digit(0);
        self.limbs[limb + 1] += digit(DIGIT_BITS);
        self.limbs[limb + 2] += digit(2 * DIGIT_BITS);
        self.pending += 1;
        if self.pending >= PENDING_LIMIT {
            self.normalize();
        }
    }

    /// Adds every value of `other` (as if each had been added here).
    #[cfg_attr(
        all(target_arch = "wasm32", not(feature = "wasm-threads")),
        allow(dead_code)
    )]
    pub(crate) fn merge(&mut self, other: &Self) {
        if self.pending.saturating_add(other.pending) >= PENDING_LIMIT {
            self.normalize();
            let mut other = other.clone();
            other.normalize();
            self.add_limbs(&other);
        } else {
            self.add_limbs(other);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(feature = "wasm-threads")),
        allow(dead_code)
    )]
    fn add_limbs(&mut self, other: &Self) {
        for (limb, &value) in self.limbs.iter_mut().zip(&other.limbs) {
            *limb += value;
        }
        self.pending += other.pending;
        if let Some(value) = other.special {
            self.special = Some(self.special.map_or(value, |special| special + value));
        }
    }

    /// Moves every carry up, so all limbs but the top one hold a digit in
    /// `[0, 2^32)` and the top limb carries the sign.
    fn normalize(&mut self) {
        for index in 0..LIMBS - 1 {
            let carry = self.limbs[index] >> DIGIT_BITS;
            self.limbs[index] -= carry << DIGIT_BITS;
            self.limbs[index + 1] += carry;
        }
        self.pending = 1;
    }

    /// The exact sum, rounded once to the nearest `f64` (ties to even). An
    /// exact zero is `+0.0`; a sum beyond the `f64` range is infinite; any
    /// NaN, or infinities of both signs, give NaN.
    pub(crate) fn value(&self) -> f64 {
        let mut limbs = self.limbs;
        let finite = Self::round(&mut limbs);
        match self.special {
            Some(special) => special + finite,
            None => finite,
        }
    }

    fn round(limbs: &mut [i64; LIMBS]) -> f64 {
        let normalize = |limbs: &mut [i64; LIMBS]| {
            for index in 0..LIMBS - 1 {
                let carry = limbs[index] >> DIGIT_BITS;
                limbs[index] -= carry << DIGIT_BITS;
                limbs[index + 1] += carry;
            }
        };
        normalize(limbs);
        let negative = limbs[LIMBS - 1] < 0;
        if negative {
            for limb in limbs.iter_mut() {
                *limb = -*limb;
            }
            normalize(limbs);
        }
        // Now every limb is a digit in [0, 2^32) (the top one included: the
        // magnitude stays below 2^(LIMBS * 32 - 1)).
        let Some(top) = limbs.iter().rposition(|&limb| limb != 0) else {
            return 0.0;
        };
        // The leading 96 bits (three digits) and whether anything below them
        // is nonzero.
        let digit = |index: usize| -> u128 {
            if index < LIMBS {
                limbs[index] as u64 as u128
            } else {
                0
            }
        };
        let low = top.saturating_sub(2);
        let window = if top >= 2 {
            (digit(top) << 64) | (digit(top - 1) << 32) | digit(top - 2)
        } else if top == 1 {
            (digit(1) << 32) | digit(0)
        } else {
            digit(0)
        };
        let sticky_below = limbs[..low].iter().any(|&limb| limb != 0);
        // Magnitude = window * 2^(32 * low) + (bits below), in units of
        // 2^-1074.
        let window_bits = 128 - window.leading_zeros();
        let magnitude = if window_bits <= 64 && low == 0 {
            // Below 2^64 units: exact integer, at most one rounding.
            let units = window as u64;
            if units < (1_u64 << 53) {
                // Exactly representable (subnormal or the lowest binades).
                units as f64 * f64::from_bits(1)
            } else {
                scale_units(units as f64, 0)
            }
        } else {
            let shift = window_bits.saturating_sub(64);
            let mut head = (window >> shift) as u64;
            let sticky = sticky_below || (window & ((1_u128 << shift) - 1)) != 0;
            // A sticky bit below the 53 kept bits and the rounding bit makes
            // the one conversion below round exactly as the full value would.
            head |= u64::from(sticky);
            scale_units(head as f64, i64::from(shift) + i64::from(DIGIT_BITS) * low as i64)
        };
        if negative { -magnitude } else { magnitude }
    }
}

/// `head * 2^(exponent - 1074)` for a normal `head >= 2^53` whose result is
/// normal or overflows: an exact change of exponent, or infinity.
fn scale_units(head: f64, exponent: i64) -> f64 {
    let bits = head.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64 + exponent - 1074;
    if biased >= 0x7ff {
        return f64::INFINITY;
    }
    debug_assert!(biased >= 1, "scaled sum must be normal");
    f64::from_bits((bits & ((1_u64 << 52) - 1)) | ((biased as u64) << 52))
}

#[cfg(test)]
mod tests {
    use super::ExactSum;
    use crate::exact::big::BigInt;

    fn sum(values: &[f64]) -> f64 {
        let mut total = ExactSum::new();
        for &value in values {
            total.add(value);
        }
        total.value()
    }

    /// Reference: the exact sum as a big integer in units of 2^-1074,
    /// rounded to nearest even bit by bit.
    fn reference(values: &[f64]) -> f64 {
        let mut total = BigInt::zero();
        for &value in values {
            let bits = value.to_bits();
            let biased = ((bits >> 52) & 0x7ff) as u32;
            let mut mantissa = bits & ((1_u64 << 52) - 1);
            let offset = if biased == 0 {
                0
            } else {
                mantissa |= 1 << 52;
                biased - 1
            };
            total = total.add_ref(&BigInt::from_u64_shifted(mantissa, offset, bits >> 63 != 0));
        }
        let negative = total.signum() < 0;
        let total = total.abs();
        let length = total.bit_len();
        if length == 0 {
            return 0.0;
        }
        let magnitude = if length <= 53 {
            let mut units = 0_u64;
            for bit in (0..length).rev() {
                units = (units << 1) | u64::from(total.bit(bit));
            }
            units as f64 * f64::from_bits(1)
        } else {
            let mut head = 0_u64;
            for bit in (length - 53..length).rev() {
                head = (head << 1) | u64::from(total.bit(bit));
            }
            let round = total.bit(length - 54);
            let sticky = (0..length - 54).any(|bit| total.bit(bit));
            if round && (sticky || head & 1 == 1) {
                head += 1;
            }
            // head * 2^(length - 53 - 1074), head <= 2^53.
            let exponent = length as i64 - 53 - 1074;
            let mut value = head as f64;
            let mut remaining = exponent;
            while remaining > 0 {
                let step = remaining.min(1000);
                value *= 2.0_f64.powi(step as i32);
                remaining -= step;
            }
            while remaining < 0 {
                let step = (-remaining).min(1000);
                value /= 2.0_f64.powi(step as i32);
                remaining += step;
            }
            value
        };
        if negative { -magnitude } else { magnitude }
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }

        /// A random finite value with a biased exponent field in `biased`
        /// (0 = subnormal, 2046 = the top binade).
        fn value(&mut self, biased: std::ops::Range<u64>) -> f64 {
            let span = biased.end - biased.start;
            let exponent = biased.start + self.next() % span;
            let mantissa = self.next() >> 12;
            let sign = self.next() & (1 << 63);
            f64::from_bits(sign | (exponent << 52) | mantissa)
        }
    }

    #[test]
    fn exact_sum_rounds_the_exact_value_once() {
        let one = 1.0_f64;
        let half_ulp = 2.0_f64.powi(-53);
        assert_eq!(sum(&[1.0e100, 1.0, -1.0e100]), 1.0);
        assert_eq!(sum(&[one, half_ulp]), 1.0, "tie to even");
        assert_eq!(sum(&[one, half_ulp, 2.0_f64.powi(-200)]), 1.0 + 2.0 * half_ulp);
        assert_eq!(sum(&[one + 2.0 * half_ulp, half_ulp]), 1.0 + 4.0 * half_ulp, "tie to even, up");
        assert_eq!(sum(&[-one, -half_ulp, -2.0_f64.powi(-200)]), -(1.0 + 2.0 * half_ulp));
        assert_eq!(sum(&[f64::from_bits(1); 3]), f64::from_bits(3));
        assert_eq!(sum(&[f64::MIN_POSITIVE, -f64::from_bits(1)]), f64::MIN_POSITIVE - f64::from_bits(1));
        assert_eq!(sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
        assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX]), f64::MAX);
        assert_eq!(sum(&[-f64::MAX, -f64::MAX]), f64::NEG_INFINITY);
        assert_eq!(sum(&[0.5, -0.5]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sum(&[-0.0, -0.0]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sum(&[]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sum(&[1.0, f64::INFINITY]), f64::INFINITY);
        assert!(sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(sum(&[f64::NAN, 1.0]).is_nan());
        let mut total = ExactSum::new();
        total.add(3.0);
        total.add(1.0e-300);
        total.sub(1.0e-300);
        assert_eq!(total.value(), 3.0);
    }

    /// The rounded sum equals the big-integer reference and does not
    /// depend on the order, the split between merged accumulators or
    /// additions undone by subtractions.
    #[test]
    fn exact_sum_is_order_independent_and_equals_the_reference() {
        let mut rng = Lcg(0x5eed_0f5);
        let ranges = [0..60, 963..1083, 993..1053, 1923..2047, 0..2047];
        for (case, range) in ranges.iter().cycle().take(40).enumerate() {
            let count = 1 + (rng.next() % 400) as usize;
            let mut values: Vec<f64> = (0..count).map(|_| rng.value(range.clone())).collect();
            if case % 4 == 1 {
                // Heavy cancellation: every value and its negation, plus one.
                let copy = values.clone();
                values.extend(copy.iter().map(|value| -value));
                values.push(rng.value(range.clone()));
            }
            let expected = reference(&values);
            let forward = sum(&values);
            assert_eq!(forward.to_bits(), expected.to_bits(), "case {case}: {forward:e} {expected:e}");
            let mut shuffled = values.clone();
            for index in (1..shuffled.len()).rev() {
                shuffled.swap(index, (rng.next() % (index as u64 + 1)) as usize);
            }
            assert_eq!(sum(&shuffled).to_bits(), expected.to_bits(), "case {case} shuffled");
            let split = (rng.next() % (values.len() as u64 + 1)) as usize;
            let mut left = ExactSum::new();
            let mut right = ExactSum::new();
            values[..split].iter().for_each(|&value| left.add(value));
            values[split..].iter().for_each(|&value| right.add(value));
            let extra = rng.value(range.clone());
            right.add(extra);
            left.merge(&right);
            left.sub(extra);
            assert_eq!(left.value().to_bits(), expected.to_bits(), "case {case} merged");
        }
    }

    #[test]
    fn exact_sum_survives_many_additions_between_normalizations() {
        let mut total = ExactSum::new();
        let mut negative = ExactSum::new();
        let value = f64::from_bits(0x7fef_ffff_ffff_ffff) / 4.0;
        for _ in 0..(super::PENDING_LIMIT as usize + 5) {
            total.add(1.0 + 2.0_f64.powi(-52));
            negative.sub(value);
        }
        let count = f64::from(super::PENDING_LIMIT) + 5.0;
        assert_eq!(total.value(), count * (1.0 + 2.0_f64.powi(-52)));
        assert_eq!(negative.value(), f64::NEG_INFINITY);
    }
}
