//! Minimal signed big integers for the exact fallback of filtered predicates.
//!
//! Every finite `f64` is `m * 2^e` with an odd integer `m`. A predicate that
//! is a homogeneous polynomial in its inputs keeps its sign when all inputs
//! are multiplied by the same power of two, so the fallback converts its
//! inputs to integers with one shared shift ([`ScaledInputs`]) and evaluates
//! the polynomial exactly. This stays exact over the whole f32 and f64 range
//! (no overflow, no underflow), unlike a double-expansion fallback.

use smallvec::SmallVec;
use std::cmp::Ordering;

const INLINE_LIMBS: usize = 4;
type Limbs = SmallVec<[u64; INLINE_LIMBS]>;

/// A signed arbitrary-precision integer. The magnitude has no trailing zero
/// limbs; zero is the empty magnitude with a positive sign.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct BigInt {
    negative: bool,
    magnitude: Limbs,
}

fn trim(limbs: &mut Limbs) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn magnitude_cmp(left: &[u64], right: &[u64]) -> Ordering {
    if left.len() != right.len() {
        return left.len().cmp(&right.len());
    }
    for (l, r) in left.iter().rev().zip(right.iter().rev()) {
        if l != r {
            return l.cmp(r);
        }
    }
    Ordering::Equal
}

fn magnitude_add(left: &[u64], right: &[u64]) -> Limbs {
    let (long, short) = if left.len() >= right.len() {
        (left, right)
    } else {
        (right, left)
    };
    let mut out = Limbs::with_capacity(long.len() + 1);
    let mut carry = 0_u64;
    for (index, &limb) in long.iter().enumerate() {
        let (sum, c1) = limb.overflowing_add(short.get(index).copied().unwrap_or(0));
        let (sum, c2) = sum.overflowing_add(carry);
        out.push(sum);
        carry = u64::from(c1) + u64::from(c2);
    }
    if carry != 0 {
        out.push(carry);
    }
    out
}

/// `left - right` for `left >= right`.
fn magnitude_sub(left: &[u64], right: &[u64]) -> Limbs {
    let mut out = Limbs::with_capacity(left.len());
    let mut borrow = 0_u64;
    for (index, &limb) in left.iter().enumerate() {
        let (diff, b1) = limb.overflowing_sub(right.get(index).copied().unwrap_or(0));
        let (diff, b2) = diff.overflowing_sub(borrow);
        out.push(diff);
        borrow = u64::from(b1) + u64::from(b2);
    }
    debug_assert_eq!(borrow, 0);
    trim(&mut out);
    out
}

fn magnitude_mul(left: &[u64], right: &[u64]) -> Limbs {
    if left.is_empty() || right.is_empty() {
        return Limbs::new();
    }
    let mut out: Limbs = SmallVec::from_elem(0, left.len() + right.len());
    for (i, &l) in left.iter().enumerate() {
        let mut carry = 0_u128;
        for (j, &r) in right.iter().enumerate() {
            let current = u128::from(out[i + j]) + u128::from(l) * u128::from(r) + carry;
            out[i + j] = current as u64;
            carry = current >> 64;
        }
        let mut k = i + right.len();
        while carry != 0 {
            let current = u128::from(out[k]) + carry;
            out[k] = current as u64;
            carry = current >> 64;
            k += 1;
        }
    }
    trim(&mut out);
    out
}

fn magnitude_shl(limbs: &[u64], bits: u32) -> Limbs {
    if limbs.is_empty() {
        return Limbs::new();
    }
    let words = (bits / 64) as usize;
    let rem = bits % 64;
    let mut out: Limbs = SmallVec::from_elem(0, words);
    if rem == 0 {
        out.extend_from_slice(limbs);
    } else {
        let mut carry = 0_u64;
        for &limb in limbs {
            out.push((limb << rem) | carry);
            carry = limb >> (64 - rem);
        }
        if carry != 0 {
            out.push(carry);
        }
    }
    out
}

fn magnitude_bit_len(limbs: &[u64]) -> u64 {
    limbs.last().map_or(0, |&top| {
        (limbs.len() as u64 - 1) * 64 + u64::from(64 - top.leading_zeros())
    })
}

fn magnitude_bit(limbs: &[u64], bit: u64) -> bool {
    let word = (bit / 64) as usize;
    word < limbs.len() && (limbs[word] >> (bit % 64)) & 1 == 1
}

impl BigInt {
    pub(crate) fn zero() -> Self {
        Self::default()
    }

    pub(crate) fn from_i128(value: i128) -> Self {
        let mut magnitude = Limbs::new();
        let mut rest = value.unsigned_abs();
        while rest != 0 {
            magnitude.push(rest as u64);
            rest >>= 64;
        }
        Self {
            negative: value < 0,
            magnitude,
        }
    }

    pub(crate) fn from_u64_shifted(value: u64, shift: u32, negative: bool) -> Self {
        let mut magnitude = Limbs::new();
        if value != 0 {
            magnitude.push(value);
        }
        let magnitude = magnitude_shl(&magnitude, shift);
        Self {
            negative: negative && !magnitude.is_empty(),
            magnitude,
        }
    }

    pub(crate) fn signum(&self) -> i32 {
        if self.magnitude.is_empty() {
            0
        } else if self.negative {
            -1
        } else {
            1
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.magnitude.is_empty()
    }

    pub(crate) fn neg(mut self) -> Self {
        if !self.magnitude.is_empty() {
            self.negative = !self.negative;
        }
        self
    }

    pub(crate) fn abs(mut self) -> Self {
        self.negative = false;
        self
    }

    pub(crate) fn bit_len(&self) -> u64 {
        magnitude_bit_len(&self.magnitude)
    }

    pub(crate) fn bit(&self, bit: u64) -> bool {
        magnitude_bit(&self.magnitude, bit)
    }

    pub(crate) fn shl(&self, bits: u32) -> Self {
        Self {
            negative: self.negative,
            magnitude: magnitude_shl(&self.magnitude, bits),
        }
    }

    pub(crate) fn add_ref(&self, other: &Self) -> Self {
        if self.negative == other.negative {
            return Self {
                negative: self.negative,
                magnitude: magnitude_add(&self.magnitude, &other.magnitude),
            };
        }
        match magnitude_cmp(&self.magnitude, &other.magnitude) {
            Ordering::Equal => Self::zero(),
            Ordering::Greater => Self {
                negative: self.negative,
                magnitude: magnitude_sub(&self.magnitude, &other.magnitude),
            },
            Ordering::Less => Self {
                negative: other.negative,
                magnitude: magnitude_sub(&other.magnitude, &self.magnitude),
            },
        }
    }

    pub(crate) fn sub_ref(&self, other: &Self) -> Self {
        self.add_ref(&other.clone().neg())
    }

    pub(crate) fn mul_ref(&self, other: &Self) -> Self {
        let magnitude = magnitude_mul(&self.magnitude, &other.magnitude);
        Self {
            negative: !magnitude.is_empty() && (self.negative != other.negative),
            magnitude,
        }
    }

    #[cfg(test)]
    pub(crate) fn cmp_abs(&self, other: &Self) -> Ordering {
        magnitude_cmp(&self.magnitude, &other.magnitude)
    }

    /// Floor division of magnitudes: returns `(|self| / |divisor|, remainder
    /// is nonzero)`. Bitwise long division; only used on rare exact paths.
    fn div_magnitude(&self, divisor: &Self) -> (Self, bool) {
        assert!(!divisor.is_zero(), "BigInt division by zero");
        let bits = self.bit_len();
        let mut quotient: Limbs = SmallVec::from_elem(0, self.magnitude.len().max(1));
        let mut remainder = Limbs::new();
        for bit in (0..bits).rev() {
            remainder = magnitude_shl(&remainder, 1);
            if magnitude_bit(&self.magnitude, bit) {
                if remainder.is_empty() {
                    remainder.push(1);
                } else {
                    remainder[0] |= 1;
                }
            }
            if magnitude_cmp(&remainder, &divisor.magnitude) != Ordering::Less {
                remainder = magnitude_sub(&remainder, &divisor.magnitude);
                quotient[(bit / 64) as usize] |= 1 << (bit % 64);
            }
        }
        trim(&mut quotient);
        (
            Self {
                negative: false,
                magnitude: quotient,
            },
            !remainder.is_empty(),
        )
    }

    /// Computes the quotient word used by floating-point rounding and an exact
    /// sticky remainder. Its caller scales the operands so the quotient has at
    /// most 56 bits (53 significant bits and up to three guard bits).
    fn significand_quotient(&self, divisor: &Self) -> (u64, bool) {
        let cut = divisor.bit_len().saturating_sub(64);
        let window = |limbs: &[u64]| {
            let i = (cut / 64) as usize;
            let shift = (cut % 64) as u32;
            let word = |k| u128::from(limbs.get(k).copied().unwrap_or(0_u64));
            let low: u128 = word(i) | (word(i + 1) << 64);
            if shift == 0 { low } else { (low >> shift) | (word(i + 2) << (128 - shift)) }
        };
        let a = window(&self.magnitude);
        let b = window(&divisor.magnitude);
        let quotient = (a / b) as u64;
        if cut == 0 {
            return (quotient, a != u128::from(quotient) * b);
        }
        // Floor-dividing both operands by 2^cut gives an upper estimate.
        // Here b >= 2^63 and the quotient is below 2^56, so a discarded
        // denominator fraction can move that estimate up by at most one.
        // If the estimate exceeds the floor, an exact division is impossible:
        // for N=qD, floor(N/2^cut) < (q+1)*b because q<b.
        let mut carry = 0_u128;
        let mut order = Ordering::Equal;
        let d = &divisor.magnitude;
        for i in 0..=d.len() {
            let product = u128::from(d.get(i).copied().unwrap_or(0)) * u128::from(quotient) + carry;
            let limb = product as u64;
            carry = product >> 64;
            let n = self.magnitude.get(i).copied().unwrap_or(0);
            if limb != n {
                order = limb.cmp(&n);
            }
        }
        (quotient - u64::from(order == Ordering::Greater), order != Ordering::Equal)
    }
}

impl std::ops::Add for BigInt {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.add_ref(&rhs)
    }
}

impl std::ops::Sub for BigInt {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.sub_ref(&rhs)
    }
}

impl std::ops::Mul for BigInt {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_ref(&rhs)
    }
}

impl std::ops::Neg for BigInt {
    type Output = Self;
    fn neg(self) -> Self {
        BigInt::neg(self)
    }
}

/// Splits a finite nonzero `f64` into `(odd mantissa, exponent, negative)`
/// with `|value| = mantissa * 2^exponent`.
pub(crate) fn decompose(value: f64) -> Option<(u64, i32, bool)> {
    if value == 0.0 || !value.is_finite() {
        return None;
    }
    let bits = value.to_bits();
    let negative = bits >> 63 == 1;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (mut mantissa, mut exponent) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_u64 << 52), biased - 1075)
    };
    let zeros = mantissa.trailing_zeros();
    mantissa >>= zeros;
    exponent += zeros as i32;
    Some((mantissa, exponent, negative))
}

/// Converts a set of `f64` inputs to integers that share one power-of-two
/// scale: `value_i = integer_i * 2^shift`.
pub(crate) struct ScaledInputs {
    pub shift: i32,
}

impl ScaledInputs {
    /// Chooses the shift as the smallest exponent among the nonzero inputs.
    pub(crate) fn new(values: impl IntoIterator<Item = f64>) -> Self {
        let shift = values
            .into_iter()
            .filter_map(decompose)
            .map(|(_, exponent, _)| exponent)
            .min()
            .unwrap_or(0);
        Self { shift }
    }

    pub(crate) fn convert(&self, value: f64) -> BigInt {
        match decompose(value) {
            None => {
                assert!(value == 0.0, "exact predicates require finite inputs");
                BigInt::zero()
            }
            Some((mantissa, exponent, negative)) => {
                let shift = u32::try_from(exponent - self.shift)
                    .expect("shift is the minimum exponent among the inputs");
                BigInt::from_u64_shifted(mantissa, shift, negative)
            }
        }
    }
}

/// Correctly rounds `numerator / denominator * 2^exponent` to the nearest
/// `f32` (ties to even). The denominator must be nonzero.
pub(crate) fn rational_to_f32(numerator: &BigInt, denominator: &BigInt, exponent: i64) -> f32 {
    if numerator.is_zero() {
        return 0.0;
    }
    let negative = (numerator.signum() < 0) != (denominator.signum() < 0);
    let (kept, lsb) = rounded_significand(numerator, denominator, exponent, 23, -149);
    let magnitude = (kept as f64 * 2_f64.powi(lsb as i32)) as f32;
    if negative { -magnitude } else { magnitude }
}

/// Round an exact dyadic-scaled quotient to binary64, including subnormals.
pub(crate) fn rational_to_f64(numerator: &BigInt, denominator: &BigInt, exponent: i64) -> f64 {
    if numerator.is_zero() {
        return 0.0;
    }
    let negative = (numerator.signum() < 0) != (denominator.signum() < 0);
    let (kept, lsb) = rounded_significand(numerator, denominator, exponent, 52, -1074);
    let scale = if lsb < -1022 {
        f64::from_bits(1 << (lsb + 1074))
    } else if lsb <= 1023 {
        f64::from_bits(((lsb + 1023) as u64) << 52)
    } else {
        f64::INFINITY
    };
    let magnitude = kept as f64 * scale;
    if negative { -magnitude } else { magnitude }
}

fn rounded_significand(
    numerator: &BigInt,
    denominator: &BigInt,
    exponent: i64,
    fraction_bits: i64,
    min_lsb: i64,
) -> (u64, i64) {
    let n_bits = numerator.bit_len() as i64;
    let d_bits = denominator.bit_len() as i64;
    // value = N/D * 2^exponent with 2^(n-d-1) < N/D < 2^(n-d+1).
    // Pick the shift so the quotient carries at least two guard bits
    // above the rounding position (or the subnormal floor).
    let estimate = n_bits - d_bits + exponent; // floor(log2 value) in {estimate-1, estimate}
    let lsb = (estimate - 1 - fraction_bits).max(min_lsb); // position of the unit in the last place
    // Quotient Q = floor(N * 2^s / D) has value Q * 2^(exponent - s); want
    // exponent - s <= lsb - 2 so two guard bits exist below the kept bit.
    let shift = exponent - (lsb - 2);
    let (scaled_n, scaled_d) = if shift >= 0 {
        (
            numerator.clone().abs().shl(shift as u32),
            denominator.clone().abs(),
        )
    } else {
        (
            numerator.clone().abs(),
            denominator.clone().abs().shl((-shift) as u32),
        )
    };
    // The original division uses a quotient buffer as wide as the numerator.
    // Only replace it when the numerator and divisor both fit inline: each
    // prefix, remainder, subtraction and quotient then also fits inline.
    // Keep the original division and allocation lifetime for wider inputs.
    let (quotient, sticky_remainder) = if scaled_n.magnitude.len() <= INLINE_LIMBS
        && scaled_d.magnitude.len() <= INLINE_LIMBS
    {
        let (word, sticky) = scaled_n.significand_quotient(&scaled_d);
        (BigInt::from_i128(i128::from(word)), sticky)
    } else {
        scaled_n.div_magnitude(&scaled_d)
    };
    // quotient * 2^(lsb - 2) is the truncated value. Find the true lsb from
    // the quotient's actual magnitude.
    let q_bits = quotient.bit_len() as i64;
    let top = q_bits - 1 + (lsb - 2); // exponent of the leading bit
    let true_lsb = (top - fraction_bits).max(min_lsb);
    let drop = (true_lsb - (lsb - 2)) as u64; // bits of quotient below the kept lsb
    // The integer quotient has at most fraction_bits + 4 bits: increasing
    // lsb to the subnormal floor can only shrink it. Recover the significand
    // and the guard bits from its single word after either division path.
    debug_assert!(q_bits <= fraction_bits + 4 && (1..64).contains(&drop));
    let word = quotient.magnitude.first().copied().unwrap_or(0);
    let mut kept = word >> drop;
    let half_bit = 1_u64 << (drop - 1);
    let half = word & half_bit != 0;
    let below_half = word & (half_bit - 1) != 0 || sticky_remainder;
    if half && (below_half || kept & 1 == 1) {
        kept += 1;
    }
    (kept, true_lsb)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn big(value: i128) -> BigInt {
        BigInt::from_i128(value)
    }

    #[test]
    fn quotient_word_matches_exact_multiples_and_neighbors() {
        // The denominator's leading 64-bit window starts at every possible
        // bit offset. Multiples just above/below an integer force both the
        // sticky result and correction of an overestimated quotient.
        for bits in (1..198).chain([255, 256, 257, 511, 1024, 2083]) {
            let high = big(1).shl(bits);
            let divisor = high.sub_ref(&big(1));
            for q in [1_u64, 17, (1_u64 << 25) - 1, (1_u64 << 55) + 19, (1_u64 << 56) - 1] {
                let exact = divisor.mul_ref(&big(i128::from(q)));
                assert_eq!(exact.significand_quotient(&divisor), (q, false));
                if bits > 1 {
                    assert_eq!((exact.clone() - big(1)).significand_quotient(&divisor), (q - 1, true));
                    assert_eq!((exact + big(1)).significand_quotient(&divisor), (q, true));
                    assert_eq!(big(1).significand_quotient(&divisor), (0, true));
                }
            }
        }
    }

    #[test]
    fn binary64_quotients_round_to_even_across_binades() {
        let one = big(1);
        let odd = (1_i128 << 53) + 1;
        assert_eq!(rational_to_f64(&big(odd), &one, -53), 1.0);
        assert_eq!(rational_to_f64(&big(odd + 2), &one, -53), 1.0 + 2.0 * f64::EPSILON);
        assert_eq!(rational_to_f64(&one, &big(3), 0), 1.0 / 3.0);
        assert_eq!(rational_to_f64(&one, &one, -1075).to_bits(), 0);
        assert_eq!(rational_to_f64(&big(-1), &one, -1075).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(rational_to_f64(&big(3), &one, -1075).to_bits(), 2);
        assert_eq!(rational_to_f64(&one, &one, 1024), f64::INFINITY);
    }

    #[test]
    fn arithmetic_matches_i128() {
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i64 >> (state % 40)) as i128
        };
        for _ in 0..20_000 {
            let a = next();
            let b = next();
            assert_eq!(big(a) + big(b), big(a + b));
            assert_eq!(big(a) - big(b), big(a - b));
            assert_eq!(big(a) * big(b), big(a * b));
            assert_eq!(big(a).signum(), a.signum() as i32);
        }
    }

    #[test]
    fn scaled_inputs_preserve_ratios_across_the_whole_range() {
        let values = [
            1.0e-300_f64,
            3.0e300,
            -5.0e-310,
            7.0,
            f64::from(f32::MIN_POSITIVE),
        ];
        let scaled = ScaledInputs::new(values);
        let converted = values.map(|value| scaled.convert(value));
        for (value, integer) in values.iter().zip(&converted) {
            assert_eq!(integer.signum(), value.signum() as i32);
        }
        assert!(converted[1].cmp_abs(&converted[0]) == Ordering::Greater);
    }

    #[test]
    fn rational_rounding_matches_hardware_on_representable_quotients() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..5_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = (state >> 11) as i64 - (1_i64 << 52);
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let d = ((state >> 40) as i64).max(1);
            for exponent in [-200_i64, -60, 0, 17, 90] {
                let exact = rational_to_f32(&big(n.into()), &big(d.into()), exponent);
                // Reference: the f64 quotient is within 1/2 ulp(f64) of the
                // rational; when it is not near an f32 tie, both round alike.
                let approx = (n as f64 / d as f64) * 2_f64.powi(exponent as i32);
                let reference = approx as f32;
                let next = f32::from_bits(reference.to_bits() + 1);
                let previous = f32::from_bits(reference.to_bits().wrapping_sub(1));
                assert!(
                    exact == reference || exact == next || exact == previous,
                    "{n}/{d}*2^{exponent}: {exact} vs {reference}"
                );
                if reference.is_normal() {
                    let tie_distance = ((approx - f64::from(reference)).abs()
                        - f64::from(next - reference).abs() / 2.0)
                        .abs();
                    if tie_distance > approx.abs() * 1.0e-12 {
                        assert_eq!(exact, reference, "{n}/{d}*2^{exponent}");
                    }
                }
            }
        }
        assert_eq!(rational_to_f32(&big(1), &big(3), 0), 1.0_f32 / 3.0);
        assert_eq!(rational_to_f32(&big(-2), &big(3), 0), -2.0_f32 / 3.0);
        assert_eq!(rational_to_f32(&big(1), &big(1), -149), f32::from_bits(1));
        assert_eq!(rational_to_f32(&big(1), &big(2), -149), 0.0);
        assert_eq!(rational_to_f32(&big(3), &big(2), -149), f32::from_bits(2));
    }
}
