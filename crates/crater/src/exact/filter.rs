//! Forward-error filtered `f64` arithmetic (the dynamic filter of indirect
//! predicates).
//!
//! An [`Fe`] carries a computed value and a rigorous bound on the absolute
//! distance to the exact real result of the same expression on the same
//! inputs. With round-to-nearest, `|fl(x) - x| <= u * |fl(x)|` for every
//! operation that does not underflow (`u = 2^-53`); products additionally get
//! the subnormal floor `2^-1074`, and sums of subnormals are exact. The bound
//! itself is computed in floating point, so certification compares against
//! the bound inflated by `2^-40`, far above the few-`u` relative error of
//! the bound arithmetic. Infinite or NaN values are never certified.

/// Unit roundoff of binary64.
const U: f64 = 1.0 / 9_007_199_254_740_992.0; // 2^-53
const ETA: f64 = 4.940_656_458_412_465_4e-324; // 2^-1074
const BOUND_INFLATION: f64 = 1.0 + 1.0 / 1_099_511_627_776.0; // 1 + 2^-40

#[derive(Clone, Copy, Debug)]
pub(crate) struct Fe {
    pub value: f64,
    pub error: f64,
}

impl Fe {
    pub(crate) const fn exact(value: f64) -> Self {
        Self { value, error: 0.0 }
    }

    /// The certified sign, or `None` when the bound does not separate the
    /// value from zero.
    #[inline]
    pub(crate) fn sign(self) -> Option<i32> {
        if !self.value.is_finite() || !self.error.is_finite() {
            return None;
        }
        if self.error == 0.0 {
            return Some(if self.value > 0.0 {
                1
            } else if self.value < 0.0 {
                -1
            } else {
                0
            });
        }
        if self.value.abs() > self.error * BOUND_INFLATION {
            Some(if self.value > 0.0 { 1 } else { -1 })
        } else {
            None
        }
    }

    /// Lower and upper bounds of the exact value (`None` when not finite).
    pub(crate) fn interval(self) -> Option<(f64, f64)> {
        if !self.value.is_finite() || !self.error.is_finite() {
            return None;
        }
        let error = self.error * BOUND_INFLATION + ETA;
        // The subtraction/addition below round; widen by one more ulp-scale
        // term so the returned interval still contains the exact value.
        let low = self.value - error;
        let high = self.value + error;
        Some((
            low - low.abs() * U * 2.0 - ETA,
            high + high.abs() * U * 2.0 + ETA,
        ))
    }
}

/// Knuth's TwoSum error term: zero exactly when `a + b` is representable.
#[inline]
fn two_sum_error(a: f64, b: f64, sum: f64) -> f64 {
    let b_virtual = sum - a;
    let a_virtual = sum - b_virtual;
    (a - a_virtual) + (b - b_virtual)
}

/// Significant bits of a finite f64 (0 for zero).
#[inline]
fn significant_bits(value: f64) -> u32 {
    let bits = value.to_bits();
    let biased = (bits >> 52) & 0x7ff;
    let mut mantissa = bits & ((1_u64 << 52) - 1);
    if biased != 0 {
        mantissa |= 1_u64 << 52;
    }
    if mantissa == 0 {
        return 0;
    }
    64 - mantissa.leading_zeros() - mantissa.trailing_zeros()
}

impl std::ops::Add for Fe {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let value = self.value + rhs.value;
        if self.error == 0.0
            && rhs.error == 0.0
            && value.is_finite()
            && two_sum_error(self.value, rhs.value, value) == 0.0
        {
            return Self::exact(value);
        }
        Self {
            value,
            error: self.error + rhs.error + U * value.abs(),
        }
    }
}

impl std::ops::Sub for Fe {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl std::ops::Mul for Fe {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let value = self.value * rhs.value;
        let exact_operands = self.error == 0.0 && rhs.error == 0.0;
        if exact_operands && (self.value == 0.0 || rhs.value == 0.0) {
            return Self::exact(0.0);
        }
        if exact_operands
            && significant_bits(self.value) + significant_bits(rhs.value) <= 53
            && value.abs() >= 2.0 * f64::MIN_POSITIVE
            && value.is_finite()
        {
            return Self::exact(value);
        }
        let propagated = if exact_operands {
            0.0
        } else {
            self.value.abs() * rhs.error + rhs.value.abs() * self.error + self.error * rhs.error
        };
        // A product whose rounded value is normal did not underflow.
        let underflow = if value.abs() < 2.0 * f64::MIN_POSITIVE {
            ETA
        } else {
            0.0
        };
        Self {
            value,
            error: propagated + U * value.abs() + underflow,
        }
    }
}

impl std::ops::Neg for Fe {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            error: self.error,
        }
    }
}

/// Ring operations shared by the filtered and the exact number types, so
/// every indirect predicate is written once.
pub(crate) trait Ring:
    Clone
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Neg<Output = Self>
{
    fn one() -> Self;
}

impl Ring for Fe {
    #[inline]
    fn one() -> Self {
        Fe::exact(1.0)
    }
}

impl Ring for super::big::BigInt {
    fn one() -> Self {
        super::big::BigInt::from_i128(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certified_signs_are_never_wrong_on_cancelling_sums() {
        // (a + b) - a - b with huge cancellation: never certify a wrong sign.
        let a = Fe::exact(1.0e16);
        let b = Fe::exact(1.0);
        let r = (a + b) - a - b;
        assert!(r.sign().is_none_or(|sign| sign == 0) || r.sign().is_none());
        let exact_zero = Fe::exact(3.0) * Fe::exact(0.0);
        assert_eq!(exact_zero.sign(), Some(0));
        let overflow = Fe::exact(1.0e300) * Fe::exact(1.0e300);
        assert_eq!(overflow.sign(), None);
    }
}
