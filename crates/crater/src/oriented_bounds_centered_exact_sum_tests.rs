use super::*;

fn sum(terms: &[f64]) -> u64 {
    let mut sum = ExactSum::default();
    for &term in terms {
        sum.push(term).unwrap();
    }
    sum.round().to_bits()
}

fn power(exponent: i32) -> f64 {
    assert!((-1074..=1023).contains(&exponent));
    if exponent < -1022 {
        f64::from_bits(1_u64 << (exponent + 1074))
    } else {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    }
}

fn assert_permutations(terms: &[f64], expected: u64) {
    assert_eq!(sum(terms), expected);
    let mut reversed = terms.to_vec();
    reversed.reverse();
    assert_eq!(sum(&reversed), expected);
    for shift in 0..terms.len() {
        let mut rotated = terms.to_vec();
        rotated.rotate_left(shift);
        assert_eq!(sum(&rotated), expected);
    }
}

#[test]
fn known_integer_rational_rounding_boundaries_and_zero_rules() {
    assert_permutations(&[], 0);
    assert_permutations(&[-0.0, -0.0], SIGN);
    assert_permutations(&[-0.0, 0.0], 0);
    assert_permutations(&[-0.0, 1.0, -1.0], 0);
    assert_permutations(&[power(-1074); 3], 3);
    assert_permutations(&[-power(-1074); 3], SIGN | 3);
    assert_permutations(&[f64::from_bits((1 << 52) - 1), power(-1074)], 1 << 52);
    assert_permutations(&[1.0, power(-53)], 1.0_f64.to_bits());
    assert_permutations(&[1.0, power(-53), power(-54)], 1.0_f64.to_bits() + 1);
    assert_permutations(
        &[1.0, power(-53), power(-53), power(-53)],
        1.0_f64.to_bits() + 2,
    );
    assert_permutations(&[1.0, power(-53), -power(-1074)], 1.0_f64.to_bits());
    assert_permutations(&[1.0, power(-53), power(-1074)], 1.0_f64.to_bits() + 1);
    assert_permutations(&[f64::MAX, f64::MAX], f64::INFINITY.to_bits());
    assert_permutations(&[-f64::MAX, -f64::MAX], f64::NEG_INFINITY.to_bits());
    assert_permutations(&[f64::MAX, power(969)], f64::MAX.to_bits());
    assert_permutations(&[f64::MAX, power(970)], f64::INFINITY.to_bits());
    assert_permutations(&[f64::MAX, f64::MAX, -f64::MAX], f64::MAX.to_bits());
    assert_permutations(&[f64::MAX, power(-1074), -f64::MAX], 1);
    assert_permutations(
        &[power(1000), power(-1000), -power(1000)],
        power(-1000).to_bits(),
    );
}

#[test]
fn checked_domain_errors_do_not_mutate_and_round_is_read_only() {
    let mut accumulator = ExactSum::default();
    accumulator.push(1.0).unwrap();
    let before = accumulator.clone();
    for bits in [
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0x7ff0_0000_0000_0001,
    ] {
        assert_eq!(
            accumulator.push(f64::from_bits(bits)),
            Err(SumError::NonFinite)
        );
        assert_eq!(accumulator, before);
    }
    assert_eq!(accumulator.round().to_bits(), 1.0_f64.to_bits());
    assert_eq!(accumulator, before);
    // Simulate only the admission counter boundary, not 2^32 executions.
    accumulator.count = u32::MAX;
    let full = accumulator.clone();
    assert_eq!(accumulator.push(0.0), Err(SumError::CountLimit));
    assert_eq!(accumulator, full);
}

#[test]
fn every_finite_exponent_and_long_carry_cancellation_are_permutation_stable() {
    for exponent in 0..0x7ff_u64 {
        let term = f64::from_bits((exponent << 52) | 0x000a_9876_5432_1001);
        assert_permutations(&[term, -term, power(-1074)], 1);
        assert_permutations(&[term, term, -term], term.to_bits());
    }
    let terms = [
        f64::MAX,
        -f64::MAX,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits((1 << 52) - 1),
        power(-1074),
    ];
    assert_permutations(&terms, f64::MIN_POSITIVE.to_bits());
}

#[test]
fn carry_and_borrow_cross_thirty_two_complete_words() {
    let mut accumulator = ExactSum::default();
    for bit in 0..2048 {
        accumulator.push(power(bit - 1074)).unwrap();
    }
    assert!(
        accumulator.positive[..32]
            .iter()
            .all(|&word| word == u64::MAX)
    );
    assert_eq!(accumulator.positive[32], 0);
    let mut below_next_power = accumulator.clone();
    below_next_power.push(-power(974)).unwrap();
    assert_eq!(below_next_power.round().to_bits(), SIGN | 1);
    accumulator.push(power(-1074)).unwrap();
    assert!(accumulator.positive[..32].iter().all(|&word| word == 0));
    assert_eq!(accumulator.positive[32], 1);
    assert_eq!(accumulator.round().to_bits(), power(974).to_bits());
}

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
#[ignore = "root-only untimed export for independent native JavaScript BigInt rounding oracle"]
fn export_exact_sum_integer_oracle_records() {
    let mut cases = vec![
        vec![],
        vec![-0.0],
        vec![0.0, -0.0],
        vec![1.0, -1.0],
        vec![f64::MAX, power(970)],
        vec![f64::MAX, power(969)],
        vec![1.0, power(-53)],
        vec![1.0, power(-53), power(-1074)],
        vec![1.0, power(-53), -power(-1074)],
        vec![f64::MAX, f64::MAX, -f64::MAX],
        vec![f64::from_bits((1 << 52) - 1), power(-1074)],
    ];
    for exponent in 0..0x7ff_u64 {
        let term = f64::from_bits((exponent << 52) | 0x000f_ffff_ffff_ffff);
        cases.push(vec![term, -term, power(-1074)]);
        cases.push(vec![term, term, -term]);
    }
    let mut state = 0x6a09_e667_f3bc_c909;
    for count in 1..=64 {
        let mut terms = Vec::new();
        for _ in 0..count {
            let mut bits = next(&mut state);
            if bits & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000 {
                bits ^= 1 << 52;
            }
            terms.push(f64::from_bits(bits));
        }
        cases.push(terms);
    }
    for (ordinal, terms) in cases.into_iter().enumerate() {
        let expected = sum(&terms);
        assert_permutations(&terms, expected);
        let words: Vec<_> = terms
            .iter()
            .map(|term| format!("\"{:016x}\"", term.to_bits()))
            .collect();
        eprintln!(
            "EXACT_SUM {{\"ordinal\":{ordinal},\"terms\":[{}],\"actual\":\"{expected:016x}\"}}",
            words.join(",")
        );
    }
}
