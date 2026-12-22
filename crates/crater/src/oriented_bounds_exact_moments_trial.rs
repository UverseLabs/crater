//! Experimental complete-rich-result path; not used by production entry points.
//! Exact bounded moments avoid sorting on solid inputs. Other inputs retain
//! original reductions, including all planar and wide-dynamic-range behavior.
use super::*;

include!("oriented_bounds_exact_moments_trial_tests.rs");

#[path = "oriented_bounds_certified_moments_trial.rs"]
mod certified_moments_trial;

#[derive(Debug, PartialEq)]
struct ExactMoments {
    exponent: [i32; 3],
    width: [u32; 3],
    centered: [[i128; 3]; 3],
}

fn integer_coordinate(value: f32) -> (i64, i32) {
    let bits = value.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    if magnitude == 0 {
        return (0, 0);
    }
    let stored = (magnitude >> 23) as i32;
    let mantissa = (magnitude & 0x7f_ffff) | if stored == 0 { 0 } else { 1 << 23 };
    let trailing = mantissa.trailing_zeros();
    let exponent = if stored == 0 { -149 } else { stored - 150 } + trailing as i32;
    let sign = if bits >> 31 == 0 { 1 } else { -1 };
    (i64::from(mantissa >> trailing) * sign, exponent)
}

// Call only after public finite/count validation. No integer coordinate is
// shifted until metadata proves every multiply, sum and subtraction bounded.
fn exact_moments(points: &[[f32; 3]]) -> Option<ExactMoments> {
    if points.is_empty() {
        return None;
    }
    let mut exponent = [i32::MAX; 3];
    let mut highest = [i32::MIN; 3];
    for point in points {
        for axis in 0..3 {
            let (mantissa, e) = integer_coordinate(point[axis]);
            if mantissa != 0 {
                exponent[axis] = exponent[axis].min(e);
                let significant = 64 - mantissa.unsigned_abs().leading_zeros();
                highest[axis] = highest[axis].max(e + significant as i32);
            }
        }
    }
    let width = std::array::from_fn(|axis| {
        if exponent[axis] == i32::MAX {
            exponent[axis] = 0;
            0
        } else {
            (highest[axis] - exponent[axis]) as u32
        }
    });
    let count_width = usize::BITS - points.len().leading_zeros();
    // |X_i|<2^bi, N<2^k, so |N*Tij-Si*Sj|<2^(bi+bj+2k+1).
    for i in 0..3 {
        for j in i..3 {
            if width[i] + width[j] + 2 * count_width + 1 > 126 {
                return None;
            }
        }
    }
    // Diagonal admission with k>=1 also proves every coordinate width <=61.
    // Keep decoded/shifted operands in i64 and widen BEFORE products/addition;
    // only the accumulators and final centered arithmetic require i128.
    debug_assert!(width.iter().all(|&bits| bits <= 61));
    let mut sums = [0_i128; 3];
    let mut products = [[0_i128; 3]; 3];
    for point in points {
        let integers: [i64; 3] = std::array::from_fn(|axis| {
            let (mantissa, e) = integer_coordinate(point[axis]);
            if mantissa == 0 {
                0
            } else {
                mantissa << (e - exponent[axis])
            }
        });
        for i in 0..3 {
            sums[i] += i128::from(integers[i]);
            for j in i..3 {
                products[i][j] += i128::from(integers[i]) * i128::from(integers[j]);
            }
        }
    }
    let mut centered = [[0_i128; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            centered[i][j] = points.len() as i128 * products[i][j] - sums[i] * sums[j];
            centered[j][i] = centered[i][j];
        }
    }
    Some(ExactMoments {
        exponent,
        width,
        centered,
    })
}

fn moment_covariance(moments: &ExactMoments) -> [[f64; 3]; 3] {
    // Every physical numerator is within [2^-298,2^380] when nonzero,
    // and normalization stays above 2^-678: no double subnormal rounding.
    // N^2 is a common positive factor and cancels before eigenframe fitting.
    let values: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            moments.centered[i][j] as f64 * 2_f64.powi(moments.exponent[i] + moments.exponent[j])
        })
    });
    let maximum = (0..3).map(|i| values[i][i]).fold(0.0, f64::max);
    if maximum == 0.0 {
        [[0.0; 3]; 3]
    } else {
        values.map(|row| row.map(|value| value / maximum))
    }
}

fn canonical_anchor(points: &[[f32; 3]]) -> [f64; 3] {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in points {
        for axis in 0..3 {
            let value = if point[axis] == 0.0 {
                0.0
            } else {
                f64::from(point[axis])
            };
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    std::array::from_fn(|axis| min[axis] * 0.5 + max[axis] * 0.5)
}

fn trial_reductions(points: &[[f32; 3]]) -> OrientedBoundsResult<Option<PointReductions>> {
    let Some(moments) = exact_moments(points) else {
        return Ok(None);
    };
    let mut order = Vec::new();
    reserve_exact(&mut order, points.len(), "sorted point indices")?;
    order.extend(0..points.len());
    let (dimension, _) = affine_analysis(points, &order);
    if dimension != BoundsDimension::Solid {
        return Ok(None);
    }
    Ok(Some(PointReductions {
        sorted_indices: order,
        anchor: canonical_anchor(points),
        dimension,
        covariance: moment_covariance(&moments),
        planar_normal: None,
    }))
}

fn trial_bounds(points: &[[f32; 3]]) -> OrientedBoundsResult<OrientedBox> {
    validate_points(points)?;
    let Some(reductions) = trial_reductions(points)? else {
        return oriented_bounds(points, BoundsMethod::PrincipalAxes);
    };
    Ok(evaluate_frame(
        points,
        &reductions.sorted_indices,
        reductions.anchor,
        principal_axes(reductions.covariance),
        reductions.dimension,
        reductions.planar_normal,
        FrameProvenance::PrincipalAxes,
    ))
}

fn trial_prepared(points: &[[f32; 3]]) -> OrientedBoundsResult<PreparedOrientedBounds> {
    validate_points(points)?;
    let mut stored = Vec::new();
    reserve_exact(&mut stored, points.len(), "stored points")?;
    stored.extend_from_slice(points);
    let reductions = match trial_reductions(points)? {
        Some(reductions) => reductions,
        None => prepare_reductions(points)?,
    };
    Ok(PreparedOrientedBounds {
        points: stored,
        sorted_indices: reductions.sorted_indices,
        anchor: reductions.anchor,
        dimension: reductions.dimension,
        covariance: reductions.covariance,
        planar_normal: reductions.planar_normal,
        axis_aligned: OnceLock::new(),
        hull: OnceLock::new(),
        frame_cache: Default::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_decoder_covers_every_finite_stored_exponent() {
        for exponent in 0..255_u32 {
            for fraction in [0, 1, 0x7f_ffff, 0x55_5555, 0x40_0000] {
                for sign in [0, 0x8000_0000] {
                    let value = f32::from_bits(sign | (exponent << 23) | fraction);
                    let (integer, scale) = integer_coordinate(value);
                    let rebuilt = integer as f64 * 2_f64.powi(scale);
                    let expected = if value == 0.0 { 0.0 } else { f64::from(value) };
                    assert_eq!(rebuilt.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn exact_centered_numerators_match_independent_pair_differences() {
        for seed in 1..48 {
            let mut state = seed as u32;
            let mut points: Vec<[f32; 3]> = (0..31)
                .map(|_| {
                    std::array::from_fn(|axis| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((state >> 8) as i32 % 127 - 63) as f32 * 2_f32.powi(axis as i32 - 5)
                    })
                })
                .collect();
            points.push(points[3]);
            let moments = exact_moments(&points).unwrap();
            let integers: Vec<[i128; 3]> = points
                .iter()
                .map(|point| {
                    std::array::from_fn(|axis| {
                        let (value, exponent) = integer_coordinate(point[axis]);
                        if value == 0 {
                            0
                        } else {
                            i128::from(value) << (exponent - moments.exponent[axis])
                        }
                    })
                })
                .collect();
            for a in 0..3 {
                for b in 0..3 {
                    let mut sum = 0_i128;
                    for i in 0..integers.len() {
                        for j in i + 1..integers.len() {
                            sum += (integers[i][a] - integers[j][a])
                                * (integers[i][b] - integers[j][b]);
                        }
                    }
                    assert_eq!(moments.centered[a][b], sum);
                }
            }
            points.reverse();
            assert_eq!(moments, exact_moments(&points).unwrap());
            points.rotate_left(11);
            assert_eq!(moments, exact_moments(&points).unwrap());
        }
    }

    #[test]
    fn moment_identity_and_guard() {
        let accepted = [[2_f32.powi(59), 1., 1.], [1., 2., 3.]];
        let moments = exact_moments(&accepted).unwrap();
        assert_eq!(moments.width[0], 60);
        assert!(moments.centered[0][0] > 0);
        assert!(exact_moments(&[[2_f32.powi(60), 1., 1.], [1., 2., 3.]]).is_none());
        let cloud = [[-3., 2., 1.], [4., -1., 2.], [2., 3., -1.], [1., -4., -3.]];
        let a = trial_bounds(&cloud).unwrap();
        let b = trial_prepared(&cloud)
            .unwrap()
            .bounds(BoundsMethod::PrincipalAxes)
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.dimension, BoundsDimension::Solid);
    }
}
