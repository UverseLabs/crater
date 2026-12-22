//! Private numerical-contract prototype; no production wiring or timing claim.
//! Both floating certificates and exact refinement produce the SAME integer
//! quantization of exact physical covariance numerators, never different PCA
//! definitions selected by an order-dependent floating ambiguity.
use super::*;

const GRID_BITS: i32 = 36;
const SUM_BLOCK: usize = 64;
const UNIT_ROUNDOFF: f64 = f64::EPSILON * 0.5;

#[derive(Debug, PartialEq)]
struct CertifiedMoments {
    grid_exponent: i32,
    cells: [[i64; 3]; 3],
    refined: bool,
    certified_coefficients: usize,
    intervals: [[[f64; 2]; 3]; 3],
}

fn up_add(a: f64, b: f64) -> f64 {
    (a + b).next_up()
}
fn up_mul(a: f64, b: f64) -> f64 {
    (a * b).next_up()
}

fn rounding_bound(value: f64) -> f64 {
    // Nonzero exact source terms/products are normal doubles, even for f32
    // subnormals. Products/sums with N<=u32::MAX cannot overflow a double.
    if value == 0.0 {
        0.0
    } else {
        up_mul(
            value.abs(),
            (UNIT_ROUNDOFF / (1.0 - UNIT_ROUNDOFF)).next_up(),
        )
    }
}

fn exact_power(m: &ExactMoments) -> Option<i32> {
    (0..3)
        .filter_map(|a| {
            let d = m.centered[a][a];
            assert!(d >= 0);
            (d != 0).then(|| 127 - d.unsigned_abs().leading_zeros() as i32 + 2 * m.exponent[a])
        })
        .max()
}

fn round_integer_shift(value: i128, shift: i32) -> i64 {
    if value == 0 {
        return 0;
    }
    let negative = value < 0;
    let magnitude = value.unsigned_abs();
    let rounded = if shift >= 0 {
        magnitude
            .checked_mul(
                1_u128
                    .checked_shl(shift as u32)
                    .expect("bounded grid shift"),
            )
            .expect("bounded grid cell")
    } else {
        let bits = shift.unsigned_abs();
        if bits >= 128 {
            0
        } else {
            let integral = magnitude >> bits;
            let remainder = magnitude & ((1_u128 << bits) - 1);
            let halfway = 1_u128 << (bits - 1);
            integral
                + u128::from(remainder > halfway || (remainder == halfway && integral & 1 != 0))
        }
    };
    let result = i64::try_from(rounded).expect("grid cell fits signed 64 bits");
    if negative { -result } else { result }
}

fn exact_cells(m: &ExactMoments, grid_exponent: i32) -> [[i64; 3]; 3] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            round_integer_shift(
                m.centered[i][j],
                m.exponent[i] + m.exponent[j] - grid_exponent,
            )
        })
    })
}

fn certified_moments(points: &[[f32; 3]]) -> Option<CertifiedMoments> {
    if points.is_empty() || points.len() > u32::MAX as usize {
        return None;
    }
    let n = points.len() as f64;
    let mut exponent = [i32::MAX; 3];
    let mut highest = [i32::MIN; 3];
    let mut maxima = [0.0_f64; 3];
    let mut sums = [0.0; 3];
    let mut products = [[0.0; 3]; 3];
    for chunk in points.chunks(SUM_BLOCK) {
        let mut block_sums = [0.0; 3];
        let mut block_products = [[0.0; 3]; 3];
        for point in chunk {
            if point.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let p = point.map(f64::from);
            for i in 0..3 {
                let (mantissa, e) = integer_coordinate(point[i]);
                if mantissa != 0 {
                    exponent[i] = exponent[i].min(e);
                    highest[i] =
                        highest[i].max(e + (64 - mantissa.unsigned_abs().leading_zeros()) as i32);
                }
                maxima[i] = maxima[i].max(p[i].abs());
                block_sums[i] += p[i];
                for j in i..3 {
                    block_products[i][j] += p[i] * p[j];
                }
            }
        }
        for i in 0..3 {
            sums[i] += block_sums[i];
            for j in i..3 {
                products[i][j] += block_products[i][j];
            }
        }
    }
    let width: [u32; 3] = std::array::from_fn(|a| {
        if exponent[a] == i32::MAX {
            exponent[a] = 0;
            0
        } else {
            (highest[a] - exponent[a]) as u32
        }
    });
    let count_width = usize::BITS - points.len().leading_zeros();
    for i in 0..3 {
        for j in i..3 {
            if width[i] + width[j] + 2 * count_width + 1 > 126 {
                return None;
            }
        }
    }
    // Each exact term participates in at most B-1 rounded additions within
    // its block and C-1 across C block sums. The coefficient-wise product of
    // those rounding factors is bounded by gamma_(B+C-2), times sum |terms|.
    // Both initial zero additions are exact. This tightens certification
    // without changing the canonical grid or its exact-refinement target.
    let addition_depth = points.len().min(SUM_BLOCK) - 1 + points.len().div_ceil(SUM_BLOCK) - 1;
    let nu = addition_depth as f64 * UNIT_ROUNDOFF;
    assert!(nu < 0.25);
    let gamma = if nu == 0.0 {
        0.0
    } else {
        (nu.next_up() / (1.0 - nu).next_down()).next_up()
    };
    let sum_errors: [f64; 3] = std::array::from_fn(|a| up_mul(gamma, up_mul(n, maxima[a])));
    let mut intervals = [[(0.0_f64, 0.0_f64); 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let product_error = up_mul(gamma, up_mul(up_mul(n, maxima[i]), maxima[j]));
            let left = n * products[i][j];
            let right = sums[i] * sums[j];
            let estimate = left - right;
            let left_error = up_add(up_mul(n, product_error), rounding_bound(left));
            let right_error = up_add(
                up_add(
                    up_mul(sum_errors[i], sum_errors[j]),
                    up_add(
                        up_mul(sums[i].abs(), sum_errors[j]),
                        up_mul(sums[j].abs(), sum_errors[i]),
                    ),
                ),
                rounding_bound(right),
            );
            let error = up_add(up_add(left_error, right_error), rounding_bound(estimate));
            intervals[i][j] = ((estimate - error).next_down(), (estimate + error).next_up());
            intervals[j][i] = intervals[i][j];
        }
    }
    let lower = (0..3).map(|a| intervals[a][a].0).fold(0.0, f64::max);
    let upper = (0..3).map(|a| intervals[a][a].1).fold(0.0, f64::max);
    let fast_power = if lower > 0.0 && upper.is_finite() {
        let p = ((lower.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        (upper < 2_f64.powi(p + 1)).then_some(p)
    } else {
        None
    };
    let mut exact = None;
    let power = match fast_power {
        Some(p) => p,
        None => {
            let m = exact_moments(points).expect("metadata proved exact refinement bounded");
            let p = exact_power(&m)?;
            exact = Some(m);
            p
        }
    };
    let grid_exponent = power - GRID_BITS;
    let multiplier = 2_f64.powi(-grid_exponent);
    let mut cells = [[0; 3]; 3];
    let mut certified_coefficients = 0;
    for i in 0..3 {
        for j in i..3 {
            let (lo, hi) = intervals[i][j];
            let low_scaled = lo * multiplier;
            let high_scaled = hi * multiplier;
            let q = low_scaled.round_ties_even();
            // Strict containment avoids approximate tie decisions at exact cell
            // boundaries. Ambiguity refines to the SAME canonical grid, not to
            // historical sorted covariance or a differently normalized matrix.
            let certified = q.is_finite() && low_scaled > q - 0.5 && high_scaled < q + 0.5;
            let value = if certified {
                assert!(q.abs() <= 2_f64.powi(GRID_BITS + 1));
                certified_coefficients += 1;
                q as i64
            } else {
                let m =
                    exact.get_or_insert_with(|| exact_moments(points).expect("bounded refinement"));
                round_integer_shift(
                    m.centered[i][j],
                    m.exponent[i] + m.exponent[j] - grid_exponent,
                )
            };
            cells[i][j] = value;
            cells[j][i] = value;
        }
    }
    Some(CertifiedMoments {
        grid_exponent,
        cells,
        refined: exact.is_some(),
        certified_coefficients,
        intervals: intervals.map(|row| row.map(|(lo, hi)| [lo, hi])),
    })
}

fn certified_covariance(m: &CertifiedMoments) -> [[f64; 3]; 3] {
    let maximum = (0..3).map(|a| m.cells[a][a]).max().expect("three axes") as f64;
    assert!(maximum > 0.0);
    m.cells.map(|row| row.map(|q| q as f64 / maximum))
}

fn certified_reductions(points: &[[f32; 3]]) -> OrientedBoundsResult<Option<PointReductions>> {
    let mut order = Vec::new();
    reserve_exact(&mut order, points.len(), "sorted point indices")?;
    order.extend(0..points.len());
    let (dimension, _) = affine_analysis(points, &order);
    if dimension != BoundsDimension::Solid {
        return Ok(None);
    }
    let Some(m) = certified_moments(points) else {
        return Ok(None);
    };
    Ok(Some(PointReductions {
        sorted_indices: order,
        anchor: canonical_anchor(points),
        covariance: certified_covariance(&m),
        dimension,
        planar_normal: None,
    }))
}

fn certified_bounds(points: &[[f32; 3]]) -> OrientedBoundsResult<OrientedBox> {
    validate_points(points)?;
    let Some(r) = certified_reductions(points)? else {
        return oriented_bounds(points, BoundsMethod::PrincipalAxes);
    };
    Ok(evaluate_frame(
        points,
        &r.sorted_indices,
        r.anchor,
        principal_axes(r.covariance),
        r.dimension,
        None,
        FrameProvenance::PrincipalAxes,
    ))
}

fn certified_prepared(points: &[[f32; 3]]) -> OrientedBoundsResult<PreparedOrientedBounds> {
    validate_points(points)?;
    let mut stored = Vec::new();
    reserve_exact(&mut stored, points.len(), "stored points")?;
    stored.extend_from_slice(points);
    let r = match certified_reductions(points)? {
        Some(r) => r,
        None => prepare_reductions(points)?,
    };
    Ok(PreparedOrientedBounds {
        points: stored,
        sorted_indices: r.sorted_indices,
        anchor: r.anchor,
        dimension: r.dimension,
        covariance: r.covariance,
        planar_normal: r.planar_normal,
        axis_aligned: OnceLock::new(),
        hull: OnceLock::new(),
        frame_cache: Default::default(),
    })
}

#[cfg(test)]
mod tests {
    include!("oriented_bounds_certified_moments_prepared_tests.rs");
    use super::super::rich_contract_tests::{
        check_pca_residual, check_solid_rich, geometry_bits, report_bits,
    };
    use super::*;

    fn boundary_cloud(a: f32, d: f32) -> Vec<[f32; 3]> {
        vec![
            [a, d, 0.0],
            [-a, -d, 0.0],
            [0.0, a, 0.0],
            [0.0, -a, 0.0],
            [0.0, 0.0, a],
            [0.0, 0.0, -a],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    }

    fn frozen_clouds() -> Vec<Vec<[f32; 3]>> {
        [include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),
          "/../../benchmarks/fixtures/oriented-bounds/cloud-256.obp")).as_slice(),
         include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),
          "/../../benchmarks/fixtures/oriented-bounds/cloud-4k.obp")).as_slice()]
        .map(|bytes| {
            assert_eq!(&bytes[..4], b"OBP1");
            let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap()) as usize;
            assert_eq!(bytes.len(), 12 + 12 * count);
            bytes[12..].chunks_exact(12).map(|p| std::array::from_fn(|a|
                f32::from_le_bytes(p[a*4..a*4+4].try_into().unwrap()))).collect()
        }).into()
    }

    #[test]
    fn analytic_midpoints_refine_to_even_cells_without_permutation_dispatch() {
        let mut guard_refusals = 0;
        let mut admitted = 0;
        for m in 0..8 {
            for sign in [-1.0, 1.0] {
                let d = sign * (2 * m + 1) as f32 * 2_f32.powi(-37);
                for adjacent in [d.next_down(), d, d.next_up()] {
                    let mut points = boundary_cloud(1.0, adjacent);
                    for _ in 0..3 {
                        let Some(exact) = exact_moments(&points) else {
                            // Adjacent f32 dyadics can require more mantissa
                            // span than the unchanged i128 guard admits. Keep
                            // those controls and verify historical fallback,
                            // rather than weakening the arithmetic guard.
                            assert!(certified_moments(&points).is_none());
                            assert_eq!(
                                certified_bounds(&points).unwrap(),
                                oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap()
                            );
                            guard_refusals += 1;
                            points.reverse();
                            points.rotate_left(3);
                            continue;
                        };
                        admitted += 1;
                        let expected =
                            exact_cells(&exact, exact_power(&exact).unwrap() - GRID_BITS);
                        let hybrid = certified_moments(&points).unwrap();
                        assert_eq!(hybrid.cells, expected);
                        assert!(hybrid.refined);
                        if adjacent.to_bits() == d.to_bits() {
                            let rounded = if m % 2 == 0 { m } else { m + 1 };
                            assert_eq!(hybrid.cells[0][1], (sign as i64) * rounded);
                        }
                        points.reverse();
                        points.rotate_left(3);
                    }
                }
            }
        }
        assert!(admitted > 0 && guard_refusals > 0);
    }

    #[test]
    fn full_rich_frozen_clouds_and_prepared_results_keep_geometry_quality() {
        let mut fast_coefficients = 0;
        for original in frozen_clouds()
            .into_iter()
            .chain([boundary_cloud(1.5, 2_f32.powi(-35))])
        {
            let snapshot = original
                .iter()
                .map(|p| p.map(f32::to_bits))
                .collect::<Vec<_>>();
            let first = certified_bounds(&original).unwrap();
            for mut points in [
                original.clone(),
                original.iter().rev().copied().collect(),
                {
                    let mut p = original.clone();
                    let rotation = 17 % p.len();
                    p.rotate_left(rotation);
                    p
                },
            ] {
                let b = certified_bounds(&points).unwrap();
                check_solid_rich(&points, &b);
                check_pca_residual(&points, &b);
                assert_eq!(geometry_bits(&first), geometry_bits(&b));
                let prepared = certified_prepared(&points).unwrap();
                let p = prepared.bounds(BoundsMethod::PrincipalAxes).unwrap();
                assert_eq!(report_bits(&b, true), report_bits(&p, true));
                let hybrid = certified_moments(&points).unwrap();
                fast_coefficients += hybrid.certified_coefficients;
                let exact = exact_moments(&points).unwrap();
                assert_eq!(
                    hybrid.cells,
                    exact_cells(&exact, exact_power(&exact).unwrap() - GRID_BITS)
                );
                // Owned preparation must not retain borrowed caller storage.
                points[0] = [99.0, -88.0, 77.0];
                assert_eq!(
                    report_bits(&p, true),
                    report_bits(&prepared.bounds(BoundsMethod::PrincipalAxes).unwrap(), true)
                );
            }
            assert_eq!(
                snapshot,
                original
                    .iter()
                    .map(|p| p.map(f32::to_bits))
                    .collect::<Vec<_>>()
            );
        }
        assert!(fast_coefficients > 0);
    }

    #[test]
    fn rich_quality_covers_tied_near_tied_near_planar_and_extreme_solid_spectra() {
        let mut solid_checks = 0;
        let mut underflow_fallback_checks = 0;
        for mode in 0..4 {
            let base: Vec<[f32; 3]> = [-1.0_f32, 1.0]
                .into_iter()
                .flat_map(|x| {
                    [-1.0_f32, 1.0].into_iter().flat_map(move |y| {
                        [-1.0_f32, 1.0].into_iter().map(move |z| match mode {
                            0 => [x, y, z],
                            1 => [x, y * (1.0 + 2_f32.powi(-22)), z * (1.0 + 2_f32.powi(-23))],
                            2 => [x + 0.125 * y, y + 0.25 * z, z * 2_f32.powi(-30)],
                            _ => [
                                1.0 + x * 2_f32.powi(-20),
                                2.0 + y * 2_f32.powi(-20),
                                3.0 + z * 2_f32.powi(-20),
                            ],
                        })
                    })
                })
                .collect();
            for scale in [2.0_f64.powi(-130) as f32, 1.0, 2_f32.powi(120)] {
                let mut points: Vec<_> = base.iter().map(|p| p.map(|v| v * scale)).collect();
                let first = certified_bounds(&points).unwrap();
                for _ in 0..3 {
                    let b = certified_bounds(&points).unwrap();
                    if b.dimension == BoundsDimension::Solid {
                        check_solid_rich(&points, &b);
                        check_pca_residual(&points, &b);
                        solid_checks += 1;
                    } else {
                        // Stored f32 underflow can flatten the smallest
                        // near-planar fixture. Retain it as a full-bit
                        // historical fallback control, not as a fake Solid.
                        assert!(mode == 2 || mode == 3);
                        assert_eq!(scale, 2.0_f64.powi(-130) as f32);
                        assert_eq!(
                            b.dimension,
                            if mode == 2 {
                                BoundsDimension::Planar
                            } else {
                                BoundsDimension::Point
                            }
                        );
                        assert!(certified_reductions(&points).unwrap().is_none());
                        assert_eq!(
                            report_bits(&b, true),
                            report_bits(
                                &oriented_bounds(&points, BoundsMethod::PrincipalAxes).unwrap(),
                                true
                            )
                        );
                        underflow_fallback_checks += 1;
                    }
                    assert_eq!(geometry_bits(&first), geometry_bits(&b));
                    let p = certified_prepared(&points)
                        .unwrap()
                        .bounds(BoundsMethod::PrincipalAxes)
                        .unwrap();
                    assert_eq!(report_bits(&b, true), report_bits(&p, true));
                    points.reverse();
                    points.rotate_left(3);
                }
            }
        }
        assert!(solid_checks > 0 && underflow_fallback_checks > 0);
    }

    #[test]
    #[ignore = "root-only exact BigInt replay export, not a timing producer"]
    fn export_canonical_cells_for_independent_replay() {
        use std::io::Write;
        let target = std::env::var("PHOTONMESH_CERTIFIED_MOMENTS_EXPORT").expect("new export file");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(target)
            .unwrap();
        let mut cases = frozen_clouds();
        for m in 0..8 {
            for sign in [-1.0, 1.0] {
                cases.push(boundary_cloud(
                    1.0,
                    sign * (2 * m + 1) as f32 * 2_f32.powi(-37),
                ));
            }
        }
        cases.push(boundary_cloud(1.5, 2_f32.powi(-35)));
        for scale in [2.0_f64.powi(-130) as f32, 2_f32.powi(110)] {
            cases.push(
                boundary_cloud(1.5, 2_f32.powi(-35))
                    .iter()
                    .map(|p| p.map(|v| v * scale))
                    .collect(),
            );
        }
        let mut translated = cases[0].clone();
        for p in &mut translated {
            for v in p {
                *v += 8192.0;
            }
        }
        cases.push(translated);
        for (case, points) in cases.iter().enumerate() {
            let m = certified_moments(points).unwrap();
            writeln!(file,"{{\"case\":{case},\"grid_bits\":{GRID_BITS},\"source_bits\":{:?},\"grid_exponent\":{},\"cells\":{:?},\"refined\":{},\"certified_coefficients\":{},\"intervals\":{:?}}}",
                points.iter().map(|p|p.map(f32::to_bits)).collect::<Vec<_>>(),m.grid_exponent,m.cells,m.refined,m.certified_coefficients,m.intervals).unwrap();
        }
    }

    #[test]
    fn signed_integer_rounding_ties_and_large_shifts() {
        for value in -2048_i128..=2048 {
            for bits in 1..12 {
                let divisor = 1_i128 << bits;
                let magnitude = value.unsigned_abs() as i128;
                let floor = magnitude / divisor;
                let remainder = magnitude % divisor;
                let expected = floor
                    + i128::from(
                        2 * remainder > divisor || (2 * remainder == divisor && floor % 2 != 0),
                    );
                assert_eq!(
                    round_integer_shift(value, -bits),
                    (if value < 0 { -expected } else { expected }) as i64
                );
            }
        }
        assert_eq!(round_integer_shift(i128::MIN, -128), 0);
        assert_eq!(round_integer_shift(i128::MAX, -129), 0);
        assert_eq!(round_integer_shift(-3, 4), -48);
    }

    #[test]
    fn certified_cells_match_exact_target_across_permutations_scales_and_translations() {
        let mut fast = 0;
        let mut refined = 0;
        for seed in 1..80_u32 {
            let mut state = seed;
            let base: Vec<[f32; 3]> = (0..97)
                .map(|_| {
                    std::array::from_fn(|axis| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (((state >> 8) as i32 % 1023 - 511) as f32) * 2_f32.powi(axis as i32 - 9)
                    })
                })
                .collect();
            for scale in [2.0_f64.powi(-130) as f32, 1.0, 2_f32.powi(110)] {
                for offset in [0.0, 8192.0] {
                    let mut points: Vec<_> = base
                        .iter()
                        .map(|p| p.map(|v| (v + offset) * scale))
                        .collect();
                    let Some(exact) = exact_moments(&points) else {
                        continue;
                    };
                    let Some(power) = exact_power(&exact) else {
                        continue;
                    };
                    let expected = exact_cells(&exact, power - GRID_BITS);
                    for _ in 0..3 {
                        let hybrid = certified_moments(&points).unwrap();
                        assert_eq!(hybrid.grid_exponent, power - GRID_BITS);
                        assert_eq!(hybrid.cells, expected);
                        fast += usize::from(!hybrid.refined);
                        refined += usize::from(hybrid.refined);
                        points.reverse();
                        points.rotate_left(17);
                    }
                }
            }
        }
        assert!(
            fast > 0 && refined > 0,
            "exercise certificates and actual exact refinement"
        );
    }

    #[test]
    fn metadata_and_nonfinite_refusals_are_not_float_ambiguity_dispatches() {
        assert!(certified_moments(&[]).is_none());
        assert!(certified_moments(&[[f32::NAN, 0.0, 0.0]]).is_none());
        assert!(
            certified_moments(&[[f32::MAX, 1.0, 0.0], [f32::from_bits(1), 0.0, 1.0]]).is_none()
        );
        assert!(certified_moments(&[[1.0, 1.0, 1.0]; 8]).is_none());
        let planar = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(
            certified_bounds(&planar).unwrap(),
            oriented_bounds(&planar, BoundsMethod::PrincipalAxes).unwrap()
        );
    }
}
