//! Independent validation for known-transform, full-dimensional paired fits.
//! Does not call a production registration solver or certify arbitrary ICP.
use serde::Serialize;

pub const CONTRACT: &str = "known-rigid-pairs-f32-conditioned-diagonal-v1";
pub const MINIMUM_SCATTER_RATIO: f64 = 1.0e-4;
pub const INPUT_RESIDUAL_FACTOR: f64 = 1.0e-6;
pub const OUTPUT_ERROR_FACTOR: f64 = 1.0e-5;
pub const ROTATION_ERROR: f64 = 2.0e-5;

#[derive(Debug, Serialize)]
pub struct RigidFitComparison {
    pub contract: &'static str,
    pub pairs_checked: usize,
    pub source_diagonal: f64,
    pub scatter_ratio: f64,
    pub allowed_position_error: f64,
    pub maximum_position_error: f64,
    pub maximum_residual: f64,
    pub maximum_rotation_error: f64,
    pub maximum_translation_error: f64,
    pub orthogonality_error: f64,
    pub determinant: f64,
}

fn apply(matrix: &[f64; 16], point: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| {
        matrix[r * 4] * point[0]
            + matrix[r * 4 + 1] * point[1]
            + matrix[r * 4 + 2] * point[2]
            + matrix[r * 4 + 3]
    })
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}

fn rigidity(matrix: &[f64; 16]) -> Result<(f64, f64), &'static str> {
    if !matrix.iter().all(|v| v.is_finite()) || matrix[12..] != [0.0, 0.0, 0.0, 1.0] {
        return Err("nonfinite or non-affine matrix");
    }
    let mut error = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let dot = (0..3)
                .map(|k| matrix[k * 4 + i] * matrix[k * 4 + j])
                .sum::<f64>();
            error = error.max((dot - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    let m = matrix;
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    if !error.is_finite() || !det.is_finite() {
        return Err("matrix arithmetic overflow");
    }
    Ok((error, det))
}

// Symmetric 3x3 Jacobi diagonalization, independent of either fit solver.
fn scatter_ratio(points: &[[f32; 3]], diagonal: f64) -> f64 {
    let mut center = [0.0; 3];
    for point in points {
        for k in 0..3 {
            center[k] += f64::from(point[k]) / points.len() as f64;
        }
    }
    let mut matrix = [[0.0; 3]; 3];
    for point in points {
        let d: [f64; 3] = std::array::from_fn(|k| (f64::from(point[k]) - center[k]) / diagonal);
        for i in 0..3 {
            for j in 0..3 {
                matrix[i][j] += d[i] * d[j];
            }
        }
    }
    for _ in 0..32 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if matrix[p][q] == 0.0 {
                continue;
            }
            let angle = 0.5 * (2.0 * matrix[p][q]).atan2(matrix[q][q] - matrix[p][p]);
            let (s, c) = angle.sin_cos();
            let app = matrix[p][p];
            let aqq = matrix[q][q];
            let apq = matrix[p][q];
            matrix[p][p] = c * c * app - 2.0 * c * s * apq + s * s * aqq;
            matrix[q][q] = s * s * app + 2.0 * c * s * apq + c * c * aqq;
            matrix[p][q] = 0.0;
            matrix[q][p] = 0.0;
            let k = 3 - p - q; // The remaining axis in a 3x3 Jacobi rotation.
            let a = matrix[k][p];
            let b = matrix[k][q];
            matrix[k][p] = c * a - s * b;
            matrix[p][k] = matrix[k][p];
            matrix[k][q] = s * a + c * b;
            matrix[q][k] = matrix[k][q];
        }
    }
    let eigen = [matrix[0][0], matrix[1][1], matrix[2][2]];
    let maximum = eigen.into_iter().fold(0.0, f64::max);
    let residual = matrix[0][1].abs() + matrix[0][2].abs() + matrix[1][2].abs();
    if residual > maximum * 1e-12 {
        return f64::NAN; // Never admit an unconverged conditioning estimate.
    }
    eigen.into_iter().fold(f64::INFINITY, f64::min) / maximum
}

/// Validates a fit only when the pairs come from the supplied known proper
/// transform (allowing f32 target rounding) and are comfortably full-dimensional.
/// `expected` is fixture metadata, not a transform copied from either solver.
pub fn compare_known_fit(
    source: &[[f32; 3]],
    target: &[[f32; 3]],
    expected: &[f64; 16],
    output: &[f32; 16],
) -> Result<RigidFitComparison, &'static str> {
    if source.len() < 4 || source.len() > 4_000_000 || source.len() != target.len() {
        return Err("invalid paired-point count");
    }
    if !source.iter().chain(target).flatten().all(|v| v.is_finite()) {
        return Err("nonfinite input coordinate");
    }
    let (expected_orthogonality, expected_det) = rigidity(expected)?;
    if expected_orthogonality > 1e-12 || (expected_det - 1.0).abs() > 1e-12 {
        return Err("fixture transform is not proper rigid");
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for point in source {
        for k in 0..3 {
            lo[k] = lo[k].min(f64::from(point[k]));
            hi[k] = hi[k].max(f64::from(point[k]));
        }
    }
    let diagonal = distance(lo, hi);
    if diagonal <= 0.0 || !diagonal.is_finite() {
        return Err("zero or invalid input extent");
    }
    let ratio = scatter_ratio(source, diagonal);
    if !ratio.is_finite() || ratio < MINIMUM_SCATTER_RATIO {
        return Err("input outside full-dimensional conditioning contract");
    }
    let output = output.map(f64::from);
    let (orthogonality_error, determinant) = rigidity(&output)?;
    if orthogonality_error > ROTATION_ERROR || (determinant - 1.0).abs() > ROTATION_ERROR {
        return Err("output is not a proper rigid transform");
    }
    let allowed = OUTPUT_ERROR_FACTOR * diagonal;
    let mut result = RigidFitComparison {
        contract: CONTRACT,
        pairs_checked: source.len(),
        source_diagonal: diagonal,
        scatter_ratio: ratio,
        allowed_position_error: allowed,
        maximum_position_error: 0.0,
        maximum_residual: 0.0,
        maximum_rotation_error: 0.0,
        maximum_translation_error: 0.0,
        orthogonality_error,
        determinant,
    };
    for row in 0..3 {
        for col in 0..3 {
            result.maximum_rotation_error = result
                .maximum_rotation_error
                .max((output[row * 4 + col] - expected[row * 4 + col]).abs());
        }
        result.maximum_translation_error = result
            .maximum_translation_error
            .max((output[row * 4 + 3] - expected[row * 4 + 3]).abs());
    }
    for (source, target) in source.iter().zip(target) {
        let source = source.map(f64::from);
        let target = target.map(f64::from);
        let known = apply(expected, source);
        if !known.iter().all(|v| v.is_finite())
            || distance(known, target) > INPUT_RESIDUAL_FACTOR * diagonal
        {
            return Err("target does not match known fixture transform within rounding budget");
        }
        let actual = apply(&output, source);
        result.maximum_position_error = result.maximum_position_error.max(distance(actual, known));
        result.maximum_residual = result.maximum_residual.max(distance(actual, target));
    }
    if result.maximum_rotation_error > ROTATION_ERROR
        || result.maximum_translation_error > allowed
        || result.maximum_position_error > allowed
        || result.maximum_residual > allowed
    {
        return Err("fit exceeds independent transform or paired-position quality budget");
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    const IDENTITY: [f64; 16] = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    fn points() -> Vec<[f32; 3]> {
        vec![
            [3., 0., 0.],
            [-3., 0., 0.],
            [0., 2., 0.],
            [0., -2., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ]
    }
    #[test]
    fn known_transform_and_nontrivial_rotation_pass() {
        for scale in [0.001_f32, 1., 1000.] {
            let source: Vec<_> = points().into_iter().map(|p| p.map(|v| v * scale)).collect();
            let expected = [
                0.,
                -1.,
                0.,
                2. * f64::from(scale),
                1.,
                0.,
                0.,
                -3. * f64::from(scale),
                0.,
                0.,
                1.,
                0.5 * f64::from(scale),
                0.,
                0.,
                0.,
                1.,
            ];
            let target: Vec<_> = source
                .iter()
                .map(|p| apply(&expected, p.map(f64::from)).map(|v| v as f32))
                .collect();
            let c = compare_known_fit(&source, &target, &expected, &expected.map(|v| v as f32))
                .unwrap();
            assert!((c.scatter_ratio - 1. / 9.).abs() < 1e-6);
        }
    }
    #[test]
    fn conditioning_is_rotation_invariant_and_scale_relative() {
        let rotation = [
            0.36, -0.48, 0.8, 0., 0.8, 0.6, 0., 0., -0.48, 0.64, 0.6, 0., 0., 0., 0., 1.,
        ];
        for scale in [2.0_f32.powi(-120), 1., 2.0_f32.powi(120)] {
            let rotated: Vec<_> = points()
                .iter()
                .map(|p| apply(&rotation, p.map(f64::from)).map(|v| (v as f32) * scale))
                .collect();
            let comparison =
                compare_known_fit(&rotated, &rotated, &IDENTITY, &IDENTITY.map(|v| v as f32))
                    .unwrap();
            assert!((comparison.scatter_ratio - 1. / 9.).abs() < 1e-6);
        }
        for (height, admitted) in [(0.02, false), (0.04, true)] {
            let rotated: Vec<_> = points()
                .iter()
                .map(|p| {
                    apply(
                        &rotation,
                        [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]) * height],
                    )
                    .map(|v| v as f32)
                })
                .collect();
            assert_eq!(
                compare_known_fit(&rotated, &rotated, &IDENTITY, &IDENTITY.map(|v| v as f32))
                    .is_ok(),
                admitted
            );
        }
    }

    #[test]
    fn full_matrix_checks_reject_residual_only_false_positive() {
        let source = points();
        let mut invalid = IDENTITY.map(|v| v as f32);
        for slot in [0, 5, 10, 15] {
            invalid[slot] = 0.;
            assert!(compare_known_fit(&source, &source, &IDENTITY, &invalid).is_err());
            invalid[slot] = 1.;
        }
        for slot in 0..16 {
            let mut invalid = IDENTITY.map(|v| v as f32);
            invalid[slot] = f32::NAN;
            assert!(compare_known_fit(&source, &source, &IDENTITY, &invalid).is_err());
        }
        let mut reflected = IDENTITY.map(|v| v as f32);
        reflected[0] = -1.;
        assert!(compare_known_fit(&source, &source, &IDENTITY, &reflected).is_err());
        let mut shifted = IDENTITY.map(|v| v as f32);
        shifted[3] = 0.1;
        assert!(compare_known_fit(&source, &source, &IDENTITY, &shifted).is_err());
    }
    #[test]
    fn invalid_fixture_and_rank_deficiency_are_not_admitted() {
        let source = points();
        let output = IDENTITY.map(|v| v as f32);
        assert!(compare_known_fit(&source, &source[..3], &IDENTITY, &output).is_err());
        for factor in [0., 1e-6] {
            let thin: Vec<_> = source.iter().map(|p| [p[0], p[1], p[2] * factor]).collect();
            assert!(compare_known_fit(&thin, &thin, &IDENTITY, &output).is_err());
        }
        let mut target = source.clone();
        target[0][0] += 0.01;
        assert!(compare_known_fit(&source, &target, &IDENTITY, &output).is_err());
        target[0][0] = f32::INFINITY;
        assert!(compare_known_fit(&source, &target, &IDENTITY, &output).is_err());
        let mut bad_expected = IDENTITY;
        bad_expected[0] = -1.;
        assert!(compare_known_fit(&source, &source, &bad_expected, &output).is_err());
    }
}
