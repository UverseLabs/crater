//! Independent validation for known proper-similarity paired fits.
//! This does not call either production registration solver.
use serde::Serialize;

pub const CONTRACT: &str = "known-proper-similarity-pairs-f32-conditioned-diagonal-v1";
pub const MINIMUM_SCATTER_RATIO: f64 = 1.0e-4;
pub const INPUT_RESIDUAL_FACTOR: f64 = 2.0e-6;
pub const OUTPUT_ERROR_FACTOR: f64 = 2.0e-5;
pub const LINEAR_ERROR: f64 = 4.0e-5;
pub const SCALE_AGREEMENT: f64 = 3.0e-5;

#[derive(Debug, Serialize)]
pub struct SimilarityFitComparison {
    pub contract: &'static str,
    pub pairs_checked: usize,
    pub source_diagonal: f64,
    pub scatter_ratio: f64,
    pub allowed_position_error: f64,
    pub maximum_position_error: f64,
    pub maximum_residual: f64,
    pub maximum_linear_error: f64,
    pub maximum_translation_error: f64,
    pub scale: f64,
    pub scale_spread: f64,
    pub normalized_orthogonality_error: f64,
    pub normalized_determinant: f64,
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

fn similarity_quality(matrix: &[f64; 16]) -> Result<(f64, f64, f64, f64), &'static str> {
    if !matrix.iter().all(|value| value.is_finite()) || matrix[12..] != [0.0, 0.0, 0.0, 1.0] {
        return Err("nonfinite or non-affine matrix");
    }
    let norms: [f64; 3] = std::array::from_fn(|column| {
        (0..3)
            .map(|row| matrix[row * 4 + column].powi(2))
            .sum::<f64>()
            .sqrt()
    });
    let scale = norms.iter().sum::<f64>() / 3.0;
    if !scale.is_finite() || scale <= 0.0 {
        return Err("non-positive similarity scale");
    }
    let spread = norms
        .iter()
        .map(|norm| (norm - scale).abs() / scale)
        .fold(0.0_f64, f64::max);
    let mut orthogonality = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let dot = (0..3)
                .map(|row| matrix[row * 4 + i] * matrix[row * 4 + j] / (scale * scale))
                .sum::<f64>();
            orthogonality = orthogonality.max((dot - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    let m = matrix;
    let determinant = (m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]))
        / scale.powi(3);
    if !spread.is_finite() || !orthogonality.is_finite() || !determinant.is_finite() {
        return Err("matrix arithmetic overflow");
    }
    Ok((scale, spread, orthogonality, determinant))
}

// Symmetric 3x3 Jacobi diagonalization, independent of either fit solver.
fn scatter_ratio(points: &[[f32; 3]], diagonal: f64) -> f64 {
    let mut center = [0.0; 3];
    for point in points {
        for axis in 0..3 {
            center[axis] += f64::from(point[axis]) / points.len() as f64;
        }
    }
    let mut matrix = [[0.0; 3]; 3];
    for point in points {
        let delta: [f64; 3] =
            std::array::from_fn(|axis| (f64::from(point[axis]) - center[axis]) / diagonal);
        for row in 0..3 {
            for column in 0..3 {
                matrix[row][column] += delta[row] * delta[column];
            }
        }
    }
    for _ in 0..32 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if matrix[p][q] == 0.0 {
                continue;
            }
            let angle = 0.5 * (2.0 * matrix[p][q]).atan2(matrix[q][q] - matrix[p][p]);
            let (sine, cosine) = angle.sin_cos();
            let pp = matrix[p][p];
            let qq = matrix[q][q];
            let pq = matrix[p][q];
            matrix[p][p] = cosine * cosine * pp - 2.0 * cosine * sine * pq + sine * sine * qq;
            matrix[q][q] = sine * sine * pp + 2.0 * cosine * sine * pq + cosine * cosine * qq;
            matrix[p][q] = 0.0;
            matrix[q][p] = 0.0;
            let remaining = 3 - p - q;
            let a = matrix[remaining][p];
            let b = matrix[remaining][q];
            matrix[remaining][p] = cosine * a - sine * b;
            matrix[p][remaining] = matrix[remaining][p];
            matrix[remaining][q] = sine * a + cosine * b;
            matrix[q][remaining] = matrix[remaining][q];
        }
    }
    let eigenvalues = [matrix[0][0], matrix[1][1], matrix[2][2]];
    let maximum = eigenvalues.into_iter().fold(0.0, f64::max);
    let residual = matrix[0][1].abs() + matrix[0][2].abs() + matrix[1][2].abs();
    if maximum <= 0.0 || residual > maximum * 1.0e-12 {
        return f64::NAN;
    }
    eigenvalues.into_iter().fold(f64::INFINITY, f64::min) / maximum
}

pub fn compare_known_fit(
    source: &[[f32; 3]],
    target: &[[f32; 3]],
    expected: &[f64; 16],
    output: &[f32; 16],
) -> Result<SimilarityFitComparison, &'static str> {
    if source.len() < 4 || source.len() > 4_000_000 || source.len() != target.len() {
        return Err("invalid paired-point count");
    }
    if !source
        .iter()
        .chain(target)
        .flatten()
        .all(|value| value.is_finite())
    {
        return Err("nonfinite input coordinate");
    }
    let (expected_scale, expected_spread, expected_orthogonality, expected_determinant) =
        similarity_quality(expected)?;
    if expected_spread > 1.0e-12
        || expected_orthogonality > 1.0e-12
        || (expected_determinant - 1.0).abs() > 1.0e-12
        || expected_scale <= 0.0
    {
        return Err("fixture transform is not a proper positive similarity");
    }
    let mut minimum = [f64::INFINITY; 3];
    let mut maximum = [f64::NEG_INFINITY; 3];
    for point in source {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(f64::from(point[axis]));
            maximum[axis] = maximum[axis].max(f64::from(point[axis]));
        }
    }
    let diagonal = distance(minimum, maximum);
    if diagonal <= 0.0 || !diagonal.is_finite() {
        return Err("zero or invalid input extent");
    }
    let ratio = scatter_ratio(source, diagonal);
    if !ratio.is_finite() || ratio < MINIMUM_SCATTER_RATIO {
        return Err("input outside full-dimensional conditioning contract");
    }
    let output = output.map(f64::from);
    let (scale, scale_spread, orthogonality, determinant) = similarity_quality(&output)?;
    if scale_spread > SCALE_AGREEMENT
        || orthogonality > LINEAR_ERROR
        || (determinant - 1.0).abs() > LINEAR_ERROR
    {
        return Err("output is not a proper positive uniform-scale similarity");
    }
    let allowed = OUTPUT_ERROR_FACTOR * diagonal.max(expected_scale * diagonal);
    let mut result = SimilarityFitComparison {
        contract: CONTRACT,
        pairs_checked: source.len(),
        source_diagonal: diagonal,
        scatter_ratio: ratio,
        allowed_position_error: allowed,
        maximum_position_error: 0.0,
        maximum_residual: 0.0,
        maximum_linear_error: 0.0,
        maximum_translation_error: 0.0,
        scale,
        scale_spread,
        normalized_orthogonality_error: orthogonality,
        normalized_determinant: determinant,
    };
    for row in 0..3 {
        for column in 0..3 {
            result.maximum_linear_error = result
                .maximum_linear_error
                .max((output[row * 4 + column] - expected[row * 4 + column]).abs());
        }
        result.maximum_translation_error = result
            .maximum_translation_error
            .max((output[row * 4 + 3] - expected[row * 4 + 3]).abs());
    }
    for (source, target) in source.iter().zip(target) {
        let source = source.map(f64::from);
        let target = target.map(f64::from);
        let known = apply(expected, source);
        if !known.iter().all(|value| value.is_finite())
            || distance(known, target) > INPUT_RESIDUAL_FACTOR * expected_scale.max(1.0) * diagonal
        {
            return Err("target does not match known fixture transform within rounding budget");
        }
        let actual = apply(&output, source);
        result.maximum_position_error = result.maximum_position_error.max(distance(actual, known));
        result.maximum_residual = result.maximum_residual.max(distance(actual, target));
    }
    if result.maximum_linear_error > LINEAR_ERROR * expected_scale.max(1.0)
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

    const EXPECTED: [f64; 16] = [
        0.63, -0.84, 1.4, 0.25, 1.4, 1.05, 0.0, -0.5, -0.84, 1.12, 1.05, 0.75, 0.0, 0.0, 0.0, 1.0,
    ];

    fn points() -> Vec<[f32; 3]> {
        vec![
            [3.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    }

    #[test]
    fn known_positive_similarity_passes() {
        let source = points();
        let target: Vec<_> = source
            .iter()
            .map(|point| apply(&EXPECTED, point.map(f64::from)).map(|value| value as f32))
            .collect();
        let comparison =
            compare_known_fit(&source, &target, &EXPECTED, &EXPECTED.map(|v| v as f32)).unwrap();
        assert!((comparison.scale - 1.75).abs() < 1.0e-6);
    }

    #[test]
    fn rejects_reflection_nonuniform_scale_and_wrong_targets() {
        let source = points();
        let target: Vec<_> = source
            .iter()
            .map(|point| apply(&EXPECTED, point.map(f64::from)).map(|value| value as f32))
            .collect();
        for (slot, value) in [(0, -EXPECTED[0] as f32), (5, 2.0), (15, 0.0)] {
            let mut invalid = EXPECTED.map(|v| v as f32);
            invalid[slot] = value;
            assert!(compare_known_fit(&source, &target, &EXPECTED, &invalid).is_err());
        }
        let mut wrong_target = target.clone();
        wrong_target[0][0] += 0.1;
        assert!(
            compare_known_fit(
                &source,
                &wrong_target,
                &EXPECTED,
                &EXPECTED.map(|v| v as f32)
            )
            .is_err()
        );
    }
}
