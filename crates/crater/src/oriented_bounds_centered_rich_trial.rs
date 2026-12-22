//! Private borrowed FULL-rich candidate, never selected by a public/prepared API.
//! Historical covariance bits intentionally differ on admitted exact-Solid input.
use super::centered_exact_sum_proof::ExactSum;
use super::*;

#[cfg(test)]
#[path = "oriented_bounds_centered_rich_smoke_tests.rs"]
mod smoke_tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    CenteredExactSolid,
    HistoricalLowerRank,
    HistoricalZeroExtrema,
}

pub(super) fn build(points: &[[f32; 3]]) -> OrientedBoundsResult<OrientedBox> {
    build_with_route(points).map(|(bounds, _)| bounds)
}

pub(super) fn build_with_route(points: &[[f32; 3]]) -> OrientedBoundsResult<(OrientedBox, Route)> {
    validate_points(points)?;
    if !exact_source_solid(points) {
        return historical_validated(points).map(|bounds| (bounds, Route::HistoricalLowerRank));
    }
    let mut minimum = points[0].map(f64::from);
    let mut maximum = minimum;
    for point in &points[1..] {
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(f64::from(point[axis]));
            maximum[axis] = maximum[axis].max(f64::from(point[axis]));
        }
    }
    // Fixed source-metadata rule from the design, not a numerical certificate.
    // Mixed zero extrema retain historical sorted anchor/source selection.
    if minimum.iter().chain(&maximum).any(|&value| value == 0.0) {
        return historical_validated(points).map(|bounds| (bounds, Route::HistoricalZeroExtrema));
    }
    let anchor = std::array::from_fn(|axis| minimum[axis] * 0.5 + maximum[axis] * 0.5);
    let matrix = centered_covariance(points, anchor);
    let axes = principal_axes(matrix);
    // An identity index vector permits reuse of the EXACT unchanged full-rich
    // evaluator, including source witnesses/world projections and every metric.
    // This prototype removes sorting, not N-index allocation/setup/destruction.
    let mut identity = Vec::new();
    reserve_exact(&mut identity, points.len(), "sorted point indices")?;
    identity.extend(0..points.len());
    Ok((
        evaluate_frame(
            points,
            &identity,
            anchor,
            axes,
            BoundsDimension::Solid,
            None,
            FrameProvenance::PrincipalAxes,
        ),
        Route::CenteredExactSolid,
    ))
}

fn historical_validated(points: &[[f32; 3]]) -> OrientedBoundsResult<OrientedBox> {
    let reductions = prepare_reductions(points)?;
    let axes = if points.is_empty() {
        identity_axes()
    } else {
        principal_axes(reductions.covariance)
    };
    let provenance = if points.is_empty() {
        FrameProvenance::WorldAxes
    } else {
        FrameProvenance::PrincipalAxes
    };
    Ok(evaluate_frame(
        points,
        &reductions.sorted_indices,
        reductions.anchor,
        axes,
        reductions.dimension,
        reductions.planar_normal,
        provenance,
    ))
}

fn exact_source_solid(points: &[[f32; 3]]) -> bool {
    let Some(first) = points.first().map(|point| point.map(f64::from)) else {
        return false;
    };
    let Some(second) = points
        .iter()
        .map(|point| point.map(f64::from))
        .find(|&point| point != first)
    else {
        return false;
    };
    let Some(third) = points
        .iter()
        .map(|point| point.map(f64::from))
        .find(|&point| !exact_collinear3(first, second, point))
    else {
        return false;
    };
    points
        .iter()
        .any(|point| exact_orient3(first, second, third, point.map(f64::from)) != 0)
}

pub(super) fn centered_covariance(points: &[[f32; 3]], anchor: [f64; 3]) -> [[f64; 3]; 3] {
    // Private precondition: validated nonempty exact-Solid finite-f32 input.
    // Every stream contains exactly N terms, within the primitive count bound.
    let reciprocal = 1.0 / points.len() as f64;
    let (mean, max_delta) = {
        let mut sums: [ExactSum; 3] = std::array::from_fn(|_| ExactSum::default());
        let mut max_delta = 0.0_f64;
        for point in points {
            let delta = sub(point.map(f64::from), anchor);
            max_delta = max_delta.max(delta[0].abs().max(delta[1].abs()).max(delta[2].abs()));
            for axis in 0..3 {
                sums[axis]
                    .push(delta[axis])
                    .expect("validated f32 deltas/count are finite/bounded");
            }
        }
        (sums.map(|sum| sum.round() * reciprocal), max_delta)
    };
    assert!(
        max_delta > 0.0 && max_delta.is_finite(),
        "exact-Solid centered scale"
    );
    let inverse_scale = max_delta.recip();
    const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let mut sums: [ExactSum; 6] = std::array::from_fn(|_| ExactSum::default());
    for point in points {
        let mut delta = sub(point.map(f64::from), anchor);
        for axis in 0..3 {
            delta[axis] = (delta[axis] - mean[axis]) * inverse_scale;
        }
        for (slot, &(row, column)) in PAIRS.iter().enumerate() {
            sums[slot]
                .push(delta[row] * delta[column])
                .expect("normalized centered terms/count are finite/bounded");
        }
    }
    let mut matrix = [[0.0; 3]; 3];
    for (sum, &(row, column)) in sums.into_iter().zip(&PAIRS) {
        let value = sum.round() * reciprocal;
        matrix[row][column] = value;
        matrix[column][row] = value;
    }
    matrix
}
