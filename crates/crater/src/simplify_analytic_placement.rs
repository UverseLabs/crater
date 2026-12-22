//! Rejected analytical placement prototype, retained only for tests.
//! It is not selected by production simplification. Floating cancellation and
//! collapse history can differ from sampled placement.
use super::{DVec3, Quadric};

pub(super) fn stationary_parameter(
    quadric: Quadric,
    start: DVec3,
    end: DVec3,
    q_start: f64,
) -> Option<f64> {
    let direction = end - start;
    // Reuse Q*d for both curvature and the derivative, using Q's symmetry.
    let product = DVec3::new(
        quadric.xx * direction.x + quadric.xy * direction.y + quadric.xz * direction.z,
        quadric.xy * direction.x + quadric.yy * direction.y + quadric.yz * direction.z,
        quadric.xz * direction.x + quadric.yz * direction.y + quadric.zz * direction.z,
    );
    let curvature = direction.dot(product);
    let half_derivative = start.dot(product) + quadric.linear().dot(direction);
    let denominator = 2.0 * curvature;
    if denominator.is_finite() && half_derivative.is_finite() {
        return (denominator.abs() > 1.0e-30)
            .then(|| (-half_derivative / curvature).clamp(0.0, 1.0));
    }
    // Unusable intermediate arithmetic retains the original sampled fallback.
    let q_end = quadric.evaluate(end);
    let q_mid = quadric.evaluate((start + end) * 0.5);
    let denominator = 4.0 * (q_start + q_end - 2.0 * q_mid);
    (denominator.abs() > 1.0e-30)
        .then(|| ((3.0 * q_start + q_end - 4.0 * q_mid) / denominator).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simplify::{SimplifyPlacement, best_position, round_to_mesh_position};

    #[test]
    fn stationary_point_matches_independent_plane_minimum_and_clamps() {
        for center in [-4.0, -0.25, 0.0, 0.125, 0.75, 1.0, 5.0] {
            let q = Quadric::plane(DVec3::X, -center, 3.0);
            let t = stationary_parameter(q, DVec3::ZERO, DVec3::X, q.evaluate(DVec3::ZERO));
            assert_eq!(t, Some(center.clamp(0.0, 1.0)));
        }
    }

    #[test]
    fn curvature_threshold_keeps_original_denominator_units() {
        for xx in [0.0, 0.25e-30, 0.5e-30, 0.75e-30, 1.0e-30] {
            let q = Quadric {
                xx,
                xw: -0.25 * xx,
                ..Quadric::default()
            };
            assert_eq!(
                stationary_parameter(q, DVec3::ZERO, DVec3::X, 0.0).is_some(),
                2.0 * xx > 1.0e-30,
            );
        }
    }

    #[test]
    fn translated_plane_avoids_sampled_constant_cancellation() {
        let center = 1.0e9;
        let q = Quadric::plane(DVec3::X, -center, 1.0);
        let start = DVec3::new(center - 2.0, 0.0, 0.0);
        let end = DVec3::new(center + 2.0, 0.0, 0.0);
        assert_eq!(
            stationary_parameter(q, start, end, q.evaluate(start)),
            Some(0.5)
        );
    }

    #[test]
    fn resolved_scores_are_at_f32_storage_precision_in_both_placements() {
        let q = Quadric::plane(DVec3::X, -0.123456789, 2.0);
        for placement in [
            SimplifyPlacement::EdgeConstrained,
            SimplifyPlacement::Unconstrained,
        ] {
            let (point, parameter, cost) =
                best_position(q, DVec3::ZERO, DVec3::X, placement).unwrap();
            assert_eq!(round_to_mesh_position(point), Some(point));
            assert_eq!(cost.to_bits(), q.evaluate(point).to_bits());
            assert!((0.0..=1.0).contains(&parameter));
        }
    }

    #[test]
    fn plane_sum_stationary_point_matches_independent_gradient() {
        let q = Quadric::plane(DVec3::X, -0.25, 2.0)
            + Quadric::plane(DVec3::Y, 0.5, 3.0)
            + Quadric::plane(DVec3::Z, -0.75, 4.0);
        let start = DVec3::new(-1.0, -2.0, -3.0);
        let end = DVec3::new(2.0, 3.0, 4.0);
        let direction = end - start;
        let expected = -(2.0 * (start.x - 0.25) * direction.x
            + 3.0 * (start.y + 0.5) * direction.y
            + 4.0 * (start.z - 0.75) * direction.z)
            / (2.0 * direction.x * direction.x
                + 3.0 * direction.y * direction.y
                + 4.0 * direction.z * direction.z);
        let actual = stationary_parameter(q, start, end, q.evaluate(start)).unwrap();
        assert!((actual - expected).abs() < 1.0e-15);
    }

    #[test]
    fn coincident_signed_zero_and_indefinite_edges_keep_available_choices() {
        let q = Quadric {
            xx: -1.0,
            xw: 0.25,
            ..Quadric::default()
        };
        assert_eq!(
            stationary_parameter(q, DVec3::ZERO, DVec3::X, 0.0),
            Some(0.25)
        );
        assert_eq!(stationary_parameter(q, DVec3::ZERO, DVec3::ZERO, 0.0), None);
        for zero in [0.0, -0.0] {
            let p = DVec3::splat(zero);
            assert_eq!(stationary_parameter(Quadric::default(), p, p, 0.0), None);
        }
        // The stationary maximum must not displace the cheaper endpoint.
        let (_, _, cost) =
            best_position(q, DVec3::ZERO, DVec3::X, SimplifyPlacement::EdgeConstrained).unwrap();
        assert_eq!(cost.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn nonfinite_analytic_intermediates_use_frozen_sampled_fallback() {
        for value in [f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let q = Quadric {
                xx: value,
                xw: value,
                ww: value,
                ..Quadric::default()
            };
            let start = DVec3::new(2.0, 0.0, 0.0);
            let end = DVec3::new(4.0, 0.0, 0.0);
            let q_start = q.evaluate(start);
            let q_end = q.evaluate(end);
            let q_mid = q.evaluate((start + end) * 0.5);
            let denominator = 4.0 * (q_start + q_end - 2.0 * q_mid);
            let expected = (denominator.abs() > 1.0e-30)
                .then(|| ((3.0 * q_start + q_end - 4.0 * q_mid) / denominator).clamp(0.0, 1.0));
            assert_eq!(
                stationary_parameter(q, start, end, q_start).map(f64::to_bits),
                expected.map(f64::to_bits)
            );
        }
    }
}
