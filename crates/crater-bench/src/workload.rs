use crater::Vec3;

/// Returns the deterministic cutter pose used by BoolCompute resident/moving benchmarks.
///
/// External runners must call this function (rather than duplicating the formula) when they
/// compare a moving-pose distribution with BoolCompute. Measured samples use pose indices
/// `1..=pose_count`; pose index zero is the fixture's baked/base pose.
#[must_use]
pub fn resident_translation(base: Vec3, pose_index: usize, pose_count: usize) -> Vec3 {
    // Convert before adding one so even an adversarial `usize::MAX` cannot overflow integer
    // arithmetic. Benchmark CLIs separately apply a practical pose-count cap.
    let phase = std::f32::consts::TAU * pose_index as f32 / (pose_count as f32 + 1.0);
    base + Vec3::new(
        phase.sin() * 0.08,
        (phase.cos() - 1.0) * 0.04,
        (phase * 2.0).sin() * 0.03,
    )
}

/// Relative translation to apply to a fixture whose cutter vertices are already baked at `base`.
#[must_use]
pub fn resident_translation_delta(base: Vec3, pose_index: usize, pose_count: usize) -> Vec3 {
    resident_translation(base, pose_index, pose_count) - base
}

#[cfg(test)]
mod tests {
    use super::{resident_translation, resident_translation_delta};
    use crater::Vec3;

    #[test]
    fn zero_pose_is_the_baked_fixture_pose() {
        let base = Vec3::new(0.45, 0.05, -0.02);
        assert_eq!(resident_translation(base, 0, 30), base);
        assert_eq!(resident_translation_delta(base, 0, 30), Vec3::ZERO);
    }

    #[test]
    fn translation_delta_is_independent_of_the_fixture_base() {
        let a = resident_translation_delta(Vec3::new(0.45, 0.05, -0.02), 20, 30);
        let b = resident_translation_delta(Vec3::new(-9.0, 4.0, 12.0), 20, 30);
        for axis in 0..3 {
            assert!((a[axis] - b[axis]).abs() <= 5.0e-7);
        }
    }

    #[test]
    fn thirty_pose_sequence_keeps_the_pinned_tangent_pose() {
        let pose = resident_translation(Vec3::new(0.55, 0.08, 0.0), 20, 30);
        let expected = Vec3::new(0.486_737_94, 0.015_515_761, 0.029_042_315);
        assert!(
            // `f32` transcendental implementations may differ by a few ULPs across targets.
            (pose - expected).abs().max_element() <= 5.0e-8,
            "pose={pose:?}, expected={expected:?}"
        );
    }
}
