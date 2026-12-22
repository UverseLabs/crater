//! Untimed native endpoint eligibility over captured serial BVH inputs.
//! Root alone reviews, wires and executes. No timings or competitor claims.
use super::*;

#[derive(Default, Debug)]
struct Eligibility {
    face_calls: usize,
    edge_calls: usize,
    segment_calls: usize,
    invalid_scale: usize,
    lower_endpoint_shortcut: usize,
    zero_shortcut: usize,
    upper_endpoint_shortcut: usize,
    original_division: usize,
    positive_zero: usize,
    negative_zero: usize,
    positive_subnormal: usize,
    negative_subnormal: usize,
    nonfinite_numerator: usize,
}

// Only the unchanged projected-face classifier determines fallback eligibility.
fn projected_face_route(point: DVec3, triangle: [DVec3; 3]) -> bool {
    let [a, b, c] = triangle;
    let ab = b - a;
    let ac = c - a;
    let triangle_scale = ab.abs().max(ac.abs()).max_element();
    if triangle_scale > 0.0 && triangle_scale.is_finite() {
        let normalized_b = ab / triangle_scale;
        let normalized_c = ac / triangle_scale;
        let normal = normalized_b.cross(normalized_c);
        let normal_squared = normal.length_squared();
        if normal_squared > 0.0 && normal_squared.is_finite() {
            let point_scaled = (point - a) / triangle_scale;
            let projected = point_scaled - normal * (normal.dot(point_scaled) / normal_squared);
            if let Some(barycentric) =
                dominant_axis_barycentric(DVec3::ZERO, normalized_b, normalized_c, projected)
                && barycentric.into_iter().all(|weight| weight >= 0.0)
            {
                return true;
            }
        }
    }
    false
}

// Independent pre-trial scalar expression. No endpoint shortcut calls.
fn frozen_segment(point: DVec3, a: DVec3, b: DVec3, ia: usize, ib: usize) -> [f64; 3] {
    let edge = b - a;
    let scale = edge.abs().max_element();
    let parameter = if scale > 0.0 && scale.is_finite() {
        let edge = edge / scale;
        let denominator = edge.length_squared();
        (((point - a) / scale).dot(edge) / denominator).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut barycentric = [0.0; 3];
    barycentric[ia] = 1.0 - parameter;
    barycentric[ib] = parameter;
    barycentric
}

fn observe_point(point: DVec3, triangle: [DVec3; 3], count: &mut Eligibility) {
    if projected_face_route(point, triangle) {
        count.face_calls += 1;
        return;
    }
    count.edge_calls += 1;
    for (ia, ib) in EDGES {
        count.segment_calls += 1;
        let a = triangle[ia];
        let b = triangle[ib];
        assert_eq!(
            closest_point_segment_barycentric(point, a, b, ia, ib).map(f64::to_bits),
            frozen_segment(point, a, b, ia, ib).map(f64::to_bits),
            "production/frozen endpoint bits changed p={point:?}, a={a:?}, b={b:?}",
        );
        let edge = b - a;
        let scale = edge.abs().max_element();
        if !(scale > 0.0 && scale.is_finite()) {
            count.invalid_scale += 1;
            continue;
        }
        let edge = edge / scale;
        let denominator = edge.length_squared();
        assert!(denominator.is_finite() && (1.0..=3.0).contains(&denominator));
        let numerator = ((point - a) / scale).dot(edge);
        if numerator == 0.0 {
            if numerator.is_sign_negative() {
                count.negative_zero += 1;
            } else {
                count.positive_zero += 1;
            }
        }
        if numerator.is_subnormal() {
            if numerator.is_sign_negative() {
                count.negative_subnormal += 1;
            } else {
                count.positive_subnormal += 1;
            }
        }
        if !numerator.is_finite() {
            count.nonfinite_numerator += 1;
        }
        if numerator <= -f64::MIN_POSITIVE {
            count.lower_endpoint_shortcut += 1;
        } else if numerator == 0.0 {
            count.zero_shortcut += 1;
        } else if numerator >= denominator {
            count.upper_endpoint_shortcut += 1;
        } else {
            count.original_division += 1;
        }
    }
}

#[test]
#[ignore = "manual untimed endpoint eligibility; no performance measurement"]
fn frozen_serial_bvh_endpoint_eligibility() -> Result<(), Box<dyn Error>> {
    let cube = PreparedProximityMesh::new(&read_frozen_mesh("cube-grid-8.sfp")?)?;
    let sphere = PreparedProximityMesh::new(&read_frozen_mesh("sphere-deformed-24x12.sfp")?)?;
    for (case, prepared_b) in [("cube-cube", &cube), ("cube-sphere", &sphere)] {
        let a = cube.identity();
        let b = prepared_b.instance(Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)))?;
        let options = ProximityOptions::default();
        assert_capture_disabled();
        let before = minimum_instance_distance_mode::<false, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
            a, b, options,
        )?;
        let scope = TraceScope::start();
        let captured = minimum_instance_distance_mode::<false, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
            a, b, options,
        )?;
        let pairs = scope.finish();
        assert_capture_disabled();
        let after = minimum_instance_distance_mode::<false, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
            a, b, options,
        )?;
        assert_eq!(captured, before);
        assert_eq!(captured, after);
        assert_semantic_bits(captured, before);
        assert_semantic_bits(captured, after);
        assert_eq!(pairs.len(), captured.triangle_pair_tests);
        assert!(!pairs.is_empty());
        let mut counts = [Eligibility::default(), Eligibility::default()];
        let mut intersection_returns = 0;
        for pair in pairs.iter().copied() {
            assert_candidate_bits(
                decomposed_pair(pair),
                complete_pair(pair).expect("complete candidate"),
            );
            // Respect production's intersection early return before six vertex calls.
            if intersection_candidates(pair).is_some() {
                intersection_returns += 1;
                continue;
            }
            for point in pair.a {
                observe_point(point, pair.b, &mut counts[0]);
            }
            for point in pair.b {
                observe_point(point, pair.a, &mut counts[1]);
            }
        }
        for count in &counts {
            assert_eq!(count.segment_calls, count.edge_calls * 3);
            assert_eq!(
                count.segment_calls,
                count.invalid_scale
                    + count.lower_endpoint_shortcut
                    + count.zero_shortcut
                    + count.upper_endpoint_shortcut
                    + count.original_division
            );
            assert_eq!(
                count.zero_shortcut,
                count.positive_zero + count.negative_zero
            );
            assert_eq!(
                count.face_calls + count.edge_calls,
                (pairs.len() - intersection_returns) * 3
            );
        }
        println!(
            "UNTIMED_SOURCE_ELIGIBILITY_ONLY case={case} mode=forced-serial-bvh translation_x=3 trace_pairs={} triangle_pair_tests={} node_pair_tests={} intersection_returns={intersection_returns} capture_full_result_bits_verified=true segment_barycentric_bits_verified=true A_to_B={:?} B_to_A={:?}",
            pairs.len(),
            captured.triangle_pair_tests,
            captured.node_pair_tests,
            counts[0],
            counts[1]
        );
        assert_capture_disabled();
    }
    Ok(())
}
