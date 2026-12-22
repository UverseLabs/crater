//! Experimental queue scoring keeps original placement/error semantics.
use super::*;

#[test]
fn midpoint_loop_skips_error_limited_edges_and_accepts_later_over_proxy_cap() {
    // All collapsible boundary edges of this folded disk have positive
    // midpoint error but a zero-error endpoint. Its zero-score interior chord
    // is not a legal boundary collapse. A tiny tetrahedron contributes early
    // low-priority candidates with strictly positive resolved error.
    let points = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 3.0],
        [0.01, 0.0, 3.0],
        [0.0, 0.01, 3.0],
        [0.0, 0.0, 3.01],
    ];
    let faces = vec![
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 5, 7],
        [4, 7, 6],
        [5, 6, 7],
    ];
    let source = Mesh::new(points, faces).unwrap();
    let mut vertices = make_vertices(&source);
    accumulate_source_quadrics(&source, &mut vertices);
    let proxy = |a: usize, b: usize| {
        queue_priority(
            vertices[a].quadric + vertices[b].quadric,
            vertices[a].position,
            vertices[b].position,
            SimplifyPlacement::EdgeConstrained,
        )
        .unwrap()
    };
    assert!(proxy(4, 5) < proxy(0, 1));
    assert!(proxy(0, 1) > 0.0);
    let tetra = Candidate {
        low: 4,
        high: 5,
        low_version: 0,
        high_version: 0,
        cost: proxy(4, 5),
        edge_length_squared: (vertices[4].position - vertices[5].position).length_squared(),
    };
    assert!(
        tetra
            .resolve(&vertices, SimplifyPlacement::EdgeConstrained)
            .unwrap()
            .cost
            > 0.0
    );
    let result = simplify_mesh(
        &source,
        MeshSimplifyOptions {
            boundary: SimplifyBoundaryPolicy::Allow,
            maximum_quadric_error: Some(0.0),
            ..MeshSimplifyOptions::triangle_count(5)
        },
    )
    .unwrap();
    assert_eq!(result.report.stop_reason, SimplifyStopReason::TargetReached);
    assert_eq!(result.mesh.triangle_count(), 5);
    assert!(result.report.accepted_collapses > 0);
    assert_eq!(
        result.report.maximum_accepted_quadric_error.to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn midpoint_proxy_above_cap_can_resolve_below_cap_and_unusable_proxy_falls_back() {
    let quadric = Quadric::plane(DVec3::X, 0.0, 1.0);
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let mut vertices = make_vertices(&mesh);
    vertices[0].quadric = quadric;
    let proxy = queue_priority(
        quadric,
        DVec3::ZERO,
        2.0 * DVec3::X,
        SimplifyPlacement::EdgeConstrained,
    )
    .unwrap();
    assert!(proxy > 0.25);
    let candidate = Candidate {
        low: 0,
        high: 1,
        low_version: 0,
        high_version: 0,
        cost: proxy,
        edge_length_squared: 4.0,
    };
    for placement in [
        SimplifyPlacement::EdgeConstrained,
        SimplifyPlacement::Unconstrained,
    ] {
        let resolved = candidate.clone().resolve(&vertices, placement).unwrap();
        assert_eq!(resolved.cost.to_bits(), 0.0_f64.to_bits());
    }
    let enormous = Quadric {
        xx: 1.0e308,
        ..Quadric::default()
    };
    let end = DVec3::new(f64::from(f32::MAX), 0.0, 0.0);
    assert!(!enormous.evaluate(end * 0.5).is_finite());
    assert_eq!(
        queue_priority(
            enormous,
            DVec3::ZERO,
            end,
            SimplifyPlacement::EdgeConstrained
        ),
        Some(0.0)
    );
}

#[test]
fn rounded_midpoint_proxy_bounds_original_resolve_for_both_domains() {
    for scale in [1.0e-20, 1.0, 1.0e20] {
        for offset in [DVec3::ZERO, DVec3::splat(4.0 * scale)] {
            for index in 1..32 {
                let start =
                    round_to_mesh_position(offset + DVec3::new(-scale, scale * 0.1, 0.0)).unwrap();
                let end = round_to_mesh_position(
                    offset + DVec3::new(scale, scale * 0.2, scale * index as f64 / 32.0),
                )
                .unwrap();
                let normal = DVec3::new(1.0, index as f64 / 32.0, 0.25).normalize();
                let q = Quadric::plane(normal, -normal.dot(start), 1.0)
                    + Quadric::plane(DVec3::Z, -end.z, 0.5);
                for placement in [
                    SimplifyPlacement::EdgeConstrained,
                    SimplifyPlacement::Unconstrained,
                ] {
                    let priority = queue_priority(q, start, end, placement).unwrap();
                    let (point, _, error) = best_position(q, start, end, placement).unwrap();
                    assert!(priority.is_finite());
                    assert!(error <= priority);
                    assert_eq!(round_to_mesh_position(point), Some(point));
                }
            }
        }
    }
}

#[test]
fn midpoint_error_exhaustion_and_fresh_repeat_remain_truthful() {
    let source = crate::primitives::deformed_sphere(1.0, 12, 6).unwrap();
    let limited = simplify_mesh(
        &source,
        MeshSimplifyOptions {
            maximum_quadric_error: Some(0.0),
            ..MeshSimplifyOptions::triangle_ratio(0.5)
        },
    )
    .unwrap();
    assert_eq!(limited.report.accepted_collapses, 0);
    assert_eq!(
        limited.report.stop_reason,
        SimplifyStopReason::MaximumQuadricError
    );
    assert_eq!(limited.mesh, source);
    for placement in [
        SimplifyPlacement::EdgeConstrained,
        SimplifyPlacement::Unconstrained,
    ] {
        let options = MeshSimplifyOptions {
            placement,
            ..MeshSimplifyOptions::triangle_ratio(0.5)
        };
        let a = simplify_mesh(&source, options).unwrap();
        let b = source.simplified(options).unwrap();
        assert_eq!(a.mesh, b.mesh);
        assert_eq!(a.report, b.report);
        assert_eq!(
            a.mesh
                .vertices()
                .iter()
                .map(|v| v.map(f32::to_bits))
                .collect::<Vec<_>>(),
            b.mesh
                .vertices()
                .iter()
                .map(|v| v.map(f32::to_bits))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            a.report.maximum_accepted_quadric_error.to_bits(),
            b.report.maximum_accepted_quadric_error.to_bits()
        );
        assert_eq!(
            a.report.accumulated_quadric_error.to_bits(),
            b.report.accumulated_quadric_error.to_bits()
        );
    }
}
