use crater::Mesh;

fn extreme_collinear_shell() -> Mesh {
    let maximum = f32::MAX;
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.25 * maximum, 0.25 * maximum, 0.0],
            [0.5 * maximum, 0.5 * maximum, 0.0],
            [maximum, maximum, 0.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap()
}

#[test]
fn extreme_collinear_facets_cannot_form_a_closed_manifold() {
    let report = extreme_collinear_shell().topology_report();

    assert_eq!(report.degenerate_triangles, 4);
    assert_eq!(report.boundary_edges, 0);
    assert_eq!(report.non_manifold_edges, 0);
    assert_eq!(report.orientation_conflicts, 0);
    assert!(!report.is_closed_manifold());
}

#[test]
fn well_shaped_facets_remain_nondegenerate_at_both_f32_extremes() {
    for scale in [f32::from_bits(1), f32::MAX] {
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(mesh.topology_report().degenerate_triangles, 0);
    }
}
