#[path = "../src/triangulation.rs"]
mod triangulation;

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::{Duration, Instant};

use triangulation::{
    PlanarEdgeProvenance, PlanarPolygon, PlanarRingId, PlanarSegmentProvenance,
    PlanarTriangulationError, PlanarTriangulationOptions, PlanarWorkStage,
    triangulate_planar_polygon, triangulate_planar_polygon_with_options,
};

#[test]
fn holed_cdt_canonicalizes_empty_circles_and_preserves_internal_constraints() {
    // The five vertices left of or on x=0 lie exactly on x*x+y*y=25.
    // The vertical constraint bounds this empty semicircular cell; the
    // rectangle and its square hole remain on its right.
    let mut polygon = PlanarPolygon {
        vertices: vec![
            [-5., 0.], [0., -5.], [12., -5.], [12., 5.], [0., 5.],
            [-3., 4.], [-3., -4.], [6., -1.], [6., 1.], [8., 1.], [8., -1.],
        ],
        outer: vec![1, 2, 3, 4, 5, 0, 6],
        holes: vec![vec![7, 8, 9, 10]],
        constraints: vec![[1, 4]],
    };
    let out = triangulate_planar_polygon(&polygon).unwrap();
    let left: Vec<_> = out.triangles.iter().copied()
        .filter(|t| t.iter().all(|&i| out.vertices[i as usize][0] <= 0.))
        .collect();
    assert_eq!(left, vec![[0, 1, 4], [0, 4, 5], [0, 6, 1]]);
    polygon.outer.reverse();
    polygon.holes[0].reverse();
    assert_eq!(out.triangles, triangulate_planar_polygon(&polygon).unwrap().triangles);

    // A single ULP farther from the center puts this point outside the
    // circle through its four neighbors. Their empty cell excludes it.
    polygon.vertices[0][0] = (-5.0_f64).next_down();
    let perturbed = triangulate_planar_polygon(&polygon).unwrap();
    assert!(perturbed.triangles.contains(&[0, 6, 5]));
    assert!(!perturbed.triangles.contains(&[0, 4, 5]));
    polygon.vertices[0][0] = -5.0;

    // Force the diagonal opposite vertex zero. It cuts the cocircular
    // polygon into two cells; each acquires its own least-index anchor.
    polygon.constraints.push([4, 6]);
    let out = triangulate_planar_polygon(&polygon).unwrap();
    let left: Vec<_> = out.triangles.iter().copied()
        .filter(|t| t.iter().all(|&i| out.vertices[i as usize][0] <= 0.))
        .collect();
    assert_eq!(left, vec![[0, 4, 5], [0, 6, 4], [1, 4, 6]]);
    assert!(out.diagnostics.is_manifold_with_boundary());
}

#[test]
fn concave_hole_domain_matches_native_contour_capability_contract() {
    // This exact rational-coordinate domain is shared with the untimed native
    // MeshLib contour probe. Area, topology and every original boundary edge
    // are checked here without requiring identical interior diagonals.
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [4.0, 4.0],
            [4.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0],
            [0.5, 0.5], [0.5, 1.5], [1.5, 1.5], [1.5, 0.5],
        ],
        outer: (0..8).collect(),
        holes: vec![(8..12).collect()],
        constraints: Vec::new(),
    };
    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.triangles.len(), 12);
    assert_eq!(result.diagnostics.boundary_edges, 12);
    assert_eq!(result.diagnostics.non_manifold_edges, 0);
    assert_eq!(result.diagnostics.domain_area, 19.0);
    assert_eq!(result.diagnostics.triangulated_area, 19.0);
    assert!(result.diagnostics.is_manifold_with_boundary());
    assert_ccw_area_and_edge_incidence(&result.vertices, &result.triangles, 19.0);
    let edges = result.triangle_provenance.iter().flat_map(|triangle| triangle.edges);
    assert_eq!(edges.filter(|edge| !matches!(edge, PlanarEdgeProvenance::Interior)).count(), 12);
}

#[test]
fn concave_polygon_is_deterministic_and_area_exact() {
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0],
        ],
        outer: vec![0, 1, 2, 3, 4, 5],
        ..PlanarPolygon::default()
    };

    let first = triangulate_planar_polygon(&polygon).unwrap();
    let second = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(first, second);
    assert_eq!(
        first.triangles,
        [[0, 1, 3], [0, 3, 5], [1, 2, 3], [3, 4, 5]]
    );
    assert!(first.triangles.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(
        first
            .triangles
            .iter()
            .all(|triangle| triangle[0] < triangle[1] && triangle[0] < triangle[2])
    );

    let mut reoriented = polygon.clone();
    reoriented.outer = vec![3, 2, 1, 0, 5, 4];
    let reoriented = triangulate_planar_polygon(&reoriented).unwrap();
    assert_eq!(reoriented.vertices, first.vertices);
    assert_eq!(reoriented.triangles, first.triangles);
    assert_eq!(
        reoriented.winding.normalized_outer,
        first.winding.normalized_outer
    );
    assert_eq!(first.triangles.len(), 4);
    assert_eq!(first.diagnostics.boundary_edges, 6);
    assert_eq!(first.diagnostics.euler_characteristic, 1);
    assert_eq!(first.diagnostics.domain_area, 5.0);
    assert_eq!(first.diagnostics.triangulated_area, 5.0);
    assert!(first.diagnostics.is_manifold_with_boundary());
    assert!(!first.diagnostics.has_non_manifold_topology());
    assert_ccw_area_and_edge_incidence(&first.vertices, &first.triangles, 5.0);
}

#[test]
fn multiple_holes_are_winding_normalized_and_certified() {
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [2.0, 2.0],
            [4.0, 2.0],
            [4.0, 4.0],
            [2.0, 4.0],
            [6.0, 6.0],
            [8.0, 6.0],
            [8.0, 8.0],
            [6.0, 8.0],
        ],
        // Clockwise outer input.
        outer: vec![0, 3, 2, 1],
        // First is CCW, second is already CW.
        holes: vec![vec![4, 5, 6, 7], vec![8, 11, 10, 9]],
        constraints: Vec::new(),
    };

    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert!(result.winding.outer_reversed);
    assert_eq!(result.winding.holes_reversed, [true, false]);
    assert_eq!(result.triangles.len(), 14);
    assert_eq!(result.diagnostics.boundary_edges, 12);
    assert_eq!(result.diagnostics.euler_characteristic, -1);
    assert_eq!(result.diagnostics.domain_area, 92.0);
    assert_eq!(result.diagnostics.triangulated_area, 92.0);
    assert!(result.diagnostics.is_manifold_with_boundary());
    assert_ccw_area_and_edge_incidence(&result.vertices, &result.triangles, 92.0);

    let boundary_sources = result
        .triangle_provenance
        .iter()
        .flat_map(|triangle| triangle.edges)
        .filter_map(|edge| match edge {
            PlanarEdgeProvenance::RingEdge { ring, input_edge } => Some((ring, input_edge)),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(boundary_sources.len(), 12);
    assert!(boundary_sources.contains(&(PlanarRingId::Outer, 0)));
    assert!(boundary_sources.contains(&(PlanarRingId::Hole(1), 3)));
}

#[test]
fn existing_vertex_constraints_are_preserved_with_provenance() {
    let polygon = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [2.0, 2.0]],
        outer: vec![0, 1, 2, 3],
        holes: Vec::new(),
        constraints: vec![[0, 4], [4, 2]],
    };

    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.triangles.len(), 4);
    assert_eq!(result.diagnostics.required_constraint_edges, 2);
    assert_eq!(result.diagnostics.preserved_constraint_edges, 2);
    let constraints = result
        .triangle_provenance
        .iter()
        .flat_map(|triangle| triangle.edges)
        .filter_map(|edge| match edge {
            PlanarEdgeProvenance::Constraint { input_constraint } => Some(input_constraint),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(constraints, BTreeSet::from([0, 1]));
    assert_ccw_area_and_edge_incidence(&result.vertices, &result.triangles, 16.0);
}

#[test]
fn unused_input_vertices_are_omitted_with_identity_provenance() {
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [100.0, 100.0],
        ],
        outer: vec![0, 1, 2, 3],
        ..PlanarPolygon::default()
    };
    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.vertices.len(), 4);
    assert_eq!(
        result
            .vertex_provenance
            .iter()
            .map(|entry| entry.input_vertex)
            .collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert_eq!(result.diagnostics.unreferenced_vertices, 0);
}

#[test]
fn self_intersection_is_rejected_explicitly() {
    let polygon = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]],
        outer: vec![0, 1, 2, 3],
        ..PlanarPolygon::default()
    };
    let error = triangulate_planar_polygon(&polygon).unwrap_err();
    assert!(matches!(
        error,
        PlanarTriangulationError::SegmentIntersection {
            first: PlanarSegmentProvenance::RingEdge { .. },
            second: PlanarSegmentProvenance::RingEdge { .. }
        }
    ));
}

#[test]
fn collinear_ring_corner_is_rejected_as_ambiguous() {
    let polygon = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]],
        outer: vec![0, 1, 2, 3, 4],
        ..PlanarPolygon::default()
    };
    assert!(matches!(
        triangulate_planar_polygon(&polygon),
        Err(PlanarTriangulationError::SegmentIntersection { .. })
    ));
}

#[test]
fn nested_and_outside_holes_are_rejected() {
    let outside = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 4.0],
            [0.0, 4.0],
            [5.0, 5.0],
            [6.0, 5.0],
            [6.0, 6.0],
            [5.0, 6.0],
        ],
        outer: vec![0, 1, 2, 3],
        holes: vec![vec![4, 5, 6, 7]],
        constraints: Vec::new(),
    };
    assert_eq!(
        triangulate_planar_polygon(&outside).unwrap_err(),
        PlanarTriangulationError::HoleOutside { hole: 0 }
    );

    let nested = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [2.0, 2.0],
            [8.0, 2.0],
            [8.0, 8.0],
            [2.0, 8.0],
            [4.0, 4.0],
            [6.0, 4.0],
            [6.0, 6.0],
            [4.0, 6.0],
        ],
        outer: vec![0, 1, 2, 3],
        holes: vec![vec![4, 5, 6, 7], vec![8, 9, 10, 11]],
        constraints: Vec::new(),
    };
    assert_eq!(
        triangulate_planar_polygon(&nested).unwrap_err(),
        PlanarTriangulationError::OverlappingHoles {
            first: 0,
            second: 1
        }
    );
}

#[test]
fn crossing_and_outside_constraints_are_rejected() {
    let crossing = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
        outer: vec![0, 1, 2, 3],
        holes: Vec::new(),
        constraints: vec![[0, 2], [1, 3]],
    };
    assert!(matches!(
        triangulate_planar_polygon(&crossing),
        Err(PlanarTriangulationError::SegmentIntersection {
            first: PlanarSegmentProvenance::Constraint(_),
            second: PlanarSegmentProvenance::Constraint(_)
        })
    ));

    let outside = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [6.0, 2.0]],
        outer: vec![0, 1, 2, 3],
        holes: Vec::new(),
        constraints: vec![[0, 4]],
    };
    assert!(matches!(
        triangulate_planar_polygon(&outside),
        Err(PlanarTriangulationError::SegmentIntersection { .. })
            | Err(PlanarTriangulationError::ConstraintOutside { .. })
    ));
}

#[test]
fn duplicate_positions_and_repeated_ring_vertices_are_rejected() {
    let repeated = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        outer: vec![0, 1, 2, 1, 3],
        ..PlanarPolygon::default()
    };
    assert_eq!(
        triangulate_planar_polygon(&repeated).unwrap_err(),
        PlanarTriangulationError::RepeatedRingVertex {
            ring: PlanarRingId::Outer,
            vertex: 1
        }
    );

    let duplicate = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-0.0, 0.0]],
        outer: vec![0, 1, 2, 3, 4],
        ..PlanarPolygon::default()
    };
    assert_eq!(
        triangulate_planar_polygon(&duplicate).unwrap_err(),
        PlanarTriangulationError::DuplicatePosition {
            first: 0,
            second: 4
        }
    );
}

#[test]
fn non_manifold_boundary_vertex_reuse_is_rejected() {
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [6.0, 0.0],
            [6.0, 6.0],
            [0.0, 6.0],
            [2.0, 1.0],
            [2.0, 2.0],
            [1.0, 2.0],
        ],
        outer: vec![0, 1, 2, 3],
        // Reusing outer vertex 0 would create two boundary fans at one
        // topological vertex, so it is rejected before triangulation.
        holes: vec![vec![0, 4, 5, 6]],
        constraints: Vec::new(),
    };
    assert_eq!(
        triangulate_planar_polygon(&polygon).unwrap_err(),
        PlanarTriangulationError::RepeatedRingVertex {
            ring: PlanarRingId::Hole(0),
            vertex: 0
        }
    );
}

#[test]
fn exact_predicates_handle_large_nearly_collinear_coordinates() {
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [10_000_000_000_000_000.0, 10_000_000_000_000_000.0],
            [20_000_000_000_000_000.0, 20_000_000_000_000_008.0],
            [0.0, 16.0],
        ],
        outer: vec![0, 1, 2, 3],
        ..PlanarPolygon::default()
    };
    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert!(result.diagnostics.is_manifold_with_boundary());
    assert_eq!(result.triangles.len(), 2);
    assert!(result.diagnostics.domain_area > 0.0);
}

#[test]
fn exact_area_is_translation_invariant_near_1e16() {
    let base = 10_000_000_000_000_000.0;
    let side = 8.0;
    let polygon = PlanarPolygon {
        vertices: vec![
            [base, base],
            [base + side, base],
            [base + side, base + side],
            [base, base + side],
        ],
        outer: vec![0, 1, 2, 3],
        ..PlanarPolygon::default()
    };

    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.diagnostics.domain_area, 64.0);
    assert_eq!(result.diagnostics.triangulated_area, 64.0);
    assert_eq!(result.diagnostics.absolute_area_error, 0.0);
    assert_eq!(result.triangles.len(), 2);
    assert!(result.diagnostics.is_manifold_with_boundary());
}

#[test]
fn exact_area_keeps_the_mixed_scale_orientation_tail() {
    // Fixture 509 from the robust-predicates orient2d corpus. The rounded
    // determinant is zero even though the exact determinant is positive.
    let vertices = vec![
        [-3.415_659_045_336_767e5, 1.1367730236231568e-3],
        [1.133_201_316_509_5e4, -5.313_240_795_883_712e-1],
        [5.280_822_382_858_332e32, -7.385_628_393_587_008e20],
    ];
    let rounded_determinant = (vertices[0][0] - vertices[2][0]) * (vertices[1][1] - vertices[2][1])
        - (vertices[0][1] - vertices[2][1]) * (vertices[1][0] - vertices[2][0]);
    assert_eq!(rounded_determinant, 0.0);
    let polygon = PlanarPolygon {
        vertices,
        outer: vec![0, 1, 2],
        ..PlanarPolygon::default()
    };

    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.triangles, [[0, 1, 2]]);
    assert_eq!(result.diagnostics.domain_area, 1.405_914_291_048_185_2e32);
    assert_eq!(
        result.diagnostics.triangulated_area,
        result.diagnostics.domain_area
    );
    assert_eq!(result.diagnostics.absolute_area_error, 0.0);
}

#[test]
fn collinear_constraint_continuation_at_concave_vertex_is_valid() {
    let polygon = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0],
            [0.5, 1.0],
        ],
        outer: vec![0, 1, 2, 3, 4, 5],
        holes: Vec::new(),
        constraints: vec![[3, 6]],
    };

    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.diagnostics.required_constraint_edges, 1);
    assert_eq!(result.diagnostics.preserved_constraint_edges, 1);
    assert!(result.triangle_provenance.iter().any(|triangle| {
        triangle.edges.contains(&PlanarEdgeProvenance::Constraint {
            input_constraint: 0,
        })
    }));
}

#[test]
fn exact_midpoint_classification_handles_adjacent_large_floats() {
    let base = 10_000_000_000_000_000.0;
    let side = 2.0;
    let rounded_midpoint = base + side * 0.5;
    assert!(rounded_midpoint == base || rounded_midpoint == base + side);
    let polygon = PlanarPolygon {
        vertices: vec![
            [base, base],
            [base + side, base],
            [base + side, base + side],
            [base, base + side],
        ],
        outer: vec![0, 1, 2, 3],
        holes: Vec::new(),
        constraints: vec![[0, 2]],
    };

    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.diagnostics.domain_area, 4.0);
    assert_eq!(result.diagnostics.preserved_constraint_edges, 1);
    assert_eq!(result.triangles, [[0, 1, 2], [0, 2, 3]]);
}

#[test]
fn non_cocircular_quadrilateral_uses_unique_delaunay_diagonal() {
    let polygon = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 2.0]],
        outer: vec![0, 1, 2, 3],
        ..PlanarPolygon::default()
    };

    let result = triangulate_planar_polygon(&polygon).unwrap();
    assert_eq!(result.triangles, [[0, 1, 3], [1, 2, 3]]);
    let interior_edges = result
        .triangle_provenance
        .iter()
        .flat_map(|triangle| {
            let [a, b, c] = triangle.input_vertices;
            [(a, b), (b, c), (c, a)].into_iter().zip(triangle.edges)
        })
        .filter_map(|((from, to), provenance)| {
            (provenance == PlanarEdgeProvenance::Interior).then_some((from.min(to), from.max(to)))
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(interior_edges, BTreeSet::from([(1, 3)]));
}

#[test]
fn input_and_validation_work_limits_return_typed_errors() {
    let square = PlanarPolygon {
        vertices: vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]],
        outer: vec![0, 1, 2, 3],
        ..PlanarPolygon::default()
    };

    let options = PlanarTriangulationOptions {
        max_vertices: 3,
        ..PlanarTriangulationOptions::default()
    };
    assert_eq!(
        triangulate_planar_polygon_with_options(&square, &options).unwrap_err(),
        PlanarTriangulationError::InputLimitExceeded {
            resource: "vertices",
            requested: 4,
            limit: 3,
        }
    );

    let options = PlanarTriangulationOptions {
        max_segments: 3,
        ..PlanarTriangulationOptions::default()
    };
    assert_eq!(
        triangulate_planar_polygon_with_options(&square, &options).unwrap_err(),
        PlanarTriangulationError::InputLimitExceeded {
            resource: "segments",
            requested: 4,
            limit: 3,
        }
    );

    let options = PlanarTriangulationOptions {
        max_output_triangles: 1,
        ..PlanarTriangulationOptions::default()
    };
    assert_eq!(
        triangulate_planar_polygon_with_options(&square, &options).unwrap_err(),
        PlanarTriangulationError::InputLimitExceeded {
            resource: "output triangles",
            requested: 2,
            limit: 1,
        }
    );

    let options = PlanarTriangulationOptions {
        max_segment_pair_tests: 0,
        ..PlanarTriangulationOptions::default()
    };
    assert_eq!(
        triangulate_planar_polygon_with_options(&square, &options).unwrap_err(),
        PlanarTriangulationError::WorkBudgetExceeded {
            stage: PlanarWorkStage::SegmentPairs,
            limit: 0,
        }
    );

    let constrained = PlanarPolygon {
        constraints: vec![[0, 2]],
        ..square
    };
    let options = PlanarTriangulationOptions {
        max_point_in_ring_edge_tests: 3,
        ..PlanarTriangulationOptions::default()
    };
    assert_eq!(
        triangulate_planar_polygon_with_options(&constrained, &options).unwrap_err(),
        PlanarTriangulationError::WorkBudgetExceeded {
            stage: PlanarWorkStage::PointInRingEdges,
            limit: 3,
        }
    );

    let two_holes = PlanarPolygon {
        vertices: vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [2.0, 2.0],
            [3.0, 2.0],
            [3.0, 3.0],
            [2.0, 3.0],
            [6.0, 6.0],
            [7.0, 6.0],
            [7.0, 7.0],
            [6.0, 7.0],
        ],
        outer: vec![0, 1, 2, 3],
        holes: vec![vec![4, 5, 6, 7], vec![8, 9, 10, 11]],
        constraints: Vec::new(),
    };
    let options = PlanarTriangulationOptions {
        max_hole_pair_tests: 0,
        ..PlanarTriangulationOptions::default()
    };
    assert_eq!(
        triangulate_planar_polygon_with_options(&two_holes, &options).unwrap_err(),
        PlanarTriangulationError::WorkBudgetExceeded {
            stage: PlanarWorkStage::HolePairs,
            limit: 0,
        }
    );
}

/// Manual 11-sample microbenchmark on one synthetic simple polygon. The local
/// ear-clipping control and the library path are checked for triangle count,
/// positive winding, aggregate floating area, and edge incidence. Those gates
/// do not prove that the two triangulations are geometrically equivalent or
/// that the timings generalize to other polygon distributions.
#[test]
#[ignore = "manual synthetic-polygon timing distribution; not an equivalence proof"]
fn triangulation_ab_distribution_is_validated() {
    let vertex_count = 8_192;
    let vertices = (0..vertex_count)
        .map(|index| {
            let angle = std::f64::consts::TAU * index as f64 / vertex_count as f64;
            let radius = if index % 2 == 0 { 10.0 } else { 6.5 };
            [radius * angle.cos(), radius * angle.sin()]
        })
        .collect::<Vec<_>>();
    let polygon = PlanarPolygon {
        vertices,
        outer: (0..u32::try_from(vertex_count).expect("benchmark vertex count fits u32")).collect(),
        ..PlanarPolygon::default()
    };
    let expected_area = signed_polygon_area(&polygon.vertices).abs();

    let warm_candidate = triangulate_planar_polygon(black_box(&polygon)).unwrap();
    let warm_control = reference_validated_ear_clip(black_box(&polygon.vertices));
    validate_ab_mesh(&polygon.vertices, &warm_candidate.triangles, expected_area);
    validate_ab_mesh(&polygon.vertices, &warm_control, expected_area);

    let mut candidate_samples = Vec::with_capacity(11);
    let mut control_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample % 2 == 0 {
            let start = Instant::now();
            let candidate = triangulate_planar_polygon(black_box(&polygon)).unwrap();
            candidate_samples.push(start.elapsed());
            validate_ab_mesh(&polygon.vertices, &candidate.triangles, expected_area);

            let start = Instant::now();
            let control = reference_validated_ear_clip(black_box(&polygon.vertices));
            control_samples.push(start.elapsed());
            validate_ab_mesh(&polygon.vertices, &control, expected_area);
        } else {
            let start = Instant::now();
            let control = reference_validated_ear_clip(black_box(&polygon.vertices));
            control_samples.push(start.elapsed());
            validate_ab_mesh(&polygon.vertices, &control, expected_area);

            let start = Instant::now();
            let candidate = triangulate_planar_polygon(black_box(&polygon)).unwrap();
            candidate_samples.push(start.elapsed());
            validate_ab_mesh(&polygon.vertices, &candidate.triangles, expected_area);
        }
    }

    let candidate = distribution(&candidate_samples);
    let control = distribution(&control_samples);
    println!(
        "triangulation A/B: vertices={vertex_count}, samples=11, control median={:.3} ms p95={:.3} p99={:.3} MAD={:.3}; candidate median={:.3} ms p95={:.3} p99={:.3} MAD={:.3}; speedup={:.2}x",
        control.median,
        control.p95,
        control.p99,
        control.mad,
        candidate.median,
        candidate.p95,
        candidate.p99,
        candidate.mad,
        control.median / candidate.median,
    );
}

fn assert_ccw_area_and_edge_incidence(
    vertices: &[[f64; 2]],
    triangles: &[[u32; 3]],
    expected_area: f64,
) {
    let area = triangles
        .iter()
        .map(|&[a, b, c]| {
            let value = cross(
                vertices[a as usize],
                vertices[b as usize],
                vertices[c as usize],
            );
            assert!(value > 0.0, "triangle {:?} is not CCW", [a, b, c]);
            value * 0.5
        })
        .sum::<f64>();
    assert!((area - expected_area).abs() <= expected_area.abs().max(1.0) * 1.0e-12);

    let mut edge_counts = BTreeMap::<(u32, u32), (usize, i32)>::new();
    for &[a, b, c] in triangles {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let key = if from < to { (from, to) } else { (to, from) };
            let entry = edge_counts.entry(key).or_default();
            entry.0 += 1;
            entry.1 += if from < to { 1 } else { -1 };
        }
    }
    assert!(
        edge_counts
            .values()
            .all(|&(count, balance)| { count == 1 || (count == 2 && balance == 0) })
    );
}

fn validate_ab_mesh(vertices: &[[f64; 2]], triangles: &[[u32; 3]], expected_area: f64) {
    assert_eq!(triangles.len(), vertices.len() - 2);
    assert_ccw_area_and_edge_incidence(vertices, triangles, expected_area);
}

fn reference_ear_clip(vertices: &[[f64; 2]]) -> Vec<[u32; 3]> {
    let vertex_count = u32::try_from(vertices.len()).expect("reference input fits u32 indices");
    let mut ring = (0..vertex_count).collect::<Vec<_>>();
    let mut triangles = Vec::with_capacity(vertices.len() - 2);
    while ring.len() > 3 {
        let mut clipped = false;
        for current in 0..ring.len() {
            let previous = ring[(current + ring.len() - 1) % ring.len()];
            let vertex = ring[current];
            let next = ring[(current + 1) % ring.len()];
            if cross(
                vertices[previous as usize],
                vertices[vertex as usize],
                vertices[next as usize],
            ) <= 0.0
            {
                continue;
            }
            let contains_vertex = ring.iter().copied().any(|candidate| {
                candidate != previous
                    && candidate != vertex
                    && candidate != next
                    && point_in_triangle(
                        vertices[candidate as usize],
                        vertices[previous as usize],
                        vertices[vertex as usize],
                        vertices[next as usize],
                    )
            });
            if !contains_vertex {
                triangles.push([previous, vertex, next]);
                ring.remove(current);
                clipped = true;
                break;
            }
        }
        assert!(clipped, "reference ear clip became stuck");
    }
    triangles.push([ring[0], ring[1], ring[2]]);
    triangles
}

fn reference_validated_ear_clip(vertices: &[[f64; 2]]) -> Vec<[u32; 3]> {
    for first in 0..vertices.len() {
        let first_next = (first + 1) % vertices.len();
        for second in first + 1..vertices.len() {
            let second_next = (second + 1) % vertices.len();
            if first == second_next || second == first_next {
                continue;
            }
            assert!(
                !segments_intersect(
                    vertices[first],
                    vertices[first_next],
                    vertices[second],
                    vertices[second_next]
                ),
                "reference input is self-intersecting"
            );
        }
    }
    reference_ear_clip(vertices)
}

fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let first = cross(a, b, c);
    let second = cross(a, b, d);
    let third = cross(c, d, a);
    let fourth = cross(c, d, b);
    ((first > 0.0 && second < 0.0) || (first < 0.0 && second > 0.0))
        && ((third > 0.0 && fourth < 0.0) || (third < 0.0 && fourth > 0.0))
}

fn point_in_triangle(point: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    cross(a, b, point) >= 0.0 && cross(b, c, point) >= 0.0 && cross(c, a, point) >= 0.0
}

fn cross(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn signed_polygon_area(vertices: &[[f64; 2]]) -> f64 {
    (0..vertices.len())
        .map(|index| {
            let from = vertices[index];
            let to = vertices[(index + 1) % vertices.len()];
            from[0] * to[1] - from[1] * to[0]
        })
        .sum::<f64>()
        * 0.5
}

#[derive(Clone, Copy)]
struct TimingDistribution {
    median: f64,
    p95: f64,
    p99: f64,
    mad: f64,
}

fn distribution(samples: &[Duration]) -> TimingDistribution {
    let mut values = samples
        .iter()
        .map(|duration| duration.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    let median = percentile(&values, 0.5);
    let mut deviations = values
        .iter()
        .map(|value| (value - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    TimingDistribution {
        median,
        p95: percentile(&values, 0.95),
        p99: percentile(&values, 0.99),
        mad: percentile(&deviations, 0.5),
    }
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * percentile).ceil() as usize;
    sorted[index]
}
