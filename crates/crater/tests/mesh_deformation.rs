use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::{Mesh, MeshAttributes, TopologyReport};

#[path = "../src/deformation.rs"]
mod deformation;

use deformation::{
    DeformationConstraints, DeformationError, DeformationHandle, DeformationTopologyHandling,
    DeformationTopologyPolicy, DeformationWeighting, MeshDeformationOptions,
    PreparedMeshDeformation, deform_mesh,
};

fn grid(width: usize, height: usize) -> Mesh {
    let vertices = (0..height)
        .flat_map(|y| (0..width).map(move |x| [x as f32, y as f32, 0.0]))
        .collect::<Vec<_>>();
    let mut triangles = Vec::with_capacity((width - 1) * (height - 1) * 2);
    for y in 0..height - 1 {
        for x in 0..width - 1 {
            let a = (y * width + x) as u32;
            let b = a + 1;
            let c = a + width as u32;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn attributed_grid() -> Mesh {
    let source = grid(4, 4);
    let count = source.vertex_count();
    Mesh::new_with_attributes(
        source.vertices().to_vec(),
        source.triangles().to_vec(),
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; count]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; count]),
            tex_coords_0: Some(
                source
                    .vertices()
                    .iter()
                    .map(|p| [p[0] / 3.0, p[1] / 3.0])
                    .collect(),
            ),
            colors_0: Some(
                (0..count)
                    .map(|index| [index as f32 / count as f32, 0.25, 0.5, 1.0])
                    .collect(),
            ),
        },
        Some(
            (0..source.triangle_count())
                .map(|triangle| (triangle % 5) as u32)
                .collect(),
        ),
    )
    .unwrap()
}

fn topology_connectivity_equal(before: &TopologyReport, after: &TopologyReport) {
    assert_eq!(before.vertex_count, after.vertex_count);
    assert_eq!(before.triangle_count, after.triangle_count);
    assert_eq!(before.boundary_edges, after.boundary_edges);
    assert_eq!(before.non_manifold_edges, after.non_manifold_edges);
    assert_eq!(before.orientation_conflicts, after.orientation_conflicts);
    assert_eq!(before.unreferenced_vertices, after.unreferenced_vertices);
}

#[test]
fn one_handle_translation_propagates_exactly_and_preserves_payloads() {
    let source = attributed_grid();
    let target = [7.0, -3.0, 2.5];
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[DeformationHandle { vertex: 0, target }],
            free_vertices: None,
        },
        MeshDeformationOptions::default(),
    )
    .unwrap();

    for (before, after) in source.vertices().iter().zip(result.mesh.vertices()) {
        let expected = [before[0] + 7.0, before[1] - 3.0, before[2] + 2.5];
        for axis in 0..3 {
            assert!((after[axis] - expected[axis]).abs() <= 1.0e-6);
        }
    }
    assert_eq!(result.mesh.vertices()[0], target);
    assert_eq!(result.report.maximum_handle_error, 0.0);
    assert!(result.report.converged);
    assert_eq!(result.mesh.triangles(), source.triangles());
    assert_eq!(result.mesh.attributes(), source.attributes());
    assert_eq!(
        result.mesh.triangle_materials(),
        source.triangle_materials()
    );
    assert!(result.report.provenance.identity_vertex_map);
    assert!(result.report.provenance.identity_triangle_map);
    topology_connectivity_equal(
        &result.report.topology_before,
        &result.report.topology_after,
    );
}

#[test]
fn boundary_handles_reproduce_planar_quarter_turn() {
    let source = grid(5, 5);
    let mut handles = Vec::new();
    for y in 0..5 {
        for x in 0..5 {
            if x == 0 || y == 0 || x == 4 || y == 4 {
                handles.push(DeformationHandle {
                    vertex: (y * 5 + x) as u32,
                    target: [-(y as f32), x as f32, 3.0],
                });
            }
        }
    }
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &handles,
            free_vertices: None,
        },
        MeshDeformationOptions {
            relative_tolerance: 1.0e-13,
            absolute_tolerance: 1.0e-14,
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap();
    assert!(result.report.converged);
    for y in 0..5 {
        for x in 0..5 {
            let actual = result.mesh.vertices()[y * 5 + x];
            let expected = [-(y as f32), x as f32, 3.0];
            for axis in 0..3 {
                assert!((actual[axis] - expected[axis]).abs() <= 2.0e-5);
            }
        }
    }
}

#[test]
fn explicit_free_set_holds_every_unspecified_vertex() {
    let source = grid(4, 4);
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[DeformationHandle {
                vertex: 0,
                target: [0.0, 0.0, 4.0],
            }],
            free_vertices: Some(&[1, 4, 5]),
        },
        MeshDeformationOptions::default(),
    )
    .unwrap();
    assert_eq!(result.mesh.vertices()[0], [0.0, 0.0, 4.0]);
    assert!(result.mesh.vertices()[1][2] > 0.0);
    assert!(result.mesh.vertices()[4][2] > 0.0);
    assert!(result.mesh.vertices()[5][2] > 0.0);
    for vertex in 0..source.vertex_count() {
        if ![0, 1, 4, 5].contains(&vertex) {
            assert_eq!(result.mesh.vertices()[vertex], source.vertices()[vertex]);
        }
    }
    assert_eq!(result.report.requested_free_vertices, 3);
    assert_eq!(result.report.solved_free_vertices, 3);
}

#[test]
fn disconnected_unanchored_component_and_unreferenced_vertex_stay_unchanged() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            [99.0, 99.0, 99.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[DeformationHandle {
                vertex: 0,
                target: [0.0, 0.0, 2.0],
            }],
            free_vertices: None,
        },
        MeshDeformationOptions::default(),
    )
    .unwrap();
    for vertex in 0..3 {
        assert_eq!(result.mesh.vertices()[vertex][2], 2.0);
    }
    for vertex in 3..7 {
        assert_eq!(result.mesh.vertices()[vertex], source.vertices()[vertex]);
    }
    assert_eq!(result.report.unchanged_unanchored_vertices, 4);
    assert_eq!(result.report.topology_after.unreferenced_vertices, 1);
}

#[test]
fn unreferenced_handle_moves_exactly_without_entering_solver() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[DeformationHandle {
                vertex: 3,
                target: [-1.0, -2.0, -3.0],
            }],
            free_vertices: None,
        },
        MeshDeformationOptions::default(),
    )
    .unwrap();
    assert_eq!(result.mesh.vertices()[3], [-1.0, -2.0, -3.0]);
    assert_eq!(&result.mesh.vertices()[..3], &source.vertices()[..3]);
    assert_eq!(result.report.solved_free_vertices, 0);
}

#[test]
fn closed_manifold_is_supported_and_signed_zero_handle_is_bit_exact() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap();
    let before = source.topology_report();
    assert_eq!(before.boundary_edges, 0);
    assert_eq!(before.non_manifold_edges, 0);
    assert_eq!(before.orientation_conflicts, 0);
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[DeformationHandle {
                vertex: 0,
                target: [-0.0, 0.0, 2.0],
            }],
            free_vertices: Some(&[]),
        },
        MeshDeformationOptions::default(),
    )
    .unwrap();
    assert_eq!(result.mesh.vertices()[0][0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(result.mesh.vertices()[0][2], 2.0);
    assert_eq!(result.report.moved_vertices, 1);
    topology_connectivity_equal(&before, &result.report.topology_after);
}

#[test]
fn orientation_conflict_is_preserved_when_policy_allows_it() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )
    .unwrap();
    assert_eq!(source.topology_report().orientation_conflicts, 1);
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[DeformationHandle {
                vertex: 0,
                target: [0.0, 0.0, 1.0],
            }],
            free_vertices: None,
        },
        MeshDeformationOptions::default(),
    )
    .unwrap();
    assert_eq!(result.report.topology_after.orientation_conflicts, 1);
    assert_eq!(result.mesh.triangles(), source.triangles());
}

fn pathological_soup() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [4, 4, 5]],
    )
    .unwrap()
}

#[test]
fn open_non_manifold_degenerate_soup_is_preserved_by_default() {
    let source = pathological_soup();
    let before = source.topology_report();
    assert!(before.boundary_edges > 0);
    assert!(before.non_manifold_edges > 0);
    assert!(before.degenerate_triangles > 0);
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[DeformationHandle {
                vertex: 2,
                target: [0.0, 1.0, 1.0],
            }],
            free_vertices: None,
        },
        MeshDeformationOptions::default(),
    )
    .unwrap();
    assert_eq!(result.mesh.triangles(), source.triangles());
    topology_connectivity_equal(&before, &result.report.topology_after);
}

#[test]
fn every_topology_pathology_can_be_rejected_independently() {
    let source = pathological_soup();
    for topology in [
        DeformationTopologyPolicy {
            open_boundaries: DeformationTopologyHandling::Reject,
            ..DeformationTopologyPolicy::default()
        },
        DeformationTopologyPolicy {
            non_manifold_edges: DeformationTopologyHandling::Reject,
            ..DeformationTopologyPolicy::default()
        },
        DeformationTopologyPolicy {
            degenerate_triangles: DeformationTopologyHandling::Reject,
            ..DeformationTopologyPolicy::default()
        },
    ] {
        let error = PreparedMeshDeformation::new(
            &source,
            MeshDeformationOptions {
                topology,
                ..MeshDeformationOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(error, DeformationError::TopologyRejected { .. }));
    }

    let orientation = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )
    .unwrap();
    let error = PreparedMeshDeformation::new(
        &orientation,
        MeshDeformationOptions {
            topology: DeformationTopologyPolicy {
                orientation_conflicts: DeformationTopologyHandling::Reject,
                ..DeformationTopologyPolicy::default()
            },
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, DeformationError::TopologyRejected { .. }));

    let unreferenced = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [8.0, 8.0, 8.0],
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let error = PreparedMeshDeformation::new(
        &unreferenced,
        MeshDeformationOptions {
            topology: DeformationTopologyPolicy {
                unreferenced_vertices: DeformationTopologyHandling::Reject,
                ..DeformationTopologyPolicy::default()
            },
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(error, DeformationError::TopologyRejected { .. }));
}

#[test]
fn inverse_length_rejects_coincident_indexed_edge_but_uniform_accepts_it() {
    let source = Mesh::new(
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    PreparedMeshDeformation::new(&source, MeshDeformationOptions::default()).unwrap();
    let error = PreparedMeshDeformation::new(
        &source,
        MeshDeformationOptions {
            weighting: DeformationWeighting::InverseSourceEdgeLength,
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        DeformationError::CoincidentWeightedEdge { .. }
    ));
}

#[test]
fn inverse_length_weighting_solves_finite_nonuniform_edges() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 3], [1, 2, 3]],
    )
    .unwrap();
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[
                DeformationHandle {
                    vertex: 0,
                    target: [0.0, 0.0, 2.0],
                },
                DeformationHandle {
                    vertex: 2,
                    target: [3.0, 0.0, -1.0],
                },
            ],
            free_vertices: Some(&[1, 3]),
        },
        MeshDeformationOptions {
            weighting: DeformationWeighting::InverseSourceEdgeLength,
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap();
    assert!(result.report.converged);
    assert!(result.mesh.vertices()[1][2].is_finite());
    assert!(result.mesh.vertices()[3][2].is_finite());
    assert_eq!(
        result.report.weighting,
        DeformationWeighting::InverseSourceEdgeLength
    );
}

#[test]
fn extreme_scale_and_translation_are_stable_in_f64_solve() {
    for scale in [1.0e-30_f32, 1.0e18_f32] {
        let source = Mesh::new(
            vec![
                [scale, scale, scale],
                [2.0 * scale, scale, scale],
                [scale, 2.0 * scale, scale],
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let shift = if scale < 1.0 { 3.0e-30 } else { 3.0e12 };
        let target = [scale + shift, scale - shift, scale + shift];
        let result = deform_mesh(
            &source,
            DeformationConstraints {
                handles: &[DeformationHandle { vertex: 0, target }],
                free_vertices: None,
            },
            MeshDeformationOptions {
                relative_tolerance: 1.0e-13,
                absolute_tolerance: 0.0,
                ..MeshDeformationOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.mesh.vertices()[0], target);
        assert!(
            result
                .mesh
                .vertices()
                .iter()
                .flatten()
                .all(|x| x.is_finite())
        );
        assert!(result.report.converged);
        assert_eq!(result.report.topology_before.degenerate_triangles, 0);
        assert_eq!(result.report.topology_after.degenerate_triangles, 0);
    }
}

#[test]
fn robust_degeneracy_policy_is_scale_and_permutation_invariant() {
    for scale in [1.0e-30_f32, 1.0, 1.0e18] {
        for triangle in [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let source = Mesh::new(
                vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
                vec![triangle],
            )
            .unwrap();
            let prepared = PreparedMeshDeformation::new(
                &source,
                MeshDeformationOptions {
                    topology: DeformationTopologyPolicy {
                        degenerate_triangles: DeformationTopologyHandling::Reject,
                        ..DeformationTopologyPolicy::default()
                    },
                    ..MeshDeformationOptions::default()
                },
            )
            .unwrap();
            let result = prepared
                .deform(DeformationConstraints {
                    handles: &[DeformationHandle {
                        vertex: 0,
                        target: [0.0, 0.0, scale],
                    }],
                    free_vertices: Some(&[]),
                })
                .unwrap();
            assert_eq!(result.report.topology_before.degenerate_triangles, 0);
            assert_eq!(result.report.topology_after.degenerate_triangles, 0);
        }
    }
}

#[test]
fn truly_collinear_facets_are_rejected_at_every_scale_and_permutation() {
    for scale in [1.0e-30_f32, 1.0, 1.0e18] {
        for triangle in [[0, 1, 2], [1, 2, 0], [2, 1, 0]] {
            let source = Mesh::new(
                vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [2.0 * scale, 0.0, 0.0]],
                vec![triangle],
            )
            .unwrap();
            let error = PreparedMeshDeformation::new(
                &source,
                MeshDeformationOptions {
                    topology: DeformationTopologyPolicy {
                        degenerate_triangles: DeformationTopologyHandling::Reject,
                        ..DeformationTopologyPolicy::default()
                    },
                    ..MeshDeformationOptions::default()
                },
            )
            .unwrap_err();
            assert!(matches!(
                error,
                DeformationError::TopologyRejected {
                    kind: "degenerate triangles",
                    count: 1
                }
            ));
        }
    }
}

#[test]
fn constraints_and_resource_guards_are_deterministic_errors() {
    let source = grid(3, 3);
    let options = MeshDeformationOptions::default();
    assert!(matches!(
        deform_mesh(
            &source,
            DeformationConstraints {
                handles: &[],
                free_vertices: None,
            },
            options,
        ),
        Err(DeformationError::NoHandles)
    ));
    assert!(matches!(
        deform_mesh(
            &source,
            DeformationConstraints {
                handles: &[
                    DeformationHandle {
                        vertex: 0,
                        target: [0.0; 3],
                    },
                    DeformationHandle {
                        vertex: 0,
                        target: [1.0; 3],
                    },
                ],
                free_vertices: None,
            },
            options,
        ),
        Err(DeformationError::DuplicateVertex { .. })
    ));
    assert!(matches!(
        deform_mesh(
            &source,
            DeformationConstraints {
                handles: &[DeformationHandle {
                    vertex: 0,
                    target: [0.0; 3],
                }],
                free_vertices: Some(&[0]),
            },
            options,
        ),
        Err(DeformationError::ConflictingVertexRole { .. })
    ));
    assert!(matches!(
        PreparedMeshDeformation::new(
            &source,
            MeshDeformationOptions {
                maximum_vertices: 8,
                ..options
            }
        ),
        Err(DeformationError::CapacityLimit { .. })
    ));
    assert!(matches!(
        PreparedMeshDeformation::new(
            &source,
            MeshDeformationOptions {
                maximum_unique_edges: 1,
                ..options
            }
        ),
        Err(DeformationError::CapacityLimit { .. })
    ));
    assert!(matches!(
        PreparedMeshDeformation::new(
            &source,
            MeshDeformationOptions {
                maximum_iterations: u32::MAX,
                ..options
            }
        ),
        Err(DeformationError::IterationLimitTooLarge { .. })
    ));
}

#[test]
fn edge_event_capacity_preflight_precedes_topology_scan_and_policy() {
    let source = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]; 1_000_000],
    )
    .unwrap();
    let error = PreparedMeshDeformation::new(
        &source,
        MeshDeformationOptions {
            topology: DeformationTopologyPolicy {
                degenerate_triangles: DeformationTopologyHandling::Reject,
                ..DeformationTopologyPolicy::default()
            },
            maximum_edge_events: 1,
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        DeformationError::CapacityLimit {
            resource: "triangle edge events",
            actual: 3_000_000,
            limit: 1
        }
    ));
}

#[test]
fn low_iteration_limit_is_reported_without_relaxing_handle_exactness() {
    let source = grid(16, 16);
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &[
                DeformationHandle {
                    vertex: 0,
                    target: [0.0, 0.0, 4.0],
                },
                DeformationHandle {
                    vertex: 255,
                    target: [15.0, 15.0, -4.0],
                },
            ],
            free_vertices: None,
        },
        MeshDeformationOptions {
            maximum_iterations: 1,
            relative_tolerance: 0.0,
            absolute_tolerance: 0.0,
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap();
    assert!(!result.report.converged);
    assert_eq!(result.report.completed_iterations, 1);
    assert_eq!(result.mesh.vertices()[0], [0.0, 0.0, 4.0]);
    assert_eq!(result.mesh.vertices()[255], [15.0, 15.0, -4.0]);
}

#[test]
fn repeated_prepared_solve_is_bitwise_deterministic() {
    let source = grid(24, 24);
    let prepared =
        PreparedMeshDeformation::new(&source, MeshDeformationOptions::default()).unwrap();
    assert_eq!(prepared.source_mesh(), &source);
    assert!(prepared.unique_edge_count() > source.vertex_count());
    let handles = [
        DeformationHandle {
            vertex: 0,
            target: [0.0, 0.0, 2.0],
        },
        DeformationHandle {
            vertex: 575,
            target: [23.0, 23.0, -2.0],
        },
    ];
    let constraints = DeformationConstraints {
        handles: &handles,
        free_vertices: None,
    };
    let first = prepared.deform(constraints).unwrap();
    let second = prepared.deform(constraints).unwrap();
    assert_eq!(first.mesh.vertices(), second.mesh.vertices());
    assert_eq!(first.report, second.report);
}

#[test]
fn converged_output_satisfies_uniform_harmonic_equations() {
    let source = grid(9, 9);
    let handles = [
        DeformationHandle {
            vertex: 0,
            target: [0.0, 0.0, 3.0],
        },
        DeformationHandle {
            vertex: 80,
            target: [8.0, 8.0, -2.0],
        },
    ];
    let result = deform_mesh(
        &source,
        DeformationConstraints {
            handles: &handles,
            free_vertices: None,
        },
        MeshDeformationOptions {
            relative_tolerance: 1.0e-13,
            absolute_tolerance: 1.0e-14,
            ..MeshDeformationOptions::default()
        },
    )
    .unwrap();
    assert!(result.report.converged);
    assert!(result.report.final_residual_norm <= result.report.initial_residual_norm * 1.0e-13);

    let mut edges = BTreeSet::new();
    for &[a, b, c] in source.triangles() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            if a != b {
                edges.insert(if a < b { (a, b) } else { (b, a) });
            }
        }
    }
    for vertex in 0..source.vertex_count() {
        if vertex == 0 || vertex == 80 {
            continue;
        }
        let source_position = source.vertices()[vertex];
        let output_position = result.mesh.vertices()[vertex];
        let displacement = [
            output_position[0] - source_position[0],
            output_position[1] - source_position[1],
            output_position[2] - source_position[2],
        ];
        let mut balance = [0.0_f32; 3];
        for &(a, b) in &edges {
            let neighbor = if a as usize == vertex {
                Some(b as usize)
            } else if b as usize == vertex {
                Some(a as usize)
            } else {
                None
            };
            if let Some(neighbor) = neighbor {
                let neighbor_source = source.vertices()[neighbor];
                let neighbor_output = result.mesh.vertices()[neighbor];
                for axis in 0..3 {
                    let neighbor_displacement = neighbor_output[axis] - neighbor_source[axis];
                    balance[axis] += displacement[axis] - neighbor_displacement;
                }
            }
        }
        for component in balance {
            assert!(
                component.abs() <= 2.0e-5,
                "vertex {vertex} residual {component}"
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Distribution {
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mad_ms: f64,
}

fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * quantile).ceil() as usize;
    sorted[index]
}

fn distribution(samples: &[Duration]) -> Distribution {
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
    Distribution {
        median_ms: median,
        p95_ms: percentile(&values, 0.95),
        p99_ms: percentile(&values, 0.99),
        mad_ms: percentile(&deviations, 0.5),
    }
}

/// Manual internal A/B. Both lanes solve identical moving handle targets; the
/// prepared lane only reuses topology/graph preprocessing. This is neither an
/// exact-result-cache lane nor a comparison against a vendor implementation.
#[test]
#[ignore = "manual internal preprocessing-amortization benchmark"]
fn prepared_graph_ab_reports_median_p95_p99_and_mad() {
    let source = grid(96, 96);
    let options = MeshDeformationOptions::default();
    let prepared = PreparedMeshDeformation::new(&source, options).unwrap();
    let mut cold = Vec::new();
    let mut warm = Vec::new();
    for sample in 0..31 {
        let z = sample as f32 * 0.03125 + 0.5;
        let handles = [
            DeformationHandle {
                vertex: 0,
                target: [0.0, 0.0, z],
            },
            DeformationHandle {
                vertex: (96 * 96 - 1) as u32,
                target: [95.0, 95.0, -z],
            },
        ];
        let constraints = DeformationConstraints {
            handles: &handles,
            free_vertices: None,
        };
        let start = Instant::now();
        let cold_result = deform_mesh(black_box(&source), constraints, options).unwrap();
        cold.push(start.elapsed());
        let start = Instant::now();
        let warm_result = black_box(&prepared).deform(constraints).unwrap();
        warm.push(start.elapsed());
        assert_eq!(cold_result.mesh.vertices(), warm_result.mesh.vertices());
        assert_eq!(cold_result.report.converged, warm_result.report.converged);
    }
    let cold = distribution(&cold[1..]);
    let warm = distribution(&warm[1..]);
    println!(
        "deformation internal exact A/B (30 measured moving targets, first warmup excluded)\n\
         cold prepare+solve median/p95/p99/MAD: {:.3}/{:.3}/{:.3}/{:.3} ms\n\
         prepared solve median/p95/p99/MAD: {:.3}/{:.3}/{:.3}/{:.3} ms\n\
         median structural-cache amortization: {:.2}x\n\
         CPU implementation only; this A/B does not provide evidence for a GPU claim",
        cold.median_ms,
        cold.p95_ms,
        cold.p99_ms,
        cold.mad_ms,
        warm.median_ms,
        warm.p95_ms,
        warm.p99_ms,
        warm.mad_ms,
        cold.median_ms / warm.median_ms,
    );
}
