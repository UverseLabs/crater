use approx::assert_relative_eq;
use crater::{
    IsotropicRemeshOptions, Mesh, MeshAttributes, MeshQuery, RemeshBoundaryPolicy,
    RemeshFeaturePolicy, RemeshMaterialPolicy, RemeshNonManifoldPolicy, RemeshOrientationPolicy,
    Vec3, isotropic_remesh, primitives,
};

const TRIANGLE_PERMUTATIONS: [[u32; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[test]
fn zero_iteration_remesh_accepts_valid_extremes_and_rejects_collinear_maxima() {
    for scale in [f32::MAX, f32::from_bits(1)] {
        for triangle in TRIANGLE_PERMUTATIONS {
            let mesh = Mesh::new(
                vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
                vec![triangle],
            )
            .unwrap();
            let result = isotropic_remesh(
                &mesh,
                IsotropicRemeshOptions {
                    iterations: 0,
                    ..options(1.0)
                },
            )
            .unwrap();
            assert_eq!(result.mesh, mesh);
            assert_eq!(result.report.topology_before.degenerate_triangles, 0);
            assert_eq!(result.report.topology_after.degenerate_triangles, 0);
        }
    }

    for triangle in TRIANGLE_PERMUTATIONS {
        let mesh = Mesh::new(
            vec![[-f32::MAX, 0.0, 0.0], [0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0]],
            vec![triangle],
        )
        .unwrap();
        assert!(
            isotropic_remesh(
                &mesh,
                IsotropicRemeshOptions {
                    iterations: 0,
                    ..options(1.0)
                }
            )
            .is_err()
        );
    }
}

#[test]
fn split_and_projection_are_exactly_power_of_two_scale_equivariant() {
    let mut expected = None;
    for scale in [2.0_f32.powi(-100), 1.0, 2.0_f32.powi(100)] {
        let mesh = Mesh::new(
            vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let result = isotropic_remesh(
            &mesh,
            IsotropicRemeshOptions {
                target_edge_length: scale,
                iterations: 1,
                relaxation: 0.0,
                ..IsotropicRemeshOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.report.iterations[0].split_edges, 1);
        let normalized = result
            .mesh
            .vertices()
            .iter()
            .map(|position| position.map(|component| component / scale))
            .collect::<Vec<_>>();
        if let Some((vertices, triangles)) = &expected {
            assert_eq!(&normalized, vertices);
            assert_eq!(result.mesh.triangles(), triangles);
        } else {
            expected = Some((normalized, result.mesh.triangles().to_vec()));
        }
    }
}

#[test]
fn maximum_translation_relaxation_stays_finite_convex_and_scale_equivariant() {
    let mut expected = None;
    for scale in [2.0_f32.powi(-100), 1.0, 2.0_f32.powi(100)] {
        for permutation in TRIANGLE_PERMUTATIONS {
            let base_triangles = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]];
            let triangles = base_triangles
                .map(|triangle| permutation.map(|slot| triangle[slot as usize]))
                .to_vec();
            let mesh = Mesh::new_with_attributes(
                vec![
                    [f32::MAX, scale, 2.0 * scale],
                    [f32::MAX, 0.0, 0.0],
                    [f32::MAX, 4.0 * scale, 0.0],
                    [f32::MAX, 4.0 * scale, 4.0 * scale],
                    [f32::MAX, 0.0, 4.0 * scale],
                ],
                triangles,
                MeshAttributes {
                    tex_coords_0: Some(vec![[f32::MAX, f32::MAX]; 5]),
                    colors_0: Some(vec![[f32::MAX; 4]; 5]),
                    ..MeshAttributes::default()
                },
                None,
            )
            .unwrap();
            let result = isotropic_remesh(
                &mesh,
                IsotropicRemeshOptions {
                    target_edge_length: 100.0 * scale,
                    iterations: 1,
                    relaxation: 0.530_159_8,
                    ..IsotropicRemeshOptions::default()
                },
            )
            .unwrap();
            assert_eq!(result.report.iterations[0].relaxed_vertices, 1);
            assert!(
                result
                    .mesh
                    .vertices()
                    .iter()
                    .flatten()
                    .all(|value| value.is_finite())
            );
            assert!(
                result
                    .mesh
                    .vertices()
                    .iter()
                    .all(|position| position[0] == f32::MAX)
            );
            assert!(
                result
                    .mesh
                    .attributes()
                    .tex_coords_0
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flatten()
                    .all(|value| *value == f32::MAX)
            );
            assert!(
                result
                    .mesh
                    .attributes()
                    .colors_0
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flatten()
                    .all(|value| *value == f32::MAX)
            );
            for provenance in &result.report.vertex_provenance {
                assert_eq!(
                    provenance
                        .contributions
                        .iter()
                        .fold(0.0_f32, |sum, entry| sum + entry.weight),
                    1.0
                );
                assert!(
                    provenance
                        .contributions
                        .iter()
                        .all(|entry| entry.weight >= 0.0)
                );
                let prefix = &provenance.contributions[..provenance.contributions.len() - 1];
                assert!(
                    prefix
                        .iter()
                        .map(|entry| f64::from(entry.weight))
                        .sum::<f64>()
                        <= 1.0
                );
            }
            let normalized = result
                .mesh
                .vertices()
                .iter()
                .map(|position| [position[1] / scale, position[2] / scale])
                .collect::<Vec<_>>();
            if permutation == TRIANGLE_PERMUTATIONS[0] {
                if let Some(expected) = &expected {
                    assert_eq!(&normalized, expected);
                } else {
                    expected = Some(normalized);
                }
            } else {
                assert_eq!(&normalized, expected.as_ref().unwrap());
            }
        }
    }
}

fn options(target_edge_length: f32) -> IsotropicRemeshOptions {
    IsotropicRemeshOptions {
        target_edge_length,
        ..IsotropicRemeshOptions::default()
    }
}

#[test]
fn closed_surface_stays_closed_deterministic_and_near_the_source_surface() {
    let mesh = primitives::cube(2.0).unwrap();
    let options = IsotropicRemeshOptions {
        target_edge_length: 0.7,
        iterations: 2,
        relaxation: 0.15,
        ..IsotropicRemeshOptions::default()
    };
    let first = isotropic_remesh(&mesh, options).unwrap();
    let second = isotropic_remesh(&mesh, options).unwrap();

    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.report, second.report);
    assert!(first.report.topology_before.is_closed_manifold());
    assert!(first.report.topology_after.is_closed_manifold());
    assert_eq!(first.report.iterations.len(), 2);
    assert!(
        first
            .report
            .iterations
            .iter()
            .any(|entry| entry.split_edges > 0)
    );
    assert!(sampled_symmetric_surface_distance(&mesh, &first.mesh) < 1.0e-5);
    assert_relative_eq!(
        first.report.topology_after.signed_volume,
        first.report.topology_before.signed_volume,
        epsilon = 1.0e-8
    );
}

#[test]
fn preserved_open_boundary_splits_but_does_not_move_or_heal() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 0.55,
            iterations: 2,
            relaxation: 0.5,
            boundary: RemeshBoundaryPolicy::Preserve,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.topology_before.boundary_edges, 4);
    assert!(result.report.topology_after.boundary_edges > 4);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
    for corner in mesh.vertices() {
        assert!(result.mesh.vertices().contains(corner));
    }
    for position in result.mesh.vertices() {
        assert_eq!(position[2], 0.0);
    }

    let rejected = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            boundary: RemeshBoundaryPolicy::Reject,
            ..options(1.0)
        },
    );
    assert!(rejected.is_err());
}

#[test]
fn boundary_remesh_relaxation_stays_on_the_source_boundary_curve_at_any_scale() {
    for scale in [2.0_f32, 2.0e-6] {
        let mesh = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [scale, 0.0, 0.0],
                [scale, scale, 0.0],
                [0.0, scale, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap();
        let result = isotropic_remesh(
            &mesh,
            IsotropicRemeshOptions {
                target_edge_length: scale * 0.5,
                iterations: 1,
                split_threshold: 10.0,
                collapse_threshold: 0.01,
                relaxation: 0.25,
                boundary: RemeshBoundaryPolicy::Remesh,
                ..IsotropicRemeshOptions::default()
            },
        )
        .unwrap();

        assert!(result.report.iterations[0].relaxed_vertices > 0);
        assert_eq!(result.report.topology_after.boundary_edges, 4);
        for &[x, y, z] in result.mesh.vertices() {
            assert_eq!(z, 0.0);
            let on_boundary = x == 0.0 || x == scale || y == 0.0 || y == scale;
            assert!(
                on_boundary,
                "boundary vertex moved into the surface interior"
            );
        }
    }
}

#[test]
fn non_manifold_edge_is_split_across_all_sheets_without_being_healed() {
    let mesh = non_manifold_three_sheet_edge();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 0.8,
            iterations: 1,
            relaxation: 0.3,
            non_manifold: RemeshNonManifoldPolicy::Preserve,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.initial_non_manifold_edges, 1);
    assert!(result.report.initial_non_manifold_vertices >= 2);
    assert_eq!(result.report.topology_before.non_manifold_edges, 1);
    assert!(result.report.topology_after.non_manifold_edges >= 2);
    assert!(result.report.iterations[0].split_edges > 0);
    assert_eq!(result.report.topology_after.degenerate_triangles, 0);

    let rejected = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            non_manifold: RemeshNonManifoldPolicy::Reject,
            ..options(0.8)
        },
    );
    assert!(rejected.is_err());
}

#[test]
fn attributes_materials_and_bidirectional_provenance_are_retained() {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
    ];
    let mesh = Mesh::new_with_attributes(
        positions.clone(),
        vec![[0, 1, 2], [0, 2, 3]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            colors_0: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
            ]),
        },
        Some(vec![5, 9]),
    )
    .unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 0.65,
            iterations: 2,
            relaxation: 0.2,
            materials: RemeshMaterialPolicy::Preserve,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.initial_material_boundary_edges, 1);
    assert!(
        result
            .mesh
            .triangle_materials()
            .unwrap()
            .iter()
            .all(|material| [5, 9].contains(material))
    );
    let attributes = result.mesh.attributes();
    assert_eq!(
        attributes.normals.as_ref().unwrap().len(),
        result.mesh.vertex_count()
    );
    assert_eq!(
        attributes.tangents.as_ref().unwrap().len(),
        result.mesh.vertex_count()
    );
    assert_eq!(
        attributes.tex_coords_0.as_ref().unwrap().len(),
        result.mesh.vertex_count()
    );
    assert_eq!(
        attributes.colors_0.as_ref().unwrap().len(),
        result.mesh.vertex_count()
    );
    for normal in attributes.normals.as_ref().unwrap() {
        assert_eq!(*normal, [0.0, 0.0, 1.0]);
    }
    for provenance in &result.report.vertex_provenance {
        let weight = provenance
            .contributions
            .iter()
            .map(|entry| entry.weight)
            .sum::<f32>();
        assert_relative_eq!(weight, 1.0, epsilon = 2.0e-5);
        let reconstructed = provenance
            .contributions
            .iter()
            .map(|entry| Vec3::from(positions[entry.source_vertex as usize]) * entry.weight)
            .sum::<Vec3>();
        assert_relative_eq!(
            reconstructed.distance(result.mesh.vertex(provenance.output_vertex)),
            0.0,
            epsilon = 2.0e-5
        );
    }
    for (source, descendants) in result.report.source_triangle_outputs.iter().enumerate() {
        assert!(
            !descendants.is_empty(),
            "source triangle {source} lost all descendants"
        );
    }

    let rejected = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            materials: RemeshMaterialPolicy::Reject,
            ..options(1.0)
        },
    );
    assert!(rejected.is_err());
}

#[test]
fn orientation_conflicts_are_preserved_or_rejected_explicitly() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )
    .unwrap();
    assert_eq!(mesh.topology_report().orientation_conflicts, 1);

    let preserved = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 0.7,
            iterations: 1,
            orientation: RemeshOrientationPolicy::Preserve,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();
    assert_eq!(preserved.report.initial_orientation_conflicts, 1);
    assert!(preserved.report.topology_after.orientation_conflicts >= 1);

    let rejected = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            orientation: RemeshOrientationPolicy::RejectConflicts,
            ..options(1.0)
        },
    );
    assert!(rejected.is_err());
}

#[test]
fn a_valid_short_edge_collapses_without_changing_closed_manifold_class() {
    let mesh = skewed_octahedron();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 0.3,
            iterations: 1,
            split_threshold: 10.0,
            collapse_threshold: 0.8,
            relaxation: 0.0,
            minimum_normal_cosine: 0.0,
            features: RemeshFeaturePolicy::Ignore,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    assert!(result.report.topology_before.is_closed_manifold());
    assert!(result.report.topology_after.is_closed_manifold());
    assert!(result.report.iterations[0].collapsed_edges > 0);
    assert!(result.mesh.vertex_count() < mesh.vertex_count());
    assert!(
        result
            .report
            .source_triangle_outputs
            .iter()
            .all(|descendants| !descendants.is_empty())
    );
}

#[test]
fn split_vertices_are_not_immediately_collapsed_by_overlapping_thresholds() {
    let mesh = primitives::cube(2.0).unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 1.4,
            iterations: 1,
            features: RemeshFeaturePolicy::Ignore,
            relaxation: 0.0,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    assert!(result.report.iterations[0].split_edges > 0);
    assert_eq!(result.report.iterations[0].collapsed_edges, 0);
    assert!(result.report.iterations[0].rejections.split_hysteresis > 0);
    assert!(result.report.topology_after.is_closed_manifold());
}

#[test]
fn boundary_remesh_never_deletes_an_entire_triangle_component() {
    let cube = primitives::cube(2.0).unwrap();
    let mut vertices = cube.vertices().to_vec();
    let triangle_start = vertices.len() as u32;
    vertices.extend([[4.0, 0.0, 0.0], [4.1, 0.0, 0.0], [4.0, 0.1, 0.0]]);
    let mut triangles = cube.triangles().to_vec();
    triangles.push([triangle_start, triangle_start + 1, triangle_start + 2]);
    let mesh = Mesh::new(vertices, triangles).unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 1.0,
            iterations: 1,
            split_threshold: 10.0,
            boundary: RemeshBoundaryPolicy::Remesh,
            relaxation: 0.0,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    let isolated_source = mesh.triangle_count() - 1;
    assert!(!result.report.source_triangle_outputs[isolated_source].is_empty());
    assert!(result.mesh.triangle_count() >= mesh.triangle_count());
    assert_eq!(result.report.topology_after.boundary_edges, 3);
}

#[test]
fn duplicated_position_attribute_seams_interpolate_each_side_locally() {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
        MeshAttributes {
            normals: Some(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
            ]),
            tangents: None,
            tex_coords_0: Some(vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [10.0, 10.0],
                [11.0, 10.0],
                [10.0, 11.0],
            ]),
            colors_0: None,
        },
        Some(vec![3, 7]),
    )
    .unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 0.7,
            iterations: 1,
            relaxation: 0.0,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();
    let normals = result.mesh.attributes().normals.as_ref().unwrap();
    let uvs = result.mesh.attributes().tex_coords_0.as_ref().unwrap();

    for provenance in &result.report.triangle_provenance {
        let expected_second_side = provenance.source_triangles == [1];
        for &vertex in &result.mesh.triangles()[provenance.output_triangle as usize] {
            if expected_second_side {
                assert_eq!(normals[vertex as usize], [0.0, 0.0, -1.0]);
                assert!(uvs[vertex as usize][0] >= 10.0);
                assert!(uvs[vertex as usize][1] >= 10.0);
            } else {
                assert_eq!(normals[vertex as usize], [0.0, 0.0, 1.0]);
                assert!(uvs[vertex as usize][0] <= 1.0);
                assert!(uvs[vertex as usize][1] <= 1.0);
            }
        }
    }
    assert!(result.report.vertex_provenance.iter().any(|entry| {
        entry
            .contributions
            .iter()
            .all(|source| source.source_vertex >= 3)
            && entry.contributions.len() > 1
    }));
}

#[test]
fn feature_and_degenerate_input_rejections_are_explicit() {
    let cube = primitives::cube(1.0).unwrap();
    let feature_rejected = isotropic_remesh(
        &cube,
        IsotropicRemeshOptions {
            features: RemeshFeaturePolicy::Reject,
            ..options(0.5)
        },
    );
    assert!(feature_rejected.is_err());

    let degenerate = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    assert!(isotropic_remesh(&degenerate, options(1.0)).is_err());

    let excessive_iterations = isotropic_remesh(
        &cube,
        IsotropicRemeshOptions {
            iterations: u32::MAX,
            ..options(1.0)
        },
    );
    assert!(excessive_iterations.is_err());
}

#[test]
fn emitted_singleton_normal_and_tangent_channels_are_normalized() {
    let mesh = Mesh::new_with_attributes(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[2.0, 0.0, 0.0]; 3]),
            tangents: Some(vec![[0.0, 3.0, 0.0, 0.0]; 3]),
            tex_coords_0: None,
            colors_0: None,
        },
        None,
    )
    .unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            iterations: 0,
            ..options(1.0)
        },
    )
    .unwrap();

    assert_eq!(
        result.mesh.attributes().normals.as_ref().unwrap(),
        &[[1.0, 0.0, 0.0]; 3]
    );
    assert_eq!(
        result.mesh.attributes().tangents.as_ref().unwrap(),
        &[[0.0, 1.0, 0.0, 1.0]; 3]
    );
}

#[test]
fn default_fidelity_policy_keeps_planar_quality_improving_flips() {
    let mut positions = Vec::new();
    for y in 0..7 {
        for x in 0..7 {
            positions.push([x as f32, y as f32, 0.0]);
        }
    }
    let mut triangles = Vec::new();
    for y in 0..6 {
        for x in 0..6 {
            let a = y * 7 + x;
            let b = a + 1;
            let c = a + 8;
            let d = a + 7;
            if (x + y) % 2 == 0 {
                triangles.extend([[a, b, c], [a, c, d]]);
            } else {
                triangles.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    let mesh = Mesh::new(positions, triangles).unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 1.0,
            iterations: 1,
            split_threshold: 10.0,
            collapse_threshold: 0.01,
            relaxation: 0.0,
            features: RemeshFeaturePolicy::Ignore,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();
    assert!(result.report.iterations[0].flipped_edges > 0);
    assert_eq!(
        result.report.iterations[0]
            .rejections
            .flip_surface_deviation,
        0
    );
    assert_eq!(result.mesh.vertices(), mesh.vertices());
    assert_eq!(result.mesh.triangle_count(), mesh.triangle_count());
    assert_eq!(
        result.report.topology_after.boundary_edges,
        result.report.topology_before.boundary_edges
    );
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
}

#[test]
fn default_fidelity_policy_rejects_bipyramid_surface_changing_flips() {
    let mesh = octagonal_bipyramid();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 1.0,
            iterations: 1,
            split_threshold: 10.0,
            collapse_threshold: 0.01,
            relaxation: 0.0,
            features: RemeshFeaturePolicy::Ignore,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.report.iterations[0].flipped_edges, 0);
    assert!(
        result.report.iterations[0]
            .rejections
            .flip_surface_deviation
            > 0
    );
    assert_eq!(result.mesh.vertices(), mesh.vertices());
    assert_eq!(result.mesh.triangles(), mesh.triangles());
}

#[test]
fn legal_flip_improves_closed_valence_without_topology_damage() {
    let mesh = octagonal_bipyramid();
    let before_energy = closed_valence_energy(&mesh);
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 1.0,
            iterations: 1,
            split_threshold: 10.0,
            collapse_threshold: 0.01,
            relaxation: 0.0,
            features: RemeshFeaturePolicy::Ignore,
            flip_surface: crater::RemeshFlipSurfacePolicy::Unrestricted,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    assert!(result.report.iterations[0].flipped_edges > 0);
    assert!(result.report.topology_after.is_closed_manifold());
    assert_eq!(result.mesh.triangle_count(), mesh.triangle_count());
    assert!(closed_valence_energy(&result.mesh) < before_energy);
}

#[test]
fn degenerating_relaxation_proposals_are_rejected_and_counted() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let result = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 1.0,
            iterations: 1,
            split_threshold: 10.0,
            collapse_threshold: 0.01,
            relaxation: 1.0,
            boundary: RemeshBoundaryPolicy::Remesh,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();

    assert!(result.report.iterations[0].rejections.geometric_inversion > 0);
    assert_eq!(result.report.topology_after.degenerate_triangles, 0);
    assert_eq!(result.report.topology_after.boundary_edges, 4);
}

#[test]
fn feature_preserve_holds_a_real_crease_while_ignore_allows_motion() {
    let mesh = folded_quad();
    let common = IsotropicRemeshOptions {
        target_edge_length: 1.0,
        iterations: 1,
        split_threshold: 10.0,
        collapse_threshold: 0.01,
        relaxation: 0.35,
        boundary: RemeshBoundaryPolicy::Remesh,
        ..IsotropicRemeshOptions::default()
    };
    let preserved = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            features: RemeshFeaturePolicy::Preserve,
            ..common
        },
    )
    .unwrap();
    let ignored = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            features: RemeshFeaturePolicy::Ignore,
            ..common
        },
    )
    .unwrap();

    assert_eq!(preserved.report.initial_feature_edges, 1);
    assert_eq!(preserved.mesh.vertices()[..2], mesh.vertices()[..2]);
    assert!(ignored.report.iterations[0].relaxed_vertices > 0);
    assert!(
        ignored.mesh.vertices()[0] != mesh.vertices()[0]
            || ignored.mesh.vertices()[1] != mesh.vertices()[1]
    );
    assert!(preserved.report.topology_after.boundary_edges > 0);
    assert!(ignored.report.topology_after.boundary_edges > 0);
}

#[test]
fn vertex_only_non_manifold_fan_is_preserved_or_rejected_explicitly() {
    let mesh = two_cubes_sharing_one_vertex();
    assert_eq!(mesh.topology_report().boundary_edges, 0);
    assert_eq!(mesh.topology_report().non_manifold_edges, 0);
    let preserved = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            target_edge_length: 1.0,
            iterations: 1,
            split_threshold: 10.0,
            collapse_threshold: 0.01,
            relaxation: 0.05,
            features: RemeshFeaturePolicy::Ignore,
            non_manifold: RemeshNonManifoldPolicy::Preserve,
            ..IsotropicRemeshOptions::default()
        },
    )
    .unwrap();
    assert!(preserved.report.initial_non_manifold_vertices > 0);
    assert_eq!(preserved.report.initial_non_manifold_edges, 0);
    assert_eq!(preserved.mesh.vertices()[0], mesh.vertices()[0]);
    assert!(
        preserved.report.iterations[0].relaxed_vertices > 0,
        "{:?}",
        preserved.report.iterations[0]
    );
    assert!(
        preserved.mesh.vertices()[1..]
            .iter()
            .zip(&mesh.vertices()[1..])
            .any(|(after, before)| after != before)
    );
    assert!(preserved.report.topology_after.is_closed_manifold());

    let rejected = isotropic_remesh(
        &mesh,
        IsotropicRemeshOptions {
            non_manifold: RemeshNonManifoldPolicy::Reject,
            ..options(1.0)
        },
    );
    assert!(rejected.is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode 11-sample pipeline/API-boundary amortization distribution"]
fn benchmark_fused_cycles_against_repeated_public_pipeline_boundaries() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let source = primitives::cube(2.0).unwrap();
    let cycles = 3;
    let candidate_options = IsotropicRemeshOptions {
        target_edge_length: 0.32,
        iterations: cycles,
        relaxation: 0.0,
        ..IsotropicRemeshOptions::default()
    };
    let candidate = isotropic_remesh(&source, candidate_options).unwrap().mesh;
    let control = repeated_one_cycle(&source, candidate_options, cycles);

    assert!(candidate.topology_report().is_closed_manifold());
    assert!(control.topology_report().is_closed_manifold());
    assert!(sampled_symmetric_surface_distance(&source, &candidate) < 1.0e-4);
    assert!(sampled_symmetric_surface_distance(&source, &control) < 1.0e-4);
    assert!(sampled_symmetric_surface_distance(&candidate, &control) < 1.0e-4);

    // This is a pipeline-amortization lane, not an exact algorithmic speedup
    // comparison. The fused call projects every cycle to `source`; repeated
    // public calls reset their projection reference to the preceding output
    // at each API boundary. The quality gates establish comparability, but the
    // resulting meshes have intentionally different source semantics.

    black_box(isotropic_remesh(&source, candidate_options).unwrap());
    black_box(repeated_one_cycle(&source, candidate_options, cycles));
    let mut control_samples = Vec::with_capacity(11);
    let mut candidate_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample & 1 == 0 {
            control_samples.push(measure(|| {
                black_box(repeated_one_cycle(&source, candidate_options, cycles));
            }));
            candidate_samples.push(measure(|| {
                black_box(isotropic_remesh(&source, candidate_options).unwrap());
            }));
        } else {
            candidate_samples.push(measure(|| {
                black_box(isotropic_remesh(&source, candidate_options).unwrap());
            }));
            control_samples.push(measure(|| {
                black_box(repeated_one_cycle(&source, candidate_options, cycles));
            }));
        }
    }
    let control_distribution = distribution(&control_samples);
    let candidate_distribution = distribution(&candidate_samples);
    eprintln!(
        "remesh pipeline A/B: source={}v/{}t output={}v/{}t repeated public pipeline boundaries median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms fused cycles={:.3}/{:.3}/{:.3}/{:.3} ms sampled-distance-gate={:.6} (differing projection-reference semantics; no speedup claim)",
        source.vertex_count(),
        source.triangle_count(),
        candidate.vertex_count(),
        candidate.triangle_count(),
        milliseconds(control_distribution.median),
        milliseconds(control_distribution.p95),
        milliseconds(control_distribution.p99),
        milliseconds(control_distribution.mad),
        milliseconds(candidate_distribution.median),
        milliseconds(candidate_distribution.p95),
        milliseconds(candidate_distribution.p99),
        milliseconds(candidate_distribution.mad),
        sampled_symmetric_surface_distance(&source, &candidate),
    );

    fn repeated_one_cycle(source: &Mesh, mut options: IsotropicRemeshOptions, cycles: u32) -> Mesh {
        options.iterations = 1;
        let mut mesh = source.clone();
        for _ in 0..cycles {
            mesh = isotropic_remesh(&mesh, options).unwrap().mesh;
        }
        mesh
    }

    fn measure(mut operation: impl FnMut()) -> Duration {
        let started = Instant::now();
        operation();
        started.elapsed()
    }

    #[derive(Clone, Copy)]
    struct Distribution {
        median: Duration,
        p95: Duration,
        p99: Duration,
        mad: Duration,
    }

    fn distribution(samples: &[Duration]) -> Distribution {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2];
        let mut deviations = sorted
            .iter()
            .map(|&sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        Distribution {
            median,
            p95: sorted[percentile_index(sorted.len(), 0.95)],
            p99: sorted[percentile_index(sorted.len(), 0.99)],
            mad: deviations[deviations.len() / 2],
        }
    }

    fn percentile_index(count: usize, percentile: f64) -> usize {
        ((count as f64 * percentile).ceil() as usize)
            .saturating_sub(1)
            .min(count - 1)
    }

    fn milliseconds(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }
}

fn non_manifold_three_sheet_edge() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

fn skewed_octahedron() -> Mesh {
    Mesh::new(
        vec![
            [0.95, 0.0, 0.05],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 5],
            [0, 5, 2],
            [1, 3, 2],
            [1, 4, 3],
            [1, 5, 4],
            [1, 2, 5],
        ],
    )
    .unwrap()
}

fn octagonal_bipyramid() -> Mesh {
    let sides = 8_u32;
    let mut vertices = vec![[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    for side in 0..sides {
        let angle = std::f32::consts::TAU * side as f32 / sides as f32;
        vertices.push([angle.cos(), angle.sin(), 0.0]);
    }
    let mut triangles = Vec::with_capacity((sides * 2) as usize);
    for side in 0..sides {
        let current = 2 + side;
        let next = 2 + (side + 1) % sides;
        triangles.push([0, current, next]);
        triangles.push([1, next, current]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn folded_quad() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
    )
    .unwrap()
}

fn two_cubes_sharing_one_vertex() -> Mesh {
    let cube = primitives::cube(2.0).unwrap();
    let anchor = cube.vertices()[0];
    let mut vertices = cube
        .vertices()
        .iter()
        .map(|position| {
            [
                position[0] - anchor[0],
                position[1] - anchor[1],
                position[2] - anchor[2],
            ]
        })
        .collect::<Vec<_>>();
    vertices.extend(cube.vertices()[1..].iter().map(|position| {
        [
            anchor[0] - position[0],
            anchor[1] - position[1],
            anchor[2] - position[2],
        ]
    }));

    let second_vertex = |vertex: u32| if vertex == 0 { 0 } else { vertex + 7 };
    let mut triangles = cube.triangles().to_vec();
    triangles.extend(
        cube.triangles()
            .iter()
            .map(|&[a, b, c]| [second_vertex(a), second_vertex(c), second_vertex(b)]),
    );
    Mesh::new(vertices, triangles).unwrap()
}

fn closed_valence_energy(mesh: &Mesh) -> i64 {
    use std::collections::BTreeSet;

    let mut neighbors = vec![BTreeSet::new(); mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        for (left, right) in [(a, b), (b, c), (c, a)] {
            neighbors[left as usize].insert(right);
            neighbors[right as usize].insert(left);
        }
    }
    neighbors
        .iter()
        .map(|neighbors| {
            let difference = neighbors.len() as i64 - 6;
            difference * difference
        })
        .sum()
}

fn sampled_symmetric_surface_distance(first: &Mesh, second: &Mesh) -> f32 {
    sampled_surface_distance(first, second).max(sampled_surface_distance(second, first))
}

fn sampled_surface_distance(source: &Mesh, target: &Mesh) -> f32 {
    let query = MeshQuery::new(target);
    let mut maximum = 0.0_f32;
    for &position in source.vertices() {
        maximum = maximum.max(query.closest_point(Vec3::from(position)).distance());
    }
    for triangle in source.triangles() {
        let centroid =
            (source.vertex(triangle[0]) + source.vertex(triangle[1]) + source.vertex(triangle[2]))
                / 3.0;
        maximum = maximum.max(query.closest_point(centroid).distance());
    }
    maximum
}
