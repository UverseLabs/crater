#[cfg(not(target_arch = "wasm32"))]
use std::hint::black_box;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use approx::assert_abs_diff_eq;
use crater::{Mesh, MeshAttributes, primitives};

// Kept isolated until the parent task accepts and exports the module.
#[path = "../src/features.rs"]
mod features;

use features::{
    FeatureBuildStrategy, FeatureEdgeClass, FeatureInputPolicy, FeatureSelection, MeshFeatureError,
    MeshFeatureOptions, extract_crease_edges, extract_mesh_features,
    validate_feature_capacity_for_test, validate_feature_event_allocation_for_test,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn cube_extracts_twelve_creases_six_smooth_diagonals_and_six_patches() -> TestResult {
    let mesh = primitives::cube(2.0)?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;

    assert_eq!(result.edges.len(), 18);
    assert_eq!(result.summary.crease_edges, 12);
    assert_eq!(result.summary.manifold_smooth_edges, 6);
    let crease_edges: Vec<_> = result
        .edges
        .iter()
        .filter(|edge| edge.class == FeatureEdgeClass::Crease)
        .map(|edge| edge.source_vertices)
        .collect();
    assert_eq!(
        crease_edges,
        [
            [0, 1],
            [0, 3],
            [0, 4],
            [1, 2],
            [1, 5],
            [2, 3],
            [2, 6],
            [3, 7],
            [4, 5],
            [4, 7],
            [5, 6],
            [6, 7],
        ]
    );
    assert_eq!(
        extract_crease_edges(&mesh, MeshFeatureOptions::default().crease_angle_radians)?,
        crease_edges
    );
    assert_eq!(result.summary.boundary_edges, 0);
    assert_eq!(result.face_patches.len(), 6);
    assert!(
        result
            .face_patches
            .iter()
            .all(|patch| patch.source_triangles.len() == 2)
    );
    assert_eq!(result.junctions.len(), 8);
    assert!(
        result
            .junctions
            .iter()
            .all(|junction| junction.feature_edges.len() == 3)
    );
    assert_eq!(result.polylines.len(), 12);
    assert!(
        result
            .polylines
            .iter()
            .all(|path| path.feature_edges.len() == 1)
    );
    assert_eq!(result.featured_vertices.len(), 8);

    for (edge_index, edge) in result
        .edges
        .iter()
        .enumerate()
        .filter(|(_, edge)| edge.class == FeatureEdgeClass::Crease)
    {
        assert_abs_diff_eq!(
            edge.dihedral_angle_radians.unwrap(),
            std::f64::consts::FRAC_PI_2,
            epsilon = 1.0e-15
        );
        let incidents = result.edge_incidents(edge_index).unwrap();
        assert_eq!(edge.incident_count(), 2);
        assert_eq!(incidents.len(), 2);
        assert_ne!(
            incidents[0].follows_canonical_direction,
            incidents[1].follows_canonical_direction
        );
    }
    Ok(())
}

#[test]
fn sixty_four_disjoint_cubes_preserve_source_crease_ids() -> TestResult {
    let cube = primitives::cube(2.0)?;
    let mut vertices = Vec::with_capacity(64 * cube.vertex_count());
    let mut triangles = Vec::with_capacity(64 * cube.triangle_count());
    for component in 0..64_u32 {
        let offset = component * 8;
        for &mut_vertex in cube.vertices() {
            let mut vertex = mut_vertex;
            vertex[0] += component as f32 * 4.0;
            vertices.push(vertex);
        }
        triangles.extend(
            cube.triangles()
                .iter()
                .map(|triangle| triangle.map(|i| i + offset)),
        );
    }
    let mesh = Mesh::new(vertices, triangles)?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    assert_eq!(result.summary.crease_edges, 64 * 12);
    assert_eq!(result.summary.manifold_smooth_edges, 64 * 6);
    assert_eq!(result.summary.boundary_edges, 0);
    let one_cube_edges = [
        [0, 1],
        [0, 3],
        [0, 4],
        [1, 2],
        [1, 5],
        [2, 3],
        [2, 6],
        [3, 7],
        [4, 5],
        [4, 7],
        [5, 6],
        [6, 7],
    ];
    let expected: Vec<_> = (0..64_u32)
        .flat_map(|component| one_cube_edges.map(|edge| edge.map(|i| i + component * 8)))
        .collect();
    let actual: Vec<_> = result
        .edges
        .iter()
        .filter(|edge| edge.class == FeatureEdgeClass::Crease)
        .map(|edge| edge.source_vertices)
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(
        extract_crease_edges(&mesh, MeshFeatureOptions::default().crease_angle_radians)?,
        expected
    );
    Ok(())
}

#[test]
fn compact_crease_query_matches_full_extractor_on_irregular_soups() -> TestResult {
    let cases = [
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [1, 3, 2]],
        )?,
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 1, 3]],
        )?,
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        )?,
        Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2], [0, 0, 1]],
        )?,
    ];
    for mesh in &cases {
        for angle in [0.0, 0.1, std::f64::consts::FRAC_PI_2, std::f64::consts::PI] {
            let full = extract_mesh_features(
                mesh,
                MeshFeatureOptions {
                    crease_angle_radians: angle,
                    ..MeshFeatureOptions::default()
                },
            )?;
            let expected: Vec<_> = full
                .edges
                .iter()
                .filter(|edge| edge.class == FeatureEdgeClass::Crease)
                .map(|edge| edge.source_vertices)
                .collect();
            assert_eq!(extract_crease_edges(mesh, angle)?, expected);
        }
    }
    Ok(())
}

#[test]
fn medium_closed_sphere_retains_exactly_three_incidences_per_triangle() -> TestResult {
    let mesh = primitives::uv_sphere(3.0, 128, 64)?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    assert_eq!(result.incidents.len(), mesh.triangle_count() * 3);
    assert_eq!(result.edges.len() * 2, result.incidents.len());
    assert!(result.edges.iter().all(|edge| edge.incident_count() == 2));
    assert_eq!(result.summary.boundary_edges, 0);
    assert_eq!(result.summary.non_manifold_edges, 0);
    assert_eq!(result.summary.orientation_conflict_edges, 0);
    assert_eq!(result.summary.degenerate_triangles, 0);
    assert_eq!(result.summary.duplicate_triangles, 0);
    Ok(())
}

#[test]
fn crease_threshold_is_explicit_strict_and_f64() -> TestResult {
    let mesh = primitives::cube(2.0)?;
    let at_threshold = extract_mesh_features(
        &mesh,
        MeshFeatureOptions {
            crease_angle_radians: std::f64::consts::FRAC_PI_2,
            ..MeshFeatureOptions::default()
        },
    )?;
    assert_eq!(at_threshold.summary.crease_edges, 0);
    assert_eq!(at_threshold.summary.manifold_smooth_edges, 18);
    assert_eq!(at_threshold.face_patches.len(), 1);

    let below = extract_mesh_features(
        &mesh,
        MeshFeatureOptions {
            crease_angle_radians: std::f64::consts::FRAC_PI_2 - 1.0e-12,
            ..MeshFeatureOptions::default()
        },
    )?;
    assert_eq!(below.summary.crease_edges, 12);
    Ok(())
}

#[test]
fn open_sheet_forms_one_closed_boundary_polyline() -> TestResult {
    let mesh = primitives::sheet(2.0)?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;

    assert_eq!(result.summary.boundary_edges, 4);
    assert_eq!(result.summary.manifold_smooth_edges, 1);
    assert_eq!(result.polylines.len(), 1);
    assert!(result.polylines[0].closed);
    assert_eq!(result.polylines[0].feature_edges.len(), 4);
    assert_eq!(
        result.polylines[0].source_vertices.first(),
        result.polylines[0].source_vertices.last()
    );
    assert_eq!(result.face_patches.len(), 1);
    Ok(())
}

#[test]
fn orientation_conflict_is_directed_even_with_raw_incidence_two() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    let (shared_index, shared) = result
        .edges
        .iter()
        .enumerate()
        .find(|(_, edge)| edge.source_vertices == [0, 1])
        .unwrap();
    let incidents = result.edge_incidents(shared_index).unwrap();
    assert_eq!(shared.class, FeatureEdgeClass::OrientationConflict);
    assert_eq!(incidents.len(), 2);
    assert!(
        incidents
            .iter()
            .all(|incident| incident.follows_canonical_direction)
    );
    assert_eq!(result.face_patches.len(), 2);
    Ok(())
}

#[test]
fn non_manifold_edge_preserves_every_incidence_and_creates_junctions() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    let (shared_index, shared) = result
        .edges
        .iter()
        .enumerate()
        .find(|(_, edge)| edge.source_vertices == [0, 1])
        .unwrap();
    let incidents = result.edge_incidents(shared_index).unwrap();
    assert_eq!(shared.class, FeatureEdgeClass::NonManifold);
    assert!(shared.orientation_imbalance);
    assert_eq!(result.summary.orientation_conflict_edges, 1);
    assert_eq!(incidents.len(), 3);
    assert_eq!(
        incidents
            .iter()
            .map(|incident| (incident.source_triangle, incident.local_edge))
            .collect::<Vec<_>>(),
        vec![(0, 0), (1, 0), (2, 0)]
    );
    assert!(
        result
            .junctions
            .iter()
            .any(|junction| junction.source_vertex == 0)
    );
    assert!(
        result
            .junctions
            .iter()
            .any(|junction| junction.source_vertex == 1)
    );
    Ok(())
}

#[test]
fn non_manifold_direction_balance_is_reported_independently_from_incidence_count() -> TestResult {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let balanced = Mesh::new(
        vertices.clone(),
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 0, 5]],
    )?;
    let balanced_result = extract_mesh_features(&balanced, MeshFeatureOptions::default())?;
    let balanced_edge = balanced_result
        .edges
        .iter()
        .find(|edge| edge.source_vertices == [0, 1])
        .unwrap();
    assert_eq!(balanced_edge.class, FeatureEdgeClass::NonManifold);
    assert!(!balanced_edge.orientation_imbalance);
    assert_eq!(balanced_result.summary.orientation_conflict_edges, 0);

    let imbalanced = Mesh::new(vertices, vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 1, 5]])?;
    assert!(matches!(
        extract_mesh_features(
            &imbalanced,
            MeshFeatureOptions {
                orientation_conflict_policy: FeatureInputPolicy::Reject,
                ..MeshFeatureOptions::default()
            }
        ),
        Err(MeshFeatureError::OrientationConflictRejected { count: 1 })
    ));
    Ok(())
}

#[test]
fn duplicate_and_degenerate_involvement_are_orthogonal_flags() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 2], [3, 4, 5], [6, 6, 7]],
    )?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;

    assert_eq!(result.summary.duplicate_triangles, 2);
    assert_eq!(result.summary.degenerate_triangles, 2);
    assert_eq!(result.summary.duplicate_involved_edges, 3);
    assert!(result.summary.degenerate_involved_edges >= 4);
    let (self_edge_index, self_edge) = result
        .edges
        .iter()
        .enumerate()
        .find(|(_, edge)| edge.source_vertices == [6, 6])
        .unwrap();
    assert_eq!(result.edge_incidents(self_edge_index).unwrap().len(), 1);
    assert_eq!(self_edge.class, FeatureEdgeClass::Boundary);
    assert!(self_edge.degenerate_involvement);
    let (repeated_side_index, repeated_side) = result
        .edges
        .iter()
        .enumerate()
        .find(|(_, edge)| edge.source_vertices == [6, 7])
        .unwrap();
    assert_eq!(result.edge_incidents(repeated_side_index).unwrap().len(), 2);
    assert_eq!(repeated_side.class, FeatureEdgeClass::ManifoldDegenerate);
    assert!(repeated_side.degenerate_involvement);
    Ok(())
}

#[test]
fn material_seam_splits_face_patch_and_preserves_incident_materials() -> TestResult {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
        MeshAttributes::default(),
        Some(vec![7, 3]),
    )?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    let (shared_index, shared) = result
        .edges
        .iter()
        .enumerate()
        .find(|(_, edge)| edge.source_vertices == [0, 2])
        .unwrap();
    let incidents = result.edge_incidents(shared_index).unwrap();
    assert!(shared.material_seam);
    assert_eq!(incidents[0].material, Some(7));
    assert_eq!(incidents[1].material, Some(3));
    assert_eq!(result.face_patches.len(), 2);
    assert_eq!(result.face_patches[0].materials, vec![7]);
    assert_eq!(result.face_patches[1].materials, vec![3]);
    Ok(())
}

#[test]
fn exact_split_vertex_normal_and_uv_seams_are_detected() -> TestResult {
    let vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let attributes = MeshAttributes {
        normals: Some(
            vec![[0.0, 0.0, 1.0]; 3]
                .into_iter()
                .chain(vec![[0.0, 0.0, -1.0]; 3])
                .collect(),
        ),
        tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 6]),
        tex_coords_0: Some(vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.25, 0.0],
            [0.75, 0.0],
            [0.0, -1.0],
        ]),
        colors_0: Some(vec![[0.8, 0.2, 0.1, 1.0]; 6]),
    };
    let mesh = Mesh::new_with_attributes(vertices, vec![[0, 1, 2], [4, 3, 5]], attributes, None)?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    let split_edges = result
        .edges
        .iter()
        .filter(|edge| edge.source_vertices == [0, 1] || edge.source_vertices == [3, 4])
        .collect::<Vec<_>>();
    assert_eq!(split_edges.len(), 2);
    assert!(
        split_edges
            .iter()
            .all(|edge| edge.normal_seam && edge.uv_seam)
    );
    assert_eq!(result.summary.normal_seams, 2);
    assert_eq!(result.summary.uv_seams, 2);
    assert!(result.featured_vertices.iter().all(|vertex| {
        vertex.normal.is_some()
            && vertex.tangent.is_some()
            && vertex.tex_coord_0.is_some()
            && vertex.color_0.is_some()
    }));
    Ok(())
}

#[test]
fn identical_attributes_and_signed_zero_do_not_create_false_split_seams() -> TestResult {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [4, 3, 5]],
        MeshAttributes {
            normals: Some(vec![[0.25, 0.0, 1.0]; 6]),
            tex_coords_0: Some(vec![
                [-0.0, 0.0],
                [1.0, -0.0],
                [0.0, 1.0],
                [0.0, -0.0],
                [1.0, 0.0],
                [0.0, -1.0],
            ]),
            ..MeshAttributes::default()
        },
        None,
    )?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    let split_edges = result
        .edges
        .iter()
        .filter(|edge| edge.source_vertices == [0, 1] || edge.source_vertices == [3, 4])
        .collect::<Vec<_>>();
    assert_eq!(split_edges.len(), 2);
    assert!(
        split_edges
            .iter()
            .all(|edge| !edge.normal_seam && !edge.uv_seam)
    );
    Ok(())
}

#[test]
fn disabled_seam_detectors_do_not_emit_attribute_or_material_seams() -> TestResult {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tex_coords_0: Some(vec![[0.0, 0.0]; 4]),
            ..MeshAttributes::default()
        },
        Some(vec![1, 2]),
    )?;
    let result = extract_mesh_features(
        &mesh,
        MeshFeatureOptions {
            detect_material_seams: false,
            detect_normal_seams: false,
            detect_uv_seams: false,
            ..MeshFeatureOptions::default()
        },
    )?;
    assert_eq!(result.summary.material_seams, 0);
    assert_eq!(result.summary.normal_seams, 0);
    assert_eq!(result.summary.uv_seams, 0);
    Ok(())
}

#[test]
fn selection_controls_patch_connectivity_without_changing_edge_facts() -> TestResult {
    let mesh = primitives::cube(2.0)?;
    let none = FeatureSelection {
        boundary: false,
        manifold_smooth: false,
        crease: false,
        orientation_conflict: false,
        non_manifold: false,
        duplicate_involvement: false,
        degenerate_involvement: false,
        material_seam: false,
        normal_seam: false,
        uv_seam: false,
    };
    let result = extract_mesh_features(
        &mesh,
        MeshFeatureOptions {
            selection: none,
            ..MeshFeatureOptions::default()
        },
    )?;
    assert_eq!(result.summary.crease_edges, 12);
    assert!(result.polylines.is_empty());
    assert!(result.junctions.is_empty());
    assert!(result.featured_vertices.is_empty());
    assert_eq!(result.face_patches.len(), 1);
    assert!(result.triangle_patch.iter().all(|&patch| patch == 0));
    Ok(())
}

#[test]
fn unreferenced_vertex_is_preserved_with_all_attributes() -> TestResult {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [9.0, 8.0, 7.0],
        ],
        vec![[0, 1, 2]],
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            tangents: Some(vec![[1.0, 0.0, 0.0, -1.0]; 4]),
            tex_coords_0: Some(vec![[0.5, 0.25]; 4]),
            colors_0: Some(vec![[0.1, 0.2, 0.3, 0.4]; 4]),
        },
        None,
    )?;
    let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
    assert_eq!(result.unreferenced_vertices, vec![3]);
    let vertex = result
        .featured_vertices
        .iter()
        .find(|value| value.source_vertex == 3)
        .unwrap();
    assert_eq!(vertex.position, [9.0, 8.0, 7.0]);
    assert_eq!(vertex.normal, Some([0.0, 0.0, 1.0]));
    assert_eq!(vertex.tangent, Some([1.0, 0.0, 0.0, -1.0]));
    assert_eq!(vertex.tex_coord_0, Some([0.5, 0.25]));
    assert_eq!(vertex.color_0, Some([0.1, 0.2, 0.3, 0.4]));
    Ok(())
}

#[test]
fn each_input_irregularity_has_an_independent_reject_policy() -> TestResult {
    let open = primitives::sheet(1.0)?;
    assert!(matches!(
        extract_mesh_features(
            &open,
            MeshFeatureOptions {
                boundary_policy: FeatureInputPolicy::Reject,
                ..MeshFeatureOptions::default()
            }
        ),
        Err(MeshFeatureError::BoundaryRejected { count: 4 })
    ));

    let orientation = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )?;
    assert!(matches!(
        extract_mesh_features(
            &orientation,
            MeshFeatureOptions {
                orientation_conflict_policy: FeatureInputPolicy::Reject,
                ..MeshFeatureOptions::default()
            }
        ),
        Err(MeshFeatureError::OrientationConflictRejected { count: 1 })
    ));

    let non_manifold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )?;
    assert!(matches!(
        extract_mesh_features(
            &non_manifold,
            MeshFeatureOptions {
                non_manifold_policy: FeatureInputPolicy::Reject,
                ..MeshFeatureOptions::default()
            }
        ),
        Err(MeshFeatureError::NonManifoldRejected { count: 1 })
    ));

    let bad = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 2]],
    )?;
    assert!(matches!(
        extract_mesh_features(
            &bad,
            MeshFeatureOptions {
                degenerate_policy: FeatureInputPolicy::Reject,
                ..MeshFeatureOptions::default()
            }
        ),
        Err(MeshFeatureError::DegenerateRejected { triangle_count: 2 })
    ));
    assert!(matches!(
        extract_mesh_features(
            &bad,
            MeshFeatureOptions {
                duplicate_policy: FeatureInputPolicy::Reject,
                ..MeshFeatureOptions::default()
            }
        ),
        Err(MeshFeatureError::DuplicateRejected { triangle_count: 2 })
    ));
    assert!(matches!(
        extract_mesh_features(
            &bad,
            MeshFeatureOptions {
                unreferenced_vertex_policy: FeatureInputPolicy::Reject,
                ..MeshFeatureOptions::default()
            }
        ),
        Err(MeshFeatureError::UnreferencedVerticesRejected { count: 1 })
    ));
    Ok(())
}

#[test]
fn large_and_tiny_uniform_scales_keep_the_same_crease_classes() -> TestResult {
    let base = primitives::cube(2.0)?;
    for scale in [1.0e-30_f32, 1.0e30_f32] {
        let mesh = Mesh::new(
            base.vertices()
                .iter()
                .map(|position| position.map(|value| value * scale))
                .collect(),
            base.triangles().to_vec(),
        )?;
        let result = extract_mesh_features(&mesh, MeshFeatureOptions::default())?;
        assert_eq!(result.summary.crease_edges, 12, "scale={scale}");
        assert_eq!(result.summary.manifold_smooth_edges, 6, "scale={scale}");
        assert_eq!(result.summary.degenerate_triangles, 0, "scale={scale}");
    }
    Ok(())
}

#[test]
fn sorted_and_reference_builds_are_exactly_equivalent_and_deterministic() -> TestResult {
    let mesh = attributed_grid(13, 9)?;
    let sorted_options = MeshFeatureOptions::default();
    let reference_options = MeshFeatureOptions {
        build_strategy: FeatureBuildStrategy::ReferenceLinear,
        ..sorted_options
    };
    let expected = extract_mesh_features(&mesh, sorted_options)?;
    let repeated = extract_mesh_features(&mesh, sorted_options)?;
    let reference = extract_mesh_features(&mesh, reference_options)?;

    assert_eq!(expected, repeated);
    assert_eq!(expected.edges, reference.edges);
    assert_eq!(expected.incidents, reference.incidents);
    assert_eq!(expected.featured_vertices, reference.featured_vertices);
    assert_eq!(
        expected.unreferenced_vertices,
        reference.unreferenced_vertices
    );
    assert_eq!(expected.polylines, reference.polylines);
    assert_eq!(expected.junctions, reference.junctions);
    assert_eq!(expected.face_patches, reference.face_patches);
    assert_eq!(expected.triangle_patch, reference.triangle_patch);
    assert_eq!(expected.summary, reference.summary);
    Ok(())
}

#[test]
fn deterministic_adversarial_soup_campaign_matches_reference_and_all_invariants() -> TestResult {
    const CASES: usize = 1_024;
    const FAMILIES: usize = 12;
    let mut rng = DeterministicRng::new(0xd1b5_4a32_d192_ed03);
    let mut family_counts = [0_usize; FAMILIES];
    let mut saw = CampaignCoverage::default();

    for case_index in 0..CASES {
        let family = case_index % FAMILIES;
        family_counts[family] += 1;
        let (mesh, mut options) = adversarial_soup(case_index, family, &mut rng)?;
        let optimized = extract_mesh_features(&mesh, options)?;
        let expected_creases: Vec<_> = optimized
            .edges
            .iter()
            .filter(|edge| edge.class == FeatureEdgeClass::Crease)
            .map(|edge| edge.source_vertices)
            .collect();
        assert_eq!(
            extract_crease_edges(&mesh, options.crease_angle_radians)?,
            expected_creases,
            "compact crease disagreement in adversarial case {case_index}"
        );
        options.build_strategy = FeatureBuildStrategy::ReferenceLinear;
        let reference = extract_mesh_features(&mesh, options)?;

        assert_feature_results_equivalent(case_index, &optimized, &reference);
        assert_feature_invariants(case_index, &mesh, &optimized);
        saw.observe(family, &mesh, &optimized, options);
    }

    assert_eq!(family_counts.iter().sum::<usize>(), CASES);
    assert!(family_counts.iter().all(|&count| count >= CASES / FAMILIES));
    saw.assert_complete();
    Ok(())
}

#[derive(Default)]
struct CampaignCoverage {
    boundary: bool,
    smooth: bool,
    crease: bool,
    manifold_degenerate: bool,
    orientation_conflict: bool,
    non_manifold: bool,
    duplicate: bool,
    degenerate: bool,
    unreferenced: bool,
    material_seam: bool,
    normal_seam: bool,
    uv_seam: bool,
    open_polyline: bool,
    closed_polyline: bool,
    junction: bool,
    multiple_patches: bool,
    bow_tie_family: bool,
    coincident_reversed_family: bool,
    huge_translation: bool,
    huge_translation_nondegenerate: bool,
    true_subnormal: bool,
    subnormal_faces_nondegenerate: bool,
    zero_threshold: bool,
    pi_threshold: bool,
    exact_zero_threshold_behavior: bool,
    exact_pi_threshold_behavior: bool,
}

impl CampaignCoverage {
    fn observe(
        &mut self,
        family: usize,
        mesh: &Mesh,
        result: &features::MeshFeatures,
        options: MeshFeatureOptions,
    ) {
        self.boundary |= result.summary.boundary_edges != 0;
        self.smooth |= result.summary.manifold_smooth_edges != 0;
        self.crease |= result.summary.crease_edges != 0;
        self.manifold_degenerate |= result.summary.manifold_degenerate_edges != 0;
        self.orientation_conflict |= result.summary.orientation_conflict_edges != 0;
        self.non_manifold |= result.summary.non_manifold_edges != 0;
        self.duplicate |= result.summary.duplicate_triangles != 0;
        self.degenerate |= result.summary.degenerate_triangles != 0;
        self.unreferenced |= result.summary.unreferenced_vertices != 0;
        self.material_seam |= result.summary.material_seams != 0;
        self.normal_seam |= result.summary.normal_seams != 0;
        self.uv_seam |= result.summary.uv_seams != 0;
        self.open_polyline |= result.polylines.iter().any(|path| !path.closed);
        self.closed_polyline |= result.polylines.iter().any(|path| path.closed);
        self.junction |= !result.junctions.is_empty();
        self.multiple_patches |= result.face_patches.len() > 1;
        self.bow_tie_family |= family == 1;
        self.coincident_reversed_family |= family == 2;
        self.huge_translation |= family == 6
            && mesh
                .vertices()
                .iter()
                .flatten()
                .any(|value| value.abs() >= 1.0e29);
        self.huge_translation_nondegenerate |=
            family == 6 && result.summary.degenerate_triangles == 0;
        self.true_subnormal |= family == 7
            && mesh.vertices().iter().flatten().any(|value| {
                *value != 0.0 && value.abs() < f32::MIN_POSITIVE && value.is_subnormal()
            });
        self.subnormal_faces_nondegenerate |=
            family == 7 && result.summary.degenerate_triangles == 1;
        self.zero_threshold |= options.crease_angle_radians == 0.0;
        self.pi_threshold |= options.crease_angle_radians == std::f64::consts::PI;
        if family == 8 {
            let zero_edge = result
                .edges
                .iter()
                .find(|edge| edge.dihedral_angle_radians == Some(0.0));
            let pi_edge = result
                .edges
                .iter()
                .find(|edge| edge.dihedral_angle_radians == Some(std::f64::consts::PI));
            if options.crease_angle_radians == 0.0 {
                self.exact_zero_threshold_behavior |= zero_edge
                    .is_some_and(|edge| edge.class == FeatureEdgeClass::ManifoldSmooth)
                    && pi_edge.is_some_and(|edge| edge.class == FeatureEdgeClass::Crease);
            } else if options.crease_angle_radians == std::f64::consts::PI {
                self.exact_pi_threshold_behavior |= zero_edge
                    .is_some_and(|edge| edge.class == FeatureEdgeClass::ManifoldSmooth)
                    && pi_edge.is_some_and(|edge| edge.class == FeatureEdgeClass::ManifoldSmooth);
            }
        }
    }

    fn assert_complete(self) {
        assert!(self.boundary);
        assert!(self.smooth);
        assert!(self.crease);
        assert!(self.manifold_degenerate);
        assert!(self.orientation_conflict);
        assert!(self.non_manifold);
        assert!(self.duplicate);
        assert!(self.degenerate);
        assert!(self.unreferenced);
        assert!(self.material_seam);
        assert!(self.normal_seam);
        assert!(self.uv_seam);
        assert!(self.open_polyline);
        assert!(self.closed_polyline);
        assert!(self.junction);
        assert!(self.multiple_patches);
        assert!(self.bow_tie_family);
        assert!(self.coincident_reversed_family);
        assert!(self.huge_translation);
        assert!(self.huge_translation_nondegenerate);
        assert!(self.true_subnormal);
        assert!(self.subnormal_faces_nondegenerate);
        assert!(self.zero_threshold);
        assert!(self.pi_threshold);
        assert!(self.exact_zero_threshold_behavior);
        assert!(self.exact_pi_threshold_behavior);
    }
}

fn assert_feature_results_equivalent(
    case_index: usize,
    optimized: &features::MeshFeatures,
    reference: &features::MeshFeatures,
) {
    assert_eq!(optimized.edges, reference.edges, "case {case_index}: edges");
    assert_eq!(
        optimized.incidents, reference.incidents,
        "case {case_index}: incidences"
    );
    assert_eq!(
        optimized.featured_vertices, reference.featured_vertices,
        "case {case_index}: featured vertices"
    );
    assert_eq!(
        optimized.unreferenced_vertices, reference.unreferenced_vertices,
        "case {case_index}: unreferenced vertices"
    );
    assert_eq!(
        optimized.polylines, reference.polylines,
        "case {case_index}: polylines"
    );
    assert_eq!(
        optimized.junctions, reference.junctions,
        "case {case_index}: junctions"
    );
    assert_eq!(
        optimized.face_patches, reference.face_patches,
        "case {case_index}: face patches"
    );
    assert_eq!(
        optimized.triangle_patch, reference.triangle_patch,
        "case {case_index}: triangle patch map"
    );
    assert_eq!(
        optimized.summary, reference.summary,
        "case {case_index}: summary"
    );
}

fn assert_feature_invariants(case_index: usize, mesh: &Mesh, result: &features::MeshFeatures) {
    assert_eq!(
        result.incidents.len(),
        mesh.triangle_count() * 3,
        "case {case_index}: complete incidence count"
    );
    let expected_events = source_edge_events(mesh);
    let mut actual_events = Vec::with_capacity(result.incidents.len());
    let mut next_incident = 0;
    for (edge_index, edge) in result.edges.iter().enumerate() {
        assert_eq!(
            edge.incident_range.start, next_incident,
            "case {case_index}: compact incidence start for edge {edge_index}"
        );
        assert!(edge.incident_range.end > edge.incident_range.start);
        next_incident = edge.incident_range.end;
        let incidents = result.edge_incidents(edge_index).unwrap();
        assert_eq!(incidents.len(), edge.incident_count());
        assert!(
            incidents
                .windows(2)
                .all(|pair| (pair[0].source_triangle, pair[0].local_edge)
                    < (pair[1].source_triangle, pair[1].local_edge)),
            "case {case_index}: incident order for edge {edge_index}"
        );
        for incident in incidents {
            assert!((incident.source_triangle as usize) < mesh.triangle_count());
            assert!(incident.local_edge < 3);
            actual_events.push((
                edge.source_vertices,
                incident.source_triangle,
                incident.local_edge,
                incident.follows_canonical_direction,
            ));
            assert_eq!(
                incident.material,
                mesh.triangle_materials()
                    .map(|values| values[incident.source_triangle as usize])
            );
        }
    }
    assert_eq!(next_incident, result.incidents.len());
    assert_eq!(
        actual_events, expected_events,
        "case {case_index}: event provenance"
    );

    let selected = result
        .edges
        .iter()
        .map(|edge| edge.is_selected(result.options.selection))
        .collect::<Vec<_>>();
    let mut path_edge_uses = vec![0_u8; result.edges.len()];
    for path in &result.polylines {
        assert_eq!(path.source_vertices.len(), path.feature_edges.len() + 1);
        assert_eq!(
            path.closed,
            path.source_vertices.first() == path.source_vertices.last()
        );
        for (step, &edge_index) in path.feature_edges.iter().enumerate() {
            let edge_index = edge_index as usize;
            assert!(selected[edge_index]);
            path_edge_uses[edge_index] += 1;
            let mut step_vertices = [path.source_vertices[step], path.source_vertices[step + 1]];
            step_vertices.sort_unstable();
            assert_eq!(step_vertices, result.edges[edge_index].source_vertices);
        }
    }
    for (edge_index, &is_selected) in selected.iter().enumerate() {
        assert_eq!(
            path_edge_uses[edge_index],
            u8::from(is_selected),
            "case {case_index}: polyline coverage for edge {edge_index}"
        );
    }

    let mut vertex_edge_ends = vec![Vec::<u32>::new(); mesh.vertex_count()];
    for (edge_index, (edge, &is_selected)) in result.edges.iter().zip(&selected).enumerate() {
        if is_selected {
            for &vertex in &edge.source_vertices {
                vertex_edge_ends[vertex as usize].push(edge_index as u32);
            }
        }
    }
    for edges in &mut vertex_edge_ends {
        edges.sort_unstable();
    }
    let expected_junctions = vertex_edge_ends
        .iter()
        .enumerate()
        .filter(|(_, edges)| edges.len() > 2)
        .map(|(vertex, edges)| (vertex as u32, edges.clone()))
        .collect::<Vec<_>>();
    let actual_junctions = result
        .junctions
        .iter()
        .map(|junction| (junction.source_vertex, junction.feature_edges.clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        actual_junctions, expected_junctions,
        "case {case_index}: junctions"
    );

    let mut referenced = vec![false; mesh.vertex_count()];
    for triangle in mesh.triangles() {
        for &vertex in triangle {
            referenced[vertex as usize] = true;
        }
    }
    let expected_unreferenced = referenced
        .iter()
        .enumerate()
        .filter_map(|(vertex, &is_referenced)| (!is_referenced).then_some(vertex as u32))
        .collect::<Vec<_>>();
    assert_eq!(result.unreferenced_vertices, expected_unreferenced);
    let mut expected_featured = vec![false; mesh.vertex_count()];
    for (edge, &is_selected) in result.edges.iter().zip(&selected) {
        if is_selected {
            expected_featured[edge.source_vertices[0] as usize] = true;
            expected_featured[edge.source_vertices[1] as usize] = true;
        }
    }
    for &vertex in &expected_unreferenced {
        expected_featured[vertex as usize] = true;
    }
    let expected_featured = expected_featured
        .iter()
        .enumerate()
        .filter_map(|(vertex, &included)| included.then_some(vertex as u32))
        .collect::<Vec<_>>();
    assert_eq!(
        result
            .featured_vertices
            .iter()
            .map(|vertex| vertex.source_vertex)
            .collect::<Vec<_>>(),
        expected_featured
    );
    for vertex in &result.featured_vertices {
        let source = vertex.source_vertex as usize;
        assert_eq!(vertex.position, mesh.vertices()[source]);
        assert_eq!(
            vertex.normal,
            mesh.attributes()
                .normals
                .as_ref()
                .map(|values| values[source])
        );
        assert_eq!(
            vertex.tangent,
            mesh.attributes()
                .tangents
                .as_ref()
                .map(|values| values[source])
        );
        assert_eq!(
            vertex.tex_coord_0,
            mesh.attributes()
                .tex_coords_0
                .as_ref()
                .map(|values| values[source])
        );
        assert_eq!(
            vertex.color_0,
            mesh.attributes()
                .colors_0
                .as_ref()
                .map(|values| values[source])
        );
    }

    assert_eq!(result.triangle_patch.len(), mesh.triangle_count());
    let mut triangle_uses = vec![0_u8; mesh.triangle_count()];
    for (patch_index, patch) in result.face_patches.iter().enumerate() {
        assert_eq!(patch.patch as usize, patch_index);
        assert!(
            patch
                .source_triangles
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        );
        assert!(patch.materials.windows(2).all(|pair| pair[0] < pair[1]));
        for &triangle in &patch.source_triangles {
            triangle_uses[triangle as usize] += 1;
            assert_eq!(result.triangle_patch[triangle as usize], patch.patch);
        }
        let mut expected_boundaries = Vec::new();
        for (edge_index, (_edge, &is_selected)) in result.edges.iter().zip(&selected).enumerate() {
            if is_selected
                && result
                    .edge_incidents(edge_index)
                    .unwrap()
                    .iter()
                    .any(|incident| {
                        result.triangle_patch[incident.source_triangle as usize] == patch.patch
                    })
            {
                expected_boundaries.push(edge_index as u32);
            }
        }
        assert_eq!(patch.boundary_feature_edges, expected_boundaries);
        let mut expected_materials = patch
            .source_triangles
            .iter()
            .filter_map(|&triangle| {
                mesh.triangle_materials()
                    .map(|values| values[triangle as usize])
            })
            .collect::<Vec<_>>();
        expected_materials.sort_unstable();
        expected_materials.dedup();
        assert_eq!(patch.materials, expected_materials);
    }
    assert!(triangle_uses.iter().all(|&uses| uses == 1));
    for (edge_index, (edge, &is_selected)) in result.edges.iter().zip(&selected).enumerate() {
        if !is_selected {
            let incidents = result.edge_incidents(edge_index).unwrap();
            if let Some(first) = incidents.first() {
                let patch = result.triangle_patch[first.source_triangle as usize];
                assert!(incidents.iter().all(|incident| {
                    result.triangle_patch[incident.source_triangle as usize] == patch
                }));
            }
        }
        assert_eq!(
            edge.incident_count(),
            result.edge_incidents(edge_index).unwrap().len()
        );
    }
}

fn source_edge_events(mesh: &Mesh) -> Vec<([u32; 2], u32, u8, bool)> {
    let mut events = Vec::with_capacity(mesh.triangle_count() * 3);
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        for (local_edge, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let key = if from <= to { [from, to] } else { [to, from] };
            events.push((key, triangle as u32, local_edge as u8, from == key[0]));
        }
    }
    events.sort_unstable();
    events
}

fn adversarial_soup(
    case_index: usize,
    family: usize,
    rng: &mut DeterministicRng,
) -> Result<(Mesh, MeshFeatureOptions), crater::Error> {
    let (mut vertices, mut triangles) = match family {
        0 => random_indexed_soup(rng),
        1 => (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [-1.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [9.0, 9.0, 9.0],
            ],
            vec![[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 6]],
        ),
        2 => (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [3.0, 1.0, 0.0],
                [3.0, 0.0, 1.0],
            ],
            vec![
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [8, 9, 10],
                [8, 11, 9],
                [9, 11, 10],
                [10, 11, 8],
            ],
        ),
        3 => (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            if (case_index / 12).is_multiple_of(2) {
                vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]]
            } else {
                vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 0, 5]]
            },
        ),
        4 => (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [7.0, 0.0, 0.0],
                [8.0, 0.0, 0.0],
                [99.0, 99.0, 99.0],
            ],
            vec![[0, 1, 2], [0, 1, 2], [3, 4, 5], [6, 6, 7]],
        ),
        5 => cube_soup(),
        6 => huge_translated_soup(),
        7 => subnormal_soup(),
        8 => exact_angle_soup(),
        9 => (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        ),
        10 => (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            vec![[0, 1, 2], [4, 3, 5]],
        ),
        _ => (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [2.0, 2.0, 2.0],
            ],
            vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        ),
    };

    for triangle in &mut triangles {
        match rng.index(3) {
            1 => *triangle = [triangle[1], triangle[2], triangle[0]],
            2 => *triangle = [triangle[2], triangle[0], triangle[1]],
            _ => {}
        }
    }
    for end in (1..triangles.len()).rev() {
        let selected = rng.index(end + 1);
        triangles.swap(end, selected);
    }

    if !matches!(family, 6 | 7) {
        let scale = [0.25_f32, 1.0, 128.0][rng.index(3)];
        let translation = [
            rng.signed_unit() * 32.0,
            rng.signed_unit() * 32.0,
            rng.signed_unit() * 32.0,
        ];
        for position in &mut vertices {
            for axis in 0..3 {
                position[axis] = position[axis] * scale + translation[axis];
            }
        }
    }

    let attributes = MeshAttributes {
        normals: Some(
            (0..vertices.len())
                .map(|vertex| {
                    let phase = ((vertex + case_index) % 7) as f32;
                    [phase * 0.125 - 0.25, 1.0 - phase * 0.0625, 0.5]
                })
                .collect(),
        ),
        tangents: Some(
            (0..vertices.len())
                .map(|vertex| {
                    [
                        1.0,
                        0.0,
                        0.0,
                        if vertex.is_multiple_of(2) { 1.0 } else { -1.0 },
                    ]
                })
                .collect(),
        ),
        tex_coords_0: Some(
            (0..vertices.len())
                .map(|vertex| {
                    [
                        ((vertex + case_index) % 11) as f32 / 10.0,
                        (vertex % 5) as f32 / 4.0,
                    ]
                })
                .collect(),
        ),
        colors_0: Some(
            (0..vertices.len())
                .map(|vertex| [0.2, (vertex % 3) as f32 * 0.25, 0.8, 1.0])
                .collect(),
        ),
    };
    let materials = (0..triangles.len())
        .map(|triangle| ((triangle + case_index) % 4) as u32)
        .collect();
    let mesh = Mesh::new_with_attributes(vertices, triangles, attributes, Some(materials))?;
    let generation = case_index / FAMILIES_FOR_GENERATOR;
    let crease_angle_radians = if family == 8 {
        if generation.is_multiple_of(2) {
            0.0
        } else {
            std::f64::consts::PI
        }
    } else {
        [0.0, 0.2, 0.7, std::f64::consts::PI][rng.index(4)]
    };
    let selection_bits = rng.next_u64();
    let selection = FeatureSelection {
        boundary: selection_bits & (1 << 0) != 0,
        manifold_smooth: selection_bits & (1 << 1) != 0,
        crease: selection_bits & (1 << 2) != 0,
        orientation_conflict: selection_bits & (1 << 3) != 0,
        non_manifold: selection_bits & (1 << 4) != 0,
        duplicate_involvement: selection_bits & (1 << 5) != 0,
        degenerate_involvement: selection_bits & (1 << 6) != 0,
        material_seam: selection_bits & (1 << 7) != 0,
        normal_seam: selection_bits & (1 << 8) != 0,
        uv_seam: selection_bits & (1 << 9) != 0,
    };
    Ok((
        mesh,
        MeshFeatureOptions {
            crease_angle_radians,
            selection,
            ..MeshFeatureOptions::default()
        },
    ))
}

const FAMILIES_FOR_GENERATOR: usize = 12;

fn random_indexed_soup(rng: &mut DeterministicRng) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let vertex_count = 6 + rng.index(9);
    let triangle_count = 4 + rng.index(12);
    let mut vertices = (0..vertex_count)
        .map(|vertex| {
            if vertex > 0 && rng.index(7) == 0 {
                return [0.0, 0.0, 0.0];
            }
            [
                rng.signed_unit() * 4.0,
                rng.signed_unit() * 4.0,
                rng.signed_unit() * 4.0,
            ]
        })
        .collect::<Vec<_>>();
    vertices.push([77.0, -91.0, 53.0]);
    let active_vertices = vertex_count as u32;
    let mut triangles = (0..triangle_count)
        .map(|_| {
            [
                rng.index(active_vertices as usize) as u32,
                rng.index(active_vertices as usize) as u32,
                rng.index(active_vertices as usize) as u32,
            ]
        })
        .collect::<Vec<_>>();
    if triangles.len() >= 2 {
        triangles[1] = triangles[0];
    }
    (vertices, triangles)
}

fn cube_soup() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    (
        vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
    )
}

fn huge_translated_soup() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let base = 1.0e30_f32;
    let next = f32::from_bits(base.to_bits() + 16);
    let step = next - base;
    (
        vec![
            [base, base, base],
            [base + step, base, base],
            [base + step, base + step, base],
            [base, base + step, base],
            [base, base, base + step],
        ],
        vec![[0, 1, 2], [0, 2, 3], [0, 4, 1], [1, 4, 2]],
    )
}

fn subnormal_soup() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let a = f32::from_bits(1);
    let b = f32::from_bits(7);
    (
        vec![
            [0.0, 0.0, 0.0],
            [b, 0.0, 0.0],
            [0.0, b, 0.0],
            [0.0, 0.0, b],
            [a, a, a],
        ],
        vec![[0, 1, 2], [0, 3, 1], [4, 4, 0]],
    )
}

fn exact_angle_soup() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    (
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 4, 7]],
    )
}

struct DeterministicRng(u64);

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0 = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        self.0
    }

    fn index(&mut self, length: usize) -> usize {
        (self.next_u64() % length as u64) as usize
    }

    fn signed_unit(&mut self) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
        unit * 2.0 - 1.0
    }
}

#[test]
fn invalid_angles_and_index_capacity_are_checked() -> TestResult {
    let mesh = primitives::sheet(1.0)?;
    for value in [
        f64::NAN,
        f64::INFINITY,
        -1.0,
        std::f64::consts::PI + 1.0e-12,
    ] {
        assert!(matches!(
            extract_mesh_features(
                &mesh,
                MeshFeatureOptions {
                    crease_angle_radians: value,
                    ..MeshFeatureOptions::default()
                }
            ),
            Err(MeshFeatureError::InvalidCreaseAngle { .. })
        ));
    }
    if usize::BITS > 32 {
        let excessive = (u32::MAX as usize) + 2;
        assert!(validate_feature_capacity_for_test("synthetic", (u32::MAX as usize) + 1).is_ok());
        assert!(matches!(
            validate_feature_capacity_for_test("synthetic", excessive),
            Err(MeshFeatureError::IndexCapacityExceeded { count, .. }) if count == excessive
        ));
    }
    assert!(validate_feature_capacity_for_test("synthetic", u32::MAX as usize).is_ok());
    assert!(matches!(
        validate_feature_event_allocation_for_test(usize::MAX),
        Err(MeshFeatureError::CountOverflow {
            resource: "synthetic edge events"
        })
    ));
    Ok(())
}

#[test]
fn output_order_is_stable_under_triangle_permutation_when_provenance_is_remapped() -> TestResult {
    let original = primitives::cube(2.0)?;
    let mut triangles = original.triangles().to_vec();
    triangles.reverse();
    let permuted = Mesh::new(original.vertices().to_vec(), triangles)?;
    let a = extract_mesh_features(&original, MeshFeatureOptions::default())?;
    let b = extract_mesh_features(&permuted, MeshFeatureOptions::default())?;
    assert_eq!(
        a.edges.iter().map(edge_signature).collect::<Vec<_>>(),
        b.edges.iter().map(edge_signature).collect::<Vec<_>>()
    );
    assert_eq!(a.summary, b.summary);
    assert_eq!(
        a.polylines
            .iter()
            .map(|path| path.source_vertices.clone())
            .collect::<Vec<_>>(),
        b.polylines
            .iter()
            .map(|path| path.source_vertices.clone())
            .collect::<Vec<_>>()
    );
    Ok(())
}

fn edge_signature(
    edge: &features::FeatureEdge,
) -> (
    [u32; 2],
    FeatureEdgeClass,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
) {
    (
        edge.source_vertices,
        edge.class,
        edge.duplicate_involvement,
        edge.degenerate_involvement,
        edge.orientation_imbalance,
        edge.material_seam,
        edge.normal_seam,
        edge.uv_seam,
    )
}

fn attributed_grid(width: usize, height: usize) -> Result<Mesh, crater::Error> {
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    for y in 0..=height {
        for x in 0..=width {
            let xf = x as f32;
            let yf = y as f32;
            vertices.push([xf, yf, (xf * 0.17).sin() * (yf * 0.13).cos() * 0.05]);
            normals.push([0.0, 0.0, 1.0]);
            uvs.push([xf / width as f32, yf / height as f32]);
        }
    }
    vertices.push([99.0, 99.0, 99.0]);
    normals.push([1.0, 0.0, 0.0]);
    uvs.push([0.5, 0.5]);
    let stride = width + 1;
    let mut triangles = Vec::new();
    let mut materials = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let a = (y * stride + x) as u32;
            let b = a + 1;
            let d = ((y + 1) * stride + x) as u32;
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            materials.push((x / 3) as u32);
            materials.push((x / 3) as u32);
        }
    }
    Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: Some(normals),
            tex_coords_0: Some(uvs),
            ..MeshAttributes::default()
        },
        Some(materials),
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode exact sorted-events versus quadratic-reference A/B"]
fn benchmark_sorted_events_against_exact_reference() -> TestResult {
    fn measure<T>(operation: impl FnOnce() -> T) -> Duration {
        let start = Instant::now();
        let value = operation();
        let elapsed = start.elapsed();
        black_box(value);
        elapsed
    }

    fn percentile(samples: &[Duration], percentile: f64) -> Duration {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        sorted[((sorted.len() - 1) as f64 * percentile).ceil() as usize]
    }

    fn report(name: &str, samples: &[Duration]) -> Duration {
        let median = percentile(samples, 0.5);
        let p95 = percentile(samples, 0.95);
        let p99 = percentile(samples, 0.99);
        let deviations = samples
            .iter()
            .map(|sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        let mad = percentile(&deviations, 0.5);
        eprintln!(
            "{name}: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
            median.as_secs_f64() * 1_000.0,
            p95.as_secs_f64() * 1_000.0,
            p99.as_secs_f64() * 1_000.0,
            mad.as_secs_f64() * 1_000.0
        );
        median
    }

    let mesh = attributed_grid(28, 20)?;
    let optimized = MeshFeatureOptions::default();
    let reference = MeshFeatureOptions {
        build_strategy: FeatureBuildStrategy::ReferenceLinear,
        ..optimized
    };
    let expected = extract_mesh_features(&mesh, optimized)?;
    let oracle = extract_mesh_features(&mesh, reference)?;
    assert_eq!(expected.edges, oracle.edges);
    assert_eq!(expected.incidents, oracle.incidents);
    assert_eq!(expected.polylines, oracle.polylines);
    assert_eq!(expected.face_patches, oracle.face_patches);
    assert_eq!(expected.summary, oracle.summary);

    const SAMPLES: usize = 21;
    let mut sorted_samples = Vec::with_capacity(SAMPLES);
    let mut reference_samples = Vec::with_capacity(SAMPLES);
    for iteration in 0..SAMPLES {
        if iteration % 2 == 0 {
            sorted_samples.push(measure(|| {
                extract_mesh_features(black_box(&mesh), optimized).unwrap()
            }));
            reference_samples.push(measure(|| {
                extract_mesh_features(black_box(&mesh), reference).unwrap()
            }));
        } else {
            reference_samples.push(measure(|| {
                extract_mesh_features(black_box(&mesh), reference).unwrap()
            }));
            sorted_samples.push(measure(|| {
                extract_mesh_features(black_box(&mesh), optimized).unwrap()
            }));
        }
    }
    let sorted_median = report("sorted edge-event extraction", &sorted_samples);
    let reference_median = report("quadratic exact reference extraction", &reference_samples);
    eprintln!(
        "exact internal A/B: vertices={} triangles={} samples={SAMPLES} sorted/reference speedup={:.2}x; CPU retained because inputs and topology-rich outputs are CPU-resident and this comparison contains no measured equivalent GPU implementation or transfer lane",
        mesh.vertex_count(),
        mesh.triangle_count(),
        reference_median.as_secs_f64() / sorted_median.as_secs_f64()
    );
    Ok(())
}
