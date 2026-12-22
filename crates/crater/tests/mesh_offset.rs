use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::{Mesh, MeshAttributes, TopologyReport};

use crater::offset::{
    AmbiguousOffsetNormalPolicy, BoundaryWallMaterialPolicy, BoundaryWallSeamPolicy,
    MeshOffsetOptions, OffsetAttributePolicy, OffsetEmbeddingStatus, OffsetError,
    OffsetIntersectionPolicy, OffsetOperation, OffsetResourceLimits, OffsetTopologyHandling,
    OffsetTriangleRole, OffsetVertexRole, PreparedMeshOffset, ShellPlacement, offset_mesh,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The legacy box screen, explicitly (the default is the exact check).
fn potential_options() -> MeshOffsetOptions {
    MeshOffsetOptions {
        intersections: OffsetIntersectionPolicy::DiagnosePotential,
        ..MeshOffsetOptions::default()
    }
}

fn unchecked_options() -> MeshOffsetOptions {
    MeshOffsetOptions {
        intersections: OffsetIntersectionPolicy::Unchecked,
        ..MeshOffsetOptions::default()
    }
}

fn quad() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
}

fn attributed_quad() -> Mesh {
    Mesh::new_with_attributes(
        quad().vertices().to_vec(),
        quad().triangles().to_vec(),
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
        Some(vec![7, 11]),
    )
    .unwrap()
}

fn tetrahedron() -> Mesh {
    Mesh::new(
        vec![
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    .unwrap()
}

#[test]
fn surface_offset_preserves_indexed_identity_attributes_materials_and_provenance() -> TestResult {
    let mesh = attributed_quad();
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.25 },
        unchecked_options(),
    )?;

    assert_eq!(result.mesh.triangles(), mesh.triangles());
    assert_eq!(result.mesh.attributes(), mesh.attributes());
    assert_eq!(result.mesh.triangle_materials(), mesh.triangle_materials());
    assert_eq!(result.report.moved_vertices, 4);
    assert!(result.report.indexed_topology_preserved);
    assert_eq!(result.report.vertex_provenance.len(), 4);
    assert_eq!(result.report.triangle_provenance.len(), 2);
    assert!(
        result
            .report
            .vertex_provenance
            .iter()
            .enumerate()
            .all(|(index, value)| value.output_vertex == index as u32
                && value.source_vertex == index as u32
                && value.role == OffsetVertexRole::Surface)
    );
    assert!(
        result
            .report
            .triangle_provenance
            .iter()
            .enumerate()
            .all(|(index, value)| value.output_triangle == index as u32
                && value.source_triangle == index as u32
                && value.role == OffsetTriangleRole::Surface)
    );
    for vertex in result.mesh.vertices() {
        assert_eq!(vertex[2], 0.25);
    }
    Ok(())
}

#[test]
fn zero_surface_distance_is_bitwise_identity() -> TestResult {
    let mesh = attributed_quad();
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: -0.0 },
        unchecked_options(),
    )?;
    assert_eq!(result.mesh, mesh);
    assert_eq!(result.report.moved_vertices, 0);
    Ok(())
}

#[test]
fn closed_oriented_surface_offsets_outward_without_changing_topology() -> TestResult {
    let mesh = tetrahedron();
    let before = mesh.topology_report();
    assert_eq!(before.boundary_edges, 0);
    assert_eq!(before.orientation_conflicts, 0);
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.2 },
        unchecked_options(),
    )?;
    assert_eq!(result.report.topology_before.boundary_edges, 0);
    assert_eq!(result.report.topology_after.boundary_edges, 0);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
    assert!(result.report.topology_after.signed_volume.abs() > before.signed_volume.abs());
    Ok(())
}

#[test]
fn default_open_sheet_thickening_is_indexed_watertight() -> TestResult {
    let source = quad();
    let result = offset_mesh(
        &source,
        OffsetOperation::ThickenOpenSheets {
            thickness: 0.2,
            placement: ShellPlacement::Centered,
        },
        unchecked_options(),
    )?;

    assert_eq!(result.mesh.vertex_count(), 8);
    assert_eq!(result.mesh.triangle_count(), 12);
    assert_eq!(result.report.topology_after.boundary_edges, 0);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
    assert_eq!(result.report.triangle_provenance.len(), 12);
    assert!(
        result.report.triangle_provenance[4..]
            .iter()
            .any(|value| matches!(value.role, OffsetTriangleRole::BoundaryWallFirst { .. }))
    );
    assert!(!result.report.indexed_topology_preserved);
    for vertex in &result.mesh.vertices()[..4] {
        assert_eq!(vertex[2], 0.1);
    }
    for vertex in &result.mesh.vertices()[4..8] {
        assert_eq!(vertex[2], -0.1);
    }
    Ok(())
}

#[test]
fn surface_topology_policy_is_deferred_and_does_not_block_valid_thickening() -> TestResult {
    let source = quad();
    let mut options = unchecked_options();
    options.topology.open_boundaries = OffsetTopologyHandling::Reject;
    let prepared = PreparedMeshOffset::new(&source, options)?;
    let shell = prepared.apply(OffsetOperation::ThickenOpenSheets {
        thickness: 0.2,
        placement: ShellPlacement::Centered,
    })?;
    assert_eq!(shell.report.topology_after.boundary_edges, 0);
    assert!(matches!(
        prepared.apply(OffsetOperation::Surface { distance: 0.0 }),
        Err(OffsetError::TopologyRejected {
            kind: "open boundary edges",
            count: 4
        })
    ));
    Ok(())
}

#[test]
fn shell_placement_positive_and_negative_are_explicit() -> TestResult {
    let source = quad();
    for (placement, positive_z, negative_z) in [
        (ShellPlacement::Positive, 0.5, 0.0),
        (ShellPlacement::Negative, 0.0, -0.5),
    ] {
        let result = offset_mesh(
            &source,
            OffsetOperation::ThickenOpenSheets {
                thickness: 0.5,
                placement,
            },
            unchecked_options(),
        )?;
        assert!(
            result.mesh.vertices()[..4]
                .iter()
                .all(|value| value[2] == positive_z)
        );
        assert!(
            result.mesh.vertices()[4..8]
                .iter()
                .all(|value| value[2] == negative_z)
        );
    }
    Ok(())
}

#[test]
fn layer_aware_attributes_and_materials_have_defined_shell_semantics() -> TestResult {
    let source = attributed_quad();
    let result = offset_mesh(
        &source,
        OffsetOperation::ThickenOpenSheets {
            thickness: 0.4,
            placement: ShellPlacement::Centered,
        },
        unchecked_options(),
    )?;
    let normals = result.mesh.attributes().normals.as_ref().unwrap();
    let tangents = result.mesh.attributes().tangents.as_ref().unwrap();
    assert_eq!(&normals[..4], &[[0.0, 0.0, 1.0]; 4]);
    assert_eq!(&normals[4..8], &[[0.0, 0.0, -1.0]; 4]);
    assert_eq!(tangents[0][3], 1.0);
    assert_eq!(tangents[4][3], -1.0);
    assert_eq!(
        result
            .mesh
            .attributes()
            .tex_coords_0
            .as_ref()
            .unwrap()
            .len(),
        8
    );
    assert_eq!(result.mesh.attributes().colors_0.as_ref().unwrap().len(), 8);
    let materials = result.mesh.triangle_materials().unwrap();
    assert_eq!(&materials[..2], &[7, 11]);
    assert_eq!(&materials[2..4], &[7, 11]);
    assert!(
        materials[4..]
            .iter()
            .all(|value| *value == 7 || *value == 11)
    );
    Ok(())
}

#[test]
fn hard_wall_attribute_seam_is_geometrically_closed_but_topologically_explicit() -> TestResult {
    let source = attributed_quad();
    let options = MeshOffsetOptions {
        boundary_wall_seams: BoundaryWallSeamPolicy::DuplicateBoundaryVertices,
        intersections: OffsetIntersectionPolicy::Unchecked,
        ..MeshOffsetOptions::default()
    };
    let result = offset_mesh(
        &source,
        OffsetOperation::ThickenOpenSheets {
            thickness: 0.2,
            placement: ShellPlacement::Centered,
        },
        options,
    )?;
    assert_eq!(result.mesh.vertex_count(), 16);
    assert_eq!(result.report.topology_after.boundary_edges, 16);
    assert_eq!(result.mesh.attributes().normals.as_ref().unwrap().len(), 16);
    assert_eq!(
        result
            .report
            .vertex_provenance
            .iter()
            .filter(|value| matches!(value.role, OffsetVertexRole::PositiveWallRail))
            .count(),
        4
    );
    // Every wall rail is exactly coincident with its source-derived layer.
    for provenance in &result.report.vertex_provenance[8..] {
        let layer = provenance.source_vertex as usize
            + if provenance.role == OffsetVertexRole::NegativeWallRail {
                4
            } else {
                0
            };
        assert_eq!(
            result.mesh.vertices()[provenance.output_vertex as usize],
            result.mesh.vertices()[layer]
        );
    }
    Ok(())
}

#[test]
fn fixed_wall_material_can_create_a_complete_material_channel() -> TestResult {
    let source = quad();
    let options = MeshOffsetOptions {
        boundary_wall_material: BoundaryWallMaterialPolicy::Fixed {
            wall: 29,
            layers_when_missing: 3,
        },
        intersections: OffsetIntersectionPolicy::Unchecked,
        ..MeshOffsetOptions::default()
    };
    let result = offset_mesh(
        &source,
        OffsetOperation::ThickenOpenSheets {
            thickness: 0.2,
            placement: ShellPlacement::Centered,
        },
        options,
    )?;
    let materials = result.mesh.triangle_materials().unwrap();
    assert_eq!(&materials[..4], &[3; 4]);
    assert_eq!(&materials[4..], &[29; 8]);
    Ok(())
}

#[test]
fn directional_attribute_drop_preserves_uv_and_color_channels() -> TestResult {
    let source = attributed_quad();
    let options = MeshOffsetOptions {
        attributes: OffsetAttributePolicy::DropDirectional,
        intersections: OffsetIntersectionPolicy::Unchecked,
        ..MeshOffsetOptions::default()
    };
    let result = offset_mesh(&source, OffsetOperation::Surface { distance: 0.1 }, options)?;
    assert!(result.mesh.attributes().normals.is_none());
    assert!(result.mesh.attributes().tangents.is_none());
    assert_eq!(
        result.mesh.attributes().tex_coords_0,
        source.attributes().tex_coords_0
    );
    assert_eq!(
        result.mesh.attributes().colors_0,
        source.attributes().colors_0
    );
    Ok(())
}

#[test]
fn non_manifold_surface_offset_requires_explicit_preserve_policy() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )?;
    assert!(matches!(
        offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance: 0.0 },
            unchecked_options()
        ),
        Err(OffsetError::TopologyRejected {
            kind: "non-manifold edges",
            ..
        })
    ));

    let mut options = unchecked_options();
    options.topology.non_manifold_edges = OffsetTopologyHandling::Preserve;
    let result = offset_mesh(&mesh, OffsetOperation::Surface { distance: 0.1 }, options)?;
    assert_eq!(result.mesh.triangles(), mesh.triangles());
    assert_eq!(result.report.input.topology.non_manifold_edges, 1);
    Ok(())
}

#[test]
fn orientation_conflict_and_duplicate_facet_policies_are_independent() -> TestResult {
    let conflict = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 1.0],
        ],
        vec![[0, 1, 2], [0, 1, 3]],
    )?;
    assert!(matches!(
        offset_mesh(
            &conflict,
            OffsetOperation::Surface { distance: 0.0 },
            unchecked_options()
        ),
        Err(OffsetError::TopologyRejected {
            kind: "orientation-conflict edges",
            ..
        })
    ));
    let mut conflict_options = unchecked_options();
    conflict_options.topology.orientation_conflicts = OffsetTopologyHandling::Preserve;
    assert!(
        offset_mesh(
            &conflict,
            OffsetOperation::Surface { distance: 0.1 },
            conflict_options
        )
        .is_ok()
    );

    let duplicate = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [2, 1, 0]],
    )?;
    assert!(matches!(
        offset_mesh(
            &duplicate,
            OffsetOperation::Surface { distance: 0.0 },
            unchecked_options()
        ),
        Err(OffsetError::TopologyRejected {
            kind: "exact-coordinate duplicate facets",
            ..
        })
    ));
    Ok(())
}

#[test]
fn degenerate_and_disconnected_fan_inputs_are_diagnosed() -> TestResult {
    let degenerate = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 0, 1], [0, 1, 2]],
    )?;
    let mut degenerate_options = unchecked_options();
    degenerate_options.topology.non_manifold_edges = OffsetTopologyHandling::Preserve;
    assert!(matches!(
        offset_mesh(
            &degenerate,
            OffsetOperation::Surface { distance: 0.0 },
            degenerate_options
        ),
        Err(OffsetError::TopologyRejected {
            kind: "degenerate triangles",
            ..
        })
    ));

    let disconnected = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )?;
    assert!(matches!(
        offset_mesh(
            &disconnected,
            OffsetOperation::Surface { distance: 0.0 },
            unchecked_options()
        ),
        Err(OffsetError::TopologyRejected {
            kind: "disconnected vertex fans",
            count: 1
        })
    ));
    let mut options = unchecked_options();
    options.topology.disconnected_vertex_fans = OffsetTopologyHandling::Preserve;
    let prepared = PreparedMeshOffset::new(&disconnected, options)?;
    assert_eq!(prepared.input_diagnostics().disconnected_vertex_fans, 1);
    Ok(())
}

#[test]
fn ambiguous_normal_can_reject_or_keep_vertices_without_fabricating_direction() -> TestResult {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [2, 1, 0]],
    )?;
    let mut options = unchecked_options();
    options.topology.duplicate_facets = OffsetTopologyHandling::Preserve;
    let prepared = PreparedMeshOffset::new(&mesh, options)?;
    assert!(matches!(
        prepared.apply(OffsetOperation::Surface { distance: 0.2 }),
        Err(OffsetError::AmbiguousNormals { count: 3 })
    ));

    options.ambiguous_normals = AmbiguousOffsetNormalPolicy::KeepVertex;
    let result = offset_mesh(&mesh, OffsetOperation::Surface { distance: 0.2 }, options)?;
    assert_eq!(result.mesh.vertices(), mesh.vertices());
    assert_eq!(result.report.fixed_ambiguous_vertices, vec![0, 1, 2]);
    Ok(())
}

#[test]
fn indexed_coordinate_seams_are_not_welded() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )?;
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.125 },
        unchecked_options(),
    )?;
    assert_eq!(result.mesh.vertex_count(), 6);
    assert_eq!(result.mesh.vertices()[1], result.mesh.vertices()[3]);
    assert_eq!(result.mesh.vertices()[2], result.mesh.vertices()[5]);
    assert_eq!(result.report.vertex_provenance[3].source_vertex, 3);
    Ok(())
}

#[test]
fn unreferenced_vertices_have_explicit_preserve_and_reject_semantics() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [8.0, 9.0, 10.0],
        ],
        vec![[0, 1, 2]],
    )?;
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.25 },
        unchecked_options(),
    )?;
    assert_eq!(result.mesh.vertices()[3], mesh.vertices()[3]);
    assert_eq!(result.report.input.topology.unreferenced_vertices, 1);

    let mut reject = unchecked_options();
    reject.topology.unreferenced_vertices = OffsetTopologyHandling::Reject;
    assert!(matches!(
        offset_mesh(&mesh, OffsetOperation::Surface { distance: 0.0 }, reject),
        Err(OffsetError::TopologyRejected {
            kind: "unreferenced vertices",
            count: 1
        })
    ));
    Ok(())
}

#[test]
fn microscopic_f32_triangle_uses_f64_offset_geometry() -> TestResult {
    let scale = 1.0e-30_f32;
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
        vec![[0, 1, 2]],
    )?;
    // The shared topology report and the feature-local audit both promote
    // finite f32 coordinates to scale-conditioned f64 predicates.
    assert_eq!(mesh.topology_report().degenerate_triangles, 0);
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.125 },
        unchecked_options(),
    )?;
    assert_eq!(result.report.input.f64_degenerate_triangles, 0);
    assert!(result.mesh.vertices().iter().all(|value| value[2] == 0.125));
    Ok(())
}

#[test]
fn thickening_rejects_closed_and_mixed_closed_components() -> TestResult {
    let closed = tetrahedron();
    assert!(matches!(
        offset_mesh(
            &closed,
            OffsetOperation::ThickenOpenSheets {
                thickness: 0.1,
                placement: ShellPlacement::Centered,
            },
            unchecked_options()
        ),
        Err(OffsetError::ThickeningRequiresOpenSheet)
    ));

    let mut vertices = tetrahedron().vertices().to_vec();
    let mut triangles = tetrahedron().triangles().to_vec();
    let base = vertices.len() as u32;
    vertices.extend(
        quad()
            .vertices()
            .iter()
            .map(|value| [value[0] + 4.0, value[1], value[2]]),
    );
    triangles.extend(
        quad()
            .triangles()
            .iter()
            .map(|triangle| triangle.map(|index| index + base)),
    );
    let mixed = Mesh::new(vertices, triangles)?;
    assert!(matches!(
        offset_mesh(
            &mixed,
            OffsetOperation::ThickenOpenSheets {
                thickness: 0.1,
                placement: ShellPlacement::Centered,
            },
            unchecked_options()
        ),
        Err(OffsetError::ClosedSheetComponents { count: 1 })
    ));
    Ok(())
}

#[test]
fn thickening_rejects_non_manifold_even_when_surface_policy_preserves_it() -> TestResult {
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
    let mut options = unchecked_options();
    options.topology.non_manifold_edges = OffsetTopologyHandling::Preserve;
    let prepared = PreparedMeshOffset::new(&mesh, options)?;
    assert!(matches!(
        prepared.apply(OffsetOperation::ThickenOpenSheets {
            thickness: 0.1,
            placement: ShellPlacement::Centered,
        }),
        Err(OffsetError::ThickeningTopologyRejected {
            kind: "non-manifold edges",
            ..
        })
    ));

    Ok(())
}

fn crossing_triangles() -> Mesh {
    Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.5, -1.0],
            [0.0, -0.5, 1.0],
            [0.0, 0.5, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap()
}

#[test]
fn conservative_embedding_is_clear_diagnostic_or_reject_policy() -> TestResult {
    let mesh = crossing_triangles();
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.0 },
        potential_options(),
    )?;
    assert_eq!(
        result.report.embedding.status,
        OffsetEmbeddingStatus::PotentialNonAdjacentIntersections
    );
    assert_eq!(result.report.embedding.potential_pairs.len(), 1);
    assert_eq!(result.report.embedding.potential_pairs[0].triangle_a, 0);
    assert_eq!(result.report.embedding.potential_pairs[0].triangle_b, 1);

    let options = MeshOffsetOptions {
        intersections: OffsetIntersectionPolicy::RejectPotential,
        ..potential_options()
    };
    assert!(matches!(
        offset_mesh(&mesh, OffsetOperation::Surface { distance: 0.0 }, options),
        Err(OffsetError::PotentialSelfIntersection {
            triangle_a: 0,
            triangle_b: 1
        })
    ));
    Ok(())
}

#[test]
fn unchecked_embedding_is_never_reported_as_clear() -> TestResult {
    let result = offset_mesh(
        &quad(),
        OffsetOperation::Surface { distance: 0.1 },
        unchecked_options(),
    )?;
    assert_eq!(
        result.report.embedding.status,
        OffsetEmbeddingStatus::Unchecked
    );
    assert_eq!(result.report.embedding.candidate_pair_tests, 0);
    assert_eq!(result.report.embedding.ignored_index_adjacent_pairs, 0);
    assert!(result.report.embedding.potential_pairs.is_empty());
    Ok(())
}

#[test]
fn invalid_scalars_output_overflow_and_capacity_limits_fail_cleanly() -> TestResult {
    let mesh = quad();
    assert!(matches!(
        offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance: f64::NAN },
            unchecked_options()
        ),
        Err(OffsetError::NonFiniteDistance)
    ));
    for thickness in [0.0, -1.0, f64::INFINITY] {
        assert!(matches!(
            offset_mesh(
                &mesh,
                OffsetOperation::ThickenOpenSheets {
                    thickness,
                    placement: ShellPlacement::Centered,
                },
                unchecked_options()
            ),
            Err(OffsetError::InvalidThickness)
        ));
    }

    let overflow = Mesh::new(
        vec![
            [f32::MAX, 0.0, 0.0],
            [f32::MAX, 1.0, 0.0],
            [f32::MAX, 0.0, 1.0],
        ],
        vec![[0, 1, 2]],
    )?;
    assert!(matches!(
        offset_mesh(
            &overflow,
            OffsetOperation::Surface {
                distance: f64::from(f32::MAX)
            },
            unchecked_options()
        ),
        Err(OffsetError::OutputCoordinateOverflow { .. })
    ));

    let mut limited = unchecked_options();
    limited.limits.maximum_edge_events = 5;
    assert!(matches!(
        PreparedMeshOffset::new(&mesh, limited),
        Err(OffsetError::ResourceLimit {
            resource: "triangle edge events",
            actual: 6,
            limit: 5
        })
    ));
    limited = unchecked_options();
    limited.limits.maximum_vertices = 7;
    assert!(matches!(
        offset_mesh(
            &mesh,
            OffsetOperation::ThickenOpenSheets {
                thickness: 0.1,
                placement: ShellPlacement::Centered,
            },
            limited
        ),
        Err(OffsetError::ResourceLimit {
            resource: "output vertices",
            actual: 8,
            limit: 7
        })
    ));
    limited = unchecked_options();
    limited.limits.maximum_provenance_entries = 5;
    assert!(matches!(
        offset_mesh(&mesh, OffsetOperation::Surface { distance: 0.1 }, limited),
        Err(OffsetError::ResourceLimit {
            resource: "output provenance entries",
            actual: 6,
            limit: 5
        })
    ));
    Ok(())
}

#[test]
fn embedding_candidate_work_and_retention_are_bounded() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, -0.5],
            [1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.5],
            [1.0, 0.0, -0.5],
            [0.0, 0.0, -1.0],
        ],
        vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]],
    )?;
    let options = MeshOffsetOptions {
        limits: OffsetResourceLimits {
            maximum_candidate_pair_tests: 1,
            ..OffsetResourceLimits::default()
        },
        ..potential_options()
    };
    assert!(matches!(
        offset_mesh(&mesh, OffsetOperation::Surface { distance: 0.0 }, options),
        Err(OffsetError::ResourceLimit {
            resource: "embedding candidate pair tests",
            actual: 2,
            limit: 1
        })
    ));
    let retention_options = MeshOffsetOptions {
        limits: OffsetResourceLimits {
            maximum_retained_potential_pairs: 1,
            ..OffsetResourceLimits::default()
        },
        ..potential_options()
    };
    assert!(matches!(
        offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance: 0.0 },
            retention_options
        ),
        Err(OffsetError::ResourceLimit {
            resource: "retained potential intersection pairs",
            actual: 2,
            limit: 1
        })
    ));
    Ok(())
}

#[test]
fn potential_pair_storage_grows_fallibly_past_initial_chunk() -> TestResult {
    let mut vertices = Vec::with_capacity(60);
    let mut triangles = Vec::with_capacity(20);
    for triangle in 0..20 {
        let shift = triangle as f32 * 0.001;
        let base = vertices.len() as u32;
        vertices.extend([
            [-1.0, -1.0 + shift, -1.0],
            [1.0, -1.0 + shift, 1.0],
            [0.0, 1.0 + shift, 0.0],
        ]);
        triangles.push([base, base + 1, base + 2]);
    }
    let mesh = Mesh::new(vertices, triangles)?;
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.0 },
        potential_options(),
    )?;
    assert_eq!(result.report.embedding.candidate_pair_tests, 190);
    assert_eq!(result.report.embedding.potential_pairs.len(), 190);
    Ok(())
}

#[test]
fn disjoint_non_adjacent_aabbs_have_a_narrowly_named_certificate() -> TestResult {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )?;
    let result = offset_mesh(
        &mesh,
        OffsetOperation::Surface { distance: 0.0 },
        potential_options(),
    )?;
    assert_eq!(
        result.report.embedding.status,
        OffsetEmbeddingStatus::NonAdjacentAabbsDisjoint
    );
    assert!(result.report.embedding.potential_pairs.is_empty());
    Ok(())
}

#[test]
fn prepared_and_cold_paths_are_deterministic_and_equivalent() -> TestResult {
    let source = attributed_quad();
    let options = MeshOffsetOptions::default();
    let prepared = PreparedMeshOffset::new(&source, options)?;
    assert_eq!(prepared.source_mesh(), &source);
    let operation = OffsetOperation::Surface { distance: 0.173 };
    let first = prepared.apply(operation)?;
    let second = prepared.apply(operation)?;
    let cold = offset_mesh(&source, operation, options)?;
    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.mesh, cold.mesh);
    assert_eq!(first.report, second.report);
    assert_eq!(first.report, cold.report);
    Ok(())
}

#[test]
fn preserve_source_attribute_policy_copies_negative_layer_directional_values() -> TestResult {
    let source = attributed_quad();
    let options = MeshOffsetOptions {
        attributes: OffsetAttributePolicy::PreserveSource,
        intersections: OffsetIntersectionPolicy::Unchecked,
        ..MeshOffsetOptions::default()
    };
    let result = offset_mesh(
        &source,
        OffsetOperation::ThickenOpenSheets {
            thickness: 0.1,
            placement: ShellPlacement::Centered,
        },
        options,
    )?;
    let normals = result.mesh.attributes().normals.as_ref().unwrap();
    let tangents = result.mesh.attributes().tangents.as_ref().unwrap();
    assert_eq!(&normals[..4], &normals[4..8]);
    assert_eq!(&tangents[..4], &tangents[4..8]);
    Ok(())
}

#[test]
fn cancelling_area_vectors_are_permutation_stable_across_reflections_and_scales() -> TestResult {
    const PERMUTATIONS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let big = 2.0_f32.powi(50);
    for scale in [2.0_f32.powi(-10), 1.0, 2.0_f32.powi(10)] {
        for reflection in [-1.0_f32, 1.0] {
            let transform = |value: [f32; 3]| {
                [
                    value[0] * scale * reflection,
                    value[1] * scale,
                    value[2] * scale,
                ]
            };
            let vertices = vec![
                transform([0.0, 0.0, 0.0]),
                transform([big, 0.0, 0.0]),
                transform([0.0, big, 0.0]),
                transform([big, 0.0, 0.0]),
                transform([0.0, big, 0.0]),
                transform([1.0, 0.0, 0.0]),
                transform([0.0, 1.0, 0.0]),
            ];
            let source_triangles = [[0, 1, 2], [0, 4, 3], [0, 5, 6]];
            let mut reference_center = None;
            for (permutation_index, permutation) in PERMUTATIONS.into_iter().enumerate() {
                let triangles = permutation
                    .into_iter()
                    .enumerate()
                    .map(|(local, triangle)| {
                        let source = source_triangles[triangle];
                        match (permutation_index + local) % 3 {
                            0 => source,
                            1 => [source[1], source[2], source[0]],
                            _ => [source[2], source[0], source[1]],
                        }
                    })
                    .collect::<Vec<_>>();
                let mesh = Mesh::new(vertices.clone(), triangles)?;
                let mut options = unchecked_options();
                options.topology.duplicate_facets = OffsetTopologyHandling::Preserve;
                options.topology.disconnected_vertex_fans = OffsetTopologyHandling::Preserve;
                let result =
                    offset_mesh(&mesh, OffsetOperation::Surface { distance: 0.25 }, options)?;
                let expected = [0.0, 0.0, 0.25 * reflection];
                assert_eq!(result.mesh.vertices()[0], expected);
                assert!(!result.report.fixed_ambiguous_vertices.contains(&0));
                if let Some(reference) = reference_center {
                    assert_eq!(result.mesh.vertices()[0], reference);
                } else {
                    reference_center = Some(result.mesh.vertices()[0]);
                }
            }
        }
    }
    Ok(())
}

fn next_random(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn axis_triangle(axis: usize, sign: f32, scale: f32, offset: f32) -> [[f32; 3]; 3] {
    let (first_tangent, second_tangent) = match axis {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };
    let mut origin = [0.0_f32; 3];
    origin[axis] = offset;
    let mut first = origin;
    first[first_tangent] += scale;
    let mut second = origin;
    second[second_tangent] += scale * sign;
    [origin, first, second]
}

#[test]
fn randomized_axis_aligned_oracle_campaign_covers_1024_scales_reflections_and_permutations()
-> TestResult {
    let mut random = 0x8c67_4f3b_29a1_d5e7_u64;
    for trial in 0..1_024 {
        let axis = (next_random(&mut random) % 3) as usize;
        let exponent = (next_random(&mut random) % 101) as i32 - 50;
        let scale = 2.0_f32.powi(exponent);
        let distance = f64::from(scale) * 0.125;
        let mut vertices = Vec::with_capacity(12);
        let mut triangles = Vec::with_capacity(4);
        let mut expected_signs = Vec::with_capacity(12);
        for triangle_index in 0..4 {
            let winding_sign = if next_random(&mut random) & 1 == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            let reflection = if next_random(&mut random) & 1 == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            let expected_sign = winding_sign * reflection;
            let mut points = axis_triangle(
                axis,
                winding_sign,
                scale,
                triangle_index as f32 * scale * 4.0,
            );
            let reflected_axis = match axis {
                0 => 1,
                1 => 2,
                _ => 0,
            };
            for point in &mut points {
                point[reflected_axis] *= reflection;
            }
            let base = vertices.len() as u32;
            vertices.extend(points);
            expected_signs.extend([expected_sign; 3]);
            let triangle = match (next_random(&mut random) % 3) as usize {
                0 => [base, base + 1, base + 2],
                1 => [base + 1, base + 2, base],
                _ => [base + 2, base, base + 1],
            };
            triangles.push(triangle);
        }
        for index in (1..triangles.len()).rev() {
            let swap = (next_random(&mut random) as usize) % (index + 1);
            triangles.swap(index, swap);
        }
        let mesh = Mesh::new(vertices, triangles)?;
        let result = offset_mesh(
            &mesh,
            OffsetOperation::Surface { distance },
            unchecked_options(),
        )?;
        for (vertex_index, (output, (&source, &expected_sign))) in result
            .mesh
            .vertices()
            .iter()
            .zip(mesh.vertices().iter().zip(&expected_signs))
            .enumerate()
        {
            let mut expected = source;
            expected[axis] = (f64::from(source[axis]) + f64::from(expected_sign) * distance) as f32;
            assert_eq!(
                *output, expected,
                "axis oracle mismatch at trial {trial}, vertex {vertex_index}"
            );
        }
    }
    Ok(())
}

fn grid(width: usize, height: usize) -> Mesh {
    let vertices = (0..height)
        .flat_map(|y| (0..width).map(move |x| [x as f32 * 0.02, y as f32 * 0.02, 0.0]))
        .collect::<Vec<_>>();
    let mut triangles = Vec::with_capacity((width - 1) * (height - 1) * 2);
    for y in 0..height - 1 {
        for x in 0..width - 1 {
            let a = (y * width + x) as u32;
            let b = a + 1;
            let d = a + width as u32;
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

#[derive(Clone, Copy)]
struct Distribution {
    median: f64,
    p95: f64,
    p99: f64,
    mad: f64,
}

fn distribution(samples: &[Duration]) -> Distribution {
    let mut values = samples
        .iter()
        .map(|value| value.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    let median = values[values.len() / 2];
    let p95 = values[((values.len() as f64 * 0.95).ceil() as usize - 1).min(values.len() - 1)];
    let p99 = values[((values.len() as f64 * 0.99).ceil() as usize - 1).min(values.len() - 1)];
    let mut deviations = values
        .iter()
        .map(|value| (value - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    Distribution {
        median,
        p95,
        p99,
        mad: deviations[deviations.len() / 2],
    }
}

#[test]
#[ignore = "manual internal prepared-vs-cold exact-output A/B"]
fn benchmark_prepared_offset_against_cold_preparation() -> TestResult {
    let source = grid(96, 96);
    let options = MeshOffsetOptions {
        intersections: OffsetIntersectionPolicy::Unchecked,
        ..MeshOffsetOptions::default()
    };
    let prepared = PreparedMeshOffset::new(&source, options)?;
    let distances = [
        0.005, 0.007, 0.009, 0.011, 0.013, 0.015, 0.017, 0.019, 0.021, 0.023, 0.025,
    ];
    let mut warm_samples = Vec::with_capacity(11);
    let mut cold_samples = Vec::with_capacity(11);
    for distance in distances {
        let operation = OffsetOperation::Surface { distance };
        let warm_start = Instant::now();
        let warm = black_box(prepared.apply(operation)?);
        warm_samples.push(warm_start.elapsed());

        let cold_start = Instant::now();
        let cold = black_box(offset_mesh(&source, operation, options)?);
        cold_samples.push(cold_start.elapsed());

        assert_eq!(warm.mesh, cold.mesh);
        assert_eq!(warm.report, cold.report);
    }
    let warm = distribution(&warm_samples);
    let cold = distribution(&cold_samples);
    println!(
        "prepared surface offset: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
        warm.median, warm.p95, warm.p99, warm.mad
    );
    println!(
        "cold prepare+offset: median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms ratio={:.2}x",
        cold.median,
        cold.p95,
        cold.p99,
        cold.mad,
        cold.median / warm.median
    );
    Ok(())
}

#[test]
fn public_report_topology_type_remains_the_library_type() {
    let _: TopologyReport = quad().topology_report();
}
