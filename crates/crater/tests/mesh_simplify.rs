use std::time::Instant;

use approx::assert_relative_eq;
use crater::{
    Mesh, MeshAttributes, MeshSimplifyOptions, SimplifyBoundaryPolicy, SimplifyNonManifoldPolicy,
    SimplifyOrientationConflictPolicy, SimplifyStopReason, SimplifyTarget,
    SimplifyTriangleRemovalReason, primitives, simplify_mesh,
};

#[test]
fn qem_reduces_closed_surface_without_opening_or_reorienting_it() {
    let source = primitives::deformed_sphere(1.0, 24, 12).unwrap();
    let target = source.triangle_count() / 2;
    let result = simplify_mesh(&source, MeshSimplifyOptions::triangle_count(target)).unwrap();

    assert_eq!(result.mesh.triangle_count(), target);
    assert_eq!(
        result.report.achieved_triangle_count,
        result.mesh.triangle_count()
    );
    assert!(result.report.reached_target());
    assert!(result.report.topology_before.is_closed_manifold());
    assert!(result.report.topology_after.is_closed_manifold());
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
    assert_eq!(
        result.report.accepted_collapses * 2,
        source.triangle_count() - target
    );
    assert!(result.report.maximum_source_vertex_displacement > 0.0);
    assert!(result.report.rms_source_vertex_displacement > 0.0);
    assert!(
        relative_change(
            result.report.surface_area_before,
            result.report.surface_area_after
        ) < 0.08
    );
    assert!(
        relative_change(
            result.report.signed_volume_before.abs(),
            result.report.signed_volume_after.abs()
        ) < 0.08
    );
}

#[test]
fn equal_cost_collapses_prefer_short_edges_then_stable_source_ids() {
    let source = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let result = source
        .simplified(MeshSimplifyOptions {
            boundary: SimplifyBoundaryPolicy::Allow,
            ..MeshSimplifyOptions::triangle_count(1)
        })
        .unwrap();
    assert!(result.report.reached_target());
    assert_eq!(result.report.triangle_removals.len(), 1);
    let removed = &result.report.triangle_removals[0];
    assert_eq!(removed.source_triangle, 1);
    assert_eq!(
        removed.reason,
        SimplifyTriangleRemovalReason::CollapsedEdge {
            representative_edge: [0, 3],
        }
    );
    assert_eq!(result.report.output_triangle_sources, vec![0]);
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
}

#[test]
fn output_and_complete_provenance_are_deterministic() {
    let source = primitives::uv_sphere(1.0, 18, 9).unwrap();
    let options = MeshSimplifyOptions::triangle_ratio(0.6);
    let first = source.simplified(options).unwrap();
    let second = source.simplified(options).unwrap();

    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.report, second.report);
    assert_eq!(
        first.report.source_vertex_to_output.len(),
        source.vertex_count()
    );
    assert_eq!(
        first.report.source_triangle_to_output.len(),
        source.triangle_count()
    );
    assert_eq!(
        first.report.output_triangle_sources.len(),
        first.mesh.triangle_count()
    );
    for provenance in &first.report.vertex_provenance {
        let sum = provenance
            .contributions
            .iter()
            .map(|entry| entry.weight)
            .sum::<f64>();
        assert_relative_eq!(sum, 1.0, epsilon = 2.0e-12);
        assert!(
            provenance
                .source_vertices
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        );
        for &source_vertex in &provenance.source_vertices {
            assert_eq!(
                first.report.source_vertex_to_output[source_vertex as usize],
                Some(provenance.output_vertex)
            );
        }
    }
    assert_eq!(
        first.report.triangle_removals.len(),
        source.triangle_count() - first.mesh.triangle_count()
    );
}

#[test]
fn conservative_open_policy_preserves_the_indexed_boundary_polyline() {
    let source = grid(10, 1.0);
    let before_boundary_vertices = boundary_vertices(&source);
    let result = simplify_mesh(
        &source,
        MeshSimplifyOptions::triangle_count(source.triangle_count() - 20),
    )
    .unwrap();

    assert!(result.mesh.triangle_count() < source.triangle_count());
    assert_eq!(
        result.report.topology_after.boundary_edges,
        result.report.topology_before.boundary_edges
    );
    assert_eq!(result.report.accepted_boundary_collapses, 0);
    for vertex in before_boundary_vertices {
        let output = result.report.source_vertex_to_output[vertex as usize].unwrap();
        assert_eq!(
            result.mesh.vertices()[output as usize],
            source.vertices()[vertex as usize]
        );
    }
}

#[test]
fn allowing_boundary_collapse_is_explicit_and_reported() {
    let source = grid(4, 1.0);
    let mut options = MeshSimplifyOptions::triangle_count(source.triangle_count() - 1);
    options.boundary = SimplifyBoundaryPolicy::Allow;
    let result = simplify_mesh(&source, options).unwrap();

    assert!(result.report.reached_target());
    assert_eq!(result.report.accepted_boundary_collapses, 1);
    assert_eq!(result.mesh.triangle_count(), source.triangle_count() - 1);
    assert_eq!(
        result.report.topology_after.boundary_edges,
        result.report.topology_before.boundary_edges - 1
    );
}

#[test]
fn allowing_boundary_edges_does_not_allow_an_interior_boundary_chord() {
    // The interior divider is edge [0, 1], deliberately the lowest-ID edge.
    // Collapsing it removes the two middle facets and pinches the disk into two
    // triangles that meet at only one vertex.
    let source = Mesh::new(
        vec![
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        vec![[2, 0, 1], [2, 1, 3], [0, 4, 5], [0, 5, 1]],
    )
    .unwrap();
    let mut options = MeshSimplifyOptions::triangle_count(2);
    options.boundary = SimplifyBoundaryPolicy::Allow;
    let result = simplify_mesh(&source, options).unwrap();

    assert_eq!(result.mesh.triangle_count(), 2);
    assert_eq!(
        result.report.accepted_collapses,
        result.report.accepted_boundary_collapses
    );
    assert_eq!(result.report.topology_after.boundary_edges, 4);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
}

#[test]
fn non_manifold_soup_is_preserved_or_rejected_by_explicit_policy() {
    let source = three_facet_edge();
    let result = simplify_mesh(&source, MeshSimplifyOptions::triangle_count(1)).unwrap();

    assert_eq!(result.report.constraints.non_manifold_vertices, 2);
    assert_eq!(result.report.topology_before.non_manifold_edges, 1);
    assert_eq!(result.report.topology_after.non_manifold_edges, 1);
    assert_eq!(result.mesh, source);
    assert_eq!(
        result.report.stop_reason,
        SimplifyStopReason::NoLegalCollapse
    );

    let mut reject = MeshSimplifyOptions::triangle_count(1);
    reject.non_manifold = SimplifyNonManifoldPolicy::Reject;
    let error = simplify_mesh(&source, reject).unwrap_err();
    assert!(error.to_string().contains("non-manifold"));
}

#[test]
fn accepted_constraint_counters_overlap_for_affected_non_manifold_loci() {
    let source = three_facet_edge();
    let mut options = MeshSimplifyOptions::triangle_count(2);
    options.boundary = SimplifyBoundaryPolicy::Allow;
    options.non_manifold = SimplifyNonManifoldPolicy::Allow;
    let result = simplify_mesh(&source, options).unwrap();

    assert!(result.report.reached_target());
    assert_eq!(result.report.accepted_collapses, 1);
    assert_eq!(result.report.accepted_boundary_collapses, 1);
    assert_eq!(result.report.accepted_non_manifold_collapses, 1);
    assert_eq!(result.report.accepted_orientation_conflict_collapses, 0);
    assert_eq!(result.report.topology_before.non_manifold_edges, 1);
    assert_eq!(result.report.topology_after.non_manifold_edges, 0);
}

#[test]
fn orientation_conflict_is_preserved_or_rejected_without_repair() {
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
    let result = simplify_mesh(&source, MeshSimplifyOptions::triangle_count(1)).unwrap();
    assert_eq!(result.report.constraints.orientation_conflict_vertices, 2);
    assert_eq!(result.report.topology_after.orientation_conflicts, 1);
    assert_eq!(result.mesh, source);

    let mut reject = MeshSimplifyOptions::triangle_count(1);
    reject.orientation_conflicts = SimplifyOrientationConflictPolicy::Reject;
    let error = simplify_mesh(&source, reject).unwrap_err();
    assert!(error.to_string().contains("orientation conflict"));
}

#[test]
fn accepted_constraint_counters_overlap_for_affected_orientation_loci() {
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
    let mut options = MeshSimplifyOptions::triangle_count(1);
    options.boundary = SimplifyBoundaryPolicy::Allow;
    options.orientation_conflicts = SimplifyOrientationConflictPolicy::Allow;
    let result = simplify_mesh(&source, options).unwrap();

    assert!(result.report.reached_target());
    assert_eq!(result.report.accepted_collapses, 1);
    assert_eq!(result.report.accepted_boundary_collapses, 1);
    assert_eq!(result.report.accepted_non_manifold_collapses, 0);
    assert_eq!(result.report.accepted_orientation_conflict_collapses, 1);
    assert_eq!(result.report.topology_before.orientation_conflicts, 1);
    assert_eq!(result.report.topology_after.orientation_conflicts, 0);
}

#[test]
fn duplicate_facets_are_preserved_rejected_or_explicitly_allowed() {
    for second in [[0, 2, 1], [0, 1, 2]] {
        let source = duplicate_pair_with_closed_component(second);
        let target = source.triangle_count() - 2;

        let preserved =
            simplify_mesh(&source, MeshSimplifyOptions::triangle_count(target)).unwrap();
        assert!(preserved.report.reached_target());
        assert_eq!(preserved.report.constraints.non_manifold_vertices, 3);
        assert!(preserved.report.source_triangle_to_output[0].is_some());
        assert!(preserved.report.source_triangle_to_output[1].is_some());
        assert_eq!(preserved.report.accepted_non_manifold_collapses, 0);

        let mut reject = MeshSimplifyOptions::triangle_count(target);
        reject.non_manifold = SimplifyNonManifoldPolicy::Reject;
        assert!(
            simplify_mesh(&source, reject)
                .unwrap_err()
                .to_string()
                .contains("duplicate facet")
        );

        let mut allow = MeshSimplifyOptions::triangle_count(target);
        allow.non_manifold = SimplifyNonManifoldPolicy::Allow;
        let allowed = simplify_mesh(&source, allow).unwrap();
        assert!(allowed.report.reached_target());
        assert_eq!(allowed.report.source_triangle_to_output[0], None);
        assert_eq!(allowed.report.source_triangle_to_output[1], None);
        assert_eq!(allowed.report.accepted_non_manifold_collapses, 1);
    }
}

#[test]
fn indexed_duplicate_facets_without_coincident_vertices_remain_non_manifold() {
    let source = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 2, 1]],
    )
    .unwrap();
    let result = simplify_mesh(&source, MeshSimplifyOptions::triangle_count(1)).unwrap();
    assert_eq!(result.report.constraints.coincident_index_seam_vertices, 0);
    assert_eq!(result.report.constraints.non_manifold_vertices, 3);
    assert_eq!(result.mesh, source);
}

#[test]
fn material_and_coincident_index_seams_are_detected_and_held_fixed() {
    let source = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
        MeshAttributes {
            tex_coords_0: Some(vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
                [0.5, 0.0],
                [0.0, 0.0],
            ]),
            ..MeshAttributes::default()
        },
        Some(vec![3, 7]),
    )
    .unwrap();
    let result = simplify_mesh(&source, MeshSimplifyOptions::triangle_count(1)).unwrap();

    assert_eq!(result.report.constraints.coincident_index_seam_vertices, 4);
    assert_eq!(result.mesh, source);

    let material_source = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 3, 2]],
        MeshAttributes::default(),
        Some(vec![11, 22]),
    )
    .unwrap();
    let material = simplify_mesh(
        &material_source,
        MeshSimplifyOptions {
            target: SimplifyTarget::TriangleCount(1),
            boundary: SimplifyBoundaryPolicy::Allow,
            ..MeshSimplifyOptions::default()
        },
    )
    .unwrap();
    assert_eq!(material.report.constraints.material_seam_vertices, 2);
    assert_eq!(material.mesh, material_source);
}

#[test]
fn every_present_channel_and_triangle_material_stays_aligned() {
    let geometry = primitives::uv_sphere(1.0, 20, 10).unwrap();
    let normals = geometry
        .vertices()
        .iter()
        .map(|position| {
            let length =
                (position[0] * position[0] + position[1] * position[1] + position[2] * position[2])
                    .sqrt();
            [
                position[0] / length,
                position[1] / length,
                position[2] / length,
            ]
        })
        .collect::<Vec<_>>();
    let source = Mesh::new_with_attributes(
        geometry.vertices().to_vec(),
        geometry.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; geometry.vertex_count()]),
            tex_coords_0: Some(vec![[0.25, 0.75]; geometry.vertex_count()]),
            colors_0: Some(vec![[1.0, 0.4, 0.1, 1.0]; geometry.vertex_count()]),
        },
        Some(vec![9; geometry.triangle_count()]),
    )
    .unwrap();
    let result = simplify_mesh(
        &source,
        MeshSimplifyOptions::triangle_count(source.triangle_count() / 2),
    )
    .unwrap();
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
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert_relative_eq!(length, 1.0, epsilon = 2.0e-5);
    }
    assert!(
        result
            .mesh
            .triangle_materials()
            .unwrap()
            .iter()
            .all(|&material| material == 9)
    );
}

#[test]
fn affine_provenance_reconstructs_channels_after_multiple_collapses() {
    let geometry = primitives::deformed_sphere(1.0, 20, 10).unwrap();
    let mut normals = Vec::with_capacity(geometry.vertex_count());
    let mut tangents = Vec::with_capacity(geometry.vertex_count());
    let mut tex_coords = Vec::with_capacity(geometry.vertex_count());
    let mut colors = Vec::with_capacity(geometry.vertex_count());
    for (index, &position) in geometry.vertices().iter().enumerate() {
        let phase = index as f32;
        normals.push([
            position[0] + 0.13 * (phase * 0.7).sin(),
            position[1] - 0.11 * (phase * 0.3).cos(),
            position[2] + 0.07 * (phase * 0.5).sin(),
        ]);
        tangents.push([
            0.4 + position[1],
            -0.2 + position[2],
            0.1 - position[0],
            match index % 3 {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            },
        ]);
        tex_coords.push([index as f32 / geometry.vertex_count() as f32, position[2]]);
        colors.push([
            (index % 5) as f32 / 4.0,
            (index % 7) as f32 / 6.0,
            (index % 11) as f32 / 10.0,
            1.0,
        ]);
    }
    let source = Mesh::new_with_attributes(
        geometry.vertices().to_vec(),
        geometry.triangles().to_vec(),
        MeshAttributes {
            normals: Some(normals.clone()),
            tangents: Some(tangents.clone()),
            tex_coords_0: Some(tex_coords.clone()),
            colors_0: Some(colors.clone()),
        },
        None,
    )
    .unwrap();
    let result = simplify_mesh(
        &source,
        MeshSimplifyOptions::triangle_count(source.triangle_count() / 3),
    )
    .unwrap();
    assert!(
        result
            .report
            .vertex_provenance
            .iter()
            .any(|entry| entry.source_vertices.len() >= 3 && entry.contributions.len() >= 3),
        "fixture must exercise a flattened 2+ collapse provenance tree"
    );

    let output = result.mesh.attributes();
    for provenance in &result.report.vertex_provenance {
        let output_vertex = provenance.output_vertex as usize;
        let mut raw_normal = [0.0_f64; 3];
        let mut raw_tangent = [0.0_f64; 4];
        let mut raw_uv = [0.0_f64; 2];
        let mut raw_color = [0.0_f64; 4];
        for contribution in &provenance.contributions {
            let source_vertex = contribution.source_vertex as usize;
            for axis in 0..3 {
                raw_normal[axis] += contribution.weight * f64::from(normals[source_vertex][axis]);
            }
            for axis in 0..4 {
                raw_tangent[axis] += contribution.weight * f64::from(tangents[source_vertex][axis]);
                raw_color[axis] += contribution.weight * f64::from(colors[source_vertex][axis]);
            }
            for axis in 0..2 {
                raw_uv[axis] += contribution.weight * f64::from(tex_coords[source_vertex][axis]);
            }
        }
        let expected_normal = normalized3(raw_normal);
        let tangent_direction = normalized3([raw_tangent[0], raw_tangent[1], raw_tangent[2]]);
        let expected_tangent = [
            tangent_direction[0],
            tangent_direction[1],
            tangent_direction[2],
            if raw_tangent[3] < 0.0 { -1.0 } else { 1.0 },
        ];
        assert_array_close(
            output.normals.as_ref().unwrap()[output_vertex],
            expected_normal,
        );
        assert_array_close(
            output.tangents.as_ref().unwrap()[output_vertex],
            expected_tangent,
        );
        assert_array_close(
            output.tex_coords_0.as_ref().unwrap()[output_vertex],
            raw_uv.map(|value| value as f32),
        );
        assert_array_close(
            output.colors_0.as_ref().unwrap()[output_vertex],
            raw_color.map(|value| value as f32),
        );
    }

    let zero_source = Mesh::new_with_attributes(
        geometry.vertices().to_vec(),
        geometry.triangles().to_vec(),
        MeshAttributes {
            normals: Some(vec![[0.0; 3]; geometry.vertex_count()]),
            tangents: Some(vec![[0.0; 4]; geometry.vertex_count()]),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap();
    let zero = simplify_mesh(
        &zero_source,
        MeshSimplifyOptions::triangle_count(zero_source.triangle_count() / 2),
    )
    .unwrap();
    assert!(
        zero.mesh
            .attributes()
            .normals
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| *value == [0.0; 3])
    );
    assert!(
        zero.mesh
            .attributes()
            .tangents
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| *value == [0.0, 0.0, 0.0, 1.0])
    );
}

#[test]
fn tiny_nonzero_direction_channels_normalize_only_at_output() {
    let geometry = primitives::cube(1.0).unwrap();
    let source = Mesh::new_with_attributes(
        geometry.vertices().to_vec(),
        geometry.triangles().to_vec(),
        MeshAttributes {
            normals: Some(vec![[1.0e-20, 0.0, 0.0]; geometry.vertex_count()]),
            tangents: Some(vec![[0.0, 1.0e-20, 0.0, 0.0]; geometry.vertex_count()]),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap();
    let result = simplify_mesh(
        &source,
        MeshSimplifyOptions::triangle_count(source.triangle_count()),
    )
    .unwrap();
    assert!(
        result
            .mesh
            .attributes()
            .normals
            .as_ref()
            .unwrap()
            .iter()
            .all(|normal| *normal == [1.0, 0.0, 0.0])
    );
    assert!(
        result
            .mesh
            .attributes()
            .tangents
            .as_ref()
            .unwrap()
            .iter()
            .all(|tangent| *tangent == [0.0, 1.0, 0.0, 1.0])
    );
}

#[test]
fn invalid_targets_and_quality_limits_are_rejected() {
    let source = primitives::cube(1.0).unwrap();
    let error = simplify_mesh(&source, MeshSimplifyOptions::triangle_count(0)).unwrap_err();
    assert!(error.to_string().contains("target triangle count"));

    let invalid = MeshSimplifyOptions {
        maximum_normal_deviation_radians: f64::NAN,
        ..MeshSimplifyOptions::default()
    };
    assert!(simplify_mesh(&source, invalid).is_err());

    let invalid = MeshSimplifyOptions {
        maximum_quadric_error: Some(-1.0),
        ..MeshSimplifyOptions::default()
    };
    assert!(simplify_mesh(&source, invalid).is_err());
}

#[test]
fn zero_quadric_budget_stops_before_curved_surface_damage() {
    let source = primitives::deformed_sphere(1.0, 16, 8).unwrap();
    let mut options = MeshSimplifyOptions::triangle_count(source.triangle_count() / 2);
    options.maximum_quadric_error = Some(0.0);
    let result = simplify_mesh(&source, options).unwrap();

    assert_eq!(
        result.report.stop_reason,
        SimplifyStopReason::MaximumQuadricError
    );
    assert_eq!(result.report.accepted_collapses, 0);
    assert_eq!(result.mesh, source);
}

#[test]
fn geometric_degeneracy_guards_are_coordinate_scale_invariant() {
    let unit = primitives::deformed_sphere(1.0, 16, 8).unwrap();
    let target = unit.triangle_count() / 2;
    // These spans cross the old absolute 1e-30 cross-product threshold while
    // remaining within TopologyReport's f32 diagnostic range.
    for scale in [1.0e-8_f32, 1.0e8_f32] {
        let scaled = Mesh::new(
            unit.vertices()
                .iter()
                .map(|position| position.map(|component| component * scale))
                .collect(),
            unit.triangles().to_vec(),
        )
        .unwrap();
        let result = simplify_mesh(&scaled, MeshSimplifyOptions::triangle_count(target)).unwrap();
        assert_eq!(result.mesh.triangle_count(), target);
        assert!(
            result.report.topology_after.is_closed_manifold(),
            "scale={scale:?}, topology={:?}",
            result.report.topology_after
        );
        assert_eq!(result.report.constraints.degenerate_facet_vertices, 0);
    }
}

#[test]
#[ignore = "manual alternating 11-sample pipeline-amortization benchmark"]
fn single_call_pipeline_vs_repeated_full_pipeline_rebuild() {
    let source = primitives::deformed_sphere(1.0, 24, 12).unwrap();
    let target = source.triangle_count() - 120;

    let accepted_one_shot_ms = time_ms(|| {
        simplify_mesh(&source, MeshSimplifyOptions::triangle_count(target))
            .unwrap()
            .mesh
    });
    let reference_first_run_ms =
        time_ms(|| repeated_full_pipeline_rebuild_to_target(&source, target));
    let accepted_probe =
        simplify_mesh(&source, MeshSimplifyOptions::triangle_count(target)).unwrap();
    let reference_probe = repeated_full_pipeline_rebuild_to_target(&source, target);
    validate_benchmark_quality(&source, &accepted_probe.mesh, target);
    validate_benchmark_quality(&source, &reference_probe, target);

    let mut accepted_ms = Vec::with_capacity(11);
    let mut reference_ms = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample % 2 == 0 {
            reference_ms.push(time_ms(|| {
                repeated_full_pipeline_rebuild_to_target(&source, target)
            }));
            accepted_ms.push(time_ms(|| {
                simplify_mesh(&source, MeshSimplifyOptions::triangle_count(target))
                    .unwrap()
                    .mesh
            }));
        } else {
            accepted_ms.push(time_ms(|| {
                simplify_mesh(&source, MeshSimplifyOptions::triangle_count(target))
                    .unwrap()
                    .mesh
            }));
            reference_ms.push(time_ms(|| {
                repeated_full_pipeline_rebuild_to_target(&source, target)
            }));
        }
    }
    let accepted = distribution(&accepted_ms);
    let reference = distribution(&reference_ms);
    // This compares setup/state amortization across public calls. It is not an
    // isolated scheduler benchmark or an external-simplifier comparison.
    eprintln!(
        "single-call full pipeline: one-shot={:.3}ms median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms; repeated full-pipeline rebuild (one public call per collapse; no cross-collapse state reuse): first-run={:.3}ms median={:.3}ms p95={:.3}ms p99={:.3}ms MAD={:.3}ms",
        accepted_one_shot_ms,
        accepted.median,
        accepted.p95,
        accepted.p99,
        accepted.mad,
        reference_first_run_ms,
        reference.median,
        reference.p95,
        reference.p99,
        reference.mad,
    );
}

fn grid(cells: usize, size: f32) -> Mesh {
    let stride = cells + 1;
    let mut vertices = Vec::with_capacity(stride * stride);
    for y in 0..=cells {
        for x in 0..=cells {
            vertices.push([
                size * x as f32 / cells as f32,
                size * y as f32 / cells as f32,
                0.0,
            ]);
        }
    }
    let mut triangles = Vec::with_capacity(cells * cells * 2);
    for y in 0..cells {
        for x in 0..cells {
            let a = (y * stride + x) as u32;
            let b = a + 1;
            let d = ((y + 1) * stride + x) as u32;
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn boundary_vertices(mesh: &Mesh) -> Vec<u32> {
    let cells = ((mesh.vertex_count() as f64).sqrt() as usize) - 1;
    let stride = cells + 1;
    (0..mesh.vertex_count())
        .filter(|&index| {
            let x = index % stride;
            let y = index / stride;
            x == 0 || y == 0 || x == cells || y == cells
        })
        .map(|index| index as u32)
        .collect()
}

fn three_facet_edge() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap()
}

fn duplicate_pair_with_closed_component(second: [u32; 3]) -> Mesh {
    let closed = primitives::deformed_sphere(1.0, 12, 6).unwrap();
    let mut vertices = vec![[-5.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [-5.0, 1.0, 0.0]];
    vertices.extend(
        closed
            .vertices()
            .iter()
            .map(|position| [position[0] + 5.0, position[1], position[2]]),
    );
    let mut triangles = vec![[0, 1, 2], second];
    triangles.extend(
        closed
            .triangles()
            .iter()
            .map(|triangle| triangle.map(|vertex| vertex + 3)),
    );
    Mesh::new(vertices, triangles).unwrap()
}

fn normalized3(value: [f64; 3]) -> [f32; 3] {
    let scale = value
        .iter()
        .map(|component| component.abs())
        .fold(0.0_f64, f64::max);
    if scale > 0.0 {
        let scaled = value.map(|component| component / scale);
        let inverse_length = scaled
            .iter()
            .map(|component| component * component)
            .sum::<f64>()
            .sqrt()
            .recip();
        scaled.map(|component| (component * inverse_length) as f32)
    } else {
        [0.0; 3]
    }
}

fn assert_array_close<const N: usize>(actual: [f32; N], expected: [f32; N]) {
    for axis in 0..N {
        assert_relative_eq!(actual[axis], expected[axis], epsilon = 5.0e-5);
    }
}

fn relative_change(reference: f64, value: f64) -> f64 {
    (reference - value).abs() / reference.abs().max(1.0e-12)
}

fn repeated_full_pipeline_rebuild_to_target(source: &Mesh, target: usize) -> Mesh {
    let mut current = source.clone();
    while current.triangle_count() > target {
        let next = current.triangle_count().saturating_sub(2).max(target);
        let result = simplify_mesh(&current, MeshSimplifyOptions::triangle_count(next)).unwrap();
        if result.mesh.triangle_count() == current.triangle_count() {
            break;
        }
        current = result.mesh;
    }
    current
}

fn validate_benchmark_quality(source: &Mesh, output: &Mesh, target: usize) {
    assert_eq!(output.triangle_count(), target);
    assert!(output.topology_report().is_closed_manifold());
    let source_topology = source.topology_report();
    let output_topology = output.topology_report();
    assert!(
        relative_change(
            source_topology.signed_volume.abs(),
            output_topology.signed_volume.abs()
        ) < 0.10
    );
}

fn time_ms<T>(operation: impl FnOnce() -> T) -> f64 {
    let start = Instant::now();
    std::hint::black_box(operation());
    start.elapsed().as_secs_f64() * 1_000.0
}

#[derive(Clone, Copy)]
struct Distribution {
    median: f64,
    p95: f64,
    p99: f64,
    mad: f64,
}

fn distribution(samples: &[f64]) -> Distribution {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = percentile(&sorted, 0.50);
    let p95 = percentile(&sorted, 0.95);
    let p99 = percentile(&sorted, 0.99);
    let mut deviations = sorted
        .iter()
        .map(|value| (value - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    Distribution {
        median,
        p95,
        p99,
        mad: percentile(&deviations, 0.50),
    }
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * fraction).ceil() as usize;
    sorted[index]
}
