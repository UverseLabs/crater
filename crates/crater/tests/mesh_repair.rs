//! Standalone contracts for topology-explicit mesh repair.

pub use crater::{
    DegenerateFacePolicy, DuplicateFacePolicy, Error, Mesh, MeshAttributes, MeshCleanupOptions,
    TopologyReport, VertexWeld, WeldAttributePolicy, cleanup_mesh_geometry,
};

#[allow(dead_code)]
#[path = "../src/screen_env.rs"]
mod screen_env;

#[allow(dead_code)]
#[path = "../src/repair.rs"]
mod repair;

use std::hint::black_box;
use std::time::{Duration, Instant};

use repair::{
    BoundaryStitchPolicy, BoundaryStitchStatus, DuplicateFacetPolicy, HoleFillOutcome,
    HoleFillPolicy, HoleMaterialPolicy, HoleSkipReason, InputDefectPolicy, MeshRepairOptions,
    RepairError, RepairResourceLimits, SelfContactKind, SelfIntersectionContact,
    SelfIntersectionDiagnosisStatus, SelfIntersectionPlanAction, SelfIntersectionPolicy,
    UnfillableHolePolicy, diagnose_mesh_repair, diagnose_mesh_repair_reference_for_test,
    orient2_f32_for_test, orient3_f32_for_test, repair_mesh,
};

fn fill_options() -> MeshRepairOptions {
    MeshRepairOptions {
        hole_fill: HoleFillPolicy::PlanarEarClipping {
            max_edges_per_hole: 256,
            material: HoleMaterialPolicy::MajorityBoundary,
            unfillable: UnfillableHolePolicy::Reject,
        },
        ..MeshRepairOptions::default()
    }
}

#[test]
fn conservative_defaults_preserve_a_closed_mesh_and_certify_only_proven_claims() {
    let mesh = crater::primitives::cube(2.0).unwrap();
    let result = repair_mesh(&mesh, MeshRepairOptions::default()).unwrap();

    assert_eq!(result.mesh, mesh);
    assert_eq!(
        diagnose_mesh_repair(
            &mesh,
            SelfIntersectionPolicy::Diagnose,
            RepairResourceLimits::default()
        )
        .unwrap(),
        result.report.before
    );
    assert_eq!(result.report.before, result.report.after);
    assert!(result.report.boundary_stitches.is_empty());
    assert!(result.report.hole_fills.is_empty());
    assert!(result.report.certification.local_topology_checked);
    assert!(result.report.certification.globally_self_intersection_free);
    assert!(result.report.certification.closed_oriented_two_manifold);
    assert_eq!(result.report.vertex_provenance.len(), mesh.vertex_count());
    assert_eq!(
        result.report.triangle_provenance.len(),
        mesh.triangle_count()
    );
}

#[test]
fn exactly_planar_cube_hole_is_filled_with_attributes_material_and_full_provenance() {
    let source = cube_without_positive_z_face(true);
    let first = repair_mesh(&source, fill_options()).unwrap();
    let second = repair_mesh(&source, fill_options()).unwrap();

    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.report, second.report);
    assert_eq!(first.report.before.topology.boundary_edges, 4);
    assert_eq!(first.report.after.topology.boundary_edges, 0);
    assert_eq!(first.report.after.topology.non_manifold_edges, 0);
    assert_eq!(first.report.after.topology.orientation_conflicts, 0);
    assert_eq!(first.report.after.topology.degenerate_triangles, 0);
    assert!(first.report.certification.closed_oriented_two_manifold);
    assert_eq!(first.mesh.triangle_count(), 12);
    assert_eq!(first.mesh.attributes().normals.as_ref().unwrap().len(), 8);
    assert_eq!(first.mesh.attributes().tangents.as_ref().unwrap().len(), 8);
    assert_eq!(
        first.mesh.attributes().tex_coords_0.as_ref().unwrap().len(),
        8
    );
    assert_eq!(first.mesh.attributes().colors_0.as_ref().unwrap().len(), 8);
    assert_eq!(first.mesh.triangle_materials().unwrap().len(), 12);
    assert!(
        first
            .mesh
            .triangle_materials()
            .unwrap()
            .iter()
            .all(|&material| material == 7)
    );
    let outputs = match &first.report.hole_fills[0].outcome {
        HoleFillOutcome::Filled { output_triangles } => output_triangles,
        other => panic!("unexpected cap outcome {other:?}"),
    };
    assert_eq!(outputs.len(), 2);
    for &output in outputs {
        match &first.report.triangle_provenance[output as usize].origin {
            repair::RepairTriangleOrigin::HoleFill {
                source_boundary_triangles,
                ..
            } => assert_eq!(source_boundary_triangles.len(), 4),
            other => panic!("unexpected cap provenance {other:?}"),
        }
    }
    assert!(
        first
            .report
            .source_triangle_outputs
            .iter()
            .all(|outputs| !outputs.is_empty())
    );
}

#[test]
fn concave_planar_hole_uses_deterministic_exact_ear_clipping() {
    let mesh = concave_prism_without_top();
    let result = repair_mesh(&mesh, fill_options()).unwrap();
    assert_eq!(result.report.before.topology.boundary_edges, 6);
    assert_eq!(result.report.after.topology.boundary_edges, 0);
    assert_eq!(result.report.after.topology.non_manifold_edges, 0);
    assert_eq!(result.report.after.topology.orientation_conflicts, 0);
    let output_triangles = match &result.report.hole_fills[0].outcome {
        HoleFillOutcome::Filled { output_triangles } => output_triangles,
        outcome => panic!("unexpected concave cap outcome {outcome:?}"),
    };
    assert_eq!(output_triangles.len(), 4);
    assert!(result.report.certification.closed_oriented_two_manifold);
}

#[test]
fn nonplanar_and_self_crossing_loops_are_preserved_or_rejected_explicitly() {
    let mut vertices = cube_vertices();
    vertices[6][2] += 0.25;
    let nonplanar = Mesh::new(vertices, cube_without_positive_z_triangles()).unwrap();
    let preserved = repair_mesh(
        &nonplanar,
        MeshRepairOptions {
            hole_fill: HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: 16,
                material: HoleMaterialPolicy::MajorityBoundary,
                unfillable: UnfillableHolePolicy::Preserve,
            },
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(preserved.mesh, nonplanar);
    assert_eq!(
        preserved.report.hole_fills[0].outcome,
        HoleFillOutcome::Skipped(HoleSkipReason::NonPlanar)
    );

    let rejected = repair_mesh(&nonplanar, fill_options()).unwrap_err();
    assert_eq!(
        rejected,
        RepairError::UnfillableHole {
            loop_index: 0,
            reason: HoleSkipReason::NonPlanar,
        }
    );

    // Four source facets form an oriented fan whose geometric boundary is a
    // bow tie. Exact segment signs prevent an invalid cap.
    let bow_tie = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
    )
    .unwrap();
    let bow_result = repair_mesh(
        &bow_tie,
        MeshRepairOptions {
            hole_fill: HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: 16,
                material: HoleMaterialPolicy::MajorityBoundary,
                unfillable: UnfillableHolePolicy::Preserve,
            },
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        bow_result.report.hole_fills[0].outcome,
        HoleFillOutcome::Skipped(HoleSkipReason::SelfIntersectingPolygon)
    );
}

#[test]
fn planar_cap_that_would_create_a_new_self_overlap_is_not_returned() {
    let source = cube_without_positive_z_face(false);
    let mut vertices = source.vertices().to_vec();
    vertices.extend([[-0.25, -0.25, 1.0], [0.25, -0.25, 1.0], [0.0, 0.25, 1.0]]);
    let mut triangles = source.triangles().to_vec();
    triangles.push([8, 9, 10]);
    let obstructed = Mesh::new(vertices, triangles).unwrap();
    let result = repair_mesh(
        &obstructed,
        MeshRepairOptions {
            hole_fill: HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: 16,
                material: HoleMaterialPolicy::MajorityBoundary,
                unfillable: UnfillableHolePolicy::Preserve,
            },
            ..MeshRepairOptions::default()
        },
    );
    assert!(matches!(
        result,
        Err(RepairError::InvalidOutput(message))
            if message.contains("actionable self-contact")
    ));

    // An unrelated preserved zero-area facet makes the global diagnosis
    // incomplete, but diagnosis remains exhaustive for the nondegenerate cap
    // and obstruction. It must not bypass the mutation non-regression gate.
    let mut vertices = obstructed.vertices().to_vec();
    vertices.extend([[10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [12.0, 10.0, 10.0]]);
    let mut triangles = obstructed.triangles().to_vec();
    triangles.push([11, 12, 13]);
    let obstructed_with_remote_degenerate = Mesh::new(vertices, triangles).unwrap();
    let incomplete_result = repair_mesh(
        &obstructed_with_remote_degenerate,
        MeshRepairOptions {
            hole_fill: HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: 16,
                material: HoleMaterialPolicy::MajorityBoundary,
                unfillable: UnfillableHolePolicy::Preserve,
            },
            ..MeshRepairOptions::default()
        },
    );
    assert!(matches!(
        incomplete_result,
        Err(RepairError::InvalidOutput(message))
            if message.contains("actionable self-contact")
    ));
}

#[test]
fn complete_exact_loop_stitching_averages_channels_and_retains_all_sources() {
    let mesh = duplicate_opposite_triangles(0.0);
    let result = repair_mesh(
        &mesh,
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
            self_intersections: SelfIntersectionPolicy::Diagnose,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.boundary_stitches.len(), 1);
    assert_eq!(result.report.before.topology.boundary_edges, 6);
    assert_eq!(result.report.after.topology.boundary_edges, 0);
    assert_eq!(result.mesh.vertex_count(), 3);
    assert_eq!(result.report.vertex_provenance.len(), 3);
    assert!(result.report.vertex_provenance.iter().all(|provenance| {
        provenance.contributions.len() == 2
            && (provenance
                .contributions
                .iter()
                .map(|entry| entry.weight)
                .sum::<f64>()
                - 1.0)
                .abs()
                < 1.0e-12
    }));
    assert!(
        result
            .report
            .source_vertex_outputs
            .iter()
            .all(|outputs| outputs.len() == 1)
    );
    assert!(!result.report.certification.closed_oriented_two_manifold);
    assert_eq!(result.report.after.duplicate_facets.len(), 1);
}

#[test]
fn tolerance_stitch_is_opt_in_and_whole_loop_certified() {
    let mesh = open_bipyramid_with_seam(1.0e-4);
    let exact = repair_mesh(
        &mesh,
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::ExactCoincidentLoops,
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert!(exact.report.boundary_stitches.is_empty());
    assert_eq!(
        exact.report.boundary_stitch_status,
        BoundaryStitchStatus::NoCompleteLoopPair
    );

    let stitched = repair_mesh(
        &mesh,
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::WithinDistance {
                max_distance: 2.0e-4,
            },
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(stitched.report.boundary_stitches.len(), 1);
    assert_eq!(
        stitched.report.boundary_stitch_status,
        BoundaryStitchStatus::Accepted
    );
    assert_eq!(stitched.report.after.topology.boundary_edges, 0);
    assert!(stitched.report.boundary_stitches[0].maximum_distance <= 2.0e-4);
    assert!(
        !stitched
            .report
            .certification
            .globally_self_intersection_free
    );
    let untouched_apex = stitched.report.source_vertex_outputs[3][0] as usize;
    assert_eq!(
        stitched.mesh.attributes().normals.as_ref().unwrap()[untouched_apex],
        [2.0, 0.0, 0.0]
    );
    assert_eq!(
        stitched.mesh.attributes().tangents.as_ref().unwrap()[untouched_apex],
        [2.0, 0.0, 0.0, -1.0]
    );
}

#[test]
fn stitch_that_would_create_a_duplicate_facet_is_reported_as_rejected() {
    let mesh = duplicate_opposite_triangles(1.0e-4);
    let result = repair_mesh(
        &mesh,
        MeshRepairOptions {
            boundary_stitch: BoundaryStitchPolicy::WithinDistance {
                max_distance: 2.0e-4,
            },
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.mesh, mesh);
    assert!(result.report.boundary_stitches.is_empty());
    assert_eq!(
        result.report.boundary_stitch_status,
        BoundaryStitchStatus::RejectedLocalTopologyCertificate
    );
}

#[test]
fn duplicate_removal_is_the_only_certified_overlap_deletion_and_is_auditable() {
    let mesh = duplicate_opposite_triangles(0.0);
    let result = repair_mesh(
        &mesh,
        MeshRepairOptions {
            duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
            self_intersections: SelfIntersectionPolicy::Diagnose,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.mesh.triangle_count(), 1);
    assert_eq!(result.report.removed_duplicate_facets.len(), 1);
    assert!(result.report.source_triangle_outputs[1].is_empty());
    assert!(result.report.self_intersection_plan.iter().any(|entry| {
        matches!(
            entry.action,
            SelfIntersectionPlanAction::RemoveDuplicateFacet {
                duplicate_triangle: 1
            }
        )
    }));

    let rejected = repair_mesh(
        &mesh,
        MeshRepairOptions {
            duplicate_facets: DuplicateFacetPolicy::Reject,
            ..MeshRepairOptions::default()
        },
    );
    assert!(matches!(
        rejected,
        Err(RepairError::RejectedInputDefect {
            defect: "duplicate facet",
            count: 1
        })
    ));
}

#[test]
fn hole_provenance_remains_in_original_id_space_after_duplicate_compaction() {
    let source = cube_without_positive_z_face(false);
    let mut triangles = Vec::new();
    triangles.push(source.triangles()[0]);
    triangles.push(source.triangles()[0]);
    triangles.extend_from_slice(&source.triangles()[1..]);
    let duplicated = Mesh::new(source.vertices().to_vec(), triangles).unwrap();
    let result = repair_mesh(
        &duplicated,
        MeshRepairOptions {
            duplicate_facets: DuplicateFacetPolicy::RemoveCertified,
            ..fill_options()
        },
    )
    .unwrap();
    assert!(result.report.source_triangle_outputs[1].is_empty());
    let cap_sources = &result.report.hole_fills[0].source_boundary_triangles;
    assert!(!cap_sources.contains(&1));
    for &source_triangle in cap_sources {
        assert!(source_triangle < duplicated.triangle_count() as u32);
        assert!(
            result.report.source_triangle_outputs[source_triangle as usize].len() >= 2,
            "boundary source should retain itself and at least one cap descendant"
        );
    }
}

#[test]
fn proper_self_crossing_is_diagnosed_planned_and_optionally_rejected() {
    let mesh = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.5, -1.0],
            [0.0, -0.5, 1.0],
            [0.0, 0.75, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let diagnosed = repair_mesh(&mesh, MeshRepairOptions::default()).unwrap();
    assert_eq!(
        diagnosed.report.after.self_intersections.actionable_count(),
        1
    );
    assert_eq!(
        diagnosed.report.after.self_intersections.contacts[0].kind,
        SelfContactKind::ProperCrossing
    );
    assert_eq!(
        diagnosed.report.self_intersection_plan[0].action,
        SelfIntersectionPlanAction::RequiresSurfaceArrangement
    );
    assert!(
        !diagnosed
            .report
            .certification
            .globally_self_intersection_free
    );

    let rejected = repair_mesh(
        &mesh,
        MeshRepairOptions {
            self_intersections: SelfIntersectionPolicy::Reject,
            ..MeshRepairOptions::default()
        },
    );
    assert_eq!(
        rejected.unwrap_err(),
        RepairError::SelfIntersections { count: 1 }
    );
}

#[test]
fn coplanar_area_overlap_and_shared_topology_contact_are_distinguished() {
    let overlap = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.5, 0.5, 0.0],
            [2.5, 0.5, 0.0],
            [0.5, 2.5, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let overlap_result = repair_mesh(&overlap, MeshRepairOptions::default()).unwrap();
    let contact = overlap_result.report.after.self_intersections.contacts[0];
    assert_eq!(contact.kind, SelfContactKind::CoplanarAreaOverlap);
    assert_eq!(
        overlap_result
            .report
            .after
            .self_intersections
            .actionable_count(),
        1
    );

    let shared_edge = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 0, 3]],
    )
    .unwrap();
    let shared_result = repair_mesh(&shared_edge, MeshRepairOptions::default()).unwrap();
    assert!(
        shared_result
            .report
            .after
            .self_intersections
            .shared_topology_contacts_ignored
            > 0
    );
    assert!(
        shared_result
            .report
            .after
            .self_intersections
            .contacts
            .is_empty()
    );

    // A positive-area contained triangle can have every vertex on the outer
    // boundary, so strict vertex inclusion and proper edge crossings alone
    // are not a complete overlap test.
    let nested_shared_vertex = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
    .unwrap();
    let nested_shared_result =
        repair_mesh(&nested_shared_vertex, MeshRepairOptions::default()).unwrap();
    assert_eq!(
        nested_shared_result
            .report
            .after
            .self_intersections
            .contacts[0]
            .kind,
        SelfContactKind::CoplanarAreaOverlap
    );
    assert_eq!(
        nested_shared_result
            .report
            .after
            .self_intersections
            .actionable_count(),
        1
    );

    let nested_distinct_indices = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let nested_distinct_result =
        repair_mesh(&nested_distinct_indices, MeshRepairOptions::default()).unwrap();
    assert_eq!(
        nested_distinct_result
            .report
            .after
            .self_intersections
            .contacts[0]
            .kind,
        SelfContactKind::CoplanarAreaOverlap
    );

    // The only edge/edge overlaps here are collinear boundary segments and
    // point contacts, yet the common interior still has positive area.
    let collinear_boundary_containment = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let collinear_result = repair_mesh(
        &collinear_boundary_containment,
        MeshRepairOptions::default(),
    )
    .unwrap();
    assert_eq!(
        collinear_result.report.after.self_intersections.contacts[0].kind,
        SelfContactKind::CoplanarAreaOverlap
    );
}

#[test]
fn boundary_contact_is_ignored_only_when_confined_to_shared_indexed_topology() {
    let extended_past_shared_vertex = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
    .unwrap();
    let extended_result =
        repair_mesh(&extended_past_shared_vertex, MeshRepairOptions::default()).unwrap();
    assert_eq!(
        extended_result.report.after.self_intersections.contacts,
        vec![SelfIntersectionContact {
            triangle_a: 0,
            triangle_b: 1,
            kind: SelfContactKind::BoundaryOnlyContact,
            shared_vertices: 1,
        }]
    );
    assert_eq!(
        extended_result
            .report
            .after
            .self_intersections
            .shared_topology_contacts_ignored,
        0
    );

    let confined_to_shared_vertex = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
    .unwrap();
    let confined_result =
        repair_mesh(&confined_to_shared_vertex, MeshRepairOptions::default()).unwrap();
    assert_eq!(
        confined_result
            .report
            .after
            .self_intersections
            .shared_topology_contacts_ignored,
        1
    );
    assert!(
        confined_result
            .report
            .after
            .self_intersections
            .contacts
            .is_empty()
    );
}

#[test]
fn candidate_pairs_overlap_on_every_axis() {
    let x_overlapping_y_separated = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 10.0, 0.0],
            [2.0, 10.0, 0.0],
            [1.0, 11.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let limited = repair_mesh(
        &x_overlapping_y_separated,
        MeshRepairOptions {
            limits: RepairResourceLimits {
                max_candidate_pairs: 0,
                ..RepairResourceLimits::default()
            },
            ..MeshRepairOptions::default()
        },
    );
    // Overlapping in x only: no candidate pair, so even a zero limit holds.
    let diagnostics = limited.unwrap().report.before.self_intersections;
    assert_eq!(diagnostics.broad_phase_candidates, 0);
    assert_eq!(diagnostics.exact_narrow_phase_tests, 0);
}

#[test]
fn preserved_degenerate_facets_make_surface_contact_diagnosis_explicitly_incomplete() {
    let contained_line_vertices = vec![
        [0.25, 0.25, 0.0],
        [0.75, 0.25, 0.0],
        [0.5, 0.25, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let outside_vertical_line_vertices = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.9, 0.9, -1.0],
        [0.9, 0.9, 1.0],
        [0.9, 0.9, 2.0],
    ];
    for (vertices, orders) in [
        (
            contained_line_vertices,
            [[[0, 1, 2], [3, 4, 5]], [[3, 4, 5], [0, 1, 2]]],
        ),
        (
            outside_vertical_line_vertices,
            [[[0, 1, 2], [3, 4, 5]], [[3, 4, 5], [0, 1, 2]]],
        ),
    ] {
        for triangles in orders {
            let mesh = Mesh::new(vertices.clone(), triangles.to_vec()).unwrap();
            let result = repair_mesh(&mesh, MeshRepairOptions::default()).unwrap();
            assert_eq!(result.report.after.exact_degenerate_triangles, 1);
            assert_eq!(
                result.report.after.self_intersections.status,
                SelfIntersectionDiagnosisStatus::IncompleteDegenerateFacets
            );
            assert_eq!(
                result
                    .report
                    .after
                    .self_intersections
                    .exact_narrow_phase_tests,
                0
            );
            assert!(result.report.after.self_intersections.contacts.is_empty());
            assert!(!result.report.certification.globally_self_intersection_free);
            assert!(!result.report.certification.closed_oriented_two_manifold);
        }
    }
}

#[test]
fn open_nonmanifold_orientation_degenerate_and_disconnected_fan_semantics_are_explicit() {
    let non_manifold = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let preserved = repair_mesh(
        &non_manifold,
        MeshRepairOptions {
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(preserved.mesh, non_manifold);
    assert_eq!(preserved.report.after.topology.non_manifold_edges, 1);
    assert!(!preserved.report.certification.closed_oriented_two_manifold);
    let rejected = repair_mesh(
        &non_manifold,
        MeshRepairOptions {
            non_manifold_edges: InputDefectPolicy::Reject,
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    );
    assert!(matches!(
        rejected,
        Err(RepairError::RejectedInputDefect {
            defect: "non-manifold edge",
            count: 1
        })
    ));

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
    assert!(matches!(
        repair_mesh(
            &orientation,
            MeshRepairOptions {
                orientation_conflicts: InputDefectPolicy::Reject,
                self_intersections: SelfIntersectionPolicy::Disabled,
                ..MeshRepairOptions::default()
            }
        ),
        Err(RepairError::RejectedInputDefect {
            defect: "orientation conflict",
            count: 1
        })
    ));

    let degenerate = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    assert!(matches!(
        repair_mesh(
            &degenerate,
            MeshRepairOptions {
                degenerate_triangles: InputDefectPolicy::Reject,
                self_intersections: SelfIntersectionPolicy::Disabled,
                ..MeshRepairOptions::default()
            }
        ),
        Err(RepairError::RejectedInputDefect {
            defect: "degenerate triangle",
            count: 1
        })
    ));

    let fan = two_triangles_touching_only_at_vertex();
    let diagnosis = repair_mesh(
        &fan,
        MeshRepairOptions {
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(diagnosis.report.before.disconnected_vertex_fans, 1);
    assert!(matches!(
        repair_mesh(
            &fan,
            MeshRepairOptions {
                disconnected_vertex_fans: InputDefectPolicy::Reject,
                self_intersections: SelfIntersectionPolicy::Disabled,
                ..MeshRepairOptions::default()
            }
        ),
        Err(RepairError::RejectedInputDefect {
            defect: "disconnected vertex fan",
            count: 1
        })
    ));
}

#[test]
fn mixed_material_cap_and_resource_limits_never_fail_silently() {
    let mut source = cube_without_positive_z_face(true);
    let mut materials = source.triangle_materials().unwrap().to_vec();
    materials[3] = 9;
    source = Mesh::new_with_attributes(
        source.vertices().to_vec(),
        source.triangles().to_vec(),
        source.attributes().clone(),
        Some(materials),
    )
    .unwrap();
    let result = repair_mesh(
        &source,
        MeshRepairOptions {
            hole_fill: HoleFillPolicy::PlanarEarClipping {
                max_edges_per_hole: 16,
                material: HoleMaterialPolicy::RejectMixed,
                unfillable: UnfillableHolePolicy::Preserve,
            },
            self_intersections: SelfIntersectionPolicy::Disabled,
            ..MeshRepairOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        result.report.hole_fills[0].outcome,
        HoleFillOutcome::Skipped(HoleSkipReason::MixedMaterials)
    );

    let crossing = Mesh::new(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.5, -1.0],
            [0.0, -0.5, 1.0],
            [0.0, 0.75, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let limited = repair_mesh(
        &crossing,
        MeshRepairOptions {
            limits: RepairResourceLimits {
                max_candidate_pairs: 0,
                ..RepairResourceLimits::default()
            },
            ..MeshRepairOptions::default()
        },
    );
    assert!(matches!(
        limited,
        Err(RepairError::ResourceLimit {
            resource: "self-intersection candidate pairs",
            required: 1,
            limit: 0
        })
    ));
    let provenance_limited = repair_mesh(
        &crossing,
        MeshRepairOptions {
            self_intersections: SelfIntersectionPolicy::Disabled,
            limits: RepairResourceLimits {
                max_provenance_contributions: 7,
                ..RepairResourceLimits::default()
            },
            ..MeshRepairOptions::default()
        },
    );
    assert!(matches!(
        provenance_limited,
        Err(RepairError::ResourceLimit {
            resource: "provenance contributions",
            required: 8,
            limit: 7
        })
    ));
    let cap_limited = repair_mesh(
        &cube_without_positive_z_face(false),
        MeshRepairOptions {
            limits: RepairResourceLimits {
                max_new_triangles: 1,
                ..RepairResourceLimits::default()
            },
            ..fill_options()
        },
    );
    assert!(matches!(
        cap_limited,
        Err(RepairError::ResourceLimit {
            resource: "new triangles",
            required: 2,
            limit: 1
        })
    ));
}

#[test]
fn exact_predicates_survive_large_translation_and_near_cancellation() {
    let unit = f32::from_bits(1.0_f32.to_bits() + 1);
    assert_eq!(
        orient2_f32_for_test([0.0, 0.0], [unit, 1.0], [1.0, unit]),
        1
    );
    assert_eq!(
        orient3_f32_for_test(
            [16_777_216.0, 0.0, 0.0],
            [16_777_216.0, 1.0, 0.0],
            [16_777_216.0, 0.0, 1.0],
            [16_777_218.0, 0.25, 0.25],
        ),
        1
    );
    assert_eq!(
        orient3_f32_for_test(
            [16_777_216.0, 0.0, 0.0],
            [16_777_216.0, 1.0, 0.0],
            [16_777_216.0, 0.0, 1.0],
            [16_777_216.0, 0.25, 0.25],
        ),
        0
    );
}

#[test]
fn planar_hole_certificate_is_scale_and_large_translation_safe() {
    for scale in [1.0e-15_f32, 1.0, 1.0e15] {
        let source = cube_without_positive_z_face(false);
        let vertices = source
            .vertices()
            .iter()
            .map(|position| position.map(|component| component * scale))
            .collect();
        let scaled = Mesh::new(vertices, source.triangles().to_vec()).unwrap();
        let result = repair_mesh(&scaled, fill_options())
            .unwrap_or_else(|error| panic!("scale {scale} failed: {error:?}"));
        assert_eq!(result.report.after.topology.boundary_edges, 0);
        assert!(result.report.certification.closed_oriented_two_manifold);
    }

    let source = cube_without_positive_z_face(false);
    let translated_vertices = source
        .vertices()
        .iter()
        .map(|&[x, y, z]| [x * 4.0 + 33_554_432.0, y * 4.0, z * 4.0])
        .collect();
    let translated = Mesh::new(translated_vertices, source.triangles().to_vec()).unwrap();
    let result = repair_mesh(&translated, fill_options()).unwrap();
    assert_eq!(result.report.after.topology.boundary_edges, 0);
    assert!(result.report.certification.closed_oriented_two_manifold);
}

#[test]
#[ignore = "manual 11-sample sorted-events versus ordered-map equivalent A/B"]
fn repair_sorted_events_vs_ordered_map_ab_eleven_samples() {
    let mesh = perforated_grid(96, 96);
    let limits = RepairResourceLimits {
        max_triangles: 100_000,
        max_boundary_edges: 100_000,
        ..RepairResourceLimits::default()
    };
    let optimized = diagnose_mesh_repair(&mesh, SelfIntersectionPolicy::Disabled, limits).unwrap();
    let reference =
        diagnose_mesh_repair_reference_for_test(&mesh, SelfIntersectionPolicy::Disabled, limits)
            .unwrap();
    assert_eq!(optimized, reference);

    for _ in 0..3 {
        black_box(
            diagnose_mesh_repair(black_box(&mesh), SelfIntersectionPolicy::Disabled, limits)
                .unwrap(),
        );
        black_box(
            diagnose_mesh_repair_reference_for_test(
                black_box(&mesh),
                SelfIntersectionPolicy::Disabled,
                limits,
            )
            .unwrap(),
        );
    }
    let mut optimized_samples = Vec::new();
    let mut reference_samples = Vec::new();
    for sample in 0..11 {
        if sample % 2 == 0 {
            optimized_samples.push(time(|| {
                diagnose_mesh_repair(black_box(&mesh), SelfIntersectionPolicy::Disabled, limits)
                    .unwrap()
            }));
            reference_samples.push(time(|| {
                diagnose_mesh_repair_reference_for_test(
                    black_box(&mesh),
                    SelfIntersectionPolicy::Disabled,
                    limits,
                )
                .unwrap()
            }));
        } else {
            reference_samples.push(time(|| {
                diagnose_mesh_repair_reference_for_test(
                    black_box(&mesh),
                    SelfIntersectionPolicy::Disabled,
                    limits,
                )
                .unwrap()
            }));
            optimized_samples.push(time(|| {
                diagnose_mesh_repair(black_box(&mesh), SelfIntersectionPolicy::Disabled, limits)
                    .unwrap()
            }));
        }
    }
    let optimized_stats = stats(&optimized_samples);
    let reference_stats = stats(&reference_samples);
    eprintln!(
        "mesh repair boundary indexing A/B (equivalent internal implementations; no vendor claim):\n  sorted events median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms\n  ordered map  median={:.3} ms p95={:.3} ms p99={:.3} ms MAD={:.3} ms",
        optimized_stats[0],
        optimized_stats[1],
        optimized_stats[2],
        optimized_stats[3],
        reference_stats[0],
        reference_stats[1],
        reference_stats[2],
        reference_stats[3],
    );
}

fn cube_vertices() -> Vec<[f32; 3]> {
    vec![
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
}

fn cube_without_positive_z_triangles() -> Vec<[u32; 3]> {
    vec![
        [0, 2, 1],
        [0, 3, 2],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
}

fn cube_without_positive_z_face(attributed: bool) -> Mesh {
    let vertices = cube_vertices();
    let triangles = cube_without_positive_z_triangles();
    if !attributed {
        return Mesh::new(vertices, triangles).unwrap();
    }
    Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; 8]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 8]),
            tex_coords_0: Some(vec![[0.0, 0.0]; 8]),
            colors_0: Some(vec![[1.0, 0.5, 0.0, 1.0]; 8]),
        },
        Some(vec![7; 10]),
    )
    .unwrap()
}

fn duplicate_opposite_triangles(offset: f32) -> Mesh {
    Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, offset],
            [1.0, 0.0, offset],
            [0.0, 1.0, offset],
        ],
        vec![[0, 1, 2], [3, 5, 4]],
        MeshAttributes {
            normals: Some(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
            ]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 6]),
            tex_coords_0: Some(vec![[0.0, 0.0]; 6]),
            colors_0: Some(vec![[1.0, 0.0, 0.0, 1.0]; 6]),
        },
        Some(vec![3, 3]),
    )
    .unwrap()
}

fn open_bipyramid_with_seam(offset: f32) -> Mesh {
    Mesh::new_with_attributes(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, -1.0, offset],
            [1.0, -1.0, offset],
            [0.0, 1.0, offset],
            [0.0, 0.0, -1.0],
        ],
        vec![
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
            [4, 6, 7],
            [6, 5, 7],
            [5, 4, 7],
        ],
        MeshAttributes {
            normals: Some(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 3.0, 0.0],
            ]),
            tangents: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [2.0, 0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0, -1.0],
                [0.0, 3.0, 0.0, 1.0],
            ]),
            tex_coords_0: Some(vec![[0.25, 0.75]; 8]),
            colors_0: Some(vec![[0.2, 0.4, 0.6, 0.8]; 8]),
        },
        Some(vec![4; 6]),
    )
    .unwrap()
}

fn two_triangles_touching_only_at_vertex() -> Mesh {
    Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    )
    .unwrap()
}

fn concave_prism_without_top() -> Mesh {
    let polygon = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ];
    let mut vertices = polygon
        .iter()
        .map(|&[x, y]| [x, y, 0.0])
        .collect::<Vec<_>>();
    vertices.extend(polygon.iter().map(|&[x, y]| [x, y, 1.0]));
    let mut triangles = vec![[0, 3, 1], [1, 3, 2], [0, 5, 3], [3, 5, 4]];
    for edge in 0..6_u32 {
        let next = (edge + 1) % 6;
        triangles.push([edge, next, next + 6]);
        triangles.push([edge, next + 6, edge + 6]);
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn perforated_grid(width: u32, height: u32) -> Mesh {
    let mut vertices = Vec::new();
    for y in 0..=height {
        for x in 0..=width {
            vertices.push([x as f32, y as f32, 0.0]);
        }
    }
    let index = |x: u32, y: u32| y * (width + 1) + x;
    let mut triangles = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if (x + y * 3) % 17 == 0 {
                continue;
            }
            let a = index(x, y);
            let b = index(x + 1, y);
            let c = index(x + 1, y + 1);
            let d = index(x, y + 1);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn time<T>(operation: impl FnOnce() -> T) -> Duration {
    let start = Instant::now();
    black_box(operation());
    start.elapsed()
}

fn stats(samples: &[Duration]) -> [f64; 4] {
    let mut milliseconds = samples
        .iter()
        .map(|sample| sample.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let median = percentile(&milliseconds, 0.50);
    let p95 = percentile(&milliseconds, 0.95);
    let p99 = percentile(&milliseconds, 0.99);
    let mut deviations = milliseconds
        .iter()
        .map(|value| (value - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    [median, p95, p99, percentile(&deviations, 0.50)]
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * percentile).ceil() as usize;
    sorted[index]
}

#[test]
fn lean_repair_welds_removes_and_traces_the_boundary() {
    // A square split along its diagonal with unwelded diagonal copies, a
    // cyclic duplicate facet and a repeated-index facet.
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5], [4, 5, 3], [0, 0, 1]],
    )
    .unwrap();
    let result = repair::lean_repair_mesh(&mesh, repair::LeanRepairOptions::trueform_equivalent())
        .unwrap();
    assert_eq!(result.mesh.vertex_count(), 4);
    assert_eq!(result.mesh.triangle_count(), 2);
    assert_eq!(result.boundary_edges, 4);
    assert_eq!(result.boundary_loops.len(), 1);
    assert_eq!(result.boundary_loops[0].len(), 4);
    assert_eq!(result.open_boundary_trails, 0);
    let limited = repair::lean_repair_mesh(
        &mesh,
        repair::LeanRepairOptions {
            limits: RepairResourceLimits {
                max_boundary_edges: 3,
                ..RepairResourceLimits::default()
            },
            ..repair::LeanRepairOptions::trueform_equivalent()
        },
    );
    assert_eq!(
        limited.unwrap_err(),
        RepairError::ResourceLimit {
            resource: "boundary edges",
            required: 4,
            limit: 3,
        }
    );
}
