//! Strict first-gate contracts for arrangement-backed outer-shell extraction.
//!
//! These tests intentionally exercise only bounded regularized-boundary
//! semantics. Open sheets, tolerance-based geometry changes, singular output,
//! and lossy attribute transfer are outside this first gate.

use std::hint::black_box;
use std::time::{Duration, Instant};

use crater::primitives::cube;
use crater::{
    IntersectionCoplanarPolicy, Mesh, MeshAttributes, MeshCollider, MeshSubdivisionOptions,
    OuterShellBoundarySelection, OuterShellClassificationStrategy, OuterShellError,
    OuterShellFillRule, OuterShellOptions, OuterShellResource, OuterShellResourceLimits,
    OuterShellResult, OuterShellSemantics, SelfCollisionFilter, extract_outer_shell,
};

fn regularized(fill_rule: OuterShellFillRule) -> OuterShellSemantics {
    OuterShellSemantics {
        fill_rule,
        boundary: OuterShellBoundarySelection::RegularizedBoundary,
    }
}

fn strict(mesh: &Mesh, fill_rule: OuterShellFillRule) -> OuterShellResult {
    match extract_outer_shell(mesh, regularized(fill_rule), OuterShellOptions::default()) {
        Ok(result) => result,
        Err(_) => panic!("strict outer-shell extraction unexpectedly failed"),
    }
}

fn translated_cube(size: f32, translation: [f32; 3]) -> Mesh {
    let source = cube(size).unwrap();
    Mesh::new(
        source
            .vertices()
            .iter()
            .map(|position| std::array::from_fn(|axis| position[axis] + translation[axis]))
            .collect(),
        source.triangles().to_vec(),
    )
    .unwrap()
}

fn reverse_winding(mesh: &Mesh) -> Mesh {
    Mesh::new(
        mesh.vertices().to_vec(),
        mesh.triangles()
            .iter()
            .map(|&[a, b, c]| [a, c, b])
            .collect(),
    )
    .unwrap()
}

fn reverse_first_triangle(mesh: &Mesh) -> Mesh {
    let mut triangles = mesh.triangles().to_vec();
    triangles[0].swap(1, 2);
    Mesh::new(mesh.vertices().to_vec(), triangles).unwrap()
}

fn alternate_triangulated_cube(size: f32) -> Mesh {
    let source = cube(size).unwrap();
    Mesh::new(
        source.vertices().to_vec(),
        vec![
            [0, 3, 1],
            [1, 3, 2],
            [4, 5, 7],
            [5, 6, 7],
            [0, 1, 4],
            [1, 5, 4],
            [1, 2, 5],
            [2, 6, 5],
            [2, 3, 6],
            [3, 7, 6],
            [3, 0, 7],
            [0, 4, 7],
        ],
    )
    .unwrap()
}

fn concatenate(meshes: &[&Mesh]) -> Mesh {
    let vertex_count = meshes.iter().map(|mesh| mesh.vertex_count()).sum();
    let triangle_count = meshes.iter().map(|mesh| mesh.triangle_count()).sum();
    let mut vertices = Vec::with_capacity(vertex_count);
    let mut triangles = Vec::with_capacity(triangle_count);
    for mesh in meshes {
        let offset = vertices.len() as u32;
        vertices.extend_from_slice(mesh.vertices());
        triangles.extend(
            mesh.triangles()
                .iter()
                .map(|triangle| triangle.map(|vertex| vertex + offset)),
        );
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn without_positive_z_face(mesh: &Mesh) -> Mesh {
    let maximum_z = mesh
        .vertices()
        .iter()
        .map(|position| position[2])
        .reduce(f32::max)
        .unwrap();
    let triangles = mesh
        .triangles()
        .iter()
        .copied()
        .filter(|triangle| {
            !triangle
                .iter()
                .all(|&vertex| mesh.vertices()[vertex as usize][2] == maximum_z)
        })
        .collect();
    Mesh::new(mesh.vertices().to_vec(), triangles).unwrap()
}

fn assert_strict_certificate(result: &OuterShellResult) {
    let certificate = &result.report.certification;
    assert!(certificate.arrangement_complete);
    assert!(certificate.fill_cycle_certified);
    assert!(certificate.regularized_boundary_certified);
    assert!(certificate.materialization_certified);
    assert!(certificate.closed_oriented_two_manifold);
    assert!(certificate.globally_self_intersection_free);

    let topology = result.mesh.topology_report();
    assert_eq!(topology.degenerate_triangles, 0);
    assert_eq!(topology.boundary_edges, 0);
    assert_eq!(topology.non_manifold_edges, 0);
    assert_eq!(topology.orientation_conflicts, 0);
}

fn assert_volume(result: &OuterShellResult, expected: f64) {
    let volume = result.mesh.topology_report().signed_volume;
    assert!(
        (volume - expected).abs() <= expected.abs().max(1.0) * 1.0e-6,
        "volume={volume:.12e}, expected={expected:.12e}"
    );
}

fn assert_equivalent_shell_output(actual: &OuterShellResult, expected: &OuterShellResult) {
    assert_eq!(actual.mesh, expected.mesh);
    assert_eq!(
        actual.report.triangle_provenance,
        expected.report.triangle_provenance
    );
    assert_eq!(
        actual.report.source_triangle_outputs,
        expected.report.source_triangle_outputs
    );
    assert_eq!(
        actual.report.vertex_provenance,
        expected.report.vertex_provenance
    );
    assert_eq!(
        actual.report.output_topology,
        expected.report.output_topology
    );
    assert_eq!(actual.report.certification, expected.report.certification);
}

type PositionKey = [u32; 3];

fn position_key(position: [f32; 3]) -> PositionKey {
    position.map(|component| {
        if component == 0.0 {
            0.0_f32.to_bits()
        } else {
            component.to_bits()
        }
    })
}

fn canonical_geometry(mesh: &Mesh) -> Vec<[PositionKey; 3]> {
    let mut triangles = mesh
        .triangles()
        .iter()
        .map(|triangle| {
            let mut positions =
                triangle.map(|vertex| position_key(mesh.vertices()[vertex as usize]));
            positions.sort_unstable();
            positions
        })
        .collect::<Vec<_>>();
    triangles.sort_unstable();
    triangles
}

#[test]
fn identity_cube_is_source_exact_and_strictly_certified() {
    let source = cube(2.0).unwrap();
    let result = strict(&source, OuterShellFillRule::Parity);

    assert_eq!(result.mesh, source);
    assert_eq!(
        result.report.semantics,
        regularized(OuterShellFillRule::Parity)
    );
    assert_eq!(result.report.triangle_provenance.len(), 12);
    assert!(
        result
            .report
            .triangle_provenance
            .iter()
            .all(|provenance| provenance.contributors.len() == 1
                && !provenance.output_reversed_from_owner)
    );
    assert_volume(&result, 8.0);
    assert_strict_certificate(&result);
}

#[test]
fn reversed_cube_parity_is_reoriented_outward_with_provenance() {
    let source = reverse_winding(&cube(2.0).unwrap());
    assert_eq!(source.topology_report().signed_volume, -8.0);

    let result = strict(&source, OuterShellFillRule::Parity);
    assert_eq!(
        canonical_geometry(&result.mesh),
        canonical_geometry(&source)
    );
    assert!(
        result
            .report
            .triangle_provenance
            .iter()
            .all(|provenance| provenance.output_reversed_from_owner)
    );
    assert_volume(&result, 8.0);
    assert_strict_certificate(&result);
}

#[test]
fn parity_is_orientation_independent_while_nonzero_requires_an_integer_cycle() {
    let source = reverse_first_triangle(&cube(2.0).unwrap());
    assert_eq!(source.topology_report().orientation_conflicts, 3);

    let parity = strict(&source, OuterShellFillRule::Parity);
    assert_eq!(
        canonical_geometry(&parity.mesh),
        canonical_geometry(&source)
    );
    assert_volume(&parity, 8.0);
    assert_strict_certificate(&parity);

    let winding = extract_outer_shell(
        &source,
        regularized(OuterShellFillRule::NonZeroWinding),
        OuterShellOptions::default(),
    );
    assert!(matches!(
        winding,
        Err(OuterShellError::FillCycleNotClosed {
            fill_rule: OuterShellFillRule::NonZeroWinding,
            arranged_boundary_edges: 3,
        })
    ));
}

#[test]
fn nested_outward_cubes_distinguish_parity_from_nonzero_winding() {
    let outer = cube(2.0).unwrap();
    let inner = cube(1.0).unwrap();
    let soup = concatenate(&[&outer, &inner]);

    let parity = strict(&soup, OuterShellFillRule::Parity);
    assert_eq!(parity.mesh.triangle_count(), 24);
    assert_volume(&parity, 7.0);
    assert_strict_certificate(&parity);

    let winding = strict(&soup, OuterShellFillRule::NonZeroWinding);
    assert_eq!(winding.mesh, outer);
    assert_volume(&winding, 8.0);
    assert_strict_certificate(&winding);
    assert!(
        winding.report.source_triangle_outputs[outer.triangle_count()..]
            .iter()
            .all(Vec::is_empty)
    );
}

#[test]
fn overlapping_outward_cubes_distinguish_union_from_xor_volume() {
    let a = cube(2.0).unwrap();
    let b = translated_cube(2.0, [1.0, 0.0, 0.0]);
    let soup = concatenate(&[&a, &b]);

    let parity = strict(&soup, OuterShellFillRule::Parity);
    assert_volume(&parity, 8.0);
    assert_strict_certificate(&parity);

    let winding = strict(&soup, OuterShellFillRule::NonZeroWinding);
    assert_volume(&winding, 12.0);
    assert_strict_certificate(&winding);
}

#[test]
fn open_cube_returns_typed_fill_cycle_rejection_without_inventing_a_cap() {
    let open = without_positive_z_face(&cube(2.0).unwrap());
    let error = match extract_outer_shell(
        &open,
        regularized(OuterShellFillRule::Parity),
        OuterShellOptions::default(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("an open cube must not acquire implicit bounded-solid semantics"),
    };

    match error {
        OuterShellError::FillCycleNotClosed {
            fill_rule,
            arranged_boundary_edges,
            ..
        } => {
            assert_eq!(fill_rule, OuterShellFillRule::Parity);
            assert_eq!(arranged_boundary_edges, 4);
        }
        _ => panic!("open cube returned the wrong typed outer-shell failure"),
    }
}

#[test]
fn disconnected_coincident_cubes_obey_multiplicity_and_cancellation() {
    let first = cube(2.0).unwrap();
    let second = cube(2.0).unwrap();
    let same_winding = concatenate(&[&first, &second]);

    let winding = strict(&same_winding, OuterShellFillRule::NonZeroWinding);
    assert_eq!(winding.mesh, first);
    assert_volume(&winding, 8.0);
    assert!(winding.report.triangle_provenance.iter().all(|provenance| {
        provenance.contributors.len() == 2
            && provenance
                .contributors
                .iter()
                .map(|contribution| contribution.coefficient)
                .sum::<i32>()
                == 2
    }));

    let parity = strict(&same_winding, OuterShellFillRule::Parity);
    assert_eq!(parity.mesh.triangle_count(), 0);
    assert_eq!(parity.mesh.vertex_count(), 0);
    assert!(
        parity
            .report
            .source_triangle_outputs
            .iter()
            .all(Vec::is_empty)
    );

    let reversed = reverse_winding(&second);
    let opposite_winding = concatenate(&[&first, &reversed]);
    let cancelled = strict(&opposite_winding, OuterShellFillRule::NonZeroWinding);
    assert_eq!(cancelled.mesh.triangle_count(), 0);
    assert_eq!(cancelled.mesh.vertex_count(), 0);
    assert!(
        cancelled
            .report
            .source_triangle_outputs
            .iter()
            .all(Vec::is_empty)
    );
}

#[test]
fn coincident_alternate_triangulations_are_conformed_before_reduction() {
    let first = cube(2.0).unwrap();
    let alternate = alternate_triangulated_cube(2.0);
    let soup = concatenate(&[&first, &alternate]);

    let winding = strict(&soup, OuterShellFillRule::NonZeroWinding);
    assert_volume(&winding, 8.0);
    assert_strict_certificate(&winding);
    assert!(winding.report.triangle_provenance.iter().all(|provenance| {
        provenance.contributors.len() == 2
            && provenance
                .contributors
                .iter()
                .map(|contribution| contribution.coefficient)
                .sum::<i32>()
                == 2
    }));

    let parity = strict(&soup, OuterShellFillRule::Parity);
    assert_eq!(parity.mesh.triangle_count(), 0);
    assert_eq!(parity.mesh.vertex_count(), 0);
}

#[test]
fn outer_shell_forces_complete_exact_arrangement_settings() {
    let first = cube(2.0).unwrap();
    let alternate = alternate_triangulated_cube(2.0);
    let soup = concatenate(&[&first, &alternate]);
    let semantics = regularized(OuterShellFillRule::NonZeroWinding);
    let expected = extract_outer_shell(&soup, semantics, OuterShellOptions::default()).unwrap();
    let mut weakened = OuterShellOptions::default();
    weakened.arrangement.intersection.coplanar = IntersectionCoplanarPolicy::Ignore;
    weakened.arrangement.intersection.self_collision = SelfCollisionFilter::Disabled;
    weakened.arrangement.intersection.absolute_tolerance = 1.0;
    weakened.arrangement.intersection.relative_tolerance = 1.0;
    let actual = extract_outer_shell(&soup, semantics, weakened).unwrap();

    assert_equivalent_shell_output(&actual, &expected);
    assert_strict_certificate(&actual);
}

#[test]
fn coincident_attribute_disagreement_is_not_silently_discarded() {
    let source = cube(2.0).unwrap();
    let vertex_count = source.vertex_count();
    let mut vertices = source.vertices().to_vec();
    vertices.extend_from_slice(source.vertices());
    let mut triangles = source.triangles().to_vec();
    triangles.extend(
        source
            .triangles()
            .iter()
            .map(|triangle| triangle.map(|vertex| vertex + vertex_count as u32)),
    );
    let mut normals = vec![[0.0, 0.0, 1.0]; vertex_count];
    normals.extend(vec![[0.0, 0.0, -1.0]; vertex_count]);
    let soup = Mesh::new_with_attributes(
        vertices,
        triangles,
        MeshAttributes {
            normals: Some(normals),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap();

    let result = extract_outer_shell(
        &soup,
        regularized(OuterShellFillRule::NonZeroWinding),
        OuterShellOptions::default(),
    );
    assert!(matches!(
        result,
        Err(OuterShellError::AttributeConflict { channel: "normal" })
    ));
}

#[test]
fn cancelled_material_conflicts_are_ignored_but_retained_conflicts_are_typed() {
    let source = cube(2.0).unwrap();
    let vertex_count = source.vertex_count() as u32;
    let mut vertices = source.vertices().to_vec();
    vertices.extend_from_slice(source.vertices());
    let first = source.triangles().to_vec();
    let same = source
        .triangles()
        .iter()
        .map(|triangle| triangle.map(|vertex| vertex + vertex_count));
    let opposite = source
        .triangles()
        .iter()
        .map(|&[a, b, c]| [a + vertex_count, c + vertex_count, b + vertex_count]);
    let materials = Some(
        std::iter::repeat_n(7, source.triangle_count())
            .chain(std::iter::repeat_n(9, source.triangle_count()))
            .collect(),
    );

    let retained = Mesh::new_with_attributes(
        vertices.clone(),
        first.iter().copied().chain(same).collect(),
        MeshAttributes::default(),
        materials.clone(),
    )
    .unwrap();
    assert!(matches!(
        extract_outer_shell(
            &retained,
            regularized(OuterShellFillRule::NonZeroWinding),
            OuterShellOptions::default(),
        ),
        Err(OuterShellError::MaterialConflict { .. })
    ));

    let cancelled = Mesh::new_with_attributes(
        vertices,
        first.into_iter().chain(opposite).collect(),
        MeshAttributes::default(),
        materials,
    )
    .unwrap();
    let result = strict(&cancelled, OuterShellFillRule::NonZeroWinding);
    assert_eq!(result.mesh.vertex_count(), 0);
    assert_eq!(result.mesh.triangle_count(), 0);
}

#[test]
fn reversed_output_transforms_orientation_sensitive_attributes() {
    let source = cube(2.0).unwrap();
    let inward = Mesh::new_with_attributes(
        source.vertices().to_vec(),
        source
            .triangles()
            .iter()
            .map(|&[a, b, c]| [a, c, b])
            .collect(),
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, 1.0]; source.vertex_count()]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; source.vertex_count()]),
            ..MeshAttributes::default()
        },
        None,
    )
    .unwrap();
    let result = strict(&inward, OuterShellFillRule::Parity);

    assert_eq!(result.mesh.triangles(), source.triangles());
    assert!(
        result
            .mesh
            .attributes()
            .normals
            .as_ref()
            .unwrap()
            .iter()
            .all(|normal| *normal == [0.0, 0.0, -1.0])
    );
    assert!(
        result
            .mesh
            .attributes()
            .tangents
            .as_ref()
            .unwrap()
            .iter()
            .all(|tangent| *tangent == [1.0, 0.0, 0.0, -1.0])
    );
}

#[test]
fn output_is_thread_width_deterministic_and_input_order_geometry_stable() {
    let a = cube(2.0).unwrap();
    let b = translated_cube(2.0, [1.0, 0.0, 0.0]);
    let soup = concatenate(&[&a, &b]);
    let semantics = regularized(OuterShellFillRule::NonZeroWinding);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                extract_outer_shell(&soup, semantics, OuterShellOptions::default()).unwrap()
            })
    };

    let sequential = run(1);
    let parallel = run(4);
    assert_eq!(parallel.mesh, sequential.mesh);
    assert_eq!(
        parallel.report.triangle_provenance,
        sequential.report.triangle_provenance
    );
    assert_eq!(
        parallel.report.certification,
        sequential.report.certification
    );

    let reordered = Mesh::new(
        soup.vertices().to_vec(),
        soup.triangles().iter().rev().copied().collect(),
    )
    .unwrap();
    let reordered = strict(&reordered, OuterShellFillRule::NonZeroWinding);
    assert_eq!(
        canonical_geometry(&reordered.mesh),
        canonical_geometry(&sequential.mesh)
    );
}

#[test]
fn extreme_representable_scales_keep_source_exact_parity_shells() {
    for size in [1.0e-12_f32, 1.0e12_f32] {
        let source = cube(size).unwrap();
        let result = strict(&source, OuterShellFillRule::Parity);
        assert_eq!(result.mesh, source);
        assert_strict_certificate(&result);
        assert_volume(&result, f64::from(size).powi(3));
    }
}

#[test]
fn thin_nested_cell_is_classified_without_crossing_the_adjacent_sheet() {
    let outer = cube(2.0).unwrap();
    let inner_size = f32::from_bits(2.0_f32.to_bits() - 4);
    let inner = cube(inner_size).unwrap();
    let nested = concatenate(&[&outer, &inner]);
    let result = strict(&nested, OuterShellFillRule::Parity);

    assert_eq!(result.mesh.triangle_count(), 24);
    assert_volume(&result, 8.0 - f64::from(inner_size).powi(3));
    assert_strict_certificate(&result);
}

#[test]
fn point_tangent_solids_are_reported_as_a_non_manifold_boundary() {
    let a = cube(2.0).unwrap();
    let b = translated_cube(2.0, [2.0, 2.0, 2.0]);
    let tangent = concatenate(&[&a, &b]);
    let result = extract_outer_shell(
        &tangent,
        regularized(OuterShellFillRule::NonZeroWinding),
        OuterShellOptions::default(),
    );
    assert!(matches!(
        result,
        Err(OuterShellError::InvalidOutputTopology {
            boundary_edges: 0,
            non_manifold_edges: 0,
            non_manifold_vertices: 1,
            orientation_conflicts: 0,
            degenerate_triangles: 0,
        })
    ));
}

#[test]
fn candidate_and_output_resource_limits_are_typed_and_atomic() {
    let a = cube(2.0).unwrap();
    let b = translated_cube(2.0, [1.0, 0.0, 0.0]);
    let overlapping = concatenate(&[&a, &b]);
    let candidate_limited = OuterShellOptions {
        limits: OuterShellResourceLimits {
            max_candidate_pairs: 0,
            ..OuterShellResourceLimits::default()
        },
        ..OuterShellOptions::default()
    };
    let error = match extract_outer_shell(
        &overlapping,
        regularized(OuterShellFillRule::NonZeroWinding),
        candidate_limited,
    ) {
        Err(error) => error,
        Ok(_) => panic!("zero candidate-pair budget must reject overlapping soup"),
    };
    assert!(matches!(
        error,
        OuterShellError::ResourceLimit {
            resource: OuterShellResource::CandidatePairs,
            required,
            limit: 0,
        } if required >= 1
    ));

    let mut contact_limited = OuterShellOptions::default();
    contact_limited.arrangement.intersection.limits.max_contacts = 0;
    assert!(matches!(
        extract_outer_shell(
            &overlapping,
            regularized(OuterShellFillRule::NonZeroWinding),
            contact_limited,
        ),
        Err(OuterShellError::ResourceLimit {
            resource: OuterShellResource::IntersectionContacts,
            required,
            limit: 0,
        }) if required >= 1
    ));

    let output_limited = OuterShellOptions {
        limits: OuterShellResourceLimits {
            max_output_triangles: 11,
            ..OuterShellResourceLimits::default()
        },
        ..OuterShellOptions::default()
    };
    let error =
        match extract_outer_shell(&a, regularized(OuterShellFillRule::Parity), output_limited) {
            Err(error) => error,
            Ok(_) => panic!("an eleven-triangle budget cannot contain a cube boundary"),
        };
    assert!(matches!(
        error,
        OuterShellError::ResourceLimit {
            resource: OuterShellResource::OutputTriangles,
            required: 12,
            limit: 11,
        }
    ));

    let workspace_limited = OuterShellOptions {
        limits: OuterShellResourceLimits {
            max_workspace_bytes: 0,
            ..OuterShellResourceLimits::default()
        },
        ..OuterShellOptions::default()
    };
    assert!(matches!(
        extract_outer_shell(
            &a,
            regularized(OuterShellFillRule::Parity),
            workspace_limited,
        ),
        Err(OuterShellError::ResourceLimit {
            resource: OuterShellResource::WorkspaceBytes,
            required,
            limit: 0,
        }) if required > 0
    ));

    let mut nested_arrangement_limit = OuterShellOptions::default();
    nested_arrangement_limit
        .arrangement
        .limits
        .max_output_vertices_per_operand = 7;
    assert!(matches!(
        extract_outer_shell(
            &a,
            regularized(OuterShellFillRule::Parity),
            nested_arrangement_limit,
        ),
        Err(OuterShellError::ResourceLimit {
            resource: OuterShellResource::ArrangedVertices,
            required: 8,
            limit: 7,
        })
    ));

    let provenance_limited = OuterShellOptions {
        limits: OuterShellResourceLimits {
            max_provenance_records: 0,
            ..OuterShellResourceLimits::default()
        },
        ..OuterShellOptions::default()
    };
    assert!(matches!(
        extract_outer_shell(
            &a,
            regularized(OuterShellFillRule::Parity),
            provenance_limited,
        ),
        Err(OuterShellError::ResourceLimit {
            resource: OuterShellResource::ProvenanceRecords,
            required,
            limit: 0,
        }) if required > 0
    ));
}

fn distribution(mut samples: Vec<Duration>) -> (Duration, Duration, Duration, Duration) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let percentile = |numerator: usize| {
        let index = (samples.len() * numerator).div_ceil(100).saturating_sub(1);
        samples[index.min(samples.len() - 1)]
    };
    let mut deviations = samples
        .iter()
        .map(|sample| sample.abs_diff(median))
        .collect::<Vec<_>>();
    deviations.sort_unstable();
    (
        median,
        percentile(95),
        percentile(99),
        deviations[deviations.len() / 2],
    )
}

#[test]
#[ignore = "manual release A/B benchmark"]
fn prepared_outer_shell_ab_avoids_rebuilding_source_acceleration() {
    let mut source = cube(2.0).unwrap();
    for _ in 0..6 {
        source = source
            .subdivided(MeshSubdivisionOptions::default())
            .unwrap()
            .mesh;
    }
    let semantics = regularized(OuterShellFillRule::Parity);
    let options = OuterShellOptions::default();
    let control_options = OuterShellOptions {
        classification_strategy: OuterShellClassificationStrategy::PerFacet,
        ..options
    };
    let prepared = MeshCollider::new(&source);
    let expected = prepared.extract_outer_shell(semantics, options).unwrap();
    let control_expected = prepared
        .extract_outer_shell(semantics, control_options)
        .unwrap();
    assert_equivalent_shell_output(&control_expected, &expected);
    assert_eq!(expected.mesh, source);
    assert_strict_certificate(&expected);
    assert_volume(&expected, 8.0);

    let cold = || extract_outer_shell(&source, semantics, options).unwrap();
    let warm = || prepared.extract_outer_shell(semantics, options).unwrap();
    for _ in 0..3 {
        assert_equivalent_shell_output(&cold(), &expected);
        assert_equivalent_shell_output(&warm(), &expected);
    }

    let mut cold_samples = Vec::with_capacity(11);
    let mut prepared_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        let time = |run: &dyn Fn() -> OuterShellResult| {
            let started = Instant::now();
            let result = black_box(run());
            let elapsed = started.elapsed();
            assert_equivalent_shell_output(&result, &expected);
            elapsed
        };
        if sample % 2 == 0 {
            cold_samples.push(time(&cold));
            prepared_samples.push(time(&warm));
        } else {
            prepared_samples.push(time(&warm));
            cold_samples.push(time(&cold));
        }
    }
    let cold_stats = distribution(cold_samples);
    let prepared_stats = distribution(prepared_samples);
    eprintln!(
        "outer-shell A/B: cold median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms; prepared={:.3}/{:.3}/{:.3}/{:.3} ms; median speedup={:.2}x",
        cold_stats.0.as_secs_f64() * 1_000.0,
        cold_stats.1.as_secs_f64() * 1_000.0,
        cold_stats.2.as_secs_f64() * 1_000.0,
        cold_stats.3.as_secs_f64() * 1_000.0,
        prepared_stats.0.as_secs_f64() * 1_000.0,
        prepared_stats.1.as_secs_f64() * 1_000.0,
        prepared_stats.2.as_secs_f64() * 1_000.0,
        prepared_stats.3.as_secs_f64() * 1_000.0,
        cold_stats.0.as_secs_f64() / prepared_stats.0.as_secs_f64(),
    );
    assert!(
        prepared_stats.0 < cold_stats.0,
        "prepared outer-shell extraction should avoid rebuilding the source BVH"
    );

    let control = || {
        prepared
            .extract_outer_shell(semantics, control_options)
            .unwrap()
    };
    let optimized = || prepared.extract_outer_shell(semantics, options).unwrap();
    let mut control_samples = Vec::with_capacity(11);
    let mut optimized_samples = Vec::with_capacity(11);
    for sample in 0..11 {
        let time = |run: &dyn Fn() -> OuterShellResult| {
            let started = Instant::now();
            let result = black_box(run());
            let elapsed = started.elapsed();
            assert_equivalent_shell_output(&result, &expected);
            elapsed
        };
        if sample % 2 == 0 {
            control_samples.push(time(&control));
            optimized_samples.push(time(&optimized));
        } else {
            optimized_samples.push(time(&optimized));
            control_samples.push(time(&control));
        }
    }
    let control_stats = distribution(control_samples);
    let optimized_stats = distribution(optimized_samples);
    eprintln!(
        "outer-shell classification A/B: per-facet median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms; component={:.3}/{:.3}/{:.3}/{:.3} ms; median speedup={:.2}x",
        control_stats.0.as_secs_f64() * 1_000.0,
        control_stats.1.as_secs_f64() * 1_000.0,
        control_stats.2.as_secs_f64() * 1_000.0,
        control_stats.3.as_secs_f64() * 1_000.0,
        optimized_stats.0.as_secs_f64() * 1_000.0,
        optimized_stats.1.as_secs_f64() * 1_000.0,
        optimized_stats.2.as_secs_f64() * 1_000.0,
        optimized_stats.3.as_secs_f64() * 1_000.0,
        control_stats.0.as_secs_f64() / optimized_stats.0.as_secs_f64(),
    );
    assert!(
        optimized_stats.0 < control_stats.0,
        "component classification must beat the exact per-facet control"
    );
}
