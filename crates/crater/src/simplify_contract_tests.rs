//! Complete simplification contract regressions for optimized and reference
//! edge classification, with bit-exact channels, provenance and report checks.
use super::*;
use crate::primitives;

#[path = "simplify_surface_tests.rs"]
mod surface_tests;

#[path = "simplify_face_map_shadow_tests.rs"]
mod face_map_shadow_tests;

fn assert_channel_bits<const N: usize>(left: Option<&[[f32; N]]>, right: Option<&[[f32; N]]>) {
    match (left, right) {
        (None, None) => {}
        (Some(left), Some(right)) => {
            assert_eq!(left.len(), right.len());
            for (a, b) in left.iter().zip(right) {
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
        _ => panic!("channel presence changed"),
    }
}

fn report_float_bits(report: &MeshSimplifyReport) -> [u64; 8] {
    [
        report.maximum_accepted_quadric_error,
        report.accumulated_quadric_error,
        report.maximum_source_vertex_displacement,
        report.rms_source_vertex_displacement,
        report.surface_area_before,
        report.surface_area_after,
        report.signed_volume_before,
        report.signed_volume_after,
    ]
    .map(f64::to_bits)
}

fn assert_complete_result(left: &MeshSimplifyResult, right: &MeshSimplifyResult) {
    // Complete report equality includes every rejection/attempt/constraint,
    // topology statistic, provenance entry, mapping, removal, and stop reason.
    assert_eq!(left.mesh, right.mesh);
    assert_eq!(left.report, right.report);
    assert_eq!(
        report_float_bits(&left.report),
        report_float_bits(&right.report)
    );
    assert_channel_bits(Some(left.mesh.vertices()), Some(right.mesh.vertices()));
    let a = left.mesh.attributes();
    let b = right.mesh.attributes();
    assert_channel_bits(a.normals.as_deref(), b.normals.as_deref());
    assert_channel_bits(a.tangents.as_deref(), b.tangents.as_deref());
    assert_channel_bits(a.tex_coords_0.as_deref(), b.tex_coords_0.as_deref());
    assert_channel_bits(a.colors_0.as_deref(), b.colors_0.as_deref());
    for (a, b) in left
        .report
        .vertex_provenance
        .iter()
        .zip(&right.report.vertex_provenance)
    {
        for (a, b) in a.contributions.iter().zip(&b.contributions) {
            assert_eq!(a.weight.to_bits(), b.weight.to_bits());
        }
    }
}

fn check_classification(source: &Mesh, options: MeshSimplifyOptions) -> MeshSimplifyResult {
    let fast = simplify_mesh_impl::<true, true>(source, options).unwrap();
    let reference = simplify_mesh_impl::<true, false>(source, options).unwrap();
    assert_complete_result(&fast, &reference);
    for checked in [false, true] {
        let candidate = shared_topology_trial::simplify_engine(source, options, checked).unwrap();
        assert_complete_result(&fast, &candidate);
    }
    let final_report = fast.mesh.topology_report();
    assert_eq!(fast.report.topology_after, final_report);
    assert_eq!(
        fast.report.topology_after.signed_volume.to_bits(),
        final_report.signed_volume.to_bits()
    );
    let independent = source.topology_report();
    assert_eq!(fast.report.topology_before, independent);
    assert_eq!(
        fast.report.topology_before.signed_volume.to_bits(),
        independent.signed_volume.to_bits()
    );
    fast
}

fn closed_torus(major: u32, minor: u32) -> Mesh {
    // Construct an indexed periodic torus locally, including wraparound faces.
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for ring in 0..major {
        let u = std::f32::consts::TAU * ring as f32 / major as f32;
        for side in 0..minor {
            let v = std::f32::consts::TAU * side as f32 / minor as f32;
            let radius = 1.0 + 0.3 * v.cos();
            points.push([radius * u.cos(), radius * u.sin(), 0.3 * v.sin()]);
            let a = ring * minor + side;
            let b = ((ring + 1) % major) * minor + side;
            let c = ((ring + 1) % major) * minor + (side + 1) % minor;
            let d = ring * minor + (side + 1) % minor;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    Mesh::new(points, faces).unwrap()
}

fn closed_sources() -> Vec<Mesh> {
    vec![
        primitives::cube(2.0).unwrap(),
        primitives::uv_sphere(1.0, 18, 9).unwrap(),
        primitives::deformed_sphere(1.0, 24, 12).unwrap(),
        closed_torus(14, 10),
    ]
}

#[test]
fn invariant_final_report_preserves_orphans_multishells_and_quality_stops() {
    let cube = primitives::cube(2.0).unwrap();
    let mut points = cube.vertices().to_vec();
    let mut faces = cube.triangles().to_vec();
    let offset = points.len() as u32;
    points.extend(cube.vertices().iter().map(|p| [p[0] + 5.0, p[1], p[2]]));
    faces.extend(cube.triangles().iter().map(|t| t.map(|v| v + offset)));
    points.push([-0.0, 0.0, 17.0]);
    let multishell = Mesh::new(points, faces).unwrap();
    let tetrahedron = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap();
    let mut productive = 0;
    for source in [multishell, tetrahedron, closed_torus(10, 8)] {
        for compact in [false, true] {
            for limit in [None, Some(0.0), Some(0.001)] {
                for placement in [
                    SimplifyPlacement::EdgeConstrained,
                    SimplifyPlacement::Unconstrained,
                ] {
                    let options = MeshSimplifyOptions {
                        compact_unreferenced_vertices: compact,
                        maximum_quadric_error: limit,
                        placement,
                        ..MeshSimplifyOptions::triangle_ratio(0.5)
                    };
                    let result = check_classification(&source, options);
                    let full = result.mesh.topology_report();
                    assert_eq!(result.report.topology_after, full);
                    assert_eq!(
                        result.report.topology_after.signed_volume.to_bits(),
                        full.signed_volume.to_bits()
                    );
                    productive += usize::from(result.report.accepted_collapses > 0);
                }
            }
        }
    }
    assert!(productive > 0);
}

#[test]
fn closed_edge_report_recomputes_public_degeneracy_reference_and_volume_bits() {
    let cube = primitives::cube(2.0).unwrap();
    for scale in [f32::MIN_POSITIVE, 1.0, 1.0e30] {
        for degenerate in [false, true] {
            let mut points: Vec<_> = cube
                .vertices()
                .iter()
                .map(|p| {
                    if degenerate {
                        [p[0] * scale, -0.0, 0.0]
                    } else {
                        p.map(|x| x * scale)
                    }
                })
                .collect();
            points.push([0.0, -0.0, 0.0]);
            let source = Mesh::new(points, cube.triangles().to_vec()).unwrap();
            let actual = TopologyReport::analyze_closed_edge_incidence(&source);
            let expected = source.topology_report();
            assert_eq!(actual, expected);
            assert_eq!(
                actual.signed_volume.to_bits(),
                expected.signed_volume.to_bits()
            );
            assert_eq!(actual.unreferenced_vertices, 1);
            if degenerate {
                assert_eq!(actual.degenerate_triangles, cube.triangle_count());
            }
        }
    }
}

#[test]
#[ignore = "manual exact frozen SFP1 complete-result gate"]
fn invariant_final_report_frozen_four_complete_results() {
    let root = std::env::var("PHOTONMESH_SIMPLIFICATION_FIXTURES").unwrap();
    for name in [
        "cube-grid-8",
        "sphere-deformed-24x12",
        "sheet-grid-8",
        "nonmanifold-grid-8",
    ] {
        let bytes = std::fs::read(std::path::Path::new(&root).join(format!("{name}.sfp"))).unwrap();
        assert_eq!(&bytes[..4], b"SFP1");
        let words: Vec<_> = bytes[4..]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (nv, nf, target, policy) = (
            words[0] as usize,
            words[1] as usize,
            words[2] as usize,
            words[3],
        );
        assert!(nv <= 1_000_000 && nf <= 2_000_000 && target < nf && policy & !7 == 0);
        assert_eq!(bytes.len(), 20 + 12 * (nv + nf));
        let points = words[4..4 + nv * 3]
            .chunks_exact(3)
            .map(|p| {
                [
                    f32::from_bits(p[0]),
                    f32::from_bits(p[1]),
                    f32::from_bits(p[2]),
                ]
            })
            .collect();
        let faces = words[4 + nv * 3..]
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let source = Mesh::new(points, faces).unwrap();
        let options = MeshSimplifyOptions {
            boundary: if policy & 1 != 0 {
                SimplifyBoundaryPolicy::Allow
            } else {
                SimplifyBoundaryPolicy::Preserve
            },
            non_manifold: if policy & 2 != 0 {
                SimplifyNonManifoldPolicy::Allow
            } else {
                SimplifyNonManifoldPolicy::Preserve
            },
            orientation_conflicts: if policy & 4 != 0 {
                SimplifyOrientationConflictPolicy::Allow
            } else {
                SimplifyOrientationConflictPolicy::Preserve
            },
            ..MeshSimplifyOptions::triangle_count(target)
        };
        let actual = check_classification(&source, options);
        queue_census::start();
        let observed = simplify_mesh_impl::<true, true>(&source, options).unwrap();
        let census = queue_census::finish();
        assert_complete_result(&actual, &observed);
        let (shadowed, commits, recycled_edges, recycled_facets) =
            shared_topology_trial::capture_mutation(&source, || {
                simplify_mesh_impl::<true, true>(&source, options).unwrap()
            });
        assert_complete_result(&actual, &shadowed);
        assert_eq!(commits, actual.report.accepted_collapses);
        eprintln!(
            "shared topology original-plan commits {name}: commits={commits} recycled_edges={recycled_edges} recycled_facets={recycled_facets}"
        );
        assert_eq!(census.conflicting_current_payloads, 0);
        assert_eq!(
            census.popped_stale_records,
            actual.report.rejections.stale_candidates
        );
        assert_eq!(
            census.popped_current_records + census.popped_stale_records,
            census.initial_pushes + census.refresh_pushes - census.final_records,
        );
        assert!(census.popped_current_records >= actual.report.candidate_attempts);
        assert_eq!(census.snapshots, actual.report.accepted_collapses + 2);
        assert_eq!(
            census.initial_pushes + census.refresh_pushes - census.final_records,
            actual.report.candidate_attempts + actual.report.rejections.stale_candidates,
        );
        eprintln!("simplification queue census {name}: {census:?}");
        assert!(actual.report.accepted_collapses > 0, "{name}");
        assert_eq!(actual.report.topology_after, actual.mesh.topology_report());
        // Untimed actual scheduling census, not a heap-cost or speed estimate.
        // Keep the complete-result assertions above: diagnostics must not
        // replace correctness or narrow the rich-output benchmark contract.
        eprintln!(
            "simplification census {name}: source_faces={} target={} attempts={} accepted={} rejections={:?}",
            source.triangle_count(),
            target,
            actual.report.candidate_attempts,
            actual.report.accepted_collapses,
            actual.report.rejections,
        );
    }
}

#[test]
fn closed_classification_matches_complete_reference_across_quality_contracts() {
    let mut productive_runs = 0;
    for source in closed_sources() {
        assert!(source.topology_report().is_closed_manifold());
        for ratio in [0.75, 0.5, 0.25] {
            for placement in [
                SimplifyPlacement::EdgeConstrained,
                SimplifyPlacement::Unconstrained,
            ] {
                for deviation in [0.0, 0.25, std::f64::consts::FRAC_PI_2, std::f64::consts::PI] {
                    let options = MeshSimplifyOptions {
                        placement,
                        maximum_normal_deviation_radians: deviation,
                        ..MeshSimplifyOptions::triangle_ratio(ratio)
                    };
                    let result = check_classification(&source, options);
                    productive_runs += usize::from(result.report.accepted_collapses > 1);
                }
            }
        }
    }
    // Equality must not pass solely because every source was held fixed.
    assert!(productive_runs > 0);
}

#[test]
fn shared_topology_original_plan_observer_preserves_complete_bits_and_source() {
    let mut sources = closed_sources();
    for (_, source) in fallback_sources() {
        // Explicit private builder admission, not a new public input policy.
        // Existing original repeated-index regressions remain unchanged.
        if source
            .triangles()
            .iter()
            .all(|&[a, b, c]| a != b && b != c && c != a)
        {
            sources.push(source);
        }
    }
    let mut productive = 0;
    for source in sources {
        for striped in [false, true] {
            let source = attributed(&source, striped);
            let unchanged = Mesh::new_with_attributes(
                source.vertices().to_vec(),
                source.triangles().to_vec(),
                source.attributes().clone(),
                source.triangle_materials().map(<[u32]>::to_vec),
            )
            .unwrap();
            for placement in [
                SimplifyPlacement::EdgeConstrained,
                SimplifyPlacement::Unconstrained,
            ] {
                for attributes in [
                    SimplifyAttributePolicy::Interpolate,
                    SimplifyAttributePolicy::KeepRepresentative,
                ] {
                    let options = MeshSimplifyOptions {
                        placement,
                        attributes,
                        boundary: SimplifyBoundaryPolicy::Allow,
                        non_manifold: SimplifyNonManifoldPolicy::Allow,
                        orientation_conflicts: SimplifyOrientationConflictPolicy::Allow,
                        coincident_index_seams: SimplifySeamPolicy::Allow,
                        material_seams: SimplifySeamPolicy::Allow,
                        maximum_normal_deviation_radians: 0.7,
                        ..MeshSimplifyOptions::triangle_ratio(0.5)
                    };
                    let original = check_classification(&source, options);
                    let (shadowed, commits, _, _) =
                        shared_topology_trial::capture_mutation(&source, || {
                            simplify_mesh(&source, options).unwrap()
                        });
                    assert_complete_result(&original, &shadowed);
                    assert_eq!(commits, original.report.accepted_collapses);
                    assert_eq!(source, unchanged);
                    assert_channel_bits(Some(source.vertices()), Some(unchanged.vertices()));
                    let a = source.attributes();
                    let b = unchanged.attributes();
                    assert_channel_bits(a.normals.as_deref(), b.normals.as_deref());
                    assert_channel_bits(a.tangents.as_deref(), b.tangents.as_deref());
                    assert_channel_bits(a.tex_coords_0.as_deref(), b.tex_coords_0.as_deref());
                    assert_channel_bits(a.colors_0.as_deref(), b.colors_0.as_deref());
                    productive += usize::from(commits > 1);
                }
            }
        }
    }
    assert!(
        productive > 10,
        "observer must traverse productive plan streams"
    );
}

fn transformed(source: &Mesh, scale: f32, shift: [f32; 3]) -> Mesh {
    let points = source
        .vertices()
        .iter()
        .map(|point| std::array::from_fn(|axis| point[axis] * scale + shift[axis]))
        .collect();
    Mesh::new(points, source.triangles().to_vec()).unwrap()
}

fn attributed(source: &Mesh, striped_materials: bool) -> Mesh {
    let attributes = MeshAttributes {
        normals: Some(
            source
                .vertices()
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    if i % 7 == 0 {
                        [0.0, -0.0, 0.0]
                    } else {
                        [p[0] + 0.125, p[1], p[2] - 0.25]
                    }
                })
                .collect(),
        ),
        tangents: Some(
            (0..source.vertex_count())
                .map(|i| {
                    [
                        1.0,
                        (i % 3) as f32 * 0.125,
                        -0.0,
                        if i % 2 == 0 { 1.0 } else { -1.0 },
                    ]
                })
                .collect(),
        ),
        tex_coords_0: Some(
            (0..source.vertex_count())
                .map(|i| [i as f32 / 32.0, (i % 11) as f32 / 16.0])
                .collect(),
        ),
        colors_0: Some(
            (0..source.vertex_count())
                .map(|i| [(i % 5) as f32 * 0.125, 0.5, (i % 7) as f32 * 0.125, 1.0])
                .collect(),
        ),
    };
    let materials = (0..source.triangle_count())
        .map(|i| {
            if striped_materials {
                (i / 5 % 3) as u32
            } else {
                7
            }
        })
        .collect();
    Mesh::new_with_attributes(
        source.vertices().to_vec(),
        source.triangles().to_vec(),
        attributes,
        Some(materials),
    )
    .unwrap()
}

#[test]
fn scaled_translated_channels_and_materials_keep_complete_equivalence() {
    for base in [
        primitives::cube(2.0).unwrap(),
        primitives::deformed_sphere(1.0, 16, 8).unwrap(),
        closed_torus(10, 8),
    ] {
        for scale in [1.0 / 4096.0, 1.0, 4096.0] {
            let source = transformed(&base, scale, [7.0 * scale, -11.0 * scale, 3.0 * scale]);
            assert!(source.topology_report().is_closed_manifold());
            for striped in [false, true] {
                let source = attributed(&source, striped);
                for attributes in [
                    SimplifyAttributePolicy::Interpolate,
                    SimplifyAttributePolicy::KeepRepresentative,
                ] {
                    for material_seams in [SimplifySeamPolicy::Preserve, SimplifySeamPolicy::Allow]
                    {
                        for placement in [
                            SimplifyPlacement::EdgeConstrained,
                            SimplifyPlacement::Unconstrained,
                        ] {
                            let options = MeshSimplifyOptions {
                                attributes,
                                material_seams,
                                placement,
                                maximum_normal_deviation_radians: 0.7,
                                ..MeshSimplifyOptions::triangle_ratio(0.5)
                            };
                            check_classification(&source, options);
                        }
                    }
                }
            }
        }
    }
}

fn open_grid() -> Mesh {
    let n = 4_u32;
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            points.push([i as f32, j as f32, (i * j) as f32 / 32.0]);
        }
    }
    for j in 0..n {
        for i in 0..n {
            let a = j * (n + 1) + i;
            let b = a + 1;
            let c = a + n + 1;
            faces.push([a, b, c]);
            faces.push([b, c + 1, c]);
        }
    }
    Mesh::new(points, faces).unwrap()
}

fn fallback_sources() -> Vec<(&'static str, Mesh)> {
    let cube = primitives::cube(2.0).unwrap();
    let points = vec![
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut sources = vec![
        ("open grid", open_grid()),
        (
            "open cube",
            Mesh::new(cube.vertices().to_vec(), cube.triangles()[..10].to_vec()).unwrap(),
        ),
        (
            "nonmanifold edge",
            Mesh::new(points.clone(), vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]]).unwrap(),
        ),
        (
            "directed conflict",
            Mesh::new(points, vec![[0, 1, 2], [0, 1, 3]]).unwrap(),
        ),
    ];
    for reversed in [false, true] {
        let mut faces = cube.triangles().to_vec();
        let mut duplicate = faces[0];
        if reversed {
            duplicate.swap(1, 2);
        }
        faces.push(duplicate);
        sources.push((
            if reversed {
                "reversed duplicate"
            } else {
                "same-winding duplicate"
            },
            Mesh::new(cube.vertices().to_vec(), faces).unwrap(),
        ));
    }
    let mut seam_points = cube.vertices().to_vec();
    seam_points.push(seam_points[0]);
    let mut seam_faces = cube.triangles().to_vec();
    seam_faces[0][0] = 8;
    sources.push((
        "coincident indexed seam",
        Mesh::new(seam_points, seam_faces).unwrap(),
    ));
    let mut faces = cube.triangles().to_vec();
    faces.push([0, 0, 1]);
    sources.push((
        "repeated-index degeneracy",
        Mesh::new(cube.vertices().to_vec(), faces).unwrap(),
    ));
    let mut points = cube.vertices().to_vec();
    points.extend([[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]);
    let mut faces = cube.triangles().to_vec();
    faces.push([8, 9, 10]);
    sources.push(("collinear degeneracy", Mesh::new(points, faces).unwrap()));
    // Two separately closed components share one indexed vertex: a disconnected fan.
    let mut points = cube.vertices().to_vec();
    points.extend(
        cube.vertices()
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 6)
            .map(|(_, p)| [p[0] - 2.0, p[1] - 2.0, p[2] - 2.0]),
    );
    let mut faces = cube.triangles().to_vec();
    faces.extend(cube.triangles().iter().map(|face| {
        face.map(|v| {
            if v == 6 {
                0
            } else if v < 6 {
                v + 8
            } else {
                v + 7
            }
        })
    }));
    sources.push(("disconnected fan", Mesh::new(points, faces).unwrap()));
    sources
}

fn policy_options(mask: u32, ratio: f32, placement: SimplifyPlacement) -> MeshSimplifyOptions {
    MeshSimplifyOptions {
        boundary: if mask & 1 != 0 {
            SimplifyBoundaryPolicy::Allow
        } else {
            SimplifyBoundaryPolicy::Preserve
        },
        non_manifold: if mask & 2 != 0 {
            SimplifyNonManifoldPolicy::Allow
        } else {
            SimplifyNonManifoldPolicy::Preserve
        },
        orientation_conflicts: if mask & 4 != 0 {
            SimplifyOrientationConflictPolicy::Allow
        } else {
            SimplifyOrientationConflictPolicy::Preserve
        },
        material_seams: if mask & 8 != 0 {
            SimplifySeamPolicy::Allow
        } else {
            SimplifySeamPolicy::Preserve
        },
        coincident_index_seams: if mask & 16 != 0 {
            SimplifySeamPolicy::Allow
        } else {
            SimplifySeamPolicy::Preserve
        },
        placement,
        maximum_normal_deviation_radians: 0.6,
        ..MeshSimplifyOptions::triangle_ratio(ratio)
    }
}

#[test]
fn irregular_fallbacks_preserve_mesh_and_entire_report_under_independent_policies() {
    for (name, source) in fallback_sources() {
        let initial = InitialTopology::build(
            &source,
            MeshSimplifyOptions::default(),
            &build_vertex_triangles(&source),
        );
        let constraints = initial.summary();
        assert!(
            constraints.boundary_vertices > 0
                || constraints.non_manifold_vertices > 0
                || constraints.orientation_conflict_vertices > 0
                || constraints.degenerate_facet_vertices > 0,
            "fixture {name} unexpectedly qualifies for the regular-closed fast path"
        );
        for mask in [0, 1, 2, 4, 8, 16, 31] {
            for ratio in [0.75, 0.25] {
                for placement in [
                    SimplifyPlacement::EdgeConstrained,
                    SimplifyPlacement::Unconstrained,
                ] {
                    check_classification(&source, policy_options(mask, ratio, placement));
                }
            }
        }
    }
}

#[test]
fn rejected_irregular_inputs_keep_identical_errors_with_fast_classification() {
    for (_, source) in fallback_sources() {
        for options in [
            MeshSimplifyOptions {
                non_manifold: SimplifyNonManifoldPolicy::Reject,
                ..MeshSimplifyOptions::default()
            },
            MeshSimplifyOptions {
                orientation_conflicts: SimplifyOrientationConflictPolicy::Reject,
                ..MeshSimplifyOptions::default()
            },
        ] {
            let fast = simplify_mesh_impl::<true, true>(&source, options);
            let reference = simplify_mesh_impl::<true, false>(&source, options);
            for checked in [false, true] {
                let candidate = shared_topology_trial::simplify_engine(&source, options, checked);
                match (&fast, candidate) {
                    (Ok(expected), Ok(actual)) => assert_complete_result(expected, &actual),
                    (Err(expected), Err(actual)) => {
                        assert_eq!(format!("{expected:?}"), format!("{actual:?}"));
                    }
                    _ => panic!("shared topology changed reject-policy success/error"),
                }
            }
            match (fast, reference) {
                (Ok(a), Ok(b)) => assert_complete_result(&a, &b),
                (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}")),
                _ => panic!("classification changed reject-policy success/error"),
            }
        }
    }
}

#[test]
fn classification_remains_equivalent_with_reference_refresh() {
    for source in [
        primitives::deformed_sphere(1.0, 14, 7).unwrap(),
        closed_torus(10, 8),
    ] {
        let options = MeshSimplifyOptions {
            placement: SimplifyPlacement::Unconstrained,
            maximum_normal_deviation_radians: 0.9,
            ..MeshSimplifyOptions::triangle_ratio(0.25)
        };
        let fast = simplify_mesh_impl::<false, true>(&source, options).unwrap();
        let reference = simplify_mesh_impl::<false, false>(&source, options).unwrap();
        assert_complete_result(&fast, &reference);
    }
}

#[test]
fn successive_operations_preserve_complete_results_and_do_not_mutate_sources() {
    let source = attributed(&primitives::deformed_sphere(1.0, 18, 9).unwrap(), false);
    let source_positions = source
        .vertices()
        .iter()
        .map(|p| p.map(f32::to_bits))
        .collect::<Vec<_>>();
    let first_options = MeshSimplifyOptions::triangle_ratio(0.5);
    let first = check_classification(&source, first_options);
    assert!(first.report.accepted_collapses > 1);
    let second_options = MeshSimplifyOptions {
        placement: SimplifyPlacement::Unconstrained,
        maximum_normal_deviation_radians: 0.3,
        compact_unreferenced_vertices: false,
        ..MeshSimplifyOptions::triangle_ratio(0.5)
    };
    check_classification(&first.mesh, second_options);
    let unrelated = transformed(&closed_torus(12, 8), 4.0, [31.0, -7.0, 13.0]);
    check_classification(&unrelated, second_options);
    assert_complete_result(&check_classification(&source, first_options), &first);
    assert_eq!(
        source
            .vertices()
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect::<Vec<_>>(),
        source_positions
    );
}

#[test]
fn reused_initial_report_matches_public_validator_for_closed_and_irregular_sources() {
    let sources = closed_sources()
        .into_iter()
        .chain(fallback_sources().into_iter().map(|(_, mesh)| mesh));
    for source in sources {
        for scale in [1.0 / 4096.0, 1.0, 4096.0] {
            let source = transformed(&source, scale, [7.0 * scale, -11.0 * scale, 3.0 * scale]);
            let incidence = build_vertex_triangles(&source);
            let initial =
                InitialTopology::build(&source, MeshSimplifyOptions::default(), &incidence);
            let expected = source.topology_report();
            assert_eq!(initial.report, expected);
            assert_eq!(
                initial.report.signed_volume.to_bits(),
                expected.signed_volume.to_bits()
            );
        }
    }
}

#[test]
fn reused_initial_report_keeps_self_edge_and_unreferenced_vertex_semantics() {
    let points = vec![
        [0.0, -0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [8.0, 9.0, 10.0],
    ];
    for triangles in [
        vec![[0, 0, 0]],
        vec![[0, 0, 1]],
        vec![[0, 1, 0], [0, 0, 2]],
        vec![[0, 0, 1], [0, 0, 2], [0, 0, 1]],
        vec![[0, 1, 2], [0, 1, 2]],
        vec![[0, 1, 2], [0, 2, 1]],
    ] {
        let source = Mesh::new(points.clone(), triangles).unwrap();
        let initial = InitialTopology::build(
            &source,
            MeshSimplifyOptions::default(),
            &build_vertex_triangles(&source),
        );
        let expected = source.topology_report();
        assert_eq!(initial.report, expected);
        assert_eq!(
            initial.report.signed_volume.to_bits(),
            expected.signed_volume.to_bits()
        );
    }
}

#[test]
fn high_valence_refresh_keeps_complete_closed_and_material_fallback_results() {
    let source = primitives::uv_sphere(1.0, 96, 8).unwrap();
    for source in [source.clone(), attributed(&source, true)] {
        for placement in [
            SimplifyPlacement::EdgeConstrained,
            SimplifyPlacement::Unconstrained,
        ] {
            let options = MeshSimplifyOptions {
                placement,
                // Keep material boundaries present to exercise full refresh,
                // but authorize collapses so the check is not a held-fixed run.
                material_seams: SimplifySeamPolicy::Allow,
                ..MeshSimplifyOptions::triangle_ratio(0.75)
            };
            let fast = simplify_mesh_impl::<true, true>(&source, options).unwrap();
            let full_refresh = simplify_mesh_impl::<false, false>(&source, options).unwrap();
            assert_eq!(fast.mesh, full_refresh.mesh);
            assert_eq!(
                fast.report.vertex_provenance,
                full_refresh.report.vertex_provenance
            );
            // Full refresh can change stale/rejected candidate counters, but
            // the complete fast/classification-reference reports must agree.
            check_classification(&source, options);
            assert!(fast.report.accepted_collapses > 0);
            assert!(fast.report.topology_after.is_closed_manifold());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn closed_result_report_spans_the_parallel_cutoff() {
    let torus = closed_torus(128, 64);
    let mut points = torus.vertices().to_vec();
    let mut triangles = torus.triangles().to_vec();
    let offset = points.len() as u32;
    points.extend([[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 1.0, 0.0], [3.0, 0.0, 1.0]]);
    for triangle in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
        triangles.push(triangle.map(|v| v + offset));
    }
    points.push([0.0, -0.0, 9.0]);
    let source = Mesh::new(points, triangles).unwrap();
    let threshold = crate::topology::PARALLEL_REPORT_TRIANGLES;
    assert_eq!(source.triangle_count(), threshold + 4);
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        pool.install(|| {
            for count in [threshold - 2, threshold, threshold + 2] {
                for compact in [false, true] {
                    let result = simplify_mesh(&source, MeshSimplifyOptions {
                        target: SimplifyTarget::TriangleCount(count),
                        compact_unreferenced_vertices: compact,
                        ..MeshSimplifyOptions::default()
                    }).unwrap();
                    let expected = result.mesh.topology_report();
                    assert_eq!(expected.triangle_count, count);
                    assert_eq!(expected.unreferenced_vertices, usize::from(!compact));
                    let actual = &result.report.topology_after;
                    assert_eq!(actual, &expected);
                    assert_eq!(actual.signed_volume.to_bits(), expected.signed_volume.to_bits());
                }
            }
        });
    }
}
