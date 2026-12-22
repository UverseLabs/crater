use crater::{
    DomainBuildStrategy, DomainFaceSide, DomainResourceLimits, FaceDomainLabels, Mat4, Mesh,
    MeshAttributes, MeshDomainError, MeshDomainOptions, OpenDomainPolicy, Vec3,
    decompose_mesh_domains, primitives,
};

#[test]
fn closed_cube_has_inside_and_universe_with_outward_shells() {
    let mesh = attributed_cube();
    let domains = decompose_mesh_domains(&mesh, MeshDomainOptions::default()).unwrap();
    assert_eq!(domains.domain_count(), 2);
    let outer = domains.outer_domain().unwrap();
    let inner = 1 - outer;
    assert!(
        domains
            .labels()
            .iter()
            .all(|labels| labels.reversed == outer)
    );
    assert!(
        domains
            .labels()
            .iter()
            .all(|labels| labels.forward == inner)
    );

    let outer_shell = domains.domain_shell(outer).unwrap();
    let inner_shell = domains.domain_shell(inner).unwrap();
    assert_eq!(outer_shell.mesh.triangle_count(), 12);
    assert_eq!(inner_shell.mesh.triangle_count(), 12);
    assert!(outer_shell.mesh.topology_report().signed_volume < 0.0);
    assert!(inner_shell.mesh.topology_report().signed_volume > 0.0);
    assert!(
        outer_shell
            .triangle_provenance
            .iter()
            .all(|source| source.source_side == DomainFaceSide::Reversed && source.winding_reversed)
    );
    assert!(
        inner_shell
            .triangle_provenance
            .iter()
            .all(|source| source.source_side == DomainFaceSide::Forward && !source.winding_reversed)
    );
    assert_eq!(
        inner_shell.mesh.triangle_materials(),
        mesh.triangle_materials()
    );
    assert_eq!(
        outer_shell.mesh.attributes().normals.as_ref().unwrap()[0],
        [0.0, 0.0, 1.0]
    );
    assert_eq!(
        outer_shell.mesh.attributes().tangents.as_ref().unwrap()[0][3],
        -1.0
    );
}

#[test]
fn open_policy_is_typed_and_never_discards_soup_silently() {
    let triangle = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let connected = triangle
        .domain_labels(MeshDomainOptions::default())
        .unwrap();
    assert_eq!(connected.domain_count(), 1);
    assert_eq!(
        connected.labels(),
        &[FaceDomainLabels {
            reversed: 0,
            forward: 0
        }]
    );
    assert_eq!(connected.domain_shell(0).unwrap().mesh.triangle_count(), 2);

    let ignored = triangle
        .domain_labels(MeshDomainOptions {
            open_policy: OpenDomainPolicy::IgnoreFragments,
            ..MeshDomainOptions::default()
        })
        .unwrap();
    assert_eq!(ignored.domain_count(), 0);
    assert_eq!(ignored.labels()[0].reversed, ignored.sentinel());
    assert_eq!(ignored.labels()[0].forward, ignored.sentinel());
    assert_eq!(ignored.diagnostics().ignored_triangles, 1);

    let rejected = triangle.domain_labels(MeshDomainOptions {
        open_policy: OpenDomainPolicy::Reject,
        ..MeshDomainOptions::default()
    });
    assert!(matches!(
        rejected,
        Err(MeshDomainError::OpenInputRejected { boundary_edges: 3 })
    ));
}

#[test]
fn exact_face_stacks_use_a_deterministic_survivor_and_sentinel() {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [2, 1, 0]],
    )
    .unwrap();
    let domains = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
    assert_eq!(domains.domain_count(), 1);
    assert_eq!(domains.diagnostics().exact_face_stacks, 1);
    assert_eq!(domains.diagnostics().stacked_triangles_ignored, 1);
    assert_eq!(
        domains.labels()[0],
        FaceDomainLabels {
            reversed: 0,
            forward: 0,
        }
    );
    assert_eq!(
        domains.labels()[1],
        FaceDomainLabels {
            reversed: domains.sentinel(),
            forward: domains.sentinel(),
        }
    );
    let shell = domains.domain_shell(0).unwrap();
    assert_eq!(shell.mesh.triangle_count(), 2);
    assert!(
        shell
            .triangle_provenance
            .iter()
            .all(|provenance| provenance.source_triangle == 0)
    );
}

#[test]
fn disconnected_and_nested_closed_shells_resolve_global_domains() {
    let cube = primitives::cube(2.0).unwrap();
    let disjoint = concatenate(&[
        cube.clone(),
        cube.transformed(Mat4::from_translation(Vec3::X * 4.0))
            .unwrap(),
    ]);
    let disjoint_domains = disjoint
        .domain_labels(MeshDomainOptions::default())
        .unwrap();
    assert_eq!(disjoint_domains.domain_count(), 3);
    assert_eq!(disjoint_domains.split().unwrap().len(), 3);

    let outer = primitives::cube(4.0).unwrap();
    let inner = primitives::cube(1.0).unwrap();
    let nested = concatenate(&[outer, inner]);
    let nested_domains = nested.domain_labels(MeshDomainOptions::default()).unwrap();
    assert_eq!(nested_domains.domain_count(), 3);
    let mut counts = nested_domains
        .split()
        .unwrap()
        .into_iter()
        .map(|shell| shell.mesh.triangle_count())
        .collect::<Vec<_>>();
    counts.sort_unstable();
    assert_eq!(counts, vec![12, 12, 24]);

    // Deliberately order deepest-to-shallowest: the universe must be found
    // from actual nesting, not assumed to belong to source bundle zero.
    let triple_nested = concatenate(&[
        primitives::cube(1.0).unwrap(),
        primitives::cube(4.0).unwrap(),
        primitives::cube(6.0).unwrap(),
    ]);
    let triple_domains = triple_nested
        .domain_labels(MeshDomainOptions::default())
        .unwrap();
    assert_eq!(triple_domains.domain_count(), 4);
    let mut triple_counts = triple_domains
        .split()
        .unwrap()
        .into_iter()
        .map(|shell| shell.mesh.triangle_count())
        .collect::<Vec<_>>();
    triple_counts.sort_unstable();
    assert_eq!(triple_counts, vec![12, 12, 24, 24]);
}

#[test]
fn non_manifold_radial_fan_separates_three_closed_tetrahedral_cells() {
    let mesh = tetrahedra_sharing_edge();
    assert!(mesh.topology_report().non_manifold_edges > 0);
    let domains = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
    assert_eq!(domains.domain_count(), 4);
    assert!(domains.diagnostics().non_manifold_edges > 0);
    assert_eq!(domains.diagnostics().ambiguous_radial_edges, 0);
    let shells = domains.split().unwrap();
    assert_eq!(
        shells
            .iter()
            .map(|shell| shell.mesh.triangle_count())
            .sum::<usize>(),
        24
    );
    assert!(shells.iter().all(|shell| {
        let topology = shell.mesh.topology_report();
        topology.boundary_edges == 0 && topology.orientation_conflicts == 0
    }));
    assert_eq!(
        shells
            .iter()
            .filter(|shell| shell.mesh.topology_report().signed_volume < 0.0)
            .count(),
        1
    );
}

#[test]
fn nearly_parallel_embedded_tetrahedra_keep_distinct_domains() {
    // Two positively oriented tetrahedra meet only at the z-axis. Their
    // angular intervals are disjoint, but all four atan2 angles round to the
    // same f64. Interleave the face IDs so they cannot provide angular order.
    let h = 2.0_f32.powi(-90);
    let points = [
        [0., 0., 0.], [0., 0., 1.], [1., h, 0.5], [1., 2. * h, 0.5],
        [1., 3. * h, 0.5], [1., 4. * h, 0.5],
    ];
    let triangles = vec![
        [0, 2, 1], [0, 4, 1], [0, 1, 3], [0, 1, 5],
        [1, 2, 3], [0, 3, 2], [1, 4, 5], [0, 5, 4],
    ];
    for shift in 0..3 {
        for sign in [1.0, -1.0] {
            // Proper rotations cover all projection axes and edge directions.
            let vertices = points.iter().map(|&[x, y, z]| {
                let mut p = [x, sign * y, sign * z];
                p.rotate_left(shift);
                p
            }).collect();
            let mesh = Mesh::new(vertices, triangles.clone()).unwrap();
            let result = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
            assert_eq!(result.domain_count(), 3);
            let labels = result.labels();
            assert_ne!(labels[0].forward, labels[1].forward);
            assert!(labels.iter().all(|p| Some(p.reversed) == result.outer_domain()));
            for (i, tetrahedron) in [0, 1, 0, 1, 0, 0, 1, 1].into_iter().enumerate() {
                assert_eq!(labels[i].forward, labels[tetrahedron].forward);
                assert_ne!(labels[i].forward, labels[i].reversed);
            }
        }
    }
}

#[test]
fn collinear_triangle_marks_each_radial_edge_ambiguous() {
    let mesh = Mesh::new(
        vec![[0., 0., 0.], [1., 1., 1.], [2., 2., 2.]],
        vec![[0, 1, 2]],
    ).unwrap();
    let domains = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
    assert_eq!(domains.diagnostics().ambiguous_radial_edges, 3);
}

#[test]
fn grouped_edges_preserve_source_side_ids_across_disjoint_shells_and_face_stacks() {
    // Interleave the faces of 347 outward-wound tetrahedra to exercise the large
    // edge table with an input order unrelated to the source vertex IDs.
    const COUNT: usize = 347;
    let mut vertices = Vec::new();
    for island in 0..COUNT {
        let x = (island * 3) as f32;
        vertices.extend([[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.], [x, 0., 1.]]);
    }
    let mut triangles = Vec::new();
    let mut interiors = [0u32; COUNT];
    let mut expected = Vec::new();
    for (face, corners) in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]].into_iter().enumerate() {
        for position in 0..COUNT {
            let island = (37 * position + 13 * face) % COUNT;
            if face == 0 {
                interiors[island] = position as u32 + 1;
            }
            triangles.push(corners.map(|corner| (4 * island) as u32 + corner));
            expected.push(FaceDomainLabels { reversed: 0, forward: interiors[island] });
        }
    }
    let sentinel = COUNT as u32 + 1;
    for first in [2, 33, COUNT + 7] {
        let [a, b, c] = triangles[first];
        triangles.push([b, a, c]);
        expected.push(FaceDomainLabels { reversed: sentinel, forward: sentinel });
    }
    let mesh = Mesh::new(vertices, triangles).unwrap();
    for build_strategy in [DomainBuildStrategy::SortedEvents, DomainBuildStrategy::ReferenceLinear] {
        let domains = mesh.domain_labels(MeshDomainOptions {
            build_strategy,
            ..MeshDomainOptions::default()
        }).unwrap();
        assert_eq!(domains.labels(), expected);
        assert_eq!(domains.outer_domain(), Some(0));
        assert_eq!(domains.sentinel(), sentinel);
        assert_eq!(domains.diagnostics().exact_face_stacks, 3);
        assert_eq!(domains.diagnostics().connected_bundles, COUNT);
        assert_eq!(domains.side_count(0), Some(4 * COUNT));
    }
}

#[test]
fn ordered_domains_match_reference_with_separated_regular_runs_and_radial_fans() {
    // Exceed the bucketed edge-table threshold. Each island contains one
    // six-incident edge and several ordinary two-face runs in edge order.
    let island = tetrahedra_sharing_edge();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for copy in 0..116 {
        let offset = vertices.len() as u32;
        vertices.extend(
            island
                .vertices()
                .iter()
                .map(|&[x, y, z]| [x + 8.0 * copy as f32, y, z]),
        );
        triangles.extend(
            island
                .triangles()
                .iter()
                .map(|face| face.map(|i| i + offset)),
        );
    }
    for case in 0..3 {
        let mut faces = triangles.clone();
        if case == 1 {
            // A late winding conflict requires all ordinary two-face unions.
            faces.last_mut().unwrap().swap(0, 1);
        } else if case == 2 {
            let face = *faces.last().unwrap();
            faces.push(face);
        }
        let mesh = Mesh::new(vertices.clone(), faces).unwrap();
        for exclude_outer_domain in [false, true] {
            let labels = |build_strategy| {
                mesh.domain_labels(MeshDomainOptions {
                    build_strategy,
                    exclude_outer_domain,
                    ..MeshDomainOptions::default()
                })
                .unwrap()
            };
            let sorted = labels(DomainBuildStrategy::SortedEvents);
            let reference = labels(DomainBuildStrategy::ReferenceLinear);
            assert_eq!(sorted.labels(), reference.labels());
            assert_eq!(sorted.diagnostics(), reference.diagnostics());
            assert_eq!(sorted.outer_domain(), reference.outer_domain());
            assert_eq!(sorted.sentinel(), reference.sentinel());
            for domain in 0..reference.domain_count() {
                assert_eq!(sorted.side_count(domain), reference.side_count(domain));
            }
        }
    }
}

#[test]
fn exact_reference_and_sorted_paths_have_identical_labels_and_shells() {
    let mesh = concatenate(&[
        primitives::cube(4.0).unwrap(),
        primitives::cube(1.0).unwrap(),
    ]);
    let sorted = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
    let reference = mesh
        .domain_labels(MeshDomainOptions {
            build_strategy: DomainBuildStrategy::ReferenceLinear,
            ..MeshDomainOptions::default()
        })
        .unwrap();
    assert_eq!(sorted.labels(), reference.labels());
    assert_eq!(sorted.domain_count(), reference.domain_count());
    for domain in 0..sorted.domain_count() {
        assert_eq!(
            sorted.domain_shell(domain).unwrap().mesh,
            reference.domain_shell(domain).unwrap().mesh
        );
    }
}

#[test]
fn exclusion_resource_limits_and_invalid_domains_are_explicit() {
    let cube = primitives::cube(2.0).unwrap();
    let excluded = cube
        .domain_labels(MeshDomainOptions {
            exclude_outer_domain: true,
            ..MeshDomainOptions::default()
        })
        .unwrap();
    assert_eq!(excluded.domain_count(), 1);
    assert!(excluded.outer_domain().is_none());
    assert!(excluded.outer_domain_excluded());
    assert!(
        excluded
            .labels()
            .iter()
            .all(|labels| labels.reversed == excluded.sentinel())
    );
    assert!(matches!(
        excluded.domain_shell(1),
        Err(MeshDomainError::InvalidDomain { .. })
    ));

    let error = cube.domain_labels(MeshDomainOptions {
        limits: DomainResourceLimits {
            max_edge_events: 1,
            ..DomainResourceLimits::default()
        },
        ..MeshDomainOptions::default()
    });
    assert!(matches!(
        error,
        Err(MeshDomainError::ResourceLimit {
            resource: "edge events",
            ..
        })
    ));

    let domain_error = cube.domain_labels(MeshDomainOptions {
        limits: DomainResourceLimits {
            max_domains: 1,
            ..DomainResourceLimits::default()
        },
        ..MeshDomainOptions::default()
    });
    assert!(matches!(
        domain_error,
        Err(MeshDomainError::ResourceLimit {
            resource: "domains",
            ..
        })
    ));

    let nested = concatenate(&[
        primitives::cube(4.0).unwrap(),
        primitives::cube(1.0).unwrap(),
    ]);
    let nesting_error = nested.domain_labels(MeshDomainOptions {
        limits: DomainResourceLimits {
            max_nesting_pairs: 0,
            ..DomainResourceLimits::default()
        },
        ..MeshDomainOptions::default()
    });
    assert!(matches!(
        nesting_error,
        Err(MeshDomainError::ResourceLimit {
            resource: "nesting candidate pairs",
            ..
        })
    ));

    let domains = cube.domain_labels(MeshDomainOptions {
        limits: DomainResourceLimits {
            max_output_triangles: 1,
            ..DomainResourceLimits::default()
        },
        ..MeshDomainOptions::default()
    });
    // Analysis is independent of extraction ceilings.
    let domains = domains.unwrap();
    assert!(matches!(
        domains.domain_shell(0),
        Err(MeshDomainError::ResourceLimit {
            resource: "domain shell triangles",
            ..
        })
    ));
}

#[test]
fn extreme_finite_coordinates_and_repeat_runs_are_deterministic() {
    let scale = 1.0e30_f32;
    let mesh = Mesh::new(
        vec![
            [-scale, -scale, -scale],
            [scale, -scale, -scale],
            [scale, scale, -scale],
            [-scale, scale, -scale],
            [-scale, -scale, scale],
            [scale, -scale, scale],
            [scale, scale, scale],
            [-scale, scale, scale],
        ],
        primitives::cube(2.0).unwrap().triangles().to_vec(),
    )
    .unwrap();
    let first = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
    for _ in 0..8 {
        let next = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
        assert_eq!(next.labels(), first.labels());
        assert_eq!(next.diagnostics(), first.diagnostics());
        assert_eq!(next.outer_domain(), first.outer_domain());
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode correctness-gated domain edge-table A/B"]
fn benchmark_sorted_events_against_reference_linear() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mesh = primitives::uv_sphere(1.0, 48, 24).unwrap();
    let expected = mesh
        .domain_labels(MeshDomainOptions {
            build_strategy: DomainBuildStrategy::ReferenceLinear,
            ..MeshDomainOptions::default()
        })
        .unwrap();
    let actual = mesh.domain_labels(MeshDomainOptions::default()).unwrap();
    assert_eq!(actual.labels(), expected.labels());
    assert_eq!(actual.domain_count(), expected.domain_count());

    let mut control = Vec::with_capacity(11);
    let mut candidate = Vec::with_capacity(11);
    for iteration in 0..11 {
        let run = |strategy| {
            measure(|| {
                black_box(
                    mesh.domain_labels(MeshDomainOptions {
                        build_strategy: strategy,
                        ..MeshDomainOptions::default()
                    })
                    .unwrap(),
                );
            })
        };
        if iteration & 1 == 0 {
            control.push(run(DomainBuildStrategy::ReferenceLinear));
            candidate.push(run(DomainBuildStrategy::SortedEvents));
        } else {
            candidate.push(run(DomainBuildStrategy::SortedEvents));
            control.push(run(DomainBuildStrategy::ReferenceLinear));
        }
    }
    let reference = median(&mut control);
    let sorted = median(&mut candidate);
    eprintln!(
        "domain edge-table A/B: triangles={} reference={:.3} ms sorted={:.3} ms speedup={:.2}x",
        mesh.triangle_count(),
        reference.as_secs_f64() * 1_000.0,
        sorted.as_secs_f64() * 1_000.0,
        reference.as_secs_f64() / sorted.as_secs_f64(),
    );
    assert!(sorted < reference);

    fn measure(mut operation: impl FnMut()) -> Duration {
        let started = Instant::now();
        operation();
        started.elapsed()
    }

    fn median(samples: &mut [Duration]) -> Duration {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
}

fn attributed_cube() -> Mesh {
    let cube = primitives::cube(2.0).unwrap();
    Mesh::new_with_attributes(
        cube.vertices().to_vec(),
        cube.triangles().to_vec(),
        MeshAttributes {
            normals: Some(vec![[0.0, 0.0, -1.0]; cube.vertex_count()]),
            tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; cube.vertex_count()]),
            tex_coords_0: Some(vec![[0.5, 0.5]; cube.vertex_count()]),
            colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; cube.vertex_count()]),
        },
        Some((0..cube.triangle_count() as u32).collect()),
    )
    .unwrap()
}

fn concatenate(meshes: &[Mesh]) -> Mesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for mesh in meshes {
        let offset = vertices.len() as u32;
        vertices.extend_from_slice(mesh.vertices());
        triangles.extend(
            mesh.triangles()
                .iter()
                .map(|&[a, b, c]| [a + offset, b + offset, c + offset]),
        );
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn tetrahedra_sharing_edge() -> Mesh {
    let mut vertices = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    let mut triangles = Vec::new();
    for sector in 0..3 {
        let angle = sector as f32 * std::f32::consts::TAU / 3.0;
        let a = [angle.cos() * 2.0, angle.sin() * 2.0, 0.0];
        let b_angle = angle + 0.55;
        let b = [b_angle.cos() * 2.0, b_angle.sin() * 2.0, 0.0];
        let ai = vertices.len() as u32;
        vertices.push(a);
        let bi = vertices.len() as u32;
        vertices.push(b);
        let tetra = [0, 1, ai, bi];
        let center = tetra
            .iter()
            .map(|&index| Vec3::from(vertices[index as usize]))
            .sum::<Vec3>()
            / 4.0;
        for mut face in [[0, 1, ai], [0, bi, 1], [0, ai, bi], [1, bi, ai]] {
            let [p0, p1, p2] = face.map(|index| Vec3::from(vertices[index as usize]));
            let normal = (p1 - p0).cross(p2 - p0);
            let centroid = (p0 + p1 + p2) / 3.0;
            if normal.dot(centroid - center) < 0.0 {
                face.swap(1, 2);
            }
            triangles.push(face);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}
