use approx::assert_relative_eq;
use crater::{
    DegenerateFacePolicy, DuplicateFacePolicy, Mesh, MeshAttributes, MeshCleanupOptions,
    TriangleRemovalReason, VertexRemovalReason, VertexWeld, WeldAttributePolicy, cleanup_mesh,
    cleanup_mesh_geometry, primitives,
};

fn exact_geometry_options() -> MeshCleanupOptions {
    MeshCleanupOptions {
        weld: VertexWeld::Exact,
        weld_attributes: WeldAttributePolicy::KeepRepresentative,
        degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
        duplicate_faces: DuplicateFacePolicy::SameWinding,
        compact_unreferenced_vertices: true,
    }
}

#[test]
fn geometry_only_cleanup_matches_full_audit_for_clean_and_dirty_inputs() {
    let clean = primitives::cube(2.0).unwrap();
    assert_eq!(
        cleanup_mesh_geometry(&clean, exact_geometry_options()).unwrap(),
        clean
    );

    let cases = [
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-0.0, 0.0, 0.0],
                [9.0, 9.0, 9.0],
            ],
            vec![[0, 1, 2], [3, 1, 2]],
        )
        .unwrap(),
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 1, 2], [1, 2, 0], [0, 0, 3]],
        )
        .unwrap(),
    ];
    for mesh in cases {
        let expected = cleanup_mesh(&mesh, exact_geometry_options()).unwrap().mesh;
        assert_eq!(
            cleanup_mesh_geometry(&mesh, exact_geometry_options()).unwrap(),
            expected
        );
    }
}

#[test]
fn conservative_defaults_compact_without_healing_non_manifold_incidence() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [9.0, 9.0, 9.0],
        ],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    )
    .unwrap();
    let result = cleanup_mesh(&mesh, MeshCleanupOptions::default()).unwrap();

    assert_eq!(result.report.topology_before.non_manifold_edges, 1);
    assert_eq!(result.report.topology_before.unreferenced_vertices, 1);
    assert_eq!(result.report.topology_after.non_manifold_edges, 1);
    assert_eq!(result.report.topology_after.unreferenced_vertices, 0);
    assert_eq!(result.mesh.triangles(), mesh.triangles());
    assert!(result.report.vertex_merges.is_empty());
    assert!(result.report.triangle_removals.is_empty());
    assert_eq!(
        result.report.vertex_removals.as_slice(),
        [crater::VertexRemoval {
            source_vertex: 5,
            reason: VertexRemovalReason::UnreferencedInSource,
        }]
    );
    assert_eq!(
        result.report.source_vertex_to_output,
        vec![Some(0), Some(1), Some(2), Some(3), Some(4), None]
    );
}

#[test]
fn conservative_defaults_leave_a_closed_mesh_bit_identical() {
    let mesh = primitives::cube(2.0).unwrap();
    let result = mesh.cleaned(MeshCleanupOptions::default()).unwrap();

    assert_eq!(result.mesh, mesh);
    assert!(!result.report.changed());
    assert!(result.report.topology_before.is_closed_manifold());
    assert_eq!(result.report.topology_after, result.report.topology_before);
    assert_eq!(
        result.report.output_triangle_sources,
        (0..mesh.triangle_count() as u32).collect::<Vec<_>>()
    );
}

#[test]
fn exact_weld_preserves_all_channels_materials_and_bidirectional_provenance() {
    let attributes = MeshAttributes {
        normals: Some(vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]),
        tangents: Some(vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [-1.0, 0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0, -1.0],
            [0.0, 0.0, -1.0, -1.0],
        ]),
        tex_coords_0: Some((0..6).map(|index| [index as f32, 0.5]).collect()),
        colors_0: Some(
            (0..6)
                .map(|index| [index as f32 / 5.0, 0.25, 0.75, 1.0])
                .collect(),
        ),
    };
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 5, 4]],
        attributes.clone(),
        Some(vec![7, 9]),
    )
    .unwrap();
    let result = cleanup_mesh(
        &mesh,
        MeshCleanupOptions {
            weld: VertexWeld::Exact,
            ..MeshCleanupOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.mesh.vertex_count(), 4);
    assert_eq!(result.mesh.triangles(), &[[0, 1, 2], [0, 3, 1]]);
    assert_eq!(result.mesh.triangle_materials(), Some(&[7, 9][..]));
    assert_eq!(
        result.report.source_vertex_to_output,
        vec![Some(0), Some(1), Some(2), Some(0), Some(1), Some(3)]
    );
    assert_eq!(
        result.report.output_vertex_sources,
        vec![vec![0, 3], vec![1, 4], vec![2], vec![5]]
    );
    assert_eq!(
        result
            .report
            .vertex_merges
            .iter()
            .map(|merge| (
                merge.source_vertex,
                merge.representative_source_vertex,
                merge.output_vertex,
            ))
            .collect::<Vec<_>>(),
        vec![(3, 0, Some(0)), (4, 1, Some(1))]
    );
    let output_attributes = result.mesh.attributes();
    assert_eq!(
        output_attributes.normals.as_ref().unwrap()[0],
        [1.0, 0.0, 0.0]
    );
    assert_eq!(
        output_attributes.tangents.as_ref().unwrap()[1],
        [0.0, 1.0, 0.0, 1.0]
    );
    assert_eq!(
        output_attributes.tex_coords_0.as_ref().unwrap()[0],
        [0.0, 0.5]
    );
    assert_eq!(
        output_attributes.colors_0.as_ref().unwrap()[1],
        attributes.colors_0.unwrap()[1]
    );
}

#[test]
fn epsilon_weld_can_average_channels_deterministically() {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.01, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
        MeshAttributes {
            normals: Some(vec![
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ]),
            tangents: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, -1.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
            ]),
            tex_coords_0: Some(vec![
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.2, 0.4],
                [0.0, 0.0],
                [0.0, 0.0],
            ]),
            colors_0: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ]),
        },
        Some(vec![3, 5]),
    )
    .unwrap();
    let options = MeshCleanupOptions {
        weld: VertexWeld::Epsilon { distance: 0.02 },
        weld_attributes: WeldAttributePolicy::Average,
        ..MeshCleanupOptions::default()
    };
    let first = cleanup_mesh(&mesh, options).unwrap();
    let second = cleanup_mesh(&mesh, options).unwrap();

    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.report, second.report);
    assert_eq!(first.report.output_vertex_sources[0], vec![0, 3]);
    let attributes = first.mesh.attributes();
    let normal = attributes.normals.as_ref().unwrap()[0];
    assert_relative_eq!(normal[0], std::f32::consts::FRAC_1_SQRT_2, epsilon = 1.0e-6);
    assert_relative_eq!(normal[1], std::f32::consts::FRAC_1_SQRT_2, epsilon = 1.0e-6);
    let tangent = attributes.tangents.as_ref().unwrap()[0];
    assert_relative_eq!(
        tangent[0],
        std::f32::consts::FRAC_1_SQRT_2,
        epsilon = 1.0e-6
    );
    assert_relative_eq!(
        tangent[1],
        std::f32::consts::FRAC_1_SQRT_2,
        epsilon = 1.0e-6
    );
    assert_eq!(tangent[3], 1.0);
    assert_eq!(attributes.tex_coords_0.as_ref().unwrap()[0], [0.1, 0.2]);
    assert_eq!(
        attributes.colors_0.as_ref().unwrap()[0],
        [0.5, 0.0, 0.5, 1.0]
    );
    assert_eq!(first.mesh.triangle_materials(), Some(&[3, 5][..]));
}

#[test]
fn duplicate_policy_distinguishes_cyclic_and_reversed_facets() {
    let mesh = Mesh::new_with_attributes(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [1, 2, 0], [0, 2, 1], [0, 2, 3]],
        MeshAttributes::default(),
        Some(vec![10, 11, 12, 13]),
    )
    .unwrap();

    let same_winding = cleanup_mesh(
        &mesh,
        MeshCleanupOptions {
            duplicate_faces: DuplicateFacePolicy::SameWinding,
            ..MeshCleanupOptions::default()
        },
    )
    .unwrap();
    assert_eq!(same_winding.report.output_triangle_sources, vec![0, 2, 3]);
    assert_eq!(
        same_winding.mesh.triangle_materials(),
        Some(&[10, 12, 13][..])
    );
    assert!(matches!(
        same_winding.report.triangle_removals[0].reason,
        TriangleRemovalReason::DuplicateSameWinding {
            kept_source_triangle: 0
        }
    ));

    let any_winding = cleanup_mesh(
        &mesh,
        MeshCleanupOptions {
            duplicate_faces: DuplicateFacePolicy::AnyWinding,
            ..MeshCleanupOptions::default()
        },
    )
    .unwrap();
    assert_eq!(any_winding.report.output_triangle_sources, vec![0, 3]);
    assert_eq!(any_winding.mesh.triangle_materials(), Some(&[10, 13][..]));
    assert!(matches!(
        any_winding.report.triangle_removals[0].reason,
        TriangleRemovalReason::DuplicateSameWinding {
            kept_source_triangle: 0
        }
    ));
    assert!(matches!(
        any_winding.report.triangle_removals[1].reason,
        TriangleRemovalReason::DuplicateReversedWinding {
            kept_source_triangle: 0
        }
    ));
    assert_eq!(
        any_winding.report.source_triangle_to_output,
        vec![Some(0), None, None, Some(1)]
    );
}

#[test]
fn degenerate_removal_reports_repeated_collinear_and_small_area_facets() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0001, 0.0, 0.0],
            [0.0, 0.0001, 0.0],
        ],
        vec![[0, 1, 2], [0, 0, 1], [0, 1, 3], [0, 4, 5]],
    )
    .unwrap();
    let result = cleanup_mesh(
        &mesh,
        MeshCleanupOptions {
            degenerate_faces: DegenerateFacePolicy::Remove {
                minimum_area: 1.0e-8,
            },
            ..MeshCleanupOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.mesh.triangles(), &[[0, 1, 2]]);
    assert_eq!(result.report.topology_before.degenerate_triangles, 2);
    assert_eq!(result.report.topology_after.degenerate_triangles, 0);
    assert_eq!(result.report.removed_triangle_count(), 3);
    assert!(matches!(
        result.report.triangle_removals[0].reason,
        TriangleRemovalReason::RepeatedVertex {
            caused_by_weld: false
        }
    ));
    assert!(matches!(
        result.report.triangle_removals[1].reason,
        TriangleRemovalReason::AreaBelowMinimum { area: 0.0, .. }
    ));
    assert!(matches!(
        result.report.triangle_removals[2].reason,
        TriangleRemovalReason::AreaBelowMinimum { area, .. } if area > 0.0
    ));
    assert_eq!(
        result
            .report
            .vertex_removals
            .iter()
            .map(|removal| (removal.source_vertex, removal.reason))
            .collect::<Vec<_>>(),
        vec![
            (3, VertexRemovalReason::UnreferencedAfterFaceRemoval),
            (4, VertexRemovalReason::UnreferencedAfterFaceRemoval),
            (5, VertexRemovalReason::UnreferencedAfterFaceRemoval),
        ]
    );
}

#[test]
fn weld_created_degeneracy_and_discarded_group_remain_fully_auditable() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [0.001, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let result = cleanup_mesh(
        &mesh,
        MeshCleanupOptions {
            weld: VertexWeld::Epsilon { distance: 0.01 },
            degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
            ..MeshCleanupOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.report.output_triangle_sources, vec![1]);
    assert_eq!(result.report.triangle_removals[0].welded_indices, [0, 0, 2]);
    assert!(matches!(
        result.report.triangle_removals[0].reason,
        TriangleRemovalReason::RepeatedVertex {
            caused_by_weld: true
        }
    ));
    assert_eq!(result.report.vertex_merges.len(), 1);
    assert_eq!(result.report.vertex_merges[0].output_vertex, None);
    assert_eq!(
        result.report.source_vertex_to_output[..3],
        [None, None, None]
    );
    assert_eq!(
        result
            .report
            .vertex_removals
            .iter()
            .map(|entry| entry.source_vertex)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
}

#[test]
fn invalid_cleanup_thresholds_are_rejected_without_mutating_the_input() {
    let mesh = primitives::cube(1.0).unwrap();
    let original = mesh.clone();
    assert!(
        cleanup_mesh(
            &mesh,
            MeshCleanupOptions {
                weld: VertexWeld::Epsilon { distance: 0.0 },
                ..MeshCleanupOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        cleanup_mesh(
            &mesh,
            MeshCleanupOptions {
                degenerate_faces: DegenerateFacePolicy::Remove {
                    minimum_area: f32::NAN,
                },
                ..MeshCleanupOptions::default()
            }
        )
        .is_err()
    );
    assert_eq!(mesh, original);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "manual release-mode alternating 11-sample cleanup A/B benchmark"]
fn benchmark_spatial_weld_against_straightforward_scan() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let base = primitives::deformed_sphere(1.0, 128, 64).unwrap();
    let mut vertices = base.vertices().to_vec();
    vertices.extend(
        base.vertices()
            .iter()
            .map(|position| [position[0] + 1.0e-5, position[1], position[2]]),
    );
    let offset = base.vertex_count() as u32;
    let mut triangles = base.triangles().to_vec();
    triangles.extend(
        base.triangles()
            .iter()
            .map(|&[a, b, c]| [a + offset, b + offset, c + offset]),
    );
    let mesh = Mesh::new(vertices, triangles).unwrap();
    let distance = 2.0e-5;
    let options = MeshCleanupOptions {
        weld: VertexWeld::Epsilon { distance },
        compact_unreferenced_vertices: true,
        ..MeshCleanupOptions::default()
    };

    let reference = straightforward_epsilon_weld(&mesh, distance);
    let candidate = cleanup_mesh(&mesh, options).unwrap().mesh;
    assert_eq!(candidate, reference);

    black_box(straightforward_epsilon_weld(&mesh, distance));
    black_box(cleanup_mesh(&mesh, options).unwrap());
    let mut control = Vec::with_capacity(11);
    let mut candidate = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample & 1 == 0 {
            control.push(measure(|| {
                black_box(straightforward_epsilon_weld(&mesh, distance));
            }));
            candidate.push(measure(|| {
                black_box(cleanup_mesh(&mesh, options).unwrap());
            }));
        } else {
            candidate.push(measure(|| {
                black_box(cleanup_mesh(&mesh, options).unwrap());
            }));
            control.push(measure(|| {
                black_box(straightforward_epsilon_weld(&mesh, distance));
            }));
        }
    }

    let control_stats = distribution(&control);
    let candidate_stats = distribution(&candidate);
    eprintln!(
        "cleanup A/B: vertices={} triangles={} straightforward median/p95/p99/MAD={:.3}/{:.3}/{:.3}/{:.3} ms spatial={:.3}/{:.3}/{:.3}/{:.3} ms speedup={:.2}x",
        mesh.vertex_count(),
        mesh.triangle_count(),
        milliseconds(control_stats.median),
        milliseconds(control_stats.p95),
        milliseconds(control_stats.p99),
        milliseconds(control_stats.mad),
        milliseconds(candidate_stats.median),
        milliseconds(candidate_stats.p95),
        milliseconds(candidate_stats.p99),
        milliseconds(candidate_stats.mad),
        control_stats.median.as_secs_f64() / candidate_stats.median.as_secs_f64(),
    );
    assert!(candidate_stats.median < control_stats.median);

    fn straightforward_epsilon_weld(mesh: &Mesh, distance: f32) -> Mesh {
        let distance_squared = f64::from(distance) * f64::from(distance);
        let mut representatives = Vec::with_capacity(mesh.vertex_count());
        for (source, &position) in mesh.vertices().iter().enumerate() {
            let mut representative = source as u32;
            for (candidate, &candidate_representative) in representatives.iter().enumerate() {
                if candidate_representative != candidate as u32 {
                    continue;
                }
                let distance_squared_to_candidate = position
                    .into_iter()
                    .zip(mesh.vertices()[candidate])
                    .map(|(left, right)| {
                        let difference = f64::from(left) - f64::from(right);
                        difference * difference
                    })
                    .sum::<f64>();
                if distance_squared_to_candidate <= distance_squared {
                    representative = candidate as u32;
                    break;
                }
            }
            representatives.push(representative);
        }

        let mut representative_to_output = vec![None; mesh.vertex_count()];
        let mut vertices = Vec::new();
        for &representative in &representatives {
            if representative_to_output[representative as usize].is_none() {
                representative_to_output[representative as usize] = Some(vertices.len() as u32);
                vertices.push(mesh.vertices()[representative as usize]);
            }
        }
        let triangles = mesh
            .triangles()
            .iter()
            .map(|triangle| {
                triangle.map(|source| {
                    representative_to_output[representatives[source as usize] as usize].unwrap()
                })
            })
            .collect();
        Mesh::new(vertices, triangles).unwrap()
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
        let p95 = sorted[percentile_index(sorted.len(), 0.95)];
        let p99 = sorted[percentile_index(sorted.len(), 0.99)];
        let mut deviations = sorted
            .iter()
            .map(|&sample| sample.abs_diff(median))
            .collect::<Vec<_>>();
        deviations.sort_unstable();
        Distribution {
            median,
            p95,
            p99,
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
