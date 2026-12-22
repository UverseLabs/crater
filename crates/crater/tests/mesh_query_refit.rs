use std::time::{Duration, Instant};

use crater::{
    FillRule, Mesh, MeshAttributes, MeshQuery, MeshQueryBatchError, MeshQueryBuildStrategy,
    MeshQueryRebuildReason, MeshQueryRefitError, MeshQueryRefitOptions, MeshQueryUpdateKind,
    PointLocation, PreparedRayBatch, Ray, RefittableMeshQuery, Vec3, primitives,
};

fn deformed_positions(mesh: &Mesh, vertices: &[u32], phase: f32) -> Vec<(u32, [f32; 3])> {
    vertices
        .iter()
        .map(|&vertex| {
            let source = Vec3::from(mesh.vertices()[vertex as usize]);
            let weight = (vertex as f32 * 0.618_034 + phase).sin();
            let displacement = Vec3::new(
                weight * 0.021,
                (weight * 1.7).cos() * 0.013,
                (weight * 0.73).sin() * 0.017,
            );
            (vertex, (source + displacement).to_array())
        })
        .collect()
}

#[test]
fn grazing_deformed_facet_matches_independent_f64_probe() {
    // Exact f32 source bits from Giant BCREFIT1 input 20199d0..., frame 1,
    // ray 3525, source triangle 1578380. Reduced to one facet; no repair.
    let vertices = [
        [0xbf74_83ea, 0xbea1_6d1b, 0xbec4_5757],
        [0xbf73_4740, 0xbea2_4da1, 0xbec6_7258],
        [0xbf74_1d0e, 0xbea3_1757, 0xbec7_1e18],
    ]
    .map(|point| point.map(f32::from_bits));
    let mesh = Mesh::new(vertices.to_vec(), vec![[0, 1, 2]]).unwrap();
    let ray = Ray::from_normalized(
        Vec3::from([0xc02f_1236, 0xbf52_1aa3, 0xbf21_0713].map(f32::from_bits)),
        Vec3::from([0x3f74_4a84, 0x3e89_fc26, 0x3e04_8a21].map(f32::from_bits)),
    )
    .unwrap();
    // Exhaustive independent f64 scan of the entire deformed source selected
    // this facet and this point. The bound is the ORIGINAL workload tolerance,
    // not an artificially tighter tolerance from the reduced fixture bounds.
    let expected = [
        -0.951_876_103_218_182,
        -0.316_993_215_672_489_84,
        -0.387_090_755_598_798_7,
    ];
    let tolerance = 7.399_513_867_047_166e-6;
    let mut failures = Vec::new();
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let query = MeshQuery::new_with_strategy(&mesh, strategy);
        let refit = RefittableMeshQuery::new_with_options(
            &mesh,
            MeshQueryRefitOptions {
                build_strategy: strategy,
                ..MeshQueryRefitOptions::default()
            },
        )
        .unwrap();
        for (kind, hit) in [
            ("immutable", query.raycast_max(ray, 7.378_980_6)),
            ("refittable", refit.raycast_max(ray, 7.378_980_6)),
        ] {
            let hit = hit.unwrap();
            let error = (0..3)
                .map(|axis| (f64::from(hit.position[axis]) - expected[axis]).abs())
                .fold(0.0_f64, f64::max);
            if error > tolerance {
                failures.push(format!(
                    "{strategy:?}/{kind}: error={error}, tolerance={tolerance}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

fn assert_query_parity(refittable: &RefittableMeshQuery) {
    let fresh = refittable.try_mesh_query_snapshot().unwrap();
    for sample in 0..37 {
        let phase = sample as f32 * 0.713;
        let point = Vec3::new(
            (phase * 0.91).sin() * 1.7,
            (phase * 1.31).cos() * 1.7,
            (phase * 0.53).sin() * 1.7,
        );
        assert_eq!(refittable.closest_point(point), fresh.closest_point(point));
        assert_eq!(
            refittable.signed_distance(point, FillRule::EvenOdd),
            fresh.signed_distance(point, FillRule::EvenOdd)
        );
        assert_eq!(
            refittable.classify(point, FillRule::EvenOdd, 1.0e-5),
            fresh.classify(point, FillRule::EvenOdd, 1.0e-5)
        );

        let direction =
            Vec3::new(phase.cos(), phase.sin(), 0.31 + (phase * 0.7).cos()).normalize_or_zero();
        let ray = Ray::new(point - direction * 3.0, direction).unwrap();
        assert_eq!(
            refittable.raycast_max(ray, 8.0),
            fresh.raycast_max(ray, 8.0)
        );
        assert_eq!(
            refittable.raycast_all(ray, 8.0),
            fresh.raycast_all(ray, 8.0)
        );
    }
}

#[test]
fn dirty_fraction_policy_covers_point_one_one_ten_and_fifty_percent() {
    let mesh = primitives::deformed_sphere(1.0, 96, 48).unwrap();
    let options = MeshQueryRefitOptions {
        rebuild_quality_ratio: f64::MAX,
        minimum_quality_rebuild_triangles: usize::MAX,
        ..MeshQueryRefitOptions::default()
    };
    for &(numerator, denominator) in &[(1_usize, 1_000_usize), (1, 100), (1, 10), (1, 2)] {
        let dirty_count = mesh
            .vertex_count()
            .saturating_mul(numerator)
            .div_ceil(denominator)
            .max(1);
        let vertices = (0..dirty_count as u32).collect::<Vec<_>>();
        let updates = deformed_positions(&mesh, &vertices, numerator as f32);
        let mut refittable = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
        let report = refittable.update_vertices(&updates).unwrap();

        assert_eq!(report.requested_vertex_updates, dirty_count);
        assert_eq!(report.dirty_vertices, dirty_count);
        assert!(report.dirty_triangles > 0);
        assert!(report.dirty_nodes >= report.dirty_leaf_nodes);
        assert_eq!(report.memory, refittable.memory());
        if numerator == 1 && denominator == 2 {
            assert_eq!(report.kind, MeshQueryUpdateKind::Rebuild);
            assert_eq!(
                report.rebuild_reason,
                Some(MeshQueryRebuildReason::DirtyTriangleFraction)
            );
            assert!(report.rebuilt_nodes > 0);
        } else {
            assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
            assert_eq!(report.rebuild_reason, None);
            assert!(report.refitted_leaf_nodes > 0);
        }
        assert_query_parity(&refittable);
    }
}

#[test]
fn repeated_sparse_skinned_updates_never_leave_stale_bounds() {
    let mesh = primitives::deformed_sphere(1.0, 72, 36).unwrap();
    let mut query = RefittableMeshQuery::new(&mesh).unwrap();
    let joint_vertices = (0..mesh.vertex_count() as u32)
        .filter(|vertex| vertex % 13 == 0)
        .collect::<Vec<_>>();

    for frame in 0..80 {
        let phase = frame as f32 * 0.083;
        let updates = deformed_positions(&mesh, &joint_vertices, phase);
        let report = query.update_vertices(&updates).unwrap();
        assert!(matches!(
            report.kind,
            MeshQueryUpdateKind::Refit | MeshQueryUpdateKind::Rebuild
        ));
        assert_query_parity(&query);
    }

    // First force a leaf to grow far away, then shrink it to its exact source
    // state. A grow-only or incomplete ancestor update fails this parity check.
    let vertex = joint_vertices[0];
    query
        .update_vertices(&[(vertex, [1_000.0, -700.0, 400.0])])
        .unwrap();
    assert_query_parity(&query);
    query
        .update_vertices(&[(vertex, mesh.vertices()[vertex as usize])])
        .unwrap();
    assert_query_parity(&query);
}

#[test]
fn shared_and_separated_dirty_ancestors_refit_once_in_bottom_up_order() {
    // Separate triangles make dirty-triangle counts exact. Reversing their
    // source order also keeps spatial position distinct from triangle ID.
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for triangle in 0..64_u32 {
        let x = (63 - triangle) as f32 * 4.0;
        let first = positions.len() as u32;
        positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
        triangles.push([first, first + 1, first + 2]);
    }
    let mesh = Mesh::new(positions, triangles).unwrap();
    let selected = [0_u32, 1, 31, 32, 62, 63];
    let edits = |ids: &[u32], height: f32| {
        ids.iter()
            .flat_map(|&triangle| {
                mesh.triangles()[triangle as usize].map(|vertex| {
                    let mut position = mesh.vertices()[vertex as usize];
                    position[2] = height;
                    (vertex, position)
                })
            })
            .collect::<Vec<_>>()
    };

    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let options = MeshQueryRefitOptions {
            build_strategy: strategy,
            rebuild_dirty_triangle_fraction: 1.0,
            rebuild_quality_ratio: f64::MAX,
            minimum_quality_rebuild_triangles: usize::MAX,
        };
        let individual_reports = selected
            .iter()
            .map(|&triangle| {
                let mut single = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
                single.update_vertices(&edits(&[triangle], 32.0)).unwrap()
            })
            .collect::<Vec<_>>();
        let individual_nodes = individual_reports
            .iter()
            .map(|report| report.dirty_nodes)
            .sum::<usize>();
        let longest_path = individual_reports
            .iter()
            .map(|report| report.dirty_nodes)
            .max()
            .unwrap();
        let mut query = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
        let mut expected_counts = None;
        let mut source_quality = None;

        for (frame, height) in [32.0, 0.0, -32.0, 0.0, 64.0, 0.0].into_iter().enumerate() {
            let mut updates = edits(&selected, height);
            if frame % 2 == 1 {
                updates.reverse();
            }
            let report = query.update_vertices(&updates).unwrap();
            assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
            assert_eq!(report.rebuild_reason, None);
            assert!(!report.rebuild_deferred);
            assert_eq!(report.requested_vertex_updates, selected.len() * 3);
            assert_eq!(report.dirty_vertices, selected.len() * 3);
            assert_eq!(report.dirty_triangles, selected.len());
            assert_eq!(report.refitted_leaf_nodes, report.dirty_leaf_nodes);
            assert_eq!(
                report.dirty_nodes,
                report.refitted_leaf_nodes + report.refitted_internal_nodes
            );
            assert_eq!(report.rebuilt_nodes, 0);
            assert_eq!(report.cumulative_refits, frame as u64 + 1);
            assert_eq!(report.cumulative_rebuilds, 0);
            // The batch must include distinct branches but count their shared
            // ancestors only once, regardless of edit-discovery order.
            assert!(report.dirty_nodes > longest_path);
            assert!(report.dirty_nodes < individual_nodes);
            let counts = (report.dirty_leaf_nodes, report.dirty_nodes);
            assert_eq!(*expected_counts.get_or_insert(counts), counts);
            if frame == 0 {
                source_quality = Some(report.quality_before);
            }
            if height == 0.0 {
                // Query parity alone cannot detect conservative stale bounds.
                // Restoring all positions must restore the hierarchy's cost.
                assert_eq!(Some(report.quality_after_refit), source_quality);
            }

            let rebuilt = query.try_mesh_query_snapshot().unwrap();
            assert_eq!(rebuilt.build_strategy(), strategy);
            for triangle in 0..64_u32 {
                let center = Vec3::new(
                    (63 - triangle) as f32 * 4.0 + 0.25,
                    0.25,
                    if selected.contains(&triangle) {
                        height
                    } else {
                        0.0
                    },
                );
                // Tight distance bounds make stale ancestors observable: a
                // ray near the moved facet cannot reach its old bounds.
                let hit_ray = Ray::new(center + Vec3::Z * 0.5, -Vec3::Z).unwrap();
                let miss_ray = Ray::new(center - Vec3::Z * 0.5, -Vec3::Z).unwrap();
                let actual = query.raycast_max(hit_ray, 1.0);
                assert!(
                    actual.is_some(),
                    "{strategy:?}, frame {frame}, triangle {triangle}"
                );
                assert_eq!(actual, rebuilt.raycast_max(hit_ray, 1.0));
                assert_eq!(
                    query.raycast_all(hit_ray, 1.0),
                    rebuilt.raycast_all(hit_ray, 1.0)
                );
                assert_eq!(query.raycast_max(miss_ray, 1.0), None);
                assert_eq!(
                    query.raycast_max(miss_ray, 1.0),
                    rebuilt.raycast_max(miss_ray, 1.0)
                );
            }
        }
    }
}

#[test]
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn parallel_dirty_leaf_refits_match_sequential_pool_reports_and_rebuilt_queries() {
    // Monotonically spaced triangles have the same spatial and Morton order.
    // One edit per eight triangles therefore touches 16,385 distinct leaves
    // even in the eight-triangle FastBuild layout, while dirtying only 12.5%
    // of the triangles. TraceOptimized has smaller leaves on this fixture.
    const DIRTY_TRIANGLES: usize = 16_385;
    const TRIANGLES: usize = DIRTY_TRIANGLES * 8;
    let mut positions = Vec::with_capacity(TRIANGLES * 3);
    let mut triangles = Vec::with_capacity(TRIANGLES);
    for triangle in 0..TRIANGLES as u32 {
        let x = triangle as f32 * 4.0;
        let vertex = triangle * 3;
        positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
        triangles.push([vertex, vertex + 1, vertex + 2]);
    }
    let mesh = Mesh::new(positions, triangles).unwrap();
    let selected = (0..TRIANGLES as u32).step_by(8).collect::<Vec<_>>();

    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let mut single_thread_frames = None;
        // Each pool completes and drops before the next is constructed. These
        // are deterministic correctness replays, not concurrent benchmarks.
        for thread_count in [1, 2, 4, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(thread_count)
                .build()
                .unwrap();
            let frames = pool.install(|| {
                let options = MeshQueryRefitOptions {
                    build_strategy: strategy,
                    rebuild_quality_ratio: f64::MAX,
                    minimum_quality_rebuild_triangles: usize::MAX,
                    ..MeshQueryRefitOptions::default()
                };
                let mut query = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
                let mut expected_positions = mesh.vertices().to_vec();
                let mut frames = Vec::new();
                // Single-facet updates interleave the scalar and parallel leaf
                // paths; the final frame restores every source position.
                for (frame, (bulk, height)) in [
                    (true, 0.5),
                    (false, 1.0),
                    (true, 1.5),
                    (true, 0.0),
                    (false, -0.5),
                    (true, -0.75),
                    (true, 0.0),
                ]
                .into_iter()
                .enumerate()
                {
                    let changed = if bulk {
                        selected.as_slice()
                    } else {
                        &selected[..1]
                    };
                    let mut updates = changed
                        .iter()
                        .flat_map(|&triangle| {
                            mesh.triangles()[triangle as usize].map(|vertex| {
                                let mut position = mesh.vertices()[vertex as usize];
                                position[2] = height;
                                (vertex, position)
                            })
                        })
                        .collect::<Vec<_>>();
                    if frame % 2 == 1 {
                        updates.reverse();
                    }
                    for &(vertex, position) in &updates {
                        expected_positions[vertex as usize] = position;
                    }
                    let report = query.update_vertices(&updates).unwrap();
                    assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
                    assert_eq!(report.rebuild_reason, None);
                    assert!(!report.rebuild_deferred);
                    assert_eq!(report.requested_vertex_updates, changed.len() * 3);
                    assert_eq!(report.dirty_vertices, changed.len() * 3);
                    assert_eq!(report.dirty_triangles, changed.len());
                    assert_eq!(report.dirty_leaf_nodes, changed.len());
                    assert_eq!(report.refitted_leaf_nodes, changed.len());
                    assert_eq!(
                        report.dirty_nodes,
                        report.refitted_leaf_nodes + report.refitted_internal_nodes
                    );
                    assert_eq!(report.cumulative_refits, frame as u64 + 1);
                    assert_eq!(report.cumulative_rebuilds, 0);
                    assert_eq!(report.rebuilt_nodes, 0);
                    assert_eq!(report.memory, query.memory());
                    assert_eq!(query.positions(), expected_positions);
                    assert_eq!(query.triangles(), mesh.triangles());
                    assert_eq!(query.source_mesh(), &mesh);

                    let rebuilt = query.try_mesh_query_snapshot().unwrap();
                    let rays = selected
                        .iter()
                        // Probe untouched triangles too: marked-leaf updates
                        // must retain every unchanged triangle in that leaf.
                        .flat_map(|&triangle| [triangle, triangle + 1])
                        .map(|triangle| {
                            let [x, y, z] = expected_positions[triangle as usize * 3];
                            (
                                Ray::new(Vec3::new(x + 0.25, y + 0.25, z + 0.5), -Vec3::Z).unwrap(),
                                1.0,
                            )
                        })
                        .collect::<Vec<_>>();
                    let actual = query.snapshot().raycast_max_batch(&rays);
                    assert!(actual.iter().all(Option::is_some));
                    assert_eq!(actual, rebuilt.raycast_max_batch(&rays));
                    frames.push((report, actual));
                }
                assert_eq!(query.try_materialize_mesh().unwrap(), mesh);
                frames
            });
            if let Some(expected) = &single_thread_frames {
                // Includes exact quality values and memory/report accounting,
                // in addition to ordered triangle IDs, distances and normals.
                assert_eq!(&frames, expected, "{strategy:?}, {thread_count} threads");
            } else {
                single_thread_frames = Some(frames);
            }
        }
    }
}

#[test]
fn sparse_quality_degradation_triggers_automatic_rebuild() {
    let mesh = primitives::deformed_sphere(1.0, 96, 48).unwrap();
    let options = MeshQueryRefitOptions {
        rebuild_dirty_triangle_fraction: 0.9,
        rebuild_quality_ratio: 1.01,
        minimum_quality_rebuild_triangles: 32,
        ..MeshQueryRefitOptions::default()
    };
    let mut query = RefittableMeshQuery::new_with_options(&mesh, options).unwrap();
    let updates = (0..64_u32)
        .map(|vertex| {
            let mut position = Vec3::from(mesh.vertices()[vertex as usize]);
            position += Vec3::new(80.0, -40.0, 20.0);
            (vertex, position.to_array())
        })
        .collect::<Vec<_>>();
    let report = query.update_vertices(&updates).unwrap();

    assert_eq!(report.kind, MeshQueryUpdateKind::Rebuild);
    assert_eq!(
        report.rebuild_reason,
        Some(MeshQueryRebuildReason::HierarchyQuality)
    );
    assert!(report.quality_after_refit >= report.quality_before * 1.01);
    assert_query_parity(&query);
}

#[test]
fn duplicate_degenerate_open_and_non_manifold_soups_are_retained() {
    let mesh = Mesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 1, 2], [1, 0, 3], [0, 1, 4], [4, 4, 4]],
    )
    .unwrap();
    assert!(mesh.topology_report().non_manifold_edges > 0);
    assert!(mesh.topology_report().boundary_edges > 0);
    let mut query = RefittableMeshQuery::new(&mesh).unwrap();
    query
        .update_vertices(&[(1, [1.2, 0.1, -0.2]), (4, [2.1, 0.0, 0.0])])
        .unwrap();

    let ray = Ray::new(Vec3::new(0.2, 0.2, 1.0), -Vec3::Z).unwrap();
    let fresh = query.try_mesh_query_snapshot().unwrap();
    assert_eq!(query.raycast_all(ray, 4.0), fresh.raycast_all(ray, 4.0));
    assert_eq!(query.triangles(), mesh.triangles());
    assert_eq!(query.try_materialize_mesh().unwrap().triangle_count(), 5);
    assert_query_parity(&query);
}

#[test]
fn invalid_ids_ranges_and_nonfinite_values_are_atomic() {
    let mesh = primitives::cube(2.0).unwrap();
    let mut query = RefittableMeshQuery::new(&mesh).unwrap();
    let original = query.positions().to_vec();

    assert!(matches!(
        query.update_vertices(&[(0, [0.2, 0.3, 0.4]), (99, [0.0; 3])]),
        Err(MeshQueryRefitError::InvalidVertex { vertex: 99, .. })
    ));
    assert_eq!(query.positions(), original);
    assert!(matches!(
        query.update_vertices(&[(0, [f32::NAN, 0.0, 0.0])]),
        Err(MeshQueryRefitError::NonFinitePosition { vertex: 0 })
    ));
    assert!(matches!(
        query.update_positions(mesh.vertex_count() as u32, &[[0.0; 3]]),
        Err(MeshQueryRefitError::InvalidVertex { .. })
    ));
    assert!(matches!(
        query.update_all_positions(&original[..original.len() - 1]),
        Err(MeshQueryRefitError::InvalidVertex { .. })
    ));
    assert_eq!(query.positions(), original);
    let valid_prefix = [[0.2, 0.3, 0.4]];
    let invalid_suffix = [[f32::INFINITY, 0.0, 0.0]];
    assert!(matches!(
        query.update_position_ranges(&[(0, &valid_prefix), (2, &invalid_suffix)]),
        Err(MeshQueryRefitError::NonFinitePosition { vertex: 2 })
    ));
    assert_eq!(query.positions(), original);
    let first = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]];
    let overlap = [[0.7, 0.8, 0.9]];
    let report = query
        .update_position_ranges(&[(0, &first), (1, &overlap)])
        .unwrap();
    assert_eq!(report.requested_vertex_updates, 3);
    assert_eq!(report.dirty_vertices, 2);
    assert_eq!(query.positions()[0], first[0]);
    assert_eq!(query.positions()[1], overlap[0]);
    assert_query_parity(&query);

    let bad_options = MeshQueryRefitOptions {
        rebuild_dirty_triangle_fraction: f32::NAN,
        ..MeshQueryRefitOptions::default()
    };
    assert!(matches!(
        RefittableMeshQuery::new_with_options(&mesh, bad_options),
        Err(MeshQueryRefitError::InvalidPolicy)
    ));
}

#[test]
fn attributes_materials_and_index_topology_survive_materialization() {
    let attributes = MeshAttributes {
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 4]),
        tex_coords_0: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        colors_0: Some(vec![[1.0, 0.5, 0.25, 1.0]; 4]),
    };
    let mesh = Mesh::new_with_attributes(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
        attributes.clone(),
        Some(vec![7, 11]),
    )
    .unwrap();
    let mut query = RefittableMeshQuery::new(&mesh).unwrap();
    query.update_positions(1, &[[1.2, -0.8, 0.4]]).unwrap();
    let updated = query.try_materialize_mesh().unwrap();

    assert_eq!(updated.triangles(), mesh.triangles());
    assert_eq!(updated.attributes(), &attributes);
    assert_eq!(updated.triangle_materials(), Some([7, 11].as_slice()));
    assert_eq!(updated.vertices()[1], [1.2, -0.8, 0.4]);
    assert_eq!(query.source_mesh(), &mesh);
}

#[test]
fn extreme_finite_positions_refit_without_stale_or_nonfinite_bounds() {
    let mesh = Mesh::new(
        vec![
            [3.0e38, 0.0, 0.0],
            [3.0e38, 1.0, 0.0],
            [3.0e38, 0.0, 1.0],
            [-3.0e38, 0.0, 0.0],
            [-3.0e38, 1.0, 0.0],
            [-3.0e38, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let mut query = RefittableMeshQuery::new(&mesh).unwrap();
    query
        .update_vertices(&[
            (0, [2.9e38, -3.0e38, 3.0e38]),
            (3, [-2.9e38, 3.0e38, -3.0e38]),
        ])
        .unwrap();
    let fresh = query.try_mesh_query_snapshot().unwrap();
    for point in [Vec3::ZERO, Vec3::splat(1.0e30), Vec3::new(3.0e38, 0.0, 0.0)] {
        assert_eq!(query.closest_point(point), fresh.closest_point(point));
    }
    query.update_all_positions(mesh.vertices()).unwrap();
    assert_query_parity(&query);
}

#[test]
fn scalar_and_batch_snapshot_queries_are_identical() {
    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let mut query = RefittableMeshQuery::new(&mesh).unwrap();
    query
        .update_vertices(&deformed_positions(&mesh, &[0, 7, 18, 83, 241], 0.7))
        .unwrap();
    let snapshot = query.snapshot();
    let points = (0..1_024)
        .map(|index| {
            let phase = index as f32 * 0.21;
            Vec3::new(phase.sin(), phase.cos(), (phase * 0.7).sin()) * 1.4
        })
        .collect::<Vec<_>>();
    assert_eq!(
        snapshot.closest_points(&points),
        points
            .iter()
            .map(|&point| snapshot.closest_point(point))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        snapshot.try_closest_points(&points).unwrap(),
        snapshot.closest_points(&points)
    );
    assert_eq!(
        snapshot
            .try_signed_distances(&points, FillRule::EvenOdd)
            .unwrap(),
        snapshot.signed_distances(&points, FillRule::EvenOdd)
    );
    let rays = points
        .iter()
        .map(|&point| (Ray::new(point * 2.0, -point).unwrap(), 8.0))
        .collect::<Vec<_>>();
    let scalar_hits = rays
        .iter()
        .map(|&(ray, limit)| snapshot.raycast_max(ray, limit))
        .collect::<Vec<_>>();
    assert_eq!(snapshot.raycast_max_batch(&rays), scalar_hits);
    let mut reused_hits = Vec::new();
    snapshot.raycast_max_batch_into(&rays, &mut reused_hits);
    assert_eq!(reused_hits, scalar_hits);
    assert_eq!(
        snapshot.raycast_all_batch(&rays),
        rays.iter()
            .map(|&(ray, limit)| snapshot.raycast_all(ray, limit))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        snapshot.raycast_max_batch_bounded(&rays, u64::MAX).unwrap(),
        snapshot.raycast_max_batch(&rays)
    );
    assert_eq!(
        snapshot
            .raycast_all_batch_bounded(&rays, u64::MAX, usize::MAX)
            .unwrap(),
        snapshot.raycast_all_batch(&rays)
    );
    assert!(matches!(
        snapshot.raycast_max_batch_bounded(&rays, 1),
        Err(MeshQueryBatchError::WorkLimitExceeded { limit: 1 })
    ));
    assert!(matches!(
        snapshot.raycast_all_batch_bounded(&rays, u64::MAX, 0),
        Err(MeshQueryBatchError::HitLimitExceeded { limit: 0 })
    ));
    assert_eq!(
        snapshot.classify(Vec3::ZERO, FillRule::EvenOdd, 1.0e-6),
        PointLocation::Inside
    );
}

#[test]
fn prepared_refit_projections_match_full_hits_across_deformations() {
    let mesh = primitives::deformed_sphere(1.0, 48, 24).unwrap();
    let mut rays = (0..1_024)
        .map(|index| {
            let phase = index as f32 * 0.21;
            let point = Vec3::new(phase.sin(), phase.cos(), (phase * 0.7).sin());
            (Ray::new(point * 3.0, -point).unwrap(), 8.0)
        })
        .collect::<Vec<_>>();
    rays.extend([
        (Ray::new(Vec3::new(0.0, 0.0, 3.0), -Vec3::Z).unwrap(), 8.0),
        (Ray::new(Vec3::new(3.0, 0.0, 0.0), -Vec3::X).unwrap(), 8.0),
        (Ray::new(Vec3::new(3.0, 0.0, 0.0), Vec3::X).unwrap(), 8.0),
        (Ray::new(Vec3::new(0.0, 3.0, 0.0), -Vec3::Y).unwrap(), -1.0),
    ]);
    let prepared = PreparedRayBatch::new(&rays);
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let mut query = RefittableMeshQuery::new_with_options(
            &mesh,
            MeshQueryRefitOptions {
                build_strategy: strategy,
                ..MeshQueryRefitOptions::default()
            },
        )
        .unwrap();
        let mut projections = Vec::new();
        for phase in 0..3 {
            if phase != 0 {
                query
                    .update_vertices(&deformed_positions(
                        &mesh,
                        &[0, 7, 18, 83, 241],
                        phase as f32 * 0.7,
                    ))
                    .unwrap();
            }
            if phase == 2 {
                query.rebuild().unwrap();
            }
            query.raycast_prepared_projections_into(&prepared, &mut projections);
            let hits = query.raycast_max_batch(&rays);
            assert_eq!(
                projections,
                hits.into_iter()
                    .map(|hit| hit.map(|hit| crater::RayProjection {
                        position: hit.position,
                        distance: hit.distance,
                    }))
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Distribution {
    median: f64,
    p95: f64,
    p99: f64,
    mad: f64,
}

fn distribution(samples: &[Duration]) -> Distribution {
    let mut milliseconds = samples
        .iter()
        .map(|sample| sample.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let quantile = |fraction: f64| {
        let index = ((milliseconds.len() - 1) as f64 * fraction).ceil() as usize;
        milliseconds[index]
    };
    let median = quantile(0.5);
    let mut deviations = milliseconds
        .iter()
        .map(|sample| (sample - median).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(f64::total_cmp);
    Distribution {
        median,
        p95: quantile(0.95),
        p99: quantile(0.99),
        mad: deviations[deviations.len() / 2],
    }
}

#[test]
#[ignore = "manual release A/B distribution: sparse refit versus fresh query rebuild"]
fn refit_vs_rebuild_release_distributions_report_crossover() {
    const SAMPLES: usize = 31;
    let mesh = primitives::deformed_sphere(1.0, 256, 128).unwrap();
    let fractions = [(1_usize, 1_000_usize), (1, 100), (1, 10), (1, 2)];
    let mut observed_crossover = None;
    for &(numerator, denominator) in &fractions {
        let dirty_count = mesh
            .vertex_count()
            .saturating_mul(numerator)
            .div_ceil(denominator)
            .max(1);
        let vertices = (0..dirty_count as u32).collect::<Vec<_>>();
        let mut refittable = RefittableMeshQuery::new(&mesh).unwrap();
        let mut refit_samples = Vec::with_capacity(SAMPLES);
        let mut rebuild_samples = Vec::with_capacity(SAMPLES);
        let mut last_kind = MeshQueryUpdateKind::Unchanged;

        for sample in 0..SAMPLES + 3 {
            let updates = deformed_positions(&mesh, &vertices, sample as f32 * 0.17);
            let started = Instant::now();
            let report = refittable.update_vertices(&updates).unwrap();
            let refit_elapsed = started.elapsed();
            last_kind = report.kind;

            let mut rebuilt_positions = mesh.vertices().to_vec();
            for &(vertex, position) in &updates {
                rebuilt_positions[vertex as usize] = position;
            }
            let started = Instant::now();
            let rebuilt_mesh = Mesh::new(rebuilt_positions, mesh.triangles().to_vec()).unwrap();
            let rebuilt =
                MeshQuery::new_with_strategy(&rebuilt_mesh, MeshQueryBuildStrategy::TraceOptimized);
            let rebuild_elapsed = started.elapsed();
            let probe = Vec3::new(0.31, -0.47, 1.83);
            assert_eq!(
                std::hint::black_box(refittable.closest_point(probe)),
                std::hint::black_box(rebuilt.closest_point(probe))
            );
            if sample >= 3 {
                refit_samples.push(refit_elapsed);
                rebuild_samples.push(rebuild_elapsed);
            }
        }

        let refit = distribution(&refit_samples);
        let rebuild = distribution(&rebuild_samples);
        let fraction = numerator as f64 / denominator as f64;
        if observed_crossover.is_none() && refit.median >= rebuild.median {
            observed_crossover = Some(fraction);
        }
        println!(
            "dirty_fraction={fraction:.3} mode={last_kind:?} refit={{median:{:.4},p95:{:.4},p99:{:.4},mad:{:.4}}} rebuild={{median:{:.4},p95:{:.4},p99:{:.4},mad:{:.4}}}",
            refit.median,
            refit.p95,
            refit.p99,
            refit.mad,
            rebuild.median,
            rebuild.p95,
            rebuild.p99,
            rebuild.mad,
        );

        if denominator >= 10 {
            assert_eq!(last_kind, MeshQueryUpdateKind::Refit);
        } else {
            assert_eq!(last_kind, MeshQueryUpdateKind::Rebuild);
        }
    }
    println!("observed_median_crossover={observed_crossover:?}");
}
