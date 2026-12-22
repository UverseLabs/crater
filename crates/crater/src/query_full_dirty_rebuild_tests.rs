use super::*;
use std::cell::Cell;

thread_local! {
    // Test-thread scoped: constructors and unrelated parallel tests are unaffected.
    static REBUILD_INJECTION: Cell<(usize, bool)> = const { Cell::new((0, false)) };
}

pub(super) fn rebuild_attempt() -> std::result::Result<(), MeshQueryRefitError> {
    REBUILD_INJECTION.with(|state| {
        let (calls, fail_once) = state.get();
        state.set((calls + 1, false));
        if fail_once {
            Err(MeshQueryRefitError::AllocationFailed)
        } else {
            Ok(())
        }
    })
}

struct RebuildScope((usize, bool));

impl RebuildScope {
    fn new(fail_once: bool) -> Self {
        Self(REBUILD_INJECTION.with(|state| state.replace((0, fail_once))))
    }

    fn calls(&self) -> usize {
        REBUILD_INJECTION.with(|state| state.get().0)
    }
}

impl Drop for RebuildScope {
    fn drop(&mut self) {
        REBUILD_INJECTION.with(|state| state.set(self.0));
    }
}

fn fixture(count: usize) -> Mesh {
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for index in 0..count {
        let x = index as f32 * 4.0;
        let vertex = positions.len() as u32;
        positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]]);
        triangles.push([vertex, vertex + 1, vertex + 2]);
    }
    if count >= 3 {
        // Open soup, duplicate face, repeated corners, and point-degenerate face.
        triangles.extend([[0, 1, 2], [3, 3, 4], [6, 6, 6]]);
    }
    positions.push([-100.0, -100.0, -100.0]);
    Mesh::new(positions, triangles).unwrap()
}

fn wrap(query: &mut RefittableMeshQuery) {
    query.generations = u32::MAX;
    query.vertex_marks.fill(1);
    query.triangle_marks.fill(1);
    query.node_marks.fill(1);
}

fn assert_nodes(actual: &[PackedBvhNode], expected: &[PackedBvhNode]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.min.map(f32::to_bits), expected.min.map(f32::to_bits));
        assert_eq!(actual.max.map(f32::to_bits), expected.max.map(f32::to_bits));
        assert_eq!(actual.left_or_first, expected.left_or_first);
        assert_eq!(actual.right_or_count, expected.right_or_count);
    }
}

// Independent whole-tree refit oracle; no dirty-leaf/ancestor discovery helper.
fn refit_control(
    mut nodes: Vec<PackedBvhNode>,
    order: &[u32],
    triangles: &[[u32; 3]],
    positions: &[[f32; 3]],
) -> Vec<PackedBvhNode> {
    for index in (0..nodes.len()).rev() {
        let node = nodes[index];
        let bounds = if node.is_leaf() {
            let first = node.left_or_first as usize;
            let mut bounds = crate::Bounds::empty();
            for &triangle in &order[first..first + node.count() as usize] {
                for &vertex in &triangles[triangle as usize] {
                    bounds.include_point(Vec3::from(positions[vertex as usize]));
                }
            }
            bounds
        } else {
            nodes[node.left_or_first as usize]
                .bounds()
                .union(nodes[node.right_or_count as usize].bounds())
        };
        nodes[index].min = bounds.min.to_array();
        nodes[index].max = bounds.max.to_array();
    }
    nodes
}

fn exercise(
    query: &mut RefittableMeshQuery,
    updates: &[(u32, [f32; 3])],
    kind: MeshQueryUpdateKind,
    fail_once: bool,
) {
    let mut positions = query.positions.clone();
    for &(vertex, position) in updates {
        positions[vertex as usize] = position; // Independent last-write-wins oracle.
    }
    let dirty_vertices: Vec<_> = positions
        .iter()
        .zip(&query.positions)
        .map(|(new, old)| new != old)
        .collect();
    let dirty_triangles: Vec<_> = query
        .triangles()
        .iter()
        .map(|corners| {
            corners
                .iter()
                .any(|&vertex| dirty_vertices[vertex as usize])
        })
        .collect();
    // Scan actual leaves and their covered source IDs, not the leaf-count formula.
    let mut dirty_nodes = vec![false; query.nodes.len()];
    let mut dirty_leaves = 0;
    for (index, node) in query.nodes.iter().enumerate() {
        if node.is_leaf() {
            assert!(node.count() > 0);
            let first = node.left_or_first as usize;
            if query.triangle_order[first..first + node.count() as usize]
                .iter()
                .any(|&triangle| dirty_triangles[triangle as usize])
            {
                dirty_nodes[index] = true;
                dirty_leaves += 1;
            }
        }
    }
    for index in (0..query.nodes.len()).rev() {
        let node = query.nodes[index];
        if !node.is_leaf() {
            dirty_nodes[index] = dirty_nodes[node.left_or_first as usize]
                || dirty_nodes[node.right_or_count as usize];
        }
    }
    let dirty_count = dirty_triangles.iter().filter(|&&dirty| dirty).count();
    let node_count = dirty_nodes.iter().filter(|&&dirty| dirty).count();
    let dirty_vertex_count = dirty_vertices.iter().filter(|&&dirty| dirty).count();
    let quality_before = query.current_quality;
    let previous_refits = query.cumulative_refits;
    let previous_rebuilds = query.cumulative_rebuilds;
    let old_order = query.triangle_order.clone();
    let old_depth = query.max_depth;
    let old_parents = query.topology.parents.clone();
    let old_leaf_map = query.topology.triangle_to_leaf.clone();
    let old_node_pointer = query.nodes.as_ptr();
    let old_order_pointer = query.triangle_order.as_ptr();
    let old_csr = (
        query.topology.vertex_triangle_offsets.as_ptr(),
        query.topology.vertex_triangles.as_ptr(),
        query.topology.vertex_triangle_offsets.clone(),
        query.topology.vertex_triangles.clone(),
    );
    let expected_nodes = refit_control(
        query.nodes.clone(),
        &old_order,
        query.triangles(),
        &positions,
    );
    let moved = Mesh::new(positions.clone(), query.triangles().to_vec()).unwrap();
    let fresh = RefittableMeshQuery::new_with_options(&moved, query.options).unwrap();
    let expected_quality = if kind == MeshQueryUpdateKind::Rebuild {
        fresh.current_quality
    } else if kind == MeshQueryUpdateKind::Refit {
        direct_refit_hierarchy_quality(&expected_nodes)
    } else {
        quality_before
    };
    let expected_memory = if kind == MeshQueryUpdateKind::Rebuild {
        let mut memory = fresh.memory();
        // A rebuild clears the optional quality cache's length, but retains
        // capacity from earlier sparse refits. A fresh query has no such cache.
        let retained = query.node_weighted_areas.capacity() * size_of::<f64>();
        assert_eq!(fresh.node_weighted_areas.capacity(), 0);
        memory.acceleration_bytes += retained;
        memory.total_bytes += retained;
        memory
    } else {
        query.memory()
    };
    let scope = RebuildScope::new(fail_once);
    let report = query.update_vertices(updates).unwrap();
    assert_eq!(
        scope.calls(),
        usize::from(kind == MeshQueryUpdateKind::Rebuild || fail_once)
    );
    assert_eq!(
        report,
        MeshQueryUpdateReport {
            kind,
            rebuild_reason: if kind == MeshQueryUpdateKind::Rebuild || fail_once {
                Some(MeshQueryRebuildReason::DirtyTriangleFraction)
            } else {
                None
            },
            rebuild_deferred: fail_once,
            requested_vertex_updates: updates.len(),
            dirty_vertices: dirty_vertex_count,
            dirty_triangles: dirty_count,
            dirty_leaf_nodes: dirty_leaves,
            dirty_nodes: node_count,
            refitted_leaf_nodes: if kind == MeshQueryUpdateKind::Refit {
                dirty_leaves
            } else {
                0
            },
            refitted_internal_nodes: if kind == MeshQueryUpdateKind::Refit {
                node_count - dirty_leaves
            } else {
                0
            },
            rebuilt_nodes: if kind == MeshQueryUpdateKind::Rebuild {
                fresh.nodes.len()
            } else {
                0
            },
            quality_before,
            quality_after_refit: if kind == MeshQueryUpdateKind::Refit {
                expected_quality
            } else {
                quality_before
            },
            quality_after: expected_quality,
            cumulative_refits: previous_refits + u64::from(kind == MeshQueryUpdateKind::Refit),
            cumulative_rebuilds: previous_rebuilds
                + u64::from(kind == MeshQueryUpdateKind::Rebuild),
            memory: expected_memory,
        }
    );
    assert_eq!(query.positions, positions);
    assert_eq!(query.topology.vertex_triangle_offsets.as_ptr(), old_csr.0);
    assert_eq!(query.topology.vertex_triangles.as_ptr(), old_csr.1);
    assert_eq!(query.topology.vertex_triangle_offsets, old_csr.2);
    assert_eq!(query.topology.vertex_triangles, old_csr.3);
    if kind == MeshQueryUpdateKind::Rebuild {
        assert_nodes(&query.nodes, &fresh.nodes);
        assert_eq!(query.triangle_order, fresh.triangle_order);
        assert_eq!(query.max_depth, fresh.max_depth);
        assert_eq!(query.topology.parents, fresh.topology.parents);
        assert_eq!(
            query.topology.triangle_to_leaf,
            fresh.topology.triangle_to_leaf
        );
        assert_eq!(
            query.topology.contiguous_preorder,
            fresh.topology.contiguous_preorder
        );
        assert!(query.node_marks.iter().all(|&mark| mark == 0));
        assert!(query.dirty_nodes.is_empty());
    } else {
        assert_nodes(&query.nodes, &expected_nodes);
        assert_eq!(query.triangle_order, old_order);
        assert_eq!(query.max_depth, old_depth);
        assert_eq!(query.topology.parents, old_parents);
        assert_eq!(query.topology.triangle_to_leaf, old_leaf_map);
        assert_eq!(query.nodes.as_ptr(), old_node_pointer);
        assert_eq!(query.triangle_order.as_ptr(), old_order_pointer);
        if kind == MeshQueryUpdateKind::Refit {
            assert_eq!(
                query
                    .node_marks
                    .iter()
                    .map(|&mark| mark == query.generations)
                    .collect::<Vec<_>>(),
                dirty_nodes
            );
        }
    }
    for triangle in query.triangles().iter().take(17) {
        let point = (Vec3::from(positions[triangle[0] as usize])
            + Vec3::from(positions[triangle[1] as usize])
            + Vec3::from(positions[triangle[2] as usize]))
            / 3.0;
        let ray = Ray::new(point + 4.0 * Vec3::Z, -Vec3::Z).unwrap();
        assert_eq!(query.raycast_max(ray, 8.0), fresh.raycast_max(ray, 8.0));
        assert_eq!(query.raycast_all(ray, 8.0), fresh.raycast_all(ray, 8.0));
    }
}

fn full_updates(query: &RefittableMeshQuery) -> Vec<(u32, [f32; 3])> {
    let mut updates: Vec<_> = query
        .positions
        .iter()
        .enumerate()
        .map(|(vertex, &[x, y, z])| {
            // Reverse spatial ordering and deform each face; do not just translate.
            (
                vertex as u32,
                [-x, y, z + 1.0 + (vertex / 3 % 7) as f32 * 0.125],
            )
        })
        .collect();
    // Repeated IDs must not inflate dirty counts or lose the final positions.
    updates.insert(0, (0, [900.0, 900.0, 900.0]));
    updates
}

#[test]
fn fully_dirty_rebuild_matches_scanned_counts_and_fresh_layout() {
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for count in [1, 8, 9, 17, 4_097, 131_073] {
            for fraction in [0.35, 1.0] {
                let source = fixture(count);
                let mut query = RefittableMeshQuery::new_with_options(
                    &source,
                    MeshQueryRefitOptions {
                        build_strategy: strategy,
                        rebuild_dirty_triangle_fraction: fraction,
                        minimum_quality_rebuild_triangles: usize::MAX,
                        ..MeshQueryRefitOptions::default()
                    },
                )
                .unwrap();
                query.cumulative_refits = u64::from(u32::MAX) + 17;
                query.cumulative_rebuilds = u64::from(u32::MAX) + 17;
                wrap(&mut query);
                let updates = full_updates(&query);
                exercise(&mut query, &updates, MeshQueryUpdateKind::Rebuild, false);
                assert_eq!(query.generations, 1);
                let updates = full_updates(&query);
                exercise(&mut query, &updates, MeshQueryUpdateKind::Rebuild, false);
            }
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
#[test]
#[ignore = "manual million-triangle full-dirty reports/layout across Giant builders and worker counts"]
fn fully_dirty_rebuild_giant_layout_matches_scanned_counts() {
    for workers in [1, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            for strategy in [
                MeshQueryBuildStrategy::TraceOptimized,
                MeshQueryBuildStrategy::FastBuild,
            ] {
                let source = fixture(1_000_001);
                let mut query = RefittableMeshQuery::new_with_options(
                    &source,
                    MeshQueryRefitOptions {
                        build_strategy: strategy,
                        ..MeshQueryRefitOptions::default()
                    },
                )
                .unwrap();
                let updates = full_updates(&query);
                exercise(&mut query, &updates, MeshQueryUpdateKind::Rebuild, false);
            }
        });
    }
}

#[test]
fn fully_dirty_triangles_with_partial_vertices_preserve_sparse_cache_capacity() {
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let source = fixture(131_073);
        let mut query = RefittableMeshQuery::new_with_options(
            &source,
            MeshQueryRefitOptions {
                build_strategy: strategy,
                minimum_quality_rebuild_triangles: usize::MAX,
                ..MeshQueryRefitOptions::default()
            },
        )
        .unwrap();
        let report = query.update_vertices(&[(0, [0.0, 0.0, 0.5])]).unwrap();
        assert_eq!(report.kind, MeshQueryUpdateKind::Refit);
        assert_eq!(query.node_weighted_areas.len(), query.nodes.len());
        let retained_capacity = query.node_weighted_areas.capacity();
        assert!(retained_capacity > 0);
        for fail_once in [true, false] {
            let updates: Vec<_> = full_updates(&query)
                .into_iter()
                .filter(|&(vertex, _)| {
                    vertex % 3 == 0 && (vertex as usize) + 1 < query.positions.len()
                })
                .collect();
            assert!(updates.len() < query.positions.len() / 2);
            exercise(
                &mut query,
                &updates,
                if fail_once {
                    MeshQueryUpdateKind::Refit
                } else {
                    MeshQueryUpdateKind::Rebuild
                },
                fail_once,
            );
            assert_eq!(query.dirty_triangles.len(), query.triangle_order.len());
            assert_eq!(query.node_weighted_areas.capacity(), retained_capacity);
            assert!(query.node_weighted_areas.is_empty());
        }
    }
}

#[test]
fn partially_dirty_rebuild_keeps_existing_attempt_and_report_semantics() {
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for fail_once in [false, true] {
            let source = fixture(17);
            let mut query = RefittableMeshQuery::new_with_options(
                &source,
                MeshQueryRefitOptions {
                    build_strategy: strategy,
                    ..MeshQueryRefitOptions::default()
                },
            )
            .unwrap();
            // Seven ordinary faces plus their soup duplicates: over 35%, but
            // strictly fewer than all faces. This must retain the later path.
            let updates: Vec<_> = full_updates(&query).into_iter().take(22).collect();
            exercise(
                &mut query,
                &updates,
                if fail_once {
                    MeshQueryUpdateKind::Refit
                } else {
                    MeshQueryUpdateKind::Rebuild
                },
                fail_once,
            );
            assert!(query.dirty_triangles.len() < query.triangle_order.len());
        }
    }
}

#[test]
fn fully_dirty_rebuild_one_failure_refits_once_and_recovers() {
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let source = fixture(17);
        let mut query = RefittableMeshQuery::new_with_options(
            &source,
            MeshQueryRefitOptions {
                build_strategy: strategy,
                rebuild_dirty_triangle_fraction: 1.0,
                minimum_quality_rebuild_triangles: usize::MAX,
                ..MeshQueryRefitOptions::default()
            },
        )
        .unwrap();
        // Leave ordinary dirty scratch behind before wrapping into a full failure.
        exercise(
            &mut query,
            &[(0, [0.0, 0.0, 0.5])],
            MeshQueryUpdateKind::Refit,
            false,
        );
        wrap(&mut query);
        let updates = full_updates(&query);
        // Injection is at rebuild entry: this simulates one failure, not every
        // allocation site or real process-wide OOM recovery.
        exercise(&mut query, &updates, MeshQueryUpdateKind::Refit, true);
        assert_eq!(query.generations, 1);
        let isolated = (query.positions.len() - 1) as u32;
        exercise(
            &mut query,
            &[(isolated, [20.0, 30.0, 40.0])],
            MeshQueryUpdateKind::PositionsOnly,
            false,
        );
        let unchanged = query.positions[0];
        exercise(
            &mut query,
            &[(0, [999.0, 999.0, 999.0]), (0, unchanged)],
            MeshQueryUpdateKind::Unchanged,
            false,
        );
        let mut changed = unchanged;
        changed[2] += 0.5;
        exercise(
            &mut query,
            &[(0, changed), (0, changed)],
            MeshQueryUpdateKind::Refit,
            false,
        );
        let updates = full_updates(&query);
        exercise(&mut query, &updates, MeshQueryUpdateKind::Rebuild, false);
        // A sparse edit still uses the rebuilt source-ID/leaf mapping.
        let mut changed = query.positions[0];
        changed[2] -= 0.25;
        exercise(
            &mut query,
            &[(0, changed)],
            MeshQueryUpdateKind::Refit,
            false,
        );
    }
}
