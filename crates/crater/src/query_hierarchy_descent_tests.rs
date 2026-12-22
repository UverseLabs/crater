use super::*;

// Frozen control: the original two-push DFS, with the same fallible buffers
// and callback lifetime. Do not rewrite this oracle to use direct descent.
fn two_push_hierarchy<T>(
    mesh: &Mesh,
    nodes: &[PackedBvhNode],
    order: &[u32],
    finish: impl FnOnce(RefitHierarchy) -> std::result::Result<T, MeshQueryRefitError>,
) -> std::result::Result<T, MeshQueryRefitError> {
    let mut parents = Vec::new();
    try_resize(&mut parents, nodes.len(), u32::MAX)?;
    let mut triangle_to_leaf = Vec::new();
    try_resize(&mut triangle_to_leaf, mesh.triangle_count(), u32::MAX)?;
    let mut stack = Vec::new();
    stack
        .try_reserve_exact(nodes.len())
        .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
    stack.push((0_u32, u32::MAX));
    let mut visited = 0;
    let mut contiguous = true;
    while let Some((index, parent)) = stack.pop() {
        contiguous &= index as usize == visited;
        visited += 1;
        parents[index as usize] = parent;
        let node = nodes[index as usize];
        if node.is_leaf() {
            let first = node.left_or_first as usize;
            for &triangle in &order[first..first + node.count() as usize] {
                triangle_to_leaf[triangle as usize] = index;
            }
        } else {
            assert!(node.left_or_first > index && node.right_or_count > index);
            stack.push((node.right_or_count, index));
            stack.push((node.left_or_first, index));
        }
    }
    contiguous &= visited == nodes.len();
    debug_assert!(triangle_to_leaf.iter().all(|&leaf| leaf != u32::MAX));
    let result = finish(RefitHierarchy {
        parents,
        triangle_to_leaf,
        contiguous_preorder: contiguous,
    });
    drop(stack);
    result
}

// Runtime screen failed: keep the candidate only in this test module while
// auditing the unchanged-control build. Never time the restored production
// traversal under a left-descent label.
fn left_descent_hierarchy<T>(
    mesh: &Mesh,
    nodes: &[PackedBvhNode],
    order: &[u32],
    finish: impl FnOnce(RefitHierarchy) -> std::result::Result<T, MeshQueryRefitError>,
) -> std::result::Result<T, MeshQueryRefitError> {
    let mut parents = Vec::new();
    try_resize(&mut parents, nodes.len(), u32::MAX)?;
    let mut triangle_to_leaf = Vec::new();
    try_resize(&mut triangle_to_leaf, mesh.triangle_count(), u32::MAX)?;
    let mut stack = Vec::new();
    stack
        .try_reserve_exact(nodes.len())
        .map_err(|_| MeshQueryRefitError::AllocationFailed)?;
    stack.push((0_u32, u32::MAX));
    let mut visited = 0;
    let mut contiguous = true;
    while let Some((mut index, mut parent)) = stack.pop() {
        loop {
            contiguous &= index as usize == visited;
            visited += 1;
            parents[index as usize] = parent;
            let node = nodes[index as usize];
            if node.is_leaf() {
                let first = node.left_or_first as usize;
                for &triangle in &order[first..first + node.count() as usize] {
                    triangle_to_leaf[triangle as usize] = index;
                }
                break;
            }
            assert!(node.left_or_first > index && node.right_or_count > index);
            stack.push((node.right_or_count, index));
            parent = index;
            index = node.left_or_first;
        }
    }
    contiguous &= visited == nodes.len();
    debug_assert!(triangle_to_leaf.iter().all(|&leaf| leaf != u32::MAX));
    let result = finish(RefitHierarchy {
        parents,
        triangle_to_leaf,
        contiguous_preorder: contiguous,
    });
    drop(stack);
    result
}

fn assert_hierarchy(actual: &RefitHierarchy, expected: &RefitHierarchy) {
    assert_eq!(actual.parents, expected.parents);
    assert_eq!(actual.parents.capacity(), expected.parents.capacity());
    assert_eq!(actual.triangle_to_leaf, expected.triangle_to_leaf);
    assert_eq!(
        actual.triangle_to_leaf.capacity(),
        expected.triangle_to_leaf.capacity()
    );
    assert_eq!(actual.contiguous_preorder, expected.contiguous_preorder);
}

fn compare(mesh: &Mesh, nodes: &[PackedBvhNode], order: &[u32]) {
    let actual = build_refit_hierarchy(mesh, nodes, order).unwrap();
    let expected = two_push_hierarchy(mesh, nodes, order, Ok).unwrap();
    assert_hierarchy(&actual, &expected);
    let prototype = left_descent_hierarchy(mesh, nodes, order, Ok).unwrap();
    assert_hierarchy(&prototype, &expected);
    // The constructor's metadata callback must consume the exact same maps.
    let actual = build_refit_topology(mesh, nodes, order).unwrap();
    let expected = two_push_hierarchy(mesh, nodes, order, |hierarchy| {
        build_refit_incidence(mesh, hierarchy)
    })
    .unwrap();
    assert_eq!(actual.parents, expected.parents);
    assert_eq!(actual.parents.capacity(), expected.parents.capacity());
    assert_eq!(actual.triangle_to_leaf, expected.triangle_to_leaf);
    assert_eq!(
        actual.triangle_to_leaf.capacity(),
        expected.triangle_to_leaf.capacity()
    );
    assert_eq!(actual.contiguous_preorder, expected.contiguous_preorder);
    assert_eq!(
        actual.vertex_triangle_offsets,
        expected.vertex_triangle_offsets
    );
    assert_eq!(
        actual.vertex_triangle_offsets.capacity(),
        expected.vertex_triangle_offsets.capacity()
    );
    assert_eq!(actual.vertex_triangles, expected.vertex_triangles);
    assert_eq!(
        actual.vertex_triangles.capacity(),
        expected.vertex_triangles.capacity()
    );
}

fn fixture(count: usize) -> Mesh {
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for triangle in 0..count {
        let x = (triangle % 16) as f32 * 4.0;
        let y = (triangle / 16) as f32 * 4.0;
        let first = positions.len() as u32;
        positions.extend([[x, y, 0.0], [x + 1.0, y, 0.0], [x, y + 1.0, 0.0]]);
        triangles.push([first, first + 1, first + 2]);
    }
    if count >= 3 {
        triangles.extend([[0, 1, 2], [3, 3, 4], [6, 6, 6]]);
    }
    positions.push([-8.0, -9.0, -10.0]);
    Mesh::new(positions, triangles).unwrap()
}

fn synthetic_node(left_or_first: u32, right_or_count: u32) -> PackedBvhNode {
    PackedBvhNode {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
        left_or_first,
        right_or_count,
    }
}

fn synthetic_leaf(first: u32) -> PackedBvhNode {
    // Construct the packed wire representation independently of private
    // builder constructors. Every synthetic leaf contains exactly one ID.
    let node = synthetic_node(first, (1_u32 << 31) | 1);
    assert!(node.is_leaf());
    assert_eq!(node.count(), 1);
    node
}

fn synthetic_tree(leaves: usize, shape: usize) -> Vec<PackedBvhNode> {
    fn append(nodes: &mut Vec<PackedBvhNode>, first: usize, end: usize, shape: usize) -> u32 {
        let index = nodes.len() as u32;
        nodes.push(PackedBvhNode::default());
        if end - first == 1 {
            nodes[index as usize] = synthetic_leaf(first as u32);
        } else {
            let middle = match shape {
                1 => end - 1,   // Deep left descent, pending right leaves.
                2 => first + 1, // Deep right spine.
                _ => first + (end - first) / 2,
            };
            let left = append(nodes, first, middle, shape);
            let right = append(nodes, middle, end, shape);
            nodes[index as usize] = synthetic_node(left, right);
        }
        index
    }
    let mut nodes = Vec::new();
    append(&mut nodes, 0, leaves, shape);
    nodes
}

fn breadth_first(nodes: &[PackedBvhNode]) -> Vec<PackedBvhNode> {
    let mut queue = vec![0_u32];
    let mut index = 0;
    while index < queue.len() {
        let node = nodes[queue[index] as usize];
        if !node.is_leaf() {
            queue.extend([node.left_or_first, node.right_or_count]);
        }
        index += 1;
    }
    let mut remap = vec![0_u32; nodes.len()];
    for (new, &old) in queue.iter().enumerate() {
        remap[old as usize] = new as u32;
    }
    queue
        .iter()
        .map(|&old| {
            let mut node = nodes[old as usize];
            if !node.is_leaf() {
                node.left_or_first = remap[node.left_or_first as usize];
                node.right_or_count = remap[node.right_or_count as usize];
            }
            node
        })
        .collect()
}

#[test]
fn hierarchy_left_descent_matches_two_push_on_real_builds() {
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for count in [1, 8, 9, 4_097, 131_073] {
            let mesh = fixture(count);
            let query = RefittableMeshQuery::new_with_options(
                &mesh,
                MeshQueryRefitOptions {
                    build_strategy: strategy,
                    ..MeshQueryRefitOptions::default()
                },
            )
            .unwrap();
            compare(&mesh, &query.nodes, &query.triangle_order);
        }
    }
}

#[test]
fn hierarchy_left_descent_matches_two_push_on_synthetic_layouts() {
    let mesh = fixture(8);
    // Repeated SOURCE IDs make last-visited-leaf assignments observable. All
    // source faces remain covered, including duplicate and degenerate facets.
    let order: Vec<_> = (0..33)
        .map(|index| index % mesh.triangle_count() as u32)
        .collect();
    for shape in 0..3 {
        let preorder = synthetic_tree(order.len(), shape);
        compare(&mesh, &preorder, &order);
        assert!(
            build_refit_hierarchy(&mesh, &preorder, &order)
                .unwrap()
                .contiguous_preorder
        );
        let breadth = breadth_first(&preorder);
        compare(&mesh, &breadth, &order);
        // A right-only internal spine happens to have identical BFS and DFS
        // numbering; the balanced and left-spine layouts do not.
        assert_eq!(
            build_refit_hierarchy(&mesh, &breadth, &order)
                .unwrap()
                .contiguous_preorder,
            shape == 2
        );
        let mut unreachable = preorder;
        unreachable.push(synthetic_leaf(0));
        compare(&mesh, &unreachable, &order);
        let actual = build_refit_hierarchy(&mesh, &unreachable, &order).unwrap();
        assert!(!actual.contiguous_preorder);
        assert_eq!(actual.parents.last(), Some(&u32::MAX));
    }
}

#[test]
fn hierarchy_left_descent_preserves_invalid_order_panics_and_callback_errors() {
    let mesh = fixture(8);
    let order: Vec<_> = (0..mesh.triangle_count() as u32).collect();
    let nodes = synthetic_tree(order.len(), 0);
    for right_is_invalid in [false, true] {
        let mut invalid = nodes.clone();
        if right_is_invalid {
            invalid[0].right_or_count = 0;
        } else {
            invalid[0].left_or_first = 0;
        }
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                build_refit_hierarchy(&mesh, &invalid, &order)
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                two_push_hierarchy(&mesh, &invalid, &order, Ok)
            }))
            .is_err()
        );
    }
    let expected = two_push_hierarchy(&mesh, &nodes, &order, Ok).unwrap();
    let calls = std::cell::Cell::new(0);
    let result: std::result::Result<(), MeshQueryRefitError> =
        with_refit_hierarchy(&mesh, &nodes, &order, |actual| {
            calls.set(calls.get() + 1);
            assert_hierarchy(&actual, &expected);
            Err(MeshQueryRefitError::AllocationFailed)
        });
    assert!(matches!(result, Err(MeshQueryRefitError::AllocationFailed)));
    assert_eq!(calls.get(), 1);
}

#[test]
fn hierarchy_left_descent_matches_control_after_all_rebuild_reasons() {
    let mesh = fixture(256);
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for reason in [
            MeshQueryRebuildReason::Explicit,
            MeshQueryRebuildReason::DirtyTriangleFraction,
            MeshQueryRebuildReason::HierarchyQuality,
        ] {
            let quality_case = reason == MeshQueryRebuildReason::HierarchyQuality;
            let mut query = RefittableMeshQuery::new_with_options(
                &mesh,
                MeshQueryRefitOptions {
                    build_strategy: strategy,
                    rebuild_dirty_triangle_fraction: if reason == MeshQueryRebuildReason::Explicit {
                        1.0
                    } else {
                        0.35
                    },
                    rebuild_quality_ratio: if quality_case { 1.01 } else { f64::MAX },
                    minimum_quality_rebuild_triangles: if quality_case { 1 } else { usize::MAX },
                },
            )
            .unwrap();
            let stride = if reason == MeshQueryRebuildReason::DirtyTriangleFraction {
                2
            } else {
                4
            };
            let mut updates = Vec::new();
            for triangle in (0..256).step_by(stride) {
                let sign = if (triangle / stride).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                let delta = Vec3::new(sign * 4096.0, sign * 3072.0, 32.0);
                for &vertex in &mesh.triangles()[triangle] {
                    updates.push((
                        vertex,
                        (Vec3::from(mesh.vertices()[vertex as usize]) + delta).to_array(),
                    ));
                }
            }
            let updated = query.update_vertices(&updates).unwrap();
            let report = if reason == MeshQueryRebuildReason::Explicit {
                assert_eq!(updated.kind, MeshQueryUpdateKind::Refit);
                query.rebuild().unwrap()
            } else {
                updated
            };
            assert_eq!(
                report.kind,
                MeshQueryUpdateKind::Rebuild,
                "{strategy:?}/{reason:?}"
            );
            assert_eq!(report.rebuild_reason, Some(reason));
            let expected =
                two_push_hierarchy(&mesh, &query.nodes, &query.triangle_order, Ok).unwrap();
            assert_eq!(query.topology.parents, expected.parents);
            assert_eq!(
                query.topology.parents.capacity(),
                expected.parents.capacity()
            );
            assert_eq!(query.topology.triangle_to_leaf, expected.triangle_to_leaf);
            assert_eq!(
                query.topology.triangle_to_leaf.capacity(),
                expected.triangle_to_leaf.capacity()
            );
            assert_eq!(
                query.topology.contiguous_preorder,
                expected.contiguous_preorder
            );
            compare(&mesh, &query.nodes, &query.triangle_order);
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn timed_hierarchy(
    mesh: &Mesh,
    nodes: &[PackedBvhNode],
    order: &[u32],
    control: bool,
) -> (RefitHierarchy, f64) {
    let start = std::time::Instant::now();
    let metadata = if control {
        two_push_hierarchy(mesh, nodes, order, Ok).unwrap()
    } else {
        left_descent_hierarchy(mesh, nodes, order, Ok).unwrap()
    };
    std::hint::black_box(&metadata);
    let milliseconds = start.elapsed().as_secs_f64() * 1_000.0;
    (metadata, milliseconds)
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn metadata_stats(samples: &[f64]) -> (f64, f64, f64, f64) {
    let quantile = |values: &[f64], fraction: f64| {
        let mut values = values.to_vec();
        values.sort_by(f64::total_cmp);
        values[((values.len() as f64 * fraction).ceil() as usize).saturating_sub(1)]
    };
    let median = quantile(samples, 0.5);
    let deviations: Vec<_> = samples.iter().map(|value| (value - median).abs()).collect();
    (
        median,
        quantile(samples, 0.95),
        quantile(samples, 0.99),
        quantile(&deviations, 0.5),
    )
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
#[test]
#[ignore = "metadata-only allocation/traversal diagnostic; generated trees, no performance acceptance"]
fn hierarchy_left_descent_metadata_stage_diagnostic() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .unwrap();
    pool.install(|| {
        for count in [523_264, 2_651_904] {
            let mesh = fixture(count);
            for strategy in [MeshQueryBuildStrategy::TraceOptimized, MeshQueryBuildStrategy::FastBuild] {
                // Actual packed builder layouts, not fabricated node arrays.
                // Geometry and BVH preparation are outside both timers.
                let bvh = match strategy {
                    MeshQueryBuildStrategy::TraceOptimized => Bvh::build_for_refit_queries(&mesh),
                    MeshQueryBuildStrategy::FastBuild => Bvh::build_for_fast_queries(&mesh),
                };
                eprintln!(
                    "METADATA DIAGNOSTIC ONLY strategy={strategy:?} generated_base_faces={count} actual_faces={} nodes={}; allocation/DFS/identity-callback/temporary-stack cleanup included; source/BVH build, retained-output free and validation excluded; generated grid is not a frozen moving-workload certificate",
                    mesh.triangle_count(), bvh.nodes.len()
                );
                for phase in 0..2 {
                    let mut samples = Vec::with_capacity(11);
                    for pair in 0..11 {
                        let control_first = (pair + phase) % 2 == 0;
                        let first = timed_hierarchy(&mesh, &bvh.nodes, &bvh.triangle_order, control_first);
                        let second = timed_hierarchy(&mesh, &bvh.nodes, &bvh.triangle_order, !control_first);
                        let (control, candidate) = if control_first { (first, second) } else { (second, first) };
                        assert_hierarchy(&candidate.0, &control.0);
                        samples.push((control_first, control.1, candidate.1));
                        drop(control);
                        drop(candidate);
                    }
                    for (pair, &(control_first, control, candidate)) in samples.iter().enumerate() {
                        eprintln!(
                            "metadata-diagnostic strategy={strategy:?} faces={count} phase={phase} pair={pair} first={} two_push_ms={control:.9} left_descent_ms={candidate:.9}",
                            if control_first { "two-push" } else { "left-descent" }
                        );
                    }
                    let control: Vec<_> = samples.iter().map(|sample| sample.1).collect();
                    let candidate: Vec<_> = samples.iter().map(|sample| sample.2).collect();
                    eprintln!(
                        "metadata-diagnostic strategy={strategy:?} faces={count} phase={phase} n=11 stats=(median,p95,p99,MAD)_ms two_push={:?} left_descent={:?}; phases unpooled, no end-to-end claim",
                        metadata_stats(&control), metadata_stats(&candidate)
                    );
                }
            }
        }
    });
}
