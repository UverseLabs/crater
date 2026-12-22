use super::*;

fn borrowed_fixture(count: usize) -> Mesh {
    let mut positions = (0..32)
        .map(|index| {
            [
                (index % 4) as f32,
                ((index / 4) % 4) as f32,
                (index / 16) as f32,
            ]
        })
        .collect::<Vec<_>>();
    positions[0] = [-0.0, 0.0, -0.0];
    positions.push([0.5, 0.5, 0.5]); // Never referenced by any face.
    let templates = [
        [0, 1, 4],
        [0, 1, 4],
        [1, 5, 4],
        [4, 5, 8],
        [7, 7, 11],
        [8, 8, 8],
        [16, 17, 20],
        [17, 21, 20],
        [2, 3, 6],
        [18, 19, 22],
        [9, 10, 13],
        [25, 26, 29],
        [0, 16, 17],
        [3, 19, 23],
        [12, 28, 29],
        [15, 31, 27],
    ];
    let triangles = (0..count)
        .map(|index| templates[index % templates.len()])
        .collect();
    Mesh::new(positions, triangles).unwrap()
}

#[derive(Clone, Copy, Debug)]
enum BorrowedStrategy {
    Trace,
    Fast,
}

fn assert_exact_layout(actual: &Bvh, expected: &Bvh, context: &str) {
    assert_eq!(actual.triangle_order, expected.triangle_order, "{context}");
    assert_eq!(actual.max_depth, expected.max_depth, "{context}");
    assert_eq!(actual.nodes.len(), expected.nodes.len(), "{context}");
    assert_eq!(
        actual.nodes.capacity(),
        expected.nodes.capacity(),
        "{context}"
    );
    assert_eq!(
        actual.triangle_order.capacity(),
        expected.triangle_order.capacity(),
        "{context}"
    );
    for (index, (actual, expected)) in actual.nodes.iter().zip(&expected.nodes).enumerate() {
        assert_eq!(
            actual.min.map(f32::to_bits),
            expected.min.map(f32::to_bits),
            "{context}, node {index} min"
        );
        assert_eq!(
            actual.max.map(f32::to_bits),
            expected.max.map(f32::to_bits),
            "{context}, node {index} max"
        );
        assert_eq!(
            actual.left_or_first, expected.left_or_first,
            "{context}, node {index} left/first"
        );
        assert_eq!(
            actual.right_or_count, expected.right_or_count,
            "{context}, node {index} right/count"
        );
    }
    for bvh in [actual, expected] {
        assert_eq!(bvh.closest_degenerate_words.capacity(), 0);
        assert_eq!(bvh.closest_triangle_vertices.capacity(), 0);
        assert_eq!(bvh.closest_vertex_indices.capacity(), 0);
        assert!(!bvh.closest_has_degenerate);
    }
    assert_eq!(actual.byte_size(), expected.byte_size());
}

fn compare_materialized(
    source: &Mesh,
    positions: &[[f32; 3]],
    strategy: BorrowedStrategy,
    context: &str,
) {
    // The control intentionally performs the complete former preparation path,
    // rather than building both controls from the new borrowed entry point.
    let materialized = Mesh::new(positions.to_vec(), source.triangles().to_vec()).unwrap();
    let expected = match strategy {
        BorrowedStrategy::Trace => Bvh::build_for_refit_queries(&materialized),
        BorrowedStrategy::Fast => Bvh::build_for_fast_queries(&materialized),
    };
    let actual = match strategy {
        BorrowedStrategy::Trace => Bvh::build_for_refit_queries_from_positions(source, positions),
        BorrowedStrategy::Fast => Bvh::build_for_fast_queries_from_positions(source, positions),
    };
    assert_exact_layout(&actual, &expected, context);
}

fn in_worker_pools(check: impl Fn(usize) + Sync) {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    for threads in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        // Pools execute sequentially; the harness remains the sole test runner.
        pool.install(|| check(threads));
    }
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
    check(1);
}

#[test]
fn borrowed_builders_match_materialized_small_and_parallel_boundaries() {
    in_worker_pools(|threads| {
        for count in [
            1, 3, 4, 6, 7, 8, 9, 4_095, 4_096, 4_097, 131_071, 131_072, 131_073,
        ] {
            let source = borrowed_fixture(count);
            let stale_source_bounds = source.bounds();
            let mut positions = source.vertices().to_vec();
            for point in &mut positions[..32] {
                let [x, y, z] = *point;
                *point = [x * 1.25 + z * 0.25, y - x * 0.125, z + y * 0.0625];
            }
            positions[32] = [1024.0, -2048.0, 512.0];
            for strategy in [BorrowedStrategy::Trace, BorrowedStrategy::Fast] {
                compare_materialized(
                    &source,
                    &positions,
                    strategy,
                    &format!("{threads} workers, {count} triangles, {strategy:?}"),
                );
            }
            assert_eq!(
                source.bounds().min.to_array().map(f32::to_bits),
                stale_source_bounds.min.to_array().map(f32::to_bits)
            );
            assert_eq!(
                source.bounds().max.to_array().map(f32::to_bits),
                stale_source_bounds.max.to_array().map(f32::to_bits)
            );
        }
    });
}

#[test]
fn borrowed_builders_recompute_all_vertex_bounds_for_isolated_outlier_growth_and_shrink() {
    in_worker_pools(|threads| {
        // Exercise serial/radix Morton and both sides of parallel dispatch.
        for count in [32, 4_097, 131_072] {
            let source = borrowed_fixture(count);
            let original_bounds = source.bounds(); // Populate the stale cache.
            let original_positions = source
                .vertices()
                .iter()
                .map(|p| p.map(f32::to_bits))
                .collect::<Vec<_>>();
            let original_fingerprint = source.fingerprint();
            let mut positions = source.vertices().to_vec();
            for (frame, isolated) in [
                [0.5, 0.5, 0.5],
                [4096.0, -3072.0, 2048.0],
                [3.0e38, -3.0e38, 3.0e38],
                [-3.0e38, 3.0e38, -3.0e38],
                [-0.0, 0.0, -0.0],
                [0.5, 0.5, 0.5],
            ]
            .into_iter()
            .enumerate()
            {
                positions[32] = isolated;
                for strategy in [BorrowedStrategy::Trace, BorrowedStrategy::Fast] {
                    compare_materialized(
                        &source,
                        &positions,
                        strategy,
                        &format!(
                            "{threads} workers, {count} triangles, frame {frame}, {strategy:?}"
                        ),
                    );
                }
                // A temporary geometry view must neither replace the cached
                // source bounds nor mutate its signed-zero source positions.
                assert_eq!(
                    source.bounds().min.to_array().map(f32::to_bits),
                    original_bounds.min.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    source.bounds().max.to_array().map(f32::to_bits),
                    original_bounds.max.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    source
                        .vertices()
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .collect::<Vec<_>>(),
                    original_positions
                );
                assert_eq!(source.fingerprint(), original_fingerprint);
            }
        }
    });
}

#[test]
#[ignore = "manual million-triangle borrowed/materialized parity across Giant leaf and Morton-prefix thresholds"]
fn borrowed_builders_match_materialized_giant_boundaries() {
    in_worker_pools(|threads| {
        for count in [999_999, 1_000_000, 1_000_001] {
            let source = borrowed_fixture(count);
            let _ = source.bounds();
            let mut positions = source.vertices().to_vec();
            positions[0] = [-0.0, 0.0, 0.125];
            positions[32] = [8192.0, -4096.0, 2048.0];
            for strategy in [BorrowedStrategy::Trace, BorrowedStrategy::Fast] {
                compare_materialized(
                    &source,
                    &positions,
                    strategy,
                    &format!("{threads} workers, {count} triangles, {strategy:?}"),
                );
            }
        }
    });
}
