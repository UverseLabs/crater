//! Deterministic frontier execution: semantic bits, actual counters, and dispatch.
//! The parent executor owns compilation and execution of these tests.
#![cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]

use super::*;
use glam::{Quat, Vec3};
use rayon::{ThreadPool, ThreadPoolBuilder};

fn pools() -> [ThreadPool; 2] {
    [1, 4].map(|threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    })
}

fn options(broad_phase: ProximityBroadPhase) -> ProximityOptions {
    ProximityOptions {
        broad_phase,
        contact_tolerance: 0.0,
    }
}

fn assert_semantic_bits(actual: MeshProximity, expected: MeshProximity) {
    assert_eq!(actual.distance.to_bits(), expected.distance.to_bits());
    assert_eq!(
        actual.squared_distance.to_bits(),
        expected.squared_distance.to_bits()
    );
    assert_eq!(actual.relation, expected.relation);
    for (actual, expected) in [
        (actual.witness_a, expected.witness_a),
        (actual.witness_b, expected.witness_b),
    ] {
        assert_eq!(actual.triangle, expected.triangle);
        assert_eq!(
            actual.position.map(f64::to_bits),
            expected.position.map(f64::to_bits)
        );
        assert_eq!(
            actual.barycentric.map(f64::to_bits),
            expected.barycentric.map(f64::to_bits)
        );
    }
}

fn traversal<const ALLOW_PARALLEL: bool, const THRESHOLD: usize>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
) -> ProximityTraversalWork {
    let common_origin = a.transform.translation.min(b.transform.translation);
    let common_from_a = Affine64 {
        linear: a.transform.linear,
        translation: a.transform.translation - common_origin,
    };
    let common_from_b = Affine64 {
        linear: b.transform.linear,
        translation: b.transform.translation - common_origin,
    };
    let first_a = a.prepared.triangles[0];
    let first_b = b.prepared.triangles[0];
    let seed = triangle_pair_distance(first_a, first_b, common_from_a, common_from_b, false);
    let mut stack = try_vec_with_capacity(128, "test proximity traversal stack").unwrap();
    stack.push(NodePair {
        a: a.prepared.root,
        b: b.prepared.root,
        lower: node_pair_lower(
            a.prepared.root,
            b.prepared.root,
            a,
            b,
            common_from_a,
            common_from_b,
        ),
    });
    let work = traverse_proximity_pairs::<ALLOW_PARALLEL, THRESHOLD>(
        ProximityTraversalContext {
            a,
            b,
            common_from_a,
            common_from_b,
            first_pair: (first_a.index, first_b.index),
        },
        &mut stack,
        ProximityTraversalWork::new(seed, 1),
    )
    .unwrap();
    assert!(stack.is_empty(), "frontier must be consumed exactly once");
    work
}

fn check<const THRESHOLD: usize>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    pools: &[ThreadPool; 2],
    expect_handoff: bool,
) -> MeshProximity {
    let complete = minimum_instance_distance_mode::<false, THRESHOLD>(
        a,
        b,
        options(ProximityBroadPhase::CompletePairs),
    )
    .unwrap();
    assert_eq!(complete.node_pair_tests, 0);
    assert_eq!(
        complete.triangle_pair_tests,
        a.prepared.triangles.len() * b.prepared.triangles.len()
    );
    let serial =
        minimum_instance_distance_mode::<false, THRESHOLD>(a, b, options(ProximityBroadPhase::Bvh))
            .unwrap();
    assert_semantic_bits(serial, complete);
    let results = pools.each_ref().map(|pool| {
        pool.install(|| {
            let actual = minimum_instance_distance_mode::<true, THRESHOLD>(
                a,
                b,
                options(ProximityBroadPhase::Bvh),
            )
            .unwrap();
            assert_semantic_bits(actual, complete);
            assert_eq!(actual.broad_phase, ProximityBroadPhase::Bvh);
            let repeated = minimum_instance_distance_mode::<true, THRESHOLD>(
                a,
                b,
                options(ProximityBroadPhase::Bvh),
            )
            .unwrap();
            assert_eq!(
                actual, repeated,
                "full result/counters changed on repetition"
            );
            assert_semantic_bits(actual, repeated);
            let work = traversal::<true, THRESHOLD>(a, b);
            assert_eq!(work.node_pair_tests, actual.node_pair_tests);
            assert_eq!(work.triangle_pair_tests, actual.triangle_pair_tests);
            assert!(
                work.triangle_pair_tests >= 1
                    && work.triangle_pair_tests <= complete.triangle_pair_tests
            );
            if expect_handoff {
                let (tests, frontier) =
                    work.handoff.expect("fixture must exercise actual dispatch");
                assert!(tests >= THRESHOLD && frontier > 1);
                assert!(
                    work.handoff_tasks >= 2
                        && work.handoff_tasks <= PARALLEL_PROXIMITY_FRONTIER_LIMIT
                );
                assert!(
                    tests < work.triangle_pair_tests,
                    "tasks must execute remaining narrow phase"
                );
            } else {
                assert!(work.handoff.is_none());
                assert_eq!(actual, serial);
            }
            (actual, work.handoff, work.handoff_tasks)
        })
    });
    assert_eq!(
        results[0], results[1],
        "result/counters/handoff depend on pool size"
    );
    assert_semantic_bits(results[0].0, results[1].0);
    results[0].0
}

fn repeated_triangle(vertices: [[f32; 3]; 3], count: usize, shared_indices: bool) -> Mesh {
    if shared_indices {
        Mesh::new(vertices.to_vec(), vec![[0, 1, 2]; count]).unwrap()
    } else {
        let points = (0..count).flat_map(|_| vertices).collect();
        let faces = (0..count)
            .map(|i| {
                let first = (i * 3) as u32;
                [first, first + 1, first + 2]
            })
            .collect();
        Mesh::new(points, faces).unwrap()
    }
}

fn face(z: f32) -> [[f32; 3]; 3] {
    [[-0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]]
}

#[test]
fn forced_and_production_handoffs_count_seed_and_cartesian_pairs_once() {
    let pools = pools();
    let a = PreparedProximityMesh::new(&repeated_triangle(face(0.0), 32, true)).unwrap();
    let b = PreparedProximityMesh::new(&repeated_triangle(face(1.0), 32, true)).unwrap();
    for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
        // Threshold one permits a root-expansion handoff because the seed is
        // already one actual kernel call. Threshold two first needs leaf work.
        let root_handoff = check::<1>(a, b, &pools, true);
        assert_eq!(traversal::<true, 1>(a, b).handoff, Some((1, 4)));
        let forced = check::<2>(a, b, &pools, true);
        assert_eq!(root_handoff.triangle_pair_tests, 32 * 32);
        let production = check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, &pools, true);
        assert_eq!(forced.triangle_pair_tests, 32 * 32);
        assert_eq!(production.triangle_pair_tests, 32 * 32);
        assert_eq!(
            production,
            a.minimum_distance(b, options(ProximityBroadPhase::Bvh))
                .unwrap()
        );
        check::<{ usize::MAX }>(a, b, &pools, false);
        assert!(traversal::<false, 1>(a, b).handoff.is_none());
    }
}

#[test]
fn thresholds_around_complete_leaf_work_preserve_counts_and_bits() {
    let pools = pools();
    let a = PreparedProximityMesh::new(&repeated_triangle(face(0.0), 32, true)).unwrap();
    let b = PreparedProximityMesh::new(&repeated_triangle(face(1.0), 32, true)).unwrap();
    // Each 8-by-8 leaf contributes 64 kernels, including the single global
    // seed in the first leaf's cumulative total. Handoff is between nodes;
    // it must never split a partially processed leaf.
    macro_rules! boundary {
        ($threshold:literal, $completed:literal) => {{
            let result = check::<$threshold>(a.identity(), b.identity(), &pools, true);
            assert_eq!(result.triangle_pair_tests, 32 * 32);
            let (tests, frontier) = traversal::<true, $threshold>(a.identity(), b.identity())
                .handoff
                .unwrap();
            assert_eq!(tests, $completed);
            assert!(frontier > 1);
        }};
    }
    boundary!(63, 64);
    boundary!(64, 64);
    boundary!(65, 128);
    boundary!(255, 256);
    boundary!(256, 256);
    boundary!(257, 320);
}

#[test]
fn low_work_and_finished_frontiers_do_not_dispatch() {
    let pools = pools();
    for count in [1, 8, 16] {
        let a = PreparedProximityMesh::new(&repeated_triangle(face(0.0), count, true)).unwrap();
        let b = PreparedProximityMesh::new(&repeated_triangle(face(1.0), count, true)).unwrap();
        let actual = check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
            a.identity(),
            b.identity(),
            &pools,
            count * count > PARALLEL_PROXIMITY_PAIR_THRESHOLD,
        );
        assert_eq!(actual.triangle_pair_tests, count * count);
        if count == 16 {
            // Explicit low thresholds must fork the unfinished four-leaf
            // partition; 256 must not fork when all leaf work is finished.
            check::<64>(a.identity(), b.identity(), &pools, true);
            check::<128>(a.identity(), b.identity(), &pools, true);
            check::<256>(a.identity(), b.identity(), &pools, false);
        }
    }
    let a = PreparedProximityMesh::new(&repeated_triangle(face(0.0), 1, false)).unwrap();
    let b = PreparedProximityMesh::new(&repeated_triangle(face(1.0), 1, false)).unwrap();
    check::<1>(a.identity(), b.identity(), &pools, false);
}

#[test]
fn equal_distance_source_ids_win_outside_the_seed_task() {
    let pools = pools();
    let soup = |z| {
        Mesh::new(
            vec![
                [2.0, 0.0, z],
                [3.0, 0.0, z],
                [2.0, 1.0, z],
                [-2.0, 0.0, z],
                [-1.0, 0.0, z],
                [-2.0, 1.0, z],
            ],
            (0..64)
                .map(|i| if i % 2 == 0 { [0, 1, 2] } else { [3, 4, 5] })
                .collect(),
        )
        .unwrap()
    };
    for z in [0.0, 1.0] {
        let a = PreparedProximityMesh::new(&soup(0.0)).unwrap();
        let b = PreparedProximityMesh::new(&soup(z)).unwrap();
        assert_ne!(a.triangles[0].index, 0);
        assert_ne!(b.triangles[0].index, 0);
        for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
            let result = check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, &pools, true);
            assert_eq!(result.witness_a.triangle, 0);
            assert_eq!(result.witness_b.triangle, 0);
            assert_eq!(result.distance.to_bits(), f64::from(z).to_bits());
        }
    }
}

#[test]
fn open_nonmanifold_contact_and_degenerate_soups_keep_complete_bits() {
    let pools = pools();
    let cases = [
        (face(0.0), face(1.0), false),
        (face(0.0), face(1.0), true),
        (face(0.0), face(0.0), true),
        ([[0.0, -0.0, 0.0]; 3], [[0.0, -0.0, 1.0]; 3], true),
        (
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
            true,
        ),
        (
            [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]],
            [[0.0, -1.0, -1.0], [0.0, -1.0, 1.0], [0.0, 1.0, 0.0]],
            true,
        ),
    ];
    for (vertices_a, vertices_b, shared) in cases {
        let a = PreparedProximityMesh::new(&repeated_triangle(vertices_a, 32, shared)).unwrap();
        let b = PreparedProximityMesh::new(&repeated_triangle(vertices_b, 32, shared)).unwrap();
        for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
            check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, &pools, true);
        }
    }
    let mixed = |z| {
        Mesh::new(
            vec![[-0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z], [2.0, 0.0, z]],
            (0..32)
                .map(|i| match i % 4 {
                    0 => [0, 1, 2],
                    1 => [0, 2, 1], // reversed face
                    2 => [0, 0, 0], // point
                    _ => [0, 1, 3], // collinear segment
                })
                .collect(),
        )
        .unwrap()
    };
    for z in [0.0, 1.0] {
        let a = PreparedProximityMesh::new(&mixed(0.0)).unwrap();
        let b = PreparedProximityMesh::new(&mixed(z)).unwrap();
        for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
            check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, &pools, true);
        }
    }
}

#[test]
fn rotated_sources_under_huge_common_translation_keep_metric_and_witness_bits() {
    let pools = pools();
    let a = PreparedProximityMesh::new(&repeated_triangle(face(0.0), 32, true)).unwrap();
    let b = PreparedProximityMesh::new(&repeated_triangle(face(1.0), 32, true)).unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.73),
        Quat::from_rotation_y(0.47) * Quat::from_rotation_x(-0.31),
        Vec3::new(1.0e30, -2.0e30, 3.0e30),
    );
    let ia = a.instance(transform).unwrap();
    let ib = b.instance(transform).unwrap();
    for (a, b) in [(ia, ib), (ib, ia)] {
        let result = check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, &pools, true);
        assert!(result.distance > 0.0);
        assert_eq!(result.relation, UnsignedSurfaceRelation::Separated);
        // World-space f64 positions lose this sub-ULP gap; the metric must
        // continue to come from the translation-free common frame.
        assert_eq!(result.witness_a.position, result.witness_b.position);
    }
}

#[test]
fn skewed_frontier_work_is_pool_independent_and_prunes_real_pairs() {
    let pools = pools();
    let a = PreparedProximityMesh::new(&repeated_triangle(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]],
        65,
        true,
    ))
    .unwrap();
    let mut mesh_b = repeated_triangle(face(1.0), 64, true);
    // Distant point subtrees are cheap; overlapping face leaves stay expensive.
    let mut vertices = mesh_b.vertices().to_vec();
    vertices.push([1_000.0, 1_000.0, 1.0]);
    let mut triangles = mesh_b.triangles().to_vec();
    triangles.extend([[3, 3, 3]; 32]);
    mesh_b = Mesh::new(vertices, triangles).unwrap();
    let b = PreparedProximityMesh::new(&mesh_b).unwrap();
    for (a, b) in [(a.identity(), b.identity()), (b.identity(), a.identity())] {
        let result = check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, &pools, true);
        assert!(result.triangle_pair_tests < 65 * 96);
        assert_eq!(result.distance.to_bits(), 1.0_f64.to_bits());
    }
}

#[test]
fn enlarged_extreme_separated_face_keeps_positive_analytic_minimum() {
    let pools = pools();
    let tiny = f32::from_bits(1);
    let a = PreparedProximityMesh::new(&repeated_triangle(
        [[0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0], [0.0, f32::MAX, 0.0]],
        32,
        true,
    ))
    .unwrap();
    let b = PreparedProximityMesh::new(&repeated_triangle(
        [[0.0, 0.0, 0.0], [tiny, 0.0, 0.0], [0.0, tiny, 0.0]],
        32,
        true,
    ))
    .unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(f32::MAX),
        Quat::from_rotation_x(-0.493),
        Vec3::Z,
    );
    let expected = 1.0 + f64::from(transform.y_axis.z) * f64::from(tiny);
    assert!(expected > 0.0 && expected < 1.0);
    let ia = a.identity();
    let ib = b.instance(transform).unwrap();
    for (a, b) in [(ia, ib), (ib, ia)] {
        let result = check::<PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a, b, &pools, true);
        assert!((result.distance - expected).abs() <= 1.0e-15);
        assert_eq!(result.relation, UnsignedSurfaceRelation::Separated);
        assert_eq!(
            result,
            a.minimum_distance(b, options(ProximityBroadPhase::Bvh))
                .unwrap()
        );
    }
}

#[test]
fn cached_subtree_ranges_partition_storage_without_growing_nodes() {
    assert_eq!(size_of::<Node64>(), 64);
    for count in [1, 8, 9, 17, 65, 768] {
        let prepared =
            PreparedProximityMesh::new(&repeated_triangle(face(0.0), count, true)).unwrap();
        let root = prepared.nodes[prepared.root as usize];
        assert_eq!(root.start, 0);
        assert_eq!(root.count as usize, count);
        for node in prepared.nodes.iter().copied() {
            assert!(node.start as usize + node.count as usize <= count);
            if node.is_leaf() {
                assert_eq!(node.right, NO_NODE);
                assert!((1..=LEAF_TRIANGLES).contains(&(node.count as usize)));
            } else {
                let left = prepared.nodes[node.left as usize];
                let right = prepared.nodes[node.right as usize];
                assert_eq!(left.start, node.start);
                assert_eq!(left.start + left.count, right.start);
                assert_eq!(left.count + right.count, node.count);
            }
        }
    }
}

#[test]
fn deep_frontier_exceeding_task_budget_is_grouped_without_losing_pairs() {
    let pools = pools();
    let a = PreparedProximityMesh::new(&repeated_triangle(face(0.0), 1_024, true)).unwrap();
    let b = PreparedProximityMesh::new(&repeated_triangle(face(1.0), 1_024, true)).unwrap();
    let expected = minimum_instance_distance_mode::<false, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(
        a.identity(),
        b.identity(),
        options(ProximityBroadPhase::Bvh),
    )
    .unwrap();
    assert_eq!(expected.triangle_pair_tests, 1_024 * 1_024);
    let results = pools.each_ref().map(|pool| {
        pool.install(|| {
            let work =
                traversal::<true, PARALLEL_PROXIMITY_PAIR_THRESHOLD>(a.identity(), b.identity());
            assert!(work.handoff.unwrap().1 > PARALLEL_PROXIMITY_FRONTIER_LIMIT);
            assert_eq!(work.handoff_tasks, PARALLEL_PROXIMITY_FRONTIER_LIMIT);
            assert_eq!(work.triangle_pair_tests, 1_024 * 1_024);
            let actual = a
                .identity()
                .minimum_distance(b.identity(), options(ProximityBroadPhase::Bvh))
                .unwrap();
            assert_semantic_bits(actual, expected);
            assert_eq!(actual.node_pair_tests, work.node_pair_tests);
            assert_eq!(actual.triangle_pair_tests, work.triangle_pair_tests);
            actual
        })
    });
    assert_eq!(results[0], results[1]);
}

#[test]
fn breadth_first_leaf_frontier_spills_to_bounded_depth_first_storage() {
    let count = 512;
    let a = PreparedProximityMesh::new(&repeated_triangle(face(1.0), count, true)).unwrap();
    let b = PreparedProximityMesh::new(&repeated_triangle(face(2.0), count, true)).unwrap();
    let work = traversal::<false, 1>(a.identity(), b.identity());
    assert!(work.used_depth_first_overflow);
    assert_eq!(work.triangle_pair_tests, count * count);
    assert_eq!((work.best.triangle_a, work.best.triangle_b), (0, 0));
}
