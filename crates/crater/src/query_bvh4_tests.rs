// Child of private query_bvh4_trial, itself below four_stream_trial::tests.
use super::*;

#[derive(Debug, PartialEq, Eq)]
struct QuerySnapshot {
    nodes: Vec<[u32; 8]>,
    order: Vec<u32>,
    depth: u32,
    vertices: Vec<[u32; 3]>,
    triangles: Vec<[u32; 3]>,
}

fn snapshot(q: &MeshQuery) -> QuerySnapshot {
    QuerySnapshot {
        nodes: q
            .bvh
            .nodes
            .iter()
            .map(|node| {
                [
                    node.min[0].to_bits(),
                    node.min[1].to_bits(),
                    node.min[2].to_bits(),
                    node.left_or_first,
                    node.max[0].to_bits(),
                    node.max[1].to_bits(),
                    node.max[2].to_bits(),
                    node.right_or_count,
                ]
            })
            .collect(),
        order: q.bvh.triangle_order.clone(),
        depth: q.bvh.max_depth,
        vertices: q
            .mesh
            .vertices()
            .iter()
            .map(|vertex| vertex.map(f32::to_bits))
            .collect(),
        triangles: q.mesh.triangles().to_vec(),
    }
}

fn input_bits(input: PreparedBoundedRay) -> [u32; 10] {
    let traversal = input.traversal;
    let origin = traversal.ray.origin().to_array();
    let direction = traversal.ray.direction().to_array();
    let inverse = traversal.inverse_direction.to_array();
    [
        origin[0].to_bits(),
        origin[1].to_bits(),
        origin[2].to_bits(),
        direction[0].to_bits(),
        direction[1].to_bits(),
        direction[2].to_bits(),
        inverse[0].to_bits(),
        inverse[1].to_bits(),
        inverse[2].to_bits(),
        input.max_distance.to_bits(),
    ]
}

fn frozen_hit<const K: usize, const FULL: bool>(
    q: &MeshQuery,
    input: PreparedBoundedRay,
) -> Option<RayHit> {
    frozen_reference::run::<K, false, FULL>(q, input).0
}

fn original_hit<const FULL: bool>(q: &MeshQuery, input: PreparedBoundedRay) -> Option<RayHit> {
    let depth = q.bvh.max_depth as usize + 2;
    if depth <= 12 {
        frozen_hit::<12, FULL>(q, input)
    } else if depth <= 16 {
        frozen_hit::<16, FULL>(q, input)
    } else if depth <= 32 {
        frozen_hit::<32, FULL>(q, input)
    } else {
        frozen_hit::<CLOSEST_POINT_STACK_CAPACITY, FULL>(q, input)
    }
}

fn check_inputs<const FULL: bool>(q: &MeshQuery, tree: &WideTree, inputs: &[PreparedBoundedRay]) {
    let before = snapshot(q);
    let input_before: Vec<_> = inputs.iter().copied().map(input_bits).collect();
    let sidecar_count = tree.nodes.len();
    let capacity = tree.stack_capacity;
    // Exercise zero-length/tail slices without inferring a packet/chunk policy.
    for part in inputs.chunks(31) {
        for (ordinal, &input) in part.iter().enumerate() {
            let expected = original_hit::<FULL>(q, input);
            assert_eq!(
                hit_bits(expected),
                hit_bits(public_hit::<false, FULL>(q, input))
            );
            let (actual, work) = tree.run::<FULL>(q, input);
            let (counter_free, _) = tree.run_mode::<FULL, NoWork>(q, input);
            assert_eq!(
                hit_bits(counter_free),
                hit_bits(actual),
                "observer changed output bits"
            );
            if !FULL {
                let projection = tree.projection(q, input);
                let projection_hit = projection.map(|p| RayHit {
                    triangle: u32::MAX,
                    distance: p.distance,
                    position: p.position,
                    barycentric: Vec3::ZERO,
                    geometric_normal: Vec3::ZERO,
                    front_face: false,
                });
                assert_eq!(hit_bits(projection_hit), hit_bits(actual));
            }
            assert_eq!(
                hit_bits(actual),
                hit_bits(expected),
                "full={FULL}, local ordinal={ordinal}, input={:?}",
                input_bits(input)
            );
            assert!(
                work.max_stack <= capacity,
                "wide stack exceeded construction proof"
            );
            if FULL {
                assert_eq!(work.zero_fallbacks, 0);
            }
        }
    }
    assert_eq!(snapshot(q), before, "immutable query/source changed");
    assert_eq!(
        inputs.iter().copied().map(input_bits).collect::<Vec<_>>(),
        input_before
    );
    assert_eq!(tree.nodes.len(), sidecar_count);
    assert_eq!(tree.stack_capacity, capacity);
}

#[test]
fn wide_sidecar_all_rich_bits_match_frozen_scalar_soups_and_boundaries() {
    let inputs = varied_inputs();
    for count in [1, 12, 127, 960, 4096, 4097] {
        let mesh = varied_soup(count);
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let q = MeshQuery::new_with_strategy(&mesh, strategy);
            let before = snapshot(&q);
            let tree = WideTree::new(&q).expect("valid immutable sidecar construction");
            assert_eq!(
                snapshot(&q),
                before,
                "construction mutated binary/source data"
            );
            check_inputs::<false>(&q, &tree, &[]);
            check_inputs::<true>(&q, &tree, &[]);
            check_inputs::<false>(&q, &tree, &inputs);
            check_inputs::<true>(&q, &tree, &inputs);
        }
    }
}

#[test]
fn wide_ties_signed_zero_and_exact_limits_keep_source_and_normal_bits() {
    let mesh = Mesh::new(
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 1, 2], [0, 2, 1], [0, 0, 0]],
    )
    .unwrap();
    let mut inputs = Vec::new();
    for direction in [Vec3::Z, -Vec3::Z, Vec3::new(-0.0, 0.0, 1.0)] {
        for origin in [
            Vec3::ZERO,
            Vec3::splat(-0.0),
            -direction,
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::splat(-f32::MAX),
        ] {
            for limit in [
                0.0,
                -0.0,
                1.0_f32.next_down(),
                1.0,
                1.0_f32.next_up(),
                f32::INFINITY,
                f32::NAN,
                -1.0,
            ] {
                inputs.push(prepared(
                    Ray::from_normalized(origin, direction).unwrap(),
                    limit,
                ));
            }
        }
    }
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let q = MeshQuery::new_with_strategy(&mesh, strategy);
        let tree = WideTree::new(&q).unwrap();
        check_inputs::<false>(&q, &tree, &inputs);
        check_inputs::<true>(&q, &tree, &inputs);
        let zero = prepared(Ray::from_normalized(Vec3::ZERO, Vec3::Z).unwrap(), 0.0);
        let (projection, work) = tree.run::<false>(&q, zero);
        assert_eq!(projection.unwrap().distance, 0.0);
        assert!(
            work.zero_fallbacks > 0,
            "signed-zero-sensitive compact route was not exercised"
        );
        assert_eq!(
            hit_bits(projection),
            hit_bits(original_hit::<false>(&q, zero))
        );
        let tie = prepared(
            Ray::from_normalized(Vec3::new(0.0, 0.0, -1.0), Vec3::Z).unwrap(),
            1.0,
        );
        assert_eq!(tree.run::<true>(&q, tie).0.unwrap().triangle, 0);
    }
}

#[test]
fn wide_extreme_finite_source_scales_match_unchanged_scalar_predicates() {
    let tiny = f32::from_bits(1);
    for scale in [tiny, f32::MIN_POSITIVE, 1.0, f32::MAX * 0.25] {
        let mesh = Mesh::new(
            vec![
                [-scale, -scale, 0.0],
                [scale, -scale, 0.0],
                [0.0, scale, 0.0],
                [0.0, 0.0, -0.0],
            ],
            vec![[0, 1, 2], [0, 2, 1], [3, 3, 3]],
        )
        .unwrap();
        let mut inputs = Vec::new();
        for origin in [
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -scale),
            Vec3::splat(-f32::MAX),
        ] {
            for direction in [
                Vec3::Z,
                Vec3::new(1.0, tiny, tiny),
                Vec3::new(-0.0, 0.0, 1.0),
            ] {
                for limit in [scale.next_down(), scale, scale.next_up(), f32::INFINITY] {
                    inputs.push(prepared(
                        Ray::from_normalized(origin, direction).unwrap(),
                        limit,
                    ));
                }
            }
        }
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let q = MeshQuery::new_with_strategy(&mesh, strategy);
            let tree = WideTree::new(&q).unwrap();
            check_inputs::<false>(&q, &tree, &inputs);
            check_inputs::<true>(&q, &tree, &inputs);
        }
    }
}

fn original_events(q: &MeshQuery, input: PreparedBoundedRay) -> Vec<Event> {
    let required = q.bvh.max_depth as usize + 2;
    if required <= 12 {
        frozen_reference::run::<12, false, false>(q, input).1
    } else if required <= 16 {
        frozen_reference::run::<16, false, false>(q, input).1
    } else if required <= 32 {
        frozen_reference::run::<32, false, false>(q, input).1
    } else {
        frozen_reference::run::<CLOSEST_POINT_STACK_CAPACITY, false, false>(q, input).1
    }
}

#[test]
#[ignore = "ROOT-only frozen Small BVH4 correctness/work census, no performance timers"]
fn frozen_small_wide_work_census() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    assert_eq!(mesh.triangle_count(), 960);
    let inputs = read_frozen_rays("small");
    assert_eq!(inputs.len(), 4096);
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let q = MeshQuery::new_with_strategy(&mesh, strategy);
        let before = snapshot(&q);
        let tree = WideTree::new(&q).unwrap();
        let mut original = Work::default();
        let mut wide = Work::default();
        for &input in &inputs {
            let events = original_events(&q, input);
            for (index, event) in events.iter().enumerate() {
                match event {
                    Event::Children { .. } => original.child_slabs += 2,
                    Event::Triangle { .. } => original.triangle_tests += 1,
                    Event::Pop { node, pending, .. } => {
                        original.max_stack = original.max_stack.max(pending.len() + 1);
                        if matches!(events.get(index + 1), Some(Event::Pruned)) {
                            original.pruned += 1;
                        } else if q.bvh.nodes[*node as usize].is_leaf() {
                            original.leaf_pops += 1;
                        } else {
                            original.internal_pops += 1;
                        }
                    }
                    _ => {}
                }
            }
            let (hit, work) = tree.run::<false>(&q, input);
            let (counter_free, _) = tree.run_mode::<false, NoWork>(&q, input);
            assert_eq!(hit_bits(counter_free), hit_bits(hit));
            assert_eq!(hit_bits(hit), hit_bits(original_hit::<false>(&q, input)));
            assert_eq!(
                hit_bits(hit),
                hit_bits(public_hit::<false, false>(&q, input))
            );
            // Fallback work is deliberately not hidden in the wide counters.
            // A nonzero fallback count prevents interpreting these as total
            // operation work without adding the original rerun's work.
            wide.child_slabs += work.child_slabs;
            wide.triangle_tests += work.triangle_tests;
            wide.internal_pops += work.internal_pops;
            wide.leaf_pops += work.leaf_pops;
            wide.pruned += work.pruned;
            wide.zero_fallbacks += work.zero_fallbacks;
            wide.max_stack = wide.max_stack.max(work.max_stack);
        }
        assert_eq!(snapshot(&q), before);
        assert!(wide.max_stack <= tree.stack_capacity);
        println!(
            "builder={strategy:?}, rays=4096, original={original:?}, wide={wide:?}, sidecar_nodes={}, sidecar_payload_bytes={}, reserved_bytes={}, stack_bound={}",
            tree.nodes.len(),
            tree.nodes.len() * std::mem::size_of::<WideNode>(),
            tree.nodes.capacity() * std::mem::size_of::<WideNode>(),
            tree.stack_capacity
        );
    }
}

#[test]
fn wide_preparation_refuses_unproved_depth_without_modifying_source() {
    let mut q = MeshQuery::new(&crate::primitives::cube(1.0).unwrap());
    Arc::get_mut(&mut q.bvh).unwrap().max_depth = 65;
    let before = snapshot(&q);
    assert!(WideTree::new(&q).is_none());
    assert_eq!(snapshot(&q), before);
}

#[test]
#[should_panic]
fn independent_layout_replay_detects_changed_bound_bits() {
    let q = MeshQuery::new(&crate::primitives::cube(1.0).unwrap());
    let mut tree = WideTree::new(&q).unwrap();
    tree.nodes[0].min[0][0] = f32::from_bits(tree.nodes[0].min[0][0].to_bits() ^ 1);
    tree.validate(&q);
}

#[test]
#[should_panic]
fn independent_layout_replay_detects_false_stack_certificate() {
    let q = MeshQuery::new(&crate::primitives::cube(1.0).unwrap());
    let mut tree = WideTree::new(&q).unwrap();
    tree.stack_capacity += 1;
    tree.validate(&q);
}
