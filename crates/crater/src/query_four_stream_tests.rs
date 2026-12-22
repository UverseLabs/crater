//! Exact state/result checks for the test-only scalar stream interleaving.
use super::*;

#[cfg(not(target_arch = "wasm32"))]
mod common_next_node_occupancy {
    include!("query_common_next_node_occupancy.rs");
}

#[cfg(not(target_arch = "wasm32"))]
mod bvh4_trial {
    include!("query_bvh4_trial.rs");
    mod tests {
        include!("query_bvh4_tests.rs");
    }
}

fn public_hit<const CN: bool, const FN: bool>(
    q: &MeshQuery,
    input: PreparedBoundedRay,
) -> Option<RayHit> {
    if !CN && !FN {
        q.raycast_projection_max(input.traversal.ray, input.max_distance)
            .map(|p| RayHit {
                triangle: u32::MAX,
                position: p.position,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                distance: p.distance,
                front_face: false,
            })
    } else if !CN {
        // This is the production full-hit deferred-normal mode used by Small
        // parallel full-hit batches, not an oracle built from the candidate.
        q.raycast_max_deferred_normal(input.traversal.ray, input.max_distance)
    } else {
        q.raycast_max(input.traversal.ray, input.max_distance)
    }
}

fn checked_chunk<const K: usize, const CN: bool, const FN: bool>(
    q: &MeshQuery,
    inputs: &[PreparedBoundedRay],
) -> (Vec<Vec<Event>>, Occupancy) {
    let (actual, traces, occupancy) = chunk::<K, CN, FN>(q, inputs);
    if !CN && !FN {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut packet_output = vec![None; inputs.len()];
            let mut packet_trace = coherent_packet::Traces {
                events: vec![Vec::new(); inputs.len()],
            };
            macro_rules! check_packet {
                ($cache:literal) => {
                    coherent_packet::chunk::<K, $cache, _>(
                        q,
                        inputs,
                        &mut packet_output,
                        &mut packet_trace,
                    );
                    assert_eq!(
                        packet_trace.events, traces,
                        "shared-node packet event order"
                    );
                    assert_eq!(
                        projection_bits(&packet_output),
                        actual.iter().copied().map(hit_bits).collect::<Vec<_>>(),
                    );
                    coherent_packet::chunk::<K, $cache, _>(
                        q,
                        inputs,
                        &mut packet_output,
                        &mut coherent_packet::NoTrace,
                    );
                    assert_eq!(
                        projection_bits(&packet_output),
                        actual.iter().copied().map(hit_bits).collect::<Vec<_>>(),
                    );
                };
            }
            if q.bvh.has_ray_triangle_vertices_f64() {
                check_packet!(true);
            } else {
                check_packet!(false);
            }
        }
        let mut projections = vec![None; inputs.len()];
        if q.bvh.has_ray_triangle_vertices_f64() {
            crate::query::four_stream_projection_runtime::chunk::<K, true>(
                q,
                inputs,
                &mut projections,
            );
        } else {
            crate::query::four_stream_projection_runtime::chunk::<K, false>(
                q,
                inputs,
                &mut projections,
            );
        }
        assert_eq!(
            projection_bits(&projections),
            actual.iter().copied().map(hit_bits).collect::<Vec<_>>(),
            "production-shaped candidate projection output"
        );
    }
    let (vector_hits, vector_traces, vector_occupancy) = chunk_mode::<K, CN, FN, true>(q, inputs);
    assert_eq!(
        vector_traces, traces,
        "SIMD wave must preserve every scalar per-ray event"
    );
    assert_eq!(
        vector_hits.into_iter().map(hit_bits).collect::<Vec<_>>(),
        actual.iter().copied().map(hit_bits).collect::<Vec<_>>()
    );
    assert_eq!(
        vector_occupancy.internal_nodes_per_wave,
        occupancy.internal_nodes_per_wave
    );
    assert_eq!(
        vector_occupancy.finite_internal_nodes_per_wave,
        occupancy.finite_internal_nodes_per_wave
    );
    assert_eq!(
        vector_occupancy.live_streams_per_wave,
        occupancy.live_streams_per_wave
    );
    assert_eq!(vector_occupancy.node_steps, occupancy.node_steps);
    assert_eq!(
        vector_occupancy.maximum_stack_depth,
        occupancy.maximum_stack_depth
    );
    assert_eq!(vector_occupancy.refills, occupancy.refills);
    assert_eq!(vector_occupancy.completed_rays, occupancy.completed_rays);
    assert_eq!(occupancy.batched_child_requests, 0);
    assert_eq!(occupancy.batched_active_children, 0);
    let occupancy = vector_occupancy;
    assert_eq!(
        occupancy.batched_child_requests,
        2 * occupancy.finite_internal_nodes_per_wave[2..]
            .iter()
            .sum::<usize>()
    );
    assert_eq!(
        occupancy.batched_active_children,
        2 * occupancy
            .finite_internal_nodes_per_wave
            .iter()
            .enumerate()
            .skip(2)
            .map(|(n, &waves)| n * waves)
            .sum::<usize>()
    );
    assert_eq!(actual.len(), inputs.len());
    assert_eq!(traces.len(), inputs.len());
    for (ordinal, &input) in inputs.iter().enumerate() {
        let (expected, expected_trace) = frozen_reference::run::<K, CN, FN>(q, input);
        assert_eq!(
            traces[ordinal], expected_trace,
            "ray {ordinal}, K={K}, CN={CN}, FN={FN}"
        );
        assert_eq!(
            hit_bits(actual[ordinal]),
            hit_bits(expected),
            "ray {ordinal} frozen result"
        );
        assert_eq!(
            hit_bits(actual[ordinal]),
            hit_bits(public_hit::<CN, FN>(q, input)),
            "ray {ordinal} production result"
        );
    }
    assert_eq!(occupancy.refills, inputs.len());
    assert_eq!(occupancy.completed_rays, inputs.len());
    let pops = traces
        .iter()
        .flatten()
        .filter(|event| matches!(event, Event::Pop { .. }))
        .count();
    let internals = traces
        .iter()
        .flatten()
        .filter(|event| matches!(event, Event::Children { .. }))
        .count();
    let finite_internals: usize = traces
        .iter()
        .map(|trace| {
            let finite = trace
                .iter()
                .any(|event| matches!(event, Event::Dispatch { finite: true, .. }));
            if finite {
                trace
                    .iter()
                    .filter(|event| matches!(event, Event::Children { .. }))
                    .count()
            } else {
                0
            }
        })
        .sum();
    assert_eq!(occupancy.node_steps, pops);
    let observed_maximum = traces
        .iter()
        .flatten()
        .map(|event| match event {
            Event::Pop { pending, .. } => pending.len() + 1,
            Event::Children { pending_after, .. } => pending_after.len(),
            _ => 0,
        })
        .max()
        .unwrap_or(0);
    assert_eq!(occupancy.maximum_stack_depth, observed_maximum);
    assert!(observed_maximum <= K);
    assert_eq!(
        occupancy
            .live_streams_per_wave
            .iter()
            .enumerate()
            .map(|(n, &waves)| n * waves)
            .sum::<usize>(),
        pops
    );
    assert_eq!(
        occupancy
            .internal_nodes_per_wave
            .iter()
            .enumerate()
            .map(|(n, &waves)| n * waves)
            .sum::<usize>(),
        internals
    );
    assert_eq!(
        occupancy
            .finite_internal_nodes_per_wave
            .iter()
            .enumerate()
            .map(|(n, &waves)| n * waves)
            .sum::<usize>(),
        finite_internals
    );
    let waves = occupancy.live_streams_per_wave.iter().sum::<usize>();
    assert_eq!(
        occupancy.internal_nodes_per_wave.iter().sum::<usize>(),
        waves
    );
    assert_eq!(
        occupancy
            .finite_internal_nodes_per_wave
            .iter()
            .sum::<usize>(),
        waves
    );
    (traces, occupancy)
}

fn checked_dispatch<const CN: bool, const FN: bool>(
    q: &MeshQuery,
    inputs: &[PreparedBoundedRay],
) -> (Vec<Vec<Event>>, Occupancy) {
    let depth = q.bvh.max_depth as usize + 2;
    if depth <= 12 {
        checked_chunk::<12, CN, FN>(q, inputs)
    } else if depth <= 16 {
        checked_chunk::<16, CN, FN>(q, inputs)
    } else if depth <= 32 {
        checked_chunk::<32, CN, FN>(q, inputs)
    } else {
        checked_chunk::<CLOSEST_POINT_STACK_CAPACITY, CN, FN>(q, inputs)
    }
}

fn varied_soup(count: usize) -> Mesh {
    let cube = crate::primitives::cube(1.0).unwrap();
    let mut vertices = Vec::with_capacity(count * 3);
    let mut triangles = Vec::with_capacity(count);
    for ordinal in 0..count {
        let offset = match (ordinal / cube.triangle_count()) % 4 {
            0 | 3 => Vec3::ZERO, // Independent-index coincident facets.
            1 => Vec3::new(2.0, -0.25, 0.5),
            _ => Vec3::new(-1.5, 1.25, -0.5),
        };
        let corners = cube.triangle_vertices((ordinal % cube.triangle_count()) as u32);
        let first = vertices.len() as u32;
        vertices.extend(corners.map(|point| (point + offset).to_array()));
        triangles.push(if ordinal % 17 == 16 {
            [first, first, first]
        } else if ordinal % 5 == 0 {
            [first, first + 2, first + 1]
        } else {
            [first, first + 1, first + 2]
        });
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn prepared(ray: Ray, max_distance: f32) -> PreparedBoundedRay {
    PreparedBoundedRay {
        traversal: RayTraversal::new(ray),
        max_distance,
    }
}

fn varied_inputs() -> Vec<PreparedBoundedRay> {
    let tiny = f32::from_bits(1);
    let directions = [
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
        Vec3::ONE,
        -Vec3::ONE,
        Vec3::new(1.0, -0.5, 0.25),
        Vec3::new(1.0, tiny, tiny),
        Vec3::new(1.0, -0.0, 0.0),
    ];
    let origins = [
        Vec3::ZERO,
        Vec3::splat(-0.0),
        Vec3::splat(0.5),
        Vec3::new(0.5, -0.5, 0.5),
        Vec3::splat(100.0),
        Vec3::splat(-f32::MAX),
    ];
    let limits = [
        f32::INFINITY,
        2.5,
        2.5_f32.next_down(),
        2.5_f32.next_up(),
        0.0,
        -0.0,
        -1.0,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0042),
        f32::MAX,
    ];
    let mut inputs = Vec::new();
    for (index, direction) in directions.into_iter().enumerate() {
        let normalized = Ray::new(Vec3::ZERO, direction).unwrap().direction();
        for origin in origins
            .into_iter()
            .chain([-normalized * 3.0, normalized * 3.0])
        {
            for &limit in &limits {
                let ray = Ray::from_normalized(origin, normalized).unwrap();
                inputs.push(prepared(ray, limit));
            }
        }
        // Keep the exact pre-normalized subnormal/signed-zero direction bits.
        if index >= 9 {
            inputs.push(prepared(
                Ray::from_normalized(Vec3::ZERO, direction).unwrap(),
                f32::INFINITY,
            ));
        }
    }
    inputs
}

#[test]
fn frozen_trace_parity_all_modes_strategies_soups_and_cache_boundaries() {
    let inputs = varied_inputs();
    for count in [1, 12, 127, 4_096, 4_097] {
        let mesh = varied_soup(count);
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let q = MeshQuery::new_with_strategy(&mesh, strategy);
            // Trace-optimized Small owns f64 coordinates. FastBuild and >Small
            // cover the uncached projection path without mutating a BVH.
            assert_eq!(
                q.bvh.has_ray_triangle_vertices_f64(),
                strategy == MeshQueryBuildStrategy::TraceOptimized && count <= 4_096
            );
            for input in inputs.chunks(32) {
                checked_dispatch::<false, false>(&q, input);
                checked_dispatch::<false, true>(&q, input);
                checked_dispatch::<true, false>(&q, input);
                checked_dispatch::<true, true>(&q, input);
            }
        }
    }
}

#[test]
fn empty_tails_refill_and_mixed_lengths_preserve_each_original_trace() {
    let mesh = crate::primitives::cube(1.0).unwrap();
    let q = MeshQuery::new(&mesh);
    let long = prepared(
        Ray::new(Vec3::new(-3.0, -3.0, -3.0), Vec3::ONE).unwrap(),
        f32::INFINITY,
    );
    let miss = prepared(
        Ray::new(Vec3::splat(100.0), Vec3::ONE).unwrap(),
        f32::INFINITY,
    );
    let invalid = prepared(long.traversal.ray, f32::NAN);
    let zero = prepared(Ray::new(Vec3::ZERO, Vec3::ONE).unwrap(), -0.0);
    let mixed: Vec<_> = (0..32)
        .map(|index| [long, invalid, miss, zero, long][index % 5])
        .collect();
    let mut saw_partial_wave = false;
    let mut saw_full_wave = false;
    let mut saw_different_lengths = false;
    for count in 0..=32 {
        let (trace, occupancy) = checked_dispatch::<false, false>(&q, &mixed[..count]);
        if count == 0 {
            assert_eq!(occupancy.node_steps, 0);
            assert_eq!(occupancy.live_streams_per_wave, [0; 5]);
        }
        saw_partial_wave |= occupancy.live_streams_per_wave[1..4]
            .iter()
            .any(|&n| n != 0);
        saw_full_wave |= occupancy.live_streams_per_wave[4] != 0;
        let lengths: Vec<_> = trace
            .iter()
            .map(|events| {
                events
                    .iter()
                    .filter(|e| matches!(e, Event::Pop { .. }))
                    .count()
            })
            .collect();
        saw_different_lengths |= lengths.windows(2).any(|w| w[0] != w[1]);
        if count > 4 {
            assert!(occupancy.refills > 4);
        }
    }
    assert!(saw_partial_wave && saw_full_wave && saw_different_lengths);
}

#[test]
fn exact_ties_edges_parallel_and_overflow_fallback_are_exercised() {
    // Three coincident triangles make equal-distance full-hit replacements
    // observable; a reversed facet and repeated-index facet exercise rejection.
    let mesh = Mesh::new(
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 1, 2], [0, 2, 1], [0, 0, 0]],
    )
    .unwrap();
    let q = MeshQuery::new(&mesh);
    let inputs = [
        prepared(
            Ray::from_normalized(Vec3::new(0.0, 0.0, -1.0), Vec3::Z).unwrap(),
            1.0,
        ),
        prepared(
            Ray::from_normalized(Vec3::new(0.0, 0.0, -1.0), Vec3::new(-0.0, 0.0, 1.0)).unwrap(),
            1.0,
        ),
        prepared(Ray::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::Z).unwrap(), 1.0),
        prepared(
            Ray::new(
                Vec3::ZERO,
                Vec3::new(1.0, f32::from_bits(1), f32::from_bits(1)),
            )
            .unwrap(),
            f32::INFINITY,
        ),
        prepared(
            Ray::new(Vec3::splat(-f32::MAX), Vec3::ONE).unwrap(),
            f32::INFINITY,
        ),
    ];
    let (trace, _) = checked_dispatch::<true, true>(&q, &inputs);
    assert_eq!(
        q.raycast_max(inputs[0].traversal.ray, 1.0)
            .unwrap()
            .triangle,
        0
    );
    assert!(
        trace
            .iter()
            .flatten()
            .any(|e| matches!(e, Event::Dispatch { parallel: true, .. }))
    );
    assert!(trace.iter().flatten().any(|e| matches!(
        e,
        Event::Dispatch {
            parallel: false,
            finite: false,
            ..
        }
    )));
    let tie_trace = &trace[0];
    let equal_candidates = tie_trace
        .iter()
        .filter(|e| {
            matches!(e,
        Event::Triangle { distance: Some(bits), .. } if *bits == 1.0_f32.to_bits())
        })
        .count();
    assert!(equal_candidates >= 2);
    let (_, projection_occupancy) = checked_dispatch::<false, false>(&q, &inputs);
    assert!(projection_occupancy.node_steps > 0);
}

#[test]
fn independent_equal_bound_comb_exercises_all_original_stack_dispatch_regimes() {
    // Same valid child-index/ordered-primitive synthetic comb used by the
    // tracked direct-descent contract tests. Its triangle caches stay intact;
    // only the newly owned BVH nodes and proven maximum depth are replaced.
    let mesh = Mesh::new(
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2], [0, 2, 1]],
    )
    .unwrap();
    let mut seen_capacity = std::collections::BTreeSet::new();
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        for depth in [0_u32, 10, 11, 14, 15, 30, 31, 40] {
            let mut q = MeshQuery::new_with_strategy(&mesh, strategy);
            let low = q.bvh.triangle_order.iter().position(|&id| id == 0).unwrap() as u32;
            let high = q.bvh.triangle_order.iter().position(|&id| id == 1).unwrap() as u32;
            let leaf = |first| PackedBvhNode {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 0.0],
                left_or_first: first,
                right_or_count: crate::bvh::LEAF_BIT | 1,
            };
            let bvh = Arc::get_mut(&mut q.bvh).expect("new query exclusively owns BVH");
            bvh.nodes.clear();
            if depth == 0 {
                bvh.nodes.push(leaf(low));
            } else {
                for level in 0..depth {
                    bvh.nodes.push(PackedBvhNode {
                        min: [-1.0, -1.0, 0.0],
                        max: [1.0, 1.0, 0.0],
                        left_or_first: level + 1,
                        right_or_count: depth + 1 + level,
                    });
                }
                bvh.nodes.push(leaf(high));
                for _ in 0..depth {
                    bvh.nodes.push(leaf(low));
                }
            }
            bvh.max_depth = depth;
            // Prove this fixture's stated depth from actual reachable links.
            let mut todo = vec![(0_u32, 0_u32)];
            let mut observed_depth = 0;
            while let Some((index, level)) = todo.pop() {
                observed_depth = observed_depth.max(level);
                let node = q.bvh.nodes[index as usize];
                if node.is_leaf() {
                    assert!((node.left_or_first as usize) < q.bvh.triangle_order.len());
                } else {
                    assert!(node.left_or_first > index && node.right_or_count > index);
                    todo.extend([
                        (node.left_or_first, level + 1),
                        (node.right_or_count, level + 1),
                    ]);
                }
            }
            assert_eq!(observed_depth, q.bvh.max_depth);
            let inputs: Vec<_> = [Vec3::new(0.1, 0.2, -1.0), -Vec3::Z]
                .into_iter()
                .flat_map(|direction| {
                    [
                        0.0,
                        -0.0,
                        2.0,
                        2.0_f32.next_down(),
                        2.0_f32.next_up(),
                        f32::INFINITY,
                    ]
                    .map(|limit| {
                        prepared(
                            Ray::new(Vec3::new(0.0, 0.0, 2.0), direction).unwrap(),
                            limit,
                        )
                    })
                })
                .collect();
            let (trace, _) = checked_dispatch::<true, true>(&q, &inputs);
            checked_dispatch::<false, true>(&q, &inputs);
            checked_dispatch::<false, false>(&q, &inputs);
            for event in trace.iter().flatten() {
                if let Event::Dispatch { stack_capacity, .. } = event {
                    seen_capacity.insert(*stack_capacity);
                }
            }
            if depth != 0 {
                assert!(trace.iter().flatten().any(|event| matches!(event,
                    Event::Triangle { replacement: true, limit_before, distance: Some(distance),
                        candidate: Some(HitBits { triangle: 0, .. }), .. } if limit_before == distance)));
            }
        }
    }
    assert_eq!(
        seen_capacity,
        [12, 16, 32, CLOSEST_POINT_STACK_CAPACITY]
            .into_iter()
            .collect()
    );
}

fn read_frozen_rays(scale: &str) -> Vec<PreparedBoundedRay> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bytes = std::fs::read(root.join(format!(
        "benchmarks/fixtures/feature-matrix/{scale}-rays.f32le"
    )))
    .unwrap();
    assert_eq!(bytes.len(), 4_096 * 7 * 4);
    bytes
        .chunks_exact(28)
        .map(|record| {
            let values: [f32; 7] = std::array::from_fn(|index| {
                f32::from_le_bytes(record[index * 4..index * 4 + 4].try_into().unwrap())
            });
            let origin = Vec3::new(values[0], values[1], values[2]);
            let direction = Vec3::new(values[3], values[4], values[5]);
            let ray = Ray::from_normalized(origin, direction).unwrap();
            assert_eq!(
                ray.origin().to_array().map(f32::to_bits),
                origin.to_array().map(f32::to_bits)
            );
            assert_eq!(
                ray.direction().to_array().map(f32::to_bits),
                direction.to_array().map(f32::to_bits)
            );
            prepared(ray, values[6])
        })
        .collect()
}

fn final_hit_bits(traces: &[Vec<Event>]) -> Vec<Option<HitBits>> {
    traces
        .iter()
        .map(|trace| match trace.last() {
            Some(Event::Finish { hit }) => hit.clone(),
            _ => panic!("every source ray must finish exactly once"),
        })
        .collect()
}

fn projection_bits(projections: &[Option<RayProjection>]) -> Vec<Option<HitBits>> {
    projections
        .iter()
        .map(|p| {
            hit_bits(p.map(|p| RayHit {
                triangle: u32::MAX,
                position: p.position,
                barycentric: Vec3::ZERO,
                geometric_normal: Vec3::ZERO,
                distance: p.distance,
                front_face: false,
            }))
        })
        .collect()
}

#[test]
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn public_parallel_batches_and_reused_output_match_in_one_four_sixteen_thread_pools() {
    let varied = varied_inputs();
    let input: Vec<_> = varied.iter().copied().cycle().take(1_024).collect();
    let tuples: Vec<_> = input
        .iter()
        .map(|r| (r.traversal.ray, r.max_distance))
        .collect();
    let batch = PreparedRayBatch::new(&tuples);
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let q = MeshQuery::new_with_strategy(&varied_soup(127), strategy);
        let mut compact = Vec::new();
        let mut full = Vec::new();
        for group in input.chunks(SMALL_MESH_RAY_PROJECTION_CHUNK) {
            compact.extend(final_hit_bits(
                &checked_dispatch::<false, false>(&q, group).0,
            ));
            full.extend(final_hit_bits(&checked_dispatch::<true, true>(&q, group).0));
        }
        for threads in [1, 4, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut output = vec![None; input.len() + 19];
                q.raycast_prepared_projections_into(&batch, &mut output);
                assert_eq!(projection_bits(&output), compact);
                crate::query::four_stream_projection_runtime::prepared_parallel(
                    &q,
                    &batch.rays,
                    &mut output,
                    SMALL_MESH_RAY_PROJECTION_CHUNK,
                );
                assert_eq!(projection_bits(&output), compact);
                q.raycast_prepared_projections_into(&batch, &mut output);
                assert_eq!(projection_bits(&output), compact);
                let mut hits = vec![None; input.len() + 19];
                q.raycast_max_batch_into(&tuples, &mut hits);
                assert_eq!(hits.into_iter().map(hit_bits).collect::<Vec<_>>(), full);
            });
        }
    }
}

#[test]
#[ignore = "ROOT manually runs frozen 4096-ray structural diagnostics; constructs Huge/Giant meshes, no clocks"]
fn frozen_four_scale_4096_ray_structure_and_finite_root_thresholds() {
    // Exact current harness load_input_mesh(None)/Scale::resolution mapping.
    // Shared ray sidecars are read, never regenerated or renormalized.
    for (scale, segments, rings) in [
        ("small", 32, 16),
        ("medium", 160, 96),
        ("huge", 512, 512),
        ("giant", 1_152, 1_152),
    ] {
        let mesh = crate::primitives::deformed_sphere(1.0, segments, rings).unwrap();
        let input = read_frozen_rays(scale);
        assert_eq!(input.len(), 4_096);
        for strategy in [
            MeshQueryBuildStrategy::TraceOptimized,
            MeshQueryBuildStrategy::FastBuild,
        ] {
            let q = MeshQuery::new_with_strategy(&mesh, strategy);
            let batch = PreparedRayBatch {
                rays: input.clone(),
            };
            let mut public_output = vec![None; input.len() + 19];
            q.raycast_prepared_projections_into(&batch, &mut public_output);
            let public_before = projection_bits(&public_output);
            let mut ordered_candidate = Vec::new();
            let threshold_allows_finite = (FINITE_ROOT_SLAB_MIN_TRIANGLES
                ..=FINITE_ROOT_SLAB_MAX_TRIANGLES)
                .contains(&mesh.triangle_count());
            // Preserve the current public batch's actual grain per scale.
            let production_chunk_size = if mesh.triangle_count() <= 4_096 {
                SMALL_MESH_RAY_PROJECTION_CHUNK
            } else if mesh.triangle_count() <= 65_536 {
                MEDIUM_MESH_RAY_CHUNK
            } else {
                LARGE_MESH_RAY_CHUNK
            };
            let mut total = Occupancy::default();
            let mut saw_finite = false;
            let mut saw_nonfinite = false;
            for group in input.chunks(production_chunk_size) {
                let (traces, stats) = checked_dispatch::<false, false>(&q, group);
                ordered_candidate.extend(final_hit_bits(&traces));
                for (trace, ray) in traces.iter().zip(group) {
                    let expected_finite = threshold_allows_finite
                        && !ray.traversal.has_parallel_axis()
                        && ray.traversal.finite_slab_products(q.bvh.nodes[0]);
                    for event in trace {
                        if let Event::Dispatch { finite, .. } = event {
                            assert_eq!(*finite, expected_finite);
                            saw_finite |= *finite;
                            saw_nonfinite |= !*finite;
                        }
                    }
                }
                for i in 0..=4 {
                    total.internal_nodes_per_wave[i] += stats.internal_nodes_per_wave[i];
                    total.finite_internal_nodes_per_wave[i] +=
                        stats.finite_internal_nodes_per_wave[i];
                    total.live_streams_per_wave[i] += stats.live_streams_per_wave[i];
                }
                total.refills += stats.refills;
                total.completed_rays += stats.completed_rays;
                total.node_steps += stats.node_steps;
                total.maximum_stack_depth =
                    total.maximum_stack_depth.max(stats.maximum_stack_depth);
                total.batched_child_requests += stats.batched_child_requests;
                total.batched_active_children += stats.batched_active_children;
            }
            assert_eq!(ordered_candidate, public_before);
            q.raycast_prepared_projections_into(&batch, &mut public_output);
            assert_eq!(projection_bits(&public_output), public_before);
            assert_eq!(total.completed_rays, input.len());
            assert!(total.node_steps > 0);
            assert!(total.internal_nodes_per_wave[1..].iter().any(|&n| n != 0));
            assert_eq!(saw_finite, threshold_allows_finite);
            if !threshold_allows_finite {
                assert!(saw_nonfinite);
            }
            eprintln!(
                "structural counters only: {scale}, {strategy:?}, triangles={}, production_chunk_size={production_chunk_size}, {total:?}",
                mesh.triangle_count()
            );
        }
    }
}
