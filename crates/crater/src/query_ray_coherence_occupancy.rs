//! Private diagnostic draft only. Include as a child of
//! query_four_stream_trial::tests::common_next_node_occupancy to reuse the
//! existing independent scalar captures and head-only read-group census.
//! No runtime packet engine, clocks or performance claim.
use super::*;

use crate::query::four_stream_trial::coherent_morton_key as morton_key;

// One fixed policy, before observing results. Six-dimensional bit Morton order
// over origin xyz and direction xyz; use the leading 16 ordered-f32 bits for
// each coordinate, and break key ties by original ordinal. This is not axis
// grouping, mesh-dependent preparation or result caching. Coarse keys affect
// ONLY which independent rays occupy each unchanged-size hypothetical job.
fn ordered_float_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn ray_key(input: PreparedBoundedRay) -> u128 {
    let ray = input.traversal.ray;
    let coordinates = [
        ray.origin.x,
        ray.origin.y,
        ray.origin.z,
        ray.direction.x,
        ray.direction.y,
        ray.direction.z,
    ]
    .map(|value| (ordered_float_bits(value) >> 16) as u16);
    morton_key::interleave(coordinates)
}

fn coherent_permutation(inputs: &[PreparedBoundedRay]) -> Vec<usize> {
    let mut keys: Vec<_> = inputs
        .iter()
        .copied()
        .enumerate()
        .map(|(ordinal, input)| (ray_key(input), ordinal))
        .collect();
    keys.sort_unstable();
    keys.into_iter().map(|(_, ordinal)| ordinal).collect()
}

fn scatter<T: Clone>(sorted: &[T], permutation: &[usize]) -> Vec<T> {
    assert_eq!(sorted.len(), permutation.len());
    if sorted.is_empty() {
        return Vec::new();
    }
    let mut result = vec![sorted[0].clone(); sorted.len()];
    let mut assigned = vec![false; sorted.len()];
    for (value, &ordinal) in sorted.iter().zip(permutation) {
        assert!(ordinal < result.len());
        assert!(!assigned[ordinal], "permutation repeats an original ray");
        assigned[ordinal] = true;
        result[ordinal] = value.clone();
    }
    assert!(assigned.into_iter().all(|value| value));
    result
}

#[test]
fn coherent_packet_keys_preserve_all_ordinals_and_bit_identical_inputs() {
    assert_eq!(ordered_float_bits(-0.0) + 1, ordered_float_bits(0.0));
    assert!(ordered_float_bits(-1.0) < ordered_float_bits(-0.0));
    assert!(ordered_float_bits(0.0) < ordered_float_bits(1.0));
    assert!(coherent_permutation(&[]).is_empty());
    assert!(scatter::<usize>(&[], &[]).is_empty());
    let inputs: Vec<_> = (0..35)
        .map(|ordinal| PreparedBoundedRay {
            traversal: RayTraversal::new(
                Ray::new(
                    Vec3::new(
                        if ordinal % 2 == 0 { -0.0 } else { 0.0 },
                        (ordinal % 3) as f32,
                        1.0,
                    ),
                    Vec3::new(0.0, -0.0, 1.0),
                )
                .unwrap(),
            ),
            max_distance: [f32::from_bits(0x7fc0_0123), -0.0, 0.0, -1.0, f32::INFINITY]
                [ordinal % 5],
        })
        .collect();
    let permutation = coherent_permutation(&inputs);
    let mut sorted_ordinals = permutation.clone();
    sorted_ordinals.sort_unstable();
    assert_eq!(sorted_ordinals, (0..inputs.len()).collect::<Vec<_>>());
    for pair in permutation.windows(2) {
        assert!((ray_key(inputs[pair[0]]), pair[0]) < (ray_key(inputs[pair[1]]), pair[1]));
    }
    let reordered: Vec<_> = permutation.iter().map(|&ordinal| inputs[ordinal]).collect();
    let restored = scatter(&reordered, &permutation);
    for (original, restored) in inputs.iter().zip(restored) {
        assert_eq!(
            original.traversal.ray.origin.to_array().map(f32::to_bits),
            restored.traversal.ray.origin.to_array().map(f32::to_bits)
        );
        assert_eq!(
            original
                .traversal
                .ray
                .direction
                .to_array()
                .map(f32::to_bits),
            restored
                .traversal
                .ray
                .direction
                .to_array()
                .map(f32::to_bits)
        );
        assert_eq!(
            original.max_distance.to_bits(),
            restored.max_distance.to_bits()
        );
    }
}

#[test]
#[ignore = "ROOT only: fixed ray-only ordering/common-head structural census, no clocks"]
fn frozen_small_fixed_coherent_packet_occupancy() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    assert_eq!(mesh.triangle_count(), 960);
    let inputs = read_frozen_rays("small");
    assert_eq!(inputs.len(), 4096);
    let permutation = coherent_permutation(&inputs);
    let reordered: Vec<_> = permutation.iter().map(|&ordinal| inputs[ordinal]).collect();
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let q = MeshQuery::new_with_strategy(&mesh, strategy);
        let (original_projection, original_projection_hits) =
            diagnostic_mode::<false, false>(&q, &inputs, 32);
        let (coherent_projection, coherent_projection_hits) =
            diagnostic_mode::<false, false>(&q, &reordered, 32);
        assert_eq!(
            scatter(&coherent_projection_hits, &permutation),
            original_projection_hits
        );
        let (original_full, original_full_hits) = diagnostic_mode::<false, true>(&q, &inputs, 16);
        let (coherent_full, coherent_full_hits) =
            diagnostic_mode::<false, true>(&q, &reordered, 16);
        assert_eq!(
            scatter(&coherent_full_hits, &permutation),
            original_full_hits
        );
        // Shared counts can change. Actual per-ray work and outcomes cannot.
        for (original, coherent) in [
            (&original_projection, &coherent_projection),
            (&original_full, &coherent_full),
        ] {
            assert_eq!(original.rays, coherent.rays);
            assert_eq!(original.jobs, coherent.jobs);
            assert_eq!(original.popped, coherent.popped);
            assert_eq!(original.pruned_before_load, coherent.pruned_before_load);
            assert_eq!(original.actual_pop_reads, coherent.actual_pop_reads);
            assert_eq!(
                original.actual_child_bound_reads,
                coherent.actual_child_bound_reads
            );
            assert_eq!(
                original.unchanged_child_slab_calls,
                coherent.unchanged_child_slab_calls
            );
        }
        println!(
            "builder={strategy:?} original_projection={original_projection:?} coherent_projection={coherent_projection:?}"
        );
        println!(
            "builder={strategy:?} original_full={original_full:?} coherent_full={coherent_full:?}"
        );
    }
}

#[test]
fn coherent_public_batches_keep_mixed_limit_hits_in_all_worker_pools() {
    let varied = varied_inputs();
    let inputs: Vec<_> = varied.iter().copied().cycle().take(1_024).collect();
    let permutation = coherent_permutation(&inputs);
    let original_batch = PreparedRayBatch {
        rays: inputs.clone(),
    };
    let sorted_batch = PreparedRayBatch {
        rays: permutation.iter().map(|&ordinal| inputs[ordinal]).collect(),
    };
    let tuples = |batch: &PreparedRayBatch| {
        batch
            .rays
            .iter()
            .map(|input| (input.traversal.ray, input.max_distance))
            .collect::<Vec<_>>()
    };
    let original_tuples = tuples(&original_batch);
    let sorted_tuples = tuples(&sorted_batch);
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let q = MeshQuery::new_with_strategy(&varied_soup(127), strategy);
        let expected_projection: Vec<_> = inputs
            .iter()
            .map(|&input| hit_bits(public_hit::<false, false>(&q, input)))
            .collect();
        let expected_full: Vec<_> = inputs
            .iter()
            .map(|&input| hit_bits(public_hit::<true, true>(&q, input)))
            .collect();
        for threads in [1, 4, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut projections = vec![None; inputs.len() + 19];
                coherent_packet::fresh_prepared_parallel(&q, &inputs, &mut projections);
                assert_eq!(projection_bits(&projections), expected_projection);
                q.raycast_prepared_projections_into(&original_batch, &mut projections);
                assert_eq!(projection_bits(&projections), expected_projection);
                q.raycast_prepared_projections_into(&sorted_batch, &mut projections);
                assert_eq!(
                    scatter(&projection_bits(&projections), &permutation),
                    expected_projection
                );
                let mut full_hits = vec![None; inputs.len() + 19];
                q.raycast_max_batch_into(&original_tuples, &mut full_hits);
                assert_eq!(
                    full_hits.iter().copied().map(hit_bits).collect::<Vec<_>>(),
                    expected_full
                );
                q.raycast_max_batch_into(&sorted_tuples, &mut full_hits);
                let bits: Vec<_> = full_hits.into_iter().map(hit_bits).collect();
                assert_eq!(scatter(&bits, &permutation), expected_full);
            });
        }
    }
}
