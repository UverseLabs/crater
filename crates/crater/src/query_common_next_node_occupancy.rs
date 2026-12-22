// Include as a child of query_four_stream_trial::tests, not production query.
// Counts are source-level node accesses, not cache misses or emitted loads.
use super::*;

#[path = "query_ray_coherence_occupancy.rs"]
mod coherent_packets;

#[derive(Debug)]
struct Census {
    rays: usize,
    jobs: usize,
    popped: usize,
    pruned_before_load: usize,
    // Root admission is separate from the subsequent root pop/load.
    root_admission_reads: usize,
    shared_root_admission_reads: usize,
    // Categories: root pop, non-root internal pop, non-root leaf pop.
    actual_pop_reads: [usize; 3],
    shared_pop_reads: [usize; 3],
    group_histograms: [[usize; 33]; 3],
    actual_child_bound_reads: usize,
    shared_child_bound_reads: usize,
    unchanged_child_slab_calls: usize,
}

impl Default for Census {
    fn default() -> Self {
        Self {
            rays: 0,
            jobs: 0,
            popped: 0,
            pruned_before_load: 0,
            root_admission_reads: 0,
            shared_root_admission_reads: 0,
            actual_pop_reads: [0; 3],
            shared_pop_reads: [0; 3],
            group_histograms: [[0; 33]; 3],
            actual_child_bound_reads: 0,
            shared_child_bound_reads: 0,
            unchanged_child_slab_calls: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NodeRead {
    node: u32,
    category: usize,
    children: bool,
}

fn capture<const K: usize, const CN: bool, const FN: bool>(
    q: &MeshQuery,
    input: PreparedBoundedRay,
) -> (Option<RayHit>, Vec<Event>) {
    let (hit, events) = frozen_reference::run::<K, CN, FN>(q, input);
    assert_eq!(hit_bits(hit), hit_bits(public_hit::<CN, FN>(q, input)));
    (hit, events)
}

fn capture_dispatch<const CN: bool, const FN: bool>(
    q: &MeshQuery,
    input: PreparedBoundedRay,
) -> (Option<RayHit>, Vec<Event>) {
    let required = q.bvh.max_depth as usize + 2;
    if required <= 12 {
        capture::<12, CN, FN>(q, input)
    } else if required <= 16 {
        capture::<16, CN, FN>(q, input)
    } else if required <= 32 {
        capture::<32, CN, FN>(q, input)
    } else {
        capture::<CLOSEST_POINT_STACK_CAPACITY, CN, FN>(q, input)
    }
}

fn needed_node_reads(q: &MeshQuery, events: &[Event], census: &mut Census) -> Vec<NodeRead> {
    let mut reads = Vec::new();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Dispatch { .. }))
            .count(),
        1
    );
    census.root_admission_reads += 1;
    for (index, event) in events.iter().enumerate() {
        let Event::Pop {
            node, near, limit, ..
        } = event
        else {
            continue;
        };
        census.popped += 1;
        let pruned = matches!(events.get(index + 1), Some(Event::Pruned));
        assert_eq!(pruned, f32::from_bits(*near) > f32::from_bits(*limit));
        if pruned {
            // Original pruning is before q.bvh.nodes[index] is read.
            census.pruned_before_load += 1;
            continue;
        }
        let leaf = q.bvh.nodes[*node as usize].is_leaf();
        let category = if *node == 0 {
            0
        } else if leaf {
            2
        } else {
            1
        };
        let subsequent = &events[index + 1..];
        let children = subsequent
            .iter()
            .take_while(|event| !matches!(event, Event::Pop { .. } | Event::Finish { .. }))
            .filter(|event| matches!(event, Event::Children { .. }))
            .count();
        assert_eq!(children, usize::from(!leaf));
        census.actual_pop_reads[category] += 1;
        census.actual_child_bound_reads += 2 * children;
        census.unchanged_child_slab_calls += 2 * children;
        reads.push(NodeRead {
            node: *node,
            category,
            children: !leaf,
        });
    }
    reads
}

fn simulate_next_node_groups(reads: &[Vec<NodeRead>], census: &mut Census) {
    assert!(reads.len() <= 32);
    let mut positions = vec![0_usize; reads.len()];
    let mut replayed = vec![Vec::new(); reads.len()];
    loop {
        // Fixed policy: largest current-head group; ties choose the earliest
        // original local ordinal. Inspect ONLY each ray's next required read.
        let mut selected: Option<(u32, usize)> = None;
        for (ordinal, sequence) in reads.iter().enumerate() {
            let Some(head) = sequence.get(positions[ordinal]) else {
                continue;
            };
            let count = reads
                .iter()
                .enumerate()
                .filter(|(other, sequence)| {
                    sequence
                        .get(positions[*other])
                        .is_some_and(|next| next.node == head.node)
                })
                .count();
            if selected.is_none_or(|(_, best_count)| count > best_count) {
                selected = Some((head.node, count));
            }
        }
        let Some((node, group_size)) = selected else {
            break;
        };
        assert!(group_size != 0);
        let mut descriptor = None;
        let mut advanced = 0;
        for (ordinal, sequence) in reads.iter().enumerate() {
            if let Some(head) = sequence.get(positions[ordinal]).copied()
                && head.node == node
            {
                if let Some(previous) = descriptor {
                    assert_eq!(head, previous);
                } else {
                    descriptor = Some(head);
                }
                replayed[ordinal].push(head);
                positions[ordinal] += 1;
                advanced += 1;
            }
        }
        assert_eq!(advanced, group_size);
        let descriptor = descriptor.unwrap();
        census.shared_pop_reads[descriptor.category] += 1;
        census.group_histograms[descriptor.category][group_size] += 1;
        // A shared internal-node expansion could fetch its SAME two children
        // once, but every ray still evaluates BOTH original slab predicates.
        if descriptor.children {
            census.shared_child_bound_reads += 2;
        }
    }
    for (actual, expected) in replayed.iter().zip(reads) {
        assert_eq!(actual, expected, "grouping changed a ray's node-read order");
    }
}

fn diagnostic_mode<const CN: bool, const FN: bool>(
    q: &MeshQuery,
    inputs: &[PreparedBoundedRay],
    chunk_size: usize,
) -> (Census, Vec<Option<HitBits>>) {
    let mut census = Census::default();
    let mut hits = Vec::with_capacity(inputs.len());
    for job in inputs.chunks(chunk_size) {
        census.jobs += 1;
        census.shared_root_admission_reads += 1;
        let mut reads = Vec::with_capacity(job.len());
        for &input in job {
            census.rays += 1;
            let (hit, events) = capture_dispatch::<CN, FN>(q, input);
            hits.push(hit_bits(hit));
            reads.push(needed_node_reads(q, &events, &mut census));
        }
        simulate_next_node_groups(&reads, &mut census);
    }
    assert_eq!(
        census.actual_pop_reads.iter().sum::<usize>() + census.pruned_before_load,
        census.popped
    );
    for category in 0..3 {
        assert_eq!(
            census.group_histograms[category].iter().sum::<usize>(),
            census.shared_pop_reads[category]
        );
        assert_eq!(
            census.group_histograms[category]
                .iter()
                .enumerate()
                .map(|(size, groups)| size * groups)
                .sum::<usize>(),
            census.actual_pop_reads[category]
        );
        assert!(census.shared_pop_reads[category] <= census.actual_pop_reads[category]);
    }
    assert_eq!(
        census.unchanged_child_slab_calls,
        census.actual_child_bound_reads
    );
    assert!(census.shared_child_bound_reads <= census.actual_child_bound_reads);
    (census, hits)
}

#[test]
#[ignore = "ROOT runs exact frozen Small common-next-node source-access census; no clocks"]
fn frozen_small_common_next_node_occupancy() {
    let mesh = crate::primitives::deformed_sphere(1.0, 32, 16).unwrap();
    assert_eq!(mesh.triangle_count(), 960);
    let inputs = read_frozen_rays("small");
    assert_eq!(inputs.len(), 4096);
    assert_eq!(SMALL_MESH_RAY_PROJECTION_CHUNK, 32);
    assert_eq!(SMALL_MESH_RAY_CHUNK, 16);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .unwrap();
    for strategy in [
        MeshQueryBuildStrategy::TraceOptimized,
        MeshQueryBuildStrategy::FastBuild,
    ] {
        let q = MeshQuery::new_with_strategy(&mesh, strategy);
        let (projection_census, expected_projection) =
            diagnostic_mode::<false, false>(&q, &inputs, SMALL_MESH_RAY_PROJECTION_CHUNK);
        let (full_census, expected_full) =
            diagnostic_mode::<false, true>(&q, &inputs, SMALL_MESH_RAY_CHUNK);
        let batch = PreparedRayBatch {
            rays: inputs.clone(),
        };
        let ordinary: Vec<_> = inputs
            .iter()
            .map(|input| (input.traversal.ray, input.max_distance))
            .collect();
        pool.install(|| {
            let mut projections = Vec::new();
            q.raycast_prepared_projections_into(&batch, &mut projections);
            assert_eq!(projection_bits(&projections), expected_projection);
            let mut full_hits = Vec::new();
            q.raycast_max_batch_into(&ordinary, &mut full_hits);
            assert_eq!(
                full_hits.into_iter().map(hit_bits).collect::<Vec<_>>(),
                expected_full
            );
        });
        println!(
            "builder={strategy:?} mode=prepared-projection chunk=32 workers=16 {projection_census:?}"
        );
        println!(
            "builder={strategy:?} mode=full-hit-deferred-normal chunk=16 workers=16 {full_census:?}"
        );
    }
}

#[test]
fn scheduler_groups_only_current_heads_and_preserves_empty_and_divergent_sequences() {
    let leaf = |node| NodeRead {
        node,
        category: 2,
        children: false,
    };
    let sequences = vec![
        vec![leaf(1), leaf(2), leaf(3)],
        vec![leaf(1), leaf(3), leaf(2)],
        vec![leaf(1), leaf(2)],
        vec![],
    ];
    let mut census = Census::default();
    simulate_next_node_groups(&sequences, &mut census);
    assert_eq!(census.shared_pop_reads, [0, 0, 4]);
    assert_eq!(census.group_histograms[2][1], 1);
    assert_eq!(census.group_histograms[2][2], 2);
    assert_eq!(census.group_histograms[2][3], 1);
    assert_eq!(census.shared_child_bound_reads, 0);
    let mut empty = Census::default();
    simulate_next_node_groups(&[], &mut empty);
    assert_eq!(empty.shared_pop_reads, [0; 3]);
}

#[test]
fn scheduler_counts_shared_child_fetches_not_removed_per_ray_slab_work() {
    let root = NodeRead {
        node: 0,
        category: 0,
        children: true,
    };
    let internal = NodeRead {
        node: 1,
        category: 1,
        children: true,
    };
    let leaf = |node| NodeRead {
        node,
        category: 2,
        children: false,
    };
    let sequences = vec![
        vec![root, internal, leaf(3)],
        vec![root, leaf(2)],
        vec![root, internal, leaf(4)],
    ];
    let mut census = Census {
        unchanged_child_slab_calls: 10,
        actual_child_bound_reads: 10,
        ..Census::default()
    };
    simulate_next_node_groups(&sequences, &mut census);
    assert_eq!(census.shared_pop_reads, [1, 1, 3]);
    assert_eq!(census.shared_child_bound_reads, 4);
    assert_eq!(census.actual_child_bound_reads, 10);
    assert_eq!(census.unchanged_child_slab_calls, 10);
    assert_eq!(census.group_histograms[0][3], 1);
    assert_eq!(census.group_histograms[1][2], 1);
}
