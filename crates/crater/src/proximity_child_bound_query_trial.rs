//! Test-only complete-query child of proximity. Exact current glue copied at
//! HEAD215f3f57; only expansion helper + explicit observer propagation differ.
use super::*;
use super::child_bound_query_reference::node_pair_lower;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub(super) fn minimum_instance_distance_mode<
    const ALLOW_PARALLEL: bool,
    const HANDOFF_TESTS: usize,
>(
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    options: ProximityOptions,
    observer: Option<&Trace>,
) -> ProximityResult<MeshProximity> {
    // Remove a canonical component-wise common origin before materializing
    // either operand. This is symmetric under operand swap and retains small
    // features after huge shared translations without choosing one operand's
    // scale as the numeric frame.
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
    let mut best = triangle_pair_distance(first_a, first_b, common_from_a, common_from_b, false);
    let mut triangle_pair_tests = 1_usize;
    let mut node_pair_tests = 0_usize;

    match options.broad_phase {
        ProximityBroadPhase::CompletePairs => {
            for triangle_a in a.prepared.triangles.iter().copied() {
                for triangle_b in b.prepared.triangles.iter().copied() {
                    if triangle_a.index == first_a.index && triangle_b.index == first_b.index {
                        continue;
                    }
                    triangle_pair_tests = triangle_pair_tests.saturating_add(1);
                    let candidate = triangle_pair_distance(
                        triangle_a,
                        triangle_b,
                        common_from_a,
                        common_from_b,
                        false,
                    );
                    if candidate.precedes(best) {
                        best = candidate;
                    }
                }
            }
        }
        ProximityBroadPhase::Bvh => {
            // A balanced binary tree over the complete u32 triangle domain is
            // at most 30 levels deep; four-way DFS needs fewer than 3*depth+1
            // pending node pairs. Reserve that bound fallibly up front.
            let mut stack = try_vec_with_capacity(128, "proximity traversal stack")?;
            let root_a = a.prepared.root;
            let root_b = b.prepared.root;
            stack.push(NodePair {
                a: root_a,
                b: root_b,
                lower: node_pair_lower(root_a, root_b, a, b, common_from_a, common_from_b),
            });
            let work = traverse_proximity_pairs::<ALLOW_PARALLEL, HANDOFF_TESTS>(
                ProximityTraversalContext {
                    a,
                    b,
                    common_from_a,
                    common_from_b,
                    first_pair: (first_a.index, first_b.index),
                },
                &mut stack,
                ProximityTraversalWork::new(best, 1),
                observer,
            )?;
            best = work.best;
            triangle_pair_tests = work.triangle_pair_tests;
            node_pair_tests = work.node_pair_tests;
        }
    }

    if !best.squared_distance.is_finite() {
        return Err(ProximityError::NonFiniteComputation);
    }
    let source_a = triangle_by_source_index(a.prepared, best.triangle_a);
    let source_b = triangle_by_source_index(b.prepared, best.triangle_b);
    let local_a_source = barycentric_position(source_a.vertices, best.barycentric_a);
    let local_b_source = barycentric_position(source_b.vertices, best.barycentric_b);
    let world_a = a.transform.transform_point(local_a_source);
    let world_b = b.transform.transform_point(local_b_source);
    if !world_a.is_finite() || !world_b.is_finite() {
        return Err(ProximityError::TransformedGeometryNotFinite);
    }
    // Compute metric separation in the translation-free common frame. Subtracting the
    // two world witnesses can catastrophically erase microscopic separation
    // after a huge common translation, even in f64.
    let distance = best.squared_distance.sqrt();
    let squared_distance = distance * distance;
    if !distance.is_finite() || !squared_distance.is_finite() {
        return Err(ProximityError::NonFiniteComputation);
    }
    let relation = if distance <= options.contact_tolerance() {
        UnsignedSurfaceRelation::ContactOrOverlap
    } else {
        UnsignedSurfaceRelation::Separated
    };
    Ok(MeshProximity {
        distance,
        squared_distance,
        witness_a: SurfaceWitness {
            triangle: best.triangle_a,
            position: world_a.to_array(),
            barycentric: normalize_barycentric(best.barycentric_a),
        },
        witness_b: SurfaceWitness {
            triangle: best.triangle_b,
            position: world_b.to_array(),
            barycentric: normalize_barycentric(best.barycentric_b),
        },
        relation,
        node_pair_tests,
        triangle_pair_tests,
        broad_phase: options.broad_phase,
    })
}

fn traverse_proximity_pairs<const ALLOW_PARALLEL: bool, const HANDOFF_TESTS: usize>(
    context: ProximityTraversalContext<'_, '_>,
    stack: &mut Vec<NodePair>,
    mut work: ProximityTraversalWork,
    observer: Option<&Trace>,
) -> ProximityResult<ProximityTraversalWork> {
    let ProximityTraversalContext {
        a,
        b,
        common_from_a,
        common_from_b,
        first_pair,
    } = context;
    let mut best = work.best;
    let mut triangle_pair_tests = work.triangle_pair_tests;
    let mut node_pair_tests = work.node_pair_tests;
    while let Some(NodePair {
        a: node_a_index,
        b: node_b_index,
        lower,
    }) = stack.pop()
    {
        node_pair_tests = node_pair_tests.saturating_add(1);
        if lower > squared_distance_upper(best.local_a, best.local_b) {
            continue;
        }
        let node_a = a.prepared.nodes[node_a_index as usize];
        let node_b = b.prepared.nodes[node_b_index as usize];
        match (node_a.is_leaf(), node_b.is_leaf()) {
            (true, true) => {
                let start_a = node_a.start as usize;
                let end_a = start_a + node_a.count as usize;
                let start_b = node_b.start as usize;
                let end_b = start_b + node_b.count as usize;
                let mut best_upper = squared_distance_upper(best.local_a, best.local_b);
                // Every B triangle participates in up to eight A
                // comparisons in this leaf pair. Materialize its
                // common-frame bounds and vertices only once.
                let transformed_b: SmallVec<[(Bounds64, [DVec3; 3]); LEAF_TRIANGLES]> =
                    b.prepared.triangles[start_b..end_b]
                        .iter()
                        .map(|triangle| {
                            (
                                common_from_b.transform_bounds(triangle.bounds),
                                triangle.transformed(common_from_b),
                            )
                        })
                        .collect();
                for triangle_a in a.prepared.triangles[start_a..end_a].iter().copied() {
                    let triangle_bounds_a = common_from_a.transform_bounds(triangle_a.bounds);
                    let vertices_a = triangle_a.transformed(common_from_a);
                    for (triangle_b, (triangle_bounds_b, vertices_b)) in b.prepared.triangles
                        [start_b..end_b]
                        .iter()
                        .copied()
                        .zip(transformed_b.iter().copied())
                    {
                        if triangle_a.index == first_pair.0 && triangle_b.index == first_pair.1 {
                            continue;
                        }
                        let pair_lower =
                            triangle_bounds_a.squared_distance_lower(triangle_bounds_b);
                        if pair_lower > best_upper {
                            continue;
                        }
                        triangle_pair_tests = triangle_pair_tests.saturating_add(1);
                        // A strictly positive conservative AABB gap
                        // proves the two triangles cannot intersect.
                        let candidate = triangle_pair_distance_transformed(
                            triangle_a,
                            triangle_b,
                            vertices_a,
                            vertices_b,
                            pair_lower > 0.0,
                        );
                        if candidate.precedes(best) {
                            best = candidate;
                            best_upper = squared_distance_upper(best.local_a, best.local_b);
                        }
                    }
                }
            }
            (true, false) => push_node_pairs_near_first(
                stack,
                [(node_a_index, node_b.left), (node_a_index, node_b.right)],
                a,
                b,
                common_from_a,
                common_from_b,
                observer,
            ),
            (false, true) => push_node_pairs_near_first(
                stack,
                [(node_a.left, node_b_index), (node_a.right, node_b_index)],
                a,
                b,
                common_from_a,
                common_from_b,
                observer,
            ),
            (false, false) => {
                let pairs = [
                    (node_a.left, node_b.left),
                    (node_a.left, node_b.right),
                    (node_a.right, node_b.left),
                    (node_a.right, node_b.right),
                ];
                push_node_pairs_near_first(
                    stack,
                    pairs,
                    a,
                    b,
                    common_from_a,
                    common_from_b,
                    observer,
                );
            }
        }

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if ALLOW_PARALLEL && triangle_pair_tests >= HANDOFF_TESTS && stack.len() > 1 {
            // Handoff only between complete nodes (never inside a leaf): the
            // frontier partitions disjoint, still-unvisited pair regions.
            // Fixed seeds and task partitions make both witnesses and actual
            // work counters independent of thread count and scheduling.
            #[cfg(test)]
            let original_frontier_length = stack.len();
            balance_proximity_frontier(context, stack, best, &mut node_pair_tests, observer);
            if stack.len() < 2 {
                continue;
            }
            // A deep pre-existing frontier can already exceed the split
            // budget. Assign its disjoint regions to at most sixteen tasks
            // by deterministic largest-first, least-loaded partitioning.
            let task_count = stack.len().min(PARALLEL_PROXIMITY_FRONTIER_LIMIT);
            let potential = |pair: &NodePair| {
                u64::from(a.prepared.nodes[pair.a as usize].count)
                    * u64::from(b.prepared.nodes[pair.b as usize].count)
            };
            stack.sort_unstable_by(|left, right| {
                potential(right)
                    .cmp(&potential(left))
                    .then_with(|| left.a.cmp(&right.a))
                    .then_with(|| left.b.cmp(&right.b))
            });
            let mut assignments = [0_usize; 128];
            let mut loads = [0_u64; PARALLEL_PROXIMITY_FRONTIER_LIMIT];
            for (index, pair) in stack.iter().enumerate() {
                let task = (0..task_count)
                    .min_by_key(|&task| (loads[task], task))
                    .unwrap();
                assignments[index] = task;
                loads[task] = loads[task].saturating_add(potential(pair));
            }
            #[cfg(test)]
            {
                work.handoff = Some((triangle_pair_tests, original_frontier_length));
                work.handoff_tasks = task_count;
            }
            let mut results = try_vec_with_capacity(task_count, "proximity frontier results")?;
            results.resize_with(task_count, || None);
            results
                .par_iter_mut()
                .enumerate()
                .for_each(|(task, result)| {
                    *result = Some((|| {
                        let region_count = assignments[..stack.len()]
                            .iter()
                            .filter(|&&assigned| assigned == task)
                            .count();
                        // The assigned roots plus fewer than 128 pending DFS
                        // descendants fit without any infallible vector growth.
                        let mut local_stack =
                            try_vec_with_capacity(128 + region_count, "proximity task stack")?;
                        local_stack.extend(stack.iter().copied().enumerate().filter_map(
                            |(index, pair)| (assignments[index] == task).then_some(pair),
                        ));
                        local_stack.sort_unstable_by(|left, right| {
                            right
                                .lower
                                .total_cmp(&left.lower)
                                .then_with(|| right.a.cmp(&left.a))
                                .then_with(|| right.b.cmp(&left.b))
                        });
                        let worker_observer = observer.map(|trace| trace.worker(task));
                        traverse_proximity_pairs::<false, HANDOFF_TESTS>(
                            context,
                            &mut local_stack,
                            ProximityTraversalWork::new(best, 0),
                            worker_observer.as_ref(),
                        )
                    })());
                });
            for result in results {
                let result = result.expect("every frontier result slot is initialized")?;
                if result.best.precedes(best) {
                    best = result.best;
                }
                triangle_pair_tests =
                    triangle_pair_tests.saturating_add(result.triangle_pair_tests);
                node_pair_tests = node_pair_tests.saturating_add(result.node_pair_tests);
            }
            stack.clear();
            break;
        }
    }
    work.best = best;
    work.triangle_pair_tests = triangle_pair_tests;
    work.node_pair_tests = node_pair_tests;
    Ok(work)
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn balance_proximity_frontier(
    context: ProximityTraversalContext<'_, '_>,
    stack: &mut Vec<NodePair>,
    best: PairCandidate,
    node_pair_tests: &mut usize,
    observer: Option<&Trace>,
) {
    let ProximityTraversalContext {
        a,
        b,
        common_from_a,
        common_from_b,
        ..
    } = context;
    let upper = squared_distance_upper(best.local_a, best.local_b);
    loop {
        // Count each eliminated or expanded parent once, just as a traversal
        // pop would. No candidate can improve across this strict bound.
        stack.retain(|pair| {
            if pair.lower > upper {
                *node_pair_tests = node_pair_tests.saturating_add(1);
                false
            } else {
                true
            }
        });
        if stack.len() >= PARALLEL_PROXIMITY_FRONTIER_LIMIT {
            break;
        }
        let largest = stack
            .iter()
            .enumerate()
            .filter_map(|(index, pair)| {
                let node_a = a.prepared.nodes[pair.a as usize];
                let node_b = b.prepared.nodes[pair.b as usize];
                if node_a.is_leaf() && node_b.is_leaf() {
                    None
                } else {
                    Some((
                        u64::from(node_a.count) * u64::from(node_b.count),
                        std::cmp::Reverse(index),
                    ))
                }
            })
            .max();
        let Some((_, std::cmp::Reverse(index))) = largest else {
            break;
        };
        let pair = stack.remove(index);
        *node_pair_tests = node_pair_tests.saturating_add(1);
        let node_a = a.prepared.nodes[pair.a as usize];
        let node_b = b.prepared.nodes[pair.b as usize];
        // Splitting one operand adds exactly one region and never exceeds the
        // fixed task budget. Counts are geometry-derived, not pool-dependent.
        let children = if node_b.is_leaf() || (!node_a.is_leaf() && node_a.count >= node_b.count) {
            [(node_a.left, pair.b), (node_a.right, pair.b)]
        } else {
            [(pair.a, node_b.left), (pair.a, node_b.right)]
        };
        push_node_pairs_near_first(
            stack,
            children,
            a,
            b,
            common_from_a,
            common_from_b,
            observer,
        );
    }
}

type PairBits = (u32, u32, u64);
type BoundsBits = ([u64; 3], [u64; 3]);
type OperandBits = (BoundsBits, BoundsBits);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Event {
    pub(super) ordinal: usize,
    pub(super) source: Vec<(u32, u32)>,
    pub(super) operands: Vec<OperandBits>,
    pub(super) lower: Vec<u64>,
    pub(super) sorted: Vec<PairBits>,
    pub(super) prefix: Vec<PairBits>,
    pub(super) reused: bool,
    pub(super) original_source_evaluations: usize,
    pub(super) candidate_source_evaluations: usize,
}

#[derive(Clone, Default)]
pub(super) struct Trace {
    data: Arc<Mutex<BTreeMap<usize, Vec<Event>>>>,
    stream: usize,
}
impl Trace {
    pub(super) fn snapshot(&self) -> BTreeMap<usize, Vec<Event>> {
        self.data.lock().unwrap().clone()
    }
    fn worker(&self, task: usize) -> Self {
        assert_eq!(self.stream, 0, "only original root may hand off");
        Self {
            data: Arc::clone(&self.data),
            stream: task + 1,
        }
    }
    fn record(&self, mut event: Event) {
        let mut data = self.data.lock().unwrap();
        let events = data.entry(self.stream).or_default();
        event.ordinal = events.len();
        events.push(event);
    }
}
fn bounds_bits(bounds: Bounds64) -> BoundsBits {
    (
        bounds.minimum.to_array().map(f64::to_bits),
        bounds.maximum.to_array().map(f64::to_bits),
    )
}
fn pairs_bits(pairs: &[NodePair]) -> Vec<PairBits> {
    pairs
        .iter()
        .map(|p| (p.a, p.b, p.lower.to_bits()))
        .collect()
}

fn push_node_pairs_near_first<const N: usize>(
    stack: &mut Vec<NodePair>,
    source: [(u32, u32); N],
    a: ProximityInstance<'_>,
    b: ProximityInstance<'_>,
    from_a: Affine64,
    from_b: Affine64,
    observer: Option<&Trace>,
) {
    // Observer off constructs neither Vec snapshot nor shadow result.
    let prefix = observer.map(|_| stack.clone());
    let candidate = child_bound_trial::expansion(source, a, b, from_a, from_b);
    stack.extend(candidate.sorted);
    if let (Some(observer), Some(prefix)) = (observer, prefix) {
        let frozen = child_bound_trial::reference::expansion(source, a, b, from_a, from_b);
        for (actual, expected) in candidate.operands.iter().zip(&frozen.operands) {
            assert_eq!(bounds_bits(actual.0), bounds_bits(expected.0));
            assert_eq!(bounds_bits(actual.1), bounds_bits(expected.1));
            assert_eq!(
                actual.0.squared_distance_lower(actual.1).to_bits(),
                child_bound_trial::reference::squared_distance_lower(expected.0, expected.1)
                    .to_bits()
            );
        }
        let prefix_bits = pairs_bits(&prefix);
        // Actual original helper runs on the SAME existing stack prefix.
        // Some legitimate calls have empty prefix; never invent a nonempty one.
        let mut original_stack = prefix;
        super::child_bound_query_reference::push_node_pairs_near_first(
            &mut original_stack, source, a, b, from_a, from_b,
        );
        assert_eq!(pairs_bits(&stack[..prefix_bits.len()]), prefix_bits);
        assert_eq!(pairs_bits(stack), pairs_bits(&original_stack));
        assert_eq!(
            pairs_bits(&stack[prefix_bits.len()..]),
            pairs_bits(&frozen.sorted)
        );
        observer.record(Event {
            ordinal: 0,
            source: source.to_vec(),
            operands: candidate
                .operands
                .iter()
                .map(|&(a, b)| (bounds_bits(a), bounds_bits(b)))
                .collect(),
            lower: candidate
                .operands
                .iter()
                .map(|&(a, b)| a.squared_distance_lower(b).to_bits())
                .collect(),
            sorted: pairs_bits(&candidate.sorted),
            prefix: prefix_bits,
            reused: candidate.reused,
            original_source_evaluations: N * 2,
            candidate_source_evaluations: candidate.calls_a + candidate.calls_b,
        });
    }
}
