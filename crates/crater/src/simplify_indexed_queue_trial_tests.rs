//! Source-only primitive tests; full original-query replay/wiring is deferred.
use super::*;
use std::collections::BinaryHeap;

fn vertex_states(count: usize) -> Vec<VertexState> {
    (0..count)
        .map(|index| VertexState {
            active: true,
            position: DVec3::ZERO,
            quadric: Quadric::default(),
            version: 0,
            provenance_node: index,
        })
        .collect()
}
fn candidate(low: u32, high: u32, cost: f64, length: f64, vertices: &[VertexState]) -> Candidate {
    Candidate {
        low,
        high,
        low_version: vertices[low as usize].version,
        high_version: vertices[high as usize].version,
        cost,
        edge_length_squared: length,
    }
}
type CandidateBits = (u32, u32, u32, u32, u64, u64);
fn bits(candidate: &Candidate) -> CandidateBits {
    (
        candidate.low,
        candidate.high,
        candidate.low_version,
        candidate.high_version,
        candidate.cost.to_bits(),
        candidate.edge_length_squared.to_bits(),
    )
}
fn drain_original(mut original: BinaryHeap<Candidate>) -> Vec<CandidateBits> {
    let mut result = Vec::new();
    while let Some(candidate) = original.pop() {
        result.push(bits(&candidate));
    }
    result
}
fn check(queue: &IndexedQueue, original: &BinaryHeap<Candidate>, vertices: &[VertexState]) {
    queue.verify();
    let valid: BinaryHeap<_> = original
        .iter()
        .filter(|c| c.is_current(vertices))
        .cloned()
        .collect();
    let current: BinaryHeap<_> = queue.snapshot().into_iter().collect();
    assert_eq!(drain_original(current), drain_original(valid));
    assert!(queue.snapshot().iter().all(|c| c.is_current(vertices)));
}

#[test]
fn exact_priority_keys_pop_and_residency_under_high_valence_growth() {
    for count in [2, 3, 17, 257, 4097] {
        let vertices = vertex_states(count);
        let mut queue = IndexedQueue::new(count);
        let mut original = BinaryHeap::new();
        let costs = [-0.0, 0.0, f64::from_bits(1), 0.125, 1.0, f64::MAX];
        for high in (1..count as u32).rev() {
            let item = candidate(
                0,
                high,
                costs[high as usize % costs.len()],
                costs[(high as usize / costs.len()) % costs.len()],
                &vertices,
            );
            assert!(queue.insert_or_replace(item.clone()).is_none());
            original.push(item);
        }
        check(&queue, &original, &vertices);
        while let Some(expected) = original.pop() {
            assert_eq!(bits(queue.peek().unwrap()), bits(&expected));
            assert_eq!(bits(&queue.pop().unwrap()), bits(&expected));
            queue.verify();
        }
        assert_eq!(queue.len(), 0);
        assert!(queue.pop().is_none());
        assert!(queue.peek().is_none());
        // Free slot reuse must repair all three indexes after complete drainage.
        let item = candidate(0, 1, 0.0, 0.0, &vertices);
        queue.insert_or_replace(item.clone());
        queue.verify();
        assert_eq!(bits(&queue.remove_edge((0, 1)).unwrap()), bits(&item));
        queue.verify();
        assert!(queue.remove_edge((0, 1)).is_none());
    }
}

#[test]
fn version_and_active_invalidation_match_filtered_original_history() {
    let mut vertices = vertex_states(73);
    let mut queue = IndexedQueue::new(vertices.len());
    let mut original = BinaryHeap::new();
    for low in 0..72 {
        for high in low + 1..73 {
            if low == 0 || high == low + 1 || (low + high) % 11 == 0 {
                let item = candidate(
                    low,
                    high,
                    f64::from((low + high) % 9),
                    f64::from(high - low),
                    &vertices,
                );
                queue.insert_or_replace(item.clone());
                original.push(item);
            }
        }
    }
    check(&queue, &original, &vertices);
    for step in 0..24 {
        let changed = [step, (step + 7) % 73, step];
        vertices[step as usize].version += 1;
        vertices[((step + 7) % 73) as usize].version += 1;
        if step % 5 == 0 {
            vertices[step as usize].active = false;
        }
        let expected = original.iter().filter(|c| !c.is_current(&vertices)).count();
        // Original historical stale entries remain intentionally; compare
        // queue removals with prior CURRENT population rather than total history.
        let previously_queued = queue
            .snapshot()
            .iter()
            .filter(|c| !c.is_current(&vertices))
            .count();
        assert!(previously_queued <= expected);
        assert_eq!(
            queue.invalidate_changed(&changed, &vertices),
            previously_queued
        );
        assert_eq!(queue.invalidate_changed(&changed, &vertices), 0);
        check(&queue, &original, &vertices);
        // Repush ONLY edges touching changed versions; old history becomes stale.
        for low in 0..72 {
            let high = low + 1;
            if vertices[low as usize].active
                && vertices[high as usize].active
                && (changed.contains(&low) || changed.contains(&high))
            {
                let item = candidate(
                    low,
                    high,
                    f64::from((low + step) % 7),
                    f64::from(high),
                    &vertices,
                );
                assert!(queue.insert_or_replace(item.clone()).is_none());
                original.push(item);
            }
        }
        check(&queue, &original, &vertices);
        // Actual pop/remove comparison uses original current filter, never candidate.
        while original.peek().is_some_and(|c| !c.is_current(&vertices)) {
            original.pop();
        }
        if let Some(expected) = original.pop() {
            assert_eq!(bits(&queue.pop().unwrap()), bits(&expected));
        }
        check(&queue, &original, &vertices);
    }
}

#[test]
fn arbitrary_rekey_both_directions_and_interior_removal_match_independent_map() {
    // Primitive replacement semantics, NOT a claim same-version score changes
    // occur in actual simplification. Independent map defines latest per-edge.
    let vertices = vertex_states(19);
    let mut queue = IndexedQueue::new(19);
    let mut latest = std::collections::BTreeMap::<Edge, Candidate>::new();
    for step in 0..2000_u32 {
        let low = step % 17;
        let high = low + 1 + (step / 17) % (18 - low);
        let key = (low, high);
        if step % 7 == 0 {
            let expected = latest.remove(&key);
            let actual = queue.remove_edge(key);
            assert_eq!(actual.as_ref().map(bits), expected.as_ref().map(bits));
        } else {
            let mut item = candidate(
                low,
                high,
                f64::from((step * 37) % 31),
                f64::from(step % 5),
                &vertices,
            );
            item.low_version = step % 3;
            item.high_version = step % 11;
            let expected = latest.insert(key, item.clone());
            let actual = queue.insert_or_replace(item);
            assert_eq!(actual.as_ref().map(bits), expected.as_ref().map(bits));
        }
        queue.verify();
        let reference: BinaryHeap<_> = latest.values().cloned().collect();
        let actual: BinaryHeap<_> = queue.snapshot().into_iter().collect();
        assert_eq!(drain_original(actual), drain_original(reference));
    }
}
