//! Test-only, untimed queue census. Never compiled into production library builds.
use super::*;
use std::cell::RefCell;

#[derive(Debug, Default)]
pub(super) struct Census {
    pub initial_pushes: usize,
    pub refresh_pushes: usize,
    pub comparisons: usize,
    pub scoring_calls: usize,
    pub capacity_changes: usize,
    pub peak_records: usize,
    pub peak_capacity: usize,
    pub snapshots: usize,
    pub peak_current_records: usize,
    pub peak_stale_records: usize,
    pub peak_duplicate_current_records: usize,
    pub conflicting_current_payloads: usize,
    pub final_records: usize,
    pub final_current_records: usize,
    pub final_stale_records: usize,
    pub popped_current_records: usize,
    pub popped_stale_records: usize,
    refresh: bool,
}

thread_local! {
    static OBSERVER: RefCell<Option<Census>> = const { RefCell::new(None) };
}

pub(super) fn start() {
    OBSERVER.with(|observer| {
        assert!(observer.borrow().is_none());
        *observer.borrow_mut() = Some(Census::default());
    });
}

pub(super) fn finish() -> Census {
    OBSERVER.with(|observer| observer.borrow_mut().take().unwrap())
}

pub(super) fn comparison() {
    OBSERVER.with(|observer| {
        if let Some(census) = observer.borrow_mut().as_mut() {
            census.comparisons += 1;
        }
    });
}

pub(super) fn scoring() {
    OBSERVER.with(|observer| {
        if let Some(census) = observer.borrow_mut().as_mut() {
            census.scoring_calls += 1;
        }
    });
}

// Observe the existing liveness result, never evaluate it again or inspect the
// remaining heap. Terminal stale residency is not the stale-pop rate.
pub(super) fn popped(current: bool) {
    OBSERVER.with(|observer| {
        if let Some(census) = observer.borrow_mut().as_mut() {
            if current {
                census.popped_current_records += 1;
            } else {
                census.popped_stale_records += 1;
            }
        }
    });
}

pub(super) fn push(heap: &CandidateQueue, previous_capacity: usize) {
    OBSERVER.with(|observer| {
        if let Some(census) = observer.borrow_mut().as_mut() {
            if census.refresh {
                census.refresh_pushes += 1;
            } else {
                census.initial_pushes += 1;
            }
            census.capacity_changes += usize::from(heap.capacity() != previous_capacity);
            census.peak_records = census.peak_records.max(heap.len());
            census.peak_capacity = census.peak_capacity.max(heap.capacity());
        }
    });
}

pub(super) fn snapshot(heap: &CandidateQueue, vertices: &[VertexState]) {
    OBSERVER.with(|observer| {
        let mut observer = observer.borrow_mut();
        let Some(census) = observer.as_mut() else {
            return;
        };
        let mut records = HashMap::new();
        let mut current = 0;
        for candidate in heap.iter() {
            if !candidate.is_current(vertices) {
                continue;
            }
            current += 1;
            let key = (
                candidate.low,
                candidate.high,
                candidate.low_version,
                candidate.high_version,
            );
            let payload = (
                candidate.cost.to_bits(),
                candidate.edge_length_squared.to_bits(),
            );
            if records
                .insert(key, payload)
                .is_some_and(|previous| previous != payload)
            {
                census.conflicting_current_payloads += 1;
            }
        }
        census.snapshots += 1;
        census.peak_current_records = census.peak_current_records.max(current);
        census.peak_stale_records = census.peak_stale_records.max(heap.len() - current);
        census.peak_duplicate_current_records = census
            .peak_duplicate_current_records
            .max(current - records.len());
        census.final_records = heap.len();
        census.final_current_records = current;
        census.final_stale_records = heap.len() - current;
        census.refresh = true;
    });
}

#[test]
fn census_tracks_duplicates_versions_and_capacity_without_changing_heap_order() {
    let source = crate::primitives::cube(2.0).unwrap();
    let mut vertices = make_vertices(&source);
    let candidate = Candidate {
        low: 0,
        high: 1,
        low_version: 0,
        high_version: 0,
        cost: 1.0,
        edge_length_squared: 4.0,
    };
    let mut heap = CandidateQueue::new();
    start();
    for _ in 0..2 {
        let previous_capacity = heap.capacity();
        heap.push(candidate.clone());
        push(&heap, previous_capacity);
    }
    snapshot(&heap, &vertices);
    vertices[0].version += 1;
    snapshot(&heap, &vertices);
    let current = Candidate {
        low_version: 1,
        cost: 0.5,
        ..candidate.clone()
    };
    let previous_capacity = heap.capacity();
    heap.push(current.clone());
    push(&heap, previous_capacity);
    snapshot(&heap, &vertices);
    let census = finish();
    assert_eq!(census.initial_pushes, 2);
    assert_eq!(census.refresh_pushes, 1);
    assert_eq!(census.capacity_changes, 1);
    assert_eq!(census.peak_records, 3);
    assert_eq!(census.peak_current_records, 2);
    assert_eq!(census.peak_stale_records, 2);
    assert_eq!(census.peak_duplicate_current_records, 1);
    assert_eq!(census.conflicting_current_payloads, 0);
    assert_eq!(census.final_current_records, 1);
    assert!(census.comparisons > 0);
    assert_eq!(heap.pop(), Some(current));
    assert_eq!(heap.pop(), Some(candidate.clone()));
    assert_eq!(heap.pop(), Some(candidate));
    // Observer removal is real: subsequent independent scopes start empty.
    start();
    assert_eq!(finish().snapshots, 0);
}

#[test]
fn census_pop_counts_do_not_confuse_resident_entries_or_leak_scopes() {
    popped(false);
    start();
    popped(true);
    popped(false);
    popped(false);
    let census = finish();
    assert_eq!(census.popped_current_records, 1);
    assert_eq!(census.popped_stale_records, 2);
    assert_eq!(census.final_stale_records, 0);
    start();
    let empty = finish();
    assert_eq!(empty.popped_current_records + empty.popped_stale_records, 0);
}
