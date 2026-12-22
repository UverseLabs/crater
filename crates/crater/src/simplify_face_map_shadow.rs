//! Private untimed shadow proof; source parent 7409011d8069b0570984284b25a3d1603159cb19.
//! Hooks allocate/reconstruct only inside an opted-in thread-local capture.
use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

#[derive(Debug, Default)]
pub(super) struct Census {
    pub map_constructions: usize,
    pub construction_entries: usize,
    pub construction_keys: usize,
    pub admitted_closed: bool,
    pub snapshots: usize,
    pub accepted_snapshots: usize,
    pub queries: usize,
    pub matching_queries: usize,
    pub matching_faces: usize,
    pub erase_calls: usize,
    pub insertion_calls: usize,
    pub peak_valence: usize,
    pub peak_live_keys: usize,
}

thread_local! {
    static OBSERVER: RefCell<Option<Census>> = const { RefCell::new(None) };
}

struct Guard {
    finished: bool,
    _thread_affinity: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Guard {
    fn start() -> Self {
        OBSERVER.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none(), "nested face-map capture");
            *slot = Some(Census::default());
        });
        Self {
            finished: false,
            _thread_affinity: std::marker::PhantomData,
        }
    }
    fn finish(mut self) -> Census {
        let census = OBSERVER.with(|slot| slot.borrow_mut().take().unwrap());
        self.finished = true;
        census
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        if !self.finished {
            OBSERVER.with(|slot| {
                slot.borrow_mut().take();
            });
        }
    }
}

pub(super) fn capture<T>(operation: impl FnOnce() -> T) -> (T, Census) {
    let guard = Guard::start();
    let result = operation();
    (result, guard.finish())
}

fn independent_key(mut indices: [u32; 3]) -> [u32; 3] {
    // Deliberately independent of production face_key/distinct_indices.
    if indices[0] > indices[1] {
        indices.swap(0, 1);
    }
    if indices[1] > indices[2] {
        indices.swap(1, 2);
    }
    if indices[0] > indices[1] {
        indices.swap(0, 1);
    }
    indices
}

fn verify_membership(
    triangles: &[TriangleState],
    incidence: &[Vec<usize>],
    map: &HashMap<[u32; 3], FaceUses>,
    census: &mut Census,
) {
    let mut expected_incidence = vec![Vec::new(); incidence.len()];
    let mut expected_faces = BTreeMap::<[u32; 3], Vec<usize>>::new();
    for (storage_id, triangle) in triangles.iter().enumerate() {
        // Storage/source identity is immutable throughout this original loop.
        assert_eq!(u64::from(triangle.source), storage_id as u64);
        if !triangle.active {
            continue;
        }
        let key = independent_key(triangle.indices);
        expected_faces.entry(key).or_default().push(storage_id);
        for axis in 0..3 {
            if axis == 0 || key[axis] != key[axis - 1] {
                expected_incidence[key[axis] as usize].push(storage_id);
            }
        }
    }
    assert_eq!(
        incidence,
        expected_incidence.as_slice(),
        "active incidence mismatch"
    );
    assert_eq!(
        map.len(),
        expected_faces.len(),
        "stale/missing live-map key"
    );
    for (key, row) in &expected_faces {
        assert_eq!(
            map.get(key).map(|actual| actual.as_slice()),
            Some(row.as_slice()),
            "live face row differs from independent active reconstruction"
        );
    }
    census.peak_valence = census
        .peak_valence
        .max(incidence.iter().map(Vec::len).max().unwrap_or(0));
    census.peak_live_keys = census.peak_live_keys.max(map.len());
}

pub(super) fn constructed(
    triangles: &[TriangleState],
    incidence: &[Vec<usize>],
    map: &HashMap<[u32; 3], FaceUses>,
    admitted_closed: bool,
) {
    OBSERVER.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(census) = slot.as_mut() else {
            return;
        };
        assert_eq!(
            census.map_constructions, 0,
            "capture must contain one simplification"
        );
        census.map_constructions += 1;
        census.construction_entries = triangles.len();
        census.construction_keys = map.len();
        census.admitted_closed = admitted_closed;
        verify_membership(triangles, incidence, map, census);
        census.snapshots += 1;
    });
}

pub(super) fn accepted(
    triangles: &[TriangleState],
    incidence: &[Vec<usize>],
    map: &HashMap<[u32; 3], FaceUses>,
) {
    OBSERVER.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(census) = slot.as_mut() else {
            return;
        };
        verify_membership(triangles, incidence, map, census);
        census.snapshots += 1;
        census.accepted_snapshots += 1;
    });
}

pub(super) fn query(
    endpoints: [u32; 2],
    key: [u32; 3],
    affected: &[usize],
    triangles: &[TriangleState],
    incidence: &[Vec<usize>],
    map: &HashMap<[u32; 3], FaceUses>,
) {
    OBSERVER.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(census) = slot.as_mut() else {
            return;
        };
        verify_membership(triangles, incidence, map, census);
        let [low, high] = endpoints;
        assert!(
            key.contains(&low),
            "changed key must contain surviving endpoint"
        );
        assert!(affected.windows(2).all(|pair| pair[0] < pair[1]));
        let expected_affected: Vec<_> = triangles
            .iter()
            .enumerate()
            .filter(|(_, triangle)| {
                triangle.active
                    && (triangle.indices.contains(&low) || triangle.indices.contains(&high))
            })
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            affected,
            expected_affected.as_slice(),
            "affected union is incomplete"
        );
        let matching: Vec<_> = triangles
            .iter()
            .enumerate()
            .filter(|(_, triangle)| triangle.active && independent_key(triangle.indices) == key)
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            map.get(&key).map(|row| row.as_slice()).unwrap_or(&[]),
            matching.as_slice()
        );
        for &id in &matching {
            assert!(triangles[id].indices.contains(&low));
            assert!(
                affected.binary_search(&id).is_ok(),
                "external matching face found"
            );
        }
        census.queries += 1;
        census.matching_queries += usize::from(!matching.is_empty());
        census.matching_faces += matching.len();
    });
}

pub(super) fn erase() {
    OBSERVER.with(|slot| {
        if let Some(census) = slot.borrow_mut().as_mut() {
            census.erase_calls += 1;
        }
    });
}
pub(super) fn insert() {
    OBSERVER.with(|slot| {
        if let Some(census) = slot.borrow_mut().as_mut() {
            census.insertion_calls += 1;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_reconstruction_rejects_missing_incidence_missing_map_and_stale_rows() {
        let triangles = vec![TriangleState {
            indices: [2, 0, 1],
            active: true,
            source: 0,
        }];
        let incidence = vec![vec![0]; 3];
        let mut map = HashMap::new();
        map.insert([0, 1, 2], FaceUses::from_slice(&[0]));
        capture(|| constructed(&triangles, &incidence, &map, false));
        let mut missing_incidence = incidence.clone();
        missing_incidence[1].clear();
        assert!(std::panic::catch_unwind(|| {
            capture(|| constructed(&triangles, &missing_incidence, &map, false));
        })
        .is_err());
        let mut missing_map = map.clone();
        missing_map.remove(&[0, 1, 2]);
        assert!(std::panic::catch_unwind(|| {
            capture(|| constructed(&triangles, &incidence, &missing_map, false));
        })
        .is_err());
        let mut stale_row = map.clone();
        stale_row.get_mut(&[0, 1, 2]).unwrap().push(1);
        assert!(std::panic::catch_unwind(|| {
            capture(|| constructed(&triangles, &incidence, &stale_row, false));
        })
        .is_err());
        capture(|| constructed(&triangles, &incidence, &map, false));
    }

    #[test]
    fn independent_query_rejects_incomplete_affected_union() {
        let triangles = vec![TriangleState {
            indices: [2, 0, 1],
            active: true,
            source: 0,
        }];
        let incidence = vec![vec![0]; 3];
        let mut map = HashMap::new();
        map.insert([0, 1, 2], FaceUses::from_slice(&[0]));
        assert!(std::panic::catch_unwind(|| {
            capture(|| query([0, 3], [0, 1, 2], &[], &triangles, &incidence, &map));
        })
        .is_err());
        let (_, census) = capture(|| {
            query([0, 3], [0, 1, 2], &[0], &triangles, &incidence, &map);
        });
        assert_eq!(census.matching_queries, 1);
        assert_eq!(census.matching_faces, 1);
    }

    #[test]
    fn disabled_hooks_are_inert_and_nested_scope_refusal_keeps_outer_capture() {
        constructed(&[], &[], &HashMap::new(), false);
        query([0, 1], [9, 9, 9], &[], &[], &[], &HashMap::new());
        erase();
        insert();
        let (_, census) = capture(|| {
            assert!(std::panic::catch_unwind(|| capture(|| ())).is_err());
            erase();
            insert();
        });
        assert_eq!(census.erase_calls, 1);
        assert_eq!(census.insertion_calls, 1);
    }
}
