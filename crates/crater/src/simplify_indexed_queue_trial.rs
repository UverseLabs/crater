//! Test-only indexed-queue prototype. Full runtime integration was rejected.
//! Compact heap stores slot IDs; stable slot entries own Candidate/backlinks.
//! Numerical scoring and Candidate::Ord are UNCHANGED parent definitions.
use super::*;

type Edge = (u32, u32);

struct Entry {
    candidate: Candidate,
    heap_position: usize,
    low_position: usize,
    high_position: usize,
}

pub(super) struct IndexedQueue {
    heap: Vec<usize>,
    slots: Vec<Option<Entry>>,
    free: Vec<usize>,
    by_edge: HashMap<Edge, usize>,
    resident: Vec<Vec<usize>>,
}

impl IndexedQueue {
    pub(super) fn new(vertex_count: usize) -> Self {
        Self {
            heap: Vec::new(),
            slots: Vec::new(),
            free: Vec::new(),
            by_edge: HashMap::new(),
            resident: vec![Vec::new(); vertex_count],
        }
    }
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.heap.len()
    }
    #[cfg(test)]
    pub(super) fn peek(&self) -> Option<&Candidate> {
        self.heap.first().map(|&slot| &self.entry(slot).candidate)
    }
    fn entry(&self, slot: usize) -> &Entry {
        self.slots[slot].as_ref().unwrap()
    }
    fn entry_mut(&mut self, slot: usize) -> &mut Entry {
        self.slots[slot].as_mut().unwrap()
    }
    fn higher(&self, left: usize, right: usize) -> bool {
        self.entry(self.heap[left]).candidate > self.entry(self.heap[right]).candidate
    }
    fn swap_heap(&mut self, left: usize, right: usize) {
        self.heap.swap(left, right);
        let a = self.heap[left];
        let b = self.heap[right];
        self.entry_mut(a).heap_position = left;
        self.entry_mut(b).heap_position = right;
    }
    fn sift_up(&mut self, mut position: usize) {
        while position > 0 {
            let parent = (position - 1) / 2;
            if !self.higher(position, parent) {
                break;
            }
            self.swap_heap(position, parent);
            position = parent;
        }
    }
    fn sift_down(&mut self, mut position: usize) {
        loop {
            let left = position * 2 + 1;
            if left >= self.heap.len() {
                break;
            }
            let right = left + 1;
            let next = if right < self.heap.len() && self.higher(right, left) {
                right
            } else {
                left
            };
            if !self.higher(next, position) {
                break;
            }
            self.swap_heap(position, next);
            position = next;
        }
    }
    fn repair(&mut self, position: usize) {
        if position > 0 && self.higher(position, (position - 1) / 2) {
            self.sift_up(position);
        } else {
            self.sift_down(position);
        }
    }

    /// Test-only generic replacement semantics. Real integration must first
    /// prove at most one CURRENT record per edge and supply original scores.
    /// Versions participate in priority through exact parent Candidate::Ord.
    pub(super) fn insert_or_replace(&mut self, candidate: Candidate) -> Option<Candidate> {
        assert!(candidate.low < candidate.high);
        assert!((candidate.high as usize) < self.resident.len());
        let key = (candidate.low, candidate.high);
        if let Some(&slot) = self.by_edge.get(&key) {
            let position = self.entry(slot).heap_position;
            let old = std::mem::replace(&mut self.entry_mut(slot).candidate, candidate);
            self.repair(position);
            return Some(old);
        }
        let low = candidate.low as usize;
        let high = candidate.high as usize;
        let slot = if let Some(slot) = self.free.pop() {
            slot
        } else {
            self.slots.push(None);
            self.slots.len() - 1
        };
        let heap_position = self.heap.len();
        let low_position = self.resident[low].len();
        let high_position = self.resident[high].len();
        self.slots[slot] = Some(Entry {
            candidate,
            heap_position,
            low_position,
            high_position,
        });
        self.resident[low].push(slot);
        self.resident[high].push(slot);
        assert!(self.by_edge.insert(key, slot).is_none());
        self.heap.push(slot);
        self.sift_up(heap_position);
        None
    }

    fn remove_residency(&mut self, vertex: usize, position: usize, removed: usize) {
        assert_eq!(self.resident[vertex].swap_remove(position), removed);
        if position < self.resident[vertex].len() {
            let moved = self.resident[vertex][position];
            let entry = self.entry_mut(moved);
            if entry.candidate.low as usize == vertex {
                entry.low_position = position;
            } else {
                assert_eq!(entry.candidate.high as usize, vertex);
                entry.high_position = position;
            }
        }
    }
    fn remove_slot(&mut self, slot: usize) -> Candidate {
        let entry = self.slots[slot].take().unwrap();
        let key = (entry.candidate.low, entry.candidate.high);
        assert_eq!(self.by_edge.remove(&key), Some(slot));
        let last = self.heap.pop().unwrap();
        if entry.heap_position < self.heap.len() {
            self.heap[entry.heap_position] = last;
            self.entry_mut(last).heap_position = entry.heap_position;
            self.repair(entry.heap_position);
        } else {
            assert_eq!(last, slot);
        }
        self.remove_residency(entry.candidate.low as usize, entry.low_position, slot);
        self.remove_residency(entry.candidate.high as usize, entry.high_position, slot);
        self.free.push(slot);
        entry.candidate
    }
    pub(super) fn pop(&mut self) -> Option<Candidate> {
        self.heap
            .first()
            .copied()
            .map(|slot| self.remove_slot(slot))
    }
    #[cfg(test)]
    pub(super) fn remove_edge(&mut self, key: Edge) -> Option<Candidate> {
        self.by_edge
            .get(&key)
            .copied()
            .map(|slot| self.remove_slot(slot))
    }

    /// Caller supplies ALL vertices whose active/version fields changed.
    /// Uses actual original is_current; unchanged incident entries stay queued.
    /// Duplicate vertex IDs and arbitrary valence are supported, no fixed cap.
    /// Invalidated records are removals, NOT fabricated stale pop rejections.
    pub(super) fn invalidate_changed(
        &mut self,
        changed: &[u32],
        vertices: &[VertexState],
    ) -> usize {
        assert_eq!(vertices.len(), self.resident.len());
        let mut removed = 0;
        for &vertex in changed {
            let vertex = vertex as usize;
            let mut position = 0;
            while position < self.resident[vertex].len() {
                let slot = self.resident[vertex][position];
                if self.entry(slot).candidate.is_current(vertices) {
                    position += 1;
                } else {
                    self.remove_slot(slot);
                    removed += 1;
                }
            }
        }
        removed
    }

    // Diagnostic-only snapshot/checks; never called by observer-off operations.
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Vec<Candidate> {
        self.heap
            .iter()
            .map(|&slot| self.entry(slot).candidate.clone())
            .collect()
    }
    #[cfg(test)]
    pub(super) fn verify(&self) {
        assert_eq!(self.by_edge.len(), self.heap.len());
        assert_eq!(self.slots.len(), self.heap.len() + self.free.len());
        let mut visited = vec![false; self.slots.len()];
        for (position, &slot) in self.heap.iter().enumerate() {
            assert!(!visited[slot]);
            visited[slot] = true;
            let entry = self.entry(slot);
            assert_eq!(entry.heap_position, position);
            assert_eq!(
                self.by_edge
                    .get(&(entry.candidate.low, entry.candidate.high)),
                Some(&slot)
            );
            assert_eq!(
                self.resident[entry.candidate.low as usize][entry.low_position],
                slot
            );
            assert_eq!(
                self.resident[entry.candidate.high as usize][entry.high_position],
                slot
            );
            if position > 0 {
                assert!(!self.higher(position, (position - 1) / 2));
            }
        }
        for &slot in &self.free {
            assert!(!visited[slot]);
            visited[slot] = true;
            assert!(self.slots[slot].is_none());
        }
        assert!(visited.into_iter().all(|seen| seen));
        assert_eq!(
            self.resident.iter().map(Vec::len).sum::<usize>(),
            2 * self.heap.len()
        );
        for (vertex, row) in self.resident.iter().enumerate() {
            for (position, &slot) in row.iter().enumerate() {
                let entry = self.entry(slot);
                if entry.candidate.low as usize == vertex {
                    assert_eq!(entry.low_position, position);
                } else {
                    assert_eq!(entry.candidate.high as usize, vertex);
                    assert_eq!(entry.high_position, position);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "simplify_indexed_queue_trial_tests.rs"]
mod tests;
