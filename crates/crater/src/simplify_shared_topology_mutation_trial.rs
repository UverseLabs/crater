//! Private child module of simplify_shared_topology_trial. Test route only.
//! No production dispatch, solver/scoring changes or runtime performance claim.
use super::super::{CollapsePlan, TriangleState};
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[path = "simplify_shared_topology_engine_trial.rs"]
mod engine;

pub(super) fn simplify_engine(
    mesh: &crate::Mesh,
    options: crate::MeshSimplifyOptions,
    checked: bool,
) -> crate::Result<crate::MeshSimplifyResult> {
    if checked {
        engine::simplify_checked(mesh, options)
    } else {
        engine::simplify(mesh, options)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum MutationError {
    Shape,
    InvalidFace,
    InactiveFace,
    DuplicatePlanFace,
    InvalidVertex,
    RepeatedIndices,
    ImmutableSourceId,
}
struct MutableTopology {
    topology: CompactTopology,
    free_edges: Vec<u32>,
    free_facets: Vec<u32>,
    recycled_edges: usize,
    recycled_facets: usize,
}
impl MutableTopology {
    fn build(
        vertices: usize,
        source: &[[u32; 3]],
        materials: Option<&[u32]>,
    ) -> Result<Self, AdmissionError> {
        Ok(Self {
            topology: CompactTopology::build(vertices, source, materials)?,
            free_edges: Vec::new(),
            free_facets: Vec::new(),
            recycled_edges: 0,
            recycled_facets: 0,
        })
    }
    fn preflight(
        &self,
        plan: &CollapsePlan,
        triangles: &[TriangleState],
        materials: Option<&[u32]>,
    ) -> Result<(), MutationError> {
        if triangles.len() != self.topology.faces.len()
            || materials.is_some_and(|m| m.len() != triangles.len())
        {
            return Err(MutationError::Shape);
        }
        let mut seen = BTreeSet::new(); // proof chunk only, not a timed candidate
        for id in plan
            .removed
            .iter()
            .copied()
            .chain(plan.remapped.iter().map(|x| x.0))
        {
            let face = triangles.get(id).ok_or(MutationError::InvalidFace)?;
            if !face.active {
                return Err(MutationError::InactiveFace);
            }
            if face.source as usize != id {
                return Err(MutationError::ImmutableSourceId);
            }
            if !seen.insert(id) {
                return Err(MutationError::DuplicatePlanFace);
            }
            if self.topology.faces[id].bucket == NIL {
                return Err(MutationError::InactiveFace);
            }
        }
        for &(_, [a, b, c]) in &plan.remapped {
            if [a, b, c]
                .into_iter()
                .any(|v| v as usize >= self.topology.vertices.len())
            {
                return Err(MutationError::InvalidVertex);
            }
            if a == b || b == c || c == a {
                return Err(MutationError::RepeatedIndices);
            }
        }
        Ok(())
    }
    /// Called BEFORE original apply, with its authoritative precommit states.
    /// No source face copy or additional Vec<Vec> is retained. Topology-only
    /// detach batch may differ internally from original per-face updates;
    /// no solver query observes it until after the entire transaction.
    fn commit(
        &mut self,
        plan: &CollapsePlan,
        triangles: &[TriangleState],
        materials: Option<&[u32]>,
    ) -> Result<(), MutationError> {
        self.preflight(plan, triangles, materials)?;
        // Keys, not recyclable slot IDs: an emptied old slot can become an
        // unrelated new edge during this transaction. Source material IDs are
        // immutable, so only changed memberships can affect their seam cache.
        let mut touched = smallvec::SmallVec::<[u64; 64]>::new();
        for id in plan
            .removed
            .iter()
            .copied()
            .chain(plan.remapped.iter().map(|p| p.0))
        {
            let f = triangles[id].indices;
            touched.extend([
                pair_key(f[0], f[1]),
                pair_key(f[1], f[2]),
                pair_key(f[2], f[0]),
            ]);
        }
        for &(_, f) in &plan.remapped {
            touched.extend([
                pair_key(f[0], f[1]),
                pair_key(f[1], f[2]),
                pair_key(f[2], f[0]),
            ]);
        }
        touched.sort_unstable();
        touched.dedup();
        for &id in &plan.removed {
            self.detach_face(id as u32, triangles[id].indices);
        }
        for &(id, _) in &plan.remapped {
            self.detach_face(id as u32, triangles[id].indices);
        }
        for &(id, new) in &plan.remapped {
            self.attach_face(id as u32, new);
        }
        for key in touched {
            let Some(&slot) = self.topology.edge_index.get(&key) else {
                continue;
            };
            let seam = if let Some(m) = materials {
                let mut first = None;
                self.topology.edge_faces(slot).any(|face| {
                    let value = m[triangles[face as usize].source as usize];
                    match first {
                        Some(old) => old != value,
                        None => {
                            first = Some(value);
                            false
                        }
                    }
                })
            } else {
                false
            };
            self.topology.edges[slot as usize].flags = if seam { MATERIAL_SEAM } else { 0 };
        }
        Ok(())
    }
    fn detach_face(&mut self, face: u32, old: [u32; 3]) {
        for (c, &vertex) in old.iter().enumerate() {
            let node = 3 * face + c as u32;
            let n = self.topology.corners[node as usize];
            let row = &mut self.topology.vertices[vertex as usize];
            if n.vertex_prev == NIL {
                assert_eq!(row.head, node);
                row.head = n.vertex_next;
            } else {
                self.topology.corners[n.vertex_prev as usize].vertex_next = n.vertex_next;
            }
            if n.vertex_next == NIL {
                assert_eq!(row.tail, node);
                row.tail = n.vertex_prev;
            } else {
                self.topology.corners[n.vertex_next as usize].vertex_prev = n.vertex_prev;
            }
            row.degree -= 1;
            let slot = n.edge_slot;
            let e = &mut self.topology.edges[slot as usize];
            if n.edge_prev == NIL {
                assert_eq!(e.head, node);
                e.head = n.edge_next;
            } else {
                self.topology.corners[n.edge_prev as usize].edge_next = n.edge_next;
            }
            if n.edge_next == NIL {
                assert_eq!(e.tail, node);
                e.tail = n.edge_prev;
            } else {
                self.topology.corners[n.edge_next as usize].edge_prev = n.edge_prev;
            }
            // Distinct-index admitted faces have exactly one use of each edge.
            e.directed_uses -= 1;
            e.distinct_faces -= 1;
            e.direction_balance -= if old[c] < old[(c + 1) % 3] { 1 } else { -1 };
            if e.directed_uses == 0 {
                assert_eq!(
                    self.topology.edge_index.remove(&pair_key(e.low, e.high)),
                    Some(slot)
                );
                *e = EdgeBucket {
                    low: NIL,
                    high: NIL,
                    head: NIL,
                    tail: NIL,
                    directed_uses: 0,
                    distinct_faces: 0,
                    direction_balance: 0,
                    flags: 0,
                    reserved: 0,
                };
                self.free_edges.push(slot);
            }
            self.topology.corners[node as usize] = CornerNode {
                vertex_prev: NIL,
                vertex_next: NIL,
                edge_prev: NIL,
                edge_next: NIL,
                edge_slot: NIL,
                flags: 0,
            };
        }
        let f = self.topology.faces[face as usize];
        let b = &mut self.topology.facets[f.bucket as usize];
        if f.prev == NIL {
            assert_eq!(b.head, face);
            b.head = f.next;
        } else {
            self.topology.faces[f.prev as usize].next = f.next;
        }
        if f.next == NIL {
            assert_eq!(b.tail, face);
            b.tail = f.prev;
        } else {
            self.topology.faces[f.next as usize].prev = f.prev;
        }
        b.len -= 1;
        if b.len == 0 {
            assert_eq!(self.topology.facet_index.remove(&b.key), Some(f.bucket));
            *b = FacetBucket {
                key: [NIL; 3],
                head: NIL,
                tail: NIL,
                len: 0,
            };
            self.free_facets.push(f.bucket);
        }
        self.topology.faces[face as usize] = FaceLink {
            bucket: NIL,
            prev: NIL,
            next: NIL,
        };
    }
    fn edge_slot(&mut self, a: u32, b: u32) -> u32 {
        let key = pair_key(a, b);
        if let Some(&slot) = self.topology.edge_index.get(&key) {
            return slot;
        }
        let blank = EdgeBucket {
            low: a.min(b),
            high: a.max(b),
            head: NIL,
            tail: NIL,
            directed_uses: 0,
            distinct_faces: 0,
            direction_balance: 0,
            flags: 0,
            reserved: 0,
        };
        let slot = if let Some(slot) = self.free_edges.pop() {
            self.recycled_edges += 1;
            self.topology.edges[slot as usize] = blank;
            slot
        } else {
            assert!(self.topology.edges.len() < self.topology.corners.len());
            let slot = self.topology.edges.len() as u32;
            self.topology.edges.push(blank);
            slot
        };
        assert!(self.topology.edge_index.insert(key, slot).is_none());
        slot
    }
    fn facet_slot(&mut self, key: [u32; 3]) -> u32 {
        if let Some(&slot) = self.topology.facet_index.get(&key) {
            return slot;
        }
        let blank = FacetBucket {
            key,
            head: NIL,
            tail: NIL,
            len: 0,
        };
        let slot = if let Some(slot) = self.free_facets.pop() {
            self.recycled_facets += 1;
            self.topology.facets[slot as usize] = blank;
            slot
        } else {
            assert!(self.topology.facets.len() < self.topology.faces.len());
            let slot = self.topology.facets.len() as u32;
            self.topology.facets.push(blank);
            slot
        };
        assert!(self.topology.facet_index.insert(key, slot).is_none());
        slot
    }
    fn attach_face(&mut self, face: u32, new: [u32; 3]) {
        for (c, &vertex) in new.iter().enumerate() {
            let node = 3 * face + c as u32;
            let mut next = self.topology.vertices[vertex as usize].head;
            let mut prev = NIL;
            while next != NIL && next / 3 < face {
                prev = next;
                next = self.topology.corners[next as usize].vertex_next;
            }
            assert!(next == NIL || next / 3 != face);
            self.topology.corners[node as usize].vertex_prev = prev;
            self.topology.corners[node as usize].vertex_next = next;
            if prev == NIL {
                self.topology.vertices[vertex as usize].head = node;
            } else {
                self.topology.corners[prev as usize].vertex_next = node;
            }
            if next == NIL {
                self.topology.vertices[vertex as usize].tail = node;
            } else {
                self.topology.corners[next as usize].vertex_prev = node;
            }
            self.topology.vertices[vertex as usize].degree += 1;
            let slot = self.edge_slot(new[c], new[(c + 1) % 3]);
            let mut next = self.topology.edges[slot as usize].head;
            let mut prev = NIL;
            while next != NIL && next < node {
                prev = next;
                next = self.topology.corners[next as usize].edge_next;
            }
            assert_ne!(next, node);
            self.topology.corners[node as usize].edge_slot = slot;
            self.topology.corners[node as usize].edge_prev = prev;
            self.topology.corners[node as usize].edge_next = next;
            if prev == NIL {
                self.topology.edges[slot as usize].head = node;
            } else {
                self.topology.corners[prev as usize].edge_next = node;
            }
            if next == NIL {
                self.topology.edges[slot as usize].tail = node;
            } else {
                self.topology.corners[next as usize].edge_prev = node;
            }
            let e = &mut self.topology.edges[slot as usize];
            e.directed_uses += 1;
            e.distinct_faces += 1;
            e.direction_balance += if new[c] < new[(c + 1) % 3] { 1 } else { -1 };
        }
        let slot = self.facet_slot(facet_key(new));
        let mut next = self.topology.facets[slot as usize].head;
        let mut prev = NIL;
        while next != NIL && next < face {
            prev = next;
            next = self.topology.faces[next as usize].next;
        }
        assert_ne!(next, face);
        self.topology.faces[face as usize] = FaceLink {
            bucket: slot,
            prev,
            next,
        };
        if prev == NIL {
            self.topology.facets[slot as usize].head = face;
        } else {
            self.topology.faces[prev as usize].next = face;
        }
        if next == NIL {
            self.topology.facets[slot as usize].tail = face;
        } else {
            self.topology.faces[next as usize].prev = face;
        }
        self.topology.facets[slot as usize].len += 1;
    }
}

fn independent_key(mut t: [u32; 3]) -> [u32; 3] {
    if t[0] > t[1] {
        t.swap(0, 1);
    }
    if t[1] > t[2] {
        t.swap(1, 2);
    }
    if t[0] > t[1] {
        t.swap(0, 1);
    }
    t
}
/// Test observer only: reconstruct from real active TriangleState, not from
/// candidate keys, a copied source face array or candidate traversal helpers.
fn verify_active(owner: &MutableTopology, triangles: &[TriangleState], materials: Option<&[u32]>) {
    let t = &owner.topology;
    assert_eq!(triangles.len(), t.faces.len());
    let mut vertices = vec![Vec::<u32>::new(); t.vertices.len()];
    let mut edges = BTreeMap::<(u32, u32), Vec<u32>>::new();
    let mut facets = BTreeMap::<[u32; 3], Vec<u32>>::new();
    for (id, f) in triangles.iter().enumerate() {
        assert_eq!(f.source as usize, id);
        if !f.active {
            let link = t.faces[id];
            assert_eq!((link.bucket, link.prev, link.next), (NIL, NIL, NIL));
            for c in 0..3 {
                let n = t.corners[3 * id + c];
                assert_eq!(
                    (
                        n.vertex_prev,
                        n.vertex_next,
                        n.edge_prev,
                        n.edge_next,
                        n.edge_slot
                    ),
                    (NIL, NIL, NIL, NIL, NIL)
                );
            }
            continue;
        }
        let [a, b, c] = f.indices;
        assert!(a != b && b != c && c != a);
        for &v in &f.indices {
            vertices[v as usize].push(id as u32);
        }
        facets
            .entry(independent_key(f.indices))
            .or_default()
            .push(id as u32);
        for (corner, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let pair = if from < to { (from, to) } else { (to, from) };
            edges
                .entry(pair)
                .or_default()
                .push((3 * id + corner) as u32);
        }
    }
    let mut vertex_seen = vec![false; t.corners.len()];
    for (vertex, expected) in vertices.iter().enumerate() {
        let row = t.vertices[vertex];
        assert_eq!(row.reserved, 0);
        let (mut next, mut prev) = (row.head, NIL);
        let mut got = Vec::new();
        while next != NIL {
            assert!(got.len() < triangles.len());
            let n = t.corners.get(next as usize).unwrap();
            assert!(!vertex_seen[next as usize]);
            vertex_seen[next as usize] = true;
            assert_eq!(n.flags, 0);
            assert_eq!(n.vertex_prev, prev);
            assert!(triangles[next as usize / 3].active);
            assert_eq!(
                triangles[next as usize / 3].indices[next as usize % 3] as usize,
                vertex
            );
            got.push(next / 3);
            prev = next;
            next = n.vertex_next;
        }
        assert_eq!(&got, expected);
        assert_eq!(row.tail, prev);
        assert_eq!(row.degree as usize, got.len());
    }
    let mut live_edges = BTreeSet::new();
    let mut edge_seen = vec![false; t.corners.len()];
    assert_eq!(t.edge_index.len(), edges.len());
    for (&(a, b), expected) in &edges {
        let slot = t.edge_index[&((u64::from(a) << 32) | u64::from(b))];
        assert!(live_edges.insert(slot));
        let e = t.edges[slot as usize];
        assert_eq!((e.low, e.high), (a, b));
        assert_eq!(e.reserved, 0);
        let (mut next, mut prev) = (e.head, NIL);
        let mut got = Vec::new();
        while next != NIL {
            assert!(got.len() < t.corners.len());
            let n = t.corners.get(next as usize).unwrap();
            assert!(!edge_seen[next as usize]);
            edge_seen[next as usize] = true;
            assert_eq!(n.edge_prev, prev);
            assert_eq!(n.edge_slot, slot);
            got.push(next);
            prev = next;
            next = n.edge_next;
        }
        assert_eq!(&got, expected);
        assert_eq!(e.tail, prev);
        assert_eq!(e.directed_uses as usize, expected.len());
        let face_ids = expected.iter().map(|n| n / 3).collect::<BTreeSet<_>>();
        assert_eq!(e.distinct_faces as usize, face_ids.len());
        let balance = expected
            .iter()
            .map(|&n| {
                let f = triangles[n as usize / 3].indices;
                let c = n as usize % 3;
                if f[c] < f[(c + 1) % 3] { 1_i64 } else { -1 }
            })
            .sum::<i64>();
        assert_eq!(e.direction_balance, balance);
        let seam = materials.is_some_and(|m| {
            face_ids
                .iter()
                .map(|&id| m[triangles[id as usize].source as usize])
                .collect::<BTreeSet<_>>()
                .len()
                > 1
        });
        assert_eq!(e.flags, if seam { MATERIAL_SEAM } else { 0 });
        let duplicate = face_ids.len() == 2
            && face_ids
                .iter()
                .map(|&id| independent_key(triangles[id as usize].indices))
                .collect::<BTreeSet<_>>()
                .len()
                == 1;
        let class = if face_ids.len() == 1 {
            EdgeClass::Boundary
        } else if face_ids.len() > 2 || duplicate {
            EdgeClass::NonManifold
        } else if balance != 0 {
            EdgeClass::OrientationConflict
        } else {
            EdgeClass::Interior
        };
        assert_eq!(t.active_edge_class(slot), class);
    }
    let mut live_facets = BTreeSet::new();
    let mut face_seen = vec![false; t.faces.len()];
    assert_eq!(t.facet_index.len(), facets.len());
    for (key, expected) in facets {
        let slot = t.facet_index[&key];
        assert!(live_facets.insert(slot));
        let b = t.facets[slot as usize];
        assert_eq!(b.key, key);
        let (mut next, mut prev) = (b.head, NIL);
        let mut got = Vec::new();
        while next != NIL {
            assert!(got.len() < triangles.len());
            let f = t.faces.get(next as usize).unwrap();
            assert!(!face_seen[next as usize]);
            face_seen[next as usize] = true;
            assert_eq!(f.bucket, slot);
            assert_eq!(f.prev, prev);
            got.push(next);
            prev = next;
            next = f.next;
        }
        assert_eq!(got, expected);
        assert_eq!(b.tail, prev);
        assert_eq!(b.len as usize, got.len());
    }
    let free_edges = owner.free_edges.iter().copied().collect::<BTreeSet<_>>();
    let free_facets = owner.free_facets.iter().copied().collect::<BTreeSet<_>>();
    assert_eq!(free_edges.len(), owner.free_edges.len());
    assert_eq!(free_facets.len(), owner.free_facets.len());
    assert!(live_edges.is_disjoint(&free_edges));
    assert!(live_facets.is_disjoint(&free_facets));
    assert_eq!(
        live_edges
            .union(&free_edges)
            .copied()
            .collect::<BTreeSet<_>>(),
        (0..t.edges.len() as u32).collect()
    );
    assert_eq!(
        live_facets
            .union(&free_facets)
            .copied()
            .collect::<BTreeSet<_>>(),
        (0..t.facets.len() as u32).collect()
    );
    for &slot in &free_edges {
        let e = t.edges[slot as usize];
        assert_eq!(
            (
                e.low,
                e.high,
                e.head,
                e.tail,
                e.directed_uses,
                e.distinct_faces
            ),
            (NIL, NIL, NIL, NIL, 0, 0)
        );
        assert_eq!((e.direction_balance, e.flags, e.reserved), (0, 0, 0));
    }
    for &slot in &free_facets {
        let f = t.facets[slot as usize];
        assert_eq!((f.key, f.head, f.tail, f.len), ([NIL; 3], NIL, NIL, 0));
    }
    for (id, f) in triangles.iter().enumerate() {
        assert_eq!(face_seen[id], f.active);
        for c in 0..3 {
            assert_eq!(vertex_seen[3 * id + c], f.active);
            assert_eq!(edge_seen[3 * id + c], f.active);
        }
    }
    let active = triangles.iter().filter(|f| f.active).count();
    assert!(t.edge_index.len() <= 3 * active);
    assert!(t.facet_index.len() <= active);
}

// Opt-in observer wiring: original solver remains the ONLY producer of plans.
// Materials are cloned once by capture outside solver only because TLS cannot
// borrow a caller slice; this is proof storage, NOT a runtime ownership policy.
struct Observer {
    owner: MutableTopology,
    materials: Option<Vec<u32>>,
    pending: bool,
    commits: usize,
}
thread_local! { static OBSERVER: std::cell::RefCell<Option<Observer>> = const { std::cell::RefCell::new(None) }; }
struct CaptureGuard {
    finished: bool,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        if !self.finished {
            OBSERVER.with(|cell| {
                cell.borrow_mut().take();
            });
        }
    }
}
pub(super) fn capture<T>(
    mesh: &crate::Mesh,
    operation: impl FnOnce() -> T,
) -> (T, usize, usize, usize) {
    let owner = MutableTopology::build(
        mesh.vertex_count(),
        mesh.triangles(),
        mesh.triangle_materials(),
    )
    .unwrap();
    OBSERVER.with(|cell| {
        let mut cell = cell.borrow_mut();
        assert!(cell.is_none());
        *cell = Some(Observer {
            owner,
            materials: mesh.triangle_materials().map(<[u32]>::to_vec),
            pending: false,
            commits: 0,
        });
    });
    let mut guard = CaptureGuard {
        finished: false,
        _thread: std::marker::PhantomData,
    };
    let value = operation();
    let observer = OBSERVER.with(|cell| cell.borrow_mut().take().unwrap());
    assert!(!observer.pending);
    guard.finished = true;
    (
        value,
        observer.commits,
        observer.owner.recycled_edges,
        observer.owner.recycled_facets,
    )
}
pub(super) fn before_apply(plan: &CollapsePlan, triangles: &[TriangleState]) {
    OBSERVER.with(|cell| {
        if let Some(o) = cell.borrow_mut().as_mut() {
            assert!(!o.pending);
            verify_active(&o.owner, triangles, o.materials.as_deref());
            o.owner
                .commit(plan, triangles, o.materials.as_deref())
                .unwrap();
            o.pending = true;
        }
    });
}
pub(super) fn after_apply(triangles: &[TriangleState]) {
    OBSERVER.with(|cell| {
        if let Some(o) = cell.borrow_mut().as_mut() {
            assert!(o.pending);
            verify_active(&o.owner, triangles, o.materials.as_deref());
            o.pending = false;
            o.commits += 1;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source() -> Vec<TriangleState> {
        [[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]]
            .into_iter()
            .enumerate()
            .map(|(id, indices)| TriangleState {
                indices,
                source: id as u32,
                active: true,
            })
            .collect()
    }
    fn plan(removed: Vec<usize>, remapped: Vec<(usize, [u32; 3])>) -> CollapsePlan {
        CollapsePlan {
            loci: Default::default(),
            removed: removed.into_iter().collect(),
            remapped: remapped.into_iter().collect(),
            touched_vertices: Default::default(),
        }
    }
    fn apply_states(states: &mut [TriangleState], plan: &CollapsePlan) {
        for &id in &plan.removed {
            states[id].active = false;
        }
        for &(id, new) in &plan.remapped {
            states[id].indices = new;
        }
    }
    #[test]
    fn detach_remap_recycle_and_remove_all_keep_ordered_exact_membership() {
        let mut states = source();
        let faces = states.iter().map(|t| t.indices).collect::<Vec<_>>();
        let materials = [7, 8, 7, 8];
        let mut owner = MutableTopology::build(6, &faces, Some(&materials)).unwrap();
        verify_active(&owner, &states, Some(&materials));
        for p in [
            plan(vec![0], vec![(1, [0, 2, 3])]),
            plan(vec![], vec![(2, [0, 3, 4])]),
            plan(vec![1, 2, 3], vec![]),
        ] {
            owner.commit(&p, &states, Some(&materials)).unwrap();
            apply_states(&mut states, &p);
            verify_active(&owner, &states, Some(&materials));
        }
        assert!(owner.recycled_edges > 0);
        assert!(owner.recycled_facets > 0);
        assert!(owner.topology.edge_index.is_empty());
        assert!(owner.topology.facet_index.is_empty());
    }
    #[test]
    fn malformed_plan_rejected_before_any_membership_change() {
        let states = source();
        let faces = states.iter().map(|t| t.indices).collect::<Vec<_>>();
        let mut owner = MutableTopology::build(6, &faces, None).unwrap();
        for p in [
            plan(vec![0, 0], vec![]),
            plan(vec![0, 999], vec![]),
            plan(vec![0], vec![(0, [1, 2, 3])]),
            plan(vec![0], vec![(1, [0, 2, 99])]),
            plan(vec![], vec![(1, [0, 0, 3])]),
            plan(vec![], vec![(1, [0, 2, 99])]),
        ] {
            assert!(owner.commit(&p, &states, None).is_err());
            verify_active(&owner, &states, None);
        }
    }
    #[test]
    fn active_reconstruction_catches_free_partition_and_recycled_link_corruption() {
        for fault in 0..4 {
            let mut states = source();
            let faces = states.iter().map(|t| t.indices).collect::<Vec<_>>();
            let mut owner = MutableTopology::build(6, &faces, None).unwrap();
            let p = plan(vec![0], vec![(1, [0, 2, 3])]);
            owner.commit(&p, &states, None).unwrap();
            apply_states(&mut states, &p);
            verify_active(&owner, &states, None);
            match fault {
                0 => owner
                    .free_edges
                    .push(*owner.topology.edge_index.values().next().unwrap()),
                1 => {
                    let slot = *owner.topology.edge_index.values().next().unwrap();
                    owner.topology.edges[slot as usize].direction_balance += 2;
                }
                2 => {
                    let slot = *owner.topology.facet_index.values().next().unwrap();
                    let b = owner.topology.facets[slot as usize];
                    owner.topology.faces[b.tail as usize].next = b.head;
                }
                _ => owner.topology.corners[0].edge_slot = 0,
            }
            assert!(std::panic::catch_unwind(|| verify_active(&owner, &states, None)).is_err());
        }
    }
    #[test]
    fn original_solver_drives_plans_only_when_capture_is_opted_in() {
        // Requires the two explicit cfg(test) original apply hooks in note.
        // Without integration this test MUST fail the positive commit assertion.
        use crate::simplify as original;
        let mut productive = 0;
        for mesh in [
            crate::primitives::cube(2.0).unwrap(),
            crate::primitives::deformed_sphere(1.0, 24, 12).unwrap(),
            crate::primitives::sheet(2.0).unwrap(),
        ] {
            let options = original::MeshSimplifyOptions {
                boundary: original::SimplifyBoundaryPolicy::Allow,
                ..original::MeshSimplifyOptions::triangle_ratio(0.75)
            };
            let expected = original::simplify_mesh(&mesh, options).unwrap();
            let (actual, commits, _, _) =
                capture(&mesh, || original::simplify_mesh(&mesh, options).unwrap());
            assert_eq!(actual.mesh, expected.mesh);
            assert_eq!(actual.report, expected.report);
            assert_eq!(commits, actual.report.accepted_collapses);
            productive += usize::from(commits > 0);
            // Existing complete-bit originals remain mandatory; these equality
            // checks alone do not cover float zero-sign and all channel bits.
        }
        assert!(
            productive > 0,
            "known productive sphere must exercise integrated hooks"
        );
    }

    #[test]
    fn free_slots_cannot_be_missing_duplicated_or_out_of_range() {
        for fault in 0..6 {
            let mut states = source();
            let faces = states.iter().map(|t| t.indices).collect::<Vec<_>>();
            let mut owner = MutableTopology::build(6, &faces, None).unwrap();
            let removed = plan((0..states.len()).collect(), vec![]);
            owner.commit(&removed, &states, None).unwrap();
            apply_states(&mut states, &removed);
            verify_active(&owner, &states, None);
            match fault {
                0 => owner.free_edges.push(owner.free_edges[0]),
                1 => {
                    owner.free_edges.pop();
                }
                2 => owner.free_edges.push(NIL),
                3 => owner.free_facets.push(owner.free_facets[0]),
                4 => {
                    owner.free_facets.pop();
                }
                _ => owner.free_facets.push(NIL),
            }
            assert!(std::panic::catch_unwind(|| verify_active(&owner, &states, None)).is_err());
        }
    }

    #[test]
    fn nested_refusal_unwind_and_inactive_hooks_do_not_leak_observer_state() {
        let mesh = crate::primitives::deformed_sphere(1.0, 12, 8).unwrap();
        let options = crate::simplify::MeshSimplifyOptions::triangle_ratio(0.5);
        let (result, commits, _, _) = capture(&mesh, || {
            let refused = std::panic::catch_unwind(|| capture(&mesh, || ()));
            assert!(refused.is_err());
            crate::simplify::simplify_mesh(&mesh, options).unwrap()
        });
        assert_eq!(commits, result.report.accepted_collapses);
        assert!(commits > 0);
        let abandoned = std::panic::catch_unwind(|| capture(&mesh, || panic!("abandon observer")));
        assert!(abandoned.is_err());
        OBSERVER.with(|cell| assert!(cell.borrow().is_none()));
        let (result, commits, _, _) = capture(&mesh, || {
            crate::simplify::simplify_mesh(&mesh, options).unwrap()
        });
        assert_eq!(commits, result.report.accepted_collapses);
        assert!(commits > 0);
        before_apply(&plan(vec![], vec![]), &[]);
        after_apply(&[]);
        OBSERVER.with(|cell| assert!(cell.borrow().is_none()));
    }
}
