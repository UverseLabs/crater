//! Private read-only first chunk; not wired into production.
//! Not a regular-closed certificate: original geometry/seam/report/fan policies
//! must remain authoritative. No timing claim. Runtime must replace, not add
//! beside, original incidence. Material/face source IDs remain immutable.
use std::collections::HashMap;

#[path = "simplify_shared_topology_mutation_trial.rs"]
mod mutation;

pub(super) fn simplify_engine(
    mesh: &crate::Mesh,
    options: crate::MeshSimplifyOptions,
    checked: bool,
) -> crate::Result<crate::MeshSimplifyResult> {
    mutation::simplify_engine(mesh, options, checked)
}

pub(super) fn mutation_before_apply(plan: &super::CollapsePlan, states: &[super::TriangleState]) {
    mutation::before_apply(plan, states);
}
pub(super) fn mutation_after_apply(states: &[super::TriangleState]) {
    mutation::after_apply(states);
}
pub(super) fn capture_mutation<T>(
    mesh: &crate::Mesh,
    operation: impl FnOnce() -> T,
) -> (T, usize, usize, usize) {
    mutation::capture(mesh, operation)
}
const NIL: u32 = u32::MAX;
const MATERIAL_SEAM: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct VertexRow {
    head: u32,
    tail: u32,
    degree: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CornerNode {
    vertex_prev: u32,
    vertex_next: u32,
    edge_prev: u32,
    edge_next: u32,
    edge_slot: u32,
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FaceLink {
    bucket: u32,
    prev: u32,
    next: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FacetBucket {
    key: [u32; 3],
    head: u32,
    tail: u32,
    len: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct EdgeBucket {
    low: u32,
    high: u32,
    head: u32,
    tail: u32,
    directed_uses: u32,
    distinct_faces: u32,
    direction_balance: i64,
    flags: u32,
    reserved: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdmissionError {
    SlotRange,
    InvalidIndex,
    MaterialLength,
    RepeatedIndices,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeClass {
    Boundary,
    Interior,
    NonManifold,
    OrientationConflict,
}

/// Read-only prototype: faces/materials are borrowed during construction only.
/// No second copied face array and no Vec<Vec<face>> or neighbor-row cache.
struct CompactTopology {
    vertices: Vec<VertexRow>,
    corners: Vec<CornerNode>,
    faces: Vec<FaceLink>,
    edges: Vec<EdgeBucket>,
    facets: Vec<FacetBucket>,
    edge_index: crate::fast_hash::U64Map<u32>,
    facet_index: HashMap<[u32; 3], u32>,
}
fn facet_key(mut face: [u32; 3]) -> [u32; 3] {
    face.sort_unstable();
    face
}
fn pair_key(a: u32, b: u32) -> u64 {
    let (a, b) = if a < b { (a, b) } else { (b, a) };
    (u64::from(a) << 32) | u64::from(b)
}
fn checked_slots(vertices: usize, faces: usize) -> Result<usize, AdmissionError> {
    let nodes = faces.checked_mul(3).ok_or(AdmissionError::SlotRange)?;
    if vertices >= NIL as usize || faces >= NIL as usize || nodes >= NIL as usize {
        return Err(AdmissionError::SlotRange);
    }
    for (count, stride) in [
        (vertices, std::mem::size_of::<VertexRow>()),
        (nodes, std::mem::size_of::<CornerNode>()),
        (faces, std::mem::size_of::<FaceLink>()),
        (nodes, std::mem::size_of::<EdgeBucket>()),
        (faces, std::mem::size_of::<FacetBucket>()),
    ] {
        if count
            .checked_mul(stride)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .is_none()
        {
            return Err(AdmissionError::SlotRange);
        }
    }
    Ok(nodes)
}
impl CompactTopology {
    fn build(
        vertex_count: usize,
        source: &[[u32; 3]],
        materials: Option<&[u32]>,
    ) -> Result<Self, AdmissionError> {
        let count = checked_slots(vertex_count, source.len())?;
        if materials.is_some_and(|m| m.len() != source.len()) {
            return Err(AdmissionError::MaterialLength);
        }
        // Explicit staged fallback: first chunk accepts distinct indexed corners
        // only. Production must run untouched original on repeated indices,
        // NOT return this private error or call such inputs manifold/invalid.
        // Geometry-degenerate distinct-index faces are NOT excluded here.
        for &[a, b, c] in source {
            if [a, b, c].into_iter().any(|v| v as usize >= vertex_count) {
                return Err(AdmissionError::InvalidIndex);
            }
            if a == b || b == c || c == a {
                return Err(AdmissionError::RepeatedIndices);
            }
        }
        let mut out = Self {
            vertices: vec![
                VertexRow {
                    head: NIL,
                    tail: NIL,
                    degree: 0,
                    reserved: 0
                };
                vertex_count
            ],
            corners: vec![
                CornerNode {
                    vertex_prev: NIL,
                    vertex_next: NIL,
                    edge_prev: NIL,
                    edge_next: NIL,
                    edge_slot: NIL,
                    flags: 0
                };
                count
            ],
            faces: vec![
                FaceLink {
                    bucket: NIL,
                    prev: NIL,
                    next: NIL
                };
                source.len()
            ],
            edges: Vec::new(),
            facets: Vec::new(),
            edge_index: crate::fast_hash::u64_map_with_capacity(0),
            facet_index: HashMap::new(),
        };
        let mut order = (0..count as u32).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&n| (source[n as usize / 3][n as usize % 3], n));
        for &node in &order {
            let vertex = source[node as usize / 3][node as usize % 3] as usize;
            let row = &mut out.vertices[vertex];
            out.corners[node as usize].vertex_prev = row.tail;
            if row.tail == NIL {
                row.head = node;
            } else {
                out.corners[row.tail as usize].vertex_next = node;
            }
            row.tail = node;
            row.degree += 1;
        }
        order.sort_unstable_by_key(|&n| {
            let face = source[n as usize / 3];
            let c = n as usize % 3;
            (pair_key(face[c], face[(c + 1) % 3]), n)
        });
        for &node in &order {
            let face_id = node as usize / 3;
            let face = source[face_id];
            let c = node as usize % 3;
            let (a, b) = (face[c], face[(c + 1) % 3]);
            let key = pair_key(a, b);
            let slot = if let Some(&slot) = out.edge_index.get(&key) {
                slot
            } else {
                let slot = out.edges.len() as u32;
                out.edges.push(EdgeBucket {
                    low: a.min(b),
                    high: a.max(b),
                    head: NIL,
                    tail: NIL,
                    directed_uses: 0,
                    distinct_faces: 0,
                    direction_balance: 0,
                    flags: 0,
                    reserved: 0,
                });
                out.edge_index.insert(key, slot);
                slot
            };
            let edge = &mut out.edges[slot as usize];
            if edge.tail == NIL || edge.tail as usize / 3 != face_id {
                edge.distinct_faces += 1;
            }
            out.corners[node as usize].edge_slot = slot;
            out.corners[node as usize].edge_prev = edge.tail;
            if edge.tail == NIL {
                edge.head = node;
            } else {
                out.corners[edge.tail as usize].edge_next = node;
            }
            edge.tail = node;
            edge.directed_uses += 1;
            edge.direction_balance += if a < b { 1 } else { -1 };
            if let Some(m) = materials
                && m[edge.head as usize / 3] != m[face_id]
            {
                edge.flags |= MATERIAL_SEAM;
            }
        }
        // Reuse the first F cells of the single initialization scratch.
        order.truncate(source.len());
        for (i, value) in order.iter_mut().enumerate() {
            *value = i as u32;
        }
        order.sort_unstable_by_key(|&face| (facet_key(source[face as usize]), face));
        for &face in &order {
            let key = facet_key(source[face as usize]);
            let slot = if let Some(&slot) = out.facet_index.get(&key) {
                slot
            } else {
                let slot = out.facets.len() as u32;
                out.facets.push(FacetBucket {
                    key,
                    head: NIL,
                    tail: NIL,
                    len: 0,
                });
                out.facet_index.insert(key, slot);
                slot
            };
            let bucket = &mut out.facets[slot as usize];
            out.faces[face as usize].bucket = slot;
            out.faces[face as usize].prev = bucket.tail;
            if bucket.tail == NIL {
                bucket.head = face;
            } else {
                out.faces[bucket.tail as usize].next = face;
            }
            bucket.tail = face;
            bucket.len += 1;
        }
        Ok(out) // scratch drops here; no retained source copy
    }
    fn vertex_faces(&self, vertex: u32) -> VertexFaces<'_> {
        VertexFaces {
            owner: self,
            next: self.vertices[vertex as usize].head,
        }
    }
    fn edge_nodes(&self, slot: u32) -> EdgeNodes<'_> {
        EdgeNodes {
            owner: self,
            next: self.edges[slot as usize].head,
        }
    }
    fn facet_faces(&self, slot: u32) -> FacetFaces<'_> {
        FacetFaces {
            owner: self,
            next: self.facets[slot as usize].head,
        }
    }
    fn edge_faces(&self, slot: u32) -> impl Iterator<Item = u32> + '_ {
        let mut last = NIL;
        self.edge_nodes(slot).filter_map(move |n| {
            let face = n / 3;
            if face == last {
                None
            } else {
                last = face;
                Some(face)
            }
        })
    }
    fn active_edge_class(&self, slot: u32) -> EdgeClass {
        let e = &self.edges[slot as usize];
        match e.distinct_faces {
            1 => EdgeClass::Boundary,
            2 => {
                let mut faces = self.edge_faces(slot);
                let a = faces.next().unwrap();
                let b = faces.next().unwrap();
                if self.faces[a as usize].bucket == self.faces[b as usize].bucket {
                    EdgeClass::NonManifold
                } else if e.direction_balance != 0 {
                    EdgeClass::OrientationConflict
                } else {
                    EdgeClass::Interior
                }
            }
            _ => EdgeClass::NonManifold,
        }
    }
    // The prototype deliberately does NOT expose regular_closed(): independent
    // original geometric/seam/fan/source constraints remain required.

    fn disconnected_fans(&self, source: &[[u32; 3]]) -> Vec<bool> {
        // Internal precondition: these are the exact immutable faces used by
        // build, not an arbitrary same-length replacement. No admission or
        // regular-closed inference is exposed by this method.
        assert_eq!(source.len(), self.faces.len());
        let mut result = vec![false; self.vertices.len()];
        let mut visited = vec![NIL; source.len()];
        for (vertex, row) in self.vertices.iter().enumerate() {
            if row.degree <= 1 {
                continue;
            }
            let epoch = vertex as u32;
            let first = row.head / 3;
            let mut stack = smallvec::SmallVec::<[u32; 16]>::new();
            stack.push(first);
            visited[first as usize] = epoch;
            let mut reached = 0;
            while let Some(face) = stack.pop() {
                reached += 1;
                for corner in 0..3 {
                    let indices = source[face as usize];
                    if indices[corner] != epoch && indices[(corner + 1) % 3] != epoch {
                        continue;
                    }
                    let slot = self.corners[3 * face as usize + corner].edge_slot;
                    for neighbor in self.edge_faces(slot) {
                        if visited[neighbor as usize] != epoch {
                            visited[neighbor as usize] = epoch;
                            stack.push(neighbor);
                        }
                    }
                }
            }
            result[vertex] = reached != row.degree;
        }
        result
    }
}
struct VertexFaces<'a> {
    owner: &'a CompactTopology,
    next: u32,
}
impl Iterator for VertexFaces<'_> {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        if self.next == NIL {
            return None;
        }
        let node = self.next;
        self.next = self.owner.corners[node as usize].vertex_next;
        Some(node / 3)
    }
}
struct EdgeNodes<'a> {
    owner: &'a CompactTopology,
    next: u32,
}
impl Iterator for EdgeNodes<'_> {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        if self.next == NIL {
            return None;
        }
        let node = self.next;
        self.next = self.owner.corners[node as usize].edge_next;
        Some(node)
    }
}
struct FacetFaces<'a> {
    owner: &'a CompactTopology,
    next: u32,
}
impl Iterator for FacetFaces<'_> {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        if self.next == NIL {
            return None;
        }
        let face = self.next;
        self.next = self.owner.faces[face as usize].next;
        Some(face)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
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
    // All traversals bound work BEFORE following corrupt links; cycles fail,
    // rather than hanging a test. Independent expected lists use no production
    // sorting/key helpers/iterators to determine the expected values.
    fn verify(t: &CompactTopology, source: &[[u32; 3]], materials: Option<&[u32]>) {
        let mut vi = vec![Vec::<u32>::new(); t.vertices.len()];
        let mut edges = BTreeMap::<(u32, u32), Vec<u32>>::new();
        let mut facets = BTreeMap::<[u32; 3], Vec<u32>>::new();
        for (face, &abc) in source.iter().enumerate() {
            let key = independent_key(abc);
            facets.entry(key).or_default().push(face as u32);
            for &v in &abc {
                vi[v as usize].push(face as u32);
            }
            for (c, (a, b)) in [(abc[0], abc[1]), (abc[1], abc[2]), (abc[2], abc[0])]
                .into_iter()
                .enumerate()
            {
                let key = if a < b { (a, b) } else { (b, a) };
                edges.entry(key).or_default().push((3 * face + c) as u32);
            }
        }
        for (v, expected) in vi.iter().enumerate() {
            let row = t.vertices[v];
            let mut actual = Vec::new();
            assert_eq!(row.reserved, 0);
            let (mut next, mut previous) = (row.head, NIL);
            while next != NIL {
                assert!(actual.len() < source.len());
                let n = t.corners.get(next as usize).unwrap();
                assert_eq!(n.flags, 0);
                assert_eq!(n.vertex_prev, previous);
                assert_eq!(source[next as usize / 3][next as usize % 3] as usize, v);
                actual.push(next / 3);
                previous = next;
                next = n.vertex_next;
            }
            assert_eq!(actual, *expected);
            assert_eq!(row.tail, previous);
            assert_eq!(row.degree as usize, actual.len());
        }
        assert_eq!(t.edge_index.len(), edges.len());
        assert_eq!(t.edges.len(), edges.len());
        let mut seen = BTreeSet::new();
        for (&(a, b), expected) in &edges {
            let packed = (u64::from(a) << 32) | u64::from(b);
            let slot = t.edge_index[&packed];
            assert!(seen.insert(slot));
            let e = t.edges[slot as usize];
            assert_eq!((e.low, e.high), (a, b));
            assert_eq!(e.reserved, 0);
            let (mut next, mut previous) = (e.head, NIL);
            let mut actual = Vec::new();
            while next != NIL {
                assert!(actual.len() < t.corners.len());
                let n = t.corners.get(next as usize).unwrap();
                assert_eq!(n.edge_prev, previous);
                assert_eq!(n.edge_slot, slot);
                actual.push(next);
                previous = next;
                next = n.edge_next;
            }
            assert_eq!(actual, *expected);
            assert_eq!(e.tail, previous);
            assert_eq!(e.directed_uses as usize, expected.len());
            let faces = expected.iter().map(|n| n / 3).collect::<BTreeSet<_>>();
            assert_eq!(e.distinct_faces as usize, faces.len());
            let balance = expected
                .iter()
                .map(|&n| {
                    let f = source[n as usize / 3];
                    let c = n as usize % 3;
                    if f[c] < f[(c + 1) % 3] { 1_i64 } else { -1 }
                })
                .sum::<i64>();
            assert_eq!(e.direction_balance, balance);
            let seam = materials.is_some_and(|m| {
                faces
                    .iter()
                    .map(|&f| m[f as usize])
                    .collect::<BTreeSet<_>>()
                    .len()
                    > 1
            });
            assert_eq!(e.flags & MATERIAL_SEAM != 0, seam);
            let duplicate = faces.len() == 2
                && faces
                    .iter()
                    .map(|&f| independent_key(source[f as usize]))
                    .collect::<BTreeSet<_>>()
                    .len()
                    == 1;
            let class = if faces.len() == 1 {
                EdgeClass::Boundary
            } else if faces.len() > 2 || duplicate {
                EdgeClass::NonManifold
            } else if balance != 0 {
                EdgeClass::OrientationConflict
            } else {
                EdgeClass::Interior
            };
            assert_eq!(t.active_edge_class(slot), class);
            assert_eq!(
                t.edge_faces(slot).collect::<Vec<_>>(),
                faces.into_iter().collect::<Vec<_>>()
            );
        }
        assert_eq!(t.facet_index.len(), facets.len());
        assert_eq!(t.facets.len(), facets.len());
        for (key, expected) in facets {
            let slot = t.facet_index[&key];
            let bucket = t.facets[slot as usize];
            assert_eq!(bucket.key, key);
            let (mut next, mut previous) = (bucket.head, NIL);
            let mut actual = Vec::new();
            while next != NIL {
                assert!(actual.len() < source.len());
                let link = t.faces.get(next as usize).unwrap();
                assert_eq!(link.prev, previous);
                assert_eq!(link.bucket, slot);
                actual.push(next);
                previous = next;
                next = link.next;
            }
            assert_eq!(actual, expected);
            assert_eq!(bucket.tail, previous);
            assert_eq!(bucket.len as usize, actual.len());
            assert_eq!(t.facet_faces(slot).collect::<Vec<_>>(), actual);
        }
        for (v, expected) in vi.iter().enumerate() {
            assert_eq!(t.vertex_faces(v as u32).collect::<Vec<_>>(), *expected);
        }
        assert_eq!(
            t.disconnected_fans(source),
            independent_fans(t.vertices.len(), source)
        );
    }
    fn tetrahedron() -> Vec<[u32; 3]> {
        vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    }

    fn independent_fans(vertex_count: usize, source: &[[u32; 3]]) -> Vec<bool> {
        (0..vertex_count as u32)
            .map(|v| {
                let faces = source
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.contains(&v))
                    .map(|(i, _)| i)
                    .collect::<Vec<_>>();
                let Some(&first) = faces.first() else {
                    return false;
                };
                let mut seen = BTreeSet::new();
                let mut pending = vec![first];
                while let Some(face) = pending.pop() {
                    if !seen.insert(face) {
                        continue;
                    }
                    for &other in &faces {
                        if !seen.contains(&other)
                            && source[face]
                                .iter()
                                .any(|&x| x != v && source[other].contains(&x))
                        {
                            pending.push(other);
                        }
                    }
                }
                seen.len() != faces.len()
            })
            .collect()
    }

    fn compare_original(mesh: &crate::Mesh) {
        use super::super::{ActiveEdgeClass, InitialTopology, MeshSimplifyOptions, TriangleState};
        let source = mesh.triangles();
        let candidate =
            CompactTopology::build(mesh.vertex_count(), source, mesh.triangle_materials()).unwrap();
        verify(&candidate, source, mesh.triangle_materials());
        let incidence = super::super::build_vertex_triangles(mesh);
        let original = InitialTopology::build(mesh, MeshSimplifyOptions::default(), &incidence);
        let triangles = source
            .iter()
            .enumerate()
            .map(|(id, &indices)| TriangleState {
                indices,
                source: id as u32,
                active: true,
            })
            .collect::<Vec<_>>();
        let old_facets = super::super::build_face_map(&triangles);
        assert_eq!(
            candidate
                .edges
                .iter()
                .map(|e| (e.low, e.high))
                .collect::<Vec<_>>(),
            original.edges
        );
        for (vertex, old) in incidence.iter().enumerate() {
            assert_eq!(
                candidate
                    .vertex_faces(vertex as u32)
                    .map(|f| f as usize)
                    .collect::<Vec<_>>(),
                *old
            );
        }
        assert_eq!(
            candidate.disconnected_fans(source),
            independent_fans(mesh.vertex_count(), source)
        );
        assert_eq!(
            candidate.disconnected_fans(source),
            super::super::disconnected_fan_vertices(mesh, &incidence)
        );
        for (&key, old) in &old_facets {
            let slot = candidate.facet_index[&key];
            assert_eq!(
                candidate
                    .facet_faces(slot)
                    .map(|f| f as usize)
                    .collect::<Vec<_>>(),
                old.as_slice()
            );
        }
        for (slot, edge) in candidate.edges.iter().enumerate() {
            let old = super::super::active_edge(
                edge.low,
                edge.high,
                &triangles,
                &incidence,
                mesh.triangle_materials(),
            )
            .unwrap();
            let expected = match old.class {
                ActiveEdgeClass::Boundary => EdgeClass::Boundary,
                ActiveEdgeClass::Interior => EdgeClass::Interior,
                ActiveEdgeClass::NonManifold => EdgeClass::NonManifold,
                ActiveEdgeClass::OrientationConflict => EdgeClass::OrientationConflict,
            };
            assert_eq!(candidate.active_edge_class(slot as u32), expected);
            assert_eq!(
                candidate
                    .edge_faces(slot as u32)
                    .map(|f| f as usize)
                    .collect::<Vec<_>>(),
                old.triangles.as_slice()
            );
            assert_eq!(edge.flags & MATERIAL_SEAM != 0, old.material_seam);
        }
        let capacity_bytes = candidate.vertices.capacity() * std::mem::size_of::<VertexRow>()
            + candidate.corners.capacity() * std::mem::size_of::<CornerNode>()
            + candidate.faces.capacity() * std::mem::size_of::<FaceLink>()
            + candidate.edges.capacity() * std::mem::size_of::<EdgeBucket>()
            + candidate.facets.capacity() * std::mem::size_of::<FacetBucket>();
        eprintln!(
            "shared-topology logical record capacities: faces={} record_vec_capacity_bytes={} edge_directory_capacity={} facet_directory_capacity={}; excludes map storage, scratch, source and allocator overhead",
            source.len(),
            capacity_bytes,
            candidate.edge_index.capacity(),
            candidate.facet_index.capacity()
        );
    }

    #[test]
    fn original_incidence_edges_facets_and_fans_match_on_geometric_and_material_sources() {
        for base in [
            crate::primitives::cube(2.0).unwrap(),
            crate::primitives::deformed_sphere(1.0, 24, 12).unwrap(),
            crate::primitives::sheet(2.0).unwrap(),
        ] {
            for material in [
                None,
                Some(vec![7; base.triangle_count()]),
                Some((0..base.triangle_count()).map(|i| (i % 3) as u32).collect()),
            ] {
                let mesh = crate::Mesh::new_with_attributes(
                    base.vertices().to_vec(),
                    base.triangles().to_vec(),
                    crate::MeshAttributes::default(),
                    material,
                )
                .unwrap();
                compare_original(&mesh);
            }
        }
        let mut faces = tetrahedron();
        faces.extend(
            tetrahedron()
                .into_iter()
                .map(|f| f.map(|v| if v == 0 { 0 } else { v + 3 })),
        );
        let mesh = crate::Mesh::new((0..7).map(|i| [i as f32, 0.0, 0.0]).collect(), faces).unwrap();
        compare_original(&mesh);
        let candidate =
            CompactTopology::build(mesh.vertex_count(), mesh.triangles(), None).unwrap();
        assert!(candidate.edges.iter().all(|e| e.directed_uses == 2));
        assert!(candidate.disconnected_fans(mesh.triangles())[0]);
    }

    #[test]
    #[ignore = "root-only original frozen four-input initial topology comparison"]
    fn original_frozen_four_initial_memberships() {
        let directory = std::env::var("PHOTONMESH_SIMPLIFICATION_FIXTURES").unwrap();
        for name in [
            "cube-grid-8",
            "sphere-deformed-24x12",
            "sheet-grid-8",
            "nonmanifold-grid-8",
        ] {
            let bytes = std::fs::read(std::path::Path::new(&directory).join(format!("{name}.sfp")))
                .unwrap();
            assert_eq!(&bytes[..4], b"SFP1");
            let words = bytes[4..]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            let (nv, nf) = (words[0] as usize, words[1] as usize);
            assert_eq!(bytes.len(), 20 + 12 * (nv + nf));
            let vertices = words[4..4 + 3 * nv]
                .chunks_exact(3)
                .map(|p| {
                    [
                        f32::from_bits(p[0]),
                        f32::from_bits(p[1]),
                        f32::from_bits(p[2]),
                    ]
                })
                .collect();
            let faces = words[4 + 3 * nv..]
                .chunks_exact(3)
                .map(|p| [p[0], p[1], p[2]])
                .collect();
            compare_original(&crate::Mesh::new(vertices, faces).unwrap());
        }
    }
    #[test]
    fn layout_and_checked_bounds() {
        assert_eq!(std::mem::size_of::<VertexRow>(), 16);
        assert_eq!(std::mem::size_of::<CornerNode>(), 24);
        assert_eq!(std::mem::size_of::<FaceLink>(), 12);
        assert_eq!(std::mem::size_of::<FacetBucket>(), 24);
        assert_eq!(std::mem::size_of::<EdgeBucket>(), 40);
        assert_eq!(checked_slots(4, 4), Ok(12));
        assert!(checked_slots(4, usize::MAX).is_err());
        assert!(checked_slots(4, NIL as usize / 3 + 1).is_err());
    }
    #[test]
    fn source_order_materials_duplicates_conflicts_and_orphans() {
        let sources = [
            tetrahedron(),
            vec![[0, 1, 2]],
            vec![[0, 1, 2], [1, 0, 2]],
            vec![[0, 1, 2], [0, 1, 2]],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
            vec![[0, 1, 2], [0, 3, 4]],
            vec![],
        ];
        for faces in sources {
            let mats = (0..faces.len()).map(|i| (i % 3) as u32).collect::<Vec<_>>();
            for m in [None, Some(mats.as_slice())] {
                let t = CompactTopology::build(6, &faces, m).unwrap();
                verify(&t, &faces, m);
                assert_eq!(t.vertices[5].degree, 0);
            }
        }
    }
    #[test]
    fn deterministic_permutations_and_high_valence_have_no_fixed_cutoff() {
        let mut faces = (1..100_u32)
            .map(|i| [0, i, if i == 99 { 1 } else { i + 1 }])
            .collect::<Vec<_>>();
        for shift in 0..16 {
            faces.rotate_left(shift);
            for (i, f) in faces.iter_mut().enumerate() {
                if i % 3 == 0 {
                    f.swap(0, 1);
                }
            }
            let t = CompactTopology::build(101, &faces, None).unwrap();
            verify(&t, &faces, None);
            assert_eq!(t.vertices[0].degree, 99);
        }
    }
    #[test]
    fn repeated_indices_and_bad_inputs_are_explicit_private_admission_errors() {
        assert!(matches!(
            CompactTopology::build(3, &[[0, 0, 1]], None),
            Err(AdmissionError::RepeatedIndices)
        ));
        assert!(matches!(
            CompactTopology::build(3, &[[0, 1, 3]], None),
            Err(AdmissionError::InvalidIndex)
        ));
        assert!(matches!(
            CompactTopology::build(3, &[[0, 1, 2]], Some(&[])),
            Err(AdmissionError::MaterialLength)
        ));
    }
    #[test]
    fn independent_guard_detects_corrupt_links_counts_and_materials() {
        for fault in 0..8 {
            let source = tetrahedron();
            let mut t = CompactTopology::build(4, &source, Some(&[0; 4])).unwrap();
            match fault {
                0 => t.corners[t.vertices[0].head as usize].vertex_prev = 0,
                1 => t.edges[0].directed_uses += 1,
                2 => t.edges[0].flags ^= MATERIAL_SEAM,
                3 => t.faces[0].bucket = NIL,
                4 => {
                    let row = t.vertices[0];
                    t.corners[row.tail as usize].vertex_next = row.head;
                }
                5 => {
                    let edge = t.edges[0];
                    t.corners[edge.tail as usize].edge_next = edge.head;
                }
                6 => {
                    let bucket = t.facets[0];
                    t.faces[bucket.tail as usize].next = bucket.head;
                }
                _ => t.edges[0].direction_balance += 2,
            }
            assert!(std::panic::catch_unwind(|| verify(&t, &source, Some(&[0; 4]))).is_err());
        }
    }
}
