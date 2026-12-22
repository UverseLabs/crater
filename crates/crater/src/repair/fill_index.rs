// Incremental exact certificate of planar hole caps.
//
// A cap only adds triangles on the vertices of its loop, so every global
// count its certificate compares (boundary, non-manifold and orientation
// edges, exact-degenerate and duplicate facets, disconnected vertex fans)
// changes only on the cap's own edges, facets and vertices. The index keeps
// those counts for the current state and evaluates a cap from its local
// neighborhood, with the same classification rules as the whole-mesh
// diagnosis, instead of diagnosing the whole candidate mesh.

use std::collections::{HashMap, HashSet};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::{PositionKey, collinear3, position_key};

/// A seeded multiply-rotate hasher for the position set of the loop
/// vertices: one lookup per corner of every triangle makes the default
/// hasher the cost of the local index. The seed is random per set.
#[derive(Clone)]
pub(super) struct PositionHashBuilder(u64);

impl PositionHashBuilder {
    pub(super) fn new() -> Self {
        use std::hash::{BuildHasher, Hasher};
        let mut seeder = std::collections::hash_map::RandomState::new().build_hasher();
        seeder.write_u64(0x5245_5041_4952_4649);
        Self(seeder.finish() | 1)
    }
}

impl std::hash::BuildHasher for PositionHashBuilder {
    type Hasher = PositionHasher;

    fn build_hasher(&self) -> PositionHasher {
        PositionHasher(self.0)
    }
}

pub(super) struct PositionHasher(u64);

impl PositionHasher {
    fn mix(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(23) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl std::hash::Hasher for PositionHasher {
    fn finish(&self) -> u64 {
        let value = self.0;
        (value ^ (value >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (value >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(4);
        for chunk in &mut chunks {
            self.mix(u64::from(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])));
        }
        for &byte in chunks.remainder() {
            self.mix(u64::from(byte));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.mix(u64::from(value));
    }

    fn write_usize(&mut self, value: usize) {
        self.mix(value as u64);
    }
}

pub(super) fn edge_key(from: u32, to: u32) -> u64 {
    let (low, high) = if from < to { (from, to) } else { (to, from) };
    u64::from(low) << 32 | u64::from(high)
}

pub(super) fn direction(from: u32, to: u32) -> i32 {
    if from < to { 1 } else { -1 }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct EdgeState {
    pub(super) count: u32,
    pub(super) balance: i32,
}

/// Boundary, orientation-conflict and non-manifold indicator of one edge,
/// as in `TopologyReport`.
pub(super) fn edge_class(state: EdgeState) -> [usize; 3] {
    match state.count {
        0 => [0, 0, 0],
        1 => [1, 0, 0],
        2 => [0, usize::from(state.balance != 0), 0],
        _ => [0, 0, 1],
    }
}

/// Canonical (sorted) position class of a facet, as in duplicate diagnosis.
fn facet_class(vertices: &[[f32; 3]], triangle: [u32; 3]) -> [PositionKey; 3] {
    let mut class = triangle.map(|vertex| position_key(vertices[vertex as usize]));
    class.sort_unstable();
    class
}

pub(crate) struct FillIndex {
    edges: Vec<(u64, EdgeState)>,
    added_edges: HashMap<u64, EdgeState>,
    incident_offsets: Vec<usize>,
    incident: Vec<u32>,
    /// The vertex of every entry of `incident`, ascending, when the index
    /// is local (it then replaces `incident_offsets`).
    incident_vertices: Option<Vec<u32>>,
    added_incident: HashMap<u32, Vec<u32>>,
    classes: Vec<[PositionKey; 3]>,
    added_classes: HashSet<[PositionKey; 3]>,
    pub(crate) boundary_edges: usize,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
    /// Over the accepted caps: the disconnected fans of their vertices
    /// before and after each cap.
    fans_before: usize,
    fans_after: usize,
}

/// The local effect of one cap.
pub(crate) struct CapEffect {
    pub(crate) boundary_edges: usize,
    pub(crate) certified: bool,
    edges: Vec<(u64, EdgeState)>,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
    fans_before: usize,
    fans_after: usize,
}

impl FillIndex {
    pub(crate) fn new(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let uses = |&[a, b, c]: &[u32; 3]| {
            [(a, b), (b, c), (c, a)].map(|(from, to)| (edge_key(from, to), direction(from, to)))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut events: Vec<(u64, i32)> = triangles.par_iter().flat_map_iter(uses).collect();
        #[cfg(target_arch = "wasm32")]
        let mut events: Vec<(u64, i32)> = triangles.iter().flat_map(uses).collect();
        #[cfg(not(target_arch = "wasm32"))]
        events.par_sort_unstable_by_key(|event| event.0);
        #[cfg(target_arch = "wasm32")]
        events.sort_unstable_by_key(|event| event.0);
        let mut edges: Vec<(u64, EdgeState)> = Vec::with_capacity(events.len() / 2 + 1);
        for (key, step) in events {
            match edges.last_mut() {
                Some((last, state)) if *last == key => {
                    state.count += 1;
                    state.balance += step;
                }
                _ => edges.push((
                    key,
                    EdgeState {
                        count: 1,
                        balance: step,
                    },
                )),
            }
        }
        let mut totals = [0usize; 3];
        for &(_, state) in &edges {
            let class = edge_class(state);
            for (total, value) in totals.iter_mut().zip(class) {
                *total += value;
            }
        }
        let mut incident_offsets = vec![0usize; vertices.len() + 1];
        for triangle in triangles {
            for &vertex in triangle {
                incident_offsets[vertex as usize + 1] += 1;
            }
        }
        for vertex in 0..vertices.len() {
            incident_offsets[vertex + 1] += incident_offsets[vertex];
        }
        let mut fill = incident_offsets.clone();
        let mut incident = vec![0u32; incident_offsets[vertices.len()]];
        for (index, triangle) in triangles.iter().enumerate() {
            for &vertex in triangle {
                incident[fill[vertex as usize]] = index as u32;
                fill[vertex as usize] += 1;
            }
        }
        let class = |triangle: &[u32; 3]| facet_class(vertices, *triangle);
        #[cfg(not(target_arch = "wasm32"))]
        let mut classes: Vec<[PositionKey; 3]> = triangles.par_iter().map(class).collect();
        #[cfg(target_arch = "wasm32")]
        let mut classes: Vec<[PositionKey; 3]> = triangles.iter().map(class).collect();
        #[cfg(not(target_arch = "wasm32"))]
        classes.par_sort_unstable();
        #[cfg(target_arch = "wasm32")]
        classes.sort_unstable();
        Self {
            edges,
            added_edges: HashMap::new(),
            incident_offsets,
            incident,
            incident_vertices: None,
            added_incident: HashMap::new(),
            classes,
            added_classes: HashSet::new(),
            boundary_edges: totals[0],
            orientation_conflicts: totals[1],
            non_manifold_edges: totals[2],
            fans_before: 0,
            fans_after: 0,
        }
    }

    /// The index restricted to the vertices of `loops`, with the whole-mesh
    /// edge totals `[boundary, orientation conflicts, non-manifold]` of a
    /// diagnosis of the same triangles. Every query of the hole fill (edges
    /// between loop vertices, triangles around loop vertices, facets whose
    /// corners sit at loop-vertex positions) answers as in [`Self::new`].
    pub(crate) fn local(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        loops: &[super::BoundaryLoop],
        totals: [usize; 3],
    ) -> Self {
        let mut member = vec![false; vertices.len()];
        let mut positions = HashSet::with_hasher(PositionHashBuilder::new());
        for boundary in loops {
            for &vertex in &boundary.vertices {
                member[vertex as usize] = true;
                positions.insert(position_key(vertices[vertex as usize]));
            }
        }
        let inside = |vertex: u32| member[vertex as usize];
        // One pass over the triangles, in blocks: the edge uses between
        // loop vertices, the (loop vertex, triangle) corners, and the
        // classes of the facets whose corners all sit at loop-vertex
        // positions (the three keys are tested before they are sorted).
        const BLOCK: usize = 1 << 14;
        type Part = (Vec<(u64, i32)>, Vec<(u32, u32)>, Vec<[PositionKey; 3]>);
        let scan = |(block, chunk): (usize, &[[u32; 3]])| -> Part {
            let mut part: Part = Default::default();
            for (offset, triangle) in chunk.iter().enumerate() {
                let index = (block * BLOCK + offset) as u32;
                let [a, b, c] = *triangle;
                let hit = [inside(a), inside(b), inside(c)];
                if hit[0] || hit[1] || hit[2] {
                    for ((from, to), both) in [
                        ((a, b), hit[0] && hit[1]),
                        ((b, c), hit[1] && hit[2]),
                        ((c, a), hit[2] && hit[0]),
                    ] {
                        if both {
                            part.0.push((edge_key(from, to), direction(from, to)));
                        }
                    }
                    for (vertex, hit) in [a, b, c].into_iter().zip(hit) {
                        if hit {
                            part.1.push((vertex, index));
                        }
                    }
                }
                let mut class = triangle.map(|vertex| position_key(vertices[vertex as usize]));
                if class.iter().all(|key| positions.contains(key)) {
                    class.sort_unstable();
                    part.2.push(class);
                }
            }
            part
        };
        // One block stays on the calling thread (no pool round trip).
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<Part> = if triangles.len() <= BLOCK {
            triangles.chunks(BLOCK).enumerate().map(scan).collect()
        } else {
            triangles.par_chunks(BLOCK).enumerate().map(scan).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<Part> = triangles.chunks(BLOCK).enumerate().map(scan).collect();
        let (mut events, mut pairs, mut classes): Part = Default::default();
        for (part_events, part_pairs, part_classes) in parts {
            events.extend(part_events);
            pairs.extend(part_pairs);
            classes.extend(part_classes);
        }
        events.sort_unstable_by_key(|event| event.0);
        pairs.sort_unstable();
        classes.sort_unstable();
        let mut edges: Vec<(u64, EdgeState)> = Vec::with_capacity(events.len() / 2 + 1);
        for (key, step) in events {
            match edges.last_mut() {
                Some((last, state)) if *last == key => {
                    state.count += 1;
                    state.balance += step;
                }
                _ => edges.push((
                    key,
                    EdgeState {
                        count: 1,
                        balance: step,
                    },
                )),
            }
        }
        Self {
            edges,
            added_edges: HashMap::new(),
            incident_offsets: Vec::new(),
            incident: pairs.iter().map(|&(_, triangle)| triangle).collect(),
            incident_vertices: Some(pairs.iter().map(|&(vertex, _)| vertex).collect()),
            added_incident: HashMap::new(),
            classes,
            added_classes: HashSet::new(),
            boundary_edges: totals[0],
            orientation_conflicts: totals[1],
            non_manifold_edges: totals[2],
            fans_before: 0,
            fans_after: 0,
        }
    }

    fn edge(&self, key: u64) -> EdgeState {
        let base = self
            .edges
            .binary_search_by_key(&key, |edge| edge.0)
            .map_or(EdgeState::default(), |index| self.edges[index].1);
        let added = self.added_edges.get(&key).copied().unwrap_or_default();
        EdgeState {
            count: base.count + added.count,
            balance: base.balance + added.balance,
        }
    }

    /// Whether any current triangle uses the undirected edge.
    pub(crate) fn occupied(&self, a: u32, b: u32) -> bool {
        self.edge(edge_key(a, b)).count != 0
    }

    fn has_class(&self, class: &[PositionKey; 3]) -> bool {
        self.classes.binary_search(class).is_ok() || self.added_classes.contains(class)
    }

    fn incident_of(&self, vertex: u32) -> impl Iterator<Item = u32> + '_ {
        let range = match &self.incident_vertices {
            Some(column) => {
                column.partition_point(|&other| other < vertex)
                    ..column.partition_point(|&other| other <= vertex)
            }
            None => self.incident_offsets[vertex as usize]..self.incident_offsets[vertex as usize + 1],
        };
        self.incident[range]
            .iter()
            .copied()
            .chain(self.added_incident.get(&vertex).into_iter().flatten().copied())
    }

    /// Whether the triangles around `vertex` (plus `extra`, numbered from
    /// `first_extra`) form more than one fan, as in
    /// `disconnected_vertex_fans`.
    fn fan_disconnected(
        &self,
        vertex: u32,
        triangles: &[[u32; 3]],
        extra: &[[u32; 3]],
        first_extra: u32,
    ) -> bool {
        let mut members: Vec<u32> = self.incident_of(vertex).collect();
        for (offset, triangle) in extra.iter().enumerate() {
            if triangle.contains(&vertex) {
                members.push(first_extra + offset as u32);
            }
        }
        members.sort_unstable();
        members.dedup();
        if members.len() <= 1 {
            return false;
        }
        let corners = |triangle: u32| {
            let index = triangle as usize;
            if index < triangles.len() {
                triangles[index]
            } else {
                extra[index - triangles.len()]
            }
        };
        let mut reached = vec![false; members.len()];
        reached[0] = true;
        let mut stack = vec![0usize];
        let mut count = 1;
        while let Some(member) = stack.pop() {
            let current = corners(members[member]);
            for (other, seen) in reached.iter_mut().enumerate() {
                if *seen {
                    continue;
                }
                let candidate = corners(members[other]);
                let shares = current
                    .iter()
                    .any(|&corner| corner != vertex && candidate.contains(&corner));
                if shares {
                    *seen = true;
                    count += 1;
                    stack.push(other);
                }
            }
        }
        count != members.len()
    }

    /// The boundary count after adding `cap` to `triangles`, and whether the
    /// cap passes the certificate (exact boundary reduction by
    /// `loop_length` and no regression of any other count).
    pub(crate) fn evaluate(
        &self,
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        cap: &[[u32; 3]],
        loop_length: usize,
    ) -> CapEffect {
        let mut deltas: Vec<(u64, EdgeState)> = Vec::new();
        for &[a, b, c] in cap {
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let key = edge_key(from, to);
                match deltas.iter_mut().find(|delta| delta.0 == key) {
                    Some((_, state)) => {
                        state.count += 1;
                        state.balance += direction(from, to);
                    }
                    None => deltas.push((
                        key,
                        EdgeState {
                            count: 1,
                            balance: direction(from, to),
                        },
                    )),
                }
            }
        }
        let mut before = [0usize; 3];
        let mut after = [0usize; 3];
        for &(key, delta) in &deltas {
            let state = self.edge(key);
            let next = EdgeState {
                count: state.count + delta.count,
                balance: state.balance + delta.balance,
            };
            for axis in 0..3 {
                before[axis] += edge_class(state)[axis];
                after[axis] += edge_class(next)[axis];
            }
        }
        let boundary_edges = self.boundary_edges - before[0] + after[0];
        let orientation_conflicts = self.orientation_conflicts - before[1] + after[1];
        let non_manifold_edges = self.non_manifold_edges - before[2] + after[2];
        let mut certified = boundary_edges == self.boundary_edges.saturating_sub(loop_length)
            && non_manifold_edges <= self.non_manifold_edges
            && orientation_conflicts <= self.orientation_conflicts;
        if certified {
            certified = cap.iter().all(|&[a, b, c]| {
                a != b
                    && b != c
                    && c != a
                    && !collinear3(
                        vertices[a as usize].map(f64::from),
                        vertices[b as usize].map(f64::from),
                        vertices[c as usize].map(f64::from),
                    )
            });
        }
        if certified {
            let mut seen = HashSet::new();
            certified = cap.iter().all(|&triangle| {
                let class = facet_class(vertices, triangle);
                !self.has_class(&class) && seen.insert(class)
            });
        }
        let mut fans_before = 0usize;
        let mut fans_after = 0usize;
        if certified {
            let mut cap_vertices: Vec<u32> = cap.iter().flatten().copied().collect();
            cap_vertices.sort_unstable();
            cap_vertices.dedup();
            let first_extra = triangles.len() as u32;
            for &vertex in &cap_vertices {
                fans_before += usize::from(self.fan_disconnected(vertex, triangles, &[], first_extra));
                fans_after += usize::from(self.fan_disconnected(vertex, triangles, cap, first_extra));
            }
            certified = fans_after <= fans_before;
        }
        CapEffect {
            boundary_edges,
            certified,
            edges: deltas,
            non_manifold_edges,
            orientation_conflicts,
            fans_before,
            fans_after,
        }
    }

    /// Records an accepted cap whose triangles start at `first`.
    pub(crate) fn accept(
        &mut self,
        vertices: &[[f32; 3]],
        cap: &[[u32; 3]],
        first: u32,
        effect: CapEffect,
    ) {
        for (key, delta) in effect.edges {
            let state = self.added_edges.entry(key).or_default();
            state.count += delta.count;
            state.balance += delta.balance;
        }
        for (offset, triangle) in cap.iter().enumerate() {
            let index = first + offset as u32;
            let mut corners = *triangle;
            corners.sort_unstable();
            for (position, &vertex) in corners.iter().enumerate() {
                if position == 0 || corners[position - 1] != vertex {
                    self.added_incident.entry(vertex).or_default().push(index);
                }
            }
            self.added_classes.insert(facet_class(vertices, *triangle));
        }
        self.boundary_edges = effect.boundary_edges;
        self.non_manifold_edges = effect.non_manifold_edges;
        self.orientation_conflicts = effect.orientation_conflicts;
        self.fans_before += effect.fans_before;
        self.fans_after += effect.fans_after;
    }

    /// What the index knows of the mesh `triangles` after the accepted caps
    /// (the triangles from `first_cap` on), for the diagnosis after the
    /// fill (see [`super::AppendFacts`]). Its counts were evaluated with the
    /// rules of the whole-mesh diagnosis from the totals of the mesh before
    /// the fill:
    /// - an edge's uses change only by the caps that use it; each cap edge
    ///   was evaluated from its count before the cap (its uses in that mesh
    ///   between loop vertices, plus the earlier caps), so the totals are
    ///   those of the whole mesh;
    /// - a fan changes only at a vertex of a cap (no other triangle gains or
    ///   loses a member, and no corner of an existing triangle changes), and
    ///   each accepted cap counted its vertices' fans before and after it;
    /// - a cap edge left with exactly one use has no use but that cap use:
    ///   it had none before the caps (a boundary edge of the mesh before
    ///   would now have two or more).
    pub(crate) fn append_facts(&self, triangles: &[[u32; 3]], first_cap: usize) -> super::AppendFacts {
        let mut cap_edges: Vec<u64> = self.added_edges.keys().copied().collect();
        cap_edges.sort_unstable();
        let mut cap_uses = Vec::new();
        for (index, &[a, b, c]) in triangles.iter().enumerate().skip(first_cap) {
            for (from, to) in [(a, b), (b, c), (c, a)] {
                if self.edge(edge_key(from, to)).count == 1 {
                    cap_uses.push(super::EdgeEvent {
                        vertices: super::canonical_edge(from, to),
                        triangle: index as u32,
                        from,
                        to,
                    });
                }
            }
        }
        super::AppendFacts {
            appended: triangles.len() - first_cap,
            edge_totals: [self.boundary_edges, self.orientation_conflicts, self.non_manifold_edges],
            fans_before: self.fans_before,
            fans_after: self.fans_after,
            cap_edges,
            cap_uses,
        }
    }
}
