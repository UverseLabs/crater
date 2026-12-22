use crate::fast_hash::{FastMap, fast_map_with_capacity, unordered_edge_key};
use crate::{Error, Mesh, MeshAttributes, MeshFingerprint, Result};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
// Below this crossover the compact counting pass is faster than allocating
// atomic parents and scheduling the parallel incidence scan.
const PARALLEL_COMPONENT_THRESHOLD: usize = 65_536;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const LINEAR_EDGE_BUCKET_LIMIT: usize = 32;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
const PARALLEL_EDGE_FILL_PARTITIONS: usize = 16;

/// The topological relation used to join triangles into components.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComponentConnectivity {
    /// Triangles belong to the same component when they share a complete edge.
    /// This is the conventional surface-shell definition and does not merge
    /// shells that only touch at one vertex.
    #[default]
    Edge,
    /// Triangles belong to the same component when they share any vertex.
    Vertex,
}

/// Deterministic connected-component labels over every triangle in a mesh.
///
/// Non-manifold edges join all of their incident triangles. Open boundaries,
/// coincident facets, disconnected shells, and degenerate facets are retained;
/// analysis never edits or repairs the input. Component IDs are assigned by the
/// lowest source-triangle index in each component.
#[derive(Clone, Debug)]
pub struct MeshComponents {
    mesh: Mesh,
    source_fingerprint: MeshFingerprint,
    connectivity: ComponentConnectivity,
    triangle_components: Vec<u32>,
    triangle_counts: Vec<usize>,
}

impl MeshComponents {
    pub fn analyze(mesh: &Mesh, connectivity: ComponentConnectivity) -> Self {
        let (triangle_components, triangle_counts) = Self::labels(mesh, connectivity);
        Self::from_labels(mesh, connectivity, triangle_components, triangle_counts)
    }

    /// The labels and per-component triangle counts of [`Self::analyze`],
    /// without the sidecar's mesh copy and fingerprint.
    pub(crate) fn labels(mesh: &Mesh, connectivity: ComponentConnectivity) -> (Vec<u32>, Vec<usize>) {
        let mut sets = DisjointSets::for_analysis(mesh.triangle_count(), connectivity);
        let known_connected = match connectivity {
            ComponentConnectivity::Vertex => {
                connect_shared_vertices(mesh, &mut sets);
                false
            }
            ComponentConnectivity::Edge => connect_shared_edges(mesh, &mut sets),
        };

        if known_connected {
            return (vec![0; mesh.triangle_count()], vec![mesh.triangle_count()]);
        }

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if connectivity == ComponentConnectivity::Edge
            && mesh.triangle_count() >= PARALLEL_COMPONENT_THRESHOLD
            && let Some(&root) = sets.parent.first()
            && sets.parent.par_iter().all(|&parent| parent == root)
        {
            return (vec![0; mesh.triangle_count()], vec![mesh.triangle_count()]);
        }

        let mut root_components = vec![u32::MAX; mesh.triangle_count()];
        let mut triangle_components = Vec::with_capacity(mesh.triangle_count());
        let mut triangle_counts = Vec::new();
        for triangle in 0..mesh.triangle_count() {
            let root = sets.find(triangle as u32);
            let slot = &mut root_components[root as usize];
            let component = if *slot != u32::MAX {
                *slot
            } else {
                let component = triangle_counts.len() as u32;
                *slot = component;
                triangle_counts.push(0);
                component
            };
            triangle_components.push(component);
            triangle_counts[component as usize] += 1;
        }

        (triangle_components, triangle_counts)
    }

    pub(crate) fn from_triangle_labels(
        mesh: &Mesh,
        connectivity: ComponentConnectivity,
        triangle_components: Vec<u32>,
    ) -> Self {
        debug_assert_eq!(triangle_components.len(), mesh.triangle_count());
        let component_count = triangle_components
            .iter()
            .copied()
            .max()
            .map_or(0, |component| component as usize + 1);
        let mut triangle_counts = vec![0; component_count];
        for &component in &triangle_components {
            triangle_counts[component as usize] += 1;
        }
        Self::from_labels(mesh, connectivity, triangle_components, triangle_counts)
    }

    fn from_labels(
        mesh: &Mesh,
        connectivity: ComponentConnectivity,
        triangle_components: Vec<u32>,
        triangle_counts: Vec<usize>,
    ) -> Self {
        Self {
            mesh: mesh.clone(),
            source_fingerprint: mesh.fingerprint(),
            connectivity,
            triangle_components,
            triangle_counts,
        }
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub const fn source_fingerprint(&self) -> MeshFingerprint {
        self.source_fingerprint
    }

    pub const fn connectivity(&self) -> ComponentConnectivity {
        self.connectivity
    }

    pub fn component_count(&self) -> usize {
        self.triangle_counts.len()
    }

    pub fn triangle_components(&self) -> &[u32] {
        &self.triangle_components
    }

    pub fn triangle_count(&self, component: usize) -> Option<usize> {
        self.triangle_counts.get(component).copied()
    }

    pub fn largest_component(&self) -> usize {
        self.triangle_counts
            .iter()
            .enumerate()
            .max_by_key(|&(component, &count)| (count, std::cmp::Reverse(component)))
            .map_or(0, |(component, _)| component)
    }

    pub fn triangle_indices(&self, component: usize) -> impl Iterator<Item = u32> + use<'_> {
        self.triangle_components
            .iter()
            .enumerate()
            .filter_map(move |(triangle, &label)| {
                (label as usize == component).then_some(triangle as u32)
            })
    }

    /// Extracts one component, retaining per-vertex attributes and triangle
    /// materials. Vertices not referenced by that component are intentionally
    /// omitted; shared vertices are duplicated when edge-connected shells only
    /// touch at a point.
    pub fn component_mesh(&self, component: usize) -> Result<Mesh> {
        if component >= self.component_count() {
            return Err(Error::InvalidComponent {
                index: component,
                count: self.component_count(),
            });
        }
        if self.component_count() == 1 {
            return Ok(self.mesh.clone());
        }
        let triangles = self.triangle_indices(component).collect::<Vec<_>>();
        extract_triangles(&self.mesh, &triangles)
    }

    /// Materializes every component in deterministic component order.
    pub fn split(&self) -> Result<Vec<Mesh>> {
        if self.component_count() == 1 {
            return Ok(vec![self.mesh.clone()]);
        }
        let mut grouped = self
            .triangle_counts
            .iter()
            .map(|&count| Vec::with_capacity(count))
            .collect::<Vec<_>>();
        for (triangle, &component) in self.triangle_components.iter().enumerate() {
            grouped[component as usize].push(triangle as u32);
        }
        grouped
            .iter()
            .map(|triangles| extract_triangles(&self.mesh, triangles))
            .collect()
    }
}

impl Mesh {
    pub fn connected_components(&self, connectivity: ComponentConnectivity) -> MeshComponents {
        MeshComponents::analyze(self, connectivity)
    }
}

fn connect_shared_vertices(mesh: &Mesh, sets: &mut DisjointSets) {
    let mut first_incident = vec![u32::MAX; mesh.vertex_count()];
    for (triangle, indices) in mesh.triangles().iter().enumerate() {
        for &vertex in indices {
            let owner = &mut first_incident[vertex as usize];
            if *owner == u32::MAX {
                *owner = triangle as u32;
            } else {
                sets.union(triangle as u32, *owner);
            }
        }
    }
}

fn connect_shared_edges(mesh: &Mesh, sets: &mut DisjointSets) -> bool {
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
    if mesh.triangle_count() >= PARALLEL_COMPONENT_THRESHOLD {
        return connect_shared_edges_parallel(mesh, sets);
    }
    connect_shared_edges_sequential(mesh, sets)
}

fn connect_shared_edges_sequential(mesh: &Mesh, sets: &mut DisjointSets) -> bool {
    if mesh.vertex_count() <= mesh.triangle_count().saturating_mul(2) {
        return connect_shared_edges_counting(mesh, sets);
    }

    let mut first_incident = crate::fast_hash::u64_map_with_capacity(mesh.triangle_count() * 3);
    let mut successful_unions = 0_usize;
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        for (start, end) in [(a, b), (b, c), (c, a)] {
            // A repeated vertex is not a topological edge. The degenerate
            // triangle remains present and may still connect through another
            // valid edge.
            if start == end {
                continue;
            }
            let edge = unordered_edge_key(start, end);
            match first_incident.entry(edge) {
                std::collections::hash_map::Entry::Occupied(owner) => {
                    successful_unions += usize::from(sets.union(triangle as u32, *owner.get()));
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(triangle as u32);
                }
            }
        }
    }
    successful_unions == mesh.triangle_count().saturating_sub(1)
}

fn connect_shared_edges_counting(mesh: &Mesh, sets: &mut DisjointSets) -> bool {
    let mut counts = vec![0_usize; mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        for (start, end) in [(a, b), (b, c), (c, a)] {
            if start != end {
                counts[start.min(end) as usize] += 1;
            }
        }
    }

    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0_usize);
    for count in counts {
        offsets.push(offsets.last().copied().unwrap_or(0).saturating_add(count));
    }
    let mut cursors = offsets[..mesh.vertex_count()].to_vec();
    let mut incidents = vec![0_u64; offsets.last().copied().unwrap_or(0)];
    let connected_prefix = if mesh.triangle_count() <= 4_096 && mesh.vertex_count() <= incidents.len() {
        edge_connected_prefix(mesh, &mut incidents[..mesh.vertex_count()])
    } else {
        0
    };
    if connected_prefix == mesh.triangle_count() {
        return true;
    }

    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        for (start, end) in [(a, b), (b, c), (c, a)] {
            if start == end {
                continue;
            }
            let low = start.min(end) as usize;
            let high = start.max(end);
            incidents[cursors[low]] = (u64::from(high) << u32::BITS) | triangle as u64;
            cursors[low] += 1;
        }
    }

    // Checking a lower-vertex bucket for already joined faces only pays off
    // when the known prefix covers at least one incidence per bucket on average.
    let unions = if connected_prefix > 1 && connected_prefix * 3 >= mesh.vertex_count() {
        sets.parent[..connected_prefix].fill(0);
        join_counted_edges::<true>(sets, &offsets, &incidents, connected_prefix as u32)
    } else {
        join_counted_edges::<false>(sets, &offsets, &incidents, 0)
    };
    unions == mesh.triangle_count().saturating_sub(1)
}

fn join_counted_edges<const HAS_PREFIX: bool>(
    sets: &mut DisjointSets,
    offsets: &[usize],
    incidents: &[u64],
    prefix: u32,
) -> usize {
    let mut successful_unions = prefix.saturating_sub(1) as usize;
    for ends in offsets.windows(2) {
        let bucket = &incidents[ends[0]..ends[1]];
        // Bucket insertion preserved triangle order. Known incidences remain
        // available as matching owners for every unresolved source face.
        let first = if HAS_PREFIX {
            bucket.partition_point(|&incident| (incident as u32) < prefix)
        } else {
            0
        };
        for (index, &incident) in bucket.iter().enumerate().skip(first) {
            let high = incident >> u32::BITS;
            if let Some(owner) = bucket[..index]
                .iter()
                .find_map(|&prior| ((prior >> u32::BITS) == high).then_some(prior as u32))
            {
                successful_unions += usize::from(sets.union(owner, incident as u32));
            }
        }
    }
    successful_unions
}

// A shared edge with distinct vertex IDs joins the next face to the prefix.
// Two recent opposite endpoints per lower vertex suffice to prove some
// connections. The ordinary incidence scan resolves all remaining faces.
fn edge_connected_prefix(mesh: &Mesh, recent: &mut [u64]) -> usize {
    for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
        if a == b || b == c || c == a {
            return triangle;
        }
        let edges = [(a, b), (b, c), (c, a)].map(|(a, b)| (a.min(b) as usize, a.max(b)));
        if triangle != 0
            && !edges.iter().any(|&(low, high)| {
                let pair = recent[low];
                pair as u32 == high || (pair >> u32::BITS) as u32 == high
            })
        {
            return triangle;
        }
        // Distinct endpoints imply high > 0, so zero denotes an empty slot.
        for (low, high) in edges {
            recent[low] = (recent[low] << u32::BITS) | u64::from(high);
        }
    }
    mesh.triangle_count()
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn connect_shared_edges_parallel(mesh: &Mesh, sets: &mut DisjointSets) -> bool {
    // Counting-sort incidences by their lower vertex. Typical manifold buckets
    // are tiny, so matching the upper vertex is a cache-local linear scan. A
    // guarded sort retains O(n log n) behavior for pathological high-valence
    // or non-manifold buckets instead of allowing quadratic work.
    let mut counts = vec![0_usize; mesh.vertex_count()];
    for &[a, b, c] in mesh.triangles() {
        for (start, end) in [(a, b), (b, c), (c, a)] {
            if start != end {
                counts[start.min(end) as usize] += 1;
            }
        }
    }
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0_usize);
    for count in counts {
        offsets.push(offsets.last().copied().unwrap_or(0).saturating_add(count));
    }
    let mut incidents = vec![0_u64; offsets.last().copied().unwrap_or(0)];
    fill_edge_incidents_parallel(mesh, &offsets, &mut incidents);

    let parents = (0..mesh.triangle_count() as u32)
        .map(AtomicU32::new)
        .collect::<Vec<_>>();
    let successful_unions = (0..mesh.vertex_count())
        .into_par_iter()
        .map(|low| {
            let mut successful_unions = 0_usize;
            let bucket = &incidents[offsets[low]..offsets[low + 1]];
            if bucket.len() <= LINEAR_EDGE_BUCKET_LIMIT {
                for (index, &incident) in bucket.iter().enumerate() {
                    let high = incident >> u32::BITS;
                    if let Some(owner) = bucket[..index]
                        .iter()
                        .find_map(|&prior| ((prior >> u32::BITS) == high).then_some(prior as u32))
                        && atomic_union(&parents, owner, incident as u32)
                    {
                        successful_unions += 1;
                    }
                }
            } else {
                let mut sorted = bucket.to_vec();
                sorted.sort_unstable();
                let mut owner = None;
                for incident in sorted {
                    let high = incident >> u32::BITS;
                    if let Some((owner_high, owner_triangle)) = owner
                        && owner_high == high
                    {
                        successful_unions +=
                            usize::from(atomic_union(&parents, owner_triangle, incident as u32));
                        continue;
                    }
                    owner = Some((high, incident as u32));
                }
            }
            successful_unions
        })
        .sum::<usize>();
    if successful_unions == mesh.triangle_count().saturating_sub(1) {
        true
    } else {
        sets.parent = (0..parents.len() as u32)
            .into_par_iter()
            .map(|triangle| atomic_find(&parents, triangle))
            .collect();
        false
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn fill_edge_incidents_parallel(mesh: &Mesh, offsets: &[usize], incidents: &mut [u64]) {
    let vertex_count = mesh.vertex_count();
    let partition_count = rayon::current_num_threads()
        .min(PARALLEL_EDGE_FILL_PARTITIONS)
        .min(vertex_count.max(1));
    let total_incidents = incidents.len();
    let mut boundaries = Vec::with_capacity(partition_count + 1);
    boundaries.push(0_usize);
    for partition in 1..partition_count {
        let target = total_incidents.saturating_mul(partition) / partition_count;
        let boundary = offsets
            .partition_point(|&offset| offset < target)
            .min(vertex_count);
        if boundary > *boundaries.last().unwrap_or(&0) {
            boundaries.push(boundary);
        }
    }
    if boundaries.last().copied() != Some(vertex_count) {
        boundaries.push(vertex_count);
    }

    let mut remaining = incidents;
    let mut base_offset = 0_usize;
    let mut partitions = Vec::with_capacity(boundaries.len().saturating_sub(1));
    for window in boundaries.windows(2) {
        let start = window[0];
        let end = window[1];
        let end_offset = offsets[end];
        debug_assert_eq!(offsets[start], base_offset);
        let (partition, tail) = remaining.split_at_mut(end_offset - base_offset);
        partitions.push((start, end, base_offset, partition));
        remaining = tail;
        base_offset = end_offset;
    }
    debug_assert!(remaining.is_empty());

    partitions
        .into_par_iter()
        .for_each(|(start, end, base_offset, incidents)| {
            let mut cursors = offsets[start..end]
                .iter()
                .map(|&offset| offset - base_offset)
                .collect::<Vec<_>>();
            for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
                for (edge_start, edge_end) in [(a, b), (b, c), (c, a)] {
                    if edge_start == edge_end {
                        continue;
                    }
                    let low = edge_start.min(edge_end) as usize;
                    if low < start || low >= end {
                        continue;
                    }
                    let high = edge_start.max(edge_end);
                    let cursor = &mut cursors[low - start];
                    incidents[*cursor] = (u64::from(high) << u32::BITS) | triangle as u64;
                    *cursor += 1;
                }
            }
        });
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn atomic_find(parents: &[AtomicU32], mut value: u32) -> u32 {
    loop {
        let parent = parents[value as usize].load(AtomicOrdering::Relaxed);
        if parent == value {
            return value;
        }
        let grandparent = parents[parent as usize].load(AtomicOrdering::Relaxed);
        let _ = parents[value as usize].compare_exchange_weak(
            parent,
            grandparent,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        );
        value = parent;
    }
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
fn atomic_union(parents: &[AtomicU32], left: u32, right: u32) -> bool {
    loop {
        let left = atomic_find(parents, left);
        let right = atomic_find(parents, right);
        if left == right {
            return false;
        }
        let (lower, higher) = if left < right {
            (left, right)
        } else {
            (right, left)
        };
        if parents[higher as usize]
            .compare_exchange(
                higher,
                lower,
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
            )
            .is_ok()
        {
            return true;
        }
    }
}

fn extract_triangles(mesh: &Mesh, source_triangles: &[u32]) -> Result<Mesh> {
    let mut vertex_remap: FastMap<u32, u32> =
        fast_map_with_capacity(source_triangles.len().saturating_mul(3));
    let mut vertices = Vec::new();
    let mut triangles = Vec::with_capacity(source_triangles.len());
    let source_attributes = mesh.attributes();
    let mut attributes = MeshAttributes {
        normals: source_attributes.normals.as_ref().map(|_| Vec::new()),
        tangents: source_attributes.tangents.as_ref().map(|_| Vec::new()),
        tex_coords_0: source_attributes.tex_coords_0.as_ref().map(|_| Vec::new()),
        colors_0: source_attributes.colors_0.as_ref().map(|_| Vec::new()),
    };
    let mut triangle_materials = mesh
        .triangle_materials()
        .map(|_| Vec::with_capacity(source_triangles.len()));

    for &source_triangle in source_triangles {
        let source_indices = mesh.triangles()[source_triangle as usize];
        let mut target_indices = [0; 3];
        for (corner, &source_vertex) in source_indices.iter().enumerate() {
            target_indices[corner] = if let Some(&target_vertex) = vertex_remap.get(&source_vertex)
            {
                target_vertex
            } else {
                let target_vertex = vertices.len() as u32;
                vertex_remap.insert(source_vertex, target_vertex);
                vertices.push(mesh.vertices()[source_vertex as usize]);
                if let (Some(source), Some(target)) =
                    (&source_attributes.normals, &mut attributes.normals)
                {
                    target.push(source[source_vertex as usize]);
                }
                if let (Some(source), Some(target)) =
                    (&source_attributes.tangents, &mut attributes.tangents)
                {
                    target.push(source[source_vertex as usize]);
                }
                if let (Some(source), Some(target)) = (
                    &source_attributes.tex_coords_0,
                    &mut attributes.tex_coords_0,
                ) {
                    target.push(source[source_vertex as usize]);
                }
                if let (Some(source), Some(target)) =
                    (&source_attributes.colors_0, &mut attributes.colors_0)
                {
                    target.push(source[source_vertex as usize]);
                }
                target_vertex
            };
        }
        triangles.push(target_indices);
        if let (Some(source), Some(target)) = (mesh.triangle_materials(), &mut triangle_materials) {
            target.push(source[source_triangle as usize]);
        }
    }

    Mesh::new_with_attributes(vertices, triangles, attributes, triangle_materials)
}

struct DisjointSets {
    parent: Vec<u32>,
}

impl DisjointSets {
    fn for_analysis(count: usize, connectivity: ComponentConnectivity) -> Self {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if connectivity == ComponentConnectivity::Edge && count >= PARALLEL_COMPONENT_THRESHOLD {
            // The parallel edge path builds atomic parents directly and then
            // materializes their compressed roots. Avoid initializing a
            // throwaway ordinary parent array first.
            return Self { parent: Vec::new() };
        }
        Self::new(count)
    }

    fn new(count: usize) -> Self {
        Self {
            parent: (0..count as u32).collect(),
        }
    }

    fn find(&mut self, mut value: u32) -> u32 {
        let mut root = value;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[value as usize] != value {
            let next = self.parent[value as usize];
            self.parent[value as usize] = root;
            value = next;
        }
        root
    }

    fn union(&mut self, left: u32, right: u32) -> bool {
        let left = self.find(left);
        let right = self.find(right);
        if left == right {
            return false;
        }
        let (lower, higher) = if left < right {
            (left, right)
        } else {
            (right, left)
        };
        self.parent[higher as usize] = lower;
        true
    }
}
