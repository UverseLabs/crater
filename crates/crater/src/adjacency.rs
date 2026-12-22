//! Compact, deterministic adjacency for indexed triangle soups.
//!
//! [`MeshAdjacency`] is a sidecar: it never rewrites, welds, removes, or
//! reorients input geometry. Every triangle corner and every directed edge use
//! is retained, including repeated indices and geometrically degenerate faces.
//! That makes the structure suitable for both manifold algorithms and repair
//! tools that must inspect malformed or non-manifold input verbatim.

use std::error::Error;
use std::fmt;
use std::mem::size_of;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::Mesh;

/// Sentinel used in the packed triangle-neighbor table.
pub const NO_MANIFOLD_NEIGHBOR: u32 = u32::MAX;

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_SORT_THRESHOLD: usize = 32_768;

/// Selects how temporary adjacency events are sorted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AdjacencyBuildStrategy {
    /// Uses parallel sorting for sufficiently large native meshes.
    #[default]
    Auto,
    /// Always uses deterministic single-threaded sorting.
    Sequential,
    /// Requests deterministic parallel sorting on native targets. This is
    /// equivalent to [`Self::Sequential`] on wasm without threads.
    Parallel,
}

/// Failure to represent a mesh with compact 32-bit sidecar indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdjacencyBuildError {
    collection: &'static str,
    count: usize,
}

impl AdjacencyBuildError {
    pub fn collection(self) -> &'static str {
        self.collection
    }

    pub fn count(self) -> usize {
        self.count
    }
}

impl fmt::Display for AdjacencyBuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} count {} exceeds compact adjacency's 32-bit capacity",
            self.collection, self.count
        )
    }
}

impl Error for AdjacencyBuildError {}

/// Direction of one triangle's use of a canonical `[min, max]` edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i8)]
pub enum EdgeDirection {
    /// The directed triangle edge is `min -> max`.
    Forward = 1,
    /// The directed triangle edge is `max -> min`.
    Reverse = -1,
    /// Both endpoints are the same. This is retained as a degenerate use.
    Degenerate = 0,
}

/// A zero-copy view of all triangle uses of one canonical edge.
#[derive(Clone, Copy, Debug)]
pub struct EdgeIncidentFan<'a> {
    edge_index: u32,
    vertices: [u32; 2],
    triangles: &'a [u32],
    packed_uses: &'a [u8],
}

impl<'a> EdgeIncidentFan<'a> {
    pub fn edge_index(self) -> u32 {
        self.edge_index
    }

    pub fn vertices(self) -> [u32; 2] {
        self.vertices
    }

    pub fn len(self) -> usize {
        self.triangles.len()
    }

    pub fn is_empty(self) -> bool {
        self.triangles.is_empty()
    }

    pub fn triangle(self, incident: usize) -> Option<u32> {
        self.triangles.get(incident).copied()
    }

    pub fn local_edge(self, incident: usize) -> Option<u8> {
        self.packed_uses
            .get(incident)
            .copied()
            .map(|packed| packed & 0b11)
    }

    pub fn direction(self, incident: usize) -> Option<EdgeDirection> {
        self.packed_uses
            .get(incident)
            .copied()
            .map(|packed| match packed >> 2 {
                1 => EdgeDirection::Forward,
                2 => EdgeDirection::Reverse,
                _ => EdgeDirection::Degenerate,
            })
    }

    pub fn triangles(self) -> &'a [u32] {
        self.triangles
    }
}

/// One deterministic boundary trail. Closed trails repeat their first vertex
/// at the end, so `vertices().len() == edges().len() + 1` for every trail.
#[derive(Clone, Copy, Debug)]
pub struct BoundaryPath<'a> {
    edges: &'a [u32],
    vertices: &'a [u32],
    closed: bool,
}

impl<'a> BoundaryPath<'a> {
    pub fn edges(self) -> &'a [u32] {
        self.edges
    }

    pub fn vertices(self) -> &'a [u32] {
        self.vertices
    }

    pub fn is_closed(self) -> bool {
        self.closed
    }
}

/// A connected fan of triangles around one vertex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexIncidentFan {
    vertex: u32,
    triangles: Vec<u32>,
}

impl VertexIncidentFan {
    pub fn vertex(&self) -> u32 {
        self.vertex
    }

    pub fn triangles(&self) -> &[u32] {
        &self.triangles
    }
}

/// Counts that explain why the combinatorial Euler result is or is not a
/// valid manifold Euler characteristic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EulerInvalidity {
    pub degenerate_triangles: usize,
    pub non_manifold_edges: usize,
    pub orientation_conflicts: usize,
    pub non_manifold_vertices: usize,
    pub open_boundary_trails: usize,
}

impl EulerInvalidity {
    pub fn is_empty(self) -> bool {
        self == Self::default()
    }
}

/// Explicit interpretation of a reported Euler characteristic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EulerValidity {
    /// A consistently oriented closed two-manifold.
    ClosedManifold,
    /// A consistently oriented two-manifold with the given number of closed
    /// boundary loops.
    ManifoldWithBoundary { boundary_loops: usize },
    /// The arithmetic `V - E + F` remains available, but one or more soup
    /// defects invalidate the manifold interpretation.
    Invalid(EulerInvalidity),
}

/// Combinatorial Euler characteristic with explicit validity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EulerCharacteristic {
    /// Referenced vertices. Unreferenced input vertices are deliberately not
    /// cells in the triangle complex.
    pub vertices: usize,
    pub edges: usize,
    pub faces: usize,
    pub value: i128,
    pub validity: EulerValidity,
}

impl EulerCharacteristic {
    pub fn is_valid_manifold(self) -> bool {
        !matches!(self.validity, EulerValidity::Invalid(_))
    }
}

/// Deterministic logical memory accounting. Builders shrink every retained
/// vector before returning; these values intentionally depend on lengths and
/// element types rather than allocator-specific bookkeeping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdjacencyMemoryStats {
    pub inline_bytes: usize,
    pub edge_tables_bytes: usize,
    pub triangle_tables_bytes: usize,
    pub vertex_tables_bytes: usize,
    pub boundary_tables_bytes: usize,
    pub logical_heap_bytes: usize,
    pub total_logical_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeEvent {
    vertices: [u32; 2],
    triangle: u32,
    local_edge: u8,
    direction: i8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BoundaryPathRecord {
    edge_start: u32,
    edge_len: u32,
    vertex_start: u32,
    vertex_len: u32,
    closed: bool,
}

struct BoundaryPathTables {
    records: Vec<BoundaryPathRecord>,
    edges: Vec<u32>,
    vertices: Vec<u32>,
}

/// Compact CSR topology and adjacency sidecar for a [`Mesh`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshAdjacency {
    vertex_count: usize,
    triangle_count: usize,

    edges: Vec<[u32; 2]>,
    edge_incident_offsets: Vec<u32>,
    edge_incident_triangles: Vec<u32>,
    edge_incident_packed_uses: Vec<u8>,

    triangle_edges: Vec<u32>,
    triangle_manifold_neighbors: Vec<u32>,

    vertex_triangle_offsets: Vec<u32>,
    vertex_triangles: Vec<u32>,
    vertex_fan_counts: Vec<u32>,
    non_manifold_vertices: Vec<u32>,

    boundary_edges: Vec<u32>,
    boundary_paths: Vec<BoundaryPathRecord>,
    boundary_path_edges: Vec<u32>,
    boundary_path_vertices: Vec<u32>,

    referenced_vertex_count: usize,
    degenerate_triangles: usize,
    non_manifold_edges: usize,
    orientation_conflicts: usize,
}

impl MeshAdjacency {
    /// Builds an adjacency sidecar with an automatically selected sort path.
    pub fn build(mesh: &Mesh) -> Result<Self, AdjacencyBuildError> {
        Self::build_with_strategy(mesh, AdjacencyBuildStrategy::Auto)
    }

    /// Builds an adjacency sidecar without changing the input mesh.
    pub fn build_with_strategy(
        mesh: &Mesh,
        strategy: AdjacencyBuildStrategy,
    ) -> Result<Self, AdjacencyBuildError> {
        checked_u32("vertex", mesh.vertex_count())?;
        let vertex_offset_count =
            mesh.vertex_count()
                .checked_add(1)
                .ok_or(AdjacencyBuildError {
                    collection: "vertex offset",
                    count: usize::MAX,
                })?;
        checked_u32("vertex offset", vertex_offset_count)?;
        checked_u32("triangle", mesh.triangle_count())?;
        let corner_count = mesh
            .triangle_count()
            .checked_mul(3)
            .ok_or(AdjacencyBuildError {
                collection: "triangle-corner",
                count: usize::MAX,
            })?;
        checked_u32("triangle-corner", corner_count)?;

        let mut edge_events = Vec::with_capacity(corner_count);
        let mut degenerate_triangles = 0_usize;
        for (triangle_index, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let triangle = triangle_index as u32;
            for (local_edge, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                let vertices = [from.min(to), from.max(to)];
                let direction = if from < to {
                    1
                } else if from > to {
                    -1
                } else {
                    0
                };
                edge_events.push(EdgeEvent {
                    vertices,
                    triangle,
                    local_edge: local_edge as u8,
                    direction,
                });
            }
            degenerate_triangles += usize::from(is_degenerate(mesh, [a, b, c]));
        }

        sort_events(&mut edge_events, strategy);

        let mut edges = Vec::with_capacity(edge_events.len().saturating_div(2));
        let mut edge_incident_offsets = Vec::with_capacity(edges.capacity() + 1);
        let mut edge_incident_triangles = Vec::with_capacity(corner_count);
        let mut edge_incident_packed_uses = Vec::with_capacity(corner_count);
        let mut triangle_edges = vec![0_u32; corner_count];
        let mut triangle_manifold_neighbors = vec![NO_MANIFOLD_NEIGHBOR; corner_count];
        let mut boundary_edges = Vec::new();
        let mut non_manifold_edges = 0_usize;
        let mut orientation_conflicts = 0_usize;
        edge_incident_offsets.push(0);

        let mut event_start = 0_usize;
        while event_start < edge_events.len() {
            let vertices = edge_events[event_start].vertices;
            let mut event_end = event_start + 1;
            while event_end < edge_events.len() && edge_events[event_end].vertices == vertices {
                event_end += 1;
            }
            let edge_index = checked_u32("unique edge", edges.len())?;
            edges.push(vertices);
            for event in &edge_events[event_start..event_end] {
                edge_incident_triangles.push(event.triangle);
                let direction = match event.direction {
                    1 => 1,
                    -1 => 2,
                    _ => 0,
                };
                edge_incident_packed_uses.push(event.local_edge | (direction << 2));
                triangle_edges[event.triangle as usize * 3 + event.local_edge as usize] =
                    edge_index;
            }
            let incidence = event_end - event_start;
            if incidence == 1 {
                boundary_edges.push(edge_index);
            } else if incidence > 2 {
                non_manifold_edges += 1;
            } else {
                let first = edge_events[event_start];
                let second = edge_events[event_start + 1];
                let is_oriented_manifold = vertices[0] != vertices[1]
                    && first.triangle != second.triangle
                    && first.direction == -second.direction;
                if is_oriented_manifold {
                    triangle_manifold_neighbors
                        [first.triangle as usize * 3 + first.local_edge as usize] = second.triangle;
                    triangle_manifold_neighbors
                        [second.triangle as usize * 3 + second.local_edge as usize] =
                        first.triangle;
                } else {
                    orientation_conflicts += 1;
                }
            }
            edge_incident_offsets.push(event_end as u32);
            event_start = event_end;
        }

        let (vertex_triangle_offsets, vertex_triangles, referenced_vertex_count) =
            build_vertex_csr(mesh.vertex_count(), mesh.triangles(), corner_count);
        let boundary_tables = build_boundary_paths(mesh.vertex_count(), &edges, &boundary_edges)?;

        let mut adjacency = Self {
            vertex_count: mesh.vertex_count(),
            triangle_count: mesh.triangle_count(),
            edges,
            edge_incident_offsets,
            edge_incident_triangles,
            edge_incident_packed_uses,
            triangle_edges,
            triangle_manifold_neighbors,
            vertex_triangle_offsets,
            vertex_triangles,
            vertex_fan_counts: vec![0; mesh.vertex_count()],
            non_manifold_vertices: Vec::new(),
            boundary_edges,
            boundary_paths: boundary_tables.records,
            boundary_path_edges: boundary_tables.edges,
            boundary_path_vertices: boundary_tables.vertices,
            referenced_vertex_count,
            degenerate_triangles,
            non_manifold_edges,
            orientation_conflicts,
        };
        adjacency.finish_vertex_fans(strategy);
        adjacency.shrink_to_fit();
        Ok(adjacency)
    }

    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub fn referenced_vertex_count(&self) -> usize {
        self.referenced_vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Canonical `[min, max]` edges in lexicographic order.
    pub fn edges(&self) -> &[[u32; 2]] {
        &self.edges
    }

    pub fn edge_vertices(&self, edge: u32) -> Option<[u32; 2]> {
        self.edges.get(edge as usize).copied()
    }

    pub fn edge_incidents(&self, edge: u32) -> Option<EdgeIncidentFan<'_>> {
        let edge_index = edge as usize;
        let vertices = *self.edges.get(edge_index)?;
        let start = *self.edge_incident_offsets.get(edge_index)? as usize;
        let end = *self.edge_incident_offsets.get(edge_index.checked_add(1)?)? as usize;
        Some(EdgeIncidentFan {
            edge_index: edge,
            vertices,
            triangles: &self.edge_incident_triangles[start..end],
            packed_uses: &self.edge_incident_packed_uses[start..end],
        })
    }

    /// Returns all edge fans with more than two incident triangle uses.
    pub fn non_manifold_edge_fans(&self) -> impl Iterator<Item = EdgeIncidentFan<'_>> {
        (0..self.edges.len() as u32).filter_map(|edge| {
            let fan = self.edge_incidents(edge)?;
            (fan.len() > 2).then_some(fan)
        })
    }

    /// Three edge indices per triangle, in `(a,b), (b,c), (c,a)` order.
    pub fn triangle_edges(&self, triangle: u32) -> Option<&[u32]> {
        packed_triangle_slice(&self.triangle_edges, triangle)
    }

    /// The neighbor across an oriented two-manifold edge. Boundaries,
    /// orientation conflicts, self-edges, and non-manifold fans return `None`.
    pub fn triangle_manifold_neighbor(&self, triangle: u32, local_edge: u8) -> Option<u32> {
        if local_edge >= 3 {
            return None;
        }
        let packed_index = (triangle as usize)
            .checked_mul(3)?
            .checked_add(local_edge as usize)?;
        let neighbor = *self.triangle_manifold_neighbors.get(packed_index)?;
        (neighbor != NO_MANIFOLD_NEIGHBOR).then_some(neighbor)
    }

    /// Incident triangles per vertex in CSR order. Repeated corners in a
    /// degenerate triangle remain repeated in this slice.
    pub fn vertex_triangles(&self, vertex: u32) -> Option<&[u32]> {
        let vertex = vertex as usize;
        let start = *self.vertex_triangle_offsets.get(vertex)? as usize;
        let end = *self.vertex_triangle_offsets.get(vertex.checked_add(1)?)? as usize;
        Some(&self.vertex_triangles[start..end])
    }

    pub fn vertex_fan_count(&self, vertex: u32) -> Option<u32> {
        self.vertex_fan_counts.get(vertex as usize).copied()
    }

    /// Reconstructs the connected incident triangle fans of one vertex.
    /// Fan triangles are sorted and no triangle appears twice even if a
    /// degenerate face repeats the vertex.
    pub fn vertex_incident_fans(&self, vertex: u32) -> Option<Vec<VertexIncidentFan>> {
        let triangles = self.unique_vertex_triangles(vertex)?;
        if triangles.is_empty() {
            return Some(Vec::new());
        }
        let mut parents = (0..triangles.len()).collect::<Vec<_>>();
        for &triangle in &triangles {
            let triangle_position = triangles.binary_search(&triangle).ok()?;
            for &edge in self.triangle_edges(triangle)? {
                let vertices = self.edge_vertices(edge)?;
                if vertices[0] != vertex && vertices[1] != vertex {
                    continue;
                }
                let incident = self.edge_incidents(edge)?;
                for &other in incident.triangles() {
                    if let Ok(other_position) = triangles.binary_search(&other) {
                        union(&mut parents, triangle_position, other_position);
                    }
                }
            }
        }
        for index in 0..parents.len() {
            parents[index] = find(&mut parents, index);
        }
        let mut roots = parents.clone();
        roots.sort_unstable();
        roots.dedup();
        let mut fans = Vec::with_capacity(roots.len());
        for root in roots {
            let fan_triangles = triangles
                .iter()
                .zip(&parents)
                .filter_map(|(&triangle, &parent)| (parent == root).then_some(triangle))
                .collect();
            fans.push(VertexIncidentFan {
                vertex,
                triangles: fan_triangles,
            });
        }
        fans.sort_by_key(|fan| fan.triangles[0]);
        Some(fans)
    }

    pub fn non_manifold_vertices(&self) -> &[u32] {
        &self.non_manifold_vertices
    }

    pub fn degenerate_triangle_count(&self) -> usize {
        self.degenerate_triangles
    }

    pub fn non_manifold_edge_count(&self) -> usize {
        self.non_manifold_edges
    }

    pub fn orientation_conflict_count(&self) -> usize {
        self.orientation_conflicts
    }

    pub fn boundary_edges(&self) -> &[u32] {
        &self.boundary_edges
    }

    pub fn boundary_path_count(&self) -> usize {
        self.boundary_paths.len()
    }

    pub fn boundary_loop_count(&self) -> usize {
        self.boundary_paths
            .iter()
            .filter(|path| path.closed)
            .count()
    }

    pub fn boundary_path(&self, path: usize) -> Option<BoundaryPath<'_>> {
        let record = *self.boundary_paths.get(path)?;
        let edge_start = record.edge_start as usize;
        let edge_end = edge_start + record.edge_len as usize;
        let vertex_start = record.vertex_start as usize;
        let vertex_end = vertex_start + record.vertex_len as usize;
        Some(BoundaryPath {
            edges: &self.boundary_path_edges[edge_start..edge_end],
            vertices: &self.boundary_path_vertices[vertex_start..vertex_end],
            closed: record.closed,
        })
    }

    pub fn boundary_paths(&self) -> impl ExactSizeIterator<Item = BoundaryPath<'_>> {
        (0..self.boundary_paths.len()).map(|path| {
            self.boundary_path(path)
                .expect("path index originates from the retained path table")
        })
    }

    pub fn boundary_loops(&self) -> impl Iterator<Item = BoundaryPath<'_>> {
        self.boundary_paths().filter(|path| path.is_closed())
    }

    pub fn euler_characteristic(&self) -> EulerCharacteristic {
        let open_boundary_trails = self
            .boundary_paths
            .iter()
            .filter(|path| !path.closed)
            .count();
        let invalidity = EulerInvalidity {
            degenerate_triangles: self.degenerate_triangles,
            non_manifold_edges: self.non_manifold_edges,
            orientation_conflicts: self.orientation_conflicts,
            non_manifold_vertices: self.non_manifold_vertices.len(),
            open_boundary_trails,
        };
        let validity = if !invalidity.is_empty() {
            EulerValidity::Invalid(invalidity)
        } else if self.boundary_edges.is_empty() {
            EulerValidity::ClosedManifold
        } else {
            EulerValidity::ManifoldWithBoundary {
                boundary_loops: self.boundary_loop_count(),
            }
        };
        EulerCharacteristic {
            vertices: self.referenced_vertex_count,
            edges: self.edges.len(),
            faces: self.triangle_count,
            value: self.referenced_vertex_count as i128 - self.edges.len() as i128
                + self.triangle_count as i128,
            validity,
        }
    }

    pub fn memory_stats(&self) -> AdjacencyMemoryStats {
        let edge_tables_bytes = bytes_for::<[u32; 2]>(self.edges.len())
            + bytes_for::<u32>(self.edge_incident_offsets.len())
            + bytes_for::<u32>(self.edge_incident_triangles.len())
            + bytes_for::<u8>(self.edge_incident_packed_uses.len());
        let triangle_tables_bytes = bytes_for::<u32>(self.triangle_edges.len())
            + bytes_for::<u32>(self.triangle_manifold_neighbors.len());
        let vertex_tables_bytes = bytes_for::<u32>(self.vertex_triangle_offsets.len())
            + bytes_for::<u32>(self.vertex_triangles.len())
            + bytes_for::<u32>(self.vertex_fan_counts.len())
            + bytes_for::<u32>(self.non_manifold_vertices.len());
        let boundary_tables_bytes = bytes_for::<u32>(self.boundary_edges.len())
            + bytes_for::<BoundaryPathRecord>(self.boundary_paths.len())
            + bytes_for::<u32>(self.boundary_path_edges.len())
            + bytes_for::<u32>(self.boundary_path_vertices.len());
        let logical_heap_bytes =
            edge_tables_bytes + triangle_tables_bytes + vertex_tables_bytes + boundary_tables_bytes;
        let inline_bytes = size_of::<Self>();
        AdjacencyMemoryStats {
            inline_bytes,
            edge_tables_bytes,
            triangle_tables_bytes,
            vertex_tables_bytes,
            boundary_tables_bytes,
            logical_heap_bytes,
            total_logical_bytes: inline_bytes + logical_heap_bytes,
        }
    }

    fn unique_vertex_triangles(&self, vertex: u32) -> Option<Vec<u32>> {
        let mut triangles = self.vertex_triangles(vertex)?.to_vec();
        triangles.dedup();
        Some(triangles)
    }

    fn vertex_summary(&self, vertex: u32) -> Option<VertexSummary> {
        let triangles = self.vertex_triangles(vertex)?;
        if self.is_single_closed_vertex_cycle(vertex, triangles) {
            return Some(VertexSummary {
                fan_count: 1,
                ..VertexSummary::default()
            });
        }
        self.vertex_summary_general(vertex)
    }

    // Candidate fast path: no cached answer and no assumption that an
    // edge-manifold mesh is vertex-manifold. The walk must cover every source
    // triangle at this vertex before returning to its start. Disconnected
    // bow-tie cycles therefore fall through to the general union-find path.
    fn is_single_closed_vertex_cycle(&self, vertex: u32, triangles: &[u32]) -> bool {
        if triangles.is_empty() || triangles.windows(2).any(|pair| pair[0] == pair[1]) {
            return false;
        }
        let first = triangles[0];
        let mut triangle = first;
        let mut incoming_edge = None;
        for visited in 0..triangles.len() {
            let Some(edges) = self.triangle_edges(triangle) else {
                return false;
            };
            let mut center_edges = [(0u32, 0u32); 2];
            let mut count = 0;
            for (local, &edge) in edges.iter().enumerate() {
                let Some([a, b]) = self.edge_vertices(edge) else {
                    return false;
                };
                if a != vertex && b != vertex {
                    continue;
                }
                if a == b || count == 2 {
                    return false;
                }
                let Some(neighbor) = self.triangle_manifold_neighbor(triangle, local as u8) else {
                    return false;
                };
                center_edges[count] = (edge, neighbor);
                count += 1;
            }
            if count != 2 || center_edges[0].0 == center_edges[1].0 {
                return false;
            }
            let next = match incoming_edge {
                None => center_edges[0],
                Some(edge) if edge == center_edges[0].0 => center_edges[1],
                Some(edge) if edge == center_edges[1].0 => center_edges[0],
                _ => return false,
            };
            triangle = next.1;
            incoming_edge = Some(next.0);
            if triangle == first {
                return visited + 1 == triangles.len();
            }
        }
        false
    }

    fn vertex_summary_general(&self, vertex: u32) -> Option<VertexSummary> {
        let raw_triangles = self.vertex_triangles(vertex)?;
        if raw_triangles.is_empty() {
            return Some(VertexSummary::default());
        }
        let mut triangles = SmallVec::<[u32; 16]>::with_capacity(raw_triangles.len());
        triangles.extend_from_slice(raw_triangles);
        triangles.dedup();
        let mut parents = SmallVec::<[usize; 16]>::with_capacity(triangles.len());
        parents.extend(0..triangles.len());
        let mut incident_edges = SmallVec::<[u32; 16]>::new();
        for &triangle in &triangles {
            let triangle_edges = self.triangle_edges(triangle)?;
            for &edge in triangle_edges {
                let endpoints = self.edge_vertices(edge)?;
                if endpoints[0] == vertex || endpoints[1] == vertex {
                    incident_edges.push(edge);
                }
            }
        }
        incident_edges.sort_unstable();
        incident_edges.dedup();
        let mut boundary_edges = 0_usize;
        let mut non_manifold_edges = 0_usize;
        for &edge in &incident_edges {
            let fan = self.edge_incidents(edge)?;
            boundary_edges += usize::from(fan.len() == 1);
            non_manifold_edges +=
                usize::from(fan.len() > 2 || fan.vertices()[0] == fan.vertices()[1]);
            let first = fan.triangles().first().copied()?;
            let first_position = triangles.binary_search(&first).ok()?;
            for &other in &fan.triangles()[1..] {
                if let Ok(other_position) = triangles.binary_search(&other) {
                    union(&mut parents, first_position, other_position);
                }
            }
        }
        for index in 0..parents.len() {
            parents[index] = find(&mut parents, index);
        }
        let mut roots = parents.clone();
        roots.sort_unstable();
        roots.dedup();
        Some(VertexSummary {
            fan_count: roots.len(),
            boundary_edges,
            non_manifold_edges,
            has_degenerate_triangle: raw_triangles.len() != triangles.len(),
        })
    }

    fn finish_vertex_fans(&mut self, strategy: AdjacencyBuildStrategy) {
        let summaries = vertex_summaries(self, strategy);
        for (vertex, summary) in summaries.into_iter().enumerate() {
            self.vertex_fan_counts[vertex] = summary.fan_count as u32;
            if summary.is_non_manifold() {
                self.non_manifold_vertices.push(vertex as u32);
            }
        }
    }

    fn shrink_to_fit(&mut self) {
        self.edges.shrink_to_fit();
        self.edge_incident_offsets.shrink_to_fit();
        self.edge_incident_triangles.shrink_to_fit();
        self.edge_incident_packed_uses.shrink_to_fit();
        self.triangle_edges.shrink_to_fit();
        self.triangle_manifold_neighbors.shrink_to_fit();
        self.vertex_triangle_offsets.shrink_to_fit();
        self.vertex_triangles.shrink_to_fit();
        self.vertex_fan_counts.shrink_to_fit();
        self.non_manifold_vertices.shrink_to_fit();
        self.boundary_edges.shrink_to_fit();
        self.boundary_paths.shrink_to_fit();
        self.boundary_path_edges.shrink_to_fit();
        self.boundary_path_vertices.shrink_to_fit();
    }
}

impl Mesh {
    /// Builds a deterministic topology sidecar without modifying this mesh.
    pub fn adjacency(&self) -> Result<MeshAdjacency, AdjacencyBuildError> {
        MeshAdjacency::build(self)
    }

    /// Builds a topology sidecar with an explicit native sorting policy.
    pub fn adjacency_with_strategy(
        &self,
        strategy: AdjacencyBuildStrategy,
    ) -> Result<MeshAdjacency, AdjacencyBuildError> {
        MeshAdjacency::build_with_strategy(self, strategy)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct VertexSummary {
    fan_count: usize,
    boundary_edges: usize,
    non_manifold_edges: usize,
    has_degenerate_triangle: bool,
}

impl VertexSummary {
    fn is_non_manifold(self) -> bool {
        self.fan_count > 1
            || !matches!(self.boundary_edges, 0 | 2)
            || self.non_manifold_edges > 0
            || self.has_degenerate_triangle
    }
}

fn checked_u32(collection: &'static str, count: usize) -> Result<u32, AdjacencyBuildError> {
    u32::try_from(count).map_err(|_| AdjacencyBuildError { collection, count })
}

fn is_degenerate(mesh: &Mesh, [a, b, c]: [u32; 3]) -> bool {
    if a == b || b == c || c == a {
        return true;
    }
    let pa = mesh.vertices()[a as usize].map(f64::from);
    let pb = mesh.vertices()[b as usize].map(f64::from);
    let pc = mesh.vertices()[c as usize].map(f64::from);
    let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let normal_squared = dot(cross, cross);
    normal_squared <= dot(ab, ab) * dot(ac, ac) * 1.0e-12
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sort_events<T: Ord + Send>(events: &mut [T], strategy: AdjacencyBuildStrategy) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let parallel = match strategy {
            AdjacencyBuildStrategy::Auto => events.len() >= PARALLEL_SORT_THRESHOLD,
            AdjacencyBuildStrategy::Sequential => false,
            AdjacencyBuildStrategy::Parallel => true,
        };
        if parallel {
            events.par_sort_unstable();
            return;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = strategy;
    events.sort_unstable();
}

fn build_vertex_csr(
    vertex_count: usize,
    faces: &[[u32; 3]],
    corner_count: usize,
) -> (Vec<u32>, Vec<u32>, usize) {
    let mut offsets = vec![0_u32; vertex_count + 1];
    for face in faces {
        for &vertex in face {
            offsets[vertex as usize + 1] += 1;
        }
    }
    for vertex in 0..vertex_count {
        offsets[vertex + 1] += offsets[vertex];
    }
    // Source triangle/corner order is already the stable order within each
    // vertex bucket. Scatter preserves repeated corners without a comparison
    // sort or the temporary (vertex, triangle, corner) event array.
    // The caller checked that the complete corner count fits u32.
    let mut cursors = offsets[..vertex_count].to_vec();
    let mut triangles = vec![0_u32; corner_count];
    for (triangle, face) in faces.iter().enumerate() {
        for &vertex in face {
            let cursor = &mut cursors[vertex as usize];
            triangles[*cursor as usize] = triangle as u32;
            *cursor += 1;
        }
    }
    let referenced = (0..vertex_count)
        .filter(|&vertex| offsets[vertex] != offsets[vertex + 1])
        .count();
    (offsets, triangles, referenced)
}

fn build_boundary_paths(
    vertex_count: usize,
    edges: &[[u32; 2]],
    boundary_edges: &[u32],
) -> Result<BoundaryPathTables, AdjacencyBuildError> {
    let endpoint_count = boundary_edges
        .len()
        .checked_mul(2)
        .ok_or(AdjacencyBuildError {
            collection: "boundary endpoint",
            count: usize::MAX,
        })?;
    checked_u32("boundary endpoint", endpoint_count)?;
    let mut endpoint_events = Vec::with_capacity(endpoint_count);
    for &edge in boundary_edges {
        let [a, b] = edges[edge as usize];
        endpoint_events.push((a, edge));
        endpoint_events.push((b, edge));
    }
    endpoint_events.sort_unstable();
    let mut vertex_offsets = vec![0_u32; vertex_count + 1];
    for &(vertex, _) in &endpoint_events {
        vertex_offsets[vertex as usize + 1] += 1;
    }
    for vertex in 0..vertex_count {
        vertex_offsets[vertex + 1] += vertex_offsets[vertex];
    }
    let incident_edges = endpoint_events
        .iter()
        .map(|&(_, edge)| edge)
        .collect::<Vec<_>>();
    let mut used = vec![false; edges.len()];
    let mut records = Vec::new();
    let mut path_edges = Vec::with_capacity(boundary_edges.len());
    let mut path_vertices = Vec::with_capacity(boundary_edges.len() + boundary_edges.len() / 3);

    // Branch/end vertices first. This yields maximal deterministic trails in
    // malformed boundary graphs rather than pretending every boundary closes.
    for vertex_index in 0..vertex_count {
        let vertex = vertex_index as u32;
        let incidents = boundary_vertex_edges(vertex, &vertex_offsets, &incident_edges);
        if incidents.len() == 2 {
            continue;
        }
        for &edge in incidents {
            if !used[edge as usize] {
                trace_boundary_path(
                    vertex,
                    edge,
                    edges,
                    &vertex_offsets,
                    &incident_edges,
                    &mut used,
                    &mut records,
                    &mut path_edges,
                    &mut path_vertices,
                )?;
            }
        }
    }
    // Remaining degree-two components are closed loops.
    for &edge in boundary_edges {
        if !used[edge as usize] {
            trace_boundary_path(
                edges[edge as usize][0],
                edge,
                edges,
                &vertex_offsets,
                &incident_edges,
                &mut used,
                &mut records,
                &mut path_edges,
                &mut path_vertices,
            )?;
        }
    }
    debug_assert_eq!(path_edges.len(), boundary_edges.len());
    Ok(BoundaryPathTables {
        records,
        edges: path_edges,
        vertices: path_vertices,
    })
}

#[allow(clippy::too_many_arguments)]
fn trace_boundary_path(
    start_vertex: u32,
    first_edge: u32,
    edges: &[[u32; 2]],
    vertex_offsets: &[u32],
    incident_edges: &[u32],
    used: &mut [bool],
    records: &mut Vec<BoundaryPathRecord>,
    path_edges: &mut Vec<u32>,
    path_vertices: &mut Vec<u32>,
) -> Result<(), AdjacencyBuildError> {
    let edge_start = checked_u32("boundary path edge", path_edges.len())?;
    let vertex_start = checked_u32("boundary path vertex", path_vertices.len())?;
    path_vertices.push(start_vertex);
    let mut current_vertex = start_vertex;
    let mut current_edge = first_edge;
    let mut closed = false;
    loop {
        if used[current_edge as usize] {
            break;
        }
        used[current_edge as usize] = true;
        path_edges.push(current_edge);
        let [a, b] = edges[current_edge as usize];
        let next_vertex = if a == current_vertex { b } else { a };
        path_vertices.push(next_vertex);
        if next_vertex == start_vertex {
            closed = true;
            break;
        }
        let next_incidents = boundary_vertex_edges(next_vertex, vertex_offsets, incident_edges);
        if next_incidents.len() != 2 {
            break;
        }
        let Some(next_edge) = next_incidents
            .iter()
            .copied()
            .find(|&edge| !used[edge as usize])
        else {
            break;
        };
        current_vertex = next_vertex;
        current_edge = next_edge;
    }
    let edge_len = checked_u32("boundary path edge", path_edges.len() - edge_start as usize)?;
    let vertex_len = checked_u32(
        "boundary path vertex",
        path_vertices.len() - vertex_start as usize,
    )?;
    records.push(BoundaryPathRecord {
        edge_start,
        edge_len,
        vertex_start,
        vertex_len,
        closed,
    });
    Ok(())
}

fn boundary_vertex_edges<'a>(vertex: u32, offsets: &[u32], incident_edges: &'a [u32]) -> &'a [u32] {
    let start = offsets[vertex as usize] as usize;
    let end = offsets[vertex as usize + 1] as usize;
    &incident_edges[start..end]
}

fn packed_triangle_slice(values: &[u32], triangle: u32) -> Option<&[u32]> {
    let start = (triangle as usize).checked_mul(3)?;
    values.get(start..start.checked_add(3)?)
}

fn find(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        parents[index] = parents[parents[index]];
        index = parents[index];
    }
    index
}

fn union(parents: &mut [usize], left: usize, right: usize) {
    let left_root = find(parents, left);
    let right_root = find(parents, right);
    if left_root == right_root {
        return;
    }
    let (low, high) = if left_root < right_root {
        (left_root, right_root)
    } else {
        (right_root, left_root)
    };
    parents[high] = low;
}

fn vertex_summaries(
    adjacency: &MeshAdjacency,
    strategy: AdjacencyBuildStrategy,
) -> Vec<VertexSummary> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let parallel = match strategy {
            AdjacencyBuildStrategy::Auto => adjacency.triangle_count >= PARALLEL_SORT_THRESHOLD,
            AdjacencyBuildStrategy::Sequential => false,
            AdjacencyBuildStrategy::Parallel => true,
        };
        if parallel {
            return (0..adjacency.vertex_count)
                .into_par_iter()
                .map(|vertex| {
                    adjacency
                        .vertex_summary(vertex as u32)
                        .expect("vertex originates from adjacency")
                })
                .collect();
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = strategy;
    (0..adjacency.vertex_count)
        .map(|vertex| {
            adjacency
                .vertex_summary(vertex as u32)
                .expect("vertex originates from adjacency")
        })
        .collect()
}

fn bytes_for<T>(len: usize) -> usize {
    size_of::<T>().saturating_mul(len)
}

#[cfg(test)]
mod vertex_scatter_tests {
    use super::build_vertex_csr;

    #[test]
    fn scatter_matches_sorted_corner_events_including_repeated_corners() {
        let mut seed = 0x51a7_u32;
        for vertex_count in [1, 2, 3, 17, 129] {
            for face_count in [0, 1, 31, 257] {
                let faces: Vec<[u32; 3]> = (0..face_count)
                    .map(|_| {
                        std::array::from_fn(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            seed % vertex_count as u32
                        })
                    })
                    .collect();
                let (offsets, triangles, referenced) =
                    build_vertex_csr(vertex_count + 2, &faces, faces.len() * 3);
                let mut events = Vec::new();
                for (triangle, face) in faces.iter().enumerate() {
                    for (corner, &vertex) in face.iter().enumerate() {
                        events.push((vertex, triangle as u32, corner));
                    }
                }
                events.sort_unstable();
                assert_eq!(triangles, events.iter().map(|e| e.1).collect::<Vec<_>>());
                for vertex in 0..vertex_count + 2 {
                    let expected: Vec<_> = events
                        .iter()
                        .filter(|e| e.0 as usize == vertex)
                        .map(|e| e.1)
                        .collect();
                    assert_eq!(
                        &triangles[offsets[vertex] as usize..offsets[vertex + 1] as usize],
                        expected
                    );
                }
                assert_eq!(
                    referenced,
                    (0..vertex_count)
                        .filter(|&v| events.iter().any(|e| e.0 as usize == v))
                        .count()
                );
            }
        }
        assert_eq!(build_vertex_csr(0, &[], 0), (vec![0], vec![], 0));
    }
}

#[cfg(test)]
mod vertex_cycle_tests {
    use super::{MeshAdjacency, VertexSummary};
    use crate::{Mesh, primitives};

    fn fields(summary: VertexSummary) -> (usize, usize, usize, bool) {
        (
            summary.fan_count,
            summary.boundary_edges,
            summary.non_manifold_edges,
            summary.has_degenerate_triangle,
        )
    }

    fn compare(mesh: &Mesh) {
        let adjacency = MeshAdjacency::build(mesh).unwrap();
        for vertex in 0..mesh.vertex_count() as u32 {
            assert_eq!(
                fields(adjacency.vertex_summary(vertex).unwrap()),
                fields(adjacency.vertex_summary_general(vertex).unwrap()),
                "vertex {vertex}"
            );
        }
    }

    #[test]
    fn closed_cycle_matches_general_summary_and_rejects_disconnected_vertex_fans() {
        let cube = primitives::cube(2.0).unwrap();
        compare(&cube);
        let adjacency = MeshAdjacency::build(&cube).unwrap();
        for vertex in 0..cube.vertex_count() as u32 {
            assert!(adjacency.is_single_closed_vertex_cycle(
                vertex,
                adjacency.vertex_triangles(vertex).unwrap()
            ));
        }
        compare(&primitives::deformed_sphere(1.0, 32, 16).unwrap());
        // Source face ordering and cyclic corner rotation cannot affect the
        // connectivity proof. A winding conflict must retain general behavior.
        let cube_positions = cube.vertices().to_vec();
        let mut permuted = cube.triangles().to_vec();
        permuted.reverse();
        for face in &mut permuted {
            face.rotate_left(1);
        }
        compare(&Mesh::new(cube_positions.clone(), permuted.clone()).unwrap());
        permuted[0].swap(0, 1);
        compare(&Mesh::new(cube_positions, permuted).unwrap());
        let positions: Vec<_> = (0..16)
            .map(|i| [i as f32, (i * i) as f32, (i * i * i) as f32])
            .collect();
        let bow_tie = Mesh::new(
            positions.clone(),
            vec![
                [0, 2, 1],
                [0, 1, 3],
                [1, 2, 3],
                [2, 0, 3],
                [0, 5, 4],
                [0, 4, 6],
                [4, 5, 6],
                [5, 0, 6],
            ],
        )
        .unwrap();
        compare(&bow_tie);
        let adjacency = MeshAdjacency::build(&bow_tie).unwrap();
        assert_eq!(adjacency.vertex_fan_count(0), Some(2));
        assert!(
            !adjacency.is_single_closed_vertex_cycle(0, adjacency.vertex_triangles(0).unwrap())
        );
        let mut seed = 37u32;
        for face_count in [1, 2, 4, 33, 129] {
            for _ in 0..20 {
                let triangles = (0..face_count)
                    .map(|_| {
                        std::array::from_fn(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            (seed >> 16) % 16
                        })
                    })
                    .collect();
                compare(&Mesh::new(positions.clone(), triangles).unwrap());
            }
        }
        for triangles in [
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
            vec![[0, 0, 0], [0, 1, 1], [0, 1, 1]],
            vec![[0, 1, 2], [0, 2, 1]],
        ] {
            compare(&Mesh::new(positions.clone(), triangles).unwrap());
        }
    }
}
