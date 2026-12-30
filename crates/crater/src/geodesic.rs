//! Deterministic, topology-explicit distances and paths on triangle surfaces.
//!
//! This module never changes mesh connectivity. Open boundaries, non-manifold
//! edges, inconsistent orientation, and degenerate facets are either accepted
//! under an explicit policy or rejected while constructing the reusable graph.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use glam::DVec3;
use thiserror::Error;

use crate::{Mesh, MeshFingerprint};

mod exact;

pub use exact::ExactGeodesicStats;

const MAX_U32_INDEXED_COUNT: u64 = u32::MAX as u64 + 1;

/// Discrete surface representation used for distance propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GeodesicMode {
    /// Exact shortest paths on the mesh's indexed edge graph.
    #[default]
    Edge,
    /// A surface-valid approximation that augments every nondegenerate face
    /// with its centroid and every active edge with its midpoint.
    ///
    /// The added nodes let paths cross triangle interiors. The result is an
    /// upper bound for the continuous piecewise-linear geodesic, not an exact
    /// heat-method or Mitchell-Mount-Papadimitriou solve.
    TriangleSteiner,
    /// The exact polyhedral geodesic: the length of the shortest path on the
    /// triangle surface itself (straight inside facets, crossing edges
    /// anywhere, turning only at saddle and boundary vertices), per vertex.
    ///
    /// Computed by window propagation (Chen-Han / ICH continuous Dijkstra
    /// with VTP-style vertex-distance trimming) in `f64`; see
    /// `benchmarks/reports/EXACT_GEODESIC.md` for the error analysis. Paths are
    /// polylines across facets ([`GeodesicField::exact_path_to`]). Graph nodes
    /// are the source vertices only. CPU only: GPU preparation refuses this
    /// mode rather than substituting an approximation.
    ///
    /// Degenerate facets are not unfolded; they are crossed only through their
    /// vertices and edges, so distances across them are upper bounds.
    Exact,
}

/// Handling of mesh boundary edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundaryPolicy {
    /// Boundaries are reported and remain traversable.
    #[default]
    Allow,
    /// Reject an open input rather than silently treating it as closed.
    Reject,
}

/// Handling of edges incident to more than two triangle sides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonManifoldPolicy {
    /// Treat shared indexed vertices and edges as graph junctions. Every
    /// incident sheet can be reached through the junction.
    #[default]
    AllowJunctions,
    /// Reject an input containing any non-manifold edge.
    Reject,
}

/// Handling of paired edge uses with the same direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrientationPolicy {
    /// Orientation does not alter intrinsic graph lengths, so retain and
    /// report conflicts.
    #[default]
    IgnoreForDistance,
    /// Reject orientation conflicts when downstream semantics require an
    /// consistently oriented surface.
    RejectConflicts,
}

/// Handling of repeated-index or scale-relatively collinear triangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DegenerateTrianglePolicy {
    /// Preserve every non-self edge contributed by a degenerate facet. No
    /// centroid node is generated for that facet.
    #[default]
    KeepEdges,
    /// Explicitly omit degenerate facets from the traversal graph. The source
    /// triangle soup itself remains unchanged.
    Skip,
    /// Reject the graph if any degenerate facet is present.
    Reject,
}

/// Construction policies for a reusable surface-distance graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeodesicOptions {
    pub mode: GeodesicMode,
    pub boundary_policy: BoundaryPolicy,
    pub non_manifold_policy: NonManifoldPolicy,
    pub orientation_policy: OrientationPolicy,
    pub degenerate_policy: DegenerateTrianglePolicy,
}

/// Structural facts observed before any policy is applied.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GeodesicTopology {
    pub source_vertex_count: usize,
    pub source_triangle_count: usize,
    pub boundary_edge_count: usize,
    pub non_manifold_edge_count: usize,
    pub orientation_conflict_count: usize,
    pub degenerate_triangle_count: usize,
    pub unreferenced_vertex_count: usize,
    /// Components in the effective traversal graph, including isolated source
    /// vertices and after applying `DegenerateTrianglePolicy::Skip`.
    pub traversal_component_count: usize,
    pub traversal_isolated_vertex_count: usize,
}

/// Original-mesh provenance for a node used by a reported path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfacePointProvenance {
    Vertex {
        vertex: u32,
    },
    EdgeMidpoint {
        vertices: [u32; 2],
        /// Sorted, deduplicated source-triangle indices incident to the edge.
        incident_triangles: Box<[u32]>,
    },
    TriangleCentroid {
        triangle: u32,
    },
    /// A point inside mesh edge `vertices[0]-vertices[1]` where an exact
    /// ([`GeodesicMode::Exact`]) path crosses from one facet into the next.
    EdgeCrossing {
        vertices: [u32; 2],
    },
}

/// Where an exact path point lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExactPathLocation {
    Vertex(u32),
    /// `position = (1 - parameter) * vertices[0] + parameter * vertices[1]`.
    Edge { vertices: [u32; 2], parameter: f64 },
}

/// One point of an exact path, in `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactPathPoint {
    pub position: [f64; 3],
    pub location: ExactPathLocation,
    pub distance_from_source: f64,
}

/// The exact shortest path from the nearest source to one target: straight
/// inside every facet, turning only at vertices.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactGeodesicPath {
    pub source_vertex: u32,
    pub target_vertex: u32,
    pub distance: f64,
    /// Source first.
    pub points: Vec<ExactPathPoint>,
}

/// One source-provenanced point in a shortest path.
#[derive(Clone, Debug, PartialEq)]
pub struct GeodesicPathPoint {
    pub position: [f32; 3],
    pub provenance: SurfacePointProvenance,
    pub distance_from_source: f64,
}

/// A deterministic path from the nearest selected source to one target.
#[derive(Clone, Debug, PartialEq)]
pub struct GeodesicPath {
    pub source_vertex: u32,
    pub target_vertex: u32,
    pub distance: f64,
    pub points: Vec<GeodesicPathPoint>,
}

/// Vertex and triangle provenance for the portion reached within a radius.
#[derive(Clone, Debug, PartialEq)]
pub struct GeodesicRegion {
    pub max_distance: f64,
    /// Source vertex indices, sorted by their original index.
    pub vertices: Vec<u32>,
    /// Source triangles whose three vertices lie inside the radius.
    pub fully_contained_triangles: Vec<u32>,
    /// Source triangles with at least one, but not all, vertices inside.
    pub intersected_triangles: Vec<u32>,
}

/// Errors are deliberately separate from mesh-construction errors because no
/// geometry is created or repaired by a geodesic query.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum GeodesicError {
    #[error("at least one source vertex is required")]
    EmptySources,
    #[error("source vertex {vertex} is out of range for {vertex_count} vertices")]
    SourceOutOfRange { vertex: u32, vertex_count: usize },
    #[error("target vertex {vertex} is out of range for {vertex_count} vertices")]
    TargetOutOfRange { vertex: u32, vertex_count: usize },
    #[error("distance limit must be finite and non-negative, got {value}")]
    InvalidDistanceLimit { value: f64 },
    #[error("{resource} count {count} exceeds the u32 index capacity of {maximum_count} items")]
    IndexCapacityExceeded {
        resource: &'static str,
        count: usize,
        maximum_count: u64,
    },
    #[error("{resource} count overflows this platform's address space")]
    CountOverflow { resource: &'static str },
    #[error(
        "distance accumulation overflowed from graph node {from} to {to} for source vertex {source_vertex}"
    )]
    DistanceOverflow {
        source_vertex: u32,
        from: u32,
        to: u32,
    },
    #[error("open mesh rejected: found {boundary_edge_count} boundary edges")]
    OpenMeshRejected { boundary_edge_count: usize },
    #[error("non-manifold mesh rejected: found {non_manifold_edge_count} non-manifold edges")]
    NonManifoldMeshRejected { non_manifold_edge_count: usize },
    #[error("inconsistent orientation rejected: found {orientation_conflict_count} conflicts")]
    OrientationConflictRejected { orientation_conflict_count: usize },
    #[error("degenerate facets rejected: found {degenerate_triangle_count} triangles")]
    DegenerateTrianglesRejected { degenerate_triangle_count: usize },
}

pub type GeodesicResult<T> = std::result::Result<T, GeodesicError>;

/// Immutable preprocessing shared across source sets and path queries.
#[derive(Clone, Debug)]
pub struct SurfaceGeodesic {
    data: Arc<GraphData>,
}

/// Multi-source distances and predecessor provenance over one surface graph.
#[derive(Clone, Debug)]
pub struct GeodesicField {
    data: Arc<GraphData>,
    sources: Vec<u32>,
    node_distances: Vec<f64>,
    node_sources: Vec<Option<u32>>,
    predecessors: Vec<Option<u32>>,
    exact: Option<Arc<exact::ExactSolution>>,
}

#[derive(Debug)]
struct GraphData {
    mesh: Mesh,
    options: GeodesicOptions,
    topology: GeodesicTopology,
    vertex_components: Vec<u32>,
    nodes: Vec<GraphNode>,
    adjacency: Vec<Vec<GraphEdge>>,
    exact: Option<exact::ExactSurface>,
}

#[derive(Clone, Debug)]
struct GraphNode {
    position: DVec3,
    provenance: SurfacePointProvenance,
}

#[derive(Clone, Copy, Debug)]
struct GraphEdge {
    target: u32,
    length: f64,
}

#[derive(Clone, Copy, Debug)]
struct EdgeEvent {
    key: u64,
    triangle: u32,
    active: bool,
}

#[derive(Clone, Debug)]
struct SurfaceEdge {
    key: u64,
    vertices: [u32; 2],
    /// `None` in edge mode, so unused triangle IDs have neither a collection
    /// pass nor a boxed payload allocation. Steiner mode moves this payload
    /// directly into midpoint provenance.
    incident_triangles: Option<Box<[u32]>>,
}

#[derive(Clone, Copy, Debug)]
struct QueueState {
    distance: f64,
    source: u32,
    node: u32,
}

impl PartialEq for QueueState {
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits()
            && self.source == other.source
            && self.node == other.node
    }
}

impl Eq for QueueState {}

impl PartialOrd for QueueState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueueState {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap: reverse every key so distance, source,
        // then node are popped in ascending deterministic order.
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.source.cmp(&self.source))
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl SurfaceGeodesic {
    /// Builds a reusable graph without changing the indexed triangle soup.
    pub fn new(mesh: &Mesh, options: GeodesicOptions) -> GeodesicResult<Self> {
        check_u32_index_capacity("source vertices", mesh.vertex_count())?;
        check_u32_index_capacity("source triangles", mesh.triangle_count())?;
        let degenerate = mesh
            .triangles()
            .iter()
            .map(|&triangle| triangle_is_degenerate(mesh, triangle))
            .collect::<Vec<_>>();
        let degenerate_triangle_count = degenerate.iter().filter(|&&value| value).count();
        let report = mesh.topology_report();
        if options.boundary_policy == BoundaryPolicy::Reject && report.boundary_edges != 0 {
            return Err(GeodesicError::OpenMeshRejected {
                boundary_edge_count: report.boundary_edges,
            });
        }
        if options.non_manifold_policy == NonManifoldPolicy::Reject
            && report.non_manifold_edges != 0
        {
            return Err(GeodesicError::NonManifoldMeshRejected {
                non_manifold_edge_count: report.non_manifold_edges,
            });
        }
        if options.orientation_policy == OrientationPolicy::RejectConflicts
            && report.orientation_conflicts != 0
        {
            return Err(GeodesicError::OrientationConflictRejected {
                orientation_conflict_count: report.orientation_conflicts,
            });
        }
        if options.degenerate_policy == DegenerateTrianglePolicy::Reject
            && degenerate_triangle_count != 0
        {
            return Err(GeodesicError::DegenerateTrianglesRejected {
                degenerate_triangle_count,
            });
        }

        let event_capacity =
            mesh.triangle_count()
                .checked_mul(3)
                .ok_or(GeodesicError::CountOverflow {
                    resource: "surface edge events",
                })?;
        let mut events = Vec::with_capacity(event_capacity);
        for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
            let triangle = checked_u32_index("source triangles", triangle)?;
            let active = options.degenerate_policy != DegenerateTrianglePolicy::Skip
                || !degenerate[triangle as usize];
            for (left, right) in [(a, b), (b, c), (c, a)] {
                if left != right {
                    events.push(EdgeEvent {
                        key: edge_key(left, right),
                        triangle,
                        active,
                    });
                }
            }
        }
        events.sort_unstable_by_key(|event| (event.key, event.triangle, !event.active));
        let surface_edges =
            collect_active_edges(&events, options.mode == GeodesicMode::TriangleSteiner);

        let (midpoint_count, centroid_count) = if options.mode == GeodesicMode::TriangleSteiner {
            (
                surface_edges.len(),
                degenerate.iter().filter(|&&value| !value).count(),
            )
        } else {
            (0, 0)
        };
        let graph_node_count =
            checked_graph_node_count(mesh.vertex_count(), midpoint_count, centroid_count)?;
        let mut nodes = Vec::with_capacity(graph_node_count);
        for (vertex, &position) in mesh.vertices().iter().enumerate() {
            nodes.push(GraphNode {
                position: position_as_dvec3(position),
                provenance: SurfacePointProvenance::Vertex {
                    vertex: checked_u32_index("source vertices", vertex)?,
                },
            });
        }
        let mut undirected_edges = Vec::new();

        for edge in &surface_edges {
            let [left, right] = edge.vertices;
            push_graph_edge(
                &mut undirected_edges,
                left,
                right,
                mesh.vertex(left)
                    .as_dvec3()
                    .distance(mesh.vertex(right).as_dvec3()),
            );
        }

        if options.mode == GeodesicMode::TriangleSteiner {
            let mut midpoint_nodes = Vec::with_capacity(surface_edges.len());
            for edge in surface_edges {
                let SurfaceEdge {
                    key,
                    vertices: [left, right],
                    incident_triangles,
                } = edge;
                let left_position = mesh.vertex(left).as_dvec3();
                let right_position = mesh.vertex(right).as_dvec3();
                let midpoint = (left_position + right_position) * 0.5;
                let node = checked_u32_index("graph nodes", nodes.len())?;
                nodes.push(GraphNode {
                    position: midpoint,
                    provenance: SurfacePointProvenance::EdgeMidpoint {
                        vertices: [left, right],
                        incident_triangles: incident_triangles.unwrap_or_default(),
                    },
                });
                midpoint_nodes.push((key, node));
                push_graph_edge(
                    &mut undirected_edges,
                    left,
                    node,
                    left_position.distance(midpoint),
                );
                push_graph_edge(
                    &mut undirected_edges,
                    right,
                    node,
                    right_position.distance(midpoint),
                );
            }

            for (triangle, &[a, b, c]) in mesh.triangles().iter().enumerate() {
                if degenerate[triangle] {
                    continue;
                }
                let centroid = (mesh.vertex(a).as_dvec3()
                    + mesh.vertex(b).as_dvec3()
                    + mesh.vertex(c).as_dvec3())
                    / 3.0;
                let centroid_node = checked_u32_index("graph nodes", nodes.len())?;
                nodes.push(GraphNode {
                    position: centroid,
                    provenance: SurfacePointProvenance::TriangleCentroid {
                        triangle: checked_u32_index("source triangles", triangle)?,
                    },
                });
                for vertex in [a, b, c] {
                    push_graph_edge(
                        &mut undirected_edges,
                        centroid_node,
                        vertex,
                        centroid.distance(mesh.vertex(vertex).as_dvec3()),
                    );
                }
                for (left, right) in [(a, b), (b, c), (c, a)] {
                    if let Ok(index) =
                        midpoint_nodes.binary_search_by_key(&edge_key(left, right), |&(key, _)| key)
                    {
                        let midpoint_node = midpoint_nodes[index].1;
                        push_graph_edge(
                            &mut undirected_edges,
                            centroid_node,
                            midpoint_node,
                            centroid.distance(nodes[midpoint_node as usize].position),
                        );
                    }
                }
            }
        }
        debug_assert_eq!(nodes.len(), graph_node_count);

        let adjacency = build_adjacency(nodes.len(), undirected_edges);
        let (vertex_components, traversal_component_count) =
            label_components(mesh.vertex_count(), &adjacency)?;
        let traversal_isolated_vertex_count = adjacency[..mesh.vertex_count()]
            .iter()
            .filter(|neighbors| neighbors.is_empty())
            .count();
        let exact = if options.mode == GeodesicMode::Exact {
            Some(exact::ExactSurface::new(mesh, &degenerate)?)
        } else {
            None
        };
        let topology = GeodesicTopology {
            source_vertex_count: mesh.vertex_count(),
            source_triangle_count: mesh.triangle_count(),
            boundary_edge_count: report.boundary_edges,
            non_manifold_edge_count: report.non_manifold_edges,
            orientation_conflict_count: report.orientation_conflicts,
            degenerate_triangle_count,
            unreferenced_vertex_count: report.unreferenced_vertices,
            traversal_component_count,
            traversal_isolated_vertex_count,
        };

        Ok(Self {
            data: Arc::new(GraphData {
                mesh: mesh.clone(),
                options,
                topology,
                vertex_components,
                nodes,
                adjacency,
                exact,
            }),
        })
    }

    pub fn mesh(&self) -> &Mesh {
        &self.data.mesh
    }

    pub fn options(&self) -> GeodesicOptions {
        self.data.options
    }

    pub fn topology(&self) -> &GeodesicTopology {
        &self.data.topology
    }

    pub fn vertex_components(&self) -> &[u32] {
        &self.data.vertex_components
    }

    pub fn node_count(&self) -> usize {
        self.data.nodes.len()
    }

    /// Position of every graph node (source vertices first).
    #[cfg(feature = "gpu-core")]
    pub(crate) fn node_positions(&self) -> impl ExactSizeIterator<Item = DVec3> + '_ {
        self.data.nodes.iter().map(|node| node.position)
    }

    /// Sorted, deduplicated `(target, length)` neighbors of one graph node.
    #[cfg(feature = "gpu-core")]
    pub(crate) fn node_neighbors(&self, node: usize) -> impl ExactSizeIterator<Item = (u32, f64)> + '_ {
        self.data.adjacency[node]
            .iter()
            .map(|edge| (edge.target, edge.length))
    }

    /// Sorted, deduplicated sources, or the error [`Self::distances`] returns.
    pub(crate) fn validated_sources(&self, sources: &[u32]) -> GeodesicResult<Vec<u32>> {
        if sources.is_empty() {
            return Err(GeodesicError::EmptySources);
        }
        let mut sources = sources.to_vec();
        sources.sort_unstable();
        sources.dedup();
        for &source in &sources {
            if source as usize >= self.data.mesh.vertex_count() {
                return Err(GeodesicError::SourceOutOfRange {
                    vertex: source,
                    vertex_count: self.data.mesh.vertex_count(),
                });
            }
        }
        Ok(sources)
    }

    /// A field assembled from per-node labels computed elsewhere (the GPU
    /// path), with the same meaning as the fields of [`Self::distances`].
    #[cfg(feature = "gpu-core")]
    pub(crate) fn field_from_parts(
        &self,
        sources: Vec<u32>,
        node_distances: Vec<f64>,
        node_sources: Vec<Option<u32>>,
        predecessors: Vec<Option<u32>>,
    ) -> GeodesicField {
        debug_assert_eq!(node_distances.len(), self.data.nodes.len());
        GeodesicField {
            data: Arc::clone(&self.data),
            sources,
            node_distances,
            node_sources,
            predecessors,
            exact: None,
        }
    }

    /// Runs deterministic multi-source Dijkstra propagation. Source order and
    /// duplicates do not affect the result. When accumulated IEEE-754 `f64`
    /// distances compare exactly equal, the lower original source index wins.
    /// Mathematically equal routes with different segment/addition orders can
    /// round to different `f64` values and are ordered by those stored values
    /// before this source-index tie-break applies.
    ///
    /// In [`GeodesicMode::Exact`] this is the exact window propagation
    /// instead; it is deterministic as well (one sequential event order).
    pub fn distances(&self, sources: &[u32]) -> GeodesicResult<GeodesicField> {
        let sources = self.validated_sources(sources)?;
        if let Some(surface) = &self.data.exact {
            let mut solution = surface.solve(&self.data.adjacency, &sources);
            let node_distances = std::mem::take(&mut solution.distances);
            let node_sources = solution
                .roots
                .iter()
                .map(|&root| (root != exact::NONE).then_some(root))
                .collect();
            let predecessors = solution
                .parents
                .iter()
                .map(|&parent| (parent != exact::NONE).then_some(parent))
                .collect();
            return Ok(GeodesicField {
                data: Arc::clone(&self.data),
                sources,
                node_distances,
                node_sources,
                predecessors,
                exact: Some(Arc::new(solution)),
            });
        }

        let mut node_distances = vec![f64::INFINITY; self.data.nodes.len()];
        let mut node_sources = vec![None; self.data.nodes.len()];
        let mut predecessors = vec![None; self.data.nodes.len()];
        let mut pending = BinaryHeap::new();
        for &source in &sources {
            node_distances[source as usize] = 0.0;
            node_sources[source as usize] = Some(source);
            pending.push(QueueState {
                distance: 0.0,
                source,
                node: source,
            });
        }

        while let Some(QueueState {
            distance,
            source,
            node,
        }) = pending.pop()
        {
            let node_index = node as usize;
            if distance != node_distances[node_index] || node_sources[node_index] != Some(source) {
                continue;
            }
            for edge in &self.data.adjacency[node_index] {
                let target = edge.target as usize;
                let candidate = distance + edge.length;
                if !candidate.is_finite() {
                    return Err(GeodesicError::DistanceOverflow {
                        source_vertex: source,
                        from: node,
                        to: edge.target,
                    });
                }
                let improves_distance = candidate < node_distances[target];
                let improves_source = candidate == node_distances[target]
                    && node_sources[target].is_none_or(|current| source < current);
                if improves_distance || improves_source {
                    node_distances[target] = candidate;
                    node_sources[target] = Some(source);
                    predecessors[target] = Some(node);
                    pending.push(QueueState {
                        distance: candidate,
                        source,
                        node: edge.target,
                    });
                }
            }
        }

        Ok(GeodesicField {
            data: Arc::clone(&self.data),
            sources,
            node_distances,
            node_sources,
            predecessors,
            exact: None,
        })
    }
}

impl GeodesicField {
    pub fn mesh_fingerprint(&self) -> MeshFingerprint {
        self.data.mesh.fingerprint()
    }

    pub fn mode(&self) -> GeodesicMode {
        self.data.options.mode
    }

    pub fn source_vertices(&self) -> &[u32] {
        &self.sources
    }

    /// Per-source-vertex distances. Vertices in unsourced components contain
    /// positive infinity rather than an invented cross-component path.
    pub fn vertex_distances(&self) -> &[f64] {
        &self.node_distances[..self.data.mesh.vertex_count()]
    }

    /// Distances of every graph node (source vertices first, then Steiner
    /// nodes in [`GeodesicMode::TriangleSteiner`]).
    pub fn node_distances(&self) -> &[f64] {
        &self.node_distances
    }

    /// Nearest selected source of every graph node.
    pub fn node_sources(&self) -> &[Option<u32>] {
        &self.node_sources
    }

    /// Shortest-path predecessor graph node of every graph node.
    ///
    /// In [`GeodesicMode::Exact`] this is the vertex the final straight
    /// segment of the shortest path starts at (a source, saddle, flat or
    /// boundary vertex), which is generally not a mesh neighbor.
    pub fn node_predecessors(&self) -> &[Option<u32>] {
        &self.predecessors
    }

    /// Window counters of an exact solve ([`GeodesicMode::Exact`] only).
    pub fn exact_stats(&self) -> Option<ExactGeodesicStats> {
        self.exact.as_ref().map(|solution| solution.stats)
    }

    /// The exact shortest path to `target` as a polyline across facets, in
    /// `f64` ([`GeodesicMode::Exact`] only; `Ok(None)` in the other modes and
    /// for targets in unsourced components).
    pub fn exact_path_to(&self, target: u32) -> GeodesicResult<Option<ExactGeodesicPath>> {
        self.validate_target(target)?;
        let (Some(surface), Some(solution)) = (&self.data.exact, &self.exact) else {
            return Ok(None);
        };
        let Some(source) = self.node_sources[target as usize] else {
            return Ok(None);
        };
        let Some(mut trace) = surface.trace(&self.node_distances, solution, target) else {
            return Ok(None);
        };
        trace.reverse();
        let points = trace
            .into_iter()
            .map(|point| ExactPathPoint {
                position: point.position.to_array(),
                location: match point.kind {
                    exact::TraceKind::Vertex(vertex) => ExactPathLocation::Vertex(vertex),
                    exact::TraceKind::Edge {
                        vertices,
                        parameter,
                    } => ExactPathLocation::Edge {
                        vertices,
                        parameter,
                    },
                },
                distance_from_source: point.distance,
            })
            .collect();
        Ok(Some(ExactGeodesicPath {
            source_vertex: source,
            target_vertex: target,
            distance: self.node_distances[target as usize],
            points,
        }))
    }

    pub fn vertex_distance(&self, vertex: u32) -> GeodesicResult<Option<f64>> {
        self.validate_target(vertex)?;
        let distance = self.node_distances[vertex as usize];
        Ok(distance.is_finite().then_some(distance))
    }

    pub fn nearest_source(&self, vertex: u32) -> GeodesicResult<Option<u32>> {
        self.validate_target(vertex)?;
        Ok(self.node_sources[vertex as usize])
    }

    /// Returns `Ok(None)` when the target belongs to an unsourced component.
    ///
    /// In [`GeodesicMode::Exact`] the points are the exact polyline
    /// ([`Self::exact_path_to`]) rounded to `f32`; edge crossings carry
    /// [`SurfacePointProvenance::EdgeCrossing`].
    pub fn shortest_path_to(&self, target: u32) -> GeodesicResult<Option<GeodesicPath>> {
        self.validate_target(target)?;
        if self.exact.is_some() {
            return Ok(self.exact_path_to(target)?.map(|path| GeodesicPath {
                source_vertex: path.source_vertex,
                target_vertex: path.target_vertex,
                distance: path.distance,
                points: path
                    .points
                    .into_iter()
                    .map(|point| GeodesicPathPoint {
                        position: point.position.map(|value| value as f32),
                        provenance: match point.location {
                            ExactPathLocation::Vertex(vertex) => {
                                SurfacePointProvenance::Vertex { vertex }
                            }
                            ExactPathLocation::Edge { vertices, .. } => {
                                SurfacePointProvenance::EdgeCrossing { vertices }
                            }
                        },
                        distance_from_source: point.distance_from_source,
                    })
                    .collect(),
            }));
        }
        let Some(source) = self.node_sources[target as usize] else {
            return Ok(None);
        };
        let mut path_nodes = Vec::new();
        let mut current = target;
        loop {
            path_nodes.push(current);
            let Some(predecessor) = self.predecessors[current as usize] else {
                break;
            };
            current = predecessor;
            // Every predecessor either lowers distance or propagates a lower
            // source across a zero-length edge. This guard protects consumers
            // if that invariant is changed in the future.
            if path_nodes.len() > self.data.nodes.len() {
                return Ok(None);
            }
        }
        if current != source {
            return Ok(None);
        }
        path_nodes.reverse();
        let points = path_nodes
            .into_iter()
            .map(|node| {
                let graph_node = &self.data.nodes[node as usize];
                GeodesicPathPoint {
                    position: graph_node.position.as_vec3().to_array(),
                    provenance: graph_node.provenance.clone(),
                    distance_from_source: self.node_distances[node as usize],
                }
            })
            .collect();
        Ok(Some(GeodesicPath {
            source_vertex: source,
            target_vertex: target,
            distance: self.node_distances[target as usize],
            points,
        }))
    }

    pub fn region_within(&self, max_distance: f64) -> GeodesicResult<GeodesicRegion> {
        if !max_distance.is_finite() || max_distance < 0.0 {
            return Err(GeodesicError::InvalidDistanceLimit {
                value: max_distance,
            });
        }
        let inside = self
            .vertex_distances()
            .iter()
            .map(|&distance| distance <= max_distance)
            .collect::<Vec<_>>();
        let mut vertices = Vec::new();
        for (vertex, &is_inside) in inside.iter().enumerate() {
            if is_inside {
                vertices.push(checked_u32_index("source vertices", vertex)?);
            }
        }
        let mut fully_contained_triangles = Vec::new();
        let mut intersected_triangles = Vec::new();
        for (triangle, &[a, b, c]) in self.data.mesh.triangles().iter().enumerate() {
            let triangle = checked_u32_index("source triangles", triangle)?;
            let count = usize::from(inside[a as usize])
                + usize::from(inside[b as usize])
                + usize::from(inside[c as usize]);
            if count == 3 {
                fully_contained_triangles.push(triangle);
            } else if count != 0 {
                intersected_triangles.push(triangle);
            }
        }
        Ok(GeodesicRegion {
            max_distance,
            vertices,
            fully_contained_triangles,
            intersected_triangles,
        })
    }

    fn validate_target(&self, vertex: u32) -> GeodesicResult<()> {
        if vertex as usize >= self.data.mesh.vertex_count() {
            return Err(GeodesicError::TargetOutOfRange {
                vertex,
                vertex_count: self.data.mesh.vertex_count(),
            });
        }
        Ok(())
    }
}

/// One-shot convenience for callers that do not reuse surface preprocessing.
pub fn geodesic_distances(
    mesh: &Mesh,
    sources: &[u32],
    options: GeodesicOptions,
) -> GeodesicResult<GeodesicField> {
    SurfaceGeodesic::new(mesh, options)?.distances(sources)
}

fn check_u32_index_capacity(resource: &'static str, count: usize) -> GeodesicResult<()> {
    if u64::try_from(count).is_ok_and(|count| count <= MAX_U32_INDEXED_COUNT) {
        return Ok(());
    }
    Err(GeodesicError::IndexCapacityExceeded {
        resource,
        count,
        maximum_count: MAX_U32_INDEXED_COUNT,
    })
}

fn checked_graph_node_count(
    source_vertices: usize,
    edge_midpoints: usize,
    triangle_centroids: usize,
) -> GeodesicResult<usize> {
    let node_count = source_vertices
        .checked_add(edge_midpoints)
        .and_then(|count| count.checked_add(triangle_centroids))
        .ok_or(GeodesicError::CountOverflow {
            resource: "surface graph nodes",
        })?;
    check_u32_index_capacity("surface graph nodes", node_count)?;
    Ok(node_count)
}

fn checked_u32_index(resource: &'static str, index: usize) -> GeodesicResult<u32> {
    u32::try_from(index).map_err(|_| GeodesicError::IndexCapacityExceeded {
        resource,
        count: index.saturating_add(1),
        maximum_count: MAX_U32_INDEXED_COUNT,
    })
}

fn position_as_dvec3([x, y, z]: [f32; 3]) -> DVec3 {
    DVec3::new(f64::from(x), f64::from(y), f64::from(z))
}

fn triangle_is_degenerate(mesh: &Mesh, [a, b, c]: [u32; 3]) -> bool {
    if a == b || b == c || c == a {
        return true;
    }
    let ab = mesh.vertex(b).as_dvec3() - mesh.vertex(a).as_dvec3();
    let ac = mesh.vertex(c).as_dvec3() - mesh.vertex(a).as_dvec3();
    let normal_squared = ab.cross(ac).length_squared();
    let collinear_limit = ab.length_squared() * ac.length_squared() * 1.0e-12;
    normal_squared <= collinear_limit
}

fn edge_key(left: u32, right: u32) -> u64 {
    (u64::from(left.min(right)) << u32::BITS) | u64::from(left.max(right))
}

fn collect_active_edges(events: &[EdgeEvent], retain_incident_triangles: bool) -> Vec<SurfaceEdge> {
    let mut result = Vec::new();
    let mut offset = 0;
    while offset < events.len() {
        let key = events[offset].key;
        let mut end = offset + 1;
        while end < events.len() && events[end].key == key {
            end += 1;
        }
        if events[offset..end].iter().any(|event| event.active) {
            let incident_triangles = if retain_incident_triangles {
                let mut triangles = events[offset..end]
                    .iter()
                    .map(|event| event.triangle)
                    .collect::<Vec<_>>();
                triangles.dedup();
                Some(triangles.into_boxed_slice())
            } else {
                None
            };
            result.push(SurfaceEdge {
                key,
                vertices: [(key >> u32::BITS) as u32, key as u32],
                incident_triangles,
            });
        }
        offset = end;
    }
    result
}

fn push_graph_edge(edges: &mut Vec<(u32, u32, f64)>, left: u32, right: u32, length: f64) {
    if left != right {
        edges.push((left, right, length));
    }
}

fn build_adjacency(
    node_count: usize,
    undirected_edges: Vec<(u32, u32, f64)>,
) -> Vec<Vec<GraphEdge>> {
    let mut degrees = vec![0_usize; node_count];
    for &(left, right, _) in &undirected_edges {
        degrees[left as usize] += 1;
        degrees[right as usize] += 1;
    }
    let mut adjacency = degrees
        .into_iter()
        .map(Vec::with_capacity)
        .collect::<Vec<_>>();
    for (left, right, length) in undirected_edges {
        adjacency[left as usize].push(GraphEdge {
            target: right,
            length,
        });
        adjacency[right as usize].push(GraphEdge {
            target: left,
            length,
        });
    }
    for neighbors in &mut adjacency {
        neighbors.sort_unstable_by(|left, right| {
            left.target
                .cmp(&right.target)
                .then_with(|| left.length.total_cmp(&right.length))
        });
        neighbors.dedup_by(|right, left| {
            if left.target == right.target {
                left.length = left.length.min(right.length);
                true
            } else {
                false
            }
        });
    }
    adjacency
}

fn label_components(
    vertex_count: usize,
    adjacency: &[Vec<GraphEdge>],
) -> GeodesicResult<(Vec<u32>, usize)> {
    let mut node_labels = vec![None; adjacency.len()];
    let mut vertex_labels = vec![0_u32; vertex_count];
    let mut pending = Vec::new();
    let mut component_count = 0_usize;
    for start in 0..vertex_count {
        if node_labels[start].is_some() {
            continue;
        }
        let component = checked_u32_index("traversal components", component_count)?;
        let start = checked_u32_index("source vertices", start)?;
        node_labels[start as usize] = Some(component);
        pending.push(start);
        while let Some(node) = pending.pop() {
            if (node as usize) < vertex_count {
                vertex_labels[node as usize] = component;
            }
            for edge in &adjacency[node as usize] {
                if node_labels[edge.target as usize].is_none() {
                    node_labels[edge.target as usize] = Some(component);
                    pending.push(edge.target);
                }
            }
        }
        component_count = component_count
            .checked_add(1)
            .ok_or(GeodesicError::CountOverflow {
                resource: "traversal components",
            })?;
    }
    Ok((vertex_labels, component_count))
}

#[cfg(test)]
mod edge_collection_tests {
    use super::*;

    #[test]
    fn edge_mode_omits_incident_triangle_payload_while_steiner_retains_it() {
        let key = edge_key(2, 7);
        let events = [
            EdgeEvent {
                key,
                triangle: 3,
                active: true,
            },
            EdgeEvent {
                key,
                triangle: 3,
                active: true,
            },
            EdgeEvent {
                key,
                triangle: 9,
                active: false,
            },
        ];

        let edge_mode = collect_active_edges(&events, false);
        assert_eq!(edge_mode.len(), 1);
        assert_eq!(edge_mode[0].vertices, [2, 7]);
        assert!(edge_mode[0].incident_triangles.is_none());

        let steiner_mode = collect_active_edges(&events, true);
        assert_eq!(steiner_mode.len(), 1);
        assert_eq!(steiner_mode[0].vertices, [2, 7]);
        let incident_triangles = steiner_mode[0].incident_triangles.as_deref().unwrap();
        assert_eq!(incident_triangles, &[3, 9]);
        assert_eq!(
            std::mem::size_of_val(incident_triangles),
            2 * std::mem::size_of::<u32>()
        );
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;

    #[test]
    fn u32_index_capacity_accepts_every_u32_id_and_rejects_one_more_item() {
        let full_capacity = MAX_U32_INDEXED_COUNT as usize;
        assert_eq!(
            check_u32_index_capacity("test nodes", full_capacity),
            Ok(())
        );
        assert_eq!(
            check_u32_index_capacity("test nodes", full_capacity + 1),
            Err(GeodesicError::IndexCapacityExceeded {
                resource: "test nodes",
                count: full_capacity + 1,
                maximum_count: MAX_U32_INDEXED_COUNT,
            })
        );
        assert_eq!(
            checked_u32_index("test provenance", u32::MAX as usize),
            Ok(u32::MAX)
        );
        assert_eq!(
            checked_u32_index("test provenance", full_capacity),
            Err(GeodesicError::IndexCapacityExceeded {
                resource: "test provenance",
                count: full_capacity + 1,
                maximum_count: MAX_U32_INDEXED_COUNT,
            })
        );
    }

    #[test]
    fn graph_node_preflight_checks_both_u32_capacity_and_usize_addition() {
        let full_capacity = MAX_U32_INDEXED_COUNT as usize;
        assert_eq!(
            checked_graph_node_count(full_capacity - 2, 1, 1),
            Ok(full_capacity)
        );
        assert!(matches!(
            checked_graph_node_count(full_capacity - 1, 1, 1),
            Err(GeodesicError::IndexCapacityExceeded {
                resource: "surface graph nodes",
                count,
                maximum_count: MAX_U32_INDEXED_COUNT,
            }) if count == full_capacity + 1
        ));
        assert_eq!(
            checked_graph_node_count(usize::MAX, 1, 0),
            Err(GeodesicError::CountOverflow {
                resource: "surface graph nodes",
            })
        );
    }
}
